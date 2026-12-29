//! Full-frame v2 preview only. Resolve the same populations as v2::apply on
//! the host. Metal samples all channels in one command; the final dye blur
//! keeps the CPU's exact reflected/replicated borders and accumulation order.
use super::{LayeredGrainParams, ParticleLayer, prepare_layer_curves};
use rayon::prelude::*;
use spektrafilm_math::{
    gaussian::{gaussian_blur_channel_iir_in_place, gaussian_blur_channel_replicated_in_place},
    image::ImageBuf,
    preview::Compute,
};

/// A declined route, failed dispatch, or invalid result never modifies the
/// input. The caller can rerun apply_grain_v2 with identical seed and pixels.
pub fn try_metal_grain(
    density: &mut ImageBuf,
    curves: &[[f64; 3]],
    layers: &[Vec<Vec<f64>>],
    params: &LayeredGrainParams,
    layered: bool,
    sub_layers: u32,
    gpu: &dyn Compute,
) -> bool {
    let Some(plan) = plan_metal_grain(density, curves, layers, params, layered, sub_layers) else {
        return false;
    };
    let MetalGrainPlan {
        meta,
        rows,
        channels,
        has_layers,
    } = plan;
    let (w, h) = (density.width, density.height);
    let pixels = density.pixel_count();
    let count = pixels * channels;
    let mut planes = vec![0.0; count];
    if !gpu.run(
        "gilt_grain",
        include_str!("metal.metal"),
        count,
        &[&density.data, &meta, &rows],
        &mut planes,
    ) {
        return false;
    }
    let sigma = params.blur_px as f32;
    let mut scratch = Vec::new();
    for plane in planes.chunks_exact_mut(pixels) {
        if !has_layers {
            if params.blur_px > 0.4 {
                gaussian_blur_channel_replicated_in_place(plane, w, h, sigma);
            }
        } else if sigma >= 3.0 {
            gaussian_blur_channel_iir_in_place(plane, w, h, sigma);
        } else if 3.0 * sigma + 0.5 >= 1.0 {
            scratch.resize(pixels, 0.);
            crate::wide::fir(plane, &mut scratch, w as usize, h as usize, sigma);
            plane.copy_from_slice(&scratch);
        }
    }
    if !planes.par_iter().all(|x| x.is_finite()) {
        return false;
    }
    density
        .data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, px)| {
            if channels == 1 {
                px.fill(planes[i]);
            } else {
                px.copy_from_slice(&[planes[i], planes[pixels + i], planes[2 * pixels + i]]);
            }
        });
    true
}

/// Metadata only. No image samples are read, no GPU work or pixel-sized
/// storage is needed. Use this exact gate both before camera/DIR and at submit.
pub struct MetalGrainPlan {
    meta: [f32; 8 + 3 * 16],
    rows: Vec<f32>,
    channels: usize,
    has_layers: bool,
}

pub fn plan_metal_grain(
    density: &ImageBuf,
    curves: &[[f64; 3]],
    layers: &[Vec<Vec<f64>>],
    params: &LayeredGrainParams,
    layered: bool,
    sub_layers: u32,
) -> Option<MetalGrainPlan> {
    let (w, h) = (density.width, density.height);
    if w == 0 || h == 0 || w.max(h) > 2048 || curves.is_empty() || curves.len() > 65536 {
        return None;
    }
    let pixels = density.pixel_count();
    let channels = if params.monochrome { 1 } else { 3 };
    let count = pixels * channels;
    if density.data.len() != pixels * 3 || sub_layers > 8 || !(0.0..=3.0).contains(&params.blur_px)
    {
        return None;
    }
    let emulsions = layered
        .then(|| prepare_layer_curves(curves, layers, params))
        .flatten();
    let maxima = crate::density_curves::max_density_f64(curves);
    // Match Grain in metal.metal. Integer words are copied verbatim (the
    // entire 32-bit seed is significant, including NaN bit patterns).
    let mut meta = [0.0; 8 + 3 * 16];
    meta[..4]
        .copy_from_slice(&[count as u32, w, pixels as u32, params.frame_seed].map(f32::from_bits));
    let mut rows = Vec::new();
    let sub = sub_layers.max(1);
    if let Some((direction, _)) = &emulsions {
        // Each dye must be sampled *before* its individual blur. The one-pass
        // fused kernel only applies if every such FIR kernel is the identity.
        if params.clumping().is_some() {
            return None;
        }
        meta[4] = f32::from_bits(curves.len() as u32);
        meta[5] = f32::from_bits(3);
        meta[6] = *direction as f32;
        meta[7] = 1.0;
        rows.reserve_exact(4 * channels * curves.len());
    } else {
        meta[5] = f32::from_bits(sub);
        meta[7] = (1.0 / f64::from(sub)) as f32;
        rows.resize(4, 0.0); // Nonempty binding for the aggregate kernel.
    }
    for ch in 0..channels {
        let dye = &mut meta[8 + ch * 16..][..16];
        dye[0] = params.density_min[ch] as f32;
        dye[1] = params.uniformity[ch] as f32;
        let mut pack = |sl: usize, layer: ParticleLayer, floor: f64| {
            let pop = [
                floor,
                layer.density_max,
                layer.n_particles_per_pixel,
                layer.particle_density(),
            ]
            .map(|x| x as f32);
            dye[4 + sl * 4..][..4].copy_from_slice(&pop);
            pop[1..].iter().all(|x| *x > 0.0 && x.is_finite())
        };
        if let Some((_, tables)) = &emulsions {
            let table = &tables[ch];
            for (&d, &[a, b, c]) in table.axis.iter().zip(&table.values) {
                rows.extend([d, a, b, c].map(|v| v as f32));
            }
            for sl in 0..3 {
                let (layer, floor) = params.particle_layer(table.maxima, ch, sl);
                let sigma = (params.blur_dye_clouds_um * layer.particle_density().sqrt()) as f32;
                if 3.0 * sigma + 0.5 >= 1.0 || !pack(sl, layer, floor) {
                    return None;
                }
            }
        } else {
            let area = params.particle_area_um2 * params.particle_scale[ch];
            let layer = ParticleLayer {
                density_max: maxima[ch] + params.density_min[ch],
                n_particles_per_pixel: params.pixel_size_um * params.pixel_size_um
                    / area
                    / f64::from(sub),
                uniformity: params.uniformity[ch],
            };
            if !pack(0, layer, params.density_min[ch]) {
                return None;
            }
        }
    }

    if !meta[6..].iter().chain(&rows).all(|x| x.is_finite()) {
        return None;
    }
    Some(MetalGrainPlan {
        meta,
        rows,
        channels,
        has_layers: emulsions.is_some(),
    })
}
