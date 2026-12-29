//! A 35 mm proof border lettered with the stock's public model name.
use rayon::prelude::*;
use spektrafilm_core::pipeline::Pipeline;
use spektrafilm_gpu::cpu_backend::CpuBackend;
use spektrafilm_math::{
    image::ImageBuf,
    precision::{Scalar, from_f32},
};

type Rgb = [Scalar; 3];

pub(super) fn apply(image: &mut ImageBuf, pipeline: &Pipeline, label: &str, lab: bool) {
    let (w, h) = (image.width, image.height);
    if w.min(h) < 16 {
        return;
    }
    let (base, ink) = colors(pipeline, lab);
    // Fit the complete photograph inside the original pixel dimensions. A single
    // bilinear pass avoids full-size horizontal and vertical convolution buffers.
    let x0 = (w + 12) / 25;
    let y0 = (h + 12) / 25;
    let (iw, ih) = (w - 2 * x0, h - 2 * y0);
    let mut framed = ImageBuf::new(w, h);
    framed
        .data
        .par_chunks_mut(w as usize * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let y = y as u32;
            let sy = (y.saturating_sub(y0) as f32 + 0.5) * h as f32 / ih as f32 - 0.5;
            let iy = sy as u32;
            for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                let x = x as u32;
                if !(y0..y0 + ih).contains(&y) || !(x0..x0 + iw).contains(&x) {
                    pixel.copy_from_slice(&base);
                    continue;
                }
                let sx = ((x - x0) as f32 + 0.5) * w as f32 / iw as f32 - 0.5;
                let ix = sx as u32;
                let sample = |r| {
                    mix(
                        image.get(ix, r),
                        image.get((ix + 1).min(w - 1), r),
                        sx.fract(),
                    )
                };
                pixel.copy_from_slice(&mix(sample(iy), sample((iy + 1).min(h - 1)), sy.fract()));
            }
        });
    // Place the writing along the long edge. A narrow crop may not have room
    // for a readable proof, in which case retain just the unexposed border.
    let long = w.max(h);
    let margin = x0.min(y0);
    let glyphs: Vec<_> = label.chars().map(glyph).collect();
    let unit = ((margin as f32 * 0.5) / 7.0).min(long as f32 * 0.86 / (glyphs.len() * 6) as f32);
    if unit >= 0.65 {
        let offset = (margin as f32 - unit * 7.0) * 0.5;
        for x in 0..(unit * (glyphs.len() * 6) as f32).ceil() as u32 {
            for y in 0..margin {
                // Four subsamples keep fractional-size type readable on thumbnails.
                let mut coverage = 0.0;
                for dx in [0.25, 0.75] {
                    for dy in [0.25, 0.75] {
                        let gx = ((x as f32 + dx) / unit) as usize;
                        let gy = (y as f32 + dy - offset) / unit;
                        if (0.0..7.0).contains(&gy)
                            && gx % 6 < 5
                            && glyphs
                                .get(gx / 6)
                                .is_some_and(|g| g[gx % 6] & (1 << gy as usize) != 0)
                        {
                            coverage += 0.25;
                        }
                    }
                }
                let u = long / 16 + x;
                let (xx, yy) = if w >= h {
                    (u, h - margin + y)
                } else {
                    (margin - 1 - y, u)
                };
                framed.set(xx, yy, mix(base, ink, coverage));
            }
        }
    }
    *image = framed;
}

fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    std::array::from_fn(|c| a[c] + (b[c] - a[c]) * from_f32(t))
}

// Metering and local lab corrections must never see the margin. Sample an
// unexposed piece of the same processed film/receiver, without spatial effects.
fn colors(pipeline: &Pipeline, lab: bool) -> (Rgb, Rgb) {
    if lab {
        return (
            [0.003, 0.002, 0.002].map(from_f32),
            [0.87, 0.37, 0.09].map(from_f32),
        );
    }
    let test = super::process::reference_pipeline(pipeline);
    let base = test.process(ImageBuf::new(8, 8), &CpuBackend).get(4, 4);
    let ink = if pipeline.params.io.scan_film && pipeline.film.is_negative() {
        base.map(|v| v * from_f32(0.025))
    } else if pipeline.film.is_bw() || pipeline.film.is_positive() {
        [from_f32(0.72); 3]
    } else {
        [0.87, 0.37, 0.09].map(from_f32)
    };
    (base, ink)
}

// Five columns, low bit at the cap line. Only stock-marking characters.
fn glyph(c: char) -> [u8; 5] {
    match c {
        'A' => [126, 9, 9, 9, 126],
        'B' => [127, 73, 73, 73, 54],
        'C' => [62, 65, 65, 65, 34],
        'D' => [127, 65, 65, 34, 28],
        'E' => [127, 73, 73, 73, 65],
        'F' => [127, 9, 9, 9, 1],
        'G' => [62, 65, 73, 73, 122],
        'H' => [127, 8, 8, 8, 127],
        'I' => [65, 65, 127, 65, 65],
        'J' => [32, 64, 64, 64, 63],
        'K' => [127, 8, 20, 34, 65],
        'L' => [127, 64, 64, 64, 64],
        'M' => [127, 2, 12, 2, 127],
        'N' => [127, 4, 8, 16, 127],
        'O' => [62, 65, 65, 65, 62],
        'P' => [127, 9, 9, 9, 6],
        'Q' => [62, 65, 81, 33, 94],
        'R' => [127, 9, 25, 41, 70],
        'S' => [38, 73, 73, 73, 50],
        'T' => [1, 1, 127, 1, 1],
        'U' => [63, 64, 64, 64, 63],
        'V' => [31, 32, 64, 32, 31],
        'W' => [127, 32, 24, 32, 127],
        'X' => [99, 20, 8, 20, 99],
        'Y' => [7, 8, 112, 8, 7],
        'Z' => [97, 81, 73, 69, 67],
        '0' => [62, 81, 73, 69, 62],
        '1' => [0, 66, 127, 64, 0],
        '2' => [98, 81, 73, 73, 70],
        '3' => [34, 65, 73, 73, 54],
        '4' => [24, 20, 18, 127, 16],
        '5' => [39, 69, 69, 69, 57],
        '6' => [62, 73, 73, 73, 50],
        '7' => [1, 1, 121, 5, 3],
        '8' => [54, 73, 73, 73, 54],
        '9' => [38, 73, 73, 73, 62],
        '-' => [8; 5],
        _ => [0; 5],
    }
}
