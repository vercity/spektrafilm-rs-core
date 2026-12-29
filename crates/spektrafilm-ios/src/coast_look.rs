use std::sync::OnceLock;

use rayon::prelude::*;
use spektrafilm_math::{
    image::ImageBuf,
    precision::{from_f32, to_f32},
};

pub const LEGACY_ID: &str = "gilt_coastal_blue_v1";
pub const ID: &str = "gilt_coastal_blue_v2";
pub const OUTPUT: &str = "simulation_output";

const SIZE: usize = 33;
type RGB = [f32; 3];
static CUBE: OnceLock<Vec<RGB>> = OnceLock::new();

pub fn apply(image: &mut ImageBuf, gain: f32, strength: f32, legacy: bool) {
    let cube = CUBE.get_or_init(|| {
        (0..SIZE.pow(3))
            .map(|index| {
                let axes = [index % SIZE, index / SIZE % SIZE, index / SIZE.pow(2)];
                grade(axes.map(|i| (i as f32 / (SIZE - 1) as f32).powi(2)))
            })
            .collect()
    });
    image.data.par_chunks_exact_mut(3).for_each(|pixel| {
        let base = [pixel[0], pixel[1], pixel[2]].map(|v| to_f32(v) * gain);
        // The first preview build baked in an exposure lift for its RAF samples.
        // Keep that rendering only for already adopted recipes.
        let display = display_base(if legacy { base.map(|v| v * 2.35) } else { base });
        let styled = sample(cube, display);
        let neutral = if legacy { display } else { base };
        for (channel, value) in pixel.iter_mut().enumerate() {
            *value = from_f32(mix(neutral[channel], styled[channel], strength));
        }
    });
}

// Compress highlights before indexing the display-referred LUT. Scaling all
// channels by the same factor keeps foam and speculars from changing hue.
fn display_base(rgb: RGB) -> RGB {
    let rgb = rgb.map(|v| v.max(0.0));
    let peak = rgb[0].max(rgb[1]).max(rgb[2]);
    let knee = 0.55;
    if peak <= knee {
        return rgb;
    }
    let over = peak - knee;
    let shoulder = 1.0 - (1.0 - knee) / (1.0 + over / (1.0 - knee));
    rgb.map(|v| v * (shoulder / peak))
}

// Original grade for sea, sky and sand. The blue adjustment fades toward
// neutrals and warm hues, keeping foam and skin out of the strongest shift.
fn grade([red, green, blue]: RGB) -> RGB {
    let luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
    let contrast = 1.0 + 0.72 * (1.0 - luma) * (luma - 0.38);
    let ocean =
        smoothstep(0.010, 0.17, blue - red) * smoothstep(0.010, 0.13, (blue + green) * 0.5 - red);
    let shade = (1.0 - smoothstep(0.02, 0.32, luma)) * luma;
    let light = smoothstep(0.24, 0.85, luma) * (1.0 - luma);
    [
        red * contrast - ocean * (0.026 + 0.14 * red) - 0.03 * shade + 0.026 * light,
        green * contrast + ocean * (blue - green) * 0.06 + 0.025 * shade,
        blue * contrast + ocean * (1.0 - blue) * 0.045 + 0.035 * shade - 0.018 * light,
    ]
    .map(|v| v.clamp(0.0, 1.0))
}

fn smoothstep(low: f32, high: f32, value: f32) -> f32 {
    let x = ((value - low) / (high - low)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn mix(a: f32, b: f32, strength: f32) -> f32 {
    a + (b - a) * strength
}

fn sample(cube: &[RGB], rgb: RGB) -> RGB {
    let coord = rgb.map(|v| v.clamp(0.0, 1.0).sqrt() * (SIZE - 1) as f32);
    let lower = coord.map(|v| (v as usize).min(SIZE - 2));
    let [r, g, b] = std::array::from_fn(|i| coord[i] - lower[i] as f32);
    let index = (lower[2] * SIZE + lower[1]) * SIZE + lower[0];
    let plane = SIZE * SIZE;
    std::array::from_fn(|channel| {
        let along_red = |offset: usize| {
            mix(
                cube[index + offset][channel],
                cube[index + offset + 1][channel],
                r,
            )
        };
        let front = mix(along_red(0), along_red(SIZE), g);
        let back = mix(along_red(plane), along_red(plane + SIZE), g);
        mix(front, back, b)
    })
}
