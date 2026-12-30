//! GLP 1.0/1.1 master resolution and binary64 compilation. The point
//! transform follows GLPEngine.Rounding, including its nonuniform nodes.
//! Spatial effects are resolved here but applied by the caller after grading.
use std::{
    collections::{HashMap, HashSet},
    ops::RangeInclusive,
};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde_json::{Value, json};
use spektrafilm_math::precision::Float16;

const EDGE: usize = 33;
pub const LUT_BYTES: usize = EDGE * EDGE * EDGE * 8;

fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .context("expected finite GLP number")
}

fn array(v: &Value, len: RangeInclusive<usize>) -> Result<&[Value]> {
    let a = v.as_array().context("expected GLP array")?;
    ensure!(len.contains(&a.len()), "invalid GLP array length");
    Ok(a)
}

struct Leaf {
    pointer: String,
    range: RangeInclusive<f64>,
    base: f64,
}

// Only explicitly supplied numeric leaves are bindable. Validate the shape
// separately so an object with numeric keys cannot stand in for an array.
fn leaves(base: &Value, modern: bool) -> Result<HashMap<String, Leaf>> {
    let mut leaves = HashMap::new();
    let mut add = |path: &str, lo, hi| -> Result<()> {
        let pointer = format!("/{}", path.replace('.', "/"));
        let value = base
            .pointer(&pointer)
            .and_then(Value::as_f64)
            .with_context(|| format!("missing or invalid GLP {path}"))?;
        let range = lo..=hi;
        ensure!(range.contains(&value), "out of range GLP {path}");
        leaves.insert(
            path.to_owned(),
            Leaf {
                pointer,
                range,
                base: value,
            },
        );
        Ok(())
    };
    ensure!(base["mono"].is_boolean(), "invalid GLP mono");
    for (key, low, high) in [
        ("ev", -2., 2.),
        ("chroma", 0., 2.),
        ("tone.black", 0., 0.25),
        ("tone.contrast", 0.6, if modern { 3.2 } else { 2. }),
        ("tone.shoulder", 0.2, 1.5),
        ("tone.toe", 0.001, 0.15),
        ("tone.knee", 0.5, 0.99),
        ("space.halo", 0., 1.),
        ("space.threshold", 0., 4.),
        ("space.near", 0.5, 120.),
        ("space.far", 0.5, 120.),
        ("space.soft", 0., 1.),
        ("space.radius", 0.5, 80.),
        ("space.grain", 0., 0.35),
        ("space.size", 0.5, 6.),
    ] {
        add(key, low, high)?;
    }
    for (key, count, lo, hi) in [("matrix", 3, -1., 2.), ("tints", 2, -0.12, 0.12)] {
        for (i, row) in array(&base[key], 3..=3)?.iter().enumerate() {
            array(row, count..=count)?;
            for j in 0..count {
                add(&format!("{key}.{i}.{j}"), lo, hi)?;
            }
        }
    }
    for i in 0..array(&base["bands"], 0..=16)?.len() {
        for (key, lo, hi) in [
            ("center", 0., 360.),
            ("turn", -180., 180.),
            ("sat", -1., 1.7),
            ("focus", 0.1, 15.),
            ("soft", 0.001, 0.2),
            ("light", -0.2, 0.2),
        ] {
            add(&format!("bands.{i}.{key}"), lo, hi)?;
        }
    }
    for path in [
        "tintFloor",
        "tone.channelMix",
        "space.grainChroma",
        "space.haloHeadroom",
        "space.haloPreCurve",
    ] {
        if base
            .pointer(&format!("/{}", path.replace('.', "/")))
            .is_some()
        {
            ensure!(modern, "{path} requires GLP 1.1");
            add(path, 0., 1.)?;
        }
    }
    for (path, lo, hi, required) in [
        ("balance", 0.5, 2., true),
        ("space.tint", 0., 1., true),
        ("tone.channelContrast", 0.6, 1.6, false),
        ("tone.channelToe", 0.3, 3., false),
        ("tone.channelShoulder", 0.3, 3., false),
        ("space.grainWeights", 0.3, 3., false),
    ] {
        let v = base.pointer(&format!("/{}", path.replace('.', "/")));
        if !required && v.is_none() {
            continue;
        }
        ensure!(required || modern, "{path} requires GLP 1.1");
        array(v.with_context(|| format!("missing GLP {path}"))?, 3..=3)?;
        for i in 0..3 {
            add(&format!("{path}.{i}"), lo, hi)?;
        }
    }
    if let Some(mode) = base["tone"].get("shoulderMode") {
        ensure!(
            modern && matches!(mode.as_str(), Some("legacy" | "paper" | "densityR7")),
            "invalid GLP shoulderMode"
        );
    }
    if let Some(neutral) = base.get("paperNeutral") {
        ensure!(modern && neutral.is_boolean(), "invalid GLP paperNeutral");
    }
    if let Some(mapping) = base.get("outputMapping") {
        ensure!(
            modern && matches!(mapping.as_str(), Some("legacy" | "adaptive70-blue")),
            "invalid GLP outputMapping"
        );
    }
    if let Some(law) = base["space"].get("grainLaw") {
        ensure!(
            modern
                && matches!(
                    law.as_str(),
                    Some("midtone" | "reversal" | "negative" | "silver")
                ),
            "invalid GLP grainLaw"
        );
    }
    Ok(leaves)
}

struct Binding<'a> {
    path: &'a str,
    leaf: &'a Leaf,
    slope: f64,
}

struct Slider<'a> {
    min: f64,
    max: f64,
    default: f64,
    value: f64,
    bindings: Vec<Binding<'a>>,
}

fn sliders<'a>(
    definitions: &'a Value,
    values: &Value,
    leaves: &'a HashMap<String, Leaf>,
) -> Result<Vec<Slider<'a>>> {
    let values = values.as_object().context("expected GLP slider object")?;
    let mut keys = HashSet::new();
    let mut sliders = Vec::new();
    for s in array(definitions, 2..=3)? {
        let key = s["key"].as_str().context("missing GLP slider key")?;
        ensure!(
            s["name"].is_string()
                && keys.insert(key)
                && key.len() <= 48
                && key.starts_with(|c: char| c.is_ascii_alphabetic())
                && key
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-'),
            "invalid or duplicate GLP slider {key}"
        );
        let (min, max, default) = (
            number(&s["min"])?,
            number(&s["max"])?,
            number(&s["default"])?,
        );
        ensure!(
            min < max && (max - min).is_finite() && (min..=max).contains(&default),
            "invalid GLP slider range {key}"
        );
        let value = values
            .get(key)
            .map(number)
            .transpose()?
            .unwrap_or(default)
            .clamp(min, max);
        let mut bindings = Vec::new();
        let mut seen = HashSet::new();
        for b in array(&s["bindings"], 1..=6)? {
            let path = b["path"].as_str().context("missing GLP binding path")?;
            let leaf = leaves
                .get(path)
                .with_context(|| format!("unknown GLP binding {path}"))?;
            let slope = number(&b["slope"])?;
            ensure!(
                seen.insert(path)
                    && slope != 0.
                    && ((max - min) * slope).is_finite()
                    && leaf.base + (min - default) * slope != leaf.base + (max - default) * slope,
                "invalid or duplicate GLP binding {path}"
            );
            bindings.push(Binding { path, leaf, slope });
        }
        sliders.push(Slider {
            min,
            max,
            default,
            value,
            bindings,
        });
    }
    ensure!(
        values.keys().all(|k| keys.contains(k.as_str())),
        "unknown GLP slider"
    );
    Ok(sliders)
}

fn has_tint(q: &Value) -> bool {
    (0..3).any(|i| (0..2).any(|j| q["tints"][i][j].as_f64() != Some(0.)))
}

fn active(q: &Value, path: &str) -> bool {
    let mono = q["mono"] == true;
    let grain = q["space"]["grain"].as_f64() > Some(0.);
    if mono
        && (path.starts_with("space.tint.") || path.ends_with(".turn") || path.ends_with(".sat"))
    {
        return false;
    }
    match path {
        "tintFloor" => !mono && has_tint(q),
        "space.grainChroma" => !mono && grain,
        "space.haloHeadroom" | "space.haloPreCurve" => q["space"]["halo"].as_f64() > Some(0.),
        _ if path.starts_with("tone.channel") && path != "tone.channelMix" => {
            q["tone"]["channelMix"].as_f64() > Some(0.)
        }
        _ if path.starts_with("space.grainWeights.") => {
            !mono && grain && q["space"]["grainChroma"].as_f64() > Some(0.)
        }
        _ => true,
    }
}

fn apply_sliders(
    base: &Value,
    sliders: &[Slider],
    choose: impl Fn(usize, &Slider) -> f64,
) -> Result<Value> {
    let mut q = base.clone();
    for (i, s) in sliders.iter().enumerate() {
        let delta = choose(i, s) - s.default;
        for b in &s.bindings {
            let v = q
                .pointer_mut(&b.leaf.pointer)
                .context("invalid GLP binding")?;
            *v = Value::from(number(v)? + delta * b.slope);
        }
    }
    // Different sliders can target the same leaf. Check the combined value.
    for b in sliders.iter().flat_map(|s| &s.bindings) {
        let v = q.pointer(&b.leaf.pointer).and_then(Value::as_f64);
        ensure!(
            v.is_some_and(|x| b.leaf.range.contains(&x)),
            "GLP binding out of range: {}",
            b.path
        );
    }
    ensure!(
        number(&q["space"]["near"])? < number(&q["space"]["far"])?,
        "invalid GLP halo radii"
    );
    if q["mono"] == true {
        ensure!(
            number(&q["chroma"])? == 0. && !has_tint(&q),
            "invalid GLP mono color"
        );
        q["space"]["tint"] = json!([1, 1, 1]);
        q["space"]["grainChroma"] = json!(0);
    }
    Ok(q)
}

/// Resolve a standalone master. Clamp finite UI input to the slider limits,
/// but reject invalid definitions, including any invalid combination of extrema.
pub fn resolve(profile_json: &str, sliders_json: &str) -> Result<Value> {
    let mut profile: Value = serde_json::from_str(profile_json).context("reading GLP master")?;
    let values: Value = serde_json::from_str(sliders_json).context("reading GLP sliders")?;
    let modern = profile["version"] == "1.1.0";
    let id = profile["id"]
        .as_str()
        .and_then(|id| id.strip_prefix("gilt.originals."))
        .context("invalid GLP id")?;
    ensure!(
        (modern || profile["version"] == "1.0.0")
            && (profile["glpVersion"].is_null() || profile["glpVersion"] == profile["version"])
            && profile["space"] == "linear-srgb-d65"
            && profile["name"].is_string()
            && profile["revision"]
                .as_i64()
                .is_some_and(|n| (1..=i32::MAX as i64).contains(&n))
            && id.len() <= 64
            && id.starts_with(|c: char| c.is_ascii_alphanumeric())
            && id
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' || c == b'-'),
        "invalid GLP master header"
    );
    let mut base = profile["base"].take();
    let leaves = leaves(&base, modern)?;
    let sliders = sliders(&profile["sliders"], &values, &leaves)?;
    // Insert defaults only after resolving the allowed binding paths.
    let unit = json!([1, 1, 1]);
    let tone = base["tone"].as_object_mut().context("missing GLP tone")?;
    for key in ["channelContrast", "channelToe", "channelShoulder"] {
        tone.entry(key).or_insert_with(|| unit.clone());
    }
    tone.entry("channelMix").or_insert(json!(0));
    tone.entry("shoulderMode").or_insert(json!("legacy"));
    if base.get("tintFloor").is_none() {
        base["tintFloor"] = json!(0);
    }
    if base.get("paperNeutral").is_none() {
        base["paperNeutral"] = json!(false);
    }
    if base.get("outputMapping").is_none() {
        base["outputMapping"] = json!("legacy");
    }
    let space = base["space"].as_object_mut().context("missing GLP space")?;
    space.entry("grainLaw").or_insert(json!("midtone"));
    space.entry("grainWeights").or_insert(unit);
    for key in ["grainChroma", "haloHeadroom", "haloPreCurve"] {
        space.entry(key).or_insert(json!(0));
    }
    let initial = apply_sliders(&base, &sliders, |_, s| s.default)?;
    let mut inactive: HashSet<_> = sliders
        .iter()
        .flat_map(|s| &s.bindings)
        .map(|b| b.path)
        .filter(|p| !active(&initial, p))
        .collect();
    for bits in 0..(1 << sliders.len()) {
        let q = apply_sliders(&base, &sliders, |i, s| {
            if bits & (1 << i) == 0 { s.min } else { s.max }
        })?;
        inactive.retain(|p| !active(&q, p));
    }
    ensure!(inactive.is_empty(), "inactive GLP binding");
    apply_sliders(&base, &sliders, |_, s| s.value)
}

/// Resolved spatial uniforms in the same units and camelCase as GLPParameters.Space.
pub fn resolve_space(profile_json: &str, sliders_json: &str) -> Result<String> {
    Ok(resolve(profile_json, sliders_json)?["space"].to_string())
}

type Rgb = [f64; 3];

struct Curve {
    contrast: f64,
    toe: f64,
    shoulder: f64,
    norm: f64,
}

impl Curve {
    fn new(contrast: f64, toe: f64, shoulder: f64) -> Self {
        let norm = 0.18 / (contrast * (0.18 / toe).ln_1p()).exp_m1();
        Self {
            contrast,
            toe,
            shoulder,
            norm,
        }
    }

    fn map(&self, x: f64) -> f64 {
        let d = self.norm * (self.contrast * (x / self.toe).ln_1p()).exp_m1();
        d / (self.shoulder + d)
    }
}

struct Band {
    direction: [f64; 2],
    turn: [f64; 2],
    sat: f64,
    light: f64,
    focus: f64,
    soft2: f64,
}

enum ShoulderMode {
    Legacy,
    Paper(f64),
    DensityR7,
}

struct Grade {
    wb: Rgb,
    matrix: [Rgb; 3],
    curve: Curve,
    channels: [Curve; 3],
    mix: f64,
    black: f64,
    knee: f64,
    shoulder_mode: ShoulderMode,
    paper_neutral: bool,
    adaptive_70_blue: bool,
    chroma: f64,
    mono: bool,
    tints: [[f64; 2]; 3],
    tint_floor: f64,
    bands: Vec<Band>,
}

fn dot(a: Rgb, b: Rgb) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn ease(v: f64) -> f64 {
    let t = v.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn linear_from_lab(l: f64, a: f64, b: f64) -> Rgb {
    let lms = [
        l + (0.3963377774 * a + 0.2158037573 * b),
        l + (-0.1055613458 * a - 0.0638541728 * b),
        l + (-0.0894841775 * a - 1.2914855480 * b),
    ]
    .map(|x| x * x * x);
    [
        dot([4.0767416621, -3.3077115913, 0.2309699292], lms),
        dot([-1.2684380046, 2.6097574011, -0.3413193965], lms),
        dot([-0.0041960863, -0.7034186147, 1.7076147010], lms),
    ]
}

fn adaptive_print(l: f64, a: f64, b: f64, rgb: Rgb, base: Rgb, ratio: f64) -> Rgb {
    let weight = 0.84 * ease((ratio - 0.76) / 0.64);
    if weight <= 0. {
        return base;
    }
    let hard = rgb.map(|c| c.clamp(0., 1.));
    let mut projected = rgb;
    if rgb[0].min(rgb[1]).min(rgb[2]) < 0. || rgb[0].max(rgb[1]).max(rgb[2]) > 1. {
        let ld = l - 0.5;
        let e1 = 0.5 + ld.abs() + 0.05 * a.hypot(b);
        let l0 = 0.5 + ld / (e1 + (e1 * e1 - 2. * ld.abs()).max(0.).sqrt());
        let (mut low, mut high) = (0., 1.);
        for _ in 0..18 {
            let t = 0.5 * (low + high);
            let value = linear_from_lab(l0 + t * (l - l0), t * a, t * b);
            if value[0].min(value[1]).min(value[2]) >= 0.
                && value[0].max(value[1]).max(value[2]) <= 1.
            {
                low = t;
            } else {
                high = t;
            }
        }
        projected = linear_from_lab(l0 + low * (l - l0), low * a, low * b);
    }
    let mut result: Rgb = std::array::from_fn(|i| 0.70 * projected[i] + 0.30 * hard[i]);
    let blue = ease((hard[2] - hard[0].max(hard[1]) - 0.1) / 0.4);
    result[2] += 0.65 * blue * (hard[2] - result[2]).max(0.);
    result[2] -= 0.01 * blue * ease((result[2] - 0.90) / 0.10);
    std::array::from_fn(|i| base[i] + weight * (result[i] - base[i]))
}

impl Grade {
    fn new(q: &Value) -> Result<Self> {
        let t = &q["tone"];
        let knee = number(&t["knee"])?;
        let strength = (if knee < 0.85 { 5. } else { 30. }) * (0.85 - knee);
        let exposure = number(&q["ev"])?.exp2();
        let balance: Rgb = serde_json::from_value(q["balance"].clone())?;
        let contrast = number(&t["contrast"])?;
        let toe = number(&t["toe"])?;
        let shoulder = number(&t["shoulder"])?;
        let cc: Rgb = serde_json::from_value(t["channelContrast"].clone())?;
        let ct: Rgb = serde_json::from_value(t["channelToe"].clone())?;
        let cs: Rgb = serde_json::from_value(t["channelShoulder"].clone())?;
        let mut bands = Vec::new();
        for b in array(&q["bands"], 0..=16)? {
            let h = number(&b["center"])? * std::f64::consts::PI / 180.;
            let r = number(&b["turn"])? * std::f64::consts::PI / 180.;
            bands.push(Band {
                direction: [h.cos(), h.sin()],
                turn: [r.cos() - 1., r.sin()],
                sat: number(&b["sat"])?,
                light: number(&b["light"])?,
                focus: number(&b["focus"])?,
                soft2: number(&b["soft"])?.powi(2),
            });
        }
        Ok(Self {
            wb: balance.map(|x| x * exposure),
            matrix: serde_json::from_value(q["matrix"].clone())?,
            curve: Curve::new(contrast, toe, shoulder),
            channels: std::array::from_fn(|i| {
                Curve::new(contrast * cc[i], toe * ct[i], shoulder * cs[i])
            }),
            mix: number(&t["channelMix"])?,
            black: number(&t["black"])?,
            knee,
            shoulder_mode: match t["shoulderMode"].as_str() {
                Some("paper") => ShoulderMode::Paper(strength.clamp(-2.4, 0.95)),
                Some("densityR7") => ShoulderMode::DensityR7,
                _ => ShoulderMode::Legacy,
            },
            paper_neutral: q["paperNeutral"] == true,
            adaptive_70_blue: q["outputMapping"] == "adaptive70-blue",
            chroma: number(&q["chroma"])?,
            mono: q["mono"] == true,
            tints: serde_json::from_value(q["tints"].clone())?,
            tint_floor: number(&q["tintFloor"])?,
            bands,
        })
    }

    fn point(&self, x: Rgb) -> Rgb {
        let wb = std::array::from_fn(|i| self.wb[i] * x[i]);
        let v = self.matrix.map(|row| dot(row, wb).max(0.));
        let y = dot(v, [0.2126, 0.7152, 0.0722]);
        let scale = self.curve.map(y) / y.max(1e-8);
        let mut p = v.map(|c| c * scale);
        if self.mix > 0. {
            for i in 0..3 {
                p[i] = (1. - self.mix) * p[i] + self.mix * self.channels[i].map(v[i]);
            }
        }

        // Oklab hue bands. All weights use the original direction.
        let roots = [
            dot([0.4122214708, 0.5363325363, 0.0514459929], p).cbrt(),
            dot([0.2119034982, 0.6806995451, 0.1073969566], p).cbrt(),
            dot([0.0883024619, 0.2817188376, 0.6299787005], p).cbrt(),
        ];
        let l = dot([0.2104542553, 0.7936177850, -0.0040720468], roots);
        let a = dot([1.9779984951, -2.4285922050, 0.4505937099], roots);
        let b = dot([0.0259040371, 0.7827717662, -0.8086757660], roots);
        let c2 = a * a + b * b;
        let norm = (c2 + 1e-10).sqrt();
        let (mut cos, mut sin, mut chroma, mut lift) = (1., 0., self.chroma, 0.);
        for band in &self.bands {
            let t = ((a * band.direction[0] + b * band.direction[1]) / norm).clamp(-1., 1.);
            let w = c2 / (c2 + band.soft2) * (band.focus * (t - 1.)).exp();
            cos += w * band.turn[0];
            sin += w * band.turn[1];
            chroma += w * band.sat;
            lift += w * band.light;
        }
        let exposure_light = l;
        let density = matches!(self.shoulder_mode, ShoulderMode::DensityR7);
        if density && lift > 0. {
            let coverage = ease((norm / exposure_light.max(0.04) - 0.15) / 0.15);
            let limit = 0.60 + 0.25 * ease((norm - 0.11) / 0.06);
            lift *= (1. - limit * coverage)
                * ease((exposure_light - 0.025) / 0.17)
                * ease((1. - exposure_light) / 0.38);
        }
        let l = (exposure_light + lift).clamp(0., 1.);
        let chroma = chroma.clamp(0., 2.);
        let low = 1. - ease((l - 0.12) / 0.51);
        let high = ease((l - 0.55) / 0.42);
        let envelope =
            (1. - self.tint_floor) * (4. * l * (1. - l)) + self.tint_floor * ease(l / 0.04);
        let tint = |i: usize| {
            envelope
                * (low * self.tints[0][i]
                    + (1. - low - high) * self.tints[1][i]
                    + high * self.tints[2][i])
        };
        let (mut a, mut b) = if self.mono {
            (0., 0.)
        } else {
            (
                chroma * (cos * a - sin * b) + tint(0),
                chroma * (cos * b + sin * a) + tint(1),
            )
        };

        let mut m = self.black + (1. - self.black) * l;
        if density {
            let c = a.hypot(b);
            let toe = ease((m - 0.17) / 0.10) * (1. - ease((m - 0.31) / 0.13));
            m -= 0.029 * toe * (1. - 0.60 * ease((c - 0.012) / 0.032));
            let dye = ease((m - 0.14) / 0.10) * (1. - ease((m - 0.31) / 0.17));
            let dye_scale = 1. + 0.49 * dye * ease((c - 0.004) / 0.020) * (1. - ease((c - 0.09) / 0.10));
            a *= dye_scale;
            b *= dye_scale;
            let excess = (a.hypot(b) - 0.135).max(0.);
            let sat_scale = (0.135 + excess / (1. + excess / 0.060)) / (0.135 + excess);
            a *= sat_scale;
            b *= sat_scale;
            let turn = -0.075 * ease((norm - 0.10) / 0.07) * ease((a - 0.04) / 0.08);
            let (ct, st) = (turn.cos(), turn.sin());
            let (na, nb) = (ct * a - st * b, st * a + ct * b);
            a = na;
            b = nb;
            b -= 0.011
                * ease((exposure_light - 0.46) / 0.20)
                * (1. - ease((exposure_light - 0.755) / 0.14))
                * (1. - ease(norm / 0.095));
        }
        if self.paper_neutral {
            let c = a.hypot(b);
            let shadow = (1. - ease((m - 0.16) / 0.16)) * (1. - ease((c - 0.006) / 0.028));
            let white = ease((m - 0.61) / 0.29) * (1. - ease((c - 0.024) / 0.075));
            let k = (1. - 0.89 * shadow) * (1. - 0.68 * white);
            a *= k;
            b *= k;
        }
        let e = (m - self.knee).max(0.);
        let h = 1. - self.knee;
        let shoulder = match self.shoulder_mode {
            ShoulderMode::Paper(strength) => {
                let u = (e / h).min(1.);
                let shoulder = (m + strength * u * u * (1. - m)).clamp(0., 1.);
                let white = 1. - shoulder;
                let k = white / (white * white + 0.18 * (a * a + b * b) + 1e-12).sqrt();
                a *= k;
                b *= k;
                shoulder
            }
            ShoulderMode::DensityR7 => {
                let diffuse = 0.050 * (ease((m - 0.65) / 0.18) - ease((m - 0.83) / 0.14));
                m - e + e * h / (h + e) - diffuse
            }
            ShoulderMode::Legacy => m - e + e * h / (h + e),
        };
        let n = shoulder * shoulder * shoulder;
        let rgb = linear_from_lab(shoulder, a, b);
        let excursion = [rgb[0] - n, rgb[1] - n, rgb[2] - n];
        let [r, g, bl] = excursion;
        let ratio = (r.max(g).max(bl) / (1. - n).max(1e-7)).max(-r.min(g).min(bl) / n.max(1e-7));
        let z = (ratio - 0.72).max(0.);
        let factor = 1. - z * z / ((0.28 + z) * ratio.max(1e-7));
        let base = excursion.map(|c| n + c * factor);
        let result = if self.adaptive_70_blue {
            adaptive_print(shoulder, a, b, rgb, base, ratio)
        } else {
            base
        };
        result.map(|c| {
            let v = c.clamp(0., 1.);
            if v <= 0.0031308 {
                12.92 * v
            } else {
                1.055 * v.powf(1. / 2.4) - 0.055
            }
        })
    }
}

// The half crate can use an intermediate f32 on x86 or truncate mantissa
// bits on the software path. Check the midpoint in f64 for portable ties.
fn half_bits(x: f64) -> u16 {
    let half = Float16::from_f64(x);
    let bits = half.to_bits();
    let center = half.to_f64();
    if x == center {
        return bits;
    }
    let next = if x > center { bits + 1 } else { bits - 1 };
    let other = Float16::from_bits(next).to_f64();
    let delta = (x - center).abs() - (x - other).abs();
    if delta > 0. || (delta == 0. && bits & 1 != 0) {
        next
    } else {
        bits
    }
}

/// Compile 33³ tightly packed little-endian RGBA16F texels. R varies
/// fastest. Input nodes are linear sRGB D65, outputs are sRGB encoded.
pub fn compile_lut(profile_json: &str, sliders_json: &str) -> Result<Vec<u8>> {
    let grade = Grade::new(&resolve(profile_json, sliders_json)?)?;
    let nodes: [f64; EDGE] = std::array::from_fn(|i| {
        let x = ((i as f64 / 32.) * 5f64.ln()).exp_m1() / 2.;
        x * x
    });
    let mut out = vec![0u8; LUT_BYTES];
    out.par_chunks_exact_mut(EDGE * 8)
        .enumerate()
        .for_each(|(row, dst)| {
            let (g, b) = (nodes[row % EDGE], nodes[row / EDGE]);
            for (r, texel) in nodes.iter().zip(dst.chunks_exact_mut(8)) {
                let rgb = grade.point([*r, g, b]);
                for (c, bytes) in rgb.into_iter().zip(texel.chunks_exact_mut(2)) {
                    bytes.copy_from_slice(&half_bits(c).to_le_bytes());
                }
                texel[6..].copy_from_slice(&0x3c00u16.to_le_bytes());
            }
        });
    Ok(out)
}

#[cfg(test)]
mod tests;
