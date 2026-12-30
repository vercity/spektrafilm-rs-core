use super::*;
use std::{fs, path::PathBuf, time::Instant};

#[test]
fn bundled_masters() -> Result<()> {
    let root = std::env::var_os("GILT_GLP_RESOURCES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/ougu/Documents/Gilt/ios/SpektraCamera/Resources"));
    if !root.is_dir() && std::env::var_os("GILT_GLP_RESOURCES").is_none() {
        return Ok(());
    }
    let mut worst = 0;
    for (pack, count) in [("Natural400", 2), ("Authentic", 5), ("Originals", 8)] {
        for slot in 1..=count {
            let dir = root.join(format!("{pack}/profiles/{slot:02}"));
            let profile = fs::read_to_string(dir.join("profile.json"))?;
            let master = fs::read(dir.join("look.rgba16f"))?;
            let start = Instant::now();
            let lut = compile_lut(&profile, "{}").with_context(|| format!("{pack}/{slot:02}"))?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(master.len(), LUT_BYTES);
            assert_eq!(lut.len(), 287496);
            let mut max_ulp = 0;
            let mut changed = 0;
            for (a, b) in lut.chunks_exact(2).zip(master.chunks_exact(2)) {
                let diff =
                    u16::from_le_bytes([a[0], a[1]]).abs_diff(u16::from_le_bytes([b[0], b[1]]));
                max_ulp = max_ulp.max(diff);
                changed += usize::from(diff != 0);
            }
            println!(
                "{pack}/{slot:02} {max_ulp} half-ULP, {changed} differing components, {ms:.3} ms"
            );
            worst = worst.max(max_ulp);
        }
    }
    assert!(worst <= 1, "worst error {worst} half-ULP");
    Ok(())
}

fn master() -> Value {
    json!({
        "version":"1.0.0","id":"gilt.originals.test","revision":1,"name":"Test","space":"linear-srgb-d65",
        "base":{
            "ev":0,"chroma":1,"balance":[1,1,1],"matrix":[[1,0,0],[0,1,0],[0,0,1]],
            "tints":[[0,0],[0,0],[0,0]],"bands":[],"mono":false,
            "tone":{"black":0.05,"contrast":1.2,"shoulder":0.7,"toe":0.02,"knee":0.85},
            "space":{"halo":0.1,"threshold":1,"near":3,"far":12,"soft":0.2,"radius":4,
                     "grain":0.05,"size":1,"tint":[1,0.8,0.5]}
        },
        "sliders":[
            {"key":"temp","name":"冷暖调","min":0,"max":100,"default":50,"bindings":[
                {"path":"balance.0","slope":0.002},{"path":"balance.2","slope":-0.002}]},
            {"key":"contrast","name":"对比度","min":0,"max":100,"default":50,"bindings":[
                {"path":"tone.contrast","slope":0.005}]},
            {"key":"highlight","name":"高光柔和","min":0,"max":100,"default":50,"bindings":[
                {"path":"tone.knee","slope":-0.001},{"path":"tone.shoulder","slope":0.002}]}
        ]
    })
}

#[test]
fn defaults_clamping_and_channel_curves() -> Result<()> {
    let mut profile = master();
    let legacy = profile.to_string();
    let defaults = resolve(&legacy, "{}")?;
    assert_eq!(defaults["tone"]["channelToe"], json!([1, 1, 1]));
    assert_eq!(defaults["tone"]["shoulderMode"], "legacy");
    assert_eq!(defaults["space"]["grainLaw"], "midtone");
    let sliders = r#"{"temp":999,"contrast":-10,"highlight":75}"#;
    let q = resolve(&legacy, sliders)?;
    assert_eq!(q["balance"], json!([1.1, 1, 0.9]));
    assert_eq!(q["tone"]["contrast"], 0.95);
    assert_eq!(q["tone"]["knee"], 0.825);
    assert_eq!(q["tone"]["shoulder"], 0.75);
    let changed = compile_lut(&legacy, sliders)?;
    assert_ne!(changed, compile_lut(&legacy, "{}")?);
    profile["version"] = json!("1.1.0");
    profile["base"]["tone"]["shoulderMode"] = json!("paper");
    let paper = compile_lut(&profile.to_string(), sliders)?;
    assert_ne!(changed, paper);
    profile["base"]["tone"]["channelMix"] = json!(0.8);
    profile["base"]["tone"]["channelShoulder"] = json!([1, 1.5, 1]);
    assert_ne!(paper, compile_lut(&profile.to_string(), sliders)?);
    profile["base"]["tone"]["shoulderMode"] = json!("densityR7");
    let density = compile_lut(&profile.to_string(), sliders)?;
    assert_ne!(paper, density);
    profile["base"]["paperNeutral"] = json!(true);
    let neutral = compile_lut(&profile.to_string(), sliders)?;
    assert_ne!(density, neutral);
    profile["base"]["outputMapping"] = json!("adaptive70-blue");
    let adaptive = compile_lut(&profile.to_string(), sliders)?;
    assert_ne!(neutral, adaptive);
    Ok(())
}

#[test]
fn spatial_controls_and_monochrome() -> Result<()> {
    let mut profile = master();
    profile["version"] = json!("1.1.0");
    profile["base"]["mono"] = json!(true);
    profile["base"]["chroma"] = json!(0);
    profile["base"]["space"]["grainChroma"] = json!(0.2);
    profile["base"]["space"]["grainLaw"] = json!("silver");
    profile["sliders"][0]["key"] = json!("soft");
    profile["sliders"][0]["bindings"] = json!([
        {"path":"space.soft","slope":0.002},{"path":"space.radius","slope":0.04}]);
    let master = profile.to_string();
    let sliders = r#"{"soft":100}"#;
    let space: Value = serde_json::from_str(&resolve_space(&master, sliders)?)?;
    assert_eq!(space["tint"], json!([1, 1, 1]));
    assert_eq!(space["grainChroma"], 0);
    assert_eq!(space["grainLaw"], "silver");
    assert_eq!(space["radius"], 6.);
    assert!((number(&space["soft"])? - 0.3).abs() < 1e-12);
    let lut = compile_lut(&master, sliders)?;
    assert_eq!(lut, compile_lut(&master, "{}")?);
    for pixel in lut.chunks_exact(8) {
        assert_eq!(pixel[0..2], pixel[2..4]);
        assert_eq!(pixel[2..4], pixel[4..6]);
        assert_eq!(pixel[6..8], [0, 0x3c]);
    }
    Ok(())
}

#[test]
fn rejects_invalid_json_bindings_and_inactive_controls() {
    for invalid in [
        "{",
        "[]",
        "true",
        "null",
        r#"{"unknown":1}"#,
        r#"{"temp":false}"#,
        r#"{"temp":1e999}"#,
    ] {
        assert!(compile_lut(&master().to_string(), invalid).is_err());
        assert!(resolve_space(invalid, "{}").is_err());
    }
    for (pointer, value) in [
        ("/version", json!("1.2.0")),
        ("/space", json!("srgb")),
        ("/base/balance", json!([1, 1])),
        ("/base/tone/toe", Value::Null),
        ("/base/tone/contrast", json!(2.1)),
        ("/base/space/near", json!(12)),
        ("/base/mono", json!(true)),
        ("/sliders/0/min", json!(55)),
        ("/sliders/1/key", json!("temp")),
        ("/sliders/0/bindings/0/path", json!("balance.3")),
        ("/sliders/0/bindings/0/path", json!("balance.2")),
        ("/sliders/0/bindings/0/slope", json!(0)),
        ("/sliders/0/bindings/0/slope", json!(0.03)),
    ] {
        let mut p = master();
        *p.pointer_mut(pointer).unwrap() = value;
        assert!(resolve(&p.to_string(), "{}").is_err(), "{pointer}");
    }
    let mut p = master();
    p["base"]["tone"]["channelMix"] = json!(0);
    assert!(resolve(&p.to_string(), "{}").is_err());
    p["version"] = json!("1.1.0");
    p["base"]["tone"]["channelToe"] = Value::Null;
    assert!(resolve(&p.to_string(), "{}").is_err());
    p["base"]["tone"]["channelToe"] = json!([1, 1, 1]);
    p["sliders"][0]["bindings"][0]["path"] = json!("tone.channelToe.0");
    assert!(resolve(&p.to_string(), "{}").is_err());
    p["base"]["tone"]["channelMix"] = json!(0.5);
    assert!(resolve(&p.to_string(), "{}").is_ok());
}

#[test]
fn exact_binary64_rounding_including_subnormals() {
    for bits in 0..0x3c00 {
        let lo = Float16::from_bits(bits).to_f64();
        let hi = Float16::from_bits(bits + 1).to_f64();
        let mid = (lo + hi) * 0.5;
        assert_eq!(half_bits(f64::from_bits(mid.to_bits() - 1)), bits);
        assert_eq!(half_bits(mid), bits + (bits & 1));
        assert_eq!(half_bits(f64::from_bits(mid.to_bits() + 1)), bits + 1);
    }
}
