use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/metal.m");
    let target = env::var("TARGET").unwrap();
    let arch = if target.starts_with("aarch64") {
        "arm64"
    } else {
        "x86_64"
    };
    let (sdk, platform) = if target.ends_with("apple-darwin") {
        ("macosx", "macos12.0")
    } else if target.ends_with("apple-ios-sim") || target == "x86_64-apple-ios" {
        ("iphonesimulator", "ios17.0-simulator")
    } else if target.ends_with("apple-ios") {
        ("iphoneos", "ios17.0")
    } else {
        return;
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let sdk_path = Command::new("xcrun")
        .args(["--sdk", sdk, "--show-sdk-path"])
        .output()
        .unwrap();
    assert!(sdk_path.status.success());
    let root = String::from_utf8(sdk_path.stdout).unwrap();
    assert!(
        Command::new("xcrun")
            .args([
                "--sdk",
                sdk,
                "clang",
                "-isysroot",
                root.trim(),
                "-target",
                &format!("{arch}-apple-{platform}"),
                "-fobjc-arc",
                "-fobjc-arc-exceptions",
                "-O3",
                "-c",
                "src/metal.m",
                "-o"
            ])
            .arg(out.join("metal.o"))
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("xcrun")
            .args(["ar", "crs"])
            .arg(out.join("libgiltmetal.a"))
            .arg(out.join("metal.o"))
            .status()
            .unwrap()
            .success()
    );
    // Rust's host test harness links with -nodefaultlibs. Supply the clang
    // availability builtin required by @available, without bundling compiler-rt
    // in the static archive consumed by Xcode or the release probes.
    if sdk == "macosx" {
        let runtime = Command::new("xcrun")
            .args(["--sdk", sdk, "clang", "--print-file-name=libclang_rt.osx.a"])
            .output()
            .unwrap();
        assert!(runtime.status.success());
        println!(
            "cargo:rustc-link-arg={}",
            String::from_utf8(runtime.stdout).unwrap().trim()
        );
    }
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=giltmetal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=objc");
}
