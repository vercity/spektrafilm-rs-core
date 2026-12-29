# Gilt Android native engine

Run `scripts/build_android_arm64.sh` from the repository root on macOS. Install
the Rust `aarch64-linux-android` target and Android NDK 27.1.12297006. The script
uses the API 34 Clang driver, checks the ELF headers, dependencies and eight
JNI exports, and leaves both binaries under
`$CARGO_TARGET_DIR/aarch64-linux-android/release`.

* Keep `libspektrafilm_android.so` for symbolization.
* Copy `arm64-v8a/libspektrafilm_android.so` to the app's
  `src/main/jniLibs/arm64-v8a/`. Package alignment in a future APK or AAB
  needs a separate check.
* Use [SpektraNative.kt](kotlin/com/gilt/engine/SpektraNative.kt) under the
  declared package. Keep the class and native method names through R8.
* The default target directory is `/Volumes/OuGuMore/Gilt-builds/cargo-target`.
  Set `ANDROID_NDK_HOME` to override the NDK location. An explicit `CARGO_HOME`
  takes precedence over a populated `$CARGO_TARGET_DIR/cargo-home`.
  With a populated cache, set `CARGO_NET_OFFLINE=true` for offline builds.

## Per-photo contract

Run on a worker thread. Resolve a content URI to a readable file before
calling the bridge. Pass the extracted engine data directory, an existing
app-private scratch directory and a remaining memory budget in bytes. Each
v2 checkpoint over 32 MiB uses an immediately unlinked file. Allow free
space for multiple concurrent checkpoints. A trial may reuse one anonymous
density mapping. Call `nativeReleaseCaches` when the OS requests memory.

Before decoding, plan route 3 at sensor resolution for native RAW. Then
check the full job's `required` estimate, using the TIFF planner only for
TIFF routes 0 through 2. A render checks `remaining` after framing. Pass a
conservative estimate of headroom at that point, excluding the resident
input and any concurrent jobs. A budget equal to the estimate fails. Zero
means no headroom. A successful plan alone does not reserve memory.
A standalone `nativeWritePhotoFile` needs its own preflight (route 2).

A successful render returns the actual output dimensions and a nullable
meter reading. Preserve the reading to replay exposure. Status 3 includes
the working dimensions, remaining bytes, supplied budget, flags and FFT
bytes. On failure, discard the destination. The engine does not publish a
pending density plane after an unsuccessful write.

## DngCreator compatibility audit

This is a source audit of the native CPU path with the locked `rawler 0.7.2`.
It does not establish parity with a particular camera or Android ISP.

| DNG field | Current behavior |
| --- | --- |
| OpcodeList2 | Rawler copies the tag when carrying DNG metadata. Neither the decoder nor the development steps execute GainMap or FixVignetteRadial. Optional Lensfun correction runs separately on the developed image. |
| ActiveArea, DefaultCropOrigin and DefaultCropSize | Rawler parses the default crop relative to the active area. Gilt disables CropDefault. Bayer demosaicing uses the active rectangle, falling back to the sensor. Linear input from the DNG decoder is cropped separately. EXIF orientation and the mobile framing controls still apply. |
| ColorMatrix1 and ColorMatrix2 | Rawler indexes matrices by CalibrationIlluminant, defaulting to D65 for absent or unknown illuminants. Gilt selects D65, otherwise the smallest illuminant code, and retains that matrix alone. There is no dual-illuminant interpolation. |
| ForwardMatrix1 and ForwardMatrix2 | Metadata copy only. Neither matrix participates in the camera-to-working-space conversion. |
| AsShotNeutral | Rawler takes the reciprocals of the first three channels. If absent, it may derive gains from AsShotWhiteXY and a D65 matrix. Gilt normalizes valid positive as-shot gains to a minimum of one. Invalid gains fall back to daylight coefficients. |

Relevant locations are [raw.rs](../spektrafilm-io/src/raw.rs)
(`decode_with_options` and `white_balance_coefficients`) and Rawler's
`src/decoders/dng.rs` (`make_camera`, `get_wb`, `get_crop`,
`get_color_matrix` and the IFD copy logic) and `src/imgop/develop.rs`
(`develop_intermediate`). For camera validation, compare flat fields,
border framing and a gray chart under two illuminants before changing
the shared RAW math.
