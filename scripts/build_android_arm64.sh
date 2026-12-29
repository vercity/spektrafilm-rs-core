#!/usr/bin/env bash
# Build the API 34 shared object, then check the exact binary to be packaged.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/Volumes/OuGuMore/Gilt-builds/cargo-target}"
# Reuse a pre-populated external Cargo home when available.
if [[ -z "${CARGO_HOME:-}" && -d "$CARGO_TARGET_DIR/cargo-home/registry" ]]; then
    export CARGO_HOME="$CARGO_TARGET_DIR/cargo-home"
fi
export TMPDIR="$CARGO_TARGET_DIR/tmp"
mkdir -p "$TMPDIR"
ndk="${ANDROID_NDK_HOME:-/Volumes/OuGuMore/android-dev/android-sdk/ndk/27.1.12297006}"
bin="$ndk/toolchains/llvm/prebuilt/darwin-x86_64/bin"
target=aarch64-linux-android
export CC_aarch64_linux_android="$bin/${target}34-clang"
export AR_aarch64_linux_android="$bin/llvm-ar"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
readelf="$bin/llvm-readelf"
for tool in "$CC_aarch64_linux_android" "$AR_aarch64_linux_android" "$readelf" "$bin/llvm-strip"; do
    [[ -x "$tool" ]] || { echo "Missing NDK tool $tool" >&2; exit 1; }
done

export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-z,max-page-size=16384"
cargo build --locked --release --target "$target" -p spektrafilm-android
so="$CARGO_TARGET_DIR/$target/release/libspektrafilm_android.so"
# Preserve the unstripped binary for native debugging and Cargo freshness.
dist="$CARGO_TARGET_DIR/$target/release/arm64-v8a"
mkdir -p "$dist"
"$bin/llvm-strip" --strip-unneeded -o "$dist/${so##*/}" "$so"

verify_elf() {
    local library=$1 header segments dynamic symbols deps name
    echo "$library ($(wc -c < "$library" | tr -d ' ') bytes)"
    header=$("$readelf" -h "$library")
    segments=$("$readelf" -lW "$library")
    dynamic=$("$readelf" -dW "$library")
    symbols=$("$readelf" --dyn-syms -W "$library")
    echo "$header" | grep -E 'Class:.*ELF64'
    echo "$header" | grep -E 'Type:.*DYN'
    echo "$header" | grep -E 'Machine:.*AArch64'
    echo "$segments" | awk '
        $1 == "LOAD" {
            print
            n++
            if ($NF != "0x4000") bad=1
        }
        END { if (!n || bad) { print "Invalid LOAD alignment" > "/dev/stderr"; exit 1 } }
    '
    deps=$(echo "$dynamic" | awk '/\(NEEDED\)/ {print $NF}')
    [[ -n "$deps" ]] || { echo "Missing dynamic dependencies" >&2; exit 1; }
    echo "$dynamic" | grep '(NEEDED)'
    for name in $deps; do
        case "$name" in
            '[libc.so]'|'[libm.so]'|'[libdl.so]'|'[liblog.so]'|'[libandroid.so]') ;;
            *) echo "Unexpected DT_NEEDED $name" >&2; exit 1 ;;
        esac
    done
    for name in HasLensCalibration PlanMemory PlanTiffMemory RenderFilmFile RenderTrialFile RenderExportFile WritePhotoFile ReleaseCaches CompileGlpLut ResolveGlpSpace; do
        echo "$symbols" | awk -v sym="Java_com_gilt_engine_SpektraNative_native$name" '
            $4 == "FUNC" && $5 == "GLOBAL" && $6 == "DEFAULT" && $7 != "UND" && $8 == sym { print; found++ }
            END { if (found != 1) { print "Missing or duplicate JNI export " sym > "/dev/stderr"; exit 1 } }
        '
    done
}
verify_elf "$so"
verify_elf "$dist/${so##*/}"
