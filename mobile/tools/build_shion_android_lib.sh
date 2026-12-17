#!/usr/bin/env bash
# Build the model kernel (no third-party runtime) for the application package.
set -euo pipefail
mobile="$(cd "$(dirname "$0")/.." && pwd)"
ndk="${1:-${ANDROID_NDK_HOME:-${ANDROIDNDK:-}}}"
test -n "$ndk" || { echo "Indique le dossier NDK Android." >&2; exit 2; }
cc="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang"
test -x "$cc"
out="$mobile/shion_android_libs"
mkdir -p "$out"
"$cc" -std=c11 -O3 -fPIC -shared -fno-math-errno -Wl,-z,max-page-size=16384 \
    -Wl,-soname,libshion_mobile.so -Wl,-z,relro,-z,now -Wl,-z,defs \
    "$mobile/uvi_mobile/shion_inference.c" -lm -o "$out/libshion_mobile.so.tmp"
mv "$out/libshion_mobile.so.tmp" "$out/libshion_mobile.so"
printf '%s\n' "$out/libshion_mobile.so"
