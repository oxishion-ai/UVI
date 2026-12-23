#!/usr/bin/env bash
# No network, model, or server. Caller supplies pinned upstream source/lib.
set -euo pipefail
test "$#" -eq 2
source_dir="$(realpath "$1")"
lib="$(realpath "$2")"
root="$(cd "$(dirname "$0")/.." && pwd)"
test "$(git -C "$source_dir" rev-parse HEAD)" = 3f463db4e79139350ce5ab235de63bcc4bb5efdd
test -z "$(git -C "$source_dir" status --porcelain --untracked-files=all)"
(
  cd "$lib"
  printf '%s\n' \
   '47512d6215329b1123a056326d4c70c4a6a1c1f1aba7237fda2eea0d5ac68ab5  libllama.so.1.2.0' \
   'd051ce86bf94bfdf922292bf30de04009ed58831f9efb9413dcdcfb57f0c4d2c  libggml-base.so.1.3.0' | sha256sum -c
)
grammar="$root/shion_data/grammars/def_while_indented.gbnf"
echo "3baa9e18c7cd4bf00f54eed22894165be44567c865dee5900f9de3cb461aecc1  $grammar" | sha256sum -c
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
c++ -std=c++17 -O2 -I"$source_dir/include" -I"$source_dir/ggml/include" -I"$source_dir/src" \
 "$root/tests/native/def_while_token_mask.cpp" -L"$lib" -Wl,-rpath,"$lib" \
 -lllama -lggml-base -o "$tmp/token-mask"
"$tmp/token-mask" "$grammar"
