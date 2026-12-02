#!/bin/sh
# Apply this repo's Inkling 2 changes to an upstream llama.cpp checkout at ENGINE_SHA (engine.sh). Idempotent: the
# checkout's tracked files are reset first.
#   sh engines/inkling2/apply.sh <llama.cpp checkout>
# 1. kernels/*  -> ggml/src/ggml-cpu/   (none yet)
# 2. patches/0*.patch, in order          (none yet: the engine is stock upstream llama.cpp)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?usage: apply.sh <llama.cpp checkout>}
git -C "$src" checkout -q -- .
for k in "$here"/kernels/*; do
  [ -e "$k" ] || continue
  cp "$k" "$src/ggml/src/ggml-cpu/"
done
for p in "$here"/patches/0*.patch; do
  [ -e "$p" ] || continue
  git -C "$src" apply "$p"
  echo "applied: $(basename "$p")"
done
