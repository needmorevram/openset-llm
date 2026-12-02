#!/bin/sh
# Apply this repo's Inkling 2 changes to an upstream llama.cpp checkout at ENGINE_SHA (engine.sh). Idempotent: the
# checkout's tracked files are reset first.
#   sh engines/inkling2/apply.sh <llama.cpp checkout>
# 1. kernels/*  -> ggml/src/ggml-cpu/
# 2. patches/0*.patch, in order:
#    0001 op profile (GGML_OP_PROFILE=1; kernels/op-profile.h)
#    0002 unary ops on fewer rows than threads are split by elements (decoding; bit-identical)
#    0003 the Inkling 2 loop controller as one node while decoding (GGML_INK2_FUSE=0: off; kernels/ink2-fuse.inc)
#    0004 one-token matmuls with a private activation per thread, rows placed on the thread's NUMA node
#         (GGML_DECODE_MM=0 / GGML_DECODE_MM_PLACE=0: off; kernels/decode-mm.inc)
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
