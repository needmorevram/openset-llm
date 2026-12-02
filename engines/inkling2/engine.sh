# engines/inkling2/engine.sh: what `install.sh --model inkling2-mini` builds and downloads, and what `serve --model
# inkling2-mini` runs. Sourced by both scripts.
#
# The engine is upstream llama.cpp (ggml-org) at a pinned commit, not PrismML's fork: the fork predates Inkling 2
# (upstream added it on 2026-11-15, #32217), and none of this repo's Bonsai patches apply to it. This directory's own
# patches (apply.sh) are applied on top.
ENGINE_NAME=inkling2-mini
ENGINE_URL=https://github.com/ggml-org/llama.cpp
ENGINE_SHA=51b2562cd0db941d14dd58b39ccdd84c3ecd1086   # master of 2026-12-02: Inkling 2, its DSpark drafter, NVFP4 on CPU
MODEL_REPO=unsloth/Inkling-2-Mini-GGUF
MODEL_FILE=Inkling-2-Mini-UD-Q4_K_XL.gguf             # 17.6 GB: NVFP4 experts, Q8_0 attention and output head
MODEL_ARCH=inkling2_loop                              # upstream reads the looped layers this way since #32704
MODEL_ARCH_HINT="Inkling 2 Mini files made before 2026-11-21 say inkling2 (and 48 layers) and do not load in this engine; run without --model-file to download the current one."
MODEL_MIN_RAM_KB=24000000                             # the server holds ~20 GB at 64k context
MODEL_MIN_DISK_GB=20                                  # the model, plus the build
MODEL_CTX=65536                                       # serve's default context
