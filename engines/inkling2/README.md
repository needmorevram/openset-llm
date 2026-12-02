# Inkling 2 Mini on the CPU (work in progress)

The goal: Thinking Machines' Inkling 2 Mini (26B, 128 experts, 8 active) at 20 tokens per second on a CPU-only
machine. The first machine is a dual-socket Intel Xeon Gold 6152 (Skylake-SP: AVX-512 without VNNI, 2 × 22 cores,
2 NUMA nodes). Every number below was measured on that one machine on 2026-12-02.

```sh
./install.sh --model inkling2-mini     # builds the engine, downloads the model (17.6 GB); needs 24 GB of RAM
./serve --model inkling2-mini          # http://127.0.0.1:8080, 64k context
```

`--model-file PATH` uses a GGUF already on disk instead of downloading it (it is linked, not copied). It must be the
current file: Inkling 2 Mini GGUFs made before 2026-11-21 name the architecture `inkling2` and count 48 layers instead
of 24, and the engine does not load them. Their weights are the same: all 732 tensors of the old Unsloth
`UD-Q4_K_XL` file are byte-identical to the current one, some under new names.

## The engine

Upstream llama.cpp (ggml-org) at the commit in `engine.sh`, with this directory's patches and kernels on top
(`apply.sh` lists them). Not PrismML's fork, which the Bonsai engine is built on: the fork predates Inkling 2, and none of the Bonsai
patches apply to this model (its weights are NVFP4 experts and Q8_0 attention, not ternary).

## How far 20 tok/s is

Decoding reads every weight it uses once per token, so the memory bandwidth sets a ceiling:

| | |
|---|---|
| weights read per token | 4.12 GB: 1.78 GB attention (Q8_0), 1.85 GB of the 8 experts in each layer pass (NVFP4), 0.49 GB output head (Q8_0) |
| layer passes per token | 48: 24 layers stored, layers 6–17 run three times |
| read bandwidth, one socket | 62 GB/s (a plain OpenMP read loop) |
| read bandwidth, both sockets, each reading its own memory | 110 GB/s |
| ceiling, one socket / both sockets | 15 / 26.7 tok/s |

So 20 tok/s takes about 75 % of both sockets' bandwidth, with the weights split between the two NUMA nodes, or
speculative decoding (a DSpark drafter exists for this model), or both.

## Step 1: stock upstream, compared with the build people use today

Unsloth's llama.cpp build (b12588) is the usual way to run this model on a CPU. One socket, 11 threads:

| | this engine (upstream `51b2562cd`) | Unsloth b12588 |
|---|---|---|
| decode, llama-bench tg32, 2 runs | **7.58–7.62 tok/s** | 7.25–7.32 tok/s |
| greedy tokens, 6 prompts × 64 | 3 prompts identical to Unsloth's; the other 3 part at a near-tie (top-2 logprob gap 0.017–0.10) | — |
| perplexity, 10 × 512 tokens of this repo's README, CHANGELOG and the GPL-3 text | 4.3149 ± 0.19 | 4.2983 ± 0.19 |

Measure with the weights in the same socket's memory as the threads: `numactl --cpunodebind=1 --membind=1
llama-bench -lm none ...`. With the default memory-mapped load, the weights stay in the page cache wherever the file
was first read, and `--membind` does not move them: the same command measured 5.90 tok/s with the file cached on the
other socket.

With identical weights, the 0.39 % perplexity gap comes from upstream's changes to the Inkling 2 graph after that
build (#32855, #32940, #32948, #33186: the same maths in a different order of operations). Neither side is a known
ground truth; this engine's stock build is the reference every later change is checked against.

## Step 2: where one token's time goes

`GGML_OP_PROFILE=1` (patch 0001, `kernels/op-profile.h`) times every node of the CPU graph on thread 0, compute and
the barrier after it, and prints a table at exit. Socket 1, 11 threads, llama-bench tg32 (7.59 tok/s, 130.8 ms per
token, 128.6 ms of it in nodes):

| what | ms per token | weights read per token | read rate |
|---|---|---|---|
| Q8_0 matrices: attention (Q, K, V, output, gate, relative) and the output head, 289 calls | 45.8 | 1.86 GB | 41 GB/s |
| NVFP4 experts: gate+up and down, 8 of 128 per layer pass | 42.5 | 1.58 GB | 36–38 GB/s |
| F32 matrices: the loop controllers and the depth mixes, 576 calls | 10.7 | 0.23 GB | 22 GB/s |
| unary ops (tanh, sigmoid, ...), 385 calls at 27 µs each | 10.3 | | |
| Q8_0 experts (the 4 layers the file keeps at 8 bits) | 5.0 | 0.27 GB | 54 GB/s |
| about 4,000 other small nodes (add, norm, concat, copies, attention, ...), each with a barrier | ~13 | | |

At one socket's 62 GB/s the weights alone take 64 ms. The rest is the matmul kernels reading at 22–41 GB/s instead
of ~60, and ~34 ms of small ops.

## Step 3: kernels and small ops, one change at a time

Each change is checked against the stock build (patch 0001 only) on 6 prompts × 48–96 greedy tokens: every token and
every top-2 logprob must be bit-equal. Speed: llama-bench tg32, socket 1, 11 threads, `-lm none`, stock and patched
runs alternated.

| change | decode tok/s | output |
|---|---|---|
| stock upstream | 7.57–7.61 | — |
| 0002: unary ops (tanh, sigmoid) on fewer rows than threads are split by elements, so all threads work (the unary rows of the profile: 10.3 → 3.2 ms) | **7.91–7.92** | bit-identical |
| 0003: the loop controller (12 nodes: concat, RMS norm, three F32 matmuls, tanh, mul, sub, add) as one node with 3 barriers instead of 12 | **8.05–8.07** (7.95–7.96 with `GGML_INK2_FUSE=0`) | bit-identical |
| 0004: one-token matmuls quantize the activation into a buffer of each thread's own and split the rows evenly by thread (no shared buffer, no shared chunk counter, one barrier less) | **9.21–9.26** (8.00 with `GGML_DECODE_MM=0`) | bit-identical |

Why 0004 matters: upstream quantizes each matmul's activation into the shared work buffer, every thread a slice,
then every thread reads all of it for every weight row. A graph of nothing but one-token Q8_0 matmuls (2304 → 3072)
read its weights at 46.6 GB/s on one socket (11 threads) and 44.8 GB/s on two (22 threads); with the activation
quantized beforehand, 55.8 and 98.3 GB/s.

## Both sockets

With 0004 each thread computes the same rows of a matrix every time, and moves those rows' pages to its own NUMA node
the first time (`GGML_DECODE_MM_PLACE`, default on). Number the threads socket by socket and each socket reads its
own part of every matrix:

```sh
OMP_PLACES="$(python3 -c "print(','.join(['{%d}'%c for c in range(0,22,2)] + ['{%d}'%c for c in range(1,22,2)]))")" \
OMP_PROC_BIND=close llama-bench -m model.gguf -lm none -t 22 -p 0 -n 128 -r 6
```

(this machine: even CPUs are socket 0, odd ones socket 1, 0–43 the first hyperthread of each core). The first
repetitions move pages and are slower; then 10.6–10.9 tok/s (22 threads), against 11.5 with the pages interleaved
between the sockets and no placement, and 9.2 on one socket. The output is bit-identical to the stock build (6 prompts
× 128 greedy tokens).

Where a token's time goes on two sockets (98.9 ms; profile after 100 graphs): NVFP4 experts 27.7 ms (56.8 GB/s), small
ops 24.7 ms (each barrier now spans both sockets: about 5.8 µs per node), Q8_0 attention matrices 15.8 ms (86.7 GB/s),
the fused controllers 10.7 ms, F32/BF16 matrices 9.8 ms, the output head 4.2 ms (117 GB/s), Q8_0 experts 3.7 ms.

Tried and dropped, because they did not help on this CPU:

- AVX-512 versions of the Q8_0 and NVFP4 dot products (bit-identical to upstream's): no faster than upstream's AVX2 code,
  which already reads at 58–61 GB/s (Q8_0) and 47 GB/s (NVFP4) in a loop of its own with 11 threads, one per core;
  AVX-512 lowers this CPU's clock. A repacked Q8_0 layout gained 4 %.
- Runs of small nodes on one thread with one barrier per run: +0.7 % at best on one socket, slower with longer
  runs; on two sockets +4–10 %, not kept yet.
- 2 MB pages for the weights (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`): 1–2 % slower.
- DSpark speculative decoding (upstream's `--spec-type draft-dspark`, the drafter in the same Hugging Face repo, 7 tokens
  ahead), 6 prompts × 128 greedy tokens: 1.34× on code, 0.43–0.99× on the rest, 0.74× overall. Checking 8 drafted
  tokens makes each of them choose its own 8 experts per layer, so a step reads about 50 of the 128 experts instead
  of 8: about three times the bytes of a plain step.

Where the time is now (steady-state profile, the first graph left out; 121.6 ms in nodes per token): NVFP4 experts
43.1 ms at 36.5 GB/s, Q8_0 attention matrices 38.7 ms at 35.4 GB/s, small ops 13.2 ms, the output head 8.3 ms at
59.2 GB/s, F32/BF16 matrices 6.7 ms, the fused controllers 6.5 ms, Q8_0 experts 5.0 ms. The attention matmuls carry
about 50 µs of fixed cost each (288 per token); in a graph of nothing but matmuls the same ggml code carries 14–30 µs.

What upstream runs on this CPU: Q8_0 and NVFP4 matrices go through 256-bit (AVX2) dot products, one weight row and
one token at a time, with no repacked layout (upstream repacks Q8_0 for ARM only).

## Next

1. Kernels for this CPU: NVFP4 experts and Q8_0 matrices with AVX-512 (no VNNI), and fewer, fused small ops.
2. Both sockets: each weight matrix split between the two NUMA nodes, each socket's threads on its own half.
3. DSpark speculative decoding on the CPU, if 20 tok/s still needs it.
