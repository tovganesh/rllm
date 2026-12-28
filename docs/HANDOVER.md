# Handover: continuing on an x86-64 Windows machine

Status as of 2026-12-19 (main at PR #48; PR #49 open). This note is for whoever continues the work on x86-64 Windows, with a focus on CPU performance. It covers:
- what exists and how the work has been run;
- what to check first on the new machine;
- the open x86 items, most promising first.

## 1. Where the project stands

- **Models:** LLaMA, Qwen2/2.5, Qwen3 (dense) and Gemma 3 (text) GGUF chat models, plus BERT embedding models. All are checked against llama.cpp for perplexity, greedy output and embeddings. See [README](../README.md#-project-status).
- **Weight formats:** F32, F16, BF16 (converted to F32), Q8_0, Q4_0, Q4_1, Q5_0 (expanded to Q8_0), Q5_1, Q4_K, Q5_K and Q6_K.
- **Backends:**
  - CPU: NEON / SDOT / i8mm on `aarch64`; AVX2, AVX-VNNI and AVX-512 VNNI on x86_64.
  - Metal: Apple GPU.
  - CUDA: none.
- **Apple M4:** most of the tuning since PR #38 happened here. CPU and Metal are at parity with llama.cpp or ahead in most tables ([BENCHMARKS](BENCHMARKS.md)).
- **x86_64:** PRs #33–#37 added the x86 kernels, measured only on GitHub's 4-vCPU Linux runners. Llama-3.2-1B prompts run at 1.05–1.38x of llama.cpp and decode at 0.78–1.08x. SmolLM2-135M prompts run at 0.61–1.08x and decode at 0.69–1.02x. On Windows rllm builds and passes the unit tests (first checked 2026-12-25 on an Intel i9-13900H, now also in CI). The SmolLM2 and Llama-3.2-1B tests pass there too; the Qwen, Gemma and embedding model tests have not been run. With 6 threads on its P-cores, 1B prompts run at 0.68–0.90x of llama.cpp and decode at 0.66–0.86x; SmolLM2-135M at 0.38–0.56x.

Recent PRs, for context: #45 native Q5_K, #46 i8mm K-quant prompts, #47 native Q4_1 / Q5_1, #48 short-batch Q4_1 / Q5_1 GEMM, #49 Q5_1 decode. All of these are ARM / Metal work.

## 2. How the work has been run

- **One PR per step.** Branch off `main` and don't stack PRs. They are squash-merged, so keep each PR focused.
- **CI:** `.github/workflows/ci.yml` runs:
  - `cargo fmt --check`;
  - `cargo clippy --all-targets -D warnings` and the tests on macOS arm64 (Metal tests included), Linux x86_64, Linux arm64 and Windows x86_64;
  - `cargo check` on the MSRV, Rust 1.89.

  CI pins Rust 1.99.1 (1.100 adds lints). `rustfmt.toml` sets `max_width = 120`. Report a PR as ready only once CI is green.
- **Performance claims use interleaved A/B runs.** Build the base and the new binary, then alternate them for 2–3 rounds on the same machine. Absolute numbers drift with thermals and background load; interleaving cancels most of that. `scripts/ab_bench.py base_rllm new_rllm model.gguf ...` does this, with `--base-env K=V` / `--new-env K=V` to compare kernel switches in one binary. For a kernel experiment, first write an ignored micro-benchmark next to the kernel. For example, `qx1::tests::qx1_gemm_bench` runs with `cargo test --release -p rllm-backend-cpu --lib qx1_gemm_bench -- --ignored --nocapture`.
- **Kernel changes are mutation-tested.** After the tests pass, deliberately break each new piece (a shift, a lane, an offset, a table index) and confirm a test fails, then restore it. Random-block tests that cover every bit pattern catch far more than tests on quantized smooth data.
- **Perplexity:**
  - Command: `rllm perplexity --model m.gguf --file text.txt --ctx 128`. The usual text is README.md + docs/ARCHITECTURE.md concatenated.
  - On Windows, give the text file LF line endings. With CRLF, llama.cpp and rllm differ by about 1%.
  - A change to integer kernels that keeps the arithmetic exact should give a bit-identical perplexity.
  - Changing how activations are rounded (for example Q8_K vs Q8_0) moves it by about 0.1–0.2%. That is noise, not a bug.
- **Keep model files out of git.** `models/` and `*.gguf` are git-ignored.

## 3. First steps on the Windows machine

1. **Toolchain:** install the Visual Studio Build Tools (C++ workload), then `rustup` with the `x86_64-pc-windows-msvc` host. Run `rustup toolchain install 1.99.1 1.89` to match CI.
2. **Build and test:** `cargo build --release`, then `cargo test --workspace`. Both work without code changes (`ring` needs the MSVC toolchain).
3. **Platform-specific code** to know about:
   - `rllm-server/src/lib.rs`: SIGTERM handling is `cfg(unix)`. Ctrl-C still works.
   - `rllm-backend-cpu/src/threads.rs`: performance-core detection exists for macOS and Windows. Elsewhere, and on CPUs whose cores are all alike, the default thread count is `available_parallelism()`, which counts all logical processors. See item 2 in section 5.
   - Metal and Accelerate code is `cfg(target_os = "macos")` and does not build on Windows. With no vendor BLAS, quantized and F16 weights use the integer kernels at every batch size, and F32 weights use the portable GEMM.
4. **CI:** the `windows-x86_64` job in `ci.yml` runs clippy and the tests on `windows-latest`.
5. **Scripts:**
   - `scripts/*.py` are Python 3 and run on Windows.
   - The CI workflow snippets are bash. Use Git Bash, or WSL2 for a Linux setup identical to CI's.
   - WSL2 also gives you `perf`. On native Windows, profile with Intel VTune, AMD uProf or Windows Performance Recorder.
6. **llama.cpp for comparison:**
   - Get it from the official Windows release zips (`llama-bench.exe`, `llama-quantize.exe`, `llama-perplexity.exe`), or build tag `b12359` (the one CI uses) with CMake and `GGML_NATIVE=ON`.
   - Run `scripts/bench_vs_llamacpp.py --device cpu --threads N <models>` with `LLAMA_BENCH` pointing at `llama-bench`.
   - CI runs this on every push to a `perf/x86*` branch via `.github/workflows/bench-x86.yml`. That run also does a same-VM A/B against `main`, and VNNI vs AVX2 when the runner has AVX-512.

### Models

Tests that need a model skip themselves when it is missing. These are the downloaded originals, about 3.7 GB in total:

| file in `models/` | source (huggingface.co/…) |
| --- | --- |
| `SmolLM2-135M-Instruct-Q8_0.gguf` | `bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf` |
| `Llama-3.2-1B-Instruct-Q8_0.gguf` | `bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf` |
| `Qwen2.5-0.5B-Instruct-Q8_0.gguf` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf` |
| `Qwen3-0.6B-Q8_0.gguf` | `Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf` |
| `gemma-3-1b-it-Q8_0.gguf` | `ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q8_0.gguf` |
| `stories15M-q8_0.gguf` | `ggml-org/models/resolve/main/tinyllamas/stories15M-q8_0.gguf` |
| `bge-small-en-v1.5-q8_0.gguf` | `CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q8_0.gguf` |
| `all-MiniLM-L6-v2-Q8_0.gguf` | `second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/all-MiniLM-L6-v2-Q8_0.gguf` |

You make other formats from the Q8_0 files yourself. This takes seconds and needs no download:

```
llama-quantize --allow-requantize models/Llama-3.2-1B-Instruct-Q8_0.gguf models/Llama-3.2-1B-Instruct-Q4_K_M.requant.gguf Q4_K_M
```

The benchmark tables use `Q4_0`, `Q4_K_M` (and `Q5_K_M`, `Q4_1`, `Q5_1`, `F16`) copies of SmolLM2-135M and Llama-3.2-1B, named `<model>-<TYPE>.requant.gguf`. Delete them when done; they are easy to recreate.

## 4. The x86 CPU code

Everything is in `crates/rllm-backend-cpu/src/`.

| file | what it holds |
| --- | --- |
| `backend.rs` | `pack_weight` chooses each weight's layout at load. On x86 with AVX2, every block format becomes 8-row interleaved tiles (`DType::*x8`), Q5_0 as Q8_0. `linear` then picks the kernel path per batch size. |
| `ops/tiles.rs` | Packing and unpacking of the 8-row tiles, and `linear` over them. |
| `ops/x86.rs` | AVX2 / FMA / F16C kernels: the tile kernels (8 weight rows × up to 4 activation rows, broadcast 4-byte activation chunks), int8 dots, F16 weights, F16 KV attention, F32 dots, and the Q8 and Q8_K activation quantizers. The CPU detection (`has_avx2()`, `has_vnni()`, `has_avx_vnni()`, the 512-bit selection) and `tile_isa()`, which picks the tile kernels, live here. |
| `ops/x86_vnni.rs` | VNNI (`vpdpbusd`) tile kernels: 256-bit, with one body compiled for AVX-512VL and for AVX-VNNI (`*_vex`), and 512-bit `*_z` (weights permuted once at load). 512-bit is used only on AMD family ≥ 0x1A (Zen 5); it was slower on Zen 4 and Intel 6975P. |
| `ops/qdot.rs` | Activation quantization (Q8 / Q8_K) and `linear_quantized` dispatch for the non-tiled formats. |
| `ops/kdot.rs` | K-quant dot products (NEON and AVX2). |
| `ops/qx1.rs`, `ops/kmm.rs`, `ops/repack.rs` | ARM-only kernels (Q4_1 / Q5_1, the i8mm K-quant GEMM, repacked Q4_0). On x86 only their scalar fallbacks build. |
| `ops/paged_attn.rs`, `ops/f16w.rs` | Attention and F16-weight kernels (with the x86 paths in `x86.rs`). |
| `threads.rs`, `pool.rs` | Thread counts, the spinning decode pool (`RLLM_SPIN_US`), and `run_large`, an all-core Rayon pool for big GEMMs. |

Runtime switches (environment variables):
- `RLLM_NO_VNNI`: force the AVX2 tile kernels (turns off AVX-VNNI and AVX-512 VNNI).
- `RLLM_VNNI256` / `RLLM_VNNI512`: force 256- or 512-bit AVX-512 VNNI.
- `RLLM_SPIN_US`: how long decode workers spin before sleeping.
- `RLLM_TASK_BYTES`: work per task (default 128 KiB of weights).
- `RAYON_NUM_THREADS` or `--threads`: thread count.
- `RLLM_NO_I8MM`: ARM only.

## 5. Open x86 items, most promising first

1. **Activation quantization.** The Q8 quantizer (`quantize_q8_0` in `x86.rs`) is now AVX2 and about 6x faster, which roughly doubled SmolLM2 Q8_0 / Q4_0 prompts (see [BENCHMARKS](BENCHMARKS.md)). The K-quant one (`quantize_q8_k`) is AVX2 too: 5.7x faster, and 1B K-quant prompts gained 21–31%. Still open: both run on one thread. Native x86 tiles for Q5_K, Q4_1 and Q5_1 are done.
2. **Thread count on hybrid and SMT CPUs: done for Intel hybrid CPUs on Windows** (decode +45% to +106% on an i9-13900H; see [BENCHMARKS](BENCHMARKS.md)). Still open: hybrid CPUs on Linux (`/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus`), CPUs with SMT but one core type, which still decode on every logical processor, and the 1–5% that 1B prompts lost.
3. **AVX-VNNI for client CPUs: kernels done** (`*_vex` in `x86_vnni.rs`; micro-benchmarks in [BENCHMARKS](BENCHMARKS.md)). On an i9-13900H they make 1B prompts 9–24% faster and leave decode unchanged. Still open: the single-row integer dots in `kdot.rs` / `qdot.rs` (used when a matrix has no tile layout), which are still AVX2.
4. **Small models (SmolLM2-135M).** Prompts run at 0.61–1.08x of llama.cpp and decode at 0.69–1.02x. The matrices are small (576-wide), so threads idle at the synchronisation points (about 25% spin in `perf`). Options: fewer threads for small matrices, fusing more work per synchronisation, or larger tasks.
5. **Llama-1B decode on AVX-512 machines** runs at 0.78–1.05x. Profile it first; with ARM's #49 in mind, check unpacking cost against memory bandwidth.
6. **AMX (Intel Sapphire Rapids and later Xeons).** llama.cpp uses AMX for Q8_0 / Q4_0 prompts there; on those runners its Q8_0 / Q4_0 prompt speed is about 3x its own Q4_K_M speed. This only matters for server CPUs.
7. **Fresh memory for every buffer: done** (`rllm-core/src/buffer_pool.rs`; 1B prompts +17–26% and SmolLM2 prompts +35–59% on Windows, see [BENCHMARKS](BENCHMARKS.md)). Only tensors are covered: the quantized activations and other scratch `Vec`s are still allocated anew. In the profile that led here, running the tile products on all 20 threads, moving every step to one pool, fusing Q/K/V and gate/up for long prompts, and quantizing activations on several threads gave no reliable gain.

## 6. Gotchas learned the hard way

- **GitHub's x86 runners differ.** Their CPUs vary between runs (AMD EPYC 7763 / 9V74, Intel Xeon 6973P / 6975P). Compare only within one run: CI's A/B step builds `main` on the same VM for this reason. Some runners hide AVX-512.
- **Windows throttles background programs** in its "best power efficiency" mode, by 3–5x. rllm opts out at startup, but builds from before that change do not, so a comparison against one can be wrong. If an old build is suddenly 3x slower, this is why.
- **A flaky test:** `test_metrics_endpoint_reports_activity` (`rllm-server`) fails about 1 run in 200. It samples from a tiny random model at the default temperature and sometimes draws the end token early.
- **Rosetta on a Mac has no AVX2**, so it can't verify the x86 kernels. On the Windows machine you can finally run them locally.
- **Accelerate is part of every macOS number.** Batched F32 work there uses Accelerate (the Apple matrix units), so macOS prompt numbers do not transfer to x86. Without a vendor BLAS, the integer kernels handle all batch sizes for quantized and F16 weights.
- **Perplexity shifts of about 0.1–0.2%** can come from activation rounding flips (a 1e-7 output change moves short-context perplexity). Use bit-identical results as the standard for exact-arithmetic refactors.
- **512-bit kernels:** the AVX-512 gating is per CPU family for a reason. Measure 256-bit against 512-bit on each new CPU with `RLLM_VNNI256` / `RLLM_VNNI512` before changing the defaults.
