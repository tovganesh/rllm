# `rllm` Benchmarks

> [!IMPORTANT]
> **Previously published end-to-end numbers have been withdrawn.** They were measured on synthetic (constant) weights, with no prompt prefill and with correctness bugs in the decode path that have since been fixed. They do not describe the behaviour of a real model and should not be cited.
>
> Real-model measurements now start in section 1; the synthetic `bench` command is described in section 2.

---

## 1. Real-model measurements

### Correctness

Checked against llama.cpp on SmolLM2-135M-Instruct (`crates/rllm-models/tests/real_model.rs`):

| Check | Result |
| :--- | :--- |
| Tokenizer vs `llama-tokenize` (23 cases) | identical |
| Greedy decode vs `llama-completion -ngl 0` (Q8_0, 4 prompts × 32 tokens) | identical |
| Perplexity vs `llama-perplexity -ngl 0` (LICENSE text, 16 × 128-token chunks) | F16 −0.00%, Q8_0 +0.35%, Q4_0 −0.59%, Q4_K_M +0.22%, Q5_K_M +0.09% |
| Teacher-forced: llama.cpp's greedy tokens vs rllm's argmax, all formats | every token is rllm's argmax or within 0.25 (8/16-bit) / 0.5 (4/5-bit) logits |

Exact token parity across engines is only expected where both use the same arithmetic. llama.cpp quantizes activations to Q8 for decode and small batches but uses F32 BLAS for batches of 32+ tokens, and its Metal backend never quantizes activations; rllm follows the CPU behaviour. Near-tied tokens can flip between these paths, so perplexity is the primary cross-engine check.

### Qwen2.5 and Qwen3 (`qwen2` / `qwen3` architectures)

Checked against llama.cpp on Qwen2.5-0.5B-Instruct and Qwen3-0.6B, both Q8_0 from Qwen's GGUF repositories (`other_architectures_match_llama_cpp` in `crates/rllm-models/tests/real_model.rs`, `other_architectures_match_llama_cpp_metal` in `crates/rllm-backend-metal/tests/real_model_metal.rs`):

| Check | Qwen2.5-0.5B | Qwen3-0.6B |
| :--- | :--- | :--- |
| Tokenizer vs `llama-tokenize` (23 cases) | identical | identical |
| Chat template vs llama-server `/apply-template` | identical | identical |
| Perplexity, CPU (LICENSE, 16 × 128) | −0.57% (M4), +0.09% (x86 AVX2 via Rosetta) | −0.15% (M4), +0.22% (x86) |
| Perplexity, Metal | −0.00% | +0.02% |
| Greedy, Metal (4 prompts × 32 tokens) | identical | identical |
| Greedy, CPU: largest gap between llama.cpp's token and rllm's argmax | 0.00 logits (M4), 0.04 (x86) | 0.05 (M4), 0.09 (x86) |

Qwen3-0.6B has several continuations within 0.1 logits of each other (llama.cpp's own CPU and Metal backends pick different tokens on two of the four prompts), so its CPU greedy check is teacher-forced rather than exact.

Throughput on the M4 (`bench_vs_llamacpp.py --reps 5`, 4 CPU threads):

| model | device | test | llama.cpp t/s | rllm t/s | rllm / llama.cpp |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct-Q8_0 | cpu | pp128 | 1,005 | 1,212 | 1.21x |
| Qwen2.5-0.5B-Instruct-Q8_0 | cpu | pp512 | 817 | 1,205 | 1.47x |
| Qwen2.5-0.5B-Instruct-Q8_0 | cpu | tg128 | 129 | 127 | 0.99x |
| Qwen3-0.6B-Q8_0 | cpu | pp128 | 720 | 705 | 0.98x |
| Qwen3-0.6B-Q8_0 | cpu | pp512 | 459 | 716 | 1.56x |
| Qwen3-0.6B-Q8_0 | cpu | tg128 | 102 | 130 | 1.27x |
| Qwen2.5-0.5B-Instruct-Q8_0 | metal | pp128 | 3,718 | 3,742 | 1.01x |
| Qwen2.5-0.5B-Instruct-Q8_0 | metal | pp512 | 4,021 | 4,093 | 1.02x |
| Qwen2.5-0.5B-Instruct-Q8_0 | metal | tg128 | 157 | 156 | 0.99x |
| Qwen3-0.6B-Q8_0 | metal | pp128 | 2,868 | 2,938 | 1.02x |
| Qwen3-0.6B-Q8_0 | metal | pp512 | 3,010 | 3,031 | 1.01x |
| Qwen3-0.6B-Q8_0 | metal | tg128 | 128 | 130 | 1.02x |

The Qwen3 Metal prompt rows are after PR #41. Before it, Qwen3 on Metal ran at 0.97x (pp128) and 0.88x (pp512). Its 128-wide heads made the prefill attention kernel about 2.5 times slower per FLOP than with 64-wide heads, for two reasons. Each simdgroup kept 16 Q fragments and 16 output fragments in registers, which limited how many threads were in flight. Each threadgroup also used 23 KB of threadgroup memory. The kernel now reads Q fragments from device memory as it needs them, stages K and then V through one shared buffer, and writes its output one 8×8 fragment at a time instead of through a 16 KB staging area (15 KB in all at 128 wide). Interleaved A/B on the M4, Metal:

| model | test | before t/s | after t/s | change | llama.cpp t/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B-Q8_0 | pp128 | 2,789 | 2,938 | +5.4% | 2,868 |
| Qwen3-0.6B-Q8_0 | pp512 | 2,628 | 3,031 | +15.3% | 3,010 |
| Qwen3-0.6B-Q8_0 | pp512 @ d2048 | 1,063 | 1,882 | +77% | 1,888 |
| Llama-3.2-1B-Instruct-Q8_0 (64-wide heads) | pp512 | 1,603 | 1,603 | 0.0% | 1,646 |
| Llama-3.2-1B-Instruct-Q8_0 | pp512 @ d2048 | 1,355 | 1,353 | −0.2% | 1,379 |
| Qwen2.5-0.5B-Instruct-Q8_0 | pp512 | 4,082 | 4,090 | +0.2% | — |
| SmolLM2-135M-Instruct-Q8_0 | pp512 | 11,650 | 11,623 | −0.2% | — |

### Gemma 3 (`gemma3` architecture)

Checked on gemma-3-1b-it Q8_0 (`gemma3_matches_references` in `crates/rllm-models/tests/real_model.rs`):

| Check | M4 | x86 AVX2 (Rosetta) |
| :--- | :--- | :--- |
| Tokenizer (SentencePiece, 262k vocab) vs `llama-tokenize`, 27 cases | identical | not run (target-independent code) |
| Chat template vs llama-server `/apply-template` | identical | identical |
| Perplexity, ctx 512 (window never truncates) vs `llama-perplexity` | +0.02% | −0.57% |
| Perplexity, ctx 1024 (window truncates every scored token) vs `scripts/gemma3_reference.py` | −0.03% | +0.11% |
| Greedy: largest gap to the closer of llama.cpp's CPU / Metal completions | 0.00 logits | 0.30 |

At ctx 1024 llama.cpp's perplexity (14.015) is 2.4% above the independent NumPy reference (13.681, chunk 2: 17.50 vs 16.73), while rllm gives 13.677. llama.cpp agrees with both at sliding windows ≤ 384 and ≥ 640 (overridden with `--override-kv gemma3.attention.sliding_window=int:N`) but not between 448 and 513, so its drift is specific to windows near half the context. llama.cpp's own CPU and Metal backends disagree on two of the four greedy prompts (near-ties 0.3–0.5 logits apart), hence the two-backend greedy check.

Throughput on the M4 CPU (`bench_vs_llamacpp.py --reps 3`, 4 threads):

| model | device | test | llama.cpp t/s | rllm t/s | rllm / llama.cpp |
| --- | --- | --- | ---: | ---: | ---: |
| gemma-3-1b-it-Q8_0 | cpu | pp128 | 536 | 586 | 1.09x |
| gemma-3-1b-it-Q8_0 | cpu | pp512 | 479 | 604 | 1.26x |
| gemma-3-1b-it-Q8_0 | cpu | tg128 | 65 | 76 | 1.16x |

On Metal (`gemma3_matches_references_metal` in `crates/rllm-backend-metal/tests/real_model_metal.rs`), perplexity is 14.8835 at ctx 512 (+0.01% vs llama.cpp) and 13.6810 at ctx 1024 (0.00% vs the NumPy reference), and the four greedy completions are identical to llama.cpp's Metal backend. Throughput on the M4 GPU (`bench_vs_llamacpp.py --device metal`; the `@ d2048` rows with 2,048 tokens already in the cache, from `llama-bench -d` / `rllm bench --depth`):

| model | device | test | llama.cpp t/s | rllm t/s | rllm / llama.cpp |
| --- | --- | --- | ---: | ---: | ---: |
| gemma-3-1b-it-Q8_0 | metal | pp128 | 1,949 | 1,924 | 0.99x |
| gemma-3-1b-it-Q8_0 | metal | pp512 | 2,148 | 2,122 | 0.99x |
| gemma-3-1b-it-Q8_0 | metal | tg128 | 83 | 82 | 0.99x |
| gemma-3-1b-it-Q8_0 | metal | pp512 @ d2048 | 2,034 | 1,985 | 0.98x |
| gemma-3-1b-it-Q8_0 | metal | tg128 @ d2048 | 82 | 79 | 0.96x |

The prompt rows are after PR #44, which reworked the prefill attention kernel for 256-wide heads. In #43 each 256-wide head ran as two threadgroups, each computing half of the output columns and recomputing all the scores. Now one threadgroup of eight simdgroups (4 row groups × 2 column halves) computes each score once, split over the head dimensions, and stages K and V once. Attention time per Gemma pass (M4, measured by skipping the kernel):

| | 512 tokens | 512 tokens @ d2048 |
| --- | ---: | ---: |
| #43 (two threadgroups, recomputed scores) | 17.2 ms | 45.0 ms |
| #44 (one threadgroup, shared scores) | 9.4 ms | 24.2 ms |

Before the change, an ablation at 512 tokens attributed 7.3 ms to the score products, 2.8 ms to P×V and 6.0 ms to K/V loads. Padding the staged rows against bank conflicts saved 2%. The same two-part layout for 64- and 128-wide heads was 0–2% slower, so those keep one part. Interleaved A/B against #43: Gemma pp512 +3.4%, pp512 @ d2048 +8.1%; Qwen3, Qwen2.5, Llama 3.2 1B and SmolLM2 within ±1% (including at d2048). Decode uses the split-K matrix-vector kernel (`mvs_q8_0`) on tall matrices with 1024- to 2047-wide rows (Gemma's 13,824 x 1,152 gate/up, the LM heads), which took Gemma decode from 79 to 82 t/s and Qwen3-0.6B from 126 to 133 t/s.

### Native Q5_K (Llama-3.2-1B Q5_K_M, Apple M4)

Q5_K weights run natively since PR #45; before, the loader converted them to Q8_0 (911 MB file vs 1,321 MB for Q8_0, so ~30% less weight memory and decode traffic). `Llama-3.2-1B-Instruct-Q5_K_M.requant` was made from the Q8_0 file with `llama-quantize --allow-requantize` (Q5_K for every linear layer but half of `attn_v` / `ffn_down` and the embeddings, which are Q6_K). Against llama.cpp (`bench_vs_llamacpp.py`, CPU with `--threads 4`):

| model | device | test | llama.cpp t/s | rllm t/s | rllm / llama.cpp |
| --- | --- | --- | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct-Q5_K_M.requant | cpu | pp128 | 257 | 369 | 1.44x |
| Llama-3.2-1B-Instruct-Q5_K_M.requant | cpu | pp512 | 229 | 511 | 2.23x |
| Llama-3.2-1B-Instruct-Q5_K_M.requant | cpu | tg128 | 69 | 73 | 1.05x |
| Llama-3.2-1B-Instruct-Q5_K_M.requant | metal | pp128 | 1,424 | 1,460 | 1.02x |
| Llama-3.2-1B-Instruct-Q5_K_M.requant | metal | pp512 | 1,474 | 1,528 | 1.04x |
| Llama-3.2-1B-Instruct-Q5_K_M.requant | metal | tg128 | 97 | 98 | 1.01x |

Against the previous Q8_0 conversion (same file, interleaved runs, default threads): decode +24% on Metal (79 -> 98 tok/s) and +26% on CPU (74 -> 94 tok/s). Metal prompts are -3% at 128-512 tokens (+1% at 16). CPU prompts are -3% at 512 tokens but -29% at 128 and -37% at 64: Q8_0 batches use i8mm `SMMLA`, the K-quants use `SDOT` (the same gap Q4_K_M has). Perplexity of SmolLM2-135M Q5_K_M (where only `ffn_down` is Q5_K; 576-wide rows fall back to Q5_1, still converted to Q8_0): CPU -0.04% vs llama.cpp (-0.05% before), Metal +0.17% (+0.22% before).

### Native Q4_1 / Q5_1 (Llama-3.2-1B, Apple M4)

Since PR #47, Q4_1 and Q5_1 weights (value `d·q + m`) stay as stored; before, the loader requantized them to Q8_0. Q5_1 is what Q5_K_M files use for rows that are not whole 256-value super-blocks (SmolLM2's and Qwen2.5-0.5B's 576- and 896-wide layers). The weights are 37% (Q4_1) and 28% (Q5_1) smaller than the Q8_0 copies, and the conversion error is gone. `Llama-3.2-1B-Instruct-Q4_1.requant` / `Q5_1.requant` were made from the Q8_0 file with `llama-quantize --allow-requantize`.

- **CPU** (`ops/qx1.rs`): activations are quantized to Q8 with block sums, so the offset costs one multiply-add per block: `d_a·(d_w·Σq·a + m_w·Σa)`. Decode uses a two-block SDOT kernel that scales by `[d_w, m_w]·[d_a, d_a·Σa]` in one multiply. Q5_1's fifth bits are spread with one `TBL` and a bit test; llama.cpp's 256-entry table was 5% slower. Batches use i8mm `SMMLA`. Each 4-row weight group is unpacked once per task into a thread-local buffer, and the offset is added per tile from packed `d·Σa` lanes. On x86_64 with AVX2 the weights are requantized to Q8_0 tiles, as before.
- **Metal:**
  - `mv_q4_1` / `mv_q5_1` follow `mv_q4_0`'s layout.
  - `mvm` (2–8 rows) gets the per-block activation sums from one extra MMA of a constant fragment (1, or 16 for the pre-divided high-nibble steps) with the activations.
  - The GEMM tiles and the embedding read the weights through `load8` / `load16`. These unpack four values per word with one `uchar4` conversion and spread Q5_1's bits with a multiply (`h · 0x00204081`).

Interleaved A/B against the Q8_0 conversion (default threads):

| | Q4_1 | Q5_1 |
| --- | ---: | ---: |
| CPU decode | 71–74 → 99–102 (+38%) | 73–75 → 86–88 (+17%) |
| CPU pp16 / pp64 / pp128 / pp512 | −5% / −9% / −8% / −3% | −13% / −10% / −10% / −1% |
| Metal decode | 79 → 108 (+36%) | 79 → 95 (+20%) |
| Metal pp8 / pp128 / pp512 | +30% / 0% / 0% | +21% / −1% / −1% |

Against llama.cpp (`bench_vs_llamacpp.py`): CPU decode 1.30x (Q4_1) and 1.32x (Q5_1), pp128 1.32x / 1.25x, pp512 1.08x / 1.12x. Metal decode 0.99x / 1.03x, prompts 0.95–0.96x (Q4_1) and 1.02–1.03x (Q5_1). Before this PR, Metal decode was 0.73x / 0.85x.

The CPU prompt cost comes from the i8mm tile. Unlike Q8_0's, it adds the offset per block (two more multiply-adds per tile and block) and unpacks the nibbles. On SmolLM2-135M, which is compute-bound, the extra work also shows in decode: Q5_K_M (mostly Q5_1) is 6% slower than the Q8_0 conversion (415 → 390 tok/s) and Q5_1 5%; Q4_1 is 3% faster. Perplexity on SmolLM2-135M (128-token chunks of the README and architecture notes):

| | llama.cpp | rllm CPU before → after | rllm Metal before → after |
| --- | ---: | ---: | ---: |
| Q4_1 | 63.163 | 63.477 (+0.50%) → 63.159 (−0.01%) | 63.369 (+0.33%) → 63.104 (−0.09%) |
| Q5_1 | 54.238 | 54.213 (−0.05%) → 54.241 (+0.01%) | 54.215 (−0.04%) → 54.196 (−0.08%) |

Tests: the CPU kernels (decode, multi-row and i8mm) against a scalar reference on random blocks (every bit pattern), a backend `linear` test through `pack_weight` (the x86 requantization included) against a dense reference, and Metal against the CPU for Q4_1 and Q5_1 models, including 2–32-token batches against token-by-token decode. All 16 mutations of the offsets, fifth bits, scale lanes and operand order failed the tests.

#### Short batches (PR #48)

Batches of up to 8 rows make one pass over the activations, so the i8mm GEMM now unpacks each 4-row weight group straight into registers instead of through the per-thread buffer. The unpacking is also cheaper. The nibble bytes of two rows are interleaved before the nibbles are split, which saves four zips per block. `Q5_1` values are stored as `q − 16`: one `SLI` puts the inverted fifth bit's mask above each nibble, replacing an `AND` and an `ORR`, and the offset becomes `m + 16·d`. Micro-benchmark (`qx1::tests::qx1_gemm_bench`, 2048×2048 + 8192×2048 + 2048×8192, all cores, 8 rows): Q4_1 880 → 720 µs and Q5_1 1,000 → 860 µs; the Q8_0 GEMM takes 650 µs.

Interleaved A/B against main (default threads, 2–3 rounds each):

| model | pp2 | pp4 | pp8 | pp16–pp128 |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B Q4_1 | 125 → 153 (+22%) | 202 → 266 (+32%) | 322 → 349 (+8%) | unchanged |
| Llama-3.2-1B Q5_1 | 109 → 127 (+17%) | 191 → 203 (+6%) | 292 → 304 (+4%) | unchanged |
| SmolLM2-135M Q4_1 | | | 1,573 → 1,674 (+6%) | unchanged |
| SmolLM2-135M Q5_1 | | | 1,566 → 1,688 (+8%) | unchanged |

Decode is unchanged. Perplexity on SmolLM2-135M is bit-identical (Q4_1 58.0896, Q5_1 49.0029). From 16 rows up, the rest of the gap to Q8_0 is the per-block offset, about 12% of the GEMM. Two attempts to remove it were reverted:
- Computing the offsets after the tiles as one Accelerate `sgemm` (activation sums × weight offsets) was slower at 16 rows. The f32 offset matrix adds 4 bytes per 20–24-byte weight block, written and read back.
- Unpacking in registers for up to 16 rows (two passes) was no faster than the buffer.

#### Q5_1 decode (PR #49)

The single-row and multi-row `Q5_1` kernels now use the same `q − 16` form as the GEMM. Each 16-value half takes one `SLI` of the inverted fifth bit's mask instead of an `AND`, an `ORR` and the nibble mask. The offset `m + 16·d` costs one multiply-add per block on the `[d, m]` pair. Interleaved decode A/B against main (tg64, 3 rounds):

| model | tok/s |
| --- | ---: |
| Llama-3.2-1B Q5_1 | 87.5 → 89.2 (+2%) |
| SmolLM2-135M Q5_1 | 404 → 415 (+3%) |
| SmolLM2-135M Q5_K_M | 400 → 419 (+5%) |

Llama is limited by memory bandwidth: per byte of weights, Q5_1 already decodes as fast as Q4_1 (24 vs 20 bytes per block). SmolLM2 is compute-bound, so it gains more, but Q5_1 still decodes about 20% slower than Q4_1 there (430 vs 527 tok/s). Perplexity is bit-identical (49.0029). Broadcasting `qh` with a vector load and inverting it in the vector unit was no faster.

### K-quant prompts on i8mm (Llama-3.2-1B, Apple M4 CPU)

Since PR #46, CPU batches of Q4_K / Q5_K / Q6_K weights use i8mm `SMMLA` (`ops/kmm.rs`) instead of per-row `SDOT` (2–31 rows) or dequantize + Accelerate (32+ rows). Activations are quantized to `Q8_K` and packed in row pairs (16-byte loads are the 2×8 left operand). Two weight rows are unpacked per tile (nibbles, Q5_K fifth bits, Q6_K high bits and `-32`) and interleaved with 64-bit zips, so the weight needs no second copy. Each 2×2 tile of sub-block sums is scaled by both rows' sub-block scales in int32 (one `TBL` builds the scale vector), and the Q4_K / Q5_K mins are applied once per super-block from the activations' per-32 sums. Micro-benchmark (`kmm::bench::kmm_bench`, 2048×2048 + 8192×2048 + 2048×8192, all cores): 1.1–1.7x faster than `SDOT` at 2–16 rows, 2.7–3x at 32–256. It beats dequantize + Accelerate up to ~256 rows on all 10 cores, but only up to ~100 rows with `--threads 4`, so the batch limit is 28 rows per GEMM thread.

Interleaved A/B against main (default threads, 2 rounds each):

| model | pp16 | pp64 | pp128 | pp256 | pp512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B Q4_K_M | 232 → 414 (+78%) | 277 → 441 (+59%) | 381 → 483 (+27%) | 437 → 479 (+10%) | 516 → 514 |
| Llama-3.2-1B Q5_K_M | 220 → 376 (+71%) | 266 → 422 (+59%) | 374 → 453 (+21%) | | |
| SmolLM2-135M Q4_K_M | 1,911 → 2,124 (+11%) | | 3,043 → 3,035 | | |

SmolLM2's matrices are below the size limit for 32+ rows, so only its short prompts change. Decode, Q8_0 and `--threads 4` at 128 tokens are unchanged. llama.cpp (`llama-bench`, 4 threads, BLAS) runs these prompts at 167 tok/s (Q4_K_M) and 252–258 (Q5_K_M) from 16 to 128 tokens, so rllm is now 2.5–2.9x ahead on Q4_K_M and 1.5–1.8x on Q5_K_M. Perplexity (128-token chunks of the README and architecture notes): Q4_K_M 62.065 → 62.088, Q5_K_M 60.120 → 60.205, from `Q8_K` activation rounding instead of F32 GEMM. Tests: the GEMM against the scalar K-quant dots on random blocks (all bit patterns, negative Q6_K scales), with odd row counts on both sides; mutations of the Q5_K high bits, the Q6_K sign extension and offset, the mins, the per-32 sums, the odd-row store and the odd-weight-row tail all fail it.

### Head-to-head on an Apple M4 (latest)

`python3 scripts/bench_vs_llamacpp.py --device {cpu,metal} <models>`: llama-bench (`-ngl 0` / `-ngl 99`) vs `rllm bench --model`, pp = one forward pass over N tokens, tg = per-token decode, 3 repetitions, 4 CPU threads. Ratios above 1.00x mean rllm is faster. Single runs vary by a few percent (llama.cpp's Metal tg128 on SmolLM2 ranged 283–347 tok/s across runs). The `.requant` Llama-3.2-1B files were made from the Q8_0 file with `llama-quantize --allow-requantize`; both engines load the same file.

#### CPU

| model | device | test | llama.cpp t/s | rllm t/s | rllm / llama.cpp |
| --- | --- | --- | ---: | ---: | ---: |
| SmolLM2-135M-Instruct-Q4_0.requant | cpu | pp128 | 1,945 | 3,014 | 1.55x |
| SmolLM2-135M-Instruct-Q4_0.requant | cpu | pp512 | 1,279 | 2,532 | 1.98x |
| SmolLM2-135M-Instruct-Q4_0.requant | cpu | tg128 | 553 | 581 | 1.05x |
| SmolLM2-135M-Instruct-Q8_0 | cpu | pp128 | 1,902 | 3,047 | 1.60x |
| SmolLM2-135M-Instruct-Q8_0 | cpu | pp512 | 1,284 | 2,510 | 1.95x |
| SmolLM2-135M-Instruct-Q8_0 | cpu | tg128 | 394 | 405 | 1.03x |
| SmolLM2-135M-Instruct-Q4_K_M.requant | cpu | pp128 | 1,298 | 3,024 | 2.33x |
| SmolLM2-135M-Instruct-Q4_K_M.requant | cpu | pp512 | 1,105 | 2,504 | 2.27x |
| SmolLM2-135M-Instruct-Q4_K_M.requant | cpu | tg128 | 442 | 428 | 0.97x |
| SmolLM2-135M-Instruct-F16.requant | cpu | pp128 | 1,179 | 3,118 | 2.65x |
| SmolLM2-135M-Instruct-F16.requant | cpu | pp512 | 1,218 | 2,504 | 2.06x |
| SmolLM2-135M-Instruct-F16.requant | cpu | tg128 | 127 | 114 | 0.90x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | pp128 | 484 | 456 | 0.94x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | pp512 | 386 | 517 | 1.34x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | tg128 | 88 | 89 | 1.01x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | cpu | pp128 | 167 | 391 | 2.34x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | cpu | pp512 | 154 | 519 | 3.36x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | cpu | tg128 | 76 | 82 | 1.08x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | pp128 | 467 | 408 | 0.87x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | pp512 | 387 | 528 | 1.36x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | tg128 | 53 | 53 | 1.00x |

#### Metal

| model | device | test | llama.cpp t/s | rllm t/s | rllm / llama.cpp |
| --- | --- | --- | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct-Q8_0 | metal | pp128 | 1,611 | 1,542 | 0.96x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | pp512 | 1,667 | 1,609 | 0.97x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | tg128 | 74 | 79 | 1.07x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | pp128 | 1,560 | 1,478 | 0.95x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | pp512 | 1,608 | 1,543 | 0.96x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | tg128 | 115 | 117 | 1.02x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | pp128 | 1,647 | 1,546 | 0.94x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | pp512 | 1,687 | 1,601 | 0.95x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | tg128 | 120 | 121 | 1.01x |
| SmolLM2-135M-Instruct-Q8_0 | metal | pp128 | 10,585 | 10,817 | 1.02x |
| SmolLM2-135M-Instruct-Q8_0 | metal | pp512 | 11,188 | 11,858 | 1.06x |
| SmolLM2-135M-Instruct-Q8_0 | metal | tg128 | 379 | 384 | 1.02x |
| SmolLM2-135M-Instruct-Q4_K_M.requant | metal | pp128 | 9,966 | 10,618 | 1.07x |
| SmolLM2-135M-Instruct-Q4_K_M.requant | metal | pp512 | 10,600 | 11,638 | 1.10x |
| SmolLM2-135M-Instruct-Q4_K_M.requant | metal | tg128 | 383 | 398 | 1.04x |
| SmolLM2-135M-Instruct-Q4_0.requant | metal | pp128 | 10,776 | 10,887 | 1.01x |
| SmolLM2-135M-Instruct-Q4_0.requant | metal | pp512 | 11,298 | 11,814 | 1.05x |
| SmolLM2-135M-Instruct-Q4_0.requant | metal | tg128 | 456 | 461 | 1.01x |
| SmolLM2-135M-Instruct-F16.requant | metal | pp128 | 10,709 | 11,127 | 1.04x |
| SmolLM2-135M-Instruct-F16.requant | metal | pp512 | 11,594 | 12,414 | 1.07x |
| SmolLM2-135M-Instruct-F16.requant | metal | tg128 | 271 | 266 | 0.98x |

SmolLM2-135M pp128 on Metal is noisy in this script (single runs of the same build vary by up to ~20%).

#### x86_64 (GitHub-hosted runner, Linux)

`.github/workflows/bench-x86.yml` builds llama.cpp (tag `b12359`, `GGML_NATIVE`) on an `ubuntu-latest` runner and runs `scripts/bench_vs_llamacpp.py --device cpu --threads 4` on the same VM (also the real-model parity tests and a `perf` profile of decode). Runners are shared 4-vCPU VMs on varying CPUs (AMD EPYC 7763 / 9V74, Intel Xeon 6973P / 6975P), so compare ratios within one run. On the Intel Xeon 6900-series runners llama.cpp uses AMX tiles for Q8_0 / Q4_0 prompts (not for Q4_K), so on those its Q8_0 / Q4_0 prompt numbers are about 3x its Q4_K_M ones. Latest run (PR #34, AMD EPYC 7763, AVX2 only, no AMX):

| model | test | llama.cpp t/s | rllm t/s | rllm / llama.cpp |
| --- | --- | ---: | ---: | ---: |
| SmolLM2-135M Q8_0 | pp128 / pp512 | 542 / 568 | 511 / 429 | 0.94x / 0.75x |
| SmolLM2-135M Q8_0 | tg128 | 213 | 191 | 0.90x |
| SmolLM2-135M Q4_K_M | pp128 / pp512 | 498 / 462 | 446 / 386 | 0.90x / 0.84x |
| SmolLM2-135M Q4_K_M | tg128 | 188 | 189 | 1.00x |
| SmolLM2-135M Q4_0 | pp128 / pp512 | 706 / 649 | 575 / 477 | 0.81x / 0.73x |
| SmolLM2-135M Q4_0 | tg128 | 260 | 271 | 1.04x |
| Llama-3.2-1B Q8_0 | pp128 / pp512 | 78 / 73 | 97 / 85 | **1.25x / 1.16x** |
| Llama-3.2-1B Q8_0 | tg128 | 27 | 27 | 0.99x |
| Llama-3.2-1B Q4_K_M | pp128 / pp512 | 103 / 97 | 127 / 113 | **1.23x / 1.17x** (PR #35; 1.00x / 0.92x before) |
| Llama-3.2-1B Q4_K_M | tg128 | 38 | 34 | 0.89x (PR #35; 0.88x before) |
| Llama-3.2-1B Q4_0 | pp128 / pp512 | 84 / 91 | 121 / 107 | **1.45x / 1.18x** |
| Llama-3.2-1B Q4_0 | tg128 | 38 | 37 | 0.99x |

On the same runner model after PR #33 (one row at a time), 1B prompts were 0.21–0.31x and decode 0.58–0.87x. Before PR #33 x86 ran scalar fallbacks: prompts 0.01–0.02x, decode 0.06–0.15x. See "x86_64 8-row tiles (PR #34)" and "x86_64 AVX2 kernels (PR #33)" below.

#### Long context (2,048 and 8,192 tokens of context)

`python3 scripts/bench_vs_llamacpp.py --depth D` (llama-bench `-d D`, `rllm bench --depth D`; 2 repetitions; F16 KV cache on both sides):

| model | device | test | llama.cpp t/s | rllm t/s | rllm / llama.cpp |
| --- | --- | --- | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | pp128 @ d2048 | 1,355 | 1,296 | 0.96x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | pp512 @ d2048 | 1,395 | 1,347 | 0.97x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | tg128 @ d2048 | 108 | 106 | 0.99x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | pp128 @ d2048 | 1,332 | 1,294 | 0.97x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | pp512 @ d2048 | 1,378 | 1,358 | 0.99x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | tg128 @ d2048 | 69 | 70 | 1.02x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | pp128 @ d2048 | 1,299 | 1,234 | 0.95x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | pp512 @ d2048 | 1,323 | 1,257 | 0.95x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | tg128 @ d2048 | 102 | 104 | 1.02x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | pp128 @ d8192 | 842 | 818 | 0.97x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | pp512 @ d8192 | 866 | 858 | 0.99x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | tg128 @ d8192 | 90 | 87 | 0.96x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | pp128 @ d8192 | 834 | 821 | 0.98x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | pp512 @ d8192 | 863 | 864 | 1.00x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | tg128 @ d8192 | 63 | 62 | 0.99x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | pp128 @ d8192 | 816 | 798 | 0.98x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | pp512 @ d8192 | 843 | 841 | 1.00x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | tg128 @ d8192 | 87 | 85 | 0.97x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | pp128 @ d2048 | 134 | 190 | 1.42x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | pp512 @ d2048 | 128 | 213 | 1.67x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | tg128 @ d2048 | 46 | 66 | 1.43x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | pp128 @ d2048 | 136 | 188 | 1.38x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | pp512 @ d2048 | 130 | 217 | 1.67x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | tg128 @ d2048 | 34 | 44 | 1.28x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | pp128 @ d8192 | 44 | 63 | 1.42x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | pp512 @ d8192 | 43 | 67 | 1.55x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | tg128 @ d8192 | 15 | 38 | 2.53x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | pp128 @ d8192 | 41 | 68 | 1.66x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | pp512 @ d8192 | 41 | 71 | 1.72x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | tg128 @ d8192 | 15 | 29 | 1.97x |

On the CPU rllm is 1.3–2.5x ahead at depth: its paged GQA attention reads each key/value once per KV head, and F16 keys/values are widened in registers. On Metal, prompt processing at depth is 0.87–0.99x and decode 0.91–0.92x at 2k and 0.77–0.81x at 8k (llama.cpp's Metal decode figures vary by ~15% between runs). The remaining 8k gap is the decode attention kernel: query heads that share a KV head (GQA) still read it separately.

#### Prefix cache: time to first token

`rllm bench --model M --prompt-tokens P --shared-prefix S`: a request whose first S tokens were computed by an earlier request (warm) versus one with nothing cached (cold), through the scheduler; median of 3.

| model | device | prompt | shared prefix | cached tokens | TTFT cold ms | TTFT warm ms | speed-up |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | 512 | 448 | 448 | 996.4 | 282.0 | 3.53x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | 2048 | 1984 | 1984 | 6039.8 | 433.2 | 13.94x |
| Llama-3.2-1B-Instruct-Q8_0 | metal (Apple M4) | 512 | 448 | 448 | 342.0 | 54.5 | 6.27x |
| Llama-3.2-1B-Instruct-Q8_0 | metal (Apple M4) | 2048 | 1984 | 1984 | 1440.3 | 62.4 | 23.08x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | 1024 | 896 | 896 | 2269.9 | 474.1 | 4.79x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal (Apple M4) | 1024 | 896 | 896 | 706.5 | 100.5 | 7.03x |

Completed blocks are now shared as soon as they are computed (previously only when a sequence finished), so concurrent requests with the same system prompt or chat history reuse each other's KV blocks.

#### Small batches (2–32 tokens)

One forward pass over N tokens (`rllm bench --model M --prompt-tokens N`, llama-bench `-p N`): the shape of speculative-decoding verification, several sequences decoding together, and short prompts. "before" is the previous release, measured interleaved with this one (mean of 2 rounds of 5 repetitions); llama.cpp 3 repetitions.

| model | device | tokens | llama.cpp t/s | before t/s | rllm t/s | vs before | rllm / llama.cpp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | 2 | 90 | 93 | 100 | 1.08x | 1.12x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | 4 | 209 | 104 | 174 | 1.67x | 0.83x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | 8 | 290 | 118 | 239 | 2.03x | 0.82x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | 16 | 379 | 114 | 328 | 2.86x | 0.86x |
| Llama-3.2-1B-Instruct-Q8_0 | cpu | 32 | 448 | 185 | 375 | 2.02x | 0.84x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | cpu | 2 | 99 | 121 | 139 | 1.15x | 1.41x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | cpu | 4 | 134 | 132 | 177 | 1.34x | 1.32x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | cpu | 8 | 148 | 145 | 205 | 1.42x | 1.39x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | cpu | 16 | 119 | 137 | 196 | 1.43x | 1.65x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | cpu | 32 | 167 | 162 | 162 | 1.00x | 0.97x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | 2 | 130 | 171 | 171 | 1.00x | 1.32x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | 4 | 307 | 289 | 290 | 1.00x | 0.94x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | 8 | 336 | 383 | 379 | 0.99x | 1.13x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | 16 | 426 | 426 | 428 | 1.00x | 1.01x |
| Llama-3.2-1B-Instruct-Q4_0.requant | cpu | 32 | 494 | 435 | 434 | 1.00x | 0.88x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | 2 | 132 | 98 | 141 | 1.44x | 1.07x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | 4 | 255 | 115 | 268 | 2.32x | 1.05x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | 8 | 484 | 134 | 483 | 3.62x | 1.00x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | 16 | 858 | 325 | 708 | 2.18x | 0.82x |
| Llama-3.2-1B-Instruct-Q8_0 | metal | 32 | 1,205 | 639 | 857 | 1.34x | 0.71x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | 2 | 182 | 146 | 167 | 1.14x | 0.92x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | 4 | 348 | 169 | 315 | 1.86x | 0.91x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | 8 | 651 | 181 | 634 | 3.50x | 0.97x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | 16 | 893 | 312 | 702 | 2.25x | 0.79x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | metal | 32 | 1,199 | 614 | 847 | 1.38x | 0.71x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | 2 | 203 | 170 | 209 | 1.23x | 1.03x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | 4 | 399 | 202 | 309 | 1.53x | 0.77x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | 8 | 745 | 218 | 594 | 2.72x | 0.80x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | 16 | 1,033 | 326 | 677 | 2.07x | 0.66x |
| Llama-3.2-1B-Instruct-Q4_0.requant | metal | 32 | 1,283 | 642 | 836 | 1.30x | 0.65x |

On the CPU, K-quants are 1.3–1.65x ahead of llama.cpp up to 16 tokens and Q8_0 is 0.82–0.86x from 4 tokens (llama.cpp repacks Q8_0 for i8mm; rllm interleaves rows on the fly). On Metal rllm is at 0.91–1.07x of llama.cpp up to 8 tokens for Q8_0 and Q4_K_M (Q4_0 0.77–1.03x) and 0.65–0.82x at 16–32, where the small-batch GEMM runs at ~45% of the half-precision peak.

Since PR #28 (few-row Metal GEMM, below), Metal one-pass batches of 2 / 4 / 8 tokens run at 206 / 408 / 811 tok/s on 1B Q4_0 (llama.cpp 179 / 371 / 706: 1.15 / 1.10 / 1.15x) and 116 / 241 / 456 on 1B Q8_0 (llama.cpp 113 / 235 / 431: 1.03 / 1.03 / 1.06x).

#### Parallel sequences

`rllm bench --model M --prompt-tokens 128 --generate-tokens 64 --parallel N` against `llama-batched-bench -npp 128 -ntg 64 -npl N` (both `-ngl 99` / Metal): N independent sequences, one pass over all N prompts, then 64 steps that each decode one token per sequence (a server batching N concurrent requests). Aggregate decode tok/s (S_TG); the machine was under background load, so single figures vary by ~5–10%.

| model | sequences | llama.cpp t/s | rllm t/s | rllm / llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct-Q4_0.requant | 1 | 82 | 92 | 1.12x |
| Llama-3.2-1B-Instruct-Q4_0.requant | 2 | 156 | 167 | 1.07x |
| Llama-3.2-1B-Instruct-Q4_0.requant | 4 | 317 | 337 | 1.06x |
| Llama-3.2-1B-Instruct-Q4_0.requant | 8 | 546 | 601 | 1.10x |
| Llama-3.2-1B-Instruct-Q4_0.requant | 16 | 739 | 691 | 0.94x |
| Llama-3.2-1B-Instruct-Q8_0 | 1 | 51 | 55 | 1.08x |
| Llama-3.2-1B-Instruct-Q8_0 | 2 | 97 | 112 | 1.16x |
| Llama-3.2-1B-Instruct-Q8_0 | 4 | 205 | 211 | 1.03x |
| Llama-3.2-1B-Instruct-Q8_0 | 8 | 375 | 371 | 0.99x |
| SmolLM2-135M-Instruct-Q8_0 | 2 | 435 | 492 | 1.13x |
| SmolLM2-135M-Instruct-Q8_0 | 4 | 895 | 986 | 1.10x |
| SmolLM2-135M-Instruct-Q8_0 | 8 | 1,641 | 1,698 | 1.03x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | 1 | 115 | 110 | 0.96x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | 2 | 191 | 184 | 0.97x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | 4 | 348 | 356 | 1.02x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | 8 | 639 | 677 | 1.06x |
| Llama-3.2-1B-Instruct-Q4_K_M.requant | 16 | 725 | 707 | 0.98x |

Before PR #28, 1B Q4_0 was at 0.79x with 4 sequences (247 tok/s): a 4-row step cost more than an 8-row one. Before PR #29, 1B Q4_K_M was at 0.84–0.93x with 2–8 sequences.

**Where rllm is ahead:** CPU prompt processing at 512 tokens in every format (1.3–3.3x), and at 128 tokens on SmolLM2 and K-quant files; CPU K-quant batches of 2–16 tokens (1.3–1.65x); CPU decode of Llama-3.2-1B Q4_K_M (1.04x) and of F16 files (1.87x); CPU everything at 4k context (1.4–3.2x); Metal decode on Llama-3.2-1B Q8_0 (1.07x); Metal prompt processing on SmolLM2-135M in every format (1.01–1.10x); Metal batches of 2–8 tokens on 1B Q4_0 (1.10–1.15x) and 2–8 sequences decoding together (Q4_0/Q8_0 0.99–1.16x, Q4_K_M 0.97–1.06x).
**At parity (within ~5%):** decode on Llama-3.2-1B in every format on CPU (0.95–1.04x) and the other formats on Metal (1.01–1.02x); Metal decode on SmolLM2-135M (0.98–1.04x); Metal at 2k and 8k context on Llama-3.2-1B (prompts 0.95–1.00x, decode 0.96–1.02x).
**Behind:**
- Metal prompt processing on Llama-3.2-1B, 0.94–0.97x (128–512 tokens); SmolLM2 is ahead in every format (1.01–1.10x). The GEMMs run at 3.2–3.5 TFLOPS (~85% of the 3.9 TFLOPS half-precision `simdgroup_matrix` peak) and take ~94% of the time; llama.cpp's classic GEMM, rebuilt in our benchmark, measures the same. See "Metal prefill GEMM and fused SwiGLU" below.
- CPU prompt processing on 1B Q8_0 at 128 tokens, 0.85x (Accelerate GEMM efficiency at small M; Q4_0 uses i8mm there, 0.93x).

**Reusing tensor memory**

Each step of a forward pass allocates its output and frees it a step later. For large buffers, the system returned the memory each time and mapped fresh pages for the next step. `CpuStorage` now keeps freed buffers of 64 KB to 32 MB, 128 MB at most in total, and hands them out again zeroed (`rllm-core/src/buffer_pool.rs`). Model weights are not kept.

i9-13900H, Windows 11, default threads, `main` against this change in alternating order, 6 rounds, medians in tokens/s:

| model | prompt | paired change | rounds faster |
| --- | ---: | ---: | ---: |
| 1B Q4_K_M | pp128: 330 → 420 | **+26%** | 6/6 |
| 1B Q4_K_M | pp512: 274 → 343 | **+25%** | 6/6 |
| 1B Q8_0 | pp128: 285 → 337 | **+17%** | 6/6 |
| SmolLM2 Q8_0 | pp512: 951 → 1,536 | **+59%** | 6/6 |
| SmolLM2 Q4_K_M | pp512: 946 → 1,260 | **+35%** | 6/6 |

- **Decode** of the 1B model is unchanged within the noise: its outputs are mostly below 64 KB. SmolLM2 decode measured 5–6% faster, in noisy runs.
- **Linux** gains nothing measurable: on a GitHub runner (Intel Xeon 6975P, 3 rounds) pp128 changed by −0.6% to +1.7% (1B Q4_K_M, 1B Q4_0, SmolLM2 Q8_0). SmolLM2 Q8_0 decode measured −4.1% there, 1B decode −0.4% and +0.3%.
- **Perplexity** is identical to the last digit (SmolLM2 Q8_0, Q4_K_M, F16), and peak memory is unchanged (1B Q4_K_M and SmolLM2 Q8_0, pp512).

Against llama.cpp b12359 on the same quiet machine, both with default threads, 6 alternating rounds, medians in tokens/s:

| model | pp128: rllm | llama.cpp | ratio | tg32: rllm | llama.cpp | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1B Q4_K_M | 419 | 345 | **1.21x** | 52.6 | 51.7 | 1.02x |
| 1B Q8_0 | 371 | 155 | **2.41x** | 38.9 | 38.5 | 1.01x |
| SmolLM2 Q8_0 | 1,226 (809–1,534) | 1,141 | 1.08x | 238 | 238 | 1.01x |

**Windows power throttling**

In its "best power efficiency" mode, Windows can slow down a program that has no foreground window: it runs at low clocks and on the efficiency cores. The same rllm build then switched between about 300 and 95 tokens/s on 1B Q4_K_M prompts, with nothing changed. rllm now opts its process out at startup (`SetProcessInformation`, `ProcessPowerThrottling`).

i9-13900H, Windows 11, "best power efficiency", default threads. Both builds were started in the throttled state, in alternating order, 5 rounds, medians in tokens/s:

| model | pp128 | | decode | |
| --- | ---: | ---: | ---: | ---: |
| 1B Q4_K_M | 80 → 316 | **3.9x** | 8.9 → 48.0 (tg32) | **5.4x** |
| SmolLM2 Q8_0 | 355 → 1,388 | **3.9x** | 70 → 224 (tg64) | **3.2x** |

When Windows does not throttle, nothing changes. Windows results from before this change may include throttled runs: the paired changes should hold, since the builds alternated, but the absolute speeds can be too low.

**AVX2 activation quantizer for K-quants on x86_64**

K-quant layers quantize their activations to Q8_K: blocks of 256 values with a scale and 16 partial sums. On x86 this was scalar and runs on one thread. It now uses AVX2: 128 × 2,048 values take 137 µs instead of 776 µs. The result is bit-identical, so perplexity is unchanged to the last digit (SmolLM2 and 1B Q4_K_M).

i9-13900H, Windows 11, AVX-VNNI, default threads, `main` against this change in alternating order, medians in tokens/s:

| model | prompt | paired change | rounds faster | decode (tg32) | paired change | rounds faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1B Q4_K_M | pp128: 239 → 315 | **+31%** | 8/8 | 45.8 → 48.2 | +7% | 7/8 |
| 1B Q5_K_M | pp128: 217 → 262 | **+21%** | 8/8 | 39.5 → 41.0 | +4% | 6/8 |
| SmolLM2 Q4_K_M | pp512: 733 → 816 | **+9%** | 10/10 | | | |
| SmolLM2 Q5_K_M | pp512: 766 → 852 | **+12%** | 10/10 | | | |
| 1B Q8_0 (not affected) | pp128: 285 → 286 | +0% | 3/6 | 36.8 → 35.9 | −1.5% | 1/6 |

- **SmolLM2** gains less because only its `ffn_down` layers are K-quants. Its decode speed was too noisy to compare: the sign changed between two runs.
- **1B Q8_0 decode** measured 1.4% slower in a second run too (1 of 8 rounds faster). Its quantizer is unchanged apart from two helper functions and is as fast as before in the micro-benchmark, so the cause is not known.
- **Against llama.cpp** (default threads), 1B Q4_K_M prompts of 128 tokens run at about 0.77x (294 against 381 tokens/s, 5 alternating rounds).
- **Tests:** the quantizer against the portable one on exact halves and their neighbours, the largest value at every position with its negative later in the block (the first one sets the sign of the scale), and one-sign blocks. Nine planted bugs each fail it.

**Native Q4_1 / Q5_1 tiles and a faster activation quantizer on x86_64**

Q4_1 and Q5_1 weights used to be requantized to Q8_0 tiles on x86. They now have their own 8-row layouts at their source size: `Q4_1x8` is `Q4_0x8` with the rows' offsets after their scales (20 bytes per 32 values against 34 for Q8_0), and `Q5_1x8` adds one 32-byte chunk of fifth bits (24 bytes).

The kernels alone made SmolLM2 prompts 7–9% slower, although four rows run at 101–113 GMAC/s against 77 for the Q8_0 tiles they replace. The time went into quantizing the activations, which was scalar on x86 and runs on one thread. It now uses AVX2: 128 × 576 values take 64 µs instead of 452 µs, or 81 instead of 473 with the block sums these formats need. This speeds up every format that uses Q8 activations, Q8_0 and Q4_0 included.

i9-13900H, Windows 11, AVX-VNNI, default threads, `main` against this change (both parts) in alternating order, 8 paired rounds, medians in tokens/s. Other programs were using some of the CPU and its clock varied between rows, so compare the paired changes, not the rows:

| model | pp128 | paired change | tg32 | paired change |
| --- | ---: | ---: | ---: | ---: |
| 1B Q4_1 | 151 → 324 | **+97%** | 31.9 → 52.0 | **+55%** |
| 1B Q5_1 | 128 → 215 | **+70%** | 31.0 → 41.3 | **+32%** |
| 1B Q8_0 | 114 → 178 | **+56%** | 29.4 → 30.5 | +5% |
| SmolLM2 Q4_1 | 479 → 1,052 | **+119%** | 134 → 256 | **+96%** |
| SmolLM2 Q5_1 | 526 → 970 | **+92%** | 172 → 247 | **+46%** |
| SmolLM2 Q5_K_M | 336 → 526 | **+54%** | 136 → 146 | +10% |
| SmolLM2 Q8_0 | 316 → 645 | **+104%** | 119 → 146 | **+18%** |
| SmolLM2 Q4_0 | 324 → 680 | **+111%** | 153 → 180 | **+19%** |
| SmolLM2 Q4_K_M | 337 → 518 | **+53%** | 134 → 152 | **+14%** |
| 1B Q4_K_M (K-quant activations, not affected) | 128 → 150 | −2% (10 rounds, noisy) | 29.7 → 29.8 | −3% (noisy) |

The SmolLM2 `_K_M` files gain because their 576-wide layers can't be K-quants and use Q8 activations.

- **Memory:** 1B Q4_1 decodes with 832 MB of private memory instead of 1,239 MB (−33%), Q5_1 with 949 instead of 1,241 MB (−24%).
- **Perplexity** (SmolLM2, against llama.cpp): Q4_1 +0.04% (requantized: +0.62%), Q5_1 +0.16% (requantized: +0.09%). The AVX2 and AVX-VNNI kernels give the same value. Q8_0 is unchanged to the last digit by the new quantizer.
- **Text files on Windows:** score a file with LF line endings. With CRLF, llama.cpp and rllm differed by about 1% in every format, F16 included.
- **Tests:** random blocks on every instruction set the CPU has, all-maximum values, and the quantizer against the portable one on exact halves and their neighbours. Thirteen planted bugs each fail a test.

**Native Q5_K tiles on x86_64**

Q5_K weights used to be requantized to Q8_0 tiles on x86. They now have their own 8-row layout, `Q5_Kx8`: the Q4_K tile followed by eight chunks of fifth bits, 180 bytes per row and super-block against 272 for Q8_0. Llama-3.2-1B Q5_K_M decodes with 921 MB of private memory instead of 1,207 MB (−24%), and the requantization error is gone.

i9-13900H, Windows 11, default threads, `main` against this change in alternating order, medians in tokens/s. Other programs were using some of the CPU:

| model | test | Q8_0 tiles | native Q5_K | paired change | rounds won |
| --- | --- | ---: | ---: | ---: | ---: |
| 1B Q5_K_M, AVX-VNNI | pp128 | 166 | 180 | **+13%** | 8 of 8 |
| 1B Q5_K_M, AVX-VNNI | tg32 | 32.1 | 37.6 | **+18%** | 8 of 8 |
| 1B Q5_K_M, AVX2 | pp128 | 149 | 171 | +20% (noisy, quartiles −18 to +29) | 4 of 6 |
| 1B Q5_K_M, AVX2 | tg32 | 33.5 | 39.2 | **+17%** | 5 of 6 |
| SmolLM2 Q5_K_M, AVX-VNNI | pp128 | 436 | 425 | −4% | 2 of 8 |
| SmolLM2 Q5_K_M, AVX-VNNI | tg32 | 159 | 162 | +4% | 6 of 8 |

- **Where the gain comes from:** memory traffic. On weights already in cache the Q5_K kernel is slower than the Q8_0 one: 45 against 55 GMAC/s for one row on a P-core, 67–72 against 77 for four rows, and about 10 against 13 for one row on an E-core. That is why SmolLM2, whose weights are small, hardly changes. Only its 1536-wide layers are Q5_K; its 576-wide ones are Q5_1, which was still requantized then.
- **Q4_K** shares the kernel source and keeps its speed (1B Q4_K_M: −0.5% and −0.2%). Unrolling its sub-block loop like Q5_K's made its AVX-VNNI prompt kernel 13% slower, so only Q5_K is unrolled.
- **AVX2 limit:** 16-bit sums hold eight products of 4-bit weights but only four of 5-bit ones, so the AVX2 kernel widens twice per sub-block. A test with all-maximum weights and activations covers it; random blocks alone are far from the limit.
- **Correctness:** SmolLM2 Q5_K_M perplexity is within 0.22% of llama.cpp with both kernel sets. Eight planted bugs each fail the tests.

**Decode threads on Intel hybrid CPUs (Windows)**

rllm used every logical processor for decode on Windows. On an i9-13900H (6 P-cores with SMT and 8 E-cores, 20 logical processors) that was the slowest setting measured. Each decode step waits for every worker, and with 20 workers some share a core or are preempted. `threads.rs` now reads the core types from Windows and sizes the decode pool as on Apple Silicon: the P-cores (6), plus up to as many E-cores for models at least 1024 wide (12). The Rayon pool, used for prompts, still has every logical processor.

Old default against new default, 8 paired rounds in alternating order. Tokens/s are medians, and the change is the median of the per-round changes. Other programs were using about 15% of the CPU:

| model | prompt (pp128) | decode (tg32) |
| --- | ---: | ---: |
| SmolLM2 Q8_0 | 500 → 561 (+12%) | 84 → 172 (**+106%**) |
| 1B Q8_0 | 181 → 176 (−2%) | 21.5 → 31.0 (**+45%**) |
| 1B Q4_K_M | 262 → 256 (−5%) | 29.9 → 46.4 (**+61%**) |
| 1B Q4_0 | 198 → 196 (−1%) | 28.2 → 49.7 (**+73%**) |

Decode is faster in every round on every model. 1B prompts are 1–5% slower in most rounds; the cause has not been found.

- **Tried and dropped:** sizing the Rayon pool to the P-cores as well, as on Apple Silicon. It made 1B Q4_K_M prompts 8% slower (14 paired rounds).
- **Other counts:** in a sweep on SmolLM2, 8–14 decode threads were 6–17% faster than the new default on a quieter machine, but fell to 13–21 tok/s against 55–66 when the machine was busy.
- **Linux:** the same sizing now applies there, with the core types read from `/sys/devices/cpu_core` and `/sys/devices/cpu_atom`. It has not been measured on Linux on a hybrid CPU: the bench runners are not hybrid, and WSL shows its processors as identical cores. In a container or under `taskset` with fewer processors than the machine has, decode still uses all of the allowed ones.

**One thread per core or two on CPUs with SMT**

CPUs with one core type decode on every logical processor, SMT siblings included. To check that choice, rllm was pinned to the 6 P-cores of the i9-13900H (12 logical processors) and run with 6, 8 and 12 threads. Tokens/s, medians of 4 interleaved rounds:

| model | test | 6 threads | 8 threads | 12 threads |
| --- | --- | ---: | ---: | ---: |
| 1B Q4_K_M | pp128 | 243 | 305 | 320 |
| 1B Q4_K_M | tg48 | 42.5 | 43.4 | 46.4 |
| SmolLM2 Q8_0 | pp128 | 1,087 | 1,081 | 992 |
| SmolLM2 Q8_0 | tg48 | 180 | 205 | 199 |

One thread per core is slower for 1B prompts (−24%) and decode (−9%). The SmolLM2 differences are within the spread of its rounds (decode 155–207 tok/s with 6 threads, 120–215 with 12). The default stays at every logical processor.

Against llama.cpp (tag b12359), each at its own default (llama.cpp: 14 threads), 2 repetitions:

| model | pp128 | pp512 | tg128 |
| --- | ---: | ---: | ---: |
| SmolLM2 Q8_0 | 0.90x | 0.58x | 1.64x |
| 1B Q8_0 | 1.15x | 1.29x | 1.12x |
| 1B Q4_K_M | 0.87x | 0.79x | 1.43x |
| 1B Q4_0 | 0.82x | 0.77x | 2.07x |

The decode lead is over llama.cpp's default, not its best setting: with 6 threads pinned to the P-cores it decoded 1B Q4_K_M at 39 tok/s and Q4_0 at 50, close to rllm's default here (43 and 47).

**x86_64 AVX-VNNI tile kernels for client CPUs**

Intel client CPUs since Alder Lake have no AVX-512, but they do have AVX-VNNI, the VEX encoding of 256-bit `vpdpbusd`. The 256-bit kernels in `ops/x86_vnni.rs` now have one body compiled for both encodings, and CPUs with only AVX-VNNI use the new `*_vex` versions instead of the AVX2 kernels. `RLLM_NO_VNNI=1` forces AVX2.

Micro-benchmark on an Intel i9-13900H (Windows 11): one thread pinned to a P-core or an E-core, a 128 × 2048 matrix, the two kernel sets interleaved, medians of 41 rounds. The two figures are two runs. "1 row" is decode, "4 rows" is a prompt tile.

| format | P-core, 1 row | P-core, 4 rows | E-core, 1 row | E-core, 4 rows |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | +17% / +22% | +42% / +38% | 0% / −1% | +45% / +45% |
| Q4_0 | +8% / +10% | +26% / +29% | +30% / +27% | +22% / +23% |
| Q4_K | +11% / +9% | +31% / +29% | +24% / +25% | +1% / +2% |
| Q6_K | +8% / +12% | +19% / −2% | +16% / +17% | +8% / +6% |

**Real models.** Same binary, AVX2 kernels (`RLLM_NO_VNNI=1`) against AVX-VNNI, on the same i9-13900H with 6 threads pinned to the P-cores (one per core). Medians of 5 interleaved rounds, with the lowest and highest per-round change in brackets:

| model | prompt (pp128) | decode (tg32) |
| --- | ---: | ---: |
| SmolLM2 Q8_0 | 495 → 494 (0%) [−10, +64] | 122 → 140 (+15%) [−11, +54] |
| 1B Q8_0 | 141 → 174 (**+24%**) [+13, +29] | 27.6 → 27.1 (−2%) [−11, +17] |
| 1B Q4_K_M | 193 → 209 (**+9%**) [+8, +13] | 37.4 → 37.9 (+1%) [−3, +6] |
| 1B Q4_0 | 158 → 175 (**+11%**) [+8, +23] | 38.3 → 38.3 (0%) [−13, +11] |

1B prompts are faster in every round. 1B decode does not change measurably, and the SmolLM2 runs are too noisy to call. With the default 20 threads (`ab_bench.py`, 5 rounds) the 1B prompt gain is smaller, +4% to +10%, and decode moves between −7% and +6%. Perplexity of SmolLM2 in five formats is the same to four decimals with both kernel sets, and within 1% of llama.cpp.

Against llama.cpp (tag b12359, its `alderlake` CPU backend), both with 6 threads on the same P-cores, 2 repetitions:

| model | pp128 | pp512 | tg128 |
| --- | ---: | ---: | ---: |
| SmolLM2 Q8_0 | 0.39x | 0.38x | 0.56x |
| 1B Q8_0 | 0.77x | 0.79x | 0.66x |
| 1B Q4_K_M | 0.90x | 0.68x | 0.84x |
| 1B Q4_0 | 0.82x | 0.74x | 0.86x |

The kernel table above is for small matrices on one thread. Run it with `cargo test --release -p rllm-backend-cpu --lib tile_kernel_bench -- --ignored --nocapture`.

- **Q6_K, 4 rows:** the body keeps 16 accumulators, as many as AVX-VNNI has registers. A version that handles one 32-value group at a time (4 accumulators, two passes over the weight chunks) was no faster on a P-core (+2%), so it was dropped.
- **Tests:** every kernel set the CPU has must give bit-identical results on random blocks, for 1–4 activation rows. Eight planted bugs (operand order, offsets, nibbles, scale indices, dispatch) each fail the tests.

**x86_64 512-bit VNNI kernels on Zen 5 (PR #37)**

PR #37 adds 512-bit versions of the VNNI tile kernels (`*_z` in `ops/x86_vnni.rs`) that do two 4-byte chunks per `vpdpbusd`.
- **Weights.** Chunks t and t + 1 of a tile are adjacent, so one 512-bit load holds both. One `vpermd` per load, shared by all activation rows of the tile, interleaves them so that lanes 2r and 2r + 1 are row r's two chunks.
- **Activations.** The eight matching bytes load with a single memory `vpbroadcastq`. Lane pairs are added once per block or sub-block.
- **First attempt.** A first version kept the weight lanes and spread the activations over the two halves with a `vpermd` per activation row instead. It was 14–22% slower than the 256-bit kernels on Q4 prompts, because that shuffle runs on one port.

Same-binary A/B, 256-bit (`RLLM_VNNI256=1`) against 512-bit (`RLLM_VNNI512=1`) kernels:

| CPU | prompts (pp128) | decode (tg64) |
| --- | ---: | ---: |
| AMD EPYC 9V45 (Zen 5) | **+8% to +21%** | **+16% to +22%** |
| AMD EPYC 9V74 (Zen 4) | −11% to −12% (Q4_0 / Q4_K), ±2% (Q8_0) | −3% to +9% |
| Intel Xeon 6975P | −2% to −7% | −5% to +10% |

Zen 5 executes 512-bit operations at full width, while Zen 4 splits each into two 256-bit halves. The 512-bit kernels are therefore used only on AMD CPUs of family 0x1A (Zen 5) and later, read from CPUID. `RLLM_VNNI512=1` and `RLLM_VNNI256=1` force them on or off. On the Zen 5 runner the AVX-512 kernels as a whole (AVX2 → VNNI 512) gave prompts +21% to +49% and decode +1% to +34%.

**x86_64 AVX-512 VNNI tile kernels (PR #36)**

On runners with AVX-512 (AMD EPYC 9V74 when its flags are exposed, Intel Xeon 6900-series), llama.cpp pulled ahead (0.54–1.05x). PR #36 adds `vpdpbusd` versions of the four 8-row tile kernels (`ops/x86_vnni.rs`), selected at run time when `avx512f`, `avx512vl` and `avx512vnni` are present; `RLLM_NO_VNNI=1` forces the AVX2 kernels.

- **Instruction.** `vpdpbusd` multiplies unsigned by signed bytes and adds groups of four products into 32-bit lanes. One instruction replaces AVX2's `maddubs` → `madd` → `add`, and 32-bit lanes remove the 16-bit saturation limits.
- **Encodings.** The kernels use 256-bit AVX-512VL encodings: the 8-row chunks are 32 bytes, and VL gives 32 vector registers for the per-row accumulators.
- **Q8_0** weights are signed, so the activations are shifted to unsigned (`a + 128`) and `128·Σw` is subtracted per block. Q4_0 / Q4_K nibbles and Q6_K's 6-bit values go in the unsigned operand directly.
- **K-quant sub-block scales** are applied with one `vpmulld` per sub-block.

Same-binary A/B on an AMD EPYC 9V74 runner (AVX2 kernels with `RLLM_NO_VNNI=1` against VNNI, 3 interleaved rounds):

| model | prompt (pp128) | decode (tg64) |
| --- | ---: | ---: |
| SmolLM2 Q8_0 | 566 → 638 (+13%) | 194 → 203 (+4%) |
| 1B Q8_0 | 106 → 131 (+23%) | 25.0 → 25.0 |
| 1B Q4_K_M | 147 → 199 (+36%) | 30.4 → 33.4 (+10%) |
| 1B Q4_0 | 140 → 192 (+38%) | 34.6 → 36.9 (+7%) |

Against llama.cpp on that runner, 1B prompts went from 0.80–0.92x behind to **1.05–1.22x** ahead. 1B decode is at 0.78–1.05x and SmolLM2 prompts at 0.61–0.86x. On AVX2-only runners nothing changes (two A/B runs against `main`, within ±5%).

**Rust version.** The AVX-512 intrinsics are stable since Rust 1.89. The minimum supported Rust version, the CI MSRV job and the Docker images therefore move from 1.88 to 1.89.

**Testing.** Neither Rosetta nor every CI runner has AVX-512. Intel's SDE emulator would make it deterministic, but Intel's download page refuses scripted downloads and the only CI action for it mirrors Intel's binaries from a third-party repository, so it is not used. The x86 benchmark job now also runs the CPU unit tests, which compare the tile kernels against the row-major kernels, and on the EPYC 9V74 runner they passed with the VNNI kernels selected. VNNI kernels are tested whenever a run (CI `linux-x86_64` or the benchmark) lands on an AVX-512 machine.

**x86_64 K-quant tile tuning and same-VM A/B (PR #35)**

The x86 benchmark now also builds `origin/main` on the same VM and alternates the two builds (`scripts/ab_bench.py`, 3 rounds, medians). Runner CPUs differ between runs (AVX2-only AMD EPYC 7763, EPYC 9V74 with or without AVX-512 exposed, Intel Xeon 6900-series with AMX), so before/after numbers are only comparable within one job.

**What the profile showed.** In 1B Q4_K_M decode, the Q6_K and Q4_K tile kernels took 40% and 34% of the time. They read weights at ~23 GB/s, against ~34 GB/s for the Q8_0 tile, which matches llama.cpp. They were limited by instruction issue, at ~2.8 weight bytes per instruction against 4.6 for Q8_0.

**Changes.**
- **Q4_K:** one load per chunk now serves both nibble sub-blocks; it previously took two passes.
- **Q6_K decode:** two chunks of the same sub-block are summed in 16-bit lanes before the scale `madd`. Each `maddubs` is at most 2·63·127, so two fit.
- **Q8_K activation quantization:** it rounds with the 1.5·2²³ trick instead of a `rintf` call, which is 1.6% of the profile: baseline x86_64 has no `roundps`.

**Results.** Same-VM A/B on an AMD EPYC 7763, 1B Q4_K_M:
- prompts 101 → 128 tok/s (+26%);
- decode 31.2 → 35.1 tok/s (+12.5%).

1B Q4_0 decode gained 4%, and SmolLM2 Q8_0 was unchanged. **Tests:** a wrong activation offset in the new Q6_K decode path fails the tile test, and a new test checks the rounding against `round_ties_even` for 400,001 values and the ties.

**x86_64 8-row tiles (PR #34)**

After PR #33 the x86 decode profile was dominated by the single-row dot kernels (65–78%). Prompts were 0.15–0.45x of llama.cpp, which repacks weights for x86. Now `pack_weight` repacks `Q8_0`, `Q4_0` (and `Q5_0` via `Q8_0`), `Q4_K` and `Q6_K` matrices with a multiple of 8 rows into interleaved 8-row layouts on x86_64 with AVX2 (`DType::Q8_0x8`, `Q4_0x8`, `Q4_Kx8`, `Q6_Kx8`; `ops/tiles.rs`).

- **Layout.** The quantized values are stored in 32-byte chunks of four bytes from each of the eight rows. One load therefore holds the same four values of all eight rows, and a broadcast 4-byte activation chunk gives eight row partial sums per `maddubs`, where the single-row kernels needed a horizontal reduction per row. This is the idea behind llama.cpp's `q4_0_8x8` / `q4_K_8x8` repacking.
- **Kernels** (`tile_*` in `ops/x86.rs`) compute 8 weight rows × up to 4 activation rows, for decode and prompts alike, with the same cache blocking as `linear_quantized`. Offsets are folded into the integer sums: Q4_0's `-8`, Q4_K's mins and Q6_K's `-32`.
- **Sizes.** `Q4_Kx8` stores the 6-bit sub-block scales and mins unpacked per row (148 instead of 144 bytes per row and super-block). The other layouts keep their source size.
- **Other uses.** Embedding lookups and Metal's conversion of CPU weights (on Intel Macs) unpack rows.

The table above shows the result: on an AVX2 runner, 1B prompts went from 0.21–0.31x to 0.92–1.45x and decode from 0.58–0.87x to 0.88–0.99x. Tests (also run as x86_64 under Rosetta, see below):
- packing round-trips for all four formats, and packed rows dequantize exactly;
- the tile kernels match the row-major integer kernels for 1–300 activation rows.

Each of these planted bugs fails them: a Q4_0 offset, a wrong activation row in the Q8_0 tile, a wrong chunk when packing, the Q4_K min sign, the Q4_K scale index, the Q6_K offset and Q4_K mins packed as scales.

Remaining on x86:
- 1B Q4_K_M decode is at 0.88x.
- SmolLM2 prompts are at 0.73–0.94x. Its 576-row matrices give each thread little work, and 25% of SmolLM2 decode is workers waiting.
- No AVX-512 / VNNI kernels yet. On the Intel AMX runners llama.cpp's Q8_0 / Q4_0 prompts stay well ahead.

**x86_64 AVX2 kernels (PR #33)**

Before this, x86_64 ran the portable scalar int8 kernels, and prompts (32+ rows) dequantized weights into the portable F32 GEMM. On a GitHub runner that put prompts at 1–2% of llama.cpp's speed and decode at 6–15%. Changes:

1. **AVX2 kernels** (`ops/x86.rs`, runtime-detected AVX2 + FMA + F16C), after llama.cpp's AVX2 code (MIT):
   - Int8 dot products for Q8_0, Q4_0, Q4_K and Q6_K against Q8 / Q8_K activations: `maddubs` / `madd`, with K-quant sub-block scales applied by a second `madd`.
   - Multi-row variants that unpack each weight block once for up to 8 activation rows.
   - F16C for F16 weights, F16 KV attention and F16 widening, and an FMA F32 dot product.
   - Q4_0 uses unsigned nibbles, with the `-8` applied through per-block activation sums.
   - Q4_0 is no longer repacked on x86, since the interleaved layout only has ARM kernels.
2. **Integer path at every batch size without a vendor BLAS.** Batched linear layers dequantize to F32 only when Accelerate is present. Elsewhere quantized and F16 weights stay on the integer / F16 kernels, as llama.cpp's CPU backend does. This made x86 prompts 2.5–3x faster.
3. **Cache blocking for large integer batches.** Each task takes ~64 KB of weight rows and walks the quantized activations in ~128 KB blocks, instead of re-reading all of them for every weight row.
4. **Decode tuning from a `perf` profile on the runner.** The Q8_0 / Q4_0 single-row dots each had one latency-bound accumulator chain and now run two blocks per step. Matrix-vector work on x86 is split into at least two tasks per thread: SmolLM2's 576-row matrices had split into 3 tasks for 4 threads, and 20% of decode time was workers waiting. On the same Intel runner model this gave decode +13% to +93% (Q4_0 most).

**Tests and CI.**
- **Exact greedy test:** on x86 the portable and AVX2 kernels sum in a different order from SDOT, and one near-tie flipped a token. The exact-text greedy test therefore applies only on aarch64. Elsewhere it feeds llama.cpp's completion through the single-token decode path and requires its token to be within 0.25 logits of rllm's argmax at every step, the same criterion as the teacher-forced test.
- **Local x86 testing:** the AVX2 kernels can be tested on an Apple Silicon Mac under Rosetta: `ROSETTA_ADVERTISE_AVX=1 cargo test --release --target x86_64-apple-darwin -p rllm-backend-cpu -p rllm-models` (Rosetta reports AVX2/FMA/F16C only with that variable set).
- **Planted bugs:** a wrong Q4_K minimum sign, a wrong Q6_K scale half, swapped Q4_0 nibbles, a wrong Q4_0 offset, a wrong row in the Q6_K and Q4_0 multi-row kernels, and a wrong activation offset in the blocked GEMM each fail the CPU unit tests. The multi-row test now covers Q4_0 and batches of 40 and 300 rows.

**What remains on x86.**
- **Prompts are at 0.15–0.45x.** llama.cpp repacks Q4_0 / Q4_K weights into 8-row interleaved tiles with AVX2/AVX-512 GEMM kernels, which broadcast each activation chunk once against 8 weight rows. It also uses AMX on Intel Xeon 6900-series runners.
- **Q4_0 / Q8_0 decode is at 0.4–0.75x.** The profile is dominated by the single-row dot kernels.
- **Next:** interleaved x86 layouts and tiled kernels.

**Metal Q8_0 decode with split K (PR #31)**

Re-measuring the tables showed Metal long-context decode at 0.96–1.02x, not the 0.77–0.92x listed before (those rows predated the decode-attention work in PR #26). 1B Q8_0 decode was the largest remaining gap (0.96x, 0.94x at 8k context). Our `mv_q8_0` gives each simdgroup 4 weight rows, and each lane covers the whole row. llama.cpp's `kernel_mul_mv_q8_0_f32` instead splits a row's K over 4 simdgroups and adds their sums through threadgroup memory. A port (`mvs_q8_0`, MIT) with one row and 8 simdgroups per threadgroup is fastest. Per 1B layer at one row (`tests/gemm_bench.rs`, µs, 3 runs):

| kernel | rows / simdgroups per threadgroup | Q8_0 |
| --- | --- | ---: |
| `mv_q8_0` | 8 / 2 | 637–642 |
| split K | 2 / 4 (llama.cpp's choice) | 611–617 |
| split K (used) | 1 / 8 | 580–586 |
| split K | 2 / 8, 4 / 8, 2 / 16, 4 / 16 | 588–604 |

That is ~111 GB/s of weight reads. On SmolLM2-135M, whose 576-value rows have 18 blocks, most of the 8 simdgroups would idle and decode was 20% slower. So `mvs_q8_0` only runs on rows of at least 2,048 values, and SmolLM2 keeps `mv_q8_0`. Decode tok/s, interleaved A/B (4 rounds; 2 at 4k context), with llama-bench on the same machine:

| model | before | after | llama.cpp | rllm / llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| 1B Q8_0, tg128 | 69.6 | 76.0 (+9%) | 72.6 | 1.05x |
| 1B Q8_0, tg128 at 4k context | 62.9 | 68.3 (+9%) | 67.7 | 1.01x |
| SmolLM2 Q8_0, tg128 | 376 | 375 | 376 | 1.00x |

The Metal tables above were re-run after this change. Tests: the token-by-token Metal test with a 2048-wide model runs `mvs_q8_0`. A skipped simdgroup in the reduction, a wrong activation offset or an ignored `accumulate` each fail it.

**Metal K-quant decode kernels (PR #30)**

After PR #29, 1B Q4_K_M single-sequence decode was the remaining Metal decode gap (0.96x). Our `mv_q4_k` gave each simdgroup 4 weight rows and shifted every nibble out of its byte. llama.cpp's `kernel_mul_mv_q4_K_f32` gives each simdgroup 2 rows and masks nibbles in place as 16-bit words (q, 16q, 256q, 4096q), rescaling the four partial sums afterwards. Both `mv_q4_k` and `mv_q6_k` are now ports of llama.cpp's kernels (MIT), with 2 simdgroups x 2 rows per threadgroup. The row count matters most: the ported Q4_K kernel with 4 rows per simdgroup was only 4–6% faster than ours. Per 1B layer at one row (`tests/gemm_bench.rs`, µs, 2 runs):

| kernel | rows per simdgroup | Q4_K | Q6_K |
| --- | ---: | ---: | ---: |
| previous | 4 | 366–381 | 496–510 |
| llama.cpp port | 1 | 343–345 | 489–490 |
| llama.cpp port (used) | 2 | 320–323 | 473–478 |
| llama.cpp port | 4 | 347–358 | 479–485 |

Q6_K reads at ~105 GB/s on the 16384-row matrix, close to memory speed, so it gains less. Decode tok/s, interleaved A/B (4 rounds; 2 at 4k context), with llama-bench on the same machine:

| model | before | after | llama.cpp | rllm / llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| 1B Q4_K_M, tg128 | 108 | 114 (+5%) | 112 | 1.02x |
| 1B Q4_K_M, tg128 at 4k context | 92.5 | 96.3 (+4%) | 97.6 | 0.99x |
| SmolLM2 Q4_K_M, tg128 | 382 | 389 (+2%) | 378 | 1.03x |

Tests: the Metal-vs-CPU decode tests run Q4_K and Q6_K layers at one row. A wrong Q4_K minimum, a Q4_K or Q6_K row stride that skips the scales or high bits, or a wrong Q6_K bit mask each fail three of them.

**Metal few-row GEMM for K-quants (PR #29)**

PR #28's `mvm` covered Q8_0 and Q4_0 only. On Llama-3.2-1B Q4_K_M, whose Q4_K layers and Q6_K output projection (the 215 MB tied embedding, plus some `ffn_down`/`attn_v`) each make up a large share of the bytes read per step, 2–8 sequences decoded at 0.84–0.93x of llama.cpp. Per 1B layer, `mv_q4_k` took 370–386 µs for one row but `mv2`/`mms` took 545–604 µs for 2–8 rows (Q6_K: 499 against 683–746 µs).

llama.cpp runs a generic variant of its kernel for Q4_K and Q6_K that dequantizes 16 weights per lane to F32. A port of it (reusing our `load16`) was 3–16% slower than the current kernels per layer. The new kernels instead keep `mvm`'s approach: raw quants as exact halves and scales applied to each 64-weight unit's MMA result.
- **`mvm_q4_k`** is adapted from llama.cpp's `kernel_mul_mv_mma_q5_K_f32` (MIT). Q4_K is Q5_K without the high bits. A unit is a pair of 32-value sub-blocks sharing qs bytes; the high nibbles are used in place (16q) and scaled by 1/16. The sub-block minimums are subtracted using per-sub-block activation sums (three lane shuffles).
- **`mvm_q6_k`** is new. A unit is the two groups of a half super-block that share ql and qh bytes. Quants minus 32 (times 16 for high nibbles) are exact halves, so no sums are needed. Q6_K has a scale per 16 values, so each lane's k index maps to byte `16*(s/2) + s%2 + 2j` of a group: MMA steps 0–1 and 2–3 each stay inside one scale group, and both 16-value halves are read with float2 loads.

Two 8-row weight tiles and 8 simdgroups per threadgroup were fastest for both. Per 1B layer (`tests/gemm_bench.rs`, µs):

| rows | Q4_K before | `mvm_q4_k` | Q6_K before | `mvm_q6_k` |
| ---: | ---: | ---: | ---: | ---: |
| 1 (`mv`, kept) | 370–386 | 449 | 499–546 | 529 |
| 2 (`mv2`) | 545–556 | 450 | 683 | 532 |
| 4 (`mms`) | 583–604 | 450 | 735–746 | 533 |
| 8 (`mms`) | 589–609 | 451 | 743–746 | 536 |

Results match `mv2`'s F32 output to within 5e-7 (relative). F16 weights were already near memory speed with `mv2`/`mms`, and the generic kernel was 5–10% slower for them. Interleaved A/B (3 rounds each), aggregate decode tok/s with N sequences / one-pass prompt tok/s:

| model | 2 | 4 | 8 |
| --- | ---: | ---: | ---: |
| 1B Q4_K_M, sequences | 157 → 184 (+17%) | 284 → 356 (+25%) | 545 → 677 (+24%) |
| SmolLM2 Q4_K_M, sequences | 701 → 761 (+9%) | 1,357 → 1,481 (+9%) | 2,526 → 2,687 (+6%) |
| 1B Q4_K_M, prompt | 170 → 196 (+16%) | 324 → 390 (+20%) | 645 → 774 (+20%) |

One sequence and 16 sequences are unchanged. Tests: the Metal-vs-CPU small-batch test runs a Q4_K/Q6_K model at 2–9 tokens. A wrong Q4_K minimum sign, a wrong Q6_K scale or qh shift, or a dropped second weight tile each fail it.

**Metal few-row GEMM for 2–8 rows (PR #28)**

A new `rllm bench --parallel N` mode (above) showed 1B Q4_0 decoding 4 sequences at 0.79x of `llama-batched-bench`, with a 4-row step (16.0 ms) slower than an 8-row one (15.0 ms). Leaving parts of the step out put the cost in the linear layers: `mv4_q4_0` took 664 µs per layer at 4 rows against 405 µs for `mv_q4_0` at one, so it was compute-bound rather than reading weights at memory speed. Cheaper nibble unpacking, more weight rows per simdgroup, a port of llama.cpp's older `mul_mv_ext` kernel and simdgroup-matrix variants that stage activations in threadgroup memory all measured the same or slower: feeding the activations cost 100–150 µs per layer whichever way they were loaded.

`llama-batched-bench -v` lists the kernels llama.cpp actually runs: a newer `kernel_mul_mv_mma_*`, ported here as `mvm` for Q8_0 and Q4_0 (MIT). Each lane fills its two elements of every 8x8 fragment from registers. Weights are raw quants made exact halves by OR-ing them into the bits of 1024.0h, and the block scale is applied once per block. Activations are read as F32 pairs in the k order of the quant layout, so the layer input needs no half-precision conversion. The 8–16 simdgroups of a threadgroup split K, and each issues the next block's loads before the current block's products. Per 1B layer (`tests/gemm_bench.rs`, µs):

| rows | Q4_0 before | Q4_0 `mvm` | Q8_0 before | Q8_0 `mvm` |
| ---: | ---: | ---: | ---: | ---: |
| 1 (`mv`, kept) | 405 | 423 | 764 | 761 |
| 2 (`mv2`) | 458 | 420 | 746 | 757 |
| 3–4 (`mv4`) | 664–672 | 418 | 813–853 | 762 |
| 8 (`mms`) | 574 | 420 | 878 | 765 |
| 12–16 (`mmh`, no split-K) | 953–994 | 803 | 1,083–1,151 | 924–989 |

At 16 rows `mmh` with split-K (PR #27) was 10% faster end to end and equal at 12, so `mvm` covers 2–8 rows. Interleaved A/B (mean of 3 rounds), aggregate decode tok/s with N sequences / one-pass prompt tok/s:

| model | 2 | 4 | 8 |
| --- | ---: | ---: | ---: |
| 1B Q4_0, sequences | 170 → 170 | 254 → 330 (+30%) | 517 → 640 (+24%) |
| 1B Q8_0, sequences | 109 → 110 | 203 → 213 (+5%) | 379 → 422 (+11%) |
| SmolLM2 Q8_0, sequences | 511 → 541 (+6%) | 897 → 1,043 (+16%) | 1,677 → 1,888 (+13%) |
| SmolLM2 Q4_0, sequences | 536 → 649 (+21%) | 845 → 1,159 (+37%) | 1,782 → 2,207 (+24%) |
| 1B Q4_0, prompt | 196 → 206 (+5%) | 302 → 408 (+35%) | 678 → 811 (+20%) |
| 1B Q8_0, prompt | 110 → 115 (+4%) | 232 → 241 (+4%) | 421 → 456 (+8%) |

Single-sequence decode and prompts from 9 tokens are unchanged (same kernels). Tests: the Metal-vs-CPU batch tests run Q8_0 and Q4_0 layers at 2–8 tokens; a wrong Q4_0 or Q8_0 bias, a dropped accumulation or a skipped simdgroup in the K reduction each fail 2–3 of them.

**Metal split-K for small GEMM grids (PR #27)**

At 16 tokens the 16-token GEMM (`mmh`) ran Llama-3.2-1B's 2048-row output and down projections on only 32 threadgroups, at 1.6 TFLOPS against 2.1–2.4 for the 16384-row gate/up matrix. Those two shapes took 419 of 1,031 µs per layer. The 64x32 GEMM (`mml`) had the same problem at 25–64 tokens. Now both kernels split the inner dimension when the grid is small: a GEMM with `t` threadgroups runs in `128 / t` parts (at most 4, each with at least 8 K steps), each writing a partial output, and `split_k_reduce` sums them in a fixed order (results do not depend on scheduling). Per 1B layer (Q8_0, `tests/gemm_bench.rs` with `GEMM_SPLIT`):

| tokens | output projection 2048x2048 | down projection 2048x8192 |
| ---: | ---: | ---: |
| 16 | 82 → 63 µs | 340 → 253 µs |
| 32 | 126 → 96 µs | 503 → 381 µs |
| 64 (2 parts) | 204 → 181 µs | 813 → 712 µs |

Six and eight parts were no faster than four. At 20–24 tokens `mml` with split-K only ties `mms`, so `mms` stays. Splitting SmolLM2's 576-wide matrices (9 K steps) cost 6% at 16 tokens, hence the minimum of 8 steps per part.

Interleaved A/B, prompt tok/s (mean of 2–3 rounds):

| tokens | 1B Q8_0 | 1B Q4_K_M | 1B Q4_0 | SmolLM2 F16 |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 609 → 650 (+6.7%) | 621 → 680 (+9.6%) | 683 → 746 (+9.3%) | unchanged |
| 16 | 782 → 844 (+8.0%) | 833 → 911 (+9.3%) | 904 → 988 (+9.3%) | unchanged |
| 32 | 1,165 → 1,269 (+8.9%) | 1,150 → 1,278 (+11.1%) | 1,226 → 1,343 (+9.6%) | 5,360 → 5,984 (+11.6%) |
| 64 | 1,385 → 1,436 (+3.7%) | 1,342 → 1,401 (+4.4%) | 1,413 → 1,467 (+3.8%) | 8,527 → 8,908 (+4.5%) |
| 128 | unchanged | unchanged | unchanged | unchanged |

Against llama.cpp (`llama-bench -ngl 99 -p N -n 0`, alternating, 2 rounds) at 16 / 32 / 64 tokens: Q8_0 1.04 / 1.08 / 0.97x, Q4_K_M 1.01 / 1.05 / 0.99x, Q4_0 0.98 / 1.03 / 0.97x, SmolLM2 F16 1.08 / 1.08 / 1.07x (at 16 tokens previously 0.87–0.92x on the 1B).

Tests: the existing batch tests exercise split-K in both kernels, with accumulation and without (the wide test model's 2112-row gate/up matrix and 96-row projections, and the 2048-wide model's output and down projections). Each of these planted bugs fails 2–7 of the tests: a reduce that drops part 0 or ignores accumulation, a skipped K step in either kernel's split range, and a wrong partial offset.

**Metal decode attention (PR #26)**

Skipping the decode attention dispatch on SmolLM2-135M F16 raised decode from 185 to 269 tok/s at 4k context: attention took 1.7 ms of each 5.4 ms step, at about half of memory bandwidth. A new micro-benchmark, `tests/attn_bench.rs`, times the kernel and its split reduce per layer, cycling through one KV cache per layer so that reads come from DRAM. Changes:

1. **Values load as vectors.** Each lane now owns `hd/32` consecutive dimensions and reads them in one load per key (previously one 2-byte load per dimension). Full 32-key steps run an unrolled loop. Per layer at 4k context: SmolLM2 53 → 45 µs, Llama-3.2-1B 117 → 104 µs (72 → 80 GB/s; a plain streaming read on this M4 reaches 100 GB/s).
2. **Short contexts use smaller chunks.** The chunk is halved from 256 keys down to 64 until there are 32 threadgroups (previously one step to 128). SmolLM2 at 16–144 tokens of context: +2.5%.

Tried and dropped: loading a full step's values together with its keys (13–25% slower, register pressure), 16-byte key loads (no change), 8 simdgroups per threadgroup (within noise) and coalesced key reads (about 5% in a diagnostic variant). From 2k to 8k context, decode now slows by 0.372 ms per 1k tokens on 1B Q4_K_M, against llama.cpp's 0.345 ms.

Interleaved A/B, decode tok/s (mean of 3 rounds):

| model | short context | 4k context |
| --- | ---: | ---: |
| SmolLM2-135M F16 | 247.2 → 256.1 (+3.6%) | 191.7 → 200.0 (+4.3%) |
| 1B Q8_0 | 67.4 → 68.1 (+1.0%) | 61.3 → 62.4 (+1.8%) |
| 1B Q4_K_M | 105.9 → 106.8 (+0.8%) | 87.8 → 88.7 (+1.0%) |
| 1B Q4_0 | 111.7 → 114.4 (+2.4%) | 93.7 → 94.7 (+1.1%) |

Against llama.cpp (decode only, alternating the two engines over 3 rounds; the machine varied by up to ±10% between rounds): SmolLM2 F16 0.98x at short context and 0.95x at 4k, 1B Q4_K_M 0.99x and 0.93x, 1B Q8_0 at parity at both.

Tests: the long-context decode test now runs head dims 32, 64 and 128 (1, 2 and 4 values per lane) with grouped-query attention, and multi-head attention (the per-query-head kernel). Planted bugs in the value offsets, the merge layout, the unrolled step or the tail of either kernel fail it.

**Metal 9–32-token batches (PR #25)**

llama.cpp's time on Llama-3.2-1B Q8_0 rises in steps: 16–18 ms for 8–16 tokens, 27 ms for 17–32 and 44 ms for 33–64. The small-batch GEMM (`mms`) grows more steeply. With the faster 64x32 GEMM from PR #24 the crossover moved down. Per layer (`tests/gemm_bench.rs`, now with `GEMM_REPS=200`, because 20 repetitions vary by ±15% at these sizes):

1. **25–32 tokens use the tiled GEMM** (and get the fused SwiGLU): 15–20% faster than `mms` per layer. At 24 tokens `mms` stays 10% faster.
2. **A 16-token tile (`mmh`) for 9–16 tokens.** It is the 64x32 kernel's scheme with 4 simdgroups of 16 weight rows × 16 tokens, so no products go to an empty half of a 32-token tile: 5–9% faster than `mms` at 12–16 tokens. It is used only on matrices of at least 2048 rows (32 threadgroups). On SmolLM2-135M's 576-row matrices it launched 9 threadgroups and was 12–14% slower.
3. **The 64x32 kernel stores whole 8x8 fragments directly** when the token count is a multiple of 8, instead of staging a partly filled tile through threadgroup memory.
4. **The `load8` Q4_0 dequantizer masks nibbles in place** (bit-identical, as in PR #24), for the matrix-vector and `mms` kernels.

End to end, Llama-3.2-1B (tok/s, interleaved A/B against PR #24, mean of 2 rounds):

| tokens | Q8_0 | Q4_K_M | Q4_0 |
| ---: | ---: | ---: | ---: |
| 12 | 585 → 602 (+2.9%) | 582 → 610 (+4.7%) | 621 → 667 (+7.5%) |
| 16 | 768 → 799 (+4.1%) | 779 → 813 (+4.3%) | 826 → 884 (+7.0%) |
| 20 | 768 → 796 (+3.7%) | 779 → 779 | 814 → 836 (+2.7%) |
| 28 | 928 → 1,009 (+8.7%) | 902 → 992 (+9.9%) | 935 → 1,050 (+12.3%) |
| 32 | 1,053 → 1,154 (+9.5%) | 1,028 → 1,136 (+10.5%) | 1,064 → 1,206 (+13.3%) |

Against llama.cpp (`llama-bench -ngl 99`) at 8 / 16 / 24 / 32 tokens: Q8_0 1.04 / 0.91 / 1.05 / 0.97x, Q4_K_M 0.97 / 0.92 / 1.00 / 0.95x, Q4_0 0.96 / 0.87 / 1.04 / 0.95x (previously 0.83–0.89x at 16 and 32 tokens). SmolLM2-135M F16 is unchanged at 8–24 tokens and 11% faster at 32.

Tests: the batch-vs-token-by-token Metal test now runs 2–9, 12, 16, 20, 24, 28 and 32 tokens on a model with a 2112-row gate/up matrix and a 96-wide hidden size (2048 rows for the K-quant mix), so both `mmh` variants (two blocks per stage, and one for odd block counts) run. A second test with a 2048-wide hidden size runs the accumulating output and down projections on `mmh` too. A planted bug in either variant fails them, as does a dropped accumulation in either `mmh` epilogue path.

**Metal prefill GEMM and fused SwiGLU (PR #24)**

Skipping one kernel type at a time on Llama-3.2-1B Q8_0 at 512 tokens (327 ms) put the GEMMs at ~308 ms, prefill attention at 8 ms, SwiGLU at 5–6 ms, RMSNorm at 1.5 ms and RoPE at 1 ms. llama.cpp's whole pass takes 310 ms, and its GEMM kernel, ported into `tests/gemm_bench.rs`, was no faster than ours. Changes:

1. **One 64x32 GEMM for nearly everything.** Each thread now dequantizes 16 values of a weight row per 32-value block (`load16`: Q4_K reads its 16 bytes in one load and decodes the sub-block scale once), and two blocks are staged per pair of threadgroup barriers. Per Llama-3.2-1B layer this is 4–5% faster for Q4_K and 1–2% for Q8_0 than before, and faster than the 64x64 tile at every prompt length for all formats except Q6_K, which keeps the 64x64 tile on large grids. Rows with an odd number of blocks use a one-block-per-stage instantiation: a one-block tail step inside the two-block kernel made Q8_0 5% slower even when it never ran.
2. **Q4_0 nibbles are masked in place** and multiplied by d, d/16, d/256 or d/4096 instead of shifted (llama.cpp's trick; the results are bit-identical). The GEMM is 3–6% faster.
3. **SwiGLU runs in the gate/up GEMM's epilogue.** Gate and up rows are interleaved in 32-row chunks at load, so each 64-row tile holds matching gate and up outputs. The tile writes `silu(gate)·up` in half precision straight into the down projection's input, which removes the 32 MB F32 gate/up buffer per layer at 512 tokens and one dispatch. Decode and small batches read the interleaved buffer with `swiglu_i`.

Interleaved A/B against the previous release (tok/s, mean of 2 rounds):

| model | 128 tokens | 512 tokens |
| --- | ---: | ---: |
| 1B Q8_0 | 1,500 → 1,526 (+1.7%) | 1,566 → 1,606 (+2.6%) |
| 1B Q4_K_M | 1,376 → 1,470 (+6.8%) | 1,471 → 1,542 (+4.8%) |
| 1B Q4_0 | 1,485 → 1,537 (+3.5%) | 1,554 → 1,596 (+2.7%) |
| SmolLM2-135M F16 | 10,083 → 10,595 (+5.1%) | 11,456 → 12,269 (+7.1%) |

Against llama.cpp (`scripts/bench_vs_llamacpp.py --device metal`): 1B Q8_0 0.96x at 128 and 512 tokens, Q4_K_M 0.95–0.96x, Q4_0 0.94–0.95x, SmolLM2 F16 0.99x and **1.07x**. Decode is unchanged.

Rejected: a concurrent compute encoder with buffer barriers (llama.cpp's mode) left prompts unchanged and made decode 1–3% slower; double-buffered GEMM tiles (5–9% slower, lower occupancy); four blocks per stage (slower); token-tile-first grid order (no difference: the GEMM is compute-bound); the mask-and-prescale dequant for Q4_K (within noise). Tests: the Metal-vs-CPU model now has a 160-wide FFN, so the down projection exercises odd block counts; planted bugs (no odd-block tail, gate/up swapped in the fused epilogue or in `swiglu_i`, swapped Q4_0 nibble masks) each fail 1–7 of its tests. The real-model Metal tests (perplexity and greedy output against llama.cpp) pass.

**Metal prompt processing (PR #23)**

Timing the forward pass with groups of kernels left out showed that on Llama-3.2-1B Q8_0 at 512 tokens, the GEMMs take 307 of 340 ms. The other 32 ms are mostly SwiGLU (8 ms), prefill attention (8 ms) and the half-precision conversions of linear-layer inputs (6 ms). llama.cpp takes 311 ms in total, so both parts needed work. On the M4, llama.cpp uses its classic simdgroup GEMM: its Metal 4 tensor-op path is enabled only from the M5, as `llama-bench -v` reports. Its 64x32 tile with 8x8-block staging, rebuilt here with our dequantizers, measured the same as our 64x64 tile at 512 tokens. Changes:

1. **64x32-tile GEMM (`mml_*`) when 64x64 tiles would launch fewer than 256 threadgroups.** This covers short prompts and narrow matrices: at 128 tokens, the output and down projections get only 64 threadgroups. It is 10–14% faster there, equal on the wide gate/up matrix, and up to 5% slower for Q4_0 at 512 tokens. It is always used for F16 weights, where it is 5–10% faster at every size. Q6_K keeps the 64x64 kernel.
2. **RMSNorm and SwiGLU write half precision.** When every segment of the next linear layer reads only the half-precision input, they write straight into its input buffer, which saves two `to_half` passes per layer. SwiGLU also writes half as many bytes.
3. **Accumulating GEMMs keep the fast store.** The output and down projections add into the residual stream. Their full tiles now load the previous values as fragments and add them by a product with the identity matrix, instead of staging through threadgroup memory with scalar read-modify-write.
4. **Q8_0 / Q4_0 weights are read 2 bytes at a time** instead of byte by byte: 1.5–3% faster GEMM, same F32 arithmetic. A version with half arithmetic broke the 1e-4 decode bound, because the matrix-vector kernels accumulate in F32.

Interleaved A/B (tok/s, mean of 2 rounds) and llama.cpp `llama-bench -ngl 99`:

| model | 128 tokens: before → after (llama.cpp) | 512 tokens: before → after (llama.cpp) |
| --- | ---: | ---: |
| 1B Q8_0 | 1,392 → 1,491 (1,588): **0.94x** | 1,508 → 1,560 (1,651): **0.94x** |
| 1B Q4_K_M | 1,326 → 1,371 (1,537): 0.89x | 1,436 → 1,464 (1,592): 0.92x |
| 1B Q4_0 | 1,384 → 1,482 (1,623): 0.91x | 1,488 → 1,548 (1,675): 0.92x |
| SmolLM2-135M F16 | 8,512 → **10,052** (10,017): **1.00x** | 10,376 → **11,512** (11,210): **1.02x** |

Rejected: storing the weight tile as 8x8 blocks with one 16-byte store per 8 values and transposed fragment loads (within ±3%). Tests: a planted operand-index bug in the 64x32 kernel fails 5 of the Metal-vs-CPU tests. The real-model Metal tests (perplexity and greedy output against llama.cpp) pass.

**Metal 16–32-token batches (PR #22)**

The small-batch GEMM (`mms`) loaded every 8×8 activation fragment from device memory once per 8 weight rows: at 32 tokens that is 5 loads for 4 matrix products. Two changes:

1. **Two row groups per simdgroup from 16 tokens.** Each simdgroup now dequantizes 16 weight rows, and each activation fragment serves two products. Per Llama-3.2-1B layer (`tests/gemm_bench.rs`), this is 12–22% faster at 16 tokens and 18–23% at 32. Four row groups was mixed; at 8 tokens one group stays faster, as does F16 at 16.
2. **Exact token fragments.** 17–24 tokens used to be padded to 32 (four 8-token fragments). They now use three, which is 19–31% faster per layer.

End to end (`rllm bench --prompt-tokens N`, tok/s, previous release → this one; llama.cpp `llama-bench -ngl 99`):

| model | 16 tokens | 24 tokens | 32 tokens |
| --- | ---: | ---: | ---: |
| 1B Q8_0 | 700 → 779 (llama.cpp 854) | 642 → **951** (899) | 850 → 1,048 (1,180) |
| 1B Q4_K_M | 697 → 761 (872) | 634 → **926** (895) | 840 → 1,020 (1,182) |
| 1B Q4_0 | 678 → 760 (1,012) | 627 → 913 (954) | 831 → 1,008 (1,259) |

rllm is now ahead of llama.cpp at 24 tokens for Q8_0 and Q4_K_M (1.03–1.06x). Elsewhere in this range it is at 0.86–0.91x, except Q4_0 (0.75–0.96x). Tests: the batch-vs-token-by-token Metal test covers 12, 16, 24 and 32 tokens in every format; a planted row-indexing bug in the two-group store fails it.

**CPU thread placement (PR #21)**

Both rllm and llama.cpp defaulted to the 4 performance cores of the M4 (4 performance + 6 efficiency). A sweep of 4–10 threads showed that this leaves Llama-3.2-1B speed unused in both engines. For example, llama.cpp 1B Q8_0 decode is 53.7 tok/s at 4 threads and 72.3 at 6, and rllm reached 71.2 at 8. SmolLM2-135M was fastest at 4 threads in both engines. Its steps are a few microseconds long, and an efficiency core holding the last task delays the whole step. So thread counts now follow the work:

1. **Decode pool (spinning, dynamic task hand-out).** The model's hidden size is passed as a hint at load (`threads::hint_model_width`). Models at least 1024 wide use the performance cores plus up to as many efficiency cores (8 threads on an M4); smaller ones keep the performance cores. Choosing per job instead does not work: idle workers keep spinning, so the OS spreads all of them over both core types.
2. **Large integer GEMMs** (Q8_0 i8mm and Q4_0x4, at least 2^29 multiply-adds: prefill of the 1B, not of SmolLM2) run on a second Rayon pool with every core. Moving all prefill to every core made SmolLM2 128-token prompts 35% slower.
3. An explicit `--threads N` / `RAYON_NUM_THREADS` still sets everything to N.

Interleaved A/B against the previous release, CPU, tok/s (mean of 2 rounds):

| model | decode | 8-token batch | 128-token prompt |
| --- | ---: | ---: | ---: |
| Llama-3.2-1B Q8_0 | 53.2 → **70.3** (+32%) | 240 → **304** (+27%) | 391 → **563** (+44%) |
| Llama-3.2-1B Q4_0 | 88.3 → **109** (+23%) | 374 → **434** (+16%) | 448 → **556** (+24%) |
| Llama-3.2-1B Q4_K_M | 82.8 → **102** (+24%) | 202 → **260** (+29%) | 381 → 382 |
| SmolLM2-135M Q8_0 | 419 → 413 | 1,899 → 1,797 (−5%, noisy) | 3,037 → 2,862 (noisy; 2nd round equal) |

Against llama.cpp at its default (4 threads): 1B Q8_0 decode 1.31x, 8-token batch 1.04x, 128-token prompt 1.19x; Q4_0 decode 1.22x; Q4_K_M decode 1.30x. Against llama.cpp at its *best* thread count in the sweep (6 or 8), 1B decode is at parity: Q8_0 70.3 vs 72.3, Q4_0 109 vs 109, Q4_K_M 102 vs 93. The 8-token batch is 304 vs 350 for Q8_0 and 434 vs 416 for Q4_0.

Rejected: pre-interleaving Q8_0 weights for i8mm, as llama.cpp does. A kernel variant that skipped the on-the-fly interleave was only 5–8% faster in the GEMM micro-benchmark (`repack::tests::q8_gemm_bench`), not worth a second weight format. Splitting each tile's four-deep `SMMLA` chain into two chains was 10% slower. Task blocking for 128-row batches made no difference.

**Decode round: GQA-shared Metal attention, native F16 weights (PR #20)**

Fresh baseline (2026-11-22, `scripts/bench_vs_llamacpp.py --reps 3`): CPU decode and prompt processing at 4,096 tokens of context are 1.4–3.2x ahead of llama.cpp in every format; at short context the gaps were CPU decode of F16 files (0.87x) and Metal decode at long context. Interleaved A/B, decode tok/s:

| change | model | device | context | before | after |
| --- | --- | --- | ---: | ---: | ---: |
| GQA decode attention | Llama-3.2-1B Q8_0 | Metal | 1,024 | 63.9 | 66.3 (+4%) |
| GQA decode attention | Llama-3.2-1B Q8_0 | Metal | 4,096 | 55.6 | 61.1 (**+10%**) |
| GQA decode attention | Llama-3.2-1B Q4_0 | Metal | 1,024 | 101 | 106 (+5%) |
| GQA decode attention | Llama-3.2-1B Q4_0 | Metal | 4,096 | 82.6 | 94.6 (**+15%**) |
| GQA + adaptive chunks | SmolLM2-135M Q8_0 | Metal | 1,024 | 277 | 298 (**+8%**) |
| GQA decode attention | SmolLM2-135M Q8_0 | Metal | 4,096 | 205 | 235 (**+15%**) |
| F16 weights stay F16 | SmolLM2-135M F16 | CPU | 0 | 112 | **238 (2.1x)**; llama.cpp 127 |
| F16 weights stay F16 | SmolLM2-135M F16 | Metal | 0 | 230 | 228 (llama.cpp 238) |

1. **GQA-shared decode attention on Metal** (`attention_gqa{2,3,4,8}_*`). The per-query-head kernel read every K/V row once per query head: 4 times on Llama-3.2-1B (32 query heads over 8 KV heads), 3 on SmolLM2. Now one threadgroup per KV head serves its whole group. Each lane scores one position for all G heads from a single key read, and each value row is read once for G heads' accumulators. Partials keep the same layout, so the split-context reduction is unchanged. `RLLM_NO_GQA_ATTN=1` selects the old kernel.
2. **Adaptive context chunks.** With a quarter of the threadgroups, a model with few KV heads at short context left the GPU underused. When 256-key chunks would give fewer than 32 threadgroups, 128-key chunks are used. That is +10% for SmolLM2 at 1k context; at 4k, 256 stays 4% faster, and Llama-3.2-1B is unaffected.
3. **F16 weights stay F16 on the CPU.**
   - **Loading:** the loader used to widen F16 linear and embedding weights to F32, which doubled the bytes read per token. They now stay F16.
   - **Decode:** NEON kernels widen 8 values at a time in registers and multiply in F32. Small batches (2–31 rows) convert each chunk once for up to 8 activation rows.
   - **Prefill:** prefill widens weight chunks for the GEMM, as for the quantized formats. The widening is now vectorised; with the old scalar conversion, prefill was 13% slower than with F32 weights, and it is now within 2–10% (still 2.2–2.6x llama.cpp).
   - **Metal and accuracy:** Metal uploads F16 weights directly. Results equal F32 weights up to summation order; teacher-forced and perplexity parity tests on the F16 file pass unchanged.
4. Tests: the Metal-vs-CPU tests run the GQA kernel (2 query heads per KV head; planting a query-indexing bug fails 7 of 8). The real-model Metal tests (SmolLM2, group 3; Llama-3.2-1B, group 4) match llama.cpp's perplexity and greedy output as before. F16 kernels are checked against an F64 reference for 1–11 rows, with odd sizes using the scalar fallback.

**Prompt-lookup speculative decoding (PR #19, opt-in)**

`--lookup-draft N` on `rllm generate` and `rllm serve` turns on n-gram speculation. Each decoding sequence looks up the most recent earlier occurrence of its last 3, 2 or 1 tokens in its own prompt and output, and proposes up to N following tokens as a draft. The drafts are verified in the same forward pass, using the small-batch kernels above. Tokens are sampled row by row and kept while they equal the draft, so the output distribution is unchanged for any sampler. The scheduler picks the draft length from measured pass costs by row count and each sequence's recent acceptance, so drafting backs off where verification is expensive (CPU K-quants: 8 rows cost ~3× one row) or drafts keep failing.

The benchmark is Llama-3.2-1B, greedy, decode tok/s, mean of 2 interleaved rounds. "edit" asks for a 20-line Rust function back with a variable renamed (output copies the prompt). "story" asks for a short story (nothing to copy). `llama-lookup` is llama.cpp's prompt-lookup example (`--spec-draft-n-max 16`), fed the same chat-formatted prompt as raw text, so its output can differ slightly (Q4_0 Metal: 131 tokens against rllm's 155).

| device | model | prompt | rllm | rllm `--lookup-draft 15` | speedup | llama-lookup |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Metal | Q8_0 | edit | 66.5 | **273** | **4.1x** | 220 |
| Metal | Q4_K_M | edit | 100 | 181 | 1.8x | 219 (175 / 263) |
| Metal | Q4_0 | edit | 108 | **287** | **2.7x** | 117 |
| CPU | Q8_0 | edit | 51.7 | **117** | **2.3x** | 109 |
| CPU | Q4_K_M | edit | 79.0 | 103 | 1.3x | 70.1 |
| CPU | Q4_0 | edit | 82.4 | **175** | **2.1x** | 111 |
| Metal | Q8_0 | story | 66.6 | 68.2 | 1.02x | 63.8 |
| Metal | Q4_K_M | story | 102 | 99.9 | 0.98x | 87.9 |
| Metal | Q4_0 | story | 110 | 108 | 0.98x | 99.7 |
| CPU | Q8_0 | story | 52.1 | 52.2 | 1.00x | 44.2 |
| CPU | Q4_K_M | story | 79.3 | 78.7 | 0.99x | 47.6 |
| CPU | Q4_0 | story | 83.4 | 81.0 | 0.97x | 64.8 |

1. On Q8_0 and Q4_0 edit, 5–7 tokens are accepted per verification pass. The 1B Q4_K_M model writes more of its own prose around the code, so fewer drafts match (~2.7 tokens per pass).
2. **Cost-aware draft length:** with fixed-length drafts (the first version), 8 drafts on Metal (9 rows, the next kernel tier) were 25% slower than 7. CPU Q4_K_M was 9% *slower* than no speculation at 7 drafts and 43% slower at 15. The adaptive length fixes both. On text with nothing to copy, it stays within 3% of plain decoding, where `llama-lookup` loses 5–40%.
3. Greedy output with speculation is byte-identical to plain decoding on Metal for 1B Q8_0 / Q4_K_M / Q4_0 and SmolLM2 F16 (both prompts). On the CPU it is identical in 6 of 8 cases. In the other two (story, Q8_0 and Q4_0), a near-tie after ~50 tokens is broken differently, because verification runs the batched kernels, whose rounding differs from the one-row kernels. llama.cpp's speculation has the same property.
4. Tests use a stub model that keeps a paged *token* store in place of the KV cache, so any bookkeeping error changes its output. Speculative greedy output equals plain output with 1, 4 and 15 drafts, with batching, prefix sharing, preemption, `max_tokens` and stop tokens. No token is computed twice. Under temperature sampling, the rate at which the intended token is sampled stays at the model's 0.7. Planted bugs all fail: draft positions off by one, accepting drafts without comparing, a sampler that prefers plausible drafts, forgetting accepted KV, and keeping drafts across preemption.

**Small-batch kernels (PR #18)**

Before this round, a batch of 2–31 tokens cost almost as much per token as decoding them one by one on Metal, and 2x–3x more than necessary for CPU Q8_0 / K-quants: every kernel re-read and re-decoded each weight block once per token. Now each weight block is decoded once per batch (table above: up to 3.6x on Metal, 2.9x on CPU):

1. **Metal, 2–4 tokens (`mv2` / `mv4`, and `mv8` for F32 weights):** the matrix-vector kernels decode a chunk of 8 weight values once and apply it to every token, with each chunk's activations loaded once per four weight rows (loading them once per weight row was ~15% slower at 4 tokens; holding 8 rows of activations in registers spilled).
2. **Metal, 3/5–32 tokens (`mms`):** a small-batch GEMM on `simdgroup_matrix`: each simdgroup dequantizes an 8-row × 64-value weight tile into threadgroup memory as half and multiplies it with 8, 16 or 32 tokens of half-precision activations, computing Y = X·Wᵀ so activations load row-major. The 64×64 prefill GEMM was flat at ~3 ms per 1B layer for any batch up to 64 rows (too few threadgroups); `mms` takes 0.7–0.9 ms at 8 rows, 1.3 at 16, 2.2 at 32 (it loses from 64). It takes over from `mv4` at 3 tokens for K-quants (+25%) and at 5 for the other formats (`mv4` is ~10% faster for Q8_0 at 3–4).
3. **CPU, Q4_K / Q6_K / Q8_0 multi-row SDOT kernels:** one weight row against up to 8 activation rows per call, so the K-quant scale/min unpacking and nibble splitting happen once per batch rather than per token.
4. **CPU, Q8_0 on i8mm (`SMMLA`):** pairs of weight rows are interleaved on the fly with 64-bit zips, which is exactly SMMLA's 2×8 operand, so no repacked copy of the weight is needed; 4 weight rows × 8 activation rows per register tile. It also replaces dequantize + Accelerate for 32–191-row batches on large matrices, as for Q4_0 (Llama-3.2-1B Q8_0: 32 tokens 185 → 375 tok/s, 64 tokens 297 → 385; 128 unchanged; SmolLM2 unchanged).
5. Tests: Metal prefill of 2–8, 12, 16, 24 and 32 tokens equals token-by-token decode for F32, F16, Q8_0, Q4_0 and mixed Q4_K/Q6_K weights (max relative difference 6e-4, from half-precision activations and K/V staging; a planted indexing bug gives 1.4); CPU batches of 1–11 rows for Q8_0 / Q4_K / Q6_K, with odd row counts and a weight row count not divisible by 4, equal per-row matrix-vector products, with and without i8mm (`RLLM_NO_I8MM=1`). Decode (one token) runs the same kernels as before.

**Spinning decode thread pool (PR #17)**

Decoding one token on SmolLM2-135M runs ~120 small parallel steps (~2 ms in total). With Rayon, idle workers sleep between steps and every step paid a wake-up; the profile was dominated by `__psynch_cvwait` / `swtch_pri`, not kernels. A small fork/join pool (`rllm_backend_cpu::pool`) now runs the decode-sized work — matrix-vector products, small-batch (< 32 rows) integer GEMMs and decode attention — with workers that spin for 200 µs after each job (`RLLM_SPIN_US`) before parking, so an idle process does not burn CPU. Interleaved A/B, generation tok/s (mean of 4 rounds):

| model | before | after |
| --- | ---: | ---: |
| SmolLM2-135M Q4_0 | 472 | 558 (**+18%**) |
| SmolLM2-135M Q8_0 | 347 | 398 (**+15%**) |
| SmolLM2-135M Q4_K_M | 351 | 408 (**+16%**) |
| Llama-3.2-1B Q8_0 | 51.5 | 52.9 (+3%) |

Spin time swept: 0 (park immediately, Rayon-like) gives the old speed; 50 µs – 5 ms all give the full gain. Prefill stays on Rayon: a first version also moved prefill attention to the pool, and spinning workers then competed with Rayon's GEMM threads on the same cores (SmolLM2 pp64 −30%). Outputs are bit-identical to the previous release (only scheduling changed).

**F16 KV cache and split-context decode (PR #16)**

Interleaved A/B against the previous release (Llama-3.2-1B Q4_0, `rllm bench --depth D`, tok/s, mean of 2 rounds):

| device | context | pp512 before → after | tg64 before → after |
| --- | ---: | ---: | ---: |
| Metal | 0 | 1,490 → 1,493 (0%) | 110 → 111 (+1%) |
| Metal | 2,048 | 1,267 → 1,274 (+1%) | 80.5 → 96.5 (**+20%**) |
| Metal | 8,192 | 868 → 874 (+1%) | 41.8 → 66.9 (**+60%**) |
| CPU | 0 | 504 → 519 (+3%) | 87.1 → 87.1 (0%) |
| CPU | 2,048 | 191 → 215 (+13%) | 60.6 → 66.0 (+9%) |
| CPU | 8,192 | 51.8 → 72.7 (**+40%**) | 32.3 → 38.1 (**+18%**) |

1. **F16 KV cache by default** on CPU and Metal (`--kv-dtype f16|f32`, `LoadOptions::kv_dtype`), as llama.cpp: half the KV memory (twice the context in the same budget) and half the attention bandwidth. CPU attention reads F16 directly (NEON `FCVTL` widening inside the dot products and value accumulation); a first version converted blocks into a scratch buffer and made prefill at 2k context 11% *slower*, because every query row re-converted the whole context.
2. **Split-context ("flash") decode attention on Metal:** each row's context is split into 256-key chunks, one threadgroup per chunk, and a reduction kernel combines the partial softmax results. With one chunk per head a single sequence only launched `nq` threadgroups. Keys are read four values at a time. Chunk size swept: 128 and 512 up to 7% slower; no splitting 14–28% slower.
3. Accuracy: F16 and F32 caches give the same perplexity to within 0.0007 on Llama-3.2-1B and SmolLM2 (CPU and Metal, 128/512 context); greedy output on Metal identical to `llama-simple -ngl 99` for 1B Q8_0 / Q4_K_M / Q4_0 and SmolLM2, including after a ~1,300-token prompt (6 decode chunks). On the CPU, F16 and F32 caches and llama.cpp each diverge from each other at near-ties after 30–40 tokens (llama.cpp's CPU attention also rounds Q to F16); teacher-forced parity tests pass.
4. Tests: Metal vs CPU with F16 caches on both; split-context decode at 700 tokens batched with a 20-token sequence (empty chunks) — a planted bug in the reduction fails it; scheduler greedy output with an F16 cache equals the F32 reference.

**Metal prefill round (PR #14)** ( Llama-3.2-1B pp512 Q8_0 1,377 → 1,508, Q4_0 1,292 → 1,487, Q4_K_M 1,327 → 1,425 tok/s; SmolLM2 Q8_0 8,132 → 9,868):
1. **GEMM** (`tests/gemm_bench.rs`, an ignored micro-benchmark on the 1B shapes, plus a peak probe: 3.93 TFLOPS for half x half -> float `simdgroup_matrix` products, 1.05 for float x float): k-step 32 → 64; activations converted to half once per linear layer (`to_half`) instead of once per weight tile; one 32-value weight block dequantized per thread with conflict-free tile stores (Q6_K, whose 210-byte blocks are not word-aligned, keeps four threads per block). GEMM time per layer at 512 rows: Q4_0 −11%, F16 −9%, Q8_0 −6%, Q4_K −5%, Q6_K −5%. Rejected: 64x128 tiles with 32 accumulators per simdgroup (register spills, 5.5x slower), 8 simdgroups on 64x128 (mixed), half activations alone (+1%).
2. **Prefill attention** rewritten (3.1x faster at 1,024 tokens: 92 → 29 ms on 1B; was 8% of pp512 time): 32-row query tiles over four simdgroups sharing 32-key K/V blocks staged as half; scores computed transposed (S^T = K Q^T, so K fragments load untransposed) with two accumulators per key group (the previous single chain of 8 dependent products was latency-bound); in-simdgroup online softmax; lazy rescaling; and — the largest single step, 63 → 29 ms — the head dimension as a template parameter, so fragment arrays indexed in loops stay in registers instead of spilling. Found by ablating loads / scores / P·V with temporary shader defines.
3. Decode attention also templated on the head dimension (+2–6% decode; larger on SmolLM2). *Correction:* this was reported as measured "at 2,048 tokens of context", but `rllm bench --model` then always decoded from position 0, so it was a short-context figure. `--depth` now exists; see "Long context" above.

Correctness of this round: Metal perplexity vs `llama-perplexity -ngl 99` at 128 and 512 tokens of context within 0.05% for 1B Q8_0 / Q4_0 and SmolLM2 Q8_0 / F16 (1B Q4_K_M: −0.20% at 128, −0.01% at 512); greedy output identical to `llama-simple -ngl 99` for 1B Q8_0, Q4_K_M and Q4_0. The F32 Metal-vs-CPU prefill bound went from 1e-4 to 5e-4 (attention now stages K/V as half, as llama.cpp's Metal flash attention does).

### Earlier measurements

#### Native 4-bit Metal kernels round (PR #13)

1. **Native Q4_K and Q6_K on Metal** instead of converting to Q8_0 at upload: dedicated matrix-vector kernels (8 lanes per 256-value super-block, 4 rows per simdgroup sharing the activations, Q4_K mins and Q6_K's −32 folded in through sums of x) plus K-quant tile loaders for the prefill GEMM and embedding lookups. Llama-3.2-1B Q4_K_M decode 65 → 97 tok/s (0.63x → 0.96x), with about half the GPU memory. Its tied Q6_K output head alone was 279 MB per token as Q8_0, 215 MB now.
2. **Dedicated Q4_0 matrix-vector kernel:** two lanes per block reading 2-byte words, the −8 offset applied once per block as 8·Σx (the generic kernel had four lanes per block, two of them re-reading the same bytes). 1B Q4_0 decode 85 → 105 tok/s (0.77x → 1.01x).
3. **Mixed-format fusion:** fused Q/K/V and gate/up are now lists of same-format segments; linear kernels take an output row stride (`ldy`) and a buffer offset, so a Q4_K q/k segment and a Q6_K v segment write adjacent columns of one output (no F32 fallback).
4. Q5_0 is expanded to Q8_0 losslessly on Metal too (previously via F32 with a new scale).
5. Cost: 1B Q4_K_M prefill −4% (1,365 → 1,315 tok/s) from decoding K-quant scales in the GEMM tile loader and the extra Q6_K segment dispatch; 2-byte/8-byte vector loads in the loaders recovered ~0.5%.

Correctness of this round: Metal-vs-CPU test on a synthetic Q4_K_M-like model (Q4_K q/k/o/gate/up, Q6_K v/down/embeddings) within 1e-4 for decode and 1e-3 for prefill — a planted −32→−31 bug in the Q6_K kernel fails it at 2e-2. Greedy output on Metal identical to `llama-simple -ngl 99` for 1B Q4_K_M and Q4_0. Metal perplexity vs `llama-perplexity -ngl 99`: 1B Q4_K_M 7.6988 vs 7.7143 (previously 7.7358 as Q8_0), 1B Q4_0 8.9459 vs 8.9436, SmolLM2 Q4_K_M 12.8518 vs 12.8523.

#### Native 4-bit CPU kernels round (PR #12)

1. **Native K-quants.** `Q4_K` and `Q6_K` weights stay as stored (4.5 / 6.6 bits per weight instead of 8.5 as Q8_0) and run SDOT kernels against `Q8_K` activations (256-value super-blocks with per-16 sums), as in llama.cpp. Llama-3.2-1B Q4_K_M decode 52 → 82 tok/s (0.70x → 1.04x), and the model uses ~half the memory.
2. **Q4_0 repacked at load** into interleaved 4-row groups (`DType::Q4_0x4`, nibbles stored as signed 4-bit) through a new `Backend::pack_weight` hook. One 16-byte load feeds two rows of SDOT lanes; the four row results come out of one `vpaddq` and are scaled with one vector of f16 scales. Q4_0 decode kernels: 1.6x faster in isolation; 1B decode 74 → 87 tok/s (0.85x → 0.99x).
3. **i8mm (`SMMLA`) GEMM** on the repacked layout for batches: 3–6x faster than per-row SDOT for 2–31 rows, and used up to 192 rows for large matrices where it beats dequantize + Accelerate (1B Q4_0 pp128 0.80x → 0.93x; pp64 +65%). Small matrices keep the Accelerate path above 32 rows (it measured 25% faster there).
4. **Q5_0 expanded losslessly to Q8_0** (same scale, int8 values in −16..15): a native Q5_0 kernel was written and tested but measured 1.75x slower than the Q8_0 kernel on the M4, even for large matrices, so it is only a fallback. This also lets SmolLM2-135M Q4_K_M layers (Q5_0 + Q8_0 parts) fuse Q/K/V, and makes its Metal decode +17% and perplexity exact.
5. Metal receives the same values as before: `Q4_0x4` is unpacked to Q4_0 and K-quants are converted to Q8_0 at upload (perplexity bit-identical to the previous release for Q4_0 and Llama-3.2-1B Q4_K_M).

Correctness of this round: kernel tests against dequantized references (exact up to float rounding, with random bits for all scale/min fields); decode-path teacher forcing on the 1B and 135M Q4_K_M files picks llama.cpp's token at every position except one near-tie each (0.12 and 0.14 logits); greedy output on 1B Q4_0 identical to `llama-simple -ngl 0`. CPU perplexity vs `llama-perplexity -ngl 0` on LICENSE: 1B Q4_K_M 7.6986 vs 7.7390, 1B Q4_0 8.9458 vs 8.9573, 135M Q4_K_M 12.8534 vs 12.8884, Q4_0 15.6772 vs 15.6971.

#### Metal GEMM, fusion and F16 round (PR #11)

All measured, with interleaved A/B runs for decisions. Before it, Metal pp512 was 0.60x, F16 Metal decode 0.57x and CPU 4-bit decode 0.75–0.84x.

1. Metal quantized GEMM: 32x32 F32 tiles → 64x64 tiles with half-precision k-major weight tiles (1B pp512 996 → 1,388 tok/s). Rejected after A/B: register prefetching, half-precision activations, 8 simdgroups, a transposed Cᵀ formulation (3.6x slower), and a conflict-free weight-write mapping.
2. Metal: Q/K/V and gate/up fused into single matrices, a single RoPE dispatch, and residual adds folded into the output projections (17 → 10 dispatches per layer). A first version initialised GEMM accumulators from `y` and was 3x slower (register spills); the accumulate is now a staged epilogue.
3. Metal: F16 weights stay F16 (decode 136 → 221 tok/s on F16 files).
4. CPU: fused Q/K/V and gate/up for batches under 32 rows (decode +6%), zero-copy via row views; prefill keeps separate projections (fusion cost 10% there).
5. CPU: 2,048-row chunked dequantize+GEMM for prefill (1B pp128 +6%).
6. CPU: four-row Q4_0 decode kernel with the nibble offset folded into activation sums (+5–7%); not used for Q8_0, where it was slower.

#### Throughput

Apple M4 (4 performance + 6 efficiency cores), macOS, CPU only, 4 threads for both engines, SmolLM2-135M-Instruct. llama.cpp: `llama-bench -ngl 0 -p 128,512 -n 128 -r 3` (BLAS via Accelerate). rllm: prefill = `rllm perplexity --ctx {128,512}` (one forward pass per chunk), decode = `rllm generate --raw --max-tokens 128`, median of 3. Tokens/s:

| Weights | llama.cpp pp128 | rllm pp128 | llama.cpp pp512 | rllm pp512 | llama.cpp tg128 | rllm tg128 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 1,918 | **2,252** | 1,308 | **1,888** | **399** | 340 |
| Q4_0 | 1,969 | **2,232** | 1,318 | **1,903** | **568** | 368 |
| Q4_K_M | 1,378 | **2,232** | 1,108 | **1,876** | **364** | ~320 ¹ |
| Q5_K_M | 1,469 | **2,302** | 1,214 | **1,891** | **423** | ~320 ¹ |
| F16 | 1,162 | **2,161** | 1,257 | **1,874** | **132** | 94 |

¹ After the load-time Q8_0 conversion of K-quant weights (previously 135 tok/s); measured in separate runs in the same session.

Progress during P3 on the 41-token chat prompt (Q8_0): prefill 340 → ~1,050 tok/s (and ~1,900 tok/s at 512 tokens), decode 70 → ~340 tok/s.

**What changed and why it mattered** (profiled with macOS `sample`):
1. *Int8 decode kernels.* Activations are quantized to Q8 once per matrix-vector product and multiplied with Q8_0 / Q4_0 weights using the ARM `SDOT` instruction (16 int8 multiply-adds per instruction), as llama.cpp does.
2. *Accelerate GEMM for batches of 32+ rows.* Weights are dequantized and multiplied with `cblas_sgemm`, which runs on Apple's matrix units.
3. *Parallel overhead.* Small element-wise kernels no longer split across threads, matrix-vector products split into ~128 KiB tasks, the forward pass runs inside the Rayon pool (inner kernels use work-stealing instead of injecting jobs and blocking), and the default thread count is the number of performance cores. On this machine 4 threads beat 10 by ~1.6× in decode, because every synchronisation waits for the slowest (efficiency) core.
4. *Grouped-query attention.* All query heads sharing a KV head are processed in one pass over the cache, reading keys and values once instead of `num_heads / num_kv_heads` times.
5. *K-quant weights converted to Q8_0 at load* instead of F32 (2.4× faster decode, ~4× less memory; perplexity within 0.25% of llama.cpp).

**Remaining gaps:** decode is 15–35% behind llama.cpp (it repacks Q4_0 weights for wider SIMD kernels and uses native K-quant kernels and an F16 KV cache). Non-Apple platforms have no vendor BLAS (portable GEMM fallback) and x86 has no SIMD int8 kernels yet (portable scalar fallback). Measurements from this single machine are snapshots, not a formal benchmark; background load affects them noticeably.

#### Metal (Apple GPU, before this round)

Apple M4 (10-core GPU), `rllm --device metal bench --model … --prompt-tokens {128,512} --generate-tokens 128` (median of 3) vs `llama-bench -ngl 99`. Tokens/s:

| Model | Engine | pp128 | pp512 | tg128 |
| :--- | :--- | ---: | ---: | ---: |
| SmolLM2-135M Q8_0 | llama.cpp Metal | 9,879 | 10,838 | 347 |
| | rllm Metal | 6,127 | 6,518 | 270 |
| Llama-3.2-1B Q8_0 | llama.cpp CPU (`-ngl 0`) | 467 | 393 | 54 |
| | rllm CPU | 385 | 510 | 52 |
| | llama.cpp Metal | 1,598 | 1,658 | **67.5** |
| | rllm Metal | 986 | 987 | **67.3** |

For a 135M model, GPU decode is limited by per-token submission overhead and is slower than the CPU for both engines' best settings; at 1B, decode is memory-bound and rllm matches llama.cpp. Prefill on Metal is ~60% of llama.cpp's: profiling showed attention dominating at first (58% of prefill at 512 tokens), which the tiled kernel fixed (pp512 3,500 → 6,500 tok/s on 135M); the remaining gap is the GEMM kernel (a 64×32 tile variant was measured ~4% slower and not adopted).

Correctness on Metal: perplexity vs `llama-perplexity -ngl 99` — Q8_0 +0.02%, Q4_0 +0.02%, F16 +0.00%, Q4_K_M +0.57%, Q5_K_M +0.23% (K-quants are converted to Q8_0 at load; llama.cpp runs them natively); Llama-3.2-1B +0.006%. Greedy output identical to `llama-completion -ngl 99` for SmolLM2-135M and Llama-3.2-1B (4 prompts × 32 tokens each). Metal vs rllm CPU on synthetic models: max relative logit difference < 1e-4 (F32, Q8_0, Q4_0).

`rllm bench --model` mirrors llama-bench: pp = one forward pass over N random tokens, tg = per-token time of N single-token decode steps; `rllm perplexity` additionally spends time on CPU log-softmax and is not a throughput benchmark.

### Tuning knobs

- `--device cpu|metal` — where the LLM runs.
- `--lookup-draft N` / `--lookup-ngram M` (`generate`, `serve`) — prompt-lookup speculation with at most N drafts per step, matching suffixes of up to M tokens (default 3); off by default.
- `--threads N` / `RAYON_NUM_THREADS` — worker threads for every pool. The default on Apple Silicon has three parts:
  - the global pool uses the performance cores;
  - large prefill GEMMs use every core;
  - decode uses the performance cores, plus as many efficiency cores again for models with a hidden size of at least 1024.

  Elsewhere the default is all cores.
- `RLLM_TASK_BYTES` — weight bytes per parallel task in matrix-vector products (default 131072).

---

## 2. What the `bench` command measures today

`rllm-cli bench` runs four sections. Their current validity:

| Section | What it does | Status |
| :--- | :--- | :--- |
| Memory footprint table | Arithmetic estimate from the preset's parameter count and KV-cache size | **Estimate only.** Not a measured RSS. The presets are not real model configurations. |
| Micro-kernels (F32 GEMV, Q4_0 GEMV, RMSNorm, PagedAttention decode) | Times individual CPU kernels on random-shaped buffers | **Usable as relative kernel timings.** Kernels are un-tuned (scalar Q4_0 inner loop, no tiling), so absolute numbers are far from state of the art. |
| End-to-end decode (TTFT, per-token latency, throughput, batch scaling) | Runs `ContinuousBatchScheduler::step` on a synthetic model | **Mechanically correct, not citable.** Prefill and decode now compute the right thing (verified against a reference implementation), but on synthetic weights with an untiled GEMM. TTFT is the prefill step; decode latency excludes it. |
| Radix prefix cache (cold vs warm) | Submits the same prompt twice | **Meaningful as a relative figure.** The warm run reuses cached KV blocks and only prefills the uncached tail. |

---

## 3. Presets

The presets are synthetic configurations used for sizing. They are **not** the published configurations of any real model.

| Preset | Hidden | Intermediate | Layers | Q heads / KV heads | Vocab | Approx. params |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| `tiny` | 64 | 128 | 2 | 4 / 2 | 1,000 | < 1 M |
| `edge-4gb` | 1,536 | 4,096 | 12 | 12 / 4 | 32,000 | ~400 M |
| `1b` | 2,048 | 8,192 | 16 | 32 / 8 | 32,000 | ~1.1 B |

Run `cargo run --release -p rllm-cli -- bench --preset <name>` to print the exact configuration and the memory estimate.

---

## 4. Planned methodology

Once a real model runs correctly:

1. **Models:** one small LLaMA-family GGUF model in F32/F16, Q8_0 and Q4_0.
2. **Correctness gate:** logits match a reference implementation within tolerance before any timing is reported.
3. **Metrics:** prefill tokens/s, decode tokens/s, TTFT, per-token latency percentiles, peak RSS, at batch sizes 1/2/4/8.
4. **Prefix cache:** cold vs warm TTFT for a shared system prompt of 256–2,048 tokens. ✅ (`rllm bench --shared-prefix`, see section 1)
5. **Baseline:** llama.cpp on the same machine and the same model file.
6. **Reporting:** hardware, OS, Rust version, commit hash, and exact commands for every table.

---

## 5. Reproduce

```bash
# Real model (see README for the download command); add `--device metal` for the GPU
cargo run --release -p rllm-cli -- bench --model models/SmolLM2-135M-Instruct-Q8_0.gguf --prompt-tokens 512 --generate-tokens 128
cargo run --release -p rllm-cli -- perplexity --model models/SmolLM2-135M-Instruct-Q8_0.gguf --file LICENSE --ctx 512
cargo run --release -p rllm-cli -- generate --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --raw --prompt "Once upon a time" --temperature 0 --max-tokens 128
llama-bench -m models/SmolLM2-135M-Instruct-Q8_0.gguf -ngl 0 -p 128,512 -n 128
# Several sequences decoding together (aggregate tok/s)
cargo run --release -p rllm-cli -- --device metal bench --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt-tokens 128 --generate-tokens 64 --parallel 4
llama-batched-bench -m models/SmolLM2-135M-Instruct-Q8_0.gguf -ngl 99 -npp 128 -ntg 64 -npl 4
llama-perplexity -m models/SmolLM2-135M-Instruct-Q8_0.gguf -f LICENSE -c 128 -ngl 0

# Synthetic presets
cargo run --release -p rllm-cli -- bench --preset tiny --batch-size 4
cargo run --release -p rllm-cli -- bench --preset edge-4gb --batch-size 4 --prompt-tokens 64 --generate-tokens 16
```
