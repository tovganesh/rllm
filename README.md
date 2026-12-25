# `rllm`: LLM Inference & RAG Engine in Rust

[![CI](https://github.com/tovganesh/rllm/actions/workflows/ci.yml/badge.svg)](https://github.com/tovganesh/rllm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.89%2B-orange.svg)](https://www.rust-lang.org/)
[![Status](https://img.shields.io/badge/status-early%20prototype-yellow.svg)](#-project-status)

A modular, multi-backend LLM inference engine and hybrid RAG platform written in Rust from the ground up.

> [!WARNING]
> **`rllm` is an early-stage prototype.** It can load and run small LLaMA-, Qwen2/2.5-, Qwen3- and Gemma 3-architecture GGUF chat models and BERT-architecture GGUF embedding models on the CPU (ARM64 and x86_64) or an Apple GPU (Metal), with outputs verified against llama.cpp, and answer questions over indexed documents with cited sources. On an Apple M4 its CPU prompt processing is 1.3–3.3x faster than llama.cpp's CPU backend at 512 tokens, decode is at parity with llama.cpp or ahead on both CPU and Metal across Q8_0 / Q4_K_M / Q4_0 (CPU 0.97–1.08x), and Metal prompt processing is 0.94–1.10x of llama.cpp's Metal backend. See [Known Issues & Limitations](#-known-issues--limitations). Do not use it for anything beyond experimentation and development.

---

## 📍 Project Status

Legend: ✅ implemented · 🟡 partial / prototype · ⛔ stub · 📋 planned (no code yet)

### Core & Backends

| Component | Status | Notes |
| :--- | :---: | :--- |
| Tensor, `Shape`, `DType`, `Device`, `Backend` trait (`rllm-core`) | ✅ | Strided views exist, but CPU kernels assume contiguous inputs. |
| CPU F32 kernels: GEMV, RMSNorm, LayerNorm, RoPE, SwiGLU, GELU, softmax | ✅ | GEMV/dot use ARM NEON on `aarch64` and AVX2/FMA on x86_64 (runtime-detected), scalar elsewhere; Rayon-parallel. |
| CPU GEMM | ✅ / 🟡 | Batches of 32+ rows use Accelerate `cblas_sgemm` on macOS (Apple matrix units). Without a vendor BLAS, quantized and F16 weights stay on the integer / F16 kernels at every batch size (cache-blocked over activation rows); F32 weights use a portable row-parallel kernel (not cache-tiled). |
| Q4_0 / Q8_0 quantized linear layers | ✅ | Decode quantizes activations to Q8 and uses ARM `SDOT` int8 dot products (runtime-detected; scalar fallback); batches of 32+ rows dequantize and use the GEMM above. |
| Q4_K, Q5_K, Q6_K, Q5_0 weights (Q4_K_M / Q5_K_M files) | ✅ | Q4_K / Q5_K / Q6_K run natively on CPU (SDOT kernels on Q8_K activations, as llama.cpp; with i8mm, batches use `SMMLA` on weight rows unpacked on the fly) and Metal (dedicated matrix-vector kernels, K-quant GEMM tiles). Q5_0 is expanded losslessly to Q8_0. On CPU, Q4_0 is repacked into interleaved 4-row groups with SDOT decode and i8mm (`SMMLA`) batched kernels; Q8_0 batches use `SMMLA` on rows interleaved on the fly. |
| Q4_1, Q5_1 weights | ✅ | Native on CPU (SDOT decode kernels and i8mm `SMMLA` batches against Q8 activations with block sums for the offset) and Metal (matrix-vector, few-row MMA with the offset from an extra MMA of activation sums, and the GEMM tiles). On x86_64 with AVX2 they are requantized to Q8_0 tiles. |
| F16, BF16 weights | 🟡 | F16 linear and embedding weights stay F16 (NEON kernels widen in registers; Metal F16 kernels). BF16 becomes F32. |
| AVX2 / AVX-512 kernels | ✅ | AVX2 (+FMA, F16C), AVX-VNNI (Intel client CPUs since Alder Lake) and AVX-512 VNNI, runtime-detected: Q8_0 / Q4_0 / Q4_K / Q6_K weights repacked into 8-row interleaved tiles with AVX2 or `vpdpbusd` tile kernels (decode and prompts; Q5_K is requantized to Q8_0 tiles), int8 dot products for other cases, F16 weights and F16 KV attention, F32 dots. On 4-vCPU GitHub runners Llama-3.2-1B prompts run at 1.05–1.38x of llama.cpp and decode at 0.78–1.08x (SmolLM2: prompts 0.61–1.08x, decode 0.69–1.02x). No AMX kernels (llama.cpp uses AMX for Q8_0 / Q4_0 prompts on Intel Xeon 6900-series CPUs). |
| PagedAttention kernel (CPU) | ✅ | Causal prefill and batched decode; parallel over (row, head). |
| Metal executor (`--device metal`) | ✅ | Whole forward pass in one command buffer: F32 / F16 / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K matrix-vector, small-batch (2–32 tokens) and tiled `simdgroup_matrix` GEMM kernels, FlashAttention-style tiled prefill attention (half-precision K/V tiles, in-simdgroup online softmax), GPU-resident paged KV cache (F16 by default), split-context decode attention for long contexts. Perplexity within 0.02% of llama.cpp Metal and greedy output identical (SmolLM2-135M, Llama-3.2-1B). macOS only. |
| CUDA backend | 📋 | No crate yet. |

### Models

| Component | Status | Notes |
| :--- | :---: | :--- |
| LLaMA-architecture decoder (GQA, RoPE, SwiGLU, tied embeddings, LLaMA 3 RoPE frequency factors) | ✅ | Loads from GGUF. Greedy output matches llama.cpp token-for-token on SmolLM2-135M Q8_0 and Llama-3.2-1B Q4_0; in the other formats (F16, Q4_0, Q4_K_M, Q5_K_M) llama.cpp's greedy token is rllm's argmax or within a near-tie (teacher-forced tests), and perplexity is within 0.6%. |
| BERT embedding models (bge, MiniLM) | ✅ | Loaded from GGUF with a WordPiece tokenizer; mean or `[CLS]` pooling. Embeddings match llama.cpp (cosine ≥ 0.999999) for bge-small-en-v1.5 and all-MiniLM-L6-v2. |
| WordPiece tokenizer | ✅ | BERT basic tokenization (NFD, lower-casing, accent stripping, CJK splitting) and greedy longest-match. Matches `llama-tokenize` on a 23-case corpus. |
| GGUF reader | ✅ | Typed metadata, memory-mapped tensor data, `general.alignment`; `LlamaModel::from_gguf` / `GgufBundle::load`. Architectures: `llama`, `qwen2`, `qwen3`, `gemma3` (others, e.g. `gemma2`, `phi3`, are not supported yet). |
| Safetensors loader | 📋 | |
| Byte-level BPE tokenizer (from GGUF) | ✅ | Special tokens, `llama3` / `qwen2` / `smollm` / `gpt2` pre-tokenizers, streaming UTF-8 decode. Matches `llama-tokenize` on a 23-case corpus. |
| SentencePiece tokenizer (from GGUF, `tokenizer.ggml.model = llama`) | ✅ | Score-ordered merges, `<0xXX>` byte fallback, optional space prefix (Llama 2 / Mistral / TinyLlama / Gemma vocabularies). Matches `llama-tokenize` on Gemma 3's 262k vocabulary (27 cases) and the Llama 2 vocabulary (24 cases); a Llama-architecture SentencePiece model (stories15M) matches llama.cpp's perplexity to 0.05%. |
| Chat templates | ✅ | The model's Jinja template rendered with minijinja; ChatML fallback. |
| Legacy word-list tokenizer | 🟡 | Only used by synthetic test models. |
| Qwen2 / Qwen2.5 / Qwen3 (dense) architectures | ✅ | Q/K/V biases, per-head Q/K RMSNorm, head size independent of the hidden size, NeoX RoPE (Q/K weight rows reordered at load, so the kernels are unchanged). On Qwen2.5-0.5B and Qwen3-0.6B Q8_0, tokenizer and chat template match llama.cpp; perplexity is within 0.6% of llama.cpp on CPU and 0.02% on Metal; greedy output matches llama.cpp token-for-token on Metal, and on CPU llama.cpp's token is rllm's argmax or within 0.1 logits of it. |
| Gemma 3 (text) architecture | ✅ | CPU and Metal. GELU-gated MLP, post-attention / post-MLP norms, embeddings × √hidden, per-head Q/K norms, 512-token sliding window on 5 of every 6 layers (own RoPE base). On gemma-3-1b-it Q8_0: perplexity within 0.02% of llama.cpp at 512 tokens, and within 0.03% of an independent NumPy reference (`scripts/gemma3_reference.py`) at 1,024 tokens, where the window truncates (llama.cpp's own Gemma 3 perplexity is 2.4% above that reference there). Metal gives the same perplexities (+0.01% / 0.00%) and llama.cpp's Metal greedy completions exactly. |
| Phi / Mistral-native / DeepSeek architectures | 📋 | |

### Scheduler

| Component | Status | Notes |
| :--- | :---: | :--- |
| Paged KV block allocator with ref-counts | ✅ | |
| Radix-tree prefix cache | ✅ | Block-granular tree, ref-counted blocks, LRU leaf eviction. Blocks are shared as soon as they are computed, so concurrent requests reuse a common system prompt or chat history. Time to first token with a warm 2k-token prefix: 14x faster on CPU, 23x on Metal (Llama-3.2-1B). |
| Continuous batching (iteration-level) | ✅ | A dedicated engine thread steps the scheduler; each step mixes prefill of new sequences with decode of running ones, and preempts (recompute) under KV pressure. Requests receive tokens and a terminal event over their own channel; disconnecting cancels the sequence and frees its KV blocks. 8 concurrent requests run 2.8× faster than sequential on SmolLM2-135M. |
| Sampler (temperature, top-k, top-p, repetition penalty) | ✅ | |
| Speculative decoding | 🟡 | Prompt lookup (n-gram drafts from the sequence's own context, no draft model), opt-in with `--lookup-draft N`. Drafts are verified in the same batched forward pass. The output distribution is unchanged for any sampler, and the draft length adapts to measured pass costs and acceptance. 1.3–4.1× faster decode on Llama-3.2-1B when the answer copies its input (code edits, quoting); within 3% otherwise. Draft-model speculation is not implemented. |

### RAG

| Component | Status | Notes |
| :--- | :---: | :--- |
| Sliding-window chunker | ✅ | Word-based. |
| Okapi BM25 inverted index | ✅ | |
| HNSW vector index | ✅ | In-memory; no persistence or SQ8 quantization. |
| Reciprocal Rank Fusion | ✅ | |
| Reranker | 🟡 | Lexical keyword-coverage scorer, **not a neural cross-encoder**. |
| Relevance gating | ✅ | A passage is relevant if its lexical score ≥ 0.25 **or** its embedding cosine similarity ≥ a per-model threshold (bge 0.6, MiniLM 0.3, calibrated on a small set; override with `--min-dense-similarity`). Unrelated queries are refused without generation. |
| Grounded quote extraction | ✅ | Sentence-level keyword heuristics. |
| Answer generation | ✅ | A local or remote LLM answers from numbered source passages; `[n]` citations in the answer are verified, and a warning is returned when the answer cites nothing or cites a non-existent source. Without an LLM the answer is extractive. |

### Serving

| Component | Status | Notes |
| :--- | :---: | :--- |
| Axum HTTP server (`/health`, `/metrics`, `/v1/models`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/rag/index`, `/v1/rag/query`) | ✅ | With `--model <file.gguf>`, chat completions use the model's chat template and tokenizer, stop at end-of-turn tokens and report `finish_reason` / usage; errors use OpenAI's error format. With `--embedding-model <bert.gguf>`, `/v1/embeddings` and RAG use a real embedding model. |
| SSE streaming | ✅ | OpenAI `chat.completion.chunk` events, `stream_options.include_usage`, `data: [DONE]`; streamed text is identical to non-streamed text. |
| Limits & operations | ✅ | Queue cap with HTTP 429 + `Retry-After` (`--max-waiting`), `max_tokens` cap (`--max-tokens-limit`), parameter validation, 2 MiB body limit, Prometheus `/metrics`, graceful shutdown on SIGTERM/Ctrl-C. No authentication or rate limiting per client. |
| gRPC | 📋 | |
| Separate inference / RAG containers (Docker, Compose) | ✅ | Both run synthetic models. |

---

## 🐞 Known Issues & Limitations

The P0 correctness issues found in the initial review (stride-ignoring matmul on transposed weights, missing prefill, per-batch RoPE, prefix-cache block ownership, unbounded inputs, unaligned storage) have been fixed and are covered by numerical reference tests (`crates/rllm-models/tests/reference_forward.rs`, `crates/rllm-scheduler/tests/scheduler_behaviour.rs`).

Remaining limitations:

1. **Only LLaMA, Qwen2/2.5, Qwen3 (dense) and Gemma 3 (text) GGUF models load** (byte-level BPE or SentencePiece tokenizers). Gemma 2, Phi and mixture-of-experts models (e.g. Qwen3-MoE) are not supported yet.
2. **Performance gaps (Apple M4).** CPU: decode is ahead of llama.cpp's default settings (1B: 1.2–1.3x; F16 files 1.87x) and at parity with llama.cpp at its best thread count. CPU prompt processing is ahead (1B 128-token prompts 1.19x; 1.3–3.3x at 512 tokens and at long context). Metal: decode 0.98–1.07x at short context and 0.96–1.02x at 2k–8k context, prompt processing 0.94–0.97x on Llama-3.2-1B and 1.01–1.10x on SmolLM2, 8–64-token batches at 0.96–1.08x, and 2–8 sequences decoding together at 0.97–1.16x (`rllm bench --parallel`). No CUDA backend; Metal runs only on macOS. See [BENCHMARKS](docs/BENCHMARKS.md).
3. **BF16 files use 2× their size** (converted to F32). On x86_64, Q5_K / Q4_1 / Q5_1 weights are requantized to Q8_0 (no x86 tile layout for them).
4. **Small models rarely write `[n]` citations.** SmolLM2-135M answers correctly from the sources but usually without citation markers; the response then carries a warning. Dense thresholds are calibrated only for bge-small-en-v1.5 and all-MiniLM-L6-v2. The reranker is lexical, not a neural cross-encoder.
5. **No authentication, per-client rate limiting or TLS** — put rllm behind a reverse proxy for anything exposed. A single engine thread serves one model per process.
6. **The prefix cache shares whole blocks only** (no copy-on-write of partial blocks), and only exact prefixes: RAG prompts whose retrieved passages differ reuse just the instructions before them.
7. **Windows is lightly tested.** It builds and passes the unit tests with the MSVC toolchain (also in CI), and the SmolLM2 and Llama-3.2-1B tests pass there. The Qwen, Gemma and embedding model tests have not been run on it. On an i9-13900H and default settings, decode is 1.1–2.1x llama.cpp and prompts 0.58–1.29x; with both on 6 pinned P-core threads rllm is behind (see [BENCHMARKS](docs/BENCHMARKS.md)). Decode there uses the P-cores, plus E-cores for wider models. On other non-Apple CPUs, Intel hybrid CPUs under Linux included, the default is every logical processor, which may not be the fastest setting; pass `--threads` to choose. See [docs/HANDOVER.md](docs/HANDOVER.md).

---

## 🗺️ Roadmap

- **P0 — Correctness:** ✅ done — projection layout, causal prefill, per-token RoPE, prefix-cache block ownership, aligned storage, input bounds, numerical reference tests.
- **P1 — Real models:** ✅ done — GGUF loading, BPE and WordPiece tokenizers, chat templates, `rllm generate`, real-model chat completions, BERT embedding models, LLM-generated RAG answers with verified citations.
- **P2 — Serving:** ✅ done — dedicated engine thread with per-request channels, SSE streaming, cancellation on disconnect, queue/`max_tokens`/body limits with 429s, structured errors, Prometheus metrics, graceful shutdown.
- **P3 — Performance & backends:** 🟡 CPU and Metal done — int8 `SDOT` kernels, Accelerate GEMM, parallelism tuning, a spinning decode thread pool, small-batch (2–32 token) kernels, prompt-lookup speculative decoding, GQA-grouped attention, native Q4_K / Q5_K / Q6_K kernels on CPU and Metal, repacked Q4_0 with i8mm, a Metal executor with tiled attention, perplexity/greedy parity tests against llama.cpp CPU and Metal. GQA-shared Metal decode attention, native F16 weights. AVX2, AVX-VNNI and AVX-512 VNNI kernels with 8-row interleaved weight tiles on x86_64. i8mm K-quant prompt kernels. Native Q4_1 / Q5_1 kernels on CPU and Metal. Remaining (x86 CPU, see [docs/HANDOVER.md](docs/HANDOVER.md)): native x86 tiles for Q5_K / Q4_1 / Q5_1, thread counts on hybrid / SMT CPUs, small-model threading, AMX. Also remaining: CUDA.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the target design, [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for benchmark status and [docs/HANDOVER.md](docs/HANDOVER.md) for the working conventions and the open x86 CPU work.

---

## 🏗️ Workspace Layout

```text
rllm/
├── crates/
│   ├── rllm-core/          # Tensor, Shape, DType, Device, Backend trait, errors
│   ├── rllm-backend-cpu/   # CPU kernels (NEON/SDOT/i8mm, AVX2/AVX-VNNI/AVX-512 VNNI, quantized GEMV/GEMM, PagedAttention, norms, RoPE)
│   ├── rllm-backend-metal/ # Metal (Apple GPU) LLaMA executor + MSL kernels
│   ├── rllm-models/        # LLaMA decoder, BERT embedder, GGUF reader/loader, BPE + WordPiece tokenizers, chat templates
│   ├── rllm-scheduler/     # Block allocator, radix prefix cache, continuous batching, sampler
│   ├── rllm-rag/           # Chunker, HNSW, BM25, RRF fusion, lexical reranker, grounding
│   ├── rllm-server/        # Axum HTTP API
│   └── rllm-cli/           # `serve`, `generate`, `perplexity`, `bench`, `rag-demo`
├── docker/                 # Dockerfile.inference (port 8000), Dockerfile.rag (port 8080)
├── docker-compose.yml
└── docs/                   # ARCHITECTURE.md, BENCHMARKS.md, HANDOVER.md
```

---

## 🛠️ Local Development

### Prerequisites
- Rust 1.89+ (AVX-512 intrinsics in the x86 kernels; also required by locked dependencies). CI uses 1.99.1.
- Windows: use the MSVC toolchain (`x86_64-pc-windows-msvc`, Visual Studio Build Tools); see [docs/HANDOVER.md](docs/HANDOVER.md).

### Build & Test
```bash
cargo build --release
cargo test --workspace
cargo doc --workspace --no-deps --open
```

CI (`.github/workflows/ci.yml`) runs `cargo fmt --check`, `cargo clippy -D warnings` and the tests on macOS arm64 (including the Metal tests), Linux x86_64, Linux arm64 and Windows x86_64, plus a `cargo check` on the minimum supported Rust version (1.89). Tests that need GGUF files under `models/` skip themselves when the files are absent.

### Run a real model

Download a small LLaMA-architecture GGUF model, e.g. SmolLM2-135M-Instruct (~145 MB):

```bash
mkdir -p models
curl -L -o models/SmolLM2-135M-Instruct-Q8_0.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf

# Chat (applies the model's chat template)
cargo run --release -p rllm-cli -- generate --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "What is the boiling point of water at sea level?"

# Same on the Apple GPU (any subcommand accepts --device metal)
cargo run --release -p rllm-cli -- --device metal generate --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "What is the boiling point of water at sea level?"

# Raw completion, greedy
cargo run --release -p rllm-cli -- generate --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --raw --prompt "The capital of France is" --temperature 0

# OpenAI-compatible server
cargo run --release -p rllm-cli -- serve --service inference --addr 127.0.0.1:8000 \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'

# Streaming (server-sent events); Ctrl-C on the client cancels generation
curl -N localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true,"stream_options":{"include_usage":true}}'

# Prometheus metrics (queue, KV cache, tokens, TTFT, per-route requests)
curl -s localhost:8000/metrics
```

### Question answering over your documents (RAG)

```bash
curl -L -o models/bge-small-en-v1.5-q8_0.gguf \
  https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q8_0.gguf

# Built-in demo corpus
cargo run --release -p rllm-cli -- rag-demo \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --embedding-model models/bge-small-en-v1.5-q8_0.gguf \
  --query "At what temperature does water boil at sea level?"

# Server with chat, embeddings and RAG in one process
cargo run --release -p rllm-cli -- serve --service all --addr 127.0.0.1:8080 \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --embedding-model models/bge-small-en-v1.5-q8_0.gguf
```

`models/` is git-ignored. With the model files present, `cargo test --workspace` also runs the llama.cpp parity tests (`crates/rllm-models/tests/real_model.rs`, `real_embedding.rs`) and the RAG tests in `crates/rllm-rag/tests/real_rag.rs`.

### CLI
```bash
# Synthetic-weight benchmark (see docs/BENCHMARKS.md for caveats)
cargo run --release -p rllm-cli -- bench --preset tiny --batch-size 4

# RAG demo over a small built-in document set
cargo run --release -p rllm-cli -- rag-demo --query "What makes rllm enterprise grade and edge compatible?"

# HTTP server with a synthetic model (no download needed)
cargo run --release -p rllm-cli -- serve --service all --addr 127.0.0.1:8080 --model tiny
```

---

## 🐳 Docker

The inference engine and the RAG engine can run as separate containers. Without model files both use synthetic models (generated text is meaningless; lexical retrieval still works). To use real models, download them into `./models` (mounted read-only at `/models`) and uncomment the `RLLM_MODEL` / `RLLM_EMBEDDING_MODEL` lines in `docker-compose.yml`.

```bash
docker compose up --build
```

- `rllm-inference` → `http://localhost:8000` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/embeddings`)
- `rllm-rag` → `http://localhost:8080` (`/health`, `/v1/rag/index`, `/v1/rag/query`); retrieval runs here and answers are generated by `INFERENCE_URL=http://rllm-inference:8000`

```bash
curl -s -X POST http://localhost:8080/v1/rag/index -H "Content-Type: application/json" \
  -d '{"doc_id": "eiffel", "text": "The Eiffel Tower in Paris was completed in 1889 and is 330 metres tall."}' | jq

curl -s -X POST http://localhost:8080/v1/rag/query -H "Content-Type: application/json" \
  -d '{"query": "How tall is the tower in the French capital?", "top_k": 2, "max_tokens": 64}' | jq
```

---

## 📄 License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
