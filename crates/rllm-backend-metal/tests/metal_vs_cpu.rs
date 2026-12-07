//! Metal executor checked against the CPU executor on seeded synthetic models.
#![cfg(target_os = "macos")]

use rllm_backend_cpu::{
    ops::quant::{
        quantize_f32_to_q4_0, quantize_f32_to_q4_1, quantize_f32_to_q4_k, quantize_f32_to_q5_1, quantize_f32_to_q5_k,
        quantize_f32_to_q6_k, quantize_f32_to_q8_0,
    },
    CpuBackend,
};
use rllm_backend_metal::MetalLlama;
use rllm_core::{
    backend::BlockTable,
    device::Device,
    dtype::DType,
    storage::{CpuStorage, Storage},
    tensor::Tensor,
};
use rllm_models::{FfnActivation, ForwardBatch, LanguageModel, LlamaConfig, LlamaModel, ModelVariant};
use std::sync::Arc;

fn config() -> LlamaConfig {
    LlamaConfig {
        hidden_size: 64,
        intermediate_size: 160, // 5 blocks: odd block counts in the down projection
        num_attention_heads: 2,
        num_key_value_heads: 1,
        num_hidden_layers: 2,
        vocab_size: 96,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        max_position_embeddings: 256,
        attention_head_dim: None,
        variant: Default::default(),
    }
}

fn quantize(t: &Tensor, dtype: DType) -> Tensor {
    let data = t.to_vec::<f32>().unwrap();
    let mut bytes = vec![0u8; dtype.storage_bytes(data.len())];
    match dtype {
        DType::Q8_0 => quantize_f32_to_q8_0(&data, &mut bytes),
        DType::Q4_0 => {
            for (src, dst) in data.chunks(32).zip(bytes.chunks_mut(18)) {
                quantize_f32_to_q4_0(src, dst);
            }
        }
        DType::Q4_1 => bytes = quantize_f32_to_q4_1(&data),
        DType::Q5_1 => bytes = quantize_f32_to_q5_1(&data),
        DType::Q4_K => bytes = quantize_f32_to_q4_k(&data),
        DType::Q5_K => bytes = quantize_f32_to_q5_k(&data),
        DType::Q6_K => bytes = quantize_f32_to_q6_k(&data),
        _ => unreachable!(),
    }
    Tensor::new(
        t.shape().clone(),
        dtype,
        Device::Cpu,
        Storage::Cpu(CpuStorage::from_bytes(bytes)),
    )
}

/// 256-wide config for K-quants (whole 256-value super-blocks per row).
fn config_k() -> LlamaConfig {
    LlamaConfig {
        hidden_size: 256,
        intermediate_size: 512,
        ..config()
    }
}

fn model(dtype: DType) -> LlamaModel<CpuBackend> {
    model_with(config(), config_k(), dtype)
}

/// As [`model`] with explicit configs for the K-quant mix and the other formats.
fn model_with(cfg: LlamaConfig, cfg_k: LlamaConfig, dtype: DType) -> LlamaModel<CpuBackend> {
    if matches!(dtype, DType::Q4_K | DType::Q5_K) {
        return model_k_mixed(cfg_k, dtype);
    }
    let mut m = LlamaModel::new_seeded(cfg, Arc::new(CpuBackend), 11).unwrap();
    if dtype != DType::F32 {
        m.embed_tokens = quantize(&m.embed_tokens, dtype);
        m.lm_head = quantize(&m.lm_head, dtype);
        for l in &mut m.layers {
            for w in [
                &mut l.self_attn.q_proj,
                &mut l.self_attn.k_proj,
                &mut l.self_attn.v_proj,
                &mut l.self_attn.o_proj,
                &mut l.mlp.gate_proj,
                &mut l.mlp.up_proj,
                &mut l.mlp.down_proj,
            ] {
                *w = quantize(w, dtype);
            }
        }
        m.fuse_projections().unwrap();
        m.pack_for_backend().unwrap();
    }
    m
}

/// Q4_K_M-like mix: `main` (Q4_K or Q5_K) q/k/o/gate/up, Q6_K v/down and LM head, so
/// fused Q/K/V has mixed formats (two segments on Metal). The embedding table is Q6_K
/// for Q4_K and Q5_K for Q5_K (covering both embedding kernels).
fn model_k_mixed(cfg: LlamaConfig, main: DType) -> LlamaModel<CpuBackend> {
    let mut m = LlamaModel::new_seeded(cfg, Arc::new(CpuBackend), 11).unwrap();
    let embed = if main == DType::Q5_K { DType::Q5_K } else { DType::Q6_K };
    m.embed_tokens = quantize(&m.embed_tokens, embed);
    m.lm_head = quantize(&m.lm_head, DType::Q6_K);
    for l in &mut m.layers {
        for w in [
            &mut l.self_attn.q_proj,
            &mut l.self_attn.k_proj,
            &mut l.self_attn.o_proj,
            &mut l.mlp.gate_proj,
            &mut l.mlp.up_proj,
        ] {
            *w = quantize(w, main);
        }
        for w in [&mut l.self_attn.v_proj, &mut l.mlp.down_proj] {
            *w = quantize(w, DType::Q6_K);
        }
    }
    m.fuse_projections().unwrap();
    m.pack_for_backend().unwrap();
    m
}

fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale
}

/// Prefill 48 rows of two sequences (tiled kernel), then decode single tokens
/// (matrix-vector kernel), comparing logits at every step. The CPU reference always
/// runs batches of 32+ rows (and requests logits for every row) so that it, like Metal,
/// uses F32 activations; single-row CPU decode would quantize activations to Q8.
/// `prefill_tol` is looser: the Metal prefill GEMM multiplies half-precision weight and
/// activation tiles and the prefill attention stages keys/values as half (as llama.cpp's
/// Metal backend does), whereas the CPU reference uses F32.
fn check(dtype: DType, tol: f32, prefill_tol: f32) {
    check_kv(dtype, DType::F32, tol, prefill_tol);
}

/// As [`check`], with both executors using a `kv` KV cache.
fn check_kv(dtype: DType, kv: DType, tol: f32, prefill_tol: f32) {
    check_model(
        &|| {
            let mut m = model(dtype);
            m.kv_dtype = kv;
            m
        },
        &format!("{dtype:?}"),
        tol,
        prefill_tol,
    );
}

/// The comparison of [`check`] for models built by `model` (called once per reference).
fn check_model(model: &dyn Fn() -> LlamaModel<CpuBackend>, dtype: &str, tol: f32, prefill_tol: f32) {
    if !MetalLlama::is_available() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let cpu = model();
    let gpu = MetalLlama::from_cpu_model(&cpu).unwrap();
    let block = 16;
    cpu.init_kv_cache(12, block).unwrap();
    gpu.init_kv_cache(12, block).unwrap();
    let ta = BlockTable {
        block_size: block,
        block_ids: vec![7, 2, 9, 0],
    };
    let tb = BlockTable {
        block_size: block,
        block_ids: vec![5, 11, 3],
    };

    let (la, lb) = (33usize, 15usize);
    let mut tokens: Vec<u32> = (0..la as u32).map(|i| (i * 7 + 3) % 96).collect();
    tokens.extend((0..lb as u32).map(|i| (i * 13 + 1) % 96));
    let mut positions: Vec<usize> = (0..la).collect();
    positions.extend(0..lb);
    let mut tables = vec![ta.clone(); la];
    tables.extend(vec![tb.clone(); lb]);
    let rows: Vec<usize> = (0..la + lb).collect();
    let batch = ForwardBatch {
        tokens: &tokens,
        positions: &positions,
        block_tables: &tables,
        logits_rows: &rows,
    };
    let d = max_rel_diff(
        &gpu.forward_cached(&batch).unwrap(),
        &cpu.forward_cached(&batch).unwrap(),
    );
    assert!(d < prefill_tol, "{dtype} prefill: relative diff {d}");

    // Decode: compare Metal against a CPU *prefill* of the full sequence so that both
    // use F32 activations (single-row CPU decode quantizes activations).
    let mut seq_a: Vec<u32> = tokens[..la].to_vec();
    for step in 0..4 {
        let tok = (step * 11 + 5) as u32 % 96;
        seq_a.push(tok);
        let pos = seq_a.len() - 1;
        let g = gpu
            .forward_cached(&ForwardBatch {
                tokens: &[tok],
                positions: &[pos],
                block_tables: std::slice::from_ref(&ta),
                logits_rows: &[0],
            })
            .unwrap();
        let fresh = model();
        fresh.init_kv_cache(12, block).unwrap();
        let p: Vec<usize> = (0..seq_a.len()).collect();
        let all = fresh
            .forward_cached(&ForwardBatch {
                tokens: &seq_a,
                positions: &p,
                block_tables: &vec![ta.clone(); seq_a.len()],
                logits_rows: &p,
            })
            .unwrap();
        let vocab = cpu.config.vocab_size;
        let c = &all[pos * vocab..(pos + 1) * vocab];
        let d = max_rel_diff(&g, c);
        assert!(d < tol, "{dtype} decode step {step}: relative diff {d}");
    }
}

#[test]
fn metal_matches_cpu_f32() {
    // Prefill attention stages keys/values in half precision (as llama.cpp's Metal flash
    // attention does with its F16 KV cache), hence the looser prefill bound.
    check(DType::F32, 1e-4, 5e-4);
}

#[test]
fn metal_matches_cpu_q8_0() {
    check(DType::Q8_0, 1e-4, 1e-3);
}

#[test]
fn metal_matches_cpu_q4_0() {
    check(DType::Q4_0, 1e-4, 1e-3);
}

#[test]
fn metal_matches_cpu_q4_1() {
    check(DType::Q4_1, 1e-4, 1e-3);
}

#[test]
fn metal_matches_cpu_q5_1() {
    check(DType::Q5_1, 1e-4, 1e-3);
}

#[test]
fn metal_matches_cpu_q4_k_q6_k_mixed() {
    check(DType::Q4_K, 1e-4, 1e-3);
}

#[test]
fn metal_matches_cpu_q5_k_q6_k_mixed() {
    check(DType::Q5_K, 1e-4, 1e-3);
}

/// Qwen-style attention: 64- and 128-wide heads with 2 query heads (query width > hidden
/// 64), Q/K/V biases (Qwen2) and per-head Q/K RMSNorms (Qwen3), Q8_0 weights.
#[test]
fn metal_matches_cpu_qwen_attention() {
    for hd in [64, 128] {
        let make = || {
            let cfg = LlamaConfig {
                attention_head_dim: Some(hd),
                ..config()
            };
            let (q_dim, kv_dim) = (cfg.q_dim(), cfg.num_key_value_heads * hd);
            let mut m = model_with(cfg, config_k(), DType::Q8_0);
            let vec = |len: usize, seed: usize, base: f32| {
                let v: Vec<f32> = (0..len)
                    .map(|i| base + (((i * 31 + seed * 17) % 41) as f32 / 41.0 - 0.5))
                    .collect();
                Some(Tensor::from_f32(&v, rllm_core::shape::Shape::new(vec![len]), Device::Cpu).unwrap())
            };
            for (i, l) in m.layers.iter_mut().enumerate() {
                let a = &mut l.self_attn;
                a.q_bias = vec(q_dim, 5 * i + 1, 0.0);
                a.k_bias = vec(kv_dim, 5 * i + 2, 0.0);
                a.v_bias = vec(kv_dim, 5 * i + 3, 0.0);
                a.q_norm = vec(hd, 5 * i + 4, 1.0);
                a.k_norm = vec(hd, 5 * i + 5, 1.0);
            }
            m
        };
        check_model(&make, &format!("qwen-style Q8_0, head dim {hd}"), 1e-4, 1e-3);
    }
}

/// Prefix reuse on Metal: a sequence whose first two KV blocks were written by another
/// sequence computes only its own suffix, and must produce the same logits as a full
/// prefill of its tokens into fresh blocks.
#[test]
fn metal_prefix_block_reuse_matches_full_prefill() {
    if !MetalLlama::is_available() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let gpu = MetalLlama::from_cpu_model(&model(DType::Q8_0)).unwrap();
    let block = 16;
    gpu.init_kv_cache(12, block).unwrap();
    let run = |tokens: &[u32], start: usize, ids: Vec<usize>| -> Vec<f32> {
        let table = BlockTable {
            block_size: block,
            block_ids: ids,
        };
        let positions: Vec<usize> = (start..start + tokens.len()).collect();
        let tables = vec![table; tokens.len()];
        gpu.forward_cached(&ForwardBatch {
            tokens,
            positions: &positions,
            block_tables: &tables,
            logits_rows: &[tokens.len() - 1],
        })
        .unwrap()
    };
    let a: Vec<u32> = (0..40u32).map(|i| (i * 7 + 3) % 96).collect();
    let mut b: Vec<u32> = a[..32].to_vec();
    b.extend([5u32, 9, 11, 2, 60, 44]);

    // Sequence A fills blocks 3 and 7 with the shared 32-token prefix (and block 1).
    run(&a, 0, vec![3, 7, 1]);
    // Sequence B reuses blocks 3 and 7 and computes only its 6 suffix tokens in block 9.
    let reused = run(&b[32..], 32, vec![3, 7, 9]);
    // Reference: B from scratch in unrelated blocks.
    let fresh = run(&b, 0, vec![0, 2, 4]);
    let d = max_rel_diff(&reused, &fresh);
    assert!(d < 1e-3, "prefix reuse: relative diff {d}");
}

/// F16 KV cache (the default for loaded models) on both executors. Both round keys and
/// values to half precision at the same point, so they still agree closely.
#[test]
fn metal_matches_cpu_q8_0_f16_kv() {
    check_kv(DType::Q8_0, DType::F16, 1e-3, 1e-3);
}

/// Decode at long context, where Metal splits each row's keys over several threadgroups
/// (chunks of 256) and combines the partials, batched with a short sequence whose
/// later chunks are empty. Compared with fresh CPU prefills of the full sequences.
/// Covers the grouped-query kernel at head dims 32, 64 and 128 (1, 2 and 4 values per
/// lane) and the per-query-head kernel (multi-head attention).
#[test]
fn metal_split_context_decode_matches_cpu() {
    if !MetalLlama::is_available() {
        eprintln!("skipping: no Metal device");
        return;
    }
    // (hidden, query heads, KV heads)
    for (hidden, heads, kv_heads) in [(64, 2, 1), (192, 3, 1), (256, 4, 2), (256, 2, 2)] {
        let cfg = LlamaConfig {
            hidden_size: hidden,
            num_attention_heads: heads,
            num_key_value_heads: kv_heads,
            max_position_embeddings: 1024,
            attention_head_dim: None,
            variant: Default::default(),
            ..config()
        };
        check_split_context_decode(cfg, |_| {});
    }
    // Gemma-style: 256-wide heads (GQA kernel, 4 query heads per KV head) and a 300-key
    // sliding window on alternate layers, which spans several 256-key decode chunks and
    // starts inside a 32-key prefill step.
    let gemma = LlamaConfig {
        hidden_size: 256,
        num_attention_heads: 4,
        num_key_value_heads: 1,
        max_position_embeddings: 1024,
        ..gemma_config(256, 300)
    };
    check_split_context_decode(gemma, gemma_norms);
}

/// Gemma-3-style configuration: GELU MLP, embedding and attention scales, a sliding
/// window of `window` keys on layer 0 of every 2 with its own RoPE base.
fn gemma_config(head_dim: usize, window: usize) -> LlamaConfig {
    LlamaConfig {
        attention_head_dim: Some(head_dim),
        variant: ModelVariant {
            ffn_activation: FfnActivation::GeluTanh,
            embedding_scale: Some(1.7),
            attention_scale: Some(0.11),
            sliding_window: Some(window),
            sliding_window_pattern: 2,
            rope_theta_local: Some(37.0),
        },
        ..config()
    }
}

/// Seeded per-head Q/K norms and post-attention / post-MLP norms (Gemma 3).
fn gemma_norms(m: &mut LlamaModel<CpuBackend>) {
    let (h, hd) = (m.config.hidden_size, m.config.head_dim());
    let vec = |len: usize, seed: usize| {
        let v: Vec<f32> = (0..len)
            .map(|i| 1.0 + (((i * 31 + seed * 17) % 41) as f32 / 41.0 - 0.5))
            .collect();
        Some(Tensor::from_f32(&v, rllm_core::shape::Shape::new(vec![len]), Device::Cpu).unwrap())
    };
    for (i, l) in m.layers.iter_mut().enumerate() {
        l.self_attn.q_norm = vec(hd, 4 * i + 1);
        l.self_attn.k_norm = vec(hd, 4 * i + 2);
        l.attn_out_norm = vec(h, 4 * i + 3);
        l.ffn_out_norm = vec(h, 4 * i + 4);
    }
}

/// Gemma-style decoder (see [`gemma_config`]) at head dims 64 and 256, with an 8-key
/// window (smaller than one 32-key step of the prefill attention kernel), Q8_0 weights.
/// Looser bounds than the other models: the post-norms rescale the attention and MLP
/// outputs to unit size, where in these seeded models they are otherwise tiny next to the
/// embeddings, so the half-precision K/V staging of the prefill attention kernel (see
/// `check`) shows up in the logits (and, through deeper layers' cached K/V, in decode).
/// Measured: prefill 1.2-1.5e-3, decode up to 1.0e-3; without post-norms 3e-4 and 3e-5.
/// A wrong window or activation gives differences of order 0.1-1.
#[test]
fn metal_matches_cpu_gemma_style() {
    for hd in [64, 256] {
        let make = || {
            let mut m = model_with(gemma_config(hd, 8), config_k(), DType::Q8_0);
            gemma_norms(&mut m);
            m
        };
        assert_eq!(make().config.layer_window(0), Some(8));
        assert_eq!(make().config.layer_window(1), None);
        check_model(&make, &format!("gemma-style Q8_0, head dim {hd}"), 2e-3, 3e-3);
    }
}

fn check_split_context_decode(cfg: LlamaConfig, prep: fn(&mut LlamaModel<CpuBackend>)) {
    let make = || {
        let mut m = LlamaModel::new_seeded(cfg.clone(), Arc::new(CpuBackend), 11).unwrap();
        m.kv_dtype = DType::F16;
        prep(&mut m);
        m
    };
    let gpu = MetalLlama::from_cpu_model(&make()).unwrap();
    let block = 16;
    gpu.init_kv_cache(64, block).unwrap();
    let long: Vec<u32> = (0..700u32).map(|i| (i * 31 + 7) % 96).collect();
    let short: Vec<u32> = (0..20u32).map(|i| (i * 13 + 1) % 96).collect();
    let ta = BlockTable {
        block_size: block,
        block_ids: (0..45).collect(),
    };
    let tb = BlockTable {
        block_size: block,
        block_ids: (50..52).collect(),
    };
    for (toks, t) in [(&long, &ta), (&short, &tb)] {
        let p: Vec<usize> = (0..toks.len()).collect();
        gpu.forward_cached(&ForwardBatch {
            tokens: toks,
            positions: &p,
            block_tables: &vec![t.clone(); toks.len()],
            logits_rows: &[0],
        })
        .unwrap();
    }
    // One decode step for both sequences in the same batch.
    let (na, nb) = (5u32, 9u32);
    let g = gpu
        .forward_cached(&ForwardBatch {
            tokens: &[na, nb],
            positions: &[long.len(), short.len()],
            block_tables: &[ta.clone(), tb.clone()],
            logits_rows: &[0, 1],
        })
        .unwrap();
    let vocab = cfg.vocab_size;
    for (row, (toks, next)) in [(&long, na), (&short, nb)].into_iter().enumerate() {
        let mut all = toks.clone();
        all.push(next);
        let cpu = make();
        cpu.init_kv_cache(64, block).unwrap();
        let p: Vec<usize> = (0..all.len()).collect();
        let t = BlockTable {
            block_size: block,
            block_ids: (0..all.len().div_ceil(block)).collect(),
        };
        let c = cpu
            .forward_cached(&ForwardBatch {
                tokens: &all,
                positions: &p,
                block_tables: &vec![t; all.len()],
                logits_rows: &[all.len() - 1],
            })
            .unwrap();
        let d = max_rel_diff(&g[row * vocab..(row + 1) * vocab], &c);
        let (h, nq, nkv) = (cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads);
        assert!(
            d < 2e-3,
            "hidden {h}, {nq}/{nkv} heads, row {row} (context {}): relative diff {d}",
            all.len()
        );
    }
}

/// Small batches use dedicated kernels: at 2-8 rows the few-row MMA GEMM (`mvm`) for
/// quantized weights and the multi-row matrix-vector kernels (`mv2`/`mv4`/`mv8`) for F16
/// (up to 4 rows) and F32 weights (up to 8), then up to 24 rows
/// the small-batch GEMMs (`mms`; `mmh` at 9-16 rows on matrices of 2048+ rows), then the
/// tiled GEMM with fused SwiGLU. The models here have 2112-row (2048 for K-quants)
/// gate/up matrices so `mmh` runs, and a 96-wide hidden size (3 blocks) so its
/// one-block-per-stage variant does too. Prefilling `m` tokens at once must match feeding them
/// one at a time through the single-row kernels, for every weight format (F16 weights
/// are exact roundings of the seeded F32 ones, which Metal uploads as F16). The bound
/// allows for the prefill attention kernel staging keys/values in half precision (see
/// `check`) and `mms` rounding activations to half; a wrong weight or activation index
/// gives differences of order 1.
#[test]
fn metal_small_batches_match_token_by_token() {
    let wide = LlamaConfig {
        hidden_size: 96,
        num_attention_heads: 3,
        num_key_value_heads: 1,
        intermediate_size: 1056,
        ..config()
    };
    let wide_k = LlamaConfig {
        intermediate_size: 1024,
        ..config_k()
    };
    let ms: Vec<usize> = (2..=9).chain([12, 16, 20, 24, 28, 32]).collect();
    check_small_batches(wide, wide_k, &ms);
}

/// As [`metal_small_batches_match_token_by_token`] with a 2048-wide hidden size, so the
/// accumulating output and down projections also run on `mmh` (the down projection with
/// an odd number of blocks: 3).
#[test]
fn metal_mmh_accumulating_projections_match_token_by_token() {
    let tall = LlamaConfig {
        hidden_size: 2048,
        num_attention_heads: 64,
        num_key_value_heads: 32,
        intermediate_size: 96,
        num_hidden_layers: 1,
        ..config()
    };
    let tall_k = LlamaConfig {
        hidden_size: 2048,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        intermediate_size: 256,
        num_hidden_layers: 1,
        ..config()
    };
    check_small_batches(tall, tall_k, &[9, 12, 16]);
}

fn check_small_batches(cfg: LlamaConfig, cfg_k: LlamaConfig, ms: &[usize]) {
    if !MetalLlama::is_available() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let wide = cfg.clone();
    let model = |dtype| model_with(cfg.clone(), cfg_k.clone(), dtype);
    let f16_model = || {
        let mut m = LlamaModel::new_seeded(wide.clone(), Arc::new(CpuBackend), 11).unwrap();
        let round = |t: &mut Tensor| {
            let v: Vec<f32> = t
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|&x| half::f16::from_f32(x).to_f32())
                .collect();
            *t = Tensor::from_f32(&v, t.shape().clone(), Device::Cpu).unwrap();
        };
        round(&mut m.embed_tokens);
        round(&mut m.lm_head);
        for l in &mut m.layers {
            for w in [
                &mut l.self_attn.q_proj,
                &mut l.self_attn.k_proj,
                &mut l.self_attn.v_proj,
                &mut l.self_attn.o_proj,
                &mut l.mlp.gate_proj,
                &mut l.mlp.up_proj,
                &mut l.mlp.down_proj,
            ] {
                round(w);
            }
        }
        m.fuse_projections().unwrap();
        m
    };
    let models = [
        ("f32", model(DType::F32)),
        ("f16", f16_model()),
        ("q8_0", model(DType::Q8_0)),
        ("q4_0", model(DType::Q4_0)),
        ("q4_1", model(DType::Q4_1)),
        ("q5_1", model(DType::Q5_1)),
        ("q4_k/q6_k", model(DType::Q4_K)),
        ("q5_k/q6_k", model(DType::Q5_K)),
    ];
    let mut worst = Vec::new();
    for (name, cpu) in models {
        let mut max_d = 0f32;
        let gpu = MetalLlama::from_cpu_model(&cpu).unwrap();
        let block = 16;
        gpu.init_kv_cache(4, block).unwrap();
        let vocab = cpu.config.vocab_size;
        for &m in ms {
            let tokens: Vec<u32> = (0..m as u32).map(|i| (i * 17 + m as u32) % 96).collect();
            let rows: Vec<usize> = (0..m).collect();
            let batched = gpu
                .forward_cached(&ForwardBatch {
                    tokens: &tokens,
                    positions: &rows,
                    block_tables: &vec![
                        BlockTable {
                            block_size: block,
                            block_ids: vec![0, 1]
                        };
                        m
                    ],
                    logits_rows: &rows,
                })
                .unwrap();
            let t1 = BlockTable {
                block_size: block,
                block_ids: vec![2, 3],
            };
            for (i, &tok) in tokens.iter().enumerate() {
                let single = gpu
                    .forward_cached(&ForwardBatch {
                        tokens: &[tok],
                        positions: &[i],
                        block_tables: std::slice::from_ref(&t1),
                        logits_rows: &[0],
                    })
                    .unwrap();
                let d = max_rel_diff(&batched[i * vocab..(i + 1) * vocab], &single);
                assert!(d < 1e-3, "{name} m={m} row {i}: relative diff {d}");
                max_d = max_d.max(d);
            }
        }
        worst.push(format!("{name} {max_d:.1e}"));
    }
    eprintln!("max relative diffs: {}", worst.join(", "));
}
