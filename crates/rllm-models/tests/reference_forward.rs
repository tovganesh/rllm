//! Numerical reference tests for `LlamaModel`.
//!
//! The engine's paged, batched forward pass is compared against a deliberately naive
//! reference implementation written with plain loops: dense causal attention over the
//! whole sequence, no KV cache, no paging, no backend kernels. Weights are seeded
//! pseudo-random values, so layout, indexing, RoPE-position or masking mistakes change
//! the logits and fail these tests.

use rllm_backend_cpu::CpuBackend;
use rllm_core::{backend::BlockTable, device::Device, dtype::DType, shape::Shape, tensor::Tensor};
use rllm_models::{FfnActivation, ForwardBatch, LlamaConfig, LlamaModel, ModelVariant};
use std::sync::Arc;

const TOL: f32 = 2e-4;

fn config() -> LlamaConfig {
    LlamaConfig {
        hidden_size: 32,
        intermediate_size: 48,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        num_hidden_layers: 2,
        vocab_size: 64,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        max_position_embeddings: 128,
        attention_head_dim: None,
        variant: Default::default(),
    }
}

fn model() -> LlamaModel<CpuBackend> {
    LlamaModel::new_seeded(config(), Arc::new(CpuBackend), 42).unwrap()
}

/// Deterministic values in `[-scale, scale)` (independent of the engine's initializer).
fn seeded(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Qwen-style attention: 16-wide heads (query width 64 > hidden 32), Q/K/V biases and
/// per-head Q/K RMSNorms.
fn qwen_model() -> LlamaModel<CpuBackend> {
    let cfg = LlamaConfig {
        attention_head_dim: Some(16),
        ..config()
    };
    let (q_dim, kv_dim, hd) = (cfg.q_dim(), cfg.num_key_value_heads * 16, 16);
    let mut m = LlamaModel::new_seeded(cfg, Arc::new(CpuBackend), 7).unwrap();
    let vec = |v: Vec<f32>| Some(Tensor::from_f32(&v, Shape::new(vec![v.len()]), Device::Cpu).unwrap());
    for (i, layer) in m.layers.iter_mut().enumerate() {
        let a = &mut layer.self_attn;
        let seed = 100 * i as u64;
        a.q_bias = vec(seeded(q_dim, seed + 1, 0.5));
        a.k_bias = vec(seeded(kv_dim, seed + 2, 0.5));
        a.v_bias = vec(seeded(kv_dim, seed + 3, 0.5));
        a.q_norm = vec(seeded(hd, seed + 4, 0.5).iter().map(|v| 1.0 + v).collect());
        a.k_norm = vec(seeded(hd, seed + 5, 0.5).iter().map(|v| 1.0 + v).collect());
    }
    m
}

// ───────────────────────────── naive reference ─────────────────────────────

fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_vec().unwrap()
}

/// `y = W x` for `W` stored `[out, in]`.
fn linear(w: &[f32], x: &[f32], out: usize) -> Vec<f32> {
    let inp = x.len();
    (0..out)
        .map(|j| (0..inp).map(|i| w[j * inp + i] * x[i]).sum())
        .collect()
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

/// Interleaved-pair RoPE with angles computed independently of the engine's tables.
fn rope(x: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    for head in x.chunks_mut(head_dim) {
        for i in 0..head_dim / 2 {
            let freq = 1.0f64 / (theta as f64).powf(2.0 * i as f64 / head_dim as f64);
            let (s, c) = (pos as f64 * freq).sin_cos();
            let (s, c) = (s as f32, c as f32);
            let (a, b) = (head[2 * i], head[2 * i + 1]);
            head[2 * i] = a * c - b * s;
            head[2 * i + 1] = a * s + b * c;
        }
    }
}

/// Logits for every position of `tokens`, computed without any caching.
fn reference_logits(m: &LlamaModel<CpuBackend>, tokens: &[u32]) -> Vec<Vec<f32>> {
    let c = &m.config;
    let (h, hd, q_dim) = (c.hidden_size, c.head_dim(), c.q_dim());
    let (nq, nkv) = (c.num_attention_heads, c.num_key_value_heads);
    let kv_dim = nkv * hd;
    let opt = |t: &Option<Tensor>| t.as_ref().map(f32s);
    let add = |x: &mut [f32], b: &Option<Vec<f32>>| {
        if let Some(b) = b {
            x.iter_mut().zip(b).for_each(|(x, b)| *x += b);
        }
    };
    let head_norm = |x: &mut Vec<f32>, w: &Option<Vec<f32>>| {
        if let Some(w) = w {
            *x = x
                .chunks(hd)
                .flat_map(|head| rms_norm(head, w, c.rms_norm_eps))
                .collect();
        }
    };
    let embed = f32s(&m.embed_tokens);

    let v = &c.variant;
    let emb_scale = v.embedding_scale.unwrap_or(1.0);
    let mut x: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| {
            embed[t as usize * h..(t as usize + 1) * h]
                .iter()
                .map(|e| e * emb_scale)
                .collect()
        })
        .collect();
    let att_scale = v.attention_scale.unwrap_or(1.0 / (hd as f32).sqrt());

    for (il, layer) in m.layers.iter().enumerate() {
        let window = c.layer_window(il);
        let theta = match window {
            Some(_) => v.rope_theta_local.unwrap_or(c.rope_theta),
            None => c.rope_theta,
        };
        let (wq, wk, wv, wo) = (
            f32s(&layer.self_attn.q_proj),
            f32s(&layer.self_attn.k_proj),
            f32s(&layer.self_attn.v_proj),
            f32s(&layer.self_attn.o_proj),
        );
        let (ln1, ln2) = (f32s(&layer.input_layernorm), f32s(&layer.post_attention_layernorm));
        let (wg, wu, wd) = (
            f32s(&layer.mlp.gate_proj),
            f32s(&layer.mlp.up_proj),
            f32s(&layer.mlp.down_proj),
        );

        let a = &layer.self_attn;
        let (bq, bk, bv) = (opt(&a.q_bias), opt(&a.k_bias), opt(&a.v_bias));
        let (nq_w, nk_w) = (opt(&a.q_norm), opt(&a.k_norm));

        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for (t, xt) in x.iter().enumerate() {
            let xn = rms_norm(xt, &ln1, c.rms_norm_eps);
            let mut q = linear(&wq, &xn, q_dim);
            let mut k = linear(&wk, &xn, kv_dim);
            let mut v = linear(&wv, &xn, kv_dim);
            add(&mut q, &bq);
            add(&mut k, &bk);
            add(&mut v, &bv);
            head_norm(&mut q, &nq_w);
            head_norm(&mut k, &nk_w);
            rope(&mut q, hd, t, theta);
            rope(&mut k, hd, t, theta);
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        for t in 0..x.len() {
            let mut attn = vec![0.0f32; q_dim];
            for head in 0..nq {
                let kvh = head / (nq / nkv);
                let q = &qs[t][head * hd..(head + 1) * hd];
                // Keys `t - window + 1 ..= t` with a sliding window.
                let first = window.map_or(0, |w| (t + 1).saturating_sub(w));
                let scores: Vec<f32> = (first..=t)
                    .map(|s| {
                        let k = &ks[s][kvh * hd..(kvh + 1) * hd];
                        q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * att_scale
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (i, e) in exps.iter().enumerate() {
                    let v = &vs[first + i][kvh * hd..(kvh + 1) * hd];
                    for d in 0..hd {
                        attn[head * hd + d] += e / sum * v[d];
                    }
                }
            }
            let mut proj = linear(&wo, &attn, h);
            if let Some(w) = &layer.attn_out_norm {
                proj = rms_norm(&proj, &f32s(w), c.rms_norm_eps);
            }
            for d in 0..h {
                x[t][d] += proj[d];
            }

            let xn = rms_norm(&x[t], &ln2, c.rms_norm_eps);
            let g = linear(&wg, &xn, c.intermediate_size);
            let u = linear(&wu, &xn, c.intermediate_size);
            let a: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(&g, u)| match v.ffn_activation {
                    FfnActivation::Silu => g / (1.0 + (-g).exp()) * u,
                    FfnActivation::GeluTanh => {
                        0.5 * g
                            * (1.0 + ((2.0f32 / std::f32::consts::PI).sqrt() * (g + 0.044715 * g * g * g)).tanh())
                            * u
                    }
                })
                .collect();
            let mut ffn = linear(&wd, &a, h);
            if let Some(w) = &layer.ffn_out_norm {
                ffn = rms_norm(&ffn, &f32s(w), c.rms_norm_eps);
            }
            for d in 0..h {
                x[t][d] += ffn[d];
            }
        }
    }

    let norm = f32s(&m.norm);
    let lm = f32s(&m.lm_head);
    x.iter()
        .map(|xt| linear(&lm, &rms_norm(xt, &norm, c.rms_norm_eps), c.vocab_size))
        .collect()
}

// ───────────────────────────── engine helpers ─────────────────────────────

struct Cache {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
}

fn cache(m: &LlamaModel<CpuBackend>, num_blocks: usize, block_size: usize) -> Cache {
    let shape = Shape::new(vec![
        num_blocks,
        m.config.num_key_value_heads,
        block_size,
        m.config.head_dim(),
    ]);
    let mk = || {
        (0..m.config.num_hidden_layers)
            .map(|_| Tensor::zeros(shape.clone(), DType::F32, Device::Cpu).unwrap())
            .collect::<Vec<_>>()
    };
    Cache { k: mk(), v: mk() }
}

fn rows(t: &Tensor) -> Vec<Vec<f32>> {
    let vocab = *t.dims().last().unwrap();
    f32s(t).chunks(vocab).map(|r| r.to_vec()).collect()
}

fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    let max_err = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < TOL, "{what}: max abs error {max_err} exceeds {TOL}");
}

const TOKENS: [u32; 11] = [5, 17, 3, 42, 8, 8, 61, 0, 29, 13, 50];

// ───────────────────────────────── tests ─────────────────────────────────

#[test]
fn prefill_matches_reference_at_every_position() {
    check_prefill(&model());
}

/// Gemma-3-style decoder: GELU gate, scaled embeddings, a custom attention scale,
/// post-attention / post-MLP norms, and a 3-key sliding window with its own RoPE base on
/// every layer but the last of each pair (layer 0 local, layer 1 global).
fn gemma_model() -> LlamaModel<CpuBackend> {
    let cfg = LlamaConfig {
        attention_head_dim: Some(16),
        variant: ModelVariant {
            ffn_activation: FfnActivation::GeluTanh,
            embedding_scale: Some(1.7),
            attention_scale: Some(0.2),
            sliding_window: Some(3),
            sliding_window_pattern: 2,
            rope_theta_local: Some(37.0),
        },
        ..config()
    };
    let (h, hd) = (cfg.hidden_size, 16);
    let mut m = LlamaModel::new_seeded(cfg, Arc::new(CpuBackend), 9).unwrap();
    let vec = |v: Vec<f32>| Some(Tensor::from_f32(&v, Shape::new(vec![v.len()]), Device::Cpu).unwrap());
    for (i, layer) in m.layers.iter_mut().enumerate() {
        let seed = 50 * i as u64;
        layer.self_attn.q_norm = vec(seeded(hd, seed + 1, 0.5).iter().map(|v| 1.0 + v).collect());
        layer.self_attn.k_norm = vec(seeded(hd, seed + 2, 0.5).iter().map(|v| 1.0 + v).collect());
        layer.attn_out_norm = vec(seeded(h, seed + 3, 0.5).iter().map(|v| 1.0 + v).collect());
        layer.ffn_out_norm = vec(seeded(h, seed + 4, 0.5).iter().map(|v| 1.0 + v).collect());
    }
    m
}

#[test]
fn gemma_style_decoder_matches_reference() {
    let m = gemma_model();
    assert_eq!(m.config.layer_window(0), Some(3));
    assert_eq!(m.config.layer_window(1), None);
    check_prefill(&m);
    check_prefill_then_decode(&m);
}

#[test]
fn qwen_style_attention_matches_reference() {
    let m = qwen_model();
    check_prefill(&m);
    check_prefill_then_decode(&m);
}

fn check_prefill(m: &LlamaModel<CpuBackend>) {
    let expected = reference_logits(m, &TOKENS);

    let block_size = 4;
    // Deliberately scrambled, non-contiguous physical blocks.
    let table = BlockTable {
        block_size,
        block_ids: vec![6, 1, 4],
    };
    let mut c = cache(m, 8, block_size);
    let positions: Vec<usize> = (0..TOKENS.len()).collect();
    let tables = vec![table; TOKENS.len()];
    let all_rows: Vec<usize> = (0..TOKENS.len()).collect();

    let logits = m
        .forward(
            &ForwardBatch {
                tokens: &TOKENS,
                positions: &positions,
                block_tables: &tables,
                logits_rows: &all_rows,
            },
            &mut c.k,
            &mut c.v,
        )
        .unwrap();

    for (pos, (got, want)) in rows(&logits).iter().zip(&expected).enumerate() {
        assert_close(got, want, &format!("prefill position {pos}"));
    }
}

#[test]
fn prefill_then_decode_matches_reference() {
    check_prefill_then_decode(&model());
}

fn check_prefill_then_decode(m: &LlamaModel<CpuBackend>) {
    let expected = reference_logits(m, &TOKENS);
    let block_size = 4;
    let table = BlockTable {
        block_size,
        block_ids: vec![2, 7, 0],
    };
    let mut c = cache(m, 8, block_size);

    // Prefill the first 5 tokens, asking only for the last row's logits.
    let prompt = 5;
    let positions: Vec<usize> = (0..prompt).collect();
    let logits = m
        .forward(
            &ForwardBatch {
                tokens: &TOKENS[..prompt],
                positions: &positions,
                block_tables: &vec![table.clone(); prompt],
                logits_rows: &[prompt - 1],
            },
            &mut c.k,
            &mut c.v,
        )
        .unwrap();
    assert_eq!(logits.dims(), &[1, m.config.vocab_size]);
    assert_close(&rows(&logits)[0], &expected[prompt - 1], "prefill last row");

    // Decode the remaining tokens one at a time through the KV cache.
    for pos in prompt..TOKENS.len() {
        let logits = m
            .forward_decode(
                &[TOKENS[pos]],
                &mut c.k,
                &mut c.v,
                std::slice::from_ref(&table),
                &[pos + 1],
            )
            .unwrap();
        assert_close(&rows(&logits)[0], &expected[pos], &format!("decode position {pos}"));
    }
}

#[test]
fn mixed_batch_of_two_sequences_matches_reference() {
    let m = model();
    let seq_a: &[u32] = &TOKENS;
    let seq_b: &[u32] = &[9, 33, 1, 60, 21, 7];
    let exp_a = reference_logits(&m, seq_a);
    let exp_b = reference_logits(&m, seq_b);

    let block_size = 4;
    let table_a = BlockTable {
        block_size,
        block_ids: vec![5, 0, 9],
    };
    let table_b = BlockTable {
        block_size,
        block_ids: vec![3, 8],
    };
    let mut c = cache(&m, 10, block_size);

    // Step 1: prefill A[..7] and B[..4] together in one call.
    let (pa, pb) = (7, 4);
    let mut tokens = seq_a[..pa].to_vec();
    tokens.extend_from_slice(&seq_b[..pb]);
    let mut positions: Vec<usize> = (0..pa).collect();
    positions.extend(0..pb);
    let mut tables = vec![table_a.clone(); pa];
    tables.extend(vec![table_b.clone(); pb]);
    let logits = m
        .forward(
            &ForwardBatch {
                tokens: &tokens,
                positions: &positions,
                block_tables: &tables,
                logits_rows: &[pa - 1, pa + pb - 1],
            },
            &mut c.k,
            &mut c.v,
        )
        .unwrap();
    let r = rows(&logits);
    assert_close(&r[0], &exp_a[pa - 1], "batched prefill A");
    assert_close(&r[1], &exp_b[pb - 1], "batched prefill B");

    // Step 2: decode both sequences together (different positions per sequence).
    for step in 0..2 {
        let (ia, ib) = (pa + step, pb + step);
        let logits = m
            .forward_decode(
                &[seq_a[ia], seq_b[ib]],
                &mut c.k,
                &mut c.v,
                &[table_a.clone(), table_b.clone()],
                &[ia + 1, ib + 1],
            )
            .unwrap();
        let r = rows(&logits);
        assert_close(&r[0], &exp_a[ia], &format!("batched decode A pos {ia}"));
        assert_close(&r[1], &exp_b[ib], &format!("batched decode B pos {ib}"));
    }
}

#[test]
fn forward_rejects_out_of_range_positions_instead_of_panicking() {
    let m = model();
    let mut c = cache(&m, 2, 4);
    let table = BlockTable {
        block_size: 4,
        block_ids: vec![0, 1],
    };

    // Position beyond the model's context window.
    let err = m.forward_decode(
        &[1],
        &mut c.k,
        &mut c.v,
        std::slice::from_ref(&table),
        &[m.config.max_position_embeddings + 1],
    );
    assert!(err.is_err());

    // Position not covered by the sequence's blocks.
    let err = m.forward_decode(&[1], &mut c.k, &mut c.v, &[table], &[9]);
    assert!(err.is_err());

    // Token outside the vocabulary.
    let table = BlockTable {
        block_size: 4,
        block_ids: vec![0],
    };
    let err = m.forward_decode(&[m.config.vocab_size as u32], &mut c.k, &mut c.v, &[table], &[1]);
    assert!(err.is_err());
}
