//! LLaMA-family decoder (LLaMA 2/3, SmolLM, Qwen2/2.5, Qwen3) with Grouped-Query
//! Attention (GQA) and PagedAttention decoding.
//!
//! Architecture variants are expressed through optional tensors: Q/K/V biases (Qwen2) and
//! per-head Q/K RMSNorms (Qwen3). Models whose RoPE rotates each head's two halves
//! (NeoX style, as in Qwen) have their Q/K weight rows reordered at load so the
//! adjacent-pair rotation used here gives the same attention scores.

use crate::config::{FfnActivation, LlamaConfig};
use crate::init::SyntheticInit;
use rllm_core::{
    backend::{Backend, BlockTable},
    dtype::DType,
    error::{Result, RllmError},
    shape::Shape,
    tensor::Tensor,
};
use std::sync::Arc;

/// Self-attention projection tensors ($Q, K, V, O$).
pub struct LlamaAttention {
    /// Fused `[q | k | v]` projection (see [`LlamaModel::fuse_projections`]); when set,
    /// `q_proj`, `k_proj` and `v_proj` are row views of it.
    pub qkv_proj: Option<Tensor>,
    pub q_proj: Tensor,
    pub k_proj: Tensor,
    pub v_proj: Tensor,
    pub o_proj: Tensor,
    /// Optional F32 biases added to the Q, K and V projections (Qwen2).
    pub q_bias: Option<Tensor>,
    pub k_bias: Option<Tensor>,
    pub v_bias: Option<Tensor>,
    /// Optional per-head RMSNorm weights `[head_dim]` applied to queries and keys before
    /// RoPE (Qwen3).
    pub q_norm: Option<Tensor>,
    pub k_norm: Option<Tensor>,
}

impl LlamaAttention {
    /// Attention block without biases or Q/K norms.
    pub fn new(q_proj: Tensor, k_proj: Tensor, v_proj: Tensor, o_proj: Tensor) -> Self {
        Self {
            qkv_proj: None,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: None,
            k_norm: None,
        }
    }
}

/// SwiGLU feed-forward multilayer perceptron tensors (Gate, Up, Down).
pub struct LlamaMlp {
    /// Fused `[gate | up]` projection; when set, `gate_proj` and `up_proj` are views of it.
    pub gate_up_proj: Option<Tensor>,
    pub gate_proj: Tensor,
    pub up_proj: Tensor,
    pub down_proj: Tensor,
}

/// Single transformer decoder layer.
pub struct LlamaDecoderLayer {
    pub input_layernorm: Tensor,
    pub self_attn: LlamaAttention,
    /// Pre-MLP RMSNorm (named after the Llama checkpoint; GGUF `ffn_norm`).
    pub post_attention_layernorm: Tensor,
    pub mlp: LlamaMlp,
    /// Optional RMSNorm of the attention output before the residual add (Gemma's
    /// `post_attention_norm`).
    pub attn_out_norm: Option<Tensor>,
    /// Optional RMSNorm of the MLP output before the residual add (Gemma's `post_ffw_norm`).
    pub ffn_out_norm: Option<Tensor>,
}

/// Autoregressive causal language model with PagedAttention support.
pub struct LlamaModel<B: Backend> {
    pub config: LlamaConfig,
    pub backend: Arc<B>,
    pub embed_tokens: Tensor,
    pub layers: Vec<LlamaDecoderLayer>,
    pub norm: Tensor,
    pub lm_head: Tensor,
    pub cos_table: Tensor,
    pub sin_table: Tensor,
    /// RoPE tables of the sliding-window layers when their base differs
    /// ([`crate::ModelVariant::rope_theta_local`]).
    pub local_rope: Option<(Tensor, Tensor)>,
    /// Storage type of the KV cache allocated by [`crate::LanguageModel::init_kv_cache`]:
    /// `F16` (default for loaded models, as in llama.cpp: half the memory and bandwidth)
    /// or `F32`. Executors that wrap this model (e.g. Metal) follow it.
    pub kv_dtype: DType,
    /// KV cache used by [`crate::LanguageModel::forward_cached`].
    pub(crate) kv_cache: std::sync::Mutex<crate::lm::KvCache>,
}

impl<B: Backend> LlamaModel<B> {
    /// Creates a synthetic model with deterministic pseudo-random weights
    /// (fixed seed) for benchmarking and tests.
    pub fn new_random(config: LlamaConfig, backend: Arc<B>) -> Result<Self> {
        Self::new_seeded(config, backend, 0x5EED)
    }

    /// Creates a synthetic model whose weights are drawn uniformly from
    /// `±1/sqrt(fan_in)` using the given seed. Norm weights are initialised around 1.
    pub fn new_seeded(config: LlamaConfig, backend: Arc<B>, seed: u64) -> Result<Self> {
        let dev = backend.device();
        let h = config.hidden_size;
        let head_dim = config.head_dim();
        let q_dim = config.q_dim();
        let kv_dim = config.num_key_value_heads * head_dim;
        let inter = config.intermediate_size;
        let mut init = SyntheticInit::new(seed);

        let embed_tokens = init.uniform(&[config.vocab_size, h], 1.0, dev)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            layers.push(LlamaDecoderLayer {
                input_layernorm: init.norm_weight(h, dev)?,
                self_attn: LlamaAttention::new(
                    init.linear(q_dim, h, dev)?,
                    init.linear(kv_dim, h, dev)?,
                    init.linear(kv_dim, h, dev)?,
                    init.linear(h, q_dim, dev)?,
                ),
                post_attention_layernorm: init.norm_weight(h, dev)?,
                mlp: LlamaMlp {
                    gate_up_proj: None,
                    gate_proj: init.linear(inter, h, dev)?,
                    up_proj: init.linear(inter, h, dev)?,
                    down_proj: init.linear(h, inter, dev)?,
                },
                attn_out_norm: None,
                ffn_out_norm: None,
            });
        }

        let norm = init.norm_weight(h, dev)?;
        let lm_head = init.linear(config.vocab_size, h, dev)?;

        let (cos_table, sin_table) = rope_tables(head_dim, config.max_position_embeddings, config.rope_theta, None)?;
        let local_rope = config
            .variant
            .rope_theta_local
            .map(|theta| rope_tables(head_dim, config.max_position_embeddings, theta, None))
            .transpose()?;

        let mut model = Self {
            config,
            backend,
            embed_tokens,
            layers,
            norm,
            lm_head,
            cos_table,
            sin_table,
            local_rope,
            // Synthetic models keep an F32 cache so tests can compare against exact
            // references; loaded models default to F16 (`LoadOptions::kv_dtype`).
            kv_dtype: DType::F32,
            kv_cache: Default::default(),
        };
        model.fuse_projections()?;
        model.pack_for_backend()?;
        Ok(model)
    }

    /// Lets the backend convert every linear weight into its preferred layout
    /// ([`Backend::pack_weight`]), then re-fuses the Q/K/V and gate/up projections so the
    /// fused matrices use the packed layout too (packing can also make the dtypes of a
    /// layer's parts agree, enabling fusion). A tied embedding table follows the output
    /// head. Idempotent.
    pub fn pack_for_backend(&mut self) -> Result<()> {
        let backend = self.backend.clone();
        let mut changed = false;
        let mut pack = |t: &mut Tensor| -> Result<()> {
            if let Some(p) = backend.pack_weight(t)? {
                *t = p;
                changed = true;
            }
            Ok(())
        };
        for layer in &mut self.layers {
            let (a, m) = (&mut layer.self_attn, &mut layer.mlp);
            for w in [
                &mut a.q_proj,
                &mut a.k_proj,
                &mut a.v_proj,
                &mut a.o_proj,
                &mut m.gate_proj,
                &mut m.up_proj,
                &mut m.down_proj,
            ] {
                pack(w)?;
            }
        }
        let tied = self.lm_head.storage().as_cpu()?.as_bytes().as_ptr()
            == self.embed_tokens.storage().as_cpu()?.as_bytes().as_ptr();
        pack(&mut self.lm_head)?;
        if tied {
            self.embed_tokens = self.lm_head.clone();
        }
        if changed {
            for layer in &mut self.layers {
                layer.self_attn.qkv_proj = None;
                layer.mlp.gate_up_proj = None;
            }
            self.fuse_projections()?;
        }
        Ok(())
    }

    /// Concatenates each layer's Q/K/V and gate/up weights into single matrices and
    /// re-points the individual projections at row views of them (no extra memory).
    /// The forward pass then runs one linear layer for Q/K/V and one for gate/up,
    /// quantizing activations once per fused matrix. Idempotent; call it again after
    /// replacing individual projection tensors. Layers whose parts differ in dtype or
    /// width are left unfused.
    pub fn fuse_projections(&mut self) -> Result<()> {
        for layer in &mut self.layers {
            let a = &mut layer.self_attn;
            if let Some(fused) = concat_rows(&[&a.q_proj, &a.k_proj, &a.v_proj])? {
                let (nq, nk) = (a.q_proj.dims()[0], a.k_proj.dims()[0]);
                let nv = a.v_proj.dims()[0];
                a.q_proj = fused.slice_rows(0, nq)?;
                a.k_proj = fused.slice_rows(nq, nk)?;
                a.v_proj = fused.slice_rows(nq + nk, nv)?;
                a.qkv_proj = Some(fused);
            }
            let m = &mut layer.mlp;
            if let Some(fused) = concat_rows(&[&m.gate_proj, &m.up_proj])? {
                let ng = m.gate_proj.dims()[0];
                let nu = m.up_proj.dims()[0];
                m.gate_proj = fused.slice_rows(0, ng)?;
                m.up_proj = fused.slice_rows(ng, nu)?;
                m.gate_up_proj = Some(fused);
            }
        }
        Ok(())
    }

    /// Single autoregressive decode step: one token per sequence.
    ///
    /// - `tokens`: the newest token of each sequence, `[batch_size]`.
    /// - `context_lens`: total tokens of each sequence **including** the new token, so the
    ///   new token sits at position `context_lens[b] - 1`.
    ///
    /// Returns logits `[batch_size, vocab_size]`.
    pub fn forward_decode(
        &self,
        tokens: &[u32],
        k_caches: &mut [Tensor],
        v_caches: &mut [Tensor],
        block_tables: &[BlockTable],
        context_lens: &[usize],
    ) -> Result<Tensor> {
        if context_lens.contains(&0) {
            return Err(RllmError::BackendError(
                "forward_decode: context length must be >= 1".to_string(),
            ));
        }
        let positions: Vec<usize> = context_lens.iter().map(|&l| l - 1).collect();
        let logits_rows: Vec<usize> = (0..tokens.len()).collect();
        self.forward(
            &ForwardBatch {
                tokens,
                positions: &positions,
                block_tables,
                logits_rows: &logits_rows,
            },
            k_caches,
            v_caches,
        )
    }

    /// General forward pass over a flattened batch of tokens from one or more sequences.
    ///
    /// Each row `i` is token `batch.tokens[i]` at absolute position `batch.positions[i]`
    /// of the sequence whose KV blocks are `batch.block_tables[i]`. The key/value of every
    /// row is written to the paged cache before attention, and row `i` attends to
    /// positions `0..=positions[i]` of its sequence — so passing all prompt tokens of a
    /// sequence performs causal **prefill**, and passing one token per sequence performs
    /// batched **decode**. Both can be mixed in one call.
    ///
    /// Returns logits `[batch.logits_rows.len(), vocab_size]` for the selected rows only.
    pub fn forward(
        &self,
        batch: &ForwardBatch<'_>,
        k_caches: &mut [Tensor],
        v_caches: &mut [Tensor],
    ) -> Result<Tensor> {
        // Run the whole pass on a Rayon worker: the many small parallel kernels inside
        // then use work-stealing instead of each injecting into the pool from outside
        // and blocking the caller.
        rayon::scope(|_| self.forward_inner(batch, k_caches, v_caches))
    }

    fn forward_inner(
        &self,
        batch: &ForwardBatch<'_>,
        k_caches: &mut [Tensor],
        v_caches: &mut [Tensor],
    ) -> Result<Tensor> {
        let num_rows = batch.tokens.len();
        let h = self.config.hidden_size;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.q_dim();
        let num_q_heads = self.config.num_attention_heads;
        let num_kv_heads = self.config.num_key_value_heads;
        let max_pos = self.config.max_position_embeddings;

        if num_rows == 0 {
            return Err(RllmError::BackendError("forward: empty batch".to_string()));
        }
        if batch.positions.len() != num_rows || batch.block_tables.len() != num_rows {
            return Err(RllmError::BackendError(format!(
                "forward: {} tokens but {} positions and {} block tables",
                num_rows,
                batch.positions.len(),
                batch.block_tables.len()
            )));
        }
        if k_caches.len() != self.layers.len() || v_caches.len() != self.layers.len() {
            return Err(RllmError::BackendError(format!(
                "forward: expected {} KV cache layers, got {} / {}",
                self.layers.len(),
                k_caches.len(),
                v_caches.len()
            )));
        }
        for (&pos, bt) in batch.positions.iter().zip(batch.block_tables) {
            if pos >= max_pos {
                return Err(RllmError::BackendError(format!(
                    "forward: position {} exceeds max_position_embeddings {}",
                    pos, max_pos
                )));
            }
            if pos / bt.block_size >= bt.block_ids.len() {
                return Err(RllmError::BackendError(format!(
                    "forward: position {} not covered by {} KV blocks",
                    pos,
                    bt.block_ids.len()
                )));
            }
        }
        if let Some(&bad) = batch.logits_rows.iter().find(|&&r| r >= num_rows) {
            return Err(RllmError::BackendError(format!(
                "forward: logits row {} out of range for {} rows",
                bad, num_rows
            )));
        }

        let context_lens: Vec<usize> = batch.positions.iter().map(|&p| p + 1).collect();
        let variant = &self.config.variant;
        let scale = variant.attention_scale.unwrap_or(1.0f32 / (head_dim as f32).sqrt());
        let eps = self.config.rms_norm_eps;

        // 1. Token embeddings -> [num_rows, hidden_size]
        let mut hidden = self.backend.embedding(&self.embed_tokens, batch.tokens)?;
        if let Some(s) = variant.embedding_scale {
            hidden.as_mut_f32_slice()?.iter_mut().for_each(|x| *x *= s);
        }

        // 2. Decoder layers
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = self
                .backend
                .rms_norm(&hidden, &layer.input_layernorm, self.config.rms_norm_eps)?;

            // Fused projections pay off for decode-sized batches (one activation
            // quantization, fewer parallel regions); for prefill-sized batches the separate
            // row views are faster (no column split, smaller GEMMs). Measured on an M4.
            let use_fused = num_rows < FUSED_MAX_ROWS;
            let attn = &layer.self_attn;
            let (mut q, mut k, mut v) = match attn.qkv_proj.as_ref().filter(|_| use_fused) {
                Some(qkv) => {
                    let fused = self.backend.linear(&normed, qkv)?;
                    let kv_dim = num_kv_heads * head_dim;
                    split_columns(&fused, &[q_dim, kv_dim, kv_dim], self.backend.device())?
                }
                None => (
                    self.backend.linear(&normed, &attn.q_proj)?,
                    self.backend.linear(&normed, &attn.k_proj)?,
                    self.backend.linear(&normed, &attn.v_proj)?,
                ),
            };
            for (x, bias) in [(&mut q, &attn.q_bias), (&mut k, &attn.k_bias), (&mut v, &attn.v_bias)] {
                if let Some(bias) = bias {
                    add_row_bias(x, bias)?;
                }
            }

            // Per-head Q/K RMSNorm (Qwen3): each head is one row of a [rows * heads, head_dim] view.
            let head_norm = |x: Tensor, heads: usize, w: &Option<Tensor>| -> Result<Tensor> {
                let flat = x.reshape(Shape::new(vec![num_rows * heads, head_dim]))?;
                let flat = match w {
                    Some(w) => self.backend.rms_norm(&flat, w, eps)?,
                    None => flat,
                };
                flat.reshape(Shape::new(vec![num_rows, heads, head_dim]))
            };
            q = head_norm(q, num_q_heads, &attn.q_norm)?;
            k = head_norm(k, num_kv_heads, &attn.k_norm)?;

            // Rotary embeddings, each row at its own absolute position (local layers may
            // use their own base).
            let window = self.config.layer_window(layer_idx);
            let (cos, sin) = match (&self.local_rope, window) {
                (Some((c, s)), Some(_)) => (c, s),
                _ => (&self.cos_table, &self.sin_table),
            };
            self.backend.rope(&mut q, &mut k, cos, sin, batch.positions)?;

            // Write every row's K and V into its sequence's physical cache slot (the
            // cache may be F32 or F16).
            let k_cache = &mut k_caches[layer_idx];
            let v_cache = &mut v_caches[layer_idx];
            write_kv(k_cache, k.as_f32_slice()?, batch, num_kv_heads, head_dim)?;
            write_kv(v_cache, v.as_f32_slice()?, batch, num_kv_heads, head_dim)?;

            // Causal paged attention: row i sees positions 0..=positions[i].
            let attn_out = self.backend.paged_attention_window(
                &q,
                k_cache,
                v_cache,
                batch.block_tables,
                &context_lens,
                scale,
                window,
            )?;

            let attn_flat = attn_out.reshape(Shape::new(vec![num_rows, q_dim]))?;
            let mut attn_proj = self.backend.linear(&attn_flat, &layer.self_attn.o_proj)?;
            if let Some(w) = &layer.attn_out_norm {
                attn_proj = self.backend.rms_norm(&attn_proj, w, eps)?;
            }
            add_inplace(&mut hidden, &attn_proj)?;

            // Pre-MLP RMSNorm + gated MLP (SiLU or GELU gate)
            let ffn_normed = self.backend.rms_norm(&hidden, &layer.post_attention_layernorm, eps)?;
            let inter = self.config.intermediate_size;
            let act = match (
                layer.mlp.gate_up_proj.as_ref().filter(|_| use_fused),
                variant.ffn_activation,
            ) {
                (Some(gu), activation) => {
                    let fused = self.backend.linear(&ffn_normed, gu)?;
                    glu_fused(&fused, inter, activation, self.backend.device())?
                }
                (None, FfnActivation::Silu) => {
                    let gate = self.backend.linear(&ffn_normed, &layer.mlp.gate_proj)?;
                    let up = self.backend.linear(&ffn_normed, &layer.mlp.up_proj)?;
                    self.backend.swiglu(&gate, &up)?
                }
                (None, FfnActivation::GeluTanh) => {
                    use rayon::prelude::*;
                    let mut gate = self.backend.linear(&ffn_normed, &layer.mlp.gate_proj)?;
                    let up = self.backend.linear(&ffn_normed, &layer.mlp.up_proj)?;
                    gate.as_mut_f32_slice()?
                        .par_chunks_mut(inter)
                        .zip(up.as_f32_slice()?.par_chunks(inter))
                        .for_each(|(g, u)| g.iter_mut().zip(u).for_each(|(g, &u)| *g = gelu_tanh(*g) * u));
                    gate
                }
            };
            let mut ffn_out = self.backend.linear(&act, &layer.mlp.down_proj)?;
            if let Some(w) = &layer.ffn_out_norm {
                ffn_out = self.backend.rms_norm(&ffn_out, w, eps)?;
            }
            add_inplace(&mut hidden, &ffn_out)?;
        }

        // 3. Final norm + LM head, only for the requested rows.
        let selected =
            if batch.logits_rows.len() == num_rows && batch.logits_rows.iter().enumerate().all(|(i, &r)| i == r) {
                hidden
            } else {
                let src = hidden.as_f32_slice()?;
                let mut rows = Vec::with_capacity(batch.logits_rows.len() * h);
                for &r in batch.logits_rows {
                    rows.extend_from_slice(&src[r * h..(r + 1) * h]);
                }
                Tensor::from_f32(
                    &rows,
                    Shape::new(vec![batch.logits_rows.len(), h]),
                    self.backend.device(),
                )?
            };
        let final_normed = self.backend.rms_norm(&selected, &self.norm, self.config.rms_norm_eps)?;
        self.backend.linear(&final_normed, &self.lm_head)
    }
}

/// Flattened batch of tokens for [`LlamaModel::forward`].
#[derive(Debug, Clone, Copy)]
pub struct ForwardBatch<'a> {
    /// Token ID of each row.
    pub tokens: &'a [u32],
    /// Absolute position of each row within its sequence.
    pub positions: &'a [usize],
    /// KV block table of the sequence each row belongs to.
    pub block_tables: &'a [BlockTable],
    /// Rows for which logits are returned (typically the last row of each sequence).
    pub logits_rows: &'a [usize],
}

/// Batches with fewer rows than this use the fused Q/K/V and gate/up projections.
const FUSED_MAX_ROWS: usize = 32;

/// Row-concatenates matrices with the same width and dtype into one contiguous tensor.
/// Returns `None` when they differ (the layer then stays unfused).
/// Copies each row's `[num_kv_heads, head_dim]` keys or values into its paged cache
/// slot, converting to the cache's storage type (F32 or F16).
fn write_kv(
    cache: &mut Tensor,
    src: &[f32],
    batch: &ForwardBatch<'_>,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    use half::slice::HalfFloatSliceExt;
    let dtype = cache.dtype();
    let storage = cache.storage_mut().as_cpu_mut()?;
    for (row, (&pos, bt)) in batch.positions.iter().zip(batch.block_tables).enumerate() {
        let block_stride = num_kv_heads * bt.block_size * head_dim;
        let phys_block_id = bt.block_ids[pos / bt.block_size];
        for kv_h in 0..num_kv_heads {
            let s = row * (num_kv_heads * head_dim) + kv_h * head_dim;
            let d = phys_block_id * block_stride + kv_h * (bt.block_size * head_dim) + (pos % bt.block_size) * head_dim;
            let src = &src[s..s + head_dim];
            match dtype {
                DType::F32 => storage.as_mut_slice::<f32>()[d..d + head_dim].copy_from_slice(src),
                DType::F16 => storage.as_mut_slice::<half::f16>()[d..d + head_dim].convert_from_f32_slice(src),
                other => {
                    return Err(RllmError::BackendError(format!(
                        "KV cache dtype {other} is not supported (use F32 or F16)"
                    )))
                }
            }
        }
    }
    Ok(())
}

fn concat_rows(parts: &[&Tensor]) -> Result<Option<Tensor>> {
    let cols = parts[0].dims()[1];
    let dtype = parts[0].dtype();
    if parts
        .iter()
        .any(|t| t.dims().len() != 2 || t.dims()[1] != cols || t.dtype() != dtype)
    {
        return Ok(None);
    }
    let rows: usize = parts.iter().map(|t| t.dims()[0]).sum();
    let mut bytes = Vec::with_capacity(dtype.storage_bytes(rows * cols));
    for t in parts {
        let len = dtype.storage_bytes(t.numel());
        bytes.extend_from_slice(&t.storage().as_cpu()?.as_bytes()[t.offset()..t.offset() + len]);
    }
    Ok(Some(Tensor::new(
        Shape::new(vec![rows, cols]),
        dtype,
        parts[0].device(),
        rllm_core::storage::Storage::Cpu(rllm_core::storage::CpuStorage::from_bytes(bytes)),
    )))
}

/// Splits the columns of `[rows, sum(widths)]` into three contiguous tensors.
fn split_columns(x: &Tensor, widths: &[usize; 3], dev: rllm_core::device::Device) -> Result<(Tensor, Tensor, Tensor)> {
    let total: usize = widths.iter().sum();
    let src = x.as_f32_slice()?;
    let rows = src.len() / total;
    let mut parts: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (p, &w) in parts.iter_mut().zip(widths) {
        p.reserve(rows * w);
    }
    for row in src.chunks_exact(total) {
        let mut off = 0;
        for (p, &w) in parts.iter_mut().zip(widths) {
            p.extend_from_slice(&row[off..off + w]);
            off += w;
        }
    }
    let t = |v: &Vec<f32>, w: usize| Tensor::from_f32(v, Shape::new(vec![rows, w]), dev);
    Ok((
        t(&parts[0], widths[0])?,
        t(&parts[1], widths[1])?,
        t(&parts[2], widths[2])?,
    ))
}

/// GELU with the tanh approximation (as in Gemma and llama.cpp's `ggml_gelu`).
#[inline]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + 0.044715 * x * x)).tanh())
}

/// RoPE cosine / sine tables `[max_positions, head_dim / 2]`.
pub(crate) fn rope_tables(
    head_dim: usize,
    max_positions: usize,
    theta: f32,
    freq_factors: Option<&[f32]>,
) -> Result<(Tensor, Tensor)> {
    let (cos, sin) =
        rllm_backend_cpu::ops::rope::precompute_rope_freqs_scaled(head_dim, max_positions, theta, freq_factors);
    let shape = Shape::new(vec![max_positions, head_dim / 2]);
    Ok((
        Tensor::from_f32(&cos, shape.clone(), rllm_core::device::Device::Cpu)?,
        Tensor::from_f32(&sin, shape, rllm_core::device::Device::Cpu)?,
    ))
}

/// Gated activation over a fused `[rows, 2 * inter]` gate/up output: `act(gate) * up`.
fn glu_fused(gu: &Tensor, inter: usize, act: FfnActivation, dev: rllm_core::device::Device) -> Result<Tensor> {
    match act {
        FfnActivation::Silu => swiglu_fused(gu, inter, dev),
        FfnActivation::GeluTanh => {
            use rayon::prelude::*;
            let src = gu.as_f32_slice()?;
            let rows = src.len() / (2 * inter);
            let mut out = vec![0f32; rows * inter];
            out.par_chunks_mut(inter)
                .zip(src.par_chunks(2 * inter))
                .for_each(|(o, r)| {
                    let (g, u) = r.split_at(inter);
                    for ((o, &g), &u) in o.iter_mut().zip(g).zip(u) {
                        *o = gelu_tanh(g) * u;
                    }
                });
            Tensor::from_f32(&out, Shape::new(vec![rows, inter]), dev)
        }
    }
}

/// SwiGLU over a fused `[rows, 2 * inter]` gate/up output: `silu(gate) * up`.
fn swiglu_fused(gu: &Tensor, inter: usize, dev: rllm_core::device::Device) -> Result<Tensor> {
    use rayon::prelude::*;
    let src = gu.as_f32_slice()?;
    let rows = src.len() / (2 * inter);
    let mut out = vec![0f32; rows * inter];
    out.par_chunks_mut(inter)
        .zip(src.par_chunks(2 * inter))
        .with_min_len((16 * 1024 / inter.max(1)).max(1))
        .for_each(|(o, r)| {
            let (g, u) = r.split_at(inter);
            for ((o, &g), &u) in o.iter_mut().zip(g).zip(u) {
                *o = g / (1.0 + (-g).exp()) * u;
            }
        });
    Tensor::from_f32(&out, Shape::new(vec![rows, inter]), dev)
}

/// Adds a `[cols]` bias to every row of `x` (`[rows, cols]`).
fn add_row_bias(x: &mut Tensor, bias: &Tensor) -> Result<()> {
    let b = bias.as_f32_slice()?;
    let x = x.as_mut_f32_slice()?;
    if b.is_empty() || !x.len().is_multiple_of(b.len()) {
        return Err(RllmError::BackendError(format!(
            "bias of {} values does not divide {} outputs",
            b.len(),
            x.len()
        )));
    }
    for row in x.chunks_exact_mut(b.len()) {
        for (y, &b) in row.iter_mut().zip(b) {
            *y += b;
        }
    }
    Ok(())
}

fn add_inplace(dst: &mut Tensor, src: &Tensor) -> Result<()> {
    let src = src.as_f32_slice()?;
    let dst = dst.as_mut_f32_slice()?;
    if src.len() != dst.len() {
        return Err(RllmError::BackendError(format!(
            "residual add: length mismatch {} vs {}",
            dst.len(),
            src.len()
        )));
    }
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
    Ok(())
}
