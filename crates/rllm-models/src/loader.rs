//! Loading LLaMA-family models from GGUF files.
//!
//! Supported `general.architecture` values:
//!
//! | Architecture | Models | Differences from `llama` |
//! | :--- | :--- | :--- |
//! | `llama` | LLaMA 2/3, SmolLM, Mistral-style exports | — |
//! | `qwen2` | Qwen2, Qwen2.5 | Q/K/V biases; NeoX RoPE |
//! | `qwen3` | Qwen3 (dense) | per-head Q/K RMSNorm; head size from `attention.key_length`; NeoX RoPE |
//! | `gemma3` | Gemma 3 (text) | as `qwen3`, plus post-attention / post-MLP RMSNorms, GELU gate, embeddings × √hidden, 5 sliding-window layers (own RoPE base) per global layer |
//!
//! NeoX RoPE rotates element `i` of a head with element `i + head_dim / 2`; the backends
//! rotate adjacent pairs. The loader reorders each head's Q and K weight rows (and their
//! biases and norm weights) so that adjacent pairs hold the NeoX pairs. Queries and keys
//! get the same reordering, so attention scores are unchanged.
//!
//! Weight types:
//!
//! | GGUF type | Handling |
//! | :--- | :--- |
//! | `F32` | used directly |
//! | `Q8_0`, `Q4_0`, `Q5_0`, `Q4_1`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K` | kept as stored for linear layers and the embedding table (native integer kernels) |
//! | `F16` | kept as F16 for linear / embedding weights (norms become F32) |
//! | `BF16` | converted to F32 at load |
//!
//! After loading, [`LlamaModel::pack_for_backend`] lets the backend repack weights into
//! its preferred layout (the CPU backend interleaves `Q4_0` rows for its SDOT / i8mm
//! kernels).

use crate::bpe::BpeTokenizer;
use crate::chat::ChatTemplate;
use crate::config::{FfnActivation, LlamaConfig, ModelVariant};
use crate::gguf::{GgmlType, GgufFile, GgufValue, MappedGguf};
use crate::llama::{rope_tables, LlamaAttention, LlamaDecoderLayer, LlamaMlp, LlamaModel};
use rllm_backend_cpu::ops::quant::{
    convert_bf16, convert_f16, dequantize_q4_0, dequantize_q4_1, dequantize_q4_k, dequantize_q5_0, dequantize_q5_1,
    dequantize_q5_k, dequantize_q6_k, dequantize_q8_0, quantize_f32_to_q8_0,
};
use rllm_core::{
    backend::Backend,
    device::Device,
    dtype::DType,
    error::{Result, RllmError},
    shape::Shape,
    storage::{CpuStorage, Storage},
    tensor::Tensor,
};
use std::path::Path;
use std::sync::Arc;
use tracing::info;

/// Options controlling how a GGUF model is loaded.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Cap on the context window (and RoPE table size). Defaults to the model's
    /// `context_length`.
    pub max_context: Option<usize>,
    /// Convert linear weights stored in quantized formats without a native kernel to
    /// Q8_0 at load instead of F32. Every quantized format the loader reads (Q8_0, Q4_0,
    /// Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K) now has native kernels, so this only matters
    /// for formats added later. Default: true.
    pub requantize_to_q8_0: bool,
    /// KV cache storage type: `F16` (default, as in llama.cpp) or `F32`.
    pub kv_dtype: DType,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            max_context: None,
            requantize_to_q8_0: true,
            kv_dtype: DType::F16,
        }
    }
}

impl LlamaConfig {
    /// Reads a LLaMA-architecture configuration from GGUF metadata.
    pub fn from_gguf(g: &GgufFile, opts: &LoadOptions) -> Result<Self> {
        let arch_kind = Arch::from_gguf(g)?;
        let arch = arch_kind.name();
        let key = |k: &str| format!("{arch}.{k}");

        let hidden_size = g.get_u64(&key("embedding_length"))? as usize;
        let num_attention_heads = g.get_u64(&key("attention.head_count"))? as usize;
        let num_key_value_heads = g
            .get(&key("attention.head_count_kv"))
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or(num_attention_heads);
        // The head size defaults to hidden / heads; Qwen3 and Gemma 3 set it explicitly.
        let key_length = g
            .get(&key("attention.key_length"))
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize);
        if num_attention_heads == 0 || (key_length.is_none() && !hidden_size.is_multiple_of(num_attention_heads)) {
            return Err(RllmError::ModelError(format!(
                "hidden size {hidden_size} not divisible by {num_attention_heads} heads"
            )));
        }
        let head_dim = key_length.unwrap_or(hidden_size / num_attention_heads);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(RllmError::ModelError(format!("invalid head size {head_dim}")));
        }
        for k in ["attention.value_length", "rope.dimension_count"] {
            if let Some(v) = g.get(&key(k)).and_then(GgufValue::as_u64) {
                if v as usize != head_dim {
                    return Err(RllmError::ModelError(format!(
                        "{arch}.{k} = {v} differs from the head size {head_dim}; not supported yet"
                    )));
                }
            }
        }

        let vocab_size = match g.get("tokenizer.ggml.tokens").and_then(GgufValue::as_array) {
            Some(tokens) => tokens.len(),
            None => g.get_u64(&key("vocab_size"))? as usize,
        };
        let context_length = g.get_u64(&key("context_length"))? as usize;
        let max_position_embeddings = opts.max_context.map_or(context_length, |cap| cap.min(context_length));
        let num_hidden_layers = g.get_u64(&key("block_count"))? as usize;

        let variant = match arch_kind {
            Arch::Gemma3 => ModelVariant {
                ffn_activation: FfnActivation::GeluTanh,
                embedding_scale: Some((hidden_size as f32).sqrt()),
                // As in llama.cpp: Gemma 3 27B (62 layers) scales queries by
                // 1/sqrt(hidden / heads), the other sizes by 1/sqrt(head_dim).
                attention_scale: (num_hidden_layers == 62)
                    .then(|| 1.0 / ((hidden_size / num_attention_heads) as f32).sqrt()),
                sliding_window: g
                    .get(&key("attention.sliding_window"))
                    .and_then(GgufValue::as_u64)
                    .map(|v| v as usize),
                // Five local layers, then one global layer.
                sliding_window_pattern: 6,
                rope_theta_local: Some(
                    g.get(&key("rope.freq_base_swa"))
                        .and_then(GgufValue::as_f64)
                        .unwrap_or(10000.0) as f32,
                ),
            },
            _ => ModelVariant::default(),
        };

        Ok(LlamaConfig {
            hidden_size,
            intermediate_size: g.get_u64(&key("feed_forward_length"))? as usize,
            num_attention_heads,
            num_key_value_heads,
            num_hidden_layers,
            vocab_size,
            rms_norm_eps: g.get_f64(&key("attention.layer_norm_rms_epsilon"))? as f32,
            rope_theta: g
                .get(&key("rope.freq_base"))
                .and_then(GgufValue::as_f64)
                .unwrap_or(10000.0) as f32,
            max_position_embeddings,
            attention_head_dim: (head_dim * num_attention_heads != hidden_size).then_some(head_dim),
            variant,
        })
    }
}

/// Decoder architectures the loader understands (`general.architecture`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// LLaMA 2/3, SmolLM and other `llama` exports.
    Llama,
    /// Qwen2 / Qwen2.5: Q/K/V biases, NeoX RoPE.
    Qwen2,
    /// Qwen3 dense: per-head Q/K norms, NeoX RoPE.
    Qwen3,
    /// Gemma 3 (text): per-head Q/K norms, post-attention / post-MLP norms, GELU,
    /// scaled embeddings, sliding-window local layers, NeoX RoPE.
    Gemma3,
}

impl Arch {
    /// Reads `general.architecture`.
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        match g.get_str("general.architecture")? {
            "llama" => Ok(Self::Llama),
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(Self::Qwen3),
            "gemma3" => Ok(Self::Gemma3),
            other => Err(RllmError::ModelError(format!(
                "Unsupported architecture '{other}' (supported: llama, qwen2, qwen3, gemma3)"
            ))),
        }
    }

    /// The GGUF metadata prefix.
    pub fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Gemma3 => "gemma3",
        }
    }

    /// Whether RoPE rotates each head's halves (NeoX) rather than adjacent pairs.
    pub fn neox_rope(self) -> bool {
        matches!(self, Self::Qwen2 | Self::Qwen3 | Self::Gemma3)
    }
}

impl<B: Backend> LlamaModel<B> {
    /// Loads a LLaMA-architecture model from a GGUF file.
    pub fn from_gguf(path: impl AsRef<Path>, backend: Arc<B>, opts: &LoadOptions) -> Result<Self> {
        let path = path.as_ref();
        let gguf = MappedGguf::open(path)?;
        let model = Self::from_mapped(&gguf, backend, opts)?;
        info!("Loaded model weights from {}", path.display());
        Ok(model)
    }

    /// Builds the model from an already opened GGUF file.
    pub fn from_mapped(gguf: &MappedGguf, backend: Arc<B>, opts: &LoadOptions) -> Result<Self> {
        let config = LlamaConfig::from_gguf(&gguf.header, opts)?;
        let dev = backend.device();
        if dev != Device::Cpu {
            return Err(RllmError::ModelError(
                "GGUF loading currently targets the CPU backend only".to_string(),
            ));
        }
        let arch = Arch::from_gguf(&gguf.header)?;
        let h = config.hidden_size;
        let head_dim = config.head_dim();
        let q_dim = config.q_dim();
        let (nq, nkv) = (config.num_attention_heads, config.num_key_value_heads);
        let kv_dim = nkv * head_dim;
        let inter = config.intermediate_size;

        let requant = opts.requantize_to_q8_0;
        let weight = |name: &str, shape: &[usize]| load_weight(gguf, name, shape, requant);
        let norm = |name: &str| load_tensor(gguf, name, &[h], false);
        // Optional F32 vector (biases, Q/K norms).
        let optional = |name: &str, len: usize| -> Result<Option<Tensor>> {
            match gguf.tensor_info(name) {
                Some(_) => Ok(Some(load_tensor(gguf, name, &[len], false)?)),
                None => Ok(None),
            }
        };
        // NeoX RoPE: reorder each head's rows so the rotated pairs are adjacent.
        let neox = arch.neox_rope();
        let rope_rows = |t: Tensor, heads: usize| -> Result<Tensor> {
            if neox {
                neox_to_adjacent_rows(&t, heads, head_dim)
            } else {
                Ok(t)
            }
        };
        let rope_vec = |t: Option<Tensor>, heads: usize| -> Result<Option<Tensor>> {
            t.map(|t| rope_rows(t.reshape(Shape::new(vec![heads * head_dim, 1]))?, heads))
                .transpose()?
                .map(|t| t.reshape(Shape::new(vec![heads * head_dim])))
                .transpose()
        };

        let embed_tokens = weight("token_embd.weight", &[config.vocab_size, h])?;
        let lm_head = if gguf.tensor_info("output.weight").is_some() {
            weight("output.weight", &[config.vocab_size, h])?
        } else {
            // Tied input/output embeddings.
            embed_tokens.clone()
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = |n: &str| format!("blk.{i}.{n}.weight");
            layers.push(LlamaDecoderLayer {
                input_layernorm: norm(&p("attn_norm"))?,
                self_attn: LlamaAttention {
                    q_proj: rope_rows(weight(&p("attn_q"), &[q_dim, h])?, nq)?,
                    k_proj: rope_rows(weight(&p("attn_k"), &[kv_dim, h])?, nkv)?,
                    v_proj: weight(&p("attn_v"), &[kv_dim, h])?,
                    o_proj: weight(&p("attn_output"), &[h, q_dim])?,
                    q_bias: rope_vec(optional(&format!("blk.{i}.attn_q.bias"), q_dim)?, nq)?,
                    k_bias: rope_vec(optional(&format!("blk.{i}.attn_k.bias"), kv_dim)?, nkv)?,
                    v_bias: optional(&format!("blk.{i}.attn_v.bias"), kv_dim)?,
                    q_norm: rope_vec(optional(&p("attn_q_norm"), head_dim)?, 1)?,
                    k_norm: rope_vec(optional(&p("attn_k_norm"), head_dim)?, 1)?,
                    qkv_proj: None,
                },
                post_attention_layernorm: norm(&p("ffn_norm"))?,
                mlp: LlamaMlp {
                    gate_up_proj: None,
                    gate_proj: weight(&p("ffn_gate"), &[inter, h])?,
                    up_proj: weight(&p("ffn_up"), &[inter, h])?,
                    down_proj: weight(&p("ffn_down"), &[h, inter])?,
                },
                attn_out_norm: optional(&p("post_attention_norm"), h)?,
                ffn_out_norm: optional(&p("post_ffw_norm"), h)?,
            });
        }
        let final_norm = norm("output_norm.weight")?;

        // Optional per-frequency RoPE scaling factors (LLaMA 3.1+).
        let mut freq_factors = match gguf.tensor_info("rope_freqs.weight") {
            Some(_) => Some(load_tensor(gguf, "rope_freqs.weight", &[head_dim / 2], false)?.to_vec::<f32>()?),
            None => None,
        };
        // Linear RoPE scaling (e.g. Gemma 3 4B+: positions / 8 in the global layers).
        let key = |k: &str| format!("{}.{k}", arch.name());
        let linear = gguf.header.get(&key("rope.scaling.type")).and_then(GgufValue::as_str) == Some("linear");
        if let Some(factor) = gguf
            .header
            .get(&key("rope.scaling.factor"))
            .and_then(GgufValue::as_f64)
            .filter(|&f| linear && f != 1.0)
        {
            let f = freq_factors.get_or_insert_with(|| vec![1.0; head_dim / 2]);
            f.iter_mut().for_each(|x| *x *= factor as f32);
        }
        let (cos_table, sin_table) = rope_tables(
            head_dim,
            config.max_position_embeddings,
            config.rope_theta,
            freq_factors.as_deref(),
        )?;
        // Local (sliding-window) layers use their own base and no scaling.
        let local_rope = config
            .variant
            .rope_theta_local
            .map(|theta| rope_tables(head_dim, config.max_position_embeddings, theta, None))
            .transpose()?;

        info!(
            "Model ({}): {} layers, hidden {}, {} heads / {} KV heads of {}, vocab {}, context {}",
            arch.name(),
            config.num_hidden_layers,
            h,
            config.num_attention_heads,
            config.num_key_value_heads,
            head_dim,
            config.vocab_size,
            config.max_position_embeddings
        );

        let mut model = LlamaModel {
            config,
            backend,
            embed_tokens,
            layers,
            norm: final_norm,
            lm_head,
            cos_table,
            sin_table,
            local_rope,
            kv_dtype: opts.kv_dtype,
            kv_cache: Default::default(),
        };
        model.fuse_projections()?;
        model.pack_for_backend()?;
        Ok(model)
    }
}

/// Loads a linear / embedding weight. Formats with native kernels (Q8_0, Q4_0, Q4_1,
/// Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, and F16 for 2-D weights) stay as stored; F32 and BF16 become F32; other
/// quantized formats become Q8_0 (or F32 when `requantize` is off).
pub(crate) fn load_weight(g: &MappedGguf, name: &str, shape: &[usize], requantize: bool) -> Result<Tensor> {
    let info = g
        .tensor_info(name)
        .ok_or_else(|| RllmError::ModelError(format!("Missing tensor '{name}'")))?;
    let ty = info.ggml_type;
    if ty == GgmlType::F16 && shape.len() == 2 && info.shape == shape {
        // Half the memory and decode bandwidth of F32; the CPU and Metal kernels widen
        // values in registers.
        let bytes = g.tensor_bytes(info)?;
        let storage = Storage::Cpu(CpuStorage::from_bytes(bytes.to_vec()));
        return Ok(Tensor::new(
            Shape::new(shape.to_vec()),
            DType::F16,
            Device::Cpu,
            storage,
        ));
    }
    let lossy_format = native_dtype(ty).is_none() && !matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
    let in_features = *shape.last().unwrap_or(&0);
    if !(requantize && lossy_format && in_features.is_multiple_of(32)) {
        return load_tensor(g, name, shape, true);
    }
    let dense = load_tensor(g, name, shape, false)?.to_vec::<f32>()?;
    let mut bytes = vec![0u8; dense.len() / 32 * 34];
    quantize_f32_to_q8_0(&dense, &mut bytes);
    Ok(Tensor::new(
        Shape::new(shape.to_vec()),
        DType::Q8_0,
        Device::Cpu,
        Storage::Cpu(CpuStorage::from_bytes(bytes)),
    ))
}

/// Reorders the rows of a `[heads * head_dim, cols]` matrix so that, within each head,
/// row `2i` is original row `i` and row `2i + 1` is original row `i + head_dim / 2`. Works
/// on any row-major storage type (rows are moved as raw bytes).
pub(crate) fn neox_to_adjacent_rows(t: &Tensor, heads: usize, head_dim: usize) -> Result<Tensor> {
    let dims = t.dims();
    if dims.len() != 2 || dims[0] != heads * head_dim || !head_dim.is_multiple_of(2) {
        return Err(RllmError::ModelError(format!(
            "cannot reorder {dims:?} as {heads} heads of {head_dim}"
        )));
    }
    let row_bytes = t.dtype().storage_bytes(dims[1]);
    let src = &t.storage().as_cpu()?.as_bytes()[t.offset()..t.offset() + row_bytes * dims[0]];
    let half = head_dim / 2;
    let mut out = Vec::with_capacity(src.len());
    for head in 0..heads {
        for j in 0..head_dim {
            let r = head * head_dim + if j % 2 == 0 { j / 2 } else { half + j / 2 };
            out.extend_from_slice(&src[r * row_bytes..(r + 1) * row_bytes]);
        }
    }
    Ok(Tensor::new(
        t.shape().clone(),
        t.dtype(),
        Device::Cpu,
        Storage::Cpu(CpuStorage::from_bytes(out)),
    ))
}

/// The stored type of a GGUF tensor kept as-is because the backends have kernels for it.
fn native_dtype(ty: GgmlType) -> Option<DType> {
    Some(match ty {
        GgmlType::Q8_0 => DType::Q8_0,
        GgmlType::Q4_0 => DType::Q4_0,
        GgmlType::Q5_0 => DType::Q5_0,
        GgmlType::Q4_1 => DType::Q4_1,
        GgmlType::Q5_1 => DType::Q5_1,
        GgmlType::Q4_K => DType::Q4_K,
        GgmlType::Q5_K => DType::Q5_K,
        GgmlType::Q6_K => DType::Q6_K,
        _ => return None,
    })
}

/// Loads one tensor, checking its shape. With `keep_quantized`, payloads in a format
/// with native kernels ([`native_dtype`]) are kept as-is; every other type is converted
/// to F32.
pub(crate) fn load_tensor(g: &MappedGguf, name: &str, shape: &[usize], keep_quantized: bool) -> Result<Tensor> {
    let info = g
        .tensor_info(name)
        .ok_or_else(|| RllmError::ModelError(format!("Missing tensor '{name}'")))?;
    if info.shape != shape {
        return Err(RllmError::ModelError(format!(
            "Tensor '{name}' has shape {:?}, expected {:?}",
            info.shape, shape
        )));
    }
    let bytes = g.tensor_bytes(info)?;
    let shape = Shape::new(shape.to_vec());

    let quantized = native_dtype(info.ggml_type);
    if let (true, Some(dtype)) = (keep_quantized, quantized) {
        let storage = Storage::Cpu(CpuStorage::from_bytes(bytes.to_vec()));
        return Ok(Tensor::new(shape, dtype, Device::Cpu, storage));
    }

    let mut out = vec![0f32; info.numel()];
    match info.ggml_type {
        GgmlType::F32 => {
            for (b, y) in bytes.as_chunks::<4>().0.iter().zip(out.iter_mut()) {
                *y = f32::from_le_bytes(*b);
            }
        }
        GgmlType::F16 => convert_f16(bytes, &mut out),
        GgmlType::BF16 => convert_bf16(bytes, &mut out),
        GgmlType::Q8_0 => dequantize_q8_0(bytes, &mut out),
        GgmlType::Q4_0 => dequantize_q4_0(bytes, &mut out),
        GgmlType::Q4_1 => dequantize_q4_1(bytes, &mut out),
        GgmlType::Q5_0 => dequantize_q5_0(bytes, &mut out),
        GgmlType::Q5_1 => dequantize_q5_1(bytes, &mut out),
        GgmlType::Q4_K => dequantize_q4_k(bytes, &mut out),
        GgmlType::Q5_K => dequantize_q5_k(bytes, &mut out),
        GgmlType::Q6_K => dequantize_q6_k(bytes, &mut out),
        other => {
            return Err(RllmError::QuantizationError(format!(
                "Tensor '{name}' uses unsupported type {other:?}"
            )))
        }
    }
    Tensor::from_f32(&out, shape, Device::Cpu)
}

/// Everything needed to serve a GGUF model: weights, tokenizer and chat template.
pub struct GgufBundle<B: Backend> {
    /// The decoder model.
    pub model: LlamaModel<B>,
    /// The model's BPE tokenizer.
    pub tokenizer: BpeTokenizer,
    /// The model's chat template (ChatML if the file has none).
    pub chat_template: ChatTemplate,
    /// `general.name` from the file, if present.
    pub name: Option<String>,
}

impl<B: Backend> GgufBundle<B> {
    /// Opens a GGUF file once and loads the model, tokenizer and chat template.
    pub fn load(path: impl AsRef<Path>, backend: Arc<B>, opts: &LoadOptions) -> Result<Self> {
        let path = path.as_ref();
        let gguf = MappedGguf::open(path)?;
        let tokenizer = BpeTokenizer::from_gguf(&gguf.header)?;
        let model = LlamaModel::from_mapped(&gguf, backend, opts)?;
        rllm_backend_cpu::threads::hint_model_width(model.config.hidden_size);
        if tokenizer.vocab_size() != model.config.vocab_size {
            return Err(RllmError::ModelError(format!(
                "Tokenizer has {} tokens but the model expects {}",
                tokenizer.vocab_size(),
                model.config.vocab_size
            )));
        }
        let chat_template = ChatTemplate::from_gguf(&gguf.header, &tokenizer)?;
        let name = gguf
            .header
            .get("general.name")
            .and_then(GgufValue::as_str)
            .map(str::to_string);
        info!("Loaded {} from {}", name.as_deref().unwrap_or("model"), path.display());
        Ok(Self {
            model,
            tokenizer,
            chat_template,
            name,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NeoX RoPE on `W x` equals adjacent-pair RoPE on `W' x` with `W'` from
    /// [`neox_to_adjacent_rows`], up to the same reordering — so q·k is unchanged.
    #[test]
    fn neox_row_reorder_matches_neox_rope() {
        let (heads, hd, cols, pos) = (3, 8, 5, 7.0f32);
        let w: Vec<f32> = (0..heads * hd * cols)
            .map(|i| ((i * 37 % 23) as f32 - 11.0) / 7.0)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 2.0) / 3.0).collect();
        let t = Tensor::from_f32(&w, Shape::new(vec![heads * hd, cols]), Device::Cpu).unwrap();
        let w2 = neox_to_adjacent_rows(&t, heads, hd).unwrap().to_vec::<f32>().unwrap();
        let mv = |w: &[f32]| -> Vec<f32> {
            w.chunks(cols)
                .map(|r| r.iter().zip(&x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let angle = |i: usize| pos / 10000f32.powf(2.0 * i as f32 / hd as f32);
        let (mut neox, mut adj) = (mv(&w), mv(&w2));
        for h in neox.chunks_mut(hd) {
            for i in 0..hd / 2 {
                let (s, c) = angle(i).sin_cos();
                let (a, b) = (h[i], h[i + hd / 2]);
                h[i] = a * c - b * s;
                h[i + hd / 2] = a * s + b * c;
            }
        }
        for h in adj.chunks_mut(hd) {
            for i in 0..hd / 2 {
                let (s, c) = angle(i).sin_cos();
                let (a, b) = (h[2 * i], h[2 * i + 1]);
                h[2 * i] = a * c - b * s;
                h[2 * i + 1] = a * s + b * c;
            }
        }
        for head in 0..heads {
            for i in 0..hd / 2 {
                let (n, a) = (&neox[head * hd..], &adj[head * hd..]);
                assert!((n[i] - a[2 * i]).abs() < 1e-5 && (n[i + hd / 2] - a[2 * i + 1]).abs() < 1e-5);
            }
        }
    }
}
