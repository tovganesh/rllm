//! LLaMA executor on Apple GPUs via Metal.
//!
//! The whole forward pass (all layers) is encoded into one command buffer, so a decode
//! step costs one GPU submission. Weights are copied once into shared-memory buffers
//! (unified memory: no PCIe transfer); the paged KV cache lives in GPU buffers.

use crate::shaders::SHADERS_MSL;
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState, Device, MTLResourceOptions,
    MTLSize,
};
use rllm_core::{
    backend::Backend,
    dtype::DType,
    error::{Result, RllmError},
    tensor::Tensor,
};
use rllm_models::{ForwardBatch, LanguageModel, LlamaConfig, LlamaModel};
use std::collections::HashMap;
use std::sync::Mutex;
use tracing::info;

/// Weight storage formats with Metal kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WKind {
    F32,
    F16,
    Q8,
    Q4,
    Q41,
    Q51,
    Q4K,
    Q5K,
    Q6K,
}

impl WKind {
    fn suffix(self) -> &'static str {
        match self {
            WKind::F32 => "f32",
            WKind::F16 => "f16",
            WKind::Q8 => "q8_0",
            WKind::Q4 => "q4_0",
            WKind::Q41 => "q4_1",
            WKind::Q51 => "q5_1",
            WKind::Q4K => "q4_k",
            WKind::Q5K => "q5_k",
            WKind::Q6K => "q6_k",
        }
    }
}

/// A `[rows, cols]` weight matrix in a GPU buffer.
struct Weight {
    buf: Buffer,
    kind: WKind,
    rows: usize,
    cols: usize,
}

/// One decoder layer. Q/K/V and gate/up projections are fused into single matrices
/// (`[q | k | v]` and `[gate | up]` row blocks) so each is one dispatch per storage
/// format: parts in different formats (e.g. Q4_K q/k with a Q6_K v) stay separate
/// segments that write adjacent column ranges of the same output.
struct Layer {
    attn_norm: Buffer,
    qkv: Vec<Weight>,
    /// Fused `[q | k | v]` biases (zeros where a part has none), if any part has one.
    qkv_bias: Option<Buffer>,
    /// `[q_norm | k_norm]` per-head RMSNorm weights (Qwen3).
    qk_norm: Option<Buffer>,
    o: Weight,
    ffn_norm: Buffer,
    gate_up: Vec<Weight>,
    /// `gate_up` is one segment with gate and up rows interleaved in 32-row chunks
    /// (see [`interleave_gate_up`]); otherwise `[gate | up]` row blocks.
    gu_interleaved: bool,
    down: Weight,
    /// RMSNorm weights applied to the attention / MLP output before the residual add
    /// (Gemma 3's post-norms).
    attn_out_norm: Option<Buffer>,
    ffn_out_norm: Option<Buffer>,
}

/// Rows per chunk of an interleaved gate/up weight (one half of a 64-row GEMM tile).
const GLU_CHUNK: usize = 32;

/// Raw rows of `gate` and `up` (same format and shape) interleaved in [`GLU_CHUNK`]-row
/// chunks, so each 64-row GEMM tile holds matching gate and up outputs and can apply
/// SwiGLU in its epilogue.
fn interleave_gate_up(gate: &[u8], up: &[u8], rows: usize) -> Vec<u8> {
    let row_bytes = gate.len() / rows;
    let chunk = GLU_CHUNK * row_bytes;
    let mut out = Vec::with_capacity(2 * gate.len());
    for (g, u) in gate.chunks(chunk).zip(up.chunks(chunk)) {
        out.extend_from_slice(g);
        out.extend_from_slice(u);
    }
    out
}

/// Scratch buffers reused across forward passes, grown on demand.
#[derive(Default)]
struct Scratch {
    rows: usize,
    logit_rows: usize,
    table_len: usize,
    bufs: HashMap<&'static str, Buffer>,
}

struct State {
    kv: Vec<(Buffer, Buffer)>,
    block_size: usize,
    num_blocks: usize,
    scratch: Scratch,
}

/// A LLaMA-architecture model executing on a Metal GPU.
pub struct MetalLlama {
    config: LlamaConfig,
    device: Device,
    queue: CommandQueue,
    pipelines: HashMap<String, ComputePipelineState>,
    embed: Weight,
    lm_head: Weight,
    final_norm: Buffer,
    layers: Vec<Layer>,
    cos: Buffer,
    sin: Buffer,
    /// RoPE tables of the sliding-window layers when their base differs (Gemma 3).
    local_rope: Option<(Buffer, Buffer)>,
    /// Gate activation selector of the GLU kernels (`glu_gate`: 0 SiLU, 1 GELU-tanh).
    act: u32,
    /// KV cache element type, `"f16"` or `"f32"` (kernel-name suffix).
    kv_type: &'static str,
    /// Split-K partial outputs (parts x tokens x rows floats; at most
    /// `SPLIT_K_GROUPS` x 64 x 32 by the [`split_k`] rule).
    split_part: Buffer,
    state: Mutex<State>,
}

/// Query rows per tile of the prefill attention kernel (4 simdgroups x 8 rows).
const ATTN_TILE_ROWS: usize = 32;

/// Keys per step of the prefill attention kernel (must match `ATTN_KB` in the shaders).
const ATTN_KB: usize = 32;

/// Column parts of the prefill attention kernel (`ATTN_NSPL` in the shaders): heads
/// wider than 128 are split over two sets of four simdgroups (256 threads).
fn attn_tile_parts(hd: usize) -> usize {
    if hd > 128 {
        2
    } else {
        1
    }
}

/// Keys per threadgroup of the decode attention kernel; longer contexts are split over
/// several threadgroups and combined. Swept on an M4 (Llama-3.2-1B, 2k/8k context):
/// 128 and 512 were up to 7% slower, no splitting 14–28% slower.
const DECODE_CHUNK: usize = 256;

/// While there are fewer decode-attention threadgroups than this, the chunk is halved
/// (down to [`DECODE_CHUNK_MIN`] keys), so a model with few KV heads still spreads a
/// short context over the GPU (SmolLM2-135M, 3 KV heads: +10% at 1k context, +2.5% at
/// 16–144 tokens from 64-key chunks; at 4k, 256-key chunks are 3–4% faster than 128).
const DECODE_MIN_GROUPS: usize = 32;
const DECODE_CHUNK_MIN: usize = 64;

/// Rows at or below which a linear layer uses matrix-vector kernels; larger batches use
/// the few-row MMA GEMM (`mvm`, quantized weights, [`MVM_ROWS`]), the small-batch GEMM
/// (`mms`) or the tiled GEMM. F32 weights have no `mms`.
fn mv_max_rows(kind: WKind) -> usize {
    match kind {
        WKind::F32 => 8,
        WKind::Q8 | WKind::Q4 | WKind::Q41 | WKind::Q51 | WKind::Q4K | WKind::Q5K | WKind::Q6K => 1,
        WKind::F16 => 4,
    }
}

/// Q8_0 rows of at least this many values use the split-K matrix-vector kernel
/// (`mvs_q8_0`) for one activation row; shorter rows would leave most of its 8
/// simdgroups idle (576-wide rows were 20% slower).
const MV_SPLIT_MIN_COLS: usize = 2048;
/// Rows from `MV_SPLIT_MIN_COLS_TALL` values also use it in matrices of at least
/// `MV_SPLIT_MIN_ROWS` rows (M4, 1024- and 1152-wide rows: equal at 4096-6144 rows,
/// 8-15% faster at 8192-13824 rows; 1-2% on 150k-260k-row LM heads; 10-20% slower
/// below 2048 rows).
const MV_SPLIT_MIN_COLS_TALL: usize = 1024;
const MV_SPLIT_MIN_ROWS: usize = 4096;

/// (kernel name, weight rows, threads) per threadgroup of the matrix-vector kernels;
/// matches the shaders (`MVK_ROWS` for the K-quant single-row kernels, `MV8_SG` for
/// `mvs_q8_0`).
fn mv_kernel(kind: WKind, m: usize, rows: usize, cols: usize) -> (String, u64, u64) {
    let f = kind.suffix();
    let split = cols >= MV_SPLIT_MIN_COLS || (cols >= MV_SPLIT_MIN_COLS_TALL && rows >= MV_SPLIT_MIN_ROWS);
    match (kind, m) {
        (WKind::Q8, 1) if split => (format!("mvs_{f}"), 1, 256),
        (WKind::Q4K | WKind::Q5K | WKind::Q6K, 1) => (format!("mv_{f}"), 4, 64),
        (_, 1) => (format!("mv_{f}"), 8, 64),
        (_, 2) => (format!("mv2_{f}"), 8, 64),
        (_, 3 | 4) => (format!("mv4_{f}"), 8, 64),
        _ => (format!("mv8_{f}"), 8, 64),
    }
}

/// Rows handled by the few-row MMA GEMM (`mvm`) for quantized weights, which reads F32
/// activations. One row keeps `mv` (as fast or faster). Measured on Llama-3.2-1B (M4)
/// with 16 sequences decoding together: a 16-row `mvm` was ~10% slower than `mmh` with
/// split-K, and equal at 12. For Q4_K and Q6_K it replaces `mv2` and `mms` (17-28% less
/// time per layer at 2-8 rows).
const MVM_ROWS: std::ops::RangeInclusive<usize> = 2..=8;

fn uses_mvm(kind: WKind, m: usize) -> bool {
    !matches!(kind, WKind::F32 | WKind::F16) && MVM_ROWS.contains(&m)
}

/// (8-row weight tiles, simdgroups) per `mvm` threadgroup; matches the shader
/// instantiations.
fn mvm_shape(kind: WKind) -> (u64, u64) {
    if kind == WKind::Q8 {
        (1, 16)
    } else {
        (2, 8)
    }
}

/// Whether a linear segment of this format reads its input as half precision (`xh`) for
/// `m` rows: the small-batch and tiled GEMMs do; the matrix-vector kernels, `mvm` and
/// the F32 kernels read F32.
fn reads_half(kind: WKind, m: usize) -> bool {
    kind != WKind::F32 && m > mv_max_rows(kind) && !uses_mvm(kind, m)
}

/// Rows at or below which the small-batch kernels are used instead of the tiled GEMM:
/// `mms` up to 8 rows and from 17, `mmh` (16-token tile) for 9-16. Per Llama-3.2-1B
/// layer (M4): `mmh` is 5-9% faster than `mms` at 12-16 rows; at 25-32 rows the 64x32
/// tiled GEMM is 15-20% faster than `mms`, at 24 `mms` is 10% faster.
const MMS_MAX_ROWS: usize = 24;
/// Row range of the 16-token-tile GEMM (`mmh_*`), used on matrices with at least
/// `MMH_MIN_GROUPS` 64-row tiles: on SmolLM2-135M (576-row matrices, 9 threadgroups)
/// it was 12-14% slower than `mms`.
const MMH_ROWS: std::ops::RangeInclusive<usize> = 9..=16;
const MMH_MIN_GROUPS: usize = 32;

/// Split-K for the tiled GEMMs (`mmh`, `mml`) on small grids: a GEMM with `t`
/// threadgroups is split over the inner dimension into `SPLIT_K_GROUPS / t` parts (at
/// most `SPLIT_K_MAX`), each writing a partial output that `split_k_reduce` sums in a fixed
/// order. Per Llama-3.2-1B layer (M4, Q8_0), 2048x2048 output and 2048x8192 down
/// projections: 16 tokens 82 -> 63 and 340 -> 253 us, 32 tokens 126 -> 96 and
/// 503 -> 381 us, 64 tokens (two parts) 204 -> 181 and 813 -> 712 us. Six and eight
/// parts were no faster than four.
const SPLIT_K_GROUPS: usize = 128;
const SPLIT_K_MAX: usize = 4;

/// Fewest K steps (stages of 64 or 32 values) per split-K part: SmolLM2-135M's
/// 576-wide matrices (9 two-block stages) split in two were 6% slower end to end at 16
/// tokens, and at 128 tokens split-K cost 2% there.
const SPLIT_K_MIN_STAGES: usize = 8;

/// Number of split-K parts for a GEMM of `groups` threadgroups over `stages` K steps.
fn split_k(groups: usize, stages: usize) -> usize {
    (SPLIT_K_GROUPS / groups.max(1))
        .clamp(1, SPLIT_K_MAX)
        .min((stages / SPLIT_K_MIN_STAGES).max(1))
}
/// Rows of `x` the small-batch kernels may read (whole 8-row fragments; rows past the
/// batch only feed discarded outputs).
const SMALL_BATCH_READ_ROWS: usize = 24;

/// The 64x32-tile GEMM (`mml_*`) is used for all formats but Q6_K, and for Q6_K when the
/// 64x64 one would launch fewer threadgroups than this (M4, Llama-3.2-1B shapes: 64x32
/// is 1-10% faster for the former at 128-512 tokens; for Q6_K the 64x64 tile is 3-6%
/// faster on large grids).
const MML_MAX_TILES: usize = 256;

/// Query heads per KV head with a dedicated GQA decode attention kernel
/// (`attention_gqa{G}_*`); other models use the per-query-head kernel.
const GQA_GROUPS: [usize; 4] = [2, 3, 4, 8];

/// Head dimensions with attention kernels.
const ATTN_HEAD_DIMS: [usize; 5] = [32, 64, 96, 128, 256];

/// Whether a GQA decode kernel is instantiated for `group` query heads per KV head of
/// width `hd` (256-wide heads only up to 4 per group: threadgroup memory).
fn gqa_kernel(group: usize, hd: usize) -> bool {
    GQA_GROUPS.contains(&group) && (hd < 256 || group <= 4)
}

impl MetalLlama {
    /// Whether a Metal device is available.
    pub fn is_available() -> bool {
        Device::system_default().is_some()
    }

    /// Uploads a CPU-loaded model to the default Metal device. F32, Q8_0, Q4_0, Q4_K, Q5_K
    /// and Q6_K weights are uploaded as they are (F32 as F16 when exact); the CPU-only
    /// formats are converted: repacked `Q4_0x4` back to Q4_0, Q5_0 losslessly to Q8_0.
    pub fn from_cpu_model<B: Backend>(model: &LlamaModel<B>) -> Result<Self> {
        let device =
            Device::system_default().ok_or_else(|| RllmError::BackendError("No Metal device available".to_string()))?;
        let c = model.config.clone();
        let hd = c.head_dim();
        if !ATTN_HEAD_DIMS.contains(&hd) || !c.hidden_size.is_multiple_of(32) || !c.intermediate_size.is_multiple_of(32)
        {
            return Err(RllmError::BackendError(format!(
                "Metal executor needs head_dim in {ATTN_HEAD_DIMS:?} and hidden/intermediate sizes divisible by 32; got head_dim {hd}, hidden {}, intermediate {}",
                c.hidden_size, c.intermediate_size
            )));
        }

        // The KV cache follows the CPU model's setting (F16 by default for loaded models).
        let kv_type = match model.kv_dtype {
            DType::F16 => "f16",
            DType::F32 => "f32",
            other => {
                return Err(RllmError::BackendError(format!(
                    "Metal KV cache cannot be {other} (use F16 or F32)"
                )))
            }
        };
        let library = device
            .new_library_with_source(SHADERS_MSL, &CompileOptions::new())
            .map_err(|e| RllmError::BackendError(format!("Metal shader compilation failed: {e}")))?;
        let mut pipelines = HashMap::new();
        let names = [
            "mv_f32",
            "mv_q8_0",
            "mv_q4_0",
            "mv_q4_1",
            "mv_q5_1",
            "mv_f16",
            "mv_q4_k",
            "mv_q5_k",
            "mv_q6_k",
            "mm_f32",
            "mm_q8_0",
            "mm_q4_0",
            "mm_q4_1",
            "mm_q5_1",
            "mm_f16",
            "mm_q4_k",
            "mm_q5_k",
            "mm_q6_k",
            "mml_q8_0",
            "mml_q4_0",
            "mml_q4_1",
            "mml_q5_1",
            "mml_f16",
            "mml_q4_k",
            "mml_q5_k",
            "mml_q6_k",
            "mml1_q8_0",
            "mml1_q4_0",
            "mml1_q4_1",
            "mml1_q5_1",
            "mml1_f16",
            "mml1_q4_k",
            "mml1_q5_k",
            "mml1_q6_k",
            "mmlg_q8_0",
            "mmlg_q4_0",
            "mmlg_q4_1",
            "mmlg_q5_1",
            "mmlg_f16",
            "mmlg_q4_k",
            "mmlg_q5_k",
            "mmlg_q6_k",
            "mmlg1_q8_0",
            "mmlg1_q4_0",
            "mmlg1_q4_1",
            "mmlg1_q5_1",
            "mmlg1_f16",
            "mmlg1_q4_k",
            "mmlg1_q5_k",
            "mmlg1_q6_k",
            "to_half",
            "embed_f32",
            "embed_q8_0",
            "embed_q4_0",
            "embed_q4_1",
            "embed_q5_1",
            "embed_f16",
            "embed_q4_k",
            "embed_q5_k",
            "embed_q6_k",
            "rms_norm",
            "rms_norm_h",
            "rope",
            "qkv_prep",
            "swiglu",
            "swiglu_h",
            "swiglu_i",
            "swiglu_ih",
            "attn_reduce",
            "split_k_reduce",
            "mvm_q8_0",
            "mvm_q4_0",
            "mvm_q4_1",
            "mvm_q5_1",
            "mvm_q4_k",
            "mvm_q5_k",
            "mvm_q6_k",
            "mvs_q8_0",
        ];
        // No `mv{2,4,8}` for Q4_1 / Q5_1 / Q5_K: quantized weights use `mvm` for 2-8 rows.
        let mv_names: Vec<String> = ["f32", "f16", "q8_0", "q4_0", "q4_k", "q6_k"]
            .iter()
            .flat_map(|f| [2, 4, 8].map(|r| format!("mv{r}_{f}")))
            .chain(
                ["f16", "q8_0", "q4_0", "q4_1", "q5_1", "q4_k", "q5_k", "q6_k"]
                    .iter()
                    .flat_map(|f| ["mms1", "mms2", "mms2r2", "mms3r2", "mmh", "mmh1"].map(|t| format!("{t}_{f}"))),
            )
            .collect();
        let kv_names: Vec<String> = ["f32", "f16"]
            .iter()
            .flat_map(|t| {
                std::iter::once(format!("kv_write_{t}")).chain(
                    ATTN_HEAD_DIMS
                        .iter()
                        .flat_map(move |hd| [format!("attention_hd{hd}_{t}"), format!("attention_tile32_hd{hd}_{t}")]),
                )
            })
            .collect();
        // GQA decode attention for this model's group size, when instantiated.
        let group = c.num_attention_heads / c.num_key_value_heads;
        let gqa_names: Vec<String> = if gqa_kernel(group, hd) {
            ["f32", "f16"]
                .iter()
                .map(|t| format!("attention_gqa{group}_hd{hd}_{t}"))
                .collect()
        } else {
            Vec::new()
        };
        for name in names
            .iter()
            .copied()
            .chain(kv_names.iter().chain(&mv_names).chain(&gqa_names).map(String::as_str))
        {
            let f = library
                .get_function(name, None)
                .map_err(|e| RllmError::BackendError(format!("Metal function {name}: {e}")))?;
            let p = device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| RllmError::BackendError(format!("Metal pipeline {name}: {e}")))?;
            pipelines.insert(name.to_string(), p);
        }

        let upload = |t: &Tensor| -> Result<Weight> {
            let dims = t.dims();
            if dims.len() != 2 {
                return Err(RllmError::BackendError(format!("expected a matrix, got {dims:?}")));
            }
            // Formats without Metal kernels: the CPU-repacked Q4_0 is unpacked; Q5_0 and
            // the K-quants become Q8_0 (what the GGUF loader produced before the CPU
            // backend gained native kernels for them).
            let converted = to_metal_format(t)?;
            let t = converted.as_ref().unwrap_or(t);
            let kind = match t.dtype() {
                DType::F32 => WKind::F32,
                DType::F16 => WKind::F16,
                DType::Q8_0 => WKind::Q8,
                DType::Q4_0 => WKind::Q4,
                DType::Q4_1 => WKind::Q41,
                DType::Q5_1 => WKind::Q51,
                DType::Q4_K => WKind::Q4K,
                DType::Q5_K => WKind::Q5K,
                DType::Q6_K => WKind::Q6K,
                other => {
                    return Err(RllmError::BackendError(format!(
                        "Metal executor does not support {other} weights"
                    )))
                }
            };
            // F32 weights that round-trip exactly through F16 (e.g. loaded from an F16
            // GGUF) are stored as F16: half the memory traffic, bit-identical values.
            if kind == WKind::F32 {
                let vals = t.as_f32_slice()?;
                let halves: Vec<half::f16> = vals.iter().map(|&v| half::f16::from_f32(v)).collect();
                if halves.iter().zip(vals).all(|(h, &v)| h.to_f32() == v) {
                    return Ok(Weight {
                        buf: new_buffer_with(&device, as_bytes(&halves)),
                        kind: WKind::F16,
                        rows: dims[0],
                        cols: dims[1],
                    });
                }
            }
            let bytes = &t.storage().as_cpu()?.as_bytes()[t.offset()..];
            let len = t.dtype().storage_bytes(t.numel());
            Ok(Weight {
                buf: new_buffer_with(&device, &bytes[..len]),
                kind,
                rows: dims[0],
                cols: dims[1],
            })
        };
        let vec_buf = |t: &Tensor| -> Result<Buffer> { Ok(new_buffer_with(&device, as_bytes(t.as_f32_slice()?))) };
        // Row-concatenation of matrices with equal column counts: consecutive parts with
        // the same storage format are concatenated as raw blocks into one segment.
        let upload_concat = |parts: &[&Tensor]| -> Result<Vec<Weight>> {
            let cols = parts[0].dims()[1];
            if parts.iter().any(|t| t.dims().len() != 2 || t.dims()[1] != cols) {
                return Err(RllmError::BackendError(
                    "cannot fuse matrices with different widths".into(),
                ));
            }
            // Convert CPU-only formats first so that parts that end up in the same
            // Metal format are still concatenated.
            let converted: Vec<Option<Tensor>> = parts.iter().map(|t| to_metal_format(t)).collect::<Result<_>>()?;
            let parts: Vec<&Tensor> = parts
                .iter()
                .zip(&converted)
                .map(|(t, c)| c.as_ref().unwrap_or(t))
                .collect();
            let mut segments = Vec::new();
            let mut i = 0;
            while i < parts.len() {
                let dtype = parts[i].dtype();
                let mut j = i;
                let mut bytes = Vec::new();
                while j < parts.len() && parts[j].dtype() == dtype {
                    let t = parts[j];
                    let len = dtype.storage_bytes(t.numel());
                    bytes.extend_from_slice(&t.storage().as_cpu()?.as_bytes()[t.offset()..t.offset() + len]);
                    j += 1;
                }
                let rows: usize = parts[i..j].iter().map(|t| t.dims()[0]).sum();
                let shape = rllm_core::shape::Shape::new(vec![rows, cols]);
                let storage = rllm_core::storage::Storage::Cpu(rllm_core::storage::CpuStorage::from_bytes(bytes));
                segments.push(upload(&Tensor::new(
                    shape,
                    dtype,
                    rllm_core::device::Device::Cpu,
                    storage,
                ))?);
                i = j;
            }
            Ok(segments)
        };
        // Gate/up: interleaved into one segment when both parts share a format.
        let upload_gate_up = |gate: &Tensor, up: &Tensor| -> Result<(Vec<Weight>, bool)> {
            let (gc, uc) = (to_metal_format(gate)?, to_metal_format(up)?);
            let (g, u) = (gc.as_ref().unwrap_or(gate), uc.as_ref().unwrap_or(up));
            let rows = g.dims()[0];
            if g.dtype() != u.dtype() || g.dims() != u.dims() || g.dims().len() != 2 || !rows.is_multiple_of(GLU_CHUNK)
            {
                return Ok((upload_concat(&[gate, up])?, false));
            }
            let len = g.dtype().storage_bytes(g.numel());
            let gb = &g.storage().as_cpu()?.as_bytes()[g.offset()..g.offset() + len];
            let ub = &u.storage().as_cpu()?.as_bytes()[u.offset()..u.offset() + len];
            let shape = rllm_core::shape::Shape::new(vec![2 * rows, g.dims()[1]]);
            let storage = rllm_core::storage::Storage::Cpu(rllm_core::storage::CpuStorage::from_bytes(
                interleave_gate_up(gb, ub, rows),
            ));
            Ok((
                vec![upload(&Tensor::new(
                    shape,
                    g.dtype(),
                    rllm_core::device::Device::Cpu,
                    storage,
                ))?],
                true,
            ))
        };

        let embed = upload(&model.embed_tokens)?;
        let tied = model.lm_head.storage().as_cpu()?.as_bytes().as_ptr()
            == model.embed_tokens.storage().as_cpu()?.as_bytes().as_ptr();
        let lm_head = if tied {
            Weight {
                buf: embed.buf.clone(),
                kind: embed.kind,
                rows: embed.rows,
                cols: embed.cols,
            }
        } else {
            upload(&model.lm_head)?
        };
        let mut layers = Vec::with_capacity(model.layers.len());
        let (q_dim, kv_dim) = (c.q_dim(), c.num_key_value_heads * hd);
        for l in &model.layers {
            let (gate_up, gu_interleaved) = upload_gate_up(&l.mlp.gate_proj, &l.mlp.up_proj)?;
            let a = &l.self_attn;
            let qkv_bias = if a.q_bias.is_some() || a.k_bias.is_some() || a.v_bias.is_some() {
                let mut fused = vec![0f32; q_dim + 2 * kv_dim];
                for (bias, off, len) in [
                    (&a.q_bias, 0, q_dim),
                    (&a.k_bias, q_dim, kv_dim),
                    (&a.v_bias, q_dim + kv_dim, kv_dim),
                ] {
                    if let Some(b) = bias {
                        fused[off..off + len].copy_from_slice(b.as_f32_slice()?);
                    }
                }
                Some(new_buffer_with(&device, as_bytes(&fused)))
            } else {
                None
            };
            let qk_norm = match (&a.q_norm, &a.k_norm) {
                (None, None) => None,
                (q, k) => {
                    let ones = vec![1f32; hd];
                    let mut w = Vec::with_capacity(2 * hd);
                    for n in [q, k] {
                        w.extend_from_slice(n.as_ref().map(|t| t.as_f32_slice()).transpose()?.unwrap_or(&ones));
                    }
                    Some(new_buffer_with(&device, as_bytes(&w)))
                }
            };
            let opt_buf = |t: &Option<Tensor>| t.as_ref().map(vec_buf).transpose();
            layers.push(Layer {
                attn_out_norm: opt_buf(&l.attn_out_norm)?,
                ffn_out_norm: opt_buf(&l.ffn_out_norm)?,
                attn_norm: vec_buf(&l.input_layernorm)?,
                qkv: upload_concat(&[&a.q_proj, &a.k_proj, &a.v_proj])?,
                qkv_bias,
                qk_norm,
                o: upload(&l.self_attn.o_proj)?,
                ffn_norm: vec_buf(&l.post_attention_layernorm)?,
                gate_up,
                gu_interleaved,
                down: upload(&l.mlp.down_proj)?,
            });
        }
        let final_norm = vec_buf(&model.norm)?;
        let cos = vec_buf(&model.cos_table)?;
        let sin = vec_buf(&model.sin_table)?;
        let local_rope = match &model.local_rope {
            Some((lc, ls)) => Some((vec_buf(lc)?, vec_buf(ls)?)),
            None => None,
        };
        let act = match c.variant.ffn_activation {
            rllm_models::FfnActivation::Silu => 0,
            rllm_models::FfnActivation::GeluTanh => 1,
        };
        info!("Metal executor ready on {} ({} layers)", device.name(), layers.len());

        let split_part = device.new_buffer(
            (SPLIT_K_GROUPS * 64 * 32 * 4) as u64,
            MTLResourceOptions::StorageModePrivate,
        );
        Ok(Self {
            config: c,
            queue: device.new_command_queue(),
            device,
            pipelines,
            embed,
            lm_head,
            final_norm,
            layers,
            cos,
            sin,
            local_rope,
            act,
            kv_type,
            split_part,
            state: Mutex::new(State {
                kv: Vec::new(),
                block_size: 0,
                num_blocks: 0,
                scratch: Scratch::default(),
            }),
        })
    }

    /// Name of the GPU.
    pub fn gpu_name(&self) -> String {
        self.device.name().to_string()
    }

    fn pipeline(&self, name: &str) -> &ComputePipelineState {
        &self.pipelines[name]
    }

    fn validate(&self, batch: &ForwardBatch<'_>, block_size: usize, num_blocks: usize) -> Result<()> {
        let n = batch.tokens.len();
        let c = &self.config;
        if n == 0 || batch.positions.len() != n || batch.block_tables.len() != n {
            return Err(RllmError::BackendError("forward: malformed batch".to_string()));
        }
        for (i, (&pos, bt)) in batch.positions.iter().zip(batch.block_tables).enumerate() {
            if batch.tokens[i] as usize >= c.vocab_size {
                return Err(RllmError::BackendError(format!(
                    "Token ID {} exceeds vocabulary size {}",
                    batch.tokens[i], c.vocab_size
                )));
            }
            if pos >= c.max_position_embeddings {
                return Err(RllmError::BackendError(format!(
                    "position {pos} exceeds max_position_embeddings"
                )));
            }
            if bt.block_size != block_size || pos / block_size >= bt.block_ids.len() {
                return Err(RllmError::BackendError(format!(
                    "position {pos} not covered by the block table"
                )));
            }
            if bt.block_ids.iter().any(|&b| b >= num_blocks) {
                return Err(RllmError::BackendError("block id outside the KV cache".to_string()));
            }
        }
        if batch.logits_rows.iter().any(|&r| r >= n) {
            return Err(RllmError::BackendError("logits row out of range".to_string()));
        }
        Ok(())
    }
}

/// Dense F32 copy of a matrix in any CPU weight format.
fn dequantize_to_f32(t: &Tensor) -> Result<Vec<f32>> {
    use rllm_backend_cpu::ops::{quant::dequantize_into, repack::dequantize_q4_0x4_row, tiles};
    let mut out = vec![0f32; t.numel()];
    let bytes = &t.storage().as_cpu()?.as_bytes()[t.offset()..t.offset() + t.dtype().storage_bytes(t.numel())];
    match t.dtype() {
        DType::F32 => return t.to_vec::<f32>(),
        DType::Q4_0x4 => {
            let k = t.dims()[1];
            for (r, row) in out.chunks_exact_mut(k).enumerate() {
                dequantize_q4_0x4_row(bytes, k, r, row);
            }
        }
        dtype @ (DType::Q8_0x8
        | DType::Q4_0x8
        | DType::Q4_1x8
        | DType::Q5_1x8
        | DType::Q4_Kx8
        | DType::Q5_Kx8
        | DType::Q6_Kx8) => {
            let k = t.dims()[1];
            for (r, row) in out.chunks_exact_mut(k).enumerate() {
                tiles::dequantize_row(dtype, bytes, k, r, row);
            }
        }
        other => dequantize_into(other, bytes, &mut out)?,
    }
    Ok(out)
}

/// Converts a CPU weight whose format has no Metal kernel: `Q4_0x4` back to `Q4_0`,
/// the x86 tile layouts (Intel Macs) back to their source formats,
/// `Q5_0` losslessly to `Q8_0`, and K-quants whose rows are not whole super-blocks to
/// `Q8_0`. Returns `None` for formats Metal handles.
fn to_metal_format(t: &Tensor) -> Result<Option<Tensor>> {
    use rllm_backend_cpu::ops::{
        quant::{q5_0_to_q8_0, quantize_f32_to_q8_0},
        repack::unpack_q4_0x4,
    };
    use rllm_core::{
        shape::Shape,
        storage::{CpuStorage, Storage},
    };
    let (dtype, bytes) = match t.dtype() {
        DType::Q4_0x4 => {
            let (n, k) = (t.dims()[0], t.dims()[1]);
            let src = &t.storage().as_cpu()?.as_bytes()[t.offset()..t.offset() + t.dtype().storage_bytes(t.numel())];
            (DType::Q4_0, unpack_q4_0x4(src, n, k))
        }
        DType::Q5_0 => {
            let src = &t.storage().as_cpu()?.as_bytes()[t.offset()..t.offset() + t.dtype().storage_bytes(t.numel())];
            (DType::Q8_0, q5_0_to_q8_0(src))
        }
        dtype @ (DType::Q8_0x8
        | DType::Q4_0x8
        | DType::Q4_1x8
        | DType::Q5_1x8
        | DType::Q4_Kx8
        | DType::Q5_Kx8
        | DType::Q6_Kx8) => {
            let (n, k) = (t.dims()[0], t.dims()[1]);
            let src = &t.storage().as_cpu()?.as_bytes()[t.offset()..t.offset() + t.dtype().storage_bytes(t.numel())];
            rllm_backend_cpu::ops::tiles::unpack(dtype, src, n, k)
        }
        DType::Q4_K | DType::Q5_K | DType::Q6_K if !t.dims()[1].is_multiple_of(256) => {
            let dense = dequantize_to_f32(t)?;
            let mut bytes = vec![0u8; dense.len() / 32 * 34];
            quantize_f32_to_q8_0(&dense, &mut bytes);
            (DType::Q8_0, bytes)
        }
        _ => return Ok(None),
    };
    Ok(Some(Tensor::new(
        Shape::new(t.dims().to_vec()),
        dtype,
        rllm_core::device::Device::Cpu,
        Storage::Cpu(CpuStorage::from_bytes(bytes)),
    )))
}

fn as_bytes<T: Copy>(s: &[T]) -> &[u8] {
    // SAFETY: plain-old-data reinterpretation of an initialised slice.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn new_buffer_with(device: &Device, bytes: &[u8]) -> Buffer {
    device.new_buffer_with_data(
        bytes.as_ptr() as *const std::ffi::c_void,
        bytes.len().max(4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn write_buffer<T: Copy>(buf: &Buffer, data: &[T]) {
    let bytes = as_bytes(data);
    assert!(bytes.len() as u64 <= buf.length());
    // SAFETY: shared-storage buffer large enough for `bytes`; no GPU work is in flight
    // (the previous command buffer was waited on).
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.contents() as *mut u8, bytes.len()) }
}

/// Encoder helper: binds buffers and scalar arguments, then dispatches.
struct Enc<'a> {
    enc: &'a ComputeCommandEncoderRef,
}

#[derive(Clone, Copy)]
enum Arg<'a> {
    B(&'a Buffer),
    /// Buffer bound at a byte offset.
    BO(&'a Buffer, u64),
    U(u32),
    F(f32),
}

impl Enc<'_> {
    fn bind(&self, p: &ComputePipelineState, args: &[Arg<'_>]) {
        self.enc.set_compute_pipeline_state(p);
        for (i, a) in args.iter().enumerate() {
            let i = i as u64;
            match a {
                Arg::B(b) => self.enc.set_buffer(i, Some(b), 0),
                Arg::BO(b, off) => self.enc.set_buffer(i, Some(b), *off),
                Arg::U(v) => self.enc.set_bytes(i, 4, v as *const u32 as *const std::ffi::c_void),
                Arg::F(v) => self.enc.set_bytes(i, 4, v as *const f32 as *const std::ffi::c_void),
            }
        }
    }

    fn groups(&self, p: &ComputePipelineState, args: &[Arg<'_>], grid: (u64, u64, u64), tg: u64) {
        self.bind(p, args);
        self.enc
            .dispatch_thread_groups(MTLSize::new(grid.0, grid.1, grid.2), MTLSize::new(tg, 1, 1));
    }

    fn threads(&self, p: &ComputePipelineState, args: &[Arg<'_>], grid: (u64, u64, u64)) {
        self.bind(p, args);
        let w = p.thread_execution_width().min(grid.0.max(1));
        let tg_x = w.max(1);
        let tg_y = (p.max_total_threads_per_threadgroup() / tg_x)
            .clamp(1, grid.1.max(1))
            .min(8);
        self.enc
            .dispatch_threads(MTLSize::new(grid.0, grid.1, grid.2), MTLSize::new(tg_x, tg_y, 1));
    }
}

impl MetalLlama {
    /// `y[m, rows] = x[m, cols] · Wᵀ`, or `y += …` when `accumulate`.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, e: &Enc<'_>, w: &Weight, x: &Buffer, xh: &Buffer, y: &Buffer, m: usize, accumulate: bool) {
        self.linear_segments(e, std::slice::from_ref(w), x, xh, y, m, accumulate, false);
    }

    /// Linear layer whose weight rows are split into segments (possibly of different
    /// formats); segment `i` writes output columns starting after segments `0..i`.
    /// For prefill-sized batches the input is converted to half precision once into
    /// `xh`, which the tiled GEMM kernels read.
    #[allow(clippy::too_many_arguments)]
    /// With `half_ready`, `xh` already holds the input in half precision (written by the
    /// previous kernel; only valid when [`Self::reads_only_half`]) and `x` is not read.
    #[allow(clippy::too_many_arguments)]
    fn linear_segments(
        &self,
        e: &Enc<'_>,
        segs: &[Weight],
        x: &Buffer,
        xh: &Buffer,
        y: &Buffer,
        m: usize,
        accumulate: bool,
        half_ready: bool,
    ) {
        let ldy = segs.iter().map(|w| w.rows).sum::<usize>() as u32;
        if !half_ready && segs.iter().any(|w| reads_half(w.kind, m)) {
            let quads = (m * segs[0].cols / 4) as u64;
            e.threads(self.pipeline("to_half"), &[Arg::B(x), Arg::B(xh)], (quads, 1, 1));
        }
        let mut col = 0u64;
        for w in segs {
            let (n, k) = (w.rows as u32, w.cols as u32);
            let args = [
                Arg::B(&w.buf),
                Arg::B(x),
                Arg::BO(y, col * 4),
                Arg::U(n),
                Arg::U(k),
                Arg::U(m as u32),
                Arg::U(accumulate as u32),
                Arg::U(ldy),
            ];
            if uses_mvm(w.kind, m) {
                // Up to 8 rows: one 8-row activation tile.
                let (nt, nsg) = mvm_shape(w.kind);
                let p = self.pipeline(&format!("mvm_{}", w.kind.suffix()));
                e.groups(p, &args, ((w.rows as u64).div_ceil(8 * nt), 1, 1), 32 * nsg);
            } else if m <= mv_max_rows(w.kind) {
                // One activation row: the tuned decode kernels; 2..8 rows: kernels that
                // decode each weight chunk once for all rows.
                let (name, rows, threads) = mv_kernel(w.kind, m, w.rows, w.cols);
                let p = self.pipeline(&name);
                e.groups(p, &args, ((w.rows as u64).div_ceil(rows), 1, 1), threads);
            } else if w.kind != WKind::F32 && MMH_ROWS.contains(&m) && w.rows.div_ceil(64) >= MMH_MIN_GROUPS {
                let two = (w.cols / 32).is_multiple_of(2);
                let stage = if two { "mmh" } else { "mmh1" };
                let groups = w.rows.div_ceil(64);
                let splits = split_k(groups, w.cols / 32 / if two { 2 } else { 1 });
                let mut args = args;
                args[1] = Arg::B(xh);
                if splits > 1 {
                    self.split_args(&mut args, n);
                }
                e.groups(
                    self.pipeline(&format!("{stage}_{}", w.kind.suffix())),
                    &args,
                    (groups as u64, splits as u64, 1),
                    128,
                );
                self.split_reduce(e, splits, y, col, n, m, accumulate, ldy);
            } else if w.kind != WKind::F32 && m <= MMS_MAX_ROWS {
                // `mms`: m/8 token fragments; two row groups per simdgroup from 16 tokens,
                // except for F16 weights at 16.
                let nt = m.div_ceil(8);
                let rg = if nt == 1 || (nt == 2 && w.kind == WKind::F16) {
                    1
                } else {
                    2
                };
                let name = if rg == 1 {
                    format!("mms{nt}_{}", w.kind.suffix())
                } else {
                    format!("mms{nt}r{rg}_{}", w.kind.suffix())
                };
                let mut args = args;
                args[1] = Arg::B(xh);
                e.groups(
                    self.pipeline(&name),
                    &args,
                    ((w.rows as u64).div_ceil(16 * rg as u64), 1, 1),
                    64,
                );
            } else if w.kind == WKind::F32 {
                // Full-precision weights keep the F32 tile kernel (the large-tile kernel stores
                // weights as half precision, which is lossless only for F16/quantized weights).
                e.groups(
                    self.pipeline("mm_f32"),
                    &args,
                    ((w.rows as u64).div_ceil(32), (m as u64).div_ceil(32), 1),
                    128,
                );
            } else {
                let mut args = args;
                args[1] = Arg::B(xh);
                let tiles = w.rows.div_ceil(64) * m.div_ceil(64);
                if w.kind != WKind::Q6K || tiles < MML_MAX_TILES {
                    // Two blocks per stage, or one for rows with an odd number of blocks.
                    let two = (w.cols / 32).is_multiple_of(2);
                    let stage = if two { "mml" } else { "mml1" };
                    let (gx, gy) = (w.rows.div_ceil(64), m.div_ceil(32));
                    let splits = split_k(gx * gy, w.cols / 32 / if two { 2 } else { 1 });
                    if splits > 1 {
                        self.split_args(&mut args, n);
                    }
                    let p = self.pipeline(&format!("{stage}_{}", w.kind.suffix()));
                    e.groups(p, &args, (gx as u64, gy as u64, splits as u64), 128);
                    self.split_reduce(e, splits, y, col, n, m, accumulate, ldy);
                } else {
                    let p = self.pipeline(&format!("mm_{}", w.kind.suffix()));
                    e.groups(
                        p,
                        &args,
                        ((w.rows as u64).div_ceil(64), (m as u64).div_ceil(64), 1),
                        128,
                    );
                }
            }
            col += w.rows as u64;
        }
    }

    /// Points a split-K GEMM's output at the partials buffer (`[parts][m][n]`, written,
    /// not accumulated).
    fn split_args<'a>(&'a self, args: &mut [Arg<'a>; 8], n: u32) {
        args[2] = Arg::B(&self.split_part);
        args[6] = Arg::U(0);
        args[7] = Arg::U(n);
    }

    /// Sums `splits` split-K partials into columns `col..col + n` of `y` (row stride
    /// `ldy`), adding to it when `accumulate`. No-op for a single part.
    #[allow(clippy::too_many_arguments)]
    fn split_reduce(
        &self,
        e: &Enc<'_>,
        splits: usize,
        y: &Buffer,
        col: u64,
        n: u32,
        m: usize,
        accumulate: bool,
        ldy: u32,
    ) {
        if splits <= 1 {
            return;
        }
        e.threads(
            self.pipeline("split_k_reduce"),
            &[
                Arg::B(&self.split_part),
                Arg::BO(y, col * 4),
                Arg::U(n),
                Arg::U(m as u32),
                Arg::U(accumulate as u32),
                Arg::U(ldy),
                Arg::U(splits as u32),
            ],
            (n as u64, m as u64, 1),
        );
    }

    /// Whether the gate/up GEMM for `m` rows runs as the 64x32 tile kernel with SwiGLU
    /// in its epilogue: the tiled-GEMM range, except Q6_K on large grids (where the 64x64
    /// tile is faster).
    fn glu_fused(w: &Weight, m: usize) -> bool {
        let tiles = w.rows.div_ceil(64) * m.div_ceil(64);
        w.kind != WKind::F32 && m > MMS_MAX_ROWS && (w.kind != WKind::Q6K || tiles < MML_MAX_TILES)
    }

    /// Interleaved gate/up projection of `m` rows with SwiGLU fused: writes
    /// `silu(gate) * up` as half precision to `out` (`[m, rows / 2]`). With `half_ready`,
    /// `xh` already holds the input in half precision.
    #[allow(clippy::too_many_arguments)]
    fn gate_up_glu(&self, e: &Enc<'_>, w: &Weight, x: &Buffer, xh: &Buffer, out: &Buffer, m: usize, half_ready: bool) {
        if !half_ready {
            e.threads(
                self.pipeline("to_half"),
                &[Arg::B(x), Arg::B(xh)],
                ((m * w.cols / 4) as u64, 1, 1),
            );
        }
        let stage = if (w.cols / 32).is_multiple_of(2) {
            "mmlg"
        } else {
            "mmlg1"
        };
        let args = [
            Arg::B(&w.buf),
            Arg::B(xh),
            Arg::B(out),
            Arg::U(w.rows as u32),
            Arg::U(w.cols as u32),
            Arg::U(m as u32),
            Arg::U(self.act),
            Arg::U((w.rows / 2) as u32),
        ];
        e.groups(
            self.pipeline(&format!("{stage}_{}", w.kind.suffix())),
            &args,
            ((w.rows as u64).div_ceil(64), (m as u64).div_ceil(32), 1),
            128,
        );
    }

    /// Whether every segment of a linear layer reads only the half-precision input (`xh`)
    /// for `m` rows, so the producer may write half precision directly.
    fn reads_only_half(segs: &[Weight], m: usize) -> bool {
        segs.iter().all(|w| reads_half(w.kind, m))
    }

    /// RMSNorm into `y` (F32), or into `xh` as half precision when the next linear
    /// layer reads only that; returns whether it wrote `xh`.
    #[allow(clippy::too_many_arguments)]
    fn rms_for(
        &self,
        e: &Enc<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        xh: &Buffer,
        rows: usize,
        next: &[Weight],
    ) -> bool {
        let half = Self::reads_only_half(next, rows);
        let c = &self.config;
        let args = [
            Arg::B(x),
            Arg::B(w),
            Arg::B(if half { xh } else { y }),
            Arg::B(x),
            Arg::U(c.hidden_size as u32),
            Arg::F(c.rms_norm_eps),
            Arg::U(0),
        ];
        e.groups(
            self.pipeline(if half { "rms_norm_h" } else { "rms_norm" }),
            &args,
            (rows as u64, 1, 1),
            256,
        );
        half
    }

    /// MLP down projection of `m` rows added to the residual stream `hidden`: directly,
    /// or through `tmp` and the post-FFN norm when the layer has one.
    #[allow(clippy::too_many_arguments)]
    fn down(
        &self,
        e: &Enc<'_>,
        layer: &Layer,
        x: &Buffer,
        xh: &Buffer,
        tmp: &Buffer,
        hidden: &Buffer,
        m: usize,
        half_ready: bool,
    ) {
        let down = std::slice::from_ref(&layer.down);
        match &layer.ffn_out_norm {
            Some(w) => {
                self.linear_segments(e, down, x, xh, tmp, m, false, half_ready);
                self.rms_add(e, tmp, w, hidden, m);
            }
            None => self.linear_segments(e, down, x, xh, hidden, m, true, half_ready),
        }
    }

    /// `y += rmsnorm(x) * w` over `rows` rows (post-norm and residual add).
    fn rms_add(&self, e: &Enc<'_>, x: &Buffer, w: &Buffer, y: &Buffer, rows: usize) {
        let c = &self.config;
        let args = [
            Arg::B(x),
            Arg::B(w),
            Arg::B(y),
            Arg::B(x),
            Arg::U(c.hidden_size as u32),
            Arg::F(c.rms_norm_eps),
            Arg::U(2),
        ];
        e.groups(self.pipeline("rms_norm"), &args, (rows as u64, 1, 1), 256);
    }

    fn rms(&self, e: &Enc<'_>, x: &Buffer, w: &Buffer, y: &Buffer, rows: usize, gather: Option<&Buffer>) {
        let c = &self.config;
        let args = [
            Arg::B(x),
            Arg::B(w),
            Arg::B(y),
            Arg::B(gather.unwrap_or(x)),
            Arg::U(c.hidden_size as u32),
            Arg::F(c.rms_norm_eps),
            Arg::U(gather.is_some() as u32),
        ];
        e.groups(self.pipeline("rms_norm"), &args, (rows as u64, 1, 1), 256);
    }
}

impl LanguageModel for MetalLlama {
    fn config(&self) -> &LlamaConfig {
        &self.config
    }

    fn device_name(&self) -> String {
        format!("metal ({})", self.device.name())
    }

    fn init_kv_cache(&self, num_blocks: usize, block_size: usize) -> Result<()> {
        if !block_size.is_multiple_of(8) {
            return Err(RllmError::BackendError(
                "Metal executor needs a KV block size divisible by 8".into(),
            ));
        }
        let c = &self.config;
        let elem = if self.kv_type == "f16" { 2 } else { 4 };
        let bytes = (num_blocks * c.num_key_value_heads * block_size * c.head_dim() * elem) as u64;
        let mut st = self
            .state
            .lock()
            .map_err(|_| RllmError::BackendError("Metal state poisoned".into()))?;
        st.kv = (0..c.num_hidden_layers)
            .map(|_| {
                (
                    self.device.new_buffer(bytes, MTLResourceOptions::StorageModePrivate),
                    self.device.new_buffer(bytes, MTLResourceOptions::StorageModePrivate),
                )
            })
            .collect();
        // Zero the cache: the tiled attention kernel reads whole 8-key groups (masking
        // unused keys), so unwritten slots must hold finite values.
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let blit = cb.new_blit_command_encoder();
            for (k, v) in &st.kv {
                blit.fill_buffer(k, metal::NSRange::new(0, bytes), 0);
                blit.fill_buffer(v, metal::NSRange::new(0, bytes), 0);
            }
            blit.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        });
        st.block_size = block_size;
        st.num_blocks = num_blocks;
        Ok(())
    }

    fn forward_cached(&self, batch: &ForwardBatch<'_>) -> Result<Vec<f32>> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| RllmError::BackendError("Metal state poisoned".into()))?;
        let st = &mut *guard;
        if st.kv.is_empty() {
            return Err(RllmError::BackendError(
                "KV cache not initialised; call init_kv_cache".into(),
            ));
        }
        self.validate(batch, st.block_size, st.num_blocks)?;

        let c = &self.config;
        let n = batch.tokens.len();
        let r = batch.logits_rows.len();
        let (h, inter, hd) = (c.hidden_size, c.intermediate_size, c.head_dim());
        let (nq, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let q_dim = c.q_dim();
        let kv_dim = nkv * hd;
        let qkv_dim = q_dim + 2 * kv_dim;

        // Flatten block tables, sharing one copy between consecutive rows of a sequence.
        let mut tables: Vec<u32> = Vec::new();
        let mut table_off: Vec<u32> = Vec::with_capacity(n);
        for (i, bt) in batch.block_tables.iter().enumerate() {
            if i > 0 && batch.block_tables[i - 1].block_ids == bt.block_ids {
                table_off.push(table_off[i - 1]);
            } else {
                table_off.push(tables.len() as u32);
                tables.extend(bt.block_ids.iter().map(|&b| b as u32));
            }
        }
        let positions: Vec<u32> = batch.positions.iter().map(|&p| p as u32).collect();
        // Group consecutive rows of one sequence (same table, consecutive positions) into
        // tiles of up to 32 for the tiled attention kernel; lone rows (decode) use the
        // per-row kernel, which parallelises over keys instead.
        let mut tiles: Vec<[u32; 2]> = Vec::new();
        let mut singles: Vec<u32> = Vec::new();
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n
                && j - i < ATTN_TILE_ROWS
                && table_off[j] == table_off[i]
                && batch.positions[j] == batch.positions[j - 1] + 1
            {
                j += 1;
            }
            if j - i >= 2 {
                tiles.push([i as u32, (j - i) as u32]);
            } else {
                singles.push(i as u32);
            }
            i = j;
        }
        let logit_rows: Vec<u32> = batch.logits_rows.iter().map(|&x| x as u32).collect();

        // (Re)allocate scratch when the batch outgrows it.
        let sc = &mut st.scratch;
        if n > sc.rows || r > sc.logit_rows || tables.len() > sc.table_len {
            // (q gets 32 rows of slack: the tiled attention kernel loads 8-row fragments for
            // each of its four simdgroups.)
            let rows = n.max(sc.rows);
            let lrows = r.max(sc.logit_rows);
            let tlen = tables.len().max(sc.table_len).max(1);
            let f = |len: usize| {
                self.device
                    .new_buffer((len * 4) as u64, MTLResourceOptions::StorageModeShared)
            };
            sc.bufs.clear();
            for (name, len) in [
                ("tokens", rows),
                ("positions", rows),
                ("table_off", rows),
                ("logit_rows", lrows),
                ("tables", tlen),
                ("hidden", rows * h),
                ("normed", rows * h),
                ("qkv", (rows + ATTN_TILE_ROWS) * qkv_dim),
                ("tiles", rows * 2),
                ("singles", rows),
                ("attn", rows * q_dim),
                ("gu", rows * 2 * inter),
                ("act", rows * inter),
                ("final", lrows * h),
                // Half-precision copy of a linear layer's input (prefill GEMM).
                // At least SMALL_BATCH_READ_ROWS rows: the small-batch GEMM reads whole 8-row
                // fragments (rows past the batch only feed discarded outputs).
                (
                    "xh",
                    rows.max(lrows).max(SMALL_BATCH_READ_ROWS) * h.max(inter).max(q_dim) / 2 + 4,
                ),
                ("logits", lrows * c.vocab_size),
            ] {
                sc.bufs.insert(name, f(len));
            }
            sc.rows = rows;
            sc.logit_rows = lrows;
            sc.table_len = tlen;
        }
        // Decode attention splits each row's context into chunks of DECODE_CHUNK keys
        // (one threadgroup each); partials need a buffer sized by the longest context.
        let max_single_ctx = singles
            .iter()
            .map(|&r| batch.positions[r as usize] + 1)
            .max()
            .unwrap_or(0);
        let attn_heads = if gqa_kernel(nq / nkv, hd) && std::env::var_os("RLLM_NO_GQA_ATTN").is_none() {
            nkv
        } else {
            nq
        };
        let mut decode_chunk = DECODE_CHUNK;
        while decode_chunk > DECODE_CHUNK_MIN
            && attn_heads * singles.len() * max_single_ctx.div_ceil(decode_chunk) < DECODE_MIN_GROUPS
        {
            decode_chunk /= 2;
        }
        let nsplit = max_single_ctx.div_ceil(decode_chunk).max(1);
        let part_len = (singles.len() * nq * nsplit * (hd + 2)).max(1) * 4;
        if sc
            .bufs
            .get("attn_part")
            .is_none_or(|buf| (buf.length() as usize) < part_len)
        {
            sc.bufs.insert(
                "attn_part",
                self.device
                    .new_buffer(part_len as u64, MTLResourceOptions::StorageModePrivate),
            );
        }
        let b = |name: &str| &sc.bufs[name];
        write_buffer(b("tokens"), batch.tokens);
        write_buffer(b("positions"), &positions);
        write_buffer(b("table_off"), &table_off);
        write_buffer(b("logit_rows"), &logit_rows);
        write_buffer(b("tables"), &tables);
        write_buffer(b("tiles"), &tiles);
        write_buffer(b("singles"), &singles);

        let scale = c.variant.attention_scale.unwrap_or(1.0 / (hd as f32).sqrt());
        let result = objc::rc::autoreleasepool(|| -> Result<Vec<f32>> {
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let e = Enc { enc };

            // Embedding lookup.
            e.threads(
                self.pipeline(&format!("embed_{}", self.embed.kind.suffix())),
                &[
                    Arg::B(&self.embed.buf),
                    Arg::B(b("tokens")),
                    Arg::B(b("hidden")),
                    Arg::U(h as u32),
                    Arg::F(c.variant.embedding_scale.unwrap_or(1.0)),
                ],
                ((h / 8) as u64, n as u64, 1),
            );

            for (li, layer) in self.layers.iter().enumerate() {
                let (kc, vc) = &st.kv[li];
                // Sliding-window layers attend to their last `window` positions and may
                // use their own RoPE table.
                let window = c.layer_window(li);
                let (cos, sin) = match (&self.local_rope, window) {
                    (Some((lc, ls)), Some(_)) => (lc, ls),
                    _ => (&self.cos, &self.sin),
                };
                let window = window.unwrap_or(0) as u32;
                // Attention block: norm -> fused QKV -> RoPE on q and k heads -> KV write ->
                // attention -> output projection accumulated into the residual stream.
                let ready = self.rms_for(&e, b("hidden"), &layer.attn_norm, b("normed"), b("xh"), n, &layer.qkv);
                self.linear_segments(&e, &layer.qkv, b("normed"), b("xh"), b("qkv"), n, false, ready);
                if layer.qkv_bias.is_some() || layer.qk_norm.is_some() {
                    let flags = u32::from(layer.qkv_bias.is_some()) | (u32::from(layer.qk_norm.is_some()) << 1);
                    // Unused buffers are bound to a valid placeholder.
                    let placeholder = &self.final_norm;
                    e.groups(
                        self.pipeline("qkv_prep"),
                        &[
                            Arg::B(b("qkv")),
                            Arg::B(layer.qkv_bias.as_ref().unwrap_or(placeholder)),
                            Arg::B(layer.qk_norm.as_ref().unwrap_or(placeholder)),
                            Arg::U(nq as u32),
                            Arg::U(nkv as u32),
                            Arg::U(hd as u32),
                            Arg::U(qkv_dim as u32),
                            Arg::U(flags),
                            Arg::F(c.rms_norm_eps),
                        ],
                        ((nq + 2 * nkv) as u64, n as u64, 1),
                        32,
                    );
                }
                e.threads(
                    self.pipeline("rope"),
                    &[
                        Arg::B(b("qkv")),
                        Arg::B(cos),
                        Arg::B(sin),
                        Arg::B(b("positions")),
                        Arg::U((nq + nkv) as u32),
                        Arg::U(hd as u32),
                        Arg::U(qkv_dim as u32),
                    ],
                    ((hd / 2) as u64, (nq + nkv) as u64, n as u64),
                );
                e.threads(
                    self.pipeline(&format!("kv_write_{}", self.kv_type)),
                    &[
                        Arg::B(b("qkv")),
                        Arg::U(q_dim as u32),
                        Arg::U((q_dim + kv_dim) as u32),
                        Arg::U(qkv_dim as u32),
                        Arg::B(kc),
                        Arg::B(vc),
                        Arg::B(b("tables")),
                        Arg::B(b("table_off")),
                        Arg::B(b("positions")),
                        Arg::U(nkv as u32),
                        Arg::U(hd as u32),
                        Arg::U(st.block_size as u32),
                    ],
                    (hd as u64, nkv as u64, n as u64),
                );
                let attn_base = [
                    Arg::B(b("qkv")),
                    Arg::B(kc),
                    Arg::B(vc),
                    Arg::B(b("attn")),
                    Arg::B(b("tables")),
                    Arg::B(b("table_off")),
                    Arg::B(b("positions")),
                    Arg::U(nq as u32),
                    Arg::U(nkv as u32),
                    Arg::U(hd as u32),
                    Arg::U(st.block_size as u32),
                    Arg::F(scale),
                ];
                // Buffer 12: the tile or row list; 13: q row stride; 14-16: decode split
                // arguments (unused by the tile kernel); 17: sliding window (0: none).
                let attn_args = |extra, split| {
                    let mut v = attn_base.to_vec();
                    v.push(Arg::B(extra));
                    v.push(Arg::U(qkv_dim as u32));
                    v.extend::<[Arg<'_>; 3]>(split);
                    v.push(Arg::U(window));
                    v
                };
                if !tiles.is_empty() {
                    // Dynamic threadgroup memory: K, then V, staging (KB x hd halves).
                    let tg_bytes = (ATTN_KB * (hd + 8) * 2) as u64;
                    e.enc.set_threadgroup_memory_length(0, tg_bytes);
                    e.groups(
                        self.pipeline(&format!("attention_tile32_hd{hd}_{}", self.kv_type)),
                        &attn_args(b("tiles"), [Arg::U(0); 3]),
                        (nq as u64, tiles.len() as u64, 1),
                        128 * attn_tile_parts(hd) as u64,
                    );
                }
                if !singles.is_empty() {
                    let args = attn_args(
                        b("singles"),
                        [
                            Arg::B(b("attn_part")),
                            Arg::U(decode_chunk as u32),
                            Arg::U(nsplit as u32),
                        ],
                    );
                    let name = if attn_heads == nkv && nkv != nq {
                        format!("attention_gqa{}_hd{hd}_{}", nq / nkv, self.kv_type)
                    } else {
                        format!("attention_hd{hd}_{}", self.kv_type)
                    };
                    e.groups(
                        self.pipeline(&name),
                        &args,
                        (attn_heads as u64, singles.len() as u64, nsplit as u64),
                        128,
                    );
                    if nsplit > 1 {
                        e.groups(
                            self.pipeline("attn_reduce"),
                            &[
                                Arg::B(b("attn_part")),
                                Arg::B(b("attn")),
                                Arg::B(b("singles")),
                                Arg::U(nq as u32),
                                Arg::U(hd as u32),
                                Arg::U(nsplit as u32),
                            ],
                            (nq as u64, singles.len() as u64, 1),
                            hd as u64,
                        );
                    }
                }
                match &layer.attn_out_norm {
                    Some(w) => {
                        self.linear(&e, &layer.o, b("attn"), b("xh"), b("normed"), n, false);
                        self.rms_add(&e, b("normed"), w, b("hidden"), n);
                    }
                    None => self.linear(&e, &layer.o, b("attn"), b("xh"), b("hidden"), n, true),
                }

                // MLP block: norm -> fused gate/up -> SwiGLU -> down projection accumulated
                // into the residual stream.
                let ready = self.rms_for(
                    &e,
                    b("hidden"),
                    &layer.ffn_norm,
                    b("normed"),
                    b("xh"),
                    n,
                    &layer.gate_up,
                );
                let down = std::slice::from_ref(&layer.down);
                let down_half = Self::reads_only_half(down, n);
                if layer.gu_interleaved && down_half && Self::glu_fused(&layer.gate_up[0], n) {
                    // Gate/up GEMM with SwiGLU in its epilogue, writing the down
                    // projection's half-precision input to `act`.
                    self.gate_up_glu(&e, &layer.gate_up[0], b("normed"), b("xh"), b("act"), n, ready);
                    self.down(&e, layer, b("act"), b("act"), b("normed"), b("hidden"), n, true);
                } else {
                    self.linear_segments(&e, &layer.gate_up, b("normed"), b("xh"), b("gu"), n, false, ready);
                    let name = match (layer.gu_interleaved, down_half) {
                        (false, false) => "swiglu",
                        (false, true) => "swiglu_h",
                        (true, false) => "swiglu_i",
                        (true, true) => "swiglu_ih",
                    };
                    e.threads(
                        self.pipeline(name),
                        &[
                            Arg::B(b("gu")),
                            Arg::B(if down_half { b("xh") } else { b("act") }),
                            Arg::U(inter as u32),
                            Arg::U(self.act),
                        ],
                        ((n * inter) as u64, 1, 1),
                    );
                    self.down(&e, layer, b("act"), b("xh"), b("normed"), b("hidden"), n, down_half);
                }
            }

            // Final norm on the requested rows only, then the LM head.
            self.rms(&e, b("hidden"), &self.final_norm, b("final"), r, Some(b("logit_rows")));
            self.linear(&e, &self.lm_head, b("final"), b("xh"), b("logits"), r, false);

            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if cb.status() == metal::MTLCommandBufferStatus::Error {
                return Err(RllmError::BackendError("Metal command buffer failed".to_string()));
            }
            let len = r * c.vocab_size;
            // SAFETY: the GPU work has completed; the shared buffer holds `len` floats.
            let logits = unsafe { std::slice::from_raw_parts(b("logits").contents() as *const f32, len) };
            Ok(logits.to_vec())
        });
        result
    }
}
