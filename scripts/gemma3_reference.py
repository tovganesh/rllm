#!/usr/bin/env python3
"""Independent float32 NumPy reference for Gemma 3 (text) perplexity.

Usage: python3 scripts/gemma3_reference.py <model-Q8_0.gguf> <text file> <ctx> [window]

Reads the GGUF directly (F32 and Q8_0 tensors), tokenizes with `llama-tokenize`, and
computes perplexity with llama.cpp's protocol (non-overlapping chunks of ctx tokens,
first token replaced by BOS, the second half of each chunk scored) using plain dense
float32 math: NeoX RoPE (10000 on the sliding-window layers, rope.freq_base on every
6th, global, layer), per-head Q/K RMSNorm, a sliding-window causal mask (`q - k <
window`, default: the file's attention.sliding_window), post-attention / post-MLP norms,
GELU (tanh) gate and embeddings scaled by sqrt(hidden). It shares no code with rllm or
llama.cpp's compute graph; it exists because llama.cpp's own Gemma 3 perplexity drifts
once the window truncates (rllm's sliding-window test is checked against this instead).
Requires numpy. A 1B model at ctx 1024 takes about a minute per chunk.
"""
import json, struct, subprocess, sys
import numpy as np

path, text_path, ctx = sys.argv[1], sys.argv[2], int(sys.argv[3])
f = open(path, 'rb'); data = f.read()
pos = 0
def rd(fmt):
    global pos
    v = struct.unpack_from(fmt, data, pos); pos += struct.calcsize(fmt); return v[0]
def rs():
    global pos
    n = rd('<Q'); s = data[pos:pos+n].decode('utf-8', 'replace'); pos += n; return s
assert data[:4] == b'GGUF'; pos = 4
rd('<I'); nt = rd('<Q'); nkv = rd('<Q')
FMT = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
def val(t):
    if t == 8: return rs()
    if t in FMT: return rd(FMT[t])
    at = rd('<I'); n = rd('<Q'); return [val(at) for _ in range(n)]
meta = {}
for _ in range(nkv):
    k = rs(); t = rd('<I'); meta[k] = val(t)
tensors = {}
for _ in range(nt):
    n = rs(); nd = rd('<I'); dims = [rd('<Q') for _ in range(nd)]; t = rd('<I'); off = rd('<Q')
    tensors[n] = (dims, t, off)
align = meta.get('general.alignment', 32)
base = (pos + align - 1) // align * align

def get(name, rows=None):
    dims, t, off = tensors[name]
    ne0 = dims[0]; nrow = int(np.prod(dims[1:])) if len(dims) > 1 else 1
    o = base + off
    if t == 0:
        return np.frombuffer(data, np.float32, ne0 * nrow, o).reshape(nrow, ne0) if len(dims) > 1 else np.frombuffer(data, np.float32, ne0, o).copy()
    assert t == 8, t
    nb = ne0 // 32
    raw = np.frombuffer(data, np.uint8, nrow * nb * 34, o).reshape(nrow, nb, 34)
    if rows is not None: raw = raw[rows]
    d = raw[:, :, :2].copy().view(np.float16).astype(np.float32)
    q = raw[:, :, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(raw.shape[0], ne0)

A = 'gemma3'
H = meta[f'{A}.embedding_length']; L = meta[f'{A}.block_count']
nh = meta[f'{A}.attention.head_count']; nkvh = meta[f'{A}.attention.head_count_kv']
hd = meta[f'{A}.attention.key_length']; eps = meta[f'{A}.attention.layer_norm_rms_epsilon']
base_g = meta[f'{A}.rope.freq_base']; base_l = 10000.0

window = int(sys.argv[4]) if len(sys.argv) > 4 else meta[f'{A}.attention.sliding_window']
out = subprocess.run(['llama-tokenize', '-m', path, '-f', text_path, '--ids', '--log-disable', '--no-parse-special'],
                     capture_output=True, text=True).stdout.strip().splitlines()
all_ids = json.loads([l for l in out if l.startswith('[')][-1])

def rms(v, w): return v / np.sqrt((v * v).mean(-1, keepdims=True) + eps) * w
def rope(v, theta):  # v: [T, heads, hd], NeoX (rotate halves)
    T = v.shape[0]
    half = hd // 2
    inv = 1.0 / theta ** (np.arange(half, dtype=np.float64) * 2 / hd)
    ang = np.arange(T, dtype=np.float64)[:, None] * inv[None, :]
    c = np.cos(ang).astype(np.float32)[:, None, :]; s = np.sin(ang).astype(np.float32)[:, None, :]
    a, b = v[..., :half], v[..., half:]
    return np.concatenate([a * c - b * s, a * s + b * c], -1)
def gelu(g): return 0.5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g ** 3)))

def chunk_nll(ids):
    T = len(ids)
    x = get('token_embd.weight', rows=ids) * np.float32(np.sqrt(H))
    qi = np.arange(T)[:, None]; ki = np.arange(T)[None, :]
    causal = ki <= qi
    for il in range(L):
        p = f'blk.{il}.'
        local = il % 6 < 5
        xn = rms(x, get(p + 'attn_norm.weight'))
        q = (xn @ get(p + 'attn_q.weight').T).reshape(T, nh, hd)
        k = (xn @ get(p + 'attn_k.weight').T).reshape(T, nkvh, hd)
        v = (xn @ get(p + 'attn_v.weight').T).reshape(T, nkvh, hd)
        q = rms(q, get(p + 'attn_q_norm.weight')); k = rms(k, get(p + 'attn_k_norm.weight'))
        th = base_l if local else base_g
        q = rope(q, th); k = rope(k, th)
        mask = causal & ((qi - ki < window) if local else True)
        out = np.zeros((T, nh, hd), np.float32)
        for h in range(nh):
            kh = h // (nh // nkvh)
            s = (q[:, h, :] @ k[:, kh, :].T) / np.float32(np.sqrt(hd))
            s = np.where(mask, s, -np.inf)
            s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
            out[:, h, :] = s @ v[:, kh, :]
        a = out.reshape(T, nh * hd) @ get(p + 'attn_output.weight').T
        x = x + rms(a, get(p + 'post_attention_norm.weight'))
        xn = rms(x, get(p + 'ffn_norm.weight'))
        g = xn @ get(p + 'ffn_gate.weight').T; u = xn @ get(p + 'ffn_up.weight').T
        m = (gelu(g) * u) @ get(p + 'ffn_down.weight').T
        x = x + rms(m, get(p + 'post_ffw_norm.weight'))
    
    first = ctx // 2
    xs = rms(x[first:ctx - 1], get('output_norm.weight'))
    V = tensors['token_embd.weight'][0][1]
    tgt = np.zeros(len(xs), np.float32)
    targets = ids[first + 1:ctx]
    mx = np.full(len(xs), -np.inf, np.float64); acc = np.zeros(len(xs), np.float64)
    step = 16384
    for r0 in range(0, V, step):
        rows = np.arange(r0, min(V, r0 + step))
        lg = (xs @ get('token_embd.weight', rows=rows).T).astype(np.float64)
        m = np.maximum(mx, lg.max(-1)); acc = acc * np.exp(mx - m) + np.exp(lg - m[:, None]).sum(-1); mx = m
        sel = (targets >= r0) & (targets < r0 + len(rows))
        tgt[sel] = lg[np.where(sel)[0], targets[sel] - r0]
    nll = (mx + np.log(acc) - tgt).mean()
    return nll

nlls = []
for c in range(len(all_ids) // ctx):
    ids = np.array(all_ids[c * ctx:(c + 1) * ctx])
    ids[0] = meta['tokenizer.ggml.bos_token_id']
    nlls.append(chunk_nll(ids))
    print(f'[{c + 1}] {np.exp(np.mean(nlls)):.4f}', file=sys.stderr)
print(f'window {window}, ctx {ctx}, {len(nlls)} chunks: PPL = {np.exp(np.mean(nlls)):.4f}')
