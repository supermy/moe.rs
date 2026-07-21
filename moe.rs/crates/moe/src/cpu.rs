//! CPU 参考后端。
//!
//! 仅用于正确性验证与调试。生产路径走 CUDA。
//! AGENT.md 安全提示：避免在 Linux 上进行大型 CPU 推理运行。

use crate::dequant;
use crate::gguf::{self, GgufDType};
use crate::hparams::DeepSeek2HParams;
use crate::model::{LayerWeights, ModelWeights, WeightRef};
use crate::tensor::Tensor;
use rayon::prelude::*;

// ============================================================
// 基础算子
// ============================================================

/// RMSNorm：x / sqrt(mean(x²) + eps) * weight
///
/// 精度与 llama.cpp `ggml_compute_forward_rms_norm_f32` 一致：
/// - sum(x²) 在 f64 中累加
/// - mean = (f32) sum / cols
/// - scale = 1.0f / sqrtf(mean + eps)  (全 f32)
pub fn rms_norm(x: &Tensor, weight: &[f32], eps: f32) -> Tensor {
    debug_assert_eq!(x.dims.last(), Some(&weight.len()));
    let cols = *x.dims.last().unwrap();
    let rows = x.nelements() / cols;
    let mut out = x.clone();
    for r in 0..rows {
        let row = &x.data[r * cols..(r + 1) * cols];
        let mut sum_sq = 0.0f64;
        for &v in row {
            sum_sq += (v as f64) * (v as f64);
        }
        let mean_f = (sum_sq / cols as f64) as f32;
        let scale = 1.0f32 / (mean_f + eps).sqrt();
        for c in 0..cols {
            out.data[r * cols + c] = row[c] * scale * weight[c];
        }
    }
    out
}

/// RMSNorm（裸 f32 切片版）：x / sqrt(mean(x²) + eps) * weight
///
/// 精度与 llama.cpp 一致：mean 在 f64 中累加后转 f32，sqrt/scale 全在 f32。
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let cols = x.len();
    let mut sum_sq = 0.0f64;
    for &v in x.iter() {
        sum_sq += (v as f64) * (v as f64);
    }
    let mean_f = (sum_sq / cols as f64) as f32;
    let scale = 1.0f32 / (mean_f + eps).sqrt();
    for c in 0..cols {
        x[c] = x[c] * scale * weight[c];
    }
}

/// SiLU 激活：x * sigmoid(x)
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// F32 矩阵乘法：y = W @ x
/// W: [n_out, n_in] row-major, x: [n_in], y: [n_out]
pub fn matmul_f32(w: &[f32], x: &[f32], n_in: usize, y: &mut [f32]) {
    let n_out = y.len();
    for i in 0..n_out {
        let mut sum = 0.0f32;
        for j in 0..n_in {
            sum += w[i * n_in + j] * x[j];
        }
        y[i] = sum;
    }
}

/// GPT-J 型 RoPE（NORM，交错对）。
/// 对 x 的前 dim 个元素做旋转：每对 (x[2i], x[2i+1]) 旋转 theta_i = pos / base^(2i/dim)
pub fn rope_norm(x: &mut [f32], pos: f32, dim: usize, freq_base: f32) {
    let half = dim / 2;
    for i in 0..half {
        let theta = pos / freq_base.powf(2.0 * i as f32 / dim as f32);
        let (sin, cos) = theta.sin_cos();
        let x0 = x[2 * i];
        let x1 = x[2 * i + 1];
        x[2 * i] = x0 * cos - x1 * sin;
        x[2 * i + 1] = x0 * sin + x1 * cos;
    }
}

/// Softmax in-place
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

// ============================================================
// 反量化 + matmul
// ============================================================

/// 将量化权重反量化为 f32 行主序矩阵。
/// GGUF ne=[n_in, n_out, ...] → 输出 [n_out, n_in, ...] row-major
pub fn dequantize_weight(w: &WeightRef) -> Vec<f32> {
    let n = w.nelements();
    let mut out = vec![0.0f32; n];
    match w.dtype {
        GgufDType::F32 => {
            for (i, o) in out.iter_mut().enumerate().take(n) {
                *o = f32::from_le_bytes(w.data[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GgufDType::F16 => {
            for (i, o) in out.iter_mut().enumerate().take(n) {
                *o = dequant::f16_to_f32([w.data[i * 2], w.data[i * 2 + 1]]);
            }
        }
        GgufDType::Q8_0 => dequant::dequantize_row_q8_0(w.data, &mut out),
        GgufDType::Q4K => dequant::dequantize_row_q4_k(w.data, &mut out),
        GgufDType::Q5K => dequant::dequantize_row_q5_k(w.data, &mut out),
        GgufDType::Q6K => dequant::dequantize_row_q6_k(w.data, &mut out),
        GgufDType::IQ3XXS => dequant::dequantize_row_iq3_xxs(w.data, &mut out),
        GgufDType::IQ3S => dequant::dequantize_row_iq3_s(w.data, &mut out),
        GgufDType::IQ4NL => dequant::dequantize_row_iq4_nl(w.data, &mut out),
        GgufDType::IQ4XS => dequant::dequantize_row_iq4_xs(w.data, &mut out),
        _ => panic!("unsupported dtype: {:?}", w.dtype),
    }
    out
}

/// 量化权重 matmul（2D）：y = W @ x
/// W 从 weight 反量化，shape [n_out, n_in] row-major
pub fn matmul_quant(weight: &WeightRef, n_in: usize, _n_out: usize, x: &[f32], y: &mut [f32]) {
    let w = dequantize_weight(weight);
    matmul_f32(&w, x, n_in, y);
}

/// 从 F32 权重读取向量（用于 RMSNorm 权重等）
pub fn read_f32_weight(w: &WeightRef) -> Vec<f32> {
    dequantize_weight(w)
}

// ============================================================
// MLA 注意力前向（吸收优化）
// ============================================================

/// MLA 单层前向（单 token，CPU 参考）。
///
/// 计算图（吸收优化，与 llama.cpp deepseek2.cpp 一致）：
/// 1. q = W_q_b @ rmsnorm(W_q_a @ x)  → [n_head, key_length_mla]
/// 2. kv_cmpr_pe = W_kv_a_mqa @ x     → [kv_lora_rank + rope_dim]
/// 3. RoPE(q_pe, k_pe), rmsnorm(kv_cmpr)
/// 4. q_absorbed = W_k_b @ q_nope      → [n_head, kv_lora_rank]  (吸收)
/// 5. Q = concat(q_absorbed, q_pe), K = concat(kv_cmpr, k_pe), V = kv_cmpr
/// 6. kqv = softmax(Q·K^T * scale) · V  → [n_head, kv_lora_rank]
/// 7. out = W_o @ concat(W_v_b @ kqv)   → [embedding]
///
/// KV cache 布局：[capacity, kv_lora_rank + rope_dim] row-major，每层独立。
pub fn mla_forward(
    layer: &LayerWeights,
    hp: &DeepSeek2HParams,
    x: &[f32],
    kv_cache: &mut [f32],
    cache_len: usize,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_head = hp.head_count as usize;
    let q_lora = hp.q_lora_rank as usize;
    let kv_lora = hp.kv_lora_rank as usize;
    let rope_dim = hp.rope_dimension_count as usize;
    let head_dim_mla = hp.key_length_mla as usize; // 256 = nope(192) + rope(64)
    let nope_dim = head_dim_mla - rope_dim;        // 192
    let v_dim = hp.value_length_mla as usize;      // 256
    let row_width = kv_lora + rope_dim;            // 576
    let eps = hp.rms_epsilon;

    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    // --- 1. Q 压缩 → RMSNorm → Q 解压 ---
    let wq_a = layer.attn_q_a.ok_or("missing attn_q_a")?;
    let wq_a_norm = layer.attn_q_a_norm.ok_or("missing attn_q_a_norm")?;
    let wq_b = layer.attn_q_b.ok_or("missing attn_q_b")?;

    let mut q_a = vec![0.0f32; q_lora];
    matmul_quant(&wq_a, n_embd, q_lora, x, &mut q_a);
    let q_a_norm_w = read_f32_weight(&wq_a_norm);
    rms_norm_inplace(&mut q_a, &q_a_norm_w, eps);

    let mut q = vec![0.0f32; n_head * head_dim_mla];
    matmul_quant(&wq_b, q_lora, n_head * head_dim_mla, &q_a, &mut q);

    // --- 2. KV 压缩（含 RoPE key） ---
    let wkv_a = layer.attn_kv_a_mqa.ok_or("missing attn_kv_a_mqa")?;
    let mut kv_pe = vec![0.0f32; kv_lora + rope_dim];
    matmul_quant(&wkv_a, n_embd, kv_lora + rope_dim, x, &mut kv_pe);

    // 拆分 kv_cmpr 和 k_pe
    let mut kv_cmpr = kv_pe[..kv_lora].to_vec();
    let mut k_pe = kv_pe[kv_lora..].to_vec();

    // --- 3. RoPE ---
    let freq_base = hp.rope_freq_base;
    // q_pe: 每头的后 rope_dim 维
    for h in 0..n_head {
        let off = h * head_dim_mla + nope_dim;
        rope_norm(&mut q[off..off + rope_dim], pos as f32, rope_dim, freq_base);
    }
    // k_pe: 单个（MQA 共享）
    rope_norm(&mut k_pe, pos as f32, rope_dim, freq_base);

    // --- 4. KV 压缩 RMSNorm ---
    let wkv_norm = layer.attn_kv_a_norm.ok_or("missing attn_kv_a_norm")?;
    let kv_norm_w = read_f32_weight(&wkv_norm);
    rms_norm_inplace(&mut kv_cmpr, &kv_norm_w, eps);

    // --- 5. 写入 KV cache ---
    let cache_off = pos * row_width;
    if cache_off + row_width > kv_cache.len() {
        return Err(format!("KV cache overflow: pos={} len={}", pos, kv_cache.len()));
    }
    kv_cache[cache_off..cache_off + kv_lora].copy_from_slice(&kv_cmpr);
    kv_cache[cache_off + kv_lora..cache_off + row_width].copy_from_slice(&k_pe);

    // --- 6. 吸收：q_nope_absorbed = W_k_b @ q_nope ---
    // W_k_b: [nope_dim, kv_lora, n_head] → 每头 [kv_lora, nope_dim] row-major
    // q_nope_absorbed[h] = W_k_b[h] @ q_nope[h]  → [kv_lora]
    let wk_b = layer.attn_k_b.ok_or("missing attn_k_b")?;
    let wk_b_f32 = dequantize_weight(&wk_b);
    let mut q_absorbed = vec![0.0f32; n_head * kv_lora]; // [n_head, kv_lora]
    for h in 0..n_head {
        let w_off = h * kv_lora * nope_dim;
        let q_off = h * head_dim_mla;
        matmul_f32(
            &wk_b_f32[w_off..w_off + kv_lora * nope_dim],
            &q[q_off..q_off + nope_dim],
            nope_dim,
            &mut q_absorbed[h * kv_lora..(h + 1) * kv_lora],
        );
    }

    // --- 7. 组装 Q = concat(q_absorbed, q_pe) → [n_head, kv_lora + rope_dim] ---
    let q_dim = kv_lora + rope_dim; // 576
    let mut q_full = vec![0.0f32; n_head * q_dim];
    for h in 0..n_head {
        q_full[h * q_dim..h * q_dim + kv_lora].copy_from_slice(&q_absorbed[h * kv_lora..(h + 1) * kv_lora]);
        let pe_off = h * head_dim_mla + nope_dim;
        q_full[h * q_dim + kv_lora..h * q_dim + q_dim].copy_from_slice(&q[pe_off..pe_off + rope_dim]);
    }

    // --- 8. Attention（MQA：1 KV head，所有 Q head 共享同一 K/V） ---
    // K[t] = kv_cache[t*row_width .. t*row_width + q_dim]  (kv_cmpr + k_pe)
    // V[t] = kv_cache[t*row_width .. t*row_width + kv_lora] (kv_cmpr only)
    let kq_scale = 1.0f32 / (head_dim_mla as f32).sqrt();
    let mut kqv = vec![0.0f32; n_head * kv_lora]; // [n_head, kv_lora]

    for h in 0..n_head {
        let q_h = &q_full[h * q_dim..(h + 1) * q_dim];
        let mut scores = vec![0.0f32; cache_len];
        for t in 0..cache_len {
            let k_t = &kv_cache[t * row_width..t * row_width + q_dim];
            let mut s = 0.0f32;
            for d in 0..q_dim {
                s += q_h[d] * k_t[d];
            }
            scores[t] = s * kq_scale;
        }
        softmax_inplace(&mut scores);
        // kqv[h] = sum_t scores[t] * V[t]
        let kqv_h = &mut kqv[h * kv_lora..(h + 1) * kv_lora];
        for t in 0..cache_len {
            let v_t = &kv_cache[t * row_width..t * row_width + kv_lora];
            let w = scores[t];
            for d in 0..kv_lora {
                kqv_h[d] += w * v_t[d];
            }
        }
    }

    // --- 9. V 解压：kqv_decompressed = W_v_b @ kqv → [n_head, v_dim] ---
    // W_v_b: [kv_lora, v_dim, n_head] → 每头 [v_dim, kv_lora] row-major
    let wv_b = layer.attn_v_b.ok_or("missing attn_v_b")?;
    let wv_b_f32 = dequantize_weight(&wv_b);
    let mut kqv_dec = vec![0.0f32; n_head * v_dim]; // [n_head, v_dim]
    for h in 0..n_head {
        let w_off = h * v_dim * kv_lora;
        matmul_f32(
            &wv_b_f32[w_off..w_off + v_dim * kv_lora],
            &kqv[h * kv_lora..(h + 1) * kv_lora],
            kv_lora,
            &mut kqv_dec[h * v_dim..(h + 1) * v_dim],
        );
    }

    // --- 10. 输出投影 ---
    let wo = layer.attn_output.ok_or("missing attn_output")?;
    let mut out = vec![0.0f32; n_embd];
    matmul_quant(&wo, n_head * v_dim, n_embd, &kqv_dec, &mut out);

    Ok(out)
}

// ============================================================
// MoE 路由与专家 FFN
// ============================================================

/// Sigmoid 激活函数。
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Top-k 选择：返回降序排列的 (索引, 值)。
pub fn topk_select(scores: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let n = scores.len();
    let k = k.min(n);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(k);
    let vals: Vec<f32> = idx.iter().map(|&i| scores[i]).collect();
    (idx, vals)
}

/// 从 3D 权重栈中反量化单个专家。
/// weight: ne=[n_in, n_out, n_expert]，返回 [n_out, n_in] row-major 的 f32 数据。
fn dequantize_expert(weight: &WeightRef, expert_idx: usize) -> Vec<f32> {
    let dims = weight.dims_slice();
    assert!(dims.len() >= 3, "expected 3D weight for expert stack, got {}D", dims.len());
    let n_in = dims[0] as usize;
    let n_out = dims[1] as usize;
    let n_expert = dims[2] as usize;
    assert!(expert_idx < n_expert, "expert_idx {} >= n_expert {}", expert_idx, n_expert);

    let elems_per_expert = n_in * n_out;
    dequantize_range(weight.data, weight.dtype, expert_idx * elems_per_expert, elems_per_expert)
}

/// 从 2D 权重中反量化单行。
/// weight: ne=[n_cols, n_rows]，返回 [n_cols] f32 数据。
pub fn dequantize_row_2d(weight: &WeightRef, row_idx: usize) -> Vec<f32> {
    let dims = weight.dims_slice();
    assert!(dims.len() >= 2, "expected 2D weight, got {}D", dims.len());
    let n_cols = dims[0] as usize;
    let n_rows = dims[1] as usize;
    assert!(row_idx < n_rows, "row_idx {} >= n_rows {}", row_idx, n_rows);

    dequantize_range(weight.data, weight.dtype, row_idx * n_cols, n_cols)
}

/// 批量反量化 2D 权重的多行，返回 [n_rows_out, n_cols] 行主序 f32。
/// 用于 prefill 阶段一次性读取多个 token 的 embedding。
pub fn dequantize_rows_2d(weight: &WeightRef, row_indices: &[usize]) -> Vec<f32> {
    let dims = weight.dims_slice();
    assert!(dims.len() >= 2, "expected 2D weight, got {}D", dims.len());
    let n_cols = dims[0] as usize;
    let n_rows = dims[1] as usize;

    let mut out = vec![0.0f32; row_indices.len() * n_cols];
    for (i, &row_idx) in row_indices.iter().enumerate() {
        assert!(row_idx < n_rows, "row_idx {} >= n_rows {}", row_idx, n_rows);
        let row = dequantize_range(weight.data, weight.dtype, row_idx * n_cols, n_cols);
        out[i * n_cols..(i + 1) * n_cols].copy_from_slice(&row);
    }
    out
}

/// 反量化连续元素范围（必须从块边界开始）。
fn dequantize_range(data: &[u8], dtype: GgufDType, start_elem: usize, n_elems: usize) -> Vec<f32> {
    let byte_offset = gguf::nelements_to_bytes(dtype, start_elem as u64) as usize;
    let byte_len = gguf::nelements_to_bytes(dtype, n_elems as u64) as usize;
    let slice = &data[byte_offset..byte_offset + byte_len];
    let mut out = vec![0.0f32; n_elems];
    match dtype {
        GgufDType::F32 => {
            for i in 0..n_elems {
                out[i] = f32::from_le_bytes(slice[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GgufDType::F16 => {
            for i in 0..n_elems {
                out[i] = dequant::f16_to_f32([slice[i * 2], slice[i * 2 + 1]]);
            }
        }
        GgufDType::Q8_0 => dequant::dequantize_row_q8_0(slice, &mut out),
        GgufDType::Q4K => dequant::dequantize_row_q4_k(slice, &mut out),
        GgufDType::Q5K => dequant::dequantize_row_q5_k(slice, &mut out),
        GgufDType::Q6K => dequant::dequantize_row_q6_k(slice, &mut out),
        GgufDType::IQ3XXS => dequant::dequantize_row_iq3_xxs(slice, &mut out),
        GgufDType::IQ3S => dequant::dequantize_row_iq3_s(slice, &mut out),
        GgufDType::IQ4NL => dequant::dequantize_row_iq4_nl(slice, &mut out),
        GgufDType::IQ4XS => dequant::dequantize_row_iq4_xs(slice, &mut out),
        _ => panic!("unsupported dtype: {:?}", dtype),
    }
    out
}

/// 计算路由分数（sigmoid 概率，无偏）。
/// 返回 [n_expert] 的概率值。
pub fn compute_routing_scores(
    layer: &LayerWeights,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_expert = hp.expert_count as usize;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    let gate_inp = layer.ffn_gate_inp.ok_or("missing ffn_gate_inp")?;
    let mut logits = vec![0.0f32; n_expert];
    matmul_quant(&gate_inp, n_embd, n_expert, x, &mut logits);

    // sigmoid 激活
    let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
    Ok(probs)
}

/// Dense FFN 前向（SiLU gated，用于 layer 0）。
/// out = W_down @ (SiLU(W_gate @ x) * (W_up @ x))
pub fn ffn_forward_dense(
    layer: &LayerWeights,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff = hp.feed_forward_length as usize;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    let w_gate = layer.ffn_gate.ok_or("missing ffn_gate")?;
    let w_up = layer.ffn_up.ok_or("missing ffn_up")?;
    let w_down = layer.ffn_down.ok_or("missing ffn_down")?;

    let mut gate = vec![0.0f32; n_ff];
    let mut up = vec![0.0f32; n_ff];
    matmul_quant(&w_gate, n_embd, n_ff, x, &mut gate);
    matmul_quant(&w_up, n_embd, n_ff, x, &mut up);

    let mut act = vec![0.0f32; n_ff];
    for i in 0..n_ff {
        act[i] = silu(gate[i]) * up[i];
    }

    let mut out = vec![0.0f32; n_embd];
    matmul_quant(&w_down, n_ff, n_embd, &act, &mut out);

    Ok(out)
}

/// MoE FFN 前向（路由 + top-k 专家 + 共享专家）。
///
/// 计算图（与 llama.cpp deepseek2.cpp 一致）：
/// 1. probs = sigmoid(W_gate_inp @ x)          — 无偏概率
/// 2. selection = probs + exp_probs_b           — 有偏，仅用于 top-k
/// 3. top-k 选择，weights = probs[selected]      — 从无偏概率取值
/// 4. weights /= sum(weights), weights *= scale  — 归一化 + 缩放
/// 5. 每专家: W_down @ (SiLU(W_gate @ x) * (W_up @ x))
/// 6. moe_out = sum_i(weights_i * expert_out_i)
/// 7. shared = W_down_shexp @ (SiLU(W_gate_shexp @ x) * (W_up_shexp @ x))
/// 8. out = moe_out + shared
pub fn moe_forward(
    layer: &LayerWeights,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff_exp = hp.expert_ffn_length as usize;
    let n_expert = hp.expert_count as usize;
    let top_k = hp.expert_used_count as usize;
    let w_scale = hp.expert_weights_scale;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    // --- 1. 路由概率 ---
    let probs = compute_routing_scores(layer, hp, x)?;

    // --- 2. 选择概率（加偏置，仅用于 top-k） ---
    let mut selection_probs = probs.clone();
    if let Some(ref bias_ref) = layer.exp_probs_b {
        let bias = read_f32_weight(bias_ref);
        if bias.len() == n_expert {
            for i in 0..n_expert {
                selection_probs[i] += bias[i];
            }
        }
    }

    // --- 3. Top-k 选择 ---
    let (selected, _) = topk_select(&selection_probs, top_k);

    // --- 4. 权重提取 + 归一化 + 缩放 ---
    let mut weights: Vec<f32> = selected.iter().map(|&i| probs[i]).collect();
    let sum: f32 = weights.iter().sum();
    let sum = sum.max(6.103_515_6e-5); // clamp 避免除零
    for w in &mut weights {
        *w = *w / sum * w_scale;
    }

    // --- 5. 专家 FFN ---
    let w_gate_exps = layer.ffn_gate_exps.ok_or("missing ffn_gate_exps")?;
    let w_up_exps = layer.ffn_up_exps.ok_or("missing ffn_up_exps")?;
    let w_down_exps = layer.ffn_down_exps.ok_or("missing ffn_down_exps")?;

    let mut out = vec![0.0f32; n_embd];

    for (rank, &expert_idx) in selected.iter().enumerate() {
        let w_gate = dequantize_expert(&w_gate_exps, expert_idx);
        let w_up = dequantize_expert(&w_up_exps, expert_idx);
        let w_down = dequantize_expert(&w_down_exps, expert_idx);

        let mut gate = vec![0.0f32; n_ff_exp];
        let mut up = vec![0.0f32; n_ff_exp];
        matmul_f32(&w_gate, x, n_embd, &mut gate);
        matmul_f32(&w_up, x, n_embd, &mut up);

        let mut act = vec![0.0f32; n_ff_exp];
        for i in 0..n_ff_exp {
            act[i] = silu(gate[i]) * up[i];
        }

        let mut expert_out = vec![0.0f32; n_embd];
        matmul_f32(&w_down, &act, n_ff_exp, &mut expert_out);

        let w = weights[rank];
        for i in 0..n_embd {
            out[i] += w * expert_out[i];
        }
    }

    // --- 6. 共享专家 ---
    let w_gate_shexp = layer.ffn_gate_shexp.ok_or("missing ffn_gate_shexp")?;
    let w_up_shexp = layer.ffn_up_shexp.ok_or("missing ffn_up_shexp")?;
    let w_down_shexp = layer.ffn_down_shexp.ok_or("missing ffn_down_shexp")?;

    let mut gate = vec![0.0f32; n_ff_exp];
    let mut up = vec![0.0f32; n_ff_exp];
    matmul_quant(&w_gate_shexp, n_embd, n_ff_exp, x, &mut gate);
    matmul_quant(&w_up_shexp, n_embd, n_ff_exp, x, &mut up);

    let mut act = vec![0.0f32; n_ff_exp];
    for i in 0..n_ff_exp {
        act[i] = silu(gate[i]) * up[i];
    }

    let mut shexp_out = vec![0.0f32; n_embd];
    matmul_quant(&w_down_shexp, n_ff_exp, n_embd, &act, &mut shexp_out);

    for i in 0..n_embd {
        out[i] += shexp_out[i];
    }

    Ok(out)
}

// ============================================================
// 完整前向图
// ============================================================

/// 单 token 完整前向：embedding → 47 层 → output_norm → 返回隐藏状态。
///
/// 每层：attn_norm → MLA → 残差 → ffn_norm → FFN(dense/MoE) → 残差。
/// KV cache 由调用方管理，每层一个独立的 Vec<f32>。
/// `cache_len` = 当前 token 之前已有的 KV 数量（不含当前 token）。
/// `pos` = 当前 token 的绝对位置。
pub fn forward_token(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    token_id: u32,
    kv_caches: &mut [Vec<f32>],
    cache_len: usize,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_layers = hp.block_count as usize;

    if kv_caches.len() != n_layers {
        return Err(format!("kv_caches.len()={} != block_count={}", kv_caches.len(), n_layers));
    }

    // 1. Embedding lookup
    let mut x = dequantize_row_2d(&model.token_embd, token_id as usize);
    if x.len() != n_embd {
        return Err(format!("embedding len={} != n_embd={}", x.len(), n_embd));
    }

    // 2. 逐层前向
    for (i, layer) in model.layers.iter().enumerate() {
        // --- Attention ---
        let attn_norm_ref = layer.attn_norm.ok_or("missing attn_norm")?;
        let attn_norm_w = read_f32_weight(&attn_norm_ref);
        let mut h = x.clone();
        rms_norm_inplace(&mut h, &attn_norm_w, hp.rms_epsilon);

        let attn_out = mla_forward(layer, hp, &h, &mut kv_caches[i], cache_len + 1, pos)?;

        for j in 0..n_embd {
            x[j] += attn_out[j];
        }

        // --- FFN ---
        let ffn_norm_ref = layer.ffn_norm.ok_or("missing ffn_norm")?;
        let ffn_norm_w = read_f32_weight(&ffn_norm_ref);
        let mut h = x.clone();
        rms_norm_inplace(&mut h, &ffn_norm_w, hp.rms_epsilon);

        let ffn_out = if hp.is_dense_layer(i as u32) {
            ffn_forward_dense(layer, hp, &h)?
        } else {
            moe_forward(layer, hp, &h)?
        };

        for j in 0..n_embd {
            x[j] += ffn_out[j];
        }
    }

    // 3. Output norm
    let output_norm_w = read_f32_weight(&model.output_norm);
    rms_norm_inplace(&mut x, &output_norm_w, hp.rms_epsilon);

    Ok(x)
}

/// 从隐藏状态计算 logits：logits = output @ x。
/// output: ne=[n_embd, vocab_size]，每行是一个 token 的输出权重。
/// 若 output.weight 不存在则使用 token_embd（tied embeddings）。
pub fn compute_logits(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let vocab_size = hp.vocab_size as usize;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != n_embd={}", x.len(), n_embd));
    }

    let output = model.output.unwrap_or(model.token_embd);
    let mut logits = vec![0.0f32; vocab_size];

    for (v, logit) in logits.iter_mut().enumerate().take(vocab_size) {
        let row = dequantize_row_2d(&output, v);
        let mut dot = 0.0f32;
        for d in 0..n_embd {
            dot += row[d] * x[d];
        }
        *logit = dot;
    }

    Ok(logits)
}

// ============================================================
// 预反量化缓存模型 + 并行前向（性能优化路径）
// ============================================================

/// 预反量化的 CPU 层权重。所有常用权重在加载时一次性反量化为 f32，
/// 消除每 token 的重复反量化开销。专家栈因体量过大（~105GB f32）保留量化引用。
pub struct CpuLayer<'a> {
    // --- Attention (MLA) — 预反量化 f32 ---
    pub attn_q_a: Vec<f32>,
    pub attn_q_a_norm: Vec<f32>,
    pub attn_q_b: Vec<f32>,
    pub attn_kv_a_mqa: Vec<f32>,
    pub attn_kv_a_norm: Vec<f32>,
    pub attn_k_b: Vec<f32>,
    pub attn_v_b: Vec<f32>,
    pub attn_output: Vec<f32>,
    pub attn_norm: Vec<f32>,

    // --- Dense FFN（layer 0）— 预反量化 f32 ---
    pub ffn_gate: Option<Vec<f32>>,
    pub ffn_up: Option<Vec<f32>>,
    pub ffn_down: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,

    // --- MoE（layer 1-46）---
    pub ffn_gate_inp: Option<Vec<f32>>,
    pub exp_probs_b: Option<Vec<f32>>,
    /// 专家栈保留量化引用（按需反量化选中专家）
    pub ffn_gate_exps: Option<WeightRef<'a>>,
    pub ffn_up_exps: Option<WeightRef<'a>>,
    pub ffn_down_exps: Option<WeightRef<'a>>,
    /// 共享专家 — 预反量化 f32
    pub ffn_gate_shexp: Option<Vec<f32>>,
    pub ffn_up_shexp: Option<Vec<f32>>,
    pub ffn_down_shexp: Option<Vec<f32>>,
}

/// 预反量化 CPU 模型。在加载时反量化所有非专家栈权重。
pub struct CpuModel<'a> {
    /// token_embd 预反量化为 f32 flat [n_embd * vocab_size]
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    /// output.weight 预反量化；若 tied 则为 None（使用 token_embd）
    pub output: Option<Vec<f32>>,
    pub layers: Vec<CpuLayer<'a>>,
}

impl<'a> CpuModel<'a> {
    /// 从 mmap 权重引用构建预反量化模型。
    /// 反量化所有注意力、norm、dense FFN、共享专家、router、embedding 权重。
    /// 专家栈保留量化引用。
    pub fn from_weights(weights: &ModelWeights<'a>, hp: &DeepSeek2HParams) -> Result<Self, String> {
        let n_layers = hp.block_count as usize;
        eprintln!("[moe] 预反量化 {} 层权重...", n_layers);

        let t0 = std::time::Instant::now();

        // 并行预反量化所有层
        let layers: Vec<CpuLayer<'a>> = (0..n_layers)
            .into_par_iter()
            .map(|i| {
                let layer = &weights.layers[i];
                Self::dequant_layer(layer, hp, i)
            })
            .collect();

        // 预反量化 embedding 和 output
        let token_embd = dequantize_weight(&weights.token_embd);
        let output_norm = dequantize_weight(&weights.output_norm);
        let output = weights.output.as_ref().map(dequantize_weight);

        let elapsed = t0.elapsed().as_millis();
        let embd_mb = (token_embd.len() * 4) as f64 / 1_048_576.0;
        let output_mb = output.as_ref().map(|o| o.len() * 4).unwrap_or(0) as f64 / 1_048_576.0;
        eprintln!(
            "[moe] 预反量化完成: {}ms (embd {:.0}MB, output {:.0}MB)",
            elapsed, embd_mb, output_mb
        );

        Ok(Self {
            token_embd,
            output_norm,
            output,
            layers,
        })
    }

    fn dequant_layer(layer: &LayerWeights<'a>, hp: &DeepSeek2HParams, idx: usize) -> CpuLayer<'a> {
        let is_dense = hp.is_dense_layer(idx as u32);

        // Attention 权重（所有层都有）
        let attn_q_a = dequantize_weight(layer.attn_q_a.as_ref().expect("missing attn_q_a"));
        let attn_q_a_norm = dequantize_weight(layer.attn_q_a_norm.as_ref().expect("missing attn_q_a_norm"));
        let attn_q_b = dequantize_weight(layer.attn_q_b.as_ref().expect("missing attn_q_b"));
        let attn_kv_a_mqa = dequantize_weight(layer.attn_kv_a_mqa.as_ref().expect("missing attn_kv_a_mqa"));
        let attn_kv_a_norm = dequantize_weight(layer.attn_kv_a_norm.as_ref().expect("missing attn_kv_a_norm"));
        let attn_k_b = dequantize_weight(layer.attn_k_b.as_ref().expect("missing attn_k_b"));
        let attn_v_b = dequantize_weight(layer.attn_v_b.as_ref().expect("missing attn_v_b"));
        let attn_output = dequantize_weight(layer.attn_output.as_ref().expect("missing attn_output"));
        let attn_norm = dequantize_weight(layer.attn_norm.as_ref().expect("missing attn_norm"));
        let ffn_norm = dequantize_weight(layer.ffn_norm.as_ref().expect("missing ffn_norm"));

        // Dense FFN（仅 layer 0）
        let (ffn_gate, ffn_up, ffn_down) = if is_dense {
            (
                Some(dequantize_weight(layer.ffn_gate.as_ref().expect("missing ffn_gate"))),
                Some(dequantize_weight(layer.ffn_up.as_ref().expect("missing ffn_up"))),
                Some(dequantize_weight(layer.ffn_down.as_ref().expect("missing ffn_down"))),
            )
        } else {
            (None, None, None)
        };

        // MoE（layer 1-46）
        let (ffn_gate_inp, exp_probs_b, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp) = if !is_dense {
            (
                Some(dequantize_weight(layer.ffn_gate_inp.as_ref().expect("missing ffn_gate_inp"))),
                layer.exp_probs_b.as_ref().map(dequantize_weight),
                Some(dequantize_weight(layer.ffn_gate_shexp.as_ref().expect("missing ffn_gate_shexp"))),
                Some(dequantize_weight(layer.ffn_up_shexp.as_ref().expect("missing ffn_up_shexp"))),
                Some(dequantize_weight(layer.ffn_down_shexp.as_ref().expect("missing ffn_down_shexp"))),
            )
        } else {
            (None, None, None, None, None)
        };

        CpuLayer {
            attn_q_a,
            attn_q_a_norm,
            attn_q_b,
            attn_kv_a_mqa,
            attn_kv_a_norm,
            attn_k_b,
            attn_v_b,
            attn_output,
            attn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            ffn_norm,
            ffn_gate_inp,
            exp_probs_b,
            ffn_gate_exps: layer.ffn_gate_exps,
            ffn_up_exps: layer.ffn_up_exps,
            ffn_down_exps: layer.ffn_down_exps,
            ffn_gate_shexp,
            ffn_up_shexp,
            ffn_down_shexp,
        }
    }

    /// 获取 output 矩阵引用（tied 则返回 token_embd）
    fn output_matrix(&self) -> &[f32] {
        self.output.as_deref().unwrap_or(&self.token_embd)
    }
}

// ============================================================
// 并行 matmul
// ============================================================

/// 并行 F32 矩阵乘法：y = W @ x（rayon 并行输出行）
/// W: [n_out, n_in] row-major, x: [n_in], y: [n_out]
pub fn matmul_f32_par(w: &[f32], x: &[f32], n_in: usize, y: &mut [f32]) {
    let n_out = y.len();
    // 小矩阵用串行避免线程开销
    if n_out < 64 {
        matmul_f32(w, x, n_in, y);
        return;
    }
    y.par_iter_mut().enumerate().for_each(|(i, y_i)| {
        let row = &w[i * n_in..(i + 1) * n_in];
        let mut sum = 0.0f32;
        for j in 0..n_in {
            sum += row[j] * x[j];
        }
        *y_i = sum;
    });
}

// ============================================================
// 缓存模型前向函数
// ============================================================

/// MLA 单层前向（缓存版本，使用预反量化权重 + 并行 matmul）。
pub fn mla_forward_cached(
    layer: &CpuLayer,
    hp: &DeepSeek2HParams,
    x: &[f32],
    kv_cache: &mut [f32],
    cache_len: usize,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_head = hp.head_count as usize;
    let q_lora = hp.q_lora_rank as usize;
    let kv_lora = hp.kv_lora_rank as usize;
    let rope_dim = hp.rope_dimension_count as usize;
    let head_dim_mla = hp.key_length_mla as usize;
    let nope_dim = head_dim_mla - rope_dim;
    let v_dim = hp.value_length_mla as usize;
    let row_width = kv_lora + rope_dim;
    let eps = hp.rms_epsilon;

    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    // --- 1. Q 压缩 → RMSNorm → Q 解压 ---
    let mut q_a = vec![0.0f32; q_lora];
    matmul_f32_par(&layer.attn_q_a, x, n_embd, &mut q_a);
    rms_norm_inplace(&mut q_a, &layer.attn_q_a_norm, eps);

    let mut q = vec![0.0f32; n_head * head_dim_mla];
    matmul_f32_par(&layer.attn_q_b, &q_a, q_lora, &mut q);

    // --- 2. KV 压缩（含 RoPE key） ---
    let mut kv_pe = vec![0.0f32; kv_lora + rope_dim];
    matmul_f32_par(&layer.attn_kv_a_mqa, x, n_embd, &mut kv_pe);

    let mut kv_cmpr = kv_pe[..kv_lora].to_vec();
    let mut k_pe = kv_pe[kv_lora..].to_vec();

    // --- 3. RoPE ---
    let freq_base = hp.rope_freq_base;
    for h in 0..n_head {
        let off = h * head_dim_mla + nope_dim;
        rope_norm(&mut q[off..off + rope_dim], pos as f32, rope_dim, freq_base);
    }
    rope_norm(&mut k_pe, pos as f32, rope_dim, freq_base);

    // --- 4. KV 压缩 RMSNorm ---
    rms_norm_inplace(&mut kv_cmpr, &layer.attn_kv_a_norm, eps);

    // --- 5. 写入 KV cache ---
    let cache_off = pos * row_width;
    if cache_off + row_width > kv_cache.len() {
        return Err(format!("KV cache overflow: pos={} len={}", pos, kv_cache.len()));
    }
    kv_cache[cache_off..cache_off + kv_lora].copy_from_slice(&kv_cmpr);
    kv_cache[cache_off + kv_lora..cache_off + row_width].copy_from_slice(&k_pe);

    // --- 6. 吸收：q_nope_absorbed = W_k_b @ q_nope ---
    let wk_b_f32 = &layer.attn_k_b;
    let mut q_absorbed = vec![0.0f32; n_head * kv_lora];
    for h in 0..n_head {
        let w_off = h * kv_lora * nope_dim;
        let q_off = h * head_dim_mla;
        matmul_f32(
            &wk_b_f32[w_off..w_off + kv_lora * nope_dim],
            &q[q_off..q_off + nope_dim],
            nope_dim,
            &mut q_absorbed[h * kv_lora..(h + 1) * kv_lora],
        );
    }

    // --- 7. 组装 Q = concat(q_absorbed, q_pe) ---
    let q_dim = kv_lora + rope_dim;
    let mut q_full = vec![0.0f32; n_head * q_dim];
    for h in 0..n_head {
        q_full[h * q_dim..h * q_dim + kv_lora].copy_from_slice(&q_absorbed[h * kv_lora..(h + 1) * kv_lora]);
        let pe_off = h * head_dim_mla + nope_dim;
        q_full[h * q_dim + kv_lora..h * q_dim + q_dim].copy_from_slice(&q[pe_off..pe_off + rope_dim]);
    }

    // --- 8. Attention（MQA） ---
    let kq_scale = 1.0f32 / (head_dim_mla as f32).sqrt();
    let mut kqv = vec![0.0f32; n_head * kv_lora];

    for h in 0..n_head {
        let q_h = &q_full[h * q_dim..(h + 1) * q_dim];
        let mut scores = vec![0.0f32; cache_len];
        for t in 0..cache_len {
            let k_t = &kv_cache[t * row_width..t * row_width + q_dim];
            let mut s = 0.0f32;
            for d in 0..q_dim {
                s += q_h[d] * k_t[d];
            }
            scores[t] = s * kq_scale;
        }
        softmax_inplace(&mut scores);
        let kqv_h = &mut kqv[h * kv_lora..(h + 1) * kv_lora];
        for t in 0..cache_len {
            let v_t = &kv_cache[t * row_width..t * row_width + kv_lora];
            let w = scores[t];
            for d in 0..kv_lora {
                kqv_h[d] += w * v_t[d];
            }
        }
    }

    // --- 9. V 解压 ---
    let wv_b_f32 = &layer.attn_v_b;
    let mut kqv_dec = vec![0.0f32; n_head * v_dim];
    for h in 0..n_head {
        let w_off = h * v_dim * kv_lora;
        matmul_f32(
            &wv_b_f32[w_off..w_off + v_dim * kv_lora],
            &kqv[h * kv_lora..(h + 1) * kv_lora],
            kv_lora,
            &mut kqv_dec[h * v_dim..(h + 1) * v_dim],
        );
    }

    // --- 10. 输出投影 ---
    let mut out = vec![0.0f32; n_embd];
    matmul_f32_par(&layer.attn_output, &kqv_dec, n_head * v_dim, &mut out);

    Ok(out)
}

/// Dense FFN 前向（缓存版本）。
pub fn ffn_forward_dense_cached(
    layer: &CpuLayer,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff = hp.feed_forward_length as usize;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    let w_gate = layer.ffn_gate.as_ref().ok_or("missing ffn_gate")?;
    let w_up = layer.ffn_up.as_ref().ok_or("missing ffn_up")?;
    let w_down = layer.ffn_down.as_ref().ok_or("missing ffn_down")?;

    let mut gate = vec![0.0f32; n_ff];
    let mut up = vec![0.0f32; n_ff];
    matmul_f32_par(w_gate, x, n_embd, &mut gate);
    matmul_f32_par(w_up, x, n_embd, &mut up);

    let mut act = vec![0.0f32; n_ff];
    for i in 0..n_ff {
        act[i] = silu(gate[i]) * up[i];
    }

    let mut out = vec![0.0f32; n_embd];
    matmul_f32_par(w_down, &act, n_ff, &mut out);

    Ok(out)
}

/// MoE FFN 前向（缓存版本，共享专家使用预反量化权重）。
pub fn moe_forward_cached(
    layer: &CpuLayer,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff_exp = hp.expert_ffn_length as usize;
    let n_expert = hp.expert_count as usize;
    let top_k = hp.expert_used_count as usize;
    let w_scale = hp.expert_weights_scale;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    // --- 1. 路由概率 ---
    let gate_inp = layer.ffn_gate_inp.as_ref().ok_or("missing ffn_gate_inp")?;
    let mut logits = vec![0.0f32; n_expert];
    matmul_f32_par(gate_inp, x, n_embd, &mut logits);
    let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();

    // --- 2. 选择概率（加偏置，仅用于 top-k） ---
    let mut selection_probs = probs.clone();
    if let Some(ref bias) = layer.exp_probs_b {
        if bias.len() == n_expert {
            for i in 0..n_expert {
                selection_probs[i] += bias[i];
            }
        }
    }

    // --- 3. Top-k 选择 ---
    let (selected, _) = topk_select(&selection_probs, top_k);

    // --- 4. 权重提取 + 归一化 + 缩放 ---
    let mut weights: Vec<f32> = selected.iter().map(|&i| probs[i]).collect();
    let sum: f32 = weights.iter().sum();
    let sum = sum.max(6.103_515_6e-5);
    for w in &mut weights {
        *w = *w / sum * w_scale;
    }

    // --- 5. 专家 FFN（按需反量化选中专家） ---
    let w_gate_exps = layer.ffn_gate_exps.as_ref().ok_or("missing ffn_gate_exps")?;
    let w_up_exps = layer.ffn_up_exps.as_ref().ok_or("missing ffn_up_exps")?;
    let w_down_exps = layer.ffn_down_exps.as_ref().ok_or("missing ffn_down_exps")?;

    let mut out = vec![0.0f32; n_embd];

    for (rank, &expert_idx) in selected.iter().enumerate() {
        let w_gate = dequantize_expert(w_gate_exps, expert_idx);
        let w_up = dequantize_expert(w_up_exps, expert_idx);
        let w_down = dequantize_expert(w_down_exps, expert_idx);

        let mut gate = vec![0.0f32; n_ff_exp];
        let mut up = vec![0.0f32; n_ff_exp];
        matmul_f32_par(&w_gate, x, n_embd, &mut gate);
        matmul_f32_par(&w_up, x, n_embd, &mut up);

        let mut act = vec![0.0f32; n_ff_exp];
        for i in 0..n_ff_exp {
            act[i] = silu(gate[i]) * up[i];
        }

        let mut expert_out = vec![0.0f32; n_embd];
        matmul_f32_par(&w_down, &act, n_ff_exp, &mut expert_out);

        let w = weights[rank];
        for i in 0..n_embd {
            out[i] += w * expert_out[i];
        }
    }

    // --- 6. 共享专家（使用预反量化权重） ---
    let w_gate_shexp = layer.ffn_gate_shexp.as_ref().ok_or("missing ffn_gate_shexp")?;
    let w_up_shexp = layer.ffn_up_shexp.as_ref().ok_or("missing ffn_up_shexp")?;
    let w_down_shexp = layer.ffn_down_shexp.as_ref().ok_or("missing ffn_down_shexp")?;

    let mut gate = vec![0.0f32; n_ff_exp];
    let mut up = vec![0.0f32; n_ff_exp];
    matmul_f32_par(w_gate_shexp, x, n_embd, &mut gate);
    matmul_f32_par(w_up_shexp, x, n_embd, &mut up);

    let mut act = vec![0.0f32; n_ff_exp];
    for i in 0..n_ff_exp {
        act[i] = silu(gate[i]) * up[i];
    }

    let mut shexp_out = vec![0.0f32; n_embd];
    matmul_f32_par(w_down_shexp, &act, n_ff_exp, &mut shexp_out);

    for i in 0..n_embd {
        out[i] += shexp_out[i];
    }

    Ok(out)
}

/// 单 token 完整前向（缓存版本，使用预反量化权重 + 并行 matmul）。
pub fn forward_token_cached(
    model: &CpuModel,
    hp: &DeepSeek2HParams,
    token_id: u32,
    kv_caches: &mut [Vec<f32>],
    cache_len: usize,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_layers = hp.block_count as usize;

    if kv_caches.len() != n_layers {
        return Err(format!("kv_caches.len()={} != block_count={}", kv_caches.len(), n_layers));
    }

    // 1. Embedding lookup（从预反量化矩阵取行）
    let mut x = model.token_embd[token_id as usize * n_embd..(token_id as usize + 1) * n_embd].to_vec();
    if x.len() != n_embd {
        return Err(format!("embedding len={} != n_embd={}", x.len(), n_embd));
    }

    // 2. 逐层前向
    for (i, layer) in model.layers.iter().enumerate() {
        // --- Attention ---
        let mut h = x.clone();
        rms_norm_inplace(&mut h, &layer.attn_norm, hp.rms_epsilon);

        let attn_out = mla_forward_cached(layer, hp, &h, &mut kv_caches[i], cache_len + 1, pos)?;

        for j in 0..n_embd {
            x[j] += attn_out[j];
        }

        // --- FFN ---
        let mut h = x.clone();
        rms_norm_inplace(&mut h, &layer.ffn_norm, hp.rms_epsilon);

        let ffn_out = if hp.is_dense_layer(i as u32) {
            ffn_forward_dense_cached(layer, hp, &h)?
        } else {
            moe_forward_cached(layer, hp, &h)?
        };

        for j in 0..n_embd {
            x[j] += ffn_out[j];
        }
    }

    // 3. Output norm
    rms_norm_inplace(&mut x, &model.output_norm, hp.rms_epsilon);

    Ok(x)
}

/// 从隐藏状态计算 logits（缓存版本，并行计算所有 vocab）。
pub fn compute_logits_cached(
    model: &CpuModel,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let vocab_size = hp.vocab_size as usize;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != n_embd={}", x.len(), n_embd));
    }

    let output = model.output_matrix();

    // 并行计算每个 vocab token 的点积
    let logits: Vec<f32> = (0..vocab_size)
        .into_par_iter()
        .map(|v| {
            let row = &output[v * n_embd..(v + 1) * n_embd];
            let mut dot = 0.0f32;
            for d in 0..n_embd {
                dot += row[d] * x[d];
            }
            dot
        })
        .collect();

    Ok(logits)
}

// ============================================================
// 直接量化点积前向（无预反量化，带宽优化 4-8x）
// ============================================================

/// 并行量化 matmul：直接从 WeightRef 计算行点积，无需全行反量化。
/// weight: [n_out, n_in] 量化, x: [n_in], y: [n_out]
pub fn matmul_quant_direct_par(weight: &WeightRef, x: &[f32], n_in: usize, y: &mut [f32]) {
    let n_out = y.len();
    if n_out < 64 {
        // 小矩阵串行
        let (block_size, block_bytes) = dequant::block_info(weight.dtype);
        let blocks_per_row = n_in / block_size;
        let row_bytes = blocks_per_row * block_bytes;
        for (i, y_i) in y.iter_mut().enumerate().take(n_out) {
            let row_data = &weight.data[i * row_bytes..(i + 1) * row_bytes];
            *y_i = dequant::dot_quant_f32(row_data, weight.dtype, x);
        }
        return;
    }
    let (block_size, block_bytes) = dequant::block_info(weight.dtype);
    let blocks_per_row = n_in / block_size;
    let row_bytes = blocks_per_row * block_bytes;
    let dtype = weight.dtype;

    y.par_iter_mut().enumerate().for_each(|(i, y_i)| {
        let row_data = &weight.data[i * row_bytes..(i + 1) * row_bytes];
        *y_i = dequant::dot_quant_f32(row_data, dtype, x);
    });
}

/// 串行量化 matmul：从原始数据切片计算单行点积。
/// data: [n_out, n_in] 量化数据, dtype: 量化类型, x: [n_in], y: [n_out]
#[inline]
pub fn matmul_quant_serial(data: &[u8], dtype: GgufDType, x: &[f32], n_in: usize, y: &mut [f32]) {
    let (block_size, block_bytes) = dequant::block_info(dtype);
    let blocks_per_row = n_in / block_size;
    let row_bytes = blocks_per_row * block_bytes;
    for i in 0..y.len() {
        let row_data = &data[i * row_bytes..(i + 1) * row_bytes];
        y[i] = dequant::dot_quant_f32(row_data, dtype, x);
    }
}

/// 并行量化 matmul：从原始数据切片计算（用于专家切片）。
/// data: [n_out, n_in] 量化数据, dtype: 量化类型, x: [n_in], y: [n_out]
pub fn matmul_quant_data_par(
    data: &[u8],
    dtype: GgufDType,
    x: &[f32],
    n_in: usize,
    y: &mut [f32],
) {
    let n_out = y.len();
    if n_out < 64 {
        matmul_quant_serial(data, dtype, x, n_in, y);
        return;
    }
    let (block_size, block_bytes) = dequant::block_info(dtype);
    let blocks_per_row = n_in / block_size;
    let row_bytes = blocks_per_row * block_bytes;

    y.par_iter_mut().enumerate().for_each(|(i, y_i)| {
        let row_data = &data[i * row_bytes..(i + 1) * row_bytes];
        *y_i = dequant::dot_quant_f32(row_data, dtype, x);
    });
}

/// 获取 3D 专家栈中单个专家的原始量化数据切片。
/// weight: ne=[n_in, n_out, n_expert]，返回 expert_idx 的 [n_out, n_in] 量化数据。
fn expert_raw_data<'b>(weight: &'b WeightRef, expert_idx: usize) -> &'b [u8] {
    let dims = weight.dims_slice();
    assert!(dims.len() >= 3);
    let n_in = dims[0] as usize;
    let n_out = dims[1] as usize;
    let elems_per_expert = n_in * n_out;
    let (block_size, block_bytes) = dequant::block_info(weight.dtype);
    let blocks_per_expert = elems_per_expert / block_size;
    let byte_offset = expert_idx * blocks_per_expert * block_bytes;
    let byte_len = blocks_per_expert * block_bytes;
    &weight.data[byte_offset..byte_offset + byte_len]
}

/// 获取 3D 权重中单个 head 的原始量化数据切片。
/// weight: ne=[d0, d1, n_head]，返回 head_idx 的 [d1, d0] 量化数据。
pub fn head_raw_data<'b>(weight: &'b WeightRef, head_idx: usize) -> &'b [u8] {
    let dims = weight.dims_slice();
    assert!(dims.len() >= 3);
    let d0 = dims[0] as usize;
    let d1 = dims[1] as usize;
    let elems_per_head = d0 * d1;
    let (block_size, block_bytes) = dequant::block_info(weight.dtype);
    let blocks_per_head = elems_per_head / block_size;
    let byte_offset = head_idx * blocks_per_head * block_bytes;
    let byte_len = blocks_per_head * block_bytes;
    &weight.data[byte_offset..byte_offset + byte_len]
}

/// MLA 单层前向（直接量化版本，无预反量化）。
pub fn mla_forward_direct(
    layer: &LayerWeights,
    hp: &DeepSeek2HParams,
    x: &[f32],
    kv_cache: &mut [f32],
    cache_len: usize,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_head = hp.head_count as usize;
    let q_lora = hp.q_lora_rank as usize;
    let kv_lora = hp.kv_lora_rank as usize;
    let rope_dim = hp.rope_dimension_count as usize;
    let head_dim_mla = hp.key_length_mla as usize;
    let nope_dim = head_dim_mla - rope_dim;
    let v_dim = hp.value_length_mla as usize;
    let row_width = kv_lora + rope_dim;
    let eps = hp.rms_epsilon;

    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    // --- 1. Q 压缩 → RMSNorm → Q 解压 ---
    let wq_a = layer.attn_q_a.as_ref().ok_or("missing attn_q_a")?;
    let wq_a_norm = layer.attn_q_a_norm.as_ref().ok_or("missing attn_q_a_norm")?;
    let wq_b = layer.attn_q_b.as_ref().ok_or("missing attn_q_b")?;

    let mut q_a = vec![0.0f32; q_lora];
    matmul_quant_direct_par(wq_a, x, n_embd, &mut q_a);
    let q_a_norm_w = read_f32_weight(wq_a_norm);
    rms_norm_inplace(&mut q_a, &q_a_norm_w, eps);

    let mut q = vec![0.0f32; n_head * head_dim_mla];
    matmul_quant_direct_par(wq_b, &q_a, q_lora, &mut q);

    // --- 2. KV 压缩 ---
    let wkv_a = layer.attn_kv_a_mqa.as_ref().ok_or("missing attn_kv_a_mqa")?;
    let mut kv_pe = vec![0.0f32; kv_lora + rope_dim];
    matmul_quant_direct_par(wkv_a, x, n_embd, &mut kv_pe);

    let mut kv_cmpr = kv_pe[..kv_lora].to_vec();
    let mut k_pe = kv_pe[kv_lora..].to_vec();

    // --- 3. RoPE ---
    let freq_base = hp.rope_freq_base;
    for h in 0..n_head {
        let off = h * head_dim_mla + nope_dim;
        rope_norm(&mut q[off..off + rope_dim], pos as f32, rope_dim, freq_base);
    }
    rope_norm(&mut k_pe, pos as f32, rope_dim, freq_base);

    // --- 4. KV 压缩 RMSNorm ---
    let wkv_norm = layer.attn_kv_a_norm.as_ref().ok_or("missing attn_kv_a_norm")?;
    let kv_norm_w = read_f32_weight(wkv_norm);
    rms_norm_inplace(&mut kv_cmpr, &kv_norm_w, eps);

    // --- 5. 写入 KV cache ---
    let cache_off = pos * row_width;
    if cache_off + row_width > kv_cache.len() {
        return Err(format!("KV cache overflow: pos={} len={}", pos, kv_cache.len()));
    }
    kv_cache[cache_off..cache_off + kv_lora].copy_from_slice(&kv_cmpr);
    kv_cache[cache_off + kv_lora..cache_off + row_width].copy_from_slice(&k_pe);

    // --- 6. 吸收：q_nope_absorbed = W_k_b @ q_nope（直接量化点积） ---
    // 按头顺序计算（非并行）：所有线程集中处理同一头，最大化 L1/L2 cache 命中率。
    // 每头权重仅 ~13KB（Q8_0, 512×192），x 向量 768B，均可驻留 L1。
    let wk_b = layer.attn_k_b.as_ref().ok_or("missing attn_k_b")?;
    let mut q_absorbed = vec![0.0f32; n_head * kv_lora];
    for h in 0..n_head {
        let head_data = head_raw_data(wk_b, h);
        let q_off = h * head_dim_mla;
        matmul_quant_data_par(
            head_data,
            wk_b.dtype,
            &q[q_off..q_off + nope_dim],
            nope_dim,
            &mut q_absorbed[h * kv_lora..(h + 1) * kv_lora],
        );
    }

    // --- 7. 组装 Q ---
    let q_dim = kv_lora + rope_dim;
    let mut q_full = vec![0.0f32; n_head * q_dim];
    for h in 0..n_head {
        q_full[h * q_dim..h * q_dim + kv_lora].copy_from_slice(&q_absorbed[h * kv_lora..(h + 1) * kv_lora]);
        let pe_off = h * head_dim_mla + nope_dim;
        q_full[h * q_dim + kv_lora..h * q_dim + q_dim].copy_from_slice(&q[pe_off..pe_off + rope_dim]);
    }

    // --- 8. Attention（MQA） ---
    let kq_scale = 1.0f32 / (head_dim_mla as f32).sqrt();
    let mut kqv = vec![0.0f32; n_head * kv_lora];

    for h in 0..n_head {
        let q_h = &q_full[h * q_dim..(h + 1) * q_dim];
        let mut scores = vec![0.0f32; cache_len];
        for t in 0..cache_len {
            let k_t = &kv_cache[t * row_width..t * row_width + q_dim];
            let mut s = 0.0f32;
            for d in 0..q_dim {
                s += q_h[d] * k_t[d];
            }
            scores[t] = s * kq_scale;
        }
        softmax_inplace(&mut scores);
        let kqv_h = &mut kqv[h * kv_lora..(h + 1) * kv_lora];
        for t in 0..cache_len {
            let v_t = &kv_cache[t * row_width..t * row_width + kv_lora];
            let w = scores[t];
            for d in 0..kv_lora {
                kqv_h[d] += w * v_t[d];
            }
        }
    }

    // --- 9. V 解压（直接量化点积） ---
    let wv_b = layer.attn_v_b.as_ref().ok_or("missing attn_v_b")?;
    let mut kqv_dec = vec![0.0f32; n_head * v_dim];
    for h in 0..n_head {
        let head_data = head_raw_data(wv_b, h);
        matmul_quant_data_par(
            head_data,
            wv_b.dtype,
            &kqv[h * kv_lora..(h + 1) * kv_lora],
            kv_lora,
            &mut kqv_dec[h * v_dim..(h + 1) * v_dim],
        );
    }

    // --- 10. 输出投影 ---
    let wo = layer.attn_output.as_ref().ok_or("missing attn_output")?;
    let mut out = vec![0.0f32; n_embd];
    matmul_quant_direct_par(wo, &kqv_dec, n_head * v_dim, &mut out);

    Ok(out)
}

/// Dense FFN 前向（直接量化版本）。
pub fn ffn_forward_dense_direct(
    layer: &LayerWeights,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff = hp.feed_forward_length as usize;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    let w_gate = layer.ffn_gate.as_ref().ok_or("missing ffn_gate")?;
    let w_up = layer.ffn_up.as_ref().ok_or("missing ffn_up")?;
    let w_down = layer.ffn_down.as_ref().ok_or("missing ffn_down")?;

    let mut gate = vec![0.0f32; n_ff];
    let mut up = vec![0.0f32; n_ff];
    matmul_quant_direct_par(w_gate, x, n_embd, &mut gate);
    matmul_quant_direct_par(w_up, x, n_embd, &mut up);

    let mut act = vec![0.0f32; n_ff];
    for i in 0..n_ff {
        act[i] = silu(gate[i]) * up[i];
    }

    let mut out = vec![0.0f32; n_embd];
    matmul_quant_direct_par(w_down, &act, n_ff, &mut out);

    Ok(out)
}

/// MoE FFN 前向（直接量化版本，专家权重直接点积无需反量化）。
pub fn moe_forward_direct(
    layer: &LayerWeights,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff_exp = hp.expert_ffn_length as usize;
    let n_expert = hp.expert_count as usize;
    let top_k = hp.expert_used_count as usize;
    let w_scale = hp.expert_weights_scale;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != embedding_length={}", x.len(), n_embd));
    }

    // --- 1. 路由概率 ---
    let gate_inp = layer.ffn_gate_inp.as_ref().ok_or("missing ffn_gate_inp")?;
    let mut logits = vec![0.0f32; n_expert];
    matmul_quant_direct_par(gate_inp, x, n_embd, &mut logits);
    let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();

    // --- 2. 选择概率 ---
    let mut selection_probs = probs.clone();
    if let Some(ref bias_ref) = layer.exp_probs_b {
        let bias = read_f32_weight(bias_ref);
        if bias.len() == n_expert {
            for i in 0..n_expert {
                selection_probs[i] += bias[i];
            }
        }
    }

    // --- 3. Top-k ---
    let (selected, _) = topk_select(&selection_probs, top_k);

    // --- 4. 权重归一化 ---
    let mut weights: Vec<f32> = selected.iter().map(|&i| probs[i]).collect();
    let sum: f32 = weights.iter().sum();
    let sum = sum.max(6.103_515_6e-5);
    for w in &mut weights {
        *w = *w / sum * w_scale;
    }

    // --- 5. 专家 FFN（直接量化点积，顺序处理：4 个专家共享同一 x，最大化 cache 命中） ---
    let w_gate_exps = layer.ffn_gate_exps.as_ref().ok_or("missing ffn_gate_exps")?;
    let w_up_exps = layer.ffn_up_exps.as_ref().ok_or("missing ffn_up_exps")?;
    let w_down_exps = layer.ffn_down_exps.as_ref().ok_or("missing ffn_down_exps")?;

    let mut out = vec![0.0f32; n_embd];

    for (rank, &expert_idx) in selected.iter().enumerate() {
        let gate_data = expert_raw_data(w_gate_exps, expert_idx);
        let up_data = expert_raw_data(w_up_exps, expert_idx);
        let down_data = expert_raw_data(w_down_exps, expert_idx);

        let mut gate = vec![0.0f32; n_ff_exp];
        let mut up = vec![0.0f32; n_ff_exp];
        matmul_quant_data_par(gate_data, w_gate_exps.dtype, x, n_embd, &mut gate);
        matmul_quant_data_par(up_data, w_up_exps.dtype, x, n_embd, &mut up);

        let mut act = vec![0.0f32; n_ff_exp];
        for i in 0..n_ff_exp {
            act[i] = silu(gate[i]) * up[i];
        }

        let mut expert_out = vec![0.0f32; n_embd];
        matmul_quant_data_par(down_data, w_down_exps.dtype, &act, n_ff_exp, &mut expert_out);

        let w = weights[rank];
        for i in 0..n_embd {
            out[i] += w * expert_out[i];
        }
    }

    // --- 6. 共享专家（直接量化点积） ---
    let w_gate_shexp = layer.ffn_gate_shexp.as_ref().ok_or("missing ffn_gate_shexp")?;
    let w_up_shexp = layer.ffn_up_shexp.as_ref().ok_or("missing ffn_up_shexp")?;
    let w_down_shexp = layer.ffn_down_shexp.as_ref().ok_or("missing ffn_down_shexp")?;

    let mut gate = vec![0.0f32; n_ff_exp];
    let mut up = vec![0.0f32; n_ff_exp];
    matmul_quant_direct_par(w_gate_shexp, x, n_embd, &mut gate);
    matmul_quant_direct_par(w_up_shexp, x, n_embd, &mut up);

    let mut act = vec![0.0f32; n_ff_exp];
    for i in 0..n_ff_exp {
        act[i] = silu(gate[i]) * up[i];
    }

    let mut shexp_out = vec![0.0f32; n_embd];
    matmul_quant_direct_par(w_down_shexp, &act, n_ff_exp, &mut shexp_out);

    for i in 0..n_embd {
        out[i] += shexp_out[i];
    }

    Ok(out)
}

/// 单 token 完整前向（直接量化版本，无预反量化）。
pub fn forward_token_direct(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    token_id: u32,
    kv_caches: &mut [Vec<f32>],
    cache_len: usize,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_layers = hp.block_count as usize;

    if kv_caches.len() != n_layers {
        return Err(format!("kv_caches.len()={} != block_count={}", kv_caches.len(), n_layers));
    }

    // 1. Embedding lookup（单行反量化，仅 1 行 n_embd 元素）
    let mut x = dequantize_row_2d(&model.token_embd, token_id as usize);
    if x.len() != n_embd {
        return Err(format!("embedding len={} != n_embd={}", x.len(), n_embd));
    }

    // 2. 逐层前向
    for (i, layer) in model.layers.iter().enumerate() {
        // --- Attention ---
        let attn_norm_ref = layer.attn_norm.as_ref().ok_or("missing attn_norm")?;
        let attn_norm_w = read_f32_weight(attn_norm_ref);
        let mut h = x.clone();
        rms_norm_inplace(&mut h, &attn_norm_w, hp.rms_epsilon);

        let attn_out = mla_forward_direct(layer, hp, &h, &mut kv_caches[i], cache_len + 1, pos)?;

        for j in 0..n_embd {
            x[j] += attn_out[j];
        }

        // --- FFN ---
        let ffn_norm_ref = layer.ffn_norm.as_ref().ok_or("missing ffn_norm")?;
        let ffn_norm_w = read_f32_weight(ffn_norm_ref);
        let mut h = x.clone();
        rms_norm_inplace(&mut h, &ffn_norm_w, hp.rms_epsilon);

        let ffn_out = if hp.is_dense_layer(i as u32) {
            ffn_forward_dense_direct(layer, hp, &h)?
        } else {
            moe_forward_direct(layer, hp, &h)?
        };

        for j in 0..n_embd {
            x[j] += ffn_out[j];
        }
    }

    // 3. Output norm
    let output_norm_w = read_f32_weight(&model.output_norm);
    rms_norm_inplace(&mut x, &output_norm_w, hp.rms_epsilon);

    Ok(x)
}

/// 从隐藏状态计算 logits（直接量化版本，并行量化点积）。
pub fn compute_logits_direct(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let vocab_size = hp.vocab_size as usize;
    if x.len() != n_embd {
        return Err(format!("x.len()={} != n_embd={}", x.len(), n_embd));
    }

    let output = model.output.unwrap_or(model.token_embd);
    let dtype = output.dtype;
    let (block_size, block_bytes) = dequant::block_info(dtype);
    let blocks_per_row = n_embd / block_size;
    let row_bytes = blocks_per_row * block_bytes;

    // 并行计算每个 vocab token 的量化点积
    let logits: Vec<f32> = (0..vocab_size)
        .into_par_iter()
        .map(|v| {
            let row_data = &output.data[v * row_bytes..(v + 1) * row_bytes];
            dequant::dot_quant_f32(row_data, dtype, x)
        })
        .collect();

    Ok(logits)
}
