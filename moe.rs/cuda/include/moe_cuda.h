// moe_cuda.h — CUDA 内核导出接口。
// 被 crates/moe_cuda/build.rs 编译，通过 FFI 供 Rust 调用。
#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// 量化批量点积：y[i] = dot(weight_row[i], x)
// weight: [n_rows, n_blocks, block_bytes] 量化数据
// x: [n_blocks * block_elements] f32, y: [n_rows] f32
// n_blocks = n_embd / block_elements

int moe_cuda_dot_q6k_batch(const void* weight, const float* x, float* y,
                           int n_rows, int n_blocks);

int moe_cuda_dot_q6k_batch_warp(const void* weight, const float* x, float* y,
                                int n_rows, int n_blocks);

int moe_cuda_dot_q4k_batch(const void* weight, const float* x, float* y,
                           int n_rows, int n_blocks);

int moe_cuda_dot_q4k_batch_warp(const void* weight, const float* x, float* y,
                                int n_rows, int n_blocks);

int moe_cuda_dot_q5k_batch(const void* weight, const float* x, float* y,
                           int n_rows, int n_blocks);

int moe_cuda_dot_q5k_batch_warp(const void* weight, const float* x, float* y,
                                int n_rows, int n_blocks);

int moe_cuda_dot_q8_0_batch(const void* weight, const float* x, float* y,
                            int n_rows, int n_blocks);

// Multi-head batch dot product: y[head*n_rows + row] = dot(weight[head,row], x[head])
// weight: [n_head, n_rows, n_blocks, block_bytes] 量化数据
// x: [n_head, x_stride] f32, y: [n_head * n_rows] f32
// 将 n_head 次 per-head launch 合并为 1 次 2D grid launch
int moe_cuda_dot_q6k_batch_multi_head(const void* weight, const float* x, float* y,
                                      int n_rows, int n_blocks, int n_head, int x_stride);
int moe_cuda_dot_q4k_batch_multi_head(const void* weight, const float* x, float* y,
                                      int n_rows, int n_blocks, int n_head, int x_stride);
int moe_cuda_dot_q5k_batch_multi_head(const void* weight, const float* x, float* y,
                                      int n_rows, int n_blocks, int n_head, int x_stride);
int moe_cuda_dot_q8_0_batch_multi_head(const void* weight, const float* x, float* y,
                                       int n_rows, int n_blocks, int n_head, int x_stride);

// Q8_0 × Q8_0 DP4A multi-head dot product (k_b/v_b absorption)
// weight: Q8_0 [n_head, n_rows, n_blocks, 34B], x_q8: Q8_0 [n_head, n_blocks, 34B]
// y: [n_head * n_rows] f32. Nosync.
int moe_cuda_dot_q8_0_q8_0_multi_head(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head);

// Batch multi-head Q8_0 × Q8_0 DP4A dot product (k_b/v_b absorption)
// weight: Q8_0 [n_head, n_rows, n_blocks, 34B], x_q8: Q8_0 [batch, n_head, n_blocks, 34B]
// y: [batch, n_head * n_rows] f32. Nosync.
int moe_cuda_dot_q8_0_q8_0_multi_head_batch(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head, int batch);

// KQV v2: 优化版 multi-head batch Q8_0 DP4A (4 warp 协作, 32 thread/warp 全部参与)
// 预期: 105μs (v1) → 40-60μs (v2)
int moe_cuda_dot_q8_0_q8_0_multi_head_batch_v2(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head, int batch);

// KQV v3: 1 warp/row + 4 rows/block + x smem cache (对标 llama.cpp mul_mat_vec_q)
//   - 1 warp 独立处理 1 row (无 cross-warp sync)
//   - x 协作加载到 smem, 4 warps 共享 (4x 节省 x gmem 读)
//   - grid = (n_rows/4, n_head, batch) — block 数减少 4x
// 预期: 105μs (v1) → 50-70μs (v3)
int moe_cuda_dot_q8_0_q8_0_multi_head_batch_v3(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head, int batch);

// KQV v4: 模板化 n_blocks + 2 rows/warp + 完全展开 (v3 优化版)
//   - n_blocks 编译期已知 → 循环完全展开, 编译器交错内存加载 (提升 ILP)
//   - 2 rows/warp → 2 个独立累加链 (2x gmem loads in flight)
//   - 仅支持 n_blocks=8 (v_b) 或 16 (k_b), 其他回退 v3
// 预期: 64μs (v3) → 25-35μs (v4)
int moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head, int batch);

// Multi-head Q8_0 quantization (strided input)
// x: [n_head, x_stride] f32 → q: [n_head, n_blocks_q8, 34B]. Nosync.
int moe_cuda_quantize_q8_0_multi_head(
    const float* x, unsigned char* q,
    int n_blocks_q8, int x_stride, int n_head);

// Batch multi-head Q8_0 quantization
// x: [batch, n_head, x_stride] f32 → q: [batch, n_head, n_blocks_q8, 34B]. Nosync.
int moe_cuda_quantize_q8_0_multi_head_batch(
    const float* x, unsigned char* q,
    int n_blocks_q8, int x_stride, int n_head, int batch);

// Q8_0 × Q8_0 DP4A warp-parallel dot product (2D weights)
// weight: Q8_0 [n_rows, n_blocks, 34B], x_q8: Q8_0 [n_blocks, 34B]
// y: [n_rows] f32. Nosync.
int moe_cuda_dot_q8_0_q8_0_warp(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks);

// SiLU + element-wise multiply: gate[i] = SiLU(gate[i]) * up[i]
// gate: [n] f32 (in-place), up: [n] f32 (read-only)
int moe_cuda_silu_mul_inplace(float* gate, const float* up, int n);

// Batch SiLU * up: gate[b*n + i] = SiLU(gate[b*n + i]) * up[b*n + i]
// gate: [batch, n] f32 (in-place), up: [batch, n] f32 (read-only)
int moe_cuda_silu_mul_batch_nosync(float* gate, const float* up, int n, int batch);

// Fused expert FFN: y = down @ (SiLU(gate_w @ x) * (up_w @ x))
// gate_w/up_w: Q4_K weights, down_w: Q4_K or Q5_K
// x: [n_blocks_x * 256] f32 (already on GPU)
// y: [n_embd] f32 (output on GPU)
// scratch: [2 * n_ff_exp] f32 (temporary GPU buffer for gate+up results)
// n_ff_exp: expert FFN hidden dim (1536)
// n_embd: embedding dim (2048)
// n_blocks_x: n_embd / 256 (8 for Q4_K)
// n_blocks_down: n_ff_exp / 256 (6 for Q4_K)
// down_dtype: 0=Q4K, 1=Q5K
int moe_cuda_expert_ffn_q4k(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype);

// Resident expert FFN: same as above but gate_w/up_w/down_w point to the
// FULL weight tensor (all experts). Byte offsets are computed from expert_idx.
// n_expert_rows_gate: rows per expert in gate/up weight (= n_ff_exp = 1536)
// n_expert_rows_down: rows per expert in down weight (= n_embd = 2048)
// The _resident version calls cudaDeviceSynchronize before returning.
int moe_cuda_expert_ffn_q4k_resident(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype, int expert_idx,
    int n_expert_rows_gate, int n_expert_rows_down);

// Nosync variant: does NOT call cudaDeviceSynchronize (for batch launching).
int moe_cuda_expert_ffn_q4k_resident_nosync(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype, int expert_idx,
    int n_expert_rows_gate, int n_expert_rows_down);

// RMSNorm: x[i] = (x[i] / rms) * w[i], rms = sqrt(sum(x^2)/n + eps)
// x: [n] f32 (in-place on GPU), w: [n] f32 (on GPU)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_rms_norm_nosync(float* x, const float* w, int n, float eps);

// P5: 融合 add + rmsnorm
//   res[i] += a[i];
//   h[i]   = (res[i] / rms) * w[i], rms = sqrt(sum(res^2)/n + eps)
//   等价于 axpy + copy + rmsnorm 三次 launch 合并为单次。
//   n: 向量长度 (n_embd); eps: RMSNorm epsilon。
//   Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_add_rmsnorm_nosync(
    const float* a, const float* w,
    float* res, float* h, int n, float eps);

// P5: 融合 copy + rmsnorm (decoder layer 起始点)
//   h[i] = (x[i] / rms) * w[i], rms = sqrt(sum(x^2)/n + eps)
//   不修改 x (residual 保持原值)。
//   Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_copy_rmsnorm_nosync(
    const float* x, const float* w,
    float* h, int n, float eps);

// dequantize_row: dequantize one row of a 2D quantized weight to f32 (for GPU embedding lookup).
// weight: [n_rows, n_blocks, block_bytes] device pointer
// row_idx: row to dequantize (token_id)
// out: [n_blocks * block_size] f32 output buffer on GPU
// dtype: 0=Q4K, 1=Q5K, 2=Q6K, 3=Q8_0
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_dequantize_row_nosync(
    const void* weight, int row_idx, float* out,
    int n_blocks, int n_rows, int dtype);

// 批量反量化多行：从 device row_indices[batch] 读取行号，反量化到 out[batch, n_blocks*256]。
// 消除 prefill 阶段 CPU dequant + H2D 瓶颈，单 kernel launch 完成全部 embedding lookup。
// dtype: 0=Q4K, 1=Q5K, 2=Q6K (Q8_0 块大小不同，不支持)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_dequantize_rows_batch_nosync(
    const void* weight, const int* row_indices,
    float* out, int batch, int n_blocks, int n_rows, int dtype);

// Batch RMSNorm: x: [batch, n] f32 (in-place on GPU), w: [n] f32 (on GPU)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_rms_norm_nosync_batch(float* x, const float* w, int n, float eps, int batch);

// Batch RMSNorm with row stride and offset: apply RMSNorm to x[b*row_stride + offset .. b*row_stride + offset + n]
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_rms_norm_nosync_batch_offset(
    float* x, const float* w, int n, int row_stride, int offset, float eps, int batch);

// RoPE: apply rotary position embedding to pairs (x[2i], x[2i+1])
// x: [n] f32 (in-place on GPU), pos: position, freq_base: rope frequency base
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_rope_norm_nosync(float* x, float pos, int n, float freq_base);

// RoPE with byte offset: applies RoPE to x + byte_offset/4
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_rope_norm_nosync_offset(float* x, float pos, int n, float freq_base, int byte_offset);

// 批量化 RoPE：对所有 head 的 rope 部分一次性应用 RoPE
// x: [n_head * head_dim_mla] f32, 每个 head 的 rope 部分位于 x[h * head_dim_mla + nope_dim]
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_rope_norm_nosync_multi_head(
    float* x, float pos, int n, float freq_base,
    int n_head, int head_dim_mla, int nope_dim);

// Batch RoPE：对 [batch, row_stride] 每行 offset 处 rope_dim 个元素应用 RoPE
// pos: [batch] i32 (on GPU), 每个 token 的位置
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_rope_norm_nosync_batch(
    float* x, const int* pos, int rope_dim, float freq_base,
    int offset, int row_stride, int batch);

// 组装 q_full：将 k_b 吸收后的 q 和 rope 部分组装为 q_full
// q_buf: [n_head * q_dim] 输出（也包含 rope 输入 at [n_head * head_dim_mla]）
// absorbed: [n_head * kv_lora] k_b 吸收后的 q
// rope_temp: [n_head * rope_dim] 临时缓冲区
// 内部启动两个 kernel（save_rope + assemble），同一 stream 上顺序执行
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_assemble_q_full_nosync(
    float* q_buf, const float* absorbed, float* rope_temp,
    int n_head, int q_dim, int head_dim_mla,
    int kv_lora, int nope_dim, int rope_dim);

// Batch 组装 q_full：两步操作（save_rope + assemble），同一 stream 上顺序执行。
// 不能用 in-place shared memory 方式，因为 kv_lora > nope_dim 时，
// head h 写入 absorbed 会覆盖 head h+1 的 rope 源（跨 block 数据竞争）。
// q_buf: [batch, n_head, q_dim]（输入包含 rope，输出 q_full）
// absorbed: [batch, n_head, kv_lora]
// rope_temp: [batch, n_head, rope_dim] 临时缓冲区
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_assemble_q_full_nosync_batch(
    float* q_buf, const float* absorbed, float* rope_temp,
    int n_head, int q_dim, int head_dim_mla,
    int kv_lora, int nope_dim, int rope_dim, int batch);

// Softmax: x[i] = exp(x[i] - max) / sum(exp(x - max))
// x: [n] f32 (in-place on GPU)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_softmax_nosync(float* x, int n);

// Sigmoid: x[i] = 1 / (1 + exp(-x[i]))
// x: [n] f32 (in-place on GPU)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_sigmoid_nosync(float* x, int n);

// MoE routing + top-k selection on GPU.
// probs: [n_expert] sigmoid probabilities (input, on GPU)
// exp_probs_b: [n_expert] optional bias (nullptr if not used), on GPU
// indices_out: [top_k] selected expert indices (output, on GPU)
// weights_out: [top_k] normalized weights (output, on GPU)
// w_scale: expert weight scale factor
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_route_topk_nosync(
    const float* probs, const float* exp_probs_b,
    int* indices_out, float* weights_out,
    int n_expert, int top_k, float w_scale);

// 融合路由: sigmoid + top-k + weight_norm 单 kernel（对标 llama.cpp topk_moe_cuda）
// 消除 sigmoid_nosync + route_topk_nosync 两个独立 kernel。
// logits: [n_expert] 原始路由 logits（GPU，in-place 覆盖为 sigmoid 值）
// use_norm: 1=对权重做归一化，0=不归一化
int moe_cuda_fused_route_topk_nosync(
    float* logits, const float* exp_probs_b,
    int* indices_out, float* weights_out,
    int n_expert, int top_k, float w_scale, int use_norm);

// Element-wise accumulate: y[i] += alpha * x[i]
// x: [n] f32 (on GPU), y: [n] f32 (on GPU, in-place), alpha: scale factor
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_axpy_nosync(const float* x, float* y, int n, float alpha);

// Batch element-wise accumulate: y[b*n + i] += alpha * x[b*n + i]
// x: [batch, n] f32, y: [batch, n] f32 (on GPU, in-place)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_axpy_batch_nosync(const float* x, float* y, int n, float alpha, int batch);

// 批量 accumulate: y[i] += sum_e(weights[e] * x[e*n + i])
// x: [n_experts * n] f32 (contiguous), weights: [n_experts] f32, y: [n] f32
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_batched_axpy_nosync(
    const float* x, float* y, const float* weights, int n, int n_experts);

// Element-wise add: dst[i] = a[i] + b[i]
// a: [n] f32, b: [n] f32, dst: [n] f32 (all on GPU)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_add_nosync(const float* a, const float* b, float* dst, int n);

// Copy: dst[i] = src[i]
// src: [n] f32, dst: [n] f32 (all on GPU)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_copy_nosync(const float* src, float* dst, int n);

// Async copy with byte offsets: dst[dst_off/4 + i] = src[src_off/4 + i]
// Replaces synchronous cudaMemcpy D2D, enabling kernel pipelining.
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_copy_nosync_offset(
    const float* src, float* dst, int n,
    int src_byte_offset, int dst_byte_offset);

// MLA Attention: single-token Multi-head Latent Attention over KV cache.
// q_full: [n_head * q_dim] f32 on GPU (query vectors for all heads)
// kv_cache: [cache_len * row_width] f32 on GPU (compressed KV cache)
// kqv: [n_head * kv_lora] f32 on GPU (output: attention-weighted V per head)
// cache_len: number of cached positions
// n_head: number of attention heads (20)
// q_dim: query/key dimension = kv_lora + rope_dim (576)
// kv_lora: compressed KV dimension (512)
// row_width: KV cache row width = kv_lora + rope_dim (576)
// kq_scale: attention score scale = 1/sqrt(q_dim)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_mla_attention_nosync(
    const float* q_full,
    const float* kv_cache,
    float* kqv,
    int cache_len,
    int n_head,
    int q_dim,
    int kv_lora,
    int row_width,
    float kq_scale);

// MLA Attention with byte offset into kv_cache.
// kv_cache_byte_offset: byte offset into the kv_cache buffer for this layer's data.
int moe_cuda_mla_attention_nosync_offset(
    const float* q_full,
    const float* kv_cache,
    float* kqv,
    int cache_len,
    int n_head,
    int q_dim,
    int kv_lora,
    int row_width,
    float kq_scale,
    int kv_cache_byte_offset);

// Flash Attention MLA (batched online softmax, Q in smem, VKQ in registers)
// 借鉴 llama.cpp fattn-tile: NBA=16 tokens/iter, 减少 sync 次数 16x
// V = K[:, 0:kv_lora] (MLA 中 V 是 K 子集, 无需单独加载)
int moe_cuda_flash_attn_mla_nosync_offset(
    const float* q_full,
    const float* kv_cache,
    float* kqv,
    int cache_len,
    int n_head,
    int q_dim,
    int kv_lora,
    int row_width,
    float kq_scale,
    int kv_cache_byte_offset);

// MLA Attention batch (prefill causal attention).
// q_full: [batch, n_head, q_dim], kv_cache: [cache_capacity, row_width]
// kqv: [batch, n_head, kv_lora]
// Each token b attends to positions 0..cache_len+b (inclusive).
int moe_cuda_mla_attention_nosync_batch(
    const float* q_full,
    const float* kv_cache,
    float* kqv,
    int cache_len,
    int batch,
    int n_head,
    int q_dim,
    int kv_lora,
    int row_width,
    float kq_scale,
    int kv_cache_byte_offset);

// Q8_0 量化: float32 → Q8_0
// x: [n_blocks_q8 * 32] f32, q: [n_blocks_q8 * 34] bytes (on GPU)
int moe_cuda_quantize_q8_0(const float* x, unsigned char* q, int n_blocks_q8);

// Q4_K × Q8_0 DP4A 批量点积 (warp 并行版)
// weight: Q4_K 权重, x_q8: Q8_0 量化后的 x, y: [n_rows] f32
int moe_cuda_dot_q4k_q8_0_warp(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks);

// Q6_K × Q8_0 DP4A 批量点积 (warp 并行版)
// weight: Q6_K 权重, x_q8: Q8_0 量化后的 x, y: [n_rows] f32
// 调用前需先用 moe_cuda_quantize_q8_0 将 x 量化为 Q8_0
int moe_cuda_dot_q6k_q8_0_warp(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks);

// Q6_K × Q8_0 DP4A (attention 权重 matmul, 16 行/block, P0-2 优化)
// 内部量化 x → Q8_0, 用 MMQ kernel 做 matmul (替代 warp kernel, 提升 SM 占用率)
// n_rows 必须是 16 的倍数, x_q8_scratch: [n_blocks * 8 * 34] bytes
int moe_cuda_dot_q6k_q8_0_mmq(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch);

// Q4_K × Q8_0 MMQ (attention 权重矩阵乘法, 16 行/block)
// 内部量化 x → Q8_0, 用 MMQ kernel 做 matmul (替代 warp kernel)
// n_rows 必须是 16 的倍数, x_q8_scratch: [n_blocks * 8 * 34] bytes
int moe_cuda_dot_q4k_q8_0_mmq(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch);

// Resident expert FFN with DP4A (Q4_K × Q8_0)
// 内部量化 x → Q8_0，用 DP4A kernel 做 gate/up/down matmul
// x_q8_scratch: [n_blocks_x * 8 * 34] bytes, act_q8_scratch: [n_blocks_down * 8 * 34] bytes
// down_dtype: 0=Q4K(用DP4A), 1=Q5K(回退到warp kernel)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_expert_ffn_q4k_resident_dp4a(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype, int expert_idx,
    int n_expert_rows_gate, int n_expert_rows_down,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch);

// 批量专家 FFN with DP4A: 4 专家并行, x 量化仅 1 次
// expert_indices: [n_experts] int32 device array (选中专家索引)
// y_buf: [n_experts * n_embd] f32 (contiguous output)
// scratch: [2 * n_experts * n_ff_exp] f32 (gate_out + up_out)
// x_q8_scratch: [n_blocks_x * 8 * 34] bytes (shared, 1 次)
// act_q8_scratch: [n_experts * n_blocks_down * 8 * 34] bytes (per-expert)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_expert_ffn_q4k_resident_dp4a_batch(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype,
    const int* expert_indices, int n_experts,
    int n_expert_rows_gate, int n_expert_rows_down,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch);

// 批量专家 FFN with DP4A (非居民 L1-L5 路径, 指针数组版)
// gate_ptrs/up_ptrs/down_ptrs: [n_experts] device array of weight pointers
// 每个专家的权重在独立 GPU 缓冲区 (per-rank upload)
// y_buf: [n_experts * n_embd] f32 (contiguous output)
// scratch: [2 * n_experts * n_ff_exp] f32 (gate_out + up_out)
// x_q8_scratch: [n_blocks_x * 8 * 34] bytes (shared, 1 次)
// act_q8_scratch: [n_experts * n_blocks_down * 8 * 34] bytes (per-expert)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_expert_ffn_q4k_dp4a_batch_ptrs(
    const void* const* gate_ptrs,
    const void* const* up_ptrs,
    const void* const* down_ptrs,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype, int n_experts,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch);

// ============================================================
// Q8_1 量化 + Q4_K × Q8_1 MMQ (预计算 sum 优化版)
//   Q8_1 的 s 字段预计算 sum(原始 float 值), 消除 sum(q8) DP4A
// ============================================================

// Q8_1 量化: float32 → Q8_1
// x: [n_blocks_q8 * 32] f32, q: [n_blocks_q8 * 36] bytes (on GPU)
// 同时计算 d (scale) 和 s (sum of original values)
int moe_cuda_quantize_q8_1(const float* x, unsigned char* q, int n_blocks_q8);

// 将标准 Q8_1 布局预变换为 block_q8_1_mmq 布局 (Tensor Core MMA 用)。
// x_q8: [n_blocks * 36] bytes, q_mmq: [(n_blocks/4) * 144] bytes; n_blocks 必须是 4 的倍数。
int moe_cuda_quantize_q8_1_mmq(const unsigned char* x_q8, unsigned char* q_mmq, int n_blocks);

// Q4_K × Q8_1 MMQ (attention 权重矩阵乘法, 16 行/block, 内部量化 x)
// 替代 moe_cuda_dot_q4k_q8_0_mmq, 使用 Q8_1 预计算 sum 优化
// n_rows 必须是 16 的倍数, x_q8_scratch: [n_blocks * 8 * 36] bytes
int moe_cuda_dot_q4k_q8_1_mmq(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch);

// Q4_K × Q8_1 MMVQ (单 token decode 专用, 1 行/block, 1 warp, DP4A)
// 对标 llama.cpp mul_mat_vec_q: 任意 n_rows 均可, 无 64 倍数限制
// 相比 MMQ 有 16x 更多 block → 更高 SM 占用率 (decode batch=1 场景)
// 相比 Q8_0 warp kernel 使用 Q8_1 预计算 sum, 消除 sum(q8) DP4A
// x_q8_scratch: [n_blocks * 8 * 36] bytes
int moe_cuda_dot_q4k_q8_1_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch);

// Q5_K × Q8_1 MMQ (attention/shared expert 等单专家 Q5_K 权重, 16 行/block)
// 使用 Q8_1 预计算 sum 优化 + DP4A
// n_rows 必须是 16 的倍数, x_q8_scratch: [n_blocks * 8 * 36] bytes
int moe_cuda_dot_q5k_q8_1_mmq(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch);

// Q5_K × Q8_1 MMVQ (单 token decode 专用, 1 行/block, 1 warp, DP4A)
// 对标 llama.cpp mul_mat_vec_q: 任意 n_rows 均可, 无 16 倍数限制
// 相比 MMQ 有 16x 更多 block → 更高 SM 占用率 (decode batch=1 场景)
// x_q8_scratch: [n_blocks * 8 * 36] bytes
int moe_cuda_dot_q5k_q8_1_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch);

// Q4_K × Q8_1 MMQ batch (prefill 批量 matmul, batch 维度映射到 blockIdx.y)
// x: [batch, n_blocks*256] f32, y: [batch, n_rows] f32, 共享同一份权重
// n_rows 必须是 16 的倍数, batch <= 4096
int moe_cuda_dot_q4k_q8_1_mmq_batch(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch, int batch);

// Q5_K × Q8_1 MMQ batch (prefill 批量 matmul)
int moe_cuda_dot_q5k_q8_1_mmq_batch(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch, int batch);

// Q8_0 × Q8_1 Tensor Core MMA (sm_120+ Blackwell)
// y[n_rows, n_cols] = W[n_rows, K] @ X[K, n_cols] (row-major)
// weight: Q8_0 [n_rows, n_blocks, 34]
// x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks / 4
// y:      [n_rows, n_cols] f32 when transpose_output=false,
//         [n_cols, n_rows] f32 when transpose_output=true.
// 约束: n_rows % 16 == 0, n_blocks % 4 == 0, n_cols > 0
int moe_cuda_dot_q8_0_q8_1_mma(
    const void* weight, const unsigned char* x_mmq, float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output);

// Q4_K × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
// y[n_rows, n_cols] = W[n_rows, K] @ X[K, n_cols] (row-major)
// weight: Q4_K [n_rows, n_blocks, 144]
// x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks * 2
// y:      [n_rows, n_cols] f32 when transpose_output=false,
//         [n_cols, n_rows] f32 when transpose_output=true.
// 约束: n_rows % 16 == 0, n_cols > 0
int moe_cuda_dot_q4k_q8_1_mma(
    const void* weight, const unsigned char* x_mmq, float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output);

// Q5_K × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
// weight: Q5_K [n_rows, n_blocks, 176]
// x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks * 2
// y:      [n_rows, n_cols] f32 when transpose_output=false,
//         [n_cols, n_rows] f32 when transpose_output=true.
// 约束: n_rows % 16 == 0, n_cols > 0
int moe_cuda_dot_q5k_q8_1_mma(
    const void* weight, const unsigned char* x_mmq, float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output);

// IQ3_XXS × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
// weight: IQ3_XXS [n_rows, n_blocks, 98]
// x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks * 2
// y:      [n_rows, n_cols] f32 when transpose_output=false,
//         [n_cols, n_rows] f32 when transpose_output=true.
// 约束: n_rows % 16 == 0, n_cols > 0
int moe_cuda_dot_iq3xxs_q8_1_mma(
    const void* weight, const unsigned char* x_mmq, float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output);

// IQ4_XS × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
// weight: IQ4_XS [n_rows, n_blocks, 136]
// x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks * 2
// y:      [n_rows, n_cols] f32 when transpose_output=false,
//         [n_cols, n_rows] f32 when transpose_output=true.
// 约束: n_rows % 16 == 0, n_cols > 0
int moe_cuda_dot_iq4xs_q8_1_mma(
    const void* weight, const unsigned char* x_mmq, float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output);

// IQ3_S × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
// weight: IQ3_S [n_rows, n_blocks, 110]
// x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks * 2
// y:      [n_rows, n_cols] f32 when transpose_output=false,
//         [n_cols, n_rows] f32 when transpose_output=true.
// 约束: n_rows % 16 == 0, n_cols > 0
int moe_cuda_dot_iq3s_q8_1_mma(
    const void* weight, const unsigned char* x_mmq, float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output);

// 批量专家 FFN with DP4A (Q4_K × Q8_1, 预计算 sum 优化版)
// 替代 moe_cuda_expert_ffn_q4k_resident_dp4a_batch, 使用 Q8_1
// 优势: Q8_1 预计算 s, 消除 sum(q8) DP4A (gate+up 各省 2 DP4A/线程/block)
// 结构: 8 线程/行, 16 行/block = 128 线程 (对比 Q8_0 版 32 线程/行, 512 线程)
// y_buf: [n_experts * n_embd] f32 (contiguous output)
// scratch: [n_experts * n_ff_exp] f32 (act = SiLU(gate)*up)
// x_q8_scratch: [n_blocks_x * 8 * 36] bytes (shared, 1 次)
// act_q8_scratch: [n_experts * n_blocks_down * 8 * 36] bytes (per-expert)
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_expert_ffn_q4k_q8_1_resident_dp4a_batch(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype,
    const int* expert_indices, int n_experts,
    int n_expert_rows_gate, int n_expert_rows_down,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch);

// F16 × F32 矩阵-向量乘 (y = W @ x)
// W: row-major F16 [n_rows, n_cols] on GPU
// x: F32 [n_cols] on GPU
// y: F32 [n_rows] on GPU
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_matmul_f16(
    const void* W, const float* x, float* y,
    int n_rows, int n_cols);

// F32 × F32 矩阵-向量乘 (y = W @ x)
// W: row-major F32 [n_rows, n_cols] on GPU
// x: F32 [n_cols] on GPU
// y: F32 [n_rows] on GPU
// Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_matmul_f32(
    const float* W, const float* x, float* y,
    int n_rows, int n_cols);

// ============================================================
// IQ 量化类型 warp 并行 dequant+dot 内核
// 基于网格/码本查找表，__constant__ 内存存储查找表。
// IQ4_NL: 32 elem/block, 每 lane 1 元素
// IQ4_XS: 256 elem/block, 每 lane 8 元素, 8 子块
// IQ3_XXS: 256 elem/block, aux32+grid+signs
// IQ3_S: 256 elem/block, 9-bit grid 索引
// ============================================================
int moe_cuda_dot_iq4nl_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks);
int moe_cuda_dot_iq4xs_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks);
int moe_cuda_dot_iq3xxs_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks);
int moe_cuda_dot_iq3s_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks);

// ============================================================
// Multi-expert batch IQ 内核 (常驻 MoE 层批量化)
//   grid: dim3(n_rows_per_expert, n_experts)
//   expert_indices: [n_experts] i32 device array (选中专家索引)
//   x_stride: 0=共享 x (gate/up), >0=per-expert x (down, stride=n_ff_exp)
//   y: [n_experts * n_rows_per_expert] f32 contiguous
// 消除路由结果下载 sync + per-expert kernel launch 开销。
// ============================================================
int moe_cuda_dot_iq4nl_batch_warp_multi_expert(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows_per_expert,
    const int* expert_indices, int n_experts, int x_stride);
int moe_cuda_dot_iq4xs_batch_warp_multi_expert(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows_per_expert,
    const int* expert_indices, int n_experts, int x_stride);
int moe_cuda_dot_iq3xxs_batch_warp_multi_expert(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows_per_expert,
    const int* expert_indices, int n_experts, int x_stride);
int moe_cuda_dot_iq3s_batch_warp_multi_expert(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows_per_expert,
    const int* expert_indices, int n_experts, int x_stride);

// ============================================================
// 高效 IQ MMVQ MoE 内核 (decode 阶段, 单 warp/row)
//   grid: dim3((n_rows + 1) / 2, 1)
//   block: dim3(32, n_experts)  — blockDim.y = top_k, 每 warp 连续处理 2 行
//   x_stride: 0=共享 x (gate/up), >0=per-expert x (down)
//   y: [n_experts * n_rows] f32
// ============================================================
int moe_cuda_mmvq_iq3xxs_moe(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks);

// ============================================================
// IQ3_XXS MMVQ fused gate+up+SiLU (decode 阶段)
//   一次 launch 完成 gate=@x, up=@x, act = SiLU(gate)*up
//   gate_w/up_w: IQ3_XXS 量化权重 [n_experts_total, n_rows, n_blocks, 98]
//   x_q8: Q8_1 量化后的输入 (x_q8_stride_blocks=0 表示共享)
//   y: [n_experts * n_rows] f32 输出 act
// ============================================================
int moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu(
    const void* gate_w, const void* up_w,
    const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks);

// ============================================================
// IQ3_XXS MMVQ fused down + weighted-sum (decode 阶段)
//   将 top-k 个专家的 down matvec 与 weighted sum 合并为单次 launch，
//   避免写出 [top_k, n_rows] 中间结果与单独 axpy 的冗余访存。
//   out[row] += sum_e expert_weights[e] * dot(down_w[expert[e], row], act_q8[e])
// ============================================================
int moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum(
    const void* down_w,
    const unsigned char* act_q8, float* out,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int act_q8_stride_blocks,
    const float* expert_weights);

// ============================================================
// IQ3_XXS 权重预展开为 Q8_0-like MMQ 布局 (对齐 llama.cpp MMQ tile)
//   src: 原始 IQ3_XXS 量化数据 [n_blocks, 98]
//   dst: 展开后数据 [n_blocks, 288], 256B signed qs + 8*float scales
// ============================================================
int moe_cuda_transform_iq3xxs_to_mmq(
    const void* src, void* dst, int n_blocks);

// 展开后 IQ3_XXS 通用单矩阵 MMVQ (decode 单 token, 无 expert)
int moe_cuda_mmvq_iq3xxs_mmq(
    const void* weight_mmq, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows);

// 展开后 IQ3_XXS MoE gate+up fused MMVQ
int moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mmq(
    const void* gate_w_mmq, const void* up_w_mmq,
    const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks);

// 展开后 IQ3_XXS MoE down + weighted-sum MMVQ
int moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_mmq(
    const void* down_w_mmq,
    const unsigned char* act_q8, float* out,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int act_q8_stride_blocks,
    const float* expert_weights);

// ============================================================
// IQ3_S MMVQ MoE 内核 (decode 阶段, 单 warp/row, DP4A)
//   与 IQ3_XXS 版本布局一致: grid(n_rows, n_experts), block(32, 1)
// ============================================================
int moe_cuda_mmvq_iq3s_moe(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks);

// ============================================================
// IQ3_S MMVQ fused gate+up+SiLU (decode 阶段, DP4A)
//   gate_w/up_w: IQ3_S 量化权重 [n_experts_total, n_rows, n_blocks, 110]
// ============================================================
int moe_cuda_mmvq_iq3s_moe_fused_gate_up_silu(
    const void* gate_w, const void* up_w,
    const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks);

// ============================================================
// IQ4_XS MMVQ MoE 内核 (decode 阶段, 单 warp/row)
//   与 IQ3_S 版本布局一致: grid(n_rows, n_experts), block(32, 1)
// ============================================================
int moe_cuda_mmvq_iq4xs_moe(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_stride);

// ============================================================
// IQ4_XS MMVQ fused gate+up+SiLU (decode 阶段)
//   gate_w/up_w: IQ4_XS 量化权重 [n_experts_total, n_rows, n_blocks, 136]
// ============================================================
int moe_cuda_mmvq_iq4xs_moe_fused_gate_up_silu(
    const void* gate_w, const void* up_w,
    const float* x, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_stride);

// ============================================================
// 通用单矩阵 IQ MMVQ（decode 单 token 路径，无 expert 维度）
//   替代 dot_iq_q8_1_mmq 在 M=1 时的低效 16行/block 布局，使用 1 warp/row。
// ============================================================
int moe_cuda_mmvq_iq3xxs(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows);
int moe_cuda_mmvq_iq3s(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows);
int moe_cuda_mmvq_iq4xs(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows);
// IQ4_XS × Q8_1 MMVQ (decode 单 token, 对标 llama.cpp mul_mat_vec_q small_k)
//   4 warps/block × 4 rows/block (1 warp/row), DP4A via vec_dot_iq4xs_block_dp4a
//   x_q8: Q8_1 量化 buffer [n_blocks * 8 * 36] bytes (由调用者预量化)
int moe_cuda_mmvq_iq4xs_q8_1(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows);

// ============================================================
// Batched SiLU * up (in-place on gate): gate[e*n + i] = silu(gate[e*n + i]) * up[e*n + i]
//   1 次 launch 处理所有专家，替代 per-expert 多次 silu_mul 调用。
//   gate/up 均为 [n_experts * n] 连续布局，相同 stride。
// ============================================================
int moe_cuda_silu_mul_inplace_batch(
    float* gate, const float* up, int n, int n_experts);

// ============================================================
// 批量专家 IQ FFN with MMQ(DP4A) — 大批次高性能计算内核
//   16 行/block × 32 线程/行 = 512 线程, shared memory 缓存 x_q8_1
//   DP4A 整数点积替代浮点乘加, 4x 计算吞吐
//   融合 gate+up+SiLU 单次 launch 完成, 消除 gate/up 分别加载 x_q8 的冗余
//   流程: quantize x → fused gate+up+silu → quantize act → down MMQ
//   Nosync: 不调用 cudaDeviceSynchronize
//
//   gate_w/up_w/down_w: [n_experts_total * n_rows * n_blocks * block_bytes]
//   expert_indices: [n_experts] i32 device array (选中专家索引)
//   y_buf:        [n_experts * n_embd] f32 (contiguous down output)
//   scratch:      [n_experts * n_ff_exp] f32 (act = SiLU(gate)*up)
//   x_q8_scratch: [n_blocks_x * 8 * 36] bytes (shared, gate/up 输入量化)
//   act_q8_scratch: [n_experts * n_blocks_down * 8 * 36] bytes (per-expert)
//   gate_iq_dtype/down_iq_dtype: 0=IQ3_XXS, 1=IQ3_S, 2=IQ4_XS
// ============================================================

// 通用 IQ × Q8_1 MMQ 点积 (单 2D 权重矩阵)
// weight: IQ3XXS(0)/IQ3S(1)/IQ4XS(2) 量化 [n_rows, n_blocks, block_bytes]
// x_q8_1: Q8_1 量化 x [n_blocks * 8 * 36] bytes
// y: [n_rows] f32 output.  n_rows 必须是 16 的倍数. Nosync.
int moe_cuda_dot_iq_q8_1_mmq(
    const void* weight, const unsigned char* x_q8_1, float* y,
    int n_rows, int n_blocks, int iq_dtype);

// IQ4_NL × Q8_1 MMQ 点积 (attention q_a/kv_a matmul 专用)
//   weight: IQ4_NL 量化 [n_rows, n_blocks, 18] bytes
//   x: f32 输入 [n_blocks * 32], 内部量化为 Q8_1
//   x_q8_scratch: 临时 Q8_1 buffer [n_blocks * 40] bytes
//   y: [n_rows] f32 output.  n_rows 必须是 16 的倍数.
int moe_cuda_dot_iq4nl_q8_1_mmq(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, unsigned char* x_q8_scratch);

// Q8_0 × Q8_0 MMQ 点积 (attention wo 投影等 2D 权重 matmul)
//   weight: Q8_0 量化 [n_rows, n_blocks, 34] bytes
//   x: f32 输入 [n_blocks * 32], 内部量化为 Q8_0
//   x_q8_scratch: 临时 Q8_0 buffer [n_blocks * 34] bytes
//   y: [n_rows] f32 output.  n_rows 必须是 16 的倍数.
int moe_cuda_dot_q8_0_q8_0_mmq(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, unsigned char* x_q8_scratch);

// 通用 IQ × Q8_1 MMQ batch (prefill 批量 matmul, 内部量化 x)
// x: [batch, n_blocks*256] f32, y: [batch, n_rows] f32, 共享同一份权重
// iq_dtype: 0=IQ3XXS, 1=IQ3S, 2=IQ4XS. batch <= 4096.
int moe_cuda_dot_iq_q8_1_mmq_batch(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, int iq_dtype,
    unsigned char* x_q8_scratch, int batch);

int moe_cuda_expert_ffn_iq_q8_1_mmq_batch(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int gate_iq_dtype, int down_iq_dtype,
    const int* expert_indices, int n_experts,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch);

// ============================================================
// P0-Mixed: 共享专家 mixed-dtype fused FFN (IQ gate + 非 IQ down)
//   GLM-4.7-Flash-UD-IQ3_XXS 的 46/47 层 shared expert 都是 mixed dtype
//   (IQ4_NL/Q4_K/Q5_K gate + Q5_K/Q6_K/Q8_0 down).
//   此函数替代 3-launch fallback 路径, 融合 gate+up+SiLU 为 1 kernel。
//
//   gate_iq_dtype: 0=IQ3_XXS, 1=IQ3_S, 2=IQ4_XS, 3=IQ4_NL
//   down_dtype:    0=Q4_K(用 Q8_1), 1=Q5_K(用 Q8_1), 2=Q6_K(用 Q8_0), 3=Q8_0(用 Q8_0)
//   n_experts 必须 = 1 (共享专家为单 expert); expert_indices[0] = 0
// ============================================================
int moe_cuda_expert_ffn_mixed_q8_1(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int gate_iq_dtype, int down_dtype,
    const int* expert_indices, int n_experts,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch);

// MoE FFN MMA Tensor Core batch (decode 路径, 对标 llama-cli mul_mat_q)
//   1. quantize x → Q8_1 → Q8_1 MMQ
// ============================================================
// MoE FFN 融合 kernel (P0 优化):
//   对标 llama-cli mul_mat_vec_q + fusion: quantize x → fused gate+up+SiLU →
//   quantize act → down MMQ → weighted y，消除逐 block 重复量化与中间结果全局内存读写。
//   down 阶段直接乘 expert_weights[expert_local] 后 atomicAdd 到 y，无需额外 axpy。
// ============================================================
int moe_cuda_expert_ffn_iq_fused(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y,
    int n_ff_exp, int n_embd,
    int n_blocks_gate, int n_blocks_down,
    int gate_iq_dtype, int down_iq_dtype,
    const int* expert_indices, int n_experts,
    const float* expert_weights,
    unsigned char* x_q8_scratch,
    unsigned char* act_q8_scratch,
    float* scratch,
    float* y_buf);

//   2. gate/up MMA (shared x, 32 threads/block, m16n8k32)
//   3. SiLU(gate)*up
//   4. quantize act → Q8_1 → Q8_1 MMQ (per-expert)
//   5. down MMA (per-expert x)
//   axpy 在 Rust 侧调用 batched_axpy_nosync
int moe_cuda_expert_ffn_iq_mma_moe_batch(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int gate_iq_dtype, int down_iq_dtype,
    const int* expert_indices, int n_experts,
    unsigned char* x_q8_scratch, unsigned char* x_mmq_scratch,
    unsigned char* act_q8_scratch, unsigned char* act_mmq_scratch);

// ============================================================
// CUDA Graph 捕获（单 token decode 路径）
// ============================================================

struct MoeGraphRegistry;

#define MOE_GRAPH_PARAM_POS           0
#define MOE_GRAPH_PARAM_CACHE_LEN     1
#define MOE_GRAPH_PARAM_KV_DST_OFFSET 2

// 开始/结束捕获。begin 后在该 stream 上启动的 kernel 会被记录；
// end 后得到可重放的 executable graph。
int moe_cuda_graph_begin_capture(struct MoeGraphRegistry** out);
int moe_cuda_graph_end_capture(struct MoeGraphRegistry** out);
int moe_cuda_graph_launch(struct MoeGraphRegistry* reg);
int moe_cuda_graph_destroy(struct MoeGraphRegistry* reg);

// 更新 executable graph 中所有标记为 key 的 kernel 标量参数。
int moe_cuda_graph_update_int(struct MoeGraphRegistry* reg, int key, int value);
int moe_cuda_graph_update_float(struct MoeGraphRegistry* reg, int key, float value);

// 按注册顺序更新第 index 个匹配 key 的节点（用于每层独立的 KV dst offset）。
int moe_cuda_graph_update_int_indexed(struct MoeGraphRegistry* reg, int key, int index, int value);

// KV cache 写入包装（async D2D copy），内部注册动态 dst offset。
int moe_cuda_kv_cache_write_nosync(float* dst, const float* src, int n, int dst_byte_offset);

// MoE MMVQ down matmul (对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2>):
//   * block (warp_size=32, n_experts), grid (n_embd/2, 1)
//   * 每个 warp 通过 expert_indices 索引自己的 expert 权重
//   * 无 shared memory, warp 内 reduce
//   * act 已量化为 Q8_1
//   * 加权求和在 kernel 内部完成 (y = sum_j per_expert[i,j] * w[j])
//
// vx (down_w)        : [n_experts_total, n_embd, n_blocks, sizeof(block_iq3_xxs)]
// vy (act_q8)        : [n_experts, n_blocks*8, sizeof(block_q8_1)] per-expert contiguous
// expert_indices     : [n_experts] 专家索引
// expert_weights     : [n_experts] 归一化后的路由权重
// y (out, 预清零)    : [n_embd] 累加输出
// scratch (临时)     : [n_embd * n_experts] float, per-expert 临时输出
int moe_cuda_mmvq_moe_iq3xxs(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts);

// Down kernel v2: 4-warp 协作, grid.y 并行 expert (对标 v7 gate+up)
//   - block=(32, 4)=128 thread, grid=(n_embd/4, n_experts)
//   - blocks_per_iter=16, 1 轮覆盖 6 blocks (37% 活跃, 1 轮 vs v1 的 2 轮)
//   - 预期: v1 ~80μs → v2 40-60μs
int moe_cuda_mmvq_moe_iq3xxs_v2(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts);

// Down kernel v3: 完全对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2>
//   - 写回布局 per-token 连续 (vs v1: per-expert 跳非合并)
//   - weighted_sum_v3 读 per-token 连续, 访存也合并
//   - 其余参数与 v1 一致: block=(32, n_experts), rows_per_block=2, warp reduce
//   scratch 布局: [n_experts * n_embd] float, per-token 连续 (vs v1: [n_embd * n_experts])
int moe_cuda_mmvq_moe_iq3xxs_v3(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts);

// v3 IQ3_S / IQ4_XS: 与 v3 IQ3_XXS 同布局 (per-token 连续 + warp-only reduce),
// 仅 vec_dot 不同 (通过模板 if constexpr 分发). scratch: [n_experts * n_embd] float.
int moe_cuda_mmvq_moe_iq3s_v3(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts);

int moe_cuda_mmvq_moe_iq4xs_v3(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts);

// P0-A: MoE MMVQ down matmul (对标 llama.cpp mul_mat_vec_q_moe<type, 2>),
//       通用模板化版本, 同样 block=(32, n_experts), grid=(n_embd/2, 1), 无 atomic.
// vx (down_w)        : [n_experts_total, n_embd, n_blocks, block_bytes] (IQ3_S=110, IQ4_XS=136)
// 其他参数与 iq3xxs 版本一致
int moe_cuda_mmvq_moe_iq3s(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts);

int moe_cuda_mmvq_moe_iq4xs(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts);

// Weighted sum host wrapper (used by 2-warp down paths)
int moe_cuda_weighted_sum(
    const float* dst_per_expert, const float* expert_weights, float* y,
    int n_embd, int n_experts);

// P0-B: MoE MMVQ fused gate+up+SiLU 内核 (对标 llama.cpp mul_mat_vec_q<has_fusion>)
//       通用模板化版本, 同样 block=(32, n_experts), grid=(n_rows/2, 1), 1 launch 完成
//       gate+up 点积 + SiLU(gate)*up 写入 per-expert output buffer。
// vgate (gate_w)     : [n_experts_total, n_rows, n_blocks, block_bytes]
// vup   (up_w)       : [n_experts_total, n_rows, n_blocks, block_bytes]
// vy    (x_q8)       : [n_blocks*8, sizeof(block_q8_1)] 共享 x (gate/up 同一份输入)
// expert_indices     : [n_experts]
// dst (per-expert)   : [n_rows * n_experts] float, act = SiLU(gate)*up
int moe_cuda_mmvq_moe_fused_gate_up_silu_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

int moe_cuda_mmvq_moe_fused_gate_up_silu_iq3s(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

int moe_cuda_mmvq_moe_fused_gate_up_silu_iq4xs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// v3: 4 rows per block + Q8 shared memory (6 warps 共享)
int moe_cuda_mmvq_moe_fused_gate_up_silu_v3_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// v4: 1 row per block, 无 smem, 极致并发 (P1-C 优化)
int moe_cuda_mmvq_moe_fused_gate_up_silu_v4_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// v5: 2 row per block, smem Q8_1 共享, cp.async 预取 (P1-D 优化)
//   256 thread/block, 8 warp 共享同一 token Q8_1 (1× gmem 读 + 8× smem 读)
//   对标 llama-cli mul_mat_vec_q_moe 设计, 消除 v4 的 4× Q8_1 冗余读
int moe_cuda_mmvq_moe_fused_gate_up_silu_v5_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// v6: multi-warp 架构, 完全对标 llama.cpp mul_mat_vec_q<type,1,true> (P3.3 优化)
//   block=(32, nwarps=4)=128 thread, 4 warp 协作算同一行
//   expert 并行走 grid.y, 与 llama.cpp grid.y = nchannels_dst 一致
//   cross-warp smem reduce + SiLU(gate)*up 写回
int moe_cuda_mmvq_moe_fused_gate_up_silu_v6_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// P3.4 v7: TRUE 4-warp 协作 — 1:1 对标 llama.cpp mul_mat_vec_q<IQ3_XXS,1,true,true>
//   block=(32,4)=128 thread, 4 warp 协作, rows_per_block=4 (small_k)
//   blocks_per_iter=16, 1 轮覆盖 8 blocks (50% 线程活跃, 1 轮 vs v4 的 2 轮)
//   cross-warp smem reduce + expert 并行走 grid.y
int moe_cuda_mmvq_moe_fused_gate_up_silu_v7_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// P3.7 v8: TRUE 1:1 对标 llama.cpp mul_mat_vec_q<IQ3_XXS,ncols_dst=top_k,has_fusion,true>
//   - block.y = ncols_dst = top_k=4 (4 warp 各处理 1 expert)
//   - 共享 y 读 (4 expert 共用同一份 y block, stride 错开 j 个)
//   - gate+up fusion: tmp_gate + tmp_up 同 loop 内计算
// 预期: v4 122μs → v8 30-50μs (对标 llama-cli ~38μs)
int moe_cuda_mmvq_moe_fused_gate_up_silu_v8_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// P3.12 v10: 1:1 移植 llama.cpp mul_mat_vec_q<IQ3_XXS,1,has_fusion=true,small_k=false>
//   + PDL (Programmatic Dependent Launch).
//   sm_90+ (Hopper) 起支持, sm_120 (Blackwell) 完整支持.
int moe_cuda_mmvq_moe_fused_gate_up_silu_v10_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// P3.11 v9: 1:1 对标 llama.cpp mul_mat_vec_q<IQ3_XXS,ncols_dst=1,has_fusion=true,small_k=false>
//   - block=(32,4)=128 thread, 4 warp 协作算 1 行
//   - rows_per_block=1 (small_k=false), grid.x = n_rows (vs v7 的 n_rows/4)
//   - expert 并行走 grid.y, ncols_dst=n_experts, row-major 输出
//   - cross-warp smem reduce, 与 nsys 实测 37.8μs kernel 完全一致
int moe_cuda_mmvq_moe_fused_gate_up_silu_v9_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// P3.9 2W gate+up: 2-warp 协作 1 expert (vs template 1-warp 2 iter → 2-warp 1 iter)
//   block = (32, 8) = 256 thread, 4 expert × 2 warp = 8 thread.y
//   blocks_per_iter = 2 * 2 * 32 / qi = 16 (vs template 4, 单 iter 覆盖 8 blocks)
//   共享 y 读, cross-warp smem reduce
// 预期: IQ3_S template 129μs → 2W 60-80μs (vs llama-cli ~38μs)
int moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3s(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

int moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq4xs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// P3.9 2W gate+up IQ3_XXS: 同 2W 模板, 2-warp 协作 1 expert.
//   v8 瓶颈: block=(32,4)=128 thread, blocks_per_iter=16 > blocks_per_row_x=8 → 50% 线程空闲.
//   2W: block=(32,8)=256 thread, 4 expert × 2 warp, blocks_per_iter=8=blocks_per_row_x → 1 iter 100% 利用.
//   预期: v8 123μs → 2W 40-60μs (4 expert 并行 vs v8 j-loop 串行).
int moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// P3.10: Down MoE 2-warp 协作 kernel (对标 llama.cpp mul_mat_vec_q_moe 模板)
//   4 expert × 2 warp = 8 thread.y, blocks_per_iter = 16
// 预期: IQ4_XS template 126μs → 2W 70-90μs
int moe_cuda_mmvq_moe_2w_iq4xs(
    const void* vx, const void* vy, const int* expert_indices,
    float* dst_per_expert, int n_embd, int n_ff, int n_blocks, int n_experts);
int moe_cuda_mmvq_moe_2w_iq3s(
    const void* vx, const void* vy, const int* expert_indices,
    float* dst_per_expert, int n_embd, int n_ff, int n_blocks, int n_experts);

// P0 v11: IQ3_XXS Fused gate+up+SiLU MoE — experts走block.y + smem Q8_1
//   2 rows/block, 所有 expert warp 共享 smem Q8_1, 减少 gmem 读 4x.
//   预期 gate+up 从 122µs → 30-60µs.
int moe_cuda_mmvq_moe_fused_gate_up_silu_v11_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// P0 v12: IQ3_XXS Fused gate+up+SiLU MoE — 2 warps/row (对标 llama.cpp mul_mat_vec_q)
//   blocks_per_iter=8=blocks_per_row, 100% 线程活跃, 1 iter 完成 (vs v6 2 iter).
//   预期 gate+up 从 122µs → 60-80µs.
int moe_cuda_mmvq_moe_fused_gate_up_silu_v12_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);

// P1: Fused q_a + kv_a attention matmul — 双输出, 1次 launch, IQ4_NL, float x direct.
int moe_cuda_fused_attn_q_a_kv_a_iq4nl(
    const void* w_q_a, const void* w_kv_a,
    const float* x,
    float* y_q_a, float* y_kv_a,
    int nrows_q_a, int nrows_kv_a,
    int n_blocks);

// IQ2_S MoE gate+up and down (for Qwen3.6 support)
int moe_cuda_mmvq_moe_fused_gate_up_silu_iq2s(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts);
int moe_cuda_mmvq_moe_iq2s(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts);

#ifdef __cplusplus
}
#endif
