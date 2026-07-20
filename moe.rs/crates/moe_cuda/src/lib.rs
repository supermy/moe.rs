//! `moe_cuda` — CUDA 运行时与内核包装器。
//!
//! 封装 CUDA 运行时 API 与 `cuda/*.cu` 内核的 FFI 调用。
//! 当编译时 nvcc 不可用，自动回退到 `cpu_only` 配置。

#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use thiserror::Error;

#[cfg(not(cpu_only))]
mod ffi {
    use std::ffi::c_void;
    extern "C" {
        pub fn moe_cuda_dot_q6k_batch(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        pub fn moe_cuda_dot_q6k_batch_warp(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        pub fn moe_cuda_dot_q4k_batch(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        pub fn moe_cuda_dot_q4k_batch_warp(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        pub fn moe_cuda_dot_q5k_batch(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        pub fn moe_cuda_dot_q5k_batch_warp(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        pub fn moe_cuda_dot_q8_0_batch(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        // Multi-head batch dot product (2D grid: n_rows × n_head)
        pub fn moe_cuda_dot_q6k_batch_multi_head(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32, n_head: i32, x_stride: i32,
        ) -> i32;
        pub fn moe_cuda_dot_q4k_batch_multi_head(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32, n_head: i32, x_stride: i32,
        ) -> i32;
        pub fn moe_cuda_dot_q5k_batch_multi_head(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32, n_head: i32, x_stride: i32,
        ) -> i32;
        pub fn moe_cuda_dot_q8_0_batch_multi_head(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32, n_head: i32, x_stride: i32,
        ) -> i32;
        // Q8_0 × Q8_0 DP4A multi-head dot product (k_b/v_b absorption)
        pub fn moe_cuda_dot_q8_0_q8_0_multi_head(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_rows: i32, n_blocks: i32, n_head: i32,
        ) -> i32;
        // Batch multi-head Q8_0 × Q8_0 DP4A dot product (k_b/v_b absorption)
        pub fn moe_cuda_dot_q8_0_q8_0_multi_head_batch(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_rows: i32, n_blocks: i32, n_head: i32, batch: i32,
        ) -> i32;
        // KQV v2: 优化版 multi-head batch Q8_0 DP4A (4 warp 协作, 32 thread/warp 全部参与)
        pub fn moe_cuda_dot_q8_0_q8_0_multi_head_batch_v2(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_rows: i32, n_blocks: i32, n_head: i32, batch: i32,
        ) -> i32;
        // KQV v3: 1 warp/row + 4 rows/block + x smem cache (对标 llama.cpp mul_mat_vec_q)
        pub fn moe_cuda_dot_q8_0_q8_0_multi_head_batch_v3(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_rows: i32, n_blocks: i32, n_head: i32, batch: i32,
        ) -> i32;
        // KQV v4: 模板化 n_blocks + 2 rows/warp + 完全展开 (v3 优化版)
        pub fn moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_rows: i32, n_blocks: i32, n_head: i32, batch: i32,
        ) -> i32;
        // Multi-head Q8_0 quantization (strided input)
        pub fn moe_cuda_quantize_q8_0_multi_head(
            x: *const f32, q: *mut u8,
            n_blocks_q8: i32, x_stride: i32, n_head: i32,
        ) -> i32;
        // Batch multi-head Q8_0 quantization
        pub fn moe_cuda_quantize_q8_0_multi_head_batch(
            x: *const f32, q: *mut u8,
            n_blocks_q8: i32, x_stride: i32, n_head: i32, batch: i32,
        ) -> i32;
        // Q8_0 × Q8_0 DP4A warp-parallel dot product (2D weights)
        pub fn moe_cuda_dot_q8_0_q8_0_warp(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        pub fn moe_cuda_silu_mul_inplace(
            gate: *mut f32, up: *const f32, n: i32,
        ) -> i32;
        pub fn moe_cuda_expert_ffn_q4k(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            down_dtype: i32,
        ) -> i32;
        pub fn moe_cuda_expert_ffn_q4k_resident(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            down_dtype: i32, expert_idx: i32,
            n_expert_rows_gate: i32, n_expert_rows_down: i32,
        ) -> i32;
        pub fn moe_cuda_expert_ffn_q4k_resident_nosync(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            down_dtype: i32, expert_idx: i32,
            n_expert_rows_gate: i32, n_expert_rows_down: i32,
        ) -> i32;
        // GPU 全流程化 nosync 内核
        pub fn moe_cuda_rms_norm_nosync(
            x: *mut f32, w: *const f32, n: i32, eps: f32,
        ) -> i32;
        // P5: 融合 add_rmsnorm (res += a; h = rmsnorm(res, w))
        pub fn moe_cuda_add_rmsnorm_nosync(
            a: *const f32, w: *const f32,
            res: *mut f32, h: *mut f32, n: i32, eps: f32,
        ) -> i32;
        // P5: 融合 copy_rmsnorm (h = rmsnorm(x, w), 不修改 x)
        pub fn moe_cuda_copy_rmsnorm_nosync(
            x: *const f32, w: *const f32,
            h: *mut f32, n: i32, eps: f32,
        ) -> i32;
        // dequantize_row: 反量化一行量化权重为 f32（用于 GPU embedding lookup）
        // dtype: 0=Q4K, 1=Q5K, 2=Q6K, 3=Q8_0
        pub fn moe_cuda_dequantize_row_nosync(
            weight: *const c_void, row_idx: i32, out: *mut f32,
            n_blocks: i32, n_rows: i32, dtype: i32,
        ) -> i32;
        // 批量反量化多行：从 device row_indices 读取行号，输出 out[batch, n_blocks*256]
        // dtype: 0=Q4K, 1=Q5K, 2=Q6K (用于 prefill embedding lookup)
        pub fn moe_cuda_dequantize_rows_batch_nosync(
            weight: *const c_void, row_indices: *const i32, out: *mut f32,
            batch: i32, n_blocks: i32, n_rows: i32, dtype: i32,
        ) -> i32;
        pub fn moe_cuda_rms_norm_nosync_batch(
            x: *mut f32, w: *const f32, n: i32, eps: f32, batch: i32,
        ) -> i32;
        // Batch RMSNorm with row stride and offset
        pub fn moe_cuda_rms_norm_nosync_batch_offset(
            x: *mut f32, w: *const f32, n: i32, row_stride: i32, offset: i32, eps: f32, batch: i32,
        ) -> i32;
        pub fn moe_cuda_rope_norm_nosync(
            x: *mut f32, pos: f32, n: i32, freq_base: f32,
        ) -> i32;
        pub fn moe_cuda_rope_norm_nosync_offset(
            x: *mut f32, pos: f32, n: i32, freq_base: f32, byte_offset: i32,
        ) -> i32;
        // 批量化 RoPE (nosync)
        pub fn moe_cuda_rope_norm_nosync_multi_head(
            x: *mut f32, pos: f32, n: i32, freq_base: f32,
            n_head: i32, head_dim_mla: i32, nope_dim: i32,
        ) -> i32;
        // Batch RoPE (nosync)
        pub fn moe_cuda_rope_norm_nosync_batch(
            x: *mut f32, pos: *const i32, rope_dim: i32, freq_base: f32,
            offset: i32, row_stride: i32, batch: i32,
        ) -> i32;
        // 组装 q_full (nosync, 内部 2 个 kernel)
        pub fn moe_cuda_assemble_q_full_nosync(
            q_buf: *mut f32, absorbed: *const f32, rope_temp: *mut f32,
            n_head: i32, q_dim: i32, head_dim_mla: i32,
            kv_lora: i32, nope_dim: i32, rope_dim: i32,
        ) -> i32;
        // Batch 组装 q_full (nosync, 两步: save_rope + assemble, 避免跨 head 数据竞争)
        pub fn moe_cuda_assemble_q_full_nosync_batch(
            q_buf: *mut f32, absorbed: *const f32, rope_temp: *mut f32,
            n_head: i32, q_dim: i32, head_dim_mla: i32,
            kv_lora: i32, nope_dim: i32, rope_dim: i32, batch: i32,
        ) -> i32;
        pub fn moe_cuda_softmax_nosync(
            x: *mut f32, n: i32,
        ) -> i32;
        pub fn moe_cuda_sigmoid_nosync(
            x: *mut f32, n: i32,
        ) -> i32;
        // MoE route + top-k on GPU (nosync)
        pub fn moe_cuda_route_topk_nosync(
            probs: *const f32, exp_probs_b: *const f32,
            indices_out: *mut i32, weights_out: *mut f32,
            n_expert: i32, top_k: i32, w_scale: f32,
        ) -> i32;
        // 融合路由: sigmoid + top-k + weight_norm 单 kernel (nosync)
        pub fn moe_cuda_fused_route_topk_nosync(
            logits: *mut f32, exp_probs_b: *const f32,
            indices_out: *mut i32, weights_out: *mut f32,
            n_expert: i32, top_k: i32, w_scale: f32, use_norm: i32,
        ) -> i32;
        pub fn moe_cuda_axpy_nosync(
            x: *const f32, y: *mut f32, n: i32, alpha: f32,
        ) -> i32;
        pub fn moe_cuda_batched_axpy_nosync(
            x: *const f32, y: *mut f32, weights: *const f32, n: i32, n_experts: i32,
        ) -> i32;
        // Batch element-wise kernels for prefill
        pub fn moe_cuda_axpy_batch_nosync(
            x: *const f32, y: *mut f32, n: i32, alpha: f32, batch: i32,
        ) -> i32;
        pub fn moe_cuda_silu_mul_batch_nosync(
            gate: *mut f32, up: *const f32, n: i32, batch: i32,
        ) -> i32;
        pub fn moe_cuda_add_nosync(
            a: *const f32, b: *const f32, dst: *mut f32, n: i32,
        ) -> i32;
        pub fn moe_cuda_copy_nosync(
            src: *const f32, dst: *mut f32, n: i32,
        ) -> i32;
        pub fn moe_cuda_copy_nosync_offset(
            src: *const f32, dst: *mut f32, n: i32,
            src_byte_offset: i32, dst_byte_offset: i32,
        ) -> i32;
        // MLA Attention (nosync)
        pub fn moe_cuda_mla_attention_nosync(
            q_full: *const f32,
            kv_cache: *const f32,
            kqv: *mut f32,
            cache_len: i32,
            n_head: i32,
            q_dim: i32,
            kv_lora: i32,
            row_width: i32,
            kq_scale: f32,
        ) -> i32;
        // MLA Attention with byte offset into kv_cache (nosync)
        pub fn moe_cuda_mla_attention_nosync_offset(
            q_full: *const f32,
            kv_cache: *const f32,
            kqv: *mut f32,
            cache_len: i32,
            n_head: i32,
            q_dim: i32,
            kv_lora: i32,
            row_width: i32,
            kq_scale: f32,
            kv_cache_byte_offset: i32,
        ) -> i32;
        // Flash Attention MLA (batched online softmax, Q in smem, VKQ in regs)
        pub fn moe_cuda_flash_attn_mla_nosync_offset(
            q_full: *const f32,
            kv_cache: *const f32,
            kqv: *mut f32,
            cache_len: i32,
            n_head: i32,
            q_dim: i32,
            kv_lora: i32,
            row_width: i32,
            kq_scale: f32,
            kv_cache_byte_offset: i32,
        ) -> i32;
        // MLA Attention batch (prefill causal attention)
        pub fn moe_cuda_mla_attention_nosync_batch(
            q_full: *const f32,
            kv_cache: *const f32,
            kqv: *mut f32,
            cache_len: i32,
            batch: i32,
            n_head: i32,
            q_dim: i32,
            kv_lora: i32,
            row_width: i32,
            kq_scale: f32,
            kv_cache_byte_offset: i32,
        ) -> i32;
        // Q8_0 量化 (float32 → Q8_0)
        pub fn moe_cuda_quantize_q8_0(
            x: *const f32, q: *mut u8, n_blocks_q8: i32,
        ) -> i32;
        // Q4_K × Q8_0 DP4A 批量点积 (warp 并行版)
        pub fn moe_cuda_dot_q4k_q8_0_warp(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        // Q6_K × Q8_0 DP4A 批量点积 (warp 并行版)
        // 调用前需先用 moe_cuda_quantize_q8_0 将 x 量化为 Q8_0
        pub fn moe_cuda_dot_q6k_q8_0_warp(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        // P0-2: Q6_K × Q8_0 MMQ (16 行/block, 替代 warp kernel)
        // n_rows 必须是 16 的倍数, x_q8_scratch: [n_blocks * 8 * 34] bytes
        pub fn moe_cuda_dot_q6k_q8_0_mmq(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
            x_q8_scratch: *mut u8,
        ) -> i32;
        // Resident expert FFN with DP4A (Q4_K × Q8_0, nosync)
        pub fn moe_cuda_expert_ffn_q4k_resident_dp4a(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            down_dtype: i32, expert_idx: i32,
            n_expert_rows_gate: i32, n_expert_rows_down: i32,
            x_q8_scratch: *mut u8, act_q8_scratch: *mut u8,
        ) -> i32;
        // 批量专家 FFN with DP4A (4 专家并行, x 量化仅 1 次, nosync)
        pub fn moe_cuda_expert_ffn_q4k_resident_dp4a_batch(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y_buf: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            down_dtype: i32,
            expert_indices: *const i32, n_experts: i32,
            n_expert_rows_gate: i32, n_expert_rows_down: i32,
            x_q8_scratch: *mut u8, act_q8_scratch: *mut u8,
        ) -> i32;
        // 批量专家 FFN with DP4A (非居民 L1-L5, 指针数组版, nosync)
        pub fn moe_cuda_expert_ffn_q4k_dp4a_batch_ptrs(
            gate_ptrs: *const *const c_void,
            up_ptrs: *const *const c_void,
            down_ptrs: *const *const c_void,
            x: *const f32, y_buf: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            down_dtype: i32, n_experts: i32,
            x_q8_scratch: *mut u8, act_q8_scratch: *mut u8,
        ) -> i32;
        // Q8_1 量化 (float32 → Q8_1, 预计算 sum)
        // x: [n_blocks_q8 * 32] f32, q: [n_blocks_q8 * 36] bytes
        pub fn moe_cuda_quantize_q8_1(
            x: *const f32, q: *mut u8, n_blocks_q8: i32,
        ) -> i32;
        // 将标准 Q8_1 布局预变换为 block_q8_1_mmq 布局 (Tensor Core MMA 用)。
        pub fn moe_cuda_quantize_q8_1_mmq(
            x_q8: *const u8, q_mmq: *mut u8, n_blocks: i32,
        ) -> i32;
        // Q8_0 × Q8_1 Tensor Core MMA (sm_120+ Blackwell)
        // weight: Q8_0 [n_rows, n_blocks, 34], x_mmq: block_q8_1_mmq [n_cols, n_mmq_blocks, 144]
        // y: [n_rows, n_cols] f32 (row-major) when transpose_output=false,
        //    [n_cols, n_rows] f32 (row-major) when transpose_output=true.
        // n_rows % 16 == 0, n_blocks % 4 == 0, n_cols > 0.
        pub fn moe_cuda_dot_q8_0_q8_1_mma(
            weight: *const c_void, x_mmq: *const u8, y: *mut f32,
            n_rows: i32, n_cols: i32, n_blocks: i32, n_mmq_blocks: i32,
            transpose_output: bool,
        ) -> i32;
        // Q4_K × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
        // weight: Q4_K [n_rows, n_blocks, 144], x_mmq: block_q8_1_mmq [n_cols, n_mmq_blocks, 144]
        // y: [n_rows, n_cols] f32 (row-major) when transpose_output=false,
        //    [n_cols, n_rows] f32 (row-major) when transpose_output=true.
        // n_rows % 16 == 0, n_cols > 0.
        pub fn moe_cuda_dot_q4k_q8_1_mma(
            weight: *const c_void, x_mmq: *const u8, y: *mut f32,
            n_rows: i32, n_cols: i32, n_blocks: i32, n_mmq_blocks: i32,
            transpose_output: bool,
        ) -> i32;
        // Q5_K × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
        // weight: Q5_K [n_rows, n_blocks, 176], x_mmq: block_q8_1_mmq [n_cols, n_mmq_blocks, 144]
        // y: [n_rows, n_cols] f32 (row-major) when transpose_output=false,
        //    [n_cols, n_rows] f32 (row-major) when transpose_output=true.
        // n_rows % 16 == 0, n_cols > 0.
        pub fn moe_cuda_dot_q5k_q8_1_mma(
            weight: *const c_void, x_mmq: *const u8, y: *mut f32,
            n_rows: i32, n_cols: i32, n_blocks: i32, n_mmq_blocks: i32,
            transpose_output: bool,
        ) -> i32;
        // IQ3_XXS × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
        pub fn moe_cuda_dot_iq3xxs_q8_1_mma(
            weight: *const c_void, x_mmq: *const u8, y: *mut f32,
            n_rows: i32, n_cols: i32, n_blocks: i32, n_mmq_blocks: i32,
            transpose_output: bool,
        ) -> i32;
        // IQ4_XS × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
        pub fn moe_cuda_dot_iq4xs_q8_1_mma(
            weight: *const c_void, x_mmq: *const u8, y: *mut f32,
            n_rows: i32, n_cols: i32, n_blocks: i32, n_mmq_blocks: i32,
            transpose_output: bool,
        ) -> i32;
        // IQ3_S × Q8_1 Tensor Core MMA (sm_80+ Ampere/Blackwell)
        pub fn moe_cuda_dot_iq3s_q8_1_mma(
            weight: *const c_void, x_mmq: *const u8, y: *mut f32,
            n_rows: i32, n_cols: i32, n_blocks: i32, n_mmq_blocks: i32,
            transpose_output: bool,
        ) -> i32;
        // Q4_K × Q8_1 MMQ (attention 权重, 16 行/block, 内部量化 x)
        // 替代 moe_cuda_dot_q4k_q8_0_mmq, 使用 Q8_1 预计算 sum 优化
        // x_q8_scratch: [n_blocks * 8 * 36] bytes
        pub fn moe_cuda_dot_q4k_q8_1_mmq(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
            x_q8_scratch: *mut u8,
        ) -> i32;
        // Q4_K × Q8_1 MMVQ (单 token decode 专用, 1 行/block, 1 warp, DP4A)
        // 任意 n_rows 均可, 无 64 倍数限制; 相比 MMQ 有 16x 更多 block
        // x_q8_scratch: [n_blocks * 8 * 36] bytes
        pub fn moe_cuda_dot_q4k_q8_1_warp(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
            x_q8_scratch: *mut u8,
        ) -> i32;
        // Q5_K × Q8_1 MMQ (attention/shared expert 等单专家 Q5_K 权重, 16 行/block)
        // 使用 Q8_1 预计算 sum 优化 + DP4A
        // x_q8_scratch: [n_blocks * 8 * 36] bytes
        pub fn moe_cuda_dot_q5k_q8_1_mmq(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
            x_q8_scratch: *mut u8,
        ) -> i32;
        // Q5_K × Q8_1 MMVQ (单 token decode 专用, 1 行/block, 1 warp, DP4A)
        // 对标 llama.cpp mul_mat_vec_q: 任意 n_rows 均可, 无 16 倍数限制
        // x_q8_scratch: [n_blocks * 8 * 36] bytes
        pub fn moe_cuda_dot_q5k_q8_1_warp(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
            x_q8_scratch: *mut u8,
        ) -> i32;
        // Q4_K × Q8_1 MMQ batch (prefill 批量 matmul)
        // x: [batch, n_blocks*256] f32, y: [batch, n_rows] f32
        pub fn moe_cuda_dot_q4k_q8_1_mmq_batch(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
            x_q8_scratch: *mut u8, batch: i32,
        ) -> i32;
        // Q5_K × Q8_1 MMQ batch (prefill 批量 matmul)
        pub fn moe_cuda_dot_q5k_q8_1_mmq_batch(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
            x_q8_scratch: *mut u8, batch: i32,
        ) -> i32;
        // 批量专家 FFN with DP4A (Q4_K × Q8_1, 预计算 sum 优化版, nosync)
        // 替代 moe_cuda_expert_ffn_q4k_resident_dp4a_batch, 使用 Q8_1
        // x_q8_scratch: [n_blocks_x * 8 * 36] bytes
        // act_q8_scratch: [n_experts * n_blocks_down * 8 * 36] bytes
        pub fn moe_cuda_expert_ffn_q4k_q8_1_resident_dp4a_batch(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y_buf: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            down_dtype: i32,
            expert_indices: *const i32, n_experts: i32,
            n_expert_rows_gate: i32, n_expert_rows_down: i32,
            x_q8_scratch: *mut u8, act_q8_scratch: *mut u8,
        ) -> i32;
        // F16 × F32 矩阵-向量乘
        pub fn moe_cuda_matmul_f16(
            W: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_cols: i32,
        ) -> i32;
        // F32 × F32 矩阵-向量乘
        pub fn moe_cuda_matmul_f32(
            W: *const f32, x: *const f32, y: *mut f32,
            n_rows: i32, n_cols: i32,
        ) -> i32;
        // IQ 量化类型 warp 并行 dequant+dot 内核
        // 查找表（iq3xxs_grid, iq3s_grid, kvalues_iq4nl, ksigns_iq2xs, kmask_iq2xs）
        // 已通过 __constant__ 内存全局可见，无需额外参数传递。
        // IQ4_NL: 32 elem/block, 每 lane 1 元素
        pub fn moe_cuda_dot_iq4nl_batch_warp(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        // IQ4_XS: 256 elem/block, 每 lane 8 元素, 8 子块
        pub fn moe_cuda_dot_iq4xs_batch_warp(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        // IQ3_XXS: 256 elem/block, aux32+grid+signs
        pub fn moe_cuda_dot_iq3xxs_batch_warp(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        // IQ3_S: 256 elem/block, 9-bit grid 索引
        pub fn moe_cuda_dot_iq3s_batch_warp(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32,
        ) -> i32;
        // Multi-expert batch IQ 内核 (常驻 MoE 层批量化)
        //   expert_indices: [n_experts] i32 device array
        //   x_stride: 0=共享 x (gate/up), >0=per-expert x (down)
        //   y: [n_experts * n_rows_per_expert] f32 contiguous
        pub fn moe_cuda_dot_iq4nl_batch_warp_multi_expert(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_blocks: i32, n_rows_per_expert: i32,
            expert_indices: *const i32, n_experts: i32, x_stride: i32,
        ) -> i32;
        pub fn moe_cuda_dot_iq4xs_batch_warp_multi_expert(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_blocks: i32, n_rows_per_expert: i32,
            expert_indices: *const i32, n_experts: i32, x_stride: i32,
        ) -> i32;
        pub fn moe_cuda_dot_iq3xxs_batch_warp_multi_expert(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_blocks: i32, n_rows_per_expert: i32,
            expert_indices: *const i32, n_experts: i32, x_stride: i32,
        ) -> i32;
        pub fn moe_cuda_dot_iq3s_batch_warp_multi_expert(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_blocks: i32, n_rows_per_expert: i32,
            expert_indices: *const i32, n_experts: i32, x_stride: i32,
        ) -> i32;
        // 高效 IQ MMVQ MoE 内核 (decode 阶段, 单 warp/row, DP4A)
        // x_q8: Q8_1 量化后的输入, x_q8_stride_blocks: Q8_1 block stride (0=共享)
        pub fn moe_cuda_mmvq_iq3xxs_moe(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
        ) -> i32;
        // IQ3_XXS MMVQ fused gate+up+SiLU (decode 阶段, DP4A)
        pub fn moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu(
            gate_w: *const c_void, up_w: *const c_void,
            x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
        ) -> i32;
        // IQ3_XXS MMVQ fused down + weighted-sum (decode 阶段, DP4A)
        pub fn moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum(
            down_w: *const c_void,
            x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
            expert_weights: *const f32,
        ) -> i32;
        // IQ3_XXS 权重预展开为 Q8_0-like MMQ 布局
        pub fn moe_cuda_transform_iq3xxs_to_mmq(
            src: *const c_void, dst: *mut c_void, n_blocks: i32,
        ) -> i32;
        // 展开后 IQ3_XXS 通用单矩阵 MMVQ
        pub fn moe_cuda_mmvq_iq3xxs_mmq(
            weight_mmq: *const c_void, x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
        ) -> i32;
        // 展开后 IQ3_XXS MoE gate+up fused MMVQ
        pub fn moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mmq(
            gate_w_mmq: *const c_void, up_w_mmq: *const c_void,
            x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
        ) -> i32;
        // 展开后 IQ3_XXS MoE down + weighted-sum MMVQ
        pub fn moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_mmq(
            down_w_mmq: *const c_void,
            x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
            expert_weights: *const f32,
        ) -> i32;
        // 展开后 IQ3_XXS MoE gate+up fused MMVQ (2 warps/row)
        pub fn moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_2w(
            gate_w_mmq: *const c_void, up_w_mmq: *const c_void,
            x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
        ) -> i32;
        // 展开后 IQ3_XXS MoE down + weighted-sum MMVQ (2 warps/row)
        pub fn moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_2w(
            down_w_mmq: *const c_void,
            x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
            expert_weights: *const f32,
        ) -> i32;
        // 展开后 IQ3_XXS 通用单矩阵 MMVQ MMA (Tensor Core)
        pub fn moe_cuda_mmvq_iq3xxs_mmq_mma(
            weight_mmq: *const c_void, x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
        ) -> i32;
        // 展开后 IQ3_XXS MoE gate+up fused MMVQ MMA (Tensor Core)
        pub fn moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mma(
            gate_w_mmq: *const c_void, up_w_mmq: *const c_void,
            x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
        ) -> i32;
        // IQ3_S MMVQ MoE (decode 阶段, DP4A)
        pub fn moe_cuda_mmvq_iq3s_moe(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
        ) -> i32;
        // IQ3_S MMVQ fused gate+up+SiLU (decode 阶段, DP4A)
        pub fn moe_cuda_mmvq_iq3s_moe_fused_gate_up_silu(
            gate_w: *const c_void, up_w: *const c_void,
            x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_q8_stride_blocks: i32,
        ) -> i32;
        // IQ4_XS MMVQ MoE 内核 (decode 阶段, 单 warp/row)
        pub fn moe_cuda_mmvq_iq4xs_moe(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_stride: i32,
        ) -> i32;
        // IQ4_XS MMVQ fused gate+up+SiLU (decode 阶段)
        pub fn moe_cuda_mmvq_iq4xs_moe_fused_gate_up_silu(
            gate_w: *const c_void, up_w: *const c_void,
            x: *const f32, y: *mut f32,
            n_blocks: i32, n_rows: i32,
            expert_indices: *const i32, n_experts: i32, x_stride: i32,
        ) -> i32;
        // 通用单矩阵 IQ MMVQ（decode 单 token 路径，无 expert 维度）
        pub fn moe_cuda_mmvq_iq3xxs(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
        ) -> i32;
        pub fn moe_cuda_mmvq_iq3s(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
        ) -> i32;
        pub fn moe_cuda_mmvq_iq4xs(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_blocks: i32, n_rows: i32,
        ) -> i32;
        // IQ4_XS × Q8_1 MMVQ (decode 单 token, 对标 llama.cpp mul_mat_vec_q small_k)
        //   4 warps/block × 4 rows/block (1 warp/row), DP4A
        //   x_q8: Q8_1 量化 buffer [n_blocks * 8 * 36] bytes (由调用者预量化)
        pub fn moe_cuda_mmvq_iq4xs_q8_1(
            weight: *const c_void, x_q8: *const u8, y: *mut f32,
            n_blocks: i32, n_rows: i32,
        ) -> i32;
        // Batched SiLU * up (in-place on gate): gate[e*n+i] = silu(gate[e*n+i]) * up[e*n+i]
        // gate/up 均为 [n_experts * n] 连续布局
        pub fn moe_cuda_silu_mul_inplace_batch(
            gate: *mut f32, up: *const f32, n: i32, n_experts: i32,
        ) -> i32;
        // 批量专家 IQ FFN with MMQ(DP4A) — 大批次高性能计算内核
        //   16 行/block × 32 线程/行, shared x_q8_1, DP4A 整数点积
        //   融合 gate+up+SiLU, Nosync
        //   gate_iq_dtype/down_iq_dtype: 0=IQ3_XXS, 1=IQ3_S, 2=IQ4_XS
        pub fn moe_cuda_expert_ffn_iq_q8_1_mmq_batch(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y_buf: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            gate_iq_dtype: i32, down_iq_dtype: i32,
            expert_indices: *const i32, n_experts: i32,
            x_q8_scratch: *mut u8, act_q8_scratch: *mut u8,
        ) -> i32;
        // P0-Mixed: 共享专家 mixed-dtype fused FFN (IQ gate + 非 IQ down)
        //   替代 3-launch fallback 路径, 融合 gate+up+SiLU 为 1 kernel。
        //   gate_iq_dtype: 0=IQ3_XXS, 1=IQ3_S, 2=IQ4_XS, 3=IQ4_NL
        //   down_dtype:    0=Q4_K(Q8_1), 1=Q5_K(Q8_1), 2=Q6_K(Q8_0), 3=Q8_0(Q8_0)
        //   n_experts 必须 = 1
        pub fn moe_cuda_expert_ffn_mixed_q8_1(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y_buf: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            gate_iq_dtype: i32, down_dtype: i32,
            expert_indices: *const i32, n_experts: i32,
            x_q8_scratch: *mut u8, act_q8_scratch: *mut u8,
        ) -> i32;
        // MoE FFN MMA Tensor Core batch (decode 路径, 对标 llama-cli mul_mat_q)
        //   32 threads/block, m16n8k32 MMA, blockIdx.y=expert
        pub fn moe_cuda_expert_ffn_iq_mma_moe_batch(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y_buf: *mut f32, scratch: *mut f32,
            n_ff_exp: i32, n_embd: i32, n_blocks_x: i32, n_blocks_down: i32,
            gate_iq_dtype: i32, down_iq_dtype: i32,
            expert_indices: *const i32, n_experts: i32,
            x_q8_scratch: *mut u8, x_mmq_scratch: *mut u8,
            act_q8_scratch: *mut u8, act_mmq_scratch: *mut u8,
        ) -> i32;
        // MoE FFN 融合 kernel (P0 优化): quantize x → fused gate+up+SiLU →
        // quantize act → down MMQ → weighted y。
        pub fn moe_cuda_expert_ffn_iq_fused(
            gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
            x: *const f32, y: *mut f32,
            n_ff_exp: i32, n_embd: i32,
            n_blocks_gate: i32, n_blocks_down: i32,
            gate_iq_dtype: i32, down_iq_dtype: i32,
            expert_indices: *const i32, n_experts: i32,
            expert_weights: *const f32,
            x_q8_scratch: *mut u8,
            act_q8_scratch: *mut u8,
            scratch: *mut f32,
            y_buf: *mut f32,
        ) -> i32;
        // 通用 IQ × Q8_1 MMQ 点积 (单 2D 权重矩阵)
        // iq_dtype: 0=IQ3XXS, 1=IQ3S, 2=IQ4XS. n_rows 必须是 16 的倍数.
        pub fn moe_cuda_dot_iq_q8_1_mmq(
            weight: *const c_void, x_q8_1: *const u8, y: *mut f32,
            n_rows: i32, n_blocks: i32, iq_dtype: i32,
        ) -> i32;
        // IQ4_NL × Q8_1 MMQ (attention q_a/kv_a matmul 专用, 内部量化 x)
        // n_rows 必须是 16 的倍数.
        pub fn moe_cuda_dot_iq4nl_q8_1_mmq(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32, x_q8_scratch: *mut u8,
        ) -> i32;
        // Q8_0 × Q8_0 MMQ (attention wo 投影等 2D 权重, 内部量化 x)
        // n_rows 必须是 16 的倍数.
        pub fn moe_cuda_dot_q8_0_q8_0_mmq(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32, x_q8_scratch: *mut u8,
        ) -> i32;
        // 通用 IQ × Q8_1 MMQ batch (prefill 批量 matmul, 内部量化 x)
        // iq_dtype: 0=IQ3XXS, 1=IQ3S, 2=IQ4XS.
        pub fn moe_cuda_dot_iq_q8_1_mmq_batch(
            weight: *const c_void, x: *const f32, y: *mut f32,
            n_rows: i32, n_blocks: i32, iq_dtype: i32,
            x_q8_scratch: *mut u8, batch: i32,
        ) -> i32;

        // CUDA Graph 捕获/重放
        pub fn moe_cuda_graph_begin_capture(out: *mut *mut c_void) -> i32;
        pub fn moe_cuda_graph_end_capture(out: *mut *mut c_void) -> i32;
        pub fn moe_cuda_graph_launch(reg: *mut c_void) -> i32;
        pub fn moe_cuda_graph_destroy(reg: *mut c_void) -> i32;
        pub fn moe_cuda_graph_update_int(reg: *mut c_void, key: i32, value: i32) -> i32;
        pub fn moe_cuda_graph_update_float(reg: *mut c_void, key: i32, value: f32) -> i32;
        pub fn moe_cuda_graph_update_int_indexed(reg: *mut c_void, key: i32, index: i32, value: i32) -> i32;

        // KV cache 写入包装（async D2D copy），内部注册动态 dst offset。
        pub fn moe_cuda_kv_cache_write_nosync(
            dst: *mut f32, src: *const f32, n: i32, dst_byte_offset: i32,
        ) -> i32;

        // MoE MMVQ down matmul (对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2>):
        //   * block (warp_size=32, n_experts), grid (n_embd/2, 1)
        //   * 每个 warp 通过 expert_indices 索引自己的 expert 权重
        //   * warp 内 reduce, 无 shared memory
        //   * 加权求和在 kernel 内部完成
        // y 需调用方预清零; scratch 需 [n_embd * n_experts] float
        pub fn moe_cuda_mmvq_moe_iq3xxs(
            vx: *const c_void, vy: *const c_void,
            expert_indices: *const i32, expert_weights: *const f32,
            y: *mut f32, scratch: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // Down kernel v2: 4-warp 协作, grid.y 并行 expert (对标 v7 gate+up)
        pub fn moe_cuda_mmvq_moe_iq3xxs_v2(
            vx: *const c_void, vy: *const c_void,
            expert_indices: *const i32, expert_weights: *const f32,
            y: *mut f32, scratch: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // Down kernel v3: 完全对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2>
        //   * 写回布局 per-token 连续 (vs v1: per-expert 跳, stride=24B 非合并)
        //   * weighted_sum_v3 读 per-token 连续
        //   * scratch 布局: [n_experts * n_embd] float (vs v1: [n_embd * n_experts])
        pub fn moe_cuda_mmvq_moe_iq3xxs_v3(
            vx: *const c_void, vy: *const c_void,
            expert_indices: *const i32, expert_weights: *const f32,
            y: *mut f32, scratch: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // Down kernel v3: IQ3_S / IQ4_XS 通用模板版 (与 IQ3_XXS v3 同布局, 仅 vec_dot 不同)
        //   * 写回 per-token 连续, scratch 布局 [n_experts * n_embd] float
        //   * 用于 P0 模板 down 路径 (异 IQ dtype 场景)
        pub fn moe_cuda_mmvq_moe_iq3s_v3(
            vx: *const c_void, vy: *const c_void,
            expert_indices: *const i32, expert_weights: *const f32,
            y: *mut f32, scratch: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;
        pub fn moe_cuda_mmvq_moe_iq4xs_v3(
            vx: *const c_void, vy: *const c_void,
            expert_indices: *const i32, expert_weights: *const f32,
            y: *mut f32, scratch: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P0-A: IQ3_S / IQ4_XS MMVQ down matmul (通用模板版, 无 atomic)
        pub fn moe_cuda_mmvq_moe_iq3s(
            vx: *const c_void, vy: *const c_void,
            expert_indices: *const i32, expert_weights: *const f32,
            y: *mut f32, scratch: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;
        pub fn moe_cuda_mmvq_moe_iq4xs(
            vx: *const c_void, vy: *const c_void,
            expert_indices: *const i32, expert_weights: *const f32,
            y: *mut f32, scratch: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P0-B: fused gate+up+SiLU MMVQ (通用模板版, 1 launch 一次处理所有 expert)
        //   vgate/vup: [n_experts_total, n_rows, n_blocks, block_bytes]
        //   vy: 共享 Q8_1 输入 [n_blocks*8, 36] bytes
        //   dst: [n_rows * n_experts] per-expert act 输出
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_iq3s(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_iq4xs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P0-B v2: IQ3_XXS fused gate+up+SiLU with sub-block level gate/up dot fusion
        //   共享 Q8_1 reads (u0/u1) between gate and up __dp4a
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v2_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P0-B v3: IQ3_XXS fused gate+up+SiLU — 4 rows per block + Q8 shared memory
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v3_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P1-C v4: IQ3_XXS fused gate+up+SiLU — 1 row per block, 无 smem, 极致并发
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v4_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P1-D v5: IQ3_XXS fused gate+up+SiLU — 2 row/block, smem Q8_1 共享, cp.async 预取
        //   256 thread/block, 8 warp 共享同一 token Q8_1 (1× gmem 读 + 8× smem 读)
        //   消除 v4 的 4× Q8_1 冗余 gmem 读
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v5_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P3.3 v6: IQ3_XXS fused gate+up+SiLU — multi-warp 架构, 对标 llama.cpp mul_mat_vec_q<type,1,true>
        //   block=(32,4)=128 thread, 4 warp 协作算同一行, expert 并行走 grid.y
        //   cross-warp smem reduce + SiLU(gate)*up 写回
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v6_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P3.4 v7: TRUE 4-warp 协作 — 1:1 对标 llama.cpp mul_mat_vec_q<IQ3_XXS,1,true,true>
        //   block=(32,4)=128 thread, 4 warp 协作, rows_per_block=4 (small_k)
        //   blocks_per_iter=16, 1 轮覆盖 8 blocks (50% 活跃, 1 轮 vs v4 的 2 轮)
        //   cross-warp smem reduce + expert 并行走 grid.y
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v7_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P3.7 v8: TRUE 1:1 对标 llama.cpp mul_mat_vec_q<IQ3_XXS,ncols_dst=top_k,has_fusion,true>
        //   block.y = ncols_dst = top_k=4 (4 warp 各处理 1 expert)
        //   共享 y 读 (4 expert 共用同一份 y block)
        // 预期: v4 122μs → v8 30-50μs (对标 llama-cli ~38μs)
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v8_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P3.11 v9: 1:1 对标 llama.cpp mul_mat_vec_q<IQ3_XXS,ncols_dst=1,has_fusion=true,small_k=false>
        //   block=(32,4)=128 thread, 4 warp 协作算 1 行
        //   rows_per_block=1 (small_k=false), grid.x = n_rows
        //   expert 并行走 grid.y, ncols_dst=n_experts, row-major 输出
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v9_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P3.12 v10: v9 + PDL (Programmatic Dependent Launch) 1:1 移植 llama.cpp
        //   nsys 实测 llama-cli IQ3_XXS gate+up = 40.1μs/call (PDL 节省 ~80μs launch overhead)
        //   sm_90+ (Hopper) 起支持, sm_120 (Blackwell) 完整支持
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v10_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P3.9 2W gate+up: 2-warp 协作 1 expert (vs template 1-warp 2 iter)
        //   block = (32, 8) = 256 thread, blocks_per_iter = 16
        // 预期: IQ3_S/IQ4_XS template 129/126μs → 2W 60-80μs
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3s(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq4xs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;
        // P3.9 2W gate+up IQ3_XXS: 同 2W 模板, 解决 v8 的 50% 线程空闲.
        //   v8 blocks_per_iter=16 > blocks_per_row_x=8 (warps 2,3 idle)
        //   2W blocks_per_iter=8 = blocks_per_row_x → 1 iter 100% 利用
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P0 v11: 2 rows/block + experts走block.y + smem Q8_1
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v11_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P0 v12: 2 warps/row, blocks_per_iter=8=blocks_per_row (对标 llama.cpp)
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_v12_iq3xxs(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P1: Fused q_a + kv_a attention matmul (IQ4_NL, float x direct)
        pub fn moe_cuda_fused_attn_q_a_kv_a_iq4nl(
            w_q_a: *const c_void, w_kv_a: *const c_void,
            x: *const f32,
            y_q_a: *mut f32, y_kv_a: *mut f32,
            nrows_q_a: i32, nrows_kv_a: i32,
            n_blocks: i32,
        ) -> i32;

        // IQ2_S MoE gate+up and down
        pub fn moe_cuda_mmvq_moe_fused_gate_up_silu_iq2s(
            vgate: *const c_void, vup: *const c_void, vy: *const c_void,
            expert_indices: *const i32,
            dst: *mut f32,
            n_cols_x: i32, n_rows: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;
        pub fn moe_cuda_mmvq_moe_iq2s(
            vx: *const c_void, vy: *const c_void,
            expert_indices: *const i32, expert_weights: *const f32,
            y: *mut f32, scratch: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // P3.10: Down MoE 2-warp 协作 kernel
        pub fn moe_cuda_mmvq_moe_2w_iq4xs(
            vx: *const c_void, vy: *const c_void, expert_indices: *const i32,
            dst_per_expert: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;
        pub fn moe_cuda_mmvq_moe_2w_iq3s(
            vx: *const c_void, vy: *const c_void, expert_indices: *const i32,
            dst_per_expert: *mut f32,
            n_embd: i32, n_ff: i32, n_blocks: i32, n_experts: i32,
        ) -> i32;

        // GPU 采样: argmax (greedy 解码)
        pub fn moe_cuda_argmax_f32(
            logits: *const f32, out: *mut u32, n: i32,
        ) -> i32;

        // GPU 采样: full pipeline (top-k/top-p/min-p/temp/dist + MT19937 RNG)
        // rng_state: [625] u32 (state[624] + index[1])
        pub fn moe_cuda_sample_token(
            logits: *mut f32, rng_state: *mut u32, token_out: *mut u32,
            vocab_size: i32, temp: f32, top_k: i32, top_p: f32, min_p: f32,
        ) -> i32;

        // v2 采样: 过滤候选集 + 小集合迭代 top-k (888μs → ~50μs)
        pub fn moe_cuda_sample_token_v2(
            logits: *mut f32, rng_state: *mut u32, token_out: *mut u32,
            vocab_size: i32, temp: f32, top_k: i32, top_p: f32, min_p: f32,
        ) -> i32;
    }
}

#[cfg(not(cpu_only))]
mod rt {
    use std::ffi::c_void;
    extern "C" {
        pub fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        pub fn cudaFree(ptr: *mut c_void) -> i32;
        pub fn cudaMemcpy(
            dst: *mut c_void, src: *const c_void, count: usize, kind: i32,
        ) -> i32;
        pub fn cudaMemcpyAsync(
            dst: *mut c_void, src: *const c_void, count: usize, kind: i32, stream: usize,
        ) -> i32;
        pub fn cudaMemsetAsync(ptr: *mut c_void, value: i32, count: usize, stream: usize) -> i32;
        pub fn cudaSetDevice(device: i32) -> i32;
        pub fn cudaDeviceSynchronize() -> i32;
        pub fn moe_cuda_current_stream() -> *mut c_void;
        pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    }
    pub const MEMCPY_HOST_TO_DEVICE: i32 = 1;
    pub const MEMCPY_DEVICE_TO_HOST: i32 = 2;
    pub const MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

    /// 返回当前 CUDA 流句柄（由 cuda/moe_kernels.cu 中的 g_moe_cuda_stream 维护）。
    /// 用于异步内存操作与 kernel launch 使用同一 stream，确保 CUDA Graph 捕获时
    /// 所有工作都提交到 capture stream。
    pub fn current_stream() -> usize {
        unsafe { moe_cuda_current_stream() as usize }
    }
}

#[derive(Error, Debug)]
pub enum CudaError {
    #[error("CUDA not available in this build (cpu_only)")]
    NotAvailable,
    #[error("CUDA runtime error: {0}")]
    Runtime(i32),
    #[error("{0}")]
    Other(String),
}

/// CUDA 设备句柄。持有 GPU 上下文。
pub struct CudaDevice {
    pub device_id: i32,
    pub name: String,
    pub total_memory_mb: u64,
}

impl CudaDevice {
    pub fn new(device_id: i32) -> Result<Self, CudaError> {
        #[cfg(cpu_only)]
        {
            return Err(CudaError::NotAvailable);
        }
        #[cfg(not(cpu_only))]
        {
            unsafe {
                let err = rt::cudaSetDevice(device_id);
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            // 查询实际显存（包含 CUDA 上下文已占用部分）
            let (total_mb, _free_mb) = Self::query_memory().unwrap_or((16311, 0));
            Ok(Self {
                device_id,
                name: "RTX 5060 Ti".into(),
                total_memory_mb: total_mb,
            })
        }
    }

    /// 查询当前设备的显存信息，返回 (total_mb, free_mb)。
    /// 使用 cudaMemGetInfo 获取实际可用显存，已扣除 CUDA 上下文开销。
    pub fn query_memory() -> Result<(u64, u64), CudaError> {
        #[cfg(cpu_only)]
        {
            Err(CudaError::NotAvailable)
        }
        #[cfg(not(cpu_only))]
        {
            let mut free: usize = 0;
            let mut total: usize = 0;
            unsafe {
                let err = rt::cudaMemGetInfo(&mut free, &mut total);
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            Ok((total as u64 / 1024 / 1024, free as u64 / 1024 / 1024))
        }
    }

    /// 查询当前空闲显存（MB）。
    pub fn free_memory_mb(&self) -> Result<u64, CudaError> {
        let (_, free) = Self::query_memory()?;
        Ok(free)
    }

    pub fn available() -> bool {
        !cfg!(cpu_only)
    }
}

/// GPU 显存缓冲区。
pub struct CudaBuffer {
    ptr: *mut c_void,
    size: usize,
}

impl CudaBuffer {
    /// 分配 GPU 显存。
    pub fn alloc(size: usize) -> Result<Self, CudaError> {
        #[cfg(cpu_only)]
        { Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            unsafe {
                let err = rt::cudaMalloc(&mut ptr, size);
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            Ok(Self { ptr, size })
        }
    }

    /// 从主机内存拷贝到 GPU。
    pub fn copy_from_host(&self, src: &[u8]) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            assert!(src.len() <= self.size);
            unsafe {
                let err = rt::cudaMemcpy(
                    self.ptr, src.as_ptr() as *const c_void, src.len(),
                    rt::MEMCPY_HOST_TO_DEVICE,
                );
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            Ok(())
        }
    }

    /// 从主机内存异步拷贝到 GPU（使用当前 stream，不阻塞 CPU）。
    /// 调用后需 cudaDeviceSynchronize 确保传输完成。
    pub fn copy_from_host_async(&self, src: &[u8]) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            assert!(src.len() <= self.size);
            unsafe {
                let err = rt::cudaMemcpyAsync(
                    self.ptr, src.as_ptr() as *const c_void, src.len(),
                    rt::MEMCPY_HOST_TO_DEVICE, rt::current_stream(),
                );
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            Ok(())
        }
    }

    /// 从主机内存异步拷贝到 GPU 指定偏移（用于批量化上传多个权重到同一缓冲区）。
    pub fn copy_from_host_async_offset(&self, src: &[u8], byte_offset: usize) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            assert!(byte_offset + src.len() <= self.size);
            unsafe {
                let dst = (self.ptr as *mut u8).add(byte_offset) as *mut c_void;
                let err = rt::cudaMemcpyAsync(
                    dst, src.as_ptr() as *const c_void, src.len(),
                    rt::MEMCPY_HOST_TO_DEVICE, rt::current_stream(),
                );
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            Ok(())
        }
    }

    /// 从 GPU 拷贝到主机内存。
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            assert!(dst.len() <= self.size);
            unsafe {
                let err = rt::cudaMemcpy(
                    dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len(),
                    rt::MEMCPY_DEVICE_TO_HOST,
                );
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            Ok(())
        }
    }

    /// 从 GPU 带偏移拷贝到主机内存。
    pub fn copy_to_host_offset(
        &self,
        dst: &mut [u8],
        src_offset: usize,  // 字节偏移
    ) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { let _ = (dst, src_offset); Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            assert!(src_offset + dst.len() <= self.size);
            unsafe {
                let err = rt::cudaMemcpy(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr.add(src_offset),
                    dst.len(),
                    rt::MEMCPY_DEVICE_TO_HOST,
                );
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            Ok(())
        }
    }

    /// GPU 内部带偏移拷贝：从 src 的 src_offset 拷贝 n_bytes 到 self 的 dst_offset。
    pub fn copy_from_device_offset(
        &self,
        src: &CudaBuffer,
        src_offset: usize,  // 字节偏移
        dst_offset: usize,  // 字节偏移
        n_bytes: usize,
    ) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            assert!(src_offset + n_bytes <= src.size);
            assert!(dst_offset + n_bytes <= self.size);
            unsafe {
                let err = rt::cudaMemcpy(
                    self.ptr.add(dst_offset),
                    src.ptr.add(src_offset),
                    n_bytes,
                    rt::MEMCPY_DEVICE_TO_DEVICE,
                );
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            Ok(())
        }
    }

    /// 从主机内存带偏移拷贝到 GPU：将 src 写入 self 的 dst_offset 位置。
    pub fn copy_from_host_offset(
        &self,
        src: &[u8],
        dst_offset: usize,
    ) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            assert!(dst_offset + src.len() <= self.size);
            unsafe {
                let err = rt::cudaMemcpy(
                    self.ptr.add(dst_offset),
                    src.as_ptr() as *const c_void,
                    src.len(),
                    rt::MEMCPY_HOST_TO_DEVICE,
                );
                if err != 0 {
                    return Err(CudaError::Runtime(err));
                }
            }
            Ok(())
        }
    }

    pub fn ptr(&self) -> *mut c_void { self.ptr }
    pub fn size(&self) -> usize { self.size }

    /// 将整个缓冲区清零（device 端，无需 H2D 传输）。
    pub fn fill_zero(&self) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            unsafe {
                let err = rt::cudaMemsetAsync(self.ptr, 0, self.size, rt::current_stream());
                if err != 0 { return Err(CudaError::Runtime(err)); }
            }
            Ok(())
        }
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        #[cfg(not(cpu_only))]
        {
            if !self.ptr.is_null() {
                unsafe { rt::cudaFree(self.ptr); }
            }
        }
    }
}

/// GPU 量化权重类型（与 moe::GgufDType 对应，避免循环依赖）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuDType {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    // IQ 量化类型（基于网格/码本查找表）
    IQ3XXS,
    IQ3S,
    IQ4NL,
    IQ4XS,
    IQ2S,
}

/// IQ3_XXS 原始块大小与展开后 MMQ 块大小（字节）。
const QK8_1_BLOCK_BYTES: usize = 36;
const IQ3_XXS_MMQ_BLOCK_BYTES: usize = 288;

/// GPU 上的量化权重 + 对应的批量点积计算。
/// 权重一次性上传到 GPU，每次推理只传 x 向量。
pub struct GpuQuantWeight {
    buffer: CudaBuffer,
    n_rows: usize,
    n_blocks: usize,
    dtype: GpuDType,
    /// head 数量（2D 权重为 1，3D 权重为 n_head）
    n_head: usize,
    /// IQ3_XXS 预展开为 MMQ 布局后的权重缓冲（可选，decode 阶段优先使用）。
    /// 展开后 block 大小为 288B，可直接用 DP4A 计算，避免运行时 grid/sign 查表。
    mmq_buffer: Option<CudaBuffer>,
    /// 预展开后的 block 数量（通常等于原始 n_blocks * n_head）。
    mmq_n_blocks: usize,
}

impl GpuQuantWeight {
    /// 从主机量化数据创建 GPU 权重。
    /// data: [n_rows, n_blocks, block_bytes] 量化数据
    pub fn new(data: &[u8], n_rows: usize, n_blocks: usize, dtype: GpuDType) -> Result<Self, CudaError> {
        #[cfg(cpu_only)]
        {
            let _ = (data, n_rows, n_blocks, dtype);
            return Err(CudaError::NotAvailable);
        }
        #[cfg(not(cpu_only))]
        {
            let b = CudaBuffer::alloc(data.len())?;
            b.copy_from_host(data)?;
            Ok(Self { buffer: b, n_rows, n_blocks, dtype, n_head: 1, mmq_buffer: None, mmq_n_blocks: 0 })
        }
    }

    /// 从主机量化数据创建 3D GPU 权重（多 head）。
    /// data: [n_head, n_rows, n_blocks, block_bytes] 量化数据
    pub fn new_3d(data: &[u8], n_head: usize, n_rows: usize, n_blocks: usize, dtype: GpuDType) -> Result<Self, CudaError> {
        #[cfg(cpu_only)]
        {
            let _ = (data, n_head, n_rows, n_blocks, dtype);
            return Err(CudaError::NotAvailable);
        }
        #[cfg(not(cpu_only))]
        {
            let b = CudaBuffer::alloc(data.len())?;
            b.copy_from_host(data)?;
            Ok(Self { buffer: b, n_rows, n_blocks, dtype, n_head, mmq_buffer: None, mmq_n_blocks: 0 })
        }
    }

    /// 将 IQ3_XXS 原始权重预展开为 MMQ 布局（288B/block）。
    /// 展开后权重保留在 `mmq_buffer` 中，供 decode 阶段 MMVQ kernel 使用。
    /// 若显存不足，返回错误，调用者可回退到原始权重路径。
    pub fn transform_iq3xxs_to_mmq(&mut self) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { return Err(CudaError::NotAvailable); }
        #[cfg(not(cpu_only))]
        {
            if self.dtype != GpuDType::IQ3XXS {
                return Err(CudaError::Other("transform_iq3xxs_to_mmq only supports IQ3XXS".to_string()));
            }
            let total_blocks = self.n_head * self.n_rows * self.n_blocks;
            let mmq_size = total_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;
            let mmq_buffer = CudaBuffer::alloc(mmq_size)?;
            transform_iq3xxs_to_mmq(&self.buffer, &mmq_buffer, total_blocks)?;
            self.mmq_buffer = Some(mmq_buffer);
            self.mmq_n_blocks = total_blocks;
            Ok(())
        }
    }

    /// 返回预展开后的 MMQ 权重缓冲（若已展开）。
    pub fn mmq_buffer(&self) -> Option<&CudaBuffer> {
        self.mmq_buffer.as_ref()
    }

    /// 返回预展开后的 block 数量。
    pub fn mmq_n_blocks(&self) -> usize {
        self.mmq_n_blocks
    }

    /// 返回是否已完成 IQ3_XXS MMQ 预展开。
    pub fn has_mmq_buffer(&self) -> bool {
        self.mmq_buffer.is_some()
    }

    /// 批量点积：y[i] = dot(weight_row[i], x)
    /// x: [n_blocks * block_elements] f32, y: [n_rows] f32
    /// 使用外部预分配的 GPU 缓冲区避免重复 malloc/free。
    pub fn dot_batch_with_bufs(
        &self,
        x: &[f32],
        y: &mut [f32],
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { let _ = (x_buf, y_buf); Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            // 上传 x 到预分配缓冲区
            let x_bytes = x.len() * 4;
            unsafe {
                let err = rt::cudaMemcpy(
                    x_buf.ptr(), x.as_ptr() as *const c_void, x_bytes,
                    rt::MEMCPY_HOST_TO_DEVICE,
                );
                if err != 0 { return Err(CudaError::Runtime(err)); }
            }

            self.launch_sync_download(x_buf, y_buf, y)
        }
    }

    /// 批量点积（跳过 x 上传）：x 已在 x_buf 中。
    /// 用于同一 x 的连续 matmul（如 MoE 专家的 gate + up）。
    pub fn dot_batch_no_x_upload(
        &self,
        y: &mut [f32],
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { let _ = (x_buf, y_buf); Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            self.launch_sync_download(x_buf, y_buf, y)
        }
    }

    /// 启动内核（不同步、不下载）。用于批量启动多个 kernel 后统一 sync。
    #[cfg(not(cpu_only))]
    pub fn launch_kernel(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        self.launch_kernel_with_x_offset(x_buf, 0, y_buf)
    }

    /// 启动内核，x 输入带字节偏移（消除 D2D 拷贝）。
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_with_x_offset(
        &self,
        x_buf: &CudaBuffer,
        x_byte_offset: usize,
        y_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        let weight_ptr = self.buffer.ptr();
        let x_ptr = unsafe { (x_buf.ptr() as *const u8).add(x_byte_offset) as *const f32 };
        let y_ptr = y_buf.ptr() as *mut f32;
        let err = match self.dtype {
            GpuDType::Q6K => unsafe {
                ffi::moe_cuda_dot_q6k_batch(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::Q4K => unsafe {
                ffi::moe_cuda_dot_q4k_batch(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::Q5K => unsafe {
                ffi::moe_cuda_dot_q5k_batch(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::Q8_0 => unsafe {
                ffi::moe_cuda_dot_q8_0_batch(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            // IQ 类型回退到 warp 内核（查找表 + warp 归约）
            GpuDType::IQ3XXS | GpuDType::IQ3S
            | GpuDType::IQ4NL | GpuDType::IQ4XS => {
                return self.launch_kernel_warp_with_x_offset(x_buf, x_byte_offset, y_buf);
            }
            // IQ2S: 仅 MoE 批量路径支持 (mmvq_moe_iq2s)，per-row warp kernel 未实现
            GpuDType::IQ2S => return Err(CudaError::NotAvailable),
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 warp 并行内核（不同步、不下载）。
    /// 对 Q4_K/Q5_K/Q6_K 使用优化的 warp 版内核（每个 weight block 用 1 个 warp）；
    /// 其他 dtype 回退到普通 launch_kernel_with_x_offset。
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_warp(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        self.launch_kernel_warp_with_x_offset(x_buf, 0, y_buf)
    }

    /// 启动 warp 并行内核，x 输入带字节偏移。
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_warp_with_x_offset(
        &self,
        x_buf: &CudaBuffer,
        x_byte_offset: usize,
        y_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        let weight_ptr = self.buffer.ptr();
        let x_ptr = unsafe { (x_buf.ptr() as *const u8).add(x_byte_offset) as *const f32 };
        let y_ptr = y_buf.ptr() as *mut f32;
        let err = match self.dtype {
            GpuDType::Q4K => unsafe {
                ffi::moe_cuda_dot_q4k_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::Q5K => unsafe {
                ffi::moe_cuda_dot_q5k_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::Q6K => unsafe {
                ffi::moe_cuda_dot_q6k_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            // IQ 量化类型：基于网格/码本查找表的 warp 并行 dequant+dot 内核。
            // 查找表已驻留 __constant__ 内存，kernel 内部直接查表反量化并归约点积。
            GpuDType::IQ4NL => unsafe {
                ffi::moe_cuda_dot_iq4nl_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::IQ4XS => unsafe {
                ffi::moe_cuda_dot_iq4xs_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            // IQ 量化类型：基于网格/码本查找表的 warp 并行 dequant+dot 内核。
            GpuDType::IQ3XXS => unsafe {
                ffi::moe_cuda_dot_iq3xxs_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::IQ3S => unsafe {
                ffi::moe_cuda_dot_iq3s_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            // Q8_0 等其他 dtype 回退到普通内核
            _ => return self.launch_kernel_with_x_offset(x_buf, x_byte_offset, y_buf),
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 warp 并行内核，权重带字节偏移（用于从 3D 专家权重中选取单个专家）。
    /// weight_byte_offset = expert_idx * per_expert_bytes
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_warp_with_weight_offset(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        weight_byte_offset: usize,
    ) -> Result<(), CudaError> {
        let weight_ptr = unsafe {
            (self.buffer.ptr() as *const u8).add(weight_byte_offset) as *const c_void
        };
        let x_ptr = x_buf.ptr() as *const f32;
        let y_ptr = y_buf.ptr() as *mut f32;
        let err = match self.dtype {
            GpuDType::Q4K => unsafe {
                ffi::moe_cuda_dot_q4k_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::Q5K => unsafe {
                ffi::moe_cuda_dot_q5k_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::Q6K => unsafe {
                ffi::moe_cuda_dot_q6k_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::Q8_0 => unsafe {
                ffi::moe_cuda_dot_q8_0_batch(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::IQ4NL => unsafe {
                ffi::moe_cuda_dot_iq4nl_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            GpuDType::IQ4XS => unsafe {
                ffi::moe_cuda_dot_iq4xs_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            // IQ3_XXS: 使用原始 GGUF 布局的 warp 并行 dequant+dot 内核。
            GpuDType::IQ3XXS => unsafe {
                ffi::moe_cuda_dot_iq3xxs_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            }
            GpuDType::IQ3S => unsafe {
                ffi::moe_cuda_dot_iq3s_batch_warp(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                )
            },
            // IQ2S: 仅 MoE 批量路径支持，per-row warp kernel 未实现
            GpuDType::IQ2S => return Err(CudaError::NotAvailable),
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 返回单个 head/expert 的权重字节大小（用于计算 weight_byte_offset）。
    pub fn per_head_bytes(&self) -> usize {
        self.buffer.size().checked_div(self.n_head).unwrap_or(self.buffer.size())
    }

    /// 启动 multi-expert batch IQ warp 内核（常驻 MoE 层批量化，不同步）。
    /// 替代 per-expert 循环: 1 次 launch 处理所有选中专家。
    /// weight: 3D tensor [n_experts_total, n_rows_per_expert, n_blocks] 连续存储
    /// expert_indices_buf: [n_experts] i32 device array (选中专家索引)
    /// x_stride: 0=共享 x (gate/up), >0=per-expert x (down, stride=n_ff_exp)
    /// y_byte_offset: y_buf 内写入起始字节偏移 (gate=0, up=top_k*n_ff_exp*4)
    /// 输出: y_buf[y_byte_offset + expert_local * n_rows_per_expert * 4 + row * 4]
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_warp_multi_expert(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        y_byte_offset: usize,
        n_rows_per_expert: usize,
        expert_indices_buf: &CudaBuffer,
        n_experts: usize,
        x_stride: usize,
    ) -> Result<(), CudaError> {
        let weight_ptr = self.buffer.ptr() as *const c_void;
        let x_ptr = x_buf.ptr() as *const f32;
        let y_ptr = unsafe {
            (y_buf.ptr() as *mut u8).add(y_byte_offset) as *mut f32
        };
        let expert_ptr = expert_indices_buf.ptr() as *const i32;
        let err = match self.dtype {
            GpuDType::IQ4NL => unsafe {
                ffi::moe_cuda_dot_iq4nl_batch_warp_multi_expert(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_blocks as i32, n_rows_per_expert as i32,
                    expert_ptr, n_experts as i32, x_stride as i32,
                )
            },
            GpuDType::IQ4XS => unsafe {
                ffi::moe_cuda_dot_iq4xs_batch_warp_multi_expert(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_blocks as i32, n_rows_per_expert as i32,
                    expert_ptr, n_experts as i32, x_stride as i32,
                )
            },
            // IQ3_XXS: 权重已预展开；将 x 量化为 Q8_1 后调用展开后 MMVQ MoE 内核。
            GpuDType::IQ3XXS => {
                let x_q8_stride_blocks = if x_stride == 0 { 0 } else { x_stride / 32 };
                let n_q8_blocks = if x_q8_stride_blocks == 0 {
                    self.n_blocks * 8
                } else {
                    n_experts * x_q8_stride_blocks
                };
                let x_q8 = CudaBuffer::alloc(n_q8_blocks * QK8_1_BLOCK_BYTES)?;
                let err = unsafe {
                    ffi::moe_cuda_quantize_q8_1(x_ptr, x_q8.ptr() as *mut u8, n_q8_blocks as i32)
                };
                if err != 0 { return Err(CudaError::Runtime(err)); }
                return self.launch_mmvq_iq3xxs_moe(
                    &x_q8, y_buf, y_byte_offset, n_rows_per_expert,
                    expert_indices_buf, n_experts, x_q8_stride_blocks,
                );
            }
            GpuDType::IQ3S => unsafe {
                ffi::moe_cuda_dot_iq3s_batch_warp_multi_expert(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_blocks as i32, n_rows_per_expert as i32,
                    expert_ptr, n_experts as i32, x_stride as i32,
                )
            },
            _ => return Err(CudaError::NotAvailable),
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动高效 IQ MMVQ MoE 内核（decode 阶段，单 warp/row）。
    /// 目前仅支持 IQ3_XXS；用于替代低效的 multi-warp shared-memory 归约。
    /// weight: [n_experts_total, n_rows, n_blocks, block_bytes] 连续存储
    /// x_q8: Q8_1 量化输入, x_q8_stride_blocks=0 表示 gate/up 共享 x, >0 表示 down 的 per-expert x
    /// y: [n_experts * n_rows] f32 contiguous，y_byte_offset 为 y 内的字节偏移
    #[cfg(not(cpu_only))]
    pub fn launch_mmvq_iq3xxs_moe(
        &self,
        x_q8_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        y_byte_offset: usize,
        n_rows: usize,
        expert_indices_buf: &CudaBuffer,
        n_experts: usize,
        x_q8_stride_blocks: usize,
    ) -> Result<(), CudaError> {
        if self.dtype != GpuDType::IQ3XXS {
            return Err(CudaError::NotAvailable);
        }
        let weight_ptr = self.buffer.ptr() as *const c_void;
        let x_q8_ptr = x_q8_buf.ptr() as *const u8;
        let y_ptr = unsafe { (y_buf.ptr() as *mut u8).add(y_byte_offset) as *mut f32 };
        let expert_ptr = expert_indices_buf.ptr() as *const i32;
        let err = unsafe {
            ffi::moe_cuda_mmvq_iq3xxs_moe(
                weight_ptr, x_q8_ptr, y_ptr,
                self.n_blocks as i32, n_rows as i32,
                expert_ptr, n_experts as i32, x_q8_stride_blocks as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 IQ3_S 高效 MMVQ MoE 内核（decode 阶段，单 warp/row, DP4A）。
    /// weight: [n_experts_total, n_rows, n_blocks, 110] 连续存储
    /// x_q8: Q8_1 量化输入, x_q8_stride_blocks=0 表示 gate/up 共享 x, >0 表示 down 的 per-expert x
    /// y: [n_experts * n_rows] f32 contiguous，y_byte_offset 为 y 内的字节偏移
    #[cfg(not(cpu_only))]
    pub fn launch_mmvq_iq3s_moe(
        &self,
        x_q8_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        y_byte_offset: usize,
        n_rows: usize,
        expert_indices_buf: &CudaBuffer,
        n_experts: usize,
        x_q8_stride_blocks: usize,
    ) -> Result<(), CudaError> {
        if self.dtype != GpuDType::IQ3S {
            return Err(CudaError::NotAvailable);
        }
        let weight_ptr = self.buffer.ptr() as *const c_void;
        let x_q8_ptr = x_q8_buf.ptr() as *const u8;
        let y_ptr = unsafe { (y_buf.ptr() as *mut u8).add(y_byte_offset) as *mut f32 };
        let expert_ptr = expert_indices_buf.ptr() as *const i32;
        let err = unsafe {
            ffi::moe_cuda_mmvq_iq3s_moe(
                weight_ptr, x_q8_ptr, y_ptr,
                self.n_blocks as i32, n_rows as i32,
                expert_ptr, n_experts as i32, x_q8_stride_blocks as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 IQ4_XS 高效 MMVQ MoE 内核（decode 阶段，单 warp/row）。
    /// weight: [n_experts_total, n_rows, n_blocks, 136] 连续存储
    /// x: f32 输入，x_stride=0 表示 gate/up 共享 x，x_stride>0 表示 down 的 per-expert x
    /// y: [n_experts * n_rows] f32 contiguous，y_byte_offset 为 y 内的字节偏移
    #[cfg(not(cpu_only))]
    pub fn launch_mmvq_iq4xs_moe(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        y_byte_offset: usize,
        n_rows: usize,
        expert_indices_buf: &CudaBuffer,
        n_experts: usize,
        x_stride: usize,
    ) -> Result<(), CudaError> {
        if self.dtype != GpuDType::IQ4XS {
            return Err(CudaError::NotAvailable);
        }
        let weight_ptr = self.buffer.ptr() as *const c_void;
        let x_ptr = x_buf.ptr() as *const f32;
        let y_ptr = unsafe { (y_buf.ptr() as *mut u8).add(y_byte_offset) as *mut f32 };
        let expert_ptr = expert_indices_buf.ptr() as *const i32;
        let err = unsafe {
            ffi::moe_cuda_mmvq_iq4xs_moe(
                weight_ptr, x_ptr, y_ptr,
                self.n_blocks as i32, n_rows as i32,
                expert_ptr, n_experts as i32, x_stride as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 DP4A warp 内核（Q4_K × Q8_0，不同步）。
    /// 先将 x 量化为 Q8_0，然后用 DP4A 整数乘法做点积。
    /// x_q8_buf: Q8_0 量化 scratch 缓冲区（至少 n_blocks * 8 * 34 字节）
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_warp_dp4a(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        x_q8_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        self.launch_kernel_warp_dp4a_with_x_offset(x_buf, 0, y_buf, x_q8_buf)
    }

    /// 启动 DP4A warp 内核，x 输入带字节偏移。
    /// 支持 Q4_K × Q8_0、Q6_K × Q8_0 和 Q8_0 × Q8_0 DP4A，其他 dtype 回退到 warp kernel。
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_warp_dp4a_with_x_offset(
        &self,
        x_buf: &CudaBuffer,
        x_byte_offset: usize,
        y_buf: &CudaBuffer,
        x_q8_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        let weight_ptr = self.buffer.ptr();
        let x_ptr = unsafe { (x_buf.ptr() as *const u8).add(x_byte_offset) as *const f32 };
        let y_ptr = y_buf.ptr() as *mut f32;
        let q8_ptr = x_q8_buf.ptr() as *mut u8;

        match self.dtype {
            GpuDType::Q4K => {
                // Q4_K: 每 Q4_K block (256 elem) = 8 Q8_1 blocks (32 elem each)
                // MMVQ 路径 (decode 默认): 1 行/block, 1 warp (32 线程), Q8_1 DP4A
                //   对标 llama.cpp mul_mat_vec_q, 16x 更多 block → 更高 SM 占用率
                //   Q8_1 预计算 s 消除 sum(q8) DP4A (比 Q8_0 warp kernel 更快)
                //   任意 n_rows 均可, 无 64 倍数限制
                // 诊断开关: MOE_Q4K_USE_MMQ=1 回退到 MMQ 路径用于 A/B 对比
                static USE_MMQ_Q4K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_mmq = *USE_MMQ_Q4K.get_or_init(|| {
                    std::env::var("MOE_Q4K_USE_MMQ").map(|v| v != "0").unwrap_or(false)
                });
                if use_mmq && self.n_rows.is_multiple_of(64) {
                    let err = unsafe {
                        ffi::moe_cuda_dot_q4k_q8_1_mmq(
                            weight_ptr, x_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32,
                            q8_ptr,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    // MMVQ 路径: 1 行/block, 1 warp, Q8_1 DP4A, 任意 n_rows
                    let err = unsafe {
                        ffi::moe_cuda_dot_q4k_q8_1_warp(
                            weight_ptr, x_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32,
                            q8_ptr,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                }
            }
            GpuDType::Q5K => {
                // Q5_K: 每 Q5_K block (256 elem) = 8 Q8_1 blocks (32 elem each)
                // MMVQ 路径 (decode 默认): 1 行/block, 1 warp (32 线程), DP4A
                //   对标 llama.cpp mul_mat_vec_q, 16x 更多 block → 更高 SM 占用率
                //   任意 n_rows 均可, 无 16 倍数限制
                // 诊断开关: MOE_Q5K_USE_MMQ=1 回退到 MMQ 路径用于 A/B 对比
                static USE_MMQ_Q5K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_mmq = *USE_MMQ_Q5K.get_or_init(|| {
                    std::env::var("MOE_Q5K_USE_MMQ").map(|v| v != "0").unwrap_or(false)
                });
                if use_mmq && self.n_rows.is_multiple_of(16) {
                    let err = unsafe {
                        ffi::moe_cuda_dot_q5k_q8_1_mmq(
                            weight_ptr, x_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32,
                            q8_ptr,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    // MMVQ 路径: 1 行/block, 1 warp, 任意 n_rows
                    let err = unsafe {
                        ffi::moe_cuda_dot_q5k_q8_1_warp(
                            weight_ptr, x_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32,
                            q8_ptr,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                }
            }
            GpuDType::Q6K => {
                // Q6_K: 每 Q6_K block (256 elem) = 8 Q8_0 blocks (32 elem each)
                // P0-2: 优先 MMQ 路径 (16 行/block, 512 threads), 提升 SM 占用率
                //   优化目标: L22/L30 attn_q_b (n_rows=24576) 94ms → <20ms
                //   n_rows 必须是 16 的倍数, 否则回退到 warp kernel
                if self.n_rows.is_multiple_of(MMQ_Q8_1_ROWS_PER_BLOCK) {
                    let err = unsafe {
                        ffi::moe_cuda_dot_q6k_q8_0_mmq(
                            weight_ptr, x_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32,
                            q8_ptr,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    // Warp kernel fallback (n_rows < 16)
                    let n_q8_blocks = self.n_blocks * 8;
                    let err = unsafe {
                        ffi::moe_cuda_quantize_q8_0(x_ptr, q8_ptr, n_q8_blocks as i32)
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }

                    let err = unsafe {
                        ffi::moe_cuda_dot_q6k_q8_0_warp(
                            weight_ptr, q8_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                }
            }
            GpuDType::Q8_0 => {
                // Q8_0: 每 Q8_0 block = 32 elem, n_blocks = n_in / 32
                // MMQ 路径: 16 行/block × 32 线程/行 = 512 线程, DP4A (int8 × int8)
                // 替代 warp kernel (1 行/block, 最多 8 warps), 提升 thread efficiency
                // n_rows 必须是 16 的倍数, 否则回退到 warp kernel
                if self.n_rows.is_multiple_of(MMQ_Q8_1_ROWS_PER_BLOCK) {
                    let err = unsafe {
                        ffi::moe_cuda_dot_q8_0_q8_0_mmq(
                            weight_ptr, x_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32, q8_ptr,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    let n_q8_blocks = self.n_blocks;
                    let err = unsafe {
                        ffi::moe_cuda_quantize_q8_0(x_ptr, q8_ptr, n_q8_blocks as i32)
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }

                    let err = unsafe {
                        ffi::moe_cuda_dot_q8_0_q8_0_warp(
                            weight_ptr, q8_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                }
            }
            GpuDType::IQ4NL => {
                // IQ4_NL: 32 elem/block, 18 bytes/block (2B d + 16B qs nibbles)
                // Q8_1 MMQ 路径: 16 行/block × 32 线程/行 = 512 线程, DP4A + c_kvalues_iq4nl 查表
                // 替代 warp kernel (1 行/block, 32 线程), 提升 thread efficiency 16x
                // n_rows 必须是 16 的倍数, 否则回退到 warp kernel
                if self.n_rows.is_multiple_of(MMQ_Q8_1_ROWS_PER_BLOCK) {
                    let err = unsafe {
                        ffi::moe_cuda_dot_iq4nl_q8_1_mmq(
                            weight_ptr, x_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32, q8_ptr,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    return self.launch_kernel_warp_with_x_offset(x_buf, x_byte_offset, y_buf);
                }
            }
            // IQ3_XXS: 原始 GGUF 布局，使用 Q8_1 DP4A MMVQ 单矩阵内核。
            GpuDType::IQ3XXS => {
                let n_q8_blocks = self.n_blocks * 8;
                let err = unsafe {
                    ffi::moe_cuda_quantize_q8_1(x_ptr, q8_ptr, n_q8_blocks as i32)
                };
                if err != 0 { return Err(CudaError::Runtime(err)); }

                let err = unsafe {
                    ffi::moe_cuda_mmvq_iq3xxs(
                        weight_ptr, q8_ptr, y_ptr,
                        self.n_blocks as i32, self.n_rows as i32,
                    )
                };
                if err != 0 { return Err(CudaError::Runtime(err)); }
            }
            GpuDType::IQ3S => {
                // IQ3_S: 优先使用 Q8_1 MMQ(DP4A) 大批次内核
                // 16 行/block × 32 线程/行 = 512 线程, shared memory 缓存 x_q8_1
                // 反量化融入算子内部, 消除中间结果内存读写
                // n_rows 必须是 16 的倍数, 否则回退到 warp kernel
                if self.n_rows.is_multiple_of(MMQ_Q8_1_ROWS_PER_BLOCK) {
                    if let Some(iq_code) = iq_dtype_to_mmq_code(self.dtype) {
                        let n_q8_blocks = self.n_blocks * 8;
                        let err = unsafe {
                            ffi::moe_cuda_quantize_q8_1(x_ptr, q8_ptr, n_q8_blocks as i32)
                        };
                        if err != 0 { return Err(CudaError::Runtime(err)); }

                        let err = unsafe {
                            ffi::moe_cuda_dot_iq_q8_1_mmq(
                                weight_ptr, q8_ptr, y_ptr,
                                self.n_rows as i32, self.n_blocks as i32, iq_code,
                            )
                        };
                        if err != 0 { return Err(CudaError::Runtime(err)); }
                        return Ok(());
                    }
                }
                return self.launch_kernel_warp_with_x_offset(x_buf, x_byte_offset, y_buf);
            }
            GpuDType::IQ4XS => {
                // IQ4_XS decode: 对标 llama.cpp mul_mat_vec_q<IQ4_XS,1,false> small_k
                //   4 warps/block × 4 rows/block (1 warp/row), DP4A via vec_dot_iq4xs_block_dp4a
                //   相比 MMQ (16 rows/block, 512 threads) 有 4x 更多 block → 更高 SM 占用率
                //   llama.cpp: calc_nwarps(IQ4_XS,1,GENERIC)=4, should_use_small_k=true,
                //              rows_per_block = nwarps = 4
                let n_q8_blocks = self.n_blocks * 8;
                let err = unsafe {
                    ffi::moe_cuda_quantize_q8_1(x_ptr, q8_ptr, n_q8_blocks as i32)
                };
                if err != 0 { return Err(CudaError::Runtime(err)); }

                let err = unsafe {
                    ffi::moe_cuda_mmvq_iq4xs_q8_1(
                        weight_ptr, q8_ptr, y_ptr,
                        self.n_blocks as i32, self.n_rows as i32,
                    )
                };
                if err != 0 { return Err(CudaError::Runtime(err)); }
            }
            // IQ2S: 仅 MoE 批量路径支持，per-row warp kernel 未实现
            GpuDType::IQ2S => return Err(CudaError::NotAvailable),
        }
        Ok(())
    }

    /// 反量化指定行到 f32 输出缓冲区（nosync，用于 GPU embedding lookup）。
    /// 仅支持 Q4K/Q5K/Q6K/Q8_0；IQ 类型返回 Err（需 CPU 回退）。
    #[cfg(not(cpu_only))]
    pub fn dequantize_row_nosync(
        &self,
        row_idx: usize,
        out_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        let dtype_code = match self.dtype {
            GpuDType::Q4K => 0,
            GpuDType::Q5K => 1,
            GpuDType::Q6K => 2,
            GpuDType::Q8_0 => 3,
            _ => return Err(CudaError::NotAvailable),
        };
        let err = unsafe {
            ffi::moe_cuda_dequantize_row_nosync(
                self.buffer.ptr(),
                row_idx as i32,
                out_buf.ptr() as *mut f32,
                self.n_blocks as i32,
                self.n_rows as i32,
                dtype_code,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 批量反量化多行到 f32 输出缓冲区（nosync，用于 prefill embedding lookup）。
    /// row_indices_buf: [batch] i32 (device, token IDs)
    /// out_buf: [batch, n_blocks * 256] f32 (device)
    /// 仅支持 Q4K/Q5K/Q6K；IQ 类型返回 Err（需 CPU 回退）。
    #[cfg(not(cpu_only))]
    pub fn dequantize_rows_batch_nosync(
        &self,
        row_indices_buf: &CudaBuffer,
        out_buf: &CudaBuffer,
        batch: usize,
    ) -> Result<(), CudaError> {
        let dtype_code = match self.dtype {
            GpuDType::Q4K => 0,
            GpuDType::Q5K => 1,
            GpuDType::Q6K => 2,
            _ => return Err(CudaError::NotAvailable),
        };
        let err = unsafe {
            ffi::moe_cuda_dequantize_rows_batch_nosync(
                self.buffer.ptr(),
                row_indices_buf.ptr() as *const i32,
                out_buf.ptr() as *mut f32,
                batch as i32,
                self.n_blocks as i32,
                self.n_rows as i32,
                dtype_code,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 MMQ batch 内核（prefill 阶段批量 matmul，不同步）。
    /// x: [batch, n_blocks*256] f32, y: [batch, n_rows] f32 (row-major, 连续存储)
    /// 仅支持 Q4K/Q5K/IQ3XXS/IQ3S/IQ4XS 且 n_rows 为 16 的倍数；否则返回 NotAvailable。
    /// x_q8_buf 必须至少容纳 batch * n_blocks * 8 * 36 字节。
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_mmq_batch(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        x_q8_buf: &CudaBuffer,
        batch: usize,
    ) -> Result<(), CudaError> {
        if batch == 0 { return Ok(()); }
        if !self.n_rows.is_multiple_of(MMQ_Q8_1_ROWS_PER_BLOCK) {
            return Err(CudaError::NotAvailable);
        }
        let weight_ptr = self.buffer.ptr();
        let x_ptr = x_buf.ptr() as *const f32;
        let y_ptr = y_buf.ptr() as *mut f32;
        let q8_ptr = x_q8_buf.ptr() as *mut u8;

        match self.dtype {
            GpuDType::Q4K => {
                let err = unsafe {
                    ffi::moe_cuda_dot_q4k_q8_1_mmq_batch(
                        weight_ptr, x_ptr, y_ptr,
                        self.n_rows as i32, self.n_blocks as i32,
                        q8_ptr, batch as i32,
                    )
                };
                if err != 0 { return Err(CudaError::Runtime(err)); }
            }
            GpuDType::Q5K => {
                let err = unsafe {
                    ffi::moe_cuda_dot_q5k_q8_1_mmq_batch(
                        weight_ptr, x_ptr, y_ptr,
                        self.n_rows as i32, self.n_blocks as i32,
                        q8_ptr, batch as i32,
                    )
                };
                if err != 0 { return Err(CudaError::Runtime(err)); }
            }
            GpuDType::IQ3XXS | GpuDType::IQ3S | GpuDType::IQ4XS => {
                if let Some(iq_code) = iq_dtype_to_mmq_code(self.dtype) {
                    let err = unsafe {
                        ffi::moe_cuda_dot_iq_q8_1_mmq_batch(
                            weight_ptr, x_ptr, y_ptr,
                            self.n_rows as i32, self.n_blocks as i32, iq_code,
                            q8_ptr, batch as i32,
                        )
                    };
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    return Err(CudaError::NotAvailable);
                }
            }
            _ => return Err(CudaError::NotAvailable),
        }
        Ok(())
    }

    /// 启动多 head 批量化内核（不同步）。
    /// 将 n_head 次 per-head launch 合并为 1 次 2D grid launch。
    /// x: [n_head, x_stride] f32, y: [n_head * n_rows] f32
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_multi_head(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        x_stride: usize,
    ) -> Result<(), CudaError> {
        let weight_ptr = self.buffer.ptr();
        let x_ptr = x_buf.ptr() as *const f32;
        let y_ptr = y_buf.ptr() as *mut f32;
        let err = match self.dtype {
            GpuDType::Q6K => unsafe {
                ffi::moe_cuda_dot_q6k_batch_multi_head(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                    self.n_head as i32, x_stride as i32,
                )
            },
            GpuDType::Q4K => unsafe {
                ffi::moe_cuda_dot_q4k_batch_multi_head(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                    self.n_head as i32, x_stride as i32,
                )
            },
            GpuDType::Q5K => unsafe {
                ffi::moe_cuda_dot_q5k_batch_multi_head(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                    self.n_head as i32, x_stride as i32,
                )
            },
            GpuDType::Q8_0 => unsafe {
                ffi::moe_cuda_dot_q8_0_batch_multi_head(
                    weight_ptr, x_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32,
                    self.n_head as i32, x_stride as i32,
                )
            },
            // IQ 类型无 multi-head 批量化内核；k_b/v_b 在 IQ3_XXS 模型中为 Q8_0，
            // 不会走到此分支。若未来模型将 k_b/v_b 量化为 IQ，需补充 multi-head kernel。
            _ => return Err(CudaError::NotAvailable),
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 Q8_0 × Q8_0 DP4A 多 head 内核（不同步）。
    /// 先将 x 按 head 量化为 Q8_0，然后用 DP4A 整数乘法做点积。
    /// x: [n_head, x_stride] f32, y: [n_head * n_rows] f32
    /// x_q8_buf: [n_head * n_blocks * 34] bytes Q8_0 量化 scratch
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_multi_head_dp4a(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        x_stride: usize,
        x_q8_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        // 仅支持 Q8_0 DP4A，其他 dtype 回退到 float32 multi-head kernel
        if self.dtype != GpuDType::Q8_0 {
            return self.launch_kernel_multi_head(x_buf, y_buf, x_stride);
        }

        let weight_ptr = self.buffer.ptr();
        let x_ptr = x_buf.ptr() as *const f32;
        let y_ptr = y_buf.ptr() as *mut f32;
        let q8_ptr = x_q8_buf.ptr() as *mut u8;

        // Step 1: 量化 x → Q8_0 (per-head strided)
        let n_blocks_q8 = self.n_blocks;  // Q8_0 block_size = 32
        let err = unsafe {
            ffi::moe_cuda_quantize_q8_0_multi_head(
                x_ptr, q8_ptr,
                n_blocks_q8 as i32, x_stride as i32, self.n_head as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }

        // Step 2: Q8_0 × Q8_0 DP4A multi-head kernel
        // P3.5 KQV dispatch (graph mode decode 路径, batch=1):
        //   默认走 v4 (batch=1 复用 batch kernel) — 模板化 n_blocks + 2 rows/warp + 完全展开
        //   MOE_FORCE_V3_KQV=1 → 回退到 non-batch kernel (cross-warp smem reduce, FP/perf 对比)
        //   n_blocks=8 (v_b) / 16 (k_b) 走 v4 特化路径, 其他 n_blocks 内部回退 v3
        let force_v3 = std::env::var("MOE_FORCE_V3_KQV")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let err = if force_v3 {
            unsafe {
                ffi::moe_cuda_dot_q8_0_q8_0_multi_head(
                    weight_ptr, q8_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32, self.n_head as i32,
                )
            }
        } else {
            unsafe {
                ffi::moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4(
                    weight_ptr, q8_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32, self.n_head as i32, 1,
                )
            }
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 Batch multi-head Q8_0 × Q8_0 DP4A 内核（prefill 批量化 k_b/v_b 吸收）。
    /// x: [batch, n_head, x_stride] f32, y: [batch, n_head * n_rows] f32
    /// x_q8_buf: [batch, n_head, n_blocks, 34] bytes Q8_0 量化 scratch
    #[cfg(not(cpu_only))]
    pub fn launch_kernel_multi_head_dp4a_batch(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        x_stride: usize,
        x_q8_buf: &CudaBuffer,
        batch: usize,
    ) -> Result<(), CudaError> {
        if batch == 0 { return Ok(()); }
        if self.dtype != GpuDType::Q8_0 {
            return Err(CudaError::NotAvailable);
        }

        let weight_ptr = self.buffer.ptr();
        let x_ptr = x_buf.ptr() as *const f32;
        let y_ptr = y_buf.ptr() as *mut f32;
        let q8_ptr = x_q8_buf.ptr() as *mut u8;

        let n_blocks_q8 = self.n_blocks;
        let err = unsafe {
            ffi::moe_cuda_quantize_q8_0_multi_head_batch(
                x_ptr, q8_ptr,
                n_blocks_q8 as i32, x_stride as i32, self.n_head as i32, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }

        // P3.5 KQV dispatch: v4 (默认) > v3 > v2 > v1
        //   v1: 多 warp 协作同一 row + cross-warp smem reduce, 105μs/call
        //   v2: 4 warp 协作同一 row (实测 168μs 退化, 因 sync 增加但 traffic 不减)
        //   v3: 1 warp/row + 4 rows/block + x smem cache (实测 64μs)
        //   v4: v3 + 模板化 n_blocks + 2 rows/warp (预期 25-35μs, ILP 优化)
        //   环境变量回退:
        //     MOE_FORCE_V1_KQV=1 → 强制 v1
        //     MOE_FORCE_V2_KQV=1 → 强制 v2 (覆盖 v1)
        //     MOE_FORCE_V3_KQV=1 → 强制 v3 (覆盖 v4, 用于 FP/性能对比)
        let force_v1 = std::env::var("MOE_FORCE_V1_KQV")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let force_v2 = std::env::var("MOE_FORCE_V2_KQV")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let force_v3 = std::env::var("MOE_FORCE_V3_KQV")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let err = if force_v2 {
            unsafe {
                ffi::moe_cuda_dot_q8_0_q8_0_multi_head_batch_v2(
                    weight_ptr, q8_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32, self.n_head as i32, batch as i32,
                )
            }
        } else if force_v1 {
            unsafe {
                ffi::moe_cuda_dot_q8_0_q8_0_multi_head_batch(
                    weight_ptr, q8_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32, self.n_head as i32, batch as i32,
                )
            }
        } else if force_v3 {
            unsafe {
                ffi::moe_cuda_dot_q8_0_q8_0_multi_head_batch_v3(
                    weight_ptr, q8_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32, self.n_head as i32, batch as i32,
                )
            }
        } else {
            // 默认路径: v4 — 模板化 n_blocks + 2 rows/warp + 完全展开
            // n_blocks=8/16 走特化路径, 其他 n_blocks 内部回退 v3
            unsafe {
                ffi::moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4(
                    weight_ptr, q8_ptr, y_ptr,
                    self.n_rows as i32, self.n_blocks as i32, self.n_head as i32, batch as i32,
                )
            }
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// P3.5 KQV v1 直接调用 (测试用): 仅 dot kernel, 不含量化
    /// weight: Q8_0 [n_head, n_rows, n_blocks, 34B], x_q8: Q8_0 [batch, n_head, n_blocks, 34B]
    /// y: [batch, n_head * n_rows] f32. Nosync.
    #[cfg(not(cpu_only))]
    pub fn dot_q8_0_q8_0_multi_head_batch_v1_raw(
        weight: &CudaBuffer, x_q8: &CudaBuffer, y: &CudaBuffer,
        n_rows: usize, n_blocks: usize, n_head: usize, batch: usize,
    ) -> Result<(), CudaError> {
        let err = unsafe {
            ffi::moe_cuda_dot_q8_0_q8_0_multi_head_batch(
                weight.ptr() as *const c_void,
                x_q8.ptr() as *const u8,
                y.ptr() as *mut f32,
                n_rows as i32, n_blocks as i32, n_head as i32, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// P3.5 KQV v2 直接调用 (测试用): 仅 dot kernel, 不含量化
    #[cfg(not(cpu_only))]
    pub fn dot_q8_0_q8_0_multi_head_batch_v2_raw(
        weight: &CudaBuffer, x_q8: &CudaBuffer, y: &CudaBuffer,
        n_rows: usize, n_blocks: usize, n_head: usize, batch: usize,
    ) -> Result<(), CudaError> {
        let err = unsafe {
            ffi::moe_cuda_dot_q8_0_q8_0_multi_head_batch_v2(
                weight.ptr() as *const c_void,
                x_q8.ptr() as *const u8,
                y.ptr() as *mut f32,
                n_rows as i32, n_blocks as i32, n_head as i32, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// P3.5 KQV v3 直接调用 (测试用): 仅 dot kernel, 不含量化
    /// 1 warp/row + 4 rows/block + x smem cache
    #[cfg(not(cpu_only))]
    pub fn dot_q8_0_q8_0_multi_head_batch_v3_raw(
        weight: &CudaBuffer, x_q8: &CudaBuffer, y: &CudaBuffer,
        n_rows: usize, n_blocks: usize, n_head: usize, batch: usize,
    ) -> Result<(), CudaError> {
        let err = unsafe {
            ffi::moe_cuda_dot_q8_0_q8_0_multi_head_batch_v3(
                weight.ptr() as *const c_void,
                x_q8.ptr() as *const u8,
                y.ptr() as *mut f32,
                n_rows as i32, n_blocks as i32, n_head as i32, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// P3.5 KQV v4 直接调用 (测试用): 仅 dot kernel, 不含量化
    /// 模板化 n_blocks + 2 rows/warp + 完全展开
    #[cfg(not(cpu_only))]
    pub fn dot_q8_0_q8_0_multi_head_batch_v4_raw(
        weight: &CudaBuffer, x_q8: &CudaBuffer, y: &CudaBuffer,
        n_rows: usize, n_blocks: usize, n_head: usize, batch: usize,
    ) -> Result<(), CudaError> {
        let err = unsafe {
            ffi::moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4(
                weight.ptr() as *const c_void,
                x_q8.ptr() as *const u8,
                y.ptr() as *mut f32,
                n_rows as i32, n_blocks as i32, n_head as i32, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 内部：同步并下载结果到 y。
    #[cfg(not(cpu_only))]
    fn sync_and_download(
        y_buf: &CudaBuffer,
        y: &mut [f32],
    ) -> Result<(), CudaError> {
        let err = unsafe { rt::cudaDeviceSynchronize() };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Self::download_result(y_buf, y)
    }

    /// 同步 GPU 设备（等待所有已启动的 kernel 完成）。
    pub fn device_sync() -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { Ok(()) }
        #[cfg(not(cpu_only))]
        {
            let err = unsafe { rt::cudaDeviceSynchronize() };
            if err != 0 { return Err(CudaError::Runtime(err)); }
            Ok(())
        }
    }

    /// float32 → Q8_1 量化 (GPU)。
    /// x_buf / q_buf 必须在 GPU 上；n_blocks_q8 为 Q8_1 block 数量。
    /// 输出布局: [n_blocks_q8, 36] bytes (scale + sum + 32 int8)。
    #[cfg(not(cpu_only))]
    pub fn quantize_q8_1(
        x_buf: &CudaBuffer,
        q_buf: &CudaBuffer,
        n_blocks_q8: usize,
    ) -> Result<(), CudaError> {
        if n_blocks_q8 == 0 {
            return Ok(());
        }
        let err = unsafe {
            ffi::moe_cuda_quantize_q8_1(
                x_buf.ptr() as *const f32,
                q_buf.ptr() as *mut u8,
                n_blocks_q8 as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 将标准 Q8_1 量化数据预变换为 block_q8_1_mmq 布局 (Tensor Core MMA 用)。
    /// x_q8_buf / q_mmq_buf 必须在 GPU 上; n_blocks 必须是 4 的倍数。
    #[cfg(not(cpu_only))]
    pub fn quantize_q8_1_mmq(
        x_q8_buf: &CudaBuffer,
        q_mmq_buf: &CudaBuffer,
        n_blocks: usize,
    ) -> Result<(), CudaError> {
        if !n_blocks.is_multiple_of(4) {
            return Err(CudaError::Other("n_blocks must be divisible by 4".to_string()));
        }
        let err = unsafe {
            ffi::moe_cuda_quantize_q8_1_mmq(
                x_q8_buf.ptr() as *const u8,
                q_mmq_buf.ptr() as *mut u8,
                n_blocks as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 Q8_0 × Q8_1 Tensor Core MMA 内核。
    /// 仅当 self.dtype == Q8_0 时可用。
    /// x_mmq_buf: block_q8_1_mmq 布局的激活矩阵，[n_cols, n_mmq_blocks, 144] bytes。
    /// y_buf: [n_rows * n_cols] f32 输出缓冲区（row-major, transpose_output=false）
    ///        或 [n_cols * n_rows] f32（row-major, transpose_output=true）。
    /// 约束: n_rows % 16 == 0, n_blocks % 4 == 0, n_cols > 0。
    #[cfg(not(cpu_only))]
    pub fn launch_dot_q8_0_q8_1_mma(
        &self,
        x_mmq_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        n_cols: usize,
        transpose_output: bool,
    ) -> Result<(), CudaError> {
        if self.dtype != GpuDType::Q8_0 {
            return Err(CudaError::Other("launch_dot_q8_0_q8_1_mma requires Q8_0 weight".to_string()));
        }
        if !self.n_rows.is_multiple_of(16) || !self.n_blocks.is_multiple_of(4) {
            return Err(CudaError::Other("launch_dot_q8_0_q8_1_mma requires n_rows % 16 == 0 and n_blocks % 4 == 0".to_string()));
        }
        if n_cols == 0 {
            return Err(CudaError::Other("launch_dot_q8_0_q8_1_mma requires n_cols > 0".to_string()));
        }
        let n_mmq_blocks = self.n_blocks / 4;
        let err = unsafe {
            ffi::moe_cuda_dot_q8_0_q8_1_mma(
                self.buffer.ptr(),
                x_mmq_buf.ptr() as *const u8,
                y_buf.ptr() as *mut f32,
                self.n_rows as i32,
                n_cols as i32,
                self.n_blocks as i32,
                n_mmq_blocks as i32,
                transpose_output,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 Q4_K × Q8_1 Tensor Core MMA 内核。
    /// 仅当 self.dtype == Q4K 时可用。
    /// x_mmq_buf: block_q8_1_mmq 布局的激活矩阵，[n_cols, n_mmq_blocks, 144] bytes，
    ///            其中 n_mmq_blocks = n_blocks * 2（Q4_K 每 block 256 值，对应 2 个 mmq blocks）。
    /// y_buf: [n_rows * n_cols] f32 输出缓冲区（row-major, transpose_output=false）
    ///        或 [n_cols * n_rows] f32（row-major, transpose_output=true）。
    /// 约束: n_rows % 16 == 0, n_cols > 0。
    #[cfg(not(cpu_only))]
    pub fn launch_dot_q4k_q8_1_mma(
        &self,
        x_mmq_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        n_cols: usize,
        transpose_output: bool,
    ) -> Result<(), CudaError> {
        if self.dtype != GpuDType::Q4K {
            return Err(CudaError::Other("launch_dot_q4k_q8_1_mma requires Q4K weight".to_string()));
        }
        if !self.n_rows.is_multiple_of(16) {
            return Err(CudaError::Other("launch_dot_q4k_q8_1_mma requires n_rows % 16 == 0".to_string()));
        }
        if n_cols == 0 {
            return Err(CudaError::Other("launch_dot_q4k_q8_1_mma requires n_cols > 0".to_string()));
        }
        let n_mmq_blocks = self.n_blocks * 2;
        let err = unsafe {
            ffi::moe_cuda_dot_q4k_q8_1_mma(
                self.buffer.ptr(),
                x_mmq_buf.ptr() as *const u8,
                y_buf.ptr() as *mut f32,
                self.n_rows as i32,
                n_cols as i32,
                self.n_blocks as i32,
                n_mmq_blocks as i32,
                transpose_output,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 Q5_K × Q8_1 Tensor Core MMA 内核。
    /// 仅当 self.dtype == Q5K 时可用。
    /// x_mmq_buf: block_q8_1_mmq 布局的激活矩阵，[n_cols, n_mmq_blocks, 144] bytes，
    ///            其中 n_mmq_blocks = n_blocks * 2（Q5_K 每 block 256 值，对应 2 个 mmq blocks）。
    /// y_buf: [n_rows * n_cols] f32 输出缓冲区（row-major, transpose_output=false）
    ///        或 [n_cols * n_rows] f32（row-major, transpose_output=true）。
    /// 约束: n_rows % 16 == 0, n_cols > 0。
    #[cfg(not(cpu_only))]
    pub fn launch_dot_q5k_q8_1_mma(
        &self,
        x_mmq_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        n_cols: usize,
        transpose_output: bool,
    ) -> Result<(), CudaError> {
        if self.dtype != GpuDType::Q5K {
            return Err(CudaError::Other("launch_dot_q5k_q8_1_mma requires Q5K weight".to_string()));
        }
        if !self.n_rows.is_multiple_of(16) {
            return Err(CudaError::Other("launch_dot_q5k_q8_1_mma requires n_rows % 16 == 0".to_string()));
        }
        if n_cols == 0 {
            return Err(CudaError::Other("launch_dot_q5k_q8_1_mma requires n_cols > 0".to_string()));
        }
        let n_mmq_blocks = self.n_blocks * 2;
        let err = unsafe {
            ffi::moe_cuda_dot_q5k_q8_1_mma(
                self.buffer.ptr(),
                x_mmq_buf.ptr() as *const u8,
                y_buf.ptr() as *mut f32,
                self.n_rows as i32,
                n_cols as i32,
                self.n_blocks as i32,
                n_mmq_blocks as i32,
                transpose_output,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 IQ3_XXS × Q8_1 Tensor Core MMA 内核。
    /// 仅当 self.dtype == IQ3XXS 时可用。
    /// x_mmq_buf: block_q8_1_mmq 布局的激活矩阵，[n_cols, n_mmq_blocks, 144] bytes，
    ///            其中 n_mmq_blocks = n_blocks * 2。
    /// y_buf: [n_rows * n_cols] f32 输出缓冲区（row-major, transpose_output=false）
    ///        或 [n_cols * n_rows] f32（row-major, transpose_output=true）。
    /// 约束: n_rows % 16 == 0, n_cols > 0。
    #[cfg(not(cpu_only))]
    pub fn launch_dot_iq3xxs_q8_1_mma(
        &self,
        x_mmq_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        n_cols: usize,
        transpose_output: bool,
    ) -> Result<(), CudaError> {
        if self.dtype != GpuDType::IQ3XXS {
            return Err(CudaError::Other("launch_dot_iq3xxs_q8_1_mma requires IQ3XXS weight".to_string()));
        }
        if !self.n_rows.is_multiple_of(16) {
            return Err(CudaError::Other("launch_dot_iq3xxs_q8_1_mma requires n_rows % 16 == 0".to_string()));
        }
        if n_cols == 0 {
            return Err(CudaError::Other("launch_dot_iq3xxs_q8_1_mma requires n_cols > 0".to_string()));
        }
        let n_mmq_blocks = self.n_blocks * 2;
        let err = unsafe {
            ffi::moe_cuda_dot_iq3xxs_q8_1_mma(
                self.buffer.ptr(),
                x_mmq_buf.ptr() as *const u8,
                y_buf.ptr() as *mut f32,
                self.n_rows as i32,
                n_cols as i32,
                self.n_blocks as i32,
                n_mmq_blocks as i32,
                transpose_output,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 IQ4_XS × Q8_1 Tensor Core MMA 内核。
    /// 仅当 self.dtype == IQ4XS 时可用。
    #[cfg(not(cpu_only))]
    pub fn launch_dot_iq4xs_q8_1_mma(
        &self,
        x_mmq_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        n_cols: usize,
        transpose_output: bool,
    ) -> Result<(), CudaError> {
        if self.dtype != GpuDType::IQ4XS {
            return Err(CudaError::Other("launch_dot_iq4xs_q8_1_mma requires IQ4XS weight".to_string()));
        }
        if !self.n_rows.is_multiple_of(16) {
            return Err(CudaError::Other("launch_dot_iq4xs_q8_1_mma requires n_rows % 16 == 0".to_string()));
        }
        if n_cols == 0 {
            return Err(CudaError::Other("launch_dot_iq4xs_q8_1_mma requires n_cols > 0".to_string()));
        }
        let n_mmq_blocks = self.n_blocks * 2;
        let err = unsafe {
            ffi::moe_cuda_dot_iq4xs_q8_1_mma(
                self.buffer.ptr(),
                x_mmq_buf.ptr() as *const u8,
                y_buf.ptr() as *mut f32,
                self.n_rows as i32,
                n_cols as i32,
                self.n_blocks as i32,
                n_mmq_blocks as i32,
                transpose_output,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 启动 IQ3_S × Q8_1 Tensor Core MMA 内核。
    /// 仅当 self.dtype == IQ3S 时可用。
    #[cfg(not(cpu_only))]
    pub fn launch_dot_iq3s_q8_1_mma(
        &self,
        x_mmq_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        n_cols: usize,
        transpose_output: bool,
    ) -> Result<(), CudaError> {
        if self.dtype != GpuDType::IQ3S {
            return Err(CudaError::Other("launch_dot_iq3s_q8_1_mma requires IQ3S weight".to_string()));
        }
        if !self.n_rows.is_multiple_of(16) {
            return Err(CudaError::Other("launch_dot_iq3s_q8_1_mma requires n_rows % 16 == 0".to_string()));
        }
        if n_cols == 0 {
            return Err(CudaError::Other("launch_dot_iq3s_q8_1_mma requires n_cols > 0".to_string()));
        }
        let n_mmq_blocks = self.n_blocks * 2;
        let err = unsafe {
            ffi::moe_cuda_dot_iq3s_q8_1_mma(
                self.buffer.ptr(),
                x_mmq_buf.ptr() as *const u8,
                y_buf.ptr() as *mut f32,
                self.n_rows as i32,
                n_cols as i32,
                self.n_blocks as i32,
                n_mmq_blocks as i32,
                transpose_output,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }

    /// 从 GPU 缓冲区下载结果到主机内存。
    pub fn download_result(
        y_buf: &CudaBuffer,
        y: &mut [f32],
    ) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { let _ = y_buf; Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            let y_bytes = y.len() * 4;
            let mut y_bytes_vec = vec![0u8; y_bytes];
            y_buf.copy_to_host(&mut y_bytes_vec)?;
            for (i, chunk) in y_bytes_vec.chunks_exact(4).enumerate() {
                y[i] = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            Ok(())
        }
    }

    /// 内部：启动内核 + 同步 + 下载结果。
    #[cfg(not(cpu_only))]
    fn launch_sync_download(
        &self,
        x_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        y: &mut [f32],
    ) -> Result<(), CudaError> {
        self.launch_kernel_warp(x_buf, y_buf)?;
        Self::sync_and_download(y_buf, y)
    }

    /// 合并 gate+up 点积：上传 x → 启动 gate kernel → 启动 up kernel → sync → 下载两个结果。
    /// 将两次 cudaDeviceSynchronize 合并为一次，减少 GPU 空闲等待。
    pub fn dot_batch_gate_up(
        gate_weight: &GpuQuantWeight,
        up_weight: &GpuQuantWeight,
        x: &[f32],
        gate_y: &mut [f32],
        up_y: &mut [f32],
        x_buf: &CudaBuffer,
        gate_y_buf: &CudaBuffer,
        up_y_buf: &CudaBuffer,
    ) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { let _ = (gate_weight, up_weight, x_buf, gate_y_buf, up_y_buf); Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            // 上传 x
            let x_bytes = x.len() * 4;
            unsafe {
                let err = rt::cudaMemcpy(
                    x_buf.ptr(), x.as_ptr() as *const c_void, x_bytes,
                    rt::MEMCPY_HOST_TO_DEVICE,
                );
                if err != 0 { return Err(CudaError::Runtime(err)); }
            }
            // 启动 gate kernel（不 sync）
            gate_weight.launch_kernel_warp(x_buf, gate_y_buf)?;
            // 启动 up kernel（不 sync）
            up_weight.launch_kernel_warp(x_buf, up_y_buf)?;
            // 统一 sync + 下载
            Self::sync_and_download(gate_y_buf, gate_y)?;
            Self::sync_and_download(up_y_buf, up_y)?;
            Ok(())
        }
    }

    /// 批量多点积：上传 x → 启动多个 kernel → 统一 sync → 下载所有结果。
    /// 用于 MLA attention 中共享同一 x 的多个 matmul（如 q_a + kv_a，或 20 个 k_b head）。
    /// weights: 多个权重引用
    /// x: 输入向量
    /// y_outputs: 每个权重对应的输出切片
    /// x_buf: 预分配的 x GPU 缓冲区
    /// y_bufs: 每个权重对应的预分配 y GPU 缓冲区
    pub fn dot_batch_multi(
        weights: &[&GpuQuantWeight],
        x: &[f32],
        y_outputs: &mut [&mut [f32]],
        x_buf: &CudaBuffer,
        y_bufs: &[&CudaBuffer],
    ) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { let _ = (weights, x_buf, y_bufs); Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            // 上传 x 到 x_buf (H2D)
            let x_bytes = x.len() * 4;
            unsafe {
                let err = rt::cudaMemcpy(
                    x_buf.ptr(), x.as_ptr() as *const c_void, x_bytes,
                    rt::MEMCPY_HOST_TO_DEVICE,
                );
                if err != 0 { return Err(CudaError::Runtime(err)); }
            }
            // 启动所有 kernel（不 sync）
            for (i, weight) in weights.iter().enumerate() {
                weight.launch_kernel(x_buf, y_bufs[i])?;
            }
            // 统一 sync
            Self::device_sync()?;
            // 下载所有结果
            for (i, y_out) in y_outputs.iter_mut().enumerate() {
                Self::download_result(y_bufs[i], y_out)?;
            }
            Ok(())
        }
    }

    /// 更新 GPU 权重数据（用于 MoE 专家即时上传，避免重复 cudaMalloc/cudaFree）。
    pub fn update_weight(&self, data: &[u8]) -> Result<(), CudaError> {
        self.buffer.copy_from_host(data)
    }

    /// 异步更新 GPU 权重数据（不阻塞 CPU，需后续 device_sync）。
    /// 用于批量化上传多个专家权重，消除 per-call 同步开销。
    pub fn update_weight_async(&self, data: &[u8]) -> Result<(), CudaError> {
        self.buffer.copy_from_host_async(data)
    }

    pub fn buffer_ptr(&self) -> *mut c_void { self.buffer.ptr() }
    pub fn n_rows(&self) -> usize { self.n_rows }
    pub fn n_blocks(&self) -> usize { self.n_blocks }
    pub fn dtype(&self) -> GpuDType { self.dtype }

    /// 返回 GPU 缓冲区大小（字节）。
    pub fn buffer_bytes(&self) -> usize {
        self.buffer.size()
    }

    /// 批量点积：y[i] = dot(weight_row[i], x)（自动分配临时缓冲区版本）
    pub fn dot_batch(&self, x: &[f32], y: &mut [f32]) -> Result<(), CudaError> {
        #[cfg(cpu_only)]
        { Err(CudaError::NotAvailable) }
        #[cfg(not(cpu_only))]
        {
            let x_bytes = x.len() * 4;
            let x_buf = CudaBuffer::alloc(x_bytes)?;
            let y_bytes = y.len() * 4;
            let y_buf = CudaBuffer::alloc(y_bytes)?;
            self.dot_batch_with_bufs(x, y, &x_buf, &y_buf)
        }
    }
}

/// Q4_K 批量点积（warp 并行版）：y[i] = dot(weight_row[i], x)。
/// 使用优化的 warp 内核（每个 weight block 用 1 个 warp，32 线程并行）。
/// weight: Q4_K 量化权重，x_buf: 输入向量 GPU 缓冲区，y_buf: 输出向量 GPU 缓冲区。
/// 仅启动内核（不同步、不下载），调用方负责统一 sync。
pub fn dot_q4k_batch_warp(
    weight: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (weight, x_buf, y_buf); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        weight.launch_kernel_warp(x_buf, y_buf)
    }
}

/// Fused expert FFN: y = down @ (SiLU(gate_w @ x) * (up_w @ x))
/// 所有计算在 GPU 上完成，只需 1 次 sync + 1 次 D2H。
/// gate_w/up_w: Q4_K 权重缓冲区
/// down_w: Q4_K 或 Q5_K 权重缓冲区
/// x_buf: 输入向量 GPU 缓冲区
/// y_buf: 输出向量 GPU 缓冲区
/// scratch_buf: 临时 GPU 缓冲区 [2 * n_ff_exp] f32
/// down_dtype: 0=Q4K, 1=Q5K
pub fn expert_ffn_q4k(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    down_dtype: i32,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_q4k(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                down_dtype,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }

        // sync + 下载
        let err = unsafe { rt::cudaDeviceSynchronize() };
        if err != 0 { return Err(CudaError::Runtime(err)); }

        Ok(())
    }
}

/// Fused expert FFN（不同步）：启动 kernel 后立即返回，调用方负责统一 sync。
/// 用于批量启动多个 expert 的 fused kernel 后统一 sync 一次。
pub fn expert_ffn_q4k_nosync(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    down_dtype: i32,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_q4k(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                down_dtype,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// Fused expert FFN with resident weights: uses expert_idx to index into the full weight tensor.
/// gate_w/up_w/down_w: full weight tensors for ALL 64 experts on GPU
/// expert_idx: which expert to compute (0-63)
/// n_expert_rows_gate: rows per expert in gate/up weight (= n_ff_exp)
/// n_expert_rows_down: rows per expert in down weight (= n_embd)
pub fn expert_ffn_q4k_resident(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    down_dtype: i32,
    expert_idx: usize,
    n_expert_rows_gate: usize,
    n_expert_rows_down: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype, expert_idx, n_expert_rows_gate, n_expert_rows_down); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_q4k_resident(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                down_dtype,
                expert_idx as i32,
                n_expert_rows_gate as i32,
                n_expert_rows_down as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }

        // sync + 下载
        let err = unsafe { rt::cudaDeviceSynchronize() };
        if err != 0 { return Err(CudaError::Runtime(err)); }

        Ok(())
    }
}

/// Same as expert_ffn_q4k_resident but without sync (for batch launching).
pub fn expert_ffn_q4k_resident_nosync(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    down_dtype: i32,
    expert_idx: usize,
    n_expert_rows_gate: usize,
    n_expert_rows_down: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype, expert_idx, n_expert_rows_gate, n_expert_rows_down); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_q4k_resident_nosync(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                down_dtype,
                expert_idx as i32,
                n_expert_rows_gate as i32,
                n_expert_rows_down as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// Resident expert FFN with DP4A (Q4_K × Q8_0, nosync)
/// 内部量化 x → Q8_0，用 DP4A kernel 做 gate/up/down matmul
pub fn expert_ffn_q4k_resident_dp4a(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    down_dtype: i32,
    expert_idx: usize,
    n_expert_rows_gate: usize,
    n_expert_rows_down: usize,
    x_q8_scratch: &CudaBuffer,
    act_q8_scratch: &CudaBuffer,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype, expert_idx, n_expert_rows_gate, n_expert_rows_down, x_q8_scratch, act_q8_scratch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_q4k_resident_dp4a(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                down_dtype,
                expert_idx as i32,
                n_expert_rows_gate as i32,
                n_expert_rows_down as i32,
                x_q8_scratch.ptr() as *mut u8,
                act_q8_scratch.ptr() as *mut u8,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// IQ3_XXS MMVQ fused gate+up+SiLU（decode 阶段, DP4A）
/// 一次 launch 完成 gate=@x_q8, up=@x_q8, act = SiLU(gate)*up。
/// gate_w/up_w 必须为 IQ3_XXS 三维专家权重；x_q8_stride_blocks=0 表示 gate/up 共享 x_q8。
/// y_buf: [n_experts * n_rows] f32 输出 act，y_byte_offset 为字节偏移。
#[cfg(not(cpu_only))]
pub fn mmvq_iq3xxs_moe_fused_gate_up_silu(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    x_q8_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    y_byte_offset: usize,
    n_rows: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    x_q8_stride_blocks: usize,
) -> Result<(), CudaError> {
    if gate_w.dtype != GpuDType::IQ3XXS || up_w.dtype != GpuDType::IQ3XXS {
        return Err(CudaError::NotAvailable);
    }
    if gate_w.n_blocks != up_w.n_blocks {
        return Err(CudaError::Other("gate/up n_blocks mismatch".to_string()));
    }
    let gate_ptr = gate_w.buffer.ptr() as *const c_void;
    let up_ptr = up_w.buffer.ptr() as *const c_void;
    let x_q8_ptr = x_q8_buf.ptr() as *const u8;
    let y_ptr = unsafe { (y_buf.ptr() as *mut u8).add(y_byte_offset) as *mut f32 };
    let expert_ptr = expert_indices_buf.ptr() as *const i32;
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu(
            gate_ptr, up_ptr, x_q8_ptr, y_ptr,
            gate_w.n_blocks as i32, n_rows as i32,
            expert_ptr, n_experts as i32, x_q8_stride_blocks as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// IQ3_XXS MMVQ fused down + weighted-sum（decode 阶段, DP4A）
/// 将 4 个专家的 down matvec 与 weighted sum 合并为单次 launch，
/// 避免写出 [top_k, n_embd] 中间结果再单独 axpy 的冗余访存。
/// down_w 必须为 IQ3_XXS 三维专家权重；act_q8 为 [n_experts, n_blocks] Q8_1 量化激活。
/// out_buf: [n_rows] f32，会被累加（调用前应清零）。
#[cfg(not(cpu_only))]
pub fn mmvq_iq3xxs_moe_down_weighted_sum(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    n_rows: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    act_q8_stride_blocks: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype != GpuDType::IQ3XXS {
        return Err(CudaError::NotAvailable);
    }
    let down_ptr = down_w.buffer.ptr() as *const c_void;
    let act_q8_ptr = act_q8_buf.ptr() as *const u8;
    let out_ptr = out_buf.ptr() as *mut f32;
    let expert_ptr = expert_indices_buf.ptr() as *const i32;
    let weights_ptr = expert_weights_buf.ptr() as *const f32;
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum(
            down_ptr, act_q8_ptr, out_ptr,
            down_w.n_blocks as i32, n_rows as i32,
            expert_ptr, n_experts as i32, act_q8_stride_blocks as i32,
            weights_ptr,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// IQ3_XXS 权重预展开为 Q8_0-like MMQ 布局（对齐 llama.cpp MMQ tile）。
/// src/dst 可为同一 GpuQuantWeight 的内部 buffer 或独立 CudaBuffer；
/// n_blocks 为 IQ3_XXS block 总数（= n_rows * n_blocks_per_row for 2D, 再乘 n_expert for 3D）。
#[cfg(not(cpu_only))]
pub fn transform_iq3xxs_to_mmq(
    src: &CudaBuffer,
    dst: &CudaBuffer,
    n_blocks: usize,
) -> Result<(), CudaError> {
    let expected_dst_bytes = n_blocks * 288;
    if dst.size() < expected_dst_bytes {
        return Err(CudaError::Other(format!(
            "transform_iq3xxs_to_mmq dst too small: {} < {}",
            dst.size(), expected_dst_bytes
        )));
    }
    let err = unsafe {
        ffi::moe_cuda_transform_iq3xxs_to_mmq(
            src.ptr() as *const c_void,
            dst.ptr() as *mut c_void,
            n_blocks as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// 展开后 IQ3_XXS 通用单矩阵 MMVQ（decode 单 token，无 expert 维度）。
#[cfg(not(cpu_only))]
pub fn mmvq_iq3xxs_mmq(
    weight_mmq: &CudaBuffer,
    x_q8_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    n_blocks: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3xxs_mmq(
            weight_mmq.ptr() as *const c_void,
            x_q8_buf.ptr() as *const u8,
            y_buf.ptr() as *mut f32,
            n_blocks as i32, n_rows as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// 展开后 IQ3_XXS MoE gate+up fused MMVQ（decode 阶段）。
/// gate_w/up_w 必须已完成 `transform_iq3xxs_to_mmq` 并拥有 `mmq_buffer`。
#[cfg(not(cpu_only))]
pub fn mmvq_iq3xxs_moe_fused_gate_up_silu_mmq(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    x_q8_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    y_byte_offset: usize,
    n_rows: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    x_q8_stride_blocks: usize,
) -> Result<(), CudaError> {
    if gate_w.dtype != GpuDType::IQ3XXS || up_w.dtype != GpuDType::IQ3XXS {
        return Err(CudaError::Other("gate/up must be IQ3XXS".to_string()));
    }
    let gate_mmq = gate_w.mmq_buffer.as_ref().ok_or_else(|| CudaError::Other("gate IQ3XXS mmq_buffer missing".to_string()))?;
    let up_mmq = up_w.mmq_buffer.as_ref().ok_or_else(|| CudaError::Other("up IQ3XXS mmq_buffer missing".to_string()))?;
    if gate_w.mmq_n_blocks != up_w.mmq_n_blocks {
        return Err(CudaError::Other("gate/up mmq_n_blocks mismatch".to_string()));
    }
    let gate_ptr = gate_mmq.ptr() as *const c_void;
    let up_ptr = up_mmq.ptr() as *const c_void;
    let x_q8_ptr = x_q8_buf.ptr() as *const u8;
    let y_ptr = unsafe { (y_buf.ptr() as *mut u8).add(y_byte_offset) as *mut f32 };
    let expert_ptr = expert_indices_buf.ptr() as *const i32;
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mmq(
            gate_ptr, up_ptr, x_q8_ptr, y_ptr,
            gate_w.n_blocks as i32, n_rows as i32,
            expert_ptr, n_experts as i32, x_q8_stride_blocks as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// 展开后 IQ3_XXS MoE down + weighted-sum MMVQ（decode 阶段）。
/// down_w 必须已完成 `transform_iq3xxs_to_mmq` 并拥有 `mmq_buffer`。
#[cfg(not(cpu_only))]
pub fn mmvq_iq3xxs_moe_down_weighted_sum_mmq(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    n_rows: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    act_q8_stride_blocks: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype != GpuDType::IQ3XXS {
        return Err(CudaError::Other("down must be IQ3XXS".to_string()));
    }
    let down_mmq = down_w.mmq_buffer.as_ref().ok_or_else(|| CudaError::Other("down IQ3XXS mmq_buffer missing".to_string()))?;
    let down_ptr = down_mmq.ptr() as *const c_void;
    let act_q8_ptr = act_q8_buf.ptr() as *const u8;
    let out_ptr = out_buf.ptr() as *mut f32;
    let expert_ptr = expert_indices_buf.ptr() as *const i32;
    let weights_ptr = expert_weights_buf.ptr() as *const f32;
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_mmq(
            down_ptr, act_q8_ptr, out_ptr,
            down_w.n_blocks as i32, n_rows as i32,
            expert_ptr, n_experts as i32, act_q8_stride_blocks as i32,
            weights_ptr,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// 展开后 IQ3_XXS MoE gate+up fused MMVQ (2 warps/row)
#[cfg(not(cpu_only))]
pub fn mmvq_iq3xxs_moe_fused_gate_up_silu_2w(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    x_q8_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    n_blocks: usize,
    n_rows: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    x_q8_stride_blocks: usize,
) -> Result<(), CudaError> {
    if gate_w.dtype != GpuDType::IQ3XXS || up_w.dtype != GpuDType::IQ3XXS {
        return Err(CudaError::Other("gate/up must be IQ3XXS".to_string()));
    }
    let gate_mmq = gate_w.mmq_buffer.as_ref().ok_or_else(|| CudaError::Other("gate IQ3XXS mmq_buffer missing".to_string()))?;
    let up_mmq = up_w.mmq_buffer.as_ref().ok_or_else(|| CudaError::Other("up IQ3XXS mmq_buffer missing".to_string()))?;
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_2w(
            gate_mmq.ptr() as *const c_void, up_mmq.ptr() as *const c_void,
            x_q8_buf.ptr() as *const u8, y_buf.ptr() as *mut f32,
            n_blocks as i32, n_rows as i32,
            expert_indices_buf.ptr() as *const i32, n_experts as i32, x_q8_stride_blocks as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// 展开后 IQ3_XXS MoE down + weighted-sum MMVQ (2 warps/row)
#[cfg(not(cpu_only))]
pub fn mmvq_iq3xxs_moe_down_weighted_sum_2w(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    n_rows: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    act_q8_stride_blocks: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype != GpuDType::IQ3XXS {
        return Err(CudaError::Other("down must be IQ3XXS".to_string()));
    }
    let down_mmq = down_w.mmq_buffer.as_ref().ok_or_else(|| CudaError::Other("down IQ3XXS mmq_buffer missing".to_string()))?;
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_2w(
            down_mmq.ptr() as *const c_void, act_q8_buf.ptr() as *const u8, out_buf.ptr() as *mut f32,
            down_w.n_blocks as i32, n_rows as i32,
            expert_indices_buf.ptr() as *const i32, n_experts as i32, act_q8_stride_blocks as i32,
            expert_weights_buf.ptr() as *const f32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// 展开后 IQ3_XXS 通用单矩阵 MMVQ MMA（decode 单 token，无 expert 维度）。
/// 要求 sm_80+ (Ampere/Blackwell)。
#[cfg(not(cpu_only))]
pub fn mmvq_iq3xxs_mmq_mma(
    weight_mmq: &CudaBuffer,
    x_q8_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    n_blocks: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3xxs_mmq_mma(
            weight_mmq.ptr() as *const c_void,
            x_q8_buf.ptr() as *const u8,
            y_buf.ptr() as *mut f32,
            n_blocks as i32, n_rows as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// 展开后 IQ3_XXS MoE gate+up fused MMVQ MMA（decode 阶段，Tensor Core）。
/// gate_w/up_w 必须已完成 `transform_iq3xxs_to_mmq` 并拥有 `mmq_buffer`。
#[cfg(not(cpu_only))]
pub fn mmvq_iq3xxs_moe_fused_gate_up_silu_mma(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    x_q8_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    y_byte_offset: usize,
    n_rows: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    x_q8_stride_blocks: usize,
) -> Result<(), CudaError> {
    if gate_w.dtype != GpuDType::IQ3XXS || up_w.dtype != GpuDType::IQ3XXS {
        return Err(CudaError::Other("gate/up must be IQ3XXS".to_string()));
    }
    let gate_mmq = gate_w.mmq_buffer.as_ref().ok_or_else(|| CudaError::Other("gate IQ3XXS mmq_buffer missing".to_string()))?;
    let up_mmq = up_w.mmq_buffer.as_ref().ok_or_else(|| CudaError::Other("up IQ3XXS mmq_buffer missing".to_string()))?;
    if gate_w.mmq_n_blocks != up_w.mmq_n_blocks {
        return Err(CudaError::Other("gate/up mmq_n_blocks mismatch".to_string()));
    }
    let gate_ptr = gate_mmq.ptr() as *const c_void;
    let up_ptr = up_mmq.ptr() as *const c_void;
    let x_q8_ptr = x_q8_buf.ptr() as *const u8;
    let y_ptr = unsafe { (y_buf.ptr() as *mut u8).add(y_byte_offset) as *mut f32 };
    let expert_ptr = expert_indices_buf.ptr() as *const i32;
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mma(
            gate_ptr, up_ptr, x_q8_ptr, y_ptr,
            gate_w.n_blocks as i32, n_rows as i32,
            expert_ptr, n_experts as i32, x_q8_stride_blocks as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// IQ3_S MMVQ fused gate+up+SiLU（decode 阶段, DP4A）
/// 一次 launch 完成 gate=@x_q8, up=@x_q8, act = SiLU(gate)*up。
/// gate_w/up_w 必须为 IQ3_S 三维专家权重；x_q8_stride_blocks=0 表示 gate/up 共享 x_q8。
/// y_buf: [n_experts * n_rows] f32 输出 act，y_byte_offset 为字节偏移。
#[cfg(not(cpu_only))]
pub fn mmvq_iq3s_moe_fused_gate_up_silu(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    x_q8_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    y_byte_offset: usize,
    n_rows: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    x_q8_stride_blocks: usize,
) -> Result<(), CudaError> {
    if gate_w.dtype != GpuDType::IQ3S || up_w.dtype != GpuDType::IQ3S {
        return Err(CudaError::NotAvailable);
    }
    if gate_w.n_blocks != up_w.n_blocks {
        return Err(CudaError::Other("gate/up n_blocks mismatch".to_string()));
    }
    let gate_ptr = gate_w.buffer.ptr() as *const c_void;
    let up_ptr = up_w.buffer.ptr() as *const c_void;
    let x_q8_ptr = x_q8_buf.ptr() as *const u8;
    let y_ptr = unsafe { (y_buf.ptr() as *mut u8).add(y_byte_offset) as *mut f32 };
    let expert_ptr = expert_indices_buf.ptr() as *const i32;
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq3s_moe_fused_gate_up_silu(
            gate_ptr, up_ptr, x_q8_ptr, y_ptr,
            gate_w.n_blocks as i32, n_rows as i32,
            expert_ptr, n_experts as i32, x_q8_stride_blocks as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// IQ4_XS MMVQ fused gate+up+SiLU（decode 阶段）
/// 一次 launch 完成 gate=@x, up=@x, act = SiLU(gate)*up。
/// gate_w/up_w 必须为 IQ4_XS 三维专家权重；x_stride=0 表示 gate/up 共享 x。
/// y_buf: [n_experts * n_rows] f32 输出 act，y_byte_offset 为字节偏移。
pub fn mmvq_iq4xs_moe_fused_gate_up_silu(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    y_byte_offset: usize,
    n_rows: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    x_stride: usize,
) -> Result<(), CudaError> {
    if gate_w.dtype != GpuDType::IQ4XS || up_w.dtype != GpuDType::IQ4XS {
        return Err(CudaError::NotAvailable);
    }
    if gate_w.n_blocks != up_w.n_blocks {
        return Err(CudaError::Other("gate/up n_blocks mismatch".to_string()));
    }
    let gate_ptr = gate_w.buffer.ptr() as *const c_void;
    let up_ptr = up_w.buffer.ptr() as *const c_void;
    let x_ptr = x_buf.ptr() as *const f32;
    let y_ptr = unsafe { (y_buf.ptr() as *mut u8).add(y_byte_offset) as *mut f32 };
    let expert_ptr = expert_indices_buf.ptr() as *const i32;
    let err = unsafe {
        ffi::moe_cuda_mmvq_iq4xs_moe_fused_gate_up_silu(
            gate_ptr, up_ptr, x_ptr, y_ptr,
            gate_w.n_blocks as i32, n_rows as i32,
            expert_ptr, n_experts as i32, x_stride as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

/// 批量专家 FFN with DP4A (4 专家并行, x 量化仅 1 次, nosync)
/// expert_indices_buf: [n_experts] i32 device buffer (选中专家索引)
/// y_buf: [n_experts * n_embd] f32 (contiguous output)
/// scratch_buf: [2 * n_experts * n_ff_exp] f32 (gate_out + up_out)
/// x_q8_scratch: [n_blocks_x * 8 * 34] bytes (shared)
/// act_q8_scratch: [n_experts * n_blocks_down * 8 * 34] bytes (per-expert)
pub fn expert_ffn_q4k_resident_dp4a_batch(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    down_dtype: i32,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    n_expert_rows_gate: usize,
    n_expert_rows_down: usize,
    x_q8_scratch: &CudaBuffer,
    act_q8_scratch: &CudaBuffer,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype, expert_indices_buf, n_experts, n_expert_rows_gate, n_expert_rows_down, x_q8_scratch, act_q8_scratch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_q4k_resident_dp4a_batch(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                down_dtype,
                expert_indices_buf.ptr() as *const i32,
                n_experts as i32,
                n_expert_rows_gate as i32,
                n_expert_rows_down as i32,
                x_q8_scratch.ptr() as *mut u8,
                act_q8_scratch.ptr() as *mut u8,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// 批量专家 FFN with DP4A (Q4_K × Q8_1, 预计算 sum 优化版, nosync)
/// 替代 expert_ffn_q4k_resident_dp4a_batch, 使用 Q8_1 预计算 sum
/// 优势: Q8_1 预计算 s, 消除 sum(q8) DP4A (gate+up 各省 2 DP4A/线程/block)
/// 结构: 8 线程/行, 16 行/block = 128 线程 (对比 Q8_0 版 32 线程/行, 512 线程)
/// expert_indices_buf: [n_experts] i32 device buffer (选中专家索引)
/// y_buf: [n_experts * n_embd] f32 (contiguous output)
/// scratch_buf: [n_experts * n_ff_exp] f32 (act = SiLU(gate)*up)
/// x_q8_scratch: [n_blocks_x * 8 * 36] bytes (shared)
/// act_q8_scratch: [n_experts * n_blocks_down * 8 * 36] bytes (per-expert)
pub fn expert_ffn_q4k_q8_1_resident_dp4a_batch(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    down_dtype: i32,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    n_expert_rows_gate: usize,
    n_expert_rows_down: usize,
    x_q8_scratch: &CudaBuffer,
    act_q8_scratch: &CudaBuffer,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype, expert_indices_buf, n_experts, n_expert_rows_gate, n_expert_rows_down, x_q8_scratch, act_q8_scratch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_q4k_q8_1_resident_dp4a_batch(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                down_dtype,
                expert_indices_buf.ptr() as *const i32,
                n_experts as i32,
                n_expert_rows_gate as i32,
                n_expert_rows_down as i32,
                x_q8_scratch.ptr() as *mut u8,
                act_q8_scratch.ptr() as *mut u8,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// F16 × F32 矩阵-向量乘 (y = W @ x)
/// W: row-major F16 [n_rows, n_cols] on GPU
/// x_buf: F32 [n_cols] on GPU
/// y_buf: F32 [n_rows] on GPU
/// Nosync: does NOT call cudaDeviceSynchronize.
pub fn matmul_f16(
    w_buf: &CudaBuffer,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    n_rows: usize,
    n_cols: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (w_buf, x_buf, y_buf, n_rows, n_cols); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_matmul_f16(
                w_buf.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                n_rows as i32,
                n_cols as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// W: row-major F32 [n_rows, n_cols] on GPU
/// x_buf: F32 [n_cols] on GPU
/// y_buf: F32 [n_rows] on GPU
/// Nosync: does NOT call cudaDeviceSynchronize.
pub fn matmul_f32(
    w_buf: &CudaBuffer,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    n_rows: usize,
    n_cols: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (w_buf, x_buf, y_buf, n_rows, n_cols); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_matmul_f32(
                w_buf.ptr() as *const f32,
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                n_rows as i32,
                n_cols as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// 批量专家 FFN with DP4A (非居民 L1-L5 路径, 指针数组版, nosync)
/// gate_ptrs_buf/up_ptrs_buf/down_ptrs_buf: [n_experts] device array of weight pointers
/// 每个专家的权重在独立 GPU 缓冲区 (per-rank upload)
/// y_buf: [n_experts * n_embd] f32 (contiguous output)
/// scratch_buf: [2 * n_experts * n_ff_exp] f32 (gate_out + up_out)
/// x_q8_scratch: [n_blocks_x * 8 * 34] bytes (shared, 1 次)
/// act_q8_scratch: [n_experts * n_blocks_down * 8 * 34] bytes (per-expert)
pub fn expert_ffn_q4k_dp4a_batch_ptrs(
    gate_ptrs_buf: &CudaBuffer,
    up_ptrs_buf: &CudaBuffer,
    down_ptrs_buf: &CudaBuffer,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    down_dtype: i32,
    n_experts: usize,
    x_q8_scratch: &CudaBuffer,
    act_q8_scratch: &CudaBuffer,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_ptrs_buf, up_ptrs_buf, down_ptrs_buf, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype, n_experts, x_q8_scratch, act_q8_scratch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_q4k_dp4a_batch_ptrs(
                gate_ptrs_buf.ptr() as *const *const c_void,
                up_ptrs_buf.ptr() as *const *const c_void,
                down_ptrs_buf.ptr() as *const *const c_void,
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                down_dtype,
                n_experts as i32,
                x_q8_scratch.ptr() as *mut u8,
                act_q8_scratch.ptr() as *mut u8,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

// ============================================================
// GPU 全流程化 nosync 内核包装
// ============================================================

/// GPU RMSNorm（不同步）：x[i] = (x[i] / rms) * w[i]
pub fn rms_norm_nosync(x: &CudaBuffer, w: &CudaBuffer, n: usize, eps: f32) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, w, n, eps); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_rms_norm_nosync(x.ptr() as *mut f32, w.ptr() as *const f32, n as i32, eps)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P5: 融合 add_rmsnorm (不同步)
///   res[i] += a[i];
///   h[i]   = (res[i] / rms) * w[i], rms = sqrt(sum(res^2)/n + eps)
/// 等价于 axpy + copy + rmsnorm 三次 launch 合并为单次，
/// 主要用于 decoder layer 中 attention-out -> ffn-norm 路径。
pub fn add_rmsnorm_nosync(
    a: &CudaBuffer, w: &CudaBuffer,
    res: &CudaBuffer, h: &CudaBuffer,
    n: usize, eps: f32,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (a, w, res, h, n, eps); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_add_rmsnorm_nosync(
                a.ptr() as *const f32, w.ptr() as *const f32,
                res.ptr() as *mut f32, h.ptr() as *mut f32, n as i32, eps,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P5: 融合 copy_rmsnorm (不同步)
///   h[i] = (x[i] / rms) * w[i], rms = sqrt(sum(x^2)/n + eps)
/// 等价于 copy(x → h) + rmsnorm(h, w) 两次 launch 合并为单次，
/// 不修改 x (residual 保持原值)。主要用于 decoder layer 起始点。
pub fn copy_rmsnorm_nosync(
    x: &CudaBuffer, w: &CudaBuffer,
    h: &CudaBuffer, n: usize, eps: f32,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, w, h, n, eps); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_copy_rmsnorm_nosync(
                x.ptr() as *const f32, w.ptr() as *const f32,
                h.ptr() as *mut f32, n as i32, eps,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// Batch RMSNorm（不同步）：x 为 [batch, n] 行主序连续存储
pub fn rms_norm_nosync_batch(x: &CudaBuffer, w: &CudaBuffer, n: usize, eps: f32, batch: usize) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, w, n, eps, batch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_rms_norm_nosync_batch(x.ptr() as *mut f32, w.ptr() as *const f32, n as i32, eps, batch as i32)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// Batch RMSNorm with row stride and offset：对每行的子段 [offset, offset+n) 做 RMSNorm。
/// x: [batch, row_stride] 行主序；只修改 x[b * row_stride + offset + i]。
pub fn rms_norm_nosync_batch_offset(
    x: &CudaBuffer, w: &CudaBuffer, n: usize, row_stride: usize, offset: usize, eps: f32, batch: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, w, n, row_stride, offset, eps, batch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        if batch == 0 || n == 0 { return Ok(()); }
        let err = unsafe {
            ffi::moe_cuda_rms_norm_nosync_batch_offset(
                x.ptr() as *mut f32, w.ptr() as *const f32,
                n as i32, row_stride as i32, offset as i32, eps, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU RoPE（不同步）：对 x 应用旋转位置编码
pub fn rope_norm_nosync(x: &CudaBuffer, pos: f32, n: usize, freq_base: f32) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, pos, n, freq_base); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_rope_norm_nosync(x.ptr() as *mut f32, pos, n as i32, freq_base)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU RoPE（不同步，带字节偏移）：对 x + byte_offset 应用旋转位置编码
pub fn rope_norm_nosync_offset(x: &CudaBuffer, pos: f32, n: usize, freq_base: f32, byte_offset: usize) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, pos, n, freq_base, byte_offset); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_rope_norm_nosync_offset(x.ptr() as *mut f32, pos, n as i32, freq_base, byte_offset as i32)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// 批量化 GPU RoPE（不同步）：对所有 head 的 rope 部分一次性应用 RoPE
pub fn rope_norm_nosync_multi_head(
    x: &CudaBuffer, pos: f32, n: usize, freq_base: f32,
    n_head: usize, head_dim_mla: usize, nope_dim: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, pos, n, freq_base, n_head, head_dim_mla, nope_dim); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_rope_norm_nosync_multi_head(
                x.ptr() as *mut f32, pos, n as i32, freq_base,
                n_head as i32, head_dim_mla as i32, nope_dim as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// Batch GPU RoPE（不同步）：对 [batch, row_stride] 每行 offset 处 rope_dim 个元素应用 RoPE
/// pos_buf: [batch] i32 on GPU
pub fn rope_norm_nosync_batch(
    x: &CudaBuffer, pos_buf: &CudaBuffer, rope_dim: usize, freq_base: f32,
    offset: usize, row_stride: usize, batch: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, pos_buf, rope_dim, freq_base, offset, row_stride, batch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_rope_norm_nosync_batch(
                x.ptr() as *mut f32, pos_buf.ptr() as *const i32,
                rope_dim as i32, freq_base,
                offset as i32, row_stride as i32, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// 组装 q_full（不同步）：将 k_b 吸收后的 q 和 rope 部分组装为 q_full
pub fn assemble_q_full_nosync(
    q_buf: &CudaBuffer, absorbed: &CudaBuffer, rope_temp: &CudaBuffer,
    n_head: usize, q_dim: usize, head_dim_mla: usize,
    kv_lora: usize, nope_dim: usize, rope_dim: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (q_buf, absorbed, rope_temp, n_head, q_dim, head_dim_mla, kv_lora, nope_dim, rope_dim); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_assemble_q_full_nosync(
                q_buf.ptr() as *mut f32,
                absorbed.ptr() as *const f32,
                rope_temp.ptr() as *mut f32,
                n_head as i32, q_dim as i32, head_dim_mla as i32,
                kv_lora as i32, nope_dim as i32, rope_dim as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// Batch 组装 q_full（不同步）：q_buf[b, h, :] = [absorbed | rope]
/// q_buf: [batch, n_head, q_dim]（输入含各 head 的 rope 部分，输出覆盖为 q_full）
/// absorbed: [batch, n_head, kv_lora]
/// rope_temp: [batch, n_head, rope_dim] 临时缓冲区
pub fn assemble_q_full_nosync_batch(
    q_buf: &CudaBuffer, absorbed: &CudaBuffer, rope_temp: &CudaBuffer,
    n_head: usize, q_dim: usize, head_dim_mla: usize,
    kv_lora: usize, nope_dim: usize, rope_dim: usize,
    batch: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (q_buf, absorbed, rope_temp, n_head, q_dim, head_dim_mla, kv_lora, nope_dim, rope_dim, batch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        if batch == 0 { return Ok(()); }
        let err = unsafe {
            ffi::moe_cuda_assemble_q_full_nosync_batch(
                q_buf.ptr() as *mut f32,
                absorbed.ptr() as *const f32,
                rope_temp.ptr() as *mut f32,
                n_head as i32, q_dim as i32, head_dim_mla as i32,
                kv_lora as i32, nope_dim as i32, rope_dim as i32, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU Softmax（不同步）：x[i] = exp(x[i] - max) / sum
pub fn softmax_nosync(x: &CudaBuffer, n: usize) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, n); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_softmax_nosync(x.ptr() as *mut f32, n as i32)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU Sigmoid（不同步）：x[i] = 1 / (1 + exp(-x[i]))
pub fn sigmoid_nosync(x: &CudaBuffer, n: usize) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, n); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_sigmoid_nosync(x.ptr() as *mut f32, n as i32)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU MoE 路由 + top-k 选择（不同步）
/// probs: [n_expert] sigmoid 概率（GPU 输入）
/// exp_probs_b: [n_expert] 可选 bias（GPU 输入，None 表示不使用）
/// indices_out: [top_k] 选中专家索引（GPU 输出）
/// weights_out: [top_k] 归一化权重（GPU 输出）
pub fn route_topk_nosync(
    probs: &CudaBuffer,
    exp_probs_b: Option<&CudaBuffer>,
    indices_out: &CudaBuffer,
    weights_out: &CudaBuffer,
    n_expert: usize,
    top_k: usize,
    w_scale: f32,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (probs, exp_probs_b, indices_out, weights_out, n_expert, top_k, w_scale); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let exp_probs_b_ptr = exp_probs_b.map(|b| b.ptr() as *const f32).unwrap_or(std::ptr::null());
        let err = unsafe {
            ffi::moe_cuda_route_topk_nosync(
                probs.ptr() as *const f32,
                exp_probs_b_ptr,
                indices_out.ptr() as *mut i32,
                weights_out.ptr() as *mut f32,
                n_expert as i32,
                top_k as i32,
                w_scale,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// 融合路由: sigmoid + top-k + weight_norm 单 kernel（对标 llama.cpp topk_moe_cuda）
/// logits: [n_expert] 原始路由 logits（GPU，会被 in-place 覆盖）
/// use_norm: 是否对权重做归一化
pub fn fused_route_topk_nosync(
    logits: &CudaBuffer,
    exp_probs_b: Option<&CudaBuffer>,
    indices_out: &CudaBuffer,
    weights_out: &CudaBuffer,
    n_expert: usize,
    top_k: usize,
    w_scale: f32,
    use_norm: bool,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (logits, exp_probs_b, indices_out, weights_out, n_expert, top_k, w_scale, use_norm); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let exp_probs_b_ptr = exp_probs_b.map(|b| b.ptr() as *const f32).unwrap_or(std::ptr::null());
        let err = unsafe {
            ffi::moe_cuda_fused_route_topk_nosync(
                logits.ptr() as *mut f32,
                exp_probs_b_ptr,
                indices_out.ptr() as *mut i32,
                weights_out.ptr() as *mut f32,
                n_expert as i32,
                top_k as i32,
                w_scale,
                if use_norm { 1 } else { 0 },
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU axpy（不同步）：y[i] += alpha * x[i]
pub fn axpy_nosync(x: &CudaBuffer, y: &CudaBuffer, n: usize, alpha: f32) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, y, n, alpha); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_axpy_nosync(x.ptr() as *const f32, y.ptr() as *mut f32, n as i32, alpha)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// 批量 axpy（不同步）：y[i] += sum_e(weights[e] * x[e*n + i])
/// x: [n_experts * n] f32 (contiguous), weights: [n_experts] f32, y: [n] f32
pub fn batched_axpy_nosync(
    x: &CudaBuffer, y: &CudaBuffer, weights: &CudaBuffer, n: usize, n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, y, weights, n, n_experts); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_batched_axpy_nosync(
                x.ptr() as *const f32, y.ptr() as *mut f32,
                weights.ptr() as *const f32, n as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// Batch axpy（不同步）：y[b*n + i] += alpha * x[b*n + i]
/// x, y: [batch, n] f32 行主序连续存储。
pub fn axpy_batch_nosync(
    x: &CudaBuffer, y: &CudaBuffer, n: usize, alpha: f32, batch: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (x, y, n, alpha, batch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_axpy_batch_nosync(
                x.ptr() as *const f32, y.ptr() as *mut f32,
                n as i32, alpha, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// Batch SiLU * up（不同步）：gate[b*n + i] = SiLU(gate[b*n + i]) * up[b*n + i]
/// gate, up: [batch, n] f32 行主序连续存储；结果写入 gate。
pub fn silu_mul_batch_nosync(
    gate: &CudaBuffer, up: &CudaBuffer, n: usize, batch: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate, up, n, batch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_silu_mul_batch_nosync(
                gate.ptr() as *mut f32, up.ptr() as *const f32,
                n as i32, batch as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU add（不同步）：dst[i] = a[i] + b[i]
pub fn add_nosync(a: &CudaBuffer, b: &CudaBuffer, dst: &CudaBuffer, n: usize) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (a, b, dst, n); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_add_nosync(a.ptr() as *const f32, b.ptr() as *const f32, dst.ptr() as *mut f32, n as i32)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU SiLU * up（不同步，原地）：gate[i] = SiLU(gate[i]) * up[i]
pub fn silu_mul_inplace_buf(gate: &CudaBuffer, up: &CudaBuffer, n: usize) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate, up, n); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_silu_mul_inplace(gate.ptr() as *mut f32, up.ptr() as *const f32, n as i32)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// 批量 SiLU * up（不同步，原地）：gate[e*n+i] = silu(gate[e*n+i]) * up[e*n+i]
/// 用于批量专家 FFN: 1 次 launch 处理所有专家。
/// gate/up 共享同一 scratch 缓冲区，通过字节偏移区分:
///   gate 区域: scratch[gate_byte_offset .. gate_byte_offset + n_experts*n*4]
///   up 区域:   scratch[up_byte_offset   .. up_byte_offset   + n_experts*n*4]
/// 两者均为 [n_experts * n] f32 连续布局。
pub fn silu_mul_inplace_batch(
    scratch: &CudaBuffer,
    gate_byte_offset: usize,
    up_byte_offset: usize,
    n: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (scratch, gate_byte_offset, up_byte_offset, n, n_experts); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let base = scratch.ptr() as *mut u8;
        let gate_ptr = unsafe { base.add(gate_byte_offset) as *mut f32 };
        let up_ptr = unsafe { base.add(up_byte_offset) as *const f32 };
        let err = unsafe {
            ffi::moe_cuda_silu_mul_inplace_batch(gate_ptr, up_ptr, n as i32, n_experts as i32)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// IQ MMQ kernel 每 block 处理的行数 (与 cuda/moe_kernels.cu 保持一致)
pub const MMQ_Q8_1_ROWS_PER_BLOCK: usize = 16;

/// IQ GpuDType → MMQ 模板 dispatch 整数 (0=IQ3_XXS, 1=IQ3_S, 2=IQ4_XS, 3=IQ4_NL)
/// P0-1: IQ4_NL 已支持, 通过专用 4W kernel 路径 (block 32 elem / 18B / 1 个 Q8_1 subblock)
pub fn iq_dtype_to_mmq_code(dtype: GpuDType) -> Option<i32> {
    match dtype {
        GpuDType::IQ3XXS => Some(0),
        GpuDType::IQ3S => Some(1),
        GpuDType::IQ4XS => Some(2),
        GpuDType::IQ4NL => Some(3),
        _ => None,
    }
}

/// 批量专家 IQ FFN with MMQ(DP4A) — 大批次高性能计算内核
///
/// 16 行/block × 32 线程/行 = 512 线程, shared memory 缓存 x_q8_1, DP4A 整数点积。
/// 融合 gate+up+SiLU 单次 launch 完成, 消除 gate/up 分别加载 x_q8 的冗余。
/// Nosync: 不调用 cudaDeviceSynchronize (调用方按需 sync)。
///
/// 流程: quantize x → fused gate+up+silu → quantize act → down MMQ
///
/// 参数:
///   gate_w/up_w/down_w: 完整 3D 专家权重 [n_experts_total * n_rows * n_blocks * block_bytes]
///   x_buf: [n_embd] f32 输入
///   y_buf: [n_experts * n_embd] f32 contiguous down 输出 (供 batched_axpy 累加)
///   scratch_buf: [n_experts * n_ff_exp] f32 (act = SiLU(gate)*up 中间结果)
///   expert_indices_buf: [n_experts] i32 device array (选中专家索引)
///   x_q8_scratch: [n_blocks_x * 8 * 36] bytes (gate/up 输入量化, 共享)
///   act_q8_scratch: [n_experts * n_blocks_down * 8 * 36] bytes (per-expert down 输入量化)
///   gate_iq_dtype/down_iq_dtype: GpuDType (IQ3XXS/IQ3S/IQ4XS)
pub fn expert_ffn_iq_q8_1_mmq_batch(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    gate_iq_dtype: GpuDType,
    down_iq_dtype: GpuDType,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    x_q8_scratch: &CudaBuffer,
    act_q8_scratch: &CudaBuffer,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, gate_iq_dtype, down_iq_dtype, expert_indices_buf, n_experts, x_q8_scratch, act_q8_scratch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let gate_code = iq_dtype_to_mmq_code(gate_iq_dtype)
            .ok_or_else(|| CudaError::Other(format!("gate dtype {:?} 不支持 MMQ", gate_iq_dtype)))?;
        let down_code = iq_dtype_to_mmq_code(down_iq_dtype)
            .ok_or_else(|| CudaError::Other(format!("down dtype {:?} 不支持 MMQ", down_iq_dtype)))?;
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_iq_q8_1_mmq_batch(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                gate_code,
                down_code,
                expert_indices_buf.ptr() as *const i32,
                n_experts as i32,
                x_q8_scratch.ptr() as *mut u8,
                act_q8_scratch.ptr() as *mut u8,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// 共享专家 mixed-dtype fused FFN (P0-Mixed)
///
/// 适用场景: gate/up 为 IQ type (IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL),
///          down 为 Q4_K/Q5_K/Q6_K/Q8_0 (非 IQ).
/// 替代原 3-launch fallback 路径 (gate+up+silu_mul+down), 融合 gate+up+SiLU 为单 kernel.
///
/// 流程: quantize x → fused gate+up+SiLU (IQ kernel) → quantize act → down matmul (Q*_K kernel)
///
/// n_experts 必须 = 1 (共享专家为单 expert).
/// y_buf:    [n_embd] f32 (down 输出)
/// scratch:  [n_ff_exp] f32 (SiLU(gate)*up 中间结果)
/// x_q8_scratch:  [n_blocks_x * (1 or 8) * 36] bytes (Q8_1)
/// act_q8_scratch:[n_blocks_down * 8 * 36] bytes (Q8_1 for Q4K/Q5K, Q8_0 for Q6K/Q8_0)
pub fn expert_ffn_mixed_q8_1(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    gate_iq_dtype: GpuDType,
    down_dtype: GpuDType,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    x_q8_scratch: &CudaBuffer,
    act_q8_scratch: &CudaBuffer,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, gate_iq_dtype, down_dtype, expert_indices_buf, n_experts, x_q8_scratch, act_q8_scratch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let gate_code = iq_dtype_to_mmq_code(gate_iq_dtype)
            .ok_or_else(|| CudaError::Other(format!("gate dtype {:?} 不支持 MMQ", gate_iq_dtype)))?;
        // down 支持 Q4K/Q5K/Q6K/Q8_0: 映射到 0/1/2/3
        let down_code = match down_dtype {
            GpuDType::Q4K => 0,
            GpuDType::Q5K => 1,
            GpuDType::Q6K => 2,
            GpuDType::Q8_0 => 3,
            _ => return Err(CudaError::Other(format!("down dtype {:?} 不支持 mixed fused", down_dtype))),
        };
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_mixed_q8_1(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                gate_code,
                down_code,
                expert_indices_buf.ptr() as *const i32,
                n_experts as i32,
                x_q8_scratch.ptr() as *mut u8,
                act_q8_scratch.ptr() as *mut u8,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// MoE FFN MMA Tensor Core batch (decode 路径, 对标 llama-cli mul_mat_q)
/// 流程: quantize x → Q8_1 MMQ → gate/up MMA → SiLU → quantize act → Q8_1 MMQ → down MMA
///
/// 参数:
///   x_mmq_scratch: [n_blocks_x * 2 * 144] bytes (Q8_1 MMQ 布局, gate/up 共享)
///   act_mmq_scratch: [n_experts * n_blocks_down * 2 * 144] bytes (per-expert Q8_1 MMQ)
///   scratch_buf 需 2 * n_experts * n_ff_exp f32 (gate + up 中间结果)
///   其余参数同 expert_ffn_iq_q8_1_mmq_batch
pub fn expert_ffn_iq_mma_moe_batch(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_x: usize,
    n_blocks_down: usize,
    gate_iq_dtype: GpuDType,
    down_iq_dtype: GpuDType,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    x_q8_scratch: &CudaBuffer,
    x_mmq_scratch: &CudaBuffer,
    act_q8_scratch: &CudaBuffer,
    act_mmq_scratch: &CudaBuffer,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, scratch_buf, n_ff_exp, n_embd, n_blocks_x, n_blocks_down, gate_iq_dtype, down_iq_dtype, expert_indices_buf, n_experts, x_q8_scratch, x_mmq_scratch, act_q8_scratch, act_mmq_scratch); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let gate_code = iq_dtype_to_mmq_code(gate_iq_dtype)
            .ok_or_else(|| CudaError::Other(format!("gate dtype {:?} 不支持 MMA", gate_iq_dtype)))?;
        let down_code = iq_dtype_to_mmq_code(down_iq_dtype)
            .ok_or_else(|| CudaError::Other(format!("down dtype {:?} 不支持 MMA", down_iq_dtype)))?;
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_iq_mma_moe_batch(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                scratch_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_x as i32,
                n_blocks_down as i32,
                gate_code,
                down_code,
                expert_indices_buf.ptr() as *const i32,
                n_experts as i32,
                x_q8_scratch.ptr() as *mut u8,
                x_mmq_scratch.ptr() as *mut u8,
                act_q8_scratch.ptr() as *mut u8,
                act_mmq_scratch.ptr() as *mut u8,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// MoE FFN 融合函数 (P0 优化): quantize x → fused gate+up+silu →
/// quantize act → down MMQ → weighted y，直接累加到 y 无需额外 axpy。
pub fn expert_ffn_iq_fused(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    down_w: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_buf: &CudaBuffer,
    n_ff_exp: usize,
    n_embd: usize,
    n_blocks_gate: usize,
    n_blocks_down: usize,
    gate_iq_dtype: GpuDType,
    down_iq_dtype: GpuDType,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
    x_q8_scratch: &CudaBuffer,
    act_q8_scratch: &CudaBuffer,
    scratch: &CudaBuffer,
    y_buf_expert: &CudaBuffer,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (gate_w, up_w, down_w, x_buf, y_buf, n_ff_exp, n_embd, n_blocks_gate, n_blocks_down, gate_iq_dtype, down_iq_dtype, expert_indices_buf, n_experts, expert_weights_buf, x_q8_scratch, act_q8_scratch, scratch, y_buf_expert); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let gate_code = iq_dtype_to_mmq_code(gate_iq_dtype)
            .ok_or_else(|| CudaError::Other(format!("gate dtype {:?} 不支持融合", gate_iq_dtype)))?;
        let down_code = iq_dtype_to_mmq_code(down_iq_dtype)
            .ok_or_else(|| CudaError::Other(format!("down dtype {:?} 不支持融合", down_iq_dtype)))?;
        let err = unsafe {
            ffi::moe_cuda_expert_ffn_iq_fused(
                gate_w.buffer.ptr(),
                up_w.buffer.ptr(),
                down_w.buffer.ptr(),
                x_buf.ptr() as *const f32,
                y_buf.ptr() as *mut f32,
                n_ff_exp as i32,
                n_embd as i32,
                n_blocks_gate as i32,
                n_blocks_down as i32,
                gate_code,
                down_code,
                expert_indices_buf.ptr() as *const i32,
                n_experts as i32,
                expert_weights_buf.ptr() as *const f32,
                x_q8_scratch.ptr() as *mut u8,
                act_q8_scratch.ptr() as *mut u8,
                scratch.ptr() as *mut f32,
                y_buf_expert.ptr() as *mut f32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU copy（不同步）：dst[i] = src[i]
pub fn copy_nosync(src: &CudaBuffer, dst: &CudaBuffer, n: usize) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (src, dst, n); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_copy_nosync(src.ptr() as *const f32, dst.ptr() as *mut f32, n as i32)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU copy with byte offsets（不同步）：dst[dst_off/4 + i] = src[src_off/4 + i]
/// 替换同步 cudaMemcpy D2D，启用 kernel pipelining。
pub fn copy_nosync_offset(
    src: &CudaBuffer,
    dst: &CudaBuffer,
    n: usize,
    src_byte_offset: usize,
    dst_byte_offset: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (src, dst, n, src_byte_offset, dst_byte_offset); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_copy_nosync_offset(
                src.ptr() as *const f32,
                dst.ptr() as *mut f32,
                n as i32,
                src_byte_offset as i32,
                dst_byte_offset as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU MLA Attention（不同步）：单 token 的 Multi-head Latent Attention。
///
/// 对 KV 缓存执行 MLA 注意力计算：
/// - q_full: [n_head * q_dim] 查询向量（GPU 上）
/// - kv_cache: [cache_len * row_width] 压缩 KV 缓存（GPU 上）
/// - kqv: [n_head * kv_lora] 输出（GPU 上）
/// - cache_len: 缓存的 token 数
/// - n_head: 注意力头数（20）
/// - q_dim: 查询/键维度 = kv_lora + rope_dim（576）
/// - kv_lora: 压缩 KV 维度（512）
/// - row_width: KV 缓存行宽 = kv_lora + rope_dim（576）
/// - kq_scale: 注意力分数缩放因子 = 1/sqrt(q_dim)
pub fn mla_attention_nosync(
    q_full: &CudaBuffer,
    kv_cache: &CudaBuffer,
    kqv: &CudaBuffer,
    cache_len: usize,
    n_head: usize,
    q_dim: usize,
    kv_lora: usize,
    row_width: usize,
    kq_scale: f32,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (q_full, kv_cache, kqv, cache_len, n_head, q_dim, kv_lora, row_width, kq_scale); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mla_attention_nosync(
                q_full.ptr() as *const f32,
                kv_cache.ptr() as *const f32,
                kqv.ptr() as *mut f32,
                cache_len as i32,
                n_head as i32,
                q_dim as i32,
                kv_lora as i32,
                row_width as i32,
                kq_scale,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU MLA Attention with byte offset into kv_cache（不同步）。
///
/// Same as `mla_attention_nosync` but adds `kv_cache_byte_offset` to the kv_cache pointer,
/// allowing a single large kv_cache buffer to hold data for multiple layers.
pub fn mla_attention_nosync_offset(
    q_full: &CudaBuffer,
    kv_cache: &CudaBuffer,
    kqv: &CudaBuffer,
    cache_len: usize,
    n_head: usize,
    q_dim: usize,
    kv_lora: usize,
    row_width: usize,
    kq_scale: f32,
    kv_cache_byte_offset: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (q_full, kv_cache, kqv, cache_len, n_head, q_dim, kv_lora, row_width, kq_scale, kv_cache_byte_offset); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mla_attention_nosync_offset(
                q_full.ptr() as *const f32,
                kv_cache.ptr() as *const f32,
                kqv.ptr() as *mut f32,
                cache_len as i32,
                n_head as i32,
                q_dim as i32,
                kv_lora as i32,
                row_width as i32,
                kq_scale,
                kv_cache_byte_offset as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU Flash Attention MLA（不同步）。
///
/// 借鉴 llama.cpp fattn-tile<576,512>: 批处理 token (NBA=16/iter),
/// Q 存 shared memory, VKQ 存寄存器, 在线 softmax 避免完整 KQ 矩阵。
/// 接口与 `mla_attention_nosync_offset` 完全一致, decode 路径可直接替换。
/// V = K[:, 0:kv_lora] (MLA 中 V 是 K 子集, 无需单独加载)。
pub fn flash_attn_mla_nosync_offset(
    q_full: &CudaBuffer,
    kv_cache: &CudaBuffer,
    kqv: &CudaBuffer,
    cache_len: usize,
    n_head: usize,
    q_dim: usize,
    kv_lora: usize,
    row_width: usize,
    kq_scale: f32,
    kv_cache_byte_offset: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (q_full, kv_cache, kqv, cache_len, n_head, q_dim, kv_lora, row_width, kq_scale, kv_cache_byte_offset); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_flash_attn_mla_nosync_offset(
                q_full.ptr() as *const f32,
                kv_cache.ptr() as *const f32,
                kqv.ptr() as *mut f32,
                cache_len as i32,
                n_head as i32,
                q_dim as i32,
                kv_lora as i32,
                row_width as i32,
                kq_scale,
                kv_cache_byte_offset as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// MLA Attention batch (prefill causal attention)
/// q_full: [batch, n_head, q_dim], kv_cache: [cache_capacity, row_width]
/// kqv: [batch, n_head, kv_lora]
/// token b attends to positions 0..cache_len+b (inclusive)
pub fn mla_attention_nosync_batch(
    q_full: &CudaBuffer,
    kv_cache: &CudaBuffer,
    kqv: &CudaBuffer,
    cache_len: usize,
    batch: usize,
    n_head: usize,
    q_dim: usize,
    kv_lora: usize,
    row_width: usize,
    kq_scale: f32,
    kv_cache_byte_offset: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (q_full, kv_cache, kqv, cache_len, batch, n_head, q_dim, kv_lora, row_width, kq_scale, kv_cache_byte_offset); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mla_attention_nosync_batch(
                q_full.ptr() as *const f32,
                kv_cache.ptr() as *const f32,
                kqv.ptr() as *mut f32,
                cache_len as i32,
                batch as i32,
                n_head as i32,
                q_dim as i32,
                kv_lora as i32,
                row_width as i32,
                kq_scale,
                kv_cache_byte_offset as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

// CUDA Graph 包装（不透明句柄）。
pub struct CudaGraph {
    reg: *mut c_void,
}

impl CudaGraph {
    pub fn as_ptr(&self) -> *mut c_void { self.reg }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.reg.is_null() {
            #[cfg(not(cpu_only))]
            unsafe { let _ = ffi::moe_cuda_graph_destroy(self.reg); }
        }
    }
}

pub const GRAPH_PARAM_POS: i32 = 0;
pub const GRAPH_PARAM_CACHE_LEN: i32 = 1;
pub const GRAPH_PARAM_KV_DST_OFFSET: i32 = 2;

pub fn graph_begin_capture() -> Result<CudaGraph, CudaError> {
    #[cfg(cpu_only)]
    { Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let mut reg: *mut c_void = std::ptr::null_mut();
        let err = unsafe { ffi::moe_cuda_graph_begin_capture(&mut reg) };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(CudaGraph { reg })
    }
}

pub fn graph_end_capture(graph: &mut CudaGraph) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = graph; Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let mut reg = graph.reg;
        let err = unsafe { ffi::moe_cuda_graph_end_capture(&mut reg) };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        graph.reg = reg;
        Ok(())
    }
}

pub fn graph_launch(graph: &CudaGraph) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = graph; Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe { ffi::moe_cuda_graph_launch(graph.reg) };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

pub fn graph_update_int(graph: &CudaGraph, key: i32, value: i32) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (graph, key, value); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe { ffi::moe_cuda_graph_update_int(graph.reg, key, value) };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

pub fn graph_update_float(graph: &CudaGraph, key: i32, value: f32) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (graph, key, value); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe { ffi::moe_cuda_graph_update_float(graph.reg, key, value) };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

pub fn graph_update_int_indexed(graph: &CudaGraph, key: i32, index: i32, value: i32) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (graph, key, index, value); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe { ffi::moe_cuda_graph_update_int_indexed(graph.reg, key, index, value) };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

pub fn kv_cache_write_nosync(
    dst: &CudaBuffer,
    src: &CudaBuffer,
    n: usize,
    dst_byte_offset: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (dst, src, n, dst_byte_offset); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_kv_cache_write_nosync(
                dst.ptr() as *mut f32,
                src.ptr() as *const f32,
                n as i32,
                dst_byte_offset as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// MoE MMVQ down matmul (对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2>).
///
/// * vx (down_w):     [n_experts_total, n_embd, n_blocks, sizeof(block_iq3_xxs)]
/// * vy (act_q8):     [n_experts, n_blocks*8, sizeof(block_q8_1)] per-expert contiguous
/// * expert_indices:  [n_experts]
/// * expert_weights:  [n_experts] 归一化后的路由权重
/// * y (out, 预清零): [n_embd]
/// * scratch:         [n_embd * n_experts] float 临时 buffer
pub fn mmvq_moe_iq3xxs(
    vx: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    expert_weights: &CudaBuffer,
    y: &CudaBuffer,
    scratch: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vx, vy, expert_indices, expert_weights, y, scratch,
                 n_embd, n_ff, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        // P3.6 Down kernel v2: 4-warp 协作, grid.y 并行 expert (对标 v7 gate+up)
        //   v1: 1 warp/expert, 2 轮 (blocks_per_iter=4, blocks_per_row_x=6)
        //   v2: 4 warp 协作, 1 轮 (blocks_per_iter=16), 37% 活跃但 1 轮
        //   预期: v1 ~80μs → v2 40-60μs
        //   强制回退: MOE_FORCE_V1_DOWN=1
        let force_v1_down = std::env::var("MOE_FORCE_V1_DOWN")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let err = if force_v1_down {
            unsafe {
                ffi::moe_cuda_mmvq_moe_iq3xxs(
                    vx.ptr() as *const c_void,
                    vy.ptr() as *const c_void,
                    expert_indices.ptr() as *const i32,
                    expert_weights.ptr() as *const f32,
                    y.ptr() as *mut f32,
                    scratch.ptr() as *mut f32,
                    n_embd as i32, n_ff as i32, n_blocks as i32, n_experts as i32,
                )
            }
        } else {
            unsafe {
                ffi::moe_cuda_mmvq_moe_iq3xxs_v2(
                    vx.ptr() as *const c_void,
                    vy.ptr() as *const c_void,
                    expert_indices.ptr() as *const i32,
                    expert_weights.ptr() as *const f32,
                    y.ptr() as *mut f32,
                    scratch.ptr() as *mut f32,
                    n_embd as i32, n_ff as i32, n_blocks as i32, n_experts as i32,
                )
            }
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// 生产路径便捷包装：接受 `&GpuQuantWeight` 形式的 down 权重（与现有
/// `mmvq_iq3xxs_moe_down_weighted_sum` 风格保持一致），从内部 buffer 取出 vx 指针。
/// 要求 `down_w.dtype() == GpuDType::IQ3XXS`；`n_blocks` 取自 `down_w.n_blocks()`。
/// `y` 由本函数调用方负责预清零（本 kernel 内部用 per-expert scratch + 二阶段 sum，
/// 不会累加到 y 上；与 `mmvq_iq3xxs_moe_down_weighted_sum` 的"累加"语义不同）。
pub fn mmvq_moe_iq3xxs_qw(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype() != GpuDType::IQ3XXS {
        return Err(CudaError::NotAvailable);
    }
    mmvq_moe_iq3xxs(
        &down_w.buffer,
        act_q8_buf,
        expert_indices_buf,
        expert_weights_buf,
        out_buf,
        scratch_buf,
        n_embd,
        n_ff,
        down_w.n_blocks(),
        n_experts,
    )
}

// ============================================================
// v3: 完全对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2>
//   * 写回布局 per-token 连续 (vs v1/v2: per-expert 跳)
//   * weighted_sum_v3 读 per-token 连续
//   * scratch 布局: [n_experts * n_embd] float (与 v1 不同!)
//   * 默认路径, 通过 MOE_FORCE_V1_DOWN / MOE_FORCE_V2_DOWN 切换
// ============================================================
pub fn mmvq_moe_iq3xxs_v3(
    vx: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    expert_weights: &CudaBuffer,
    y: &CudaBuffer,
    scratch: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vx, vy, expert_indices, expert_weights, y, scratch,
                 n_embd, n_ff, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_iq3xxs_v3(
                vx.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                expert_weights.ptr() as *const f32,
                y.ptr() as *mut f32,
                scratch.ptr() as *mut f32,
                n_embd as i32, n_ff as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

pub fn mmvq_moe_iq3xxs_v3_qw(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype() != GpuDType::IQ3XXS {
        return Err(CudaError::NotAvailable);
    }
    mmvq_moe_iq3xxs_v3(
        &down_w.buffer,
        act_q8_buf,
        expert_indices_buf,
        expert_weights_buf,
        out_buf,
        scratch_buf,
        n_embd,
        n_ff,
        down_w.n_blocks(),
        n_experts,
    )
}

// ============================================================
// P0-A: IQ3_S / IQ4_XS MoE MMVQ down matmul (无 atomic, 通用模板版)
// ============================================================

/// P0-A: IQ3_S MoE MMVQ down matmul (无 atomic, 通用模板版).
/// 与 `mmvq_moe_iq3xxs` 布局一致: block=(32, n_experts), grid=(n_embd/2, 1).
pub fn mmvq_moe_iq3s(
    vx: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    expert_weights: &CudaBuffer,
    y: &CudaBuffer,
    scratch: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vx, vy, expert_indices, expert_weights, y, scratch,
                 n_embd, n_ff, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_iq3s(
                vx.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                expert_weights.ptr() as *const f32,
                y.ptr() as *mut f32,
                scratch.ptr() as *mut f32,
                n_embd as i32, n_ff as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P0-A 便捷包装: 接受 `&GpuQuantWeight` 形式的 down 权重.
/// 要求 `down_w.dtype() == GpuDType::IQ3S`.
pub fn mmvq_moe_iq3s_qw(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype() != GpuDType::IQ3S {
        return Err(CudaError::NotAvailable);
    }
    mmvq_moe_iq3s(
        &down_w.buffer,
        act_q8_buf,
        expert_indices_buf,
        expert_weights_buf,
        out_buf,
        scratch_buf,
        n_embd,
        n_ff,
        down_w.n_blocks(),
        n_experts,
    )
}

/// P0-A: IQ4_XS MoE MMVQ down matmul (无 atomic, 通用模板版).
pub fn mmvq_moe_iq4xs(
    vx: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    expert_weights: &CudaBuffer,
    y: &CudaBuffer,
    scratch: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vx, vy, expert_indices, expert_weights, y, scratch,
                 n_embd, n_ff, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_iq4xs(
                vx.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                expert_weights.ptr() as *const f32,
                y.ptr() as *mut f32,
                scratch.ptr() as *mut f32,
                n_embd as i32, n_ff as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P0-A 便捷包装: 接受 `&GpuQuantWeight` 形式的 down 权重.
/// 要求 `down_w.dtype() == GpuDType::IQ4XS`.
pub fn mmvq_moe_iq4xs_qw(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype() != GpuDType::IQ4XS {
        return Err(CudaError::NotAvailable);
    }
    mmvq_moe_iq4xs(
        &down_w.buffer,
        act_q8_buf,
        expert_indices_buf,
        expert_weights_buf,
        out_buf,
        scratch_buf,
        n_embd,
        n_ff,
        down_w.n_blocks(),
        n_experts,
    )
}

// ============================================================
// v3: IQ3_S / IQ4_XS 通用模板版 (与 IQ3_XXS v3 同布局, 仅 vec_dot 不同)
//   * 写回 per-token 连续, scratch 布局 [n_experts * n_embd] float
//   * 用于 P0 模板 down 路径 (异 IQ dtype 场景)
// ============================================================
pub fn mmvq_moe_iq3s_v3(
    vx: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    expert_weights: &CudaBuffer,
    y: &CudaBuffer,
    scratch: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vx, vy, expert_indices, expert_weights, y, scratch,
                 n_embd, n_ff, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_iq3s_v3(
                vx.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                expert_weights.ptr() as *const f32,
                y.ptr() as *mut f32,
                scratch.ptr() as *mut f32,
                n_embd as i32, n_ff as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// v3 便捷包装: IQ3_S down matmul.
/// 要求 `down_w.dtype() == GpuDType::IQ3S`.
pub fn mmvq_moe_iq3s_v3_qw(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype() != GpuDType::IQ3S {
        return Err(CudaError::NotAvailable);
    }
    mmvq_moe_iq3s_v3(
        &down_w.buffer,
        act_q8_buf,
        expert_indices_buf,
        expert_weights_buf,
        out_buf,
        scratch_buf,
        n_embd,
        n_ff,
        down_w.n_blocks(),
        n_experts,
    )
}

pub fn mmvq_moe_iq4xs_v3(
    vx: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    expert_weights: &CudaBuffer,
    y: &CudaBuffer,
    scratch: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vx, vy, expert_indices, expert_weights, y, scratch,
                 n_embd, n_ff, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_iq4xs_v3(
                vx.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                expert_weights.ptr() as *const f32,
                y.ptr() as *mut f32,
                scratch.ptr() as *mut f32,
                n_embd as i32, n_ff as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// v3 便捷包装: IQ4_XS down matmul.
/// 要求 `down_w.dtype() == GpuDType::IQ4XS`.
pub fn mmvq_moe_iq4xs_v3_qw(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype() != GpuDType::IQ4XS {
        return Err(CudaError::NotAvailable);
    }
    mmvq_moe_iq4xs_v3(
        &down_w.buffer,
        act_q8_buf,
        expert_indices_buf,
        expert_weights_buf,
        out_buf,
        scratch_buf,
        n_embd,
        n_ff,
        down_w.n_blocks(),
        n_experts,
    )
}

/// P0-A 统一便捷包装: 根据 dtype 分发到对应 mmvq_moe_*_qw.
/// 在 gpu.rs dispatch 中作为统一入口调用,避免大量 dtype if-else 重复.
pub fn mmvq_moe_down_qw(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    scratch_buf: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
    dtype: GpuDType,
) -> Result<(), CudaError> {
    if down_w.dtype() != dtype {
        return Err(CudaError::NotAvailable);
    }
    // v3 (default): per-token 连续写回 + warp-only reduce, 对标 llama.cpp mul_mat_vec_q_moe
    // v1/v2 fallback: MOE_FORCE_V1_DOWN=1 / MOE_FORCE_V2_DOWN=1
    let force_v1_down = std::env::var("MOE_FORCE_V1_DOWN")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    let force_v2_down = std::env::var("MOE_FORCE_V2_DOWN")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    let use_v3 = !(force_v1_down || force_v2_down);
    match dtype {
        GpuDType::IQ3XXS if use_v3 => mmvq_moe_iq3xxs_v3_qw(
            down_w, act_q8_buf, out_buf, scratch_buf,
            n_embd, n_ff, expert_indices_buf, n_experts, expert_weights_buf,
        ),
        GpuDType::IQ3XXS => mmvq_moe_iq3xxs_qw(
            down_w, act_q8_buf, out_buf, scratch_buf,
            n_embd, n_ff, expert_indices_buf, n_experts, expert_weights_buf,
        ),
        // P0-A 1-warp 模板为默认 down 路径. E2E 实测 2W 与 P0-A 总 GPU time 相当
        // (184ms vs 185ms), 保持 P0-A 作为默认可减少新路径回归风险.
        // MOE_FORCE_2W_DOWN=1 启用 2W 路径用于 A/B 对比; 全局 expert_idx 偏移 bug 已修复.
        GpuDType::IQ3S => {
            #[cfg(not(cpu_only))]
            {
                let force_2w = std::env::var("MOE_FORCE_2W_DOWN")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(false);
                if force_2w {
                    return mmvq_moe_2w_iq3s_qw(
                        down_w, act_q8_buf, scratch_buf, out_buf,
                        n_embd, n_ff, expert_indices_buf, n_experts, expert_weights_buf,
                    );
                }
            }
            if use_v3 {
                mmvq_moe_iq3s_v3_qw(
                    down_w, act_q8_buf, out_buf, scratch_buf,
                    n_embd, n_ff, expert_indices_buf, n_experts, expert_weights_buf,
                )
            } else {
                mmvq_moe_iq3s_qw(
                    down_w, act_q8_buf, out_buf, scratch_buf,
                    n_embd, n_ff, expert_indices_buf, n_experts, expert_weights_buf,
                )
            }
        }
        GpuDType::IQ4XS => {
            #[cfg(not(cpu_only))]
            {
                let force_2w = std::env::var("MOE_FORCE_2W_DOWN")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(false);
                if force_2w {
                    return mmvq_moe_2w_iq4xs_qw(
                        down_w, act_q8_buf, scratch_buf, out_buf,
                        n_embd, n_ff, expert_indices_buf, n_experts, expert_weights_buf,
                    );
                }
            }
            if use_v3 {
                mmvq_moe_iq4xs_v3_qw(
                    down_w, act_q8_buf, out_buf, scratch_buf,
                    n_embd, n_ff, expert_indices_buf, n_experts, expert_weights_buf,
                )
            } else {
                mmvq_moe_iq4xs_qw(
                    down_w, act_q8_buf, out_buf, scratch_buf,
                    n_embd, n_ff, expert_indices_buf, n_experts, expert_weights_buf,
                )
            }
        }
        GpuDType::IQ2S => {
            #[cfg(not(cpu_only))]
            {
                let err = unsafe {
                    ffi::moe_cuda_mmvq_moe_iq2s(
                        down_w.buffer.ptr() as *const c_void,
                        act_q8_buf.ptr() as *const c_void,
                        expert_indices_buf.ptr() as *const i32,
                        expert_weights_buf.ptr() as *const f32,
                        out_buf.ptr() as *mut f32,
                        scratch_buf.ptr() as *mut f32,
                        n_embd as i32, n_ff as i32, down_w.n_blocks() as i32, n_experts as i32,
                    )
                };
                if err != 0 { return Err(CudaError::Runtime(err)); }
                Ok(())
            }
            #[cfg(cpu_only)]
            { Err(CudaError::NotAvailable) }
        }
        _ => Err(CudaError::NotAvailable),
    }
}

// ============================================================
// P3.10: Down MoE 2-warp 协作路径 (对标 llama.cpp mul_mat_vec_q_moe 模板)
//   替代 P0-A 1-warp 路径, 1 轮覆盖 8 IQ4_XS/IQ3_S blocks (vs 1-warp 2 轮)
// 预期: IQ4_XS 126μs → 70-90μs, IQ3_S 67μs → 40-50μs
// ============================================================

/// P3.10: IQ4_XS 2-warp down (dst_per_expert scratch 由调用方提供 [n_embd * n_experts] floats)
#[cfg(not(cpu_only))]
pub fn mmvq_moe_2w_iq4xs_qw(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    scratch_dst_per_expert: &CudaBuffer,
    out_buf: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype() != GpuDType::IQ4XS {
        return Err(CudaError::NotAvailable);
    }
    let err = unsafe {
        ffi::moe_cuda_mmvq_moe_2w_iq4xs(
            down_w.buffer.ptr() as *const c_void,
            act_q8_buf.ptr() as *const c_void,
            expert_indices_buf.ptr() as *const i32,
            scratch_dst_per_expert.ptr() as *mut f32,
            n_embd as i32, n_ff as i32, down_w.n_blocks() as i32, n_experts as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    // weighted_sum kernel: y[i] = sum_j dst_per_expert[i, j] * weights[j]
    moe_cuda_weighted_sum_iq3xxs(scratch_dst_per_expert, expert_weights_buf, out_buf, n_embd, n_experts)
}

#[cfg(not(cpu_only))]
pub fn mmvq_moe_2w_iq3s_qw(
    down_w: &GpuQuantWeight,
    act_q8_buf: &CudaBuffer,
    scratch_dst_per_expert: &CudaBuffer,
    out_buf: &CudaBuffer,
    n_embd: usize,
    n_ff: usize,
    expert_indices_buf: &CudaBuffer,
    n_experts: usize,
    expert_weights_buf: &CudaBuffer,
) -> Result<(), CudaError> {
    if down_w.dtype() != GpuDType::IQ3S {
        return Err(CudaError::NotAvailable);
    }
    let err = unsafe {
        ffi::moe_cuda_mmvq_moe_2w_iq3s(
            down_w.buffer.ptr() as *const c_void,
            act_q8_buf.ptr() as *const c_void,
            expert_indices_buf.ptr() as *const i32,
            scratch_dst_per_expert.ptr() as *mut f32,
            n_embd as i32, n_ff as i32, down_w.n_blocks() as i32, n_experts as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    moe_cuda_weighted_sum_iq3xxs(scratch_dst_per_expert, expert_weights_buf, out_buf, n_embd, n_experts)
}

#[cfg(not(cpu_only))]
fn moe_cuda_weighted_sum_iq3xxs(
    dst_per_expert: &CudaBuffer,
    expert_weights: &CudaBuffer,
    y: &CudaBuffer,
    n_embd: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    // 复用现有 weighted_sum kernel (来自 moe_mmvq_moe.cu line 243)
    let err = unsafe {
        moe_cuda_weighted_sum(
            dst_per_expert.ptr() as *const f32,
            expert_weights.ptr() as *const f32,
            y.ptr() as *mut f32,
            n_embd as i32, n_experts as i32,
        )
    };
    if err != 0 { return Err(CudaError::Runtime(err)); }
    Ok(())
}

extern "C" {
    fn moe_cuda_weighted_sum(
        dst_per_expert: *const f32,
        expert_weights: *const f32,
        y: *mut f32,
        n_embd: i32, n_experts: i32,
    ) -> i32;
}

// ============================================================
// P0-B: fused gate+up+SiLU MoE MMVQ (1 launch 处理所有 expert)
// ============================================================

/// P0-B: IQ3_XXS fused gate+up+SiLU (1 launch 一次处理所有 expert).
///   * vgate: gate 权重 [n_experts_total, n_rows, n_blocks, 98]
///   * vup:   up 权重   [n_experts_total, n_rows, n_blocks, 98]
///   * vy:    共享 Q8_1 输入 [n_blocks*8, 36] bytes
///   * expert_indices: [n_experts]
///   * dst:   per-expert act 输出 [n_rows * n_experts]
pub fn mmvq_moe_fused_gate_up_silu_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P0-B v2: IQ3_XXS fused gate+up+SiLU — 2 rows per block, gate+up __dp4a 共享 u0/u1.
///
///   与 v1 (template) 的差异:
///   * gate 和 up 的内层 __dp4a 共享同一组 Q8_1 u0/u1, 减少 register 压力
///   * 适用于任意 n_experts (1-8)
pub fn mmvq_moe_fused_gate_up_silu_v2_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v2_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P0-B: IQ3_S fused gate+up+SiLU.
pub fn mmvq_moe_fused_gate_up_silu_iq3s(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        // P3.9: 2-warp 协作 1 expert, 1 轮覆盖 8 IQ3_S blocks (vs template 1-warp 2 iter)
        //   nsys 测 template 129μs/call (192 calls × 129 = 24.8ms 13% GPU time)
        //   2W 预期 60-80μs/call
        //   默认关闭 (待物理机 A/B 验证)
        let force_2w = std::env::var("MOE_FORCE_2W_GATE_UP")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let err = if force_2w {
            unsafe {
                ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3s(
                    vgate.ptr() as *const c_void,
                    vup.ptr() as *const c_void,
                    vy.ptr() as *const c_void,
                    expert_indices.ptr() as *const i32,
                    dst.ptr() as *mut f32,
                    n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
                )
            }
        } else {
            unsafe {
                ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_iq3s(
                    vgate.ptr() as *const c_void,
                    vup.ptr() as *const c_void,
                    vy.ptr() as *const c_void,
                    expert_indices.ptr() as *const i32,
                    dst.ptr() as *mut f32,
                    n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
                )
            }
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P3.9: IQ3_S fused gate+up+SiLU — 2-warp 协作 1 expert.
///   block = (32, 8) = 256 thread, 4 expert × 2 warp, blocks_per_iter=16 → 1 轮覆盖 8 blocks.
///   对标 llama.cpp mul_mat_vec_q 2W 线程布局.
pub fn mmvq_moe_fused_gate_up_silu_2w_iq3s(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3s(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P3.9: IQ4_XS fused gate+up+SiLU — 2-warp 协作 1 expert.
///   block = (32, 8) = 256 thread, 4 expert × 2 warp, blocks_per_iter=8 → 1 轮覆盖 8 blocks.
///   对标 llama.cpp mul_mat_vec_q 2W 线程布局, 解决 v4 2 轮串行问题.
pub fn mmvq_moe_fused_gate_up_silu_2w_iq4xs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq4xs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P3.9: IQ3_XXS fused gate+up+SiLU — 2-warp 协作 1 expert.
///   解决 v8 瓶颈: v8 block=(32,4), blocks_per_iter=16 > blocks_per_row_x=8 → warps 2,3 空闲 (50%).
///   2W block=(32,8)=256 thread, 4 expert × 2 warp, blocks_per_iter=8=blocks_per_row_x → 1 轮 100% 利用.
///   预期: v8 123μs → 2W 40-60μs (4 expert 并行 vs v8 j-loop 串行).
pub fn mmvq_moe_fused_gate_up_silu_2w_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P0-B: IQ4_XS fused gate+up+SiLU.
pub fn mmvq_moe_fused_gate_up_silu_iq4xs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        Err(CudaError::NotAvailable)
    }
    #[cfg(not(cpu_only))]
    {
        // P3.9: 2-warp 协作 1 expert, 1 轮覆盖 8 IQ4_XS blocks (vs template 1-warp 2 iter)
        //   nsys 测 template ~126μs/call, 2W 预期 60-80μs/call
        //   默认关闭 (待物理机 A/B 验证); 强制启用: MOE_FORCE_2W_GATE_UP=1
        let force_2w = std::env::var("MOE_FORCE_2W_GATE_UP")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let err = if force_2w {
            unsafe {
                ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq4xs(
                    vgate.ptr() as *const c_void,
                    vup.ptr() as *const c_void,
                    vy.ptr() as *const c_void,
                    expert_indices.ptr() as *const i32,
                    dst.ptr() as *mut f32,
                    n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
                )
            }
        } else {
            unsafe {
                ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_iq4xs(
                    vgate.ptr() as *const c_void,
                    vup.ptr() as *const c_void,
                    vy.ptr() as *const c_void,
                    expert_indices.ptr() as *const i32,
                    dst.ptr() as *mut f32,
                    n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
                )
            }
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P0-B v3: IQ3_XXS fused gate+up+SiLU (4 rows per block + Q8 shared memory).
///
/// 与 v2 的关键差异:
///   - 每次外层 iter 把对应 32 个 Q8_1 sub-block 加载到 shared memory,
///     6 个 warp 共享同一份 L1 数据, 消除 v2 中 6× 重复 global read.
///   - 4 rows per block, grid 减半, 提升 per-block 算术强度 (gate+up 共 8 rows 内积累加).
pub fn mmvq_moe_fused_gate_up_silu_v3_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v3_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P1-C v4: IQ3_XXS fused gate+up+SiLU — 1 row per block, 无 smem
///
/// 与 v3 的关键差异:
///   - 取消 smem Q8 共享 (1 行只有 8 个 Q8 sub-block, register 足够)
///   - rows_per_block=1: grid 翻 4 倍 (n_ff vs n_ff/4), SM 利用率 4x 提升
///   - 复用 v1 模板的 vec_dot_iq3_xxs_q8_1 (8 DP4A per kbx iter)
///
/// 预期: 122μs (v3) → 30-50μs (v4)
pub fn mmvq_moe_fused_gate_up_silu_v4_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v4_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P1-D v5: IQ3_XXS fused gate+up+SiLU — 2 row/block, smem Q8_1 共享, cp.async 预取
///
/// 与 v4 的关键差异:
///   - rows_per_block=2: 256 thread/block (8 warp × 32 = 4 expert × 2 row)
///   - smem 共享 Q8_1: 8 warp 全部读同一份 smem, 1× gmem 读 + 8× smem 读
///   - cp.async 预取 Q8_1: 8 warp 协作分批 cp.async 加载, 边算边 load 隐藏 gmem latency
///
/// 预期: 119.7μs (v4) → 80-100μs (v5)
pub fn mmvq_moe_fused_gate_up_silu_v5_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v5_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P3.3 v6: IQ3_XXS fused gate+up+SiLU — multi-warp 架构, 对标 llama.cpp mul_mat_vec_q<type,1,true>
///   block=(32,4)=128 thread, 4 warp 协作算同一行, expert 并行走 grid.y
///   cross-warp smem reduce + SiLU(gate)*up 写回
/// 预期: 122μs (v4) → 30-50μs (v6), 对齐 llama-cli 38μs
pub fn mmvq_moe_fused_gate_up_silu_v6_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v6_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P3.4 v7: IQ3_XXS fused gate+up+SiLU — TRUE 4-warp 协作 (1:1 对标 llama.cpp)
///
/// 与 v4/v6 的关键差异:
///   - v4: 1 warp/expert, 2 轮 vec_dot (blocks_per_iter=4, blocks_per_row_x=8)
///   - v7: 4 warp 协作, 1 轮 vec_dot (blocks_per_iter=16), 50% 线程活跃但 1 轮
///   - cross-warp smem reduce + expert 并行走 grid.y
///
/// 预期: 122μs (v4) → 50-70μs (v7)
pub fn mmvq_moe_fused_gate_up_silu_v7_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v7_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P3.7 v8: IQ3_XXS fused gate+up+SiLU — TRUE 1:1 对标 llama.cpp
///   `mul_mat_vec_q<IQ3_XXS, ncols_dst=top_k, has_fusion=true, small_k=true>`
///
///   关键差异 vs v7:
///   - v7: block=(32,4), ncols_dst=1, expert 走 grid.y, 4 warp 协作算 1 expert
///   - v8: block=(32, top_k=4), ncols_dst=top_k, 4 warp 各自算 1 expert (j 维并行)
///   - 共享 y 读: 4 expert 共用同一份 y block, stride 错开 j 个 (因为 per-expert contiguous)
///   - 共享 weight region: 同 row 不同 expert 的 weight 在邻近 memory (L1/L2 cache 命中)
///
///   block = (32, 4) = 128 thread
///   grid  = (nrows/2, 1)  (rows_per_block=2, ncols_dst=4 单 block)
///
/// 预期: 122μs (v4) → 30-50μs (v8), 对标 llama-cli ~38μs
pub fn mmvq_moe_fused_gate_up_silu_v8_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v8_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P3.11 v9: IQ3_XXS fused gate+up+SiLU — 1:1 对标 llama.cpp
///   `mul_mat_vec_q<IQ3_XXS, ncols_dst=1, has_fusion=true, small_k=false>`
///
///   关键差异 vs v7:
///   - v7: rows_per_block=4 (small_k=true), grid.x = n_rows/4
///   - v9: rows_per_block=1 (small_k=false), grid.x = n_rows, 更低 register 压力
///   - 其余与 v7 一致: block=(32,4)=128 thread, 4 warp 协作, expert 走 grid.y
///
///   block = (32, 4) = 128 thread
///   grid  = (n_rows, n_experts)
///
/// 预期: 对齐 llama-cli ~38μs/call
pub fn mmvq_moe_fused_gate_up_silu_v9_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v9_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P3.12 v10: 1:1 移植 llama.cpp `mul_mat_vec_q<IQ3_XXS, 1, has_fusion=true, small_k=false>`
///   + PDL (Programmatic Dependent Launch).
///
///   关键差异 vs v9:
///   - kernel 入口 `cudaGridDependencySynchronize` 隐藏 launch overhead
///   - kernel 出口 `cudaTriggerProgrammaticLaunchCompletion` 让下一个 PDL kernel 立即开始
///   - host `cudaLaunchKernelEx` 设置 `cudaLaunchAttributeProgrammaticStreamSerialization`
///   - sm_90+ (Hopper) 起支持, sm_120 (Blackwell) 完整支持.
///
/// 预期: v9 126.6 μs/call → 40-60 μs/call (对标 llama-cli 40.1 μs/call)
pub fn mmvq_moe_fused_gate_up_silu_v10_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v10_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P0 v11: IQ3_XXS fused gate+up+SiLU — experts走block.y + smem Q8_1, 2 rows/block.
///   减少 block 数 4x (vs v6 grid.y), 所有 expert warp 共享 smem Q8_1.
///   实验性路径, 默认关闭, 通过 MOE_FORCE_V11_GATE_UP=1 启用.
pub fn mmvq_moe_fused_gate_up_silu_v11_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v11_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P0 v12: 2 warps/row, blocks_per_iter=8=blocks_per_row (对标 llama.cpp mul_mat_vec_q).
///   100% 线程活跃, 1 iter 完成 (vs v6 2 iter, v9 4 warps 但 50% 活跃).
pub fn mmvq_moe_fused_gate_up_silu_v12_iq3xxs(
    vgate: &CudaBuffer,
    vup: &CudaBuffer,
    vy: &CudaBuffer,
    expert_indices: &CudaBuffer,
    dst: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_blocks: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (vgate, vup, vy, expert_indices, dst,
                 n_cols_x, n_rows, n_blocks, n_experts);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_v12_iq3xxs(
                vgate.ptr() as *const c_void,
                vup.ptr() as *const c_void,
                vy.ptr() as *const c_void,
                expert_indices.ptr() as *const i32,
                dst.ptr() as *mut f32,
                n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P1: Fused q_a + kv_a attention matmul (IQ4_NL).
///   Float x direct (无需预量化), grid.y=2 区分 q_a/kv_a 输出.
///   减少 per-layer 1 次 kernel launch.
pub fn fused_attn_q_a_kv_a_iq4nl(
    w_q_a: &GpuQuantWeight,
    w_kv_a: &GpuQuantWeight,
    x_buf: &CudaBuffer,
    y_q_a: &CudaBuffer,
    y_kv_a: &CudaBuffer,
    nrows_q_a: usize,
    nrows_kv_a: usize,
    n_blocks: usize,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    {
        let _ = (w_q_a, w_kv_a, x_buf, y_q_a, y_kv_a,
                 nrows_q_a, nrows_kv_a, n_blocks);
        return Err(CudaError::NotAvailable);
    }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_fused_attn_q_a_kv_a_iq4nl(
                w_q_a.buffer.ptr() as *const c_void,
                w_kv_a.buffer.ptr() as *const c_void,
                x_buf.ptr() as *const f32,
                y_q_a.ptr() as *mut f32,
                y_kv_a.ptr() as *mut f32,
                nrows_q_a as i32, nrows_kv_a as i32,
                n_blocks as i32,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// P0-B 便捷包装: 接受 `&GpuQuantWeight` 形式的 gate/up 权重 (要求 dtype 一致).
pub fn mmvq_moe_fused_gate_up_silu_qw(
    gate_w: &GpuQuantWeight,
    up_w: &GpuQuantWeight,
    x_q8_buf: &CudaBuffer,
    out_buf: &CudaBuffer,
    expert_indices_buf: &CudaBuffer,
    n_cols_x: usize,
    n_rows: usize,
    n_experts: usize,
) -> Result<(), CudaError> {
    if gate_w.dtype() != up_w.dtype() {
        return Err(CudaError::NotAvailable);
    }
    let n_blocks = n_cols_x / 256;  // QK_K=256
    match gate_w.dtype() {
        // P1-D v5: IQ3_XXS 2 row/block + smem Q8_1 共享 + cp.async 预取
        //   实测 E2E: v5 123.2μs vs v4 119.7μs, smem 反而慢 3.5μs (256 thread 触发 register spilling).
        // P3.3: 默认切回 v4 + rows_per_block=2 + launch_bounds(128, 1) 对标 llama.cpp.
        //   预期: 119.7μs → 60-80μs (rows=2 减半 block + register budget 放松).
        //   强制: MOE_FORCE_V5_GATE_UP=1 切回 v5; MOE_FORCE_V4_RPB1=1 切回 v4 原版.
        GpuDType::IQ3XXS => {
            let force_v2 = std::env::var("MOE_FORCE_V2_GATE_UP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            let force_v3 = std::env::var("MOE_FORCE_V3_GATE_UP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            let force_v5 = std::env::var("MOE_FORCE_V5_GATE_UP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            let force_v4 = std::env::var("MOE_FORCE_V4_GATE_UP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            let force_v7 = std::env::var("MOE_FORCE_V7_GATE_UP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            let force_v8 = std::env::var("MOE_FORCE_V8_GATE_UP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            let force_v9 = std::env::var("MOE_FORCE_V9_GATE_UP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            let force_v10 = std::env::var("MOE_FORCE_V10_GATE_UP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);

            #[cfg(not(cpu_only))]
            {
                // E2E 实测:
                //   - v4 122μs/call, block=(32,top_k) 较大, SM occupancy 受限
                //   - v6 120μs/call, 1 warp/expert + expert 走 grid.y, block=(32,1),
                //     输出 expert-major [n_experts,n_rows], 与下游 quantize/down 兼容
                //     nsys 验证 360 calls, 总 gate+up 时间 43.3ms vs v4 44.0ms
                // 默认保持 v6; v4/v5/v7/v8/v9/2W 保留为 A/B 开关.
                let force_2w = std::env::var("MOE_FORCE_2W_GATE_UP")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(false);
                if force_2w {
                    return mmvq_moe_fused_gate_up_silu_2w_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                if force_v10 {
                    return mmvq_moe_fused_gate_up_silu_v10_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                // P0 v11: experts走block.y + smem Q8_1, 2 rows/block.
                //   MOE_FORCE_V11_GATE_UP=1 启用 A/B 测试.
                let force_v11 = std::env::var("MOE_FORCE_V11_GATE_UP")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(false);
                if force_v11 {
                    eprintln!("[V11-DISPATCH] gate_up dispatched to v11 kernel (n_cols={}, n_rows={}, n_experts={})", n_cols_x, n_rows, n_experts);
                    return mmvq_moe_fused_gate_up_silu_v11_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                // P0 v12: 2 warps/row, blocks_per_iter=8=blocks_per_row (对标 llama.cpp).
                //   MOE_FORCE_V12_GATE_UP=1 启用 A/B 测试.
                let force_v12 = std::env::var("MOE_FORCE_V12_GATE_UP")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(false);
                if force_v12 {
                    return mmvq_moe_fused_gate_up_silu_v12_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                if force_v9 {
                    return mmvq_moe_fused_gate_up_silu_v9_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                if force_v8 {
                    return mmvq_moe_fused_gate_up_silu_v8_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                if force_v7 {
                    return mmvq_moe_fused_gate_up_silu_v7_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                if force_v5 {
                    return mmvq_moe_fused_gate_up_silu_v5_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                if force_v4 {
                    return mmvq_moe_fused_gate_up_silu_v4_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                if force_v3 {
                    return mmvq_moe_fused_gate_up_silu_v3_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                if force_v2 {
                    return mmvq_moe_fused_gate_up_silu_v2_iq3xxs(
                        &gate_w.buffer, &up_w.buffer, x_q8_buf,
                        expert_indices_buf, out_buf,
                        n_cols_x, n_rows, n_blocks, n_experts,
                    );
                }
                // 默认: v6 (grid-y expert / 1-warp-block, E2E 验证稳定且略快)
                return mmvq_moe_fused_gate_up_silu_v6_iq3xxs(
                    &gate_w.buffer, &up_w.buffer, x_q8_buf,
                    expert_indices_buf, out_buf,
                    n_cols_x, n_rows, n_blocks, n_experts,
                );
            }
            #[cfg(cpu_only)]
            { Err(CudaError::NotAvailable) }
        }
        GpuDType::IQ3S => mmvq_moe_fused_gate_up_silu_iq3s(
            &gate_w.buffer, &up_w.buffer, x_q8_buf, expert_indices_buf, out_buf,
            n_cols_x, n_rows, n_blocks, n_experts,
        ),
        GpuDType::IQ4XS => mmvq_moe_fused_gate_up_silu_iq4xs(
            &gate_w.buffer, &up_w.buffer, x_q8_buf, expert_indices_buf, out_buf,
            n_cols_x, n_rows, n_blocks, n_experts,
        ),
        GpuDType::IQ2S => {
            #[cfg(not(cpu_only))]
            {
                let err = unsafe {
                    ffi::moe_cuda_mmvq_moe_fused_gate_up_silu_iq2s(
                        gate_w.buffer.ptr() as *const c_void,
                        up_w.buffer.ptr() as *const c_void,
                        x_q8_buf.ptr() as *const c_void,
                        expert_indices_buf.ptr() as *const i32,
                        out_buf.ptr() as *mut f32,
                        n_cols_x as i32, n_rows as i32, n_blocks as i32, n_experts as i32,
                    )
                };
                if err != 0 { return Err(CudaError::Runtime(err)); }
                Ok(())
            }
            #[cfg(cpu_only)]
            { Err(CudaError::NotAvailable) }
        }
        _ => Err(CudaError::NotAvailable),
    }
}

/// GPU argmax: 找到 logits 中最大值索引 (greedy 解码)。
pub fn argmax_f32(logits: &CudaBuffer, out: &CudaBuffer, n: usize) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (logits, out, n); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_argmax_f32(logits.ptr() as *const f32, out.ptr() as *mut u32, n as i32)
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// GPU 全流程采样: top-k/top-p/min-p/temp/dist + MT19937 RNG。
/// rng_state: [625] u32 (state[624] + index[1]), 在 GPU 上跨 token 复用。
pub fn sample_token(
    logits: &CudaBuffer,
    rng_state: &CudaBuffer,
    token_out: &CudaBuffer,
    vocab_size: usize,
    temp: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (logits, rng_state, token_out, vocab_size, temp, top_k, top_p, min_p); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_sample_token(
                logits.ptr() as *mut f32,
                rng_state.ptr() as *mut u32,
                token_out.ptr() as *mut u32,
                vocab_size as i32,
                temp,
                top_k,
                top_p,
                min_p,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

/// v2 GPU 采样: 过滤候选集 + 小集合迭代 top-k。
/// 性能: 888μs (v1) → ~50μs (v2),加速 18×。
/// bit-exact 与 v1 等价 (min_p > 0 时)。
pub fn sample_token_v2(
    logits: &CudaBuffer,
    rng_state: &CudaBuffer,
    token_out: &CudaBuffer,
    vocab_size: usize,
    temp: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
) -> Result<(), CudaError> {
    #[cfg(cpu_only)]
    { let _ = (logits, rng_state, token_out, vocab_size, temp, top_k, top_p, min_p); Err(CudaError::NotAvailable) }
    #[cfg(not(cpu_only))]
    {
        let err = unsafe {
            ffi::moe_cuda_sample_token_v2(
                logits.ptr() as *mut f32,
                rng_state.ptr() as *mut u32,
                token_out.ptr() as *mut u32,
                vocab_size as i32,
                temp,
                top_k,
                top_p,
                min_p,
            )
        };
        if err != 0 { return Err(CudaError::Runtime(err)); }
        Ok(())
    }
}

// ============================================================
// P1-B: 统一 mul_mat_q<8, 16, 0> 风格 KQV matmul API
//   对标 llama.cpp mul_mat_q<8, 16, 0> 模板的统一入口。
//   内部按 dtype 路由到已存在的最优 kernel (multi-head/warp/mma/mmq)。
//   自动 quantize x (Q8_0/Q8_1) + 选择 MMQ/MMVQ/MMA 最优路径。
//   P1-B 完成: Q4K/Q5K → MMA Tensor Core, Q6K/Q8_0 → MMQ 大批次, 其他 → 已有 launch_*。
// ============================================================

/// P1-B: 统一 matmul (mul_mat_q 风格) — 完全自动的统一入口
///
/// 接受 f32 x，自动 quantize 到 Q8_0/Q8_1 并按 dtype 选择 MMA/MMQ/MMVQ 最优路径。
///   - Q4_K → MMA Tensor Core (n_rows % 16 == 0)
///   - Q5_K → MMA Tensor Core (n_rows % 16 == 0)
///   - Q6_K → MMQ (n_rows % 16 == 0) 或 warp fallback
///   - Q8_0 → MMA Tensor Core (n_rows % 16 == 0, n_blocks % 4 == 0)
///   - IQ3_XXS/IQ4_XS/IQ3_S → MMA Tensor Core (n_rows % 16 == 0)
///   - IQ4_NL → MMQ (n_rows % 16 == 0)
///   - 其他 dtype → launch_kernel_warp_dp4a (decode 优化的 1 warp/row 路径)
///
/// x: f32 输入向量 (n_cols elements)
/// y: f32 输出缓冲区 ([n_rows * n_cols] f32, row-major)
/// x_q8_scratch: 预分配 Q8_0/Q8_1 scratch 缓冲区 (至少 n_blocks * 8 * 36 bytes)
/// x_mmq_scratch: 预分配 Q8_1 MMQ 布局 scratch (仅 MMA 路径使用, n_blocks * 2 * 144 bytes)
pub fn mul_mat_q(
    w: &GpuQuantWeight,
    x: &CudaBuffer,
    y: &CudaBuffer,
    n_cols: usize,
    x_q8_scratch: &CudaBuffer,
    x_mmq_scratch: &CudaBuffer,
) -> Result<(), CudaError> {
    let n_rows = w.n_rows();
    let n_blocks = w.n_blocks();
    if n_rows <= 0 || n_blocks <= 0 || n_cols <= 0 { return Ok(()); }

    let weight_ptr = w.buffer.ptr();
    let x_ptr = x.ptr() as *const f32;
    let y_ptr = y.ptr() as *mut f32;
    let q8_ptr = x_q8_scratch.ptr() as *mut u8;
    let mmq_ptr = x_mmq_scratch.ptr() as *mut u8;

    #[cfg(not(cpu_only))]
    unsafe {
        match w.dtype() {
            GpuDType::Q4K => {
                // Q4K MMA: 需要 pre-quantize 到 Q8_1 MMQ
                if n_rows % 16 != 0 {
                    return w.launch_kernel_warp_dp4a(x, y, x_q8_scratch);
                }
                let n_mmq_blocks = n_blocks * 2;
                // Step 1: quantize f32 → Q8_1
                let err = ffi::moe_cuda_quantize_q8_1(x_ptr, q8_ptr, (n_blocks * 8) as i32);
                if err != 0 { return Err(CudaError::Runtime(err)); }
                // Step 2: 重排到 block_q8_1_mmq 布局
                if n_blocks % 4 == 0 {
                    let err = ffi::moe_cuda_quantize_q8_1_mmq(
                        q8_ptr, mmq_ptr, n_blocks as i32);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                    let err = ffi::moe_cuda_dot_q4k_q8_1_mma(
                        weight_ptr, mmq_ptr, y_ptr,
                        n_rows as i32, n_cols as i32, n_blocks as i32, n_mmq_blocks as i32, false);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    // n_blocks % 4 != 0, 回退到 MMVQ
                    let err = ffi::moe_cuda_dot_q4k_q8_1_warp(
                        weight_ptr, x_ptr, y_ptr,
                        n_rows as i32, n_blocks as i32, q8_ptr);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                }
                Ok(())
            }
            GpuDType::Q5K => {
                // Q5K MMA: 需要 pre-quantize 到 Q8_1 MMQ
                if n_rows % 16 != 0 {
                    return w.launch_kernel_warp_dp4a(x, y, x_q8_scratch);
                }
                let n_mmq_blocks = n_blocks * 2;
                let err = ffi::moe_cuda_quantize_q8_1(x_ptr, q8_ptr, (n_blocks * 8) as i32);
                if err != 0 { return Err(CudaError::Runtime(err)); }
                if n_blocks % 4 == 0 {
                    let err = ffi::moe_cuda_quantize_q8_1_mmq(
                        q8_ptr, mmq_ptr, n_blocks as i32);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                    let err = ffi::moe_cuda_dot_q5k_q8_1_mma(
                        weight_ptr, mmq_ptr, y_ptr,
                        n_rows as i32, n_cols as i32, n_blocks as i32, n_mmq_blocks as i32, false);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    let err = ffi::moe_cuda_dot_q5k_q8_1_warp(
                        weight_ptr, x_ptr, y_ptr,
                        n_rows as i32, n_blocks as i32, q8_ptr);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                }
                Ok(())
            }
            GpuDType::Q6K => {
                // Q6K: MMQ 路径 (无 MMA)
                if n_rows % 16 == 0 {
                    let err = ffi::moe_cuda_dot_q6k_q8_0_mmq(
                        weight_ptr, x_ptr, y_ptr,
                        n_rows as i32, n_blocks as i32, q8_ptr);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    // Warp fallback
                    let n_q8_blocks = n_blocks * 8;
                    let err = ffi::moe_cuda_quantize_q8_0(x_ptr, q8_ptr, n_q8_blocks as i32);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                    let err = ffi::moe_cuda_dot_q6k_q8_0_warp(
                        weight_ptr, q8_ptr, y_ptr,
                        n_rows as i32, n_blocks as i32);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                }
                Ok(())
            }
            GpuDType::Q8_0 => {
                // Q8_0 MMA: 需要 pre-quantize 到 Q8_1 MMQ
                // Q8_0 block = 32 元素; Q8_1 MMQ block = 8 个 Q8_1 (256 元素) = 144 bytes
                // 所以 n_blocks_mmq = n_blocks_q8_0 / 8
                let n_blocks_mmq = n_blocks / 8;
                // n_cols=1 (decode) 优先走 MMQ (DP4A, 单列优化):
                //   MMA 8 col tile 在 n_cols=1 时浪费 7/8, 且需 2 次量化 (Q8_1 + MMQ).
                //   MMQ 只需 1 次量化 (Q8_0), DP4A 单列无浪费, 16 warps/block 并行度更高.
                if n_cols == 1 && n_rows % 16 == 0 {
                    let err = ffi::moe_cuda_dot_q8_0_q8_0_mmq(
                        weight_ptr, x_ptr, y_ptr,
                        n_rows as i32, n_blocks as i32, q8_ptr);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else if n_rows % 16 == 0 && n_blocks % 32 == 0 && n_blocks_mmq % 4 == 0 {
                    let n_mmq_blocks = n_blocks_mmq * 2;
                    let err = ffi::moe_cuda_quantize_q8_1(x_ptr, q8_ptr, (n_blocks * 8) as i32);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                    let err = ffi::moe_cuda_quantize_q8_1_mmq(
                        q8_ptr, mmq_ptr, n_blocks_mmq as i32);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                    let err = ffi::moe_cuda_dot_q8_0_q8_1_mma(
                        weight_ptr, mmq_ptr, y_ptr,
                        n_rows as i32, n_cols as i32, n_blocks_mmq as i32, n_mmq_blocks as i32, false);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else if n_rows % 16 == 0 {
                    // MMQ 大批次路径 (n_rows % 16 == 0)
                    let err = ffi::moe_cuda_dot_q8_0_q8_0_mmq(
                        weight_ptr, x_ptr, y_ptr,
                        n_rows as i32, n_blocks as i32, q8_ptr);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                } else {
                    // Warp fallback (n_rows < 16, 单 token decode)
                    let n_q8_blocks = n_blocks;
                    let err = ffi::moe_cuda_quantize_q8_0(x_ptr, q8_ptr, n_q8_blocks as i32);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                    let err = ffi::moe_cuda_dot_q8_0_q8_0_warp(
                        weight_ptr, q8_ptr, y_ptr,
                        n_rows as i32, n_blocks as i32);
                    if err != 0 { return Err(CudaError::Runtime(err)); }
                }
                Ok(())
            }
            // 其他 dtype: 委托给 launch_kernel_warp_dp4a
            _ => w.launch_kernel_warp_dp4a(x, y, x_q8_scratch),
        }
    }
    #[cfg(cpu_only)]
    {
        let _ = (weight_ptr, x_ptr, y_ptr, q8_ptr, mmq_ptr);
        Err(CudaError::NotAvailable)
    }
}
