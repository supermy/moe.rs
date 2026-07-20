//! GPU 异构推理后端。
//!
//! 实现 llama.cpp fit 机制：自动计算可放入显存的权重并卸载到 GPU，
//! 无法容纳的权重保留在 CPU。默认开启。
//!
//! 策略（参照 llama.cpp `common/fit.cpp`）：
//! 1. 计算各层 dense 权重（attention + shared expert）与 MoE 专家权重的大小
//! 2. 从后往前逐层上传到 GPU，直到显存不足
//! 3. GPU 层的 matmul 在 GPU 计算，CPU 层保持原逻辑

use crate::dequant;
use crate::gguf::GgufDType;
use crate::hparams::DeepSeek2HParams;
use crate::model::{LayerWeights, ModelWeights, WeightRef};
use crate::cpu;
use moe_cuda::{CudaBuffer, CudaDevice, CudaError, CudaGraph, GpuDType, GpuQuantWeight,
               GRAPH_PARAM_POS, GRAPH_PARAM_CACHE_LEN, GRAPH_PARAM_KV_DST_OFFSET};
use std::time::Instant;

/// fit 配置：决定哪些层卸载到 GPU。
#[derive(Debug, Clone)]
pub struct FitConfig {
    /// GPU 设备 ID。
    pub device_id: i32,
    /// 显存上限（字节），0 表示自动检测。
    pub vram_limit: usize,
    /// 显存预留（给 KV cache 等留空间）。
    pub vram_margin: usize,
    /// KV cache 容量（token 数），0 表示使用默认值 512。
    pub cache_capacity: usize,
    /// context 自动缩减下限（token 数），仅当 cache_capacity=0 时生效。
    /// 参照 llama.cpp common/fit.cpp Step 2: 当显存不足时线性插值缩小 context。
    pub n_ctx_min: usize,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            device_id: 0,
            vram_limit: 0,
            vram_margin: 128 * 1024 * 1024, // 128MB 预留（cudaMemGetInfo 已扣除 CUDA 上下文）
            cache_capacity: 0, // 使用默认值
            n_ctx_min: 128,   // context 自动缩减下限
        }
    }
}

/// 单层权重的 GPU 卸载状态。
pub struct GpuLayer {
    // Attention 2D 权重
    pub attn_q_a: Option<GpuQuantWeight>,
    pub attn_q_b: Option<GpuQuantWeight>,
    pub attn_kv_a_mqa: Option<GpuQuantWeight>,
    pub attn_output: Option<GpuQuantWeight>,
    // F16 权重的原始 GPU 缓冲区（attn_q_b / attn_output 为 F16 时使用）
    pub attn_q_b_f16: Option<CudaBuffer>,
    pub attn_output_f16: Option<CudaBuffer>,
    // Attention 3D 权重（按 head 上传）
    pub attn_k_b_heads: Vec<GpuQuantWeight>,
    pub attn_v_b_heads: Vec<GpuQuantWeight>,
    // Attention 3D 权重（完整 3D tensor，用于批量化 kernel）
    pub attn_k_b_full: Option<GpuQuantWeight>,
    pub attn_v_b_full: Option<GpuQuantWeight>,
    // Attention norm 权重（F32，上传原始字节）
    pub attn_q_a_norm: Vec<f32>,
    pub attn_kv_a_norm: Vec<f32>,
    pub attn_norm: Vec<f32>,
    // Shared expert 2D 权重
    pub ffn_gate_shexp: Option<GpuQuantWeight>,
    pub ffn_up_shexp: Option<GpuQuantWeight>,
    pub ffn_down_shexp: Option<GpuQuantWeight>,
    pub ffn_norm: Vec<f32>,
    // MoE 路由器
    pub ffn_gate_inp: Option<GpuQuantWeight>,
    /// F32 路由权重 GPU 缓冲区（UD 模型中 ffn_gate_inp 常为 F32）
    pub ffn_gate_inp_f32: Option<CudaBuffer>,
    pub exp_probs_b: Vec<f32>,
    /// exp_probs_b 的 GPU 副本，供 route_topk_nosync 使用。
    pub exp_probs_b_gpu: Option<CudaBuffer>,
    // MoE 专家权重（常驻 GPU，所有 64 个专家的完整权重）
    pub ffn_gate_exps_full: Option<GpuQuantWeight>,
    pub ffn_up_exps_full: Option<GpuQuantWeight>,
    pub ffn_down_exps_full: Option<GpuQuantWeight>,
    /// 该层的 MoE 专家权重是否常驻 GPU（所有 64 个专家）。
    pub moe_experts_resident: bool,
    /// 该层的 MoE 专家是否在 GPU 上（旧路径：per-token H2D 上传）。
    pub moe_on_gpu: bool,
    // GPU 常驻 norm 权重缓冲区（F32，上传原始字节）
    pub attn_norm_w_gpu: Option<CudaBuffer>,
    pub ffn_norm_w_gpu: Option<CudaBuffer>,
    pub attn_q_a_norm_w_gpu: Option<CudaBuffer>,
    pub attn_kv_a_norm_w_gpu: Option<CudaBuffer>,
}

/// GPU 模型：持有所有已上传到 GPU 的权重。
pub struct GpuModel {
    pub device: CudaDevice,
    pub layers: Vec<GpuLayer>,
    pub output: Option<GpuQuantWeight>,
    pub output_norm: Vec<f32>,
    /// output_norm 权重的 GPU 副本（f32），用于全 GPU 路径的 RMSNorm
    pub output_norm_gpu: CudaBuffer,
    /// token_embd 权重的 GPU 副本（量化），用于全 GPU embedding lookup
    /// 若权重 tied（output == token_embd），则为 None，使用 output 代替
    pub token_embd_gpu: Option<GpuQuantWeight>,
    /// 预分配的 x 缓冲区（最大 n_embd × 4 字节）
    pub x_buf: CudaBuffer,
    /// 预分配的 y 缓冲区（最大 vocab_size × 4 字节）
    pub y_buf: CudaBuffer,
    /// 预分配的 y2 缓冲区（gate+up 合并时的第二个输出，n_ff_exp × 4 字节）
    pub y_buf2: CudaBuffer,
    /// 预分配的 expert 输出缓冲区（4 × n_embd × 4 字节，用于批量 down matmul）
    pub expert_down_y_bufs: Vec<CudaBuffer>,
    /// 预分配的 expert gate+up 输出缓冲区（4 × n_ff_exp × 4 字节，用于批量 gate+up matmul）
    pub expert_gate_y_bufs: Vec<CudaBuffer>,
    pub expert_up_y_bufs: Vec<CudaBuffer>,
    /// 预分配的 fused expert FFN scratch 缓冲区（4 × 2*n_ff_exp × 4 字节，gate+up 中间结果）
    pub expert_scratch_bufs: Vec<CudaBuffer>,
    /// 预分配的 MLA attention 缓冲区
    pub mla_q_a_buf: CudaBuffer,
    pub mla_kv_a_buf: CudaBuffer,
    pub mla_q_buf: CudaBuffer,
    pub mla_head_y_bufs: Vec<CudaBuffer>,  // n_head 个，每个 kv_lora × 4
    pub mla_v_y_bufs: Vec<CudaBuffer>,     // n_head 个，每个 v_dim × 4
    /// 批量化 MLA 缓冲区（连续存储，用于 multi-head kernel）
    pub mla_head_y_buf: CudaBuffer,        // [n_head * kv_lora] k_b 吸收后输出
    pub mla_v_y_buf: CudaBuffer,           // [n_head * v_dim] v_b 解压后输出
    pub mla_rope_temp_buf: CudaBuffer,     // [n_head * rope_dim] assemble_q_full 临时缓冲区
    pub mla_output_buf: CudaBuffer,
    /// GPU 全流程中间结果缓冲区（避免 per-matmul D2H/H2D）
    pub h_buf: CudaBuffer,              // [n_embd] RMSNorm input/output
    pub q_a_buf: CudaBuffer,            // [q_lora] Q compressed
    pub q_buf: CudaBuffer,              // [n_head * head_dim_mla] Q decompressed (separate alloc, same size as mla_q_buf)
    pub kqv_buf: CudaBuffer,            // [n_head * kv_lora] attention output (compressed)
    pub kqv_dec_buf: CudaBuffer,        // [n_head * v_dim] V decompressed
    pub attn_out_buf: CudaBuffer,       // [n_embd] attention output projection
    pub ffn_out_buf: CudaBuffer,        // [n_embd] FFN output
    pub route_logits_buf: CudaBuffer,   // [n_expert] route logits
    pub shexp_out_buf: CudaBuffer,      // [n_embd] shared expert output
    pub x_next_buf: CudaBuffer,         // [n_embd] double buffer for residual
    pub ffn_gate_buf: CudaBuffer,       // [n_ff_exp] FFN gate
    pub ffn_up_buf: CudaBuffer,          // [n_ff_exp] FFN up
    pub ffn_act_buf: CudaBuffer,        // [n_ff_exp] SiLU(gate)*up
    /// Batch prefill 中间结果缓冲区（避免 per-token D2H/H2D）
    pub max_batch_size: usize,          // 最大 batch size（默认 cache_capacity.min(64)）
    pub h_batch_buf: CudaBuffer,        // [max_batch, n_embd]
    pub x_next_batch_buf: CudaBuffer,   // [max_batch, n_embd]
    pub q_a_batch_buf: CudaBuffer,      // [max_batch, q_lora]
    pub mla_kv_a_batch_buf: CudaBuffer, // [max_batch, kv_lora+rope_dim]
    pub q_batch_buf: CudaBuffer,        // [max_batch, n_head*q_dim]（assemble_q_full in-place 后为 q_full 布局）
    pub mla_head_y_batch_buf: CudaBuffer, // [max_batch, n_head*kv_lora]
    pub mla_rope_temp_batch_buf: CudaBuffer, // [max_batch, n_head*rope_dim] assemble_q_full batch 临时缓冲区
    pub q_full_batch_buf: CudaBuffer,   // [max_batch, n_head*q_dim]
    pub kqv_batch_buf: CudaBuffer,      // [max_batch, n_head*kv_lora]
    pub kqv_dec_batch_buf: CudaBuffer,  // [max_batch, n_head*v_dim]
    pub mla_v_y_batch_buf: CudaBuffer,  // [max_batch, n_head*v_dim]
    pub attn_out_batch_buf: CudaBuffer, // [max_batch, n_embd]
    pub ffn_gate_batch_buf: CudaBuffer, // [max_batch, max(n_ff, n_ff_exp)]
    pub ffn_up_batch_buf: CudaBuffer,   // [max_batch, max(n_ff, n_ff_exp)]
    pub ffn_out_batch_buf: CudaBuffer,  // [max_batch, n_embd]
    pub pos_batch_buf: CudaBuffer,      // [max_batch] i32
    /// token IDs 缓冲区（GPU 批量 embedding lookup 用，存 row_indices）
    pub token_ids_batch_buf: CudaBuffer, // [max_batch] i32
    /// Batch prefill Q8_1 量化 scratch（MMQ batch 内部量化 x 用）
    pub x_q8_scratch_batch: CudaBuffer, // [max_batch * max_n_q8_blocks * 36]
    /// Batch prefill block_q8_1_mmq 变换后激活（Tensor Core MMA 用）
    pub x_mmq_scratch_batch: CudaBuffer, // [max_batch * max_n_q8_blocks * 36]（与 Q8_1 scratch 等大）
    /// KV cache GPU 缓冲区（按层使用，最大 cache_capacity * row_width）
    pub kv_cache_buf: CudaBuffer,
    /// KV cache 容量（每层最大 token 数）
    pub cache_capacity: usize,
    /// 已使用的显存（字节）
    pub vram_used: usize,
    /// GPU 上的层数（从后往前）
    pub n_gpu_layers: usize,
    /// MoE 专家在 GPU 上的层数
    pub n_gpu_moe_layers: usize,
    /// 预分配的 MoE 专家权重缓冲区（4 experts × 3 weights）
    /// 每个元素对应一个 top-k 选中专家的权重，token 间复用
    /// gate/up 始终为 Q4K，down 可能为 Q4K 或 Q5K（按层不同）
    pub expert_gate_gw: Vec<GpuQuantWeight>,
    pub expert_up_gw: Vec<GpuQuantWeight>,
    pub expert_down_gw_q4k: Vec<GpuQuantWeight>,
    pub expert_down_gw_q5k: Vec<GpuQuantWeight>,
    /// DP4A 用的 Q8_0 量化 scratch 缓冲区
    /// x_q8_scratch: gate/up 输入量化 (n_embd/32 * 34 bytes)
    /// act_q8_scratch: down 输入量化 (n_ff_exp/32 * 34 bytes)
    pub x_q8_scratch: CudaBuffer,
    pub act_q8_scratch: CudaBuffer,
    /// 批量专家 FFN 缓冲区 (4 专家并行)
    /// expert_batch_y_buf: [4 * n_embd] f32 (contiguous down output)
    /// expert_batch_scratch_buf: [2 * 4 * n_ff_exp] f32 (gate_out + up_out)
    /// expert_indices_buf: [4] i32 (device array, 选中专家索引)
    /// expert_weights_buf: [4] f32 (device array, 专家累加权重)
    /// act_q8_scratch_batch: [4 * n_q8_blocks_down * 34] bytes (per-expert)
    pub expert_batch_y_buf: CudaBuffer,
    pub expert_batch_scratch_buf: CudaBuffer,
    pub expert_indices_buf: CudaBuffer,
    pub expert_weights_buf: CudaBuffer,
    pub act_q8_scratch_batch: CudaBuffer,
    /// MMA Tensor Core MoE FFN 用的 Q8_1 MMQ 布局 scratch
    /// x_mmq_scratch: [n_q8_blocks_max * 36] bytes (Q8_1 MMQ 变换后的 x, gate/up 共享)
    /// act_mmq_scratch_batch: [top_k * n_q8_blocks_down_max * 36] bytes (per-expert)
    pub x_mmq_scratch: CudaBuffer,
    pub act_mmq_scratch_batch: CudaBuffer,
    /// Shared expert 固定索引 [0]（n_experts=1 的融合 FFN 用）
    /// routing experts 每 token 覆盖 expert_indices_buf，故 shared expert 需独立缓冲区。
    pub shexp_indices_buf: CudaBuffer,
    /// Multi-head Q8_0 量化 scratch (k_b/v_b absorption DP4A)
    /// [max_batch * n_head * max_n_blocks_multi_head * 34] bytes
    pub x_q8_multi_head_scratch: CudaBuffer,
    /// 非居民 L1-L5 批量化：per-expert 权重指针数组 (device buffer)
    /// 每个缓冲区持有 [max_n_experts] 个设备指针 (8 bytes each)
    pub expert_gate_ptrs_buf: CudaBuffer,
    pub expert_up_ptrs_buf: CudaBuffer,
    pub expert_down_ptrs_buf: CudaBuffer,
    /// 非居民层专家权重缓存：记录每个 slot 当前持有的 expert index (-1 = 空)
    /// 跨 token 复用：若同一 expert 被再次选中，跳过 H2D 上传
    /// 维度 [n_layers]，每个 Cell 包含 [top_k] 个 slot 的 expert index
    /// 使用 Cell 实现内部可变性（forward 路径只有 &GpuModel 但需更新缓存）
    pub expert_cache_indices: Vec<std::cell::Cell<[i32; 4]>>,
    /// CUDA Graph 句柄（单 token decode 路径）。
    /// 当所有层都在 GPU 上且权重常驻时，捕获完整 47 层 kernel 序列为可重放图，
    /// 消除每 token ~300-500 次 kernel launch 的 CPU 调度开销。
    pub graph: Option<CudaGraph>,
    /// Graph 是否已成功捕获并可用。
    pub graph_ready: bool,
    /// Graph 捕获时使用的 cache_len（用于校验 replay 时形状一致）。
    pub graph_capture_cache_len: usize,
    /// 全 GPU 路径 logits 输出缓冲区 [vocab_size] f32
    /// Graph replay 后从此缓冲区下载 logits 到 CPU 进行采样
    pub logits_buf: CudaBuffer,
    /// GPU 采样输出缓冲区 [1] u32 — 采样后的 token_id
    pub token_id_buf: CudaBuffer,
    /// MT19937 RNG 状态缓冲区 [625] u32 (state[624] + index[1])
    /// 用于 GPU 全流程采样, 跨 token 复用
    pub rng_state_buf: CudaBuffer,
    /// GPU 采样器配置 (temp/top_k/top_p/min_p)
    /// 设为 Some 时 capture_decode_graph 会将采样内核加入图
    pub gpu_sampler: Option<GpuSamplerConfig>,
}

/// GPU 采样器配置 — 与 llama.cpp sampler 参数对应, 在 graph 捕获时固定。
#[derive(Debug, Clone, Copy)]
pub struct GpuSamplerConfig {
    pub temp: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
}

fn weight_byte_size(w: &WeightRef) -> usize {
    let (block_size, block_bytes) = dequant::block_info(w.dtype);
    let elems = w.nelements();
    let n_blocks = elems / block_size;
    n_blocks * block_bytes
}

fn to_gpu_dtype(dtype: GgufDType) -> Option<GpuDType> {
    match dtype {
        GgufDType::Q4K => Some(GpuDType::Q4K),
        GgufDType::Q5K => Some(GpuDType::Q5K),
        GgufDType::Q6K => Some(GpuDType::Q6K),
        GgufDType::Q8_0 => Some(GpuDType::Q8_0),
        // IQ 量化类型：基于网格/码本查找表，CUDA kernel 使用 __constant__ 内存查表
        GgufDType::IQ3XXS => Some(GpuDType::IQ3XXS),
        GgufDType::IQ3S => Some(GpuDType::IQ3S),
        GgufDType::IQ4NL => Some(GpuDType::IQ4NL),
        GgufDType::IQ4XS => Some(GpuDType::IQ4XS),
        GgufDType::IQ2S => Some(GpuDType::IQ2S),
        _ => None,
    }
}

fn upload_2d(weight: &WeightRef, n_in: usize) -> Option<GpuQuantWeight> {
    let gpu_dtype = to_gpu_dtype(weight.dtype)?;
    let (block_size, _) = dequant::block_info(weight.dtype);
    let n_blocks = n_in / block_size;
    let n_rows = weight.nelements() / n_in;
    match GpuQuantWeight::new(weight.data, n_rows, n_blocks, gpu_dtype) {
        Ok(gw) => Some(gw),
        Err(e) => {
            eprintln!("[moe] GPU 上传失败: {} (dtype={:?}, n_rows={}, n_blocks={})", e, gpu_dtype, n_rows, n_blocks);
            None
        }
    }
}

/// 从原始量化数据切片创建 GPU 权重（用于 MoE 专家即时上传）。
#[allow(dead_code)]
fn upload_2d_from_data(data: &[u8], dtype: GgufDType, n_in: usize, n_out: usize) -> Option<GpuQuantWeight> {
    let gpu_dtype = to_gpu_dtype(dtype)?;
    let (block_size, _) = dequant::block_info(dtype);
    let n_blocks = n_in / block_size;
    let n_rows = n_out;
    match GpuQuantWeight::new(data, n_rows, n_blocks, gpu_dtype) {
        Ok(gw) => Some(gw),
        Err(e) => {
            eprintln!("[moe] GPU 专家上传失败: {} (dtype={:?}, n_rows={}, n_blocks={})", e, gpu_dtype, n_rows, n_blocks);
            None
        }
    }
}


/// 上传完整 3D 权重（所有 head 作为单个连续 tensor）。
/// 用于批量化 multi-head kernel，消除 per-head launch 开销。
fn upload_3d(weight: &WeightRef) -> Option<GpuQuantWeight> {
    let dims = weight.dims_slice();
    if dims.len() < 3 {
        return None;
    }
    let d0 = dims[0] as usize;  // input dim (per head)
    let d1 = dims[1] as usize;  // output dim / n_rows (per head)
    let n_head = dims[2] as usize;
    let gpu_dtype = to_gpu_dtype(weight.dtype)?;
    let (block_size, _) = dequant::block_info(weight.dtype);
    let n_blocks = d0 / block_size;
    match GpuQuantWeight::new_3d(weight.data, n_head, d1, n_blocks, gpu_dtype) {
        Ok(gw) => Some(gw),
        Err(e) => {
            eprintln!("[moe] GPU 3D 上传失败: {} (dtype={:?}, n_head={}, n_rows={}, n_blocks={})",
                e, gpu_dtype, n_head, d1, n_blocks);
            None
        }
    }
}

fn read_f32(w: &WeightRef) -> Vec<f32> {
    let n = w.nelements();
    let mut out = vec![0.0f32; n];
    // F32 权重直接读取
    for (i, o) in out.iter_mut().enumerate().take(n) {
        *o = f32::from_le_bytes(w.data[i * 4..i * 4 + 4].try_into().unwrap());
    }
    out
}

impl GpuModel {
    /// 从模型权重创建 GPU 模型，自动计算可卸载的层数（fit 机制）。
    pub fn from_weights(
        weights: &ModelWeights,
        hp: &DeepSeek2HParams,
        config: &FitConfig,
    ) -> Result<Self, CudaError> {
        let device = CudaDevice::new(config.device_id)?;
        let n_layers = hp.block_count as usize;
        let n_embd = hp.embedding_length as usize;
        let vocab_size = hp.vocab_size as usize;

        // 获取显存上限：优先使用 cudaMemGetInfo 的实际空闲显存
        // 这样可以准确扣除 CUDA 上下文开销（~100-200 MB），允许更激进地利用 VRAM
        let (vram_limit, actual_free_bytes) = if config.vram_limit > 0 {
            (config.vram_limit, 0usize) // 用户指定上限时不查询
        } else {
            match device.free_memory_mb() {
                Ok(free_mb) => {
                    let free_bytes = free_mb as usize * 1024 * 1024;
                    let total_bytes = device.total_memory_mb as usize * 1024 * 1024;
                    eprintln!("[moe] fit: cudaMemGetInfo 报告总显存 {:.1} GB, 空闲 {:.1} GB",
                        total_bytes as f64 / 1e9, free_bytes as f64 / 1e9);
                    (total_bytes, free_bytes)
                }
                Err(_) => {
                    let total_bytes = device.total_memory_mb as usize * 1024 * 1024;
                    (total_bytes, 0usize)
                }
            }
        };
        // vram_available: 使用实际空闲显存（如果可用），否则用总显存减 margin
        let vram_available = if actual_free_bytes > 0 {
            // 实际空闲显存已扣除 CUDA 上下文，只需减去少量运行时预留
            actual_free_bytes.saturating_sub(config.vram_margin)
        } else {
            vram_limit.saturating_sub(config.vram_margin)
        };

        eprintln!("[moe] fit: 显存上限 {:.1} GB, 可用 {:.1} GB", vram_limit as f64 / 1e9, vram_available as f64 / 1e9);

        // 计算每层 dense 权重大小
        let dense_size_per_layer = |layer: &LayerWeights| -> usize {
            let mut total = 0;
            for w in [
                &layer.attn_q_a, &layer.attn_q_b, &layer.attn_kv_a_mqa,
                &layer.attn_output, &layer.ffn_gate_shexp, &layer.ffn_up_shexp,
                &layer.ffn_down_shexp, &layer.ffn_gate_inp,
            ].into_iter().flatten() {
                total += weight_byte_size(w);
            }
            // norm 权重 (F32)
            for w in [&layer.attn_q_a_norm, &layer.attn_kv_a_norm, &layer.attn_norm, &layer.ffn_norm].into_iter().flatten() {
                total += w.nelements() * 4;
            }
            // 3D 权重 (k_b, v_b)
            for w in [&layer.attn_k_b, &layer.attn_v_b].into_iter().flatten() {
                total += weight_byte_size(w);
            }
            // exp_probs_b
            if let Some(ref w) = &layer.exp_probs_b {
                total += w.nelements() * 4;
            }
            total
        };

        // 计算每层 MoE 专家权重大小
        let moe_size_per_layer = |layer: &LayerWeights| -> usize {
            let mut total = 0;
            for w in [&layer.ffn_gate_exps, &layer.ffn_up_exps, &layer.ffn_down_exps].into_iter().flatten() {
                total += weight_byte_size(w);
            }
            total
        };

        // output 权重
        let output = weights.output.unwrap_or(weights.token_embd);
        let output_size = weight_byte_size(&output);
        let output_norm_size = weights.output_norm.nelements() * 4;
        // 若 output 与 token_embd 不是 tied 权重，需要为 token_embd 预留额外显存。
        let token_embd_extra = if weights.output.is_some() {
            weight_byte_size(&weights.token_embd)
        } else {
            0
        };

        // 预留 output + 缓冲区空间
        let x_buf_size = n_embd * 4;
        let y_buf_size = vocab_size * 4;
        let buf_size = x_buf_size.max(y_buf_size);

        // KV cache 尺寸计算（参照 llama.cpp common/fit.cpp，将 KV cache 纳入显存预算）
        let kv_lora = hp.kv_lora_rank as usize;
        let rope_dim = hp.rope_dimension_count as usize;
        let row_width = kv_lora + rope_dim;
        // max_cache_len 可被 fit 自动缩减（仅当 cache_capacity=0 时）
        let mut max_cache_len = if config.cache_capacity > 0 { config.cache_capacity } else { 512 };
        let kv_cache_size = n_layers * max_cache_len * row_width * 4;

        // 额外预留从 128MB 减至 32MB：per-head k_b/v_b 冗余已移除，
        // 所有运行时缓冲区已在 from_weights 中预分配，KV cache 按 cache_capacity 计算
        let mut reserved = output_size + output_norm_size + token_embd_extra + buf_size + kv_cache_size + 32 * 1024 * 1024;

        let mut vram_used = output_size + output_norm_size + buf_size;

        // Step 1: 计算可以放多少层的 dense 权重
        let mut n_gpu_layers = 0;
        let mut n_gpu_moe_layers = 0;

        // 先计算所有层 dense 权重的总大小
        let mut dense_total = 0;
        let mut moe_total = 0;
        for layer in &weights.layers {
            dense_total += dense_size_per_layer(layer);
            moe_total += moe_size_per_layer(layer);
        }

        eprintln!("[moe] fit: dense 权重总计 {:.1} GB, MoE 专家权重总计 {:.1} GB",
            dense_total as f64 / 1e9, moe_total as f64 / 1e9);

        // context 自动缩减（参照 llama.cpp common/fit.cpp Step 2）
        // 仅当 cache_capacity=0（自动模式）且显存不足以放下全部权重时生效
        if config.cache_capacity == 0 {
            let total_weights = dense_total + moe_total;
            let total_needed = total_weights + reserved;
            if total_needed > vram_available {
                let deficit = total_needed - vram_available;
                let bytes_per_token = n_layers * row_width * 4;
                let reducible = max_cache_len.saturating_sub(config.n_ctx_min);
                let saveable = reducible * bytes_per_token;
                if saveable > 0 && saveable >= deficit {
                    // 线性插值计算所需的 context 大小
                    let new_ctx = ((max_cache_len * (saveable - deficit)) / saveable)
                        .max(config.n_ctx_min);
                    let saved = (max_cache_len - new_ctx) * bytes_per_token;
                    eprintln!("[moe] fit: context 自动缩减 {} → {} (节省 {:.1} MB)",
                        max_cache_len, new_ctx, saved as f64 / 1e6);
                    max_cache_len = new_ctx;
                    // 更新 reserved 预算（扣除节省的 KV cache 空间）
                    reserved -= saved;
                }
            }
        }

        // 从后往前逐层上传
        let mut gpu_layers: Vec<GpuLayer> = (0..n_layers).map(|_| GpuLayer {
            attn_q_a: None, attn_q_b: None, attn_kv_a_mqa: None, attn_output: None,
            attn_q_b_f16: None, attn_output_f16: None,
            attn_k_b_heads: Vec::new(), attn_v_b_heads: Vec::new(),
            attn_k_b_full: None, attn_v_b_full: None,
            attn_q_a_norm: Vec::new(), attn_kv_a_norm: Vec::new(), attn_norm: Vec::new(),
            ffn_gate_shexp: None, ffn_up_shexp: None, ffn_down_shexp: None, ffn_norm: Vec::new(),
            ffn_gate_inp: None, ffn_gate_inp_f32: None, exp_probs_b: Vec::new(), exp_probs_b_gpu: None,
            ffn_gate_exps_full: None, ffn_up_exps_full: None, ffn_down_exps_full: None,
            moe_experts_resident: false, moe_on_gpu: false,
            attn_norm_w_gpu: None, ffn_norm_w_gpu: None,
            attn_q_a_norm_w_gpu: None, attn_kv_a_norm_w_gpu: None,
        }).collect();

        // 为所有层填充 norm 权重（CPU 侧使用，体积小）
        for (i, gl) in gpu_layers.iter_mut().enumerate().take(n_layers) {
            let layer = &weights.layers[i];
            gl.attn_q_a_norm = layer.attn_q_a_norm.as_ref().map(read_f32).unwrap_or_default();
            gl.attn_kv_a_norm = layer.attn_kv_a_norm.as_ref().map(read_f32).unwrap_or_default();
            gl.attn_norm = layer.attn_norm.as_ref().map(read_f32).unwrap_or_default();
            gl.ffn_norm = layer.ffn_norm.as_ref().map(read_f32).unwrap_or_default();
            gl.exp_probs_b = layer.exp_probs_b.as_ref().map(read_f32).unwrap_or_default();
            // 上传 exp_probs_b 到 GPU，供 route_topk_nosync 使用。
            if !gl.exp_probs_b.is_empty() {
                let bytes = gl.exp_probs_b.len() * std::mem::size_of::<f32>();
                if let Ok(buf) = CudaBuffer::alloc(bytes) {
                    let bytes_slice = unsafe {
                        std::slice::from_raw_parts(gl.exp_probs_b.as_ptr() as *const u8, bytes)
                    };
                    if buf.copy_from_host(bytes_slice).is_ok() {
                        gl.exp_probs_b_gpu = Some(buf);
                    }
                }
            }
        }

        // ============================================================
        // fit 策略（参照 llama.cpp common/fit.cpp）：
        // 1. Attention（非路由专家，计算强度高）全部常驻 GPU
        // 2. Shared expert 常驻 GPU
        // 3. 路由专家用剩余显存常驻 GPU（部分），其余 CPU 计算
        // ============================================================

        // 计算每层各部分权重大小
        let shared_expert_size = |layer: &LayerWeights| -> usize {
            let mut total = 0;
            for w in [&layer.ffn_gate_shexp, &layer.ffn_up_shexp, &layer.ffn_down_shexp].into_iter().flatten() {
                total += weight_byte_size(w);
            }
            total
        };

        let attn_size = |layer: &LayerWeights| -> usize {
            let mut total = 0;
            for w in [
                &layer.attn_q_a, &layer.attn_q_b, &layer.attn_kv_a_mqa,
                &layer.attn_output, &layer.ffn_gate_inp,
            ].into_iter().flatten() {
                total += weight_byte_size(w);
            }
            // norm 权重 (F32)
            for w in [&layer.attn_q_a_norm, &layer.attn_kv_a_norm, &layer.attn_norm, &layer.ffn_norm].into_iter().flatten() {
                total += w.nelements() * 4;
            }
            // 3D 权重 (k_b, v_b)
            for w in [&layer.attn_k_b, &layer.attn_v_b].into_iter().flatten() {
                total += weight_byte_size(w);
            }
            // exp_probs_b
            if let Some(ref w) = &layer.exp_probs_b {
                total += w.nelements() * 4;
            }
            total
        };

        // Phase 1: 从后往前上传 attention 权重（计算强度高，优先常驻 GPU）
        for i in (0..n_layers).rev() {
            let layer = &weights.layers[i];
            let layer_attn_size = attn_size(layer);
            if layer_attn_size == 0 {
                continue;
            }
            if vram_used + layer_attn_size > vram_available - reserved {
                eprintln!("[moe] fit: 显存不足，无法上传 L{} attention ({:.1} MB)",
                    i, layer_attn_size as f64 / 1e6);
                continue;
            }
            let gl = &mut gpu_layers[i];
            gl.attn_q_a = layer.attn_q_a.as_ref().and_then(|w| upload_2d(w, n_embd));
            gl.attn_q_b = layer.attn_q_b.as_ref().and_then(|w| upload_2d(w, hp.q_lora_rank as usize));
            gl.attn_kv_a_mqa = layer.attn_kv_a_mqa.as_ref().and_then(|w| upload_2d(w, n_embd));
            gl.attn_output = layer.attn_output.as_ref().and_then(|w| upload_2d(w, hp.head_count as usize * hp.value_length_mla as usize));

            // F16 权重上传为原始 GPU 缓冲区（GpuQuantWeight 不支持 F16）
            // 用于 attn_q_b=F16 / attn_output=F16 时直接在 GPU 上做 F16×F32 matmul，
            // 替代 D2H → CPU matmul → H2D 的 fallback 路径。
            if let Some(ref w) = layer.attn_q_b {
                if w.dtype == GgufDType::F16 {
                    gl.attn_q_b_f16 = CudaBuffer::alloc(w.data.len()).ok()
                        .and_then(|buf| buf.copy_from_host(w.data).ok().map(|_| buf));
                }
            }
            if let Some(ref w) = layer.attn_output {
                if w.dtype == GgufDType::F16 {
                    gl.attn_output_f16 = CudaBuffer::alloc(w.data.len()).ok()
                        .and_then(|buf| buf.copy_from_host(w.data).ok().map(|_| buf));
                }
            }

            // 3D 权重上传：仅上传完整 3D tensor（批量化 kernel）
            // 不再上传 per-head 副本（与 full 3D 数据重复，浪费 ~125MB VRAM）
            if let Some(ref wk_b) = layer.attn_k_b {
                gl.attn_k_b_full = upload_3d(wk_b);
            }
            if let Some(ref wv_b) = layer.attn_v_b {
                gl.attn_v_b_full = upload_3d(wv_b);
            }

            // MoE 路由器
            if let Some(ref w) = layer.ffn_gate_inp {
                gl.ffn_gate_inp = upload_2d(w, n_embd);
                // F32 路由权重直接上传为 GPU 缓冲区，避免 D2H fallback
                if gl.ffn_gate_inp.is_none() {
                    if w.dtype == GgufDType::F32 {
                        let bytes = w.data.len();
                        if let Ok(buf) = CudaBuffer::alloc(bytes) {
                            if buf.copy_from_host(w.data).is_ok() {
                                gl.ffn_gate_inp_f32 = Some(buf);
                                vram_used += bytes;
                            }
                        }
                    }
                }
            }

            vram_used += layer_attn_size;
            n_gpu_layers += 1;
            let attn_dtypes = [
                ("q_a", layer.attn_q_a.as_ref().map(|w| format!("{:?}", w.dtype))),
                ("q_b", layer.attn_q_b.as_ref().map(|w| format!("{:?}", w.dtype))),
                ("kv_a", layer.attn_kv_a_mqa.as_ref().map(|w| format!("{:?}", w.dtype))),
                ("out", layer.attn_output.as_ref().map(|w| format!("{:?}", w.dtype))),
                ("k_b", layer.attn_k_b.as_ref().map(|w| format!("{:?}", w.dtype))),
                ("v_b", layer.attn_v_b.as_ref().map(|w| format!("{:?}", w.dtype))),
            ];
            let dtype_str = attn_dtypes.iter()
                .filter_map(|(n, d)| d.as_ref().map(|d| format!("{}={}", n, d)))
                .collect::<Vec<_>>().join(" ");
            eprintln!("[moe] fit: L{} attention 上传 ({:.1} MB), 累计 {:.1} GB | {}",
                i, layer_attn_size as f64 / 1e6, vram_used as f64 / 1e9, dtype_str);
        }

        // Phase 1.5: 上传 norm 权重到 GPU（F32，体积小，所有 GPU 层都需要）
        {
            fn upload_norm_f32(data: &[f32]) -> Option<CudaBuffer> {
                if data.is_empty() {
                    return None;
                }
                let bytes: Vec<u8> = data.iter().flat_map(|&v| v.to_le_bytes()).collect();
                let buf = CudaBuffer::alloc(bytes.len()).ok()?;
                buf.copy_from_host(&bytes).ok()?;
                Some(buf)
            }
            for gl in gpu_layers.iter_mut().take(n_layers) {
                if gl.attn_q_a.is_some() {
                    gl.attn_norm_w_gpu = upload_norm_f32(&gl.attn_norm);
                    gl.ffn_norm_w_gpu = upload_norm_f32(&gl.ffn_norm);
                    gl.attn_q_a_norm_w_gpu = upload_norm_f32(&gl.attn_q_a_norm);
                    gl.attn_kv_a_norm_w_gpu = upload_norm_f32(&gl.attn_kv_a_norm);
                }
            }
        }

        // Phase 2: 为所有层上传 FFN 权重（常驻 GPU）
        // - Dense 层: ffn_gate, ffn_up, ffn_down
        // - MoE 层: shared expert (ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp)
        for (i, (layer, gl)) in weights.layers.iter().zip(gpu_layers.iter_mut()).enumerate().take(n_layers) {
            let is_dense = hp.is_dense_layer(i as u32);

            if is_dense {
                // Dense 层 FFN 权重
                let mut dense_ffn_size = 0;
                for w in [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down].into_iter().flatten() {
                    dense_ffn_size += weight_byte_size(w);
                }
                if dense_ffn_size > 0 && vram_used + dense_ffn_size <= vram_available - reserved {
                    gl.ffn_gate_shexp = layer.ffn_gate.as_ref().and_then(|w| upload_2d(w, n_embd));
                    gl.ffn_up_shexp = layer.ffn_up.as_ref().and_then(|w| upload_2d(w, n_embd));
                    gl.ffn_down_shexp = layer.ffn_down.as_ref().and_then(|w| upload_2d(w, hp.feed_forward_length as usize));
                    vram_used += dense_ffn_size;
                    eprintln!("[moe] fit: L{} dense FFN 上传 ({:.1} MB), 累计 {:.1} GB",
                        i, dense_ffn_size as f64 / 1e6, vram_used as f64 / 1e9);
                }
            } else {
                // MoE 层 shared expert 权重
                let se_size = shared_expert_size(layer);
                if vram_used + se_size > vram_available - reserved {
                    eprintln!("[moe] fit: 显存不足，无法上传 L{} shared expert ({:.1} MB)",
                        i, se_size as f64 / 1e6);
                    break;
                }
                gl.ffn_gate_shexp = layer.ffn_gate_shexp.as_ref().and_then(|w| upload_2d(w, n_embd));
                gl.ffn_up_shexp = layer.ffn_up_shexp.as_ref().and_then(|w| upload_2d(w, n_embd));
                gl.ffn_down_shexp = layer.ffn_down_shexp.as_ref().and_then(|w| upload_2d(w, hp.expert_ffn_length as usize));
                vram_used += se_size;
                eprintln!("[moe] fit: L{} shared expert 上传 ({:.1} MB), 累计 {:.1} GB | gate={:?} up={:?} down={:?}",
                    i, se_size as f64 / 1e6, vram_used as f64 / 1e9,
                    layer.ffn_gate_shexp.as_ref().map(|w| w.dtype),
                    layer.ffn_up_shexp.as_ref().map(|w| w.dtype),
                    layer.ffn_down_shexp.as_ref().map(|w| w.dtype));
            }
        }

        // Phase 3: 从后往前尝试上传 MoE 路由专家权重（所有 64 个专家常驻）
        //
        // 使用 cudaMemGetInfo 获取 Phase 1/2 实际分配后的空闲显存，
        // 准确反映 per-head k_b/v_b 移除（~125MB）等优化后的可用空间。
        // 旧逻辑中 reserved 与 vram_used 双重计入 output_size+buf_size，
        // 导致预算偏保守 ~250MB，L4（365MB）被错误拒绝。
        let phase3_actual_free = device.free_memory_mb()
            .map(|mb| mb as usize * 1024 * 1024)
            .unwrap_or(vram_available);
        // 计算 Phase 3 之后所有 GPU 缓冲区分配的总大小（尚未分配，需预留）
        // 将计算提取为函数，以便在 context 缩减后重新计算
        let compute_post_phase3_buf_size = |mcl: usize| -> usize {
            let n_ff_exp_p = hp.expert_ffn_length as usize;
            let n_ff_p = hp.feed_forward_length as usize;
            let n_head_p = hp.head_count as usize;
            let n_expert_p = hp.expert_count as usize;
            let top_k_p = hp.expert_used_count as usize;
            let q_lora_p = hp.q_lora_rank as usize;
            let kv_lora_p = hp.kv_lora_rank as usize;
            let rope_dim_p = hp.rope_dimension_count as usize;
            let head_dim_mla_p = hp.key_length_mla as usize;
            let v_dim_p = hp.value_length_mla as usize;
            let q_dim_p = kv_lora_p + rope_dim_p;
            let row_width_p = kv_lora_p + rope_dim_p;
            let nope_dim_p = head_dim_mla_p - rope_dim_p;
            let (bs4k, bb4k) = dequant::block_info(GgufDType::Q4K);
            let (bs5k, bb5k) = dequant::block_info(GgufDType::Q5K);

            let out = output_size + output_norm_size + token_embd_extra;
            let xy = buf_size;
            let y2 = n_ff_exp_p * 4;
            let ed = 2 * top_k_p * n_ff_exp_p * (n_embd / bs4k) * bb4k
                + top_k_p * n_embd * (n_ff_exp_p / bs4k) * bb4k
                + top_k_p * n_embd * (n_ff_exp_p / bs5k) * bb5k;
            let ey = top_k_p * (n_ff_exp_p * 4 + n_ff_exp_p * 4 + n_embd * 4 + 2 * n_ff_exp_p * 4);
            let mla = q_lora_p * 4 + (kv_lora_p + rope_dim_p) * 4 + n_head_p * head_dim_mla_p * 4
                + n_head_p * (kv_lora_p * 4) + n_head_p * (v_dim_p * 4)
                + n_head_p * kv_lora_p * 4 + n_head_p * v_dim_p * 4
                + n_head_p * rope_dim_p * 4 + n_embd * 4;
            let pipe = n_embd * 4 * 5
                + q_lora_p * 4 + n_head_p * q_dim_p * 4 + n_head_p * kv_lora_p * 4
                + n_head_p * v_dim_p * 4 + n_expert_p * 4 + 3 * n_ff_p.max(n_ff_exp_p) * 4;
            let kvc = n_layers * mcl * row_width_p * 4;
            let max_in = n_embd.max(n_ff_p).max(n_head_p * v_dim_p).max(n_ff_exp_p).max(q_lora_p);
            let q8 = 2 * (max_in / 32) * 36;
            let bat = top_k_p * n_embd * 4 + 2 * top_k_p * n_ff_exp_p * 4 + top_k_p * 8
                + top_k_p * (n_ff_exp_p / 32) * 36;
            let max_batch_p = mcl.min(64);
            let mh = max_batch_p * n_head_p * (nope_dim_p.max(kv_lora_p) / 32) * 34 + 3 * top_k_p * 8;
            let batch_prefill = max_batch_p * (
                n_embd * 4 * 4
                + q_lora_p * 4
                + (kv_lora_p + rope_dim_p) * 4
                + n_head_p * head_dim_mla_p * 4
                + n_head_p * kv_lora_p * 4
                + n_head_p * q_dim_p * 4
                + n_head_p * kv_lora_p * 4
                + n_head_p * v_dim_p * 4 * 2
                + n_ff_p.max(n_ff_exp_p) * 4 * 2
                + 4
            );
            let batch_q8_scratch = max_batch_p * (max_in / 32) * 36;

            out + xy + y2 + ed + ey + mla + pipe + kvc + q8 + bat + mh
                + batch_prefill + batch_q8_scratch + 32 * 1024 * 1024
        };
        let mut post_phase3_buf_size = compute_post_phase3_buf_size(max_cache_len);
        let mut phase3_budget = phase3_actual_free.saturating_sub(post_phase3_buf_size);
        eprintln!("[moe] fit: Phase 3 实际空闲 {:.2} GB, 后续缓冲区预留 {:.1} MB, MoE 可用预算 {:.2} GB",
            phase3_actual_free as f64 / 1e9, post_phase3_buf_size as f64 / 1e6,
            phase3_budget as f64 / 1e9);

        for i in (0..n_layers).rev() {
            let layer = &weights.layers[i];
            let is_dense = hp.is_dense_layer(i as u32);
            if is_dense {
                continue;
            }
            let layer_moe_size = moe_size_per_layer(layer);
            if layer_moe_size == 0 {
                continue;
            }
            
            // 显存不足时尝试缩减 context（仅当 cache_capacity=0 时）
            if layer_moe_size > phase3_budget && config.cache_capacity == 0 {
                let deficit = layer_moe_size - phase3_budget;
                let bytes_per_token = n_layers * row_width * 4;
                let reducible = max_cache_len.saturating_sub(config.n_ctx_min);
                let saveable = reducible * bytes_per_token;
                
                if saveable > 0 && saveable >= deficit {
                    // 线性插值计算所需的 context 大小
                    let old_ctx = max_cache_len;
                    let new_ctx = ((max_cache_len * (saveable - deficit)) / saveable)
                        .max(config.n_ctx_min);
                    let old_post_phase3 = post_phase3_buf_size;
                    max_cache_len = new_ctx;
                    // 重新计算 post_phase3_buf_size（KV cache 变小了）
                    post_phase3_buf_size = compute_post_phase3_buf_size(max_cache_len);
                    let saved = old_post_phase3 - post_phase3_buf_size;
                    eprintln!("[moe] fit: Phase 3 显存不足，context 自动缩减 {} → {} (节省 {:.1} MB)",
                        old_ctx, max_cache_len, saved as f64 / 1e6);
                    // 更新 phase3_budget（扣除节省的空间）
                    phase3_budget += saved;
                } else {
                    eprintln!("[moe] fit: 显存不足，无法上传 L{} MoE 专家 ({:.1} MB), 剩余预算 {:.1} MB",
                        i, layer_moe_size as f64 / 1e6, phase3_budget as f64 / 1e6);
                    continue;
                }
            }
            
            if layer_moe_size > phase3_budget {
                eprintln!("[moe] fit: 显存不足，无法上传 L{} MoE 专家 ({:.1} MB), 剩余预算 {:.1} MB",
                        i, layer_moe_size as f64 / 1e6, phase3_budget as f64 / 1e6);
                continue;
            }
            let gl = &mut gpu_layers[i];
            let n_ff_exp = hp.expert_ffn_length as usize;
            let n_expert = hp.expert_count as usize;
            // 使用 new_3d 上传，设置 n_head=n_expert 以支持 per-expert weight offset
            gl.ffn_gate_exps_full = layer.ffn_gate_exps.as_ref().and_then(|w| {
                let gpu_dtype = to_gpu_dtype(w.dtype)?;
                let (block_size, _) = dequant::block_info(w.dtype);
                GpuQuantWeight::new_3d(w.data, n_expert, n_ff_exp, n_embd / block_size, gpu_dtype).ok()
            });
            gl.ffn_up_exps_full = layer.ffn_up_exps.as_ref().and_then(|w| {
                let gpu_dtype = to_gpu_dtype(w.dtype)?;
                let (block_size, _) = dequant::block_info(w.dtype);
                GpuQuantWeight::new_3d(w.data, n_expert, n_ff_exp, n_embd / block_size, gpu_dtype).ok()
            });
            gl.ffn_down_exps_full = layer.ffn_down_exps.as_ref().and_then(|w| {
                let gpu_dtype = to_gpu_dtype(w.dtype)?;
                let (block_size, _) = dequant::block_info(w.dtype);
                GpuQuantWeight::new_3d(w.data, n_expert, n_embd, n_ff_exp / block_size, gpu_dtype).ok()
            });
            if gl.ffn_gate_exps_full.is_some() && gl.ffn_up_exps_full.is_some() && gl.ffn_down_exps_full.is_some() {
                gl.moe_experts_resident = true;
                vram_used += layer_moe_size;
                phase3_budget = phase3_budget.saturating_sub(layer_moe_size);
                n_gpu_moe_layers += 1;
                let gate_dtype = layer.ffn_gate_exps.as_ref().map(|w| format!("{:?}", w.dtype)).unwrap_or_default();
                let up_dtype = layer.ffn_up_exps.as_ref().map(|w| format!("{:?}", w.dtype)).unwrap_or_default();
                let down_dtype = layer.ffn_down_exps.as_ref().map(|w| format!("{:?}", w.dtype)).unwrap_or_default();

                // IQ3_XXS decode 可预展开为 MMQ 布局（288B/block），避免运行时 grid/sign 查表。
                // 由于展开后显存占用约为原始 2.94 倍，默认不展开；可通过 MOE_IQ3XXS_EXPAND_MMQ=1
                // 在显存充足时启用。展开后 decode 阶段会优先使用展开后 MMVQ 路径。
                let expand_mmq = std::env::var("MOE_IQ3XXS_EXPAND_MMQ")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                if expand_mmq {
                    let mut expand_extra: usize = 0;
                    let needs_expand = |w: &Option<GpuQuantWeight>| {
                        w.as_ref().map(|gw| gw.dtype() == GpuDType::IQ3XXS && !gw.has_mmq_buffer()).unwrap_or(false)
                    };
                    if needs_expand(&gl.ffn_gate_exps_full) {
                        expand_extra += gl.ffn_gate_exps_full.as_ref().unwrap().buffer_bytes() * 190 / 98;
                    }
                    if needs_expand(&gl.ffn_up_exps_full) {
                        expand_extra += gl.ffn_up_exps_full.as_ref().unwrap().buffer_bytes() * 190 / 98;
                    }
                    if needs_expand(&gl.ffn_down_exps_full) {
                        expand_extra += gl.ffn_down_exps_full.as_ref().unwrap().buffer_bytes() * 190 / 98;
                    }
                    // 保守策略：仅当剩余预算足够容纳两倍展开额外开销时才展开，避免后续缓冲区分配 OOM。
                    if expand_extra > 0 && expand_extra * 2 <= phase3_budget {
                        let mut expanded_count = 0;
                        if let Some(ref mut gw) = gl.ffn_gate_exps_full {
                            if gw.dtype() == GpuDType::IQ3XXS && gw.transform_iq3xxs_to_mmq().is_ok() {
                                expanded_count += 1;
                            }
                        }
                        if let Some(ref mut gw) = gl.ffn_up_exps_full {
                            if gw.dtype() == GpuDType::IQ3XXS && gw.transform_iq3xxs_to_mmq().is_ok() {
                                expanded_count += 1;
                            }
                        }
                        if let Some(ref mut gw) = gl.ffn_down_exps_full {
                            if gw.dtype() == GpuDType::IQ3XXS && gw.transform_iq3xxs_to_mmq().is_ok() {
                                expanded_count += 1;
                            }
                        }
                        if expanded_count > 0 {
                            vram_used += expand_extra;
                            phase3_budget -= expand_extra;
                        }
                    }
                }

                eprintln!("[moe] fit: L{} MoE 专家常驻 GPU ({:.1} MB), 累计 {:.1} GB | gate={} up={} down={}",
                    i, layer_moe_size as f64 / 1e6, vram_used as f64 / 1e9, gate_dtype, up_dtype, down_dtype);
            }
        }

        // 上传 output 权重
        let gpu_output = {
            let gpu_dtype = to_gpu_dtype(output.dtype);
            match gpu_dtype {
                Some(dt) => {
                    let (block_size, _) = dequant::block_info(output.dtype);
                    match GpuQuantWeight::new(output.data, vocab_size, n_embd / block_size, dt) {
                        Ok(gw) => Some(gw),
                        Err(e) => {
                            eprintln!("[moe] output 上传失败: {}", e);
                            None
                        }
                    }
                }
                None => None,
            }
        };

        let output_norm = read_f32(&weights.output_norm);

        // 上传 output_norm 到 GPU（f32，用于全 GPU 路径 RMSNorm）
        let output_norm_gpu = {
            let mut bytes = Vec::with_capacity(output_norm.len() * 4);
            for &v in &output_norm {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let buf = CudaBuffer::alloc(bytes.len())?;
            buf.copy_from_host(&bytes)?;
            vram_used += output_norm.len() * 4;
            buf
        };

        // 上传 token_embd 到 GPU（若与 output 不同则单独上传）
        let token_embd_gpu = if weights.output.is_some() {
            // 非 tied 权重：output 和 token_embd 是不同权重，需单独上传 token_embd
            let embd = &weights.token_embd;
            match to_gpu_dtype(embd.dtype) {
                Some(dt) => {
                    let (block_size, _) = dequant::block_info(embd.dtype);
                    let n_blocks = n_embd / block_size;
                    match GpuQuantWeight::new(embd.data, vocab_size, n_blocks, dt) {
                        Ok(gw) => {
                            vram_used += embd.data.len();
                            eprintln!("[moe] token_embd 上传 GPU ({:.1} MB, dtype={:?})",
                                embd.data.len() as f64 / 1e6, dt);
                            Some(gw)
                        }
                        Err(e) => {
                            eprintln!("[moe] token_embd 上传失败: {}", e);
                            None
                        }
                    }
                }
                None => {
                    eprintln!("[moe] token_embd dtype {:?} 不支持 GPU，embedding 将在 CPU 执行", embd.dtype);
                    None
                }
            }
        } else {
            // tied 权重：token_embd == output，复用 gpu_model.output
            None
        };

        eprintln!("[moe] fit: GPU attention 层数 {}/{}, MoE 专家常驻 {}/{} 层, 显存使用 {:.1} GB",
            n_gpu_layers, n_layers, n_gpu_moe_layers,
            weights.layers.iter().filter(|l| l.ffn_gate_exps.is_some()).count(),
            vram_used as f64 / 1e9);

        let x_buf = CudaBuffer::alloc(buf_size)?;
        let y_buf = CudaBuffer::alloc(buf_size)?;
        // y_buf2 用于 gate+up 合并时的第二个输出（expert_ffn_length 大小即可）
        let y_buf2_size = hp.expert_ffn_length as usize * 4;
        let y_buf2 = CudaBuffer::alloc(y_buf2_size)?;

        // 预分配 MoE 专家权重缓冲区（4 experts × 3 weights）
        // gate/up 始终为 Q4K，down 可能为 Q4K 或 Q5K（按层不同），需要两套缓冲区
        let top_k = hp.expert_used_count as usize;
        let n_ff_exp = hp.expert_ffn_length as usize;
        let n_embd_usize = hp.embedding_length as usize;

        // 批量 expert 输出缓冲区（4 × gate_y + 4 × up_y + 4 × down_y + 4 × scratch）
        let mut expert_gate_y_bufs = Vec::new();
        let mut expert_up_y_bufs = Vec::new();
        let mut expert_down_y_bufs = Vec::new();
        let mut expert_scratch_bufs = Vec::new();
        for _ in 0..top_k {
            expert_gate_y_bufs.push(CudaBuffer::alloc(n_ff_exp * 4)?);
            expert_up_y_bufs.push(CudaBuffer::alloc(n_ff_exp * 4)?);
            expert_down_y_bufs.push(CudaBuffer::alloc(n_embd_usize * 4)?);
            expert_scratch_bufs.push(CudaBuffer::alloc(2 * n_ff_exp * 4)?);
        }

        let mut expert_gate_gw = Vec::new();
        let mut expert_up_gw = Vec::new();
        let mut expert_down_gw_q4k = Vec::new();
        let mut expert_down_gw_q5k = Vec::new();

        // 找到第一个 MoE 层获取专家权重维度
        let first_moe_layer = weights.layers.iter().find(|l| l.ffn_gate_exps.is_some());
        if let Some(moe_layer) = first_moe_layer {
            // gate: Q4K
            if let Some(ref w_gate) = moe_layer.ffn_gate_exps {
                let gate_dims = w_gate.dims_slice();
                let gate_n_in = gate_dims[0] as usize;
                let gate_n_out = gate_dims[1] as usize;
                let (block_size, _) = dequant::block_info(w_gate.dtype);
                let gate_n_blocks = gate_n_in / block_size;
                let gate_gpu_dtype = to_gpu_dtype(w_gate.dtype).unwrap();
                let gate_bytes_per_expert = gate_n_out * gate_n_blocks * dequant::block_info(w_gate.dtype).1;
                let dummy_gate = vec![0u8; gate_bytes_per_expert];
                for _ in 0..top_k {
                    expert_gate_gw.push(GpuQuantWeight::new(&dummy_gate, gate_n_out, gate_n_blocks, gate_gpu_dtype)?);
                }
            }
            // up: Q4K
            if let Some(ref w_up) = moe_layer.ffn_up_exps {
                let up_dims = w_up.dims_slice();
                let up_n_in = up_dims[0] as usize;
                let up_n_out = up_dims[1] as usize;
                let (block_size, _) = dequant::block_info(w_up.dtype);
                let up_n_blocks = up_n_in / block_size;
                let up_gpu_dtype = to_gpu_dtype(w_up.dtype).unwrap();
                let up_bytes_per_expert = up_n_out * up_n_blocks * dequant::block_info(w_up.dtype).1;
                let dummy_up = vec![0u8; up_bytes_per_expert];
                for _ in 0..top_k {
                    expert_up_gw.push(GpuQuantWeight::new(&dummy_up, up_n_out, up_n_blocks, up_gpu_dtype)?);
                }
            }
            // down: Q4K 和 Q5K 两套缓冲区
            {
                let down_dims = [n_ff_exp, n_embd_usize];
                let down_n_out = down_dims[1]; // embedding dim
                let down_n_blocks_q4k = n_ff_exp / 256;
                let down_n_blocks_q5k = n_ff_exp / 256;
                // Q4K down
                let q4k_bytes_per_expert = down_n_out * down_n_blocks_q4k * dequant::block_info(GgufDType::Q4K).1;
                let dummy_q4k = vec![0u8; q4k_bytes_per_expert];
                for _ in 0..top_k {
                    expert_down_gw_q4k.push(GpuQuantWeight::new(&dummy_q4k, down_n_out, down_n_blocks_q4k, GpuDType::Q4K)?);
                }
                // Q5K down
                let q5k_bytes_per_expert = down_n_out * down_n_blocks_q5k * dequant::block_info(GgufDType::Q5K).1;
                let dummy_q5k = vec![0u8; q5k_bytes_per_expert];
                for _ in 0..top_k {
                    expert_down_gw_q5k.push(GpuQuantWeight::new(&dummy_q5k, down_n_out, down_n_blocks_q5k, GpuDType::Q5K)?);
                }
            }
            let expert_vram = expert_gate_gw.iter().map(|g| g.buffer_bytes()).sum::<usize>()
                + expert_up_gw.iter().map(|g| g.buffer_bytes()).sum::<usize>()
                + expert_down_gw_q4k.iter().map(|g| g.buffer_bytes()).sum::<usize>()
                + expert_down_gw_q5k.iter().map(|g| g.buffer_bytes()).sum::<usize>();
            eprintln!("[moe] fit: 预分配专家缓冲区 {} × 4 × {} experts = {:.1} MB",
                top_k, 4, expert_vram as f64 / 1e6);
        }

        // 预分配 MLA attention 缓冲区
        let q_lora = hp.q_lora_rank as usize;
        let kv_lora = hp.kv_lora_rank as usize;
        let rope_dim = hp.rope_dimension_count as usize;
        let n_head = hp.head_count as usize;
        let head_dim_mla = hp.key_length_mla as usize;
        let v_dim = hp.value_length_mla as usize;
        let mla_q_a_buf = CudaBuffer::alloc(q_lora * 4)?;
        let mla_kv_a_buf = CudaBuffer::alloc((kv_lora + rope_dim) * 4)?;
        let mla_q_buf = CudaBuffer::alloc(n_head * head_dim_mla * 4)?;
        let mut mla_head_y_bufs = Vec::new();
        let mut mla_v_y_bufs = Vec::new();
        for _ in 0..n_head {
            mla_head_y_bufs.push(CudaBuffer::alloc(kv_lora * 4)?);
            mla_v_y_bufs.push(CudaBuffer::alloc(v_dim * 4)?);
        }
        // 批量化连续缓冲区（用于 multi-head kernel）
        let mla_head_y_buf = CudaBuffer::alloc(n_head * kv_lora * 4)?;
        let mla_v_y_buf = CudaBuffer::alloc(n_head * v_dim * 4)?;
        let mla_rope_temp_buf = CudaBuffer::alloc(n_head * rope_dim * 4)?;
        let mla_output_buf = CudaBuffer::alloc(n_embd * 4)?;

        // 预分配 GPU 全流程中间结果缓冲区
        let n_ff_exp = hp.expert_ffn_length as usize;
        let n_ff = hp.feed_forward_length as usize;
        let n_expert = hp.expert_count as usize;
        let q_dim = kv_lora + rope_dim; // 576 = MLA attention Q/K dimension after absorption
        let h_buf = CudaBuffer::alloc(n_embd * 4)?;
        let q_a_buf = CudaBuffer::alloc(q_lora * 4)?;
        let q_buf = CudaBuffer::alloc(n_head * q_dim * 4)?; // must fit q_full [n_head * q_dim]
        let kqv_buf = CudaBuffer::alloc(n_head * kv_lora * 4)?;
        let kqv_dec_buf = CudaBuffer::alloc(n_head * v_dim * 4)?;
        let attn_out_buf = CudaBuffer::alloc(n_embd * 4)?;
        let ffn_out_buf = CudaBuffer::alloc(n_embd * 4)?;
        let route_logits_buf = CudaBuffer::alloc(n_expert * 4)?;
        let shexp_out_buf = CudaBuffer::alloc(n_embd * 4)?;
        let x_next_buf = CudaBuffer::alloc(n_embd * 4)?;
        // ffn_gate/up/act buffers must fit both dense (n_ff=10240) and MoE (n_ff_exp=1536) layers
        let ffn_buf_size = n_ff.max(n_ff_exp) * 4;
        let ffn_gate_buf = CudaBuffer::alloc(ffn_buf_size)?;
        let ffn_up_buf = CudaBuffer::alloc(ffn_buf_size)?;
        let ffn_act_buf = CudaBuffer::alloc(ffn_buf_size)?;

        // KV cache GPU 缓冲区：使用 fit 阶段计算（可能已自动缩减）的 max_cache_len
        // KV cache buffer: one slot per layer, each slot is [max_cache_len * row_width]
        let kv_cache_buf = CudaBuffer::alloc(n_layers * max_cache_len * row_width * 4)?;

        // DP4A Q8_1 量化 scratch 缓冲区 (Q8_1 = 36 bytes/block, 预计算 sum)
        // 需要容纳所有可能的 Q4_K matmul 输入: n_embd, n_ff, n_head*v_dim, n_ff_exp, q_lora
        // Q8_1 格式: d(f16,2B) + s(f16,2B) + qs(i8×32,32B) = 36B
        // 兼容 Q8_0 格式 (34B): Q8_0 kernel 使用 stride 34, Q8_1 kernel 使用 stride 36
        let v_dim = hp.value_length_mla as usize;
        let max_input_elems = n_embd_usize
            .max(n_ff)
            .max(n_head * v_dim)
            .max(n_ff_exp)
            .max(q_lora);
        let n_q8_blocks_max = max_input_elems / 32;
        let x_q8_scratch = CudaBuffer::alloc(n_q8_blocks_max * 36)?;
        let act_q8_scratch = CudaBuffer::alloc(n_q8_blocks_max * 36)?;

        // 批量专家 FFN 缓冲区 (4 专家并行)
        let top_k = hp.expert_used_count as usize;
        let expert_batch_y_buf = CudaBuffer::alloc(top_k * n_embd_usize * 4)?;
        let expert_batch_scratch_buf = CudaBuffer::alloc(2 * top_k * n_ff_exp * 4)?;
        let expert_indices_buf = CudaBuffer::alloc(top_k * 4)?;  // i32 per expert
        let expert_weights_buf = CudaBuffer::alloc(top_k * 4)?;  // f32 per expert
        // act_q8 for batch down: 4 experts × n_q8_blocks_down × 36 bytes (Q8_1)
        let n_q8_blocks_down_max = n_ff_exp / 32;
        let act_q8_scratch_batch = CudaBuffer::alloc(top_k * n_q8_blocks_down_max * 36)?;
        // MMA Tensor Core MoE FFN: Q8_1 MMQ 布局 scratch (与 Q8_1 scratch 等大, 仅布局不同)
        let x_mmq_scratch = CudaBuffer::alloc(n_q8_blocks_max * 36)?;
        let act_mmq_scratch_batch = CudaBuffer::alloc(top_k * n_q8_blocks_down_max * 36)?;

        // Shared expert 固定索引 [0]：融合 FFN 以 n_experts=1 调用，
        // 复用 routing experts 的 scratch 缓冲区（n_experts=1 <= top_k）。
        // 预填 [0] 后不再修改，CUDA Graph 捕获后 replay 保持 [0]。
        let shexp_indices_buf = CudaBuffer::alloc(4)?;
        upload_i32_to_buf(&shexp_indices_buf, &[0i32])?;

        // 批量 prefill 中间结果缓冲区（默认 max_batch = cache_capacity.min(64)）
        let max_batch_size = max_cache_len.min(64);

        // Multi-head Q8_0 scratch for k_b/v_b absorption DP4A
        // k_b input dim per head = nope_dim, v_b input dim per head = kv_lora
        let nope_dim = head_dim_mla - rope_dim;
        let max_n_blocks_mh = (nope_dim.max(kv_lora)) / 32;
        let x_q8_multi_head_scratch = CudaBuffer::alloc(max_batch_size * n_head * max_n_blocks_mh * 34)?;

        // 非居民 L1-L5 批量化：per-expert 权重指针数组
        // 每个缓冲区持有 [top_k] 个设备指针 (8 bytes each on 64-bit)
        let expert_gate_ptrs_buf = CudaBuffer::alloc(top_k * 8)?;
        let expert_up_ptrs_buf = CudaBuffer::alloc(top_k * 8)?;
        let expert_down_ptrs_buf = CudaBuffer::alloc(top_k * 8)?;

        // 非居民专家权重缓存初始化：所有 slot 为空 (-1)
        // 使用 Cell 实现内部可变性：forward 路径持有 &GpuModel 但需更新缓存。
        // 每个 Cell 持有 [top_k] 个 slot 当前缓存的 expert index。
        let expert_cache_indices = (0..n_layers)
            .map(|_| std::cell::Cell::new([-1i32; 4]))
            .collect();

        // 批量 prefill 中间结果缓冲区（max_batch 已在上面定义）
        let ffn_batch_width = n_ff.max(n_ff_exp);
        let h_batch_buf = CudaBuffer::alloc(max_batch_size * n_embd * 4)?;
        let x_next_batch_buf = CudaBuffer::alloc(max_batch_size * n_embd * 4)?;
        let q_a_batch_buf = CudaBuffer::alloc(max_batch_size * q_lora * 4)?;
        let mla_kv_a_batch_buf = CudaBuffer::alloc(max_batch_size * (kv_lora + rope_dim) * 4)?;
        // q_batch_buf 需容纳 q_full 布局 [batch, n_head, q_dim]（assemble_q_full in-place 转换后），
        // q_dim = kv_lora + rope_dim > head_dim_mla，必须按 q_dim 分配（与单 token 路径 q_buf 一致）
        let q_batch_buf = CudaBuffer::alloc(max_batch_size * n_head * q_dim * 4)?;
        let mla_head_y_batch_buf = CudaBuffer::alloc(max_batch_size * n_head * kv_lora * 4)?;
        let mla_rope_temp_batch_buf = CudaBuffer::alloc(max_batch_size * n_head * rope_dim * 4)?;
        let q_full_batch_buf = CudaBuffer::alloc(max_batch_size * n_head * q_dim * 4)?;
        let kqv_batch_buf = CudaBuffer::alloc(max_batch_size * n_head * kv_lora * 4)?;
        let kqv_dec_batch_buf = CudaBuffer::alloc(max_batch_size * n_head * v_dim * 4)?;
        let mla_v_y_batch_buf = CudaBuffer::alloc(max_batch_size * n_head * v_dim * 4)?;
        let attn_out_batch_buf = CudaBuffer::alloc(max_batch_size * n_embd * 4)?;
        let ffn_gate_batch_buf = CudaBuffer::alloc(max_batch_size * ffn_batch_width * 4)?;
        let ffn_up_batch_buf = CudaBuffer::alloc(max_batch_size * ffn_batch_width * 4)?;
        let ffn_out_batch_buf = CudaBuffer::alloc(max_batch_size * n_embd * 4)?;
        let pos_batch_buf = CudaBuffer::alloc(max_batch_size * 4)?;
        let token_ids_batch_buf = CudaBuffer::alloc(max_batch_size * 4)?;
        let x_q8_scratch_batch = CudaBuffer::alloc(max_batch_size * n_q8_blocks_max * 36)?;
        // block_q8_1_mmq 布局与标准 Q8_1 布局每 4 块同占 144B，因此大小相同
        let x_mmq_scratch_batch = CudaBuffer::alloc(max_batch_size * n_q8_blocks_max * 36)?;

        // 全 GPU 路径 logits 输出缓冲区 [vocab_size] f32
        let logits_buf = CudaBuffer::alloc(vocab_size * 4)?;
        // GPU 采样输出缓冲区 [1] u32
        let token_id_buf = CudaBuffer::alloc(4)?;
        // MT19937 RNG 状态缓冲区 [625] u32 (state[624] + index[1])
        let rng_state_buf = CudaBuffer::alloc(625 * 4)?;

        Ok(GpuModel {
            device,
            layers: gpu_layers,
            output: gpu_output,
            output_norm,
            output_norm_gpu,
            token_embd_gpu,
            x_buf,
            y_buf,
            y_buf2,
            expert_down_y_bufs,
            expert_gate_y_bufs,
            expert_up_y_bufs,
            expert_scratch_bufs,
            mla_q_a_buf,
            mla_kv_a_buf,
            mla_q_buf,
            mla_head_y_bufs,
            mla_v_y_bufs,
            mla_head_y_buf,
            mla_v_y_buf,
            mla_rope_temp_buf,
            mla_output_buf,
            h_buf,
            q_a_buf,
            q_buf,
            kqv_buf,
            kqv_dec_buf,
            attn_out_buf,
            ffn_out_buf,
            route_logits_buf,
            shexp_out_buf,
            x_next_buf,
            ffn_gate_buf,
            ffn_up_buf,
            ffn_act_buf,
            max_batch_size,
            h_batch_buf,
            x_next_batch_buf,
            q_a_batch_buf,
            mla_kv_a_batch_buf,
            q_batch_buf,
            mla_head_y_batch_buf,
            mla_rope_temp_batch_buf,
            q_full_batch_buf,
            kqv_batch_buf,
            kqv_dec_batch_buf,
            mla_v_y_batch_buf,
            attn_out_batch_buf,
            ffn_gate_batch_buf,
            ffn_up_batch_buf,
            ffn_out_batch_buf,
            pos_batch_buf,
            token_ids_batch_buf,
            x_q8_scratch_batch,
            x_mmq_scratch_batch,
            kv_cache_buf,
            cache_capacity: max_cache_len,
            vram_used,
            n_gpu_layers,
            n_gpu_moe_layers,
            expert_gate_gw,
            expert_up_gw,
            expert_down_gw_q4k,
            expert_down_gw_q5k,
            x_q8_scratch,
            act_q8_scratch,
            expert_batch_y_buf,
            expert_batch_scratch_buf,
            expert_indices_buf,
            expert_weights_buf,
            act_q8_scratch_batch,
            x_mmq_scratch,
            act_mmq_scratch_batch,
            shexp_indices_buf,
            x_q8_multi_head_scratch,
            expert_gate_ptrs_buf,
            expert_up_ptrs_buf,
            expert_down_ptrs_buf,
            expert_cache_indices,
            graph: None,
            graph_ready: false,
            graph_capture_cache_len: 0,
            logits_buf,
            token_id_buf,
            rng_state_buf,
            gpu_sampler: None,
        })
    }

    /// 在 GPU 上执行量化 matmul：y = W @ x
    /// 使用预分配的缓冲区避免重复 malloc/free。
    pub fn gpu_matmul(
        &self,
        weight: &GpuQuantWeight,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), CudaError> {
        let result = weight.dot_batch_with_bufs(x, y, &self.x_buf, &self.y_buf);
        if let Err(ref e) = result {
            eprintln!("[moe] GPU matmul 失败: {} (x.len={}, y.len={})", e, x.len(), y.len());
        }
        result
    }

    /// 在 GPU 上执行量化 matmul（跳过 x 上传）：x 已在 x_buf 中。
    /// 用于同一 x 的连续 matmul（如 MoE 专家的 gate + up）。
    pub fn gpu_matmul_no_x_upload(
        &self,
        weight: &GpuQuantWeight,
        y: &mut [f32],
    ) -> Result<(), CudaError> {
        let result = weight.dot_batch_no_x_upload(y, &self.x_buf, &self.y_buf);
        if let Err(ref e) = result {
            eprintln!("[moe] GPU matmul (no x upload) 失败: {} (y.len={})", e, y.len());
        }
        result
    }

    /// P1-B 统一 matmul 路径：经 `moe_cuda::mul_mat_q` 调用，按 dtype 自动选 MMA/MMQ/warp。
    ///
    /// 相对 `gpu_matmul` 的优势:
    ///   * Q4K / Q5K / Q8_0: n_rows % 16 == 0 时走 MMA Tensor Cores, 16 行/block 提升 SM 占用
    ///   * Q6K: 走 MMQ DP4A (16 行/block) 替代每 weight block 1 warp 的旧路径
    ///   * IQ4_NL / IQ3_S / IQ4_XS: 走 MMQ DP4A
    ///   * IQ3_XXS: 走 MMVQ DP4A (vs 旧 `launch_kernel_warp` 的纯查找表 dot)
    ///   * 其他 dtype: 回退到 `launch_kernel_warp_dp4a`, 保持兼容
    ///
    /// 注意: 需要 x_q8_scratch / x_mmq_scratch 在 GpuModel 构造时预分配。
    /// KQV 路径: attn_q_b (n_rows=24576, n_blocks=3) 走此路径可省 30~50% wall time
    /// (具体数字见 benchmark/profile_compare/REPORT.md)。
    pub fn gpu_matmul_q(
        &self,
        weight: &GpuQuantWeight,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), CudaError> {
        // 1) H2D: 上传 x 到 x_buf
        let x_bytes = unsafe {
            std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4)
        };
        self.x_buf.copy_from_host(x_bytes)?;
        // 2) Launch: mul_mat_q 统一入口 (n_cols = x.len())
        moe_cuda::mul_mat_q(
            weight,
            &self.x_buf,
            &self.y_buf,
            x.len(),
            &self.x_q8_scratch,
            &self.x_mmq_scratch,
        )?;
        // 3) Sync + D2H
        GpuQuantWeight::device_sync()?;
        GpuQuantWeight::download_result(&self.y_buf, y)
    }

    /// 合并 gate+up matmul：上传 x → 启动 gate kernel → 启动 up kernel → sync → 下载两个结果。
    /// 将两次 cudaDeviceSynchronize 合并为一次，减少 GPU 空闲等待。
    pub fn gpu_matmul_gate_up(
        &self,
        gate_weight: &GpuQuantWeight,
        up_weight: &GpuQuantWeight,
        x: &[f32],
        gate_y: &mut [f32],
        up_y: &mut [f32],
    ) -> Result<(), CudaError> {
        let result = GpuQuantWeight::dot_batch_gate_up(
            gate_weight, up_weight, x,
            gate_y, up_y,
            &self.x_buf, &self.y_buf, &self.y_buf2,
        );
        if let Err(ref e) = result {
            eprintln!("[moe] GPU gate+up matmul 失败: {} (x.len={}, gate_y.len={}, up_y.len={})",
                e, x.len(), gate_y.len(), up_y.len());
        }
        result
    }

    /// Fused expert FFN: y = down @ (SiLU(gate @ x) * (up @ x))
    /// 所有计算在 GPU 上完成，只需 1 次 sync + 1 次 D2H。
    pub fn gpu_expert_ffn_fused(
        &self,
        rank: usize,
        x: &[f32],
        y: &mut [f32],
        n_ff_exp: usize,
        n_embd: usize,
        n_blocks_x: usize,
        n_blocks_down: usize,
        down_dtype: i32,
    ) -> Result<(), CudaError> {
        // 上传 x
        self.x_buf.copy_from_host(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) })?;

        let down_w: &GpuQuantWeight = match down_dtype {
            1 => &self.expert_down_gw_q5k[rank],
            _ => &self.expert_down_gw_q4k[rank],
        };

        moe_cuda::expert_ffn_q4k(
            &self.expert_gate_gw[rank],
            &self.expert_up_gw[rank],
            down_w,
            &self.x_buf,
            &self.expert_down_y_bufs[rank],
            &self.expert_scratch_bufs[rank],
            n_ff_exp,
            n_embd,
            n_blocks_x,
            n_blocks_down,
            down_dtype,
        )?;

        // 下载结果
        let y_bytes = y.len() * 4;
        let mut y_bytes_vec = vec![0u8; y_bytes];
        self.expert_down_y_bufs[rank].copy_to_host(&mut y_bytes_vec)?;
        for (i, chunk) in y_bytes_vec.chunks_exact(4).enumerate() {
            y[i] = f32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(())
    }
}

/// 单 token 完整前向（旧版异构：每步 D2H/H2D，保留用于对比测试）。
///
/// 时间线分析：每层分为 attention + FFN 两阶段，
/// GPU 层的 matmul 在 GPU 计算，RMSNorm/RoPE/attention/activation 在 CPU 计算。
pub fn forward_token_hybrid_legacy(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    gpu_model: &GpuModel,
    token_id: u32,
    kv_caches: &mut [Vec<f32>],
    cache_len: usize,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;

    // 1. Embedding lookup (CPU, 单行反量化)
    let mut x = cpu::dequantize_row_2d(&model.token_embd, token_id as usize);

    // 2. 逐层前向
    for (i, layer) in model.layers.iter().enumerate() {
        let gpu_layer = &gpu_model.layers[i];
        let on_gpu = gpu_layer.attn_q_a.is_some();

        // --- Attention (先 RMSNorm) ---
        let mut h = x.clone();
        cpu::rms_norm_inplace(&mut h, &gpu_layer.attn_norm, hp.rms_epsilon);

        let attn_out = if on_gpu {
            mla_forward_hybrid(layer, gpu_layer, gpu_model, hp, &h, &mut kv_caches[i], cache_len + 1, pos)?
        } else {
            cpu::mla_forward_direct(layer, hp, &h, &mut kv_caches[i], cache_len + 1, pos)?
        };

        for j in 0..n_embd {
            x[j] += attn_out[j];
        }

        // --- FFN (先 RMSNorm) ---
        let mut h = x.clone();
        cpu::rms_norm_inplace(&mut h, &gpu_layer.ffn_norm, hp.rms_epsilon);

        let ffn_out = if hp.is_dense_layer(i as u32) {
            if on_gpu {
                ffn_forward_dense_hybrid(layer, gpu_layer, gpu_model, hp, &h)?
            } else {
                cpu::ffn_forward_dense_direct(layer, hp, &h)?
            }
        } else {
            moe_forward_hybrid(layer, gpu_layer, gpu_model, hp, &h)?
        };

        for j in 0..n_embd {
            x[j] += ffn_out[j];
        }
    }

    // 3. Output norm (CPU)
    cpu::rms_norm_inplace(&mut x, &gpu_model.output_norm, hp.rms_epsilon);

    Ok(x)
}

/// 带 profiling 的单 token 前向（异构版本）。
/// 返回 (hidden_state, timing_info)，timing_info 包含各阶段耗时。
pub fn forward_token_hybrid_profiled(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    gpu_model: &GpuModel,
    token_id: u32,
    kv_caches: &mut [Vec<f32>],
    cache_len: usize,
    pos: usize,
) -> Result<(Vec<f32>, Vec<(String, u64)>), String> {
    let n_embd = hp.embedding_length as usize;
    let n_layers = model.layers.len();
    let mut timings = Vec::new();

    let t = Instant::now();
    let mut x = cpu::dequantize_row_2d(&model.token_embd, token_id as usize);
    timings.push(("embedding".into(), t.elapsed().as_micros() as u64));

    let mut x_on_gpu = false;
    for (i, layer) in model.layers.iter().enumerate() {
        let gpu_layer = &gpu_model.layers[i];
        let on_gpu = gpu_layer.attn_q_a.is_some();
        let is_last = i == n_layers - 1;
        let next_is_cpu = !is_last && gpu_model.layers[i + 1].attn_q_a.is_none();
        let download_output = is_last || next_is_cpu;

        if on_gpu {
            let t = Instant::now();
            let mut stage_timings = Vec::new();
            x = forward_layer_gpu(
                layer, gpu_layer, gpu_model, hp, i, &x, x_on_gpu,
                &mut kv_caches[i], cache_len + 1, pos, download_output,
                Some(&mut stage_timings),
            )?;
            x_on_gpu = !download_output;
            let layer_us = t.elapsed().as_micros() as u64;
            timings.extend(stage_timings);
            timings.push((format!("L{:02}_layer_G", i), layer_us));
        } else {
            if x_on_gpu {
                GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
                download_f32_from_buf(&gpu_model.x_next_buf, &mut x).map_err(|e| e.to_string())?;
                x_on_gpu = false;
            }
            let t = Instant::now();
            let mut h = x.clone();
            cpu::rms_norm_inplace(&mut h, &gpu_layer.attn_norm, hp.rms_epsilon);
            let norm_ms = t.elapsed().as_micros() as u64;

            let t = Instant::now();
            let attn_out = cpu::mla_forward_direct(layer, hp, &h, &mut kv_caches[i], cache_len + 1, pos)?;
            let attn_us = t.elapsed().as_micros() as u64;

            for j in 0..n_embd { x[j] += attn_out[j]; }

            let t = Instant::now();
            let mut h = x.clone();
            cpu::rms_norm_inplace(&mut h, &gpu_layer.ffn_norm, hp.rms_epsilon);

            let ffn_out = if hp.is_dense_layer(i as u32) {
                cpu::ffn_forward_dense_direct(layer, hp, &h)?
            } else {
                moe_forward_hybrid(layer, gpu_layer, gpu_model, hp, &h)?
            };
            let ffn_us = t.elapsed().as_micros() as u64;

            for j in 0..n_embd { x[j] += ffn_out[j]; }

            timings.push((format!("L{:02}_norm", i), norm_ms));
            timings.push((format!("L{:02}_attn_C", i), attn_us));
            timings.push((format!("L{:02}_ffn_C", i), ffn_us));
        }
    }

    if x_on_gpu {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        download_f32_from_buf(&gpu_model.x_next_buf, &mut x).map_err(|e| e.to_string())?;
    }

    let t = Instant::now();
    cpu::rms_norm_inplace(&mut x, &gpu_model.output_norm, hp.rms_epsilon);
    timings.push(("output_norm".into(), t.elapsed().as_micros() as u64));

    Ok((x, timings))
}

/// 从隐藏状态计算 logits（GPU 版本，使用预加载的 output 权重）。
/// 使用 DP4A 路径（Q6_K × Q8_0），替代 float warp kernel，~2x 加速。
pub fn compute_logits_hybrid(
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, CudaError> {
    let vocab_size = hp.vocab_size as usize;
    let mut logits = vec![0.0f32; vocab_size];
    if let Some(ref gw) = gpu_model.output {
        // 上传 x 到 x_buf (H2D)
        let x_bytes = unsafe {
            std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4)
        };
        gpu_model.x_buf.copy_from_host(x_bytes)?;
        // 使用 DP4A warp kernel（与 graph 路径一致），消除 F32 batch kernel 的 4ms/token 瓶颈
        gw.launch_kernel_warp_dp4a(
            &gpu_model.x_buf, &gpu_model.y_buf, &gpu_model.x_q8_scratch,
        )?;
        // sync + download
        GpuQuantWeight::device_sync()?;
        GpuQuantWeight::download_result(&gpu_model.y_buf, &mut logits)?;
    }
    Ok(logits)
}

/// MLA 注意力前向（异构版本：matmul 在 GPU，其余在 CPU）。
pub fn mla_forward_hybrid(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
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

    let k_b_all_on_gpu = gpu_layer.attn_k_b_heads.len() == n_head;
    let v_b_all_on_gpu = gpu_layer.attn_v_b_heads.len() == n_head;

    // --- 1. Q 压缩 + KV 压缩（共享 x，批量启动，1 次 sync）---
    let mut q_a = vec![0.0f32; q_lora];
    let mut kv_pe = vec![0.0f32; kv_lora + rope_dim];
    if let (Some(q_a_gw), Some(kv_a_gw)) = (gpu_layer.attn_q_a.as_ref(), gpu_layer.attn_kv_a_mqa.as_ref()) {
        GpuQuantWeight::dot_batch_multi(
            &[q_a_gw, kv_a_gw],
            x,
            &mut [&mut q_a, &mut kv_pe],
            &gpu_model.x_buf,
            &[&gpu_model.mla_q_a_buf, &gpu_model.mla_kv_a_buf],
        ).map_err(|e| e.to_string())?;
    } else {
        // CPU 回退
        if let Some(ref w) = layer.attn_q_a {
            cpu::matmul_quant_direct_par(w, x, n_embd, &mut q_a);
        }
        if let Some(ref w) = layer.attn_kv_a_mqa {
            cpu::matmul_quant_direct_par(w, x, n_embd, &mut kv_pe);
        }
    }
    cpu::rms_norm_inplace(&mut q_a, &gpu_layer.attn_q_a_norm, eps);

    // --- 2. Q 解压 (GPU) ---
    // P1-B: 用 mul_mat_q 统一入口替代旧的 gpu_matmul (后者对 IQ 类型走无 DP4A 的查找表 warp 路径)
    // attn_q_b: n_rows=24576 (16 倍数), Q4K/Q5K/Q6K/Q8_0 走 MMA Tensor Cores 或 MMQ DP4A,
    //          IQ3_XXS 走 MMVQ DP4A, IQ4_NL/IQ3_S/IQ4_XS 走 MMQ DP4A (16 倍数).
    let mut q = vec![0.0f32; n_head * head_dim_mla];
    if let Some(ref gw) = gpu_layer.attn_q_b {
        gpu_model.gpu_matmul_q(gw, &q_a, &mut q).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.attn_q_b {
        cpu::matmul_quant_direct_par(w, &q_a, q_lora, &mut q);
    }

    // --- 3. RoPE (CPU) ---
    let freq_base = hp.rope_freq_base;
    for h in 0..n_head {
        let off = h * head_dim_mla + nope_dim;
        cpu::rope_norm(&mut q[off..off + rope_dim], pos as f32, rope_dim, freq_base);
    }
    let mut k_pe = kv_pe[kv_lora..].to_vec();
    cpu::rope_norm(&mut k_pe, pos as f32, rope_dim, freq_base);

    // --- 4. KV 压缩 RMSNorm (CPU) ---
    let mut kv_cmpr = kv_pe[..kv_lora].to_vec();
    cpu::rms_norm_inplace(&mut kv_cmpr, &gpu_layer.attn_kv_a_norm, eps);

    // --- 5. 写入 KV cache ---
    let cache_off = pos * row_width;
    kv_cache[cache_off..cache_off + kv_lora].copy_from_slice(&kv_cmpr);
    kv_cache[cache_off + kv_lora..cache_off + row_width].copy_from_slice(&k_pe);

    // --- 6. 吸收：q_nope_absorbed = W_k_b @ q_nope（20 head 批量，1 次 sync）---
    let mut q_absorbed = vec![0.0f32; n_head * kv_lora];
    if k_b_all_on_gpu {
        // 批量启动所有 20 个 head 的 k_b matmul
        // 每个 head 有不同的 x（q 的不同切片），所以不能直接用 dot_batch_multi
        // 但可以逐 head 启动 kernel 不 sync，最后统一 sync
        for h in 0..n_head {
            let q_off = h * head_dim_mla;
            let q_slice = &q[q_off..q_off + nope_dim];
            // 上传 q_slice 到 x_buf
            let x_bytes = q_slice.len() * 4;
            gpu_model.x_buf.copy_from_host(unsafe {
                std::slice::from_raw_parts(q_slice.as_ptr() as *const u8, x_bytes)
            }).map_err(|e| e.to_string())?;
            gpu_layer.attn_k_b_heads[h].launch_kernel(&gpu_model.x_buf, &gpu_model.mla_head_y_bufs[h])
                .map_err(|e| e.to_string())?;
        }
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        // 下载所有 head 结果
        for h in 0..n_head {
            GpuQuantWeight::download_result(&gpu_model.mla_head_y_bufs[h], &mut q_absorbed[h * kv_lora..(h + 1) * kv_lora])
                .map_err(|e| e.to_string())?;
        }
    } else if let Some(ref wk_b) = layer.attn_k_b {
        for h in 0..n_head {
            let head_data = cpu::head_raw_data(wk_b, h);
            let q_off = h * head_dim_mla;
            cpu::matmul_quant_data_par(head_data, wk_b.dtype, &q[q_off..q_off + nope_dim], nope_dim, &mut q_absorbed[h * kv_lora..(h + 1) * kv_lora]);
        }
    }

    // --- 7. 组装 Q (CPU) ---
    let q_dim = kv_lora + rope_dim;
    let mut q_full = vec![0.0f32; n_head * q_dim];
    for h in 0..n_head {
        q_full[h * q_dim..h * q_dim + kv_lora].copy_from_slice(&q_absorbed[h * kv_lora..(h + 1) * kv_lora]);
        let pe_off = h * head_dim_mla + nope_dim;
        q_full[h * q_dim + kv_lora..h * q_dim + q_dim].copy_from_slice(&q[pe_off..pe_off + rope_dim]);
    }

    // --- 8. Attention (CPU, MQA) ---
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
        cpu::softmax_inplace(&mut scores);
        let kqv_h = &mut kqv[h * kv_lora..(h + 1) * kv_lora];
        for t in 0..cache_len {
            let v_t = &kv_cache[t * row_width..t * row_width + kv_lora];
            let w = scores[t];
            for d in 0..kv_lora {
                kqv_h[d] += w * v_t[d];
            }
        }
    }

    // --- 9. V 解压（20 head 批量，1 次 sync）---
    let mut kqv_dec = vec![0.0f32; n_head * v_dim];
    if v_b_all_on_gpu {
        for h in 0..n_head {
            let kqv_h = &kqv[h * kv_lora..(h + 1) * kv_lora];
            let x_bytes = kqv_h.len() * 4;
            gpu_model.x_buf.copy_from_host(unsafe {
                std::slice::from_raw_parts(kqv_h.as_ptr() as *const u8, x_bytes)
            }).map_err(|e| e.to_string())?;
            gpu_layer.attn_v_b_heads[h].launch_kernel(&gpu_model.x_buf, &gpu_model.mla_v_y_bufs[h])
                .map_err(|e| e.to_string())?;
        }
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        for h in 0..n_head {
            GpuQuantWeight::download_result(&gpu_model.mla_v_y_bufs[h], &mut kqv_dec[h * v_dim..(h + 1) * v_dim])
                .map_err(|e| e.to_string())?;
        }
    } else if let Some(ref wv_b) = layer.attn_v_b {
        for h in 0..n_head {
            let head_data = cpu::head_raw_data(wv_b, h);
            cpu::matmul_quant_data_par(head_data, wv_b.dtype, &kqv[h * kv_lora..(h + 1) * kv_lora], kv_lora, &mut kqv_dec[h * v_dim..(h + 1) * v_dim]);
        }
    }

    // --- 10. 输出投影 (GPU) ---
    let mut out = vec![0.0f32; n_embd];
    if let Some(ref gw) = gpu_layer.attn_output {
        gpu_model.gpu_matmul(gw, &kqv_dec, &mut out).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.attn_output {
        cpu::matmul_quant_direct_par(w, &kqv_dec, n_head * v_dim, &mut out);
    }

    Ok(out)
}

/// Dense FFN 前向（异构版本）。
pub fn ffn_forward_dense_hybrid(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff = hp.feed_forward_length as usize;

    let mut gate = vec![0.0f32; n_ff];
    let mut up = vec![0.0f32; n_ff];

    // 优先用 GPU，回退到 CPU
    if let Some(ref gw) = gpu_layer.ffn_gate_shexp {
        gpu_model.gpu_matmul(gw, x, &mut gate).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_gate {
        cpu::matmul_quant_direct_par(w, x, n_embd, &mut gate);
    }

    if let Some(ref gw) = gpu_layer.ffn_up_shexp {
        gpu_model.gpu_matmul(gw, x, &mut up).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_up {
        cpu::matmul_quant_direct_par(w, x, n_embd, &mut up);
    }

    let mut act = vec![0.0f32; n_ff];
    for i in 0..n_ff {
        act[i] = cpu::silu(gate[i]) * up[i];
    }

    let mut out = vec![0.0f32; n_embd];
    if let Some(ref gw) = gpu_layer.ffn_down_shexp {
        gpu_model.gpu_matmul(gw, &act, &mut out).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_down {
        cpu::matmul_quant_direct_par(w, &act, n_ff, &mut out);
    }

    Ok(out)
}

/// MoE FFN 前向（异构版本：路由 + 共享专家在 GPU，专家 FFN 视情况）。
pub fn moe_forward_hybrid(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff_exp = hp.expert_ffn_length as usize;
    let n_expert = hp.expert_count as usize;
    let top_k = hp.expert_used_count as usize;
    let w_scale = hp.expert_weights_scale;

    // --- 1. 路由概率 (GPU) ---
    // 将 x 上传到 GPU 一次，计算 logits 后保留在 GPU，避免 D2H。
    let mut x_on_gpu = false;
    if let Some(ref gw) = gpu_layer.ffn_gate_inp {
        gpu_model.x_buf.copy_from_host(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) })
            .map_err(|e| format!("x upload failed: {}", e))?;
        x_on_gpu = true;
        gw.launch_kernel_warp_dp4a(&gpu_model.x_buf, &gpu_model.route_logits_buf, &gpu_model.x_q8_scratch)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref w_f32) = gpu_layer.ffn_gate_inp_f32 {
        gpu_model.x_buf.copy_from_host(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) })
            .map_err(|e| format!("x upload failed: {}", e))?;
        x_on_gpu = true;
        moe_cuda::matmul_f32(w_f32, &gpu_model.x_buf, &gpu_model.route_logits_buf, n_expert, n_embd)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_gate_inp {
        let mut logits = vec![0.0f32; n_expert];
        cpu::matmul_quant_direct_par(w, x, n_embd, &mut logits);
        upload_f32_to_buf(&gpu_model.route_logits_buf, &logits).map_err(|e| e.to_string())?;
    }

    // GPU: 融合 sigmoid + route + top-k + weight_norm 单 kernel [nosync]
    // 对标 llama.cpp topk_moe_cuda，消除 sigmoid + route_topk 两个独立 kernel。
    // 直接输出到 expert_indices_buf / expert_weights_buf。
    let exp_probs_b_ptr = gpu_layer.exp_probs_b_gpu.as_ref();
    let use_norm = hp.expert_weights_norm;
    moe_cuda::fused_route_topk_nosync(
        &gpu_model.route_logits_buf,
        exp_probs_b_ptr,
        &gpu_model.expert_indices_buf,
        &gpu_model.expert_weights_buf,
        n_expert,
        top_k,
        w_scale,
        use_norm,
    ).map_err(|e| e.to_string())?;

    // --- 2. 专家 FFN ---
    // 三条路径：
    //   a) 常驻路径：moe_experts_resident=true → 直接用 GPU 上的常驻权重（无 H2D）
    //   b) per-token 上传路径：expert_gate_gw 非空 + attention 在 GPU → H2D 上传后 fused kernel
    //   c) CPU 回退路径
    let mut out = vec![0.0f32; n_embd];
    let w_gate_exps = layer.ffn_gate_exps.as_ref().ok_or("missing ffn_gate_exps")?;
    let w_up_exps = layer.ffn_up_exps.as_ref().ok_or("missing ffn_up_exps")?;
    let w_down_exps = layer.ffn_down_exps.as_ref().ok_or("missing ffn_down_exps")?;

    let down_gpu_dtype = to_gpu_dtype(w_down_exps.dtype);
    let down_dtype_int = match down_gpu_dtype {
        Some(GpuDType::Q5K) => 1,
        _ => 0,
    };

    // 计算 n_blocks 参数
    let (block_size_gate, _) = dequant::block_info(w_gate_exps.dtype);
    let (block_size_down, _) = dequant::block_info(w_down_exps.dtype);
    let n_blocks_x = n_embd / block_size_gate;
    let n_blocks_down = n_ff_exp / block_size_down;

    if gpu_layer.moe_experts_resident {
        // 路径 a：常驻专家权重，无需 H2D 上传。
        // route_topk_nosync 已把索引/权重写入 device buffer，直接在 GPU 上批量化 FFN 并加权，
        // 仅最后下载一次加权结果，消除 top-k 后的 D2H 与逐专家下载。
        let gate_full = gpu_layer.ffn_gate_exps_full.as_ref().unwrap();
        let up_full = gpu_layer.ffn_up_exps_full.as_ref().unwrap();
        let down_full = gpu_layer.ffn_down_exps_full.as_ref().unwrap();

        // 若路由时尚未上传 x，则在此处上传
        if !x_on_gpu {
            gpu_model.x_buf.copy_from_host(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) })
                .map_err(|e| format!("x upload failed: {}", e))?;
        }

        // Batch expert FFN：一次 launch 处理 4 个常驻专家，x 量化一次，
        // Q5_K down 走 Q8_1 MMQ DP4A 路径，避免 warp kernel 的逐专家同步开销。
        moe_cuda::expert_ffn_q4k_q8_1_resident_dp4a_batch(
            gate_full, up_full, down_full,
            &gpu_model.x_buf,
            &gpu_model.expert_batch_y_buf,
            &gpu_model.expert_batch_scratch_buf,
            n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype_int,
            &gpu_model.expert_indices_buf,
            top_k,
            n_ff_exp, n_embd,
            &gpu_model.x_q8_scratch,
            &gpu_model.act_q8_scratch_batch,
        ).map_err(|e| e.to_string())?;

        // 在 GPU 上一次性完成 weighted sum，避免下载 4 个专家输出到 CPU。
        gpu_model.ffn_out_buf.fill_zero().map_err(|e| e.to_string())?;
        moe_cuda::batched_axpy_nosync(
            &gpu_model.expert_batch_y_buf, &gpu_model.ffn_out_buf,
            &gpu_model.expert_weights_buf, n_embd, top_k,
        ).map_err(|e| e.to_string())?;

        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        GpuQuantWeight::download_result(&gpu_model.ffn_out_buf, &mut out).map_err(|e| e.to_string())?;
    } else {
        // 路径 b 与 c 仍需要 CPU 侧的 selected/weights，在此处统一下载。
        let mut selected_i32 = vec![0i32; top_k];
        download_i32_from_buf(&gpu_model.expert_indices_buf, &mut selected_i32)
            .map_err(|e| e.to_string())?;
        let selected: Vec<usize> = selected_i32.iter().map(|&v| v as usize).collect();
        let mut weights = vec![0.0f32; top_k];
        download_f32_from_buf(&gpu_model.expert_weights_buf, &mut weights)
            .map_err(|e| e.to_string())?;

        if !gpu_model.expert_gate_gw.is_empty() && gpu_layer.attn_q_a.is_some() {
        // 路径 b：per-token H2D 上传 + fused kernel
        for (rank, &expert_idx) in selected.iter().enumerate() {
            let gate_data = expert_raw_data_cpu(w_gate_exps, expert_idx);
            let up_data = expert_raw_data_cpu(w_up_exps, expert_idx);
            let down_data = expert_raw_data_cpu(w_down_exps, expert_idx);

            gpu_model.expert_gate_gw[rank].update_weight(gate_data).map_err(|e| e.to_string())?;
            gpu_model.expert_up_gw[rank].update_weight(up_data).map_err(|e| e.to_string())?;
            let down_gw: &GpuQuantWeight = match down_gpu_dtype {
                Some(GpuDType::Q4K) => &gpu_model.expert_down_gw_q4k[rank],
                Some(GpuDType::Q5K) => &gpu_model.expert_down_gw_q5k[rank],
                _ => &gpu_model.expert_down_gw_q5k[rank],
            };
            down_gw.update_weight(down_data).map_err(|e| e.to_string())?;
        }

        // 若路由时尚未上传 x，则在此处上传
        if !x_on_gpu {
            gpu_model.x_buf.copy_from_host(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) })
                .map_err(|e| format!("x upload failed: {}", e))?;
        }
        for rank in 0..selected.len() {
            let down_w: &GpuQuantWeight = match down_gpu_dtype {
                Some(GpuDType::Q4K) => &gpu_model.expert_down_gw_q4k[rank],
                Some(GpuDType::Q5K) => &gpu_model.expert_down_gw_q5k[rank],
                _ => &gpu_model.expert_down_gw_q5k[rank],
            };
            moe_cuda::expert_ffn_q4k_nosync(
                &gpu_model.expert_gate_gw[rank],
                &gpu_model.expert_up_gw[rank],
                down_w,
                &gpu_model.x_buf,
                &gpu_model.expert_down_y_bufs[rank],
                &gpu_model.expert_scratch_bufs[rank],
                n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype_int,
            ).map_err(|e| e.to_string())?;
        }
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;

        for (rank, &w) in weights.iter().enumerate().take(selected.len()) {
            let mut expert_out = vec![0.0f32; n_embd];
            GpuQuantWeight::download_result(&gpu_model.expert_down_y_bufs[rank], &mut expert_out).map_err(|e| e.to_string())?;
            for i in 0..n_embd {
                out[i] += w * expert_out[i];
            }
        }
        } else {
            // 路径 c：CPU 回退
            for (rank, &expert_idx) in selected.iter().enumerate() {
                let gate_data = expert_raw_data_cpu(w_gate_exps, expert_idx);
                let up_data = expert_raw_data_cpu(w_up_exps, expert_idx);
                let down_data = expert_raw_data_cpu(w_down_exps, expert_idx);

                let mut gate = vec![0.0f32; n_ff_exp];
                let mut up = vec![0.0f32; n_ff_exp];
                cpu::matmul_quant_data_par(gate_data, w_gate_exps.dtype, x, n_embd, &mut gate);
                cpu::matmul_quant_data_par(up_data, w_up_exps.dtype, x, n_embd, &mut up);

                let mut act = vec![0.0f32; n_ff_exp];
                for i in 0..n_ff_exp {
                    act[i] = cpu::silu(gate[i]) * up[i];
                }

                let mut expert_out = vec![0.0f32; n_embd];
                cpu::matmul_quant_data_par(down_data, w_down_exps.dtype, &act, n_ff_exp, &mut expert_out);

                let w = weights[rank];
                for i in 0..n_embd {
                    out[i] += w * expert_out[i];
                }
            }
        }
    }

    // --- 6. 共享专家 (GPU + CPU 回退) ---
    let mut gate = vec![0.0f32; n_ff_exp];
    let mut up = vec![0.0f32; n_ff_exp];
    if let Some(ref gw) = gpu_layer.ffn_gate_shexp {
        gpu_model.gpu_matmul(gw, x, &mut gate).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_gate_shexp {
        cpu::matmul_quant_direct_par(w, x, n_embd, &mut gate);
    }
    if let Some(ref gw) = gpu_layer.ffn_up_shexp {
        gpu_model.gpu_matmul(gw, x, &mut up).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_up_shexp {
        cpu::matmul_quant_direct_par(w, x, n_embd, &mut up);
    }

    let mut act = vec![0.0f32; n_ff_exp];
    for i in 0..n_ff_exp {
        act[i] = cpu::silu(gate[i]) * up[i];
    }

    let mut shexp_out = vec![0.0f32; n_embd];
    if let Some(ref gw) = gpu_layer.ffn_down_shexp {
        gpu_model.gpu_matmul(gw, &act, &mut shexp_out).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_down_shexp {
        cpu::matmul_quant_direct_par(w, &act, n_ff_exp, &mut shexp_out);
    }

    for i in 0..n_embd {
        out[i] += shexp_out[i];
    }

    Ok(out)
}

/// 带 profiling 的 MoE FFN 前向。
pub fn moe_forward_hybrid_profiled(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    x: &[f32],
) -> Result<(Vec<f32>, Vec<(&'static str, u64)>), String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff_exp = hp.expert_ffn_length as usize;
    let n_expert = hp.expert_count as usize;
    let top_k = hp.expert_used_count as usize;
    let w_scale = hp.expert_weights_scale;
    let mut timings = Vec::new();

    // --- 1. 路由概率 (GPU) ---
    let t = Instant::now();
    let mut logits = vec![0.0f32; n_expert];
    if let Some(ref gw) = gpu_layer.ffn_gate_inp {
        gpu_model.gpu_matmul(gw, x, &mut logits).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_gate_inp {
        cpu::matmul_quant_direct_par(w, x, n_embd, &mut logits);
    }
    let probs: Vec<f32> = logits.iter().map(|&v| cpu::sigmoid(v)).collect();
    timings.push(("route", t.elapsed().as_micros() as u64));

    // --- 2-4. Top-k ---
    let t = Instant::now();
    let mut selection_probs = probs.clone();
    if !gpu_layer.exp_probs_b.is_empty() {
        for (sp, &b) in selection_probs.iter_mut().zip(gpu_layer.exp_probs_b.iter()).take(n_expert) {
            *sp += b;
        }
    }
    let (selected, _) = cpu::topk_select(&selection_probs, top_k);
    let mut weights: Vec<f32> = selected.iter().map(|&i| probs[i]).collect();
    let sum: f32 = weights.iter().sum();
    let sum = sum.max(6.103_515_6e-5);
    for w in &mut weights { *w = *w / sum * w_scale; }
    timings.push(("topk", t.elapsed().as_micros() as u64));

    // --- 5. 专家 FFN ---
    let t = Instant::now();
    let mut out = vec![0.0f32; n_embd];
    let w_gate_exps = layer.ffn_gate_exps.as_ref().ok_or("missing ffn_gate_exps")?;
    let w_up_exps = layer.ffn_up_exps.as_ref().ok_or("missing ffn_up_exps")?;
    let w_down_exps = layer.ffn_down_exps.as_ref().ok_or("missing ffn_down_exps")?;

    let down_gpu_dtype = to_gpu_dtype(w_down_exps.dtype);
    let down_dtype_int = match down_gpu_dtype {
        Some(GpuDType::Q5K) => 1,
        _ => 0,
    };
    let (block_size_gate, _) = dequant::block_info(w_gate_exps.dtype);
    let (block_size_down, _) = dequant::block_info(w_down_exps.dtype);
    let n_blocks_x = n_embd / block_size_gate;
    let n_blocks_down = n_ff_exp / block_size_down;

    if gpu_layer.moe_experts_resident {
        // 路径 a：常驻专家权重，无需 H2D 上传
        let gate_full = gpu_layer.ffn_gate_exps_full.as_ref().unwrap();
        let up_full = gpu_layer.ffn_up_exps_full.as_ref().unwrap();
        let down_full = gpu_layer.ffn_down_exps_full.as_ref().unwrap();

        gpu_model.x_buf.copy_from_host(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) })
            .map_err(|e| format!("x upload failed: {}", e))?;

        // Batch expert FFN：一次 launch 处理 4 个常驻专家，Q5_K down 走 MMQ DP4A。
        moe_cuda::expert_ffn_q4k_q8_1_resident_dp4a_batch(
            gate_full, up_full, down_full,
            &gpu_model.x_buf,
            &gpu_model.expert_batch_y_buf,
            &gpu_model.expert_batch_scratch_buf,
            n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype_int,
            &gpu_model.expert_indices_buf,
            top_k,
            n_ff_exp, n_embd,
            &gpu_model.x_q8_scratch,
            &gpu_model.act_q8_scratch_batch,
        ).map_err(|e| e.to_string())?;
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;

        let mut batch_y = vec![0.0f32; top_k * n_embd];
        GpuQuantWeight::download_result(&gpu_model.expert_batch_y_buf, &mut batch_y).map_err(|e| e.to_string())?;
        for (rank, &w) in weights.iter().enumerate().take(top_k) {
            let offset = rank * n_embd;
            for i in 0..n_embd { out[i] += w * batch_y[offset + i]; }
        }
    } else if !gpu_model.expert_gate_gw.is_empty() && gpu_layer.attn_q_a.is_some() {
        // 路径 b：per-token H2D 上传 + fused kernel
        for (rank, &expert_idx) in selected.iter().enumerate() {
            let gate_data = expert_raw_data_cpu(w_gate_exps, expert_idx);
            let up_data = expert_raw_data_cpu(w_up_exps, expert_idx);
            let down_data = expert_raw_data_cpu(w_down_exps, expert_idx);

            gpu_model.expert_gate_gw[rank].update_weight(gate_data).map_err(|e| e.to_string())?;
            gpu_model.expert_up_gw[rank].update_weight(up_data).map_err(|e| e.to_string())?;
            let down_gw: &GpuQuantWeight = match down_gpu_dtype {
                Some(GpuDType::Q4K) => &gpu_model.expert_down_gw_q4k[rank],
                Some(GpuDType::Q5K) => &gpu_model.expert_down_gw_q5k[rank],
                _ => &gpu_model.expert_down_gw_q5k[rank],
            };
            down_gw.update_weight(down_data).map_err(|e| e.to_string())?;
        }

        gpu_model.x_buf.copy_from_host(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) })
            .map_err(|e| format!("x upload failed: {}", e))?;
        for rank in 0..selected.len() {
            let down_w: &GpuQuantWeight = match down_gpu_dtype {
                Some(GpuDType::Q4K) => &gpu_model.expert_down_gw_q4k[rank],
                Some(GpuDType::Q5K) => &gpu_model.expert_down_gw_q5k[rank],
                _ => &gpu_model.expert_down_gw_q5k[rank],
            };
            moe_cuda::expert_ffn_q4k_nosync(
                &gpu_model.expert_gate_gw[rank],
                &gpu_model.expert_up_gw[rank],
                down_w,
                &gpu_model.x_buf,
                &gpu_model.expert_down_y_bufs[rank],
                &gpu_model.expert_scratch_bufs[rank],
                n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype_int,
            ).map_err(|e| e.to_string())?;
        }
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;

        for (rank, &w) in weights.iter().enumerate().take(selected.len()) {
            let mut expert_out = vec![0.0f32; n_embd];
            GpuQuantWeight::download_result(&gpu_model.expert_down_y_bufs[rank], &mut expert_out).map_err(|e| e.to_string())?;
            for i in 0..n_embd { out[i] += w * expert_out[i]; }
        }
    } else {
        for (rank, &expert_idx) in selected.iter().enumerate() {
            let gate_data = expert_raw_data_cpu(w_gate_exps, expert_idx);
            let up_data = expert_raw_data_cpu(w_up_exps, expert_idx);
            let down_data = expert_raw_data_cpu(w_down_exps, expert_idx);

            let mut gate = vec![0.0f32; n_ff_exp];
            let mut up = vec![0.0f32; n_ff_exp];
            cpu::matmul_quant_data_par(gate_data, w_gate_exps.dtype, x, n_embd, &mut gate);
            cpu::matmul_quant_data_par(up_data, w_up_exps.dtype, x, n_embd, &mut up);

            let mut act = vec![0.0f32; n_ff_exp];
            for i in 0..n_ff_exp { act[i] = cpu::silu(gate[i]) * up[i]; }

            let mut expert_out = vec![0.0f32; n_embd];
            cpu::matmul_quant_data_par(down_data, w_down_exps.dtype, &act, n_ff_exp, &mut expert_out);

            let w = weights[rank];
            for i in 0..n_embd { out[i] += w * expert_out[i]; }
        }
    }
    timings.push(("experts_gpu", t.elapsed().as_micros() as u64));

    // --- 6. 共享专家 ---
    let t = Instant::now();
    let mut gate = vec![0.0f32; n_ff_exp];
    let mut up = vec![0.0f32; n_ff_exp];
    if let Some(ref gw) = gpu_layer.ffn_gate_shexp {
        gpu_model.gpu_matmul(gw, x, &mut gate).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_gate_shexp {
        cpu::matmul_quant_direct_par(w, x, n_embd, &mut gate);
    }
    if let Some(ref gw) = gpu_layer.ffn_up_shexp {
        gpu_model.gpu_matmul(gw, x, &mut up).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_up_shexp {
        cpu::matmul_quant_direct_par(w, x, n_embd, &mut up);
    }

    let mut act = vec![0.0f32; n_ff_exp];
    for i in 0..n_ff_exp { act[i] = cpu::silu(gate[i]) * up[i]; }

    let mut shexp_out = vec![0.0f32; n_embd];
    if let Some(ref gw) = gpu_layer.ffn_down_shexp {
        gpu_model.gpu_matmul(gw, &act, &mut shexp_out).map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_down_shexp {
        cpu::matmul_quant_direct_par(w, &act, n_ff_exp, &mut shexp_out);
    }

    for i in 0..n_embd { out[i] += shexp_out[i]; }
    timings.push(("shared_gpu", t.elapsed().as_micros() as u64));

    Ok((out, timings))
}

/// 从 3D 专家栈中获取单个专家的原始量化数据切片（CPU 版本）。
fn expert_raw_data_cpu<'b>(weight: &'b WeightRef, expert_idx: usize) -> &'b [u8] {
    let dims = weight.dims_slice();
    let n_in = dims[0] as usize;
    let n_out = dims[1] as usize;
    let elems_per_expert = n_in * n_out;
    let (block_size, block_bytes) = dequant::block_info(weight.dtype);
    let blocks_per_expert = elems_per_expert / block_size;
    let byte_offset = expert_idx * blocks_per_expert * block_bytes;
    let byte_len = blocks_per_expert * block_bytes;
    &weight.data[byte_offset..byte_offset + byte_len]
}

// ============================================================
// GPU 全流程优化版：中间结果留在 GPU，减少 D2H/H2D
// ============================================================

/// 上传 f32 切片到 GPU CudaBuffer（辅助函数）。
pub fn upload_f32_to_buf(buf: &CudaBuffer, data: &[f32]) -> Result<(), CudaError> {
    let bytes: Vec<u8> = data.iter().flat_map(|&v| v.to_le_bytes()).collect();
    buf.copy_from_host(&bytes)
}

/// 上传 u32 切片到 GPU CudaBuffer（辅助函数）。
pub fn upload_u32_to_buf(buf: &CudaBuffer, data: &[u32]) -> Result<(), CudaError> {
    let bytes: Vec<u8> = data.iter().flat_map(|&v| v.to_le_bytes()).collect();
    buf.copy_from_host(&bytes)
}

/// 从 GPU CudaBuffer 下载 u32 切片（辅助函数）。
pub fn download_u32_from_buf(buf: &CudaBuffer, data: &mut [u32]) -> Result<(), CudaError> {
    let mut bytes = vec![0u8; data.len() * 4];
    buf.copy_to_host(&mut bytes)?;
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        data[i] = u32::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok(())
}

/// 上传 i32 切片到 GPU CudaBuffer（辅助函数）。
pub fn upload_i32_to_buf(buf: &CudaBuffer, data: &[i32]) -> Result<(), CudaError> {
    let bytes: Vec<u8> = data.iter().flat_map(|&v| v.to_le_bytes()).collect();
    buf.copy_from_host(&bytes)
}

/// 从 GPU CudaBuffer 下载 f32 切片（辅助函数）。
pub fn download_f32_from_buf(buf: &CudaBuffer, data: &mut [f32]) -> Result<(), CudaError> {
    let mut bytes = vec![0u8; data.len() * 4];
    buf.copy_to_host(&mut bytes)?;
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        data[i] = f32::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok(())
}

/// 从 GPU CudaBuffer 带字节偏移下载 f32 切片（辅助函数）。
pub fn download_f32_from_buf_offset(
    buf: &CudaBuffer,
    data: &mut [f32],
    src_byte_offset: usize,
) -> Result<(), CudaError> {
    let mut bytes = vec![0u8; data.len() * 4];
    buf.copy_to_host_offset(&mut bytes, src_byte_offset)?;
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        data[i] = f32::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok(())
}

/// 从 GPU CudaBuffer 下载 i32 切片（辅助函数）。
fn download_i32_from_buf(buf: &CudaBuffer, data: &mut [i32]) -> Result<(), CudaError> {
    let mut bytes = vec![0u8; data.len() * 4];
    buf.copy_to_host(&mut bytes)?;
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        data[i] = i32::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok(())
}

/// 捕获单 token decode 路径的 CUDA Graph（完整 GPU 路径）。
///
/// 前提条件（不满足则返回错误）：
/// - 所有 transformer 层都在 GPU 上
/// - 所有 MoE 层专家权重常驻 GPU
/// - output 权重在 GPU 上
///
/// 捕获范围：
/// 1. 47 层 forward_layer_gpu（x 在 GPU 上流转，无 D2H/H2D 往返）
/// 2. output RMSNorm（in-place on x_next_buf，使用 output_norm_gpu）
/// 3. logits matmul（x_next_buf → logits_buf，使用 output 权重）
/// 4. [可选] GPU 采样内核（当 gpu_model.gpu_sampler 为 Some 时）
///    - temp <= 0: argmax → token_id_buf
///    - temp > 0:  top-k/top-p/min-p/temp/dist + MT19937 RNG → token_id_buf
///      采样内核读 logits_buf 原地修改 (top-k 设 -inf), 但 graph replay 时
///      logits matmul 会覆写 logits_buf, 故安全。
///
/// replay 前由调用方负责：
///   - GPU embedding lookup 结果写入 x_next_buf
///   - 更新 graph 参数（pos, cache_len, kv_dst_offset）
///   - [可选] 上传 RNG 状态到 rng_state_buf（首次或从 CPU 恢复时）
///
/// replay 后由调用方 sync + 下载 token_id_buf (4 字节) 或 logits_buf。
pub fn capture_decode_graph(
    gpu_model: &mut GpuModel,
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    sample_token_id: u32,
    kv_caches: &mut [Vec<f32>],
    pos: usize,
) -> Result<(), String> {
    let n_layers = model.layers.len();
    let n_embd = hp.embedding_length as usize;
    let vocab_size = hp.vocab_size as usize;

    // 1. 检查捕获前提
    if gpu_model.n_gpu_layers != n_layers {
        return Err(format!(
            "graph capture: only {}/{} layers on GPU", gpu_model.n_gpu_layers, n_layers
        ));
    }
    for (i, gpu_layer) in gpu_model.layers.iter().enumerate() {
        if !hp.is_dense_layer(i as u32) && !gpu_layer.moe_experts_resident {
            return Err(format!(
                "graph capture: L{} MoE experts not resident", i
            ));
        }
    }
    if gpu_model.output.is_none() {
        return Err("graph capture: output weight not on GPU".to_string());
    }

    // 1b. 检查每层 GPU 权重完整性 — CPU 回退路径中的 cudaMemcpy/device_sync
    //     会被捕获进 graph，导致 replay 时 GPU 空闲（~15ms/token 的性能损失）。
    let mut missing: Vec<String> = Vec::new();
    for (i, gpu_layer) in gpu_model.layers.iter().enumerate() {
        if gpu_layer.attn_norm_w_gpu.is_none() { missing.push(format!("L{} attn_norm_w", i)); }
        if gpu_layer.ffn_norm_w_gpu.is_none() { missing.push(format!("L{} ffn_norm_w", i)); }
        if gpu_layer.attn_q_a_norm_w_gpu.is_none() { missing.push(format!("L{} q_a_norm", i)); }
        if gpu_layer.attn_kv_a_norm_w_gpu.is_none() { missing.push(format!("L{} kv_a_norm", i)); }
        if gpu_layer.attn_q_a.is_none() { missing.push(format!("L{} q_a", i)); }
        if gpu_layer.attn_q_b.is_none() && gpu_layer.attn_q_b_f16.is_none() {
            missing.push(format!("L{} q_b", i));
        }
        if gpu_layer.attn_kv_a_mqa.is_none() { missing.push(format!("L{} kv_a", i)); }
        if gpu_layer.attn_k_b_full.is_none() { missing.push(format!("L{} k_b", i)); }
        if gpu_layer.attn_v_b_full.is_none() { missing.push(format!("L{} v_b", i)); }
        if gpu_layer.attn_output.is_none() && gpu_layer.attn_output_f16.is_none() {
            missing.push(format!("L{} out", i));
        }
        // MoE 层才需要 ffn_gate_inp（路由器权重），dense 层不需要
        if !hp.is_dense_layer(i as u32) && gpu_layer.ffn_gate_inp.is_none() && gpu_layer.ffn_gate_inp_f32.is_none() {
            missing.push(format!("L{} gate_inp", i));
        }
        if gpu_layer.ffn_gate_shexp.is_none() { missing.push(format!("L{} gate_shexp", i)); }
        if gpu_layer.ffn_up_shexp.is_none() { missing.push(format!("L{} up_shexp", i)); }
        if gpu_layer.ffn_down_shexp.is_none() { missing.push(format!("L{} down_shexp", i)); }
    }
    if !missing.is_empty() {
        eprintln!("[moe] graph capture: {} 个权重缺失（将触发 CPU 回退）:", missing.len());
        for m in &missing { eprintln!("  - {}", m); }
    } else {
        eprintln!("[moe] graph capture: 所有层 GPU 权重完整，无 CPU 回退");
    }

    // 2. 准备 sample 输入：GPU embedding lookup（dequantize_row → x_next_buf）
    //    tied 权重时 token_embd == output，用 output；否则用 token_embd_gpu
    let token_embd_weight = gpu_model.token_embd_gpu.as_ref().or(gpu_model.output.as_ref())
        .ok_or("no token_embd/output weight on GPU")?;
    let dequant_result = token_embd_weight.dequantize_row_nosync(
        sample_token_id as usize, &gpu_model.x_next_buf,
    );
    if let Err(e) = dequant_result {
        // GPU dequant 不支持 IQ dtype，回退到 CPU + H2D
        eprintln!("[moe] GPU embedding dequant failed ({}), falling back to CPU", e);
        let x = cpu::dequantize_row_2d(&model.token_embd, sample_token_id as usize);
        upload_f32_to_buf(&gpu_model.x_next_buf, &x).map_err(|e| e.to_string())?;
    }
    GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;

    // 3. 捕获 graph：47 层 + output norm + logits matmul + [可选] 采样
    let cache_len = pos + 1;
    let mut graph = moe_cuda::graph_begin_capture().map_err(|e| {
        eprintln!("[moe] graph capture: begin_capture failed: {:?}", e);
        e.to_string()
    })?;

    // 3a. 逐层 forward_layer_gpu
    for (i, layer) in model.layers.iter().enumerate() {
        let gpu_layer = &gpu_model.layers[i];
        if let Err(e) = forward_layer_gpu(
            layer, gpu_layer, gpu_model, hp, i,
            &[], true, &mut kv_caches[i], cache_len, pos, false, None,
        ) {
            eprintln!("[moe] graph capture: layer {} failed: {}", i, e);
            return Err(e);
        }
    }

    // 3b. output RMSNorm（in-place on x_next_buf）
    moe_cuda::rms_norm_nosync(
        &gpu_model.x_next_buf,
        &gpu_model.output_norm_gpu,
        n_embd,
        hp.rms_epsilon,
    ).map_err(|e| e.to_string())?;

    // 3c. logits matmul: logits_buf = output_weight × x_next_buf
    let output_weight = gpu_model.output.as_ref().unwrap();
    output_weight.launch_kernel_warp_dp4a(
        &gpu_model.x_next_buf,
        &gpu_model.logits_buf,
        &gpu_model.x_q8_scratch,
    ).map_err(|e| e.to_string())?;

    // 3d. [可选] GPU 采样内核 — 在 graph 内完成采样, 消除 D2H logits 传输
    if let Some(sc) = gpu_model.gpu_sampler {
        if sc.temp <= 0.0 {
            // greedy: argmax
            moe_cuda::argmax_f32(&gpu_model.logits_buf, &gpu_model.token_id_buf, vocab_size)
                .map_err(|e| e.to_string())?;
        } else {
            // full sampling: top-k/top-p/min-p/temp/dist + RNG
            // v2 默认 (过滤候选集 + 小集合迭代 top-k,加速 18×);
            // MOE_FORCE_V1_SAMPLE=1 切换回 v1 用于 A/B 测试
            let use_v1 = std::env::var("MOE_FORCE_V1_SAMPLE").map(|v| v == "1").unwrap_or(false);
            if use_v1 {
                moe_cuda::sample_token(
                    &gpu_model.logits_buf,
                    &gpu_model.rng_state_buf,
                    &gpu_model.token_id_buf,
                    vocab_size,
                    sc.temp, sc.top_k, sc.top_p, sc.min_p,
                ).map_err(|e| e.to_string())?;
            } else {
                moe_cuda::sample_token_v2(
                    &gpu_model.logits_buf,
                    &gpu_model.rng_state_buf,
                    &gpu_model.token_id_buf,
                    vocab_size,
                    sc.temp, sc.top_k, sc.top_p, sc.min_p,
                ).map_err(|e| e.to_string())?;
            }
        }
    }

    moe_cuda::graph_end_capture(&mut graph).map_err(|e| e.to_string())?;

    // 4. 保存 graph 句柄
    gpu_model.graph = Some(graph);
    gpu_model.graph_ready = true;
    gpu_model.graph_capture_cache_len = cache_len;

    // 5. 验证 graph 输出
    GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
    if gpu_model.gpu_sampler.is_some() {
        // GPU 采样路径: 检查 token_id 有效性 (logits_buf 已被采样内核修改)
        let mut token_id = [0u32; 1];
        download_u32_from_buf(&gpu_model.token_id_buf, &mut token_id).map_err(|e| e.to_string())?;
        if token_id[0] as usize >= vocab_size {
            gpu_model.graph_ready = false;
            gpu_model.graph = None;
            return Err(format!("graph capture produced invalid token_id: {}", token_id[0]));
        }
    } else {
        // CPU 采样路径: 检查 logits 无 NaN
        let mut logits = vec![0.0f32; vocab_size];
        download_f32_from_buf(&gpu_model.logits_buf, &mut logits).map_err(|e| e.to_string())?;
        if logits.iter().any(|&v| v.is_nan()) {
            gpu_model.graph_ready = false;
            gpu_model.graph = None;
            return Err("graph capture produced NaN logits".to_string());
        }
    }

    eprintln!("[moe] CUDA Graph captured: {} layers + norm + logits{}{}, pos={}, cache_len={}",
        n_layers,
        if gpu_model.gpu_sampler.is_some() { " + GPU sampling" } else { "" },
        if gpu_model.gpu_sampler.map(|s| s.temp <= 0.0).unwrap_or(false) { " (greedy)" }
          else if gpu_model.gpu_sampler.is_some() { " (top-k/p)" } else { "" },
        pos, cache_len);
    Ok(())
}

/// 单 token 完整前向（GPU 全流程优化版：中间结果留在 GPU）。
///
/// 优化策略：
/// - GPU 层的 matmul 结果留在 GPU，不 D2H 后再 H2D
/// - RMSNorm/RoPE 在 GPU 上用 CUDA kernel 执行
/// - 仅在需要 CPU 计算（attention score + KV cache）时做 D2H
/// - 每层 sync 次数从 ~10 降到 ~3
pub fn forward_token_hybrid(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    gpu_model: &GpuModel,
    token_id: u32,
    kv_caches: &mut [Vec<f32>],
    cache_len: usize,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let n_layers = model.layers.len();

    // 1. Embedding lookup
    //    GPU 路径：dequantize_row_nosync 直接写入 x_next_buf（无需 CPU + H2D）
    //    CPU 回退：当 GPU dequant 不支持 IQ dtype 时使用
    let token_embd_weight = gpu_model.token_embd_gpu.as_ref().or(gpu_model.output.as_ref());
    let gpu_dequant_ok = if let Some(tw) = token_embd_weight {
        tw.dequantize_row_nosync(token_id as usize, &gpu_model.x_next_buf).is_ok()
    } else {
        false
    };
    let mut x = if !gpu_dequant_ok {
        cpu::dequantize_row_2d(&model.token_embd, token_id as usize)
    } else {
        Vec::new()
    };

    // 2. 逐层前向（层间 x 保持 GPU，消除 D2H/H2D 往返）
    // GPU embedding lookup 成功时，x 已写入 x_next_buf，无需上传
    let mut x_on_gpu = gpu_dequant_ok;
    for (i, layer) in model.layers.iter().enumerate() {
        let gpu_layer = &gpu_model.layers[i];
        let on_gpu = gpu_layer.attn_q_a.is_some();
        let is_last = i == n_layers - 1;
        // 下一层是否 CPU 回退（需要下载 x）
        let next_is_cpu = !is_last && gpu_model.layers[i + 1].attn_q_a.is_none();
        let download_output = is_last || next_is_cpu;

        if on_gpu {
            x = forward_layer_gpu(
                layer, gpu_layer, gpu_model, hp, i, &x, x_on_gpu,
                &mut kv_caches[i], cache_len + 1, pos, download_output,
                None,
            )?;
            x_on_gpu = !download_output;
        } else {
            // ---- CPU 回退路径 ----
            // 如果 x 在 GPU 上，先下载
            if x_on_gpu {
                GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
                if x.is_empty() { x.resize(n_embd, 0.0); }
                download_f32_from_buf(&gpu_model.x_next_buf, &mut x).map_err(|e| e.to_string())?;
                x_on_gpu = false;
            }
            let mut h = x.clone();
            cpu::rms_norm_inplace(&mut h, &gpu_layer.attn_norm, hp.rms_epsilon);

            let attn_out = cpu::mla_forward_direct(layer, hp, &h, &mut kv_caches[i], cache_len + 1, pos)?;
            for j in 0..n_embd { x[j] += attn_out[j]; }

            let mut h = x.clone();
            cpu::rms_norm_inplace(&mut h, &gpu_layer.ffn_norm, hp.rms_epsilon);

            let ffn_out = if hp.is_dense_layer(i as u32) {
                cpu::ffn_forward_dense_direct(layer, hp, &h)?
            } else {
                moe_forward_hybrid(layer, gpu_layer, gpu_model, hp, &h)?
            };
            for j in 0..n_embd { x[j] += ffn_out[j]; }
        }

        // DEBUG: 逐层打印 single hidden state 统计信息
        if std::env::var("MOE_DEBUG_SINGLE_LAYER").is_ok() {
            let x_debug = if x.is_empty() {
                GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
                let mut tmp = vec![0.0f32; n_embd];
                download_f32_from_buf(&gpu_model.x_next_buf, &mut tmp).map_err(|e| e.to_string())?;
                tmp
            } else {
                x.clone()
            };
            let norm: f64 = x_debug.iter().map(|&v| (v as f64).powi(2)).sum();
            let first5 = &x_debug[0..5.min(x_debug.len())];
            let last5 = &x_debug[x_debug.len().saturating_sub(5)..];
            eprintln!("[single debug] L{:02} norm={:.4} first5={:?} last5={:?}", i, norm.sqrt(), first5, last5);
        }
    }

    // 3. 如果 x 仍在 GPU，下载到 CPU
    if x_on_gpu {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        download_f32_from_buf(&gpu_model.x_next_buf, &mut x).map_err(|e| e.to_string())?;
    }

    // 4. Output norm (CPU)
    cpu::rms_norm_inplace(&mut x, &gpu_model.output_norm, hp.rms_epsilon);

    Ok(x)
}

/// 全 GPU decode 路径：embedding → 47 层 → output norm → logits，全部在 GPU 完成。
///
/// 使用 CUDA Graph replay 消除 ~300-500 次 kernel launch 的 CPU 调度开销。
/// Graph 捕获了完整路径（47 层 + RMSNorm + logits matmul），replay 后直接下载 logits。
///
/// 流程：
/// 1. GPU embedding lookup（dequantize_row → x_next_buf）
/// 2. 更新 graph 参数（pos, cache_len, kv_dst_offset）
/// 3. Graph replay（47 层 + norm + logits matmul）
/// 4. D2H 下载 logits
///
/// 返回 logits [vocab_size] f32，由调用方进行 CPU 采样。
pub fn forward_decode_gpu(
    _model: &ModelWeights,
    hp: &DeepSeek2HParams,
    gpu_model: &GpuModel,
    token_id: u32,
    _kv_caches: &mut [Vec<f32>],
    cache_len: usize,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let n_layers = hp.block_count as usize;
    let vocab_size = hp.vocab_size as usize;

    if !gpu_model.graph_ready {
        return Err("forward_decode_gpu: graph not ready".to_string());
    }
    // 防止 KV cache 越界写入：pos 必须小于 cache_capacity，否则会覆盖下一层缓存
    if pos >= gpu_model.cache_capacity {
        return Err(format!(
            "forward_decode_gpu: pos ({}) >= cache_capacity ({}), KV cache overflow",
            pos, gpu_model.cache_capacity
        ));
    }

    // 1. GPU embedding lookup（dequantize_row → x_next_buf）
    //    若 GPU dequant 不支持 IQ dtype，回退到 CPU + H2D
    let token_embd_weight = gpu_model.token_embd_gpu.as_ref().or(gpu_model.output.as_ref())
        .ok_or("no token_embd/output weight on GPU")?;
    let gpu_dequant_ok = token_embd_weight.dequantize_row_nosync(
        token_id as usize, &gpu_model.x_next_buf,
    ).is_ok();
    if !gpu_dequant_ok {
        // CPU 回退（IQ dtype token_embd）
        let x = cpu::dequantize_row_2d(&_model.token_embd, token_id as usize);
        upload_f32_to_buf(&gpu_model.x_next_buf, &x).map_err(|e| e.to_string())?;
    }

    // 2. 更新 graph 参数
    let graph = gpu_model.graph.as_ref().unwrap();
    let cache_len_graph = cache_len + 1;
    let t_update = Instant::now();
    moe_cuda::graph_update_float(graph, GRAPH_PARAM_POS, pos as f32)
        .map_err(|e| e.to_string())?;
    moe_cuda::graph_update_int(graph, GRAPH_PARAM_CACHE_LEN, cache_len_graph as i32)
        .map_err(|e| e.to_string())?;

    // 更新每层 KV cache 写入 offset（pos 每 token 递增）
    let row_width = (hp.kv_lora_rank + hp.rope_dimension_count) as usize;
    for layer_idx in 0..n_layers {
        let layer_kv_base = layer_idx * gpu_model.cache_capacity * row_width * 4;
        let kv_cache_dst_offset = layer_kv_base + pos * row_width * 4;
        moe_cuda::graph_update_int_indexed(
            graph, GRAPH_PARAM_KV_DST_OFFSET, layer_idx as i32, kv_cache_dst_offset as i32,
        ).map_err(|e| e.to_string())?;
    }
    let update_us = t_update.elapsed().as_micros();

    // 3. Graph replay（47 层 + norm + logits matmul）
    let t_launch = Instant::now();
    moe_cuda::graph_launch(graph).map_err(|e| e.to_string())?;
    GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
    let launch_us = t_launch.elapsed().as_micros();

    if std::env::var("MOE_DEBUG_GRAPH_TIME").is_ok() {
        eprintln!("[moe] graph replay: update={} us, launch+sync={} us", update_us, launch_us);
    }

    // 4. D2H 下载 logits
    let mut logits = vec![0.0f32; vocab_size];
    download_f32_from_buf(&gpu_model.logits_buf, &mut logits).map_err(|e| e.to_string())?;
    Ok(logits)
}

/// 全 GPU decode + 采样路径：embedding → 47 层 → logits → 采样，全部在 GPU 完成。
///
/// 与 forward_decode_gpu 的区别：graph 内包含采样内核，replay 后仅下载 1 个 u32 token_id
/// （而非 151552 个 f32 logits），消除 ~606KB D2H 传输 (~7ms)。
///
/// 前提：capture_decode_graph 时 gpu_model.gpu_sampler 为 Some。
///
/// 流程：
/// 1. GPU embedding lookup（dequantize_row → x_next_buf）
/// 2. 更新 graph 参数（pos, cache_len, kv_dst_offset）
/// 3. Graph replay（47 层 + norm + logits + 采样）
/// 4. D2H 下载 token_id（4 字节）
pub fn forward_decode_gpu_sampled(
    _model: &ModelWeights,
    hp: &DeepSeek2HParams,
    gpu_model: &GpuModel,
    token_id: u32,
    _kv_caches: &mut [Vec<f32>],
    cache_len: usize,
    pos: usize,
) -> Result<u32, String> {
    let n_layers = hp.block_count as usize;

    if !gpu_model.graph_ready {
        return Err("forward_decode_gpu_sampled: graph not ready".to_string());
    }
    if gpu_model.gpu_sampler.is_none() {
        return Err("forward_decode_gpu_sampled: gpu_sampler not configured".to_string());
    }
    // 防止 KV cache 越界写入：pos 必须小于 cache_capacity，否则会覆盖下一层缓存
    if pos >= gpu_model.cache_capacity {
        return Err(format!(
            "forward_decode_gpu_sampled: pos ({}) >= cache_capacity ({}), KV cache overflow",
            pos, gpu_model.cache_capacity
        ));
    }

    // 1. GPU embedding lookup（dequantize_row → x_next_buf）
    let token_embd_weight = gpu_model.token_embd_gpu.as_ref().or(gpu_model.output.as_ref())
        .ok_or("no token_embd/output weight on GPU")?;
    let gpu_dequant_ok = token_embd_weight.dequantize_row_nosync(
        token_id as usize, &gpu_model.x_next_buf,
    ).is_ok();
    if !gpu_dequant_ok {
        let x = cpu::dequantize_row_2d(&_model.token_embd, token_id as usize);
        upload_f32_to_buf(&gpu_model.x_next_buf, &x).map_err(|e| e.to_string())?;
    }

    // 2. 更新 graph 参数
    let graph = gpu_model.graph.as_ref().unwrap();
    let cache_len_graph = cache_len + 1;
    let t_update = std::time::Instant::now();
    moe_cuda::graph_update_float(graph, GRAPH_PARAM_POS, pos as f32)
        .map_err(|e| e.to_string())?;
    moe_cuda::graph_update_int(graph, GRAPH_PARAM_CACHE_LEN, cache_len_graph as i32)
        .map_err(|e| e.to_string())?;

    let row_width = (hp.kv_lora_rank + hp.rope_dimension_count) as usize;
    for layer_idx in 0..n_layers {
        let layer_kv_base = layer_idx * gpu_model.cache_capacity * row_width * 4;
        let kv_cache_dst_offset = layer_kv_base + pos * row_width * 4;
        moe_cuda::graph_update_int_indexed(
            graph, GRAPH_PARAM_KV_DST_OFFSET, layer_idx as i32, kv_cache_dst_offset as i32,
        ).map_err(|e| e.to_string())?;
    }
    let update_us = t_update.elapsed().as_micros();

    // 3. Graph replay（47 层 + norm + logits + 采样）
    let t_launch = std::time::Instant::now();
    moe_cuda::graph_launch(graph).map_err(|e| e.to_string())?;
    GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
    let launch_us = t_launch.elapsed().as_micros();

    // 4. D2H 下载 token_id（仅 4 字节，替代 606KB logits 传输）
    let t_d2h = std::time::Instant::now();
    let mut next_token = [0u32; 1];
    download_u32_from_buf(&gpu_model.token_id_buf, &mut next_token).map_err(|e| e.to_string())?;
    let d2h_us = t_d2h.elapsed().as_micros();

    if std::env::var("MOE_DEBUG_DECODE_TIME").is_ok() {
        eprintln!("[moe] decode: update={}μs launch={}μs d2h={}μs", update_us, launch_us, d2h_us);
    }
    Ok(next_token[0])
}

/// Batch prefill GPU 路径：输入 x_input [batch, n_embd]，输出 [batch, n_embd] hidden states。
/// 处理从 cache_len 开始、长度为 batch 的一段 prompt tokens，写入 KV cache。
/// 当前实现：Attention 与 Dense FFN 走批量化 GPU kernel；MoE FFN 暂时逐 token 复用 hybrid 路径。
pub fn forward_batch_gpu(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    gpu_model: &GpuModel,
    x_input: &[f32],
    kv_caches: &mut [Vec<f32>],
    cache_len: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let batch = x_input.len().checked_div(n_embd).unwrap_or(0);
    if batch == 0 {
        return Ok(Vec::new());
    }
    if batch > gpu_model.max_batch_size {
        return Err(format!("batch {} exceeds max_batch_size {}", batch, gpu_model.max_batch_size));
    }
    if x_input.len() != batch * n_embd {
        return Err(format!(
            "x_input length {} does not match batch {} * n_embd {}",
            x_input.len(), batch, n_embd
        ));
    }

    // 上传输入 [batch, n_embd] 到 h_batch_buf，并复制到 x_next_batch_buf 作为 residual
    upload_f32_to_buf(&gpu_model.h_batch_buf, x_input).map_err(|e| e.to_string())?;
    moe_cuda::copy_nosync_offset(
        &gpu_model.h_batch_buf, &gpu_model.x_next_batch_buf, batch * n_embd, 0, 0,
    ).map_err(|e| e.to_string())?;

    // 上传位置编码（每个 token 在 cache 中的位置）
    let pos: Vec<i32> = (cache_len..cache_len + batch).map(|p| p as i32).collect();
    upload_i32_to_buf(&gpu_model.pos_batch_buf, &pos).map_err(|e| e.to_string())?;

    // h_batch_buf 和 x_next_batch_buf 已就绪，进入逐层前向
    forward_batch_gpu_after_input(model, hp, gpu_model, x_input, batch, kv_caches, cache_len)
}

/// forward_batch_gpu / forward_batch_gpu_from_tokens 的共享核心：
/// 假定 h_batch_buf（[batch, n_embd]）、x_next_batch_buf、pos_batch_buf 已就绪。
/// x_input 仅 batch==1 快速路径使用（CPU 回退 / forward_layer_gpu 需要主机侧输入）。
fn forward_batch_gpu_after_input(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    gpu_model: &GpuModel,
    x_input: &[f32],
    batch: usize,
    kv_caches: &mut [Vec<f32>],
    cache_len: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;

    // batch==1 快速路径：直接复用 forward_token_hybrid 的逐层循环逻辑，
    // 保证与单 token 路径数值完全一致（x_on_gpu 传递，避免每层 D2H/H2D 往返）。
    if batch == 1 {
        // 把 x_input 上传到 x_next_buf 作为初始 residual（模拟 forward_token_hybrid 第一层 x_on_gpu=false）
        upload_f32_to_buf(&gpu_model.x_next_buf, x_input).map_err(|e| e.to_string())?;
        let mut x_on_gpu = true; // x 已在 x_next_buf
        let mut x_cpu: Vec<f32> = Vec::new();
        let n_layers = model.layers.len();
        for (i, layer) in model.layers.iter().enumerate() {
            let gpu_layer = &gpu_model.layers[i];
            let on_gpu = gpu_layer.attn_q_a.is_some();
            let is_last = i == n_layers - 1;
            let next_is_cpu = !is_last && gpu_model.layers[i + 1].attn_q_a.is_none();
            let download_output = is_last || next_is_cpu;

            if on_gpu {
                let x_ref: &[f32] = if x_on_gpu { &x_cpu } else { &x_input[..n_embd] };
                // x_on_gpu=true 时 forward_layer_gpu 从 x_next_buf D2D copy 到 h_buf
                let x_arg = if x_on_gpu { &x_cpu[..0] } else { x_ref };
                x_cpu = forward_layer_gpu(
                    layer, gpu_layer, gpu_model, hp, i,
                    x_arg, x_on_gpu,
                    &mut [], cache_len + 1, cache_len, download_output, None,
                )?;
                x_on_gpu = !download_output;
            } else {
                // CPU 回退（batch==1 极少走到这里）
                if x_on_gpu {
                    GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
                    let mut tmp = vec![0.0f32; n_embd];
                    download_f32_from_buf(&gpu_model.x_next_buf, &mut tmp).map_err(|e| e.to_string())?;
                    x_cpu = tmp;
                    x_on_gpu = false;
                }
                let mut h = x_cpu.clone();
                cpu::rms_norm_inplace(&mut h, &gpu_layer.attn_norm, hp.rms_epsilon);
                let attn_out = cpu::mla_forward_direct(layer, hp, &h, &mut kv_caches[i], cache_len + 1, cache_len)?;
                for j in 0..n_embd { x_cpu[j] += attn_out[j]; }
                let mut h = x_cpu.clone();
                cpu::rms_norm_inplace(&mut h, &gpu_layer.ffn_norm, hp.rms_epsilon);
                let ffn_out = if hp.is_dense_layer(i as u32) {
                    cpu::ffn_forward_dense_direct(layer, hp, &h)?
                } else {
                    moe_forward_hybrid(layer, gpu_layer, gpu_model, hp, &h)?
                };
                for j in 0..n_embd { x_cpu[j] += ffn_out[j]; }
            }
        }
        // 下载最终 x
        if x_on_gpu {
            GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
            let mut tmp = vec![0.0f32; n_embd];
            download_f32_from_buf(&gpu_model.x_next_buf, &mut tmp).map_err(|e| e.to_string())?;
            x_cpu = tmp;
        }
        let mut out = x_cpu;
        cpu::rms_norm_inplace(&mut out, &gpu_model.output_norm, hp.rms_epsilon);
        return Ok(out);
    }

    // DEBUG: 用于 batch==1 时逐层对比 CPU 参考
    let mut x_ref_debug: Option<Vec<f32>> = None;
    let mut kv_ref_debug: Option<Vec<Vec<f32>>> = None;
    if std::env::var("MOE_DEBUG_BATCH_VS_CPU").is_ok() && batch == 1 {
        x_ref_debug = Some(x_input[..n_embd].to_vec());
        let row_width = (hp.kv_lora_rank + hp.rope_dimension_count) as usize;
        kv_ref_debug = Some(
            (0..hp.block_count)
                .map(|_| vec![0.0f32; gpu_model.cache_capacity * row_width])
                .collect(),
        );
    }

    for (i, layer) in model.layers.iter().enumerate() {
        let gpu_layer = &gpu_model.layers[i];

        // 判断 Attention 部分是否能完整走 GPU batch 路径
        // 支持 F16 q_b/attn_output（通过 matmul_f16）和量化 q_b/attn_output（通过 DP4A）
        let can_gpu_batch_attn = gpu_layer.attn_q_a.is_some()
            && gpu_layer.attn_kv_a_mqa.is_some()
            && (gpu_layer.attn_q_b.is_some() || gpu_layer.attn_q_b_f16.is_some())
            && gpu_layer.attn_k_b_full.is_some()
            && gpu_layer.attn_v_b_full.is_some()
            && (gpu_layer.attn_output.is_some() || gpu_layer.attn_output_f16.is_some())
            && gpu_layer.attn_norm_w_gpu.is_some()
            && gpu_layer.attn_q_a_norm_w_gpu.is_some()
            && gpu_layer.attn_kv_a_norm_w_gpu.is_some();

        if can_gpu_batch_attn && batch == 1 {
            // batch==1: 直接复用单 token GPU 路径，保证数值完全一致
            // 从 h_batch_buf 下载到 CPU，走 forward_layer_gpu，再上传回 h_batch_buf
            GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
            let mut h_single = vec![0.0f32; n_embd];
            download_f32_from_buf(&gpu_model.h_batch_buf, &mut h_single).map_err(|e| e.to_string())?;

            let h_out = forward_layer_gpu(
                layer, gpu_layer, gpu_model, hp, i,
                &h_single, false,
                &mut [], cache_len + 1, cache_len, true, None,
            )?;
            upload_f32_to_buf(&gpu_model.h_batch_buf, &h_out).map_err(|e| e.to_string())?;
            // 同步 x_next_buf 以备下层使用
            moe_cuda::copy_nosync_offset(
                &gpu_model.h_batch_buf, &gpu_model.x_next_batch_buf, n_embd, 0, 0,
            ).map_err(|e| e.to_string())?;
        } else if can_gpu_batch_attn {
            forward_layer_gpu_batch(layer, gpu_layer, gpu_model, hp, i, batch, cache_len)?;
        } else {
            forward_layer_cpu_batch(layer, gpu_layer, gpu_model, hp, i, batch, cache_len, kv_caches)?;
        }

        // DEBUG: 对比 batch 路径与 CPU 参考的逐层差异（仅 batch==1）
        if let (Some(ref mut x_ref), Some(ref mut kv_ref)) = (&mut x_ref_debug, &mut kv_ref_debug) {
            let pos = cache_len;
            let mut h = x_ref.clone();
            cpu::rms_norm_inplace(&mut h, &gpu_layer.attn_norm, hp.rms_epsilon);
            let attn_out = cpu::mla_forward_direct(layer, hp, &h, &mut kv_ref[i], pos + 1, pos)
                .expect("cpu ref attn");
            for j in 0..n_embd { x_ref[j] += attn_out[j]; }

            let mut h = x_ref.clone();
            cpu::rms_norm_inplace(&mut h, &gpu_layer.ffn_norm, hp.rms_epsilon);
            let ffn_out = if hp.is_dense_layer(i as u32) {
                cpu::ffn_forward_dense_direct(layer, hp, &h).expect("cpu ref dense")
            } else {
                cpu::moe_forward_direct(layer, hp, &h).expect("cpu ref moe")
            };
            for j in 0..n_embd { x_ref[j] += ffn_out[j]; }

            GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
            let mut h_gpu = vec![0.0f32; n_embd];
            download_f32_from_buf(&gpu_model.h_batch_buf, &mut h_gpu).map_err(|e| e.to_string())?;
            let mut max_diff = 0.0f32;
            for j in 0..n_embd {
                let d = (x_ref[j] - h_gpu[j]).abs();
                if d > max_diff { max_diff = d; }
            }
            eprintln!("[batch vs cpu] L{:02} max_abs_diff={:.6}", i, max_diff);
        }

        // DEBUG: 逐层打印 batch hidden state 统计信息
        if std::env::var("MOE_DEBUG_BATCH_LAYER").is_ok() {
            GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
            let mut h_debug = vec![0.0f32; batch * n_embd];
            download_f32_from_buf(&gpu_model.h_batch_buf, &mut h_debug).map_err(|e| e.to_string())?;
            let norm: f64 = h_debug.iter().map(|&v| (v as f64).powi(2)).sum();
            let first5 = &h_debug[0..5.min(h_debug.len())];
            let last5 = &h_debug[(batch * n_embd).saturating_sub(5)..];
            eprintln!("[batch debug] L{:02} norm={:.4} first5={:?} last5={:?}", i, norm.sqrt(), first5, last5);
        }
    }

    // 同步并下载最终 hidden states
    GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
    let mut out = vec![0.0f32; batch * n_embd];
    download_f32_from_buf(&gpu_model.h_batch_buf, &mut out).map_err(|e| e.to_string())?;

    // Output norm (CPU)
    for b in 0..batch {
        cpu::rms_norm_inplace(
            &mut out[b * n_embd..(b + 1) * n_embd],
            &gpu_model.output_norm,
            hp.rms_epsilon,
        );
    }

    Ok(out)
}

/// 批量 prefill 入口（GPU embedding lookup 版本）：
/// 从 token_ids 出发，在 GPU 上单 kernel 完成批量 embedding 反量化 → h_batch_buf，
/// 消除 prefill 阶段逐 token CPU dequant + H2D 上传瓶颈。
/// batch==1 时下载单行到 CPU 走 forward_batch_gpu（batch==1 快速路径需要主机侧输入）。
pub fn forward_batch_gpu_from_tokens(
    model: &ModelWeights,
    hp: &DeepSeek2HParams,
    gpu_model: &GpuModel,
    token_ids: &[u32],
    kv_caches: &mut [Vec<f32>],
    cache_len: usize,
) -> Result<Vec<f32>, String> {
    let n_embd = hp.embedding_length as usize;
    let batch = token_ids.len();
    if batch == 0 {
        return Ok(Vec::new());
    }
    if batch > gpu_model.max_batch_size {
        return Err(format!("batch {} exceeds max_batch_size {}", batch, gpu_model.max_batch_size));
    }

    // GPU 批量反量化 embedding：上传 token_ids → 单 kernel dequant → h_batch_buf
    // tied 权重时 token_embd == output，优先用 token_embd_gpu
    let token_embd_weight = gpu_model.token_embd_gpu.as_ref().or(gpu_model.output.as_ref())
        .ok_or("no token_embd/output weight on GPU for batch dequantize")?;

    upload_u32_to_buf(&gpu_model.token_ids_batch_buf, token_ids).map_err(|e| e.to_string())?;

    // GPU 批量反量化：dtype 仅支持 Q4K/Q5K/Q6K；IQ 类型需 CPU 回退
    let dequant_ok = token_embd_weight.dequantize_rows_batch_nosync(
        &gpu_model.token_ids_batch_buf, &gpu_model.h_batch_buf, batch,
    ).is_ok();

    if !dequant_ok {
        // IQ 量化回退：CPU 逐 token dequant + H2D 上传
        let mut x_input = vec![0.0f32; batch * n_embd];
        for (b, &tid) in token_ids.iter().enumerate() {
            let emb = cpu::dequantize_row_2d(&model.token_embd, tid as usize);
            x_input[b * n_embd..(b + 1) * n_embd].copy_from_slice(&emb);
        }
        return forward_batch_gpu(model, hp, gpu_model, &x_input, kv_caches, cache_len);
    }

    // h_batch_buf → x_next_batch_buf (residual)
    moe_cuda::copy_nosync_offset(
        &gpu_model.h_batch_buf, &gpu_model.x_next_batch_buf, batch * n_embd, 0, 0,
    ).map_err(|e| e.to_string())?;

    // 上传位置编码
    let pos: Vec<i32> = (cache_len..cache_len + batch).map(|p| p as i32).collect();
    upload_i32_to_buf(&gpu_model.pos_batch_buf, &pos).map_err(|e| e.to_string())?;

    // batch==1 快速路径需要 CPU 侧 x_input（从 h_batch_buf 下载单行）
    if batch == 1 {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        let mut x_single = vec![0.0f32; n_embd];
        download_f32_from_buf(&gpu_model.h_batch_buf, &mut x_single).map_err(|e| e.to_string())?;
        return forward_batch_gpu_after_input(
            model, hp, gpu_model, &x_single, batch, kv_caches, cache_len,
        );
    }

    forward_batch_gpu_after_input(model, hp, gpu_model, &[], batch, kv_caches, cache_len)
}

/// CPU 逐 token 处理单层（batch 回退路径）。
fn forward_layer_cpu_batch(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    layer_idx: usize,
    batch: usize,
    cache_len: usize,
    kv_caches: &mut [Vec<f32>],
) -> Result<(), String> {
    let n_embd = hp.embedding_length as usize;

    // 下载当前 batch hidden states
    GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
    let mut h_batch = vec![0.0f32; batch * n_embd];
    download_f32_from_buf(&gpu_model.h_batch_buf, &mut h_batch).map_err(|e| e.to_string())?;

    for b in 0..batch {
        let pos = cache_len + b;
        let mut x = h_batch[b * n_embd..(b + 1) * n_embd].to_vec();

        // Attention + residual
        let mut h = x.clone();
        cpu::rms_norm_inplace(&mut h, &gpu_layer.attn_norm, hp.rms_epsilon);
        let attn_out = mla_forward_hybrid(
            layer, gpu_layer, gpu_model, hp, &h,
            &mut kv_caches[layer_idx], pos + 1, pos,
        )?;
        for j in 0..n_embd { x[j] += attn_out[j]; }

        // FFN + residual
        let mut h = x.clone();
        cpu::rms_norm_inplace(&mut h, &gpu_layer.ffn_norm, hp.rms_epsilon);
        let ffn_out = if hp.is_dense_layer(layer_idx as u32) {
            ffn_forward_dense_hybrid(layer, gpu_layer, gpu_model, hp, &h)?
        } else {
            moe_forward_hybrid(layer, gpu_layer, gpu_model, hp, &h)?
        };
        for j in 0..n_embd { x[j] += ffn_out[j]; }

        h_batch[b * n_embd..(b + 1) * n_embd].copy_from_slice(&x);
    }

    upload_f32_to_buf(&gpu_model.h_batch_buf, &h_batch).map_err(|e| e.to_string())?;
    Ok(())
}

/// 尝试用 batch 内核计算 batch matmul；优先走 Tensor Core MMA（Q8_0 权重 + batch>1），
/// 否则逐 token 使用与单 token 路径相同的 DP4A warp kernel。
fn launch_matmul_batch_with_fallback(
    gw: &GpuQuantWeight,
    x_batch: &CudaBuffer,
    y_batch: &CudaBuffer,
    x_q8_scratch: &CudaBuffer,
    x_mmq_scratch: &CudaBuffer,
    x_stride: usize,
    y_stride: usize,
    batch: usize,
    x_tmp: &CudaBuffer,
    y_tmp: &CudaBuffer,
    x_q8_scratch_single: &CudaBuffer,
) -> Result<(), String> {
    // P3.8: batch==1 时不要走 MMA 8 col tile 路径 (5/8 浪费),直接走单 token DP4A。
    //   实测 nsys 看到 attn_output (n_rows=2048) 走 IQ4_XS MMA 338μs/call (1w 退化),
    //   MMVQ DP4A 仅 100μs/call。Decode 是 batch=1,绝大多数时间走这条路径。
    if batch == 1 {
        let x_byte_offset = 0;
        moe_cuda::copy_nosync_offset(x_batch, x_tmp, x_stride, x_byte_offset, 0)
            .map_err(|e| e.to_string())?;
        gw.launch_kernel_warp_dp4a(x_tmp, y_tmp, x_q8_scratch_single)
            .map_err(|e| e.to_string())?;
        moe_cuda::copy_nosync_offset(y_tmp, y_batch, y_stride, 0, 0)
            .map_err(|e| e.to_string())?;
        return Ok(());
    }

    // batch>1 时优先走 Tensor Core MMA 路径（Q8_0 / Q4_K）：
    //   1) 将 [batch, x_stride] f32 量化为 Q8_1
    //   2) 预变换为 block_q8_1_mmq 布局
    //   3) 调用 MMA kernel 计算 y[y_stride, batch]
    if batch > 1 && gw.n_rows().is_multiple_of(16) && y_stride.is_multiple_of(16) {
        let n_q8_blocks = x_stride / 32;
        if n_q8_blocks.is_multiple_of(4) {
            let can_q8_0 = gw.dtype() == GpuDType::Q8_0
                && gw.n_blocks().is_multiple_of(4)
                && n_q8_blocks == gw.n_blocks();
            let can_q4k = gw.dtype() == GpuDType::Q4K
                && n_q8_blocks == gw.n_blocks() * 8;
            let can_q5k = gw.dtype() == GpuDType::Q5K
                && n_q8_blocks == gw.n_blocks() * 8;
            // IQ3_XXS 权重已预展开为 MMQ 布局，原 MMA kernel 读取原始布局不再适用，
            // 回退到与单 token 路径一致的 DP4A MMVQ。
            let can_iq3xxs = false;
            // P3.8: IQ4_XS MMA 338μs/call 远慢于 MMVQ 99.9μs/call (3.4x 差距)。
            //   n_cols=1 (batch=1) 时 MMA 8 col tile 仅用 1/8,5/8 浪费,降级到 MMVQ。
            //   仅当 batch >= 4 (MMA 8 col tile 满载) 才走 MMA 路径。
            let can_iq4xs = gw.dtype() == GpuDType::IQ4XS
                && n_q8_blocks == gw.n_blocks() * 8
                && batch >= 4;
            let can_iq3s = gw.dtype() == GpuDType::IQ3S
                && n_q8_blocks == gw.n_blocks() * 8
                && batch >= 4;

            if can_q8_0 || can_q4k || can_q5k || can_iq3xxs || can_iq4xs || can_iq3s {
                GpuQuantWeight::quantize_q8_1(x_batch, x_q8_scratch, batch * n_q8_blocks)
                    .map_err(|e| format!("batch Q8_1 quantize failed: {}", e))?;
                GpuQuantWeight::quantize_q8_1_mmq(x_q8_scratch, x_mmq_scratch, batch * n_q8_blocks)
                    .map_err(|e| format!("batch Q8_1->MMQ transform failed: {}", e))?;
                // forward_batch_gpu 使用 [batch, y_stride] 行主序布局，而 MMA kernel 默认输出
                // [y_stride, batch]；设置 transpose_output=true 得到 [batch, y_stride]。
                match gw.dtype() {
                    GpuDType::Q8_0 => gw.launch_dot_q8_0_q8_1_mma(x_mmq_scratch, y_batch, batch, true)
                        .map_err(|e| format!("batch Q8_0 MMA kernel failed: {}", e))?,
                    GpuDType::Q4K => gw.launch_dot_q4k_q8_1_mma(x_mmq_scratch, y_batch, batch, true)
                        .map_err(|e| format!("batch Q4_K MMA kernel failed: {}", e))?,
                    GpuDType::Q5K => gw.launch_dot_q5k_q8_1_mma(x_mmq_scratch, y_batch, batch, true)
                        .map_err(|e| format!("batch Q5_K MMA kernel failed: {}", e))?,
                    // IQ3_XXS 已禁用 MMA（权重布局为展开后 MMQ），由外层回退处理。
                    GpuDType::IQ3XXS => unreachable!(),
                    GpuDType::IQ4XS => gw.launch_dot_iq4xs_q8_1_mma(x_mmq_scratch, y_batch, batch, true)
                        .map_err(|e| format!("batch IQ4_XS MMA kernel failed: {}", e))?,
                    GpuDType::IQ3S => gw.launch_dot_iq3s_q8_1_mma(x_mmq_scratch, y_batch, batch, true)
                        .map_err(|e| format!("batch IQ3_S MMA kernel failed: {}", e))?,
                    _ => unreachable!(),
                }
                return Ok(());
            }
        }
    }

    // 回退：逐 token 使用与单 token 路径完全相同的 DP4A warp kernel，
    // 确保数值精度与 forward_layer_gpu 一致。
    for b in 0..batch {
        let x_byte_offset = b * x_stride * 4;
        moe_cuda::copy_nosync_offset(x_batch, x_tmp, x_stride, x_byte_offset, 0)
            .map_err(|e| e.to_string())?;
        gw.launch_kernel_warp_dp4a(x_tmp, y_tmp, x_q8_scratch_single)
            .map_err(|e| e.to_string())?;
        let y_byte_offset = b * y_stride * 4;
        moe_cuda::copy_nosync_offset(y_tmp, y_batch, y_stride, 0, y_byte_offset)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// GPU 批量化单层前向：Attention 全批量，Dense FFN 全批量，MoE FFN 逐 token GPU。
pub fn forward_layer_gpu_batch(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    layer_idx: usize,
    batch: usize,
    cache_len: usize,
) -> Result<(), String> {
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
    let freq_base = hp.rope_freq_base;
    let q_dim = row_width;

    // batch kernel 路径已修复 assemble_q_full 跨 head 数据竞争 bug，默认启用。
    // 设置 MOE_DEBUG_BATCH_FALLBACK=1 可回退到逐 token 路径进行调试对比。
    let use_batch_kernel = std::env::var("MOE_DEBUG_BATCH_FALLBACK").is_err();
    if !use_batch_kernel {
        for b in 0..batch {
            let pos = cache_len + b;
            // 下载 token b 的 hidden state
            GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
            let src_offset = b * n_embd * 4;
            moe_cuda::copy_nosync_offset(
                &gpu_model.h_batch_buf, &gpu_model.h_buf, n_embd,
                src_offset, 0,
            ).map_err(|e| e.to_string())?;
            // forward_layer_gpu 期望 x 在 CPU（x_on_gpu=false 时 upload）
            // 但我们已经 copy 到 h_buf，所以用 x_on_gpu=true 从 h_buf... 不对
            // forward_layer_gpu x_on_gpu=true 时从 x_next_buf 读取
            // 让我们 copy h_batch_buf[b] → x_next_buf，然后 x_on_gpu=true
            moe_cuda::copy_nosync_offset(
                &gpu_model.h_batch_buf, &gpu_model.x_next_buf, n_embd,
                src_offset, 0,
            ).map_err(|e| e.to_string())?;
            let h_out = forward_layer_gpu(
                layer, gpu_layer, gpu_model, hp, layer_idx,
                &[], true,  // x_on_gpu=true, x 从 x_next_buf 读取
                &mut [], cache_len + b + 1, pos, true, None,
            )?;
            // 把结果写回 h_batch_buf[b] 和 x_next_batch_buf[b]
            let dst_offset = b * n_embd * 4;
            upload_f32_to_buf(&gpu_model.h_buf, &h_out).map_err(|e| e.to_string())?;
            moe_cuda::copy_nosync_offset(
                &gpu_model.h_buf, &gpu_model.h_batch_buf, n_embd,
                0, dst_offset,
            ).map_err(|e| e.to_string())?;
            moe_cuda::copy_nosync_offset(
                &gpu_model.h_buf, &gpu_model.x_next_batch_buf, n_embd,
                0, dst_offset,
            ).map_err(|e| e.to_string())?;
        }
        return Ok(());
    }

    // 1. 保存 residual: x_next = h
    moe_cuda::copy_nosync_offset(
        &gpu_model.h_batch_buf, &gpu_model.x_next_batch_buf, batch * n_embd, 0, 0,
    ).map_err(|e| e.to_string())?;

    // 2. RMSNorm(h, attn_norm_w)
    moe_cuda::rms_norm_nosync_batch(
        &gpu_model.h_batch_buf,
        gpu_layer.attn_norm_w_gpu.as_ref().unwrap(),
        n_embd, eps, batch,
    ).map_err(|e| e.to_string())?;

    // DEBUG: 打印每步中间结果
    let debug_batch_step = std::env::var("MOE_DEBUG_BATCH_STEP").is_ok();
    if debug_batch_step {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        let mut tmp = vec![0.0f32; batch * n_embd];
        download_f32_from_buf(&gpu_model.h_batch_buf, &mut tmp).map_err(|e| e.to_string())?;
        let norm: f64 = tmp.iter().map(|&v| (v as f64).powi(2)).sum();
        let t_last = batch - 1;
        let norm_last: f64 = tmp[t_last * n_embd..(t_last + 1) * n_embd].iter().map(|&v| (v as f64).powi(2)).sum();
        eprintln!("[batch step] L{:02} after RMSNorm all_norm={:.4} first5={:?} | t{} norm={:.4} first5={:?}",
            layer_idx, norm.sqrt(), &tmp[0..5.min(tmp.len())],
            t_last, norm_last.sqrt(), &tmp[t_last * n_embd..t_last * n_embd + 5.min(n_embd)]);
    }

    // 3. q_a = attn_q_a @ h, kv_a = attn_kv_a_mqa @ h
    let q_a_gw = gpu_layer.attn_q_a.as_ref().unwrap();
    let kv_a_gw = gpu_layer.attn_kv_a_mqa.as_ref().unwrap();
    launch_matmul_batch_with_fallback(
        q_a_gw,
        &gpu_model.h_batch_buf, &gpu_model.q_a_batch_buf,
        &gpu_model.x_q8_scratch_batch, &gpu_model.x_mmq_scratch_batch,
        n_embd, q_lora, batch,
        &gpu_model.h_buf, &gpu_model.q_a_buf,
        &gpu_model.x_q8_scratch,
    )?;
    launch_matmul_batch_with_fallback(
        kv_a_gw,
        &gpu_model.h_batch_buf, &gpu_model.mla_kv_a_batch_buf,
        &gpu_model.x_q8_scratch_batch, &gpu_model.x_mmq_scratch_batch,
        n_embd, row_width, batch,
        &gpu_model.h_buf, &gpu_model.mla_kv_a_buf,
        &gpu_model.x_q8_scratch,
    )?;

    // 4. RMSNorm(q_a)
    moe_cuda::rms_norm_nosync_batch(
        &gpu_model.q_a_batch_buf,
        gpu_layer.attn_q_a_norm_w_gpu.as_ref().unwrap(),
        q_lora, eps, batch,
    ).map_err(|e| e.to_string())?;

    // 5. q = attn_q_b @ q_a（支持 F16 和量化权重）
    if let Some(ref q_b_gw) = gpu_layer.attn_q_b {
        launch_matmul_batch_with_fallback(
            q_b_gw,
            &gpu_model.q_a_batch_buf, &gpu_model.q_batch_buf,
            &gpu_model.x_q8_scratch_batch, &gpu_model.x_mmq_scratch_batch,
            q_lora, n_head * head_dim_mla, batch,
            &gpu_model.q_a_buf, &gpu_model.mla_q_buf,
            &gpu_model.x_q8_scratch,
        )?;
    } else if let Some(ref f16_buf) = gpu_layer.attn_q_b_f16 {
        // F16 权重：逐 token 调用 matmul_f16（与单 token 路径一致）
        for b in 0..batch {
            let src_offset = b * q_lora * 4;
            let dst_offset = b * n_head * head_dim_mla * 4;
            moe_cuda::copy_nosync_offset(
                &gpu_model.q_a_batch_buf, &gpu_model.q_a_buf, q_lora, src_offset, 0,
            ).map_err(|e| e.to_string())?;
            moe_cuda::matmul_f16(
                f16_buf, &gpu_model.q_a_buf, &gpu_model.mla_q_buf,
                n_head * head_dim_mla, q_lora,
            ).map_err(|e| e.to_string())?;
            moe_cuda::copy_nosync_offset(
                &gpu_model.mla_q_buf, &gpu_model.q_batch_buf,
                n_head * head_dim_mla, 0, dst_offset,
            ).map_err(|e| e.to_string())?;
        }
    } else {
        return Err("missing attn_q_b or attn_q_b_f16".to_string());
    }

    // 6. RoPE on q（每 token 复用 mla_q_buf 做临时缓冲区）
    for b in 0..batch {
        let src_offset = b * n_head * head_dim_mla * 4;
        moe_cuda::copy_nosync_offset(
            &gpu_model.q_batch_buf, &gpu_model.mla_q_buf,
            n_head * head_dim_mla, src_offset, 0,
        ).map_err(|e| e.to_string())?;
        moe_cuda::rope_norm_nosync_multi_head(
            &gpu_model.mla_q_buf, (cache_len + b) as f32, rope_dim, freq_base,
            n_head, head_dim_mla, nope_dim,
        ).map_err(|e| e.to_string())?;
        moe_cuda::copy_nosync_offset(
            &gpu_model.mla_q_buf, &gpu_model.q_batch_buf,
            n_head * head_dim_mla, 0, src_offset,
        ).map_err(|e| e.to_string())?;
    }

    // 7. RoPE on kv_a rope part
    moe_cuda::rope_norm_nosync_batch(
        &gpu_model.mla_kv_a_batch_buf, &gpu_model.pos_batch_buf,
        rope_dim, freq_base, kv_lora, row_width, batch,
    ).map_err(|e| e.to_string())?;

    // 8. RMSNorm on kv_a compressed part
    moe_cuda::rms_norm_nosync_batch_offset(
        &gpu_model.mla_kv_a_batch_buf,
        gpu_layer.attn_kv_a_norm_w_gpu.as_ref().unwrap(),
        kv_lora, row_width, 0, eps, batch,
    ).map_err(|e| e.to_string())?;

    // 9. Write kv to cache（每个 token 写入 cache_len + b 位置）
    for b in 0..batch {
        let src_offset = b * row_width * 4;
        let dst_offset = layer_idx * gpu_model.cache_capacity * row_width * 4
            + (cache_len + b) * row_width * 4;
        moe_cuda::copy_nosync_offset(
            &gpu_model.mla_kv_a_batch_buf, &gpu_model.kv_cache_buf,
            row_width, src_offset, dst_offset,
        ).map_err(|e| e.to_string())?;
    }

    // 10. k_b absorption
    // batch==1: 使用单 token kernel 保证数值一致
    // batch>1: 使用 batch multi-head DP4A kernel
    let kb_full = gpu_layer.attn_k_b_full.as_ref().unwrap();
    if batch == 1 {
        kb_full.launch_kernel_multi_head_dp4a(
            &gpu_model.q_batch_buf, &gpu_model.mla_head_y_batch_buf,
            head_dim_mla, &gpu_model.x_q8_multi_head_scratch,
        ).map_err(|e| e.to_string())?;
    } else {
        kb_full.launch_kernel_multi_head_dp4a_batch(
            &gpu_model.q_batch_buf, &gpu_model.mla_head_y_batch_buf,
            head_dim_mla, &gpu_model.x_q8_multi_head_scratch, batch,
        ).map_err(|e| e.to_string())?;
    }

    // 11. Assemble q_full
    if batch == 1 {
        moe_cuda::assemble_q_full_nosync(
            &gpu_model.q_batch_buf, &gpu_model.mla_head_y_batch_buf,
            &gpu_model.mla_rope_temp_buf,
            n_head, q_dim, head_dim_mla, kv_lora, nope_dim, rope_dim,
        ).map_err(|e| e.to_string())?;
    } else {
        moe_cuda::assemble_q_full_nosync_batch(
            &gpu_model.q_batch_buf, &gpu_model.mla_head_y_batch_buf,
            &gpu_model.mla_rope_temp_batch_buf,
            n_head, q_dim, head_dim_mla, kv_lora, nope_dim, rope_dim, batch,
        ).map_err(|e| e.to_string())?;
    }

    if debug_batch_step {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        let mut tmp_q = vec![0.0f32; batch * n_head * q_dim];
        download_f32_from_buf(&gpu_model.q_batch_buf, &mut tmp_q).map_err(|e| e.to_string())?;
        let norm_q: f64 = tmp_q.iter().map(|&v| (v as f64).powi(2)).sum();
        eprintln!("[batch step] L{:02} after assemble_q q_full norm={:.4} first5={:?}", layer_idx, norm_q.sqrt(), &tmp_q[0..5.min(tmp_q.len())]);
        // 打印 KV cache 前 batch 个位置
        let kv_byte_offset = layer_idx * gpu_model.cache_capacity * row_width * 4;
        let mut tmp_kv = vec![0.0f32; batch * row_width];
        download_f32_from_buf_offset(&gpu_model.kv_cache_buf, &mut tmp_kv, kv_byte_offset)
            .map_err(|e| e.to_string())?;
        let norm_kv: f64 = tmp_kv.iter().map(|&v| (v as f64).powi(2)).sum();
        eprintln!("[batch step] L{:02} KV cache norm={:.4} first5={:?}", layer_idx, norm_kv.sqrt(), &tmp_kv[0..5.min(tmp_kv.len())]);
    }

    // 12. MLA attention
    if cache_len + batch > 0 {
        let kv_cache_byte_offset = layer_idx * gpu_model.cache_capacity * row_width * 4;
        let kq_scale = 1.0f32 / (head_dim_mla as f32).sqrt();
        if debug_batch_step {
            eprintln!("[batch step] L{:02} before attn: batch={} n_head={} q_dim={} kv_lora={} row_width={} cache_len={} kv_off={}",
                layer_idx, batch, n_head, q_dim, kv_lora, row_width, cache_len, kv_cache_byte_offset);
        }
        if batch == 1 {
            // 单 token kernel 的 cache_len 参数语义为"KV 总位置数"（含当前 token），
            // batch 路径的 cache_len 为"起始位置"，需 +batch 转换
            moe_cuda::mla_attention_nosync_offset(
                &gpu_model.q_batch_buf, &gpu_model.kv_cache_buf, &gpu_model.kqv_batch_buf,
                cache_len + batch, n_head, q_dim, kv_lora, row_width, kq_scale,
                kv_cache_byte_offset,
            ).map_err(|e| e.to_string())?;
        } else {
            moe_cuda::mla_attention_nosync_batch(
                &gpu_model.q_batch_buf, &gpu_model.kv_cache_buf, &gpu_model.kqv_batch_buf,
                cache_len, batch, n_head, q_dim, kv_lora, row_width, kq_scale,
                kv_cache_byte_offset,
            ).map_err(|e| e.to_string())?;
        }
        if debug_batch_step {
            eprintln!("[batch step] L{:02} attn kernel launched, syncing...", layer_idx);
            GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
            eprintln!("[batch step] L{:02} attn sync ok", layer_idx);
            let mut tmp = vec![0.0f32; batch * n_head * kv_lora];
            download_f32_from_buf(&gpu_model.kqv_batch_buf, &mut tmp).map_err(|e| e.to_string())?;
            let norm: f64 = tmp.iter().map(|&v| (v as f64).powi(2)).sum();
            eprintln!("[batch step] L{:02} after attn kqv norm={:.4} first5={:?}", layer_idx, norm.sqrt(), &tmp[0..5.min(tmp.len())]);
        }
    }

    // 13. v_b decompression
    let vb_full = gpu_layer.attn_v_b_full.as_ref().unwrap();
    if batch == 1 {
        vb_full.launch_kernel_multi_head_dp4a(
            &gpu_model.kqv_batch_buf, &gpu_model.mla_v_y_batch_buf,
            kv_lora, &gpu_model.x_q8_multi_head_scratch,
        ).map_err(|e| e.to_string())?;
    } else {
        vb_full.launch_kernel_multi_head_dp4a_batch(
            &gpu_model.kqv_batch_buf, &gpu_model.mla_v_y_batch_buf,
            kv_lora, &gpu_model.x_q8_multi_head_scratch, batch,
        ).map_err(|e| e.to_string())?;
    }

    // 14. Copy mla_v_y_batch_buf -> kqv_dec_batch_buf
    moe_cuda::copy_nosync_offset(
        &gpu_model.mla_v_y_batch_buf, &gpu_model.kqv_dec_batch_buf,
        batch * n_head * v_dim, 0, 0,
    ).map_err(|e| e.to_string())?;

    // 15. Output projection（支持 F16 和量化权重）
    if let Some(ref attn_output_gw) = gpu_layer.attn_output {
        launch_matmul_batch_with_fallback(
            attn_output_gw,
            &gpu_model.kqv_dec_batch_buf, &gpu_model.attn_out_batch_buf,
            &gpu_model.x_q8_scratch_batch, &gpu_model.x_mmq_scratch_batch,
            n_head * v_dim, n_embd, batch,
            &gpu_model.kqv_dec_buf, &gpu_model.attn_out_buf,
            &gpu_model.x_q8_scratch,
        )?;
    } else if let Some(ref f16_buf) = gpu_layer.attn_output_f16 {
        // F16 权重：逐 token 调用 matmul_f16（与单 token 路径一致）
        for b in 0..batch {
            let src_offset = b * n_head * v_dim * 4;
            let dst_offset = b * n_embd * 4;
            moe_cuda::copy_nosync_offset(
                &gpu_model.kqv_dec_batch_buf, &gpu_model.kqv_dec_buf, n_head * v_dim, src_offset, 0,
            ).map_err(|e| e.to_string())?;
            moe_cuda::matmul_f16(
                f16_buf, &gpu_model.kqv_dec_buf, &gpu_model.attn_out_buf,
                n_embd, n_head * v_dim,
            ).map_err(|e| e.to_string())?;
            moe_cuda::copy_nosync_offset(
                &gpu_model.attn_out_buf, &gpu_model.attn_out_batch_buf,
                n_embd, 0, dst_offset,
            ).map_err(|e| e.to_string())?;
        }
    } else {
        return Err("missing attn_output or attn_output_f16".to_string());
    }

    // 16. Residual: x_next += attn_out
    moe_cuda::axpy_batch_nosync(
        &gpu_model.attn_out_batch_buf, &gpu_model.x_next_batch_buf,
        n_embd, 1.0, batch,
    ).map_err(|e| e.to_string())?;

    // DEBUG: 打印 attention + residual 后的统计信息
    if std::env::var("MOE_DEBUG_BATCH_LAYER").is_ok() {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        let mut x_debug = vec![0.0f32; batch * n_embd];
        download_f32_from_buf(&gpu_model.x_next_batch_buf, &mut x_debug).map_err(|e| e.to_string())?;
        let norm: f64 = x_debug.iter().map(|&v| (v as f64).powi(2)).sum();
        eprintln!("[batch debug] L{:02}_attn_res norm={:.4}", layer_idx, norm.sqrt());
    }

    // 17. h = x_next
    moe_cuda::copy_nosync_offset(
        &gpu_model.x_next_batch_buf, &gpu_model.h_batch_buf, batch * n_embd, 0, 0,
    ).map_err(|e| e.to_string())?;

    // 18. RMSNorm(h, ffn_norm_w)
    moe_cuda::rms_norm_nosync_batch(
        &gpu_model.h_batch_buf,
        gpu_layer.ffn_norm_w_gpu.as_ref().unwrap(),
        n_embd, eps, batch,
    ).map_err(|e| e.to_string())?;

    // 19. FFN
    if hp.is_dense_layer(layer_idx as u32) {
        ffn_forward_dense_gpu_batch(
            layer, gpu_layer, gpu_model, hp, batch,
            &gpu_model.h_batch_buf, &gpu_model.ffn_out_batch_buf,
        )?;
    } else {
        // DEBUG: 强制 MoE 层走 CPU 参考，以隔离数值差异来源
        let moe_cpu_all = std::env::var("MOE_DEBUG_BATCH_MOE_CPU_ALL").is_ok();
        let moe_cpu_nonresident = std::env::var("MOE_DEBUG_BATCH_MOE_CPU").is_ok()
            && !gpu_layer.moe_experts_resident;
        if moe_cpu_all || moe_cpu_nonresident {
            for b in 0..batch {
                let h_byte_offset = b * n_embd * 4;
                GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
                moe_cuda::copy_nosync_offset(
                    &gpu_model.h_batch_buf, &gpu_model.h_buf, n_embd,
                    h_byte_offset, 0,
                ).map_err(|e| e.to_string())?;
                let mut h = vec![0.0f32; n_embd];
                download_f32_from_buf(&gpu_model.h_buf, &mut h).map_err(|e| e.to_string())?;
                let ffn_out = cpu::moe_forward_direct(layer, hp, &h)
                    .map_err(|e| e.to_string())?;
                upload_f32_to_buf(&gpu_model.ffn_out_buf, &ffn_out).map_err(|e| e.to_string())?;
                let out_byte_offset = b * n_embd * 4;
                moe_cuda::copy_nosync_offset(
                    &gpu_model.ffn_out_buf, &gpu_model.ffn_out_batch_buf, n_embd,
                    0, out_byte_offset,
                ).map_err(|e| e.to_string())?;
            }
            GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        } else {
            // MoE：逐 token 走 GPU 全流程路径（与单 token 路径保持一致精度）
            // 复用单 token 的 h_buf / ffn_out_buf，通过 D2D copy 与 batch buffer 交换。
            for b in 0..batch {
                let h_byte_offset = b * n_embd * 4;
                moe_cuda::copy_nosync_offset(
                    &gpu_model.h_batch_buf, &gpu_model.h_buf, n_embd,
                    h_byte_offset, 0,
                ).map_err(|e| e.to_string())?;
                moe_forward_gpu(
                    layer, gpu_layer, gpu_model, hp,
                    &gpu_model.h_buf, &gpu_model.ffn_out_buf,
                    &mut [], 0, 0, layer_idx, &mut None,
                )?;
                let out_byte_offset = b * n_embd * 4;
                moe_cuda::copy_nosync_offset(
                    &gpu_model.ffn_out_buf, &gpu_model.ffn_out_batch_buf, n_embd,
                    0, out_byte_offset,
                ).map_err(|e| e.to_string())?;
            }
        }
    }

    // 20. Residual: x_next += ffn_out
    moe_cuda::axpy_batch_nosync(
        &gpu_model.ffn_out_batch_buf, &gpu_model.x_next_batch_buf,
        n_embd, 1.0, batch,
    ).map_err(|e| e.to_string())?;

    // 21. h = x_next（为下一层准备）
    moe_cuda::copy_nosync_offset(
        &gpu_model.x_next_batch_buf, &gpu_model.h_batch_buf, batch * n_embd, 0, 0,
    ).map_err(|e| e.to_string())?;

    // DEBUG: 逐层打印 hidden state（token 0 和 token batch-1 的前 5 个元素）
    if std::env::var("MOE_DEBUG_BATCH_HIDDEN").is_ok() {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        let mut tmp0 = vec![0.0f32; n_embd];
        download_f32_from_buf_offset(&gpu_model.h_batch_buf, &mut tmp0, 0)
            .map_err(|e| e.to_string())?;
        let norm0: f64 = tmp0.iter().map(|&v| (v as f64).powi(2)).sum();
        let mut tmp_last = vec![0.0f32; n_embd];
        let last_off = (batch - 1) * n_embd * 4;
        download_f32_from_buf_offset(&gpu_model.h_batch_buf, &mut tmp_last, last_off)
            .map_err(|e| e.to_string())?;
        let norm_last: f64 = tmp_last.iter().map(|&v| (v as f64).powi(2)).sum();
        eprintln!("[batch hidden] L{:02} t0 norm={:.4} first5={:?} | t{} norm={:.4} first5={:?}",
            layer_idx, norm0.sqrt(), &tmp0[0..5.min(tmp0.len())],
            batch - 1, norm_last.sqrt(), &tmp_last[0..5.min(tmp_last.len())]);
    }

    Ok(())
}

/// 单层 GPU 全流程前向：中间结果留在 GPU，最小化 D2H/H2D。
///
/// 优化策略：
/// - RoPE/RMSNorm 在 GPU 执行
/// - KV cache 在 GPU 管理
/// - k_b/v_b 吸收/解压在 GPU 执行（device-to-device copy 提取 per-head 切片）
/// - FFN 全流程在 GPU（resident experts + shared expert）
/// - 每层仅 1 次 sync + 1 次 D2H（下载 x 给下一层或 logits）
pub(crate) fn forward_layer_gpu(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    layer_idx: usize,
    x: &[f32],
    x_on_gpu: bool,
    _kv_cache: &mut [f32],
    cache_len: usize,
    pos: usize,
    download_output: bool,
    mut timings: Option<&mut Vec<(String, u64)>>,
) -> Result<Vec<f32>, String> {
    // per-stage timing 辅助函数，仅在 timings 为 Some 时记录
    #[inline]
    fn push_time(timings: &mut Option<&mut Vec<(String, u64)>>, name: &str, t: Instant) {
        if let Some(v) = timings.as_mut() {
            v.push((name.to_string(), t.elapsed().as_micros() as u64));
        }
    }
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
    let freq_base = hp.rope_freq_base;
    let q_dim = row_width; // kv_lora + rope_dim = 576

    // ===== Phase 1: Attention =====

    // 1. P5: 融合 copy + rmsnorm — h_buf = rmsnorm(x_next_buf, attn_norm_w) 单 kernel
    //    替代原本 copy(x_next_buf → h_buf) + rms_norm(h_buf) 两次 launch。
    let t = Instant::now();
    if x_on_gpu {
        if let Some(ref norm_w) = gpu_layer.attn_norm_w_gpu {
            moe_cuda::copy_rmsnorm_nosync(
                &gpu_model.x_next_buf, norm_w, &gpu_model.h_buf, n_embd, eps,
            ).map_err(|e| e.to_string())?;
        } else {
            // Fallback: copy + CPU norm
            moe_cuda::copy_nosync_offset(&gpu_model.x_next_buf, &gpu_model.h_buf, n_embd, 0, 0)
                .map_err(|e| e.to_string())?;
            let mut h = vec![0.0f32; n_embd];
            download_f32_from_buf(&gpu_model.h_buf, &mut h).map_err(|e| e.to_string())?;
            cpu::rms_norm_inplace(&mut h, &gpu_layer.attn_norm, eps);
            upload_f32_to_buf(&gpu_model.h_buf, &h).map_err(|e| e.to_string())?;
        }
    } else {
        // H2D: 上传 x → h_buf, 同时 x 拷贝到 x_next_buf 作 residual
        upload_f32_to_buf(&gpu_model.h_buf, x).map_err(|e| e.to_string())?;
        moe_cuda::copy_nosync_offset(&gpu_model.h_buf, &gpu_model.x_next_buf, n_embd, 0, 0)
            .map_err(|e| e.to_string())?;
        if let Some(ref norm_w) = gpu_layer.attn_norm_w_gpu {
            moe_cuda::rms_norm_nosync(&gpu_model.h_buf, norm_w, n_embd, eps)
                .map_err(|e| e.to_string())?;
        } else {
            let mut h = x.to_vec();
            cpu::rms_norm_inplace(&mut h, &gpu_layer.attn_norm, eps);
            upload_f32_to_buf(&gpu_model.h_buf, &h).map_err(|e| e.to_string())?;
        }
    }
    push_time(&mut timings, &format!("L{:02}_x_attn_norm", layer_idx), t);

    // 3-4. GPU: q_a_buf = attn_q_a @ h_buf, mla_kv_a_buf = attn_kv_a_mqa @ h_buf [nosync]
    let t = Instant::now();
    let q_a_gw = gpu_layer.attn_q_a.as_ref().ok_or("missing attn_q_a on GPU")?;
    let kv_a_gw = gpu_layer.attn_kv_a_mqa.as_ref().ok_or("missing attn_kv_a_mqa on GPU")?;

    // P1: 融合 q_a + kv_a kernel — grid.y=2, 1 次 launch (float x direct, 无需预量化)
    let use_fused_attn = std::env::var("MOE_FUSED_ATTN")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);  // 默认启用
    if use_fused_attn
        && q_a_gw.dtype() == moe_cuda::GpuDType::IQ4NL
        && kv_a_gw.dtype() == moe_cuda::GpuDType::IQ4NL
        && !cfg!(cpu_only)
    {
        let n_blocks = n_embd / 32;  // QK4_NL = 32
        moe_cuda::fused_attn_q_a_kv_a_iq4nl(
            q_a_gw, kv_a_gw,
            &gpu_model.h_buf,
            &gpu_model.q_a_buf, &gpu_model.mla_kv_a_buf,
            q_lora, kv_lora + rope_dim,
            n_blocks,
        ).map_err(|e| e.to_string())?;
    } else {
        // 原始路径: 分别 launch
        q_a_gw.launch_kernel_warp_dp4a(&gpu_model.h_buf, &gpu_model.q_a_buf, &gpu_model.x_q8_scratch)
            .map_err(|e| e.to_string())?;
        kv_a_gw.launch_kernel_warp_dp4a(&gpu_model.h_buf, &gpu_model.mla_kv_a_buf, &gpu_model.x_q8_scratch)
            .map_err(|e| e.to_string())?;
    }
    push_time(&mut timings, &format!("L{:02}_q_a_kv_a", layer_idx), t);

    // 5. GPU: RMSNorm(q_a_buf, q_a_norm_w) [nosync]
    let t = Instant::now();
    if let Some(ref norm_w) = gpu_layer.attn_q_a_norm_w_gpu {
        moe_cuda::rms_norm_nosync(&gpu_model.q_a_buf, norm_w, q_lora, eps)
            .map_err(|e| e.to_string())?;
    } else {
        let mut q_a = vec![0.0f32; q_lora];
        download_f32_from_buf(&gpu_model.q_a_buf, &mut q_a).map_err(|e| e.to_string())?;
        cpu::rms_norm_inplace(&mut q_a, &gpu_layer.attn_q_a_norm, eps);
        upload_f32_to_buf(&gpu_model.q_a_buf, &q_a).map_err(|e| e.to_string())?;
    }

    // 6. Q decompression: q = attn_q_b @ q_a
    if let Some(ref q_b_gw) = gpu_layer.attn_q_b {
        q_b_gw.launch_kernel_warp_dp4a(&gpu_model.q_a_buf, &gpu_model.q_buf, &gpu_model.x_q8_scratch)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref f16_buf) = gpu_layer.attn_q_b_f16 {
        // F16 权重：直接在 GPU 上做 F16×F32 matmul，无需 D2H/CPU/H2D
        moe_cuda::matmul_f16(f16_buf, &gpu_model.q_a_buf, &gpu_model.q_buf, n_head * head_dim_mla, q_lora)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.attn_q_b {
        // CPU 回退：D2H q_a → CPU matmul → H2D q
        let mut q_a = vec![0.0f32; q_lora];
        download_f32_from_buf(&gpu_model.q_a_buf, &mut q_a).map_err(|e| e.to_string())?;
        let mut q = vec![0.0f32; n_head * head_dim_mla];
        cpu::matmul_quant_direct_par(w, &q_a, q_lora, &mut q);
        upload_f32_to_buf(&gpu_model.q_buf, &q).map_err(|e| e.to_string())?;
    }
    push_time(&mut timings, &format!("L{:02}_q_b", layer_idx), t);

    // 7. GPU: RoPE on q (all heads' rope portions, batched) [nosync]
    // 批量化：128 次 per-head RoPE → 1 次 multi-head RoPE
    let t = Instant::now();
    moe_cuda::rope_norm_nosync_multi_head(
        &gpu_model.q_buf, pos as f32, rope_dim, freq_base,
        n_head, head_dim_mla, nope_dim,
    ).map_err(|e| e.to_string())?;

    // 8. GPU: RoPE on kv_a rope part [nosync]
    // mla_kv_a_buf layout: [kv_lora | rope_dim] = [512 | 64]
    moe_cuda::rope_norm_nosync_offset(&gpu_model.mla_kv_a_buf, pos as f32, rope_dim, freq_base, kv_lora * 4)
        .map_err(|e| e.to_string())?;

    // 9. GPU: RMSNorm on kv_a compressed part [nosync, in-place with offset]
    // 直接对 mla_kv_a_buf 前 kv_lora 元素做 RMSNorm（batch_offset kernel），
    // 省掉 copy→RMSNorm→copy 共 3 个 kernel launch（对标 llama.cpp 图节点融合）。
    if let Some(ref norm_w) = gpu_layer.attn_kv_a_norm_w_gpu {
        moe_cuda::rms_norm_nosync_batch_offset(
            &gpu_model.mla_kv_a_buf, norm_w, kv_lora,
            row_width, 0, eps, 1,  // batch=1, row_stride=row_width, offset=0
        ).map_err(|e| e.to_string())?;
    } else {
        let mut kv_pe = vec![0.0f32; row_width];
        download_f32_from_buf(&gpu_model.mla_kv_a_buf, &mut kv_pe).map_err(|e| e.to_string())?;
        cpu::rms_norm_inplace(&mut kv_pe[..kv_lora], &gpu_layer.attn_kv_a_norm, eps);
        upload_f32_to_buf(&gpu_model.mla_kv_a_buf, &kv_pe).map_err(|e| e.to_string())?;
    }

    // 10. GPU: Write kv to KV cache on GPU at position pos [nosync, async D2D]
    // kv_cache_buf layout: [n_layers][cache_capacity][row_width]
    // CPU kv_cache update removed: this layer's attention runs entirely on GPU,
    // so the CPU kv_cache slice for this layer is never read.
    let layer_kv_base = layer_idx * gpu_model.cache_capacity * row_width * 4; // byte offset for this layer
    let kv_cache_dst_offset = layer_kv_base + pos * row_width * 4; // byte offset
    moe_cuda::kv_cache_write_nosync(
        &gpu_model.kv_cache_buf, &gpu_model.mla_kv_a_buf, row_width, kv_cache_dst_offset,
    ).map_err(|e| e.to_string())?;
    push_time(&mut timings, &format!("L{:02}_kv_prep", layer_idx), t);

    // 11. GPU: k_b absorption — q_nope_absorbed = W_k_b @ q_nope (all heads, batched)
    // DP4A: x 预量化为 Q8_0，用整数乘法替代 float32
    // x_stride = head_dim_mla (q_buf layout: [n_head, head_dim_mla])
    // 输出到 mla_head_y_buf: [n_head, kv_lora]
    let t = Instant::now();
    if let Some(ref kb_full) = gpu_layer.attn_k_b_full {
        kb_full.launch_kernel_multi_head_dp4a(&gpu_model.q_buf, &gpu_model.mla_head_y_buf, head_dim_mla, &gpu_model.x_q8_multi_head_scratch)
            .map_err(|e| e.to_string())?;
    } else if gpu_layer.attn_k_b_heads.len() == n_head {
        // 旧路径回退：per-head launch
        for h in 0..n_head {
            let x_off = h * head_dim_mla * 4;
            gpu_layer.attn_k_b_heads[h].launch_kernel_with_x_offset(&gpu_model.q_buf, x_off, &gpu_model.mla_head_y_bufs[h])
                .map_err(|e| e.to_string())?;
        }
        // 拷贝到连续缓冲区
        for h in 0..n_head {
            gpu_model.mla_head_y_buf.copy_from_device_offset(
                &gpu_model.mla_head_y_bufs[h], 0, h * kv_lora * 4, kv_lora * 4,
            ).map_err(|e| e.to_string())?;
        }
    } else if let Some(ref wk_b) = layer.attn_k_b {
        // CPU fallback: D2H q, CPU matmul, H2D results
        let mut q_host = vec![0.0f32; n_head * head_dim_mla];
        download_f32_from_buf(&gpu_model.q_buf, &mut q_host).map_err(|e| e.to_string())?;
        let mut absorbed_all = vec![0.0f32; n_head * kv_lora];
        for h in 0..n_head {
            let head_data = cpu::head_raw_data(wk_b, h);
            let q_off = h * head_dim_mla;
            cpu::matmul_quant_data_par(head_data, wk_b.dtype, &q_host[q_off..q_off + nope_dim], nope_dim, &mut absorbed_all[h * kv_lora..(h + 1) * kv_lora]);
        }
        upload_f32_to_buf(&gpu_model.mla_head_y_buf, &absorbed_all).map_err(|e| e.to_string())?;
    }
    push_time(&mut timings, &format!("L{:02}_k_b", layer_idx), t);

    // 12. GPU: Assemble q_full in q_buf [nosync, batched kernel]
    // q_full layout per head: [q_absorbed (kv_lora) | q_rope (rope_dim)]
    // 批量化：384 次 D2D copy → 1 次 assemble_q_full kernel (内部 2 个 kernel)
    // 内部先保存 rope 到 mla_rope_temp_buf，再写入 absorbed + rope
    let t = Instant::now();
    moe_cuda::assemble_q_full_nosync(
        &gpu_model.q_buf,
        &gpu_model.mla_head_y_buf,
        &gpu_model.mla_rope_temp_buf,
        n_head, q_dim, head_dim_mla,
        kv_lora, nope_dim, rope_dim,
    ).map_err(|e| e.to_string())?;
    push_time(&mut timings, &format!("L{:02}_assemble_q", layer_idx), t);

    // 13. GPU: MLA Attention [nosync]
    // MLA scale = 1/sqrt(head_dim_mla), NOT 1/sqrt(q_dim).
    // Absorption doesn't change the score scale (W_q^T @ W_k is a linear transform).
    let t = Instant::now();
    let kq_scale = 1.0f32 / (head_dim_mla as f32).sqrt();
    if cache_len > 0 {
        let kv_cache_byte_offset = layer_idx * gpu_model.cache_capacity * row_width * 4;
        // Flash Attention: Q-in-smem + VKQ-in-regs + online softmax.
        // 与原始 kernel 计算顺序一致 (256线程 tree reduce, scale 后乘), FP 结果精确匹配。
        // 优化点: Q 加载一次复用 (减少 global 读取), VKQ 在寄存器 (减少 global 读写)。
        // 性能: +1.2% (attention 占比仅 5.8%, 优化空间有限; 真正 tile 分块会破坏 FP 一致性)
        moe_cuda::flash_attn_mla_nosync_offset(
            &gpu_model.q_buf,
            &gpu_model.kv_cache_buf,
            &gpu_model.kqv_buf,
            cache_len,
            n_head,
            q_dim,
            kv_lora,
            row_width,
            kq_scale,
            kv_cache_byte_offset,
        ).map_err(|e| e.to_string())?;
    }
    push_time(&mut timings, &format!("L{:02}_mla_attn", layer_idx), t);

    // 14. GPU: v_b decompression — v_dec = W_v_b @ kqv (all heads, batched)
    // DP4A: x 预量化为 Q8_0，用整数乘法替代 float32
    // x_stride = kv_lora (kqv_buf layout: [n_head, kv_lora])
    // 输出到 mla_v_y_buf: [n_head, v_dim]
    let t = Instant::now();
    if let Some(ref vb_full) = gpu_layer.attn_v_b_full {
        vb_full.launch_kernel_multi_head_dp4a(&gpu_model.kqv_buf, &gpu_model.mla_v_y_buf, kv_lora, &gpu_model.x_q8_multi_head_scratch)
            .map_err(|e| e.to_string())?;
    } else if gpu_layer.attn_v_b_heads.len() == n_head {
        // 旧路径回退：per-head launch
        for h in 0..n_head {
            let x_off = h * kv_lora * 4;
            gpu_layer.attn_v_b_heads[h].launch_kernel_with_x_offset(&gpu_model.kqv_buf, x_off, &gpu_model.mla_v_y_bufs[h])
                .map_err(|e| e.to_string())?;
        }
        // 拷贝到连续缓冲区
        for h in 0..n_head {
            gpu_model.mla_v_y_buf.copy_from_device_offset(
                &gpu_model.mla_v_y_bufs[h], 0, h * v_dim * 4, v_dim * 4,
            ).map_err(|e| e.to_string())?;
        }
    } else if let Some(ref wv_b) = layer.attn_v_b {
        let mut kqv = vec![0.0f32; n_head * kv_lora];
        download_f32_from_buf(&gpu_model.kqv_buf, &mut kqv).map_err(|e| e.to_string())?;
        let mut dec_all = vec![0.0f32; n_head * v_dim];
        for h in 0..n_head {
            let head_data = cpu::head_raw_data(wv_b, h);
            cpu::matmul_quant_data_par(head_data, wv_b.dtype, &kqv[h * kv_lora..(h + 1) * kv_lora], kv_lora, &mut dec_all[h * v_dim..(h + 1) * v_dim]);
        }
        upload_f32_to_buf(&gpu_model.mla_v_y_buf, &dec_all).map_err(|e| e.to_string())?;
    }

    // 15. GPU: Copy kqv_dec from contiguous mla_v_y_buf [nosync, async D2D]
    // 批量化：128 次 per-head D2D copy → 1 次 async D2D copy
    moe_cuda::copy_nosync_offset(
        &gpu_model.mla_v_y_buf, &gpu_model.kqv_dec_buf, n_head * v_dim, 0, 0,
    ).map_err(|e| e.to_string())?;

    // 16. GPU: Output projection — attn_out = attn_output @ kqv_dec [nosync]
    if let Some(ref gw) = gpu_layer.attn_output {
        gw.launch_kernel_warp_dp4a(&gpu_model.kqv_dec_buf, &gpu_model.attn_out_buf, &gpu_model.x_q8_scratch)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref f16_buf) = gpu_layer.attn_output_f16 {
        // F16 权重：直接在 GPU 上做 F16×F32 matmul，无需 D2H/CPU/H2D
        moe_cuda::matmul_f16(f16_buf, &gpu_model.kqv_dec_buf, &gpu_model.attn_out_buf, n_embd, n_head * v_dim)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.attn_output {
        let mut kqv_dec = vec![0.0f32; n_head * v_dim];
        download_f32_from_buf(&gpu_model.kqv_dec_buf, &mut kqv_dec).map_err(|e| e.to_string())?;
        let mut attn_out = vec![0.0f32; n_embd];
        cpu::matmul_quant_direct_par(w, &kqv_dec, n_head * v_dim, &mut attn_out);
        upload_f32_to_buf(&gpu_model.attn_out_buf, &attn_out).map_err(|e| e.to_string())?;
    }
    push_time(&mut timings, &format!("L{:02}_out_proj", layer_idx), t);

    // 17+18. GPU: 融合 add + rmsnorm — x_next_buf += attn_out; h_buf = rmsnorm(x_next_buf, ffn_norm_w)
    // P5: 1 个 kernel 替代原本 3 个 (axpy + copy + rmsnorm), 节省 ~5μs × 47 layer。
    let t = Instant::now();
    if let Some(ref norm_w) = gpu_layer.ffn_norm_w_gpu {
        moe_cuda::add_rmsnorm_nosync(
            &gpu_model.attn_out_buf, norm_w,
            &gpu_model.x_next_buf, &gpu_model.h_buf, n_embd, eps,
        ).map_err(|e| e.to_string())?;
    } else {
        // Fallback: 原始 3 步 (GPU 权重缺失时)
        moe_cuda::axpy_nosync(&gpu_model.attn_out_buf, &gpu_model.x_next_buf, n_embd, 1.0)
            .map_err(|e| e.to_string())?;
        moe_cuda::copy_nosync_offset(&gpu_model.x_next_buf, &gpu_model.h_buf, n_embd, 0, 0)
            .map_err(|e| e.to_string())?;
        let mut h = vec![0.0f32; n_embd];
        download_f32_from_buf(&gpu_model.h_buf, &mut h).map_err(|e| e.to_string())?;
        cpu::rms_norm_inplace(&mut h, &gpu_layer.ffn_norm, eps);
        upload_f32_to_buf(&gpu_model.h_buf, &h).map_err(|e| e.to_string())?;
    }
    push_time(&mut timings, &format!("L{:02}_residual_attn_norm", layer_idx), t);

    // 19. FFN computation
    let t = Instant::now();
    if hp.is_dense_layer(layer_idx as u32) {
        // Dense FFN on GPU
        ffn_forward_dense_gpu(layer, gpu_layer, gpu_model, hp, &gpu_model.h_buf, &gpu_model.ffn_out_buf)?;
    } else {
        // MoE FFN on GPU
        moe_forward_gpu(layer, gpu_layer, gpu_model, hp, &gpu_model.h_buf, &gpu_model.ffn_out_buf, _kv_cache, cache_len, pos, layer_idx, &mut timings)?;
    }
    push_time(&mut timings, &format!("L{:02}_ffn_compute", layer_idx), t);

    // 20. GPU: Residual add — x_next_buf += ffn_out_buf [nosync]
    // x_next_buf still has (x + attn_out) from step 17
    let t = Instant::now();
    moe_cuda::axpy_nosync(&gpu_model.ffn_out_buf, &gpu_model.x_next_buf, n_embd, 1.0)
        .map_err(|e| e.to_string())?;
    push_time(&mut timings, &format!("L{:02}_residual_ffn", layer_idx), t);

    // DEBUG: 逐层打印 hidden state（与 batch 路径对比）
    if std::env::var("MOE_DEBUG_BATCH_HIDDEN").is_ok() {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        let mut tmp = vec![0.0f32; n_embd];
        download_f32_from_buf(&gpu_model.x_next_buf, &mut tmp).map_err(|e| e.to_string())?;
        let norm: f64 = tmp.iter().map(|&v| (v as f64).powi(2)).sum();
        eprintln!("[single hidden] L{:02} norm={:.4} first5={:?}", layer_idx, norm.sqrt(), &tmp[0..5.min(tmp.len())]);
    }

    // 21. GPU: sync [1x] — wait for all operations (only when downloading)
    let t = Instant::now();
    if download_output {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;

        // 22. D2H: download x for logits or CPU layer
        let mut x_out = vec![0.0f32; n_embd];
        download_f32_from_buf(&gpu_model.x_next_buf, &mut x_out).map_err(|e| e.to_string())?;
        push_time(&mut timings, &format!("L{:02}_sync_download", layer_idx), t);
        Ok(x_out)
    } else {
        // x 留在 x_next_buf 中，下一层直接从 GPU 读取
        push_time(&mut timings, &format!("L{:02}_sync_download", layer_idx), t);
        Ok(Vec::new())
    }
}

/// Dense FFN 前向（GPU 全流程版：输入输出都在 GPU buffer）。
fn ffn_forward_dense_gpu(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    h_buf: &CudaBuffer,
    ffn_out_buf: &CudaBuffer,
) -> Result<(), String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff = hp.feed_forward_length as usize;

    // gate = ffn_gate @ h
    if let Some(ref gw) = gpu_layer.ffn_gate_shexp {
        gw.launch_kernel_warp_dp4a(h_buf, &gpu_model.ffn_gate_buf, &gpu_model.x_q8_scratch)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_gate {
        let mut h = vec![0.0f32; n_embd];
        download_f32_from_buf(h_buf, &mut h).map_err(|e| e.to_string())?;
        let mut gate = vec![0.0f32; n_ff];
        cpu::matmul_quant_direct_par(w, &h, n_embd, &mut gate);
        upload_f32_to_buf(&gpu_model.ffn_gate_buf, &gate).map_err(|e| e.to_string())?;
    }

    // up = ffn_up @ h
    if let Some(ref gw) = gpu_layer.ffn_up_shexp {
        gw.launch_kernel_warp_dp4a(h_buf, &gpu_model.ffn_up_buf, &gpu_model.x_q8_scratch)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_up {
        let mut h = vec![0.0f32; n_embd];
        download_f32_from_buf(h_buf, &mut h).map_err(|e| e.to_string())?;
        let mut up = vec![0.0f32; n_ff];
        cpu::matmul_quant_direct_par(w, &h, n_embd, &mut up);
        upload_f32_to_buf(&gpu_model.ffn_up_buf, &up).map_err(|e| e.to_string())?;
    }

    // act = SiLU(gate) * up [on GPU]
    moe_cuda::silu_mul_inplace_buf(&gpu_model.ffn_gate_buf, &gpu_model.ffn_up_buf, n_ff)
        .map_err(|e| e.to_string())?;
    // ffn_gate_buf now contains act = SiLU(gate) * up

    // out = ffn_down @ act
    if let Some(ref gw) = gpu_layer.ffn_down_shexp {
        gw.launch_kernel_warp_dp4a(&gpu_model.ffn_gate_buf, ffn_out_buf, &gpu_model.x_q8_scratch)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_down {
        let mut act = vec![0.0f32; n_ff];
        download_f32_from_buf(&gpu_model.ffn_gate_buf, &mut act).map_err(|e| e.to_string())?;
        let mut out = vec![0.0f32; n_embd];
        cpu::matmul_quant_direct_par(w, &act, n_ff, &mut out);
        upload_f32_to_buf(ffn_out_buf, &out).map_err(|e| e.to_string())?;
    }

    Ok(())
}

/// Dense FFN 前向（batch 版）：输入输出都是 batch buffer。
/// h_batch: [batch, n_embd], ffn_out_batch: [batch, n_embd]
fn ffn_forward_dense_gpu_batch(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    batch: usize,
    h_batch: &CudaBuffer,
    ffn_out_batch: &CudaBuffer,
) -> Result<(), String> {
    let n_embd = hp.embedding_length as usize;
    let n_ff = hp.feed_forward_length as usize;

    // gate = ffn_gate @ h
    if let Some(ref gw) = gpu_layer.ffn_gate_shexp {
        launch_matmul_batch_with_fallback(
            gw, h_batch, &gpu_model.ffn_gate_batch_buf,
            &gpu_model.x_q8_scratch_batch, &gpu_model.x_mmq_scratch_batch,
            n_embd, n_ff, batch,
            &gpu_model.h_buf, &gpu_model.ffn_gate_buf,
            &gpu_model.x_q8_scratch,
        )?;
    } else if let Some(ref w) = layer.ffn_gate {
        // CPU fallback：逐 token 计算后上传
        let mut h = vec![0.0f32; batch * n_embd];
        download_f32_from_buf(h_batch, &mut h).map_err(|e| e.to_string())?;
        let mut gate = vec![0.0f32; batch * n_ff];
        for b in 0..batch {
            cpu::matmul_quant_direct_par(w, &h[b * n_embd..(b + 1) * n_embd], n_embd, &mut gate[b * n_ff..(b + 1) * n_ff]);
        }
        upload_f32_to_buf(&gpu_model.ffn_gate_batch_buf, &gate).map_err(|e| e.to_string())?;
    }

    // up = ffn_up @ h
    if let Some(ref gw) = gpu_layer.ffn_up_shexp {
        launch_matmul_batch_with_fallback(
            gw, h_batch, &gpu_model.ffn_up_batch_buf,
            &gpu_model.x_q8_scratch_batch, &gpu_model.x_mmq_scratch_batch,
            n_embd, n_ff, batch,
            &gpu_model.h_buf, &gpu_model.ffn_up_buf,
            &gpu_model.x_q8_scratch,
        )?;
    } else if let Some(ref w) = layer.ffn_up {
        let mut h = vec![0.0f32; batch * n_embd];
        download_f32_from_buf(h_batch, &mut h).map_err(|e| e.to_string())?;
        let mut up = vec![0.0f32; batch * n_ff];
        for b in 0..batch {
            cpu::matmul_quant_direct_par(w, &h[b * n_embd..(b + 1) * n_embd], n_embd, &mut up[b * n_ff..(b + 1) * n_ff]);
        }
        upload_f32_to_buf(&gpu_model.ffn_up_batch_buf, &up).map_err(|e| e.to_string())?;
    }

    // act = SiLU(gate) * up [on GPU]
    moe_cuda::silu_mul_batch_nosync(&gpu_model.ffn_gate_batch_buf, &gpu_model.ffn_up_batch_buf, n_ff, batch)
        .map_err(|e| e.to_string())?;

    // out = ffn_down @ act
    if let Some(ref gw) = gpu_layer.ffn_down_shexp {
        launch_matmul_batch_with_fallback(
            gw, &gpu_model.ffn_gate_batch_buf, ffn_out_batch,
            &gpu_model.x_q8_scratch_batch, &gpu_model.x_mmq_scratch_batch,
            n_ff, n_embd, batch,
            &gpu_model.ffn_gate_buf, &gpu_model.ffn_out_buf,
            &gpu_model.x_q8_scratch,
        )?;
    } else if let Some(ref w) = layer.ffn_down {
        let mut act = vec![0.0f32; batch * n_ff];
        download_f32_from_buf(&gpu_model.ffn_gate_batch_buf, &mut act).map_err(|e| e.to_string())?;
        let mut out = vec![0.0f32; batch * n_embd];
        for b in 0..batch {
            cpu::matmul_quant_direct_par(w, &act[b * n_ff..(b + 1) * n_ff], n_ff, &mut out[b * n_embd..(b + 1) * n_embd]);
        }
        upload_f32_to_buf(ffn_out_batch, &out).map_err(|e| e.to_string())?;
    }

    Ok(())
}

/// MoE FFN 前向（GPU 全流程版：输入输出都在 GPU buffer）。
fn moe_forward_gpu(
    layer: &LayerWeights,
    gpu_layer: &GpuLayer,
    gpu_model: &GpuModel,
    hp: &DeepSeek2HParams,
    h_buf: &CudaBuffer,
    ffn_out_buf: &CudaBuffer,
    _kv_cache: &mut [f32],
    _cache_len: usize,
    _pos: usize,
    layer_idx: usize,
    timings: &mut Option<&mut Vec<(String, u64)>>,
) -> Result<(), String> {
    #[inline]
    fn push_time(timings: &mut Option<&mut Vec<(String, u64)>>, name: &str, t: Instant) {
        if let Some(v) = timings.as_mut() {
            v.push((name.to_string(), t.elapsed().as_micros() as u64));
        }
    }
    let n_embd = hp.embedding_length as usize;
    let n_ff_exp = hp.expert_ffn_length as usize;
    let n_expert = hp.expert_count as usize;
    let top_k = hp.expert_used_count as usize;
    let w_scale = hp.expert_weights_scale;

    // --- 1. Route logits (GPU) ---
    let t = Instant::now();
    if let Some(ref gw) = gpu_layer.ffn_gate_inp {
        gw.launch_kernel_warp_dp4a(h_buf, &gpu_model.route_logits_buf, &gpu_model.x_q8_scratch)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref w_f32) = gpu_layer.ffn_gate_inp_f32 {
        // F32 路由权重：直接 GPU matvec，避免 D2H → CPU → H2D 同步
        moe_cuda::matmul_f32(w_f32, h_buf, &gpu_model.route_logits_buf, n_expert, n_embd)
            .map_err(|e| e.to_string())?;
    } else if let Some(ref w) = layer.ffn_gate_inp {
        let mut h = vec![0.0f32; n_embd];
        download_f32_from_buf(h_buf, &mut h).map_err(|e| e.to_string())?;
        let mut logits = vec![0.0f32; n_expert];
        cpu::matmul_quant_direct_par(w, &h, n_embd, &mut logits);
        upload_f32_to_buf(&gpu_model.route_logits_buf, &logits).map_err(|e| e.to_string())?;
    }

    // GPU: 融合 sigmoid + route + top-k + weight_norm 单 kernel [nosync]
    // 对标 llama.cpp topk_moe_cuda，消除 sigmoid + route_topk 两个独立 kernel。
    let exp_probs_b_ptr = gpu_layer.exp_probs_b_gpu.as_ref();
    let use_norm = hp.expert_weights_norm;
    moe_cuda::fused_route_topk_nosync(
        &gpu_model.route_logits_buf,
        exp_probs_b_ptr,
        &gpu_model.expert_indices_buf,
        &gpu_model.expert_weights_buf,
        n_expert,
        top_k,
        w_scale,
        use_norm,
    ).map_err(|e| e.to_string())?;
    push_time(timings, &format!("L{:02}_moe_route", layer_idx), t);

    // DEBUG: 对比 GPU 路由与 CPU 参考路由（仅前几个 MoE 层）
    if std::env::var("MOE_DEBUG_MOE_ROUTE").is_ok() && !hp.is_dense_layer(layer_idx as u32) && layer_idx < 5 {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        let mut gpu_indices = vec![0i32; top_k];
        let mut gpu_weights = vec![0.0f32; top_k];
        download_i32_from_buf(&gpu_model.expert_indices_buf, &mut gpu_indices).map_err(|e| e.to_string())?;
        download_f32_from_buf(&gpu_model.expert_weights_buf, &mut gpu_weights).map_err(|e| e.to_string())?;
        // CPU 参考：下载 h，计算路由
        let mut h = vec![0.0f32; n_embd];
        download_f32_from_buf(h_buf, &mut h).map_err(|e| e.to_string())?;
        let mut logits = vec![0.0f32; n_expert];
        if let Some(ref w) = layer.ffn_gate_inp {
            cpu::matmul_quant_direct_par(w, &h, n_embd, &mut logits);
        }
        let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
        let mut sel_probs = probs.clone();
        if let Some(ref bias_ref) = layer.exp_probs_b {
            let bias = cpu::read_f32_weight(bias_ref);
            if bias.len() == n_expert {
                for i in 0..n_expert { sel_probs[i] += bias[i]; }
            }
        }
        let (cpu_sel, _) = cpu::topk_select(&sel_probs, top_k);
        let mut cpu_w: Vec<f32> = cpu_sel.iter().map(|&i| probs[i]).collect();
        let sum: f32 = cpu_w.iter().sum::<f32>().max(6.103_515_6e-5);
        for w in &mut cpu_w { *w = *w / sum * w_scale; }
        eprintln!("[moe route] L{} GPU idx={:?} w={:?}", layer_idx, gpu_indices, gpu_weights);
        eprintln!("[moe route] L{} CPU idx={:?} w={:?}", layer_idx, cpu_sel, cpu_w);
    }

    // --- 2. Expert FFN (GPU) ---
    // Zero out ffn_out_buf (device-side memset, no H2D transfer)
    let t_expert = Instant::now();
    ffn_out_buf.fill_zero().map_err(|e| e.to_string())?;

    let w_gate_exps = layer.ffn_gate_exps.as_ref().ok_or("missing ffn_gate_exps")?;
    let w_up_exps = layer.ffn_up_exps.as_ref().ok_or("missing ffn_up_exps")?;
    let w_down_exps = layer.ffn_down_exps.as_ref().ok_or("missing ffn_down_exps")?;

    let down_gpu_dtype = to_gpu_dtype(w_down_exps.dtype);
    let down_dtype_int = match down_gpu_dtype {
        Some(GpuDType::Q5K) => 1,
        _ => 0,
    };
    let (block_size_gate, _) = dequant::block_info(w_gate_exps.dtype);
    let (block_size_down, _) = dequant::block_info(w_down_exps.dtype);
    let n_blocks_x = n_embd / block_size_gate;
    let n_blocks_down = n_ff_exp / block_size_down;

    if gpu_layer.moe_experts_resident {
        let gate_full = gpu_layer.ffn_gate_exps_full.as_ref().unwrap();
        let up_full = gpu_layer.ffn_up_exps_full.as_ref().unwrap();
        let down_full = gpu_layer.ffn_down_exps_full.as_ref().unwrap();

        // route_topk_nosync 已直接写入 expert_indices_buf / expert_weights_buf，无需 H2D。

        // IQ 量化类型（IQ3_S/IQ3_XXS/IQ4_XS/IQ4_NL）无 DP4A fused kernel，
        // 使用 per-expert 通用 warp kernel 路径：gate→up→SiLU*up→down→axpy 累加。
        // Q4K/Q5K/Q6K/Q8_0 保持原有 DP4A batch fused 路径（性能更优）。
        let gate_dtype = gate_full.dtype();
        let use_iq_path = matches!(gate_dtype,
            GpuDType::IQ3XXS | GpuDType::IQ3S | GpuDType::IQ4NL | GpuDType::IQ4XS | GpuDType::IQ2S);

        if use_iq_path {
            // IQ 量化路径。优先使用 MMQ(DP4A) 大批次高性能内核:
            //   - 16 行/block × 32 线程/行, shared memory 缓存 x_q8_1, DP4A 整数点积
            //   - 融合 gate+up+SiLU 单次 launch, 消除 gate/up 分别加载 x_q8 的冗余
            //   - 全程量化 (Q8_1), 反量化融入算子内部, 消除中间结果内存读写
            // MMQ 支持 IQ3_XXS/IQ3_S/IQ4_XS (通用 IQ×Q8_1 kernel) + IQ4_NL (专用 kernel)。
            // IQ4_NL MoE 专家权重在此路径暂不支持 (iq_dtype_to_mmq_code 返回 None)，
            // 实际 IQ3_XXS 模型的 MoE 专家使用 IQ3_S/IQ3_XXS/IQ4_XS，均走 MMQ 路径。
            //
            // expert_batch_scratch_buf [2 * top_k * n_ff_exp] f32:
            //   MMQ 用 [0 .. top_k * n_ff_exp] 存 act = SiLU(gate)*up
            // expert_batch_y_buf [top_k * n_embd] f32: down 输出
            let down_is_iq = matches!(down_full.dtype(),
                GpuDType::IQ3XXS | GpuDType::IQ3S | GpuDType::IQ4NL | GpuDType::IQ4XS | GpuDType::IQ2S);

            // IQ3_XXS 默认不走 MMQ batch 路径，decode 优先使用 MMVQ 保证数值稳定。
            // 单元测试 test_iq3xxs_cpu_vs_gpu_mmq 已通过，可通过 MOE_IQ3XXS_MMQ=1 实验性启用。
            let iq3xxs_mmq = std::env::var("MOE_IQ3XXS_MMQ")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let gate_supports_mmq = if gate_dtype == GpuDType::IQ3XXS && !iq3xxs_mmq { false } else { moe_cuda::iq_dtype_to_mmq_code(gate_dtype).is_some() };
            let down_supports_mmq = if down_full.dtype() == GpuDType::IQ3XXS && !iq3xxs_mmq { false } else { moe_cuda::iq_dtype_to_mmq_code(down_full.dtype()).is_some() };

            // 若 gate/up/down 均为 IQ3_XXS 且已完成预展开，优先使用展开后 MMVQ 路径。
            // 该路径 1 warp/row、无 shared memory 压力、无需运行时 grid/sign 查表，
            // decode 阶段通常优于 shared-memory MMQ 路径。
            let use_iq3xxs_mmq_path = gate_full.dtype() == GpuDType::IQ3XXS
                && up_full.dtype() == GpuDType::IQ3XXS
                && down_full.dtype() == GpuDType::IQ3XXS
                && gate_full.has_mmq_buffer()
                && up_full.has_mmq_buffer()
                && down_full.has_mmq_buffer();

            if use_iq3xxs_mmq_path {
                // 预展开路径可选 Tensor Core MMA (m16n8k32) 或 DP4A 或 2W (2 warps/row)。
                // E2E 实测 2W 略慢于 v4, 保持 MMA(v4) 默认. MOE_FFN_2W=1 可强制 2W A/B.
                let use_2w = std::env::var("MOE_FFN_2W")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(false);
                // MMA 在 sm_80+ 上指令吞吐更高，n_cols=1 时虽浪费 7/8 N 维，仍快于 DP4A。
                let use_mmvq_mma = std::env::var("MOE_IQ3XXS_MMVQ_MMA")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true);
                let n_q8_blocks_x = n_embd / 32;
                GpuQuantWeight::quantize_q8_1(
                    h_buf, &gpu_model.x_q8_scratch, n_q8_blocks_x,
                ).map_err(|e| e.to_string())?;

                // fused gate+up+SiLU: act 写入 scratch[0..top_k*n_ff_exp]
                if use_2w {
                    // P5-opt: 2 warps/row — 对标 llama.cpp mul_mat_vec_q 线程布局
                    moe_cuda::mmvq_iq3xxs_moe_fused_gate_up_silu_2w(
                        gate_full, up_full, &gpu_model.x_q8_scratch,
                        &gpu_model.expert_batch_scratch_buf, 0,
                        n_ff_exp, &gpu_model.expert_indices_buf, top_k, 0,
                    ).map_err(|e| e.to_string())?;
                } else if use_mmvq_mma {
                    moe_cuda::mmvq_iq3xxs_moe_fused_gate_up_silu_mma(
                        gate_full, up_full, &gpu_model.x_q8_scratch,
                        &gpu_model.expert_batch_scratch_buf, 0,
                        n_ff_exp, &gpu_model.expert_indices_buf, top_k, 0,
                    ).map_err(|e| e.to_string())?;
                } else {
                    moe_cuda::mmvq_iq3xxs_moe_fused_gate_up_silu_mmq(
                        gate_full, up_full, &gpu_model.x_q8_scratch,
                        &gpu_model.expert_batch_scratch_buf, 0,
                        n_ff_exp, &gpu_model.expert_indices_buf, top_k, 0,
                    ).map_err(|e| e.to_string())?;
                }

                // 量化 act → Q8_1，供 down MMVQ 使用
                let n_q8_blocks_down = n_ff_exp / 32;
                GpuQuantWeight::quantize_q8_1(
                    &gpu_model.expert_batch_scratch_buf,
                    &gpu_model.act_q8_scratch_batch,
                    top_k * n_q8_blocks_down,
                ).map_err(|e| e.to_string())?;

                // down + weighted-sum: 直接写到 ffn_out (ffn_out 已预清零, 不累加)
                //
                // P0-MMVTEMPLATE: 对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2> 的
                // MMVQ 路径 (cuda/moe_mmvq_moe.cu), block=(32, top_k), grid=(n_embd/2, 1).
                // 复用 expert_batch_y_buf 作 scratch (大小 = top_k * n_embd, 与 kernel
                // 期望的 n_embd * n_experts 完全一致).
                //
                // v3 (默认): per-token 连续写回 (dst[e * n_embd + i]) + warp-only reduce
                //   对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2>, 预期 ~30µs (vs v1 66µs).
                // v1/v2 fallback: MOE_FORCE_V1_DOWN=1 / MOE_FORCE_V2_DOWN=1.
                let force_v1_down = std::env::var("MOE_FORCE_V1_DOWN")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(false);
                let force_v2_down = std::env::var("MOE_FORCE_V2_DOWN")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(false);
                if force_v1_down || force_v2_down {
                    // v1/v2: per-expert 跳写回 (dst[(row0+tx)*n_experts + expert_idx])
                    moe_cuda::mmvq_moe_iq3xxs_qw(
                        down_full,
                        &gpu_model.act_q8_scratch_batch,
                        ffn_out_buf,
                        &gpu_model.expert_batch_y_buf,
                        n_embd,
                        n_ff_exp,
                        &gpu_model.expert_indices_buf,
                        top_k,
                        &gpu_model.expert_weights_buf,
                    ).map_err(|e| e.to_string())?;
                } else {
                    // v3 (default): per-token 连续写回 (dst[e * n_embd + i])
                    moe_cuda::mmvq_moe_iq3xxs_v3_qw(
                        down_full,
                        &gpu_model.act_q8_scratch_batch,
                        ffn_out_buf,
                        &gpu_model.expert_batch_y_buf,
                        n_embd,
                        n_ff_exp,
                        &gpu_model.expert_indices_buf,
                        top_k,
                        &gpu_model.expert_weights_buf,
                    ).map_err(|e| e.to_string())?;
                }
            } else {
            // MoE 专家 IQ 量化路径的 dispatch 优先级:
            //   1) P0-A/B 模板 (default): gate/up 同 IQ dtype (IQ3XXS/IQ3S/IQ4XS),
            //      down 任意 IQ3XXS/IQ3S/IQ4XS (不需要与 gate/up 同 dtype).
            //      4 launches: quantize_x + fused_gate_up_silu + quantize_act + down+weighted_sum.
            //      无 atomicAdd, 实测 E2E 39.7 → 51.5 t/s (+30%).
            //   2) MMA fused 路径 (MOE_USE_MMA_MOE=1): 单 kernel, 有 atomicAdd race.
            //   3) MMQ 大批次路径 (gate/down 都支持 MMQ, IQ3XS/IQ4XS).
            //   4) IQ4_NL gate/up 或 down=IQ4_NL: 5-launch batch MMVQ fallback.
            //   5) down 非 IQ (Q4K/Q5K/Q6K/Q8_0): per-expert CPU/GPU fallback.
            let p0_gate_dtypes = [GpuDType::IQ3XXS, GpuDType::IQ3S, GpuDType::IQ4XS, GpuDType::IQ2S];
            let p0_down_dtypes = [GpuDType::IQ3XXS, GpuDType::IQ3S, GpuDType::IQ4XS, GpuDType::IQ2S];
            let gate_d = gate_full.dtype();
            let up_d = up_full.dtype();
            let down_d = down_full.dtype();
            let use_p0_template = gate_d == up_d
                && p0_gate_dtypes.iter().any(|d| *d == gate_d)
                && p0_down_dtypes.iter().any(|d| *d == down_d);

            // 完全融合的 IQ FFN 路径（phase1+phase2 DP4A）。
            // 单个 kernel 完成 quantize x → gate → up → SiLU → quantize act → down → 加权累加，
            // 消除中间结果全局内存读写与多次 kernel launch。默认关闭 (P0-A 模板更快), 可通过 MOE_USE_MMA_MOE=1 启用。
            let use_mma_moe = std::env::var("MOE_USE_MMA_MOE")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);

            if use_p0_template {
                // P0-A: 模板路径 - 1 warp/expert, 无 atomicAdd.
                //   与 llama.cpp mul_mat_vec_q_moe<type, 2> 对齐.
                let n_q8_blocks_x = n_embd / 32;
                GpuQuantWeight::quantize_q8_1(
                    h_buf, &gpu_model.x_q8_scratch, n_q8_blocks_x,
                ).map_err(|e| e.to_string())?;

                moe_cuda::mmvq_moe_fused_gate_up_silu_qw(
                    gate_full, up_full, &gpu_model.x_q8_scratch,
                    &gpu_model.expert_batch_scratch_buf,
                    &gpu_model.expert_indices_buf,
                    n_embd, n_ff_exp, top_k,
                ).map_err(|e| e.to_string())?;

                let n_q8_blocks_down = n_ff_exp / 32;
                GpuQuantWeight::quantize_q8_1(
                    &gpu_model.expert_batch_scratch_buf,
                    &gpu_model.act_q8_scratch_batch,
                    top_k * n_q8_blocks_down,
                ).map_err(|e| e.to_string())?;

                moe_cuda::mmvq_moe_down_qw(
                    down_full,
                    &gpu_model.act_q8_scratch_batch,
                    ffn_out_buf,
                    &gpu_model.expert_batch_y_buf,
                    n_embd, n_ff_exp,
                    &gpu_model.expert_indices_buf, top_k,
                    &gpu_model.expert_weights_buf,
                    down_d,
                ).map_err(|e| e.to_string())?;
            } else if use_mma_moe {
                // 融合 FFN 路径 (P0 优化, 对标 llama-cli mul_mat_vec_q + fusion):
                //   quantize x → fused gate+up+SiLU → quantize act → down MMQ → weighted y。
                //   x/act 各只量化一次，down 阶段直接乘 expert_weights 后 atomicAdd 到 ffn_out，
                //   避免写出 [top_k, n_embd] 中间结果与额外 axpy。
                moe_cuda::expert_ffn_iq_fused(
                    gate_full, up_full, down_full,
                    h_buf,
                    ffn_out_buf,
                    n_ff_exp, n_embd, n_blocks_x, n_blocks_down,
                    gate_dtype, down_full.dtype(),
                    &gpu_model.expert_indices_buf, top_k,
                    &gpu_model.expert_weights_buf,
                    &gpu_model.x_q8_scratch,
                    &gpu_model.act_q8_scratch_batch,
                    &gpu_model.expert_batch_scratch_buf,
                    &gpu_model.expert_batch_y_buf,
                ).map_err(|e| e.to_string())?;
            } else if down_is_iq && gate_supports_mmq && down_supports_mmq {
                // MMQ(DP4A) 大批次路径: 2 次 launch, 0 sync
                //   1. expert_ffn_iq_q8_1_mmq_batch:
                //      quantize x → fused gate+up+silu → quantize act → down MMQ → y_buf
                //   2. axpy_batch: ffn_out += sum_e(weights[e] * y[e])
                moe_cuda::expert_ffn_iq_q8_1_mmq_batch(
                    gate_full, up_full, down_full,
                    h_buf,
                    &gpu_model.expert_batch_y_buf,
                    &gpu_model.expert_batch_scratch_buf,
                    n_ff_exp, n_embd, n_blocks_x, n_blocks_down,
                    gate_dtype, down_full.dtype(),
                    &gpu_model.expert_indices_buf, top_k,
                    &gpu_model.x_q8_scratch,
                    &gpu_model.act_q8_scratch_batch,
                ).map_err(|e| e.to_string())?;

                // Batched accumulate: ffn_out += sum_e(weights[e] * y[e*n_embd + i])
                moe_cuda::batched_axpy_nosync(
                    &gpu_model.expert_batch_y_buf, ffn_out_buf,
                    &gpu_model.expert_weights_buf, n_embd, top_k,
                ).map_err(|e| e.to_string())?;
            } else if down_is_iq {
                // 走到这里说明外层 P0 模板未命中 (gate/up 不同 dtype, 或 down 不在 P0 支持列表)。
                // 对 gate/up 同 P0-IQ dtype 但 down 为 IQ4_NL 的情形, 复用 P0-B fused gate+up,
                // down 走 warp-multi-expert fallback, 仍比 5-launch batch 路径少 1 次 launch。
                let gate_d = gate_full.dtype();
                let up_d = up_full.dtype();
                let down_d = down_full.dtype();
                let p0_gate_dtypes = [GpuDType::IQ3XXS, GpuDType::IQ3S, GpuDType::IQ4XS];
                let gate_up_p0_dtype = p0_gate_dtypes.iter().find(|d| **d == gate_d && up_d == **d).copied();
                if let Some(iq_d) = gate_up_p0_dtype {
                    let n_q8_blocks_x = n_embd / 32;
                    GpuQuantWeight::quantize_q8_1(
                        h_buf, &gpu_model.x_q8_scratch, n_q8_blocks_x,
                    ).map_err(|e| e.to_string())?;

                    // P0-B: fused gate+up+SiLU: act 写入 scratch[0..top_k*n_ff_exp]
                    moe_cuda::mmvq_moe_fused_gate_up_silu_qw(
                        gate_full, up_full, &gpu_model.x_q8_scratch,
                        &gpu_model.expert_batch_scratch_buf,
                        &gpu_model.expert_indices_buf,
                        n_embd, n_ff_exp, top_k,
                    ).map_err(|e| e.to_string())?;

                    // 量化 act → Q8_1，供 down MMVQ 使用
                    let n_q8_blocks_down = n_ff_exp / 32;
                    GpuQuantWeight::quantize_q8_1(
                        &gpu_model.expert_batch_scratch_buf,
                        &gpu_model.act_q8_scratch_batch,
                        top_k * n_q8_blocks_down,
                    ).map_err(|e| e.to_string())?;

                    if down_d == iq_d {
                        // down 也在 P0 支持列表 — 这条分支理论上已被外层 use_p0_template 覆盖,
                        // 保留作为防御性回退。
                        moe_cuda::mmvq_moe_down_qw(
                            down_full,
                            &gpu_model.act_q8_scratch_batch,
                            ffn_out_buf,
                            &gpu_model.expert_batch_y_buf,
                            n_embd,
                            n_ff_exp,
                            &gpu_model.expert_indices_buf,
                            top_k,
                            &gpu_model.expert_weights_buf,
                            iq_d,
                        ).map_err(|e| e.to_string())?;
                    } else {
                        // 异 dtype (例如 gate=IQ3_XXS, down=IQ4_NL), 走 warp-multi-expert
                        down_full.launch_kernel_warp_multi_expert(
                            &gpu_model.expert_batch_scratch_buf,
                            &gpu_model.expert_batch_y_buf, 0,
                            n_embd, &gpu_model.expert_indices_buf, top_k, n_ff_exp,
                        ).map_err(|e| e.to_string())?;

                        moe_cuda::batched_axpy_nosync(
                            &gpu_model.expert_batch_y_buf, ffn_out_buf,
                            &gpu_model.expert_weights_buf, n_embd, top_k,
                        ).map_err(|e| e.to_string())?;
                    }
                } else {
                    // Fallback: batch MMVQ 路径 (IQ4_NL 或混合 dtype, 1 行/block, warp 归约)
                    // 5 次 launch, 0 sync (route_topk_nosync 已写入 expert_indices/weights):
                    //   1. gate_batch → scratch[0..]              (x=h_buf 共享, x_stride=0)
                    //   2. up_batch   → scratch[top_k*n_ff_exp..] (x=h_buf 共享, x_stride=0)
                    //   3. silu_batch: act = silu(gate)*up (in-place on gate 区域)
                    //   4. down_batch → expert_batch_y_buf         (x=act per-expert, x_stride=n_ff_exp)
                    //   5. axpy_batch: ffn_out += weights[e] * y[e]
                    let up_byte_offset = top_k * n_ff_exp * 4;

                    // Step 1: gate = W_gate[expert] @ x (所有专家共享 x)
                    gate_full.launch_kernel_warp_multi_expert(
                        h_buf, &gpu_model.expert_batch_scratch_buf, 0,
                        n_ff_exp, &gpu_model.expert_indices_buf, top_k, 0,
                    ).map_err(|e| e.to_string())?;

                    // Step 2: up = W_up[expert] @ x (写入 scratch 的 up 区域)
                    up_full.launch_kernel_warp_multi_expert(
                        h_buf, &gpu_model.expert_batch_scratch_buf, up_byte_offset,
                        n_ff_exp, &gpu_model.expert_indices_buf, top_k, 0,
                    ).map_err(|e| e.to_string())?;

                    // Step 3: act = SiLU(gate) * up (in-place on gate 区域, up 区域保持不变)
                    moe_cuda::silu_mul_inplace_batch(
                        &gpu_model.expert_batch_scratch_buf,
                        0, up_byte_offset, n_ff_exp, top_k,
                    ).map_err(|e| e.to_string())?;

                    // Step 4: down = W_down[expert] @ act (x=act, per-expert stride=n_ff_exp)
                    // act 在 scratch[0..top_k*n_ff_exp], down dtype 可能与 gate/up 不同
                    down_full.launch_kernel_warp_multi_expert(
                        &gpu_model.expert_batch_scratch_buf, &gpu_model.expert_batch_y_buf, 0,
                        n_embd, &gpu_model.expert_indices_buf, top_k, n_ff_exp,
                    ).map_err(|e| e.to_string())?;

                    // Step 5: ffn_out += sum_e(weights[e] * y[e]) (单 kernel 替代 4 次 axpy)
                    moe_cuda::batched_axpy_nosync(
                        &gpu_model.expert_batch_y_buf, ffn_out_buf,
                        &gpu_model.expert_weights_buf, n_embd, top_k,
                    ).map_err(|e| e.to_string())?;
                }
            } else {
                // Fallback: down 为 Q4K/Q5K 等非 IQ 类型, 回退到 per-expert 路径
                // 下载路由结果以在 CPU 端编排 per-expert kernel
                let mut selected_i32 = vec![0i32; top_k];
                download_i32_from_buf(&gpu_model.expert_indices_buf, &mut selected_i32)
                    .map_err(|e| e.to_string())?;
                let mut weights = vec![0.0f32; top_k];
                download_f32_from_buf(&gpu_model.expert_weights_buf, &mut weights)
                    .map_err(|e| e.to_string())?;

                let gate_per_expert = gate_full.per_head_bytes();
                let up_per_expert = up_full.per_head_bytes();
                let down_per_expert = down_full.per_head_bytes();

                for rank in 0..top_k {
                    let expert_idx = selected_i32[rank] as usize;
                    let w = weights[rank];

                    gate_full.launch_kernel_warp_with_weight_offset(
                        h_buf, &gpu_model.expert_gate_y_bufs[rank],
                        expert_idx * gate_per_expert,
                    ).map_err(|e| e.to_string())?;
                    up_full.launch_kernel_warp_with_weight_offset(
                        h_buf, &gpu_model.expert_up_y_bufs[rank],
                        expert_idx * up_per_expert,
                    ).map_err(|e| e.to_string())?;
                    moe_cuda::silu_mul_inplace_buf(
                        &gpu_model.expert_gate_y_bufs[rank],
                        &gpu_model.expert_up_y_bufs[rank],
                        n_ff_exp,
                    ).map_err(|e| e.to_string())?;
                    down_full.launch_kernel_warp_with_weight_offset(
                        &gpu_model.expert_gate_y_bufs[rank],
                        &gpu_model.expert_down_y_bufs[rank],
                        expert_idx * down_per_expert,
                    ).map_err(|e| e.to_string())?;
                    moe_cuda::axpy_nosync(
                        &gpu_model.expert_down_y_bufs[rank], ffn_out_buf,
                        n_embd, w,
                    ).map_err(|e| e.to_string())?;
                }
                moe_cuda::GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
            }
            }
        } else {
            // Q4K/Q5K/Q6K/Q8_0 DP4A batch fused 路径
            // Batch expert FFN: 4 experts in parallel, x quantized once (Q8_1 预计算 sum 优化)
            moe_cuda::expert_ffn_q4k_q8_1_resident_dp4a_batch(
                gate_full, up_full, down_full,
                h_buf,
                &gpu_model.expert_batch_y_buf,
                &gpu_model.expert_batch_scratch_buf,
                n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype_int,
                &gpu_model.expert_indices_buf,
                top_k,
                n_ff_exp, n_embd,
                &gpu_model.x_q8_scratch,
                &gpu_model.act_q8_scratch_batch,
            ).map_err(|e| e.to_string())?;

            // Batched accumulate: ffn_out += sum_e(weights[e] * y[e*n_embd + i])
            // Single kernel replaces 4 axpy calls
            moe_cuda::batched_axpy_nosync(
                &gpu_model.expert_batch_y_buf, ffn_out_buf,
                &gpu_model.expert_weights_buf, n_embd, top_k,
            ).map_err(|e| e.to_string())?;
        }
    } else {
        // 非居民路径 (L1-L4): 专家权重缓存 + 批量化 DP4A FFN
        // 优化：跨 token 复用已上传的专家权重，利用 MoE 路由的时间相关性
        // （相似 token 倾向激活相似专家），cache hit 时跳过 H2D 上传。
        // 最坏情况（全 miss）退化为原逻辑（12 async H2D + 1 sync）。
        // 最佳情况（全 hit）仅需上传指针数组，无需权重 H2D 也无需 sync。

        // IQ 量化类型无 DP4A fused kernel；非居民 IQ 层回退到 CPU expert FFN。
        // IQ3_XXS 模型通常所有层常驻 GPU，此路径极少触发。
        let gate_dtype_gpu = to_gpu_dtype(w_gate_exps.dtype);
        let use_iq_nonresident = matches!(gate_dtype_gpu,
            Some(GpuDType::IQ3XXS) | Some(GpuDType::IQ3S)
            | Some(GpuDType::IQ4NL) | Some(GpuDType::IQ4XS));

        if use_iq_nonresident {
            // 下载路由结果 + x，在 CPU 上执行 expert FFN，上传结果到 ffn_out_buf
            let mut selected_i32 = vec![0i32; top_k];
            download_i32_from_buf(&gpu_model.expert_indices_buf, &mut selected_i32)
                .map_err(|e| e.to_string())?;
            let mut weights = vec![0.0f32; top_k];
            download_f32_from_buf(&gpu_model.expert_weights_buf, &mut weights)
                .map_err(|e| e.to_string())?;
            let mut h = vec![0.0f32; n_embd];
            download_f32_from_buf(h_buf, &mut h).map_err(|e| e.to_string())?;

            let mut ffn_out = vec![0.0f32; n_embd];
            for rank in 0..top_k {
                let expert_idx = selected_i32[rank] as usize;
                let w = weights[rank];
                let gate_data = expert_raw_data_cpu(w_gate_exps, expert_idx);
                let up_data = expert_raw_data_cpu(w_up_exps, expert_idx);
                let down_data = expert_raw_data_cpu(w_down_exps, expert_idx);
                let mut gate = vec![0.0f32; n_ff_exp];
                let mut up = vec![0.0f32; n_ff_exp];
                let mut act = vec![0.0f32; n_ff_exp];
                let mut down = vec![0.0f32; n_embd];
                let gate_ref = WeightRef { data: gate_data, dtype: w_gate_exps.dtype, n_dims: 2, dims: [n_embd as u64, n_ff_exp as u64, 1, 1] };
                let up_ref = WeightRef { data: up_data, dtype: w_up_exps.dtype, n_dims: 2, dims: [n_embd as u64, n_ff_exp as u64, 1, 1] };
                let down_ref = WeightRef { data: down_data, dtype: w_down_exps.dtype, n_dims: 2, dims: [n_ff_exp as u64, n_embd as u64, 1, 1] };
                // gate/up: [n_ff_exp, n_embd] @ [n_embd] -> [n_ff_exp]
                cpu::matmul_quant_direct_par(&gate_ref, &h, n_embd, &mut gate);
                cpu::matmul_quant_direct_par(&up_ref, &h, n_embd, &mut up);
                for i in 0..n_ff_exp {
                    act[i] = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
                }
                // down: [n_embd, n_ff_exp] @ [n_ff_exp] -> [n_embd]
                cpu::matmul_quant_direct_par(&down_ref, &act, n_ff_exp, &mut down);
                for i in 0..n_embd {
                    ffn_out[i] += w * down[i];
                }
            }
            upload_f32_to_buf(ffn_out_buf, &ffn_out).map_err(|e| e.to_string())?;
        } else {

        // route_topk_nosync 已写入 GPU buffer；下载索引以选择要上传的 CPU 权重。
        let mut selected_i32 = vec![0i32; top_k];
        download_i32_from_buf(&gpu_model.expert_indices_buf, &mut selected_i32)
            .map_err(|e| e.to_string())?;
        let selected: Vec<usize> = selected_i32.iter().map(|&v| v as usize).collect();

        // --- 专家权重缓存算法 ---
        // 缓存状态：expert_cache_indices[layer_idx] 持有 [top_k] 个 slot 的 expert index。
        // -1 表示空 slot。top_k == 4，与 slot 数一致。
        debug_assert_eq!(top_k, 4, "expert_cache_indices 假设 top_k == 4");
        let cached = gpu_model.expert_cache_indices[layer_idx].get();
        let mut new_cached = cached;
        // slot_for_rank[rank] = 该 rank 选中的 expert 在哪个 slot 的缓冲区中
        let mut slot_for_rank: [i32; 4] = [-1; 4];
        // slot_pinned[slot] = 该 slot 已被分配（cache hit 或已上传），不可覆盖
        let mut slot_pinned = [false; 4];
        let mut needs_sync = false;

        // Pass 1: cache hit 搜索。对每个 rank，在所有 slot 中查找已缓存的 expert。
        // 若命中，多个 rank 可共享同一 slot（处理重复 expert 选择）。
        for rank in 0..top_k {
            let expert_idx = selected[rank] as i32;
            for slot in 0..top_k {
                if cached[slot] == expert_idx {
                    slot_for_rank[rank] = slot as i32;
                    slot_pinned[slot] = true;
                    // new_cached[slot] 已等于 expert_idx（从 cached 复制）
                    break;
                }
            }
        }

        // Pass 2: cache miss 处理。对未命中的 rank，上传权重到空闲 slot。
        for rank in 0..top_k {
            if slot_for_rank[rank] != -1 {
                continue;
            }
            let expert_idx = selected[rank] as i32;

            // 先检查本轮是否已上传同一 expert（重复 expert 选择时复用 slot）
            let mut reused = false;
            for slot in 0..top_k {
                if new_cached[slot] == expert_idx && slot_pinned[slot] {
                    slot_for_rank[rank] = slot as i32;
                    reused = true;
                    break;
                }
            }
            if reused {
                continue;
            }

            // 分配一个空闲 slot（未 pinned），上传 gate/up/down 三个权重
            let slot = match (0..top_k).find(|&s| !slot_pinned[s]) {
                Some(s) => s,
                None => return Err(format!("L{} 专家缓存无空闲 slot", layer_idx)),
            };
            slot_pinned[slot] = true;
            slot_for_rank[rank] = slot as i32;
            new_cached[slot] = expert_idx;

            let gate_data = expert_raw_data_cpu(w_gate_exps, selected[rank]);
            let up_data = expert_raw_data_cpu(w_up_exps, selected[rank]);
            let down_data = expert_raw_data_cpu(w_down_exps, selected[rank]);

            gpu_model.expert_gate_gw[slot]
                .update_weight_async(gate_data)
                .map_err(|e| e.to_string())?;
            gpu_model.expert_up_gw[slot]
                .update_weight_async(up_data)
                .map_err(|e| e.to_string())?;
            let down_gw: &GpuQuantWeight = match down_gpu_dtype {
                Some(GpuDType::Q4K) => &gpu_model.expert_down_gw_q4k[slot],
                Some(GpuDType::Q5K) => &gpu_model.expert_down_gw_q5k[slot],
                _ => &gpu_model.expert_down_gw_q5k[slot],
            };
            down_gw.update_weight_async(down_data).map_err(|e| e.to_string())?;
            needs_sync = true;
        }

        // 更新缓存状态：记录每个 slot 现在持有的 expert index，供下一 token 复用。
        gpu_model.expert_cache_indices[layer_idx].set(new_cached);

        // 2. 构建 per-rank 权重指针数组（使用 slot 映射，非直接 rank 索引）
        let mut gate_ptrs: Vec<u64> = Vec::with_capacity(top_k);
        let mut up_ptrs: Vec<u64> = Vec::with_capacity(top_k);
        let mut down_ptrs: Vec<u64> = Vec::with_capacity(top_k);
        for &slot in slot_for_rank.iter().take(top_k) {
            let slot = slot as usize;
            gate_ptrs.push(gpu_model.expert_gate_gw[slot].buffer_ptr() as u64);
            up_ptrs.push(gpu_model.expert_up_gw[slot].buffer_ptr() as u64);
            let down_ptr: u64 = match down_gpu_dtype {
                Some(GpuDType::Q4K) => gpu_model.expert_down_gw_q4k[slot].buffer_ptr() as u64,
                _ => gpu_model.expert_down_gw_q5k[slot].buffer_ptr() as u64,
            };
            down_ptrs.push(down_ptr);
        }
        let gate_ptrs_bytes = unsafe {
            std::slice::from_raw_parts(gate_ptrs.as_ptr() as *const u8, gate_ptrs.len() * 8)
        };
        let up_ptrs_bytes = unsafe {
            std::slice::from_raw_parts(up_ptrs.as_ptr() as *const u8, up_ptrs.len() * 8)
        };
        let down_ptrs_bytes = unsafe {
            std::slice::from_raw_parts(down_ptrs.as_ptr() as *const u8, down_ptrs.len() * 8)
        };
        gpu_model.expert_gate_ptrs_buf.copy_from_host_async(gate_ptrs_bytes)
            .map_err(|e| e.to_string())?;
        gpu_model.expert_up_ptrs_buf.copy_from_host_async(up_ptrs_bytes)
            .map_err(|e| e.to_string())?;
        gpu_model.expert_down_ptrs_buf.copy_from_host_async(down_ptrs_bytes)
            .map_err(|e| e.to_string())?;

        // route_topk_nosync 已写入 expert_weights_buf，无需重复上传。

        // 3. 同步：等待所有 async H2D 完成。
        // cache miss 时等待权重上传（~21 MB，主要耗时）；全 cache hit 时仅等待指针数组
        // （96 bytes，极快）。优化收益来自跳过权重 H2D，而非跳过 sync。
        let _ = needs_sync; // 保留用于后续可能的诊断/日志
        moe_cuda::GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;

        // 4. 批量化 DP4A FFN: x 量化 1 次, gate/up/down 各 1 次 batch launch
        moe_cuda::expert_ffn_q4k_dp4a_batch_ptrs(
            &gpu_model.expert_gate_ptrs_buf,
            &gpu_model.expert_up_ptrs_buf,
            &gpu_model.expert_down_ptrs_buf,
            h_buf,
            &gpu_model.expert_batch_y_buf,
            &gpu_model.expert_batch_scratch_buf,
            n_ff_exp, n_embd, n_blocks_x, n_blocks_down, down_dtype_int,
            selected.len(),
            &gpu_model.x_q8_scratch,
            &gpu_model.act_q8_scratch_batch,
        ).map_err(|e| e.to_string())?;

        // 5. 批量累加: ffn_out += sum_e(weights[e] * y[e*n_embd + i])
        moe_cuda::batched_axpy_nosync(
            &gpu_model.expert_batch_y_buf, ffn_out_buf,
            &gpu_model.expert_weights_buf, n_embd, selected.len(),
        ).map_err(|e| e.to_string())?;
        } // end if use_iq_nonresident else
    }
    push_time(timings, &format!("L{:02}_moe_expert", layer_idx), t_expert);

    // --- 4. Shared expert (GPU) ---
    // 融合 MMQ 路径: gate+up+SiLU+down 单次 launch (n_experts=1),
    // 复用 routing experts 的 scratch 缓冲区 (n_experts=1 <= top_k)。
    // 消除旧路径 3 次 launch + 重复量化 x 的开销 (~300us → ~120us/layer)。
    let t_shexp = Instant::now();
    let shexp_gate = gpu_layer.ffn_gate_shexp.as_ref();
    let shexp_up = gpu_layer.ffn_up_shexp.as_ref();
    let shexp_down = gpu_layer.ffn_down_shexp.as_ref();

    // P0-Mixed: 共享专家 mixed-dtype 融合路径
    //   GLM-4.7-Flash-UD-IQ3_XXS 的 46/47 层 shared expert 都是 mixed dtype:
    //   - gate/up 多数为 IQ4_NL/Q4_K/Q5_K, down 为 Q5_K/Q6_K/Q8_0
    //   - 此前 use_shexp_fused 仅在 gate 和 down 都是 IQ 时为 true, 46 层都走 fallback 3-launch 路径
    //   - 现在新增 mixed 路径: IQ gate + 非 IQ down, 融合 gate+up+SiLU 为 1 kernel
    //
    // 3 种 fused 路径 (按 dtype 组合 dispatch):
    //   1. IQ×IQ     → expert_ffn_iq_q8_1_mmq_batch (原 P0-1)
    //   2. IQ×non-IQ → expert_ffn_mixed_q8_1 (P0-Mixed, 22+ 层 IQ4_NL+Q5K/Q6K/Q8_0)
    //   3. non-IQ    → 4-launch fallback (Q4_K/Q5_K × Q4_K/Q5_K/Q6_K/Q8_0)
    let shexp_gate_dtype = shexp_gate.map(|w| w.dtype());
    let shexp_up_dtype = shexp_up.map(|w| w.dtype());
    let shexp_down_dtype = shexp_down.map(|w| w.dtype());

    let iq_dtype_to_code = |d: GpuDType| -> Option<i32> {
        match d {
            GpuDType::IQ3XXS => Some(0),
            GpuDType::IQ3S => Some(1),
            GpuDType::IQ4XS => Some(2),
            GpuDType::IQ4NL => Some(3),
            _ => None,
        }
    };
    let down_to_code = |d: GpuDType| -> Option<i32> {
        match d {
            GpuDType::Q4K => Some(0),
            GpuDType::Q5K => Some(1),
            GpuDType::Q6K => Some(2),
            GpuDType::Q8_0 => Some(3),
            _ => None,
        }
    };

    // 路径 1: IQ × IQ (gate/up/down 都是 IQ)
    let use_iq_iq_fused = shexp_gate.is_some() && shexp_up.is_some() && shexp_down.is_some()
        && shexp_gate_dtype.and_then(&iq_dtype_to_code).is_some()
        && shexp_up_dtype.and_then(&iq_dtype_to_code).is_some()
        && shexp_down_dtype.and_then(&iq_dtype_to_code).is_some()
        && shexp_gate_dtype == shexp_up_dtype;  // gate/up 同 dtype, fused kernel 要求
    // 路径 1b: P0 模板 — gate/up 同 dtype, down 在 IQ dtypes 中 (不需要和 gate 同)
    //   走 mmvq_moe_fused_gate_up_silu_qw + mmvq_moe_down_qw 模板 kernel,
    //   block=(32, 1) 1 launch 完成 gate+up+SiLU, 1 launch 完成 down+weighted_sum.
    let p0_template_iq_dtypes = [GpuDType::IQ3XXS, GpuDType::IQ3S, GpuDType::IQ4XS];
    let use_p0_template = use_iq_iq_fused
        && p0_template_iq_dtypes.iter().any(|d| *d == shexp_gate_dtype.unwrap_or(GpuDType::Q4K))
        && p0_template_iq_dtypes.iter().any(|d| *d == shexp_down_dtype.unwrap_or(GpuDType::Q4K));
    // 路径 2: IQ × non-IQ (mixed, gate/up IQ + down Q4K/Q5K/Q6K/Q8_0)
    let use_mixed_fused = !use_iq_iq_fused
        && shexp_gate.is_some() && shexp_up.is_some() && shexp_down.is_some()
        && shexp_gate_dtype.and_then(&iq_dtype_to_code).is_some()
        && shexp_up_dtype.and_then(&iq_dtype_to_code).is_some()
        && shexp_down_dtype.and_then(&down_to_code).is_some()
        && shexp_gate_dtype == shexp_up_dtype;
    let use_shexp_fused = use_iq_iq_fused || use_mixed_fused;

    if use_shexp_fused {
        let gw = shexp_gate.unwrap();
        let uw = shexp_up.unwrap();
        let dw = shexp_down.unwrap();
        let gate_dtype = gw.dtype();
        let down_dtype = dw.dtype();
        let n_blocks_x_shexp = gw.n_blocks();
        let n_blocks_down_shexp = dw.n_blocks();

        if use_mixed_fused {
            // P0-Mixed: IQ gate + 非 IQ down
            moe_cuda::expert_ffn_mixed_q8_1(
                gw, uw, dw,
                h_buf,
                &gpu_model.expert_batch_y_buf,
                &gpu_model.expert_batch_scratch_buf,
                n_ff_exp, n_embd, n_blocks_x_shexp, n_blocks_down_shexp,
                gate_dtype, down_dtype,
                &gpu_model.shexp_indices_buf, 1,
                &gpu_model.x_q8_scratch,
                &gpu_model.act_q8_scratch_batch,
            ).map_err(|e| e.to_string())?;
        } else if use_p0_template {
            // P0-A shexp 模板: 同 dtype IQ gate/up/down (IQ3_XXS/IQ3_S/IQ4_XS)
            //   1) quantize x → Q8_1 (per-launch, 1 launch)
            //   2) mmvq_moe_fused_gate_up_silu_qw: 1 launch 完成 gate+up+SiLU
            //   3) quantize act → Q8_1 (1 launch)
            //   4) mmvq_moe_down_qw: 1 launch 完成 down + weighted_sum
            //   总 4 launches, 0 sync; 相比 expert_ffn_iq_q8_1_mmq_batch 的 atomicAdd path
            //   消除 22.7% down+ws 瓶颈在 shexp 上的占比.
            let n_q8_blocks_x = n_embd / 32;
            moe_cuda::GpuQuantWeight::quantize_q8_1(
                h_buf, &gpu_model.x_q8_scratch, n_q8_blocks_x,
            ).map_err(|e| e.to_string())?;

            moe_cuda::mmvq_moe_fused_gate_up_silu_qw(
                gw, uw, &gpu_model.x_q8_scratch,
                &gpu_model.expert_batch_scratch_buf,
                &gpu_model.shexp_indices_buf,
                n_embd, n_ff_exp, 1,
            ).map_err(|e| e.to_string())?;

            let n_q8_blocks_down = n_ff_exp / 32;
            moe_cuda::GpuQuantWeight::quantize_q8_1(
                &gpu_model.expert_batch_scratch_buf,
                &gpu_model.act_q8_scratch_batch,
                n_q8_blocks_down,
            ).map_err(|e| e.to_string())?;

            moe_cuda::mmvq_moe_down_qw(
                dw,
                &gpu_model.act_q8_scratch_batch,
                &gpu_model.expert_batch_y_buf,
                &gpu_model.expert_batch_scratch_buf,  // 复用 scratch 作 per-expert 临时
                n_embd, n_ff_exp,
                &gpu_model.shexp_indices_buf, 1,
                &gpu_model.expert_weights_buf,
                down_dtype,
            ).map_err(|e| e.to_string())?;
        } else {
            // P0-1: IQ × IQ 融合 (原有路径, 异 dtype gate/up/down)
            moe_cuda::expert_ffn_iq_q8_1_mmq_batch(
                gw, uw, dw,
                h_buf,
                &gpu_model.expert_batch_y_buf,
                &gpu_model.expert_batch_scratch_buf,
                n_ff_exp, n_embd, n_blocks_x_shexp, n_blocks_down_shexp,
                gate_dtype, down_dtype,
                &gpu_model.shexp_indices_buf, 1,
                &gpu_model.x_q8_scratch,
                &gpu_model.act_q8_scratch_batch,
            ).map_err(|e| e.to_string())?;
        }

        // ffn_out += y_buf[0..n_embd] (shared expert 权重恒为 1.0, 无需 batched_axpy)
        moe_cuda::add_nosync(ffn_out_buf, &gpu_model.expert_batch_y_buf, ffn_out_buf, n_embd)
            .map_err(|e| e.to_string())?;
    } else {
        // Fallback: 非 IQ 类型 (Q4K/Q5K/Q6K) 或 CPU 回退, 保持原 3 次 launch 路径
        if let Some(ref gw) = gpu_layer.ffn_gate_shexp {
            gw.launch_kernel_warp_dp4a(h_buf, &gpu_model.ffn_gate_buf, &gpu_model.x_q8_scratch)
                .map_err(|e| e.to_string())?;
        } else if let Some(ref w) = layer.ffn_gate_shexp {
            let mut h = vec![0.0f32; n_embd];
            download_f32_from_buf(h_buf, &mut h).map_err(|e| e.to_string())?;
            let mut gate = vec![0.0f32; n_ff_exp];
            cpu::matmul_quant_direct_par(w, &h, n_embd, &mut gate);
            upload_f32_to_buf(&gpu_model.ffn_gate_buf, &gate).map_err(|e| e.to_string())?;
        }
        if let Some(ref gw) = gpu_layer.ffn_up_shexp {
            gw.launch_kernel_warp_dp4a(h_buf, &gpu_model.ffn_up_buf, &gpu_model.x_q8_scratch)
                .map_err(|e| e.to_string())?;
        } else if let Some(ref w) = layer.ffn_up_shexp {
            let mut h = vec![0.0f32; n_embd];
            download_f32_from_buf(h_buf, &mut h).map_err(|e| e.to_string())?;
            let mut up = vec![0.0f32; n_ff_exp];
            cpu::matmul_quant_direct_par(w, &h, n_embd, &mut up);
            upload_f32_to_buf(&gpu_model.ffn_up_buf, &up).map_err(|e| e.to_string())?;
        }

        // SiLU(gate) * up on GPU
        moe_cuda::silu_mul_inplace_buf(&gpu_model.ffn_gate_buf, &gpu_model.ffn_up_buf, n_ff_exp)
            .map_err(|e| e.to_string())?;

        // down @ act
        if let Some(ref gw) = gpu_layer.ffn_down_shexp {
            gw.launch_kernel_warp_dp4a(&gpu_model.ffn_gate_buf, &gpu_model.shexp_out_buf, &gpu_model.x_q8_scratch)
                .map_err(|e| e.to_string())?;
        } else if let Some(ref w) = layer.ffn_down_shexp {
            let mut act = vec![0.0f32; n_ff_exp];
            download_f32_from_buf(&gpu_model.ffn_gate_buf, &mut act).map_err(|e| e.to_string())?;
            let mut shexp_out = vec![0.0f32; n_embd];
            cpu::matmul_quant_direct_par(w, &act, n_ff_exp, &mut shexp_out);
            upload_f32_to_buf(&gpu_model.shexp_out_buf, &shexp_out).map_err(|e| e.to_string())?;
        }

        // Add shared expert to ffn_out_buf
        moe_cuda::add_nosync(ffn_out_buf, &gpu_model.shexp_out_buf, ffn_out_buf, n_embd)
            .map_err(|e| e.to_string())?;
    }
    push_time(timings, &format!("L{:02}_moe_shexp", layer_idx), t_shexp);

    // DEBUG: 对比 GPU MoE 输出与 CPU 参考（所有 MoE 层，仅 token 0）
    if std::env::var("MOE_DEBUG_MOE_OUT").is_ok() && !hp.is_dense_layer(layer_idx as u32) {
        // 仅打印每层第一个 token 的差异（避免输出过多）
        // 通过静态变量计数
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALL_COUNT: AtomicUsize = AtomicUsize::new(0);
        let call = CALL_COUNT.fetch_add(1, Ordering::SeqCst);
        // 每 10 次调用打印一次（对应每层第 1 个 token）
        if call % 10 == 0 {
        GpuQuantWeight::device_sync().map_err(|e| e.to_string())?;
        let mut gpu_out = vec![0.0f32; n_embd];
        download_f32_from_buf(ffn_out_buf, &mut gpu_out).map_err(|e| e.to_string())?;
        // CPU 参考：下载 h，计算完整 MoE
        let mut h = vec![0.0f32; n_embd];
        download_f32_from_buf(h_buf, &mut h).map_err(|e| e.to_string())?;
        let cpu_out = cpu::moe_forward_direct(layer, hp, &h).map_err(|e| e.to_string())?;
        let mut max_diff = 0.0f32;
        let mut gpu_norm = 0.0f32;
        let mut cpu_norm = 0.0f32;
        for j in 0..n_embd {
            let d = (gpu_out[j] - cpu_out[j]).abs();
            if d > max_diff { max_diff = d; }
            gpu_norm += gpu_out[j] * gpu_out[j];
            cpu_norm += cpu_out[j] * cpu_out[j];
        }
        // 额外：打印 shared expert 路径和 dtype 信息
        let shexp_g_dtype = shexp_gate.map(|w| format!("{:?}", w.dtype())).unwrap_or("None".to_string());
        let shexp_d_dtype = shexp_down.map(|w| format!("{:?}", w.dtype())).unwrap_or("None".to_string());
        eprintln!("[moe out] L{} max_diff={:.6} gpu_norm={:.4} cpu_norm={:.4} shexp_path={} gate_dt={} down_dt={}",
            layer_idx, max_diff, gpu_norm.sqrt(), cpu_norm.sqrt(),
            if use_shexp_fused { "fused" } else { "fallback" }, shexp_g_dtype, shexp_d_dtype);
        }
    }

    Ok(())
}
