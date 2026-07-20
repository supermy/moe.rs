# moe.rs

`moe.rs` 是面向 **GLM-4.7-Flash / Qwen3.6-MoE** 等 MoE 量化模型的小型 Rust 推理引擎，目标是在消费级 NVIDIA GPU 上达到与 `llama-cli` 同等的吞吐与精度。

**当前性能：92.1 t/s decode (GLM-4.7-Flash, vs llama-cli 111 t/s, 差距 17%)**

## 支持模型

| 模型 | 架构 | 状态 | 量化类型 |
|------|------|:----:|----------|
| GLM-4.7-Flash-UD-IQ3_XXS | deepseek2 (MLA) | ✅ 完整支持 | IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL/Q4K/Q5K/Q6K |
| GLM-4.7-Flash-UD-Q4_K_XL | deepseek2 (MLA) | ✅ 完整支持 | Q4_K/Q5_K/Q6_K |
| Qwen3.6-35B-A3B-UD-IQ3_XXS | qwen35moe (MHA) | 🔧 GGUF 加载 | IQ2_S/IQ3_XXS (推理待实现) |
| Qwen3.6-27B-UD-IQ3_XXS | qwen35moe (MHA) | 🔧 GGUF 加载 | 同上 |

## 设计目标

- **全量 GPU 图推理**：decode 路径通过 CUDA Graph 消除 kernel launch 开销。
- **mmap 模型加载**：不急于复制完整 GGUF，权重通过 `mmap` 按需驻留后 offload 到 GPU。
- **精度对标 `llama-cli`**：逐层与 `llama.cpp` CPU/GPU 参考实现做单元测试对齐。
- **长会话实用**：实时 KV 复用 + 磁盘 KV 检查点，降低本地 Agent 会话的显存压力。

## 技术架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        GGUF 模型文件 (mmap)                       │
│              GLM-4.7-Flash-UD-IQ3_XXS.gguf                      │
├─────────────────────────────────────────────────────────────────┤
│  crates/moe (核心推理库)                                          │
│  ┌──────────┬──────────┬──────────┬──────────┬───────────────┐  │
│  │ gguf.rs  │ model.rs │tokenizer │ session  │   sampler     │  │
│  │ mmap解析 │ 权重引用 │ BPE分词  │ KV缓存   │ MT19937 RNG   │  │
│  ├──────────┴──────────┴──────────┴──────────┴───────────────┤  │
│  │ cpu.rs (参考实现) │ dequant.rs │ iq_tables.rs              │  │
│  │ 正确性验证        │ 量化反量化 │ IQ3/IQ4 查表              │  │
│  ├──────────────────────────────────────────────────────────┤  │
│  │ gpu.rs (~5000行) — GPU 异构推理调度                        │  │
│  │ • fit 机制 (显存自动分配)                                  │  │
│  │ • CUDA Graph capture/replay                               │  │
│  │ • MoE FFN dispatch (v6/v11/v12 + fused attn)             │  │
│  │ • MLA Attention (k_b/v_b 吸收 + Flash Attention)          │  │
│  └──────────────────────────────────────────────────────────┘  │
├───────────────┬───────────────────┬─────────────────────────────┤
│  moe_cuda     │    moe_cli        │   moe_server                │
│  CUDA FFI     │    REPL 交互      │   HTTP API (骨架)           │
│  + build.rs   │    + 性能统计     │   OpenAI 兼容格式           │
│  nvcc 编译.cu │    + 端到端推理   │   流式 / 工具调用           │
├───────────────┴───────────────────┴─────────────────────────────┤
│  cuda/ — CUDA 计算内核                                           │
│  ├── moe_kernels.cu    (13790行) 核心内核全集                    │
│  │   • DP4A batch dot (Q4K/Q5K/Q6K/Q8_0 × Q8_0/Q8_1)           │
│  │   • Tensor Core MMA (m16n8k32, sm_80+)                      │
│  │   • Flash Attention MLA (online softmax)                    │
│  │   • MoE 路由 (sigmoid+topk+weight_norm 融合)                │
│  │   • RMSNorm / RoPE / 量化 / 反量化                           │
│  │   • Fused q_a+kv_a attention matmul                         │
│  └── moe_mmvq_moe.cu   (3300行)  MoE 专用 MMVQ 模板内核         │
│      • mul_mat_vec_q_moe (down + weighted_sum)                 │
│      • fused_gate_up_silu (gate+up+SiLU 融合, v6/v11/v12)      │
│      • vec_dot_iq3_xxs/iq3_s/iq4xs_q8_1 (DP4A)                │
└─────────────────────────────────────────────────────────────────┘
```

## 关键技术

### 1. 量化计算路径

| 路径 | 用途 | 计算单元 | 指令 |
|------|------|----------|------|
| **MMVQ** (矩阵-向量) | Decode (batch=1) | DP4A | `__dp4a` (4-way int8 点积) |
| **MMQ** (矩阵-矩阵) | Prefill (batch>1) | Tensor Core MMA | `mma.sync.m16n8k32` |
| **Flash Attention** | MLA Attention | DP4A + F32 | online softmax + warp reduce |

### 2. IQ 量化类型支持

| 类型 | bpw | block | grid 查表 | VDR_MMVQ |
|------|:---:|:-----:|:---------:|:--------:|
| IQ3_XXS | 3.06 | 98B/256elem | iq3xxs_grid[256] + 符号解包 | 2 |
| IQ3_S | 3.44 | 110B/256elem | iq3s_grid[512] + 符号解包 | 2 |
| IQ4_XS | 4.25 | 136B/256elem | kvalues_iq4nl[16] | 4 |
| IQ4_NL | 4.50 | 18B/32elem | kvalues_iq4nl[16] | 4 |
| Q4_K | 4.50 | 144B/256elem | 无 (直接解包) | 2 |
| Q6_K | 6.56 | 210B/256elem | 无 | 1 |

### 3. MoE FFN 融合策略

```
输入 x [n_embd]
  │
  ├─ quantize_q8_1(x) → x_q8 [Q8_1 格式]
  │
  ├─ fused_gate_up_silu (1次 launch)
  │   对每个 expert: act[e] = SiLU(W_gate[e] @ x) * (W_up[e] @ x)
  │   gate 和 up 在同一循环内计算, 共享 x_q8 输入
  │
  ├─ quantize_q8_1(act) → act_q8
  │
  └─ down + weighted_sum (1次 launch)
      y = Σ_e weight[e] * (W_down[e] @ act[e])
```

### 4. MLA Attention 吸收优化

```
q_a = W_q_a @ h          → q_a_norm → q = W_q_b @ q_a_norm
kv_a = W_kv_a @ h        → kv_a_norm → 写入 KV cache

# k_b 吸收 (将 q_nope 投影到 KV 潜在空间)
q_absorbed = W_k_b @ q_nope   (DP4A multi-head batch)

# Flash Attention (online softmax, Q in smem)
kqv = attention(q_absorbed, kv_cache)

# v_b 解压
v_dec = W_v_b @ kqv           (DP4A multi-head batch)

# 输出投影
attn_out = W_output @ v_dec
```

### 5. fit 机制 (显存自动分配)

```
估算显存 = 权重 + KV cache + 计算 buffer + 开销
              │
              ▼
可用显存 - margin >= 估算?
  ├─ 是 → 直接加载
  └─ 否 → 开始削减
          ├─ 用户未设 -c? → 缩 context (下限 n_ctx_min)
          └─ MoE 模型 → dense 权重全留 GPU, 专家层 overflow → CPU
```

## GPU 推理泳道图

```
Token Decode (单 token, CUDA Graph replay)
├─────────────────────────────────────────────────────────────
│ [GPU] Embedding lookup (dequantize_row)
│       │ token_id → x [n_embd] f32
│       ▼
│ [GPU] RMSNorm + copy (融合 kernel)
│       │ x → h_buf (normalized)
│       ▼
│ [GPU] Attention Phase (×47 layers)
│       ├─ fused q_a+kv_a matmul (1 launch, grid.y=2) ★P1优化
│       ├─ RMSNorm(q_a) + RoPE(q) + RoPE(kv_a) + RMSNorm(kv_a)
│       ├─ KV cache write (D2D)
│       ├─ k_b absorption (DP4A multi-head)
│       ├─ assemble_q_full (D2D)
│       ├─ Flash Attention MLA (online softmax)
│       ├─ v_b decompression (DP4A multi-head)
│       └─ output projection
│       │ → attn_out [n_embd]
│       ▼
│ [GPU] Residual + RMSNorm (融合 add+rmsnorm)
│       │ → h_buf (FFN input)
│       ▼
│ [GPU] MoE FFN Phase (×46 MoE layers)
│       ├─ route_topk (sigmoid+topk+weight_norm 融合)
│       ├─ quantize x → Q8_1
│       ├─ fused_gate_up_silu (v6: 1warp/expert, gate+up同循环) ★P3优化
│       ├─ quantize act → Q8_1
│       ├─ down + weighted_sum (v3: per-token连续写回)
│       └─ shared expert FFN (dense path)
│       │ → ffn_out [n_embd]
│       ▼
│ [GPU] Residual add
│       │ → x_next_buf
│       ▼
│ ... (下一层)
│       │
│       ▼
│ [GPU] RMSNorm + Logits matmul
│       │ → logits [vocab_size] f32
│       ▼
│ [GPU] Sampling (argmax 或 top-k/p/min-p + MT19937)
│       │ → token_id (4 bytes D2H)
│       ▼
├─────────────────────────────────────────────────────────────
```

## 数据流程

```
                    ┌──────────────────┐
                    │  GGUF File (mmap) │
                    └────────┬─────────┘
                             │ zero-copy
                             ▼
                    ┌──────────────────┐
                    │  ModelWeights     │
                    │  (WeightRef → mmap│
                    └────────┬─────────┘
                             │ fit 机制分配
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
     ┌──────────────┐ ┌────────────┐ ┌───────────┐
     │ GPU 权重      │ │ KV Cache   │ │ CPU 权重  │
     │ (GpuQuantWeight)│ │ (GPU buffer)│ │ (fallback)│
     └──────┬───────┘ └─────┬──────┘ └─────┬─────┘
            │                │              │
            │    ┌───────────┘              │
            ▼    ▼                          │
     ┌──────────────────┐                   │
     │ GPU Decode Path  │◄──────────────────┘
     │ (CUDA Graph)     │   (层间 CPU 补位)
     └────────┬─────────┘
              │
              ▼
     ┌──────────────────┐
     │  token_id → 文本  │
     └──────────────────┘
```

## 项目结构

```
moe.rs/
├── crates/
│   ├── moe/                # 核心推理库 (gguf/model/cpu/gpu/session/tokenizer/sampler)
│   ├── moe_cuda/           # CUDA FFI + Rust 封装 + build.rs (nvcc 编译)
│   ├── moe_cli/            # CLI 入口 + REPL + 性能统计
│   └── moe_server/         # HTTP API (Axum, 骨架)
├── cuda/
│   ├── moe_kernels.cu      # 核心内核 (13800+ 行)
│   ├── moe_mmvq_moe.cu     # MoE 专用 MMVQ 模板 (3300+ 行)
│   └── include/moe_cuda.h  # C FFI 头文件
├── tests/                  # 单元测试与集成测试
├── benchmark/              # nsys profile 对比报告
├── docs/                   # 代码库分析与优化路线
└── misc/                   # 实验与笔记
```

## 快速开始

```bash
# 编译（CUDA 可用）
cargo build --release

# 运行单元测试（需要 GPU）
cargo test --release -p moe --test cuda_test

# CLI 推理示例
./target/release/moe \
  -m /mnt/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf \
  -p "你好" --cache-capacity 128

# 性能测试
./target/release/moe \
  -m /mnt/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf \
  -p "明月何曾是两乡" --temp 0.7 --top-p 0.95 --min-p 0.01 \
  --seed 3407 -n 64 --cache-capacity 128
```

## 性能基准 (RTX 5060 Ti, 2026-07-20)

| 指标 | moe.rs | llama-cli | 差距 |
|------|:------:|:---------:|:----:|
| **Decode t/s** | **92.1** | ~111 | 17% |
| **Prompt t/s** | **128.2** | ~141 | 9% |
| IQ3_S gate+up µs/call | **25.7** | 40.1 | **快 1.56x** |
| IQ4_XS down µs/call | **19.3** | 24.0 | **快 1.24x** |
| attn q_b MMA µs/call | 206.4 | ~130 | 慢 1.59x |

## 环境变量（调试用）

| 变量 | 作用 |
|---|---|
| `MOE_FORCE_V{2,3,4,5,6,7,8,9,10,11,12}_GATE_UP=1` | gate+up 回退到对应版本 (v6=默认, v11=smem, v12=2warp) |
| `MOE_FORCE_2W_DOWN=1` | down 强制走 2-warp kernel（A/B 对比） |
| `MOE_FUSED_ATTN=0` | 关闭 fused q_a+kv_a attention kernel（默认开启） |
| `MOE_IQ3XXS_MMVQ_MMA=0` | IQ3XXS gate+up 关闭 MMA，回退 DP4A |
| `MOE_NO_GRAPH=1` | 跳过 CUDA Graph 捕获（nsys profiling 用） |
| `MOE_FFN_2W=1` | IQ3XXS 路径 gate+up 强制走 2-warp kernel |

## 依赖

- Rust 1.95+
- CUDA 12.x（已验证 12.9/13.3，架构 sm_120 / Blackwell）
- `nvcc`
- NVIDIA 驱动支持 `__dp4a` / `__shfl_xor_sync` / `mma.sync` / `ldmatrix`

## 参考

- `benchmark/profile_compare/REPORT.md`：nsys profile 与 llama-cli 的逐项对比。
- `docs/llama_cpp_codebase_analysis.md`：llama.cpp 代码结构梳理。
- `gpu流程图.md` / `gpu推理泳道图.md`：GPU 推理时序与阶段说明。
