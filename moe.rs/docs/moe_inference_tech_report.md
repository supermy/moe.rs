# moe.rs MoE 推理优化技术报告

> 整理时间：2026-07-21
> 主对标模型：GLM-4.7-Flash-UD-Q4_K_XL.gguf / GLM-4.7-Flash-UD-IQ3_XXS.gguf（47 层 DeepSeek2 架构 + MoE）
> 对标基线：`llama-cli` (Q4_K_L) ≈ 84.3 t/s，(IQ3_XXS) ≈ 109.9 t/s
> 当前状态：
>   - IQ3_XXS：v3 采样 + v6/v4 MoE FFN + 全 GPU + CUDA Graph，E2E ≈ 116.4 t/s（超 llama-cli）
>   - Q4_K_XL：4 层 MoE fallback CPU → CUDA Graph 不可用 → 51.5 t/s（待优化）

---

## 1. 推理全流程时间线

### 1.1 总览

```mermaid
flowchart TD
    START([程序启动]) --> INIT[① 初始化]
    INIT --> PF[② Prefill 一次]
    PF --> CAP[捕获 CUDA Graph]
    CAP --> DEC{③ Decode 循环}
    DEC --> EMBD[GPU embedding lookup]
    EMBD --> UPD[更新 graph 参数]
    UPD --> REL[Graph Launch + 47 层前向 + 采样]
    REL --> D2H[D2H 4B token id]
    D2H --> OUT[输出 token]
    OUT -->|未达 n_predict| EMBD
    OUT -->|完成| END([结束])
```

### 1.2 三阶段时间线（基于 nsys profile，单 token decode 约 9 ms）

| 阶段 | 内容 | 大致耗时 | 占比 | 关键文件 |
|---|---|---:|---:|---|
| **初始化（一次） | mmap GGUF / fit GPU 放置 / 缓冲区分配 / CUDA Graph 捕获 | 单次，约 1.5–3 s | - | [gpu.rs L421-L870](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L421-L870) |
| **Prefill** | prompt 全序列（≤ max_batch_size 分块） | 与 prompt 长度成正比（~140 t/s） | 一次性 | [gpu.rs L2758](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L2758) `forward_batch_gpu` |
| **Decode / token** | embedding + 47 层 forward + logits + 采样 | **~9 ms** | 100% | [gpu.rs L2689](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L2689) `forward_decode_gpu_sampled` |
| ├─ Attention（47 层） | MLA 投影 / RoPE / Flash Attention / o_proj | ~3.6 ms | ~40% | [gpu.rs forward_layer_gpu](file:///data/ai/moe.rs/crates/moe/src/gpu.rs) |
| ├─ MoE FFN（46 层） | route → top-k → gate+up+SiLU → down → weighted sum | ~3.5 ms | ~39% | [moe_mmvq_moe.cu](file:///data/ai/moe.rs/cuda/moe_mmvq_moe.cu) |
| ├─ Logits | output RMSNorm + 输出 matmul | ~1.1 ms | ~12% | [moe_kernels.cu](file:///data/ai/moe.rs/cuda/moe_kernels.cu) |
| └─ Norm / Copy / 采样 | 残差 + RMSNorm + D2H + CPU 采样 | ~0.8 ms | ~9% | [sampler.rs](file:///data/ai/moe.rs/crates/moe/src/sampler.rs) |

### 1.3 关键时间节点

- **T0**：用户启动 → 参数解析 → `Tokenizer::from_gguf` → `GpuModel::from_weights`（fit 决策、权重上 GPU、缓冲区分配）
- **T0 + ~2 s**：Prefill `forward_batch_gpu_from_tokens` 完成，输出 prompt 末尾 hidden
- **T0 + ~2 s**：`capture_decode_graph` 捕获 47 层 + norm + logits + GPU 采样到一张 CUDA Graph
- **T0 + ~2 s 起**：进入 decode loop，每个 token 走 `cudaGraphLaunch` 重放，单 token ~9 ms
- **每次 decode 内部**：update ~10 µs → launch+sync ~8.5 ms → D2H ~20 µs → CPU 采样 <100 µs

---

## 2. 关键技术瓶颈

### 2.1 瓶颈分布（基于 nsys profile，单 token decode）

```
┌─────────────────────────────────────────────────────────────────┐
│  Decode ~9 ms/token 的耗时拆分                                   │
├─────────────────────────────────────────────────────────────────┤
│ Attention (47 层)        ████████████████████  3.6 ms  (40%)   │
│ MoE FFN (46 层)          ██████████████████    3.5 ms  (39%)   │
│ Logits 输出层              ████                  1.1 ms  (12%)   │
│ Norm + 采样 + D2H         ██                    0.8 ms  ( 9%)   │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 MoE FFN 内部瓶颈分解

| 子项 | 单 call | 调用次数 | 总耗时 | 状态 |
|---|---:|---:|---:|---|
| **IQ3_XXS gate+up（MMA v4） | 122 µs | 360 | 44 ms/64 tok | 已优化到带宽极限 |
| **IQ3_XXS down (v2 P0-A 模板) | 66 µs | 300 | 19.8 ms | 已优化到带宽极限 |
| IQ3_S gate+up | 67 µs | 192 | - | 旧路径 |
| IQ4_NL gate+up (shexp/dense) | 24 µs | 396 | - | shexp/dense 路径 |
| attn q_b IQ4_XS (MMA 1w) | 348 µs | 46 | 16 ms | 第二大瓶颈 |

### 2.3 瓶颈本质

| 瓶颈 | 根因 | 数据 | 结论 |
|---|---|---|---|
| **MoE FFN 单 call 仍 120 µs** | IQ3_XXS DP4A 吞吐受限于显存带宽；理论下限 ~30 µs，实际 4× | v2/v3/v4/v5/v6 全部 119–128 µs | **已接近物理极限，单 kernel 改写不再有 2× 收益** |
| **调用次数 360 vs 125** | 异 dtype 层（gate=IQ3XXS, down=IQ4XS）退回旧 multi-launch | llama-cli 仅 ~125 calls | 跨 token / 跨层未 batch，每 token 一调用 |
| **attention q_b 1w 低效** | `n_rows % 64 == 0` 限制，单 warp 处理 | 46 × 348 µs = 16 ms | 第二大瓶颈 |
| **CPU 回退路径被捕获** | 旧 `cudaMemcpy`/`device_sync` 进 graph，replay 时空闲 ~15 ms | nsys: 全 GPU 路径需排除 CPU 回退层 | 已通过 fit 保证 47 层全 GPU |
| **D2H logits** | 151k 词表 ≈ 606 KB，PCIe 4.0 ~20 µs | 不到 1% | 不是瓶颈，但用 GPU 采样后可避免 |

### 2.4 已被验证非瓶颈的点

- **采样**：top-k/top-p/min-p/temp/dist 全部在 CPU 上 < 100 µs，对 9 ms/token 占比 < 1%，且能让 GPU 内完成 token 选择，无需 D2H 606KB
- **D2H logits**：通过 v3 GPU 采样 kernel 降为 4 字节传输
- **CPU↔GPU PCIe 往返**：47 层全 GPU 后无中途 H2D/D2H，仅首尾各一次

---

## 3. 推理全流程泳道图

```mermaid
sequenceDiagram
    actor U as 用户
    participant C as CPU Host
    participant P as PCIe 总线
    participant M as GPU 全局显存
    participant G as GPU 计算引擎

    %% ===== 初始化 =====
    U->>C: 启动 ./moe -m GLM-4.7-Flash-UD-IQ3_XXS.gguf
    C->>C: parse_args / 设置 n_gpu_layers=99, cache_capacity=128
    C->>C: Tokenizer::from_gguf + ModelWeights::load
    C->>C: GpuModel::from_weights (fit: dense + shared expert + routed expert)
    C->>P: 权重张量 offload（densen+shared+routed）
    P->>M: Q/IQ3_XXS/Q8_0 权重落显存
    C->>G: 创建 CUDA context / stream
    C->>M: 分配 KV Cache / compute buffer / logits buffer / token_id buf

    %% ===== Prefill =====
    U->>C: 输入 prompt
    C->>C: tokenizer.encode(prompt) + apply_chat_template
    C->>G: forward_batch_gpu (max_batch_size=128 分块)
    G->>M: 读取 embedding + 47 层权重
    G->>G: MLA + MoE FFN (MMQ/MMA + fattn-mma/tile)
    G->>M: 写 KV Cache + 最后一个 token 的 hidden
    Note over G: Prefill 结束后立即 capture_decode_graph

    %% ===== Decode =====
    loop 每生成一个 token
        C->>G: embedding lookup (token_id → x_next_buf)
        C->>G: graph_update(pos, cache_len, kv_dst_offset)
        G->>G: cudaGraphLaunch (47 层 + norm + logits + 采样)
        G->>M: 读取权重 + 追加 KV Cache
        G->>G: 单层 decode: RMSNorm→q_a/kv_a→RoPE→FlashAttention<br/>→o_proj→RMSNorm→topk→gate+up+SiLU→down
        G->>G: GPU 采样 (v3, top-4×10) → token_id_buf
        C->>M: D2H token_id (4 字节)
        C->>C: CPU fallback 采样链 (备用)
        C->>U: 输出 token
    end

    C->>G: free / sync
    G->>M: 释放显存
```

### 3.1 泳道职责

| 泳道 | 职责 |
|---|---|
| **CPU Host** | 参数解析、GGUF mmap、分词、chat template、构造 batch、fit 决策、CUDA Graph 捕获、（备用）CPU 采样、输出 token |
| **PCIe 总线** | 初始化权重 upload；decode 每 token 仅 D2H 4 字节 token id |
| **GPU 全局显存** | 驻留全部 47 层权重、KV Cache、激活/输出 buffer、token_id buf |
| **GPU 计算引擎** | 量化 matmul (MMQ/MMVQ)、Flash Attention、RoPE、RMSNorm、MoE 路由 + 专家计算、GPU 采样 |

### 3.2 三阶段差异

| 阶段 | batch | GPU 主路径 | CUDA Graph |
|---|---|---|---|
| **Init** | - | 后端初始化 + 显存分配 + 权重 upload | 捕获 |
| **Prefill** | `n_tokens=prompt_len`（分块 ≤128） | `MMQ/MMA` + `fattn-mma/tile` | 首次执行时捕获 |
| **Decode** | `n_tokens=1` | `MMVQ/DP4A` + `fattn-vec` + `mul_mat_vec_q_moe` + `sample_v3` | `cudaGraphLaunch` 重放 |

---

## 4. 推理流程图（细粒度）

### 4.1 整体流程

```mermaid
flowchart TD
    subgraph INIT ["① 初始化"]
        I1[GGUF mmap 加载<br/>GLM-4.7-Flash-UD-IQ3_XXS.gguf]
        I2[fit_gpu_layers:<br/>dense+shared 常驻 +<br/>routed expert 按 budget 上传<br/>cache_capacity=128 兜底]
        I3[分配 KV/激活/logits/token_id buffer<br/>捕获 CUDA Graph]
        I1 --> I2 --> I3
    end
    subgraph PF ["② Prefill（分块 ≤128 tokens）"]
        P1[tokenizer.encode + apply_chat_template]
        P2[forward_batch_gpu_from_tokens:<br/>GPU embedding lookup<br/>+ 47 层 batch forward<br/>+ 写 KV cache]
        P3[取得 last token hidden]
        P1 --> P2 --> P3
    end
    subgraph DEC ["③ Decode 循环（每个 token）"]
        D1[GPU embedding lookup]
        D2[graph_update(pos,cache_len,kv_dst_offset)]
        D3[cudaGraphLaunch: 47 层 + norm + logits + 采样]
        D4[D2H token_id 4 字节]
        D5[CPU fallback 采样<br/>top_k → top_p → min_p → temp → dist]
        D6[输出 token 到 stream]
        D1 --> D2 --> D3 --> D4 --> D5 --> D6
        D6 -.-> D1
    end
    INIT --> PF --> DEC
```

### 4.2 单层 Decode 前向（GLM-4.7 = DeepSeek2 MLA 架构）

```mermaid
flowchart LR
    A[输入 h_prev] --> AN[RMSNorm<br/>attn_norm_w]
    AN --> QA[q_a_proj MMVQ]
    QA --> QAN[q_a_norm]
    QAN --> QB[q_b_proj]
    QB --> SPLIT[split q_nope / q_pe]
    AN --> KVA[kv_a_proj MQA]
    KVA --> KVSP[split kv_cmpr / k_pe]
    SPLIT --> RPQ[RoPE q_pe]
    KVSP --> RPK[RoPE k_pe]
    KVSP --> KVAN[kv_a_norm]
    SPLIT --> WKB[wk_b 吸收<br/>q_nope_absorbed]
    RPQ --> QCAT[concat Q_cur]
    RPK --> KCAT[concat K_cur]
    KVAN --> VCUR[V_cur = kv_cmpr]
    QCAT & KCAT & VCUR --> FA[Flash Attention<br/>fattn-vec, ncols=1]
    FA -> VB[V_b 解压]
    VB -> QO[o_proj]
    QO --> RES1[+ 残差]
    RES1 --> FN[ffn_norm]
    FN --> TYP{层类型}
    TYP -->|Dense L0| DU[gate+up+down<br/>MMVQ/MMQ]
    TYP -->|MoE L1-46| GI[gate_inp MMVQ]
    GI --> TK[topk_moe_cuda<br/>sigmoid+topk+wnorm]
    TK --> GU[mul_mat_vec_q_moe fused<br/>gate+up → SiLU → down]
    GU --> WS[weighted sum + shared]
    DU --> RES2[+ 残差]
    WS --> RES2
    RES2 --> HOUT[h_next]
```

### 4.3 关键算子文件映射

| 算子 | 实现 | 文件 |
|---|---|---|
| RMSNorm | `moe_cuda_rms_norm_nosync` / `add_rmsnorm_nosync` / `copy_rmsnorm_nosync` | [moe_kernels.cu](file:///data/ai/moe.rs/cuda/moe_kernels.cu) |
| RoPE | `moe_cuda_rope_norm_nosync` / `_multi_head` / `_batch` | [moe_kernels.cu](file:///data/ai/moe.rs/cuda/moe_kernels.cu) |
| Flash Attention | 自研 fattn-vec（decode, ncols=1） / fattn-mma（prefill） | [moe_kernels.cu](file:///data/ai/moe.rs/cuda/moe_kernels.cu) |
| MoE top-k | `moe_cuda_fused_route_topk_nosync`（sigmoid+topk+weight_norm 单 kernel） | [moe_kernels.cu](file:///data/ai/moe.rs/cuda/moe_kernels.cu) |
| MoE gate+up+SiLU fused | `moe_cuda_mmvq_moe_fused_gate_up_silu_*`（v4/v6/2w） | [moe_mmvq_moe.cu](file:///data/ai/moe.rs/cuda/moe_mmvq_moe.cu) |
| MoE down | `mmvq_moe_down_*`（P0-A 模板/v3） | [moe_mmvq_moe.cu](file:///data/ai/moe.rs/cuda/moe_mmvq_moe.cu) |
| 量化 matmul | `mul_mat_q`（Q4K/Q5K/Q6K/Q8_0/DP4A dispatch） | [moe_kernels.cu](file:///data/ai/moe.rs/cuda/moe_kernels.cu) |
| GPU 采样 | `moe_cuda_sample_token_v2`（v3: top-4×10 iter） | [moe_kernels.cu L14222](file:///data/ai/moe.rs/cuda/moe_kernels.cu#L14222) |

---

## 5. 全 GPU 推理 + 显存不足的技术方案

### 5.1 fit 机制（核心思路：先算账 → 砍 context → 砍层数）

参照 [llama.cpp `common/fit.cpp`](file:///data/ai/llama.cpp/common/fit.cpp)，在 `GpuModel::from_weights` 中实现：

```mermaid
flowchart TD
    A[显存预算 = 权重 + KV cache + buffer + 32MB 开销]
    B{可用显存 - fit_target ≥ 估算?}
    A --> B
    B -->|是| DONE1[直接加载, 不调整]
    B -->|否| C{用户设置了 -c?}
    C -->|否| CUT_CTX[缩 context<br/>下限 n_ctx_min<br/>仍不够?]
    C -->|是| SKIP[跳过, 进入 Phase 3]
    CUT_CTX --> P3[Phase 3 上传 routed 专家]
    SKIP --> P3
    P3 --> MOE{MoE 模型?}
    MOE -->|是| MOE_D[dense 全留 GPU<br/>routed expert overflow → CPU]
    MOE -->|否| DENSE[从后往前卸层<br/>-ngl]
```

**关键代码**：[gpu.rs L421-L870](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L421-L870)

### 5.2 三阶段权重放置（fit）

| Phase | 内容 | 决策依据 |
|---|---|---|
| Phase 1 | attention 权重 + norm 权重全量上传 | 计算强度高，必须 GPU |
| Phase 2 | dense FFN（L0）+ shared expert 上传 | 必须且可常驻 |
| Phase 3 | routed experts (64 个，按层从后往前) | 显存够全放；不够则该层 fallback CPU |

### 5.3 显存不足时的 4 个层级降级方案

| 层级 | 手段 | 文件 / 环境变量 | 代价 / 收益 |
|---|---|---|---|
| L0 | 自动缩减 `cache_capacity`（默认 128，可手动） | [gpu.rs L435](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L435) `cache_capacity=0` 时启用 | 节省 `bytes/token × Δctx`；下限 `n_ctx_min` |
| L1 | CPU 异构：routed expert 落 CPU | [gpu.rs L760-L840](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L760-L840) Phase 3 | 节省 ~3 GB/层；代价 H2D 每 token ~ ms 级 |
| L2 | CUDA Graph + GPU 采样，消除 CPU 回退路径被捕获 | [gpu.rs L2312](file:///data/ai.rs/crates/moe/src/gpu.rs#L2312) `capture_decode_graph` | 避免 ~15 ms/token 的 CPU sync |
| L3 | `MOE_IQ3XXS_EXPAND_MMQ=1` 预展开（显存充足时反过来用） | [gpu.rs L844](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L844) | 加速 decode；但 2.94× 显存膨胀 |

### 5.4 KV Cache 与 D2H 优化

- **GPU resident**：所有 47 层的 KV cache 全部预分配在 GPU（`cache_capacity * row_width * 4 * n_layers` 字节），不需要每 token 进行 H2D/D2H。
- **CUDA Graph 内**：v3 采样 kernel 把采样结果写入 4 字节 `token_id_buf`，replay 后只 D2H 这 4 字节，替代原来的 606KB logits 传输。
- **CPU 兜底采样**：保留 `top_k → top_p → min_p → temp → dist` 链（[sampler.rs](file:///data/ai/moe.rs/crates/moe/src/sampler.rs)），在 GPU sampler 未启用时使用。

### 5.5 防止 OOM 的硬约束

> 来自 `AGENTS.md`：`moe_cli` 必须使用 `--cache-capacity`（默认 128）以防初始化 OOM（CUDA error 2）。

```bash
# 16GB 显存跑 IQ3_XXS 推荐配置
./target/release/moe \
  -m /mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf \
  -p "明月何曾是两乡" \
  --temp 0.7 --top-p 0.95 --min-p 0.01 --seed 3407 \
  --cache-capacity 128
```

---

## 6. MoE 推理优化进展（P0 → P5）

### 6.1 阶段时间线

| 阶段 | 关键变更 | 性能 | 状态 |
|---|---|---:|---|
| **P0-A** | MoE down 用 `mul_mat_vec_q_moe` 模板，消除 atomic | 39 → **56.2 t/s** (+44%) | 落地 |
| **P0-B** | gate+up 用 fused DP4A kernel，结合 v4 1w | 同等水平 | 落地 |
| **P1** | `mul_mat_q` 统一 matmul API + dtype dispatch | API 统一 | 落地 |
| **P1-C (v4)** | 1 row/block、无 smem | 119.7 µs/call | 默认路径 |
| **P1-D (v5)** | 2 row/block + smem + `cp.async` 预取 | 123.2 µs（略慢于 v4） | 未默认启用 |
| **P2** | CUDA Graph capture/replay（+ v3 GPU 采样） | no_graph 1.35–1.38× 加速 | 落地 |
| **P3.3 (v6)** | grid-y expert / 1-warp-block 布局 | 119.5 µs/call, **E2E 71.4 t/s** | IQ3XXS gate+up 默认路径 |
| **P5** | `add_rmsnorm` / `copy_rmsnorm` 融合 | 减少 launch，E2E 微增 | 落地 |
| **Sample v3** | top-4 per iter × 10 轮，bit-exact 对齐 v1 | 109.6 → **116.4 t/s** | 默认路径 |

### 6.2 已完成 v3 采样 kernel 的关键设计

- **算法**：top-4 per iteration × 10 轮 → 最终 top-40，bit-exact 对齐 v1
- **共享内存**：`val_buf[threads*4] + idx_buf[threads*4] + topk_idx[k] + topk_val[k]` ≈ 34 KB，< 48 KB 默认 smem
- **tie-breaking**：local scan 用 `>`（strict），merge 用 `>=`，保证与 v1 一致
- **fallback**：`MOE_FORCE_V1_SAMPLE=1` 切换 v1；`MOE_FORCE_V2_SAMPLE=1` 切换 v2（已知 bug，输出 collapse）
- 文件：[moe_kernels.cu L14222](file:///data/ai/moe.rs/cuda/moe_kernels.cu#L14222)

### 6.3 KQV 路径对比

| 版本 | 算法 | 单 call | E2E 影响 | 状态 |
|---|---|---:|---:|---|
| v1 | 单 head per warp + `__shfl_down_sync` reduce | 105 µs | 109.6 t/s | fallback |
| v2 | 4 warps / row + cross-warp smem reduce | 168 µs | 退化 | 已弃用（同步开销抵消收益） |
| **v3** | 1 warp/row + 4 rows/block + x smem cache | 64 µs | 116.4 t/s (+1.7×) | 默认路径，bit-exact |
| 解码 (batch=1) | 单 head kernel `dot_q8_0_q8_0_multi_head` | 12 µs | 与 dispatch 无关 | 始终使用 |

### 6.4 MoE down kernel 对比

| 版本 | 模板 | 单 call | 备注 |
|---|---|---:|---|
| v1 | 旧 multi-launch，atomicAdd | 82.5 µs | fallback |
| P0-A / v3 模板 | 1-warp, 写回 [top_k, n_rows] | 63–66 µs | 默认 |
| 2W | 2-warp + cross-warp smem | 67 µs | opt-in（同步开销与 P0-A 相当） |

### 6.5 已知遗留问题

| 问题 | 现象 | 下一步 |
|---|---|---|
| MoE 调用次数 360 ≠ 125 | 异 dtype 层（gate=IQ3XXS, down=IQ4XS）走旧 multi-launch | 让异 dtype 层也走 P0 模板 |
| 单 call 仍 120 µs | 接近带宽墙 30 µs × 4 | 评估 TMA `cp.async.bulk 16B` |
| attn q_b 1w 348 µs | 46 × 348 µs = 16 ms | 修复 1w fallback，强制 4w + mask |
| glm47rs 完整 E2E 未验证 | build.rs CUDA 路径硬编码 CUDA-13.3 | 决定是否冻结该项目，把精力放回 moe.rs |

---

## 7. 技术总结

### 7.1 三条技术路线对比

| 项目 | 技术路线 | E2E (t/s) | 状态 |
|---|---|---:|---|
| **glm47 (llama-cli)** | C++ `llama_decode` + ggml-cuda + FA + CUDA Graph | **109.9** | 基线 |
| **moe.rs / moe_cli** | Rust + 自研 CUDA kernel + 手动调度 + CUDA Graph + v3 采样 | **116.4** | **生产路径** |
| **glm47rs** | Rust + ggml FFI（静态库），尝试复用 llama.cpp kernel | 未验证 | 实验性，建议冻结 |

### 7.2 关键技术映射（moe.rs 实现）

| 类别 | 措施 | 对应文件 |
|---|---|---|
| 模型加载 | GGUF `mmap` + `fit` 三阶段权重放置 | [gpu.rs](file:///data/ai/moe.rs/crates/moe/src/gpu.rs), [model.rs](file:///data/ai/moe.rs/crates/moe/src/model.rs) |
| 量化 | IQ3_XXS / Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS，全程量化推理 | [dequant.rs](file:///data/ai/moe.rs/crates/moe/src/dequant.rs), [iq_tables.rs](file:///data/ai/rs/crates/moe/src/iq_tables.rs) |
| GPU 矩阵乘 | DP4A + MMA（v4/v6）+ 融合 gate+up+SiLU+down | [moe_kernels.cu](file:///data/ai/moe.rs/cuda/moe_kernels.cu), [moe_mmvq_moe.cu](file:///data/ai/moe.rs/cuda/moe_mmvq_moe.cu) |
| 注意力 | MLA + Flash Attention（vec/mma/tile） | [gpu.rs forward_layer_gpu](file:///data/ai/moe.rs/crates/moe/src/gpu.rs) |
| MoE 路由 | fused route+topk+weight_norm | [moe_kernels.cu](file:///data/ai/moe.rs/cuda/moe_kernels.cu) |
| MoE FFN | fused gate+up+SiLU→down (P0-A/v6) | [moe_mmvq_moe.cu](file:///data/ai/moe.rs/cuda/moe_mmvq_moe.cu) |
| 采样 | GPU v3 kernel（top-4×10），bit-exact 对齐 v1 | [moe_kernels.cu L14222](file:///data/ai/moe.rs/cuda/moe_kernels.cu#L14222) |
| KV Cache | 全 GPU resident，D2H 仅 4B token id | [gpu.rs](file:///data/ai/moe.rs/crates/moe/src/gpu.rs) |
| CUDA Graph | 47 层 + norm + logits + 采样 全部捕获 | [gpu.rs L2312](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L2312) |
| 显存 fit | 三阶段放置 + `--cache-capacity` 兜底 | [gpu.rs L421-L870](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L421-L870) |
| CPU 兜底 | 异构：routed experts/小层 fallback CPU | [cpu.rs](file:///data/ai/moe.rs/crates/moe/src/cpu.rs) |

### 7.3 长期路线

- **优化 KQV v3 已达 116.4 t/s，超过 llama-cli**：通过 GPU 采样 + 减少调用次数达成
- **进一步优化方向**：
  - TMA `cp.async.bulk 16B` → 120 µs → 80–90 µs
  - 异 dtype 层走 P0 模板 → 360 → ~200 calls
  - 修复 attn q_b 1w fallback → +3-5% E2E
  - 长 ctx：实时 KV 复用 + 磁盘 KV 检查点
- **目标**：decode 吞吐 ≥ 100 t/s 已达成，继续追求更高稳定性和长上下文支持

---

## 8. Q4_K_XL 的 fit 与全 GPU 推理现状

### 8.1 Q4_K_XL 的 fit 行为（实测，2026-07-21）

Q4_K_XL 是**异 dtype 模型**，权重布局与 IQ3_XXS 不同：

| 层 | 权重 dtype |
|---|---|
| Attention (L0-L46) | 全部 GPU（47/47） |
| L5/L9/L25/L7 等部分 MoE 层 | gate=Q4K, up=Q4K, **down=Q5K**（混合 dtype） |
| 其余 MoE 层 | gate=Q4K, up=Q4K, down=Q4K |
| **L1–L4** | **MoE 专家 fallback CPU**（4 层未上 GPU） |
| 共享专家 | 全 GPU |

**实测 fit 输出**：
```
[moe] fit: L25 MoE 专家常驻 GPU (364.9 MB), 累计 9.1 GB | gate=Q4K up=Q4K down=Q5K
[moe] fit: 显存不足，无法上传 L4 MoE 专家 (364.9 MB), 剩余预算 71.8 MB
[moe] fit: 显存不足，无法上传 L3 MoE 专家 (364.9 MB), 剩余预算 71.8 MB
[moe] fit: 显存不足，无法上传 L2 MoE 专家 (339.7 MB), 剩余预算 71.8 MB
[moe] fit: 显存不足，无法上传 L1 MoE 专家 (364.9 MB), 剩余预算 71.8 MB
[moe] fit: GPU attention 层数 47/47, MoE 专家常驻 42/46 层, 显存使用 16.1 GB
```

**结论**：
- Q4_K_XL 在 16 GB 上只能放 42/46 个 MoE 层，**剩 4 层走 CPU**。
- 由于 `capture_decode_graph` 要求 `n_gpu_layers == n_layers`（见 [gpu.rs L2325](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L2325)），**Q4_K_XL 落到非 graph 路径**，每 token 多 ~15 ms 的 launch 开销。

### 8.2 Q4_K_XL 上 moe.rs vs llama-cli "明月何曾是两乡" 输出对比

| 维度 | llama-cli (Q4_K_XL, n=64) | moe.rs (Q4_K_XL, n=64) |
|---|---|---|
| Prompt t/s | 139.5 | 61.0 |
| Generation t/s | **84.3** | **51.5**（CPU 4 层 fallback + 无 graph） |
| 第 1 个 token | （应用 chat template：gMASK+sop+user+content+assistant+think） | **未应用 chat template**：第 1 个 token = 271（` `） |
| 输出 | `1. **分析用户输入：**<br>   * 输入："明月何曾是两乡"（明月何曾是两个地方？）<br>   * 来源：...` | `朗诵视频<nl>《"何曾是两乡"：跨越时空的共情与共鸣》（注：此为针对该视频的深度解读与情感引导，`…`） |
| 一致性 | 与训练 chat template 对齐 | **不一致**：模型把 prompt 当作 raw text 续写 |

**根因**：`moe_cli/src/main.rs` 中 `-p` 分支调用 `tokenizer.encode(p, false, true)`，**未应用 GLM-4.7 chat template**（缺 `gMASK`+`sop`+`user`+content+`assistant`+`<|think|>` 前缀），导致输出语义漂移。下一步需要实现 `apply_chat_template`，使 token 序列对齐 `[154822, 154824, 154827, <content>, 154828, 154841]`（即 [GLM_PROMPT_TOKENS](file:///data/ai/moe.rs/crates/moe_cli/src/main.rs#L78)）。

### 8.3 Q4_K_XL 上的瓶颈重定位

| 瓶颈 | 原因 | 影响 |
|---|---|---|
| **CUDA Graph 不可用** | 4 层 MoE fallback CPU，`capture_decode_graph` 拒绝捕获 | +15 ms/token 的 launch 开销，**E2E 从 116 → 51 t/s 退化** |
| **attn q_b 1w fallback** | `n_rows % 16 == 0` 时退回 1w | 46 × 348 µs = 16 ms，第二大瓶颈 |
| **MoE 调用 360** | 异 dtype 层（down=Q5K）走旧 multi-launch | 比统一 P0 模板多 ~200 次调用 |

### 8.4 IQ3_XXS 与 Q4_KL 的 fit 差异

| 维度 | IQ3_XXS | Q4_KL |
|---|---|---|
| 总参数 | 较小 | 较大（Q4_K/Q5_K 体积大于 IQ3_XXS） |
| GPU 上 attn 层 | 47/47 | 47/47 |
| GPU 上 MoE 层 | 全部 | **42/46** |
| CUDA Graph | ✅ 捕获 | ❌ 不可捕获 |
| 主路径 | graph replay，~9 ms/token | 非 graph，~19 ms/token |
| E2E t/s | 116.4 | 51.5 |

**结论**：Q4_KL 单层更大，16 GB 装不下全部，是 fit 触发 CPU fallback → graph 失败的主因。要恢复 Graph，需进一步减小 `--cache-capacity` 或部分权重回退 CPU 但不让 graph 检测到（即每层权重必须全部在 GPU）。

---

## 9. TMA `cp.async.bulk` 实现细节

### 9.1 已有 TMA 实现位置

| 位置 | 文件 | 用途 |
|---|---|---|
| MoE FFN gate+up v5 kernel | [moe_mmvq_moe.cu:2472](file:///data/ai/moe.rs/cuda/moe_mmvq_moe.cu#L2472) `moe_cuda_fused_gate_up_silu_moe_v5_iq3xxs_kernel` | 4 字节粒度 `__pipeline_memcpy_async` 预取 Q8_1，8 warp 协作加载，单次 16B/thread |
| MoE down MMQ kernel (P4+P5) | [moe_kernels.cu:12802](file:///data/ai/moe.rs/cuda/moe_kernels.cu#L12802) `moe_cuda_dot_iq_q8_1_kernel_mmq` | **cp.async 双缓冲**：16 行权重分成 2 个 half，先 issue 2 个 cp.async，再 wait+compute 半边，重叠 half1 加载与 half0 计算 |
| 单 token IQ3_XXS MMA（decode） | [moe_kernels.cu:1283](file:///data/ai/moe.rs/cuda/moe_kernels.cu#L1283) `launch_dot_iq3xxs_q8_1_mma` | mma.sync.aligned 指令的预取路径 |
| MoE FFN 嵌入 TMA | [moe_mmvq_moe.cu:2250](file:///data/ai/moe.rs/cuda/moe_mmvq_moe.cu#L2250) | IQ3_XXS block=98B 不 16B 对齐，无法用 `cp.async.cg 16B`，退化为 4 字节粒度 |

### 9.2 TMA 双缓冲设计

`moe_cuda_dot_iq_q8_1_kernel_mmq`（[moe_kernels.cu:12795](file:///data/ai/moe.rs/cuda/moe_kernels.cu#L12795)）的关键设计：

```c
// 16 行权重 → 切 2 个 half (rows 0-7, rows 8-15), 每半 global 中连续
__pipeline_memcpy_async(dst + i, src + i, 16); __pipeline_commit();   // half 0
__pipeline_memcpy_async(dst2 + i, src2 + i, 16); __pipeline_commit();  // half 1
__pipeline_wait_prior(1); __syncthreads();                            // 仅等 half 0
// compute half 0（half 1 在后台继续 load）
...
__pipeline_wait_prior(0); __syncthreads();                            // 等 half 1
// compute half 1
...
```

- **收益**：把 16 行权重的 2× 数据搬运与计算重叠 → 隐藏 ~100 µs 的 gmem latency 中的 ~50%
- **限制**：IQ3_XXS block=98B 不 16B 对齐，必须用 4 字节 `__pipeline_memcpy_async`，浪费部分带宽
- **未启用**：当前 IQ3_XXS 默认走 `moe_cuda_mmvq_moe_fused_gate_up_silu_mma`（v4/v6），v5 仍是 opt-in（`MOE_FFN_2W=1`），需要 nsys 验证收益后再决定是否默认

### 9.3 后续 TMA 方向

| 方向 | 预期收益 | 文件 |
|---|---:|---|
| `cp.async.bulk 16B`（替代 4 字节 cp.async） | 120 µs → 80–90 µs | [moe_mmvq_moe.cu:2251](file:///data/ai/moe.rs/cuda/moe_mmvq_moe.cu#L2251) |
| `cp.async.bulk.tensor` (TMA, sm_90+) | 进一步提升带宽利用率 | 待评估（需 sm_90+ 架构） |
| IQ4_XS / Q4_K / Q5_K 已 16B 对齐 | 已可用 cp.async.bulk | [moe_kernels.cu:1283](file:///data/ai/moe.rs/cuda/moe_kernels.cu#L1283) |

---

## 10. MoE 调用次数 360 → 200 优化路径

### 10.1 当前 360 calls 来源

| 调用类型 | 次数 | 单 call | 总耗时 | 现状 |
|---|---:|---:|---:|---|
| IQ3_XXS gate+up（MMA v4，每层 1×token） | 360 | 122 µs | 44 ms/64 tok | 默认路径 |
| llama-cli 同类型 fused GLU | 125 | 9–38 µs | <5 ms/64 tok | 14× 快 |

**对比结论**：
- llama-cli 仅 125 次（每个 token 1 次），moe.rs 360 次 = **2.88× 多**
- 因为：moe.rs 仍按 *layer × token* 各发一个 gate+up kernel（per-expert loop），未跨层/跨 token 批量
- 真正的瓶颈是 **5/6 是异 dtype 层**（gate=IQ3XXS, down=IQ4XS）——这部分**回退到旧 multi-launch**，导致:
  - 不能走 `moe_cuda_mmvq_moe_fused_gate_up_silu_*` 单 kernel 融合路径
  - 每个 expert 一个 kernel launch，每层 top_k（=6）个专家发 6 次（或更多）

### 10.2 优化路径：让异 dtype 层走 P0 模板

```mermaid
flowchart LR
    A[当前: 360 calls] --> B{层 dtype?}
    B -->|同 dtype IQ3_XXS| C[moe_cuda_mmvq_moe_fused_gate_up_silu_mma<br/>v4/v6: 1 call / 层 / token]
    B -->|异 dtype<br/>gate=IQ3_XXS, down=IQ4_XS| D[旧 multi-launch<br/>top_k × calls / 层 / token]
    D -.->|改造| E[扩展 P0 模板支持异 dtype<br/>1 call / 层 / token]
    C --> F[~200 calls total]
    E --> F
```

**具体改造点**：
1. 在 [moe_mmvq_moe.cu](file:///data/ai/moe.rs/cuda/moe_mmvq_moe.cu) 中扩展 `moe_cuda_mmvq_moe_fused_gate_up_silu_*` 接受 `gate_dtype` 与 `down_dtype` 两个不同 dtype 参数（或新增 fused_hetero 模板）
2. 在 [gpu.rs `moe_forward_hybrid`](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L1798) 中检测到异 dtype 层时，调用 fused_hetero 而非走旧的 multi-launch
3. 预期：360 → ~200 calls，节省 ~7 ms/token（2 µs × 160 calls = 320 µs/layer × 0.5 ≈ 7 ms/64 tok）

### 10.3 性能影响估算

| 改造项 | 当前 | 目标 | 节省 |
|---|---:|---:|---:|
| MoE FFN 单 call (异 dtype) | 122–150 µs（含 Q5K 慢路径） | 90–110 µs | ~30 µs/call |
| 总调用次数 | 360 | ~200 | 160 次 |
| MoE FFN 总耗时 (64 tok) | 44 ms | ~20–25 ms | ~20 ms |
| E2E t/s | 116.4 | ~130+ | +10% |

---

## 11. 修复 attn q_b 1w fallback

### 11.1 现象与根因

[launch_matmul_batch_with_fallback (gpu.rs:3093)](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L3093) 中：

```rust
if batch == 1 {
    // P3.8: batch==1 时不要走 MMA 8 col tile 路径 (5/8 浪费)
    gw.launch_kernel_warp_dp4a(x_tmp, y_tmp, x_q8_scratch_single)
}
if batch > 1 && gw.n_rows().is_multiple_of(16) && y_stride.is_multiple_of(16) {
    // MMA 8 col tile (Q8_0/Q4_K/Q5_K/IQ4_XS/IQ3_S)
    // IQ3_XXS 已禁用 MMA（权重布局为展开后 MMQ）
}
```

**问题**：
- IQ4_XS / IQ3_XXS MMA kernel 在 `n_rows % 16 != 0` 时退回 1-warp 处理
- 当 `n_rows=2048`（Q4_KL attn q_b，16 倍数）实际看到 IQ4_XS MMA **348 µs/call**（1w 退化），而 MMVQ DP4A 仅 100 µs/call
- 因为 MMA 的 8 列 tile 在 `n_cols=1` 时只用 1/8，**5/8 SM 浪费**
- 46 个 attn_q_b 调用 × 348 µs = **16 ms**（第二大瓶颈）

### 11.2 修复方案

| 方案 | 修改点 | 预期 |
|---|---|---:|
| A. 放宽 `n_rows % 16 == 0` 到 `n_rows % 4 == 0` | [gpu.rs:3124](file:///data/ai/moe.rs/crates/moe/src/gpu.rs#L3124) | 让 4w + mask 路径生效 |
| B. `attn_q_b` 不走 MMA，强制走 4-warp DP4A | 在 `gpu_matmul_q` 内部 dispatch 时为 attn 路径加 `batch_qb=true` 分支 | 单 call 348 → ~100 µs |
| C. 修复 1w fallback，强制 4w + mask | 在 IQ4_XS MMA kernel 中 `n_rows % 4 == 0` 时用 4 warp，最后 mask 不满 row | +3–5% E2E |

### 11.3 修复后预期

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| attn_q_b (IQ4_XS MMA 1w) | 348 µs | < 100 µs |
| attn_q_b 总耗时 (46 calls) | 16 ms | ~5 ms |
| E2E t/s | 116.4 | +3–5% |

### 11.4 后续优化

- 对 Q4_KL，CUDA Graph 不可用是首要问题：4 层 CPU fallback 必须先解决（缩小 cache_capacity 或调整 fit 策略），否则单 token 多 ~15 ms，远高于 attn 1w 修复的 3-5% 收益。
- 修复后，下一步是 TMA + 异 dtype P0 模板（§10.2），可继续将 E2E 推到 ~130+ t/s。
