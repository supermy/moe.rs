# moe.rs

`moe.rs` 是面向 **GLM-4.7-Flash-UD-IQ3_XXS / Q4_K** 等 MoE 量化模型的小型 Rust 推理引擎，目标是在消费级 NVIDIA GPU 上达到与 `llama-cli` 同等的吞吐与精度。

## 设计目标

- **全量 GPU 图推理**：decode 路径通过 CUDA Graph 消除 kernel launch 开销。
- **mmap 模型加载**：不急于复制完整 GGUF，权重通过 `mmap` 按需驻留后 offload 到 GPU。
- **精度对标 `llama-cli`**：逐层与 `llama.cpp` CPU/GPU 参考实现做单元测试对齐。
- **长会话实用**：实时 KV 复用 + 磁盘 KV 检查点，降低本地 Agent 会话的显存压力。

## 项目结构

```
moe.rs/
├── moe.rs                  # 模型加载、分词器、CPU 参考、CUDA 图调度、会话、磁盘缓存
├── moe_cli.rs              # 命令行、交互式 REPL
├── moe_server.rs           # OpenAI/Anthropic 兼容 HTTP API、流式、工具调用、磁盘 KV 策略
├── moe_cuda.rs             # CUDA 运行时和 kernel 包装器
├── cuda/                   # 计算内核（nvcc 编译）
│   ├── moe_mmvq_moe.cu     # MoE 专用 MMVQ (gate+up / down) 融合 kernel
│   ├── *.cu                # 其他量化/注意力/归一化 kernel
│   └── include/moe_cuda.h  # C FFI 头
├── crates/                 # Rust workspace
│   ├── moe/                # 推理逻辑 + CPU 参考 + 测试
│   ├── moe_cuda/           # CUDA FFI + Rust 封装
│   └── ...
├── tests/                  # 单元测试与实时集成测试
├── benchmark/              # 性能对比与 profile 报告
├── docs/                   # 代码库分析、优化路线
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
```

## 关键优化路线

详见 `docs/optimization_roadmap.md` 与 `CHANGELOG.md`。

当前重点：

1. **减少 MoE FFN kernel 调用次数**：通过 P0 模板支持异 dtype 融合，避免碎路径。
2. **提升单 call 带宽效率**：v6 grid-y expert / 1-warp-block 布局提升 occupancy；2-warp 协作 kernel 作为 A/B 选项。
3. **KV Cache 管理**：从 CPU buffer 迁移到 GPU buffer，减少 D2H/H2D 往返。
4. **TMA / cp.async.bulk**：当 2W kernel 触及带宽墙时，用异步拷贝进一步降低 weight read 延迟。

## 环境变量（调试用）

| 变量 | 作用 |
|---|---|
| `MOE_FORCE_P0A_DOWN=1` | down 强制走 P0-A 1-warp 模板（当前默认） |
| `MOE_FORCE_V{2,3,4,5,6,7,8}_GATE_UP=1` | gate+up 回退到对应旧版本（v6 = grid-y expert / 1-warp-block） |
| `MOE_FORCE_2W_DOWN=1` | down 强制走 2-warp kernel（默认关闭，用于 A/B） |
| `MOE_FORCE_2W_GATE_UP=1` | gate+up 强制走 2-warp kernel（P0 模板路径，默认关闭） |
| `MOE_FFN_2W=1` | 全 IQ3XXS 路径 gate+up 强制走 2-warp kernel（默认关闭） |
| `MOE_IQ3XXS_MMVQ_MMA=0` | 全 IQ3XXS 路径 gate+up 关闭 MMA，回退 DP4A/MM Q |
| `MOE_FORCE_V11_GATE_UP=1` | **NEW** gate+up 走 v11 实验路径 (experts走block.y + smem Q8_1, 2 rows/block) |
| `MOE_FUSED_ATTN=1` | **NEW** 启用 fused q_a+kv_a attention kernel (默认开启, =0 回退原始路径) |

## 依赖

- Rust 1.78+
- CUDA 12.x（已验证 12.9，架构 sm_120 / Blackwell）
- `nvcc`
- NVIDIA 驱动支持 `__shfl_xor_sync` / DP4A / cp.async

## 参考

- `benchmark/profile_compare/REPORT.md`：nsys profile 与 llama-cli 的逐项对比。
- `docs/llama_cpp_codebase_analysis.md`：llama.cpp 代码结构梳理。
- `gpu流程图.md` / `gpu推理泳道图.md`：GPU 推理时序与阶段说明。
