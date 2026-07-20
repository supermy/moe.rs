# moe.rs 变更日志

> 记录 moe.rs 推理引擎针对 GLM-4.7-Flash-UD-IQ3_XXS/Q4_K 等模型的 CUDA 优化关键节点。

## [Unreleased] — MoE FFN 调用次数 + 单 call 带宽效率

### Fixed
- **2W MoE kernel 全局 expert_idx 偏移 bug**
  - 文件：`cuda/moe_mmvq_moe.cu`
  - 问题：当 `n_experts > 4` 时，`grid.y > 1`，kernel 误用 `threadIdx.y / nwarps_per_expert` 作为 expert 索引，导致多个 grid.y block 读写同一 expert 输出位置。
  - 修复：改为 `blockIdx.y * n_experts_per_block + threadIdx.y / nwarps_per_expert`，同步修复 down + gate+up 两个 2W kernel 的 vy 偏移与 dst 写回。
  - 影响：当前 GLM-4.7-Flash `top_k=4` 不触发，但 `top_k=6/8` 生产路径必须修复。

### Changed
- **Down kernel 默认路径保持 P0-A 1-warp 模板，2W 改为 opt-in**
  - 文件：`crates/moe_cuda/src/lib.rs::mmvq_moe_down_qw`
  - E2E nsys 实测 2W 总 GPU time 与 P0-A 相当（~184-185 ms），cross-warp shared memory 同步开销抵消了线程利用率收益。
  - 默认保持 P0-A 模板；`MOE_FORCE_2W_DOWN=1` 启用 2W kernel 用于 A/B 对比。
  - 保留 `MOE_FORCE_P0A_DOWN=1` 强制回退 P0-A（当前已是默认）。
  - 2W 全局 `expert_idx` 偏移 bug 已修复，支持 `top_k=6/8`。

- **IQ3_XXS gate+up 默认路径保持 MMA(v4)，2W 改为 opt-in**
  - 文件：`crates/moe_cuda/src/lib.rs::mmvq_moe_fused_gate_up_silu_qw`、`crates/moe/src/gpu.rs`
  - 全 IQ3_XXS 路径默认走 MMA(v4)（`MOE_IQ3XXS_MMVQ_MMA` 默认开启）。
  - P0 模板路径默认走 v4/v8 1-warp；`MOE_FORCE_2W_GATE_UP=1` 启用 2W kernel 用于 A/B 对比。
  - 原 v2/v3/v4/v5/v7/v8 仍可通过 `MOE_FORCE_V{2,3,4,5,7,8}_GATE_UP=1` 回退。

### Added
- **2W IQ3_XXS gate+up kernel 完整接入**
  - `cuda/include/moe_cuda.h`：新增 `moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3xxs` 接口声明。
  - `cuda/moe_mmvq_moe.cu`：新增 host wrapper，复用 `moe_cuda_fused_gate_up_silu_moe_2w_kernel` 模板（模板内 IQ3_XXS 分支已存在）。
  - `crates/moe_cuda/src/lib.rs`：新增 FFI 声明 + Rust wrapper `mmvq_moe_fused_gate_up_silu_2w_iq3xxs`。
  - `crates/moe/tests/cuda_test.rs`：新增 `test_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3xxs` 单元测试。

### Validation
- 容器 `ds4rs-dev` 内 `cargo build --release --offline -p moe_cuda -p moe` 编译成功（5 个预存 unused 警告）。
- cuda_test 关键测试通过：
  - `test_cuda_mmvq_moe_2w_iq4xs_matches_cpu`
  - `test_cuda_mmvq_moe_down_shexp_iq4xs_matches_cpu`（默认 2W 路径）
  - `test_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3xxs`（max_rel=0）
  - `test_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3s/iq4xs`
  - `test_cuda_mmvq_moe_fused_gate_up_silu_v8_iq3xxs_matches_cpu`（回退路径）
- 全量 cuda_test：28 passed；10 failed 均为缺少模型文件（容器未挂载 `/mnt/shared_data/models`）。

### Validation (2026-07-17, container `ds4rs-dev-mnt`)
- E2E 实测：`Generation: 66.2 t/s`（64 tokens in 967ms），较基线 57.2 t/s 提升 **+15.7%**。
- nsys profile 关键发现（默认 P0-A + v4 IQ3XXS gate+up）：
  - `fused_gate_up_silu_moe_v4_iq3xxs_kernel`: 360 calls / 122.4 μs/call / 44.1 ms total
  - `fused_gate_up_silu_moe_kernel<iq3_s>`: 192 calls / 129.2 μs/call / 24.8 ms total
  - `mul_mat_vec_q_moe_iq3xxs_v2_kernel` (down): 300 calls / 66.4 μs/call / 19.9 ms total
  - `fused_gate_up_silu_iq4nl_4w_kernel` (shexp/dense): 396 calls / 23.8 μs/call / 9.4 ms total
  - `moe_cuda_dot_iq4xs_q8_1_mma_kernel` (attn q_b): 46 calls / 348.3 μs/call / 16.0 ms total
- **结论**：2W 路径未默认启用，v4_iq3xxs gate+up 调用次数仍为 360（与 P0-A/B 基线持平），未降至 ~125；单 call 122 μs 仍是 MoE FFN 最大瓶颈。attention q_b IQ4_XS MMA 单 call 348 μs 成为第二大瓶颈。

### Pending
- 尝试 v6 grid-y expert / 1-warp-block 布局，对标 llama.cpp `mul_mat_vec_q_moe`，提升 SM occupancy 并降低 v4 单 call 延迟。
- 如 v6 仍不达预期，再评估 TMA (`cp.async.bulk 16B`) 或 attention q_b 优化。

## [Earlier]

详见 `benchmark/profile_compare/REPORT.md` 与 `docs/llama_cpp_codebase_analysis.md`。
