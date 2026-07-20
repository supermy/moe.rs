# moe.rs 变更日志

> 记录 moe.rs 推理引擎针对 GLM-4.7-Flash-UD-IQ3_XXS/Q4_K 等模型的 CUDA 优化关键节点。

## [2026-07-20] — KQV v4 kernel 优化 (k_b/v_b absorption)

### Performance

- **E2E Generation: 100.0 → 103.0 t/s (+3.0%)**（vs 早期基线 92.2 +11.7%）
- **k_b kernel: 41.0 → 29.9 µs (-27%)**
- **v_b kernel: 41.0 → 27.3 µs (-33%)**
- 距离 llama-cli 目标 111 t/s 仍有 7.5% 差距

### Added — P3.5: KQV v4 kernel (模板化 n_blocks + 2 rows/warp)

- **文件**: `cuda/moe_kernels.cu`, `cuda/include/moe_cuda.h`, `crates/moe_cuda/src/lib.rs`, `crates/moe/tests/cuda_test.rs`
- **新增 kernel**: `moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4_kernel<rows_per_block, c_n_blocks>`
  - **模板化 n_blocks**: 编译期完全展开循环，编译器可交错内存加载（提升 ILP）
  - **2 rows/warp**: 2 个独立累加链，2x gmem loads in flight（ILP 提升）
  - **mask 支持**: `n_blocks` 非 4 倍数时（如 k_b n_blocks=6），最后 1 iter 部分 lane 的 blk 越界，用 `if (blk < c_n_blocks)` 保护。对 4 倍数的 n_blocks，编译器完全消除分支。
  - **特化路径**: n_blocks=6 (k_b), 8 (v_b iq4xs path), 16 (v_b q8_0 path)，其他回退 v3
- **wrapper**: `moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4` 根据 n_blocks 分发特化模板
- **Rust dispatch**: graph mode decode 路径默认走 v4 (batch=1 复用 batch kernel)，`MOE_FORCE_V3_KQV=1` 回退 v3 用于 FP/perf 对比

### Fixed — k_b n_blocks=6 非 4 倍数支持

- **问题**: v4 kernel 原假设 `n_blocks % 4 == 0`，`n_iters = n_blocks / 4`（整数除法）
- **实际**: GLM-4.7-Flash 的 k_b 吸收 `n_blocks = 6`（kv_lora=192 / QK8_0=32），整数除法 `6/4=1` 漏掉 2 个 blocks
- **debug 发现**: nsys profile 看到 v3 和 v4 kernel 同时存在 → 在 wrapper 加 debug print 确认 k_b n_blocks=6 走了 v3 fallback
- **修复**:
  - `n_iters` 改为 ceil 除法 `(c_n_blocks + blocks_per_warp_iter - 1) / blocks_per_warp_iter`
  - 循环体加 `if (blk < c_n_blocks)` mask（4 倍数时编译器消除分支）
  - wrapper 增加 `n_blocks == 6` 特化
- **GLM-4.7-Flash 实际维度**（debug 确认）:
  - **k_b**: `n_rows=512, n_blocks=6` (kv_lora=192 / 32)
  - **v_b**: `n_rows=256, n_blocks=16` (head_dim_mla=512 / 32)

### Validation

- **FP 正确性** (`test_cuda_kqv_v4_matches_v1_and_v3`): 4 case 全部通过
  - v4 vs v1: max_rel < 1e-3 ✓
  - v4 vs v3: max_rel < 1e-6 (bit-exact) ✓
  - case: small (n_blocks=64 fallback), kb-shape (n_blocks=6 特化), vb-shape (n_blocks=16), row-mask (n_rows=10 非 8 倍数)
- **nsys profile 确认**:
  - k_b: 走 v4 `<8, 6>` 模板 (29.9 µs/call)
  - v_b: 走 v4 `<8, 16>` 模板 (27.3 µs/call)
  - 无 v3 fallback kernel 出现

### Analysis — E2E 提升仅 +3.0% 的原因

k_b/v_b kernel 占总 GPU 时间仅 ~8%（4.1%+3.7%），单点 -30% 的 kernel 加速只换得 +3% E2E。
下一步瓶颈（nsys top kernels）:
- `dot_iq4xs_q8_1_mma_kernel`: 13.5% GPU 时间
- `fused_gate_up_silu_moe_v6_iq3xxs_kernel`: 11.5% GPU 时间
- `dot_q8_0_q8_0_multi_head_batch_v3`（其他 call sites）: 仍占可观比例

---

## [2026-07-20] — Grid 存储类型修复 + Fused Attention + P0/v11/v12 实验

### Performance

- **E2E Generation: 66.2 → 92.1 t/s (+39.1%)**
- **E2E Prompt: 61.0 → 128.2 t/s (+110%)**
- 总 GPU 时间: ~175ms → ~70ms (2.5x)

### Fixed — Grid 存储类型 `__constant__` → `static const __device__` (最大收益)

- **文件**: `cuda/moe_mmvq_moe.cu`, `cuda/moe_kernels.cu`
- **问题**: 6 个 IQ 量化查表 (c_iq3xxs_grid, c_iq3s_grid, c_kvalues_iq4nl) 使用 `__constant__` 存储。
  常量缓存在 warp 内不同线程访问不同地址 (gather 模式) 时会**串行化**。
  IQ3_XXS 每次 vec_dot 做 8 次 grid 查找，8 组不同索引 → 8 次串行请求。
- **修复**: 改为 `static const __device__`，走 L1/只读缓存，支持并行 gather。
  对标 llama.cpp 的 `GGML_TABLE_BEGIN` 宏展开为 `static const __device__`。
- **效果**:
  | Kernel | 修复前 µs | 修复后 µs | 加速比 |
  |--------|:---------:|:---------:|:------:|
  | IQ3_XXS gate+up v6 | 119.7 | 22.4 | 5.3x |
  | IQ3_S gate+up | 129.0 | 25.7 | 5.0x |
  | IQ3_XXS down v3 | 63.0 | 13.0 | 4.8x |
  | IQ3_S down v3 | 66.4 | 15.6 | 4.3x |
  | IQ4_XS down v3 | 125.4 | 19.3 | 6.5x |
  | IQ4_NL gate+up 4w | 23.4 | 7.7 | 3.0x |
  | attn q_b IQ4_XS MMA | 338.4 | 206.4 | 1.64x |

### Added — P1: Fused q_a + kv_a attention matmul

- **文件**: `cuda/moe_kernels.cu`, `crates/moe_cuda/src/lib.rs`, `crates/moe/src/gpu.rs`
- **新增 kernel**: `moe_cuda_fused_attn_q_a_kv_a_iq4nl_kernel`
  - grid.y=2 区分 q_a/kv_a 输出，1 次 launch 完成两个 matmul
  - float x direct (无需预量化)
  - 减少 per-layer 1 次 kernel launch
- **启用**: 默认开启，`MOE_FUSED_ATTN=0` 可回退

### Added — P0: v11/v12 gate+up 实验路径

- **v11** (`MOE_FORCE_V11_GATE_UP=1`): experts 走 block.y + smem Q8_1 共享 + 2 rows/block
  - nsys 实测 123.3 µs/call，比 v6 (119.7 µs) 慢 3%
  - 原因: Q8_1 数据仅 2304 bytes 已在 L1 cache，smem 共享的 __syncthreads 开销 > 收益
- **v12** (`MOE_FORCE_V12_GATE_UP=1`): 2 warps/row, blocks_per_iter=8=blocks_per_row
  - nsys 实测 124.6 µs/call，比 v6 慢 4%
  - 原因: 32 线程的 memory outstanding requests 已饱和，多 warp smem 归约开销 > 迭代减少收益
- **结论**: v6 (1 warp/2 iter) 对 n_ff_exp=2048 已最优，多 warp 协作无收益

### Added — llama.cpp 源码分析

- 逐指令对比 `vec_dot_iq3_xxs_q8_1` 实现，发现唯一差异: grid 存储类型
- 重新 profile llama-cli 获取真实 IQ3_S/IQ4_XS 基准:
  - 原报告 "14x 差距" 是 Q4_0(9.6µs) vs IQ3_XXS(120µs) 的错误对比
  - 真实差距: IQ3_S gate+up 3.2x, IQ4_XS down 2.6x
  - Grid 修复后 moe.rs 在 IQ3_S gate+up 上**比 llama-cli 快 1.56x**

### Pending
- PDL (Programmatic Dependent Launch): 对标 llama.cpp `ggml_cuda_pdl_sync/lc`，让 kernel 间重叠
- Attention q_b MMA kernel 优化 (206µs, 仍比 llama-cli 慢 1.59x)

---

## [2026-07-17] — 2W kernel + v6 默认路径

### Changed
- Down kernel 默认路径保持 P0-A 1-warp 模板，2W 改为 opt-in
- IQ3_XXS gate+up 默认路径保持 MMA(v4)，2W 改为 opt-in

### Added
- 2W IQ3_XXS gate+up kernel 完整接入
- v6 grid-y expert / 1-warp-block 布局 (当前默认)

### Validation (2026-07-17, container `ds4rs-dev-mnt`)
- E2E 实测：`Generation: 66.2 t/s`（64 tokens in 967ms），较基线 57.2 t/s 提升 **+15.7%**。
- nsys profile 关键发现:
  - fused_gate_up_silu v4_iq3xxs: 360 calls / 122.4 μs/call / 44.1 ms total
  - fused_gate_up_silu iq3_s: 192 calls / 129.2 μs/call / 24.8 ms total
  - mul_mat_vec_q_moe down: 300 calls / 66.4 μs/call / 19.9 ms total
  - dot_iq4xs_q8_1_mma (attn q_b): 46 calls / 348.3 μs/call / 16.0 ms total

---

## [Earlier]

详见 `benchmark/profile_compare/REPORT.md` 与 `docs/llama_cpp_codebase_analysis.md`。
