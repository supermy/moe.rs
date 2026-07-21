https://github.com/supermy/moe.rs

## 性能调优
    nsys ncu

## 模型推理

#### 模型：/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf
    
    /data/ai/llama.cpp/build-cuda/bin/llama-cli -m /mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf -p "明月何曾是两乡" --temp 1.0 --top-p 0.95 --min-p 0.01 --seed 3407 -st --ctx-size 16384  -lv 4

    [ Prompt: 149.0 t/s | Generation: 111.3 t/s ]

    ? mma

#### 模型：/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf

    测试命令参数-st不可缺少：/data/ai/llama.cpp/build-cuda/bin/llama-cli -m /mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf -p "明月何曾是两乡" --temp 0.7 --top-p 0.95 --min-p 0.01 --seed 3407 -st --ctx-size 16384 -lv 4

    [ Prompt: 141.1 t/s | Generation: 82.5 t/s ]

#### 分析下上面命令的fit 机制；用来优化moe推理。

    源码：/data/ai/llama.cpp
    查看llama.cpp fit的源代码，引入fit 机制；
    查看llama.cpp llamafile源代码，优化moe 与 ffn 算子;

## 推理参数：

    Q4_K_XL：--temp 0.7 --top-p 0.95 --min-p 0.01
    通用场景：  --temp 1.0 --top-p 0.95
    工具调用：  --temp 0.7 --top-p 1.0
    如果使用 llama.cpp，请设置 --min-p 0.01 因为 llama.cpp 的默认值是 0.05
    记得禁用重复惩罚！或者设置 --repeat-penalty 1.0


rust构建GLM-4.7-Flash-UD-Q4_K_XL.gguf推理引擎，支持 CPU+GPU异构并行推理；参考llama.cpp代码实现 , 准确性与推理速度对比优化；

推理参数可配置；
推理输出tink标签；[Start thinking][End thinking]


IQ3 全GPU推理 mmq+mmvq+融合算子  mma 指令实现； mmvq->mmq  充分利用mma指令加速量化矩阵乘法;

reivew 推理全流程时间线以及瓶颈，tdd;

推理是gpu全流程 推理的关键技术： MMQ MMVQ 融合算子 cudagraphs split fa 等？

## 最直接的优化：CUDA Graphs
要消除这 15 ms 的 CPU launch 开销，就是 AGENTS.md 里提到的 CUDA Graphs ：

- capture 阶段：把 47 层固定形状的 kernel launch 序列记录成 graph。
- replay 阶段：一次 cudaGraphLaunch ，CPU 侧只剩 1 个 launch。
- 预期收益：CPU 调度时间从 ~15 ms 降到 <1 ms，总时间接近 GPU 真实执行时间 ~15.7 ms → 对应 ~60 t/s 。
另一个方向是 Graph Split ：把 47 层拆成 2–3 个 graph，减少单 graph 的 capture 复杂度，同时仍保持低 launch 开销。

全路径decode gpu;

实现 CUDA Graphs capture/replay 全 decode 路径
目标：全 GPU 流程 + CUDA Graph 捕获。

nsys profile --trace=cuda --stats=true -o /tmp/llama_profile --force-overwrite=true /data/ai/llama.cpp/build/bin/llama-cli -m /mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf -p "明月何曾是两乡" --temp 0.7 --top-p 0.95 --min-p 0.01 --seed 3407 -n 16 -st -ngl 99 -c 128

iq_q8_1_kernel_mmq<2> (IQ4_XS down) 23.7% 251ms 108.7μs 最大瓶颈
fused_gate_up_silu<0> (IQ3_XXS) 14.7% 155ms 123μs
fused_gate_up_silu<1> (IQ3_S) 8.5% 90ms 134μs

全gpu推理/data/ai/llama.cpp/源码中cuda推理中使用哪些融合算子及优化方法进行借鉴

target/release/moe -m /mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf -p "明月何曾是两乡" --temp 0.7 --top-p 0.95 --min-p 0.01 --seed 3407 -n 5 --cache-capacity 128

核心结论： FFN 矩阵乘法是最大瓶颈 ， moe.rs 主要使用 DP4A 整数点积，而 llama-cli 已使用 Tensor Core MMA 指令加速量化矩阵乘法。

权重上传 resident kernel 消除 per-token H2D 已实现非居民专家缓存 + 批量上传，但 H2D 仍是 MoE GPU 推理绝对瓶颈（占 ffn_GPU 时间 87%） 差距在非居民层

### P0：Tensor Core MMA 量化矩阵乘法
这是与 llama-cli 性能差距的最根本原因。

- llama.cpp 在 Blackwell (sm_120) 上为 IQ/Q4/Q5 等类型实现了 vec_dot_q8_0_q8_1_mma ，将权重转换为适合 MMA 的 tile 布局，使用 mma.sync.aligned.m8n8k16/32 等指令。
- moe.rs 当前 MMQ 内核（见 moe_kernels.cu ）仍基于 DP4A ( dp4a.a.b.c.d )，单线程吞吐远低于 MMA。
- 预期收益 ：对 FFN（占 GPU 时间 ~77%）带来 1.5–2× 加速 ，直接决定能否接近 111 t/s 目标。

基于数据，建议把 Phase 1 拆分为两条线：

线 A（decode 阶段，优先） ：实现 IQ MMVQ（类似 mul_mat_vec_q_moe ），替换当前 decode 的 IQ MMQ batch 路径，直接对标 llama-cli 的 decode 行为。

线 B（prefill 阶段） ：实现 MMA MMQ，用于未来的 forward_batch_gpu 批量化 prefill。

说明在 batch=1 的 decode 阶段，llama.cpp 用的是 MMVQ + DP4A ，不是 Tensor Core MMA。

/data/ai/llama.cpp/build-cuda/bin/llama-cli    --model /mnt/shared_data/models/Qwen3.6-27B-UD-IQ3_XXS.gguf   --mmproj /mnt/shared_data/models/mmproj-F16.gguf    --temp 1.0   --top-p 0.95     --min-p 0.00     --top-k 20     --spec-type draft-mtp --spec-draft-n-max 2

/data/ai/llama.cpp/build-cuda/bin/llama-cli  \
  -m Qwythos-9B-Claude-Mythos-5-1M-Q4_K_M.gguf \
  -p "Walk through the biochemistry of how organophosphate nerve agents inhibit acetylcholinesterase." \
  -n 8192 \
  --temp 0.6 --top-p 0.95 --top-k 20 --repeat-penalty 1.05 \
  --spec-type draft-mtp \
  --spec-draft-n-max 6 \
  -c 16384

MMA 相对 DP4A 提速约 2.48 倍
路径 耗时 有效算力 
MMA (Tensor Core) 0.0418 ms/call 1205 GFLOPS 
DP4A (MMQ) 0.1037 ms/8calls 485 GFLOPS

目录分析：/data/ai/llama.cpp/ggml/ 与cpu gpu 相关的文件； ✅
/data/ai/llama.cpp/ gpu 推理的相关文件； ✅
/data/ai/llama.cpp/ 与glm4.7 qwen3.6 相关的文件； ✅
/data/ai/llama.cpp/ 与fit机制 相关的文件； ✅
代码移植到本地项目 ✅

以上分析形成文档； ✅ → docs/llama_cpp_codebase_analysis.md

代码拷贝到本地目录复用：/data/ai/llama.cpp/ggml/ 与cpu gpu 相关的文件； ✅ → reference/llama_cpp/ (295 文件: ggml-cuda 260 + ggml-cpu 33 + ggml-common 2)

在 /data/ai/llama.cpp/ggml/ /data/ai/llama.cpp/ 目录中抽取推理GLM-4.7-Flash-UD-IQ3_XXS的GPU代码，放到本目录glm47下能独立运行，推理速度达到111 t/s。

实现/优化全融合 DP4A FFN（gate+up+SiLU+down）并验证正确性


实现融合 top-k MoE 路由 kernel（sigmoid+topk+weight_norm 单 kernel）
实现 gate+up+SiLU dot-product 级融合（参考 mul_mat_vec_q has_fusion）


fattn-vec / fattn-mma (fattn-vec.cuh / fattn-mma-f16.cuh)
- Flash Attention 模板化实例，按 (type, ncols1, ncols2) 组合编译
- decode: fattn-vec (ncols=1)，prefill: fattn-mma 或 fattn-tile

方案 B：ggml-backend Rust 绑定 （之前讨论过的方案 B）

- 不移植 kernel，而是把 ggml 作为共享库链接
- Rust 侧只做模型加载/会话/API，推理全部走 ggml
- 等价于"用 llama.cpp 跑推理，Rust 做外壳"

### 1. 共享专家走 fallback 路径（最大瓶颈）
- 


长期 （彻底对齐）：
1. 直接复用 glm47/llama.cpp/ggml/src/ggml-cuda/mmvq.cuh 的模板
2. 通过 FFI 调用，不重复实现

对比指标:
  - v8 gate+up: 122μs → 30-50μs (目标对齐 llama-cli 38μs)
  - KQV v2:     105μs → 40-60μs (目标)
  - Down v2:    ~80μs → 40-60μs (目标)
  - E2E t/s:    66.5 → 100+ (目标 111.3)
  - 正确性:     所有测试 max_rel < 1e-3

主要时间花在：

- Attention（MLA + Flash Attention）：约 40%
- MoE FFN（gate+up、down、topk）：约 39%
- logits 输出层：约 12%
- norm/copy 等：约 9%



- MoE Fusion(GEMV/GLU Fusion/Top-K MoE Fusion/FFN Expert Fusion) MoE模型的专用算子融合优化技术。其核心目的是通过合并计算步骤、减少内核启动和数据搬运的开销，来显著提升MoE模型的推理速度。

FFN (mul_mat_vec_q):融合算子fused gate+up+silu+down 


CPU 侧
- 内核：优先 GEMV/GEMM 量化矩阵乘法（vec_dot 融合反量化）
- 指令集：启用 AVX2 / AVX-512（提升单指令吞吐，次要优化）

GPU 侧:MMQ使用MMA，MMVQ批量转换为MMQ。
- 小批次 decode：MMVQ（矩阵-向量量化乘） 优先使用 DP4A
- 大批次 prefill：MMQ 首选路径：MMA（Tensor Cores）
- 系统级：启用 CUDA Graphs + Flash Attention，消除 kernel launch 与冗余访存
- 单 GPU 有 Graph Split，提升GPU利用率 

CPU + GPU 混合推理：能放 GPU 的尽量放 GPU，CPU 只补显存放不下的层；核心是减少 PCIe 搬运和统一量化格式。
- 负载分配	大层（FFN、Attention）→ GPU；小层 / Embedding / LM Head → CPU 分担，减少 GPU 显存压力
- 数据流	GPU 与 CPU 间减少往返：一次 offload 尽量多连续层，避免每 token 跨总线搬运
- 量化配合	GPU 用 MMQ/MMVQ；CPU 用 GEMV/GEMM；统一 GGUF 格式，避免混合精度转换
- 批处理	小 batch decode 时 GPU 利用率低，可将部分层回退 CPU，GPU 做其他 batch


fit机制：先算帐，再砍 context（如果用户没指定），最后砍层数；MoE 模型则把专家层往 CPU 推，dense 层死守 GPU。

        估算显存 = 权重 + KV cache + 计算 buffer + 开销
                    │
                    ▼
        可用显存 - fit_target >= 估算?
            ├─ 是 → 直接加载，不做调整
            └─ 否 → 开始削减
                    │
            ┌────────┴────────┐
            ▼                 ▼
        用户未设 -c?      用户已设 -c
        ├─ 是 → 缩 context   └─ 否 → 跳过
        │   (下限 --fit-ctx)        │
        │   仍不够?                 │
        └────────┬──────────────────┘
                ▼
        ┌────────┴────────┐
        ▼                 ▼
    Dense 模型         MoE 模型
    ├─ 减 -ngl          ├─ dense 权重全留 GPU
    │  (从后往前卸层)    └─ 专家层 overflow → CPU
    └─ 直到 fit         └─ 部分层专家在 CPU 运行

    - GGUF量化模型GPU充足时，GPU fused kernel全GPU推理，mmq+mmvq+融合算子+图推理+FA支持；GGUF量化模型GPU不足，CPU+GPU异构并行推理。

    - 正确性优先于速度。不要保留更快的路径，如果其对注意力、KV 缓存或 logits 产生无法解释的漂移。

    宿主机运行测试报 CUDA error 304（设备未就绪），因为沙箱限制无法访问 GPU。需要在容器内运行。
