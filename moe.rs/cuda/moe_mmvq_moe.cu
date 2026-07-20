// moe_mmvq_moe.cu — 对标 llama.cpp mul_mat_vec_q_moe 的 IQ3_XXS MoE down kernel
//
// llama.cpp mmvq.cu 的 mul_mat_vec_q_moe 模板高度依赖 ggml 运行时
// (ggml_cuda_get_physical_warp_size / kernel_launch / pdl_sync / fastmodulo 等),
// 直接 include 整个 mmvq.cuh 需要拉入 ~200KB 头文件 + 整个 ggml 类型系统。
//
// 这里只抽离 MoE 专用 kernel + 必需的 vec_dot / warp utility,
// 用最小化的本地类型重写, 自包含编译。
//
// 设计要点 (与 llama.cpp mul_mat_vec_q_moe<type, 2> 一致):
//   * rows_per_block = 2 (llama.cpp tuning: 2 给最佳性能)
//   * block = (32, ncols_dst=top_k)  → 每个 expert 一个 warp
//   * grid = (n_embd/2, 1)           → 96 blocks for n_embd=2048
//   * warp-level reduce, 无 shared memory
//   * 每个 warp 通过 ids 索引自己的 expert 权重
//   * 无量化 (act 已经是 Q8_1)
//   * 加权求和 (2 个 kernel 避免 atomic 竞争):
//       1) per-expert 输出到 dst_per_expert[n_embd, top_k]
//       2) y[i] = sum_j dst_per_expert[i, j] * expert_weights[j]

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cstdint>
#include "include/iq2s_grid.h"  // IQ2_S grid table (1024 uint64_t)

// 从 moe_kernels.cu 获取当前 CUDA stream (graph 捕获时为捕获 stream, 否则为默认 stream)
// 必须使用同一 stream 才能被 CUDA Graph 捕获; 否则 MoE 内核不会被 replay, 导致 ffn_out_buf
// 保留捕获时旧值, 后续 token 的 hidden state 错误 (退化输出).
extern "C" cudaStream_t moe_cuda_current_stream();

// ============================================================
// 类型定义 — 最小化 IQ3_XXS 需要的 block_q8_1 / block_iq3_xxs
// ============================================================

#define QK_K 256
#define QK8_1 32

// Q8_1 block: 2 half (d, s) + 32 int8 = 36 bytes
typedef struct {
    __half2 ds;  // d: scale, s: d * sum(qs)
    int8_t qs[QK8_1];
} block_q8_1;
static_assert(sizeof(block_q8_1) == sizeof(__half2) + QK8_1, "wrong q8_1 block size/padding");

// IQ3_XXS block: 1 half (d) + 3*(QK_K/8) = 2 + 96 = 98 bytes
typedef struct {
    __half d;
    uint8_t qs[3 * QK_K / 8];  // 96 bytes
} block_iq3_xxs;
static_assert(sizeof(block_iq3_xxs) == sizeof(__half) + 3 * (QK_K / 8), "wrong iq3_xxs block size/padding");

// IQ2_S block: 2B d + 64B qs + 8B qh + 8B scales = 82B (2.5625 bpw)
typedef struct {
    __half d;
    uint8_t qs[QK_K / 4];      // 64 bytes
    uint8_t qh[QK_K / 32];     // 8 bytes
    uint8_t scales[QK_K / 32]; // 8 bytes
} block_iq2_s;
static_assert(sizeof(block_iq2_s) == sizeof(__half) + QK_K / 4 + QK_K / 16, "wrong iq2_s block size/padding");

// ============================================================
// 常量与 utility
// ============================================================

// IQ3_XXS grid: 256 个 32-bit 项, 每项打包 4 个 8-bit 通道值
// 直接复制自 llama.cpp ggml/src/ggml-common.h (行 1008-1039), 逐字保留.
// 与 crates/moe/src/iq_tables.rs::IQ3XXS_GRID 一致.
// P3: 改为 static const __device__ — 对标 llama.cpp, 优化 gather 访问
//   __constant__ 的常量缓存在 warp 内不同地址访问 (gather) 时会串行化
//   static const __device__ 走 L1/只读缓存, 支持并行 gather
static const __device__ uint32_t c_iq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

// get_int_b2: 读 4 字节 (2 个 uint16)
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    int x32 = x16[2*i32 + 0] << 0;
    x32    |= x16[2*i32 + 1] << 16;
    return x32;
}

// get_int_b4: 读 4 字节 (1 个 int)
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) {
    return ((const int*)x)[i32];
}

// unpack_ksigns: 把 8 个 sign bit 解包成字节 (与 llama.cpp 一致)
__device__ __forceinline__ uint32_t unpack_ksigns(uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ (p << 7);
    return s * 0x01010101u;
}

// warp_reduce_sum: 32 线程 warp 内求和
__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset);
    }
    return x;
}

// ============================================================
// vec_dot_iq3_xxs_q8_1 — 直接移植自 llama.cpp vecdotq.cuh
// ============================================================

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& kbx, const int& iqs) {

    const block_iq3_xxs* bq3 = (const block_iq3_xxs*)vbq + kbx;

    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*)&q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(c_iq3xxs_grid[q3[l0 + 0]], c_iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);

        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);

        sumi = __dp4a(grid_l, u0, sumi);
        sumi = __dp4a(grid_h, u1, sumi);
    }

    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

// vec_dot_iq2_s_q8_1 — 移植自 llama.cpp vecdotq.cuh
// IQ2_S: 双累加器 (ls0/ls1) + 10-bit grid 索引 (qs+qh) + 直接位运算解符号
static __device__ __forceinline__ float vec_dot_iq2_s_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& kbx, const int& iqs)
{
    const block_iq2_s* bq2 = (const block_iq2_s*)vbq + kbx;

    const int       qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs        = (const uint8_t*)&qs_packed;

    const int qh = bq2->qh[iqs / 2];

    const int       signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8  = (const uint8_t*)&signs_packed_32;

    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*)(c_iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));

        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, u0, sumi0);
            sumi0 = __dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = __dp4a(grid_l, u0, sumi1);
            sumi1 = __dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;

    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

// ============================================================
// MoE MMVQ kernel — 对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2>
//
// block: (warp_size=32, ncols_dst=n_experts)
// grid:  (n_embd/2, 1)
//
// 每个 warp 通过 ids[token_idx] 索引自己的 expert 权重,
// 独立计算该 expert 的 2 行 down 输出 (n_ff=1536 维 dot product),
// warp 内 reduce 后写回 dst_per_expert[row, token_idx]。
// ============================================================

template <int c_rows_per_block>
__launch_bounds__(256, 1)
__global__ void moe_cuda_mul_mat_vec_q_moe_iq3xxs_kernel(
    const void* __restrict__ vx_ptr,   // down_w: [n_experts_total][n_embd][n_blocks][IQ3_XXS_BLOCK_BYTES]
    const void* __restrict__ vy_ptr,   // act_q8: [n_experts][n_blocks*8][block_q8_1] (per-expert contiguous)
    const int* __restrict__ expert_indices,  // [n_experts]
    float* __restrict__ dst_per_expert,      // [n_embd, n_experts]
    int ncols_x,                       // = n_ff = 1536
    int nrows_x,                       // = n_embd = 2048
    int stride_row_x,                  // = n_blocks * IQ3_XXS_BLOCK_BYTES
    int stride_channel_x,              // = n_embd * stride_row_x (one expert's worth)
    int stride_col_y,                  // = n_blocks * 8 * sizeof(block_q8_1)
    int ncols_dst)                     // = n_experts = 6
{
    constexpr int qk = QK_K;            // 256
    constexpr int qi = 16;              // IQ3_XXS qi = QK_K / (4*QR3_XXS) = 256/16
    constexpr int vdr = 2;              // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;  // 2*32/16 = 4

    const uint32_t token_idx = threadIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int expert_id = expert_indices[token_idx];

    // vx[expert_id, row0..row0+1, *] — IQ3_XXS 权重
    const unsigned char* vx = (const unsigned char*)vx_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    // vy[token_idx, *] — 该 expert 的 Q8_1 激活
    const block_q8_1* vy = (const block_q8_1*)vy_ptr
        + (token_idx * stride_col_y) / sizeof(block_q8_1);

    // partial sum for each row
    float tmp[c_rows_per_block] = {0.0f};

    // kbx 循环 — 对标 llama.cpp MMVQ 线程布局
    // 32 线程拆成 4 组 (8 线程/组), 每组处理一个 kbx, kqs 偏移由 threadIdx.x % 8 决定
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_iq3_xxs_q8_1(
                vx + (size_t)i * stride_row_x,
                &vy[kby],
                kbx,    // kbx 偏移在 vx+i*stride_row_x 内相对地址 0
                kqs);
        }
    }

    // Warp-level reduction
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum(tmp[i]);
    }

    // 写回 per-expert 输出
    if (threadIdx.x < c_rows_per_block && (uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        dst_per_expert[(row0 + threadIdx.x) * ncols_dst + token_idx] = tmp[threadIdx.x];
    }
}

// ============================================================
// Weighted sum kernel: y[i] = sum_j dst[i, j] * weights[j]
// ============================================================

__global__ void moe_cuda_weighted_sum_kernel(
    const float* __restrict__ dst_per_expert,  // [n_embd, n_experts]
    const float* __restrict__ expert_weights,  // [n_experts]
    float* __restrict__ y,                    // [n_embd]
    int n_embd,                               // 2048
    int n_experts)                            // 6
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;

    float acc = 0.0f;
    const float* row = dst_per_expert + (size_t)i * n_experts;
#pragma unroll
    for (int j = 0; j < 8; ++j) {  // unroll 8 (n_experts ≤ 8)
        if (j < n_experts) {
            acc += row[j] * expert_weights[j];
        }
    }
    y[i] = acc;
}

// v3 weighted_sum: 读 per-token 连续布局 (对应 v3 down kernel)
// dst_per_expert[e * n_embd + i] 写入, weight 在 e 上求和
__global__ void moe_cuda_weighted_sum_v3_kernel(
    const float* __restrict__ dst_per_expert,  // [n_experts, n_embd] (per-token 连续)
    const float* __restrict__ expert_weights,  // [n_experts]
    float* __restrict__ y,                    // [n_embd]
    int n_embd,
    int n_experts)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;

    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < n_experts) {
            acc += dst_per_expert[e * n_embd + i] * expert_weights[e];
        }
    }
    y[i] = acc;
}

// ============================================================
// Down kernel v2: 4-warp 协作, grid.y 并行 expert (对标 v7 gate+up)
//
// v1 (moe_cuda_mul_mat_vec_q_moe_iq3xxs_kernel) 瓶颈:
//   - 1 warp/expert, blocks_per_iter=4, blocks_per_row_x=6 → 2 轮 (第2轮50%活跃)
//   - block=(32, n_experts=6)=192 thread, 6 warp/block
//
// v2 优化 (对标 v7 gate+up 的 4-warp 协作模式):
//   - 4 warp 协作, blocks_per_iter=16, 1 轮覆盖 6 blocks (37% 活跃, 1 轮 vs v1 的 2 轮)
//   - block=(32, 4)=128 thread, grid.y 并行 expert
//   - cross-warp smem reduce + 输出 row-major dst_per_expert[r * n_experts + expert_idx]
//   - 对 GLM-4.7-Flash: grid=(n_embd/4, n_experts)=(512, 6), 1 轮完成
//
// 矩阵布局不变: vx[n_experts_total, n_embd, n_blocks, 98B], vy[n_experts, n_blocks*8, 36B]
// ============================================================

template <int c_rows_per_block, int c_nwarps>
__launch_bounds__(c_nwarps * 32, 1)
__global__ void moe_cuda_mul_mat_vec_q_moe_iq3xxs_v2_kernel(
    const void* __restrict__ vx_ptr,   // down_w: [n_experts_total][n_embd][n_blocks][98B]
    const block_q8_1* __restrict__ vy_ptr,  // act_q8: [n_experts][n_blocks*8][block_q8_1]
    const int* __restrict__ expert_indices,  // [n_experts]
    float* __restrict__ dst_per_expert,      // [n_embd, n_experts] row-major
    int ncols_x,                       // = n_ff = 1536
    int nrows_x,                       // = n_embd = 2048
    int stride_row_x,                  // = n_blocks * 98
    int stride_channel_x,              // = n_embd * stride_row_x
    int stride_col_y,                  // = n_blocks * 8 * sizeof(block_q8_1)
    int ncols_dst)                     // = n_experts = 6
{
    constexpr int qk = QK_K;            // 256
    constexpr int qi = 16;              // IQ3_XXS qi
    constexpr int vdr = 2;              // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * c_nwarps * warp_size / qi;  // = 16

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int expert_idx = blockIdx.y;
    const int expert_id = expert_indices[expert_idx];
    const int blocks_per_row_x = ncols_x / qk;  // 6

    if (row0 >= nrows_x) return;

    // vx[expert_id, row0..row0+c_rows_per_block-1, *]
    const unsigned char* vx_base = (const unsigned char*)vx_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    // vy[expert_idx, *] — 该 expert 的 Q8_1 激活 (per-expert contiguous)
    const block_q8_1* vy = vy_ptr
        + (expert_idx * stride_col_y) / sizeof(block_q8_1);

    // 每 thread 累积 c_rows_per_block 行的 partial sum
    float tmp[c_rows_per_block] = {0.0f};

    // 4 warp 协作 vec_dot: 128 thread 并行, tid/8 选 kbx, 1 轮覆盖 6 blocks
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));

    #pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_iq3_xxs_q8_1(
                vx_base + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
        }
    }

    // cross-warp reduce (对标 v7 gate+up)
    __shared__ float tmp_shared[c_nwarps - 1][c_rows_per_block][warp_size];
    if (threadIdx.y > 0) {
    #pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp_shared[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    // warp 0: 汇总
    #pragma unroll
    for (int l = 0; l < c_nwarps - 1; ++l) {
    #pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += tmp_shared[l][i][threadIdx.x];
        }
    }

    // warp 内 reduce
    #pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum(tmp[i]);
    }

    // 写回 row-major (与 v1 一致)
    if (threadIdx.x < c_rows_per_block &&
        (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        dst_per_expert[(row0 + threadIdx.x) * ncols_dst + expert_idx] = tmp[threadIdx.x];
    }
}

// ============================================================
// C wrapper
// ============================================================

// 调用方需要保证:
//   vx (down_w)         = [n_experts_total, n_embd, n_blocks, 98] (IQ3_XXS_BLOCK_BYTES)
//   vy (act_q8_scratch) = [n_experts, n_blocks * 8, 36] (Q8_1_BLOCK_BYTES), per-expert contiguous
//   expert_indices      = [n_experts]
//   y (output, 预清零)  = [n_embd]
//
// 需要调用方提供 dst_per_expert scratch buffer: [n_embd * n_experts] floats
//
// 返回 0 成功, 非 0 失败
extern "C" int moe_cuda_mmvq_moe_iq3xxs(
    const void* vx,
    const void* vy,
    const int* expert_indices,
    const float* expert_weights,
    float* y,
    float* dst_per_expert_scratch,    // [n_embd * n_experts]
    int n_embd,
    int n_ff,
    int n_blocks,
    int n_experts)
{
    constexpr int rows_per_block = 2;  // llama.cpp tuning: 2 给最佳性能
    constexpr int IQ3_XXS_BLOCK_BYTES_VAL = 2 + 3 * (QK_K / 8);  // = 2 + 96 = 98
    constexpr int QK8_1_BLOCK_BYTES_VAL   = sizeof(block_q8_1); // = 36

    int nrows_x = n_embd;
    int ncols_x = n_ff;
    int stride_row_x = n_blocks * IQ3_XXS_BLOCK_BYTES_VAL;
    int stride_channel_x = nrows_x * stride_row_x;  // per-expert 跨度
    int stride_col_y = n_blocks * 8 * QK8_1_BLOCK_BYTES_VAL;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);

    // 使用当前 CUDA stream (graph 捕获时为捕获 stream), 与 Rust FFI 签名保持一致
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_mul_mat_vec_q_moe_iq3xxs_kernel<rows_per_block>
        <<<grid, block, 0, stream>>>(
            vx, vy, expert_indices, dst_per_expert_scratch,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    // Weighted sum
    int sum_threads = 256;
    int sum_blocks = (n_embd + sum_threads - 1) / sum_threads;
    moe_cuda_weighted_sum_kernel
        <<<sum_blocks, sum_threads, 0, stream>>>(
            dst_per_expert_scratch, expert_weights, y,
            n_embd, n_experts);

    return 0;
}

// ============================================================
// Down kernel v3: 完全对标 llama.cpp mul_mat_vec_q_moe<IQ3_XXS, 2>
//
// 关键改动 vs v1:
//   1. 写回布局 per-token 连续 (与 llama.cpp 完全一致):
//        dst_per_expert[token_idx * nrows_x + row0 + threadIdx.x]
//      v1 是 per-expert 跳 (stride=24B 非合并), 这是 v1 80µs 慢于 llama 26µs 的根因.
//   2. weighted_sum_v3 读 per-token 连续 (新 layout 对应), 访存也合并.
//   3. 其余参数 (block=(32, n_experts), rows_per_block=2, warp-only reduce,
//      vec_dot_iq3_xxs_q8_1 直接移植) 保持 v1 不变.
//
// 预期: 66~80µs → 30~40µs, 接近 llama-cli 26.27µs
// ============================================================

template <int c_rows_per_block>
__launch_bounds__(32 * 8, 1)   // 与 llama.cpp mul_mat_vec_q_moe 一致, max=8 warps
__global__ void moe_cuda_mul_mat_vec_q_moe_iq3xxs_v3_kernel(
    const void* __restrict__ vx_ptr,   // down_w: [n_experts_total][n_embd][n_blocks][IQ3_XXS_BLOCK_BYTES]
    const void* __restrict__ vy_ptr,   // act_q8: [n_experts][n_blocks*8][block_q8_1]
    const int* __restrict__ expert_indices,
    float* __restrict__ dst_per_expert,  // [n_experts, n_embd]  per-token 连续 (vs v1: [n_embd, n_experts])
    int ncols_x, int nrows_x,
    int stride_row_x, int stride_channel_x, int stride_col_y,
    int ncols_dst)
{
    constexpr int qk = QK_K;
    constexpr int qi = 16;             // IQ3_XXS qi
    constexpr int vdr = 2;             // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;  // = 4

    const uint32_t token_idx = threadIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int expert_id = expert_indices[token_idx];

    // vx[expert_id, row0..row0+1, *]
    const unsigned char* vx = (const unsigned char*)vx_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    // vy[token_idx, *]
    const block_q8_1* vy = (const block_q8_1*)vy_ptr
        + (token_idx * stride_col_y) / sizeof(block_q8_1);

    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_iq3_xxs_q8_1(
                vx + (size_t)i * stride_row_x,
                &vy[kby],
                kbx, kqs);
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum(tmp[i]);
    }

    // 关键: per-token 连续写回 (与 llama.cpp 一致)
    if (threadIdx.x < c_rows_per_block && (uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        dst_per_expert[token_idx * nrows_x + row0 + threadIdx.x] = tmp[threadIdx.x];
    }
}

// ============================================================
// v3 通用模板: 支持 IQ3_S / IQ4_XS (与 IQ3_XXS v3 同布局, 仅 vec_dot 不同)
//
// 与 v3 IQ3_XXS kernel 相同的设计:
//   * 写回 per-token 连续: dst_per_expert[token_idx * nrows_x + ...]
//   * block=(32, n_experts), rows_per_block=2, warp-only reduce
//   * weighted_sum_v3 读 per-token 连续
// 区别仅在 vec_dot 函数 (通过 if constexpr 分发).
//
// 前向声明: block_iq3_s / block_iq4_xs 与 vec_dot_iq3_s_q8_1 / vec_dot_iq4_xs_q8_1
// 实际定义在下方 (line ~793/~803/~889/~938), 模板实例化时才解析 dependent name,
// 但 sizeof(block_t) == sizeof(block_iq3_s) 中的 block_iq3_s 是 non-dependent,
// 必须在模板定义前可见, 故在此前向声明.
// ============================================================

// --- 前向声明: block 结构 (与 line ~816-835 定义完全一致, 仅为模板 non-dependent 查找可见) ---
// block_iq3_s: 110 bytes (与 llama.cpp 一致)
typedef struct {
    __half d;
    uint8_t qs[QK_K / 4];      // 64 bytes
    uint8_t qh[QK_K / 32];     // 8 bytes
    uint8_t signs[QK_K / 8];   // 32 bytes
    uint8_t scales[QK_K / 64]; // 4 bytes
} block_iq3_s;
static_assert(sizeof(block_iq3_s) == sizeof(__half) + 13 * (QK_K / 32) + (QK_K / 64),
    "wrong iq3_s block size/padding");

// block_iq4_xs: 136 bytes (与 llama.cpp 一致)
typedef struct {
    __half d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64]; // 4 bytes
    uint8_t  qs[QK_K / 2];        // 128 bytes
} block_iq4_xs;
static_assert(sizeof(block_iq4_xs) == sizeof(__half) + sizeof(uint16_t) + (QK_K / 64) + (QK_K / 2),
    "wrong iq4_xs block size/padding");

// --- 前向声明: vec_dot 函数 ---
static __device__ __forceinline__ float vec_dot_iq3_s_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& kbx, const int& iqs);
static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& kbx, const int& iqs);

template <typename block_t, int block_bytes, int qk, int qi, int vdr, int c_rows_per_block>
__launch_bounds__(32 * 8, 1)
__global__ void moe_cuda_mul_mat_vec_q_moe_v3_kernel(
    const void* __restrict__ vx_ptr,
    const void* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst_per_expert,  // [n_experts, n_embd]  per-token 连续
    int ncols_x, int nrows_x,
    int stride_row_x, int stride_channel_x, int stride_col_y,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t token_idx = threadIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int expert_id = expert_indices[token_idx];

    const unsigned char* vx = (const unsigned char*)vx_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    const block_q8_1* vy = (const block_q8_1*)vy_ptr
        + (token_idx * stride_col_y) / sizeof(block_q8_1);

    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if constexpr (sizeof(block_t) == sizeof(block_iq3_s)) {
                tmp[i] += vec_dot_iq3_s_q8_1(
                    vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            } else if constexpr (sizeof(block_t) == sizeof(block_iq4_xs)) {
                tmp[i] += vec_dot_iq4_xs_q8_1(
                    vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            } else if constexpr (sizeof(block_t) == sizeof(block_iq2_s)) {
                tmp[i] += vec_dot_iq2_s_q8_1(
                    vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum(tmp[i]);
    }

    if (threadIdx.x < c_rows_per_block && (uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        dst_per_expert[token_idx * nrows_x + row0 + threadIdx.x] = tmp[threadIdx.x];
    }
}

// IQ3_S v3 host wrapper: 110B block, qi=16, vdr=2 (与 P0-A 同参数)
extern "C" int moe_cuda_mmvq_moe_iq3s_v3(
    const void* vx,
    const void* vy,
    const int* expert_indices,
    const float* expert_weights,
    float* y,
    float* dst_per_expert_scratch,    // [n_experts * n_embd] (per-token 连续)
    int n_embd,
    int n_ff,
    int n_blocks,
    int n_experts)
{
    constexpr int rows_per_block = 2;
    constexpr int IQ3_S_BLOCK_BYTES_VAL = 110;
    int nrows_x = n_embd;
    int ncols_x = n_ff;
    int stride_row_x = n_blocks * IQ3_S_BLOCK_BYTES_VAL;
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_mul_mat_vec_q_moe_v3_kernel<block_iq3_s, IQ3_S_BLOCK_BYTES_VAL, QK_K, 16, 2, rows_per_block>
        <<<grid, block, 0, stream>>>(
            vx, vy, expert_indices, dst_per_expert_scratch,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    int sum_threads = 256;
    int sum_blocks = (n_embd + sum_threads - 1) / sum_threads;
    moe_cuda_weighted_sum_v3_kernel
        <<<sum_blocks, sum_threads, 0, stream>>>(
            dst_per_expert_scratch, expert_weights, y,
            n_embd, n_experts);

    return 0;
}

// IQ4_XS v3 host wrapper: 136B block, qi=32, vdr=4
extern "C" int moe_cuda_mmvq_moe_iq4xs_v3(
    const void* vx,
    const void* vy,
    const int* expert_indices,
    const float* expert_weights,
    float* y,
    float* dst_per_expert_scratch,    // [n_experts * n_embd] (per-token 连续)
    int n_embd,
    int n_ff,
    int n_blocks,
    int n_experts)
{
    constexpr int rows_per_block = 2;
    constexpr int IQ4_XS_BLOCK_BYTES_VAL = 136;
    int nrows_x = n_embd;
    int ncols_x = n_ff;
    int stride_row_x = n_blocks * IQ4_XS_BLOCK_BYTES_VAL;
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_mul_mat_vec_q_moe_v3_kernel<block_iq4_xs, IQ4_XS_BLOCK_BYTES_VAL, QK_K, 32, 4, rows_per_block>
        <<<grid, block, 0, stream>>>(
            vx, vy, expert_indices, dst_per_expert_scratch,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    int sum_threads = 256;
    int sum_blocks = (n_embd + sum_threads - 1) / sum_threads;
    moe_cuda_weighted_sum_v3_kernel
        <<<sum_blocks, sum_threads, 0, stream>>>(
            dst_per_expert_scratch, expert_weights, y,
            n_embd, n_experts);

    return 0;
}

// IQ3_XXS v3 host wrapper: per-token 连续写回 + warp-only reduce (对标 llama.cpp mul_mat_vec_q_moe)
extern "C" int moe_cuda_mmvq_moe_iq3xxs_v3(
    const void* vx,
    const void* vy,
    const int* expert_indices,
    const float* expert_weights,
    float* y,
    float* dst_per_expert_scratch,    // [n_experts * n_embd] (per-token 连续布局)
    int n_embd,
    int n_ff,
    int n_blocks,
    int n_experts)
{
    constexpr int rows_per_block = 2;  // llama.cpp tuning: 2 给最佳性能
    constexpr int IQ3_XXS_BLOCK_BYTES_VAL = 2 + 3 * (QK_K / 8);
    constexpr int QK8_1_BLOCK_BYTES_VAL   = sizeof(block_q8_1);

    int nrows_x = n_embd;
    int ncols_x = n_ff;
    int stride_row_x = n_blocks * IQ3_XXS_BLOCK_BYTES_VAL;
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * QK8_1_BLOCK_BYTES_VAL;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);

    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_mul_mat_vec_q_moe_iq3xxs_v3_kernel<rows_per_block>
        <<<grid, block, 0, stream>>>(
            vx, vy, expert_indices, dst_per_expert_scratch,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    // weighted_sum_v3: 读 per-token 连续 (与新布局一致)
    int sum_threads = 256;
    int sum_blocks = (n_embd + sum_threads - 1) / sum_threads;
    moe_cuda_weighted_sum_v3_kernel
        <<<sum_blocks, sum_threads, 0, stream>>>(
            dst_per_expert_scratch, expert_weights, y,
            n_embd, n_experts);

    return 0;
}

// Down kernel v2: 4-warp 协作, grid.y 并行 expert (对标 v7 gate+up)
//   - block=(32, 4)=128 thread, grid=(n_embd/4, n_experts)
//   - blocks_per_iter=16, 1 轮覆盖 6 blocks (37% 活跃, 1 轮 vs v1 的 2 轮)
//   - 预期: v1 ~80μs → v2 40-60μs
extern "C" int moe_cuda_mmvq_moe_iq3xxs_v2(
    const void* vx,
    const void* vy,
    const int* expert_indices,
    const float* expert_weights,
    float* y,
    float* dst_per_expert_scratch,    // [n_embd * n_experts]
    int n_embd,
    int n_ff,
    int n_blocks,
    int n_experts)
{
    constexpr int rows_per_block = 4;   // small_k: rows_per_block = nwarps
    constexpr int nwarps = 4;           // 4 warp 协作
    constexpr int IQ3_XXS_BLOCK_BYTES_VAL = 2 + 3 * (QK_K / 8);  // = 98
    constexpr int QK8_1_BLOCK_BYTES_VAL   = sizeof(block_q8_1); // = 36

    int nrows_x = n_embd;
    int ncols_x = n_ff;
    int stride_row_x = n_blocks * IQ3_XXS_BLOCK_BYTES_VAL;
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * QK8_1_BLOCK_BYTES_VAL;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, n_experts, 1);
    dim3 block(32, nwarps, 1);
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_mul_mat_vec_q_moe_iq3xxs_v2_kernel<rows_per_block, nwarps>
        <<<grid, block, 0, stream>>>(
            vx, (const block_q8_1*)vy, expert_indices, dst_per_expert_scratch,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    // Weighted sum (与 v1 相同)
    int sum_threads = 256;
    int sum_blocks = (n_embd + sum_threads - 1) / sum_threads;
    moe_cuda_weighted_sum_kernel
        <<<sum_blocks, sum_threads, 0, stream>>>(
            dst_per_expert_scratch, expert_weights, y,
            n_embd, n_experts);

    return 0;
}

// ============================================================================
// P0-A / P0-B 扩展: IQ3_S / IQ4_XS 的 MoE down + fused gate+up+SiLU kernel
// ============================================================================
//
// 设计: 与上面 IQ3_XXS 版本完全一致 (对标 llama.cpp mul_mat_vec_q_moe +
//      mul_mat_vec_q<has_fusion>), 仅替换 vec_dot 即可。
// block: (warp_size=32, n_experts=top_k)
// grid:  (n_embd/2, 1) for down, (n_rows/2, 1) for gate+up
// 每个 warp 通过 expert_indices 索引自己的 expert 权重, 独立完成 2 行点积,
// warp 内 reduce 后写回 per-expert buffer, 无 atomic。
// ============================================================================

// 注: block_iq3_s / block_iq4_xs 定义已前移至 v3 模板 kernel 之前 (line ~538-558),
// 以满足 non-dependent 名称查找. 此处保留 static_assert 防止意外改动.
static_assert(sizeof(block_iq3_s) == 110, "wrong iq3_s block size");
static_assert(sizeof(block_iq4_xs) == 136, "wrong iq4_xs block size");

// ----------------------------------------------------------------
// IQ3_S grid: 512 个 32-bit 项, 每项打包 4 个 8-bit 通道值
// 直接复制自 llama.cpp ggml/src/ggml-common.h iq3s_grid (行 1042-1107),
// 逐字保留, 与 crates/moe/src/iq_tables.rs::IQ3S_GRID 一致.
// ----------------------------------------------------------------
static const __device__ uint32_t c_iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

// kvalues_iq4nl: 16 个 int8 电平 (-127..127) — 与 IQ4_NL/XS 一致
// 直接复制自 llama.cpp vecdotq.cuh
static const __device__ int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ----------------------------------------------------------------
// vec_dot_iq3_s_q8_1 — 直接移植自 llama.cpp vecdotq.cuh
// 单 IQ3_S block (110B) × 8 个 Q8_1 sub-block (36B each) 的完整 256 元素点积
// ----------------------------------------------------------------
static __device__ __forceinline__ float vec_dot_iq3_s_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& kbx, const int& iqs)
{
    const block_iq3_s* bq3 = (const block_iq3_s*)vbq + kbx;

    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*)&qs_packed;

    const int qh = bq3->qh[iqs / 2];

    const int       signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t*  signs_packed_8  = (const uint8_t*)&signs_packed_32;

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(
            c_iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
            c_iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);

        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);

        sumi = __dp4a(grid_l, u0, sumi);
        sumi = __dp4a(grid_h, u1, sumi);
    }

    // scale: 4-bit per 32-element group, 2 nibbles per scales byte
    // llama.cpp: (bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F
    //   iqs/4 in int16 units -> scales byte index
    //   (iqs << 1) & 0x04 -> shift 0 for low nibble, 4 for high nibble
    const int ls = (bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F;
    sumi *= 1 + 2 * ls;

    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

// ----------------------------------------------------------------
// vec_dot_iq4_xs_q8_1 — 直接移植自 llama.cpp vecdotq.cuh
// 单 IQ4_XS block (136B) × 8 个 Q8_1 sub-block 的完整 256 元素点积
// ----------------------------------------------------------------
static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& kbx, const int& iqs)
{
    const block_iq4_xs* bq4 = (const block_iq4_xs*)vbq + kbx;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        // IQ4_XS qs 布局 (dequantize_row_iq4_xs):
        //   32 元素组, 16 字节 qs
        //   qs[j] low  -> element j
        //   qs[j] high -> element j+16
        //   所以 aux_q4 字节 0..3 包含 8 个 nibble:
        //     nibble 0 = element 0  (qs[0] low)
        //     nibble 1 = element 16 (qs[0] high)
        //     nibble 2 = element 1  (qs[1] low)
        //     nibble 3 = element 17 (qs[1] high)
        //     ...
        //   llama.cpp get_int_from_table_16 返回的 v.x/v.y:
        //     v.x = [nibble0, nibble2, nibble4, nibble6] = [elem 0,1,2,3]
        //     v.y = [nibble1, nibble3, nibble5, nibble7] = [elem 16,17,18,19]
        //   这正好和 u0/u1 字节对齐
        int lo = 0, hi = 0;
        {
            uint8_t* p = (uint8_t*)&lo;
            p[0] = (uint8_t)c_kvalues_iq4nl[(aux_q4 >>  0) & 0xF];  // nibble 0 -> elem 0
            p[1] = (uint8_t)c_kvalues_iq4nl[(aux_q4 >>  8) & 0xF];  // nibble 2 -> elem 1
            p[2] = (uint8_t)c_kvalues_iq4nl[(aux_q4 >> 16) & 0xF];  // nibble 4 -> elem 2
            p[3] = (uint8_t)c_kvalues_iq4nl[(aux_q4 >> 24) & 0xF];  // nibble 6 -> elem 3
        }
        {
            uint8_t* p = (uint8_t*)&hi;
            p[0] = (uint8_t)c_kvalues_iq4nl[(aux_q4 >>  4) & 0xF];  // nibble 1 -> elem 16
            p[1] = (uint8_t)c_kvalues_iq4nl[(aux_q4 >> 12) & 0xF];  // nibble 3 -> elem 17
            p[2] = (uint8_t)c_kvalues_iq4nl[(aux_q4 >> 20) & 0xF];  // nibble 5 -> elem 18
            p[3] = (uint8_t)c_kvalues_iq4nl[(aux_q4 >> 28) & 0xF];  // nibble 7 -> elem 19
        }

        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);

        sumi = __dp4a(lo, u0, sumi);
        sumi = __dp4a(hi, u1, sumi);
    }

    // IQ4_XS scale: 4-bit low (scales_l) + 2-bit high (scales_h) per 32-element group
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F)
                 | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;

    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

// ----------------------------------------------------------------
// 通用 MoE down kernel 模板 — 对标 llama.cpp mul_mat_vec_q_moe<type, 2>
// block: (warp_size=32, n_experts=top_k), grid: (nrows/2, 1)
// 每 warp 处理 1 个 expert 的 2 行 down 输出, 无 atomic
// ----------------------------------------------------------------
template <typename block_t, int block_bytes, int qk, int qi, int vdr, int c_rows_per_block>
__launch_bounds__(256, 1)
__global__ void moe_cuda_mul_mat_vec_q_moe_kernel(
    const void* __restrict__ vx_ptr,
    const void* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst_per_expert,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int stride_col_y,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t token_idx = threadIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int expert_id = expert_indices[token_idx];

    const unsigned char* vx = (const unsigned char*)vx_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    const block_q8_1* vy = (const block_q8_1*)vy_ptr
        + (token_idx * stride_col_y) / sizeof(block_q8_1);

    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            // 模板分发到具体 vec_dot (根据 block_t 类型)
            if constexpr (sizeof(block_t) == sizeof(block_iq3_xxs)) {
                tmp[i] += vec_dot_iq3_xxs_q8_1(
                    vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            } else if constexpr (sizeof(block_t) == sizeof(block_iq3_s)) {
                tmp[i] += vec_dot_iq3_s_q8_1(
                    vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            } else if constexpr (sizeof(block_t) == sizeof(block_iq4_xs)) {
                tmp[i] += vec_dot_iq4_xs_q8_1(
                    vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            } else if constexpr (sizeof(block_t) == sizeof(block_iq2_s)) {
                tmp[i] += vec_dot_iq2_s_q8_1(
                    vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum(tmp[i]);
    }

    if (threadIdx.x < c_rows_per_block && (uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        dst_per_expert[(row0 + threadIdx.x) * ncols_dst + token_idx] = tmp[threadIdx.x];
    }
}

// ----------------------------------------------------------------
// P3.10: Down MoE 2-warp 协作 kernel
//   block = (32, 8) = 256 thread, 4 expert × 2 warp = 8 thread.y
//   blocks_per_iter = 2 * 2 * 32 / qi (vs template 1-warp, 1/2 轮次)
//   共享 vy 读 (2 warp 协作 1 expert), cross-warp smem reduce
// 预期: IQ4_XS template 126μs → 2W 70-90μs (vs llama-cli ~38μs)
//       IQ3_S template 67μs → 2W 40-50μs
// ----------------------------------------------------------------
template <typename block_t, int block_bytes, int qk, int qi, int vdr, int c_rows_per_block, int c_nwarps_per_expert>
__launch_bounds__(256, 1)
__global__ void moe_cuda_mul_mat_vec_q_moe_2w_kernel(
    const void* __restrict__ vx_ptr,
    const void* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst_per_expert,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int stride_col_y,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * c_nwarps_per_expert * warp_size / qi;

    // 关键: 全局 expert_idx 必须加上 blockIdx.y * n_experts_per_block 偏移.
    //   n_experts ≤ n_experts_per_block(=4) 时 grid.y=1, 偏移为 0 (兼容旧路径).
    //   n_experts > 4 时 (如 top_k=6/8), grid.y>1, 多个 block 必须分别索引不同 expert.
    //   否则多个 grid.y block 会读相同 expert_indices[0..3] 并写同一 dst_per_expert[..., 0..3] (覆盖).
    constexpr int c_n_experts_per_block = 4;  // 与 host wrapper 中 n_experts_per_block 一致
    const int expert_idx = blockIdx.y * c_n_experts_per_block + threadIdx.y / c_nwarps_per_expert;
    const int warp_in_expert = threadIdx.y % c_nwarps_per_expert;
    // 关键: kbx 循环用 expert 内的线程索引, 而不是 block 内的全局索引.
    // 否则 expert_idx=1 的 warp 0 会从 kbx=8 开始, 超过 blocks_per_row_x 导致不计算.
    const int tid_in_expert = warp_in_expert * warp_size + threadIdx.x;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    // 关键: 不能 early return, 否则 __syncthreads() 会死锁
    // (CUDA 要求 block 内所有线程都到达同步点)
    const bool valid_expert = (expert_idx < ncols_dst);

    float tmp[c_rows_per_block] = {0.0f};

    if (valid_expert) {
        const int expert_id = expert_indices[expert_idx];

        const unsigned char* vx = (const unsigned char*)vx_ptr
            + (size_t)expert_id * stride_channel_x
            + (size_t)row0 * stride_row_x;

        const block_q8_1* vy = (const block_q8_1*)vy_ptr
            + ((size_t)expert_idx * stride_col_y) / sizeof(block_q8_1);

        for (int kbx = tid_in_expert / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (tid_in_expert % (qi / vdr));

    #pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if constexpr (sizeof(block_t) == sizeof(block_iq3_xxs)) {
                    tmp[i] += vec_dot_iq3_xxs_q8_1(
                        vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                } else if constexpr (sizeof(block_t) == sizeof(block_iq3_s)) {
                    tmp[i] += vec_dot_iq3_s_q8_1(
                        vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                } else if constexpr (sizeof(block_t) == sizeof(block_iq4_xs)) {
                    tmp[i] += vec_dot_iq4_xs_q8_1(
                        vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                } else if constexpr (sizeof(block_t) == sizeof(block_iq2_s)) {
                    tmp[i] += vec_dot_iq2_s_q8_1(
                        vx + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                }
            }
        }
    }

    // cross-warp reduce: 每个 warp 把自己的 partial sum 写入 smem, warp 0 汇总
    // 所有线程都必须到达 __syncthreads(), 否则死锁
    if constexpr (c_nwarps_per_expert > 1) {
        // threadIdx.y 唯一标识每个 warp, 直接用作 smem 索引
        // block=(32, 8), 最大 8 warp
        __shared__ float tmp_shared[8][32 * c_rows_per_block];

        {
            const int base = threadIdx.x;
            #pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp_shared[threadIdx.y][base + i * warp_size] = tmp[i];
            }
        }
        __syncthreads();

        if (valid_expert && warp_in_expert == 0) {
            #pragma unroll
            for (int l = 1; l < c_nwarps_per_expert; ++l) {
                const int base = threadIdx.x;
                #pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += tmp_shared[threadIdx.y + l][base + i * warp_size];
                }
            }
        }
    }

    // warp reduce (仅对 valid expert 的 warp 0)
    if (valid_expert && warp_in_expert == 0) {
        #pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                tmp[i] += __shfl_xor_sync(0xffffffff, tmp[i], offset);
            }
        }

        if (threadIdx.x < c_rows_per_block && (uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
            // dst_per_expert[r, expert_idx] row-major — 全局 expert_idx 包含 blockIdx.y 偏移
            dst_per_expert[(row0 + threadIdx.x) * ncols_dst + expert_idx] = tmp[threadIdx.x];
        }
    }
}

extern "C" int moe_cuda_mmvq_moe_2w_iq4xs(
    const void* vx, const void* vy, const int* expert_indices,
    float* dst_per_expert, int n_embd, int n_ff, int n_blocks, int n_experts)
{
    constexpr int nwarps_per_expert = 2;
    constexpr int rows_per_block = 2;
    constexpr int n_experts_per_block = 4;
    int nrows_x = n_embd;
    int ncols_x = n_ff;
    int stride_row_x = n_blocks * 136;   // IQ4_XS block bytes
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    int nblocks_experts = (n_experts + n_experts_per_block - 1) / n_experts_per_block;
    dim3 grid(nblocks_rows, nblocks_experts, 1);
    dim3 block(32, n_experts_per_block * nwarps_per_expert, 1);  // 32, 8
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_mul_mat_vec_q_moe_2w_kernel<block_iq4_xs, 136, QK_K, 32, 4, rows_per_block, nwarps_per_expert>
        <<<grid, block, 0, stream>>>(
            vx, vy, expert_indices, dst_per_expert,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    return (int)cudaGetLastError();
}

extern "C" int moe_cuda_mmvq_moe_2w_iq3s(
    const void* vx, const void* vy, const int* expert_indices,
    float* dst_per_expert, int n_embd, int n_ff, int n_blocks, int n_experts)
{
    constexpr int nwarps_per_expert = 2;
    constexpr int rows_per_block = 2;
    constexpr int n_experts_per_block = 4;
    int nrows_x = n_embd;
    int ncols_x = n_ff;
    int stride_row_x = n_blocks * 110;
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    int nblocks_experts = (n_experts + n_experts_per_block - 1) / n_experts_per_block;
    dim3 grid(nblocks_rows, nblocks_experts, 1);
    dim3 block(32, n_experts_per_block * nwarps_per_expert, 1);
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_mul_mat_vec_q_moe_2w_kernel<block_iq3_s, 110, QK_K, 16, 2, rows_per_block, nwarps_per_expert>
        <<<grid, block, 0, stream>>>(
            vx, vy, expert_indices, dst_per_expert,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    return (int)cudaGetLastError();
}

// ----------------------------------------------------------------
// 通用 MoE fused gate+up+SiLU kernel 模板 — 对标 llama.cpp mul_mat_vec_q<has_fusion>
// block: (warp_size=32, n_experts=top_k), grid: (n_rows/2, 1)
// 1 个 launch: 每 warp 处理 1 个 expert 的 2 行, 在 dot 内部同时算 gate 和 up,
//              warp reduce 后做 SiLU(gate)*up, 写回 per-expert buffer
// ----------------------------------------------------------------
template <typename block_t, int block_bytes, int qk, int qi, int vdr, int c_rows_per_block>
__launch_bounds__(256, 1)
__global__ void moe_cuda_fused_gate_up_silu_moe_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const void* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,                   // [n_rows * n_experts] per-expert act
    int ncols_x,                               // n_embd (输入维度, 2048)
    int nrows_x,                               // n_ff (输出维度, 1536)
    int stride_row_x,
    int stride_channel_x,
    int stride_col_y,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t token_idx = threadIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int expert_id = expert_indices[token_idx];

    // gate 和 up 权重并列, stride 相同 (同 dtype, 同一 expert 块)
    const unsigned char* vgate = (const unsigned char*)vgate_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;
    const unsigned char* vup = (const unsigned char*)vup_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    // x 是 shared 量化后的输入, 1 份 (所有 expert 共享)
    const block_q8_1* vy = (const block_q8_1*)vy_ptr;

    float tmp_gate[c_rows_per_block] = {0.0f};
    float tmp_up[c_rows_per_block]   = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if constexpr (sizeof(block_t) == sizeof(block_iq3_xxs)) {
                tmp_gate[i] += vec_dot_iq3_xxs_q8_1(
                    vgate + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                tmp_up[i]   += vec_dot_iq3_xxs_q8_1(
                    vup   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            } else if constexpr (sizeof(block_t) == sizeof(block_iq3_s)) {
                tmp_gate[i] += vec_dot_iq3_s_q8_1(
                    vgate + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                tmp_up[i]   += vec_dot_iq3_s_q8_1(
                    vup   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            } else if constexpr (sizeof(block_t) == sizeof(block_iq4_xs)) {
                tmp_gate[i] += vec_dot_iq4_xs_q8_1(
                    vgate + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                tmp_up[i]   += vec_dot_iq4_xs_q8_1(
                    vup   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            } else if constexpr (sizeof(block_t) == sizeof(block_iq2_s)) {
                tmp_gate[i] += vec_dot_iq2_s_q8_1(
                    vgate + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                tmp_up[i]   += vec_dot_iq2_s_q8_1(
                    vup   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp_gate[i] = warp_reduce_sum(tmp_gate[i]);
        tmp_up[i]   = warp_reduce_sum(tmp_up[i]);
    }

    if (threadIdx.x < c_rows_per_block && (uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        const int r = row0 + threadIdx.x;
        // SiLU(gate) * up, 写到 per-expert output [r * n_experts + token_idx]
        const float g = tmp_gate[threadIdx.x];
        const float u = tmp_up[threadIdx.x];
        dst[token_idx * nrows_x + r] = (g / (1.0f + expf(-g))) * u;
    }
}

// ============================================================
// Host wrappers — MoE down (P0-A)
// ============================================================
template <typename block_t, int block_bytes, int qk, int qi, int vdr>
static inline int launch_moe_down_template(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 2;
    int nrows_x = n_embd;
    int ncols_x = n_ff;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_mul_mat_vec_q_moe_kernel<block_t, block_bytes, qk, qi, vdr, rows_per_block>
        <<<grid, block, 0, stream>>>(
            vx, vy, expert_indices, scratch,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    int sum_threads = 256;
    int sum_blocks = (n_embd + sum_threads - 1) / sum_threads;
    moe_cuda_weighted_sum_kernel
        <<<sum_blocks, sum_threads, 0, stream>>>(
            scratch, expert_weights, y, n_embd, n_experts);

    return cudaGetLastError();
}

// Host wrapper for weighted sum kernel (used by 2-warp down paths)
extern "C" int moe_cuda_weighted_sum(
    const float* dst_per_expert, const float* expert_weights, float* y,
    int n_embd, int n_experts)
{
    int sum_threads = 256;
    int sum_blocks = (n_embd + sum_threads - 1) / sum_threads;
    cudaStream_t stream = moe_cuda_current_stream();
    moe_cuda_weighted_sum_kernel
        <<<sum_blocks, sum_threads, 0, stream>>>(
            dst_per_expert, expert_weights, y, n_embd, n_experts);
    return (int)cudaGetLastError();
}

// IQ3_S wrapper: 110B block, qi = QK_K/(4*QR3_S) = 16, vdr = 2
extern "C" int moe_cuda_mmvq_moe_iq3s(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts)
{
    return launch_moe_down_template<block_iq3_s, 110, QK_K, 16, 2>(
        vx, vy, expert_indices, expert_weights, y, scratch,
        n_embd, n_ff, n_blocks, n_experts);
}

// IQ4_XS wrapper: 136B block, qi = QK_K/(4*QR4_XS) = 32, vdr = 4
extern "C" int moe_cuda_mmvq_moe_iq4xs(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts)
{
    return launch_moe_down_template<block_iq4_xs, 136, QK_K, 32, 4>(
        vx, vy, expert_indices, expert_weights, y, scratch,
        n_embd, n_ff, n_blocks, n_experts);
}

// IQ2_S down host wrapper
extern "C" int moe_cuda_mmvq_moe_iq2s(
    const void* vx, const void* vy,
    const int* expert_indices, const float* expert_weights,
    float* y, float* scratch,
    int n_embd, int n_ff, int n_blocks, int n_experts)
{
    return launch_moe_down_template<block_iq2_s, 82, QK_K, 16, 2>(
        vx, vy, expert_indices, expert_weights, y, scratch,
        n_embd, n_ff, n_blocks, n_experts);
}

template <typename block_t, int block_bytes, int qk, int qi, int vdr, int c_rows_per_block, int c_nwarps_per_expert>
__launch_bounds__(256, 1)   // 4 expert/block × 2 warp/expert × 32 thread = 256 thread
__global__ void moe_cuda_fused_gate_up_silu_moe_2w_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const void* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int stride_col_y,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * c_nwarps_per_expert * warp_size / qi;

    // 关键: 全局 expert_idx 必须加 blockIdx.y * n_experts_per_block 偏移 (同 down 2w kernel).
    //   n_experts ≤ 4 时 grid.y=1, 偏移为 0; n_experts > 4 时多 block 分别索引不同 expert.
    //   gate+up kernel 中 vy (x_q8) 是所有 expert 共享的单一向量, 无需偏移;
    //   只有 expert_indices[expert_idx] 和 dst[expert_idx * nrows_x + r] 需要全局偏移 (per-expert 连续).
    constexpr int c_n_experts_per_block = 4;
    const int expert_idx = blockIdx.y * c_n_experts_per_block + threadIdx.y / c_nwarps_per_expert;
    const int warp_in_expert = threadIdx.y % c_nwarps_per_expert;
    // 关键: kbx 循环用 expert 内的线程索引 (同 down 2w kernel 修复)
    const int tid_in_expert = warp_in_expert * warp_size + threadIdx.x;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    // 关键: 不能 early return, 否则 __syncthreads() 会死锁
    const bool valid_expert = (expert_idx < ncols_dst);

    float tmp_gate[c_rows_per_block] = {0.0f};
    float tmp_up[c_rows_per_block]   = {0.0f};

    if (valid_expert) {
        const int expert_id = expert_indices[expert_idx];

        const unsigned char* vgate = (const unsigned char*)vgate_ptr
            + (size_t)expert_id * stride_channel_x
            + (size_t)row0 * stride_row_x;
        const unsigned char* vup = (const unsigned char*)vup_ptr
            + (size_t)expert_id * stride_channel_x
            + (size_t)row0 * stride_row_x;

        const block_q8_1* vy = (const block_q8_1*)vy_ptr;

        for (int kbx = tid_in_expert / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (tid_in_expert % (qi / vdr));

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if constexpr (sizeof(block_t) == sizeof(block_iq3_xxs)) {
                    tmp_gate[i] += vec_dot_iq3_xxs_q8_1(
                        vgate + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                    tmp_up[i]   += vec_dot_iq3_xxs_q8_1(
                        vup   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                } else if constexpr (sizeof(block_t) == sizeof(block_iq3_s)) {
                    tmp_gate[i] += vec_dot_iq3_s_q8_1(
                        vgate + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                    tmp_up[i]   += vec_dot_iq3_s_q8_1(
                        vup   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                } else if constexpr (sizeof(block_t) == sizeof(block_iq4_xs)) {
                    tmp_gate[i] += vec_dot_iq4_xs_q8_1(
                        vgate + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                    tmp_up[i]   += vec_dot_iq4_xs_q8_1(
                        vup   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                } else if constexpr (sizeof(block_t) == sizeof(block_iq2_s)) {
                    tmp_gate[i] += vec_dot_iq2_s_q8_1(
                        vgate + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                    tmp_up[i]   += vec_dot_iq2_s_q8_1(
                        vup   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
                }
            }
        }
    }

    // cross-warp reduce: 所有线程必须到达 __syncthreads()
    if constexpr (c_nwarps_per_expert > 1) {
        __shared__ float tmp_shared_gate[8][32 * c_rows_per_block];
        __shared__ float tmp_shared_up  [8][32 * c_rows_per_block];

        {
            const int base = threadIdx.x;
            #pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp_shared_gate[threadIdx.y][base + i * warp_size] = tmp_gate[i];
                tmp_shared_up  [threadIdx.y][base + i * warp_size] = tmp_up[i];
            }
        }
        __syncthreads();

        if (valid_expert && warp_in_expert == 0) {
            #pragma unroll
            for (int l = 1; l < c_nwarps_per_expert; ++l) {
                const int base = threadIdx.x;
                #pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp_gate[i] += tmp_shared_gate[threadIdx.y + l][base + i * warp_size];
                    tmp_up[i]   += tmp_shared_up  [threadIdx.y + l][base + i * warp_size];
                }
            }
        }
    }

    // warp reduce + 写回 (仅对 valid expert 的 warp 0)
    if (valid_expert && warp_in_expert == 0) {
        #pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                tmp_gate[i] += __shfl_xor_sync(0xffffffff, tmp_gate[i], offset);
                tmp_up[i]   += __shfl_xor_sync(0xffffffff, tmp_up[i],   offset);
            }
        }

        if (threadIdx.x < c_rows_per_block &&
            (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
            const int r = row0 + threadIdx.x;
            const float g = tmp_gate[threadIdx.x];
            const float u = tmp_up[threadIdx.x];
            const float act = (g / (1.0f + expf(-g))) * u;
            dst[expert_idx * nrows_x + r] = act;
        }
    }
}

extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3s(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int nwarps_per_expert = 2;
    constexpr int rows_per_block = 2;
    constexpr int n_experts_per_block = 4;   // top_k=4, 4 expert × 2 warp = 8 thread.y
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * 110;   // IQ3_S block bytes
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    int nblocks_experts = (n_experts + n_experts_per_block - 1) / n_experts_per_block;
    dim3 grid(nblocks_rows, nblocks_experts, 1);
    dim3 block(32, n_experts_per_block * nwarps_per_expert, 1);  // 32, 8
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_2w_kernel<block_iq3_s, 110, QK_K, 16, 2, rows_per_block, nwarps_per_expert>
        <<<grid, block, 0, stream>>>(
            vgate, vup, vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    return (int)cudaGetLastError();
}

extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq4xs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int nwarps_per_expert = 2;
    constexpr int rows_per_block = 2;
    constexpr int n_experts_per_block = 4;   // top_k ≤ 8, 4 expert × 2 warp = 8 thread.y
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * 136;  // IQ4_XS block bytes
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    int nblocks_experts = (n_experts + n_experts_per_block - 1) / n_experts_per_block;
    dim3 grid(nblocks_rows, nblocks_experts, 1);
    dim3 block(32, n_experts_per_block * nwarps_per_expert, 1);  // (32, 8) = 256 thread
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_2w_kernel<block_iq4_xs, 136, QK_K, 32, 4, rows_per_block, nwarps_per_expert>
        <<<grid, block, 0, stream>>>(
            vgate, vup, vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    return (int)cudaGetLastError();
}

// P3.9 2W gate+up IQ3_XXS: 2-warp 协作 1 expert.
//   对比 v8 (block=(32,4), blocks_per_iter=16 > blocks_per_row_x=8 → 50% 线程空闲):
//     2W block=(32,8)=256 thread, blocks_per_iter = 2*2*32/16 = 8 = blocks_per_row_x
//     → 1 iter 100% 线程利用, 4 expert 并行 (vs v8 j-loop 串行).
//   预期: v8 123μs → 2W 40-60μs.
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_2w_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int nwarps_per_expert = 2;
    constexpr int rows_per_block = 2;
    constexpr int n_experts_per_block = 4;   // top_k ≤ 8, 4 expert × 2 warp = 8 thread.y
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * 98;   // IQ3_XXS block bytes
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    int nblocks_experts = (n_experts + n_experts_per_block - 1) / n_experts_per_block;
    dim3 grid(nblocks_rows, nblocks_experts, 1);
    dim3 block(32, n_experts_per_block * nwarps_per_expert, 1);  // (32, 8) = 256 thread
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_2w_kernel<block_iq3_xxs, 98, QK_K, 16, 2, rows_per_block, nwarps_per_expert>
        <<<grid, block, 0, stream>>>(
            vgate, vup, vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    return (int)cudaGetLastError();
}

// ============================================================
// Host wrappers — MoE fused gate+up+SiLU (P0-B)
// ============================================================
template <typename block_t, int block_bytes, int qk, int qi, int vdr>
static inline int launch_moe_fused_gate_up_silu_template(
    const void* vgate, const void* vup,
    const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows,
    int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 2;
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_kernel<block_t, block_bytes, qk, qi, vdr, rows_per_block>
        <<<grid, block, 0, stream>>>(
            vgate, vup, vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x, stride_col_y,
            n_experts);

    return cudaGetLastError();
}

// IQ3_XXS wrapper: 98B block, qi = QK_K/16 = 16, vdr = 2
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    return launch_moe_fused_gate_up_silu_template<block_iq3_xxs, 98, QK_K, 16, 2>(
        vgate, vup, vy, expert_indices, dst, n_cols_x, n_rows, n_blocks, n_experts);
}

extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_iq3s(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    return launch_moe_fused_gate_up_silu_template<block_iq3_s, 110, QK_K, 16, 2>(
        vgate, vup, vy, expert_indices, dst, n_cols_x, n_rows, n_blocks, n_experts);
}

extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_iq4xs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    return launch_moe_fused_gate_up_silu_template<block_iq4_xs, 136, QK_K, 32, 4>(
        vgate, vup, vy, expert_indices, dst, n_cols_x, n_rows, n_blocks, n_experts);
}

// IQ2_S gate+up host wrapper
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_iq2s(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    return launch_moe_fused_gate_up_silu_template<block_iq2_s, 82, QK_K, 16, 2>(
        vgate, vup, vy, expert_indices, dst, n_cols_x, n_rows, n_blocks, n_experts);
}

// ============================================================
// P0-B v2: IQ3_XXS Fused gate+up+SiLU MoE kernel
// 优化:
//   1) gate 和 up 在 sub-block 级别融合 dot product,
//      共享同一组 Q8_1 (u0/u1) 的 __dp4a 输入
//   2) 192 threads (6 warps) per block — 精确匹配 top_k=6
//   3) Q8_1 数据通过 __ldg 缓存到 L1 (代替 6× 重复 global 读)
// ============================================================
template <int c_rows_per_block>
__launch_bounds__(192, 1)
__global__ void moe_cuda_fused_gate_up_silu_moe_v2_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const block_q8_1* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int ncols_dst)
{
    constexpr int qk = QK_K;            // 256
    constexpr int qi = 16;              // IQ3_XXS qi
    constexpr int vdr = 2;
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;  // 4
    constexpr int qs_per_subblock = QK8_1;  // 32

    const int token_idx = threadIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int expert_id = expert_indices[token_idx];

    // gate / up weight base, byte pointers (per-row stride)
    const unsigned char* vgate_byte = (const unsigned char*)vgate_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;
    const unsigned char* vup_byte = (const unsigned char*)vup_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    float tmp_gate[c_rows_per_block] = {0.0f};
    float tmp_up[c_rows_per_block]   = {0.0f};

    // kbx loop — 32 线程拆 4 组, 每组 8 线程处理 1 个 kbx
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

        // 预取 Q8_1 sub-block (每个 thread 读自己的 sub-block, threadIdx.x % 8 决定)
        //   IQ3_XXS block 包含 8 个 Q8_1 sub-block, 每 thread 负责其中一个.
        //   6 warps 共享 L1 cache, 故此 __ldg 命中率高.
        const int sub_idx = threadIdx.x % 8;
        const block_q8_1* bq8_1 = &vy_ptr[kby + sub_idx];
        const __half2 q8_ds = __ldg(&bq8_1->ds);
        const float q8_d = __low2float(q8_ds);

        // 预读 Q8_1 qs 到 registers (8 个 int32 = qs[0..31])
        // l0 内层循环 = 0,2,4,6 → 需 u0=qs[l0+0..l0+3], u1=qs[l0+4..l0+7]
        // 即 qs[0..3],qs[4..7],qs[8..11],qs[12..15],qs[16..19],qs[20..23],qs[24..27],qs[28..31]
        int q8_u[8];
        q8_u[0] = __ldg((const int*)&bq8_1->qs[0]);
        q8_u[1] = __ldg((const int*)&bq8_1->qs[4]);
        q8_u[2] = __ldg((const int*)&bq8_1->qs[8]);
        q8_u[3] = __ldg((const int*)&bq8_1->qs[12]);
        q8_u[4] = __ldg((const int*)&bq8_1->qs[16]);
        q8_u[5] = __ldg((const int*)&bq8_1->qs[20]);
        q8_u[6] = __ldg((const int*)&bq8_1->qs[24]);
        q8_u[7] = __ldg((const int*)&bq8_1->qs[28]);

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            const block_iq3_xxs* bq3_g = (const block_iq3_xxs*)(vgate_byte + (size_t)i * stride_row_x) + kbx;
            const block_iq3_xxs* bq3_u = (const block_iq3_xxs*)(vup_byte   + (size_t)i * stride_row_x) + kbx;

            // 预读 gate / up qs 数据
            const int2 q3_packed_g = make_int2(get_int_b2(bq3_g->qs, kqs), get_int_b2(bq3_g->qs, kqs + 1));
            const int2 q3_packed_u = make_int2(get_int_b2(bq3_u->qs, kqs), get_int_b2(bq3_u->qs, kqs + 1));
            const uint8_t* q3_g = (const uint8_t*)&q3_packed_g;
            const uint8_t* q3_u = (const uint8_t*)&q3_packed_u;
            const uint32_t aux32_g = get_int_b2(bq3_g->qs, QK_K / 16 + kqs / 2);
            const uint32_t aux32_u = get_int_b2(bq3_u->qs, QK_K / 16 + kqs / 2);

            int sumi_g = 0, sumi_u = 0;

#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                // gate
                const int2 grid_pos_g = make_int2(c_iq3xxs_grid[q3_g[l0 + 0]], c_iq3xxs_grid[q3_g[l0 + 1]]);
                const uint32_t signs_g = unpack_ksigns(aux32_g >> (7 * l0 / 2));
                const int signs0_g = __vcmpne4(signs_g & 0x08040201, 0);
                const int grid_l_g = __vsub4(grid_pos_g.x ^ signs0_g, signs0_g);
                const int signs1_g = __vcmpne4(signs_g & 0x80402010, 0);
                const int grid_h_g = __vsub4(grid_pos_g.y ^ signs1_g, signs1_g);
                // 选 q8_u 索引: l0=0,2,4,6 → q8_u[l0], q8_u[l0+1]
                const int u0_g = q8_u[l0 + 0];
                const int u1_g = q8_u[l0 + 1];
                sumi_g = __dp4a(grid_l_g, u0_g, sumi_g);
                sumi_g = __dp4a(grid_h_g, u1_g, sumi_g);

                // up (共享 u0/u1)
                const int2 grid_pos_u = make_int2(c_iq3xxs_grid[q3_u[l0 + 0]], c_iq3xxs_grid[q3_u[l0 + 1]]);
                const uint32_t signs_u = unpack_ksigns(aux32_u >> (7 * l0 / 2));
                const int signs0_u = __vcmpne4(signs_u & 0x08040201, 0);
                const int grid_l_u = __vsub4(grid_pos_u.x ^ signs0_u, signs0_u);
                const int signs1_u = __vcmpne4(signs_u & 0x80402010, 0);
                const int grid_h_u = __vsub4(grid_pos_u.y ^ signs1_u, signs1_u);
                sumi_u = __dp4a(grid_l_u, u0_g, sumi_u);
                sumi_u = __dp4a(grid_h_u, u1_g, sumi_u);
            }

            // scale
            const int ls_g = aux32_g >> 28;
            sumi_g = (ls_g * sumi_g + sumi_g / 2) / 2;
            const float d_g = __half2float(bq3_g->d) * q8_d;
            tmp_gate[i] += d_g * sumi_g;

            const int ls_u = aux32_u >> 28;
            sumi_u = (ls_u * sumi_u + sumi_u / 2) / 2;
            const float d_u = __half2float(bq3_u->d) * q8_d;
            tmp_up[i] += d_u * sumi_u;
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp_gate[i] = warp_reduce_sum(tmp_gate[i]);
        tmp_up[i]   = warp_reduce_sum(tmp_up[i]);
    }

    if (threadIdx.x < c_rows_per_block && (uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        const int r = row0 + threadIdx.x;
        const float g = tmp_gate[threadIdx.x];
        const float u = tmp_up[threadIdx.x];
        dst[token_idx * nrows_x + r] = (g / (1.0f + expf(-g))) * u;
    }
}

// Host wrapper
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v2_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 2;
    constexpr int block_bytes = 98;  // IQ3_XXS block size
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_v2_iq3xxs_kernel<rows_per_block>
        <<<grid, block, 0, stream>>>(
            vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x,
            n_experts);

    return cudaGetLastError();
}

// ============================================================
// P0-B v3: IQ3_XXS Fused gate+up+SiLU MoE kernel — 进一步优化
//   在 v2 基础上:
//   1) rows_per_block = 4 (v2 是 2): grid 减半, 提升 per-block 算术强度
//   2) Q8_1 一次性加载到 shared memory, 6 warps 共享, 消除 6× L1 redundant 读
//   3) 使用 __ldg 读 weight, 通过 L2 缓存
//   4) __syncthreads() 仅 1 次 (Q8 加载后)
// ============================================================
template <int c_rows_per_block>
__global__ void moe_cuda_fused_gate_up_silu_moe_v3_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const block_q8_1* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int ncols_dst)
{
    constexpr int qk = QK_K;            // 256
    constexpr int qi = 16;              // IQ3_XXS qi
    constexpr int vdr = 2;
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;  // 4
    // 32 sub-blocks × 36 bytes = 1152 bytes Q8_1 smem
    constexpr int smem_q8_ints = 32 * 36 / 4;  // 288 int32

    const int token_idx = threadIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int expert_id = expert_indices[token_idx];

    // gate / up weight base, byte pointers (per-row stride)
    const unsigned char* vgate_byte = (const unsigned char*)vgate_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;
    const unsigned char* vup_byte = (const unsigned char*)vup_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    // 动态共享内存: Q8_1 sub-blocks (外部 launcher 指定大小)
    extern __shared__ int s_q8[];

    float tmp_gate[c_rows_per_block] = {0.0f};
    float tmp_up[c_rows_per_block]   = {0.0f};

    // kbx loop
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        // 计算 iter 内 kby 范围起点 (kbx_min * 8), 所有 32 个 sub-block 在 smem 中连续
        //   iter 0: kby=0..31, iter 1: kby=32..63, ...
        const int kby_min = (kbx - threadIdx.x / (qi / vdr)) * (qk / QK8_1);

        // 协作加载 Q8_1 到 smem
        // 32 sub-blocks × 36 bytes = 1152 bytes = 288 int32
        // warp 0 的 32 threads 协作, 每线程加载 1 个 sub-block (9 int32) 到 smem[tid*9..]
        if (threadIdx.y == 0) {
            const int tid = threadIdx.x;  // 0..31
            const block_q8_1* bq8_1 = &vy_ptr[kby_min + tid];
            int* smem_dst = s_q8 + tid * 9;
            const int* g_src = (const int*)bq8_1;
            #pragma unroll
            for (int j = 0; j < 9; ++j) {
                smem_dst[j] = __ldg(&g_src[j]);
            }
        }
        __syncthreads();

        // 从 smem 读 Q8_1
        //   每个 thread 读取自己的 sub-block (sub-block 索引 = threadIdx.x):
        //     - IQ3 block 编号 = threadIdx.x / 8
        //     - sub-block within IQ3 = threadIdx.x % 8
        //   smem 中 sub-block t 位于 s_q8[t*9..t*9+9]
        const int sub_block_base = threadIdx.x * 9;  // = (kbx_local * 8 + (tid%8)) * 9 = tid * 9
        const int kqs = vdr * (threadIdx.x % 8);

        // 读 ds (取当前 sub-block 的 d, 每个 Q8_1 sub-block 有自己的 d)
        const float q8_d = __half2float(__low2half(*(const __half2*)&s_q8[sub_block_base + 0]));

        // 预读 Q8_1 qs 到 registers (8 个 int32 = qs[0..31])
        // l0 内层循环 = 0,2,4,6 → 需 u0=qs[l0+0..l0+3], u1=qs[l0+4..l0+7]
        int q8_u[8];
        q8_u[0] = s_q8[sub_block_base + 1];   // qs[0..3]
        q8_u[1] = s_q8[sub_block_base + 2];   // qs[4..7]
        q8_u[2] = s_q8[sub_block_base + 3];   // qs[8..11]
        q8_u[3] = s_q8[sub_block_base + 4];   // qs[12..15]
        q8_u[4] = s_q8[sub_block_base + 5];   // qs[16..19]
        q8_u[5] = s_q8[sub_block_base + 6];   // qs[20..23]
        q8_u[6] = s_q8[sub_block_base + 7];   // qs[24..27]
        q8_u[7] = s_q8[sub_block_base + 8];   // qs[28..31]

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            const block_iq3_xxs* bq3_g = (const block_iq3_xxs*)(vgate_byte + (size_t)i * stride_row_x) + kbx;
            const block_iq3_xxs* bq3_u = (const block_iq3_xxs*)(vup_byte   + (size_t)i * stride_row_x) + kbx;

            // 预读 gate / up qs 数据 (使用 get_int_b2 避免 2-byte 偏移导致 int 读不对齐)
            const int2 q3_packed_g = make_int2(get_int_b2(bq3_g->qs, kqs), get_int_b2(bq3_g->qs, kqs + 1));
            const int2 q3_packed_u = make_int2(get_int_b2(bq3_u->qs, kqs), get_int_b2(bq3_u->qs, kqs + 1));
            const uint8_t* q3_g = (const uint8_t*)&q3_packed_g;
            const uint8_t* q3_u = (const uint8_t*)&q3_packed_u;
            const uint32_t aux32_g = get_int_b2(bq3_g->qs, QK_K / 16 + kqs / 2);
            const uint32_t aux32_u = get_int_b2(bq3_u->qs, QK_K / 16 + kqs / 2);

            int sumi_g = 0, sumi_u = 0;

#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                // gate
                const int2 grid_pos_g = make_int2(c_iq3xxs_grid[q3_g[l0 + 0]], c_iq3xxs_grid[q3_g[l0 + 1]]);
                const uint32_t signs_g = unpack_ksigns(aux32_g >> (7 * l0 / 2));
                const int signs0_g = __vcmpne4(signs_g & 0x08040201, 0);
                const int grid_l_g = __vsub4(grid_pos_g.x ^ signs0_g, signs0_g);
                const int signs1_g = __vcmpne4(signs_g & 0x80402010, 0);
                const int grid_h_g = __vsub4(grid_pos_g.y ^ signs1_g, signs1_g);
                // 选 q8_u 索引: l0=0,2,4,6 → q8_u[l0], q8_u[l0+1]
                const int u0_g = q8_u[l0 + 0];
                const int u1_g = q8_u[l0 + 1];
                sumi_g = __dp4a(grid_l_g, u0_g, sumi_g);
                sumi_g = __dp4a(grid_h_g, u1_g, sumi_g);

                // up (shared u0/u1)
                const int2 grid_pos_u = make_int2(c_iq3xxs_grid[q3_u[l0 + 0]], c_iq3xxs_grid[q3_u[l0 + 1]]);
                const uint32_t signs_u = unpack_ksigns(aux32_u >> (7 * l0 / 2));
                const int signs0_u = __vcmpne4(signs_u & 0x08040201, 0);
                const int grid_l_u = __vsub4(grid_pos_u.x ^ signs0_u, signs0_u);
                const int signs1_u = __vcmpne4(signs_u & 0x80402010, 0);
                const int grid_h_u = __vsub4(grid_pos_u.y ^ signs1_u, signs1_u);
                sumi_u = __dp4a(grid_l_u, u0_g, sumi_u);
                sumi_u = __dp4a(grid_h_u, u1_g, sumi_u);
            }

            // scale
            const int ls_g = aux32_g >> 28;
            sumi_g = (ls_g * sumi_g + sumi_g / 2) / 2;
            const float d_g = __half2float(bq3_g->d) * q8_d;
            tmp_gate[i] += d_g * sumi_g;

            const int ls_u = aux32_u >> 28;
            sumi_u = (ls_u * sumi_u + sumi_u / 2) / 2;
            const float d_u = __half2float(bq3_u->d) * q8_d;
            tmp_up[i] += d_u * sumi_u;
        }
        __syncthreads();  // 确保 smem 不被下一 iter 覆盖前已读完
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp_gate[i] = warp_reduce_sum(tmp_gate[i]);
        tmp_up[i]   = warp_reduce_sum(tmp_up[i]);
    }

    if (threadIdx.x < c_rows_per_block && (uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        const int r = row0 + threadIdx.x;
        const float g = tmp_gate[threadIdx.x];
        const float u = tmp_up[threadIdx.x];
        dst[token_idx * nrows_x + r] = (g / (1.0f + expf(-g))) * u;
    }
}

// Host wrapper v3: 4 rows per block + dynamic smem
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v3_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 4;
    constexpr int block_bytes = 98;  // IQ3_XXS block size
    constexpr int smem_bytes = 32 * 36;  // 32 Q8_1 sub-blocks
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);
    cudaStream_t stream = moe_cuda_current_stream();

    // 调试: 在 launch 前同步, 获取真实错误
    cudaError_t e0 = cudaGetLastError();

    moe_cuda_fused_gate_up_silu_moe_v3_iq3xxs_kernel<rows_per_block>
        <<<grid, block, smem_bytes, stream>>>(
            vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x,
            n_experts);

    cudaError_t e1 = cudaGetLastError();
    if (e1 != 0) {
        return (int)e1;  // 716 = cudaErrorInvalidValue
    }
    return (int)e0;
}

// ============================================================
// P0-B v4: IQ3_XXS Fused gate+up+SiLU MoE kernel — 行数=1 极致并发
//   优化: v3 用 rows_per_block=4 + smem Q8, 但单 warp 加载 Q8 让 75% 线程空转;
//        grid 只有 n_ff/4=256 blocks, SM 利用率不足 (256/96 = 2.67 blocks/SM).
//   v4 关键改动:
//     1) rows_per_block=1: grid 翻 4 倍 (n_ff=1024 blocks), SM 利用率 10.7 blocks/SM
//     2) 取消 smem: 1 行只有 8 个 Q8 sub-block, 32 thread 各读 1 sub-block 到 register
//        就够, smem 反而引入 __syncthreads 延迟
//     3) 复用 v1 模板的 vec_dot_iq3_xxs_q8_1 (8 DP4A per call) — 已最优
//   预期: 122μs (v3) → 30-50μs (v4), 对标 llama-cli fused GLU ~38μs
// P3.3: launch_bounds 256→128 对标 llama.cpp nwarps=4 × 32 = 128 thread, 1 block/SM.
//   改动后, 1 block/SM, register budget 放松, vec_dot 编译期展开更激进.
// ============================================================
template <int c_rows_per_block>
__launch_bounds__(128, 1)
__global__ void moe_cuda_fused_gate_up_silu_moe_v4_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const block_q8_1* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int qi = 16;          // IQ3_XXS qi
    constexpr int vdr = 2;          // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t token_idx = threadIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / QK_K;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int expert_id = expert_indices[token_idx];

    // gate 和 up 权重并列, stride 相同 (同 dtype, 同一 expert 块)
    const unsigned char* vgate_byte = (const unsigned char*)vgate_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;
    const unsigned char* vup_byte = (const unsigned char*)vup_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    // Q8_1 输入: 所有 expert 共享同一份 (per-expert contiguous 32 sub-blocks / kbx)
    const block_q8_1* vy = vy_ptr;

    float tmp_gate[c_rows_per_block] = {0.0f};
    float tmp_up[c_rows_per_block]   = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        // TMA 优化: 预取下一个 kbx 迭代的 weight 到 L2 cache, 隐藏 gmem 延迟.
        // IQ3_XXS block=98B 不 16B 对齐, 无法用 cp.async.cg 16B;
        // 用 prefetch.global.L2 hint 替代, 不需要 smem/sync.
        // 每组 (qi/vdr=8 thread) 只第 1 个 thread 发 prefetch, 避免冗余.
        const int next_kbx = kbx + blocks_per_iter;
        if (next_kbx < blocks_per_row_x && (threadIdx.x % (qi / vdr)) == 0) {
            const unsigned char* next_gate_addr = vgate_byte + (size_t)next_kbx * sizeof(block_iq3_xxs);
            const unsigned char* next_up_addr   = vup_byte   + (size_t)next_kbx * sizeof(block_iq3_xxs);
            asm volatile("prefetch.global.L2 [%0];" : : "l"(next_gate_addr));
            asm volatile("prefetch.global.L2 [%0];" : : "l"(next_up_addr));
        }

        const int kby = kbx * (QK_K / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp_gate[i] += vec_dot_iq3_xxs_q8_1(
                vgate_byte + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            tmp_up[i]   += vec_dot_iq3_xxs_q8_1(
                vup_byte   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp_gate[i] = warp_reduce_sum(tmp_gate[i]);
        tmp_up[i]   = warp_reduce_sum(tmp_up[i]);
    }

    if (threadIdx.x < c_rows_per_block && (uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        const int r = row0 + threadIdx.x;
        // SiLU(gate) * up, 写到 per-expert output [r * n_experts + token_idx]
        const float g = tmp_gate[threadIdx.x];
        const float u = tmp_up[threadIdx.x];
        dst[token_idx * nrows_x + r] = (g / (1.0f + expf(-g))) * u;
    }
}

// P3.3 v4-rpb2: rows_per_block=2 + 128 thread + 1 block/SM (完全对标 llama.cpp
//   calc_nwarps(IQ3_XXS, ncols_dst=4, GENERIC)=4 + calc_rows_per_block(4, GENERIC)=2)
//   v4 原版用 rows_per_block=1, grid 翻倍 (1024 blocks), 32 thread idle 50% on cols.
//   改 2 rows/block 后:
//     - grid 减半 (512 blocks) → 减少 launch/调度开销
//     - 128 thread = 4 warp × 32, nwarps=4 与 llama 一致
//     - __launch_bounds__(128, 1) 强制 1 block/SM (vs v4 原 256 thread 实际 2 block/SM)
//     - 没有 smem/cp.async, register-only tmp_gate[2]/tmp_up[2]
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v4_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 2;  // P3.3: 1 → 2, 对标 llama calc_rows_per_block
    constexpr int block_bytes = 98;  // IQ3_XXS block size
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_v4_iq3xxs_kernel<rows_per_block>
        <<<grid, block, 0, stream>>>(
            vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x,
            n_experts);

    cudaError_t e = cudaGetLastError();
    return (int)e;
}

// ============================================================
// P3.3 v6: IQ3_XXS Fused gate+up+SiLU — multi-warp 架构, 完全对标 llama.cpp
//   mul_mat_vec_q<type, ncols_dst=1, has_fusion=true>
//
//   v4/v5 的根因问题:
//     - v4: block=(32, n_experts=6), 每 expert 只 32 thread 做 vec_dot
//     - v5: block=(32, 4, 2)=256 thread, 但 threadIdx.y=expert, 每个 expert 仍只 1 warp
//     - llama.cpp: block=(nwarps*32, ncols_dst=1)=(128, 1), 4 warp 协作算同一行
//       expert 并行由 grid.y 承载, threadIdx.y=warp_id
//
//   v6 关键改动 (与 llama.cpp 1:1 对齐):
//     1) block = (32, nwarps=4, 1) = 128 thread — 4 warp 协作算 1 行
//     2) expert 并行走 grid.y — n_experts 个 block 独立跑, 无 atomic
//     3) rows_per_block=1, grid.x = n_rows — 每 block 处理 1 行 1 expert
//     4) 4 warp 各算 partial sum → smem reduce → warp 0 写回
//     5) gate+up 在同一 kbx 遍历内同时算, Q8_1 只读 1 次
//     6) SiLU(gate) * up 在 warp 0 写回前完成
//
//   对标 llama.cpp mmvq.cu:475-674:
//     - tmp[ncols_dst][rows_per_block] → tmp_up[1], tmp_gate[1]
//     - tmp_shared[nwarps-1][ncols_dst][rows_per_block][warp_size] → smem
//     - warp 0 做 final reduce + GLU + 写回
// ============================================================
// v6: expert 并行走 grid.y, 1 warp/block — 对标 llama.cpp mul_mat_vec_q<type,1,true>
//   但适配 MoE 小问题规模 (blocks_per_row_x=8):
//     - nwarps=1: blocks_per_iter=4, 2 迭代, 32/32 线程 100% 利用
//     - nwarps=4 (原 v6): blocks_per_iter=16 > blocks_per_row_x=8 → 50% 线程空闲
//   expert 放 grid.y 而非 threadIdx.y → block 只有 32 线程, 最大化 SM occupancy
//   无 smem/cross-warp 开销, 纯 warp_reduce
template <int c_rows_per_block>
__global__ void moe_cuda_fused_gate_up_silu_moe_v6_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const block_q8_1* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int n_experts)
{
    constexpr int warp_size = 32;
    constexpr int qi = 16;          // IQ3_XXS qi
    constexpr int vdr = 2;          // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int blocks_per_iter = vdr * warp_size / qi;  // =4

    const int row0 = c_rows_per_block * blockIdx.x;

    // expert 由 grid.y 承载
    const int expert_idx = blockIdx.y;
    const int expert_id = expert_indices[expert_idx];

    const int blocks_per_row_x = ncols_x / QK_K;

    if (row0 >= nrows_x) return;

    const unsigned char* vgate_base = (const unsigned char*)vgate_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;
    const unsigned char* vup_base = (const unsigned char*)vup_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    const block_q8_1* vy = vy_ptr;

    float tmp_up[c_rows_per_block]   = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK_K / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp_up[i]   += vec_dot_iq3_xxs_q8_1(
                vup_base   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            tmp_gate[i] += vec_dot_iq3_xxs_q8_1(
                vgate_base + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
        }
    }

    // warp-level reduce only — 无 smem, 无 __syncthreads
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp_up[i]   = warp_reduce_sum(tmp_up[i]);
        tmp_gate[i] = warp_reduce_sum(tmp_gate[i]);
    }

    if (threadIdx.x < c_rows_per_block &&
        (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        const int r = row0 + threadIdx.x;
        const float g = tmp_gate[threadIdx.x];
        const float u = tmp_up[threadIdx.x];
        const float silu_g = g / (1.0f + expf(-g));
        dst[expert_idx * nrows_x + r] = silu_g * u;
    }
}

// v6 host wrapper: block=(32,1,1), grid=(n_rows, n_experts)
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v6_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 1;
    constexpr int block_bytes = 98;
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, n_experts, 1);
    dim3 block(32, 1, 1);   // 1 warp, expert 并行走 grid.y
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_v6_iq3xxs_kernel<rows_per_block>
        <<<grid, block, 0, stream>>>(
            vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x,
            n_experts);

    cudaError_t e = cudaGetLastError();
    return (int)e;
}

// ============================================================
// P1-D v5: IQ3_XXS Fused gate+up+SiLU MoE kernel — smem Q8_1 共享 + 2 row/block
//   优化目标: 进一步榨干 v4 的 Q8_1 冗余读与单行 register 余量
//   v4 瓶颈分析:
//     - 4 warp (4 expert) 全部读同一 token 的 Q8_1, 实际 4× 冗余 gmem 读
//     - 1 row/block, 128 thread/block, register budget 只用 50%
//   v5 关键改动:
//     1) rows_per_block=2: 256 thread/block (8 warp × 32 = 4 expert × 2 row),
//        1 block/SM, 充分利用 register budget
//     2) smem 共享 Q8_1: 8 warp 全部读同一份 smem, 1× gmem 读 + 8× smem 读
//     3) cp.async 预取 Q8_1: 8 warp 协作分批 cp.async 加载 (单批 16B/thread),
//        边算边 load 隐藏 gmem latency
//     4) 复用 v1 模板的 vec_dot_iq3_xxs_q8_1 (8 DP4A per call) — 已最优
//   预期: 119.7μs (v4) → 80-100μs (v5), 实际收益待 nsys 验证
//   注意: 本 v5 优先于直接移植 llama.cpp mul_mat_vec_q_moe 模板 (后者改动 200KB+),
//        用最小化代码改动验证 smem + 2 row 设计是否有效
// ============================================================
template <int c_rows_per_block>
__launch_bounds__(256, 1)
__global__ void moe_cuda_fused_gate_up_silu_moe_v5_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const block_q8_1* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int qi = 16;          // IQ3_XXS qi
    constexpr int vdr = 2;          // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr int rows_per_block = c_rows_per_block;

    // Smem Q8_1 共享: 一个 block (8 warp) 共用同一份 Q8_1
    // ncols_x = 2048 → 64 sub-blocks × 36 bytes = 2304 bytes
    // 动态 smem 需在 launch 时指定大小
    extern __shared__ block_q8_1 smem_q8[];

    const uint32_t token_idx = threadIdx.y;   // 0..3 (expert)
    const uint32_t row_z    = threadIdx.z;    // 0..1 (row within block)
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / QK_K;
    const int n_q8_sub = ncols_x / QK8_1;     // = blocks_per_row_x * 8

    if (token_idx >= (uint32_t)ncols_dst) {
        return;
    }

    const int expert_id = expert_indices[token_idx];

    // gate 和 up 权重并列, stride 相同 (同 dtype, 同一 expert 块)
    const unsigned char* vgate_byte_base = (const unsigned char*)vgate_ptr
        + (size_t)expert_id * stride_channel_x;
    const unsigned char* vup_byte_base = (const unsigned char*)vup_ptr
        + (size_t)expert_id * stride_channel_x;

    // 协作 cp.async 加载 Q8_1 到 smem (8 warp × 32 thread = 256 thread 协作)
    // 每个 thread 加载 4 字节 (n_q8_sub=64, 64*36=2304 bytes / 256 thread = 9 bytes/thread)
    // 用 4 字节 cp.async, 每 thread 加载 9 bytes → 3 次 cp.async (12 bytes)
    // 注: 4 字节 cp.async 浪费 3 字节/thread = 768 bytes 总浪费, 但 cp.async 边界
    //     必须是 4 字节对齐且大小为 4/8/16, 这里 36 字节 (block_q8_1) 不是 4 倍数,
    //     所以需要 9 次 4 字节 transfer
    const int tid_in_block = threadIdx.x + threadIdx.y * warp_size + threadIdx.z * (warp_size * 4);
    const int n_threads = 256;
    const int bytes_per_load = 4;
    const int total_bytes = n_q8_sub * (int)sizeof(block_q8_1);  // 2304

    for (int off = tid_in_block * bytes_per_load;
         off < total_bytes;
         off += n_threads * bytes_per_load) {
        // cp.async 4 字节粒度 (sm_80+)
        // 注: 36 字节 block_q8_1 不是 4 倍数, 用 4 字节粒度是 wasted 但能用
        //     (block_q8_1 在 smem 中仍按 36 字节 stride 访问, 仅 base 4-byte 对齐)
        __pipeline_memcpy_async(
            (char*)smem_q8 + off,
            (const char*)vy_ptr + off,
            4
        );
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);  // 等待所有 Q8_1 加载完成
    __syncthreads();

    // 主计算循环: 每个 warp 处理 1 row × 1 expert
    // 当前 warp 负责 row=row0+row_z, 整行 8 kbx 的 gate+up dot
    const int my_row = row0 + (int)row_z;
    if (my_row >= nrows_x) {
        return;
    }

    const unsigned char* vgate_row = vgate_byte_base + (size_t)my_row * stride_row_x;
    const unsigned char* vup_row   = vup_byte_base + (size_t)my_row * stride_row_x;

    float tmp_gate = 0.0f;
    float tmp_up   = 0.0f;

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK_K / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

        // 从 smem 读 Q8_1 sub-blocks (vs v4 从 gmem/L1 读)
        tmp_gate += vec_dot_iq3_xxs_q8_1(
            vgate_row, &smem_q8[kby], kbx, kqs);
        tmp_up   += vec_dot_iq3_xxs_q8_1(
            vup_row,   &smem_q8[kby], kbx, kqs);
    }

    tmp_gate = warp_reduce_sum(tmp_gate);
    tmp_up   = warp_reduce_sum(tmp_up);

    if (threadIdx.x == 0) {
        const float g = tmp_gate;
        const float u = tmp_up;
        dst[token_idx * nrows_x + my_row] = (g / (1.0f + expf(-g))) * u;
    }
}

// Host wrapper v5: rows_per_block=2, smem Q8_1 共享
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v5_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 2;
    constexpr int block_bytes = 98;  // IQ3_XXS block size
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;
    int n_q8_sub = ncols_x / QK8_1;
    int smem_bytes = n_q8_sub * (int)sizeof(block_q8_1);  // 64 * 36 = 2304

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    // 256 thread = 32 (x) × 4 (y=expert) × 2 (z=row)
    dim3 block(32, n_experts, rows_per_block);
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_v5_iq3xxs_kernel<rows_per_block>
        <<<grid, block, smem_bytes, stream>>>(
            vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x,
            n_experts);

    cudaError_t e = cudaGetLastError();
    return (int)e;
}

// ============================================================
// P3.4 v7: IQ3_XXS Fused gate+up+SiLU — TRUE 4-warp 协作, 1:1 对标
//   llama.cpp mul_mat_vec_q<IQ3_XXS, 1, has_fusion=true, small_k=true>
//
//   v4/v6 瓶颈根因 (3.2x 慢于 llama-cli):
//     - v4: block=(32, n_experts), 1 warp/expert, blocks_per_iter=4
//           blocks_per_row_x=8 → 需要 2 轮 vec_dot (串行)
//     - v6: block=(32,1,1), 1 warp/block, 仍 2 轮 (不是真正多 warp 协作)
//     - llama.cpp: block=(32, 4)=128 thread, 4 warp 协作, blocks_per_iter=16
//           blocks_per_row_x=8 → 1 轮覆盖 (50% 线程活跃, 但 1 轮 vs 2 轮)
//
//   v7 关键改动 (与 llama.cpp mmvq.cu:475-675 1:1 对齐):
//     1) block=(32, nwarps=4)=128 thread, 4 warp 协作算同一组 rows
//     2) rows_per_block=4 (small_k: rows_per_block = nwarps)
//     3) blocks_per_iter = vdr * nwarps * warp_size / qi = 2*4*32/16 = 16
//     4) expert 并行走 grid.y (1 expert/block), 无 atomic
//     5) cross-warp shared memory reduce (tmp_shared[nwarps-1][rows][warp_size])
//     6) warp 0 汇总 + warp_reduce_sum + SiLU(gate)*up 写回
//
//   对比 v4:
//     - grid: (n_ff/2, 1)=768 blocks → (n_ff/4, n_experts)=2304 blocks (3x 更多 block, 更高 SM 占用)
//     - 迭代: 2 轮 → 1 轮 (halved sequential vec_dot)
//     - 每 thread vec_dot 调用: 2 rows × 2 轮 × 2(gate+up) = 8 → 4 rows × 1 轮 × 2 = 8 (相同)
//     - 但 4x 更多 thread 并行做 vec_dot → 隐藏 IQ3_XXS grid lookup 延迟
//
//   预期: 122μs (v4) → 50-70μs (v7), 接近 llama-cli 38μs
// ============================================================
template <int c_rows_per_block, int c_nwarps>
__launch_bounds__(c_nwarps * 32, 1)
__global__ void moe_cuda_fused_gate_up_silu_moe_v7_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const block_q8_1* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int qi = 16;       // IQ3_XXS qi
    constexpr int vdr = 2;       // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int blocks_per_iter = vdr * c_nwarps * warp_size / qi;  // = 16

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int expert_idx = blockIdx.y;
    const int expert_id = expert_indices[expert_idx];
    const int blocks_per_row_x = ncols_x / QK_K;

    if (row0 >= nrows_x) return;

    // gate/up 权重基址 (expert_id 选定, row0 偏移)
    const unsigned char* vgate_base = (const unsigned char*)vgate_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;
    const unsigned char* vup_base = (const unsigned char*)vup_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    const block_q8_1* vy = vy_ptr;

    // 每 thread 累积 c_rows_per_block 行的 gate/up partial sum
    float tmp_gate[c_rows_per_block] = {0.0f};
    float tmp_up[c_rows_per_block]   = {0.0f};

    // 多 warp 协作 vec_dot: 128 thread 并行, tid/8 选 kbx, 1 轮覆盖 8 blocks
    // (blocks_per_iter=16 > blocks_per_row_x=8, 50% 线程活跃但 1 轮完成)
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK_K / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp_gate[i] += vec_dot_iq3_xxs_q8_1(
                vgate_base + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
            tmp_up[i]   += vec_dot_iq3_xxs_q8_1(
                vup_base   + (size_t)i * stride_row_x, &vy[kby], kbx, kqs);
        }
    }

    // cross-warp reduce: warp 1..3 写 smem, warp 0 汇总 (对标 llama.cpp tmp_shared)
    __shared__ float tmp_shared_gate[c_nwarps - 1][c_rows_per_block][warp_size];
    __shared__ float tmp_shared_up[c_nwarps - 1][c_rows_per_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp_shared_gate[threadIdx.y - 1][i][threadIdx.x] = tmp_gate[i];
            tmp_shared_up[threadIdx.y - 1][i][threadIdx.x] = tmp_up[i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    // warp 0: 汇总所有 warp 的 partial sum
#pragma unroll
    for (int l = 0; l < c_nwarps - 1; ++l) {
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp_gate[i] += tmp_shared_gate[l][i][threadIdx.x];
            tmp_up[i]   += tmp_shared_up[l][i][threadIdx.x];
        }
    }

    // warp 内 reduce (32 thread → 1)
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp_gate[i] = warp_reduce_sum(tmp_gate[i]);
        tmp_up[i]   = warp_reduce_sum(tmp_up[i]);
    }

    // 写回: SiLU(gate) * up → dst[expert_idx * nrows_x + r] (per-expert 连续, 与 v6 一致)
    if (threadIdx.x < c_rows_per_block &&
        (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        const int r = row0 + threadIdx.x;
        const float g = tmp_gate[threadIdx.x];
        const float u = tmp_up[threadIdx.x];
        dst[expert_idx * nrows_x + r] = (g / (1.0f + expf(-g))) * u;
    }
}

// v7 host wrapper: block=(32, 4)=128 thread, grid=(n_rows/4, n_experts)
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v7_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 4;   // small_k: rows_per_block = nwarps
    constexpr int nwarps = 4;           // GENERIC table: IQ3_XXS, ncols_dst=1 → 4
    constexpr int block_bytes = 98;     // IQ3_XXS block size
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, n_experts, 1);
    dim3 block(32, nwarps, 1);   // 4 warp 协作, expert 并行走 grid.y
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_v7_iq3xxs_kernel<rows_per_block, nwarps>
        <<<grid, block, 0, stream>>>(
            vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x,
            n_experts);  // ncols_dst = n_experts (row-major 与 v4 一致)

    cudaError_t e = cudaGetLastError();
    return (int)e;
}

// ============================================================
// P3.7 v8: IQ3_XXS Fused gate+up+SiLU — TRUE 1:1 对标
//   llama.cpp mul_mat_vec_q<IQ3_XXS, ncols_dst=top_k, has_fusion=true, small_k=true>
//
//   v7 仍未达到 llama-cli 38μs 的根因:
//     - v7 仍用 ncols_dst=1, expert 走 grid.y, block 内 4 warp 协作算同一 expert
//     - llama.cpp 用 ncols_dst=top_k=4, block=(32, 4), 4 warp 各自算 1 个 expert
//     - 关键差异: llama.cpp 在 vec_dot loop 内 for j in 0..ncols_dst 遍历 4 expert,
//       同一份 y block (因为同 row 不同 expert 的 y 是同一份,stride 错开 j 个) + 各自 weight
//     - **共享 y 读**: 4 expert 共用同一份 x_q8,weight 是各自的 (1× cache miss/row vs 4×)
//
//   v8 关键改动 (对标 llama.cpp mmvq.cu:475-674):
//     1) block=(32, ncols_dst=top_k) = (32, 4) = 128 thread
//     2) rows_per_block=2 (small_k: rows_per_block = nwarps = ncols_dst)
//     3) tmp_gate[top_k][rows_per_block] + tmp_up[top_k][rows_per_block]
//     4) for j in 0..top_k: for i in 0..rows_per_block: vec_dot(vgate[j], vup[j], &y[j*stride_col_y + kby])
//     5) cross-warp smem reduce: tmp_shared[nwarps-1][ncols_dst][rows_per_cuda_block][warp_size]
//     6) gate+up fusion: tmp_gate[j][i] * silu()  + SiLU fuse
//
//   关键: y 是 [n_cols_x] 单 token 的量化,stride_col_y = n_blocks*8*sizeof(block_q8_1)
//         (per-expert contiguous),但 gate/up weight 是 [n_experts_total][n_ff][n_blocks]
//         (per-expert in gmem),所以 j 维遍历 4 expert 时,各自 weight 来自不同 memory
//         region (但有 L1/L2 缓存)
//
//   预期: 122μs (v4) → 30-50μs (v8), 接近 llama-cli 38μs
// ============================================================

template <int c_rows_per_block, int c_ncols_dst>
__launch_bounds__(c_ncols_dst * 32, 1)
__global__ void moe_cuda_fused_gate_up_silu_moe_v8_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const void* __restrict__ vy_ptr,   // [ncols_dst=4 expert 各一份, stride_col_y]
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,           // [nrows_x, ncols_dst=4] row-major
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int stride_col_y,                 // = n_blocks*8*sizeof(block_q8_1)
    int n_experts_total)
{
    constexpr int warp_size = 32;
    constexpr int qi = 16;          // IQ3_XXS qi
    constexpr int vdr = 2;          // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int blocks_per_iter = vdr * c_ncols_dst * warp_size / qi;  // = 16

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / QK_K;  // 8 for n_embd=2048

    if (row0 >= nrows_x) return;

    // per-expert partial sums
    float tmp_gate[c_ncols_dst][c_rows_per_block];
    float tmp_up[c_ncols_dst][c_rows_per_block];
    #pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
        #pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp_gate[j][i] = 0.0f;
            tmp_up[j][i]   = 0.0f;
        }
    }

    // 主 vec_dot loop: 4 warp 协作, j 维遍历 expert, i 维遍历 row
    // 4 warp 共用同一份 y 读 (loop 内 stride 错开 j 个 stride_col_y)
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK_K / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));

        #pragma unroll
        for (int j = 0; j < c_ncols_dst; ++j) {
            const int expert_id = expert_indices[j];
            const unsigned char* vgate_base = (const unsigned char*)vgate_ptr
                + (size_t)expert_id * stride_channel_x;
            const unsigned char* vup_base = (const unsigned char*)vup_ptr
                + (size_t)expert_id * stride_channel_x;
            const block_q8_1* vy = (const block_q8_1*)vy_ptr
                + (j * stride_col_y) / sizeof(block_q8_1);

            #pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                const int r = row0 + i;
                if (r < nrows_x) {
                    tmp_gate[j][i] += vec_dot_iq3_xxs_q8_1(
                        vgate_base + (size_t)r * stride_row_x, &vy[kby], kbx, kqs);
                    tmp_up[j][i]   += vec_dot_iq3_xxs_q8_1(
                        vup_base   + (size_t)r * stride_row_x, &vy[kby], kbx, kqs);
                }
            }
        }
    }

    // Cross-warp reduce: 完全对齐 llama.cpp mul_mat_vec_q (mmvq.cu:594-614)
    // tmp_shared[nwarps-1][ncols_dst][rows_per_block][warp_size]
    // warp 0 汇总所有 warp 的 partial, 然后 warp_reduce_sum
    __shared__ float tmp_shared_gate[c_ncols_dst - 1][c_rows_per_block][warp_size];
    __shared__ float tmp_shared_up[c_ncols_dst - 1][c_rows_per_block][warp_size];

    if (threadIdx.y > 0) {
        #pragma unroll
        for (int j = 0; j < c_ncols_dst; ++j) {
            #pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp_shared_gate[threadIdx.y - 1][i][threadIdx.x] = tmp_gate[j][i];
                tmp_shared_up[threadIdx.y - 1][i][threadIdx.x]   = tmp_up[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    // warp 0 汇总 (这里我们当前实际是 single warp per block 因为 threadIdx.y > 0 return)
    // 注: c_ncols_dst 是 block.y 维,而不是 nwarps。这是 llama.cpp 的设计: block.y = ncols_dst
    //     所以此处 nwarps=c_ncols_dst=4, 所有 4 warp 协作,warp 0 汇总
    #pragma unroll
    for (int l = 0; l < c_ncols_dst - 1; ++l) {
        #pragma unroll
        for (int j = 0; j < c_ncols_dst; ++j) {
            #pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp_gate[j][i] += tmp_shared_gate[l][i][threadIdx.x];
                tmp_up[j][i]   += tmp_shared_up[l][i][threadIdx.x];
            }
        }
    }

    // warp 内 reduce (对每个 j, i)
    #pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
        #pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp_gate[j][i] = warp_reduce_sum(tmp_gate[j][i]);
            tmp_up[j][i]   = warp_reduce_sum(tmp_up[j][i]);
        }
    }

    // 写回: per-expert 连续 dst[j * nrows_x + r]
    if (threadIdx.x < c_rows_per_block &&
        (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < uint32_t(nrows_x))) {
        const int r = row0 + threadIdx.x;
        const int i = threadIdx.x;
        #pragma unroll
        for (int j = 0; j < c_ncols_dst; ++j) {
            const float g = tmp_gate[j][i];
            const float u = tmp_up[j][i];
            dst[j * nrows_x + r] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// v8 host wrapper
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v8_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int ncols_dst = 4;        // = top_k for GLM-4.7-Flash
    constexpr int rows_per_block = 2;   // small_k: rows_per_block = ncols_dst
    constexpr int block_bytes = 98;     // IQ3_XXS block size
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;
    int stride_col_y = n_blocks * 8 * (int)sizeof(block_q8_1);

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, ncols_dst, 1);  // block.y = ncols_dst = top_k
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_v8_iq3xxs_kernel<rows_per_block, ncols_dst>
        <<<grid, block, 0, stream>>>(
            vgate, vup, vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x,
            stride_col_y,
            n_experts);

    cudaError_t e = cudaGetLastError();
    return (int)e;
}

// ============================================================
// P3.11 v9: IQ3_XXS Fused gate+up+SiLU — 1:1 对标 llama.cpp
//   mul_mat_vec_q<IQ3_XXS, ncols_dst=1, has_fusion=true, small_k=false>
//
//   v7 对标 small_k=true (rows_per_block=4); nsys 实测 llama-cli 37.8μs 的 kernel
//   模板参数第 4 个 bool 为 false, 即 small_k=false, rows_per_block=1。
//   v9 将 rows_per_block 从 4 改回 1, 其余与 v7 完全一致:
//     - block=(32, nwarps=4)=128 thread, 4 warp 协作算 1 行
//     - expert 并行走 grid.y, ncols_dst=n_experts (row-major 输出)
//     - cross-warp smem reduce, warp 0 汇总 + SiLU(gate)*up 写回
//     - blocks_per_iter=16, blocks_per_row_x=8 → 1 轮, 50% 线程活跃
//
//   与 v7 的差异:
//     - rows_per_block=1 (vs 4) → grid.x 4 倍, block 内 register 压力更低
//     - 与 llama.cpp nsys 中观察到的 37.8μs kernel 完全一致
//
//   预期: 对齐 llama-cli ~38μs/call, 作为 IQ3XXS gate+up 默认候选。
// ============================================================
template <int c_nwarps>
__launch_bounds__(c_nwarps * 32, 1)
__global__ void moe_cuda_fused_gate_up_silu_moe_v9_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const block_q8_1* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int qi = 16;       // IQ3_XXS qi
    constexpr int vdr = 2;       // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int c_rows_per_block = 1;
    constexpr int blocks_per_iter = vdr * c_nwarps * warp_size / qi;  // = 16

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = blockIdx.x;   // c_rows_per_block = 1
    const int expert_idx = blockIdx.y;
    const int expert_id = expert_indices[expert_idx];
    const int blocks_per_row_x = ncols_x / QK_K;

    if (row0 >= nrows_x) return;

    // gate/up 权重基址 (expert_id 选定, row0 偏移)
    const unsigned char* vgate_base = (const unsigned char*)vgate_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;
    const unsigned char* vup_base = (const unsigned char*)vup_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    const block_q8_1* vy = vy_ptr;

    // 每 thread 累积 1 行的 gate/up partial sum
    float tmp_gate = 0.0f;
    float tmp_up   = 0.0f;

    // 多 warp 协作 vec_dot: 128 thread 并行, tid/8 选 kbx, 1 轮覆盖 8 blocks
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK_K / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));

        tmp_gate += vec_dot_iq3_xxs_q8_1(
            vgate_base, &vy[kby], kbx, kqs);
        tmp_up   += vec_dot_iq3_xxs_q8_1(
            vup_base,   &vy[kby], kbx, kqs);
    }

    // cross-warp reduce: warp 1..3 写 smem, warp 0 汇总
    __shared__ float tmp_shared_gate[c_nwarps - 1][warp_size];
    __shared__ float tmp_shared_up[c_nwarps - 1][warp_size];

    if (threadIdx.y > 0) {
        tmp_shared_gate[threadIdx.y - 1][threadIdx.x] = tmp_gate;
        tmp_shared_up[threadIdx.y - 1][threadIdx.x]   = tmp_up;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    // warp 0: 汇总所有 warp 的 partial sum
#pragma unroll
    for (int l = 0; l < c_nwarps - 1; ++l) {
        tmp_gate += tmp_shared_gate[l][threadIdx.x];
        tmp_up   += tmp_shared_up[l][threadIdx.x];
    }

    // warp 内 reduce (32 thread → 1)
    tmp_gate = warp_reduce_sum(tmp_gate);
    tmp_up   = warp_reduce_sum(tmp_up);

    // 写回: SiLU(gate) * up → dst[expert_idx * nrows_x + row0] (per-expert 连续)
    if (threadIdx.x == 0) {
        const float g = tmp_gate;
        const float u = tmp_up;
        dst[expert_idx * nrows_x + row0] = (g / (1.0f + expf(-g))) * u;
    }
}

// P3.12 v10: 1:1 移植 llama.cpp `mul_mat_vec_q<IQ3_XXS, 1, has_fusion=true, small_k=false>`
//   + PDL (Programmatic Dependent Launch) 启动配置.
//
//   与 v9 的关键差异 (完全对照 llama.cpp `ggml_cuda_pdl_sync/lc` + `cudaLaunchAttributeProgrammaticStreamSerialization`):
//     - kernel 入口: `cudaGridDependencySynchronize()` 等待 PDL 依赖解析, 隐藏 launch overhead
//     - kernel 出口: `cudaTriggerProgrammaticLaunchCompletion()` 让下一个 PDL kernel 立即开始
//     - host launch: 通过 `cudaLaunchKernelEx` 设置 `cudaLaunchAttributeProgrammaticStreamSerialization`
//     - sm_90+ (Hopper) 起支持, sm_120 (Blackwell) 完整支持.
//
//   nsys 实测 llama-cli IQ3_XXS gate+up = 40.1μs/call, 主要节省来自 PDL.
// ============================================================
#include <cuda_runtime.h>

// PDL 同步原语 — 对应 llama.cpp `ggml_cuda_pdl_sync/lc` (common.cuh:123-133)
//   实际 PTX: `griddepcontrol.wait` (sync) / `griddepcontrol.launch_dependents` (lc).
//   这两个指令在 sm_90+ (Hopper) 起可用, sm_120 (Blackwell) 完整支持.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void v10_pdl_sync() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void v10_pdl_lc() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#else
__device__ __forceinline__ void v10_pdl_sync() {}
__device__ __forceinline__ void v10_pdl_lc()   {}
#endif

template <int c_nwarps>
__launch_bounds__(c_nwarps * 32, 1)
__global__ void moe_cuda_fused_gate_up_silu_moe_v10_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const block_q8_1* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int ncols_dst)
{
    constexpr int warp_size = 32;
    constexpr int qi = 16;       // IQ3_XXS qi
    constexpr int vdr = 2;       // VDR_IQ3_XXS_Q8_1_MMVQ
    constexpr int c_rows_per_block = 1;
    constexpr int blocks_per_iter = vdr * c_nwarps * warp_size / qi;  // = 16

    v10_pdl_sync();   // 等待 PDL 依赖解析, 等价于 llama.cpp ggml_cuda_pdl_sync()

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = blockIdx.x;   // c_rows_per_block = 1
    const int expert_idx = blockIdx.y;
    const int expert_id = expert_indices[expert_idx];
    const int blocks_per_row_x = ncols_x / QK_K;

    if (row0 >= nrows_x) {
        v10_pdl_lc();
        return;
    }

    // gate/up 权重基址 (expert_id 选定, row0 偏移)
    const unsigned char* vgate_base = (const unsigned char*)vgate_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;
    const unsigned char* vup_base = (const unsigned char*)vup_ptr
        + (size_t)expert_id * stride_channel_x
        + (size_t)row0 * stride_row_x;

    const block_q8_1* vy = vy_ptr;

    // 每 thread 累积 1 行的 gate/up partial sum
    float tmp_gate = 0.0f;
    float tmp_up   = 0.0f;

    // 多 warp 协作 vec_dot: 128 thread 并行, tid/8 选 kbx, 1 轮覆盖 8 blocks
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK_K / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));

        tmp_gate += vec_dot_iq3_xxs_q8_1(
            vgate_base, &vy[kby], kbx, kqs);
        tmp_up   += vec_dot_iq3_xxs_q8_1(
            vup_base,   &vy[kby], kbx, kqs);
    }

    // cross-warp reduce: warp 1..3 写 smem, warp 0 汇总
    __shared__ float tmp_shared_gate[c_nwarps - 1][warp_size];
    __shared__ float tmp_shared_up[c_nwarps - 1][warp_size];

    if (threadIdx.y > 0) {
        tmp_shared_gate[threadIdx.y - 1][threadIdx.x] = tmp_gate;
        tmp_shared_up[threadIdx.y - 1][threadIdx.x]   = tmp_up;
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        v10_pdl_lc();   // 提前退出路径也触发 PDL completion
        return;
    }

    // warp 0: 汇总所有 warp 的 partial sum
#pragma unroll
    for (int l = 0; l < c_nwarps - 1; ++l) {
        tmp_gate += tmp_shared_gate[l][threadIdx.x];
        tmp_up   += tmp_shared_up[l][threadIdx.x];
    }

    // warp 内 reduce (32 thread → 1)
    tmp_gate = warp_reduce_sum(tmp_gate);
    tmp_up   = warp_reduce_sum(tmp_up);

    // 写回: SiLU(gate) * up → dst[expert_idx * nrows_x + row0] (per-expert 连续)
    if (threadIdx.x == 0) {
        const float g = tmp_gate;
        const float u = tmp_up;
        dst[expert_idx * nrows_x + row0] = (g / (1.0f + expf(-g))) * u;
    }

    v10_pdl_lc();   // 等价于 llama.cpp ggml_cuda_pdl_lc()
}

// v10 host wrapper: 使用 cudaLaunchKernelEx 设置 PDL 属性 (1:1 对标 llama.cpp).
//   若 PDL 不可用 (compute_cap < 9.0), 回退到普通 <<<>>>.
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v10_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 1;   // small_k=false (Turing+ IQ3_XXS 强制)
    constexpr int nwarps = 4;           // GENERIC table: IQ3_XXS, ncols_dst=1 → 4
    constexpr int block_bytes = 98;     // IQ3_XXS block size
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, n_experts, 1);
    dim3 block(32, nwarps, 1);   // 4 warp 协作, expert 并行走 grid.y
    cudaStream_t stream = moe_cuda_current_stream();

    int dev_id = 0;
    int cc_major = 0;
    cudaGetDevice(&dev_id);
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev_id);
    bool can_use_pdl = (cc_major >= 9);

    if (can_use_pdl) {
        cudaLaunchAttribute attr = {};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        // kernel 函数指针与运行时期望的格式不直接匹配; 显式 reinterpret 为 C 风格签名.
        using kernel_fn_t = void(*)(
            const void*, const void*, const block_q8_1*, const int*, float*,
            int, int, int, int, int);
        void* args[] = {
            (void*)&vgate, (void*)&vup, (void*)&vy,
            (void*)&expert_indices, (void*)&dst,
            (void*)&ncols_x, (void*)&nrows_x,
            (void*)&stride_row_x, (void*)&stride_channel_x,
            (void*)&n_experts,
        };
        cudaError_t e = cudaLaunchKernelExC(&cfg,
            (const void*)((kernel_fn_t)moe_cuda_fused_gate_up_silu_moe_v10_iq3xxs_kernel<nwarps>),
            args);
        if (e != cudaSuccess) return (int)e;
    } else {
        moe_cuda_fused_gate_up_silu_moe_v10_iq3xxs_kernel<nwarps>
            <<<grid, block, 0, stream>>>(
                vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
                ncols_x, nrows_x,
                stride_row_x, stride_channel_x,
                n_experts);
    }

    cudaError_t e = cudaGetLastError();
    return (int)e;
}

// v12 host wrapper: block=(32, 2)=64 thread, grid=(n_rows, n_experts)
//   对标 llama.cpp mul_mat_vec_q<IQ3_XXS, 1, 1, 1> 的 4-warp 设计,
//   但针对 n_ff_exp=2048 优化为 2 warps (blocks_per_iter=8=blocks_per_row, 100% 线程利用).
//   v9 用 4 warps 但只有 64/128 线程活跃 (blocks_per_iter=16 > blocks_per_row=8).
//   v12 用 2 warps: blocks_per_iter=8=blocks_per_row, 全部 64 线程活跃, 1 iter 完成.
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v12_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 1;
    constexpr int nwarps = 2;           // v12: 2 warps, blocks_per_iter=8=blocks_per_row
    constexpr int block_bytes = 98;
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, n_experts, 1);
    dim3 block(32, nwarps, 1);   // 2 warp 协作, expert 并行走 grid.y
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_v9_iq3xxs_kernel<nwarps>
        <<<grid, block, 0, stream>>>(
            vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x,
            n_experts);

    cudaError_t e = cudaGetLastError();
    return (int)e;
}
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v9_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 1;   // small_k=false
    constexpr int nwarps = 4;           // GENERIC table: IQ3_XXS, ncols_dst=1 → 4
    constexpr int block_bytes = 98;     // IQ3_XXS block size
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, n_experts, 1);
    dim3 block(32, nwarps, 1);   // 4 warp 协作, expert 并行走 grid.y
    cudaStream_t stream = moe_cuda_current_stream();

    moe_cuda_fused_gate_up_silu_moe_v9_iq3xxs_kernel<nwarps>
        <<<grid, block, 0, stream>>>(
            vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
            ncols_x, nrows_x,
            stride_row_x, stride_channel_x,
            n_experts);  // ncols_dst = n_experts (row-major 与 v7/v8 一致)

    cudaError_t e = cudaGetLastError();
    return (int)e;
}

// ============================================================
// P0 v11: IQ3_XXS Fused gate+up+SiLU MoE — experts走block.y + smem Q8_1
//   对标 llama.cpp mul_mat_vec_q<IQ3XXS, 1, 1, 1> 线程布局.
//   与 v6 的核心差异:
//     - experts 放 block.y (grid.y=1): 减少 block 数 4x, SM 调度更高效
//     - Q8_1 放 smem: 所有 expert warp 共享一份，消除冗余 global memory 读
//     - 2 row/block (c_rows_per_block=2): 提升计算密度
//   预期: 122µs → 30-60µs.
//   block=(32, top_k), grid=(n_rows/c_rows_per_block, 1).
//
//   注意: 本 v11 仍需外部 quantize_q8_1 调用得到 vy (block_q8_1*),
//   但与 v6 不同 — v11 把 vy 在 kernel 内从 gmem 加载到 smem,
//   所有 expert warp 从 smem 读, 避免 4x 冗余 gmem 读取.
// ============================================================
template <int c_rows_per_block, int c_n_experts>
__launch_bounds__(c_rows_per_block * c_n_experts * 32, 1)
__global__ void moe_cuda_fused_gate_up_silu_moe_v11_iq3xxs_kernel(
    const void* __restrict__ vgate_ptr,
    const void* __restrict__ vup_ptr,
    const block_q8_1* __restrict__ vy_ptr,
    const int* __restrict__ expert_indices,
    float* __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_channel_x,
    int n_experts)
{
    constexpr int warp_size = 32;
    constexpr int qi = 16;
    constexpr int vdr = 2;
    constexpr int blocks_per_iter = vdr * warp_size / qi;  // =4

    const int warp_id = threadIdx.y;       // 0..c_n_experts-1, 对应 expert rank
    const int lane_id = threadIdx.x;       // 0..31, 负责 qi/vdr=8 个值的点积
    const int expert_id = expert_indices[warp_id];

    const int row_block = blockIdx.x;
    const int row_base = row_block * c_rows_per_block;

    const int blocks_per_row_x = ncols_x / QK_K;

    // ========== 协作加载 Q8_1 到 smem（所有 warp 共享）==========
    // Q8_1 block 数 = blocks_per_row_x * (QK_K / QK8_1) = 8 * 8 = 64 (每个 IQ3_XXS block 覆盖 256 elem = 8 个 Q8_1 block)
    // smem 布局: 连续 block_q8_1 数组, 与 vy_ptr 布局完全一致
    extern __shared__ char smem_v11[];
    {
        const int tid = warp_id * warp_size + lane_id;
        const int nthreads = c_n_experts * warp_size;
        const int total_q8_blocks = blocks_per_row_x * (QK_K / QK8_1);
        const int total_ints = total_q8_blocks * (sizeof(block_q8_1) / sizeof(int));
        const int* src = (const int*)vy_ptr;
        int* dst = (int*)smem_v11;
        for (int i = tid; i < total_ints; i += nthreads) {
            dst[i] = src[i];
        }
    }
    __syncthreads();

    // ========== 逐 row 计算 gate+up dot products ==========
    if (row_base >= nrows_x) return;

    // 缓存 Q8_1 smem 指针 (各 warp 共享同一份, 与 vy_ptr 布局一致)
    const block_q8_1* vy_smem = (const block_q8_1*)smem_v11;

    #pragma unroll
    for (int ri = 0; ri < c_rows_per_block; ++ri) {
        const int row = row_base + ri;
        if (row >= nrows_x) break;

        const unsigned char* vgate_row = (const unsigned char*)vgate_ptr
            + (size_t)expert_id * stride_channel_x
            + (size_t)row * stride_row_x;
        const unsigned char* vup_row = (const unsigned char*)vup_ptr
            + (size_t)expert_id * stride_channel_x
            + (size_t)row * stride_row_x;

        float tmp_gate = 0.0f;
        float tmp_up = 0.0f;

        for (int kbx = lane_id / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kqs = vdr * (lane_id % (qi / vdr));
            // vy from SMEM (kby 与外部量化时的布局完全一致)
            const int kby = kbx * (QK_K / QK8_1);
            tmp_gate += vec_dot_iq3_xxs_q8_1(vgate_row, &vy_smem[kby], kbx, kqs);
            tmp_up   += vec_dot_iq3_xxs_q8_1(vup_row,   &vy_smem[kby], kbx, kqs);
        }

        tmp_gate = warp_reduce_sum(tmp_gate);
        tmp_up   = warp_reduce_sum(tmp_up);

        if (lane_id == 0) {
            const float g = tmp_gate;
            const float u = tmp_up;
            dst[warp_id * nrows_x + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// v11 host wrapper: block=(32, top_k), grid=(n_rows/c_rows_per_block, 1)
//   smem = blocks_per_row_x * smem_q8_stride
extern "C" int moe_cuda_mmvq_moe_fused_gate_up_silu_v11_iq3xxs(
    const void* vgate, const void* vup, const void* vy,
    const int* expert_indices,
    float* dst,
    int n_cols_x, int n_rows, int n_blocks, int n_experts)
{
    constexpr int rows_per_block = 2;
    constexpr int block_bytes = 98;
    int nrows_x = n_rows;
    int ncols_x = n_cols_x;
    int stride_row_x = n_blocks * block_bytes;
    int stride_channel_x = nrows_x * stride_row_x;

    int nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    int blocks_per_row_x = ncols_x / QK_K;
    // smem: 连续 block_q8_1 数组, 每个 sizeof(block_q8_1)=36 bytes
    // 总 Q8_1 blocks = blocks_per_row_x * (QK_K / QK8_1) = 8 * 8 = 64
    int total_q8_blocks = blocks_per_row_x * (QK_K / QK8_1);
    int smem_bytes = total_q8_blocks * sizeof(block_q8_1);

    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, n_experts, 1);

    if (n_experts < 1 || n_experts > 4) return -1;

    switch (n_experts) {
        case 2:
            moe_cuda_fused_gate_up_silu_moe_v11_iq3xxs_kernel<rows_per_block, 2>
                <<<grid, block, smem_bytes>>>(
                    vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
                    ncols_x, nrows_x, stride_row_x, stride_channel_x, n_experts);
            break;
        case 3:
            moe_cuda_fused_gate_up_silu_moe_v11_iq3xxs_kernel<rows_per_block, 3>
                <<<grid, block, smem_bytes>>>(
                    vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
                    ncols_x, nrows_x, stride_row_x, stride_channel_x, n_experts);
            break;
        case 4:
        default:
            moe_cuda_fused_gate_up_silu_moe_v11_iq3xxs_kernel<rows_per_block, 4>
                <<<grid, block, smem_bytes>>>(
                    vgate, vup, (const block_q8_1*)vy, expert_indices, dst,
                    ncols_x, nrows_x, stride_row_x, stride_channel_x, n_experts);
            break;
    }

    cudaError_t e = cudaGetLastError();
    return (int)e;
}
