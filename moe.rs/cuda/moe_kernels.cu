// moe_kernels.cu — DeepSeek-2 MLA + MoE CUDA 内核。
//
// 目标 GPU: RTX 5060 Ti (sm_120, Blackwell)。
// 实现以下内核族：
//   - Q6_K 批量点积（compute_logits 卸载）
//   - Q4_K / Q5_K / Q8_0 批量点积
//   - RMSNorm
//   - MLA 注意力
//   - MoE 路由
//
// 所有批量点积内核使用 shared memory 归约，正确处理 n_blocks < 32 的情况。

#include "moe_cuda.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>   // P4: __pipeline_memcpy_async (cp.async)
#include <cfloat>
#include <vector>
#include <cstring>
#include <cstdio>


// Global CUDA stream used by all kernel launches. During CUDA Graph capture
// graph_begin_capture sets this to the capture stream; otherwise it remains 0
// (legacy default stream) so non-capture behavior is unchanged.
static cudaStream_t g_moe_cuda_stream = 0;

static void moe_cuda_set_stream(cudaStream_t s) { g_moe_cuda_stream = s; }
static cudaStream_t moe_cuda_get_stream() { return g_moe_cuda_stream; }

extern "C" cudaStream_t moe_cuda_current_stream() { return g_moe_cuda_stream; }

// ============================================================
// CUDA Graph 捕获支持（单 token decode 路径）
// ============================================================

#define MOE_GRAPH_PARAM_POS           0
#define MOE_GRAPH_PARAM_CACHE_LEN     1
#define MOE_GRAPH_PARAM_KV_DST_OFFSET 2

struct MoeGraphRegistry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStream_t capture_stream = nullptr; // dedicated stream for graph capture/replay
    struct Entry {
        cudaGraphNode_t node;
        int arg_index;
        int key;
        // 保存 kernel launch 参数，用于 replay 时构造新 params
        void* func = nullptr;
        dim3 gridDim;
        dim3 blockDim;
        unsigned int sharedMemBytes = 0;
        int numKernelArgs = 0;
        std::vector<void*> kernel_params; // 原始 kernelParams 副本
    };
    std::vector<Entry> entries;
};

struct MoeGraphCaptureState {
    bool active = false;
    cudaStream_t stream = 0;
    MoeGraphRegistry* current = nullptr;
};
static MoeGraphCaptureState g_graph_capture;

// 注册一个动态标量参数到当前 graph。应在 kernel launch 之后调用。
// num_kernel_args: kernel 的参数总数（含 arg_index 指向的参数）。
static void moe_cuda_graph_register_node(int key, int arg_index, int num_kernel_args) {
    if (!g_graph_capture.active || !g_graph_capture.current) return;
    cudaStreamCaptureStatus status;
    cudaGraph_t graph = nullptr;
    unsigned long long capture_id = 0;
    cudaError_t err = cudaStreamGetCaptureInfo(g_graph_capture.stream, &status, &capture_id, &graph);
    if (err != cudaSuccess || status != cudaStreamCaptureStatusActive) return;
    size_t num_nodes = 0;
    cudaGraphGetNodes(graph, nullptr, &num_nodes);
    if (num_nodes == 0) return;
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    cudaGraphGetNodes(graph, nodes.data(), &num_nodes);
    MoeGraphRegistry::Entry e;
    e.node = nodes.back();
    e.arg_index = arg_index;
    e.key = key;
    e.numKernelArgs = num_kernel_args;

    cudaKernelNodeParams params;
    cudaError_t err2 = cudaGraphKernelNodeGetParams(e.node, &params);
    if (err2 == cudaSuccess) {
        e.func = params.func;
        e.gridDim = params.gridDim;
        e.blockDim = params.blockDim;
        e.sharedMemBytes = params.sharedMemBytes;
        e.kernel_params.resize(num_kernel_args);
        std::memcpy(e.kernel_params.data(), params.kernelParams, num_kernel_args * sizeof(void*));
        g_graph_capture.current->entries.push_back(e);
    }
}

// ============================================================
// Q6_K 常量
//   布局: ql(128B) + qh(64B) + scales(i8×16, 16B) + d(f16, 2B) = 210B
//   公式: y = d * sc * (q6 - 32), q6 = ql_low4 | (qh_2bits << 4)
//   每 128 元素一组，4 子块 × 32 元素
// ============================================================

#define QK_K 256
#define QK6_K_BLOCK_BYTES 210

// Q8_0 常量 (提前定义, 供 Q6_K × Q8_0 DP4A kernel 使用)
//   布局: d(f16,2B) + qs(i8×32, 32B) = 34B
#define QK8_0 32
#define QK8_0_BLOCK_BYTES 34

// Q8_1 常量 (Q4_K × Q8_1 MMQ 使用)
//   布局: d(f16,2B) + s(f16,2B) + qs(i8×32, 32B) = 36B
//   s = sum(原始 float 值), 预计算后消除 Q4_K dot 中的 sum(q8) DP4A
#define QK8_1 32
#define QK8_1_BLOCK_BYTES 36

/// Q6_K 批量行点积内核。
/// 每个线程块处理一行，使用 shared memory 归约。
__global__ void moe_cuda_dot_q6k_batch_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float smem[];

    float partial = 0.0f;
    if (tid < n_blocks) {
        const unsigned char* row_data = weight + (size_t)row * n_blocks * QK6_K_BLOCK_BYTES;
        const unsigned char* block = row_data + tid * QK6_K_BLOCK_BYTES;

        const unsigned char* ql_p = block;                    // 128B
        const unsigned char* qh_p = block + QK_K / 2;        // 64B
        const signed char* sc_p = (const signed char*)(block + QK_K / 2 + QK_K / 4);  // 16B
        float d = __half2float(*(__half*)(block + QK_K / 2 + QK_K / 4 + QK_K / 16));

        int x_off = tid * QK_K;

        // 2 组 × 128 元素
        for (int n = 0; n < 2; n++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = ((ql_p[l] & 0x0F) | (((qh_p[l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4)) - 32;
                partial += d * sc_p[is + 0] * q1 * x[x_off + l];
                partial += d * sc_p[is + 2] * q2 * x[x_off + 32 + l];
                partial += d * sc_p[is + 4] * q3 * x[x_off + 64 + l];
                partial += d * sc_p[is + 6] * q4 * x[x_off + 96 + l];
            }
            ql_p += 64;
            qh_p += 32;
            sc_p += 8;
            x_off += 128;
        }
    }
    smem[tid] = partial;
    __syncthreads();

    // 树形归约（正确处理 n_blocks < blockDim.x 的情况）
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

/// Q6_K 批量行点积内核（warp 并行版）：每个 weight block 用 1 个 warp（32 线程）。
/// 每个线程处理 8 个元素（256/32），warp 内 __shfl_down_sync 归约，
/// 跨 warp 用 shared memory 树形归约。
/// Q6_K 元素映射: lane l → n=l/16, q_idx=(l%16)/4, l_start=(l%4)*8, is=(l%4>=2)
///   scale_idx = n*8 + q_idx*2 + is (16 scales, 2 lanes/scale)
///   ql_base = n*64 + l_start + (q_idx odd ? 32 : 0)
///   qh_base = n*32 + l_start, qh_shift = q_idx*2
__global__ void moe_cuda_dot_q6k_batch_kernel_warp(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* row_data = weight + (size_t)row * n_blocks * QK6_K_BLOCK_BYTES;
        const unsigned char* block = row_data + blk * QK6_K_BLOCK_BYTES;

        const unsigned char* ql_p_base = block;                    // 128B
        const unsigned char* qh_p_base = block + QK_K / 2;        // 64B
        const signed char* sc_p = (const signed char*)(block + QK_K / 2 + QK_K / 4);  // 16B
        float d = __half2float(*(__half*)(block + QK_K / 2 + QK_K / 4 + QK_K / 16));

        // Lane mapping for Q6_K
        int n = lane >> 4;          // lane / 16 (0 or 1)
        int q_idx = (lane & 0xF) >> 2;  // (lane % 16) / 4 (0-3)
        int l_start = (lane & 3) * 8;   // (lane % 4) * 8
        int is = ((lane & 3) >= 2) ? 1 : 0;  // l_start / 16
        int scale_idx = n * 8 + q_idx * 2 + is;

        // ql byte: n*64 + l_start + (q_idx==1||q_idx==3 ? 32 : 0)
        int ql_offset = n * 64 + l_start + ((q_idx & 1) ? 32 : 0);
        // qh byte: n*32 + l_start, shift = q_idx * 2
        int qh_offset = n * 32 + l_start;
        int qh_shift = q_idx * 2;

        // Each lane reads its own scale directly (16 scales, 2 lanes/scale)
        float sc = (float)sc_p[scale_idx];
        float d_sc = d * sc;

        bool is_low = (q_idx == 0 || q_idx == 1);
        int x_off = blk * QK_K + lane * 8;

        const unsigned char* ql_p = ql_p_base + ql_offset;
        const unsigned char* qh_p = qh_p_base + qh_offset;

        float block_partial = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int q6 = is_low ? (ql_p[k] & 0x0F) : (ql_p[k] >> 4);
            q6 |= ((qh_p[k] >> qh_shift) & 3) << 4;
            q6 -= 32;
            block_partial += d_sc * (float)q6 * x[x_off + k];
        }

        // Warp 内归约
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    // 每个 warp 的 lane 0 将部分和写入 shared memory
    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    // 跨 warp shared memory 树形归约
    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;

    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

// ============================================================
// Q6_K × Q8_0 DP4A warp kernel
//   优化: 用 DP4A 整数乘法替代 float 算术, ~2x 加速
//   结构: 与 Q6_K warp kernel 相同 (1 行/block, 最多 8 warps)
//   每线程: 2 DP4A (8 元素 / 4 = 2 组)
//   对比 float 版: 8 次浮点乘加 → 2 DP4A + 1 浮点乘
// ============================================================

__global__ void moe_cuda_dot_q6k_q8_0_kernel_warp(
    const unsigned char* __restrict__ weight,  // Q6_K 权重
    const unsigned char* __restrict__ x_q8,    // Q8_0 量化后的 x
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* row_data = weight + (size_t)row * n_blocks * QK6_K_BLOCK_BYTES;
        const unsigned char* block = row_data + blk * QK6_K_BLOCK_BYTES;

        const unsigned char* ql_p_base = block;                    // 128B
        const unsigned char* qh_p_base = block + QK_K / 2;        // 64B
        const signed char* sc_p = (const signed char*)(block + QK_K / 2 + QK_K / 4);  // 16B
        float d = __half2float(*(__half*)(block + QK_K / 2 + QK_K / 4 + QK_K / 16));

        // Lane mapping (与 Q6_K warp kernel 完全一致)
        int n = lane >> 4;          // 0 or 1
        int q_idx = (lane & 0xF) >> 2;  // 0-3
        int l_start = (lane & 3) * 8;   // 0, 8, 16, 24
        int is = ((lane & 3) >= 2) ? 1 : 0;  // l_start / 16
        int scale_idx = n * 8 + q_idx * 2 + is;

        int ql_offset = n * 64 + l_start + ((q_idx & 1) ? 32 : 0);
        int qh_offset = n * 32 + l_start;
        int qh_shift = q_idx * 2;

        // 每线程读取自己的 scale (16 元素覆盖, 8 元素在范围内)
        float sc = (float)sc_p[scale_idx];
        float d_sc = d * sc;

        // Q8_0 block: 32 元素/block, lane 的 8 元素在同一个 Q8_0 block 内
        // Q8_0 block index = blk*8 + lane/4 (256 元素/super-block, 32 元素/Q8_0 block)
        int q8_block_idx = blk * 8 + lane / 4;
        const unsigned char* q8_block = x_q8 + (size_t)q8_block_idx * QK8_0_BLOCK_BYTES;
        float d_x = __half2float(*(__half*)q8_block);
        const signed char* q8_qs = (const signed char*)(q8_block + 2);
        int q8_off = (lane & 3) * 8;

        // 读取 Q6_K 的 ql 和 qh
        const unsigned char* ql_p = ql_p_base + ql_offset;
        const unsigned char* qh_p = qh_p_base + qh_offset;
        bool is_low = (q_idx == 0 || q_idx == 1);

        // 解包 8 个 q6 值, 打包为 2 个 int32 (每 4 元素一组)
        // q6 = (ql & 0x0F | (qh & 3) << 4) - 32, 范围 [-32, 31], 适合 DP4A
        int q6_lo = 0, q6_hi = 0;
        int q8_lo = 0, q8_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q6_0 = is_low ? (ql_p[k] & 0x0F) : (ql_p[k] >> 4);
            q6_0 |= ((qh_p[k] >> qh_shift) & 3) << 4;
            q6_0 -= 32;  // 中心化到 [-32, 31]

            int q6_1 = is_low ? (ql_p[k + 4] & 0x0F) : (ql_p[k + 4] >> 4);
            q6_1 |= ((qh_p[k + 4] >> qh_shift) & 3) << 4;
            q6_1 -= 32;

            q6_lo |= ((int)(unsigned char)q6_0 << (k * 8));
            q6_hi |= ((int)(unsigned char)q6_1 << (k * 8));

            // Q8_0 qs 是 signed char, 需转 unsigned char 避免符号扩展
            q8_lo |= ((int)(unsigned char)q8_qs[q8_off + k] << (k * 8));
            q8_hi |= ((int)(unsigned char)q8_qs[q8_off + 4 + k] << (k * 8));
        }

        // DP4A: sumi = sum(q6 * q8) for 8 元素 (2 次 DP4A, 每次 4 元素)
        int sumi = __dp4a(q6_lo, q8_lo, 0) + __dp4a(q6_hi, q8_hi, 0);
        // dot = d * sc * d_x * sum(q6*q8)
        partial += d_sc * d_x * (float)sumi;
    }

    // Warp 内归约
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    // 跨 warp shared memory 树形归约
    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;

    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

// ============================================================
// Q4_K 常量
//   布局: d(f16,2B) + dmin(f16,2B) + scales(12B) + qs(128B) = 144B
//   公式: y = d * sc * q4 - dmin * m
// ============================================================

#define QK4_K_BLOCK_BYTES 144

__device__ inline void get_scale_min_k4(int j, const unsigned char* q, unsigned char& sc, unsigned char& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// Q4_K 批量行点积内核（shared memory 归约）。
__global__ void moe_cuda_dot_q4k_batch_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float smem[];

    float partial = 0.0f;
    if (tid < n_blocks) {
        const unsigned char* row_data = weight + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;
        const unsigned char* block = row_data + tid * QK4_K_BLOCK_BYTES;

        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));
        const unsigned char* scales = block + 4;
        const unsigned char* qs = block + 4 + 12;  // 16 = K_SCALE_SIZE

        int x_off = tid * QK_K;

        const unsigned char* q = qs;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4(is, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            float d1 = d * sc1;
            float m1f = dmin * m1;
            float d2 = d * sc2;
            float m2f = dmin * m2;
            for (int l = 0; l < 32; l++) {
                partial += (d1 * (q[l] & 0x0F) - m1f) * x[x_off + l];
            }
            for (int l = 0; l < 32; l++) {
                partial += (d2 * (q[l] >> 4) - m2f) * x[x_off + 32 + l];
            }
            q += 32;
            is += 2;
            x_off += 64;
        }
    }
    smem[tid] = partial;
    __syncthreads();

    // 树形归约
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

/// Q4_K 批量行点积内核（warp 并行版）：每个 weight block 用 1 个 warp（32 线程）。
/// 每个线程处理 8 个元素（256/32），warp 内 __shfl_down_sync 归约，
/// 跨 warp 用 shared memory 树形归约（正确处理非 2 的幂的 n_blocks）。
__global__ void moe_cuda_dot_q4k_batch_kernel_warp(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    // 每个 warp 处理一个或多个 weight block（n_blocks <= n_warps 时每个 warp 恰好处理 1 个）
    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* row_data = weight + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;
        const unsigned char* block = row_data + blk * QK4_K_BLOCK_BYTES;

        // Lane 0 读取 d, dmin，通过 __shfl_sync 广播到整个 warp
        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
            dmin = __half2float(*(__half*)(block + 2));
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);
        dmin = __shfl_sync(0xFFFFFFFF, dmin, 0);

        const unsigned char* scales = block + 4;
        const unsigned char* qs = block + 16;  // 4 + 12 = K_SCALE_SIZE

        // Lane 0 解包 8 组 (sc, m)，通过 __shfl_sync 广播。
        // 每条 lane 属于组 lane/4（4 lanes per group, 8 groups, 256/32=8 elements per lane）。
        int my_group = lane >> 2;  // lane / 4
        unsigned char my_sc = 0, my_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                my_sc = (unsigned char)(packed & 0xFF);
                my_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        float d_sc = d * (float)my_sc;
        float dmin_m = dmin * (float)my_m;

        // 每条 lane 处理 8 个元素: [lane*8, lane*8+7]
        // Q4_K 打包: 每 64 元素用 32 字节，byte j 存储元素 j 的 nibble
        //   偶数组（group 0,2,4,6）用 low nibble，奇数组（group 1,3,5,7）用 high nibble
        //   byte_idx(lane, k) = (lane/8)*32 + (lane%4)*8 + k
        int x_off = blk * QK_K + lane * 8;
        int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
        const unsigned char* q = qs + base_byte;
        bool low_nibble = ((my_group & 1) == 0);

        float block_partial = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int q4 = low_nibble ? (q[k] & 0x0F) : (q[k] >> 4);
            block_partial += (d_sc * (float)q4 - dmin_m) * x[x_off + k];
        }

        // Warp 内归约（__shfl_down_sync 仅在单个 32 线程 warp 内有效）
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        // Lane 0 持有该 block 的点积
        partial += block_partial;
    }

    // 每个 warp 的 lane 0 将部分和写入 shared memory
    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    // 跨 warp shared memory 树形归约（处理非 2 的幂的 n_warps，如 n_blocks=6 → n_warps=6）
    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;

    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

#define QK5_K_BLOCK_BYTES 176

/// Q5_K 批量行点积内核（warp 并行版）：每个 weight block 用 1 个 warp（32 线程）。
/// 每个线程处理 8 个元素（256/32），warp 内 __shfl_down_sync 归约，
/// 跨 warp 用 shared memory 树形归约。
/// Q5_K 元素映射: lane l → group_pair=l/8, is_high=(l%8>=4), l_start=(l%4)*8
///   scale_idx = l/4 (8 groups, 4 lanes/group, same as Q4_K)
///   ql_byte_base = (l/8)*32 + (l%4)*8
///   qh_bit = l/4
__global__ void moe_cuda_dot_q5k_batch_kernel_warp(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* row_data = weight + (size_t)row * n_blocks * QK5_K_BLOCK_BYTES;
        const unsigned char* block = row_data + blk * QK5_K_BLOCK_BYTES;

        // Lane 0 读取 d, dmin，通过 __shfl_sync 广播到整个 warp
        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
            dmin = __half2float(*(__half*)(block + 2));
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);
        dmin = __shfl_sync(0xFFFFFFFF, dmin, 0);

        const unsigned char* scales = block + 4;
        const unsigned char* qh = block + 4 + 12;       // 12 = K_SCALE_SIZE
        const unsigned char* qs = block + 4 + 12 + 32;  // QK_K/8 = 32

        // Lane 0 解包 8 组 (sc, m)，通过 __shfl_sync 广播。
        // 每条 lane 属于组 lane/4（4 lanes per group, 8 groups, 256/32=8 elements per lane）。
        int my_group = lane >> 2;  // lane / 4 = scale_idx
        unsigned char my_sc = 0, my_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                my_sc = (unsigned char)(packed & 0xFF);
                my_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        float d_sc = d * (float)my_sc;
        float dmin_m = dmin * (float)my_m;

        // 每条 lane 处理 8 个元素: [lane*8, lane*8+7]
        // Q5_K 打包: 每 64 元素用 32 字节 qs (2 元素/字节) + 32 字节 qh (1 bit/元素)
        //   偶数 32-element 半部用 low nibble，奇数半部用 high nibble
        //   ql_byte_base = (lane/8)*32 + (lane%4)*8
        //   qh_bit = lane/4
        int group_pair = lane >> 3;   // lane / 8
        bool is_high = (lane & 4) != 0;  // (lane % 8) >= 4
        int l_start = (lane & 3) * 8;    // (lane % 4) * 8
        int ql_byte_base = group_pair * 32 + l_start;
        int x_off = blk * QK_K + lane * 8;
        int qh_bit = my_group;  // = lane / 4
        unsigned int qh_mask = 1u << qh_bit;

        // Q5_K: qh 只有 32 字节（256 元素 × 1 bit），4 组共享同一个 qh[l_within]。
        //   qh[l] 的 8 个 bit 对应 8 个子块（4 组 × 2 子块），bit = group_pair*2 + is_high
        //   所以 qh_p 只需 l_start 偏移，不需要 group_pair*32
        const unsigned char* ql_p = qs + ql_byte_base;
        const unsigned char* qh_p = qh + l_start;

        float block_partial = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int q5 = is_high ? (ql_p[k] >> 4) : (ql_p[k] & 0x0F);
            q5 += (qh_p[k] & qh_mask) ? 16 : 0;
            block_partial += (d_sc * (float)q5 - dmin_m) * x[x_off + k];
        }

        // Warp 内归约
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    // 每个 warp 的 lane 0 将部分和写入 shared memory
    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    // 跨 warp shared memory 树形归约
    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;

    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

// ============================================================
// Q5_K 常量 (QK5_K_BLOCK_BYTES defined above for warp kernel)
//   布局: d(f16,2B) + dmin(f16,2B) + scales(12B) + qh(32B) + qs(128B) = 176B
// ============================================================

/// Q5_K 批量行点积内核（shared memory 归约）。
__global__ void moe_cuda_dot_q5k_batch_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float smem[];

    float partial = 0.0f;
    if (tid < n_blocks) {
        const unsigned char* row_data = weight + (size_t)row * n_blocks * QK5_K_BLOCK_BYTES;
        const unsigned char* block = row_data + tid * QK5_K_BLOCK_BYTES;

        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));
        const unsigned char* scales = block + 4;
        const unsigned char* qh = block + 4 + 12;       // 12 = K_SCALE_SIZE
        const unsigned char* qs = block + 4 + 12 + 32;  // QK_K/8 = 32

        int x_off = tid * QK_K;

        const unsigned char* ql = qs;
        int is = 0;
        unsigned int u1 = 1;
        unsigned int u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4(is, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            float d1 = d * sc1;
            float m1f = dmin * m1;
            float d2 = d * sc2;
            float m2f = dmin * m2;
            for (int l = 0; l < 32; l++) {
                float q = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16.0f : 0.0f);
                partial += (d1 * q - m1f) * x[x_off + l];
            }
            for (int l = 0; l < 32; l++) {
                float q = (ql[l] >> 4) + ((qh[l] & u2) ? 16.0f : 0.0f);
                partial += (d2 * q - m2f) * x[x_off + 32 + l];
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
            x_off += 64;
        }
    }
    smem[tid] = partial;
    __syncthreads();

    // 树形归约
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

/// float32 → Q8_1 量化内核。grid: (n_blocks_q8,), block: (32,)
/// 同时计算 d (scale) 和 s (sum of original values), 消除后续 sum(q8) DP4A
__global__ void moe_cuda_quantize_q8_1_kernel(
    const float* __restrict__ x,
    unsigned char* __restrict__ q,
    int n_blocks_q8)
{
    int blk = blockIdx.x;
    if (blk >= n_blocks_q8) return;
    int lane = threadIdx.x;  // 0..31

    float v = x[blk * QK8_0 + lane];
    float a = fabsf(v);
    float sum = v;

    // Warp reduce amax 和 sum (单 warp 内 __shfl_down_sync 安全)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_down_sync(0xFFFFFFFF, a, offset));
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }
    float amax = __shfl_sync(0xFFFFFFFF, a, 0);
    float total_sum = __shfl_sync(0xFFFFFFFF, sum, 0);

    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

    int qv = (int)roundf(v * id);
    qv = max(-128, min(127, qv));

    unsigned char* block = q + blk * QK8_1_BLOCK_BYTES;
    if (lane == 0) {
        *(__half*)block = __float2half(d);
        *(__half*)(block + 2) = __float2half(total_sum);
    }
    ((signed char*)(block + 4))[lane] = (signed char)qv;
}

__device__ __forceinline__ void quantize_q8_1_block(const float* x, unsigned char* q) {
    int lane = threadIdx.x & 31;
    float v = x[lane];
    float a = fabsf(v);
    float sum = v;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_down_sync(0xFFFFFFFF, a, offset));
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }
    float amax = __shfl_sync(0xFFFFFFFF, a, 0);
    float total_sum = __shfl_sync(0xFFFFFFFF, sum, 0);

    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

    int qv = (int)roundf(v * id);
    qv = max(-128, min(127, qv));

    if (lane == 0) {
        *(__half*)q = __float2half(d);
        *(__half*)(q + 2) = __float2half(total_sum);
    }
    ((signed char*)(q + 4))[lane] = (signed char)qv;
}

// ============================================================
// block_q8_1_mmq 预变换布局 (for Tensor Core MMA)
//   将 4 个标准 block_q8_1 (每块 32 值, 36B) 聚合成一个 144B 大块,
//   连续存放 128 个 int8 量化值, 前 16 字节放 4 个 scale (float) 或
//   scale+sum (half2)。这种 K-block 优先布局可直接被 mma 读取。
// ============================================================

#define MMQ_Q8_1_BLOCK_BYTES_MMQ  (4 * QK8_1_BLOCK_BYTES)  // 144

struct block_q8_1_mmq {
    union {
        float  d4[4];     // 4 floats: per-32 scale
        half2  ds4[4];    // 4 half2: (scale, sum) per 32
        half   d2s6[8];   // 兼容布局
    };
    int8_t qs[4 * QK8_1]; // 128 int8 values
};

static_assert(sizeof(block_q8_1_mmq) == MMQ_Q8_1_BLOCK_BYTES_MMQ, "block_q8_1_mmq size mismatch");

/// 将标准 block_q8_1 数据 [n_blocks, 36B] 预变换为 block_q8_1_mmq [n_blocks/4, 144B]。
/// 当 n_blocks 不是 4 的倍数时, 末尾不足 4 的块被忽略 (调用者应 padding)。
/// grid: (n_blocks_out,), block: (32,)
/// x_q8: 标准 Q8_1 量化数据, n_blocks_out = n_blocks / 4
__global__ void moe_cuda_quantize_q8_1_mmq_kernel(
    const unsigned char* __restrict__ x_q8,
    unsigned char* __restrict__ q_mmq,
    int n_blocks)
{
    int blk_out = blockIdx.x;
    int lane = threadIdx.x;
    int n_blocks_out = n_blocks / 4;
    if (blk_out >= n_blocks_out) return;

    block_q8_1_mmq* dst = (block_q8_1_mmq*)q_mmq + blk_out;
    const unsigned char* src_base = x_q8 + blk_out * 4 * QK8_1_BLOCK_BYTES;

    // 每个 lane 负责 4 个连续 int8 (线性覆盖 128 值 qs)
    // 目标布局: 4 个原始 block 的 qs 连续存放: block0[0..31], block1[0..31], ...
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const int idx = lane * 4 + k;   // 0..127, 目标 qs 位置
        const int b   = idx / QK8_1;    // 0..3, 来源原始 block
        const int i   = idx % QK8_1;    // 0..31, block 内位置
        const unsigned char* block = src_base + b * QK8_1_BLOCK_BYTES;
        dst->qs[idx] = ((const int8_t*)(block + 4))[i];
    }

    // scale / scale+sum 由 lane 0 复制
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            const unsigned char* block = src_base + b * QK8_1_BLOCK_BYTES;
            half d = *(__half*)block;
            half s = *(__half*)(block + 2);
            dst->ds4[b] = make_half2(d, s);
        }
    }
}

/// Q8_0 批量行点积内核。
/// 每行有 n_embd/32 个块，使用 shared memory 做跨 warp 归约。
__global__ void moe_cuda_dot_q8_0_batch_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float smem[];

    float partial = 0.0f;
    if (tid < n_blocks) {
        const unsigned char* row_data = weight + (size_t)row * n_blocks * QK8_0_BLOCK_BYTES;
        const unsigned char* block = row_data + tid * QK8_0_BLOCK_BYTES;

        float d = __half2float(*(__half*)block);
        const signed char* qs = (const signed char*)(block + 2);

        int x_off = tid * QK8_0;

        partial = 0.0f;
        for (int l = 0; l < QK8_0; l++) {
            partial += qs[l] * x[x_off + l];
        }
        partial *= d;
    }
    smem[tid] = partial;
    __syncthreads();

    // 树形归约
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

// ============================================================
// Q8_0 量化内核 (float32 → Q8_0)
//   Q8_0 布局: d(f16,2B) + qs(i8×32, 32B) = 34B per 32 elements
//   每个 Q8_0 block 用 1 个 warp (32 threads)，每 thread 处理 1 元素
//   warp reduce amax，thread 0 写 d，所有 thread 写各自的 qs[lane]
// ============================================================

/// float32 → Q8_0 量化内核。grid: (n_blocks_q8,), block: (32,)
__global__ void moe_cuda_quantize_q8_0_kernel(
    const float* __restrict__ x,
    unsigned char* __restrict__ q,
    int n_blocks_q8)
{
    int blk = blockIdx.x;
    if (blk >= n_blocks_q8) return;
    int lane = threadIdx.x;  // 0..31

    float v = x[blk * QK8_0 + lane];
    float a = fabsf(v);

    // Warp reduce amax (within single warp, __shfl_down_sync is safe)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_down_sync(0xFFFFFFFF, a, offset));
    }
    float amax = __shfl_sync(0xFFFFFFFF, a, 0);

    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

    int qv = (int)roundf(v * id);
    qv = max(-128, min(127, qv));

    unsigned char* block = q + blk * QK8_0_BLOCK_BYTES;
    if (lane == 0) {
        *(__half*)block = __float2half(d);
    }
    ((signed char*)(block + 2))[lane] = (signed char)qv;
}

// ============================================================
// Q4_K × Q8_0 DP4A warp 并行内核
//   x 预量化为 Q8_0，用 DP4A 整数乘法替代 float32 乘法
//   数学公式: dot = d * d_x * sc * sum(q4*q8) - dmin * d_x * m * sum(q8)
//   lane mapping 与 Q4_K warp kernel 完全一致:
//     my_group = lane/4 (8 groups, 4 lanes/group, 8 elements/lane)
//     Q8_0 block index = blk*8 + my_group (每 Q4_K block = 8 Q8_0 blocks)
//     q8 offset within block = (lane%4)*8
//   DP4A: __dp4a(a, b, c) = c + sum(a[i]*b[i]) for 4 bytes (signed int8)
//     q4 值 0-15 作为 signed int8 仍为 0-15，DP4A 正确
// ============================================================

__global__ void moe_cuda_dot_q4k_q8_0_kernel_warp(
    const unsigned char* __restrict__ weight,  // Q4_K 权重
    const unsigned char* __restrict__ x_q8,    // Q8_0 量化后的 x
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* row_data = weight + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;
        const unsigned char* block = row_data + blk * QK4_K_BLOCK_BYTES;

        // Lane 0 读取 d, dmin，广播到整个 warp
        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
            dmin = __half2float(*(__half*)(block + 2));
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);
        dmin = __shfl_sync(0xFFFFFFFF, dmin, 0);

        const unsigned char* scales = block + 4;
        const unsigned char* qs = block + 16;

        // 解包 8 组 (sc, m)，广播到所有 lane
        int my_group = lane >> 2;
        unsigned char my_sc = 0, my_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                my_sc = (unsigned char)(packed & 0xFF);
                my_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        // 读取 Q8_0 数据: Q8_0 block index = blk*8 + my_group
        const unsigned char* q8_block = x_q8 + (size_t)(blk * 8 + my_group) * QK8_0_BLOCK_BYTES;
        float d_x = __half2float(*(__half*)q8_block);
        const signed char* q8_qs = (const signed char*)(q8_block + 2);

        // 读取 Q4 值 (与 Q4_K warp kernel 相同的 lane mapping)
        int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
        const unsigned char* q = qs + base_byte;
        bool low_nibble = ((my_group & 1) == 0);

        // q8 偏移: (lane%4)*8 within the Q8_0 block's qs
        int q8_off = (lane & 3) * 8;

        // 打包 q4 和 q8 为 int32 用于 DP4A (每 4 元素一组)
        // 注意: q8_qs 是 signed char，直接 (int) 会符号扩展，必须先转 unsigned char
        int q4_lo = 0, q8_lo = 0;
        int q4_hi = 0, q8_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q4_0 = low_nibble ? (q[k] & 0x0F) : (q[k] >> 4);
            int q4_1 = low_nibble ? (q[k + 4] & 0x0F) : (q[k + 4] >> 4);
            q4_lo |= (q4_0 << (k * 8));
            q4_hi |= (q4_1 << (k * 8));
            q8_lo |= ((int)(unsigned char)q8_qs[q8_off + k] << (k * 8));
            q8_hi |= ((int)(unsigned char)q8_qs[q8_off + 4 + k] << (k * 8));
        }

        // DP4A: sum(q4*q8) 和 sum(q8)
        // __dp4a(0x01010101, q8, 0) = 1*q8[0]+1*q8[1]+1*q8[2]+1*q8[3] = sum of 4 q8 values
        int sum_q4_q8 = __dp4a(q4_lo, q8_lo, 0) + __dp4a(q4_hi, q8_hi, 0);
        int sum_q8 = __dp4a(0x01010101, q8_lo, 0) + __dp4a(0x01010101, q8_hi, 0);

        // dot = d * d_x * sc * sum(q4*q8) - dmin * d_x * m * sum(q8)
        float block_partial = d * d_x * (float)my_sc * (float)sum_q4_q8
                            - dmin * d_x * (float)my_m * (float)sum_q8;

        // Warp 内归约
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    // 跨 warp shared memory 树形归约
    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

// ============================================================
// Multi-expert batch DP4A kernel (Q4_K × Q8_0)
//   批量处理 4 个选中专家，消除顺序 launch 开销
//   grid: dim3(n_rows, n_experts_selected)
//   blockIdx.y = expert_local, blockIdx.x = row
//   weight: [n_experts_total, n_rows, n_blocks, QK4_K_BLOCK_BYTES]
//   x_q8: shared (stride=0) 或 per-expert (stride=n_q8_blocks_x)
//   y: [n_experts_selected, n_rows] (contiguous)
// ============================================================

__global__ void moe_cuda_dot_q4k_q8_0_kernel_warp_multi_expert(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)  // 0=shared x, >0=per-expert x (in Q8_0 blocks)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    // Weight offset for this expert
    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK4_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;

    // x_q8 offset for this expert
    const unsigned char* x_q8_expert = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_0_BLOCK_BYTES;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * QK4_K_BLOCK_BYTES;

        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
            dmin = __half2float(*(__half*)(block + 2));
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);
        dmin = __shfl_sync(0xFFFFFFFF, dmin, 0);

        const unsigned char* scales = block + 4;
        const unsigned char* qs = block + 16;

        int my_group = lane >> 2;
        unsigned char my_sc = 0, my_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                my_sc = (unsigned char)(packed & 0xFF);
                my_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        const unsigned char* q8_block = x_q8_expert + (size_t)(blk * 8 + my_group) * QK8_0_BLOCK_BYTES;
        float d_x = __half2float(*(__half*)q8_block);
        const signed char* q8_qs = (const signed char*)(q8_block + 2);

        int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
        const unsigned char* q = qs + base_byte;
        bool low_nibble = ((my_group & 1) == 0);
        int q8_off = (lane & 3) * 8;

        int q4_lo = 0, q8_lo = 0;
        int q4_hi = 0, q8_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q4_0 = low_nibble ? (q[k] & 0x0F) : (q[k] >> 4);
            int q4_1 = low_nibble ? (q[k + 4] & 0x0F) : (q[k + 4] >> 4);
            q4_lo |= (q4_0 << (k * 8));
            q4_hi |= (q4_1 << (k * 8));
            q8_lo |= ((int)(unsigned char)q8_qs[q8_off + k] << (k * 8));
            q8_hi |= ((int)(unsigned char)q8_qs[q8_off + 4 + k] << (k * 8));
        }

        int sum_q4_q8 = __dp4a(q4_lo, q8_lo, 0) + __dp4a(q4_hi, q8_hi, 0);
        int sum_q8 = __dp4a(0x01010101, q8_lo, 0) + __dp4a(0x01010101, q8_hi, 0);

        float block_partial = d * d_x * (float)my_sc * (float)sum_q4_q8
                            - dmin * d_x * (float)my_m * (float)sum_q8;

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

// ============================================================
// MMQ Q4_K × Q8_0 DP4A 多行内核 (Matrix Multiply with Quantization)
//   每个块处理 ROWS_PER_BLOCK 行, 每个 warp 处理 1 行 (所有 n_blocks)
//   x_q8 加载到 shared memory, 消除跨 warp 冗余全局读取
//   grid: dim3(n_rows / ROWS_PER_BLOCK, n_experts_selected)
//   y: [n_experts_selected, n_rows] (contiguous)
// ============================================================

#define MMQ_ROWS_PER_BLOCK 16

__global__ void moe_cuda_dot_q4k_q8_0_kernel_mmq(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)  // 0=shared x, >0=per-expert x (in Q8_0 blocks)
{
    int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int row = row_base + warp_id;
    bool row_valid = (row < n_rows_per_expert);

    // Shared memory: x_q8 数据 (协作加载, 消除跨 warp 冗余全局读取)
    // 每个 block 处理 8 行, 8 warps 各处理 1 行, 共享同一份 x_q8
    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_0_BLOCK_BYTES;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    // x_q8 偏移 (per-expert 时按 expert_local 索引)
    const unsigned char* x_q8_expert = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_0_BLOCK_BYTES;

    // 协作加载 x_q8 到 shared memory (coalesced, 256 threads), int4 vectorized
    // x_q8_bytes = n_blocks * 8 * 34, 一定是 16 的倍数
    const int4* x_q8_expert_i4 = (const int4*)x_q8_expert;
    int4* smem_xq8_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        smem_xq8_i4[i] = x_q8_expert_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    // 权重偏移
    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK4_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;

    float partial = 0.0f;

    // 每个 warp 处理所有 n_blocks (8 blocks for n_embd=2048)
    for (int blk = 0; blk < n_blocks; blk++) {
        const unsigned char* block = row_data + blk * QK4_K_BLOCK_BYTES;

        // Lane 0 读取 d, dmin
        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
            dmin = __half2float(*(__half*)(block + 2));
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);
        dmin = __shfl_sync(0xFFFFFFFF, dmin, 0);

        const unsigned char* scales = block + 4;
        const unsigned char* qs = block + 16;

        // Lane 0 解包 8 组 (sc, m), 通过 __shfl_sync 广播
        int my_group = lane >> 2;
        unsigned char my_sc = 0, my_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                my_sc = (unsigned char)(packed & 0xFF);
                my_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        // 从 shared memory 读取 x_q8 (消除全局内存冗余读取)
        const unsigned char* q8_block = smem_xq8 + (size_t)(blk * 8 + my_group) * QK8_0_BLOCK_BYTES;
        float d_x = __half2float(*(__half*)q8_block);
        const signed char* q8_qs = (const signed char*)(q8_block + 2);

        int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
        const unsigned char* q = qs + base_byte;
        bool low_nibble = ((my_group & 1) == 0);
        int q8_off = (lane & 3) * 8;

        int q4_lo = 0, q8_lo = 0;
        int q4_hi = 0, q8_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q4_0 = low_nibble ? (q[k] & 0x0F) : (q[k] >> 4);
            int q4_1 = low_nibble ? (q[k + 4] & 0x0F) : (q[k + 4] >> 4);
            q4_lo |= (q4_0 << (k * 8));
            q4_hi |= (q4_1 << (k * 8));
            q8_lo |= ((int)(unsigned char)q8_qs[q8_off + k] << (k * 8));
            q8_hi |= ((int)(unsigned char)q8_qs[q8_off + 4 + k] << (k * 8));
        }

        int sum_q4_q8 = __dp4a(q4_lo, q8_lo, 0) + __dp4a(q4_hi, q8_hi, 0);
        int sum_q8 = __dp4a(0x01010101, q8_lo, 0) + __dp4a(0x01010101, q8_hi, 0);

        // 累加 per-lane 部分和 (不在循环内做 warp reduce, 改善指令流水线)
        partial += d * d_x * (float)my_sc * (float)sum_q4_q8
                 - dmin * d_x * (float)my_m * (float)sum_q8;
    }

    // 循环结束后做一次 warp 归约 (5 次 __shfl_down_sync, 而非每 block 一次)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    // Lane 0 写入输出
    if (lane == 0) {
        y[expert_local * n_rows_per_expert + row] = partial;
    }
}

// ============================================================
// Q4_K × Q8_1 MMQ 内核 (预计算 sum 优化版)
//   关键优化: 使用 Q8_1 的预计算 s (sum of original values),
//   消除 sum(q8) 的 2 个 DP4A/线程/block, 减少 50% DP4A 指令
//   结构: 8 线程/行 (每组 1 线程), 16 行/block = 128 线程
//   每线程处理 1 个 Q8_1 sub-block (32 元素) per weight block
//   DP4A: 8 次 dot (32/4=8), 0 次 sum (预计算)
//   对比 Q8_0 版: 32 线程/行, 4 DP4A dot + 4 DP4A sum = 8 DP4A/线程/block
// ============================================================

// 32 线程/行 (一个 warp): 4 线程/组 × 8 组, stride-4 块迭代
// 每线程处理 n_blocks/4 个块 (n_blocks=8 时为 2 块), 4x 更高并行度
// 全 warp 归约 (5 次 shfl_down), 对比旧版 8 线程归约 (3 次 shfl_down)

#define MMQ_Q8_1_ROWS_PER_BLOCK 16
#define MMQ_Q8_1_THREADS_PER_ROW 32

__global__ void moe_cuda_dot_q4k_q8_1_kernel_mmq(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)  // 0=shared x, >0=per-expert x
{
    // 32 线程/行 × 16 行/block = 512 线程
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;  // 0..15
    int tid_in_row = tid & 31;
    int g = tid_in_row >> 2;  // 组 0..7 (每组 4 线程)
    int b = tid_in_row & 3;   // 块子索引 0..3 (stride-4 迭代)
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    // Shared memory: x_q8_1 数据 (协作加载, 消除跨行冗余全局读取)
    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    // x_q8_1 偏移 (per-expert 时按 expert_local 索引)
    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    // 协作加载 x_q8_1 到 shared memory (512 threads), 使用 int4 vectorized load
    // x_q8_bytes = n_blocks * 8 * 36, 一定是 16 的倍数
    const int4* x_q8_expert_i4 = (const int4*)x_q8_expert;
    int4* smem_xq8_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        smem_xq8_i4[i] = x_q8_expert_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    // 权重偏移
    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK4_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;

    float partial = 0.0f;

    // Q4_K qs 布局: 4 对组, 每对共享 32 字节
    // group g: pair = g/2, qs_base = pair*32, low = (g%2==0)
    int pair = g >> 1;
    int qs_base = pair * 32;
    bool low = ((g & 1) == 0);

    // Stride-4 迭代: 每线程处理第 b, b+4, b+8, ... 个块
    // n_blocks=8 时每线程 2 块; n_blocks=6 时线程 0-1 处理 2 块, 线程 2-3 处理 1 块
    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* block = row_data + blk * QK4_K_BLOCK_BYTES;

        // 读取 d, dmin (每线程独立读, L1 缓存服务同 pair 线程)
        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));

        // 直接读取本组的 scale 和 min (无需 shfl_sync 广播)
        const unsigned char* scales = block + 4;
        unsigned char sc, m;
        get_scale_min_k4(g, scales, sc, m);

        // 读取 Q8_1 sub-block (从 shared memory)
        const unsigned char* q8_block = smem_xq8 + (size_t)(blk * 8 + g) * QK8_1_BLOCK_BYTES;
        float d8 = __half2float(*(__half*)q8_block);
        float s = __half2float(*(__half*)(q8_block + 2));  // 预计算的 sum
        const unsigned char* q8_qs = q8_block + 4;

        // 读取 Q4_K qs (32 字节 = 32 q4 nibbles for this group)
        const unsigned char* qs = block + 16 + qs_base;

        // 解包 32 个 q4 nibbles 为 8 个 int32, 与 q8 的 8 个 int32 对齐
        // 优化: 用 int32 读取 + shift/mask 一次提取 4 个 nibble (参考 llama.cpp vec_dot_q4_K_q8_1)
        // low=true:  v = qs_int[i] & 0x0F0F0F0F  (取低 nibble)
        // low=false: v = (qs_int[i] >> 4) & 0x0F0F0F0F  (取高 nibble)
        int sumi = 0;
        const int* q8_ints = (const int*)q8_qs;  // q8_qs 4 字节对齐 (block 36B, qs at offset 4)
        const int* qs_int = (const int*)qs;      // qs_base = pair*32, 4 字节对齐
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v = low ? (qs_int[i] & 0x0F0F0F0F) : ((qs_int[i] >> 4) & 0x0F0F0F0F);
            sumi = __dp4a(v, q8_ints[i], sumi);
        }

        // dot = d * d8 * sc * sum(q4*q8) - dmin * m * s
        // s 已预计算 (Q8_1.s = sum(原始 float 值) = d8 * sum(q8_qs))
        partial += d * d8 * (float)sc * (float)sumi - dmin * (float)m * s;
    }

    // 全 warp 归约 (32 线程, 5 次 shfl_down)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    // lane 0 写入结果
    if (tid_in_row == 0) {
        y[expert_local * n_rows_per_expert + row] = partial;
    }
}

// ============================================================
// Q4_K × Q8_1 MMQ kernel — 8 线程/行变体 (小 n_blocks 专用)
//   针对 n_blocks 较小 (如 3) 时 32 线程/行核出现严重线程空闲的问题:
//   32 线程 stride-4 在 n_blocks=3 时仅 8 线程有活干, 75% 线程空转。
//   本核使用 8 线程/行 (每组 1 线程), 每线程处理该组在所有块上的点积,
//   64 行/block = 512 线程, 与主核占用相同。
//   适用条件: n_blocks <= 4 且 n_rows 为 64 的倍数。
// ============================================================

#define MMQ_Q8_1_ROWS_PER_BLOCK_8T 64
#define MMQ_Q8_1_THREADS_PER_ROW_8T 8

__global__ void moe_cuda_dot_q4k_q8_1_kernel_mmq_8t(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)
{
    // 8 线程/行 × 64 行/block = 512 线程
    int tid = threadIdx.x;
    int row_in_block = tid >> 3;  // 0..63
    int g = tid & 7;              // 组 0..7 (每组 1 线程)
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK_8T;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    // Shared memory: x_q8_1 数据
    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    // int4 vectorized load
    const int4* x_q8_expert_i4 = (const int4*)x_q8_expert;
    int4* smem_xq8_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        smem_xq8_i4[i] = x_q8_expert_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK4_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;

    float partial = 0.0f;

    int pair = g >> 1;
    int qs_base = pair * 32;
    bool low = ((g & 1) == 0);

    // 8 线程/行: 每线程顺序处理所有块 (n_blocks 小, 平衡)
    for (int blk = 0; blk < n_blocks; blk++) {
        const unsigned char* block = row_data + blk * QK4_K_BLOCK_BYTES;

        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));

        const unsigned char* scales = block + 4;
        unsigned char sc, m;
        get_scale_min_k4(g, scales, sc, m);

        const unsigned char* q8_block = smem_xq8 + (size_t)(blk * 8 + g) * QK8_1_BLOCK_BYTES;
        float d8 = __half2float(*(__half*)q8_block);
        float s = __half2float(*(__half*)(q8_block + 2));
        const unsigned char* q8_qs = q8_block + 4;

        const unsigned char* qs = block + 16 + qs_base;

        int sumi = 0;
        const int* q8_ints = (const int*)q8_qs;
        const int* qs_int = (const int*)qs;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v = low ? (qs_int[i] & 0x0F0F0F0F) : ((qs_int[i] >> 4) & 0x0F0F0F0F);
            sumi = __dp4a(v, q8_ints[i], sumi);
        }

        partial += d * d8 * (float)sc * (float)sumi - dmin * (float)m * s;
    }

    // 8 线程归约 (mask 0xFF, 3 次 shfl_down)
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0x000000FF, partial, offset);
    }

    if (g == 0) {
        y[expert_local * n_rows_per_expert + row] = partial;
    }
}

// ============================================================
// Q5_K × Q8_1 MMQ kernel (DP4A, 32 线程/行, stride-4 迭代)
//   基于 Q4_K × Q8_1 MMQ kernel, 增加 qh bit 提取 (参考 llama.cpp vec_dot_q5_K_q8_1_impl_vmmq)
//   Q5_K 布局: d(2B) + dmin(2B) + scales(12B) + qh(32B) + qs(128B) = 176B
//   qh 提取: ((qh_int[i] >> g) << 4) & 0x10101010  (bit g of each byte → bit 4)
//   q5 = (qs nibble) | (qh bit << 4), 5-bit value per byte
//   Q8_1 预计算 s = d8 * sum(q8_qs), 消除 sum(q8) DP4A
// ============================================================

__global__ void moe_cuda_dot_q5k_q8_1_kernel_mmq(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)  // 0=shared x, >0=per-expert x
{
    // 32 线程/行 × 16 行/block = 512 线程
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;
    int tid_in_row = tid & 31;
    int g = tid_in_row >> 2;  // 组 0..7 (每组 4 线程)
    int b = tid_in_row & 3;   // 块子索引 0..3 (stride-4 迭代)
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    // Shared memory: x_q8_1 数据 (协作加载, 消除跨行冗余全局读取)
    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    // x_q8_1 偏移 (per-expert 时按 expert_local 索引)
    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    // 协作加载 x_q8_1 到 shared memory (512 threads), int4 vectorized
    // x_q8_bytes = n_blocks * 8 * 36, 一定是 16 的倍数
    const int4* x_q8_expert_i4 = (const int4*)x_q8_expert;
    int4* smem_xq8_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        smem_xq8_i4[i] = x_q8_expert_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    // 权重偏移
    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK5_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK5_K_BLOCK_BYTES;

    float partial = 0.0f;

    // Q5_K qs 布局 (同 Q4_K): 4 对组, 每对共享 32 字节
    // group g: pair = g/2, qs_base = pair*32, low = (g%2==0)
    int pair = g >> 1;
    int qs_base = pair * 32;
    bool low = ((g & 1) == 0);

    // Stride-4 迭代: 每线程处理第 b, b+4, b+8, ... 个块
    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* block = row_data + blk * QK5_K_BLOCK_BYTES;

        // 读取 d, dmin
        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));

        // 直接读取本组的 scale 和 min
        const unsigned char* scales = block + 4;
        unsigned char sc, m;
        get_scale_min_k4(g, scales, sc, m);

        // 读取 Q8_1 sub-block (从 shared memory)
        const unsigned char* q8_block = smem_xq8 + (size_t)(blk * 8 + g) * QK8_1_BLOCK_BYTES;
        float d8 = __half2float(*(__half*)q8_block);
        float s = __half2float(*(__half*)(q8_block + 2));  // 预计算的 sum
        const int* q8_ints = (const int*)(q8_block + 4);

        // Q5_K 布局: qh at offset 16, qs at offset 48
        const unsigned char* qh = block + 16;
        const unsigned char* qs = block + 48;
        const int* qs_int = (const int*)(qs + qs_base);
        // qh: 32 bytes = 8 int32, 所有 pair 共享同一 qh (不同 bit 位置)
        const int* qh_int = (const int*)qh;

        // 解包 32 个 q5 值为 8 个 int32, 与 q8 的 8 个 int32 对齐
        // q5 = (qs nibble) | (qh bit << 4)
        // qh bit g 提取: ((qh_int[i] >> g) << 4) & 0x10101010
        //   - qh_int[i] >> g: bit g of each byte → bit 0
        //   - << 4: bit 0 → bit 4
        //   - & 0x10101010: 保留每字节 bit 4
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v = low ? (qs_int[i] & 0x0F0F0F0F) : ((qs_int[i] >> 4) & 0x0F0F0F0F);
            int vh = ((unsigned int)qh_int[i] >> g) << 4;
            v = v | (vh & 0x10101010);
            sumi = __dp4a(v, q8_ints[i], sumi);
        }

        // dot = d * d8 * sc * sum(q5*q8) - dmin * m * s
        // s 已预计算 (Q8_1.s = sum(原始 float 值) = d8 * sum(q8_qs))
        partial += d * d8 * (float)sc * (float)sumi - dmin * (float)m * s;
    }

    // 全 warp 归约 (32 线程, 5 次 shfl_down)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    // lane 0 写入结果
    if (tid_in_row == 0) {
        y[expert_local * n_rows_per_expert + row] = partial;
    }
}

// ============================================================
// Q5_K × Q8_1 MMQ kernel — 8 线程/行变体 (小 n_blocks 专用)
//   针对 n_blocks 较小 (如 6 的 down 路径) 时 32 线程/行核线程利用率低的问题:
//   32 线程 stride-4 在 n_blocks=6 时仅 4 线程有活干, 87.5% 线程空转。
//   本核使用 8 线程/行 (每组 1 线程), 每线程顺序处理所有块,
//   64 行/block = 512 线程, 与主核占用相同。
//   适用条件: n_blocks <= 8 且 n_rows 为 64 的倍数。
// ============================================================

__global__ void moe_cuda_dot_q5k_q8_1_kernel_mmq_8t(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)
{
    // 8 线程/行 × 64 行/block = 512 线程
    int tid = threadIdx.x;
    int row_in_block = tid >> 3;  // 0..63
    int g = tid & 7;              // 组 0..7 (每组 1 线程)
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK_8T;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    // Shared memory: x_q8_1 数据
    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    // int4 vectorized load
    const int4* x_q8_expert_i4 = (const int4*)x_q8_expert;
    int4* smem_xq8_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        smem_xq8_i4[i] = x_q8_expert_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK5_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK5_K_BLOCK_BYTES;

    float partial = 0.0f;

    int pair = g >> 1;
    int qs_base = pair * 32;
    bool low = ((g & 1) == 0);

    // 8 线程/行: 每线程顺序处理所有块 (n_blocks 小, 平衡)
    for (int blk = 0; blk < n_blocks; blk++) {
        const unsigned char* block = row_data + blk * QK5_K_BLOCK_BYTES;

        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));

        const unsigned char* scales = block + 4;
        unsigned char sc, m;
        get_scale_min_k4(g, scales, sc, m);

        const unsigned char* q8_block = smem_xq8 + (size_t)(blk * 8 + g) * QK8_1_BLOCK_BYTES;
        float d8 = __half2float(*(__half*)q8_block);
        float s = __half2float(*(__half*)(q8_block + 2));
        const int* q8_ints = (const int*)(q8_block + 4);

        // Q5_K 布局: qh at offset 16, qs at offset 48
        const unsigned char* qh = block + 16;
        const unsigned char* qs = block + 48;
        const int* qs_int = (const int*)(qs + qs_base);
        const int* qh_int = (const int*)qh;

        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v = low ? (qs_int[i] & 0x0F0F0F0F) : ((qs_int[i] >> 4) & 0x0F0F0F0F);
            int vh = ((unsigned int)qh_int[i] >> g) << 4;
            v = v | (vh & 0x10101010);
            sumi = __dp4a(v, q8_ints[i], sumi);
        }

        partial += d * d8 * (float)sc * (float)sumi - dmin * (float)m * s;
    }

    // 8 线程归约 (mask 0xFF, 3 次 shfl_down)
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0x000000FF, partial, offset);
    }

    if (g == 0) {
        y[expert_local * n_rows_per_expert + row] = partial;
    }
}

// ============================================================
// Q5_K × Q8_1 MMVQ kernel — 1 行/block, 32 线程 (1 warp), DP4A
//   对标 llama.cpp mul_mat_vec_q: 单 token decode 专用路径
//   相比 MMQ (16 行/block): 16x 更多 block → 更高 SM 占用率
//   32 线程/行 stride-4 迭代: g = lane>>2 (组 0..7), b = lane&3 (stride-4)
//   n_blocks>=4 时全 32 线程活跃, n_blocks=8 时每线程 2 块 × 8 DP4A = 16 DP4A
//   无需 shared memory: x_q8_1 由 L2 cache 缓存 (decode batch=1 时所有行共享同一 x)
// ============================================================

__global__ void moe_cuda_dot_q5k_q8_1_kernel_warp(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int lane = threadIdx.x;  // 0..31 (1 warp = 32 线程)

    int g = lane >> 2;  // 组 0..7 (每组 4 线程, stride-4 迭代)
    int b = lane & 3;   // 块子索引 0..3

    const unsigned char* row_data = weight + (size_t)row * n_blocks * QK5_K_BLOCK_BYTES;

    float partial = 0.0f;

    // Q5_K qs 布局: 4 对组, 每对共享 32 字节
    // group g: pair = g/2, qs_base = pair*32, low = (g%2==0)
    int pair = g >> 1;
    int qs_base = pair * 32;
    bool low = ((g & 1) == 0);

    // Stride-4 迭代: 每线程处理第 b, b+4, b+8, ... 个块
    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* block = row_data + blk * QK5_K_BLOCK_BYTES;

        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));

        const unsigned char* scales = block + 4;
        unsigned char sc, m;
        get_scale_min_k4(g, scales, sc, m);

        // 从 global memory 读取 Q8_1 sub-block (L2 cache 自动缓存)
        const unsigned char* q8_block = x_q8_1 + (size_t)(blk * 8 + g) * QK8_1_BLOCK_BYTES;
        float d8 = __half2float(*(__half*)q8_block);
        float s = __half2float(*(__half*)(q8_block + 2));  // 预计算 sum
        const int* q8_ints = (const int*)(q8_block + 4);

        // Q5_K 布局: qh at offset 16, qs at offset 48
        const int* qs_int = (const int*)(block + 48 + qs_base);
        const int* qh_int = (const int*)(block + 16);

        // 解包 32 个 q5 值为 8 个 int32, 与 q8 的 8 个 int32 对齐
        // q5 = (qs nibble) | (qh bit << 4)
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v = low ? (qs_int[i] & 0x0F0F0F0F) : ((qs_int[i] >> 4) & 0x0F0F0F0F);
            int vh = ((unsigned int)qh_int[i] >> g) << 4;
            v = v | (vh & 0x10101010);
            sumi = __dp4a(v, q8_ints[i], sumi);
        }

        // dot = d * d8 * sc * sum(q5*q8) - dmin * m * s
        partial += d * d8 * (float)sc * (float)sumi - dmin * (float)m * s;
    }

    // 全 warp 归约 (32 线程, 5 次 shfl_down)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        y[row] = partial;
    }
}

// ============================================================
// Q4_K × Q8_1 MMVQ kernel — 1 行/block, 32 线程 (1 warp), DP4A
//   对标 llama.cpp mul_mat_vec_q: 单 token decode 专用路径
//   相比 MMQ (16 行/block): 16x 更多 block → 更高 SM 占用率
//   Q8_1 预计算 s 消除 sum(q8) DP4A (比 Q8_0 warp kernel 更快)
//   32 线程/行 stride-4 迭代: g = lane>>2, b = lane&3
//   n_blocks>=4 时全 32 线程活跃, n_blocks=8 时每线程 2 块 × 8 DP4A = 16 DP4A
//   无需 shared memory: x_q8_1 由 L2 cache 缓存 (decode batch=1 时所有行共享同一 x)
// ============================================================

__global__ void moe_cuda_dot_q4k_q8_1_kernel_warp(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int lane = threadIdx.x;  // 0..31 (1 warp = 32 线程)

    int g = lane >> 2;  // 组 0..7 (每组 4 线程, stride-4 迭代)
    int b = lane & 3;   // 块子索引 0..3

    const unsigned char* row_data = weight + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;

    float partial = 0.0f;

    // Q4_K qs 布局: 4 对组, 每对共享 32 字节
    // group g: pair = g/2, qs_base = pair*32, low = (g%2==0)
    int pair = g >> 1;
    int qs_base = pair * 32;
    bool low = ((g & 1) == 0);

    // Stride-4 迭代: 每线程处理第 b, b+4, b+8, ... 个块
    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* block = row_data + blk * QK4_K_BLOCK_BYTES;

        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));

        const unsigned char* scales = block + 4;
        unsigned char sc, m;
        get_scale_min_k4(g, scales, sc, m);

        // 从 global memory 读取 Q8_1 sub-block (L2 cache 自动缓存)
        const unsigned char* q8_block = x_q8_1 + (size_t)(blk * 8 + g) * QK8_1_BLOCK_BYTES;
        float d8 = __half2float(*(__half*)q8_block);
        float s = __half2float(*(__half*)(q8_block + 2));  // 预计算 sum
        const int* q8_ints = (const int*)(q8_block + 4);

        // Q4_K 布局: qs at offset 16
        const int* qs_int = (const int*)(block + 16 + qs_base);

        // 解包 32 个 q4 nibbles 为 8 个 int32, 与 q8 的 8 个 int32 对齐
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v = low ? (qs_int[i] & 0x0F0F0F0F) : ((qs_int[i] >> 4) & 0x0F0F0F0F);
            sumi = __dp4a(v, q8_ints[i], sumi);
        }

        // dot = d * d8 * sc * sum(q4*q8) - dmin * m * s
        partial += d * d8 * (float)sc * (float)sumi - dmin * (float)m * s;
    }

    // 全 warp 归约 (32 线程, 5 次 shfl_down)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        y[row] = partial;
    }
}

// ============================================================
// 融合 gate+up+SiLU Q4_K × Q8_1 kernel (预计算 sum 优化版, 32 线程/行)
//   将 gate @ x, up @ x, SiLU(gate)*up 融合为单个 kernel
//   关键优化: Q8_1 预计算 s, 消除 sum(q8) DP4A (gate+up 各省 2 DP4A)
//   结构: 32 线程/行 (warp), 16 行/block = 512 线程
//   stride-4 块迭代, 每线程处理 n_blocks/4 个块
//   全 warp 归约 (5 次 shfl_down, gate 和 up 同时)
// ============================================================

__global__ void moe_cuda_fused_gate_up_silu_q4k_q8_1_kernel(
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ up_w,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)
{
    // 32 线程/行 × 16 行/block = 512 线程
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;  // 0..15
    int tid_in_row = tid & 31;
    int g = tid_in_row >> 2;  // 组 0..7 (每组 4 线程)
    int b = tid_in_row & 3;   // 块子索引 0..3 (stride-4 迭代)
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    // Shared memory: x_q8_1 (gate 和 up 共享)
    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    // int4 vectorized load (x_q8_bytes 是 16 的倍数)
    const int4* x_q8_expert_i4 = (const int4*)x_q8_expert;
    int4* smem_xq8_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        smem_xq8_i4[i] = x_q8_expert_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    const unsigned char* gate_row = gate_w
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK4_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;
    const unsigned char* up_row = up_w
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK4_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;

    float gate_partial = 0.0f;
    float up_partial = 0.0f;

    int pair = g >> 1;
    int qs_base = pair * 32;
    bool low = ((g & 1) == 0);

    // Stride-4 迭代: 每线程处理第 b, b+4, b+8, ... 个块
    for (int blk = b; blk < n_blocks; blk += 4) {
        // ===== 共享 x_q8_1 block (gate 和 up 复用) =====
        const unsigned char* q8_block = smem_xq8 + (size_t)(blk * 8 + g) * QK8_1_BLOCK_BYTES;
        float d8 = __half2float(*(__half*)q8_block);
        float s = __half2float(*(__half*)(q8_block + 2));  // 预计算 sum
        const int* q8_ints = (const int*)(q8_block + 4);

        // ===== gate 计算 =====
        {
            const unsigned char* block = gate_row + blk * QK4_K_BLOCK_BYTES;
            float d = __half2float(*(__half*)block);
            float dmin = __half2float(*(__half*)(block + 2));
            const unsigned char* scales = block + 4;
            unsigned char sc, m;
            get_scale_min_k4(g, scales, sc, m);
            const int* qs_int = (const int*)(block + 16 + qs_base);

            int sumi = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int v = low ? (qs_int[i] & 0x0F0F0F0F) : ((qs_int[i] >> 4) & 0x0F0F0F0F);
                sumi = __dp4a(v, q8_ints[i], sumi);
            }
            gate_partial += d * d8 * (float)sc * (float)sumi - dmin * (float)m * s;
        }

        // ===== up 计算 (复用 q8_ints, d8, s) =====
        {
            const unsigned char* block = up_row + blk * QK4_K_BLOCK_BYTES;
            float d = __half2float(*(__half*)block);
            float dmin = __half2float(*(__half*)(block + 2));
            const unsigned char* scales = block + 4;
            unsigned char sc, m;
            get_scale_min_k4(g, scales, sc, m);
            const int* qs_int = (const int*)(block + 16 + qs_base);

            int sumi = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int v = low ? (qs_int[i] & 0x0F0F0F0F) : ((qs_int[i] >> 4) & 0x0F0F0F0F);
                sumi = __dp4a(v, q8_ints[i], sumi);
            }
            up_partial += d * d8 * (float)sc * (float)sumi - dmin * (float)m * s;
        }
    }

    // 全 warp 归约 (32 线程, 5 次 shfl_down, gate 和 up 同时)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_partial += __shfl_down_sync(0xFFFFFFFF, gate_partial, offset);
        up_partial += __shfl_down_sync(0xFFFFFFFF, up_partial, offset);
    }

    // SiLU(gate) * up, 写入 y
    if (tid_in_row == 0) {
        float silu = gate_partial / (1.0f + expf(-gate_partial));
        y[expert_local * n_rows_per_expert + row] = silu * up_partial;
    }
}

// ============================================================
// 融合 gate+up+SiLU Q4_K MMQ kernel
//   将 gate @ x, up @ x, SiLU(gate)*up 三个操作融合为单个 kernel
//   优势: x_q8 只加载一次到 smem, sum_q8 只算一次 (gate/up 共享 x_q8)
//         减少 2 个 kernel launch, 消除 gate_out/up_out 中间存取
//   输出: y = SiLU(gate_w @ x) * (up_w @ x)
// ============================================================
__global__ void moe_cuda_fused_gate_up_silu_q4k_kernel(
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ up_w,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)
{
    int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int row = row_base + warp_id;
    bool row_valid = (row < n_rows_per_expert);

    // Shared memory: x_q8 (gate 和 up 共享)
    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_0_BLOCK_BYTES;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    const unsigned char* x_q8_expert = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_0_BLOCK_BYTES;

    // 协作加载 x_q8 到 shared memory (仅 1 次, gate/up 共享), int4 vectorized
    // x_q8_bytes = n_blocks * 8 * 34, 一定是 16 的倍数
    const int4* x_q8_expert_i4 = (const int4*)x_q8_expert;
    int4* smem_xq8_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        smem_xq8_i4[i] = x_q8_expert_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    // gate_w 和 up_w 的行指针
    const unsigned char* gate_row = gate_w
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK4_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;
    const unsigned char* up_row = up_w
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK4_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;

    float gate_partial = 0.0f;
    float up_partial = 0.0f;

    // lane 映射常量 (gate 和 up 共享相同的 lane 映射)
    int my_group = lane >> 2;
    int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
    int q8_off = (lane & 3) * 8;
    bool low_nibble = ((my_group & 1) == 0);

    for (int blk = 0; blk < n_blocks; blk++) {
        // ===== 共享 x_q8 block (gate 和 up 复用) =====
        const unsigned char* q8_block = smem_xq8 + (size_t)(blk * 8 + my_group) * QK8_0_BLOCK_BYTES;
        float d_x = __half2float(*(__half*)q8_block);
        const signed char* q8_qs = (const signed char*)(q8_block + 2);

        // x_q8 的 DP4A 输入 (gate 和 up 共享, 只算一次)
        int q8_lo = 0, q8_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            q8_lo |= ((int)(unsigned char)q8_qs[q8_off + k] << (k * 8));
            q8_hi |= ((int)(unsigned char)q8_qs[q8_off + 4 + k] << (k * 8));
        }
        int sum_q8 = __dp4a(0x01010101, q8_lo, 0) + __dp4a(0x01010101, q8_hi, 0);

        // ===== gate 计算 =====
        const unsigned char* g_block = gate_row + blk * QK4_K_BLOCK_BYTES;
        float g_d = 0.0f, g_dmin = 0.0f;
        if (lane == 0) {
            g_d = __half2float(*(__half*)g_block);
            g_dmin = __half2float(*(__half*)(g_block + 2));
        }
        g_d = __shfl_sync(0xFFFFFFFF, g_d, 0);
        g_dmin = __shfl_sync(0xFFFFFFFF, g_dmin, 0);

        const unsigned char* g_scales = g_block + 4;
        const unsigned char* g_qs = g_block + 16;

        unsigned char g_sc = 0, g_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, g_scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                g_sc = (unsigned char)(packed & 0xFF);
                g_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        const unsigned char* g_q = g_qs + base_byte;
        int g_q4_lo = 0, g_q4_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q4_0 = low_nibble ? (g_q[k] & 0x0F) : (g_q[k] >> 4);
            int q4_1 = low_nibble ? (g_q[k + 4] & 0x0F) : (g_q[k + 4] >> 4);
            g_q4_lo |= (q4_0 << (k * 8));
            g_q4_hi |= (q4_1 << (k * 8));
        }
        int g_sum_q4_q8 = __dp4a(g_q4_lo, q8_lo, 0) + __dp4a(g_q4_hi, q8_hi, 0);

        gate_partial += g_d * d_x * (float)g_sc * (float)g_sum_q4_q8
                      - g_dmin * d_x * (float)g_m * (float)sum_q8;

        // ===== up 计算 (复用 q8_lo, q8_hi, sum_q8) =====
        const unsigned char* u_block = up_row + blk * QK4_K_BLOCK_BYTES;
        float u_d = 0.0f, u_dmin = 0.0f;
        if (lane == 0) {
            u_d = __half2float(*(__half*)u_block);
            u_dmin = __half2float(*(__half*)(u_block + 2));
        }
        u_d = __shfl_sync(0xFFFFFFFF, u_d, 0);
        u_dmin = __shfl_sync(0xFFFFFFFF, u_dmin, 0);

        const unsigned char* u_scales = u_block + 4;
        const unsigned char* u_qs = u_block + 16;

        unsigned char u_sc = 0, u_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, u_scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                u_sc = (unsigned char)(packed & 0xFF);
                u_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        const unsigned char* u_q = u_qs + base_byte;
        int u_q4_lo = 0, u_q4_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q4_0 = low_nibble ? (u_q[k] & 0x0F) : (u_q[k] >> 4);
            int q4_1 = low_nibble ? (u_q[k + 4] & 0x0F) : (u_q[k + 4] >> 4);
            u_q4_lo |= (q4_0 << (k * 8));
            u_q4_hi |= (q4_1 << (k * 8));
        }
        int u_sum_q4_q8 = __dp4a(u_q4_lo, q8_lo, 0) + __dp4a(u_q4_hi, q8_hi, 0);

        up_partial += u_d * d_x * (float)u_sc * (float)u_sum_q4_q8
                    - u_dmin * d_x * (float)u_m * (float)sum_q8;
    }

    // Warp reduce (gate 和 up 同时归约)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_partial += __shfl_down_sync(0xFFFFFFFF, gate_partial, offset);
        up_partial += __shfl_down_sync(0xFFFFFFFF, up_partial, offset);
    }

    // SiLU(gate) * up, 直接写入输出 (无需中间 gate_out/up_out)
    if (lane == 0) {
        float silu = gate_partial * (1.0f / (1.0f + expf(-gate_partial)));
        y[expert_local * n_rows_per_expert + row] = silu * up_partial;
    }
}

// ============================================================
// Multi-expert Q5_K warp kernel (for Q5_K down matmul)
//   grid: dim3(n_rows, n_experts_selected)
//   x: [n_experts_selected, x_stride] (float32, per-expert)
// ============================================================

__global__ void moe_cuda_dot_q5k_batch_kernel_warp_multi_expert(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_stride)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * QK5_K_BLOCK_BYTES
        + (size_t)row * n_blocks * QK5_K_BLOCK_BYTES;
    const float* x_expert = x + (size_t)expert_local * x_stride;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * QK5_K_BLOCK_BYTES;

        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
            dmin = __half2float(*(__half*)(block + 2));
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);
        dmin = __shfl_sync(0xFFFFFFFF, dmin, 0);

        const unsigned char* scales = block + 4;
        const unsigned char* qh = block + 4 + 12;
        const unsigned char* qs = block + 4 + 12 + 32;

        int my_group = lane >> 2;
        unsigned char my_sc = 0, my_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                my_sc = (unsigned char)(packed & 0xFF);
                my_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        float d_sc = d * (float)my_sc;
        float dmin_m = dmin * (float)my_m;

        int group_pair = lane >> 3;
        bool is_high = (lane & 4) != 0;
        int l_start = (lane & 3) * 8;
        int ql_byte_base = group_pair * 32 + l_start;
        int x_off = blk * QK_K + lane * 8;
        int qh_bit = my_group;
        unsigned int qh_mask = 1u << qh_bit;

        const unsigned char* ql_p = qs + ql_byte_base;
        const unsigned char* qh_p = qh + l_start;

        float block_partial = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int q5 = is_high ? (ql_p[k] >> 4) : (ql_p[k] & 0x0F);
            q5 += (qh_p[k] & qh_mask) ? 16 : 0;
            block_partial += (d_sc * (float)q5 - dmin_m) * x_expert[x_off + k];
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

// ============================================================
// Multi-expert kernels with pointer arrays (非居民 L1-L5 批量化)
//   grid: dim3(n_rows, n_experts_selected)
//   weight_ptrs: [n_experts_selected] device array of weight pointers
//   每个专家的权重在独立 GPU 缓冲区，通过指针数组索引
// ============================================================

__global__ void moe_cuda_dot_q4k_q8_0_kernel_warp_multi_ptr(
    const unsigned char* __restrict__ const* weight_ptrs,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    int x_q8_stride_blocks)  // 0=shared x, >0=per-expert x (in Q8_0 blocks)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    // 通过指针数组获取该专家的权重基址
    const unsigned char* row_data = weight_ptrs[expert_local]
        + (size_t)row * n_blocks * QK4_K_BLOCK_BYTES;

    const unsigned char* x_q8_expert = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_0_BLOCK_BYTES;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * QK4_K_BLOCK_BYTES;

        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
            dmin = __half2float(*(__half*)(block + 2));
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);
        dmin = __shfl_sync(0xFFFFFFFF, dmin, 0);

        const unsigned char* scales = block + 4;
        const unsigned char* qs = block + 16;

        int my_group = lane >> 2;
        unsigned char my_sc = 0, my_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                my_sc = (unsigned char)(packed & 0xFF);
                my_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        const unsigned char* q8_block = x_q8_expert + (size_t)(blk * 8 + my_group) * QK8_0_BLOCK_BYTES;
        float d_x = __half2float(*(__half*)q8_block);
        const signed char* q8_qs = (const signed char*)(q8_block + 2);

        int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
        const unsigned char* q = qs + base_byte;
        bool low_nibble = ((my_group & 1) == 0);
        int q8_off = (lane & 3) * 8;

        int q4_lo = 0, q8_lo = 0;
        int q4_hi = 0, q8_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q4_0 = low_nibble ? (q[k] & 0x0F) : (q[k] >> 4);
            int q4_1 = low_nibble ? (q[k + 4] & 0x0F) : (q[k + 4] >> 4);
            q4_lo |= (q4_0 << (k * 8));
            q4_hi |= (q4_1 << (k * 8));
            q8_lo |= ((int)(unsigned char)q8_qs[q8_off + k] << (k * 8));
            q8_hi |= ((int)(unsigned char)q8_qs[q8_off + 4 + k] << (k * 8));
        }

        int sum_q4_q8 = __dp4a(q4_lo, q8_lo, 0) + __dp4a(q4_hi, q8_hi, 0);
        int sum_q8 = __dp4a(0x01010101, q8_lo, 0) + __dp4a(0x01010101, q8_hi, 0);

        float block_partial = d * d_x * (float)my_sc * (float)sum_q4_q8
                            - dmin * d_x * (float)my_m * (float)sum_q8;

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

__global__ void moe_cuda_dot_q5k_batch_kernel_warp_multi_ptr(
    const unsigned char* __restrict__ const* weight_ptrs,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    int x_stride)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    const unsigned char* row_data = weight_ptrs[expert_local]
        + (size_t)row * n_blocks * QK5_K_BLOCK_BYTES;
    const float* x_expert = x + (size_t)expert_local * x_stride;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * QK5_K_BLOCK_BYTES;

        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
            dmin = __half2float(*(__half*)(block + 2));
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);
        dmin = __shfl_sync(0xFFFFFFFF, dmin, 0);

        const unsigned char* scales = block + 4;
        const unsigned char* qh = block + 4 + 12;
        const unsigned char* qs = block + 4 + 12 + 32;

        int my_group = lane >> 2;
        unsigned char my_sc = 0, my_m = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int packed = 0;
            if (lane == 0) {
                unsigned char s, mm;
                get_scale_min_k4(g, scales, s, mm);
                packed = (int)s | ((int)mm << 8);
            }
            packed = __shfl_sync(0xFFFFFFFF, packed, 0);
            if (my_group == g) {
                my_sc = (unsigned char)(packed & 0xFF);
                my_m = (unsigned char)((packed >> 8) & 0xFF);
            }
        }

        float d_sc = d * (float)my_sc;
        float dmin_m = dmin * (float)my_m;

        int group_pair = lane >> 3;
        bool is_high = (lane & 4) != 0;
        int l_start = (lane & 3) * 8;
        int ql_byte_base = group_pair * 32 + l_start;
        int x_off = blk * QK_K + lane * 8;
        int qh_bit = my_group;
        unsigned int qh_mask = 1u << qh_bit;

        const unsigned char* ql_p = qs + ql_byte_base;
        const unsigned char* qh_p = qh + l_start;

        float block_partial = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int q5 = is_high ? (ql_p[k] >> 4) : (ql_p[k] & 0x0F);
            q5 += (qh_p[k] & qh_mask) ? 16 : 0;
            block_partial += (d_sc * (float)q5 - dmin_m) * x_expert[x_off + k];
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

// ============================================================
// Q5_K × Q8_1 MMQ kernel (multi_ptr 版, DP4A, 32 线程/行)
//   用于非居民 L1-L5 路径: 每个专家权重在独立 GPU 缓冲区
//   通过指针数组索引, 其余同 moe_cuda_dot_q5k_q8_1_kernel_mmq
// ============================================================

__global__ void moe_cuda_dot_q5k_q8_1_kernel_mmq_multi_ptr(
    const unsigned char* __restrict__ const* weight_ptrs,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    int x_q8_stride_blocks)  // 0=shared x, >0=per-expert x
{
    // 32 线程/行 × 16 行/block = 512 线程
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;
    int tid_in_row = tid & 31;
    int g = tid_in_row >> 2;
    int b = tid_in_row & 3;
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    // int4 vectorized load (x_q8_bytes 是 16 的倍数)
    const int4* x_q8_expert_i4 = (const int4*)x_q8_expert;
    int4* smem_xq8_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        smem_xq8_i4[i] = x_q8_expert_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    const unsigned char* row_data = weight_ptrs[expert_local]
        + (size_t)row * n_blocks * QK5_K_BLOCK_BYTES;

    float partial = 0.0f;

    int pair = g >> 1;
    int qs_base = pair * 32;
    bool low = ((g & 1) == 0);

    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* block = row_data + blk * QK5_K_BLOCK_BYTES;

        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));

        const unsigned char* scales = block + 4;
        unsigned char sc, m;
        get_scale_min_k4(g, scales, sc, m);

        const unsigned char* q8_block = smem_xq8 + (size_t)(blk * 8 + g) * QK8_1_BLOCK_BYTES;
        float d8 = __half2float(*(__half*)q8_block);
        float s = __half2float(*(__half*)(q8_block + 2));
        const int* q8_ints = (const int*)(q8_block + 4);

        const unsigned char* qh = block + 16;
        const unsigned char* qs = block + 48;
        const int* qs_int = (const int*)(qs + qs_base);
        const int* qh_int = (const int*)qh;

        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v = low ? (qs_int[i] & 0x0F0F0F0F) : ((qs_int[i] >> 4) & 0x0F0F0F0F);
            int vh = ((unsigned int)qh_int[i] >> g) << 4;
            v = v | (vh & 0x10101010);
            sumi = __dp4a(v, q8_ints[i], sumi);
        }

        partial += d * d8 * (float)sc * (float)sumi - dmin * (float)m * s;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (tid_in_row == 0) {
        y[expert_local * n_rows_per_expert + row] = partial;
    }
}

// ============================================================
// Multi-head batch dot product kernels
// 将 128 次 per-head kernel launch 合并为 1 次
// grid: dim3(n_rows, n_head), 每个块处理一个 (head, row) 点积
// weight: [n_head, n_rows, n_blocks, block_bytes]
// x: [n_head, x_stride] (每个 head 的输入向量)
// y: [n_head, n_rows] (每个 head 的输出)
// ============================================================

__global__ void moe_cuda_dot_q6k_batch_multi_head_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows, int n_blocks, int x_stride)
{
    int row = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    extern __shared__ float smem[];

    float partial = 0.0f;
    if (tid < n_blocks) {
        const unsigned char* row_data = weight + ((size_t)head * n_rows + row) * n_blocks * QK6_K_BLOCK_BYTES;
        const unsigned char* block = row_data + tid * QK6_K_BLOCK_BYTES;
        const float* xh = x + (size_t)head * x_stride;

        const unsigned char* ql_p = block;
        const unsigned char* qh_p = block + QK_K / 2;
        const signed char* sc_p = (const signed char*)(block + QK_K / 2 + QK_K / 4);
        float d = __half2float(*(__half*)(block + QK_K / 2 + QK_K / 4 + QK_K / 16));

        int x_off = tid * QK_K;
        for (int n = 0; n < 2; n++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = ((ql_p[l] & 0x0F) | (((qh_p[l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4)) - 32;
                partial += d * sc_p[is + 0] * q1 * xh[x_off + l];
                partial += d * sc_p[is + 2] * q2 * xh[x_off + 32 + l];
                partial += d * sc_p[is + 4] * q3 * xh[x_off + 64 + l];
                partial += d * sc_p[is + 6] * q4 * xh[x_off + 96 + l];
            }
            ql_p += 64;
            qh_p += 32;
            sc_p += 8;
            x_off += 128;
        }
    }
    smem[tid] = partial;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) { smem[tid] += smem[tid + offset]; }
        __syncthreads();
    }
    if (tid == 0) { y[head * n_rows + row] = smem[0]; }
}

__global__ void moe_cuda_dot_q4k_batch_multi_head_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows, int n_blocks, int x_stride)
{
    int row = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    extern __shared__ float smem[];

    float partial = 0.0f;
    if (tid < n_blocks) {
        const unsigned char* row_data = weight + ((size_t)head * n_rows + row) * n_blocks * QK4_K_BLOCK_BYTES;
        const unsigned char* block = row_data + tid * QK4_K_BLOCK_BYTES;
        const float* xh = x + (size_t)head * x_stride;

        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));
        const unsigned char* scales = block + 4;
        const unsigned char* qs = block + 4 + 12;

        int x_off = tid * QK_K;
        const unsigned char* q = qs;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4(is, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            float d1 = d * sc1;
            float m1f = dmin * m1;
            float d2 = d * sc2;
            float m2f = dmin * m2;
            for (int l = 0; l < 32; l++) {
                partial += (d1 * (q[l] & 0x0F) - m1f) * xh[x_off + l];
            }
            for (int l = 0; l < 32; l++) {
                partial += (d2 * (q[l] >> 4) - m2f) * xh[x_off + 32 + l];
            }
            q += 32;
            is += 2;
            x_off += 64;
        }
    }
    smem[tid] = partial;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) { smem[tid] += smem[tid + offset]; }
        __syncthreads();
    }
    if (tid == 0) { y[head * n_rows + row] = smem[0]; }
}

__global__ void moe_cuda_dot_q5k_batch_multi_head_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows, int n_blocks, int x_stride)
{
    int row = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    extern __shared__ float smem[];

    float partial = 0.0f;
    if (tid < n_blocks) {
        const unsigned char* row_data = weight + ((size_t)head * n_rows + row) * n_blocks * QK5_K_BLOCK_BYTES;
        const unsigned char* block = row_data + tid * QK5_K_BLOCK_BYTES;
        const float* xh = x + (size_t)head * x_stride;

        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));
        const unsigned char* scales = block + 4;
        const unsigned char* qh = block + 4 + 12;
        const unsigned char* qs = block + 4 + 12 + 32;

        int x_off = tid * QK_K;
        const unsigned char* ql = qs;
        int is = 0;
        unsigned int u1 = 1;
        unsigned int u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4(is, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            float d1 = d * sc1;
            float m1f = dmin * m1;
            float d2 = d * sc2;
            float m2f = dmin * m2;
            for (int l = 0; l < 32; l++) {
                float q = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16.0f : 0.0f);
                partial += (d1 * q - m1f) * xh[x_off + l];
            }
            for (int l = 0; l < 32; l++) {
                float q = (ql[l] >> 4) + ((qh[l] & u2) ? 16.0f : 0.0f);
                partial += (d2 * q - m2f) * xh[x_off + 32 + l];
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
            x_off += 64;
        }
    }
    smem[tid] = partial;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) { smem[tid] += smem[tid + offset]; }
        __syncthreads();
    }
    if (tid == 0) { y[head * n_rows + row] = smem[0]; }
}

__global__ void moe_cuda_dot_q8_0_batch_multi_head_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows, int n_blocks, int x_stride)
{
    int row = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    extern __shared__ float smem[];

    float partial = 0.0f;
    if (tid < n_blocks) {
        const unsigned char* row_data = weight + ((size_t)head * n_rows + row) * n_blocks * QK8_0_BLOCK_BYTES;
        const unsigned char* block = row_data + tid * QK8_0_BLOCK_BYTES;
        const float* xh = x + (size_t)head * x_stride;

        float d = __half2float(*(__half*)block);
        const signed char* qs = (const signed char*)(block + 2);

        int x_off = tid * QK8_0;
        partial = 0.0f;
        for (int l = 0; l < QK8_0; l++) {
            partial += qs[l] * xh[x_off + l];
        }
        partial *= d;
    }
    smem[tid] = partial;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) { smem[tid] += smem[tid + offset]; }
        __syncthreads();
    }
    if (tid == 0) { y[head * n_rows + row] = smem[0]; }
}

// ============================================================
// Q8_0 × Q8_0 DP4A multi-head kernel (k_b/v_b absorption)
//   x 预量化为 Q8_0 (per-head strided), 用 DP4A 整数乘法替代 float32
//   数学公式: dot = d_w * d_x * sum(qs_w[i] * qs_x[i])
//   grid: dim3(n_rows, n_head), block: 32 * n_warps
//   每个 warp 处理 4 个 Q8_0 block (4 blocks × 8 element-groups × 4 elems = 128 elems)
//   lane l → block_within_warp = l/8, element_group = l%8
//   每 thread 用 1 次 DP4A 处理 4 个元素
// ============================================================

__global__ void moe_cuda_dot_q8_0_q8_0_multi_head_kernel(
    const unsigned char* __restrict__ weight,  // Q8_0 [n_head, n_rows, n_blocks, 34B]
    const unsigned char* __restrict__ x_q8,     // Q8_0 [n_head, n_blocks, 34B]
    float* __restrict__ y,                       // [n_head * n_rows]
    int n_rows, int n_blocks)
{
    int row = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    // 每个 warp 处理 4 个 Q8_0 block per iteration
    for (int blk_base = warp_id * 4; blk_base < n_blocks; blk_base += n_warps * 4) {
        int blk = blk_base + (lane >> 3);      // block within this iteration (0-3)
        int eg = lane & 7;                      // element group (0-7, each handles 4 elements)

        if (blk < n_blocks) {
            const unsigned char* w_block = weight + ((size_t)head * n_rows + row) * n_blocks * QK8_0_BLOCK_BYTES + (size_t)blk * QK8_0_BLOCK_BYTES;
            const unsigned char* x_block = x_q8 + ((size_t)head * n_blocks + blk) * QK8_0_BLOCK_BYTES;

            float d_w = __half2float(*(__half*)w_block);
            float d_x = __half2float(*(__half*)x_block);
            const signed char* qs_w = (const signed char*)(w_block + 2);
            const signed char* qs_x = (const signed char*)(x_block + 2);

            // Pack 4 elements for DP4A (注意: signed char → unsigned char 避免符号扩展)
            int w_packed = 0, x_packed = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                w_packed |= ((int)(unsigned char)qs_w[eg * 4 + k] << (k * 8));
                x_packed |= ((int)(unsigned char)qs_x[eg * 4 + k] << (k * 8));
            }
            int dp4a_result = __dp4a(w_packed, x_packed, 0);
            partial += d_w * d_x * (float)dp4a_result;
        }
    }

    // Warp 内归约
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    // 跨 warp shared memory 树形归约
    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[head * n_rows + row] = smem[0];
    }
}

// ============================================================
// Q8_0 × Q8_0 DP4A warp 并行内核 (2D 权重)
//   x 预量化为 Q8_0，用 DP4A 整数乘法替代 float32
//   数学公式: dot = d_w * d_x * sum(qs_w[i] * qs_x[i])
//   每个 warp 处理 4 个 Q8_0 block per iteration (128 elements)
//   lane l → block_within_warp = l/8, element_group = l%8
// ============================================================

__global__ void moe_cuda_dot_q8_0_q8_0_kernel_warp(
    const unsigned char* __restrict__ weight,  // Q8_0 [n_rows, n_blocks, 34B]
    const unsigned char* __restrict__ x_q8,    // Q8_0 [n_blocks, 34B]
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    for (int blk_base = warp_id * 4; blk_base < n_blocks; blk_base += n_warps * 4) {
        int blk = blk_base + (lane >> 3);
        int eg = lane & 7;

        if (blk < n_blocks) {
            const unsigned char* w_block = weight + (size_t)row * n_blocks * QK8_0_BLOCK_BYTES + (size_t)blk * QK8_0_BLOCK_BYTES;
            const unsigned char* x_block = x_q8 + (size_t)blk * QK8_0_BLOCK_BYTES;

            float d_w = __half2float(*(__half*)w_block);
            float d_x = __half2float(*(__half*)x_block);
            const signed char* qs_w = (const signed char*)(w_block + 2);
            const signed char* qs_x = (const signed char*)(x_block + 2);

            int w_packed = 0, x_packed = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                w_packed |= ((int)(unsigned char)qs_w[eg * 4 + k] << (k * 8));
                x_packed |= ((int)(unsigned char)qs_x[eg * 4 + k] << (k * 8));
            }
            int dp4a_result = __dp4a(w_packed, x_packed, 0);
            partial += d_w * d_x * (float)dp4a_result;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

// ============================================================
// Multi-head Q8_0 quantization kernel (strided input)
//   x: [n_head, x_stride] f32 → q: [n_head, n_blocks_q8, 34B]
//   grid: dim3(n_blocks_q8, n_head), block: 32 threads
// ============================================================

__global__ void moe_cuda_quantize_q8_0_multi_head_kernel(
    const float* __restrict__ x,
    unsigned char* __restrict__ q,
    int n_blocks_q8, int x_stride)
{
    int head = blockIdx.y;
    int blk = blockIdx.x;
    if (blk >= n_blocks_q8) return;
    int lane = threadIdx.x;

    float v = x[(size_t)head * x_stride + blk * QK8_0 + lane];
    float a = fabsf(v);

    // Warp reduce amax
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_down_sync(0xFFFFFFFF, a, offset));
    }
    float amax = __shfl_sync(0xFFFFFFFF, a, 0);

    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

    int qv = (int)roundf(v * id);
    qv = max(-128, min(127, qv));

    unsigned char* block = q + ((size_t)head * n_blocks_q8 + blk) * QK8_0_BLOCK_BYTES;
    if (lane == 0) {
        *(__half*)block = __float2half(d);
    }
    ((signed char*)(block + 2))[lane] = (signed char)qv;
}

// ============================================================
// Batch multi-head Q8_0 quantization kernel
//   x: [batch, n_head, x_stride] f32 → q: [batch, n_head, n_blocks_q8, 34B]
//   grid: dim3(n_blocks_q8, n_head, batch), block: 32 threads
// ============================================================

__global__ void moe_cuda_quantize_q8_0_multi_head_batch_kernel(
    const float* __restrict__ x,
    unsigned char* __restrict__ q,
    int n_blocks_q8, int x_stride, int n_head)
{
    int b = blockIdx.z;
    int head = blockIdx.y;
    int blk = blockIdx.x;
    if (blk >= n_blocks_q8) return;
    int lane = threadIdx.x;

    int x_offset = (b * n_head + head) * x_stride + blk * QK8_0 + lane;
    float v = x[x_offset];
    float a = fabsf(v);

    // Warp reduce amax
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_down_sync(0xFFFFFFFF, a, offset));
    }
    float amax = __shfl_sync(0xFFFFFFFF, a, 0);

    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

    int qv = (int)roundf(v * id);
    qv = max(-128, min(127, qv));

    unsigned char* block = q + ((size_t)(b * n_head + head) * n_blocks_q8 + blk) * QK8_0_BLOCK_BYTES;
    if (lane == 0) {
        *(__half*)block = __float2half(d);
    }
    ((signed char*)(block + 2))[lane] = (signed char)qv;
}

// ============================================================
// Batch multi-head Q8_0 × Q8_0 DP4A kernel
//   weight: [n_head, n_rows, n_blocks, 34B]
//   x_q8:   [batch, n_head, n_blocks, 34B]
//   y:      [batch, n_head * n_rows]
//   grid: dim3(n_rows, n_head, batch)
// ============================================================

__global__ void moe_cuda_dot_q8_0_q8_0_multi_head_batch_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_rows, int n_blocks, int n_head)
{
    int row = blockIdx.x;
    int head = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    // 每个 warp 处理 4 个 Q8_0 block per iteration
    for (int blk_base = warp_id * 4; blk_base < n_blocks; blk_base += n_warps * 4) {
        int blk = blk_base + (lane >> 3);
        int eg = lane & 7;

        if (blk < n_blocks) {
            const unsigned char* w_block = weight + ((size_t)head * n_rows + row) * n_blocks * QK8_0_BLOCK_BYTES + (size_t)blk * QK8_0_BLOCK_BYTES;
            const unsigned char* x_block = x_q8 + ((size_t)(b * n_head + head) * n_blocks + blk) * QK8_0_BLOCK_BYTES;

            float d_w = __half2float(*(__half*)w_block);
            float d_x = __half2float(*(__half*)x_block);
            const signed char* qs_w = (const signed char*)(w_block + 2);
            const signed char* qs_x = (const signed char*)(x_block + 2);

            int w_packed = 0, x_packed = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                w_packed |= ((int)(unsigned char)qs_w[eg * 4 + k] << (k * 8));
                x_packed |= ((int)(unsigned char)qs_x[eg * 4 + k] << (k * 8));
            }
            int dp4a_result = __dp4a(w_packed, x_packed, 0);
            partial += d_w * d_x * (float)dp4a_result;
        }
    }

    // Warp 内归约
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    // 跨 warp shared memory 树形归约
    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[(size_t)b * n_head * n_rows + head * n_rows + row] = smem[0];
    }
}

// ============================================================
// KQV v2: 优化版 Q8_0 × Q8_0 multi-head batch DP4A kernel
//
// v1 瓶颈 (moe_kernels.cu:3162):
//   - block_size = n_warps*32, 但每 warp 只用 4 thread (lane>>3=0..3)
//   - 32 thread 中 28 thread idle (75% 浪费)
//   - 每 warp 4 DP4A/iter, 4 blocks/warp/iter
//
// v2 优化 (对标 llama.cpp mul_mat_vec_q 协作模式):
//   - 32 thread/warp 全部参与, 每 thread 1 DP4A (4 元素)
//   - 1 warp 覆盖 32 groups = 4 blocks/iter (与 v1 相同吞吐, 但 1 warp 即可)
//   - nwarps=4 协作: blocks_per_iter = 4 warps * 4 blocks = 16 blocks/iter
//   - cross-warp smem reduce (与 v7 gate+up 一致)
//   - 对 GLM-4.7-Flash: n_blocks=64 (n_embd=2048/32), 4 轮完成 (vs v1 1 warp 16 轮)
//
// 矩阵布局不变: weight[n_head, n_rows, n_blocks, 34B], x_q8[batch, n_head, n_blocks, 34B]
// ============================================================

template <int c_nwarps>
__launch_bounds__(c_nwarps * 32, 1)
__global__ void moe_cuda_dot_q8_0_q8_0_multi_head_batch_v2_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_rows, int n_blocks, int n_head)
{
    constexpr int warp_size = 32;
    constexpr int groups_per_block = 8;     // Q8_0: 32 elements / 4 = 8 groups
    constexpr int blocks_per_warp_iter = warp_size / groups_per_block;  // 32/8 = 4 blocks/warp/iter
    constexpr int blocks_per_iter = c_nwarps * blocks_per_warp_iter;    // 4 warps * 4 = 16 blocks/iter

    const int row  = blockIdx.x;
    const int head = blockIdx.y;
    const int b    = blockIdx.z;
    const int tid  = warp_size * threadIdx.y + threadIdx.x;
    const int lane = tid & 31;

    // weight[head, row, *]: (head * n_rows + row) * n_blocks * 34
    const size_t w_row_off = ((size_t)head * n_rows + row) * n_blocks * QK8_0_BLOCK_BYTES;
    // x_q8[b, head, *]: (b * n_head + head) * n_blocks * 34
    const size_t x_row_off = ((size_t)(b * n_head + head)) * n_blocks * QK8_0_BLOCK_BYTES;

    const unsigned char* w_row = weight + w_row_off;
    const unsigned char* x_row = x_q8   + x_row_off;

    // 每 thread 累积 1 个 group 的 partial sum
    float partial = 0.0f;

    // 32 thread 协作: lane 0..31 各处理 1 个 group
    //   group_in_block = lane / groups_per_block (0..3)
    //   eg = lane % groups_per_block (0..7)
    // kbx 由 warp 协作推进, blocks_per_iter=16
    for (int kbx_base = (tid / groups_per_block); kbx_base < n_blocks; kbx_base += blocks_per_iter) {
        const int eg = lane % groups_per_block;

        const unsigned char* w_block = w_row + (size_t)kbx_base * QK8_0_BLOCK_BYTES;
        const unsigned char* x_block = x_row + (size_t)kbx_base * QK8_0_BLOCK_BYTES;

        float d_w = __half2float(*(__half*)w_block);
        float d_x = __half2float(*(__half*)x_block);
        const signed char* qs_w = (const signed char*)(w_block + 2);
        const signed char* qs_x = (const signed char*)(x_block + 2);

        // DP4A: 4 elements per group
        int w_packed = 0, x_packed = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            w_packed |= ((int)(unsigned char)qs_w[eg * 4 + k] << (k * 8));
            x_packed |= ((int)(unsigned char)qs_x[eg * 4 + k] << (k * 8));
        }
        int dp4a_result = __dp4a(w_packed, x_packed, 0);
        partial += d_w * d_x * (float)dp4a_result;
    }

    // Warp 内 reduce (32 thread → lane 0)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_xor_sync(0xffffffff, partial, offset);
    }

    // Cross-warp reduce (对标 v7 gate+up 的 smem 策略)
    // 其他 warp 将 warp-reduce 后的 partial (仅 lane 0 有效) 写入 smem[lane 0]
    __shared__ float tmp_shared[c_nwarps - 1];
    if (threadIdx.y > 0 && lane == 0) {
        tmp_shared[threadIdx.y - 1] = partial;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    // warp 0 lane 0: 汇总所有 warp 的 partial
    #pragma unroll
    for (int l = 0; l < c_nwarps - 1; ++l) {
        partial += tmp_shared[l];
    }

    if (lane == 0) {
        y[(size_t)b * n_head * n_rows + head * n_rows + row] = partial;
    }
}

// ============================================================
// KQV v3: 优化版 multi-head batch Q8_0 DP4A — 1 warp/row + x smem cache
//
// v1 瓶颈 (moe_kernels.cu:3162):
//   - 多 warp 协作同一 row (n_blocks=16 → n_warps=4), cross-warp smem tree reduce
//     需 2 次 __syncthreads(), sync 开销大
//   - 每 warp 独立从 gmem 读 x, 同 block 内 4 warp 重复读同一 x (4x 浪费 x gmem 带宽)
//   - 4 warps 协作但本质是 SIMD, 不减少 traffic
//
// v2 退化原因 (n_blocks=16 实测 168μs vs v1 105μs):
//   - 4 warps 协作同一 row 增加 sync, 但 x 仍从 gmem 读
//   - 4 warps × 1 row 协作, grid 不变 (n_rows, head, batch), block 增大无收益
//
// v3 优化 (对标 llama.cpp mul_mat_vec_q "1 warp per row" 模式):
//   - 1 warp/row, c_rows_per_block=4 rows/block (4 warp 各自独立处理 1 row)
//   - x 在 block 内共享 (同 head 同 b), 协作加载到 smem, 4 warp 共用 → 4x 节省 x gmem 读
//   - 1 warp shuffle reduce, 完全无 cross-warp sync
//   - grid = (n_rows/4, n_head, batch) — block 数减少 4x, 仍维持 SM 占满
//   - 对 GLM-4.7-Flash MLA:
//       kb: n_rows=kv_lora=512, n_blocks=head_dim_mla/32=8  → grid=(128, 20, batch), smem=272B
//       vb: n_rows=head_dim_mla=256, n_blocks=kv_lora/32=16 → grid=(64, 20, batch), smem=544B
//
// 矩阵布局不变: weight[n_head, n_rows, n_blocks, 34B], x_q8[batch, n_head, n_blocks, 34B]
// y: [batch, n_head * n_rows] f32, 写回 layout: y[b * n_head * n_rows + head * n_rows + row]
// ============================================================

template <int c_rows_per_block>
__launch_bounds__(32 * c_rows_per_block, 1)
__global__ void moe_cuda_dot_q8_0_q8_0_multi_head_batch_v3_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_rows, int n_blocks, int n_head)
{
    constexpr int warp_size = 32;
    constexpr int groups_per_block = 8;      // Q8_0: 32 elements / 4 = 8 groups
    constexpr int blocks_per_warp_iter = warp_size / groups_per_block;  // 32/8 = 4 blocks/warp/iter

    const int row_base = blockIdx.x * c_rows_per_block;
    const int head     = blockIdx.y;
    const int b        = blockIdx.z;
    const int warp_id  = threadIdx.y;       // 0..c_rows_per_block-1
    const int lane     = threadIdx.x;        // 0..31
    const int tid      = warp_size * threadIdx.y + threadIdx.x;
    const int row      = row_base + warp_id;

    // 共享 x 缓冲区: 4 warps 共享同一 (b, head) 的 x — 4x 节省 gmem 读
    // 注意: 不能用 `smem` 作为 extern __shared__ 名字 (与 line 132 的 float smem[] 冲突)
    extern __shared__ unsigned char x_smem_raw[];
    unsigned char* x_smem = x_smem_raw;

    // x_q8[b, head, *]: (b * n_head + head) * n_blocks * 34
    const size_t x_row_off = ((size_t)(b * n_head + head)) * n_blocks * QK8_0_BLOCK_BYTES;
    const unsigned char* x_row = x_q8 + x_row_off;

    // 协作加载 x 到 smem (4 warps × 32 threads = 128 threads 并行加载)
    const int x_bytes = n_blocks * QK8_0_BLOCK_BYTES;
    for (int i = tid; i < x_bytes; i += warp_size * c_rows_per_block) {
        x_smem[i] = x_row[i];
    }
    __syncthreads();

    // 越界 warp 早退 (row 不存在), 但已参与 x 加载
    if (row >= n_rows) return;

    // weight[head, row, *]: (head * n_rows + row) * n_blocks * 34
    const size_t w_row_off = ((size_t)head * n_rows + row) * n_blocks * QK8_0_BLOCK_BYTES;
    const unsigned char* w_row = weight + w_row_off;

    // 1 warp 独立计算 1 row, 无 cross-warp sync
    // lane 0..7 → blk+0, lane 8..15 → blk+1, lane 16..23 → blk+2, lane 24..31 → blk+3
    // 每 warp 每 iter 处理 4 blocks (blocks_per_warp_iter=4)
    float partial = 0.0f;
    for (int blk_base = 0; blk_base < n_blocks; blk_base += blocks_per_warp_iter) {
        const int blk = blk_base + (lane >> 3);
        const int eg  = lane & 7;

        if (blk < n_blocks) {
            const unsigned char* w_block = w_row  + (size_t)blk * QK8_0_BLOCK_BYTES;
            const unsigned char* x_block = x_smem + (size_t)blk * QK8_0_BLOCK_BYTES;

            float d_w = __half2float(*(__half*)w_block);
            float d_x = __half2float(*(__half*)x_block);
            const signed char* qs_w = (const signed char*)(w_block + 2);
            const signed char* qs_x = (const signed char*)(x_block + 2);

            // DP4A: 4 int8 元素/group, 8 groups/block, lane 各处理 1 group
            int w_packed = 0, x_packed = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                w_packed |= ((int)(unsigned char)qs_w[eg * 4 + k] << (k * 8));
                x_packed |= ((int)(unsigned char)qs_x[eg * 4 + k] << (k * 8));
            }
            int dp4a_result = __dp4a(w_packed, x_packed, 0);
            partial += d_w * d_x * (float)dp4a_result;
        }
    }

    // Warp shuffle reduce — 32 thread → lane 0, 无 cross-warp sync
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_xor_sync(0xffffffff, partial, offset);
    }

    if (lane == 0) {
        y[(size_t)b * n_head * n_rows + head * n_rows + row] = partial;
    }
}

// ============================================================
// Q8_0 × Q8_0 DP4A multi-head batch v4 kernel (k_b/v_b absorption)
//   v3 → v4 优化 (decode #1 瓶颈, nsys profile 占 60% decode 时间):
//   1. n_blocks 模板化 (c_n_blocks) → 循环完全展开, 编译器交错内存加载
//   2. 2 rows/warp → 2 个独立累加链, 提升 ILP (2x gmem loads in flight)
//
//   grid: dim3(ceil(n_rows/c_rows_per_block), n_head, batch)
//   block: dim3(32, c_rows_per_block/2, 1)  // 4 warps, 每 warp 处理 2 rows
//   smem: c_n_blocks * 34B (x 共享缓存, 4 warps 共享)
//
//   对 GLM-4.7-Flash (n_head=20, batch=1):
//     k_b (n_rows=256, n_blocks=16): grid=(32, 20, 1), smem=544B
//     v_b (n_rows=512, n_blocks=8):  grid=(64, 20, 1), smem=272B
//
//   v3 带宽利用率仅 ~10% (2.7MB/64.3μs = 42GB/s vs 448GB/s peak),
//   主因: 每 warp 仅 2-4 iter, 循环不展开, 内存延迟无法隐藏。
//   v4 通过完全展开 + 2 rows/warp 提升 ILP, 预期 2-3x 加速。
// ============================================================
template<int c_rows_per_block, int c_n_blocks>
__global__ void moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_rows, int n_head)
{
    constexpr int warp_size = 32;
    constexpr int groups_per_block = 8;      // Q8_0: 32 elements / 4 = 8 groups
    constexpr int blocks_per_warp_iter = warp_size / groups_per_block;  // 4
    constexpr int rows_per_warp = 2;
    constexpr int warps_per_block = c_rows_per_block / rows_per_warp;
    // n_iters 用 ceil 除法支持 n_blocks 非 4 倍数 (如 k_b n_blocks=6: n_iters=2, 最后 1 iter mask)
    constexpr int n_iters = (c_n_blocks + blocks_per_warp_iter - 1) / blocks_per_warp_iter;

    const int row_base = blockIdx.x * c_rows_per_block;
    const int head     = blockIdx.y;
    const int b        = blockIdx.z;
    const int warp_id  = threadIdx.y;       // 0..warps_per_block-1
    const int lane     = threadIdx.x;        // 0..31
    const int tid      = warp_size * threadIdx.y + threadIdx.x;
    const int row1     = row_base + warp_id * rows_per_warp;
    const int row2     = row1 + 1;

    // 共享 x 缓冲区: 4 warps 共享同一 (b, head) 的 x — 4x 节省 gmem 读
    extern __shared__ unsigned char x_smem_raw[];
    unsigned char* x_smem = x_smem_raw;

    // x_q8[b, head, *]: (b * n_head + head) * n_blocks * 34
    const size_t x_row_off = ((size_t)(b * n_head + head)) * c_n_blocks * QK8_0_BLOCK_BYTES;
    const unsigned char* x_row = x_q8 + x_row_off;

    // 协作加载 x 到 smem (4 warps × 32 threads = 128 threads 并行加载)
    constexpr int x_bytes = c_n_blocks * QK8_0_BLOCK_BYTES;
    for (int i = tid; i < x_bytes; i += warp_size * warps_per_block) {
        x_smem[i] = x_row[i];
    }
    __syncthreads();

    // 越界 warp 早退 (row 不存在), 但已参与 x 加载
    if (row1 >= n_rows) return;
    // has_row2 在 warp 内一致 (依赖 row2 = row1 + 1, row1 是 per-warp 常量)
    const bool has_row2 = (row2 < n_rows);

    // weight[head, row, *]: (head * n_rows + row) * n_blocks * 34
    const size_t w1_row_off = ((size_t)head * n_rows + row1) * c_n_blocks * QK8_0_BLOCK_BYTES;
    const unsigned char* w1_row = weight + w1_row_off;
    const size_t w2_row_off = ((size_t)head * n_rows + row2) * c_n_blocks * QK8_0_BLOCK_BYTES;
    const unsigned char* w2_row = weight + w2_row_off;

    // 2 个独立累加链 — 编译器可交错 2 行的 gmem 加载, 提升 ILP
    // 每 row 的累加顺序与 v3 一致 (iter 0,1,...,n_iters-1), 保证 FP 一致
    float partial1 = 0.0f, partial2 = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < n_iters; iter++) {
        const int blk = iter * blocks_per_warp_iter + (lane >> 3);
        const int eg  = lane & 7;

        // mask: n_blocks 非 4 倍数时, 最后 1 iter 部分 lane 的 blk 越界 (如 n_blocks=6, iter 1 的 lane 6,7)
        // 对 n_blocks=8/16 (4 倍数), blk < c_n_blocks 恒为 true, 编译器完全消除分支
        if (blk < c_n_blocks) {
            const unsigned char* x_block = x_smem + (size_t)blk * QK8_0_BLOCK_BYTES;
            float d_x = __half2float(*(__half*)x_block);
            const signed char* qs_x = (const signed char*)(x_block + 2);

            // x_packed 共享给 2 行 (x 来自 smem, 读取无开销)
            int x_packed = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                x_packed |= ((int)(unsigned char)qs_x[eg * 4 + k] << (k * 8));
            }

            // Row 1: 独立 gmem 加载 + DP4A + FMA
            const unsigned char* w1_block = w1_row + (size_t)blk * QK8_0_BLOCK_BYTES;
            float d_w1 = __half2float(*(__half*)w1_block);
            const signed char* qs_w1 = (const signed char*)(w1_block + 2);
            int w1_packed = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                w1_packed |= ((int)(unsigned char)qs_w1[eg * 4 + k] << (k * 8));
            }
            int dp4a1 = __dp4a(w1_packed, x_packed, 0);
            partial1 += d_w1 * d_x * (float)dp4a1;

            // Row 2: 独立 gmem 加载 (可与 Row 1 交错), ILP
            if (has_row2) {
                const unsigned char* w2_block = w2_row + (size_t)blk * QK8_0_BLOCK_BYTES;
                float d_w2 = __half2float(*(__half*)w2_block);
                const signed char* qs_w2 = (const signed char*)(w2_block + 2);
                int w2_packed = 0;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    w2_packed |= ((int)(unsigned char)qs_w2[eg * 4 + k] << (k * 8));
                }
                int dp4a2 = __dp4a(w2_packed, x_packed, 0);
                partial2 += d_w2 * d_x * (float)dp4a2;
            }
        }
    }

    // Warp shuffle reduce — 2 个独立 partial, 无 cross-warp sync
    // has_row2 在 warp 内一致, 所有 32 lane 同时参与或同时跳过 partial2 reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial1 += __shfl_xor_sync(0xffffffff, partial1, offset);
    }
    if (has_row2) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            partial2 += __shfl_xor_sync(0xffffffff, partial2, offset);
        }
    }

    if (lane == 0) {
        y[(size_t)b * n_head * n_rows + head * n_rows + row1] = partial1;
        if (has_row2) {
            y[(size_t)b * n_head * n_rows + head * n_rows + row2] = partial2;
        }
    }
}

// ============================================================
// SiLU + element-wise multiply kernel
// gate[i] = SiLU(gate[i]) * up[i]
// SiLU(x) = x / (1 + exp(-x))
// ============================================================

__global__ void moe_cuda_silu_mul_kernel(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = gate[i];
        float silu_x = x / (1.0f + expf(-x));
        gate[i] = silu_x * up[i];
    }
}

// ============================================================
// Fused expert FFN kernel
// y = down @ (SiLU(gate_w @ x) * (up_w @ x))
// 使用 CUDA streams 实现 4 步流水线：
//   1. gate_w @ x → scratch[0..n_ff_exp)
//   2. up_w @ x → scratch[n_ff_exp..2*n_ff_exp)
//   3. SiLU(scratch[0..n_ff_exp)) * scratch[n_ff_exp..2*n_ff_exp) → scratch[0..n_ff_exp)
//   4. down_w @ scratch[0..n_ff_exp) → y
// ============================================================

int moe_cuda_expert_ffn_q4k(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype)
{
    // Warp-parallel kernel: 32 threads per weight block (1 warp/block)
    int threads_x = 32 * n_blocks_x;
    if (threads_x > 256) threads_x = 256;
    int n_warps_x = (threads_x + 31) / 32;
    int smem_x = n_warps_x * sizeof(float);

    int threads_down = 32 * n_blocks_down;
    if (threads_down > 256) threads_down = 256;
    int n_warps_down = (threads_down + 31) / 32;
    int smem_down = n_warps_down * sizeof(float);

    float* gate_out = scratch;                    // [n_ff_exp]
    float* up_out = scratch + n_ff_exp;           // [n_ff_exp]

    // Step 1: gate = gate_w @ x (warp-parallel Q4_K)
    moe_cuda_dot_q4k_batch_kernel_warp<<<n_ff_exp, threads_x, smem_x, g_moe_cuda_stream>>>(
        (const unsigned char*)gate_w, x, gate_out, n_blocks_x);

    // Step 2: up = up_w @ x (warp-parallel Q4_K)
    moe_cuda_dot_q4k_batch_kernel_warp<<<n_ff_exp, threads_x, smem_x, g_moe_cuda_stream>>>(
        (const unsigned char*)up_w, x, up_out, n_blocks_x);

    // Step 3: gate = SiLU(gate) * up (in-place)
    int silu_threads = 256;
    int silu_blocks = (n_ff_exp + silu_threads - 1) / silu_threads;
    moe_cuda_silu_mul_kernel<<<silu_blocks, silu_threads, 0, g_moe_cuda_stream>>>(gate_out, up_out, n_ff_exp);

    // Step 4: y = down_w @ gate (now gate contains SiLU(gate)*up)
    if (down_dtype == 1) {
        // Q5_K down (warp-parallel)
        moe_cuda_dot_q5k_batch_kernel_warp<<<n_embd, threads_down, smem_down, g_moe_cuda_stream>>>(
            (const unsigned char*)down_w, gate_out, y, n_blocks_down);
    } else {
        // Q4_K down (warp-parallel)
        moe_cuda_dot_q4k_batch_kernel_warp<<<n_embd, threads_down, smem_down, g_moe_cuda_stream>>>(
            (const unsigned char*)down_w, gate_out, y, n_blocks_down);
    }

    return cudaGetLastError();
}

// ============================================================
// Resident expert FFN — all expert weights resident on GPU.
// Computes byte offsets from expert_idx into the full weight tensor.
// ============================================================

int moe_cuda_expert_ffn_q4k_resident(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype, int expert_idx,
    int n_expert_rows_gate, int n_expert_rows_down)
{
    // Compute byte offsets for the selected expert within the full weight tensor
    size_t gate_offset = (size_t)expert_idx * n_expert_rows_gate * n_blocks_x * QK4_K_BLOCK_BYTES;
    size_t up_offset   = (size_t)expert_idx * n_expert_rows_gate * n_blocks_x * QK4_K_BLOCK_BYTES;
    size_t down_block_bytes = (down_dtype == 1) ? QK5_K_BLOCK_BYTES : QK4_K_BLOCK_BYTES;
    size_t down_offset = (size_t)expert_idx * n_expert_rows_down * n_blocks_down * down_block_bytes;

    const unsigned char* gate_ptr = (const unsigned char*)gate_w + gate_offset;
    const unsigned char* up_ptr   = (const unsigned char*)up_w   + up_offset;
    const unsigned char* down_ptr = (const unsigned char*)down_w + down_offset;

    // Warp-parallel kernel: 32 threads per weight block (1 warp/block)
    int threads_x = 32 * n_blocks_x;
    if (threads_x > 256) threads_x = 256;
    int n_warps_x = (threads_x + 31) / 32;
    int smem_x = n_warps_x * sizeof(float);

    int threads_down = 32 * n_blocks_down;
    if (threads_down > 256) threads_down = 256;
    int n_warps_down = (threads_down + 31) / 32;
    int smem_down = n_warps_down * sizeof(float);

    float* gate_out = scratch;
    float* up_out = scratch + n_ff_exp;

    // Step 1: gate = gate_w @ x (warp-parallel Q4_K)
    moe_cuda_dot_q4k_batch_kernel_warp<<<n_ff_exp, threads_x, smem_x, g_moe_cuda_stream>>>(
        gate_ptr, x, gate_out, n_blocks_x);

    // Step 2: up = up_w @ x (warp-parallel Q4_K)
    moe_cuda_dot_q4k_batch_kernel_warp<<<n_ff_exp, threads_x, smem_x, g_moe_cuda_stream>>>(
        up_ptr, x, up_out, n_blocks_x);

    // Step 3: gate = SiLU(gate) * up (in-place)
    int silu_threads = 256;
    int silu_blocks = (n_ff_exp + silu_threads - 1) / silu_threads;
    moe_cuda_silu_mul_kernel<<<silu_blocks, silu_threads, 0, g_moe_cuda_stream>>>(gate_out, up_out, n_ff_exp);

    // Step 4: y = down_w @ gate
    if (down_dtype == 1) {
        // Q5_K down (warp-parallel)
        moe_cuda_dot_q5k_batch_kernel_warp<<<n_embd, threads_down, smem_down, g_moe_cuda_stream>>>(
            down_ptr, gate_out, y, n_blocks_down);
    } else {
        // Q4_K down (warp-parallel)
        moe_cuda_dot_q4k_batch_kernel_warp<<<n_embd, threads_down, smem_down, g_moe_cuda_stream>>>(
            down_ptr, gate_out, y, n_blocks_down);
    }

    cudaDeviceSynchronize();
    return cudaGetLastError();
}

int moe_cuda_expert_ffn_q4k_resident_nosync(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype, int expert_idx,
    int n_expert_rows_gate, int n_expert_rows_down)
{
    // Compute byte offsets for the selected expert within the full weight tensor
    size_t gate_offset = (size_t)expert_idx * n_expert_rows_gate * n_blocks_x * QK4_K_BLOCK_BYTES;
    size_t up_offset   = (size_t)expert_idx * n_expert_rows_gate * n_blocks_x * QK4_K_BLOCK_BYTES;
    size_t down_block_bytes = (down_dtype == 1) ? QK5_K_BLOCK_BYTES : QK4_K_BLOCK_BYTES;
    size_t down_offset = (size_t)expert_idx * n_expert_rows_down * n_blocks_down * down_block_bytes;

    const unsigned char* gate_ptr = (const unsigned char*)gate_w + gate_offset;
    const unsigned char* up_ptr   = (const unsigned char*)up_w   + up_offset;
    const unsigned char* down_ptr = (const unsigned char*)down_w + down_offset;

    // Warp-parallel kernel: 32 threads per weight block (1 warp/block)
    int threads_x = 32 * n_blocks_x;
    if (threads_x > 256) threads_x = 256;
    int n_warps_x = (threads_x + 31) / 32;
    int smem_x = n_warps_x * sizeof(float);

    int threads_down = 32 * n_blocks_down;
    if (threads_down > 256) threads_down = 256;
    int n_warps_down = (threads_down + 31) / 32;
    int smem_down = n_warps_down * sizeof(float);

    float* gate_out = scratch;
    float* up_out = scratch + n_ff_exp;

    // Step 1: gate = gate_w @ x (warp-parallel Q4_K)
    moe_cuda_dot_q4k_batch_kernel_warp<<<n_ff_exp, threads_x, smem_x, g_moe_cuda_stream>>>(
        gate_ptr, x, gate_out, n_blocks_x);

    // Step 2: up = up_w @ x (warp-parallel Q4_K)
    moe_cuda_dot_q4k_batch_kernel_warp<<<n_ff_exp, threads_x, smem_x, g_moe_cuda_stream>>>(
        up_ptr, x, up_out, n_blocks_x);

    // Step 3: gate = SiLU(gate) * up (in-place)
    int silu_threads = 256;
    int silu_blocks = (n_ff_exp + silu_threads - 1) / silu_threads;
    moe_cuda_silu_mul_kernel<<<silu_blocks, silu_threads, 0, g_moe_cuda_stream>>>(gate_out, up_out, n_ff_exp);

    // Step 4: y = down_w @ gate
    if (down_dtype == 1) {
        // Q5_K down (warp-parallel)
        moe_cuda_dot_q5k_batch_kernel_warp<<<n_embd, threads_down, smem_down, g_moe_cuda_stream>>>(
            down_ptr, gate_out, y, n_blocks_down);
    } else {
        // Q4_K down (warp-parallel)
        moe_cuda_dot_q4k_batch_kernel_warp<<<n_embd, threads_down, smem_down, g_moe_cuda_stream>>>(
            down_ptr, gate_out, y, n_blocks_down);
    }

    return cudaGetLastError();
}

// ============================================================
// RMSNorm kernel (GPU)
// ============================================================

__global__ void moe_cuda_rms_norm_kernel(
    float* __restrict__ x,
    const float* __restrict__ w,
    int n,
    float eps)
{
    int tid = threadIdx.x;
    int offset = blockIdx.x * n;

    // 计算 sum(x^2)
    float sum_sq = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float val = x[offset + i];
        sum_sq += val * val;
    }

    // Shared memory reduce (正确处理跨 warp 归约)
    extern __shared__ float smem[];
    smem[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    // smem[0] has the final sum
    float rms = sqrtf(smem[0] / n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        x[offset + i] = (x[offset + i] / rms) * w[i];
    }
}

/// Batch RMSNorm with row stride and offset：对每行的子段 [offset, offset+n) 做 RMSNorm。
/// x: [batch, row_stride] 行主序；只修改 x[b * row_stride + offset + i]。
__global__ void moe_cuda_rms_norm_batch_offset_kernel(
    float* __restrict__ x,
    const float* __restrict__ w,
    int n, int row_stride, int offset, float eps)
{
    int tid = threadIdx.x;
    int b = blockIdx.x;
    float* row = x + (size_t)b * row_stride + offset;

    float sum_sq = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float val = row[i];
        sum_sq += val * val;
    }

    extern __shared__ float smem[];
    smem[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    float rms = sqrtf(smem[0] / n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        row[i] = (row[i] / rms) * w[i];
    }
}

// ============================================================
// RoPE kernel (GPU) — 旋转位置编码
// ============================================================

__global__ void moe_cuda_rope_norm_kernel(
    float* __restrict__ x,
    float pos,
    int n,
    float freq_base)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 2) return;

    int p0 = 2 * i;
    int p1 = 2 * i + 1;

    float freq = powf(freq_base, -float(i) / (n / 2));
    float cos_val = cosf(pos * freq);
    float sin_val = sinf(pos * freq);

    float x0 = x[p0];
    float x1 = x[p1];

    x[p0] = x0 * cos_val - x1 * sin_val;
    x[p1] = x0 * sin_val + x1 * cos_val;
}

/// Batch RoPE kernel：对 [batch, rope_dim] 每个 token 按自己的 pos 应用 RoPE。
/// x: [batch, row_stride] 行主序；rope 部分起始于每行的 offset 处。
/// pos: [batch] 整数位置数组。
__global__ void moe_cuda_rope_norm_batch_kernel(
    float* __restrict__ x,
    const int* __restrict__ pos,
    int rope_dim,
    float freq_base,
    int offset,
    int row_stride)
{
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rope_dim / 2) return;

    int base = b * row_stride + offset;
    int p0 = base + 2 * i;
    int p1 = p0 + 1;

    float freq = powf(freq_base, -float(i) / (rope_dim / 2));
    float pb = (float)pos[b];
    float cos_val = cosf(pb * freq);
    float sin_val = sinf(pb * freq);

    float x0 = x[p0];
    float x1 = x[p1];

    x[p0] = x0 * cos_val - x1 * sin_val;
    x[p1] = x0 * sin_val + x1 * cos_val;
}

/// 批量化 RoPE kernel：对所有 head 的 rope 部分一次性应用 RoPE。
/// grid: dim3((n/2 + threads - 1)/threads, n_head)
/// 每个 head 的 rope 部分位于 x[h * head_dim_mla + nope_dim]
__global__ void moe_cuda_rope_norm_multi_head_kernel(
    float* __restrict__ x,
    float pos,
    int n,               // rope_dim (每个 head 的 rope 元素数)
    float freq_base,
    int head_dim_mla,    // 每个 head 的总维度 (nope_dim + rope_dim)
    int nope_dim)        // nope 部分维度
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int head = blockIdx.y;
    if (i >= n / 2) return;

    int base = head * head_dim_mla + nope_dim;
    int p0 = base + 2 * i;
    int p1 = base + 2 * i + 1;

    float freq = powf(freq_base, -float(i) / (n / 2));
    float cos_val = cosf(pos * freq);
    float sin_val = sinf(pos * freq);

    float x0 = x[p0];
    float x1 = x[p1];

    x[p0] = x0 * cos_val - x1 * sin_val;
    x[p1] = x0 * sin_val + x1 * cos_val;
}

/// 保存 q_buf 中各 head 的 rope 部分到临时缓冲区（assemble_q_full 第 1 步）。
/// grid: n_head, threads: >= rope_dim
__global__ void moe_cuda_save_rope_kernel(
    float* __restrict__ dst,        // [n_head * rope_dim]
    const float* __restrict__ src,  // [n_head * head_dim_mla]
    int head_dim_mla, int nope_dim, int rope_dim)
{
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (i < rope_dim) {
        dst[h * rope_dim + i] = src[h * head_dim_mla + nope_dim + i];
    }
}

/// 组装 q_full：写入 absorbed 部分和 rope 部分（assemble_q_full 第 2 步）。
/// 必须在 save_rope 之后执行（同一 stream 上 kernel 顺序执行）。
/// grid: n_head, threads: >= max(kv_lora, rope_dim)
__global__ void moe_cuda_assemble_q_full_kernel(
    float* __restrict__ q_buf,          // [n_head * q_dim] 输出
    const float* __restrict__ absorbed,  // [n_head * kv_lora] k_b 吸收后的 q
    const float* __restrict__ rope_saved,// [n_head * rope_dim] 保存的 rope 部分
    int q_dim, int kv_lora, int rope_dim)
{
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (i < kv_lora) {
        q_buf[h * q_dim + i] = absorbed[h * kv_lora + i];
    }
    if (i < rope_dim) {
        q_buf[h * q_dim + kv_lora + i] = rope_saved[h * rope_dim + i];
    }
}

/// Batch save_rope：保存 q_buf 中各 head 的 rope 部分到临时缓冲区。
/// q_buf 输入布局: [batch, n_head, head_dim_mla]
/// dst 输出布局: [batch, n_head, rope_dim]
/// grid: dim3(n_head, batch), threads: >= rope_dim
__global__ void moe_cuda_save_rope_batch_kernel(
    float* __restrict__ dst,        // [batch, n_head, rope_dim]
    const float* __restrict__ src,  // [batch, n_head, head_dim_mla]
    int head_dim_mla, int nope_dim, int rope_dim)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    int i = threadIdx.x;
    if (i < rope_dim) {
        dst[(b * gridDim.x + h) * rope_dim + i] =
            src[(b * gridDim.x + h) * head_dim_mla + nope_dim + i];
    }
}

/// Batch 组装 q_full：从 absorbed 和已保存的 rope 写入 q_buf。
/// q_buf 输出布局: [batch, n_head, q_dim]
/// 必须在 moe_cuda_save_rope_batch_kernel 之后执行（同一 stream 上 kernel 顺序执行）。
/// grid: dim3(n_head, batch), threads: >= max(kv_lora, rope_dim)
__global__ void moe_cuda_assemble_q_full_batch_kernel(
    float* __restrict__ q_buf,          // [batch, n_head, q_dim] 输出
    const float* __restrict__ absorbed,  // [batch, n_head, kv_lora]
    const float* __restrict__ rope_saved,// [batch, n_head, rope_dim]
    int q_dim, int kv_lora, int rope_dim)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    int i = threadIdx.x;
    int token_head_offset = (b * gridDim.x + h) * q_dim;
    int absorbed_offset = (b * gridDim.x + h) * kv_lora;
    int rope_dst_offset = (b * gridDim.x + h) * rope_dim;

    if (i < kv_lora) {
        q_buf[token_head_offset + i] = absorbed[absorbed_offset + i];
    }
    if (i < rope_dim) {
        q_buf[token_head_offset + kv_lora + i] = rope_saved[rope_dst_offset + i];
    }
}

// ============================================================
// Softmax kernel (GPU) — 用于 attention scores
// ============================================================

__global__ void moe_cuda_softmax_kernel(
    float* __restrict__ x,
    int n)
{
    int tid = threadIdx.x;
    extern __shared__ float smem[];

    // 找最大值
    float max_val = -INFINITY;
    for (int i = tid; i < n; i += blockDim.x) {
        max_val = max(max_val, x[i]);
    }
    smem[tid] = max_val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float s_max = smem[0];

    // 计算 exp(x - max) 和 sum
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float val = expf(x[i] - s_max);
        x[i] = val;
        sum += val;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float s_sum = smem[0];

    // 归一化
    for (int i = tid; i < n; i += blockDim.x) {
        x[i] /= s_sum;
    }
}

// ============================================================
// MLA Attention kernel (GPU) — Multi-head Latent Attention
//
// For single-token generation with cache_len positions:
//   For each head h:
//     q_h = q_full[h * q_dim .. (h+1) * q_dim]
//     scores[t] = dot(q_h, kv_cache[t * row_width .. t * row_width + q_dim]) * kq_scale
//     softmax(scores)
//     kqv_h[d] = sum_t scores[t] * kv_cache[t * row_width + d]   (d in 0..kv_lora)
//
// Uses online softmax (flash-attention style) to avoid storing
// all scores at once. Each block handles one head; all threads
// cooperatively compute dot products and accumulate the weighted V sum.
// ============================================================

__global__ void moe_cuda_mla_attention_kernel(
    const float* __restrict__ q_full,      // [n_head * q_dim]
    const float* __restrict__ kv_cache,   // [cache_len * row_width]
    float* __restrict__ kqv,              // [n_head * kv_lora] output
    int cache_len,
    int n_head,
    int q_dim,                            // = kv_lora + rope_dim = 576
    int kv_lora,                          // = 512
    int row_width,                        // = kv_lora + rope_dim = 576
    float kq_scale)                       // = 1.0 / sqrt(q_dim)
{
    int h = blockIdx.x;
    int tid = threadIdx.x;

    if (h >= n_head) return;

    const float* q_h = q_full + (size_t)h * q_dim;
    float* out_h = kqv + (size_t)h * kv_lora;

    extern __shared__ float smem[];

    // Initialize output to zero
    for (int d = tid; d < kv_lora; d += blockDim.x) {
        out_h[d] = 0.0f;
    }

    // Per-thread running softmax state (all threads compute the same
    // score from the shared reduction, so these stay in sync)
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    // Process each cache position using online softmax
    for (int t = 0; t < cache_len; t++) {
        const float* k_t = kv_cache + (size_t)t * row_width;

        // Compute partial dot product: q_h . k_t
        float dot = 0.0f;
        for (int i = tid; i < q_dim; i += blockDim.x) {
            dot += q_h[i] * k_t[i];
        }
        smem[tid] = dot;
        __syncthreads();

        // Tree reduction to get full dot product
        for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                smem[tid] += smem[tid + offset];
            }
            __syncthreads();
        }

        // Read the reduced attention score
        float score = smem[0] * kq_scale;

        // Online softmax update:
        //   new_max = max(running_max, score)
        //   correction = exp(running_max - new_max)   (0 on first step)
        //   exp_score = exp(score - new_max)
        //   running_sum = running_sum * correction + exp_score
        //   out_h[d] = out_h[d] * correction + exp_score * v_t[d]
        float new_max = fmaxf(running_max, score);
        float correction = expf(running_max - new_max);
        float exp_score = expf(score - new_max);

        running_sum = running_sum * correction + exp_score;

        // Rescale and accumulate output (each thread handles its slice of kv_lora)
        const float* v_t = kv_cache + (size_t)t * row_width;
        for (int d = tid; d < kv_lora; d += blockDim.x) {
            out_h[d] = out_h[d] * correction + exp_score * v_t[d];
        }

        running_max = new_max;

        // Ensure all threads have finished reading smem[0] before next iteration writes
        __syncthreads();
    }

    // Final normalization: divide by sum of exponentials
    if (cache_len > 0 && running_sum > 0.0f) {
        float inv_sum = 1.0f / running_sum;
        for (int d = tid; d < kv_lora; d += blockDim.x) {
            out_h[d] *= inv_sum;
        }
    }
}

// ============================================================
// Flash Attention MLA kernel (Q in smem, VKQ in regs)
//
// 与原始 mla_attention_kernel 的唯一区别:
//   1. Q 加载一次到 shared memory (原始: 每 token 从 global 重复读取)
//   2. VKQ 累加器在寄存器中 (原始: out_h 在 global memory)
// Dot product (256 线程 tree reduce) 和 online softmax 与原始完全一致,
// 确保 FP 结果一致以通过 TDD 采样验证。
// ============================================================

constexpr int FA_MLA_NTHREADS = 256;

__global__ void moe_cuda_flash_attn_mla_kernel(
    const float* __restrict__ q_full,      // [n_head * q_dim]
    const float* __restrict__ kv_cache,   // [cache_len * row_width] (base ptr)
    float* __restrict__ kqv,              // [n_head * kv_lora] output
    int cache_len,
    int n_head,
    int q_dim,                            // = kv_lora + rope_dim = 576
    int kv_lora,                          // = 512
    int row_width,                        // = 576
    float kq_scale,                       // = 1/sqrt(head_dim_mla)
    int kv_cache_byte_offset)             // byte offset into kv_cache
{
    int h = blockIdx.x;
    int tid = threadIdx.x;

    if (h >= n_head) return;

    const float* q_h = q_full + (size_t)h * q_dim;
    float* out_h = kqv + (size_t)h * kv_lora;
    const float* kv_base = (const float*)((const char*)kv_cache + kv_cache_byte_offset);

    // Shared memory: Q_smem[q_dim] + reduce_smem[256]
    extern __shared__ float smem[];
    float* Q_smem = smem;                     // [q_dim] — Q 向量, 加载一次
    float* reduce_smem = Q_smem + q_dim;      // [blockDim.x] — dot product tree reduce

    // 1. 加载 Q 到 shared memory (不预乘 kq_scale, 与原始一致)
    for (int i = tid; i < q_dim; i += blockDim.x) {
        Q_smem[i] = q_h[i];
    }

    // 2. VKQ 累加器在寄存器中 (256 threads, kv_lora=512 → 每线程 2 元素)
    constexpr int DV_PER_THREAD = 2;
    float VKQ[DV_PER_THREAD] = {0.0f, 0.0f};

    // Online softmax 状态 (所有线程复制相同值, 与原始一致)
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    __syncthreads();  // 等待 Q_smem 加载完成

    // 3. 逐 token online softmax (与原始完全一致的计算顺序)
    for (int t = 0; t < cache_len; t++) {
        const float* k_t = kv_base + (size_t)t * row_width;

        // Dot product: 所有 256 线程参与, stride=blockDim.x (与原始一致)
        float dot = 0.0f;
        for (int i = tid; i < q_dim; i += blockDim.x) {
            dot += Q_smem[i] * k_t[i];
        }
        reduce_smem[tid] = dot;
        __syncthreads();

        // Tree reduction (与原始一致)
        for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                reduce_smem[tid] += reduce_smem[tid + offset];
            }
            __syncthreads();
        }

        // Score = dot * kq_scale (与原始一致: scale 在还原后乘)
        float score = reduce_smem[0] * kq_scale;

        // Online softmax update (与原始完全一致)
        float new_max = fmaxf(running_max, score);
        float correction = expf(running_max - new_max);
        float exp_score = expf(score - new_max);

        running_sum = running_sum * correction + exp_score;

        // Rescale and accumulate VKQ (V = K[t][0:kv_lora], 与原始一致)
        #pragma unroll
        for (int d_local = 0; d_local < DV_PER_THREAD; d_local++) {
            int d = d_local * blockDim.x + tid;
            if (d < kv_lora) {
                VKQ[d_local] = VKQ[d_local] * correction + exp_score * k_t[d];
            }
        }

        running_max = new_max;
        __syncthreads();  // 确保 reduce_smem 读取完成后再进入下一轮
    }

    // 4. 最终归一化: VKQ /= running_sum, 写回 global memory
    if (cache_len > 0 && running_sum > 0.0f) {
        float inv_sum = 1.0f / running_sum;
        #pragma unroll
        for (int d_local = 0; d_local < DV_PER_THREAD; d_local++) {
            int d = d_local * blockDim.x + tid;
            if (d < kv_lora) {
                out_h[d] = VKQ[d_local] * inv_sum;
            }
        }
    } else {
        #pragma unroll
        for (int d_local = 0; d_local < DV_PER_THREAD; d_local++) {
            int d = d_local * blockDim.x + tid;
            if (d < kv_lora) {
                out_h[d] = 0.0f;
            }
        }
    }
}

// ============================================================
// Flash Attention MLA — Warp-Per-Head (WPH) 优化版
//
// 与原 kernel 的关键区别:
//   1. 每 warp 处理 1 个 head (32 线程 × 18 元素 = 576 = q_dim)
//   2. Q 加载到寄存器 (Q_REG_PER_THREAD=18), 不再从 smem 重复读
//   3. Dot product 用 warp shuffle reduce (零 __syncthreads)
//   4. V 累加用寄存器 (V_REG_PER_THREAD=16, 16*32=512=kv_lora)
//
// 原 kernel 每 token iteration 有 9 次 __syncthreads (tree reduce), 在 cache_len=70
// 时累计 630 次 sync × 30ns = ~19μs sync 开销, 占 kernel 50%+ 时间。
// WPH 版完全消除 sync, 用 32 线程 warp shuffle 替代 256 线程 smem tree reduce。
//
// FP 一致性: 求和顺序与原 kernel 不同 (warp shuffle vs smem tree),
//   但 softmax+V 累加的数学一致, 单 token 内 dot 差异 < 1e-5, 不影响采样。
//
// 资源占用: BLOCK_WARPS=8, 每 block 8 head × 256 线程; n_head=16 → 2 blocks。
// ============================================================

constexpr int FA_WPH_WARPS_PER_BLOCK = 8;
constexpr int FA_WPH_THREADS = FA_WPH_WARPS_PER_BLOCK * 32;  // 256

template<int Q_DIM, int KV_LORA>
__global__ void moe_cuda_flash_attn_mla_kernel_wph(
    const float* __restrict__ q_full,      // [n_head * q_dim]
    const float* __restrict__ kv_cache,   // [cache_len * row_width] (base ptr)
    float* __restrict__ kqv,              // [n_head * kv_lora] output
    int cache_len,
    int n_head,
    int row_width,
    float kq_scale,
    int kv_cache_byte_offset)
{
    const int warp_id = threadIdx.x >> 5;   // 0..7 within block
    const int lane    = threadIdx.x & 31;
    const int h       = blockIdx.x * FA_WPH_WARPS_PER_BLOCK + warp_id;
    if (h >= n_head) return;

    const float* q_h = q_full + (size_t)h * Q_DIM;
    float* out_h     = kqv   + (size_t)h * KV_LORA;
    const float* kv_base = (const float*)((const char*)kv_cache + kv_cache_byte_offset);

    // Q 在寄存器: 18 元素/线程 × 32 线程 = 576
    constexpr int Q_REG = Q_DIM / 32;   // 18 for Q_DIM=576
    float q_reg[Q_REG];
    #pragma unroll
    for (int i = 0; i < Q_REG; ++i) {
        q_reg[i] = q_h[i * 32 + lane];
    }

    // V 累加寄存器: 16 元素/线程 × 32 = 512
    constexpr int V_REG = KV_LORA / 32;  // 16 for KV_LORA=512
    float VKQ[V_REG];
    #pragma unroll
    for (int i = 0; i < V_REG; ++i) VKQ[i] = 0.0f;

    // Online softmax 状态 (warp 内所有线程复制相同值)
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    // 逐 token 处理 (零 __syncthreads)
    for (int t = 0; t < cache_len; ++t) {
        const float* k_t = kv_base + (size_t)t * row_width;

        // Dot product: 每 thread 累加 Q_REG 个元素, warp shuffle reduce
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < Q_REG; ++i) {
            dot += q_reg[i] * k_t[i * 32 + lane];
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFF, dot, offset);
        }
        // lane 0 持有最终 dot, 广播到所有 lane
        float score = __shfl_sync(0xFFFFFFFF, dot, 0) * kq_scale;

        // Online softmax (与原 kernel 数学等价, 只是 dot 求和顺序不同)
        float new_max = fmaxf(running_max, score);
        float correction = expf(running_max - new_max);
        float exp_score = expf(score - new_max);
        running_sum = running_sum * correction + exp_score;

        // V 累加 (每 thread 处理 V_REG 个元素)
        #pragma unroll
        for (int i = 0; i < V_REG; ++i) {
            VKQ[i] = VKQ[i] * correction + exp_score * k_t[i * 32 + lane];
        }
        running_max = new_max;
    }

    // 输出归一化
    if (cache_len > 0 && running_sum > 0.0f) {
        float inv_sum = 1.0f / running_sum;
        #pragma unroll
        for (int i = 0; i < V_REG; ++i) {
            out_h[i * 32 + lane] = VKQ[i] * inv_sum;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < V_REG; ++i) {
            out_h[i * 32 + lane] = 0.0f;
        }
    }
}

// Flash Attention MLA wrapper (nosync, with byte offset)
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
    int kv_cache_byte_offset)
{
    if (n_head <= 0 || cache_len <= 0) return 0;

    // WPH (Warp-Per-Head) 优化版: 每 warp 处理 1 head, Q 加载到寄存器, warp shuffle reduce
    // 替代原始 256-thread smem tree-reduce (每 token 9 次 __syncthreads)。
    //
    // nsys --cuda-graph-trace=node 实测 (graph 展开): flash_attn_mla 占 decode GPU 时间 26.4%,
    // 是 #1 瓶颈。WPH 消除所有 __syncthreads, E2E 102.9 → 123.8 t/s (+20.3%), 超过 llama-cli 111 t/s。
    // greedy 64 tokens 输出与朴素版完全一致, FP 差异不影响采样。
    // MOE_FA_WPH=0 可回退到原始 256-thread kernel 用于对比。
    static int use_wph = -1;
    if (use_wph == -1) {
        const char* env = getenv("MOE_FA_WPH");
        // 默认启用; 仅当显式设置为 "0" 时回退
        use_wph = (env != nullptr && atoi(env) == 0) ? 0 : 1;
    }

    // WPH 路径: 仅支持 GLM-4.7 (q_dim=576, kv_lora=512)
    // n_head=20 时最后一个 block 仅 4 个 warp 有效 (其余 warp 提前 return)
    if (use_wph && q_dim == 576 && kv_lora == 512) {
        const int n_blocks = (n_head + FA_WPH_WARPS_PER_BLOCK - 1) / FA_WPH_WARPS_PER_BLOCK;
        moe_cuda_flash_attn_mla_kernel_wph<576, 512>
            <<<n_blocks, FA_WPH_THREADS, 0, g_moe_cuda_stream>>>(
                q_full, kv_cache, kqv, cache_len, n_head, row_width, kq_scale, kv_cache_byte_offset);
        cudaError_t err = cudaGetLastError();
        moe_cuda_graph_register_node(MOE_GRAPH_PARAM_CACHE_LEN, 3, 8);
        return err;
    }

    // Shared memory: Q_smem[q_dim] + reduce_smem[FA_MLA_NTHREADS]
    // (Q 加载一次复用; reduce_smem 用于 256 线程 tree reduce)
    int smem_bytes = q_dim * sizeof(float)                    // Q_smem
                   + FA_MLA_NTHREADS * sizeof(float);          // reduce_smem

    moe_cuda_flash_attn_mla_kernel<<<n_head, FA_MLA_NTHREADS, smem_bytes, g_moe_cuda_stream>>>(
        q_full, kv_cache, kqv,
        cache_len, n_head, q_dim, kv_lora, row_width, kq_scale,
        kv_cache_byte_offset);
    cudaError_t err = cudaGetLastError();
    // 注册 cache_len 为 CUDA Graph 动态参数 (arg_index=3, 共 10 个 kernel 参数)
    // 不注册则 graph replay 时 cache_len 固定为捕获值, 导致后续 token attention 范围错误
    moe_cuda_graph_register_node(MOE_GRAPH_PARAM_CACHE_LEN, 3, 10);
    return err;
}

// ============================================================
// MLA Attention batch kernel (GPU) — Multi-head Latent Attention
//
// For batch prefill with causal mask:
//   For each token b (0..batch-1) and head h:
//     q_h = q_full[(b*n_head + h) * q_dim .. ]
//     T = cache_len + b + 1   (token b sees all prior positions + itself)
//     scores[t] = dot(q_h, kv_cache[t * row_width .. t * row_width + q_dim]) * kq_scale
//     softmax(scores)
//     kqv_h[d] = sum_t scores[t] * kv_cache[t * row_width + d]   (d in 0..kv_lora)
//
// Grid: dim3(batch, n_head), block: 256 threads.
// Each block handles one (b, h) pair. Online softmax avoids materializing scores.
// ============================================================

__global__ void moe_cuda_mla_attention_batch_kernel(
    const float* __restrict__ q_full,      // [batch, n_head, q_dim]
    const float* __restrict__ kv_cache,   // [cache_capacity, row_width]
    float* __restrict__ kqv,              // [batch, n_head, kv_lora] output
    int cache_len,
    int batch,
    int n_head,
    int q_dim,
    int kv_lora,
    int row_width,
    float kq_scale)
{
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;

    if (b >= batch || h >= n_head) return;

    const float* q_h = q_full + ((size_t)b * n_head + h) * q_dim;
    float* out_h = kqv + ((size_t)b * n_head + h) * kv_lora;

    int T = cache_len + b + 1;  // causal visible length for token b

    extern __shared__ float smem[];
    float* q_shared = smem;
    float* reduce_smem = smem + q_dim;

    // Load q into shared memory for reuse across all KV positions
    for (int i = tid; i < q_dim; i += blockDim.x) {
        q_shared[i] = q_h[i];
    }
    __syncthreads();

    // Initialize output accumulator
    for (int d = tid; d < kv_lora; d += blockDim.x) {
        out_h[d] = 0.0f;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (int t = 0; t < T; t++) {
        const float* k_t = kv_cache + (size_t)t * row_width;

        // Partial dot product: q_h . k_t
        float dot = 0.0f;
        for (int i = tid; i < q_dim; i += blockDim.x) {
            dot += q_shared[i] * k_t[i];
        }
        reduce_smem[tid] = dot;
        __syncthreads();

        // Tree reduction
        for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                reduce_smem[tid] += reduce_smem[tid + offset];
            }
            __syncthreads();
        }

        float score = reduce_smem[0] * kq_scale;

        // Online softmax update
        float new_max = fmaxf(running_max, score);
        float correction = expf(running_max - new_max);
        float exp_score = expf(score - new_max);

        running_sum = running_sum * correction + exp_score;

        const float* v_t = kv_cache + (size_t)t * row_width;
        for (int d = tid; d < kv_lora; d += blockDim.x) {
            out_h[d] = out_h[d] * correction + exp_score * v_t[d];
        }

        running_max = new_max;
        __syncthreads();
    }

    // Final normalization
    if (T > 0 && running_sum > 0.0f) {
        float inv_sum = 1.0f / running_sum;
        for (int d = tid; d < kv_lora; d += blockDim.x) {
            out_h[d] *= inv_sum;
        }
    }
}

// ============================================================
// FFI 入口函数
// ============================================================

/// Q6_K 批量点积：y[i] = dot(weight[i], x), i = 0..n_rows-1
/// weight: [n_rows * n_blocks * 210] bytes, x: [n_blocks * 256] f32, y: [n_rows] f32
int moe_cuda_dot_q6k_batch(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    int block_size = ((n_blocks + 31) / 32) * 32;  // 向上取整到 warp 倍数
    if (block_size < 32) block_size = 32;
    int smem_bytes = block_size * sizeof(float);
    moe_cuda_dot_q6k_batch_kernel<<<n_rows, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

/// Q6_K 批量点积（warp 并行版）：每个 weight block 用 1 个 warp（32 线程）。
int moe_cuda_dot_q6k_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    int n_warps = n_blocks;
    if (n_warps > 8) n_warps = 8;
    int threads_per_block = n_warps * 32;
    int smem_bytes = n_warps * sizeof(float);
    moe_cuda_dot_q6k_batch_kernel_warp<<<n_rows, threads_per_block, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

/// Q4_K 批量点积
int moe_cuda_dot_q4k_batch(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    int block_size = ((n_blocks + 31) / 32) * 32;
    if (block_size < 32) block_size = 32;
    int smem_bytes = block_size * sizeof(float);
    moe_cuda_dot_q4k_batch_kernel<<<n_rows, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

/// Q4_K 批量点积（warp 并行版）：每个 weight block 用 1 个 warp（32 线程）。
int moe_cuda_dot_q4k_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    // 每个 weight block 用 1 个 warp（32 线程）；上限 8 warps = 256 线程保证占用率
    int n_warps = n_blocks;
    if (n_warps > 8) n_warps = 8;
    int threads_per_block = n_warps * 32;
    int smem_bytes = n_warps * sizeof(float);
    moe_cuda_dot_q4k_batch_kernel_warp<<<n_rows, threads_per_block, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

/// Q5_K 批量点积
int moe_cuda_dot_q5k_batch(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    int block_size = ((n_blocks + 31) / 32) * 32;
    if (block_size < 32) block_size = 32;
    int smem_bytes = block_size * sizeof(float);
    moe_cuda_dot_q5k_batch_kernel<<<n_rows, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

/// Q5_K 批量点积（warp 并行版）：每个 weight block 用 1 个 warp（32 线程）。
int moe_cuda_dot_q5k_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    int n_warps = n_blocks;
    if (n_warps > 8) n_warps = 8;
    int threads_per_block = n_warps * 32;
    int smem_bytes = n_warps * sizeof(float);
    moe_cuda_dot_q5k_batch_kernel_warp<<<n_rows, threads_per_block, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

/// Q8_0 批量点积
int moe_cuda_dot_q8_0_batch(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    int block_size = ((n_blocks + 31) / 32) * 32;
    if (block_size < 32) block_size = 32;
    int smem_bytes = block_size * sizeof(float);
    moe_cuda_dot_q8_0_batch_kernel<<<n_rows, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

// ============================================================
// Q8_0 量化 + Q4_K × Q8_0 DP4A launch wrappers
// ============================================================

/// float32 → Q8_0 量化。x: [n_blocks_q8 * 32] f32, q: [n_blocks_q8 * 34] bytes
int moe_cuda_quantize_q8_0(
    const float* x, unsigned char* q, int n_blocks_q8)
{
    moe_cuda_quantize_q8_0_kernel<<<n_blocks_q8, 32, 0, g_moe_cuda_stream>>>(x, q, n_blocks_q8);
    return cudaGetLastError();
}

/// Q4_K × Q8_0 DP4A 批量点积 (warp 并行版)
/// weight: Q4_K 权重, x_q8: Q8_0 量化后的 x, y: [n_rows] f32
int moe_cuda_dot_q4k_q8_0_warp(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks)
{
    int threads_per_block = 32 * n_blocks;
    if (threads_per_block > 256) threads_per_block = 256;
    int n_warps = (threads_per_block + 31) / 32;
    int smem_bytes = n_warps * sizeof(float);
    moe_cuda_dot_q4k_q8_0_kernel_warp<<<n_rows, threads_per_block, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y, n_blocks);
    return cudaGetLastError();
}

/// Q6_K × Q8_0 DP4A 批量点积 (warp 并行版)
/// weight: Q6_K 权重, x_q8: Q8_0 量化后的 x, y: [n_rows] f32
/// 调用前需先用 moe_cuda_quantize_q8_0 将 x 量化为 Q8_0
int moe_cuda_dot_q6k_q8_0_warp(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks)
{
    // 每个 weight block 用 1 个 warp（32 线程）；上限 8 warps = 256 线程保证占用率
    int n_warps = n_blocks;
    if (n_warps > 8) n_warps = 8;
    int threads_per_block = n_warps * 32;
    int smem_bytes = n_warps * sizeof(float);
    moe_cuda_dot_q6k_q8_0_kernel_warp<<<n_rows, threads_per_block, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y, n_blocks);
    return cudaGetLastError();
}

// ============================================================
// P0-2: Q6_K × Q8_0 MMQ kernel (16 rows/block × 32 threads/row = 512 threads)
//   优化目标: L22/L30 attn_q_b (n_rows=24576, n_blocks=3) warp kernel 94ms → <20ms
//   16 rows/block 提升 SM 占用率 (24576 rows / 16 = 1536 blocks, 远多于 24576 warp blocks)
//   32 threads/row: 每线程处理 8 元素 (256/32), 2 次 DP4A (8 elem = 2×4 elem)
//   Q6_K block 对应 8 个 Q8_0 subblock; 每线程 8 元素落在 1 个 Q8_0 subblock 内
//   相比 warp kernel: 24576 blocks × 1 warp = 24576 warps (SM 占用差)
//   MMQ 路径:    1536 blocks × 16 warps = 24576 warps (相同 warp 数, 但 block 数少 16x)
//                 每个 block 16 行共享 x_q8_0 smem, 减少 global memory reads
//   n_rows 必须是 16 的倍数, 否则回退到 warp kernel
// ============================================================

__global__ void moe_cuda_dot_q6k_q8_0_kernel_mmq(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_0,
    float* __restrict__ y,
    int n_blocks, int n_rows)
{
    constexpr int ROWS_PER_BLOCK = 16;  // = MMQ_Q8_1_ROWS_PER_BLOCK
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;       // 0..15
    int lane = tid & 31;               // 0..31
    int row = blockIdx.x * ROWS_PER_BLOCK + row_in_block;
    if (row >= n_rows) return;

    // Lane mapping (与 warp kernel 完全一致, 同一 Q6_K block 内 32 lanes 覆盖 256 元素)
    int n = lane >> 4;                 // 0 or 1
    int q_idx = (lane & 0xF) >> 2;     // 0-3 (32-elem group within 128)
    int l_start = (lane & 3) * 8;      // 0, 8, 16, 24 (8-elem start within 32-group)
    int is = ((lane & 3) >= 2) ? 1 : 0;
    int scale_idx = n * 8 + q_idx * 2 + is;

    int ql_offset = n * 64 + l_start + ((q_idx & 1) ? 32 : 0);
    int qh_offset = n * 32 + l_start;
    int qh_shift = q_idx * 2;
    bool is_low = (q_idx == 0 || q_idx == 1);

    // Q8_0 subblock 索引: 8 subblocks/Q6_K block, 每 subblock 32 元素
    // lane l 处理 8 元素, 落在 1 个 Q8_0 subblock 内 (subblock_idx = l/4)
    int q8_sub_idx = lane / 4;         // 0..7
    int q8_lane_off = (lane & 3) * 8;  // 0, 8, 16, 24 within subblock

    const unsigned char* row_data = weight + (size_t)row * n_blocks * QK6_K_BLOCK_BYTES;
    float partial = 0.0f;

    for (int blk = 0; blk < n_blocks; blk++) {
        const unsigned char* block = row_data + (size_t)blk * QK6_K_BLOCK_BYTES;

        const unsigned char* ql_p = block + ql_offset;
        const unsigned char* qh_p = block + QK_K / 2 + qh_offset;
        const signed char* sc_p = (const signed char*)(block + QK_K / 2 + QK_K / 4);
        float d = __half2float(*(__half*)(block + QK_K / 2 + QK_K / 4 + QK_K / 16));
        float sc = (float)sc_p[scale_idx];
        float d_sc = d * sc;

        // x_q8_0 subblock for this Q6_K block and this lane's element range
        int q8_block_idx = blk * 8 + q8_sub_idx;
        const unsigned char* q8_block = x_q8_0 + (size_t)q8_block_idx * QK8_0_BLOCK_BYTES;
        float d_x = __half2float(*(__half*)q8_block);
        const signed char* q8_qs = (const signed char*)(q8_block + 2);

        // Pack 8 q6 values into 2 int32 (4 each), 匹配 8 个 q8 值
        int q6_lo = 0, q6_hi = 0;
        int q8_lo = 0, q8_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q6_0 = is_low ? (ql_p[k] & 0x0F) : (ql_p[k] >> 4);
            q6_0 |= ((qh_p[k] >> qh_shift) & 3) << 4;
            q6_0 -= 32;

            int q6_1 = is_low ? (ql_p[k + 4] & 0x0F) : (ql_p[k + 4] >> 4);
            q6_1 |= ((qh_p[k + 4] >> qh_shift) & 3) << 4;
            q6_1 -= 32;

            q6_lo |= ((int)(unsigned char)q6_0 << (k * 8));
            q6_hi |= ((int)(unsigned char)q6_1 << (k * 8));

            q8_lo |= ((int)(unsigned char)q8_qs[q8_lane_off + k] << (k * 8));
            q8_hi |= ((int)(unsigned char)q8_qs[q8_lane_off + 4 + k] << (k * 8));
        }

        int sumi = __dp4a(q6_lo, q8_lo, 0) + __dp4a(q6_hi, q8_hi, 0);
        partial += d_sc * d_x * (float)sumi;
    }

    // Warp reduce (32 threads → lane 0)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        y[row] = partial;
    }
}

/// P0-2: Q6_K × Q8_0 MMQ wrapper
///   量化 x → Q8_0 (shared via scratch), 然后 MMQ kernel
///   n_rows 必须是 16 的倍数, 否则返回 -1
int moe_cuda_dot_q6k_q8_0_mmq(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, unsigned char* x_q8_scratch)
{
    if (n_rows % 16 != 0) return -1;
    if (n_rows <= 0 || n_blocks <= 0) return 0;

    // Step 1: 量化 x → Q8_0 (n_blocks * 8 个 Q8_0 subblock)
    int n_q8_blocks = n_blocks * 8;
    int err = moe_cuda_quantize_q8_0(x, x_q8_scratch, n_q8_blocks);
    if (err != 0) return err;

    // Step 2: MMQ kernel
    const int MMQ_THREADS = 512;  // 16 warps × 32 threads
    int mmq_grid = n_rows / 16;
    moe_cuda_dot_q6k_q8_0_kernel_mmq<<<mmq_grid, MMQ_THREADS, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8_scratch, y, n_blocks, n_rows);
    return cudaGetLastError();
}

/// Resident expert FFN with DP4A (Q4_K × Q8_0)
/// 内部量化 x → Q8_0，然后用 DP4A kernel 做 gate/up/down matmul
/// x_q8_scratch: [n_blocks_x * 8 * 34] bytes (gate/up 输入量化)
/// act_q8_scratch: [n_blocks_down * 8 * 34] bytes (down 输入量化)
/// down_dtype: 0=Q4K(用DP4A), 1=Q5K(回退到warp kernel)
int moe_cuda_expert_ffn_q4k_resident_dp4a(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype, int expert_idx,
    int n_expert_rows_gate, int n_expert_rows_down,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch)
{
    // Compute byte offsets for the selected expert
    size_t gate_offset = (size_t)expert_idx * n_expert_rows_gate * n_blocks_x * QK4_K_BLOCK_BYTES;
    size_t up_offset   = (size_t)expert_idx * n_expert_rows_gate * n_blocks_x * QK4_K_BLOCK_BYTES;
    size_t down_block_bytes = (down_dtype == 1) ? QK5_K_BLOCK_BYTES : QK4_K_BLOCK_BYTES;
    size_t down_offset = (size_t)expert_idx * n_expert_rows_down * n_blocks_down * down_block_bytes;

    const unsigned char* gate_ptr = (const unsigned char*)gate_w + gate_offset;
    const unsigned char* up_ptr   = (const unsigned char*)up_w   + up_offset;
    const unsigned char* down_ptr = (const unsigned char*)down_w + down_offset;

    // Thread config for warp-parallel kernels
    int threads_x = 32 * n_blocks_x;
    if (threads_x > 256) threads_x = 256;
    int n_warps_x = (threads_x + 31) / 32;
    int smem_x = n_warps_x * sizeof(float);

    int threads_down = 32 * n_blocks_down;
    if (threads_down > 256) threads_down = 256;
    int n_warps_down = (threads_down + 31) / 32;
    int smem_down = n_warps_down * sizeof(float);

    float* gate_out = scratch;
    float* up_out = scratch + n_ff_exp;

    // Step 0: Quantize x → Q8_0 (n_blocks_x * 8 Q8_0 blocks)
    int n_q8_blocks_x = n_blocks_x * 8;  // 256/32 = 8 Q8_0 blocks per Q4_K block
    moe_cuda_quantize_q8_0_kernel<<<n_q8_blocks_x, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_x);

    // Step 1: gate = gate_w @ x (DP4A Q4_K × Q8_0)
    moe_cuda_dot_q4k_q8_0_kernel_warp<<<n_ff_exp, threads_x, smem_x, g_moe_cuda_stream>>>(
        gate_ptr, x_q8_scratch, gate_out, n_blocks_x);

    // Step 2: up = up_w @ x (DP4A Q4_K × Q8_0, reuses same x_q8)
    moe_cuda_dot_q4k_q8_0_kernel_warp<<<n_ff_exp, threads_x, smem_x, g_moe_cuda_stream>>>(
        up_ptr, x_q8_scratch, up_out, n_blocks_x);

    // Step 3: gate = SiLU(gate) * up (in-place)
    int silu_threads = 256;
    int silu_blocks = (n_ff_exp + silu_threads - 1) / silu_threads;
    moe_cuda_silu_mul_kernel<<<silu_blocks, silu_threads, 0, g_moe_cuda_stream>>>(gate_out, up_out, n_ff_exp);

    // Step 4: y = down_w @ gate
    if (down_dtype == 1) {
        // Q5_K down: quantize gate_out → Q8_0, then use Q5_K warp kernel (float32 x)
        // TODO: implement Q5_K × Q8_0 DP4A kernel for full DP4A path
        moe_cuda_dot_q5k_batch_kernel_warp<<<n_embd, threads_down, smem_down, g_moe_cuda_stream>>>(
            down_ptr, gate_out, y, n_blocks_down);
    } else {
        // Q4_K down: quantize gate_out → Q8_0, then DP4A
        int n_q8_blocks_down = n_blocks_down * 8;
        moe_cuda_quantize_q8_0_kernel<<<n_q8_blocks_down, 32, 0, g_moe_cuda_stream>>>(
            gate_out, act_q8_scratch, n_q8_blocks_down);
        moe_cuda_dot_q4k_q8_0_kernel_warp<<<n_embd, threads_down, smem_down, g_moe_cuda_stream>>>(
            down_ptr, act_q8_scratch, y, n_blocks_down);
    }

    return cudaGetLastError();
}

// ============================================================
// 批量专家 FFN (4 专家并行, 消除顺序 launch 开销)
//   x 量化仅 1 次 (共享), gate/up/down 各 1 次 batch launch
//   gate_out_buf: [n_experts * n_ff_exp] (contiguous, 也用作 act)
//   up_out_buf:   [n_experts * n_ff_exp] (contiguous)
//   y_buf:        [n_experts * n_embd]  (contiguous)
//   scratch:      [2 * n_experts * n_ff_exp] (gate_out + up_out)
//   x_q8_scratch: [n_blocks_x * 8 * 34] (shared, 1 次)
//   act_q8_scratch: [n_experts * n_blocks_down * 8 * 34] (per-expert)
// ============================================================

int moe_cuda_expert_ffn_q4k_resident_dp4a_batch(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype,
    const int* expert_indices,  // device array [n_experts]
    int n_experts,
    int n_expert_rows_gate, int n_expert_rows_down,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch)
{
    // MMQ 配置: 每个块处理 16 行, 16 warps 各处理 1 行, 共享 x_q8 到 shared memory
    // 相比原 multi_expert kernel (1 行/块, 8 warps 协作 1 行), 减少 x_q8 全局读取 ~16x
    const int MMQ_THREADS = 512;  // 16 warps
    int mmq_grid_gate = n_ff_exp / MMQ_ROWS_PER_BLOCK;   // 1536/16 = 96
    int mmq_grid_down = n_embd / MMQ_ROWS_PER_BLOCK;     // 2048/16 = 128

    // Shared memory: x_q8 数据 (gate/up 共享, down per-expert)
    int x_q8_bytes_gate = n_blocks_x * 8 * QK8_0_BLOCK_BYTES;        // shared x
    int x_q8_bytes_down = n_blocks_down * 8 * QK8_0_BLOCK_BYTES;     // per-expert x

    // 融合 kernel 直接输出 act = SiLU(gate)*up 到 scratch (无需 gate_out/up_out 分离)
    float* act_out = scratch;  // [n_experts * n_ff_exp]

    // Step 0: Quantize x → Q8_0 (once, shared across all experts)
    int n_q8_blocks_x = n_blocks_x * 8;
    moe_cuda_quantize_q8_0_kernel<<<n_q8_blocks_x, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_x);

    // Step 1: 融合 gate+up+SiLU → act (单 kernel, 替代原 gate+up+silu_mul 3 个 kernel)
    // 优势: x_q8 只加载 1 次到 smem, sum_q8 只算 1 次 (gate/up 共享), 消除中间存取
    dim3 gate_grid(mmq_grid_gate, n_experts);
    moe_cuda_fused_gate_up_silu_q4k_kernel<<<gate_grid, MMQ_THREADS, x_q8_bytes_gate, g_moe_cuda_stream>>>(
        (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, act_out,
        n_blocks_x, n_ff_exp, expert_indices, 0);

    // Step 2: Batch down = down_w[expert] @ act
    if (down_dtype == 1) {
        // Q5_K down: per-expert float32 act, multi-expert Q5_K warp kernel (无 MMQ)
        int threads_down = 32 * n_blocks_down;
        if (threads_down > 256) threads_down = 256;
        int n_warps_down = (threads_down + 31) / 32;
        int smem_down = n_warps_down * sizeof(float);
        dim3 down_grid(n_embd, n_experts);
        moe_cuda_dot_q5k_batch_kernel_warp_multi_expert<<<down_grid, threads_down, smem_down, g_moe_cuda_stream>>>(
            (const unsigned char*)down_w, act_out, y_buf,
            n_blocks_down, n_embd, expert_indices, n_ff_exp);
    } else {
        // Q4_K down: quantize each expert's act → Q8_0, then MMQ DP4A
        int n_q8_blocks_down_per_expert = n_blocks_down * 8;
        int n_q8_blocks_down_total = n_experts * n_q8_blocks_down_per_expert;
        moe_cuda_quantize_q8_0_kernel<<<n_q8_blocks_down_total, 32, 0, g_moe_cuda_stream>>>(
            act_out, act_q8_scratch, n_q8_blocks_down_total);

        dim3 down_grid(mmq_grid_down, n_experts);
        moe_cuda_dot_q4k_q8_0_kernel_mmq<<<down_grid, MMQ_THREADS, x_q8_bytes_down, g_moe_cuda_stream>>>(
            (const unsigned char*)down_w, act_q8_scratch, y_buf,
            n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert);
    }

    return cudaGetLastError();
}

// ============================================================
// Q4_K × Q8_0 MMQ wrapper (用于 attention 权重矩阵乘法)
//   替代旧的 warp kernel (1 行/block), 使用 MMQ (16 行/block)
//   优势: x_q8 共享到 shared memory, 减少全局内存读取 ~16x
//   n_rows 必须是 MMQ_ROWS_PER_BLOCK (16) 的倍数
// ============================================================

// 静态 device 变量: expert_indices = [0] (用于非 MoE 场景, attention 权重)
__device__ int d_zero_expert_indices[1] = {0};

// Batch prefill 共享零 expert 索引: 所有 batch 共享同一份权重 (batch matmul)
// 上限 4096 足够覆盖常见 prompt batch (≤ ctx-size/4)
constexpr int MOE_MAX_BATCH_SIZE = 4096;
__device__ int d_batch_zero_indices[MOE_MAX_BATCH_SIZE];

int moe_cuda_dot_q4k_q8_0_mmq(
    const void* weight,
    const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch)
{
    const int MMQ_THREADS = 512;  // 16 warps
    int mmq_grid = n_rows / MMQ_ROWS_PER_BLOCK;
    if (mmq_grid == 0) mmq_grid = 1;  // 安全 fallback

    // 量化 x → Q8_0
    int n_q8_blocks = n_blocks * 8;
    moe_cuda_quantize_q8_0_kernel<<<n_q8_blocks, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks);

    // MMQ kernel (n_experts = 1, expert_indices = [0])
    int x_q8_bytes = n_blocks * 8 * QK8_0_BLOCK_BYTES;
    moe_cuda_dot_q4k_q8_0_kernel_mmq<<<mmq_grid, MMQ_THREADS, x_q8_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8_scratch, y,
        n_blocks, n_rows, d_zero_expert_indices, 0);

    return cudaGetLastError();
}

// ============================================================
// Q8_1 量化 + Q4_K × Q8_1 MMQ launch wrappers (预计算 sum 优化版)
//   关键优化: Q8_1 的 s 字段预计算 sum(原始 float 值),
//   消除 Q4_K dot 中的 sum(q8) DP4A, 减少 50% DP4A 指令
// ============================================================

/// float32 → Q8_1 量化。x: [n_blocks_q8 * 32] f32, q: [n_blocks_q8 * 36] bytes
/// 同时计算 d (scale) 和 s (sum of original values), 消除后续 sum(q8) DP4A
int moe_cuda_quantize_q8_1(
    const float* x, unsigned char* q, int n_blocks_q8)
{
    moe_cuda_quantize_q8_1_kernel<<<n_blocks_q8, 32, 0, g_moe_cuda_stream>>>(x, q, n_blocks_q8);
    return cudaGetLastError();
}

/// 将标准 Q8_1 量化数据预变换为 block_q8_1_mmq 布局 (for Tensor Core MMA)。
/// x_q8: [n_blocks * 36] bytes, q_mmq: [(n_blocks/4) * 144] bytes
/// n_blocks 必须是 4 的倍数。
int moe_cuda_quantize_q8_1_mmq(
    const unsigned char* x_q8, unsigned char* q_mmq, int n_blocks)
{
    if (n_blocks % 4 != 0) return cudaErrorInvalidValue;
    int n_blocks_out = n_blocks / 4;
    moe_cuda_quantize_q8_1_mmq_kernel<<<n_blocks_out, 32, 0, g_moe_cuda_stream>>>(x_q8, q_mmq, n_blocks);
    return cudaGetLastError();
}

/// Q4_K × Q8_1 MMQ wrapper (用于 attention 权重矩阵乘法)
/// 替代 moe_cuda_dot_q4k_q8_0_mmq, 使用 Q8_1 预计算 sum 优化
/// 内部量化 x → Q8_1, 用 MMQ kernel 做 matmul
/// n_rows 必须是 MMQ_Q8_1_ROWS_PER_BLOCK (16) 的倍数
/// x_q8_scratch: [n_blocks * 8 * 36] bytes
int moe_cuda_dot_q4k_q8_1_mmq(
    const void* weight,
    const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch)
{
    // 量化 x → Q8_1 (n_blocks * 8 个 Q8_1 sub-blocks, 每个 32 元素)
    int n_q8_blocks = n_blocks * 8;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks);

    int x_q8_bytes = n_blocks * 8 * QK8_1_BLOCK_BYTES;

    // 小 n_blocks 路径: 8 线程/行 × 64 行/block, 避免 32 线程 stride-4 空转
    // 例如 attn_q_b n_blocks=3 时, 主核 75% 线程空闲; 本核每线程顺序处理所有块
    if (n_blocks <= 4 && n_rows % MMQ_Q8_1_ROWS_PER_BLOCK_8T == 0) {
        const int MMQ_THREADS_8T = MMQ_Q8_1_ROWS_PER_BLOCK_8T * MMQ_Q8_1_THREADS_PER_ROW_8T;  // 512
        int mmq_grid = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK_8T;
        moe_cuda_dot_q4k_q8_1_kernel_mmq_8t<<<mmq_grid, MMQ_THREADS_8T, x_q8_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_scratch, y,
            n_blocks, n_rows, d_zero_expert_indices, 0);
    } else {
        const int MMQ_THREADS = 512;  // 32 线程/行 × 16 行/block
        int mmq_grid = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK;
        if (mmq_grid == 0) mmq_grid = 1;  // 安全 fallback

        moe_cuda_dot_q4k_q8_1_kernel_mmq<<<mmq_grid, MMQ_THREADS, x_q8_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_scratch, y,
            n_blocks, n_rows, d_zero_expert_indices, 0);
    }

    return cudaGetLastError();
}

/// Q4_K × Q8_1 MMVQ wrapper (单 token decode 专用, 1 行/block, 1 warp)
/// 对标 llama.cpp mul_mat_vec_q: 任意 n_rows 均可, 无 64 倍数限制
/// 优势: 相比 MMQ (16 行/block) 有 16x 更多 block → 更高 SM 占用率
///       相比 Q8_0 warp kernel 使用 Q8_1 预计算 sum, 消除 sum(q8) DP4A
/// x_q8_scratch: [n_blocks * 8 * 36] bytes
int moe_cuda_dot_q4k_q8_1_warp(
    const void* weight,
    const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch)
{
    // 量化 x → Q8_1
    int n_q8_blocks = n_blocks * 8;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks);

    // 1 warp (32 线程) per row, 无 shared memory
    moe_cuda_dot_q4k_q8_1_kernel_warp<<<n_rows, 32, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8_scratch, y, n_blocks);

    return cudaGetLastError();
}

/// Q4_K × Q8_1 MMQ batch wrapper (用于 prefill 阶段批量 matmul)
/// x: [batch, n_blocks*256] f32, y: [batch, n_rows] f32 (row-major)
/// 内部将 batch 维度映射到 kernel 的 blockIdx.y, 共享同一份权重 (expert_idx=0)
/// batch 必须 <= MOE_MAX_BATCH_SIZE, n_rows 必须是 16 的倍数
int moe_cuda_dot_q4k_q8_1_mmq_batch(
    const void* weight,
    const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch, int batch)
{
    if (batch <= 0) return 0;
    if (batch > MOE_MAX_BATCH_SIZE) return -1;

    // 量化所有 batch 的 x → Q8_1 (连续存储)
    int n_q8_blocks_per_batch = n_blocks * 8;
    int n_q8_blocks_total = n_q8_blocks_per_batch * batch;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_total, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_total);

    int x_q8_bytes = n_blocks * 8 * QK8_1_BLOCK_BYTES;
    int mmq_grid_x = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK;
    if (mmq_grid_x == 0) mmq_grid_x = 1;
    dim3 grid(mmq_grid_x, batch);
    const int MMQ_THREADS = 512;

    // x_q8_stride_blocks = n_blocks*8 让每个 batch 读取自己的 x_q8
    moe_cuda_dot_q4k_q8_1_kernel_mmq<<<grid, MMQ_THREADS, x_q8_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8_scratch, y,
        n_blocks, n_rows, d_batch_zero_indices, n_q8_blocks_per_batch);

    return cudaGetLastError();
}

/// Q5_K × Q8_1 MMQ wrapper (用于 attention/shared expert 等单专家 Q5_K 权重)
/// n_rows 必须是 MMQ_Q8_1_ROWS_PER_BLOCK (16) 的倍数
/// x_q8_scratch: [n_blocks * 8 * 36] bytes
int moe_cuda_dot_q5k_q8_1_mmq(
    const void* weight,
    const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch)
{
    // 量化 x → Q8_1
    int n_q8_blocks = n_blocks * 8;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks);

    int x_q8_bytes = n_blocks * 8 * QK8_1_BLOCK_BYTES;

    // 小 n_blocks 路径: 8 线程/行 × 64 行/block, 避免 32 线程 stride-4 空转
    // Q5_K down 路径 n_blocks=6 时, 主核仅 4 线程有活干; 本核 8 线程全部参与。
    if (n_blocks <= 8 && n_rows % MMQ_Q8_1_ROWS_PER_BLOCK_8T == 0) {
        const int MMQ_THREADS_8T = MMQ_Q8_1_ROWS_PER_BLOCK_8T * MMQ_Q8_1_THREADS_PER_ROW_8T;  // 512
        int mmq_grid = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK_8T;
        moe_cuda_dot_q5k_q8_1_kernel_mmq_8t<<<mmq_grid, MMQ_THREADS_8T, x_q8_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_scratch, y,
            n_blocks, n_rows, d_zero_expert_indices, 0);
    } else {
        const int MMQ_THREADS = 512;  // 32 线程/行 × 16 行/block
        int mmq_grid = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK;
        if (mmq_grid == 0) mmq_grid = 1;  // 安全 fallback

        moe_cuda_dot_q5k_q8_1_kernel_mmq<<<mmq_grid, MMQ_THREADS, x_q8_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_scratch, y,
            n_blocks, n_rows, d_zero_expert_indices, 0);
    }

    return cudaGetLastError();
}

/// Q5_K × Q8_1 MMVQ wrapper (单 token decode 专用, 1 行/block, 1 warp)
/// 对标 llama.cpp mul_mat_vec_q: 任意 n_rows 均可, 无 16 倍数限制
/// 优势: 相比 MMQ (16 行/block) 有 16x 更多 block → 更高 SM 占用率
/// x_q8_scratch: [n_blocks * 8 * 36] bytes
int moe_cuda_dot_q5k_q8_1_warp(
    const void* weight,
    const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch)
{
    // 量化 x → Q8_1
    int n_q8_blocks = n_blocks * 8;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks);

    // 1 warp (32 线程) per row, 无 shared memory
    moe_cuda_dot_q5k_q8_1_kernel_warp<<<n_rows, 32, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8_scratch, y, n_blocks);

    return cudaGetLastError();
}

/// Q5_K × Q8_1 MMQ batch wrapper (用于 prefill 阶段批量 matmul)
/// x: [batch, n_blocks*256] f32, y: [batch, n_rows] f32 (row-major)
/// batch 必须 <= MOE_MAX_BATCH_SIZE, n_rows 必须是 16 的倍数
int moe_cuda_dot_q5k_q8_1_mmq_batch(
    const void* weight,
    const float* x, float* y,
    int n_rows, int n_blocks,
    unsigned char* x_q8_scratch, int batch)
{
    if (batch <= 0) return 0;
    if (batch > MOE_MAX_BATCH_SIZE) return -1;

    int n_q8_blocks_per_batch = n_blocks * 8;
    int n_q8_blocks_total = n_q8_blocks_per_batch * batch;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_total, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_total);

    int x_q8_bytes = n_blocks * 8 * QK8_1_BLOCK_BYTES;
    int mmq_grid_x = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK;
    if (mmq_grid_x == 0) mmq_grid_x = 1;
    dim3 grid(mmq_grid_x, batch);
    const int MMQ_THREADS = 512;

    moe_cuda_dot_q5k_q8_1_kernel_mmq<<<grid, MMQ_THREADS, x_q8_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8_scratch, y,
        n_blocks, n_rows, d_batch_zero_indices, n_q8_blocks_per_batch);

    return cudaGetLastError();
}

/// 批量专家 FFN with DP4A (Q4_K × Q8_1, 预计算 sum 优化版)
///   替代 moe_cuda_expert_ffn_q4k_resident_dp4a_batch, 使用 Q8_1
///   优势: Q8_1 预计算 s, 消除 sum(q8) DP4A (gate+up 各省 2 DP4A/线程/block)
///   结构: 32 线程/行 (warp), 16 行/block = 512 线程, stride-4 块迭代
///   y_buf:        [n_experts * n_embd]  (contiguous)
///   scratch:      [n_experts * n_ff_exp] (act = SiLU(gate)*up)
///   x_q8_scratch: [n_blocks_x * 8 * 36] (shared, 1 次)
///   act_q8_scratch: [n_experts * n_blocks_down * 8 * 36] (per-expert)
///   Nosync: does NOT call cudaDeviceSynchronize.
int moe_cuda_expert_ffn_q4k_q8_1_resident_dp4a_batch(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype,
    const int* expert_indices, int n_experts,
    int n_expert_rows_gate, int n_expert_rows_down,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch)
{
    // Q8_1 MMQ 配置: 32 线程/行 × 16 行/block = 512 线程
    const int MMQ_THREADS = 512;
    int mmq_grid_gate = n_ff_exp / MMQ_Q8_1_ROWS_PER_BLOCK;   // 1536/16 = 96
    int mmq_grid_down = n_embd / MMQ_Q8_1_ROWS_PER_BLOCK;     // 2048/16 = 128

    // Shared memory: x_q8_1 数据 (gate/up 共享, down per-expert)
    int x_q8_bytes_gate = n_blocks_x * 8 * QK8_1_BLOCK_BYTES;        // shared x
    int x_q8_bytes_down = n_blocks_down * 8 * QK8_1_BLOCK_BYTES;     // per-expert x

    // 融合 kernel 直接输出 act = SiLU(gate)*up 到 scratch
    float* act_out = scratch;  // [n_experts * n_ff_exp]

    // Step 0: Quantize x → Q8_1 (once, shared across all experts)
    int n_q8_blocks_x = n_blocks_x * 8;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_x, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_x);

    // Step 1: 融合 gate+up+SiLU → act (Q8_1 版, 预计算 sum)
    dim3 gate_grid(mmq_grid_gate, n_experts);
    moe_cuda_fused_gate_up_silu_q4k_q8_1_kernel<<<gate_grid, MMQ_THREADS, x_q8_bytes_gate, g_moe_cuda_stream>>>(
        (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, act_out,
        n_blocks_x, n_ff_exp, expert_indices, 0);

    // Step 2: Batch down = down_w[expert] @ act
    if (down_dtype == 1) {
        // Q5_K down: quantize act → Q8_1, 使用 Q5_K × Q8_1 MMQ DP4A
        int n_q8_blocks_down_per_expert = n_blocks_down * 8;
        int n_q8_blocks_down_total = n_experts * n_q8_blocks_down_per_expert;
        moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_down_total, 32, 0, g_moe_cuda_stream>>>(
            act_out, act_q8_scratch, n_q8_blocks_down_total);

        // 小 n_blocks 路径: 8 线程/行 × 64 行/block, 避免 32 线程 stride-4 空转
        // 强制使用 8t 路径以验证性能
        {
            const int MMQ_THREADS_8T = MMQ_Q8_1_ROWS_PER_BLOCK_8T * MMQ_Q8_1_THREADS_PER_ROW_8T;
            int mmq_grid_down_8t = n_embd / MMQ_Q8_1_ROWS_PER_BLOCK_8T;
            dim3 down_grid(mmq_grid_down_8t, n_experts);
            moe_cuda_dot_q5k_q8_1_kernel_mmq_8t<<<down_grid, MMQ_THREADS_8T, x_q8_bytes_down, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert);
        }
    } else {
        // Q4_K down: quantize each expert's act → Q8_1, then MMQ DP4A
        int n_q8_blocks_down_per_expert = n_blocks_down * 8;
        int n_q8_blocks_down_total = n_experts * n_q8_blocks_down_per_expert;
        moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_down_total, 32, 0, g_moe_cuda_stream>>>(
            act_out, act_q8_scratch, n_q8_blocks_down_total);

        dim3 down_grid(mmq_grid_down, n_experts);
        moe_cuda_dot_q4k_q8_1_kernel_mmq<<<down_grid, MMQ_THREADS, x_q8_bytes_down, g_moe_cuda_stream>>>(
            (const unsigned char*)down_w, act_q8_scratch, y_buf,
            n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert);
    }

    return cudaGetLastError();
}

// ============================================================
// 批量专家 FFN with DP4A (非居民 L1-L5 路径, 指针数组版)
//   gate_ptrs/up_ptrs/down_ptrs: [n_experts] device array of weight pointers
//   每个专家的权重在独立 GPU 缓冲区 (per-rank upload)
//   x 量化仅 1 次 (共享), gate/up/down 各 1 次 batch launch
//   y_buf:        [n_experts * n_embd]  (contiguous)
//   scratch:      [2 * n_experts * n_ff_exp] (gate_out + up_out)
//   x_q8_scratch: [n_blocks_x * 8 * 34] (shared, 1 次)
//   act_q8_scratch: [n_experts * n_blocks_down * 8 * 34] (per-expert)
// ============================================================

int moe_cuda_expert_ffn_q4k_dp4a_batch_ptrs(
    const void* const* gate_ptrs,
    const void* const* up_ptrs,
    const void* const* down_ptrs,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int down_dtype, int n_experts,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch)
{
    int threads_x = 32 * n_blocks_x;
    if (threads_x > 256) threads_x = 256;
    int n_warps_x = (threads_x + 31) / 32;
    int smem_x = n_warps_x * sizeof(float);

    int threads_down = 32 * n_blocks_down;
    if (threads_down > 256) threads_down = 256;
    int n_warps_down = (threads_down + 31) / 32;
    int smem_down = n_warps_down * sizeof(float);

    // MMQ 配置 (用于 Q5_K down path 的 Q8_1 量化)
    const int MMQ_THREADS = 512;
    int mmq_grid_down = n_embd / MMQ_Q8_1_ROWS_PER_BLOCK;
    int x_q8_bytes_down = n_blocks_down * 8 * QK8_1_BLOCK_BYTES;

    float* gate_out = scratch;
    float* up_out   = scratch + (size_t)n_experts * n_ff_exp;

    // Step 0: Quantize x → Q8_0 (once, shared across all experts)
    int n_q8_blocks_x = n_blocks_x * 8;
    moe_cuda_quantize_q8_0_kernel<<<n_q8_blocks_x, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_x);

    // Step 1: Batch gate = gate_ptrs[expert] @ x (DP4A, shared x_q8)
    dim3 gate_grid(n_ff_exp, n_experts);
    moe_cuda_dot_q4k_q8_0_kernel_warp_multi_ptr<<<gate_grid, threads_x, smem_x, g_moe_cuda_stream>>>(
        (const unsigned char* const*)gate_ptrs, x_q8_scratch, gate_out,
        n_blocks_x, n_ff_exp, 0);

    // Step 2: Batch up = up_ptrs[expert] @ x (DP4A, shared x_q8)
    moe_cuda_dot_q4k_q8_0_kernel_warp_multi_ptr<<<gate_grid, threads_x, smem_x, g_moe_cuda_stream>>>(
        (const unsigned char* const*)up_ptrs, x_q8_scratch, up_out,
        n_blocks_x, n_ff_exp, 0);

    // Step 3: Batch act = SiLU(gate) * up (in-place, contiguous)
    int silu_threads = 256;
    int silu_n = n_experts * n_ff_exp;
    int silu_blocks = (silu_n + silu_threads - 1) / silu_threads;
    moe_cuda_silu_mul_kernel<<<silu_blocks, silu_threads, 0, g_moe_cuda_stream>>>(
        gate_out, up_out, silu_n);

    // Step 4: Batch down = down_ptrs[expert] @ act
    if (down_dtype == 1) {
        // Q5_K down: quantize act → Q8_1, 使用 Q5_K × Q8_1 MMQ DP4A
        int n_q8_blocks_down_per_expert = n_blocks_down * 8;
        int n_q8_blocks_down_total = n_experts * n_q8_blocks_down_per_expert;
        moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_down_total, 32, 0, g_moe_cuda_stream>>>(
            gate_out, act_q8_scratch, n_q8_blocks_down_total);

        dim3 down_grid(mmq_grid_down, n_experts);
        moe_cuda_dot_q5k_q8_1_kernel_mmq_multi_ptr<<<down_grid, MMQ_THREADS, x_q8_bytes_down, g_moe_cuda_stream>>>(
            (const unsigned char* const*)down_ptrs, act_q8_scratch, y_buf,
            n_blocks_down, n_embd, n_q8_blocks_down_per_expert);
    } else {
        // Q4_K down: quantize each expert's act → Q8_0, then DP4A
        int n_q8_blocks_down_per_expert = n_blocks_down * 8;
        int n_q8_blocks_down_total = n_experts * n_q8_blocks_down_per_expert;
        moe_cuda_quantize_q8_0_kernel<<<n_q8_blocks_down_total, 32, 0, g_moe_cuda_stream>>>(
            gate_out, act_q8_scratch, n_q8_blocks_down_total);

        dim3 down_grid(n_embd, n_experts);
        moe_cuda_dot_q4k_q8_0_kernel_warp_multi_ptr<<<down_grid, threads_down, smem_down, g_moe_cuda_stream>>>(
            (const unsigned char* const*)down_ptrs, act_q8_scratch, y_buf,
            n_blocks_down, n_embd, n_q8_blocks_down_per_expert);
    }

    return cudaGetLastError();
}

// ============================================================
// 将 n_head 次 per-head launch 合并为 1 次 2D grid launch
// ============================================================

int moe_cuda_dot_q6k_batch_multi_head(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, int n_head, int x_stride)
{
    int block_size = ((n_blocks + 31) / 32) * 32;
    if (block_size < 32) block_size = 32;
    int smem_bytes = block_size * sizeof(float);
    dim3 grid(n_rows, n_head);
    moe_cuda_dot_q6k_batch_multi_head_kernel<<<grid, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_rows, n_blocks, x_stride);
    return cudaGetLastError();
}

int moe_cuda_dot_q4k_batch_multi_head(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, int n_head, int x_stride)
{
    int block_size = ((n_blocks + 31) / 32) * 32;
    if (block_size < 32) block_size = 32;
    int smem_bytes = block_size * sizeof(float);
    dim3 grid(n_rows, n_head);
    moe_cuda_dot_q4k_batch_multi_head_kernel<<<grid, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_rows, n_blocks, x_stride);
    return cudaGetLastError();
}

int moe_cuda_dot_q5k_batch_multi_head(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, int n_head, int x_stride)
{
    int block_size = ((n_blocks + 31) / 32) * 32;
    if (block_size < 32) block_size = 32;
    int smem_bytes = block_size * sizeof(float);
    dim3 grid(n_rows, n_head);
    moe_cuda_dot_q5k_batch_multi_head_kernel<<<grid, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_rows, n_blocks, x_stride);
    return cudaGetLastError();
}

int moe_cuda_dot_q8_0_batch_multi_head(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, int n_head, int x_stride)
{
    int block_size = ((n_blocks + 31) / 32) * 32;
    if (block_size < 32) block_size = 32;
    int smem_bytes = block_size * sizeof(float);
    dim3 grid(n_rows, n_head);
    moe_cuda_dot_q8_0_batch_multi_head_kernel<<<grid, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_rows, n_blocks, x_stride);
    return cudaGetLastError();
}

/// Q8_0 × Q8_0 DP4A multi-head dot product (k_b/v_b absorption)
/// weight: Q8_0 [n_head, n_rows, n_blocks, 34B], x_q8: Q8_0 [n_head, n_blocks, 34B]
/// y: [n_head * n_rows] f32. Nosync.
int moe_cuda_dot_q8_0_q8_0_multi_head(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head)
{
    // 每个 warp 处理 4 个 Q8_0 block, n_warps = ceil(n_blocks / 4), 上限 8
    int n_warps = (n_blocks + 3) / 4;
    if (n_warps > 8) n_warps = 8;
    if (n_warps < 1) n_warps = 1;
    int block_size = n_warps * 32;
    int smem_bytes = n_warps * sizeof(float);
    dim3 grid(n_rows, n_head);
    moe_cuda_dot_q8_0_q8_0_multi_head_kernel<<<grid, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y, n_rows, n_blocks);
    return cudaGetLastError();
}

/// Multi-head Q8_0 quantization (strided input)
/// x: [n_head, x_stride] f32 → q: [n_head, n_blocks_q8, 34B]. Nosync.
int moe_cuda_quantize_q8_0_multi_head(
    const float* x, unsigned char* q,
    int n_blocks_q8, int x_stride, int n_head)
{
    dim3 grid(n_blocks_q8, n_head);
    moe_cuda_quantize_q8_0_multi_head_kernel<<<grid, 32, 0, g_moe_cuda_stream>>>(
        x, q, n_blocks_q8, x_stride);
    return cudaGetLastError();
}

/// Batch multi-head Q8_0 quantization
/// x: [batch, n_head, x_stride] f32 → q: [batch, n_head, n_blocks_q8, 34B]. Nosync.
int moe_cuda_quantize_q8_0_multi_head_batch(
    const float* x, unsigned char* q,
    int n_blocks_q8, int x_stride, int n_head, int batch)
{
    if (batch <= 0) return 0;
    dim3 grid(n_blocks_q8, n_head, batch);
    moe_cuda_quantize_q8_0_multi_head_batch_kernel<<<grid, 32, 0, g_moe_cuda_stream>>>(
        x, q, n_blocks_q8, x_stride, n_head);
    return cudaGetLastError();
}

/// Batch multi-head Q8_0 × Q8_0 DP4A dot product
/// weight: [n_head, n_rows, n_blocks, 34B], x_q8: [batch, n_head, n_blocks, 34B]
/// y: [batch, n_head * n_rows]. Nosync.
int moe_cuda_dot_q8_0_q8_0_multi_head_batch(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head, int batch)
{
    if (batch <= 0) return 0;
    int n_warps = (n_blocks + 3) / 4;
    if (n_warps > 8) n_warps = 8;
    if (n_warps < 1) n_warps = 1;
    int block_size = n_warps * 32;
    int smem_bytes = n_warps * sizeof(float);
    dim3 grid(n_rows, n_head, batch);
    moe_cuda_dot_q8_0_q8_0_multi_head_batch_kernel<<<grid, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y, n_rows, n_blocks, n_head);
    return cudaGetLastError();
}

/// KQV v2: 优化版 multi-head batch Q8_0 DP4A
///   - 4 warp 协作, 32 thread/warp 全部参与 (vs v1 75% idle)
///   - blocks_per_iter=16, n_blocks=64 时 4 轮完成
///   - cross-warp smem reduce
/// 预期: 105μs (v1) → 40-60μs (v2)
int moe_cuda_dot_q8_0_q8_0_multi_head_batch_v2(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head, int batch)
{
    if (batch <= 0) return 0;
    constexpr int nwarps = 4;  // 4 warp 协作, blocks_per_iter=16
    dim3 grid(n_rows, n_head, batch);
    dim3 block(32, nwarps, 1);
    moe_cuda_dot_q8_0_q8_0_multi_head_batch_v2_kernel<nwarps>
        <<<grid, block, 0, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8, y, n_rows, n_blocks, n_head);
    return cudaGetLastError();
}

/// KQV v3: 1 warp/row + 4 rows/block + x smem cache
///   - 1 warp 独立处理 1 row (无 cross-warp sync)
///   - x 协作加载到 smem, 4 warps 共享 (4x 节省 x gmem 读)
///   - grid = (n_rows/4, n_head, batch) — block 数减少 4x
///   - 对 GLM-4.7-Flash:
///       kb: n_rows=512, n_blocks=8  → grid=(128, 20, batch), smem=272B
///       vb: n_rows=256, n_blocks=16 → grid=(64, 20, batch), smem=544B
/// 预期: 105μs (v1) → 50-70μs (v3)
int moe_cuda_dot_q8_0_q8_0_multi_head_batch_v3(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head, int batch)
{
    if (batch <= 0) return 0;
    constexpr int rows_per_block = 4;
    const int row_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    dim3 grid(row_blocks, n_head, batch);
    dim3 block(32, rows_per_block, 1);
    // smem 仅用于 x cache (4 warps 共享), 大小 = n_blocks * 34B
    const int smem_bytes = n_blocks * QK8_0_BLOCK_BYTES;
    moe_cuda_dot_q8_0_q8_0_multi_head_batch_v3_kernel<rows_per_block>
        <<<grid, block, smem_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8, y, n_rows, n_blocks, n_head);
    return cudaGetLastError();
}

/// KQV v4: 模板化 n_blocks + 2 rows/warp + 完全展开 (v3 优化版)
///   - n_blocks 编译期已知 → 循环完全展开, 编译器交错内存加载 (提升 ILP)
///   - 2 rows/warp → 2 个独立累加链 (2x gmem loads in flight)
///   - 支持 n_blocks=6 (k_b), 8 (v_b iq4xs path), 16 (v_b q8_0 path), 其他回退 v3
/// 预期: 64μs (v3) → 25-35μs (v4)
int moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks, int n_head, int batch)
{
    if (batch <= 0) return 0;
    constexpr int rows_per_block = 8;  // 4 warps × 2 rows/warp
    const int row_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    dim3 grid(row_blocks, n_head, batch);
    dim3 block(32, rows_per_block / 2, 1);  // 4 warps
    const int smem_bytes = n_blocks * QK8_0_BLOCK_BYTES;

    if (n_blocks == 6) {
        // k_b (GLM-4.7-Flash): n_blocks=6 (kv_lora=192 / 32)
        moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4_kernel<rows_per_block, 6>
            <<<grid, block, smem_bytes, g_moe_cuda_stream>>>(
                (const unsigned char*)weight, x_q8, y, n_rows, n_head);
    } else if (n_blocks == 8) {
        moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4_kernel<rows_per_block, 8>
            <<<grid, block, smem_bytes, g_moe_cuda_stream>>>(
                (const unsigned char*)weight, x_q8, y, n_rows, n_head);
    } else if (n_blocks == 16) {
        // v_b (GLM-4.7-Flash): n_blocks=16 (head_dim_mla=512 / 32)
        moe_cuda_dot_q8_0_q8_0_multi_head_batch_v4_kernel<rows_per_block, 16>
            <<<grid, block, smem_bytes, g_moe_cuda_stream>>>(
                (const unsigned char*)weight, x_q8, y, n_rows, n_head);
    } else {
        // 未特化的 n_blocks 回退到 v3 (保持正确性)
        return moe_cuda_dot_q8_0_q8_0_multi_head_batch_v3(
            weight, x_q8, y, n_rows, n_blocks, n_head, batch);
    }
    return cudaGetLastError();
}

/// Q8_0 × Q8_0 DP4A warp-parallel dot product (2D weights)
/// weight: Q8_0 [n_rows, n_blocks, 34B], x_q8: Q8_0 [n_blocks, 34B]
/// y: [n_rows] f32. Nosync.
int moe_cuda_dot_q8_0_q8_0_warp(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_rows, int n_blocks)
{
    int n_warps = (n_blocks + 3) / 4;
    if (n_warps > 8) n_warps = 8;
    if (n_warps < 1) n_warps = 1;
    int block_size = n_warps * 32;
    int smem_bytes = n_warps * sizeof(float);
    moe_cuda_dot_q8_0_q8_0_kernel_warp<<<n_rows, block_size, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y, n_blocks);
    return cudaGetLastError();
}

// ============================================================
// Q8_0 × Q8_0 DP4A MMQ kernel (attention wo 投影等 2D 权重 matmul)
//   替代 warp kernel (1 行/block, 最多 8 warps), 提升 thread efficiency
//   16 行/block, 512 threads (16 warps × 32 threads)
//   每 warp 处理 1 行: g=lane&7 (8 groups/block), b=lane>>3 (4 blocks/iter)
//   每 lane 处理 n_blocks/4 个 blocks, 每 block 1 DP4A (4 bytes = 4 int8)
// ============================================================

// Q8_0 block dot: 34B block (2B d + 32B qs), 32 元素, 直接 DP4A (int8 × int8)
// g = 0..7, 每 group 处理 4 bytes (4 元素), 1 DP4A
// 注意: Q8_0 block 为 34B, qs 起始偏移 2, 不可 4 字节对齐, 需逐字节打包
__device__ __forceinline__ float dot_q8_0_block_q8_0(
    const unsigned char* w_block, const unsigned char* x_block, int g)
{
    float d_w = __half2float(*(__half*)w_block);
    float d_x = __half2float(*(__half*)x_block);
    const unsigned char* w_qs = w_block + 2;
    const unsigned char* x_qs = x_block + 2;
    // 逐字节打包为 int, 避免 misaligned int* 访问 (34B block 导致非 4 字节对齐)
    int w_packed = 0, x_packed = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        w_packed |= ((int)w_qs[g * 4 + k] << (k * 8));
        x_packed |= ((int)x_qs[g * 4 + k] << (k * 8));
    }
    int sumi = __dp4a(w_packed, x_packed, 0);
    return d_w * d_x * (float)sumi;
}

// Q8_0 × Q8_0 MMQ kernel: 16 行/block, 512 threads
__global__ void moe_cuda_dot_q8_0_q8_0_kernel_mmq(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_0,
    float* __restrict__ y,
    int n_blocks, int n_rows)
{
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;  // warp index = row within block (0..15)
    int lane = tid & 31;
    int g = lane & 7;    // 0..7, group within block (8 groups, 每 group 4 元素)
    int b = lane >> 3;   // 0..3, block stride (4 blocks per iteration)
    int row = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK + row_in_block;
    if (row >= n_rows) return;

    // 预加载 x_q8_0 到 shared memory (n_blocks × 34 bytes)
    // 注意: Q8_0 block_bytes=34, 要求 n_blocks 为 8 的倍数使 x_q8_bytes 可被 16 (int4) 整除
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;
    int x_q8_bytes = n_blocks * QK8_0_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)x_q8_0;
    int4* dst_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    const unsigned char* row_data = weight + (size_t)row * n_blocks * QK8_0_BLOCK_BYTES;
    float partial = 0.0f;

    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* block = row_data + (size_t)blk * QK8_0_BLOCK_BYTES;
        const unsigned char* q8_block = smem_xq8 + (size_t)blk * QK8_0_BLOCK_BYTES;
        partial += dot_q8_0_block_q8_0(block, q8_block, g);
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        y[row] = partial;
    }
}

// Q8_0 × Q8_0 MMQ wrapper: 量化 x → Q8_0, 然后 MMQ kernel
// n_rows 必须是 16 的倍数, 否则返回 -1
int moe_cuda_dot_q8_0_q8_0_mmq(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, unsigned char* x_q8_scratch)
{
    if (n_rows % MMQ_Q8_1_ROWS_PER_BLOCK != 0) return -1;
    if (n_rows <= 0 || n_blocks <= 0) return 0;

    // Step 1: 量化 x → Q8_0 (n_blocks 个 Q8_0 blocks)
    int n_q8_blocks = n_blocks;
    int err = moe_cuda_quantize_q8_0(x, x_q8_scratch, n_q8_blocks);
    if (err != 0) return err;

    // Step 2: MMQ kernel
    const int MMQ_THREADS = 512;  // 16 warps × 32 threads
    int mmq_grid = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK;
    int x_q8_bytes = n_blocks * QK8_0_BLOCK_BYTES;

    moe_cuda_dot_q8_0_q8_0_kernel_mmq<<<mmq_grid, MMQ_THREADS, x_q8_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8_scratch, y, n_blocks, n_rows);
    return cudaGetLastError();
}

// ============================================================
// Q8_0 x Q8_1 Tensor Core MMA PoC (sm_120+ Blackwell)
//   y[n_rows, 8] = W[n_rows, K] @ X[K, 8]
//   W: Q8_0 量化 [n_rows, n_blocks, 34]
//   X: 8 个独立 x 向量，每个已量化为 Q8_1 并预变换为 block_q8_1_mmq
//      连续存储为 [8, n_mmq_blocks, 144] bytes
//   使用 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
//   每个 block 1 warp (32 threads)，处理 16 行输出。
//   约束: n_rows % 16 == 0, n_blocks % 4 == 0 (=> K % 128 == 0)
// ============================================================

namespace {

/// 16x8 int tile, J 维度为 32-bit 元素个数 (8 int32 = 32 int8)
struct moe_tile_16_8_int {
    static constexpr int I = 16;
    static constexpr int J = 8;
    static constexpr int ne = I * J / 32; // 4
    int x[ne];
    __device__ __forceinline__ static int get_i(int l) {
        return ((l / 2) * 8) + (threadIdx.x / 4);
    }
    __device__ __forceinline__ static int get_j(int l) {
        return ((threadIdx.x % 4) * 2) + (l % 2);
    }
};

/// 8x8 int tile, 用于 MMA B 操作数 (K x N, column-major)
struct moe_tile_8_8_int {
    static constexpr int I = 8;
    static constexpr int J = 8;
    static constexpr int ne = I * J / 32; // 2
    int x[ne];
    __device__ __forceinline__ static int get_i(int l) {
        return threadIdx.x / 4;
    }
    __device__ __forceinline__ static int get_j(int l) {
        return (l * 4) + (threadIdx.x % 4);
    }
};

__device__ __forceinline__ void moe_mma_m16n8k32(moe_tile_16_8_int& D, const moe_tile_16_8_int& A, const moe_tile_8_8_int& B) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B.x[0]), "r"(B.x[1]));
#else
    (void)D; (void)A; (void)B;
#endif
}

} // namespace

__global__ void moe_cuda_dot_q8_0_q8_1_mma_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_mmq,
    float* __restrict__ y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    const int row_base = blockIdx.x * 16;
    if (row_base >= n_rows) return;

    // 共享内存缓冲 16 行 × 8 int32 (32 K values)，供 ldmatrix 读取 A 操作数。
    // ldmatrix 需要 16B 对齐的行首指针；int[16*8] 数组天然 4B 对齐且每行起始于 4B 边界。
    __shared__ int smem_A[16 * 8];

    const int n_col_tiles = (n_cols + 7) / 8;

    for (int col_tile = 0; col_tile < n_col_tiles; ++col_tile) {
        const int col_base = col_tile * 8;
        if (col_base >= n_cols) break;

        float sum[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < n_blocks * 32; k0 += 32) {
            const int q8_block = k0 / 32;

            // ---- 将 16 行 Q8_0 量化值拷贝到共享内存 (ldmatrix 要求的行主序 8 int32/行) ----
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = threadIdx.x * 4 + l;
                const int r   = idx / 8;
                const int c   = idx % 8;
                if (r < 16) {
                    const int w_row = row_base + r;
                    const size_t byte_offset = (size_t)w_row * n_blocks * QK8_0_BLOCK_BYTES
                                             + (size_t)q8_block * QK8_0_BLOCK_BYTES
                                             + 2 + c * sizeof(int);
                    memcpy(&smem_A[r * 8 + c], weight + byte_offset, sizeof(int));
                }
            }
            __syncthreads();

            // ---- ldmatrix 加载 A tile ----
            // ldmatrix.sync.aligned.m8n8.x4.b16 期望 smem 指针：
            //   row = lane % 16, col_start = (lane / 16) * 4 (int32 偏移)
            moe_tile_16_8_int A;
            {
                const int* smem_ptr = smem_A + (threadIdx.x % 16) * 8 + (threadIdx.x / 16) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
                    : "l"(smem_ptr));
            }

            // ---- Load B tile from block_q8_1_mmq x ----
            // tile<8,8,int> 在 load_generic 语义下：get_i 为 N 维列号，get_j 为 K 维 int32 组。
            // B 操作数为 column-major [K, N]，每个列连续存放 32 个 int8 / 8 个 int32 + scale。
            moe_tile_8_8_int B;
            #pragma unroll
            for (int l = 0; l < B.ne; ++l) {
                const int local_col = B.get_i(l); // 0..7, tile 内列偏移
                const int col       = col_base + local_col;
                const int k_group   = B.get_j(l); // 0..7, K-block 内 int32 索引 (K 维)
                if (col < n_cols) {
                    const int mmq_block = k0 / 128;
                    const int offset_in_mmq = (k0 % 128) / 4; // 0, 8, 16, 24
                    const size_t byte_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + 16 + (offset_in_mmq + k_group) * sizeof(int);
                    memcpy(&B.x[l], x_mmq + byte_offset, sizeof(int));
                } else {
                    B.x[l] = 0;
                }
            }

            // ---- MMA accumulate int32 ----
            moe_tile_16_8_int C;
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) C.x[l] = 0;
            moe_mma_m16n8k32(C, A, B);

            // ---- Scale int32 result and accumulate to float ----
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) {
                const int r = C.get_i(l);
                const int local_c = C.get_j(l); // 0..7, tile 内列偏移
                const int c = col_base + local_c;
                if (c >= n_cols) continue;

                const int w_row = row_base + r;
                const int q8_block = k0 / 32;

                const size_t w_scale_offset = (size_t)w_row * n_blocks * QK8_0_BLOCK_BYTES
                                            + (size_t)q8_block * QK8_0_BLOCK_BYTES;
                const float dW = __half2float(*(__half*)(weight + w_scale_offset));

                const int mmq_block = k0 / 128;
                const int inner = (k0 % 128) / 32; // 0..3, 对应 mmq block 内哪个 Q8_1 block
                const size_t x_scale_offset = (size_t)c * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + inner * sizeof(half2);
                const half2 ds = *(half2*)(x_mmq + x_scale_offset);
                const float dX = __half2float(__low2half(ds)); // scale 在 half2.x

                sum[l] += (float)C.x[l] * dW * dX;
            }
        }

        // ---- Write output y[n_rows, n_cols] (transpose_output=false)
        //      或 y[n_cols, n_rows] (transpose_output=true) ----
        #pragma unroll
        for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
            const int r = moe_tile_16_8_int::get_i(l);
            const int local_c = moe_tile_16_8_int::get_j(l);
            const int c = col_base + local_c;
            const int w_row = row_base + r;
            if (w_row < n_rows && c < n_cols) {
                if (transpose_output) {
                    y[c * n_rows + w_row] = sum[l];
                } else {
                    y[w_row * n_cols + c] = sum[l];
                }
            }
        }
    }
}

/// Q8_0 x Q8_1 MMA wrapper
/// weight: Q8_0 [n_rows, n_blocks, 34]
/// x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks / 4
/// y:      [n_rows, n_cols] f32 (row-major) when transpose_output=false,
///         [n_cols, n_rows] f32 (row-major) when transpose_output=true.
/// 约束: n_rows % 16 == 0, n_blocks % 4 == 0, n_cols > 0
int moe_cuda_dot_q8_0_q8_1_mma(
    const void* weight,
    const unsigned char* x_mmq,
    float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    if (n_rows % 16 != 0) return -1;
    if (n_blocks % 4 != 0) return -1;
    if (n_mmq_blocks != n_blocks / 4) return -1;
    if (n_rows <= 0 || n_blocks <= 0 || n_cols <= 0) return 0;

    const int grid = n_rows / 16;
    moe_cuda_dot_q8_0_q8_1_mma_kernel<<<grid, 32, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_mmq, y, n_rows, n_cols, n_blocks, n_mmq_blocks,
        transpose_output);
    return cudaGetLastError();
}

// ============================================================
// Q4_K × Q8_1 MMA (Tensor Core)
//   weight: Q4_K [n_rows, n_blocks, 144]
//   x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks * 2
//   y:      [n_rows, n_cols] f32 (row-major) when transpose_output=false,
//           [n_cols, n_rows] f32 (row-major) when transpose_output=true.
//   约束: n_rows % 16 == 0, n_cols > 0
// ============================================================

__global__ void moe_cuda_dot_q4k_q8_1_mma_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_mmq,
    float* __restrict__ y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    const int row_base = blockIdx.x * 16;
    if (row_base >= n_rows) return;

    // 共享内存缓冲 16 行 × 8 int32 (32 K values)，供 ldmatrix 读取 A 操作数。
    __shared__ int smem_A[16 * 8];

    const int n_col_tiles = (n_cols + 7) / 8;

    for (int col_tile = 0; col_tile < n_col_tiles; ++col_tile) {
        const int col_base = col_tile * 8;
        if (col_base >= n_cols) break;

        float sum[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

        // Q4_K 每 block 256 个值；mma 每次处理 K=32，故每 block 需 8 次迭代。
        for (int k0 = 0; k0 < n_blocks * 256; k0 += 32) {
            const int q4_k_block = k0 / 256;
            const int group_in_block = (k0 % 256) / 32;  // 0..7

            // ---- 将 16 行 Q4_K 量化值解包到共享内存 (ldmatrix 行主序 8 int32/行) ----
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = threadIdx.x * 4 + l;
                const int r   = idx / 8;
                const int c   = idx % 8;
                if (r < 16) {
                    const int w_row = row_base + r;
                    const size_t block_offset = (size_t)w_row * n_blocks * QK4_K_BLOCK_BYTES
                                              + (size_t)q4_k_block * QK4_K_BLOCK_BYTES;
                    const unsigned char* block = weight + block_offset;
                    // qs 布局: group 0/1 用 qs[0..31] 低/高 nibble, group 2/3 用 qs[32..63], ...
                    const int qs_offset = (group_in_block / 2) * 32 + c * 4;
                    const int qs_int = *(const int*)(block + 16 + qs_offset);
                    const int v = ((group_in_block & 1) == 0)
                        ? (qs_int & 0x0F0F0F0F)
                        : ((qs_int >> 4) & 0x0F0F0F0F);
                    smem_A[r * 8 + c] = v;
                }
            }
            __syncthreads();

            // ---- ldmatrix 加载 A tile ----
            moe_tile_16_8_int A;
            {
                const int* smem_ptr = smem_A + (threadIdx.x % 16) * 8 + (threadIdx.x / 16) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
                    : "l"(smem_ptr));
            }

            // ---- Load B tile from block_q8_1_mmq x ----
            moe_tile_8_8_int B;
            #pragma unroll
            for (int l = 0; l < B.ne; ++l) {
                const int local_col = B.get_i(l);
                const int col       = col_base + local_col;
                const int k_group   = B.get_j(l);
                if (col < n_cols) {
                    const int mmq_block = k0 / 128;
                    const int offset_in_mmq = (k0 % 128) / 4;
                    const size_t byte_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + 16 + (offset_in_mmq + k_group) * sizeof(int);
                    memcpy(&B.x[l], x_mmq + byte_offset, sizeof(int));
                } else {
                    B.x[l] = 0;
                }
            }

            // ---- MMA accumulate int32 ----
            moe_tile_16_8_int C;
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) C.x[l] = 0;
            moe_mma_m16n8k32(C, A, B);

            // ---- Scale int32 result and accumulate to float ----
            // Q4_K dot = d * sc * dX * sum(q4*q8) - dmin * m * sX
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) {
                const int r = C.get_i(l);
                const int local_c = C.get_j(l);
                const int col = col_base + local_c;
                if (col >= n_cols) continue;

                const int w_row = row_base + r;
                const size_t block_offset = (size_t)w_row * n_blocks * QK4_K_BLOCK_BYTES
                                          + (size_t)q4_k_block * QK4_K_BLOCK_BYTES;
                const unsigned char* block = weight + block_offset;
                const float dW = __half2float(*(__half*)block);
                const float dminW = __half2float(*(__half*)(block + 2));
                unsigned char sc, m;
                get_scale_min_k4(group_in_block, block + 4, sc, m);

                const int mmq_block = k0 / 128;
                const int inner = (k0 % 128) / 32;
                const size_t x_scale_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + inner * sizeof(half2);
                const half2 ds = *(half2*)(x_mmq + x_scale_offset);
                const float dX = __half2float(__low2half(ds));
                const float sX = __half2float(__high2half(ds));

                sum[l] += (float)C.x[l] * dW * (float)sc * dX - dminW * (float)m * sX;
            }
        }

        // ---- Write output y[n_rows, n_cols] or y[n_cols, n_rows] ----
        #pragma unroll
        for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
            const int r = moe_tile_16_8_int::get_i(l);
            const int local_c = moe_tile_16_8_int::get_j(l);
            const int col = col_base + local_c;
            const int w_row = row_base + r;
            if (w_row < n_rows && col < n_cols) {
                if (transpose_output) {
                    y[col * n_rows + w_row] = sum[l];
                } else {
                    y[w_row * n_cols + col] = sum[l];
                }
            }
        }
    }
}

/// Q4_K × Q8_1 MMA wrapper
/// weight: Q4_K [n_rows, n_blocks, 144]
/// x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks * 2
/// y:      [n_rows, n_cols] f32 (row-major) when transpose_output=false,
///         [n_cols, n_rows] f32 (row-major) when transpose_output=true.
/// 约束: n_rows % 16 == 0, n_cols > 0
int moe_cuda_dot_q4k_q8_1_mma(
    const void* weight,
    const unsigned char* x_mmq,
    float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    if (n_rows % 16 != 0) return -1;
    if (n_mmq_blocks != n_blocks * 2) return -1;
    if (n_rows <= 0 || n_blocks <= 0 || n_cols <= 0) return 0;

    const int grid = n_rows / 16;
    moe_cuda_dot_q4k_q8_1_mma_kernel<<<grid, 32, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_mmq, y, n_rows, n_cols, n_blocks, n_mmq_blocks,
        transpose_output);
    return cudaGetLastError();
}

/// Q5_K × Q8_1 Tensor Core MMA kernel (sm_80+).
/// 将 Q5_K 5-bit 量化值解包为 8-bit (0..31) 后送入 mma.sync.aligned.m16n8k32。
/// 缩放公式与 Q4_K 相同: dot = d * sc * sum(q5*q8) - dmin * m * sum(q8).
__global__ void moe_cuda_dot_q5k_q8_1_mma_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_mmq,
    float* __restrict__ y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    const int row_base = blockIdx.x * 16;
    if (row_base >= n_rows) return;

    // 共享内存缓冲 16 行 × 8 int32 (32 K values)
    __shared__ int smem_A[16 * 8];

    const int n_col_tiles = (n_cols + 7) / 8;

    for (int col_tile = 0; col_tile < n_col_tiles; ++col_tile) {
        const int col_base = col_tile * 8;
        if (col_base >= n_cols) break;

        float sum[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

        // Q5_K 每 block 256 个值；mma K=32，每 block 8 次迭代。
        for (int k0 = 0; k0 < n_blocks * 256; k0 += 32) {
            const int q5_k_block = k0 / 256;
            const int group_in_block = (k0 % 256) / 32;  // 0..7
            const int group_pair = group_in_block / 2;   // 0..3
            const int is_high = group_in_block & 1;
            // qh 32 字节被 4 组 × 2 子块共享：bit = group_pair*2 + is_high
            const unsigned char qh_mask = 1u << (2 * group_pair + is_high);

            // 解包 16 行 Q5_K 量化值到共享内存
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = threadIdx.x * 4 + l;
                const int r   = idx / 8;
                const int c   = idx % 8;
                if (r < 16) {
                    const int w_row = row_base + r;
                    const size_t block_offset = (size_t)w_row * n_blocks * QK5_K_BLOCK_BYTES
                                              + (size_t)q5_k_block * QK5_K_BLOCK_BYTES;
                    const unsigned char* block = weight + block_offset;
                    // Q5_K layout: d(2B)+dmin(2B)+scales(12B) at offset 0..15,
                    // qh(32B) at offset 16, qs(128B) at offset 48.
                    const unsigned char* qh = block + 16;
                    const unsigned char* qs = block + 48;
                    const int qs_offset = group_pair * 32 + c * 4;
                    const int qh_offset = c * 4;
                    int v = 0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const unsigned char qlo = (qs[qs_offset + j] >> (is_high * 4)) & 0x0F;
                        const unsigned char qhi = (qh[qh_offset + j] & qh_mask) ? 16 : 0;
                        v |= (int)(qlo | qhi) << (8 * j);
                    }
                    smem_A[r * 8 + c] = v;
                }
            }
            __syncthreads();

            // ldmatrix 加载 A tile
            moe_tile_16_8_int A;
            {
                const int* smem_ptr = smem_A + (threadIdx.x % 16) * 8 + (threadIdx.x / 16) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
                    : "l"(smem_ptr));
            }

            // Load B tile from block_q8_1_mmq x
            moe_tile_8_8_int B;
            #pragma unroll
            for (int l = 0; l < B.ne; ++l) {
                const int local_col = B.get_i(l);
                const int col       = col_base + local_col;
                const int k_group   = B.get_j(l);
                if (col < n_cols) {
                    const int mmq_block = k0 / 128;
                    const int offset_in_mmq = (k0 % 128) / 4;
                    const size_t byte_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + 16 + (offset_in_mmq + k_group) * sizeof(int);
                    memcpy(&B.x[l], x_mmq + byte_offset, sizeof(int));
                } else {
                    B.x[l] = 0;
                }
            }

            // MMA accumulate int32
            moe_tile_16_8_int C;
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) C.x[l] = 0;
            moe_mma_m16n8k32(C, A, B);

            // Scale int32 result and accumulate to float
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) {
                const int r = C.get_i(l);
                const int local_c = C.get_j(l);
                const int col = col_base + local_c;
                if (col >= n_cols) continue;

                const int w_row = row_base + r;
                const size_t block_offset = (size_t)w_row * n_blocks * QK5_K_BLOCK_BYTES
                                          + (size_t)q5_k_block * QK5_K_BLOCK_BYTES;
                const unsigned char* block = weight + block_offset;
                const float dW = __half2float(*(__half*)block);
                const float dminW = __half2float(*(__half*)(block + 2));
                unsigned char sc, m;
                get_scale_min_k4(group_in_block, block + 4, sc, m);

                const int mmq_block = k0 / 128;
                const int inner = (k0 % 128) / 32;
                const size_t x_scale_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + inner * sizeof(half2);
                const half2 ds = *(half2*)(x_mmq + x_scale_offset);
                const float dX = __half2float(__low2half(ds));
                const float sX = __half2float(__high2half(ds));

                sum[l] += (float)C.x[l] * dW * (float)sc * dX - dminW * (float)m * sX;
            }
        }

        // Write output
        #pragma unroll
        for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
            const int r = moe_tile_16_8_int::get_i(l);
            const int local_c = moe_tile_16_8_int::get_j(l);
            const int col = col_base + local_c;
            const int w_row = row_base + r;
            if (w_row < n_rows && col < n_cols) {
                if (transpose_output) {
                    y[col * n_rows + w_row] = sum[l];
                } else {
                    y[w_row * n_cols + col] = sum[l];
                }
            }
        }
    }
}

/// Q5_K × Q8_1 MMA wrapper
int moe_cuda_dot_q5k_q8_1_mma(
    const void* weight,
    const unsigned char* x_mmq,
    float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    if (n_rows % 16 != 0) return -1;
    if (n_mmq_blocks != n_blocks * 2) return -1;
    if (n_rows <= 0 || n_blocks <= 0 || n_cols <= 0) return 0;

    const int grid = n_rows / 16;
    moe_cuda_dot_q5k_q8_1_mma_kernel<<<grid, 32, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_mmq, y, n_rows, n_cols, n_blocks, n_mmq_blocks,
        transpose_output);
    return cudaGetLastError();
}

/// SiLU + element-wise multiply (in-place)
int moe_cuda_silu_mul_inplace(float* gate, const float* up, int n)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    moe_cuda_silu_mul_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(gate, up, n);
    return cudaGetLastError();
}

// ============================================================
// Sigmoid kernel (GPU)
// ============================================================

__global__ void moe_cuda_sigmoid_kernel(float* __restrict__ x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = 1.0f / (1.0f + expf(-x[i]));
    }
}

// ============================================================
// MoE route + top-k selection (GPU)
//   probs: [n_expert] sigmoid probabilities (input, on GPU)
//   exp_probs_b: [n_expert] optional bias (nullptr if not used)
//   indices_out: [top_k] selected expert indices (output)
//   weights_out: [top_k] normalized weights (output)
//   使用单个 block 处理小 n_expert (64)，避免 CPU 同步。
// ============================================================

__global__ void moe_cuda_route_topk_kernel(
    const float* __restrict__ probs,
    const float* __restrict__ exp_probs_b,
    int* __restrict__ indices_out,
    float* __restrict__ weights_out,
    int n_expert, int top_k, float w_scale)
{
    extern __shared__ float smem[];
    float* scores = smem;                  // [n_expert]
    int* selected = (int*)(smem + n_expert); // [top_k]

    int tid = threadIdx.x;

    // 并行计算 selection score = probs + exp_probs_b (if present)
    for (int i = tid; i < n_expert; i += blockDim.x) {
        float s = probs[i];
        if (exp_probs_b != nullptr) {
            s += exp_probs_b[i];
        }
        scores[i] = s;
    }
    __syncthreads();

    // top-k 选择：数据量小，由 thread 0 顺序完成
    if (tid == 0) {
        for (int k = 0; k < top_k; k++) {
            int best_idx = 0;
            float best_score = scores[0];
            for (int i = 1; i < n_expert; i++) {
                if (scores[i] > best_score) {
                    best_score = scores[i];
                    best_idx = i;
                }
            }
            selected[k] = best_idx;
            scores[best_idx] = -FLT_MAX;  // 标记为已选
        }

        float sum_w = 0.0f;
        for (int k = 0; k < top_k; k++) {
            sum_w += probs[selected[k]];
        }
        // 与 CPU 路径一致的最小和
        const float min_sum = 6.103515625e-5f;
        if (sum_w < min_sum) sum_w = min_sum;

        for (int k = 0; k < top_k; k++) {
            int idx = selected[k];
            indices_out[k] = idx;
            weights_out[k] = probs[idx] / sum_w * w_scale;
        }
    }
}

// ============================================================
// 融合 MoE 路由 kernel: sigmoid + top-k + weight_normalization
// 对标 llama.cpp topk_moe_cuda：单 warp 完成全部操作，消除
// sigmoid、route_topk、weight_norm 三个独立 kernel。
//
// logits: [n_expert] 原始路由 logits（GPU，in-place 覆盖）
// exp_probs_b: [n_expert] 可选 bias（nullptr 表示不使用）
// indices_out: [top_k] 选中专家索引（GPU 输出）
// weights_out: [top_k] 归一化权重（GPU 输出）
// n_expert: 专家总数 (通常 64)
// top_k: 激活专家数 (通常 6)
// w_scale: 权重缩放因子
// use_norm: 是否对权重做归一化
// ============================================================

template<int N_EXPERT, bool HAS_BIAS, bool USE_NORM>
__launch_bounds__(32, 1)
__global__ void moe_cuda_fused_route_topk_kernel(
    float* __restrict__ logits,
    const float* __restrict__ exp_probs_b,
    int* __restrict__ indices_out,
    float* __restrict__ weights_out,
    int top_k, float w_scale)
{
    // 单 warp (32 threads) 处理一个 token 的路由
    // n_expert <= 256，每 thread 最多处理 8 个 expert
    constexpr int WARP_SZ = 32;
    constexpr int items_per_thread = (N_EXPERT + WARP_SZ - 1) / WARP_SZ;

    const int lane = threadIdx.x;

    // 1. 加载 logits 并计算 sigmoid
    float wt[items_per_thread];
    #pragma unroll
    for (int i = 0; i < items_per_thread; i++) {
        const int idx = lane + i * WARP_SZ;
        wt[i] = (idx < N_EXPERT) ? (1.0f / (1.0f + expf(-logits[idx]))) : -INFINITY;
    }

    // 2. 计算选择分数（sigmoid + bias）
    float sel[items_per_thread];
    #pragma unroll
    for (int i = 0; i < items_per_thread; i++) {
        const int idx = lane + i * WARP_SZ;
        if (HAS_BIAS) {
            sel[i] = (idx < N_EXPERT) ? wt[i] + exp_probs_b[idx] : -INFINITY;
        } else {
            sel[i] = wt[i];
        }
    }

    // 3. 迭代 top-k 选择 + 权重累加
    float output_weights[items_per_thread];
    float wt_sum = 0.0f;

    #pragma unroll
    for (int i = 0; i < items_per_thread; i++) {
        output_weights[i] = 0.0f;
    }

    for (int k = 0; k < top_k; k++) {
        // 找最大选择分数对应的 expert
        float max_sel = sel[0];
        int max_expert = lane;

        #pragma unroll
        for (int i = 1; i < items_per_thread; i++) {
            const int expert = lane + i * WARP_SZ;
            if (expert < N_EXPERT && sel[i] > max_sel) {
                max_sel = sel[i];
                max_expert = expert;
            }
        }

        // warp 级 argmax 归约
        #pragma unroll
        for (int mask = WARP_SZ / 2; mask > 0; mask >>= 1) {
            float other_sel = __shfl_xor_sync(0xFFFFFFFF, max_sel, mask);
            int other_expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask);
            if (other_sel > max_sel || (other_sel == max_sel && other_expert < max_expert)) {
                max_sel = other_sel;
                max_expert = other_expert;
            }
        }

        // 标记已选 expert（选择分数设为 -INF）
        if ((max_expert & (WARP_SZ - 1)) == lane) {
            sel[max_expert / WARP_SZ] = -INFINITY;
        }

        // 记录索引（由拥有 max_expert 的 thread 写入）
        if ((max_expert & (WARP_SZ - 1)) == lane) {
            indices_out[k] = max_expert;
        }

        // 提取选中 expert 的 sigmoid 输出 wt
        // 注意：与 CPU 路径一致，权重归一化只用 probs（无偏），不用 selection（sigmoid + bias）。
        // 拥有 max_expert 的 thread 在 wt[max_expert / WARP_SZ] 中保存其 sigmoid 输出。
        const int owner_lane = max_expert & (WARP_SZ - 1);
        const int owner_slot = max_expert / WARP_SZ;
        const float selected_wt = __shfl_sync(0xFFFFFFFF, wt[owner_slot], owner_lane);

        // 写入 output_weights[k/32]（thread lane == k&31 负责写）
        if ((k & (WARP_SZ - 1)) == lane) {
            output_weights[k / WARP_SZ] = selected_wt;
        }

        // wt_sum 累加：与 output_weights 写入同一 thread，避免 per-thread 状态不一致
        if ((k & (WARP_SZ - 1)) == lane) {
            if (USE_NORM) {
                wt_sum += selected_wt;
            }
        }
    }

    // 4. 权重归一化 + 缩放
    if (USE_NORM) {
        // warp reduce sum
        #pragma unroll
        for (int mask = WARP_SZ / 2; mask > 0; mask >>= 1) {
            wt_sum += __shfl_xor_sync(0xFFFFFFFF, wt_sum, mask);
        }
        wt_sum = fmaxf(wt_sum, 6.103515625e-5f); // 与 CPU 路径一致的最小和
        const float inv_sum = 1.0f / wt_sum;

        #pragma unroll
        for (int i = 0; i < items_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    #pragma unroll
    for (int i = 0; i < items_per_thread; i++) {
        const int idx = i * WARP_SZ + lane;
        if (idx < top_k) {
            weights_out[idx] = output_weights[i] * w_scale;
        }
    }
}

// ============================================================
// Element-wise accumulate: y[i] += alpha * x[i]
// ============================================================

__global__ void moe_cuda_axpy_kernel(
    const float* __restrict__ x, float* __restrict__ y, int n, float alpha)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] += alpha * x[i];
    }
}

// 批量 axpy: y[i] += sum_e(weights[e] * x[e * n + i])
// 融合 4 次 axpy 为 1 次 kernel, 每个 thread 累加所有专家
__global__ void moe_cuda_batched_axpy_kernel(
    const float* __restrict__ x, float* __restrict__ y,
    const float* __restrict__ weights, int n, int n_experts)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sum = 0.0f;
        for (int e = 0; e < n_experts; e++) {
            sum += weights[e] * x[(size_t)e * n + i];
        }
        y[i] += sum;
    }
}

// ============================================================
// Batch element-wise accumulate: y[b*n + i] += alpha * x[b*n + i]
// 用于 prefill 阶段批量 residual add。
// ============================================================

__global__ void moe_cuda_axpy_batch_kernel(
    const float* __restrict__ x, float* __restrict__ y,
    int n, float alpha, int batch)
{
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || i >= n) return;
    int idx = b * n + i;
    y[idx] += alpha * x[idx];
}

// ============================================================
// Batch SiLU * up: gate[b*n + i] = SiLU(gate[b*n + i]) * up[b*n + i]
// 用于 prefill 阶段批量 dense FFN activation。
// ============================================================

__global__ void moe_cuda_silu_mul_batch_kernel(
    float* __restrict__ gate, const float* __restrict__ up,
    int n, int batch)
{
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || i >= n) return;
    int idx = b * n + i;
    float g = gate[idx];
    gate[idx] = g * (1.0f / (1.0f + expf(-g))) * up[idx];
}

// ============================================================
// Element-wise add: dst[i] = a[i] + b[i]
// ============================================================

__global__ void moe_cuda_add_kernel(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = a[i] + b[i];
    }
}

// ============================================================
// Copy kernel: dst[i] = src[i]
// ============================================================

__global__ void moe_cuda_copy_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}

// Copy with dynamic destination byte offset (for CUDA Graph KV cache writes).
// dst_base is a fixed device pointer; dst_byte_offset is updated per replay.
__global__ void moe_cuda_copy_offset_kernel(
    const float* __restrict__ src, float* __restrict__ dst_base, int dst_byte_offset, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst_base[dst_byte_offset / 4 + i] = src[i];
    }
}

// ============================================================
// dequantize_row: 将量化权重的一行反量化为 f32（用于 GPU embedding lookup）
// 每个 block 处理一个量化块，每条线程处理一个元素
// ============================================================

/// Q4_K 反量化行内核：block_size=256, block_bytes=144
__global__ void moe_cuda_dequantize_q4k_kernel(
    const unsigned char* __restrict__ weight,  // 量化数据（单行起始）
    float* __restrict__ out,                    // [n_blocks * 256] 输出
    int n_blocks)
{
    int blk = blockIdx.x;
    int tid = threadIdx.x;  // 0..255
    if (blk >= n_blocks || tid >= 256) return;

    const unsigned char* block = weight + (size_t)blk * QK4_K_BLOCK_BYTES;
    float d = __half2float(*(__half*)block);
    float dmin = __half2float(*(__half*)(block + 2));
    const unsigned char* scales = block + 4;
    const unsigned char* qs = block + 16;

    int group = tid >> 5;   // tid / 32 → 0..7
    unsigned char sc, m;
    get_scale_min_k4(group, scales, sc, m);
    float d_sc = d * (float)sc;
    float dmin_m = dmin * (float)m;

    // Q4_K 打包映射（与 warp kernel 一致）
    int lane = tid >> 3;    // tid / 8
    int k = tid & 7;        // tid % 8
    int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
    bool low_nibble = ((group & 1) == 0);
    int q4 = low_nibble ? (qs[base_byte + k] & 0x0F) : (qs[base_byte + k] >> 4);

    out[blk * 256 + tid] = d_sc * (float)q4 - dmin_m;
}

/// Q5_K 反量化行内核：block_size=256, block_bytes=176
__global__ void moe_cuda_dequantize_q5k_kernel(
    const unsigned char* __restrict__ weight,
    float* __restrict__ out,
    int n_blocks)
{
    int blk = blockIdx.x;
    int tid = threadIdx.x;  // 0..255
    if (blk >= n_blocks || tid >= 256) return;

    const unsigned char* block = weight + (size_t)blk * QK5_K_BLOCK_BYTES;
    float d = __half2float(*(__half*)block);
    float dmin = __half2float(*(__half*)(block + 2));
    const unsigned char* scales = block + 4;
    const unsigned char* qs = block + 16;    // 128 bytes (4-bit)
    const unsigned char* qh = block + 16 + 128; // 32 bytes (1-bit)

    int group = tid >> 5;   // 0..7
    unsigned char sc, m;
    get_scale_min_k4(group, scales, sc, m);
    float d_sc = d * (float)sc;
    float dmin_m = dmin * (float)m;

    int lane = tid >> 3;
    int k = tid & 7;
    int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
    bool low_nibble = ((group & 1) == 0);
    int q4 = low_nibble ? (qs[base_byte + k] & 0x0F) : (qs[base_byte + k] >> 4);
    int q5 = (qh[tid] >> (tid & 7)) & 1;  // Q5_K: qh 是 32 字节, 每位对应一个元素

    out[blk * 256 + tid] = d_sc * (float)(q4 + (q5 << 4)) - dmin_m;
}

/// Q6_K 反量化行内核：block_size=256, block_bytes=210
__global__ void moe_cuda_dequantize_q6k_kernel(
    const unsigned char* __restrict__ weight,
    float* __restrict__ out,
    int n_blocks)
{
    int blk = blockIdx.x;
    int tid = threadIdx.x;  // 0..255
    if (blk >= n_blocks || tid >= 256) return;

    const unsigned char* block = weight + (size_t)blk * QK6_K_BLOCK_BYTES;
    const unsigned char* ql_p_base = block;                          // 128B
    const unsigned char* qh_p_base = block + QK_K / 2;               // 64B
    const signed char* sc_p = (const signed char*)(block + QK_K / 2 + QK_K / 4);  // 16B
    float d = __half2float(*(__half*)(block + QK_K / 2 + QK_K / 4 + QK_K / 16));

    // Q6_K 元素映射（与 warp kernel 一致）
    int lane = tid >> 3;              // tid / 8
    int k = tid & 7;                  // tid % 8
    int n = lane >> 4;               // lane / 16 (0 or 1)
    int q_idx = (lane & 0xF) >> 2;   // (lane % 16) / 4 (0-3)
    int l_start = (lane & 3) * 8;    // (lane % 4) * 8
    int is = ((lane & 3) >= 2) ? 1 : 0;
    int scale_idx = n * 8 + q_idx * 2 + is;

    int ql_offset = n * 64 + l_start + ((q_idx & 1) ? 32 : 0);
    int qh_offset = n * 32 + l_start;
    int qh_shift = q_idx * 2;

    float sc = (float)sc_p[scale_idx];
    float d_sc = d * sc;

    bool is_low = (q_idx == 0 || q_idx == 1);
    int q6 = is_low ? (ql_p_base[ql_offset + k] & 0x0F) : (ql_p_base[ql_offset + k] >> 4);
    q6 |= ((qh_p_base[qh_offset + k] >> qh_shift) & 3) << 4;
    q6 -= 32;

    out[blk * 256 + tid] = d_sc * (float)q6;
}

/// Q8_0 反量化行内核：block_size=32, block_bytes=34
__global__ void moe_cuda_dequantize_q8_0_kernel(
    const unsigned char* __restrict__ weight,
    float* __restrict__ out,
    int n_blocks)
{
    int blk = blockIdx.x;
    int tid = threadIdx.x;  // 0..31
    if (blk >= n_blocks || tid >= 32) return;

    const unsigned char* block = weight + (size_t)blk * QK8_0_BLOCK_BYTES;
    float d = __half2float(*(__half*)block);
    const signed char* qs = (const signed char*)(block + 2);

    out[blk * 32 + tid] = d * (float)qs[tid];
}

// ============================================================
// FFI 入口函数（新增 nosync 版本）
// ============================================================

int moe_cuda_rms_norm_nosync(float* x, const float* w, int n, float eps)
{
    int threads = 256;
    int smem_bytes = threads * sizeof(float);
    moe_cuda_rms_norm_kernel<<<1, threads, smem_bytes, g_moe_cuda_stream>>>(x, w, n, eps);
    return cudaGetLastError();
}

// ============================================================
// P5: 融合 add + rmsnorm kernel
//   res[i] = res[i] + a[i]
//   h[i]   = (res[i] / rms) * w[i], rms = sqrt(sum(res^2)/n + eps)
//   单 kernel 完成 3 步 (axpy + copy + rmsnorm), 减少 layer 内 launch 数。
//   假设: n <= blockDim.x 时, 用单 block + smem 归约 (n=2048, block=256)。
// ============================================================
__global__ void moe_cuda_add_rmsnorm_kernel(
    const float* __restrict__ a,
    const float* __restrict__ w,
    float* __restrict__ res,
    float* __restrict__ h,
    int n,
    float eps)
{
    int tid = threadIdx.x;

    // Pass 1: res[i] += a[i], 累加 sum_sq
    float sum_sq = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = res[i] + a[i];
        res[i] = v;
        sum_sq += v * v;
    }

    // Shared memory reduce (跨 warp 正确性)
    extern __shared__ float smem[];
    smem[tid] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    float rms = sqrtf(smem[0] / n + eps);

    // Pass 2: h[i] = (res[i] / rms) * w[i]
    for (int i = tid; i < n; i += blockDim.x) {
        h[i] = (res[i] / rms) * w[i];
    }
}

/// 融合 add_rmsnorm: 单 kernel 完成 res += a; h = rmsnorm(res, w)
/// 适用于 decoder layer 中 attention-out + residual -> ffn-norm 路径。
int moe_cuda_add_rmsnorm_nosync(
    const float* a, const float* w,
    float* res, float* h, int n, float eps)
{
    int threads = 256;
    int smem_bytes = threads * sizeof(float);
    moe_cuda_add_rmsnorm_kernel<<<1, threads, smem_bytes, g_moe_cuda_stream>>>(
        a, w, res, h, n, eps);
    return cudaGetLastError();
}

// ============================================================
// P5: 融合 copy + rmsnorm kernel (decoder layer 起始点)
//   h[i] = (x[i] / rms) * w[i], rms = sqrt(sum(x^2)/n + eps)
//   等价于 copy(x → h) + rmsnorm(h, w) 两次 launch 合并为单次。
//   不修改 x (residual 保持原值给下一层 add 用)。
// ============================================================
__global__ void moe_cuda_copy_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ h,
    int n,
    float eps)
{
    int tid = threadIdx.x;

    // Pass 1: 读 x, 累加 sum_sq (不写 h, 等归约完成后再写)
    float sum_sq = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }

    extern __shared__ float smem[];
    smem[tid] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    float rms = sqrtf(smem[0] / n + eps);

    // Pass 2: h[i] = (x[i] / rms) * w[i]
    for (int i = tid; i < n; i += blockDim.x) {
        h[i] = (x[i] / rms) * w[i];
    }
}

/// 融合 copy_rmsnorm: h = rmsnorm(x, w), 不修改 x
int moe_cuda_copy_rmsnorm_nosync(
    const float* x, const float* w,
    float* h, int n, float eps)
{
    int threads = 256;
    int smem_bytes = threads * sizeof(float);
    moe_cuda_copy_rmsnorm_kernel<<<1, threads, smem_bytes, g_moe_cuda_stream>>>(
        x, w, h, n, eps);
    return cudaGetLastError();
}

/// dequantize_row: 将量化权重的指定行反量化为 f32（用于 GPU embedding lookup）。
/// weight: 2D 量化权重 [n_rows, n_blocks, block_bytes] 的设备指针
/// row_idx: 要反量化的行索引（token_id）
/// out: 输出 f32 缓冲区 [n_blocks * block_size]
/// dtype: 0=Q4K, 1=Q5K, 2=Q6K, 3=Q8_0
int moe_cuda_dequantize_row_nosync(
    const void* weight, int row_idx, float* out,
    int n_blocks, int n_rows, int dtype)
{
    if (n_blocks <= 0 || row_idx < 0 || row_idx >= n_rows) return -1;

    const unsigned char* row_ptr = (const unsigned char*)weight
        + (size_t)row_idx * n_blocks * (
            dtype == 0 ? QK4_K_BLOCK_BYTES :
            dtype == 1 ? QK5_K_BLOCK_BYTES :
            dtype == 2 ? QK6_K_BLOCK_BYTES :
            dtype == 3 ? QK8_0_BLOCK_BYTES : 0
        );

    switch (dtype) {
        case 0: // Q4_K
            moe_cuda_dequantize_q4k_kernel<<<n_blocks, 256, 0, g_moe_cuda_stream>>>(
                row_ptr, out, n_blocks);
            break;
        case 1: // Q5_K
            moe_cuda_dequantize_q5k_kernel<<<n_blocks, 256, 0, g_moe_cuda_stream>>>(
                row_ptr, out, n_blocks);
            break;
        case 2: // Q6_K
            moe_cuda_dequantize_q6k_kernel<<<n_blocks, 256, 0, g_moe_cuda_stream>>>(
                row_ptr, out, n_blocks);
            break;
        case 3: // Q8_0
            moe_cuda_dequantize_q8_0_kernel<<<n_blocks, 32, 0, g_moe_cuda_stream>>>(
                row_ptr, out, n_blocks);
            break;
        default:
            return -2;
    }
    return cudaGetLastError();
}

// ============================================================
// 批量反量化内核：支持 Q4_K / Q5_K / Q6_K (均为 256 元素/块)
// 输入: weight (GPU), row_indices[batch] (GPU), 输出: out[batch, n_blocks*256] (GPU)
// Grid: (batch * n_blocks), Block: 256
// 每个 block 处理一个量化块 (256 元素), blockIdx.x 编码 batch_idx 和 blk
// ============================================================

__global__ void moe_cuda_dequantize_batch_kernel(
    const unsigned char* __restrict__ weight,
    const int* __restrict__ row_indices,
    float* __restrict__ out,
    int n_blocks, int n_rows, int batch, int dtype)
{
    int total_blocks = batch * n_blocks;
    int blk_global = blockIdx.x;
    if (blk_global >= total_blocks) return;

    int batch_idx = blk_global / n_blocks;
    int blk = blk_global % n_blocks;
    int tid = threadIdx.x;
    if (tid >= 256) return;

    int row_idx = row_indices[batch_idx];
    if (row_idx < 0 || row_idx >= n_rows) return;

    // 按 dtype 计算块大小
    int block_bytes = (dtype == 0) ? QK4_K_BLOCK_BYTES
                    : (dtype == 1) ? QK5_K_BLOCK_BYTES
                    : (dtype == 2) ? QK6_K_BLOCK_BYTES
                    : 0;
    if (block_bytes == 0) return;

    const unsigned char* row_ptr = weight + (size_t)row_idx * n_blocks * block_bytes;
    const unsigned char* block = row_ptr + (size_t)blk * block_bytes;
    float* out_row = out + (size_t)batch_idx * n_blocks * 256;

    if (dtype == 0) {
        // Q4_K: d(f16,2B) + dmin(f16,2B) + scales(12B) + qs(128B) = 144B
        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));
        const unsigned char* scales = block + 4;
        const unsigned char* qs = block + 16;

        int group = tid >> 5;
        unsigned char sc, m;
        get_scale_min_k4(group, scales, sc, m);
        float d_sc = d * (float)sc;
        float dmin_m = dmin * (float)m;

        int lane = tid >> 3;
        int k = tid & 7;
        int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
        bool low_nibble = ((group & 1) == 0);
        int q4 = low_nibble ? (qs[base_byte + k] & 0x0F) : (qs[base_byte + k] >> 4);
        out_row[blk * 256 + tid] = d_sc * (float)q4 - dmin_m;
    } else if (dtype == 1) {
        // Q5_K: d(f16,2B) + dmin(f16,2B) + scales(12B) + qh(32B) + qs(128B) = 176B
        // qh 为 32 字节 = 256 位，每位对应一个元素的第 5 位
        float d = __half2float(*(__half*)block);
        float dmin = __half2float(*(__half*)(block + 2));
        const unsigned char* scales = block + 4;
        const unsigned char* qh = block + 16;
        const unsigned char* qs = block + 16 + 32;

        int group = tid >> 5;
        unsigned char sc, m;
        get_scale_min_k4(group, scales, sc, m);
        float d_sc = d * (float)sc;
        float dmin_m = dmin * (float)m;

        int lane = tid >> 3;
        int k = tid & 7;
        int base_byte = (lane >> 3) * 32 + (lane & 3) * 8;
        bool low_nibble = ((group & 1) == 0);
        int q5 = low_nibble ? (qs[base_byte + k] & 0x0F) : (qs[base_byte + k] >> 4);
        // qh 字节索引 = tid % 32, 位偏移 = tid / 32 (= group, 0..7)
        if (qh[tid & 31] & (1u << group)) q5 += 16;
        out_row[blk * 256 + tid] = d_sc * (float)q5 - dmin_m;
    } else if (dtype == 2) {
        // Q6_K: ql(128B) + qh(64B) + scales(16B) + d(2B) = 210B
        const unsigned char* ql_p_base = block;
        const unsigned char* qh_p_base = block + QK_K / 2;
        const signed char* sc_p = (const signed char*)(block + QK_K / 2 + QK_K / 4);
        float d = __half2float(*(__half*)(block + QK_K / 2 + QK_K / 4 + QK_K / 16));

        int lane = tid >> 3;
        int k = tid & 7;
        int n = lane >> 4;
        int q_idx = (lane & 0xF) >> 2;
        int l_start = (lane & 3) * 8;
        int is = ((lane & 3) >= 2) ? 1 : 0;
        int scale_idx = n * 8 + q_idx * 2 + is;

        int ql_offset = n * 64 + l_start + ((q_idx & 1) ? 32 : 0);
        int qh_offset = n * 32 + l_start;
        int qh_shift = q_idx * 2;

        float sc = (float)sc_p[scale_idx];
        float d_sc = d * sc;

        bool is_low = (q_idx == 0 || q_idx == 1);
        int q6 = is_low ? (ql_p_base[ql_offset + k] & 0x0F) : (ql_p_base[ql_offset + k] >> 4);
        q6 |= ((qh_p_base[qh_offset + k] >> qh_shift) & 3) << 4;
        q6 -= 32;
        out_row[blk * 256 + tid] = d_sc * (float)q6;
    }
}

/// 批量反量化 wrapper：从 device row_indices 批量反量化多行到 out
/// dtype: 0=Q4K, 1=Q5K, 2=Q6K (Q8_0 不支持，块大小不同)
int moe_cuda_dequantize_rows_batch_nosync(
    const void* weight, const int* row_indices,
    float* out, int batch, int n_blocks, int n_rows, int dtype)
{
    if (batch <= 0 || n_blocks <= 0) return 0;
    if (dtype < 0 || dtype > 2) return -2;  // 仅支持 Q4K/Q5K/Q6K

    int total_blocks = batch * n_blocks;
    moe_cuda_dequantize_batch_kernel<<<total_blocks, 256, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, row_indices, out,
        n_blocks, n_rows, batch, dtype);
    return cudaGetLastError();
}

/// Batch RMSNorm: x 为 [batch, n] 行主序连续存储, 每个 block 处理一行
int moe_cuda_rms_norm_nosync_batch(float* x, const float* w, int n, float eps, int batch)
{
    if (batch <= 0) return 0;
    int threads = 256;
    int smem_bytes = threads * sizeof(float);
    moe_cuda_rms_norm_kernel<<<batch, threads, smem_bytes, g_moe_cuda_stream>>>(x, w, n, eps);
    return cudaGetLastError();
}

/// Batch RMSNorm with row stride and offset：对每行的子段 [offset, offset+n) 做 RMSNorm。
int moe_cuda_rms_norm_nosync_batch_offset(
    float* x, const float* w, int n, int row_stride, int offset, float eps, int batch)
{
    if (batch <= 0 || n <= 0) return 0;
    int threads = 256;
    int smem_bytes = threads * sizeof(float);
    moe_cuda_rms_norm_batch_offset_kernel<<<batch, threads, smem_bytes, g_moe_cuda_stream>>>(
        x, w, n, row_stride, offset, eps);
    return cudaGetLastError();
}

int moe_cuda_rope_norm_nosync(float* x, float pos, int n, float freq_base)
{
    int threads = 256;
    int blocks = (n / 2 + threads - 1) / threads;
    moe_cuda_rope_norm_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(x, pos, n, freq_base);
    return cudaGetLastError();
}

// RoPE with byte offset: applies RoPE to x + byte_offset/4
int moe_cuda_rope_norm_nosync_offset(float* x, float pos, int n, float freq_base, int byte_offset)
{
    int threads = 256;
    int blocks = (n / 2 + threads - 1) / threads;
    moe_cuda_rope_norm_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(x + byte_offset / 4, pos, n, freq_base);
    cudaError_t err = cudaGetLastError();
    moe_cuda_graph_register_node(MOE_GRAPH_PARAM_POS, 1, 4);
    return err;
}

// 批量化 RoPE：对所有 head 的 rope 部分一次性应用 RoPE
int moe_cuda_rope_norm_nosync_multi_head(
    float* x, float pos, int n, float freq_base,
    int n_head, int head_dim_mla, int nope_dim)
{
    int threads = 256;
    int blocks = (n / 2 + threads - 1) / threads;
    dim3 grid(blocks, n_head);
    moe_cuda_rope_norm_multi_head_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        x, pos, n, freq_base, head_dim_mla, nope_dim);
    cudaError_t err = cudaGetLastError();
    moe_cuda_graph_register_node(MOE_GRAPH_PARAM_POS, 1, 6);
    return err;
}

/// Batch RoPE：x 为 [batch, row_stride]，每行从 offset 开始有 rope_dim 个元素需应用 RoPE
/// pos: [batch] 整数位置数组，必须在 device 上
int moe_cuda_rope_norm_nosync_batch(
    float* x, const int* pos, int rope_dim, float freq_base,
    int offset, int row_stride, int batch)
{
    if (batch <= 0 || rope_dim <= 0) return 0;
    int threads = 256;
    int blocks = (rope_dim / 2 + threads - 1) / threads;
    dim3 grid(blocks, batch);
    moe_cuda_rope_norm_batch_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        x, pos, rope_dim, freq_base, offset, row_stride);
    return cudaGetLastError();
}

// 组装 q_full：两步操作（save_rope + assemble），同一 stream 上顺序执行
int moe_cuda_assemble_q_full_nosync(
    float* q_buf,           // [n_head * q_dim] 输出（也包含 rope 输入）
    const float* absorbed,   // [n_head * kv_lora] k_b 吸收后的 q
    float* rope_temp,        // [n_head * rope_dim] 临时缓冲区
    int n_head, int q_dim, int head_dim_mla,
    int kv_lora, int nope_dim, int rope_dim)
{
    // Step 1: 保存 rope 部分到临时缓冲区
    int threads1 = ((rope_dim + 31) / 32) * 32;
    if (threads1 < 32) threads1 = 32;
    moe_cuda_save_rope_kernel<<<n_head, threads1, 0, g_moe_cuda_stream>>>(
        rope_temp, q_buf, head_dim_mla, nope_dim, rope_dim);

    // Step 2: 写入 absorbed 和 rope 到 q_buf（同一 stream，等 step 1 完成后执行）
    int threads2 = ((kv_lora + 31) / 32) * 32;
    if (threads2 < rope_dim) threads2 = ((rope_dim + 31) / 32) * 32;
    if (threads2 < 32) threads2 = 32;
    moe_cuda_assemble_q_full_kernel<<<n_head, threads2, 0, g_moe_cuda_stream>>>(
        q_buf, absorbed, rope_temp, q_dim, kv_lora, rope_dim);

    return cudaGetLastError();
}

// Batch 组装 q_full：两步操作（save_rope + assemble），同一 stream 上顺序执行。
// 不能用 in-place shared memory 方式，因为 kv_lora > nope_dim 时，
// head h 写入 absorbed 会覆盖 head h+1 的 rope 源（跨 block 数据竞争）。
int moe_cuda_assemble_q_full_nosync_batch(
    float* q_buf,           // [batch, n_head, q_dim]（输入包含 rope，输出 q_full）
    const float* absorbed,   // [batch, n_head, kv_lora]
    float* rope_temp,        // [batch, n_head, rope_dim] 临时缓冲区
    int n_head, int q_dim, int head_dim_mla,
    int kv_lora, int nope_dim, int rope_dim, int batch)
{
    if (batch <= 0) return 0;

    // Step 1: 保存所有 head 的 rope 到临时缓冲区
    int threads1 = ((rope_dim + 31) / 32) * 32;
    if (threads1 < 32) threads1 = 32;
    dim3 grid1(n_head, batch);
    moe_cuda_save_rope_batch_kernel<<<grid1, threads1, 0, g_moe_cuda_stream>>>(
        rope_temp, q_buf, head_dim_mla, nope_dim, rope_dim);

    // Step 2: 写入 absorbed 和 rope 到 q_buf（同一 stream，等 step 1 完成后执行）
    int threads2 = ((kv_lora + 31) / 32) * 32;
    if (threads2 < rope_dim) threads2 = ((rope_dim + 31) / 32) * 32;
    if (threads2 < 32) threads2 = 32;
    dim3 grid2(n_head, batch);
    moe_cuda_assemble_q_full_batch_kernel<<<grid2, threads2, 0, g_moe_cuda_stream>>>(
        q_buf, absorbed, rope_temp, q_dim, kv_lora, rope_dim);

    return cudaGetLastError();
}

int moe_cuda_softmax_nosync(float* x, int n)
{
    int threads = 256;
    int smem_bytes = threads * sizeof(float);
    moe_cuda_softmax_kernel<<<1, threads, smem_bytes, g_moe_cuda_stream>>>(x, n);
    return cudaGetLastError();
}

int moe_cuda_sigmoid_nosync(float* x, int n)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    moe_cuda_sigmoid_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(x, n);
    return cudaGetLastError();
}

int moe_cuda_route_topk_nosync(
    const float* probs, const float* exp_probs_b,
    int* indices_out, float* weights_out,
    int n_expert, int top_k, float w_scale)
{
    int threads = 64;  // n_expert=64，足够覆盖
    int smem_bytes = n_expert * sizeof(float) + top_k * sizeof(int);
    moe_cuda_route_topk_kernel<<<1, threads, smem_bytes, g_moe_cuda_stream>>>(
        probs, exp_probs_b, indices_out, weights_out,
        n_expert, top_k, w_scale);
    return cudaGetLastError();
}

// 融合路由: sigmoid + top-k + weight_norm 单 kernel（对标 llama.cpp topk_moe_cuda）
// 消除 sigmoid_nosync + route_topk_nosync 两个独立 kernel。
// n_expert 当前支持: 32, 64, 128, 256
int moe_cuda_fused_route_topk_nosync(
    float* logits, const float* exp_probs_b,
    int* indices_out, float* weights_out,
    int n_expert, int top_k, float w_scale, int use_norm)
{
    const bool has_bias = (exp_probs_b != nullptr);

#define DISPATCH_FUSED_ROUTE(N_EXPERT) \
    do { \
        if (has_bias) { \
            if (use_norm) { \
                moe_cuda_fused_route_topk_kernel<N_EXPERT, true, true><<<1, 32, 0, g_moe_cuda_stream>>>( \
                    logits, exp_probs_b, indices_out, weights_out, top_k, w_scale); \
            } else { \
                moe_cuda_fused_route_topk_kernel<N_EXPERT, true, false><<<1, 32, 0, g_moe_cuda_stream>>>( \
                    logits, exp_probs_b, indices_out, weights_out, top_k, w_scale); \
            } \
        } else { \
            if (use_norm) { \
                moe_cuda_fused_route_topk_kernel<N_EXPERT, false, true><<<1, 32, 0, g_moe_cuda_stream>>>( \
                    logits, nullptr, indices_out, weights_out, top_k, w_scale); \
            } else { \
                moe_cuda_fused_route_topk_kernel<N_EXPERT, false, false><<<1, 32, 0, g_moe_cuda_stream>>>( \
                    logits, nullptr, indices_out, weights_out, top_k, w_scale); \
            } \
        } \
    } while(0)

    switch (n_expert) {
        case 32:  DISPATCH_FUSED_ROUTE(32);  break;
        case 64:  DISPATCH_FUSED_ROUTE(64);  break;
        case 128: DISPATCH_FUSED_ROUTE(128); break;
        case 256: DISPATCH_FUSED_ROUTE(256); break;
        default:
            // 回退到非融合路径
            {
                int threads = 64;
                int smem_bytes = n_expert * sizeof(float) + top_k * sizeof(int);
                moe_cuda_route_topk_kernel<<<1, threads, smem_bytes, g_moe_cuda_stream>>>(
                    logits, exp_probs_b, indices_out, weights_out,
                    n_expert, top_k, w_scale);
            }
            break;
    }
#undef DISPATCH_FUSED_ROUTE
    return cudaGetLastError();
}

int moe_cuda_axpy_nosync(const float* x, float* y, int n, float alpha)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    moe_cuda_axpy_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(x, y, n, alpha);
    return cudaGetLastError();
}

int moe_cuda_batched_axpy_nosync(
    const float* x, float* y, const float* weights, int n, int n_experts)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    moe_cuda_batched_axpy_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(x, y, weights, n, n_experts);
    return cudaGetLastError();
}

/// Batch axpy: y[b*n + i] += alpha * x[b*n + i], b = 0..batch-1
int moe_cuda_axpy_batch_nosync(
    const float* x, float* y, int n, float alpha, int batch)
{
    if (batch <= 0 || n <= 0) return 0;
    int threads = 256;
    int blocks_x = (n + threads - 1) / threads;
    dim3 grid(blocks_x, batch);
    moe_cuda_axpy_batch_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(x, y, n, alpha, batch);
    return cudaGetLastError();
}

/// Batch SiLU * up: gate[b*n + i] = SiLU(gate[b*n + i]) * up[b*n + i]
int moe_cuda_silu_mul_batch_nosync(
    float* gate, const float* up, int n, int batch)
{
    if (batch <= 0 || n <= 0) return 0;
    int threads = 256;
    int blocks_x = (n + threads - 1) / threads;
    dim3 grid(blocks_x, batch);
    moe_cuda_silu_mul_batch_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(gate, up, n, batch);
    return cudaGetLastError();
}

int moe_cuda_add_nosync(const float* a, const float* b, float* dst, int n)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    moe_cuda_add_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(a, b, dst, n);
    return cudaGetLastError();
}

int moe_cuda_copy_nosync(const float* src, float* dst, int n)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    moe_cuda_copy_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(src, dst, n);
    return cudaGetLastError();
}

// Async copy with byte offsets: dst[dst_off/4 + i] = src[src_off/4 + i] for i in [0, n)
// Replaces synchronous cudaMemcpy D2D, enabling kernel pipelining.
int moe_cuda_copy_nosync_offset(
    const float* src, float* dst, int n,
    int src_byte_offset, int dst_byte_offset)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    moe_cuda_copy_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(
        src + src_byte_offset / 4, dst + dst_byte_offset / 4, n);
    return cudaGetLastError();
}

// MLA Attention: computes single-token MLA attention over the KV cache.
// q_full: [n_head * q_dim] f32 on GPU
// kv_cache: [cache_len * row_width] f32 on GPU
// kqv: [n_head * kv_lora] f32 on GPU (output)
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
    float kq_scale)
{
    if (cache_len <= 0 || n_head <= 0) return 0;

    int threads = 256;
    int smem_bytes = threads * sizeof(float);
    moe_cuda_mla_attention_kernel<<<n_head, threads, smem_bytes, g_moe_cuda_stream>>>(
        q_full, kv_cache, kqv, cache_len, n_head, q_dim, kv_lora, row_width, kq_scale);
    return cudaGetLastError();
}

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
    int kv_cache_byte_offset)
{
    if (cache_len <= 0 || n_head <= 0) return 0;

    const float* kv_cache_offset = (const float*)((const char*)kv_cache + kv_cache_byte_offset);
    int threads = 256;
    int smem_bytes = threads * sizeof(float);
    moe_cuda_mla_attention_kernel<<<n_head, threads, smem_bytes, g_moe_cuda_stream>>>(
        q_full, kv_cache_offset, kqv, cache_len, n_head, q_dim, kv_lora, row_width, kq_scale);
    cudaError_t err = cudaGetLastError();
    moe_cuda_graph_register_node(MOE_GRAPH_PARAM_CACHE_LEN, 3, 9);
    return err;
}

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
    int kv_cache_byte_offset)
{
    if (batch <= 0 || n_head <= 0) return 0;

    const float* kv_cache_offset = (const float*)((const char*)kv_cache + kv_cache_byte_offset);
    int threads = 256;
    int smem_bytes = (q_dim + threads) * sizeof(float);
    dim3 grid(batch, n_head);
    moe_cuda_mla_attention_batch_kernel<<<grid, threads, smem_bytes, g_moe_cuda_stream>>>(
        q_full, kv_cache_offset, kqv, cache_len, batch, n_head, q_dim, kv_lora, row_width, kq_scale);
    return cudaGetLastError();
}

// ============================================================
// F16 × F32 矩阵-向量乘 (y = W @ x) — 优化版
//   W: row-major F16 [n_rows, n_cols]
//   x: F32 [n_cols]
//   y: F32 [n_rows]
//   优化: half2 向量化加载 + 多行/block (16 行/block, 32 线程/行=warp)
//   用于 attn_q_b=F16 / attn_output=F16 等少量 F16 权重，
//   替代 D2H → CPU matmul → H2D 的 fallback 路径。
// ============================================================

#define F16_MMQ_ROWS_PER_BLOCK 16
#define F16_MMQ_THREADS_PER_ROW 32

__global__ void moe_cuda_matmul_f16_kernel(
    const half* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows, int n_cols)
{
    // 32 线程/行 (1 warp) × 16 行/block = 512 线程
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;  // 0..15
    int lane = tid & 31;          // 0..31
    int row_base = blockIdx.x * F16_MMQ_ROWS_PER_BLOCK;
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows);

    // half2 向量化: n_cols 必须为偶数 (F16 权重通常满足)
    int n_cols_h2 = n_cols / 2;

    float partial = 0.0f;

    if (row_valid) {
        const half2* w_row_h2 = (const half2*)(W + (size_t)row * n_cols);

        // 每线程处理 stride-32 个 half2, 利用向量化加载
        for (int i = lane; i < n_cols_h2; i += 32) {
            half2 w_val = w_row_h2[i];
            float w0 = __low2float(w_val);
            float w1 = __high2float(w_val);
            partial += w0 * x[i * 2] + w1 * x[i * 2 + 1];
        }
    }

    // warp 内归约 (5 次 shfl_down, 无需 shared memory)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (row_valid && lane == 0) {
        y[row] = partial;
    }
}

int moe_cuda_matmul_f16(
    const void* W, const float* x, float* y,
    int n_rows, int n_cols)
{
    if (n_rows <= 0 || n_cols <= 0) return 0;

    // 多行/block: 16 行 × 32 线程/行 = 512 线程
    const int THREADS = F16_MMQ_ROWS_PER_BLOCK * F16_MMQ_THREADS_PER_ROW;
    int grid = (n_rows + F16_MMQ_ROWS_PER_BLOCK - 1) / F16_MMQ_ROWS_PER_BLOCK;
    // 无需 shared memory (warp shuffle 归约)
    moe_cuda_matmul_f16_kernel<<<grid, THREADS, 0, g_moe_cuda_stream>>>(
        (const half*)W, x, y, n_rows, n_cols);
    return cudaGetLastError();
}

// ============================================================
// F32 × F32 矩阵-向量乘（小矩阵专用）
//   用于 ffn_gate_inp=F32 等权重，避免 D2H → CPU → H2D fallback。
//   布局与 moe_cuda_matmul_f16 一致：W[n_rows, n_cols], x[n_cols], y[n_rows]
// ============================================================

__global__ void moe_cuda_matmul_f32_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows, int n_cols)
{
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;  // 0..15
    int lane = tid & 31;          // 0..31
    int row_base = blockIdx.x * F16_MMQ_ROWS_PER_BLOCK;
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows);

    float partial = 0.0f;

    if (row_valid) {
        const float* w_row = W + (size_t)row * n_cols;
        // 每线程处理 stride-32 个 float，最后 warp shuffle 归约
        for (int i = lane; i < n_cols; i += 32) {
            partial += w_row[i] * x[i];
        }
    }

    // warp 内归约
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (row_valid && lane == 0) {
        y[row] = partial;
    }
}

int moe_cuda_matmul_f32(
    const float* W, const float* x, float* y,
    int n_rows, int n_cols)
{
    if (n_rows <= 0 || n_cols <= 0) return 0;

    const int THREADS = F16_MMQ_ROWS_PER_BLOCK * F16_MMQ_THREADS_PER_ROW;
    int grid = (n_rows + F16_MMQ_ROWS_PER_BLOCK - 1) / F16_MMQ_ROWS_PER_BLOCK;
    moe_cuda_matmul_f32_kernel<<<grid, THREADS, 0, g_moe_cuda_stream>>>(W, x, y, n_rows, n_cols);
    return cudaGetLastError();
}

// ============================================================
// IQ 量化类型 CUDA 内核
//   支持 IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S 的 dequant+dot 内核
//   查找表放在 __constant__ 内存中，全局可见且缓存高效
// ============================================================

#define QK4_NL 32
#define IQ4_NL_BLOCK_BYTES 18    // 2B d + 16B qs
#define IQ4_XS_BLOCK_BYTES 136   // 2B d + 2B scales_h + 4B scales_l + 128B qs
#define IQ3_XXS_BLOCK_BYTES 98   // 2B d + 96B qs (64B qs_data + 32B scales_and_signs)
#define IQ3_S_BLOCK_BYTES 110    // 2B d + 64B qs + 8B qh + 32B signs + 4B scales

// --- __constant__ 查找表 ---

static const __device__ int8_t  c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__constant__ uint8_t c_kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

__constant__ uint8_t c_ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

// 算术方式解包 7-bit 符号到 8-bit (第 8 位由 popcnt 奇偶校验恢复)
// 等价于 c_ksigns_iq2xs 查表, 但避免 __constant__ 访问延迟
// 返回 uint32: 符号字节广播到 4 字节, 供 __vcmpne4 + 0x08040201/0x80402010 提取
__device__ __forceinline__ uint32_t unpack_ksigns(uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ (p << 7);
    return s * 0x01010101u;
}

__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) {
    return ((const int*)x)[i32];
}

// 无分支符号应用: 对 grid 的 4 字节按 signs 位取反/保持
// signs_broadcast = unpack_ksigns(...) 结果 (4 字节相同)
// mask = 0x08040201 (bits 0-3) 或 0x80402010 (bits 4-7)
// 原理: signs0=0xFFFFFFFF where bit set → grid^0xFF-0xFF = -grid; else grid^0-0 = grid
__device__ __forceinline__ int apply_signs_branchless(uint32_t grid, uint32_t signs_broadcast, uint32_t mask) {
    const int signs0 = __vcmpne4(signs_broadcast & mask, 0);
    return __vsub4(grid ^ signs0, signs0);
}

// iq3xxs_grid: 256 项 uint32_t，每项打包 4 个 8-bit 通道值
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

// iq3s_grid: 512 项 uint32_t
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

// ============================================================
// IQ4_NL warp 内核: 32 元素/块, 18 字节/块
//   每个 warp 处理多个块，每条 lane 处理 1 个元素
// ============================================================
__global__ void moe_cuda_dot_iq4nl_batch_kernel_warp(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    // 每个 warp 处理一个或多个 block (32 元素/块, 32 lanes/warp → 每块恰好 1 个 warp)
    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = weight + (size_t)row * n_blocks * IQ4_NL_BLOCK_BYTES + blk * IQ4_NL_BLOCK_BYTES;

        // Lane 0 读取 d，广播到整个 warp
        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);

        // 每条 lane 处理 1 个元素
        // CPU dequant 布局: y[j] = lo(qs[j]), y[j+16] = hi(qs[j]) for j=0..15
        // Lane 0..15: 低 nibble of qs[lane] → x[lane]
        // Lane 16..31: 高 nibble of qs[lane-16] → x[lane]
        int byte_idx = lane & 15;           // 0..15
        int shift = (lane < 16) ? 0 : 4;    // 0=低 nibble, 4=高 nibble
        int nibble = (block[2 + byte_idx] >> shift) & 0x0F;
        float q = (float)c_kvalues_iq4nl[nibble];

        float block_partial = d * q * x[blk * QK4_NL + lane];

        // Warp 内归约
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    // 跨 warp shared memory 树形归约
    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

int moe_cuda_dot_iq4nl_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    int n_warps = n_blocks < 32 ? n_blocks : 32;
    int threads = n_warps * 32;
    int smem = n_warps * sizeof(float);
    moe_cuda_dot_iq4nl_batch_kernel_warp<<<n_rows, threads, smem, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

// ============================================================
// IQ3_XXS × Q8_1 Tensor Core MMA (sm_80+)
//   weight: IQ3_XXS [n_rows, n_blocks, 98]
//   x_mmq:  block_q8_1_mmq [n_cols, n_mmq_blocks, 144], n_mmq_blocks = n_blocks * 2
//   y:      [n_rows, n_cols] f32 (row-major) when transpose_output=false,
//           [n_cols, n_rows] f32 (row-major) when transpose_output=true.
//   约束: n_rows % 16 == 0, n_cols > 0
// ============================================================

__global__ void moe_cuda_dot_iq3xxs_q8_1_mma_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_mmq,
    float* __restrict__ y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    const int row_base = blockIdx.x * 16;
    if (row_base >= n_rows) return;

    __shared__ int smem_A[16 * 8];

    const int n_col_tiles = (n_cols + 7) / 8;

    for (int col_tile = 0; col_tile < n_col_tiles; ++col_tile) {
        const int col_base = col_tile * 8;
        if (col_base >= n_cols) break;

        float sum[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

        // IQ3_XXS 每 block 256 个值；mma K=32，每 block 8 次迭代。
        for (int k0 = 0; k0 < n_blocks * QK_K; k0 += 32) {
            const int iq_block = k0 / QK_K;
            const int ib32 = (k0 % QK_K) / 32;  // 0..7

            // 解包 16 行 IQ3_XXS 量化值到共享内存
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = threadIdx.x * 4 + l;
                const int r   = idx / 8;
                const int c   = idx % 8;
                if (r < 16) {
                    const int w_row = row_base + r;
                    const size_t block_offset = (size_t)w_row * n_blocks * IQ3_XXS_BLOCK_BYTES
                                              + (size_t)iq_block * IQ3_XXS_BLOCK_BYTES;
                    const unsigned char* block = weight + block_offset;
                    const unsigned char* qs_data = block + 2;
                    const unsigned char* scales_and_signs = qs_data + 64;

                    uint32_t aux32;
                    memcpy(&aux32, scales_and_signs + 4 * ib32, 4);

                    const int l_in = c / 2;
                    const int grid_select = c & 1;  // 0=grid1, 1=grid2
                    uint32_t signs_b = unpack_ksigns((aux32 >> (7 * l_in)) & 0x7F);
                    int qs_idx = ib32 * 8 + l_in * 2 + grid_select;
                    uint32_t grid = c_iq3xxs_grid[qs_data[qs_idx]];

                    int v = apply_signs_branchless(
                        grid, signs_b,
                        grid_select == 0 ? 0x08040201u : 0x80402010u);
                    smem_A[r * 8 + c] = v;
                }
            }
            __syncthreads();

            // ldmatrix 加载 A tile
            moe_tile_16_8_int A;
            {
                const int* smem_ptr = smem_A + (threadIdx.x % 16) * 8 + (threadIdx.x / 16) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
                    : "l"(smem_ptr));
            }

            // Load B tile from block_q8_1_mmq x
            moe_tile_8_8_int B;
            #pragma unroll
            for (int l = 0; l < B.ne; ++l) {
                const int local_col = B.get_i(l);
                const int col       = col_base + local_col;
                const int k_group   = B.get_j(l);
                if (col < n_cols) {
                    const int mmq_block = k0 / 128;
                    const int offset_in_mmq = (k0 % 128) / 4;
                    const size_t byte_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + 16 + (offset_in_mmq + k_group) * sizeof(int);
                    memcpy(&B.x[l], x_mmq + byte_offset, sizeof(int));
                } else {
                    B.x[l] = 0;
                }
            }

            // MMA accumulate int32
            moe_tile_16_8_int C;
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) C.x[l] = 0;
            moe_mma_m16n8k32(C, A, B);

            // Scale int32 result and accumulate to float
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) {
                const int r = C.get_i(l);
                const int local_c = C.get_j(l);
                const int col = col_base + local_c;
                if (col >= n_cols) continue;

                const int w_row = row_base + r;
                const size_t block_offset = (size_t)w_row * n_blocks * IQ3_XXS_BLOCK_BYTES
                                          + (size_t)iq_block * IQ3_XXS_BLOCK_BYTES;
                const unsigned char* block = weight + block_offset;
                const float dW = __half2float(*(__half*)block);

                uint32_t aux32;
                memcpy(&aux32, block + 2 + 64 + 4 * ib32, 4);
                const float db = dW * (0.5f + (float)(aux32 >> 28)) * 0.5f;

                const int mmq_block = k0 / 128;
                const int inner = (k0 % 128) / 32;
                const size_t x_scale_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + inner * sizeof(half2);
                const half2 ds = *(half2*)(x_mmq + x_scale_offset);
                const float dX = __half2float(__low2half(ds));

                sum[l] += (float)C.x[l] * db * dX;
            }
        }

        // Write output
        #pragma unroll
        for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
            const int r = moe_tile_16_8_int::get_i(l);
            const int local_c = moe_tile_16_8_int::get_j(l);
            const int col = col_base + local_c;
            const int w_row = row_base + r;
            if (w_row < n_rows && col < n_cols) {
                if (transpose_output) {
                    y[col * n_rows + w_row] = sum[l];
                } else {
                    y[w_row * n_cols + col] = sum[l];
                }
            }
        }
    }
}

/// IQ3_XXS × Q8_1 MMA wrapper
int moe_cuda_dot_iq3xxs_q8_1_mma(
    const void* weight,
    const unsigned char* x_mmq,
    float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    if (n_rows % 16 != 0) return -1;
    if (n_mmq_blocks != n_blocks * 2) return -1;
    if (n_rows <= 0 || n_blocks <= 0 || n_cols <= 0) return 0;

    const int grid = n_rows / 16;
    moe_cuda_dot_iq3xxs_q8_1_mma_kernel<<<grid, 32, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_mmq, y, n_rows, n_cols, n_blocks, n_mmq_blocks,
        transpose_output);
    return cudaGetLastError();
}

// ============================================================
// IQ4_XS × Q8_1 Tensor Core MMA 内核 — P1-A 多 warp 版
//   IQ4_XS 块布局: d(f16,2B) + scales_h(u16,2B) + scales_l[4B] + qs[128B] = 136B
//   256 元素/块, 8 组 32 元素; 每 nibble 通过 c_kvalues_iq4nl 查表得 int8
//   n_mmq_blocks = n_blocks * 2 (每 128 值为一个 mmq block)
//
// P1-A: block = (32, 4) = 128 threads, grid = (n_rows/64, n_col_tiles)
//   每 warp 独立处理 16 行 × 8 列 tile (与 llama.cpp mul_mat_q<8,16,0> 一致).
//   per-warp smem 区域 16×8 int32 = 512B, 共 2KB/block, 提升 occupancy.
//   要求 n_rows % 64 == 0 (原 16 倍数版保留, 见 n_rows % 64 != 0 的 fallback).
// ============================================================
__global__ void moe_cuda_dot_iq4xs_q8_1_mma_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_mmq,
    float* __restrict__ y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    const int lane_id = threadIdx.x;   // 0..31
    const int warp_id = threadIdx.y;   // 0..3 (4 warps / block)

    // 4 warps × 16 rows = 64 rows / block
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    if (row_base >= n_rows) return;

    // 每 warp 独占 16×8 = 128 int32 = 512B smem 区域
    __shared__ int smem_A[4 * 16 * 8];   // 2KB total
    int* my_smem = smem_A + warp_id * (16 * 8);

    // col_tile 现在由 grid.y 表达, 每 block 仅处理 1 个 col_tile
    const int col_tile  = blockIdx.y;
    const int col_base  = col_tile * 8;
    const int n_col_tiles = (n_cols + 7) / 8;
    if (col_base >= n_cols) return;

    float sum[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

    // IQ4_XS 每 block 256 个值；mma K=32，每 block 8 次迭代。
    for (int k0 = 0; k0 < n_blocks * QK_K; k0 += 32) {
        const int iq_block = k0 / QK_K;
        const int ib32 = (k0 % QK_K) / 32;  // 0..7, 对应 IQ4_XS 的 group

        // 解包 16 行 IQ4_XS 量化值到本 warp 的 smem
        // smem_A[warp][16][8]: 每行 8 个 int32, 每个 int32 打包 4 个 int8 kvalues
        // 对 group ib32: 低 nibble → elem 0..15 (int32[0..3]), 高 nibble → elem 16..31 (int32[4..7])
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int idx = lane_id * 4 + l;
            const int r   = idx / 8;
            const int c   = idx % 8;
            if (r < 16) {
                const int w_row = row_base + r;
                int v = 0;  // P3.1: OOB row 默认零, 避免越界 weight load
                if (w_row < n_rows) {
                    const size_t block_offset = (size_t)w_row * n_blocks * IQ4_XS_BLOCK_BYTES
                                              + (size_t)iq_block * IQ4_XS_BLOCK_BYTES;
                    const unsigned char* block = weight + block_offset;
                    const unsigned char* qs = block + 8 + ib32 * 16;  // 16 bytes nibbles for this group

                    uint8_t* p = (uint8_t*)&v;
                    if (c < 4) {
                        // 低 nibble → elem c*4..c*4+3
                        const int base = c * 4;
                        p[0] = c_kvalues_iq4nl[qs[base + 0] & 0x0F];
                        p[1] = c_kvalues_iq4nl[qs[base + 1] & 0x0F];
                        p[2] = c_kvalues_iq4nl[qs[base + 2] & 0x0F];
                        p[3] = c_kvalues_iq4nl[qs[base + 3] & 0x0F];
                    } else {
                        // 高 nibble → elem (c-4)*4+16..(c-4)*4+19
                        const int base = (c - 4) * 4;
                        p[0] = c_kvalues_iq4nl[(qs[base + 0] >> 4) & 0x0F];
                        p[1] = c_kvalues_iq4nl[(qs[base + 1] >> 4) & 0x0F];
                        p[2] = c_kvalues_iq4nl[(qs[base + 2] >> 4) & 0x0F];
                        p[3] = c_kvalues_iq4nl[(qs[base + 3] >> 4) & 0x0F];
                    }
                }
                my_smem[r * 8 + c] = v;
            }
        }
        // 同一 warp 内线程间同步 (无需 __syncthreads, 各 warp 用独立 smem 区域)
        __syncwarp();

        // ldmatrix 加载 A tile
        moe_tile_16_8_int A;
        {
            const int* smem_ptr = my_smem + (lane_id % 16) * 8 + (lane_id / 16) * 4;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
                : "l"(smem_ptr));
        }

        // Load B tile from block_q8_1_mmq x
        moe_tile_8_8_int B;
        #pragma unroll
        for (int l = 0; l < B.ne; ++l) {
            const int local_col = B.get_i(l);
            const int col       = col_base + local_col;
            const int k_group   = B.get_j(l);
            if (col < n_cols) {
                const int mmq_block = k0 / 128;
                const int offset_in_mmq = (k0 % 128) / 4;
                const size_t byte_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                         + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                         + 16 + (offset_in_mmq + k_group) * sizeof(int);
                memcpy(&B.x[l], x_mmq + byte_offset, sizeof(int));
            } else {
                B.x[l] = 0;
            }
        }

        // MMA accumulate int32
        moe_tile_16_8_int C;
        #pragma unroll
        for (int l = 0; l < C.ne; ++l) C.x[l] = 0;
        moe_mma_m16n8k32(C, A, B);

        // Scale int32 result and accumulate to float
        // IQ4_XS: dl = d * (ls - 32.0f), ls = 6-bit scale per group
        #pragma unroll
        for (int l = 0; l < C.ne; ++l) {
            const int r = C.get_i(l);
            const int local_c = C.get_j(l);
            const int col = col_base + local_c;
            if (col >= n_cols) continue;

            const int w_row = row_base + r;
            const size_t block_offset = (size_t)w_row * n_blocks * IQ4_XS_BLOCK_BYTES
                                      + (size_t)iq_block * IQ4_XS_BLOCK_BYTES;
            const unsigned char* block = weight + block_offset;
            const float dW = __half2float(*(__half*)block);
            const uint16_t scales_h = *(const uint16_t*)(block + 2);
            const unsigned char* scales_l = block + 4;
            int ls = ((scales_l[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F)
                   | (((scales_h >> (2 * ib32)) & 3) << 4);
            const float dl = dW * ((float)ls - 32.0f);

            const int mmq_block = k0 / 128;
            const int inner = (k0 % 128) / 32;
            const size_t x_scale_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                        + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                        + inner * sizeof(half2);
            const half2 ds = *(half2*)(x_mmq + x_scale_offset);
            const float dX = __half2float(__low2half(ds));

            sum[l] += (float)C.x[l] * dl * dX;
        }
    }

    // Write output
    #pragma unroll
    for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
        const int r = moe_tile_16_8_int::get_i(l);
        const int local_c = moe_tile_16_8_int::get_j(l);
        const int col = col_base + local_c;
        const int w_row = row_base + r;
        if (w_row < n_rows && col < n_cols) {
            if (transpose_output) {
                y[col * n_rows + w_row] = sum[l];
            } else {
                y[w_row * n_cols + col] = sum[l];
            }
        }
    }
}

// ============================================================
// P4: IQ4_XS × Q8_1 MMA — 2 col_tiles/block (权重只读一次)
//   每个 block 处理 64 rows × 16 cols (vs 原 64×8)
//   权重反量化 (smem_A + ldmatrix) 只做 1 次, B-load+MMA 做 2 次
//   grid.y 减半: 96 → 48, 权重读取总量减半
//   预期: 206µs → 120-150µs
// ============================================================
__global__ void moe_cuda_dot_iq4xs_q8_1_mma_kernel_2ct(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_mmq,
    float* __restrict__ y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    const int lane_id = threadIdx.x;
    const int warp_id = threadIdx.y;

    const int row_base = blockIdx.x * 64 + warp_id * 16;
    if (row_base >= n_rows) return;

    __shared__ int smem_A[4 * 16 * 8];
    int* my_smem = smem_A + warp_id * (16 * 8);

    // 2 col_tiles per block
    const int col_tile_start = blockIdx.y * 2;
    const int n_col_tiles = (n_cols + 7) / 8;

    // 2 组 sum (每组 4 个 float, 对应 16×8 MMA tile 的 4 个输出)
    float sum0[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum1[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = 0; k0 < n_blocks * QK_K; k0 += 32) {
        const int iq_block = k0 / QK_K;
        const int ib32 = (k0 % QK_K) / 32;

        // === 步骤 1: 权重反量化 → smem_A (只做 1 次) ===
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int idx = lane_id * 4 + l;
            const int r   = idx / 8;
            const int c   = idx % 8;
            if (r < 16) {
                const int w_row = row_base + r;
                int v = 0;
                if (w_row < n_rows) {
                    const size_t block_offset = (size_t)w_row * n_blocks * IQ4_XS_BLOCK_BYTES
                                              + (size_t)iq_block * IQ4_XS_BLOCK_BYTES;
                    const unsigned char* block = weight + block_offset;
                    const unsigned char* qs = block + 8 + ib32 * 16;
                    uint8_t* p = (uint8_t*)&v;
                    if (c < 4) {
                        const int base = c * 4;
                        p[0] = c_kvalues_iq4nl[qs[base + 0] & 0x0F];
                        p[1] = c_kvalues_iq4nl[qs[base + 1] & 0x0F];
                        p[2] = c_kvalues_iq4nl[qs[base + 2] & 0x0F];
                        p[3] = c_kvalues_iq4nl[qs[base + 3] & 0x0F];
                    } else {
                        const int base = (c - 4) * 4;
                        p[0] = c_kvalues_iq4nl[(qs[base + 0] >> 4) & 0x0F];
                        p[1] = c_kvalues_iq4nl[(qs[base + 1] >> 4) & 0x0F];
                        p[2] = c_kvalues_iq4nl[(qs[base + 2] >> 4) & 0x0F];
                        p[3] = c_kvalues_iq4nl[(qs[base + 3] >> 4) & 0x0F];
                    }
                }
                my_smem[r * 8 + c] = v;
            }
        }
        __syncwarp();

        // === 步骤 2: ldmatrix A (只做 1 次) ===
        moe_tile_16_8_int A;
        {
            const int* smem_ptr = my_smem + (lane_id % 16) * 8 + (lane_id / 16) * 4;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
                : "l"(smem_ptr));
        }

        // === 步骤 3: 对 2 个 col_tile 分别做 B-load + MMA + scale ===
        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            const int col_tile = col_tile_start + ct;
            if (col_tile >= n_col_tiles) continue;
            const int col_base = col_tile * 8;

            // Load B tile
            moe_tile_8_8_int B;
            #pragma unroll
            for (int l = 0; l < B.ne; ++l) {
                const int local_col = B.get_i(l);
                const int col       = col_base + local_col;
                const int k_group   = B.get_j(l);
                if (col < n_cols) {
                    const int mmq_block = k0 / 128;
                    const int offset_in_mmq = (k0 % 128) / 4;
                    const size_t byte_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + 16 + (offset_in_mmq + k_group) * sizeof(int);
                    memcpy(&B.x[l], x_mmq + byte_offset, sizeof(int));
                } else {
                    B.x[l] = 0;
                }
            }

            // MMA
            moe_tile_16_8_int C;
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) C.x[l] = 0;
            moe_mma_m16n8k32(C, A, B);

            // Scale and accumulate
            float* sum = (ct == 0) ? sum0 : sum1;
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) {
                const int r = C.get_i(l);
                const int local_c = C.get_j(l);
                const int col = col_base + local_c;
                if (col >= n_cols) continue;

                const int w_row = row_base + r;
                const size_t block_offset = (size_t)w_row * n_blocks * IQ4_XS_BLOCK_BYTES
                                          + (size_t)iq_block * IQ4_XS_BLOCK_BYTES;
                const unsigned char* block = weight + block_offset;
                const float dW = __half2float(*(__half*)block);
                const uint16_t scales_h = *(const uint16_t*)(block + 2);
                const unsigned char* scales_l = block + 4;
                int ls = ((scales_l[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F)
                       | (((scales_h >> (2 * ib32)) & 3) << 4);
                const float dl = dW * ((float)ls - 32.0f);

                const int mmq_block = k0 / 128;
                const int inner = (k0 % 128) / 32;
                const size_t x_scale_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + inner * sizeof(half2);
                const half2 ds = *(half2*)(x_mmq + x_scale_offset);
                const float dX = __half2float(__low2half(ds));

                sum[l] += (float)C.x[l] * dl * dX;
            }
        }
    }

    // Write output for both col_tiles
    #pragma unroll
    for (int ct = 0; ct < 2; ++ct) {
        const int col_tile = col_tile_start + ct;
        if (col_tile >= n_col_tiles) continue;
        const int col_base = col_tile * 8;
        float* sum = (ct == 0) ? sum0 : sum1;

        #pragma unroll
        for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
            const int r = moe_tile_16_8_int::get_i(l);
            const int local_c = moe_tile_16_8_int::get_j(l);
            const int col = col_base + local_c;
            const int w_row = row_base + r;
            if (w_row < n_rows && col < n_cols) {
                if (transpose_output) {
                    y[col * n_rows + w_row] = sum[l];
                } else {
                    y[w_row * n_cols + col] = sum[l];
                }
            }
        }
    }
}

// ============================================================
// IQ4_XS × Q8_1 Tensor Core MMA 内核 — 原 1 warp/block 版
//   保留作为 n_rows % 64 != 0 时的 fallback
// ============================================================
__global__ void moe_cuda_dot_iq4xs_q8_1_mma_kernel_1w(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_mmq,
    float* __restrict__ y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    const int row_base = blockIdx.x * 16;
    if (row_base >= n_rows) return;

    __shared__ int smem_A[16 * 8];

    const int n_col_tiles = (n_cols + 7) / 8;

    for (int col_tile = 0; col_tile < n_col_tiles; ++col_tile) {
        const int col_base = col_tile * 8;
        if (col_base >= n_cols) break;

        float sum[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

        // IQ4_XS 每 block 256 个值；mma K=32，每 block 8 次迭代。
        for (int k0 = 0; k0 < n_blocks * QK_K; k0 += 32) {
            const int iq_block = k0 / QK_K;
            const int ib32 = (k0 % QK_K) / 32;  // 0..7, 对应 IQ4_XS 的 group

            // 解包 16 行 IQ4_XS 量化值到共享内存
            // smem_A[16][8]: 每行 8 个 int32, 每个 int32 打包 4 个 int8 kvalues
            // 对 group ib32: 低 nibble → elem 0..15 (int32[0..3]), 高 nibble → elem 16..31 (int32[4..7])
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = threadIdx.x * 4 + l;
                const int r   = idx / 8;
                const int c   = idx % 8;
                if (r < 16) {
                    const int w_row = row_base + r;
                    const size_t block_offset = (size_t)w_row * n_blocks * IQ4_XS_BLOCK_BYTES
                                              + (size_t)iq_block * IQ4_XS_BLOCK_BYTES;
                    const unsigned char* block = weight + block_offset;
                    const unsigned char* qs = block + 8 + ib32 * 16;  // 16 bytes nibbles for this group

                    int v = 0;
                    uint8_t* p = (uint8_t*)&v;
                    if (c < 4) {
                        // 低 nibble → elem c*4..c*4+3
                        const int base = c * 4;
                        p[0] = c_kvalues_iq4nl[qs[base + 0] & 0x0F];
                        p[1] = c_kvalues_iq4nl[qs[base + 1] & 0x0F];
                        p[2] = c_kvalues_iq4nl[qs[base + 2] & 0x0F];
                        p[3] = c_kvalues_iq4nl[qs[base + 3] & 0x0F];
                    } else {
                        // 高 nibble → elem (c-4)*4+16..(c-4)*4+19
                        const int base = (c - 4) * 4;
                        p[0] = c_kvalues_iq4nl[(qs[base + 0] >> 4) & 0x0F];
                        p[1] = c_kvalues_iq4nl[(qs[base + 1] >> 4) & 0x0F];
                        p[2] = c_kvalues_iq4nl[(qs[base + 2] >> 4) & 0x0F];
                        p[3] = c_kvalues_iq4nl[(qs[base + 3] >> 4) & 0x0F];
                    }
                    smem_A[r * 8 + c] = v;
                }
            }
            __syncthreads();

            // ldmatrix 加载 A tile
            moe_tile_16_8_int A;
            {
                const int* smem_ptr = smem_A + (threadIdx.x % 16) * 8 + (threadIdx.x / 16) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
                    : "l"(smem_ptr));
            }

            // Load B tile from block_q8_1_mmq x
            moe_tile_8_8_int B;
            #pragma unroll
            for (int l = 0; l < B.ne; ++l) {
                const int local_col = B.get_i(l);
                const int col       = col_base + local_col;
                const int k_group   = B.get_j(l);
                if (col < n_cols) {
                    const int mmq_block = k0 / 128;
                    const int offset_in_mmq = (k0 % 128) / 4;
                    const size_t byte_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + 16 + (offset_in_mmq + k_group) * sizeof(int);
                    memcpy(&B.x[l], x_mmq + byte_offset, sizeof(int));
                } else {
                    B.x[l] = 0;
                }
            }

            // MMA accumulate int32
            moe_tile_16_8_int C;
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) C.x[l] = 0;
            moe_mma_m16n8k32(C, A, B);

            // Scale int32 result and accumulate to float
            // IQ4_XS: dl = d * (ls - 32.0f), ls = 6-bit scale per group
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) {
                const int r = C.get_i(l);
                const int local_c = C.get_j(l);
                const int col = col_base + local_c;
                if (col >= n_cols) continue;

                const int w_row = row_base + r;
                const size_t block_offset = (size_t)w_row * n_blocks * IQ4_XS_BLOCK_BYTES
                                          + (size_t)iq_block * IQ4_XS_BLOCK_BYTES;
                const unsigned char* block = weight + block_offset;
                const float dW = __half2float(*(__half*)block);
                const uint16_t scales_h = *(const uint16_t*)(block + 2);
                const unsigned char* scales_l = block + 4;
                int ls = ((scales_l[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F)
                       | (((scales_h >> (2 * ib32)) & 3) << 4);
                const float dl = dW * ((float)ls - 32.0f);

                const int mmq_block = k0 / 128;
                const int inner = (k0 % 128) / 32;
                const size_t x_scale_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + inner * sizeof(half2);
                const half2 ds = *(half2*)(x_mmq + x_scale_offset);
                const float dX = __half2float(__low2half(ds));

                sum[l] += (float)C.x[l] * dl * dX;
            }
        }

        // Write output
        #pragma unroll
        for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
            const int r = moe_tile_16_8_int::get_i(l);
            const int local_c = moe_tile_16_8_int::get_j(l);
            const int col = col_base + local_c;
            const int w_row = row_base + r;
            if (w_row < n_rows && col < n_cols) {
                if (transpose_output) {
                    y[col * n_rows + w_row] = sum[l];
                } else {
                    y[w_row * n_cols + col] = sum[l];
                }
            }
        }
    }
}

/// IQ4_XS × Q8_1 MMA wrapper
/// P1-A: 4-warp/block kernel 处理 64 rows/block (col_tile 由 grid.y 表达).
/// P3.1: n_rows 不是 64 倍数时, 用 4w kernel + row mask (grid.x 向上取整), 消除 1w fallback 路径.
///
/// 1w fallback (n_rows < 64) 路径仍保留用于 n_rows < 16 或奇数场景,
/// 但实际 decode/prefill workload 中 n_rows 始终是 16 倍数 (24576 = 64×384),
/// 4w path 是唯一被触发的路径.
int moe_cuda_dot_iq4xs_q8_1_mma(
    const void* weight,
    const unsigned char* x_mmq,
    float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    if (n_rows % 16 != 0) return -1;
    if (n_mmq_blocks != n_blocks * 2) return -1;
    if (n_rows <= 0 || n_blocks <= 0 || n_cols <= 0) return 0;

    if (n_rows % 64 == 0) {
        // P4: 2 col_tiles/block — 权重只读一次, grid.y 减半
        //   仅当 n_cols % 16 == 0 时启用 (attention q_b: n_cols=768 满足)
        const int n_col_tiles = (n_cols + 7) / 8;
        if (n_cols % 16 == 0 && n_col_tiles >= 2) {
            const int row_blocks = n_rows / 64;
            const int col_tile_blocks = (n_col_tiles + 1) / 2;
            dim3 grid(row_blocks, col_tile_blocks, 1);
            dim3 block(32, 4, 1);
            moe_cuda_dot_iq4xs_q8_1_mma_kernel_2ct<<<grid, block, 0, g_moe_cuda_stream>>>(
                (const unsigned char*)weight, x_mmq, y, n_rows, n_cols, n_blocks, n_mmq_blocks,
                transpose_output);
        } else {
            // 原始路径: 1 col_tile/block
            const int row_blocks = n_rows / 64;
            dim3 grid(row_blocks, n_col_tiles, 1);
            dim3 block(32, 4, 1);
            moe_cuda_dot_iq4xs_q8_1_mma_kernel<<<grid, block, 0, g_moe_cuda_stream>>>(
                (const unsigned char*)weight, x_mmq, y, n_rows, n_cols, n_blocks, n_mmq_blocks,
                transpose_output);
        }
    } else {
        // P3.1: 4w path 配合 row mask, 处理 n_rows % 64 != 0 但 n_rows % 16 == 0 场景.
        // n_row_blocks 向上取整, 越界 row 在 kernel 内被 mask (不写 y, weight load 用 zero smem).
        const int row_blocks = (n_rows + 63) / 64;
        const int n_col_tiles = (n_cols + 7) / 8;
        dim3 grid(row_blocks, n_col_tiles, 1);
        dim3 block(32, 4, 1);   // 128 threads = 4 warps
        moe_cuda_dot_iq4xs_q8_1_mma_kernel<<<grid, block, 0, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_mmq, y, n_rows, n_cols, n_blocks, n_mmq_blocks,
            transpose_output);
    }
    return cudaGetLastError();
}

// ============================================================
// IQ3_S × Q8_1 Tensor Core MMA 内核
//   IQ3_S 块布局: d(f16,2B) + qs[64B] + qh[8B] + signs[32B] + scales[4B] = 110B
//   256 元素/块, 8 组 32 元素; 9-bit grid 索引查 c_iq3s_grid[512]
//   n_mmq_blocks = n_blocks * 2 (每 128 值为一个 mmq block)
// ============================================================
__global__ void moe_cuda_dot_iq3s_q8_1_mma_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_mmq,
    float* __restrict__ y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    const int row_base = blockIdx.x * 16;
    if (row_base >= n_rows) return;

    __shared__ int smem_A[16 * 8];

    const int n_col_tiles = (n_cols + 7) / 8;

    for (int col_tile = 0; col_tile < n_col_tiles; ++col_tile) {
        const int col_base = col_tile * 8;
        if (col_base >= n_cols) break;

        float sum[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

        // IQ3_S 每 block 256 个值；mma K=32，每 block 8 次迭代。
        for (int k0 = 0; k0 < n_blocks * QK_K; k0 += 32) {
            const int iq_block = k0 / QK_K;
            const int ib32 = (k0 % QK_K) / 32;  // 0..7

            // 解包 16 行 IQ3_S 量化值到共享内存
            // smem_A[16][8]: 每行 8 个 int32, 每个 int32 打包 4 个 int8 grid 值
            // 对 group ib32: c=2*l_in+grid_select (grid1 偶, grid2 奇)
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = threadIdx.x * 4 + l;
                const int r   = idx / 8;
                const int c   = idx % 8;
                if (r < 16) {
                    const int w_row = row_base + r;
                    const size_t block_offset = (size_t)w_row * n_blocks * IQ3_S_BLOCK_BYTES
                                              + (size_t)iq_block * IQ3_S_BLOCK_BYTES;
                    const unsigned char* block = weight + block_offset;
                    const unsigned char* qs = block + 2;          // 64B
                    const unsigned char* qh = qs + 64;             // 8B
                    const unsigned char* signs = qh + 8;           // 32B

                    const int l_in = c / 2;        // 0..3
                    const int grid_sel = c & 1;    // 0=grid1, 1=grid2

                    // 9-bit grid 索引: qs[ib32*8 + l_in*2 + grid_sel] | (qh bit) << 8
                    const int qs_idx = ib32 * 8 + l_in * 2 + grid_sel;
                    const int qh_bit = (qh[ib32] >> (2 * l_in + grid_sel)) & 1;
                    const int grid_idx = qs[qs_idx] | (qh_bit << 8);
                    uint32_t grid = c_iq3s_grid[grid_idx];

                    // 符号: signs[ib32*4 + l_in], 8 bits
                    // grid1 用 bits 0-3, grid2 用 bits 4-7
                    uint8_t signs_byte = signs[ib32 * 4 + l_in];
                    uint32_t signs_b = (uint32_t)signs_byte * 0x01010101u;
                    int v = apply_signs_branchless(
                        grid, signs_b,
                        grid_sel == 0 ? 0x08040201u : 0x80402010u);
                    smem_A[r * 8 + c] = v;
                }
            }
            __syncthreads();

            // ldmatrix 加载 A tile
            moe_tile_16_8_int A;
            {
                const int* smem_ptr = smem_A + (threadIdx.x % 16) * 8 + (threadIdx.x / 16) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
                    : "l"(smem_ptr));
            }

            // Load B tile from block_q8_1_mmq x
            moe_tile_8_8_int B;
            #pragma unroll
            for (int l = 0; l < B.ne; ++l) {
                const int local_col = B.get_i(l);
                const int col       = col_base + local_col;
                const int k_group   = B.get_j(l);
                if (col < n_cols) {
                    const int mmq_block = k0 / 128;
                    const int offset_in_mmq = (k0 % 128) / 4;
                    const size_t byte_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                             + 16 + (offset_in_mmq + k_group) * sizeof(int);
                    memcpy(&B.x[l], x_mmq + byte_offset, sizeof(int));
                } else {
                    B.x[l] = 0;
                }
            }

            // MMA accumulate int32
            moe_tile_16_8_int C;
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) C.x[l] = 0;
            moe_mma_m16n8k32(C, A, B);

            // Scale int32 result and accumulate to float
            // IQ3_S: db = d * (1 + 2 * sc_nibble)
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) {
                const int r = C.get_i(l);
                const int local_c = C.get_j(l);
                const int col = col_base + local_c;
                if (col >= n_cols) continue;

                const int w_row = row_base + r;
                const size_t block_offset = (size_t)w_row * n_blocks * IQ3_S_BLOCK_BYTES
                                          + (size_t)iq_block * IQ3_S_BLOCK_BYTES;
                const unsigned char* block = weight + block_offset;
                const float dW = __half2float(*(__half*)block);
                const unsigned char* scales = block + 2 + 64 + 8 + 32;  // block + 106
                int sc_nibble = (scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F;
                const float db = dW * (1.0f + 2.0f * (float)sc_nibble);

                const int mmq_block = k0 / 128;
                const int inner = (k0 % 128) / 32;
                const size_t x_scale_offset = (size_t)col * n_mmq_blocks * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + (size_t)mmq_block * MMQ_Q8_1_BLOCK_BYTES_MMQ
                                            + inner * sizeof(half2);
                const half2 ds = *(half2*)(x_mmq + x_scale_offset);
                const float dX = __half2float(__low2half(ds));

                sum[l] += (float)C.x[l] * db * dX;
            }
        }

        // Write output
        #pragma unroll
        for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
            const int r = moe_tile_16_8_int::get_i(l);
            const int local_c = moe_tile_16_8_int::get_j(l);
            const int col = col_base + local_c;
            const int w_row = row_base + r;
            if (w_row < n_rows && col < n_cols) {
                if (transpose_output) {
                    y[col * n_rows + w_row] = sum[l];
                } else {
                    y[w_row * n_cols + col] = sum[l];
                }
            }
        }
    }
}

/// IQ3_S × Q8_1 MMA wrapper
int moe_cuda_dot_iq3s_q8_1_mma(
    const void* weight,
    const unsigned char* x_mmq,
    float* y,
    int n_rows, int n_cols, int n_blocks, int n_mmq_blocks,
    bool transpose_output)
{
    if (n_rows % 16 != 0) return -1;
    if (n_mmq_blocks != n_blocks * 2) return -1;
    if (n_rows <= 0 || n_blocks <= 0 || n_cols <= 0) return 0;

    const int grid = n_rows / 16;
    moe_cuda_dot_iq3s_q8_1_mma_kernel<<<grid, 32, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_mmq, y, n_rows, n_cols, n_blocks, n_mmq_blocks,
        transpose_output);
    return cudaGetLastError();
}

// 前向声明 (定义在文件后部)
__global__ void moe_cuda_silu_mul_inplace_batch_kernel(
    float* __restrict__ gate, const float* __restrict__ up, int n);
__global__ void moe_cuda_dot_iq3xxs_q8_1_multi_expert_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks, int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks);
__global__ void moe_cuda_dot_iq3s_q8_1_multi_expert_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks, int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks);



// ============================================================
// MoE FFN DP4A batch wrapper (旧路径，保留用于对比):
//   对标 llama-cli mul_mat_vec_q (MMVQ): Q8_1 预量化 + DP4A 整数点积
// ============================================================

extern "C" int moe_cuda_expert_ffn_iq_mma_moe_batch(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int gate_iq_dtype, int down_iq_dtype,
    const int* expert_indices, int n_experts,
    unsigned char* x_q8_scratch, unsigned char* x_mmq_scratch,
    unsigned char* act_q8_scratch, unsigned char* act_mmq_scratch)
{
    (void)x_mmq_scratch;
    (void)act_mmq_scratch;

    // Step 1: quantize x → Q8_1 (float → int8)
    int n_q8_blocks_x = n_blocks_x * 8;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_x, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_x);

    // Step 2: gate = W_gate[e] @ x_q8 (DP4A, shared x_q8)
    {
        int threads = 128;
        int smem = (threads >> 5) * sizeof(float);
        dim3 grid(n_ff_exp, n_experts);
        if (gate_iq_dtype == 0) {
            moe_cuda_dot_iq3xxs_q8_1_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
                (const unsigned char*)gate_w, x_q8_scratch, scratch,
                n_blocks_x, n_ff_exp, expert_indices, 0);
        } else if (gate_iq_dtype == 1) {
            moe_cuda_dot_iq3s_q8_1_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
                (const unsigned char*)gate_w, x_q8_scratch, scratch,
                n_blocks_x, n_ff_exp, expert_indices, 0);
        }
    }

    // Step 3: up = W_up[e] @ x_q8 (DP4A, shared x_q8, output offset = n_experts * n_ff_exp)
    {
        int threads = 128;
        int smem = (threads >> 5) * sizeof(float);
        dim3 grid(n_ff_exp, n_experts);
        float* up_out = scratch + n_experts * n_ff_exp;
        if (gate_iq_dtype == 0) {
            moe_cuda_dot_iq3xxs_q8_1_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
                (const unsigned char*)up_w, x_q8_scratch, up_out,
                n_blocks_x, n_ff_exp, expert_indices, 0);
        } else if (gate_iq_dtype == 1) {
            moe_cuda_dot_iq3s_q8_1_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
                (const unsigned char*)up_w, x_q8_scratch, up_out,
                n_blocks_x, n_ff_exp, expert_indices, 0);
        }
    }

    // Step 4: act = SiLU(gate) * up (in-place on gate 区域)
    {
        float* up_out = scratch + n_experts * n_ff_exp;
        int threads = 256;
        int blocks_x = (n_ff_exp + threads - 1) / threads;
        dim3 silu_grid(blocks_x, n_experts);
        moe_cuda_silu_mul_inplace_batch_kernel<<<silu_grid, threads, 0, g_moe_cuda_stream>>>(
            scratch, up_out, n_ff_exp);
    }

    // Step 5: quantize act → Q8_1 (per-expert)
    {
        int n_q8_blocks_act_per_expert = n_blocks_down * 8;
        int n_q8_blocks_act_total = n_experts * n_q8_blocks_act_per_expert;
        moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_act_total, 32, 0, g_moe_cuda_stream>>>(
            scratch, act_q8_scratch, n_q8_blocks_act_total);
    }

    // Step 6: down = W_down[e] @ act_q8 (DP4A, per-expert act_q8)
    {
        int threads = 128;
        int smem = (threads >> 5) * sizeof(float);
        dim3 grid(n_embd, n_experts);
        int x_q8_stride_blocks = n_blocks_down * 8;
        if (down_iq_dtype == 0) {
            moe_cuda_dot_iq3xxs_q8_1_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, x_q8_stride_blocks);
        } else if (down_iq_dtype == 1) {
            moe_cuda_dot_iq3s_q8_1_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, x_q8_stride_blocks);
        }
    }

    return cudaGetLastError();
}

// ============================================================
// IQ4_XS warp 内核: 256 元素/块, 136 字节/块
//   每个 warp 处理一个块，每条 lane 处理 8 元素
//   布局: d(f16,2B) + scales_h(u16,2B) + scales_l[4B] + qs[128B]
//   8 个 32 元素子块，每个用 16 字节 qs
// ============================================================
__global__ void moe_cuda_dot_iq4xs_batch_kernel_warp(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = weight + (size_t)row * n_blocks * IQ4_XS_BLOCK_BYTES + blk * IQ4_XS_BLOCK_BYTES;

        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);

        uint16_t scales_h = 0;
        if (lane == 0) {
            scales_h = *(const uint16_t*)(block + 2);
        }
        scales_h = __shfl_sync(0xFFFFFFFF, scales_h, 0);

        const unsigned char* scales_l = block + 4;
        const unsigned char* qs = block + 8;

        // P1-A2: 向量化 nibble 查表 (1 uint32_t load → 8 nibbles → 8 int8 kvalues)
        int ib = lane >> 2;        // 0..7, 子块索引
        int l_in = lane & 3;       // 0..3, 子块内 lane
        int x_lo_base = blk * QK_K + ib * 32 + l_in * 4;
        int x_hi_base = x_lo_base + 16;

        // ls = (scales_l[ib/2] >> 4*(ib%2)) & 0xf | ((scales_h >> 2*ib) & 3) << 4
        int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
               | (((scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * ((float)ls - 32.0f);

        // 向量化加载 4 字节 = 8 nibbles
        const unsigned char* q = qs + ib * 16 + l_in * 4;
        uint32_t q_packed;
        memcpy(&q_packed, q, 4);

        // 一次查表得到 8 int8 kvalues (按 nibble 顺序: 0..3=lo nibbles of q[0..3], 4..7=hi nibbles of q[0..3])
        int8_t kvs[8];
        kvs[0] = c_kvalues_iq4nl[(q_packed >>  0) & 0xF];
        kvs[1] = c_kvalues_iq4nl[(q_packed >>  4) & 0xF];
        kvs[2] = c_kvalues_iq4nl[(q_packed >>  8) & 0xF];
        kvs[3] = c_kvalues_iq4nl[(q_packed >> 12) & 0xF];
        kvs[4] = c_kvalues_iq4nl[(q_packed >> 16) & 0xF];
        kvs[5] = c_kvalues_iq4nl[(q_packed >> 20) & 0xF];
        kvs[6] = c_kvalues_iq4nl[(q_packed >> 24) & 0xF];
        kvs[7] = c_kvalues_iq4nl[(q_packed >> 28) & 0xF];

        // 向量化加载 8 个 x 值 (4 lo + 4 hi) — 使用 __ldg 缓存只读
        float4 x_lo = *reinterpret_cast<const float4*>(__builtin_assume_aligned(x + x_lo_base, 16));
        float4 x_hi = *reinterpret_cast<const float4*>(__builtin_assume_aligned(x + x_hi_base, 16));

        // P1-A2: 8 FMA 顺序展开 — 顺序与原 (lo0,hi0,lo1,hi1,...) 一致
        float block_partial = 0.0f;
        block_partial = fmaf(dl * (float)kvs[0], x_lo.x, block_partial);  // lo0
        block_partial = fmaf(dl * (float)kvs[1], x_hi.x, block_partial);  // hi0
        block_partial = fmaf(dl * (float)kvs[2], x_lo.y, block_partial);  // lo1
        block_partial = fmaf(dl * (float)kvs[3], x_hi.y, block_partial);  // hi1
        block_partial = fmaf(dl * (float)kvs[4], x_lo.z, block_partial);  // lo2
        block_partial = fmaf(dl * (float)kvs[5], x_hi.z, block_partial);  // hi2
        block_partial = fmaf(dl * (float)kvs[6], x_lo.w, block_partial);  // lo3
        block_partial = fmaf(dl * (float)kvs[7], x_hi.w, block_partial);  // hi3

        // Warp 内归约
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

int moe_cuda_dot_iq4xs_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    int n_warps = n_blocks < 32 ? n_blocks : 32;
    int threads = n_warps * 32;
    int smem = n_warps * sizeof(float);
    moe_cuda_dot_iq4xs_batch_kernel_warp<<<n_rows, threads, smem, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

// ============================================================
// IQ3_XXS warp 内核: 256 元素/块, 98 字节/块
//   布局: d(f16,2B) + qs[96B] = qs_data[64B] + scales_and_signs[32B]
//   8 个 32 元素子块，每子块 8B qs + 4B scale_sign
//   grid 查表: iq3xxs_grid[256], 符号: ksigns_iq2xs[128]
// ============================================================
__global__ void moe_cuda_dot_iq3xxs_batch_kernel_warp(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = weight + (size_t)row * n_blocks * IQ3_XXS_BLOCK_BYTES + blk * IQ3_XXS_BLOCK_BYTES;

        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);

        const unsigned char* qs_data = block + 2;           // 64 字节
        const unsigned char* scales_and_signs = qs_data + 64; // 32 字节

        // 每条 lane 处理 8 个元素: 256/32 = 8
        // 8 个 32 元素子块, 每子块 4 组(l=0..3) × 8 元素
        // lane l → 子块 ib32 = l/4, 组 l_in = l%4
        int ib32 = lane >> 2;     // 0..7
        int l_in = lane & 3;      // 0..3
        int x_off = blk * QK_K + lane * 8;

        // 读取 aux32 (4 字节, LE)
        // 注意: IQ3_XXS_BLOCK_BYTES=98 不是 4 的倍数, scales_and_signs=block+66
        // 当 block 起始地址非 4 字节对齐时, 直接 uint32_t* 强转会触发
        // cudaErrorMisalignedAddress (716). 使用 memcpy 安全读取未对齐数据.
        uint32_t aux32;
        memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;

        // signs = ksigns[(aux32 >> (7*l_in)) & 127]
        uint8_t signs = c_ksigns_iq2xs[(aux32 >> (7 * l_in)) & 127];

        // grid1 = iq3xxs_grid[qs_data[ib32*8 + l_in*2]]
        // grid2 = iq3xxs_grid[qs_data[ib32*8 + l_in*2 + 1]]
        const unsigned char* grid1 = (const unsigned char*)(c_iq3xxs_grid + qs_data[ib32 * 8 + l_in * 2]);
        const unsigned char* grid2 = (const unsigned char*)(c_iq3xxs_grid + qs_data[ib32 * 8 + l_in * 2 + 1]);

        float block_partial = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float s1 = (signs & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
            float s2 = (signs & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
            block_partial += db * (float)grid1[j] * s1 * x[x_off + j];
            block_partial += db * (float)grid2[j] * s2 * x[x_off + j + 4];
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

int moe_cuda_dot_iq3xxs_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    int n_warps = n_blocks < 32 ? n_blocks : 32;
    int threads = n_warps * 32;
    int smem = n_warps * sizeof(float);
    moe_cuda_dot_iq3xxs_batch_kernel_warp<<<n_rows, threads, smem, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

// ============================================================
// IQ3_S warp 内核: 256 元素/块, 110 字节/块
//   布局: d(f16,2B) + qs[64B] + qh[8B] + signs[32B] + scales[4B]
//   每 2 个 32 元素子块共用 1 个 scale 字节
//   grid 查表: iq3s_grid[512] (9-bit 索引)
// ============================================================
__global__ void moe_cuda_dot_iq3s_batch_kernel_warp(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = weight + (size_t)row * n_blocks * IQ3_S_BLOCK_BYTES + blk * IQ3_S_BLOCK_BYTES;

        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);

        const unsigned char* qs = block + 2;          // 64 字节
        const unsigned char* qh = qs + 64;             // 8 字节
        const unsigned char* signs = qh + 8;           // 32 字节
        const unsigned char* scales = signs + 32;      // 4 字节

        // 每条 lane 处理 8 个元素
        // 8 个 32 元素子块 (ib32=0..7), 每 2 个共用 1 个 scale 字节
        // lane l → ib32 = l/4, l_in = l%4
        int ib32 = lane >> 2;     // 0..7
        int l_in = lane & 3;      // 0..3
        int x_off = blk * QK_K + lane * 8;

        // db = d * (1 + 2*(scales[ib32/2] >> (4*(ib32%2)) & 0xf))
        int sc_nibble = (scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F;
        float db = d * (1.0f + 2.0f * (float)sc_nibble);

        // qh 字节: 每 2 个 ib32 共用 1 个 qh 字节对
        // ib32=0,1 → qh[0], qh[1]; ib32=2,3 → qh[2], qh[3]; ...
        // ib32 偶数用 qh[ib32], 奇数用 qh[ib32]... 实际上看 C 代码:
        //   ib32 循环 step 2, qh 每次 += 2
        //   ib32=0: qh[0], ib32=1: qh[1]
        //   ib32=2: qh[2], ib32=3: qh[3]
        // 所以 qh_byte_idx = ib32
        uint8_t qh_byte = qh[ib32];

        // grid 索引: qs[ib32*8 + l_in*2] | ((qh_byte >> (2*l_in)) & 1) << 8
        int qs_base = ib32 * 8 + l_in * 2;
        int idx1 = qs[qs_base] | (((qh_byte >> (2 * l_in)) & 1) << 8);
        int idx2 = qs[qs_base + 1] | (((qh_byte >> (2 * l_in + 1)) & 1) << 8);

        const unsigned char* grid1 = (const unsigned char*)(c_iq3s_grid + idx1);
        const unsigned char* grid2 = (const unsigned char*)(c_iq3s_grid + idx2);

        // signs: 每 ib32 有 4 字节, signs[ib32*4 + l_in]
        uint8_t signs_byte = signs[ib32 * 4 + l_in];

        float block_partial = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float s1 = (signs_byte & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
            float s2 = (signs_byte & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
            block_partial += db * (float)grid1[j] * s1 * x[x_off + j];
            block_partial += db * (float)grid2[j] * s2 * x[x_off + j + 4];
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = smem[0];
    }
}

int moe_cuda_dot_iq3s_batch_warp(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    int n_warps = n_blocks < 32 ? n_blocks : 32;
    int threads = n_warps * 32;
    int smem = n_warps * sizeof(float);
    moe_cuda_dot_iq3s_batch_kernel_warp<<<n_rows, threads, smem, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks);
    return cudaGetLastError();
}

// ============================================================
// Batched SiLU * up (in-place on gate): gate[e*n + i] = silu(gate[e*n + i]) * up[e*n + i]
//   用于批量专家 FFN: 1 次 launch 处理所有专家，替代 per-expert 多次 silu_mul 调用。
//   Grid: dim3((n + 255) / 256, n_experts), Block: 256
//   gate/up 均为 [n_experts * n] 连续布局，相同 stride。
// ============================================================
__global__ void moe_cuda_silu_mul_inplace_batch_kernel(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n)
{
    int expert = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int idx = expert * n + i;
        float g = gate[idx];
        float u = up[idx];
        // SiLU(x) = x / (1 + exp(-x))
        gate[idx] = g * (1.0f / (1.0f + expf(-g))) * u;
    }
}

int moe_cuda_silu_mul_inplace_batch(
    float* gate, const float* up, int n, int n_experts)
{
    if (n <= 0 || n_experts <= 0) return 0;
    int threads = 256;
    int blocks_x = (n + threads - 1) / threads;
    dim3 grid(blocks_x, n_experts);
    moe_cuda_silu_mul_inplace_batch_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(gate, up, n);
    return cudaGetLastError();
}

// ============================================================
// Multi-expert batch IQ 内核 (常驻 MoE 层批量化)
//   grid: dim3(n_rows_per_expert, n_experts)
//   blockIdx.y = expert_local, expert_idx = expert_indices[expert_local]
//   weight: 3D tensor [n_experts_total, n_rows, n_blocks] 连续存储
//   x_stride = 0: 共享 x (gate/up); x_stride > 0: per-expert x (down 的 act)
//   y[expert_local * n_rows_per_expert + row] = dot(weight[expert_idx, row, :], x)
//
// 消除路由结果下载 sync + per-expert kernel launch 开销:
//   旧路径: 4 专家 × 5 kernel (gate/up/silu/down/axpy) + 1 sync = 21 次串行
//   新路径: gate_batch + up_batch + silu_batch + down_batch + axpy_batch = 5 次, 0 sync
// ============================================================

// IQ4_NL multi-expert: 32 elem/block, lane 0..15 低 nibble, 16..31 高 nibble
__global__ void moe_cuda_dot_iq4nl_batch_warp_multi_expert_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_stride)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * IQ4_NL_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ4_NL_BLOCK_BYTES;
    const float* x_expert = x + (size_t)expert_local * x_stride;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * IQ4_NL_BLOCK_BYTES;

        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);

        int byte_idx = lane & 15;
        int shift = (lane < 16) ? 0 : 4;
        int nibble = (block[2 + byte_idx] >> shift) & 0x0F;
        float q = (float)c_kvalues_iq4nl[nibble];

        float block_partial = d * q * x_expert[blk * QK4_NL + lane];

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

// IQ4_XS multi-expert: 256 elem/block, 每 lane 8 元素
__global__ void moe_cuda_dot_iq4xs_batch_warp_multi_expert_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_stride)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * IQ4_XS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ4_XS_BLOCK_BYTES;
    const float* x_expert = x + (size_t)expert_local * x_stride;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * IQ4_XS_BLOCK_BYTES;

        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);

        uint16_t scales_h = 0;
        if (lane == 0) {
            scales_h = *(const uint16_t*)(block + 2);
        }
        scales_h = __shfl_sync(0xFFFFFFFF, scales_h, 0);

        const unsigned char* scales_l = block + 4;
        const unsigned char* qs = block + 8;

        int ib = lane >> 2;
        int l_in = lane & 3;
        int x_lo_base = blk * QK_K + ib * 32 + l_in * 4;
        int x_hi_base = x_lo_base + 16;

        int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
               | (((scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * ((float)ls - 32.0f);

        const unsigned char* q = qs + ib * 16 + l_in * 4;

        float block_partial = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int nibble_lo = q[k] & 0x0F;
            int nibble_hi = (q[k] >> 4) & 0x0F;
            block_partial += dl * (float)c_kvalues_iq4nl[nibble_lo] * x_expert[x_lo_base + k];
            block_partial += dl * (float)c_kvalues_iq4nl[nibble_hi] * x_expert[x_hi_base + k];
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

__global__ void moe_cuda_dot_iq3xxs_batch_warp_multi_expert_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_stride)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * IQ3_XXS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_BLOCK_BYTES;
    const float* x_expert = x + (size_t)expert_local * x_stride;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * IQ3_XXS_BLOCK_BYTES;

        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);

        const unsigned char* qs_data = block + 2;
        const unsigned char* scales_and_signs = qs_data + 64;

        int ib32 = lane >> 2;
        int l_in = lane & 3;
        int x_off = blk * QK_K + lane * 8;

        uint32_t aux32;
        memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;

        uint8_t signs = c_ksigns_iq2xs[(aux32 >> (7 * l_in)) & 127];

        const unsigned char* grid1 = (const unsigned char*)(c_iq3xxs_grid + qs_data[ib32 * 8 + l_in * 2]);
        const unsigned char* grid2 = (const unsigned char*)(c_iq3xxs_grid + qs_data[ib32 * 8 + l_in * 2 + 1]);

        float block_partial = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float s1 = (signs & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
            float s2 = (signs & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
            block_partial += db * (float)grid1[j] * s1 * x_expert[x_off + j];
            block_partial += db * (float)grid2[j] * s2 * x_expert[x_off + j + 4];
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

__global__ void moe_cuda_dot_iq3xxs_q8_1_multi_expert_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * IQ3_XXS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_BLOCK_BYTES;

    const unsigned char* x_q8_expert = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * IQ3_XXS_BLOCK_BYTES;

        float dW = 0.0f;
        if (lane == 0) {
            dW = __half2float(*(__half*)block);
        }
        dW = __shfl_sync(0xFFFFFFFF, dW, 0);

        const unsigned char* qs_data = block + 2;
        const unsigned char* scales_and_signs = qs_data + 64;

        const int iqs = lane / 2;
        int sumi = 0;

        uint32_t aux32;
        memcpy(&aux32, scales_and_signs + 4 * iqs, 4);

        #pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t grid1 = c_iq3xxs_grid[qs_data[iqs * 8 + l0 + 0]];
            const uint32_t grid2 = c_iq3xxs_grid[qs_data[iqs * 8 + l0 + 1]];

            const uint32_t signs = unpack_ksigns(aux32 >> (7 * iqs));

            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid_l = __vsub4(grid1 ^ signs0, signs0);

            const int u0 = get_int_b4(x_q8_expert + blk * QK8_1_BLOCK_BYTES + 4, l0 + 0);

            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid_h = __vsub4(grid2 ^ signs1, signs1);

            const int u1 = get_int_b4(x_q8_expert + blk * QK8_1_BLOCK_BYTES + 4, l0 + 1);

            sumi = __dp4a(grid_l, u0, sumi);
            sumi = __dp4a(grid_h, u1, sumi);
        }

        const int ls = aux32 >> 28;
        sumi = (ls * sumi + sumi / 2) / 2;

        const float dX = __half2float(*(__half*)(x_q8_expert + blk * QK8_1_BLOCK_BYTES));
        partial += dW * dX * (float)sumi;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

__global__ void moe_cuda_dot_iq3s_batch_warp_multi_expert_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_stride)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * IQ3_S_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_S_BLOCK_BYTES;
    const float* x_expert = x + (size_t)expert_local * x_stride;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * IQ3_S_BLOCK_BYTES;

        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);

        const unsigned char* qs = block + 2;
        const unsigned char* qh = qs + 64;
        const unsigned char* signs = qh + 8;
        const unsigned char* scales = signs + 32;

        int ib32 = lane >> 2;
        int l_in = lane & 3;
        int x_off = blk * QK_K + lane * 8;

        int sc_nibble = (scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F;
        float db = d * (1.0f + 2.0f * (float)sc_nibble);

        uint8_t qh_byte = qh[ib32];

        int qs_base = ib32 * 8 + l_in * 2;
        int idx1 = qs[qs_base] | (((qh_byte >> (2 * l_in)) & 1) << 8);
        int idx2 = qs[qs_base + 1] | (((qh_byte >> (2 * l_in + 1)) & 1) << 8);

        const unsigned char* grid1 = (const unsigned char*)(c_iq3s_grid + idx1);
        const unsigned char* grid2 = (const unsigned char*)(c_iq3s_grid + idx2);

        uint8_t signs_byte = signs[ib32 * 4 + l_in];

        float block_partial = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float s1 = (signs_byte & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
            float s2 = (signs_byte & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
            block_partial += db * (float)grid1[j] * s1 * x_expert[x_off + j];
            block_partial += db * (float)grid2[j] * s2 * x_expert[x_off + j + 4];
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

__global__ void moe_cuda_dot_iq3s_q8_1_multi_expert_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks)
{
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * IQ3_S_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_S_BLOCK_BYTES;

    const unsigned char* x_q8_expert = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    float partial = 0.0f;

    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = row_data + blk * IQ3_S_BLOCK_BYTES;

        float dW = 0.0f;
        if (lane == 0) {
            dW = __half2float(*(__half*)block);
        }
        dW = __shfl_sync(0xFFFFFFFF, dW, 0);

        const unsigned char* qs = block + 2;
        const unsigned char* qh = qs + 64;
        const unsigned char* signs = qh + 8;

        const int iqs = lane / 2;
        const int qh_byte = qh[iqs];

        int sumi = 0;
        #pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int idx1 = qs[iqs * 8 + l0 + 0] | (((qh_byte >> (8 - l0)) & 1) << 8);
            const int idx2 = qs[iqs * 8 + l0 + 1] | (((qh_byte >> (7 - l0)) & 1) << 8);

            const uint32_t grid1 = c_iq3s_grid[idx1];
            const uint32_t grid2 = c_iq3s_grid[idx2];

            const uint8_t signs_byte = signs[iqs * 4 + l0 / 2];
            const int signs0 = __vcmpne4(
                (((signs_byte & 0x03) << 7) | ((signs_byte & 0x0C) << 21)), 0);
            const int signs1 = __vcmpne4(
                (((signs_byte & 0x30) << 3) | ((signs_byte & 0xC0) << 17)), 0);

            const int grid_l = __vsub4(grid1 ^ signs0, signs0);
            const int grid_h = __vsub4(grid2 ^ signs1, signs1);

            const int u0 = get_int_b4(x_q8_expert + blk * QK8_1_BLOCK_BYTES + 4, l0 + 0);
            const int u1 = get_int_b4(x_q8_expert + blk * QK8_1_BLOCK_BYTES + 4, l0 + 1);

            sumi = __dp4a(grid_l, u0, sumi);
            sumi = __dp4a(grid_h, u1, sumi);
        }

        const float dX = __half2float(*(__half*)(x_q8_expert + blk * QK8_1_BLOCK_BYTES));
        partial += dW * dX * (float)sumi;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    int n_warps_pow2 = 1;
    while (n_warps_pow2 < n_warps) n_warps_pow2 <<= 1;
    for (int offset = n_warps_pow2 >> 1; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < n_warps) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[expert_local * n_rows_per_expert + row] = smem[0];
    }
}

// ============================================================
// Multi-expert batch IQ wrapper 函数
//   n_blocks: 每行 block 数; n_rows_per_expert: 每专家输出行数
//   expert_indices: [n_experts] i32 device array
//   x_stride: 0=共享 x (gate/up), >0=per-expert x (down, stride=n_ff_exp)
//   y: [n_experts * n_rows_per_expert] f32 contiguous
// ============================================================

int moe_cuda_dot_iq4nl_batch_warp_multi_expert(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows_per_expert,
    const int* expert_indices, int n_experts, int x_stride)
{
    if (n_rows_per_expert <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    int n_warps = n_blocks < 32 ? n_blocks : 32;
    int threads = n_warps * 32;
    int smem = n_warps * sizeof(float);
    dim3 grid(n_rows_per_expert, n_experts);
    moe_cuda_dot_iq4nl_batch_warp_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks, n_rows_per_expert,
        expert_indices, x_stride);
    return cudaGetLastError();
}

int moe_cuda_dot_iq4xs_batch_warp_multi_expert(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows_per_expert,
    const int* expert_indices, int n_experts, int x_stride)
{
    if (n_rows_per_expert <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    int n_warps = n_blocks < 32 ? n_blocks : 32;
    int threads = n_warps * 32;
    int smem = n_warps * sizeof(float);
    dim3 grid(n_rows_per_expert, n_experts);
    moe_cuda_dot_iq4xs_batch_warp_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks, n_rows_per_expert,
        expert_indices, x_stride);
    return cudaGetLastError();
}

int moe_cuda_dot_iq3xxs_batch_warp_multi_expert(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows_per_expert,
    const int* expert_indices, int n_experts, int x_stride)
{
    if (n_rows_per_expert <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    int n_warps = n_blocks < 32 ? n_blocks : 32;
    int threads = n_warps * 32;
    int smem = n_warps * sizeof(float);
    dim3 grid(n_rows_per_expert, n_experts);
    moe_cuda_dot_iq3xxs_batch_warp_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks, n_rows_per_expert,
        expert_indices, x_stride);
    return cudaGetLastError();
}

int moe_cuda_dot_iq3s_batch_warp_multi_expert(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows_per_expert,
    const int* expert_indices, int n_experts, int x_stride)
{
    if (n_rows_per_expert <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    int n_warps = n_blocks < 32 ? n_blocks : 32;
    int threads = n_warps * 32;
    int smem = n_warps * sizeof(float);
    dim3 grid(n_rows_per_expert, n_experts);
    moe_cuda_dot_iq3s_batch_warp_multi_expert_kernel<<<grid, threads, smem, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y, n_blocks, n_rows_per_expert,
        expert_indices, x_stride);
    return cudaGetLastError();
}

// ============================================================
// 高效 IQ MMVQ MoE 内核 (decode 阶段矩阵-向量量化乘)
//   设计目标: 替代 decode 时低效的 multi-warp shared-memory 归约,
//            采用单 warp/row 的精简布局, 每个 warp 独立完成一行点积。
//   grid:  dim3(n_rows, n_experts)         — 每个 block 负责 (row, expert_local)
//   block: dim3(32, 1)                     — 一个 warp, 32 lane 协作归约
//   x_stride: 0 表示所有专家共享同一份 x (gate/up); >0 表示 per-expert x (down)
//   y: [n_experts * n_rows] f32 contiguous
// ============================================================

// 单个 IQ3_XXS block 与 f32 x 的点积 (warp 协作视角)
// 由同一个 warp 的 32 个 lane 同时调用, 每个 lane 负责 block 内一个 8 元子组,
// 返回本 lane 的子组部分和; 调用者负责 warp shuffle 归约得到整个 block 的和。
// block: IQ3_XXS_BLOCK_BYTES 字节量化块起始地址
// x: f32 输入起始地址, blk: block 索引 (用于 x 偏移)
__device__ __forceinline__ float vec_dot_iq3xxs_block_f32(
    const unsigned char* __restrict__ block,
    const float* __restrict__ x,
    int blk)
{
    // 所有 lane 读取同一份 d; 使用 memcpy 避免 IQ3_XXS_BLOCK_BYTES 非 2 幂对齐问题
    __half d_h;
    memcpy(&d_h, block, sizeof(__half));
    float d = __half2float(d_h);

    const unsigned char* qs_data = block + 2;
    const unsigned char* scales_and_signs = qs_data + 64;

    int lane = threadIdx.x;
    int ib32 = lane >> 2;     // 0..7
    int l_in = lane & 3;      // 0..3
    int x_off = blk * QK_K + lane * 8;

    uint32_t aux32;
    memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;

    uint8_t signs = c_ksigns_iq2xs[(aux32 >> (7 * l_in)) & 127];

    const unsigned char* grid1 = (const unsigned char*)(c_iq3xxs_grid + qs_data[ib32 * 8 + l_in * 2]);
    const unsigned char* grid2 = (const unsigned char*)(c_iq3xxs_grid + qs_data[ib32 * 8 + l_in * 2 + 1]);

    float block_partial = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float s1 = (signs & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
        float s2 = (signs & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
        block_partial += db * (float)grid1[j] * s1 * x[x_off + j];
        block_partial += db * (float)grid2[j] * s2 * x[x_off + j + 4];
    }
    return block_partial;
}

// ============================================================
// DP4A 版 vec_dot: Q8_1 x + __dp4a 整数点积 (对标 llama-cli)
//   每 IQ3_XXS block (256 元) = 8 Q8_1 blocks (32 元)
//   grid 值 0..62, 取反后 -62..62, 安全在 int8 范围内
//   符号应用用 __vcmpne4 + __vsub4 (字节级并行)
// ============================================================
__device__ __forceinline__ float vec_dot_iq3xxs_block_dp4a(
    const unsigned char* __restrict__ block,
    const unsigned char* __restrict__ x_q8,   // Q8_1 blocks, 每个 36B
    int blk)
{
    __half d_h;
    memcpy(&d_h, block, sizeof(__half));
    float d = __half2float(d_h);

    const unsigned char* qs_data = block + 2;
    const unsigned char* scales_and_signs = qs_data + 64;

    int lane = threadIdx.x & 31;
    int ib32 = lane >> 2;     // 0..7, 对应第 ib32 个 Q8_1 block
    int l_in = lane & 3;      // 0..3

    // Q8_1 block 索引: 每个 IQ3_XXS block 含 8 个 Q8_1 blocks
    const unsigned char* q8_blk = x_q8 + (blk * 8 + ib32) * QK8_1_BLOCK_BYTES;
    __half d8_h;
    memcpy(&d8_h, q8_blk, sizeof(__half));
    float d8 = __half2float(d8_h);
    const signed char* q8_qs = (const signed char*)(q8_blk + 4);

    uint32_t aux32;
    memcpy(&aux32, scales_and_signs + 4 * ib32, 4);

    // 8 个符号位广播到 32 位, 供 __vcmpne4 提取
    uint32_t signs_word = (uint32_t)c_ksigns_iq2xs[(aux32 >> (7 * l_in)) & 127];
    signs_word *= 0x01010101u;

    // grid 查找: 直接读为 int32 (4 字节)
    int grid1_packed = (int)c_iq3xxs_grid[qs_data[ib32 * 8 + l_in * 2]];
    int grid2_packed = (int)c_iq3xxs_grid[qs_data[ib32 * 8 + l_in * 2 + 1]];

    // 符号应用: __vsub4(grid ^ signs_mask, signs_mask)
    //   signs_mask 字节 = 0xFF → (grid^0xFF) - 0xFF = -grid
    //   signs_mask 字节 = 0x00 → grid - 0 = grid
    int signs0 = __vcmpne4(signs_word & 0x08040201, 0);
    int grid1_signed = __vsub4(grid1_packed ^ signs0, signs0);
    int signs1 = __vcmpne4(signs_word & 0x80402010, 0);
    int grid2_signed = __vsub4(grid2_packed ^ signs1, signs1);

    // Q8_1 x 值: 每组 4 个 int8, 打包为 int32
    int u0, u1;
    memcpy(&u0, q8_qs + l_in * 8, 4);
    memcpy(&u1, q8_qs + l_in * 8 + 4, 4);

    // DP4A: 4 路 int8 乘加
    int sumi = __dp4a(grid1_signed, u0, 0);
    sumi = __dp4a(grid2_signed, u1, sumi);

    // 与 llama.cpp 对齐: 整数截断方式应用 scale
    // sumi = (ls * sumi + sumi / 2) / 2
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;

    return d * d8 * (float)sumi;
}



__global__ void moe_cuda_mmvq_iq3xxs_moe_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,       // Q8_1 量化后的 x
    float* __restrict__ y,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int x_q8_stride_blocks)  // Q8_1 stride in blocks (per-expert)
{
    // v4: 单 warp 独立完成一行, block=(32,1)。
    //     对标 llama.cpp mul_mat_vec_q 默认布局 (nwarps=1, rows_per_block=1),
    //     提高每个 SM 可同时驻留的 block 数以隐藏全局内存延迟。
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const int expert_local = blockIdx.y;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices ? expert_indices[expert_local] : expert_local;
    const unsigned char* x_q8_ptr = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_BLOCK_BYTES;

    float partial = 0.0f;
    // 单个 warp 顺序覆盖本行全部 n_blocks
    for (int blk = 0; blk < n_blocks; ++blk) {
        // DP4A 点积: 每 lane 处理 8 元素, 2 次 __dp4a
        float block_partial = vec_dot_iq3xxs_block_dp4a(
            row_data + (size_t)blk * IQ3_XXS_BLOCK_BYTES, x_q8_ptr, blk);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        y[(size_t)expert_local * n_rows + row] = partial;
    }
}

int moe_cuda_mmvq_iq3xxs_moe(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, n_experts);
    dim3 threads(32, 1);  // 1 warp/row, 对标 llama.cpp 默认 MMVQ
    moe_cuda_mmvq_iq3xxs_moe_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y,
        n_blocks, n_rows, expert_indices, n_experts, x_q8_stride_blocks);
    return cudaGetLastError();
}

// 通用单矩阵 IQ3_XXS MMVQ（无 expert 维度，用于 attention q_b/output 等 decode 单 token 路径）
int moe_cuda_mmvq_iq3xxs(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    dim3 grid(n_rows, 1);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq3xxs_moe_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y,
        n_blocks, n_rows, nullptr, 1, 0);
    return cudaGetLastError();
}

// ============================================================
// IQ3_XXS MMVQ fused gate+up+SiLU 内核 (decode 阶段)
//   grid:  dim3(n_rows, n_experts)
//   block: dim3(32, 1) = 1 warp
//   单 warp 独立完成一行, 同时计算 gate 与 up 的点积, warp shuffle 归约后
//   输出 act = SiLU(gate) * up。
//   对标 llama.cpp mul_mat_vec_q ncols_dst=1 时默认的 1-warp/row 布局。
// ============================================================

__global__ void moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_kernel(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const unsigned char* __restrict__ x_q8,       // Q8_1 量化后的 x (每 IQ3_XXS block 对应 8 个 Q8_1 blocks)
    float* __restrict__ y,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int x_q8_stride_blocks)  // Q8_1 stride in blocks (0 = gate/up 共享 x)
{
    // v4: 单 warp 独立完成一行, block=(32,1)。
    //     与 mmvq_iq3xxs_moe_kernel 一致, 提高占用率。
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const int expert_local = blockIdx.y;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices[expert_local];
    // x_q8 stride: 0 表示 gate/up 共享同一份 x_q8
    const unsigned char* x_q8_ptr = (x_q8_stride_blocks == 0)
        ? x_q8
        : x_q8 + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    const unsigned char* gate_row = gate_weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_BLOCK_BYTES;
    const unsigned char* up_row = up_weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_BLOCK_BYTES;

    float partial_gate = 0.0f;
    float partial_up = 0.0f;
    // 单个 warp 顺序覆盖本行全部 n_blocks
    for (int blk = 0; blk < n_blocks; ++blk) {
        size_t off = (size_t)blk * IQ3_XXS_BLOCK_BYTES;
        // DP4A 点积: 每 lane 处理 8 元素, 2 次 __dp4a (对标 llama.cpp vec_dot_iq3_xxs_q8_1)
        float block_partial_gate = vec_dot_iq3xxs_block_dp4a(
            gate_row + off, x_q8_ptr, blk);
        float block_partial_up = vec_dot_iq3xxs_block_dp4a(
            up_row + off, x_q8_ptr, blk);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial_gate += __shfl_down_sync(0xFFFFFFFF, block_partial_gate, offset);
            block_partial_up += __shfl_down_sync(0xFFFFFFFF, block_partial_up, offset);
        }

        partial_gate += block_partial_gate;
        partial_up += block_partial_up;
    }

    if (lane == 0) {
        float silu_gate = partial_gate / (1.0f + expf(-partial_gate));
        y[(size_t)expert_local * n_rows + row] = silu_gate * partial_up;
    }
}

int moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu(
    const void* gate_w, const void* up_w,
    const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, n_experts);
    dim3 threads(32, 1);  // 1 warp/row, 对标 llama.cpp 默认 MMVQ
    moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8, y,
        n_blocks, n_rows, expert_indices, n_experts, x_q8_stride_blocks);
    return cudaGetLastError();
}

// ============================================================
// IQ3_XXS MMVQ fused down + weighted-sum (decode 阶段)
//   将 4 个专家的 down matvec 与 weighted sum 合并为单次 launch，
//   避免写出 [top_k, n_embd] 中间结果再单独 axpy 的冗余访存。
//   grid:  dim3(n_rows, 1)        -- 每行输出一个 block
//   block: dim3(32 * n_experts, 1) -- 每个 warp 负责一个专家
//   act_q8_stride_blocks: 每个专家在 act_q8 中占用的 Q8_1 block 数
// ============================================================

__global__ void moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_kernel(
    const unsigned char* __restrict__ down_weight,
    const unsigned char* __restrict__ act_q8,
    float* __restrict__ out,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int act_q8_stride_blocks,
    const float* __restrict__ expert_weights)
{
    extern __shared__ float s_partials[];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int expert_local = warp_id;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices[expert_local];
    const unsigned char* act_q8_ptr = act_q8
        + (size_t)expert_local * act_q8_stride_blocks * QK8_1_BLOCK_BYTES;
    const unsigned char* down_row = down_weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_BLOCK_BYTES;

    float partial = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        float block_partial = vec_dot_iq3xxs_block_dp4a(
            down_row + (size_t)blk * IQ3_XXS_BLOCK_BYTES, act_q8_ptr, blk);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        s_partials[warp_id] = partial;
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            sum += expert_weights[e] * s_partials[e];
        }
        out[row] += sum;
    }
}

int moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum(
    const void* down_w,
    const unsigned char* act_q8, float* out,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int act_q8_stride_blocks,
    const float* expert_weights)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, 1);
    dim3 threads(32 * n_experts, 1);
    int smem_bytes = n_experts * sizeof(float);
    moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_kernel<<<grid, threads, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)down_w, act_q8, out,
        n_blocks, n_rows, expert_indices, n_experts, act_q8_stride_blocks, expert_weights);
    return cudaGetLastError();
}

// ============================================================
// IQ3_XXS 权重预展开为 Q8_0-like MMQ 布局
//   将原始 98B IQ3_XXS block 展开为 288B:
//     - 256 个 int8 signed 量化值 (已应用 grid 和 sign)
//     - 8 个 float scale (每 32 元素一组, 预乘 d*(ls+0.5)*0.5)
//   后续 MMQ/MMVQ kernel 可直接用 DP4A 计算, 无需查表和符号处理,
//   与 llama.cpp 的 MMQ load_tiles 后共享 memory 布局对齐。
// ============================================================

#define IQ3_XXS_MMQ_BLOCK_BYTES 288  // 256B qs + 8*4B scales

__global__ void moe_cuda_transform_iq3xxs_to_mmq_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int n_blocks)
{
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= n_blocks) return;

    const unsigned char* block = src + (size_t)blk * IQ3_XXS_BLOCK_BYTES;
    unsigned char* out = dst + (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;

    float d = __half2float(*(__half*)block);
    const unsigned char* qs_data = block + 2;
    const unsigned char* scales_and_signs = qs_data + 64;

    int8_t* qs_out = (int8_t*)out;
    float* d_out = (float*)(out + 256);

    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32;
        memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
        int ls = aux32 >> 28;
        d_out[ib32] = d * (0.5f + (float)ls) * 0.5f;

        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t signs = unpack_ksigns((aux32 >> (7 * l)) & 0x7F);
            uint32_t grid1 = c_iq3xxs_grid[qs_data[ib32 * 8 + 2 * l]];
            uint32_t grid2 = c_iq3xxs_grid[qs_data[ib32 * 8 + 2 * l + 1]];

            int sg1 = apply_signs_branchless(grid1, signs, 0x08040201u);
            int sg2 = apply_signs_branchless(grid2, signs, 0x80402010u);

            int base = ib32 * 32 + l * 8;
            *(int*)&qs_out[base + 0] = sg1;
            *(int*)&qs_out[base + 4] = sg2;
        }
    }
}

// 展开后 IQ3_XXS block 与 Q8_1 sub-block 的点积 (单个 ib32)
__device__ __forceinline__ float dot_iq3xxs_mmq_block(
    const unsigned char* __restrict__ block_mmq,
    const unsigned char* __restrict__ q8_subblocks,
    int ib32)
{
    const int8_t* qs = (const int8_t*)block_mmq;
    float d = ((const float*)(block_mmq + 256))[ib32];

    const unsigned char* q8_block = q8_subblocks + ib32 * QK8_1_BLOCK_BYTES;
    float d8 = __half2float(*(__half*)q8_block);
    const signed char* q8_qs = (const signed char*)(q8_block + 4);

    int sumi = 0;
    int base = ib32 * 32;
    #pragma unroll
    for (int i = 0; i < 32; i += 4) {
        int g = *(const int*)&qs[base + i];
        int x = *(const int*)&q8_qs[i];
        sumi = __dp4a(g, x, sumi);
    }
    return d * d8 * (float)sumi;
}

// 展开后 IQ3_XXS MMVQ (decode 单 token, 1 warp/row)
__global__ void moe_cuda_mmvq_iq3xxs_mmq_kernel(
    const unsigned char* __restrict__ weight_mmq,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int x_q8_stride_blocks)
{
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const int expert_local = blockIdx.y;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices ? expert_indices[expert_local] : expert_local;
    const unsigned char* x_q8_ptr = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    const unsigned char* row_data = weight_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;

    float partial = 0.0f;
    // 单个 warp 顺序覆盖本行全部 n_blocks; 每个 block 内 8 个 ib32 由 lane 0..7 协作
    for (int blk = 0; blk < n_blocks; ++blk) {
        const unsigned char* block = row_data + (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;
        const unsigned char* q8_ptr = x_q8_ptr + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
        #pragma unroll
        for (int ib32 = lane; ib32 < 8; ib32 += 32) {
            partial += dot_iq3xxs_mmq_block(block, q8_ptr, ib32);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        y[(size_t)expert_local * n_rows + row] = partial;
    }
}

// 展开后 IQ3_XXS MMVQ fused gate+up+SiLU (decode 阶段)
__global__ void moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mmq_kernel(
    const unsigned char* __restrict__ gate_weight_mmq,
    const unsigned char* __restrict__ up_weight_mmq,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int x_q8_stride_blocks)
{
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const int expert_local = blockIdx.y;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices[expert_local];
    const unsigned char* x_q8_ptr = (x_q8_stride_blocks == 0)
        ? x_q8
        : x_q8 + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    const unsigned char* gate_row = gate_weight_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;
    const unsigned char* up_row = up_weight_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;

    float partial_gate = 0.0f;
    float partial_up = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        size_t off = (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;
        const unsigned char* q8_ptr = x_q8_ptr + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
        #pragma unroll
        for (int ib32 = lane; ib32 < 8; ib32 += 32) {
            partial_gate += dot_iq3xxs_mmq_block(gate_row + off, q8_ptr, ib32);
            partial_up   += dot_iq3xxs_mmq_block(up_row   + off, q8_ptr, ib32);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial_gate += __shfl_down_sync(0xFFFFFFFF, partial_gate, offset);
        partial_up   += __shfl_down_sync(0xFFFFFFFF, partial_up,   offset);
    }

    if (lane == 0) {
        float silu_gate = partial_gate / (1.0f + expf(-partial_gate));
        y[(size_t)expert_local * n_rows + row] = silu_gate * partial_up;
    }
}

// 展开后 IQ3_XXS down + weighted-sum MMVQ
__global__ void moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_mmq_kernel(
    const unsigned char* __restrict__ down_w_mmq,
    const unsigned char* __restrict__ act_q8,
    float* __restrict__ out,
    int n_blocks, int n_rows,
    const int* __restrict__ expert_indices, int n_experts,
    int act_q8_stride_blocks,
    const float* __restrict__ expert_weights)
{
    extern __shared__ float s_partials[];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x;

    if (warp_id >= n_experts) return;
    const int expert_local = warp_id;
    int expert_idx = expert_indices[expert_local];

    const unsigned char* x_q8_ptr = act_q8
        + (size_t)expert_local * act_q8_stride_blocks * QK8_1_BLOCK_BYTES;
    const unsigned char* row_data = down_w_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;

    float partial = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        const unsigned char* block = row_data + (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;
        const unsigned char* q8_ptr = x_q8_ptr + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
        #pragma unroll
        for (int ib32 = lane; ib32 < 8; ib32 += 32) {
            partial += dot_iq3xxs_mmq_block(block, q8_ptr, ib32);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        s_partials[warp_id] = partial;
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            sum += expert_weights[e] * s_partials[e];
        }
        out[row] += sum;
    }
}

// 通用单矩阵展开后 IQ3_XXS MMVQ (无 expert 维度)
int moe_cuda_mmvq_iq3xxs_mmq(
    const void* weight_mmq, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    dim3 grid(n_rows, 1);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq3xxs_mmq_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight_mmq, x_q8, y,
        n_blocks, n_rows, nullptr, 1, 0);
    return cudaGetLastError();
}

// Host 端转换函数: 一次性将原始 IQ3_XXS 权重展开为 MMQ 布局
extern "C" int moe_cuda_transform_iq3xxs_to_mmq(
    const void* src, void* dst, int n_blocks)
{
    if (n_blocks <= 0) return 0;
    int block_size = 256;
    int grid = (n_blocks + block_size - 1) / block_size;
    moe_cuda_transform_iq3xxs_to_mmq_kernel<<<grid, block_size, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)src, (unsigned char*)dst, n_blocks);
    return cudaGetLastError();
}

// 展开后 IQ3_XXS MoE gate+up fused
extern "C" int moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mmq(
    const void* gate_w_mmq, const void* up_w_mmq,
    const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, n_experts);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mmq_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)gate_w_mmq, (const unsigned char*)up_w_mmq,
        x_q8, y, n_blocks, n_rows, expert_indices, n_experts, x_q8_stride_blocks);
    return cudaGetLastError();
}

// 展开后 IQ3_XXS MoE down + weighted-sum
extern "C" int moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_mmq(
    const void* down_w_mmq,
    const unsigned char* act_q8, float* out,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int act_q8_stride_blocks,
    const float* expert_weights)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, 1);
    dim3 threads(32 * n_experts, 1);
    int smem_bytes = n_experts * sizeof(float);
    moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_mmq_kernel<<<grid, threads, smem_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)down_w_mmq, act_q8, out,
        n_blocks, n_rows, expert_indices, n_experts, act_q8_stride_blocks, expert_weights);
    return cudaGetLastError();
}

// ============================================================
// IQ3_XXS MMVQ 多 warps/row 变体 — 对标 llama.cpp mul_mat_vec_q
// 2 warps/row, 1 row/block, 64 threads
// warp 0 处理 blk 0..n_blocks/2-1, warp 1 处理 blk n_blocks/2..n_blocks-1
// n_blocks=8 时每 warp 处理 4 blocks, 每 thread 处理 1 block 的 8 ib32
// Cross-warp reduce via shared memory
// ============================================================

__global__ void moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_2w_kernel(
    const unsigned char* __restrict__ gate_weight_mmq,
    const unsigned char* __restrict__ up_weight_mmq,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int x_q8_stride_blocks)
{
    constexpr int N_WARPS = 2;
    constexpr int THREADS = 64;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int expert_local = blockIdx.y;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices[expert_local];
    const unsigned char* x_q8_ptr = (x_q8_stride_blocks == 0)
        ? x_q8
        : x_q8 + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    const unsigned char* gate_row = gate_weight_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;
    const unsigned char* up_row = up_weight_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;

    // 每 warp 处理 n_blocks/2 个连续 blocks
    int blocks_per_warp = (n_blocks + N_WARPS - 1) / N_WARPS;
    int blk_start = warp_id * blocks_per_warp;
    int blk_end = min(blk_start + blocks_per_warp, n_blocks);

    float partial_gate = 0.0f;
    float partial_up = 0.0f;
    for (int blk = blk_start; blk < blk_end; ++blk) {
        size_t off = (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;
        const unsigned char* q8_ptr = x_q8_ptr + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
        #pragma unroll
        for (int ib32 = lane; ib32 < 8; ib32 += 32) {
            partial_gate += dot_iq3xxs_mmq_block(gate_row + off, q8_ptr, ib32);
            partial_up   += dot_iq3xxs_mmq_block(up_row   + off, q8_ptr, ib32);
        }
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial_gate += __shfl_down_sync(0xFFFFFFFF, partial_gate, offset);
        partial_up   += __shfl_down_sync(0xFFFFFFFF, partial_up,   offset);
    }

    // Cross-warp reduce via shared memory
    __shared__ float smem_gate_up[N_WARPS * 2];  // [warp0_gate, warp0_up, warp1_gate, warp1_up]
    if (lane == 0) {
        smem_gate_up[warp_id * 2 + 0] = partial_gate;
        smem_gate_up[warp_id * 2 + 1] = partial_up;
    }
    __syncthreads();

    if (tid == 0) {
        float gate_sum = smem_gate_up[0] + smem_gate_up[2];
        float up_sum   = smem_gate_up[1] + smem_gate_up[3];
        float silu_gate = gate_sum / (1.0f + expf(-gate_sum));
        y[(size_t)expert_local * n_rows + row] = silu_gate * up_sum;
    }
}

// Down + weighted-sum, 2 warps/row 变体
// grid: (n_embd, 1), threads: 64 × n_experts_per_row
// 但 n_experts=4 → 256 threads 太多; 改为 grid (n_rows, n_experts), 64 threads
// 每个 block 处理 1 row × 1 expert, 2 warps/row
__global__ void moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_2w_kernel(
    const unsigned char* __restrict__ down_w_mmq,
    const unsigned char* __restrict__ act_q8,
    float* __restrict__ out,
    int n_blocks, int n_rows,
    const int* __restrict__ expert_indices, int n_experts,
    int act_q8_stride_blocks,
    const float* __restrict__ expert_weights)
{
    constexpr int N_WARPS = 2;
    constexpr int THREADS = 64;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int expert_local = blockIdx.y;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices[expert_local];
    const unsigned char* x_q8_ptr = act_q8
        + (size_t)expert_local * act_q8_stride_blocks * QK8_1_BLOCK_BYTES;
    const unsigned char* row_data = down_w_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;

    int blocks_per_warp = (n_blocks + N_WARPS - 1) / N_WARPS;
    int blk_start = warp_id * blocks_per_warp;
    int blk_end = min(blk_start + blocks_per_warp, n_blocks);

    float partial = 0.0f;
    for (int blk = blk_start; blk < blk_end; ++blk) {
        const unsigned char* block = row_data + (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;
        const unsigned char* q8_ptr = x_q8_ptr + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
        #pragma unroll
        for (int ib32 = lane; ib32 < 8; ib32 += 32) {
            partial += dot_iq3xxs_mmq_block(block, q8_ptr, ib32);
        }
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    // Cross-warp reduce
    __shared__ float smem_partials[N_WARPS];
    if (lane == 0) {
        smem_partials[warp_id] = partial;
    }
    __syncthreads();

    if (tid == 0) {
        float sum = smem_partials[0] + smem_partials[1];
        // atomicAdd 实现加权累加到 out[row]
        atomicAdd(&out[row], sum * expert_weights[expert_local]);
    }
}

// Host wrapper for 2W fused gate+up+silu
extern "C" int moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_2w(
    const void* gate_w_mmq, const void* up_w_mmq,
    const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, n_experts);
    dim3 threads(64, 1);
    moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_2w_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)gate_w_mmq, (const unsigned char*)up_w_mmq,
        x_q8, y, n_blocks, n_rows, expert_indices, n_experts, x_q8_stride_blocks);
    return cudaGetLastError();
}

// Host wrapper for 2W down + weighted-sum
extern "C" int moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_2w(
    const void* down_w_mmq,
    const unsigned char* act_q8, float* out,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int act_q8_stride_blocks,
    const float* expert_weights)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, n_experts);
    dim3 threads(64, 1);
    moe_cuda_mmvq_iq3xxs_moe_down_weighted_sum_2w_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)down_w_mmq, act_q8, out,
        n_blocks, n_rows, expert_indices, n_experts, act_q8_stride_blocks, expert_weights);
    return cudaGetLastError();
}

// ============================================================
// IQ3_XXS 预展开 MMVQ Tensor Core MMA 路径
//   使用 mma.sync.aligned.m16n8k32 一次计算 16 行 × 8 列,
//   decode 阶段 n_cols=1 时将同一输入向量复制 8 列, 仍可利用 Tensor Core
//   高吞吐; 相比 DP4A 减少指令数并避免 warp shuffle 归约。
// ============================================================

// 将预展开 IQ3_XXS 权重的 16 行 × 32 元素 (一个 ib32 组) 加载到 smem,
// 布局为 16 行 × 8 int32, 供 ldmatrix 读取。
// weight_base: 本 block 16 行的起始地址 (已加上 expert/row_base 偏移)
// n_rows: 总行数 (用于边界检查)
// blk: IQ3_XXS block 索引
// ib32: 组索引 0..7
// smem_A: [16 * 8] int
__device__ __forceinline__ void load_iq3xxs_mmq_tile_to_smem(
    const unsigned char* __restrict__ weight_base,
    int n_blocks, int n_rows, int blk, int ib32,
    int* __restrict__ smem_A)
{
    const int lane = threadIdx.x;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int idx = lane * 4 + l;
        const int r   = idx / 8;
        const int c   = idx % 8;
        if (r < 16) {
            const int w_row = blockIdx.x * 16 + r;
            if (w_row < n_rows) {
                const unsigned char* block = weight_base
                    + (size_t)r * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
                    + (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;
                const int8_t* qs = (const int8_t*)block;
                smem_A[r * 8 + c] = *(const int*)&qs[ib32 * 32 + c * 4];
            } else {
                smem_A[r * 8 + c] = 0;
            }
        }
    }
}

// 单矩阵预展开 IQ3_XXS MMVQ MMA (decode)
//   grid:  dim3((n_rows+15)/16, 1)
//   block: dim3(32, 1)
__global__ void moe_cuda_mmvq_iq3xxs_mmq_mma_kernel(
    const unsigned char* __restrict__ weight_mmq,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks, int n_rows,
    const int* __restrict__ expert_indices, int n_experts,
    int x_q8_stride_blocks)
{
    const int row_base = blockIdx.x * 16;
    const int expert_local = blockIdx.y;
    const int lane = threadIdx.x;

    if (row_base >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices ? expert_indices[expert_local] : expert_local;
    const unsigned char* x_q8_ptr = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    const unsigned char* weight_base = weight_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row_base * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;

    __shared__ int smem_A[16 * 8];
    float sum[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = 0; blk < n_blocks; ++blk) {
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            load_iq3xxs_mmq_tile_to_smem(weight_base, n_blocks, n_rows, blk, ib32, smem_A);
            __syncthreads();

            moe_tile_16_8_int A;
            {
                const int* smem_ptr = smem_A + (lane % 16) * 8 + (lane / 16) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
                    : "l"(smem_ptr));
            }

            const unsigned char* q8_block = x_q8_ptr
                + (size_t)(blk * 8 + ib32) * QK8_1_BLOCK_BYTES;
            const signed char* q8_qs = (const signed char*)(q8_block + 4);
            float dX = __half2float(*(__half*)q8_block);

            moe_tile_8_8_int B;
            #pragma unroll
            for (int l = 0; l < B.ne; ++l) {
                const int k_group = B.get_j(l);
                B.x[l] = *(const int*)&q8_qs[k_group * 4];
            }

            moe_tile_16_8_int C;
            #pragma unroll
            for (int l = 0; l < C.ne; ++l) C.x[l] = 0;
            moe_mma_m16n8k32(C, A, B);

            #pragma unroll
            for (int l = 0; l < C.ne; ++l) {
                const int r = C.get_i(l);
                const int w_row = row_base + r;
                if (w_row >= n_rows) continue;

                const unsigned char* block = weight_base
                    + (size_t)r * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
                    + (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;
                float dW = ((const float*)(block + 256))[ib32];

                sum[l] += (float)C.x[l] * dW * dX;
            }
        }
    }

    #pragma unroll
    for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
        const int r = moe_tile_16_8_int::get_i(l);
        const int local_c = moe_tile_16_8_int::get_j(l);
        const int w_row = row_base + r;
        // n_cols=1: 仅第一列有效, 其余列因 B 复制而数值相同
        if (w_row < n_rows && local_c == 0) {
            y[(size_t)expert_local * n_rows + w_row] = sum[l];
        }
    }
}

// 预展开 IQ3_XXS fused gate+up+SiLU MMA (decode)
//   grid:  dim3((n_rows+15)/16, n_experts)
//   block: dim3(32, 1)
__global__ void moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mma_kernel(
    const unsigned char* __restrict__ gate_weight_mmq,
    const unsigned char* __restrict__ up_weight_mmq,
    const unsigned char* __restrict__ x_q8,
    float* __restrict__ y,
    int n_blocks, int n_rows,
    const int* __restrict__ expert_indices, int n_experts,
    int x_q8_stride_blocks)
{
    const int row_base = blockIdx.x * 16;
    const int expert_local = blockIdx.y;
    const int lane = threadIdx.x;

    if (row_base >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices[expert_local];
    const unsigned char* x_q8_ptr = (x_q8_stride_blocks == 0)
        ? x_q8
        : x_q8 + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    const unsigned char* gate_base = gate_weight_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row_base * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;
    const unsigned char* up_base = up_weight_mmq
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
        + (size_t)row_base * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES;

    __shared__ int smem_A[16 * 8];
    float sum_gate[moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_up  [moe_tile_16_8_int::ne] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = 0; blk < n_blocks; ++blk) {
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            // Gate tile
            load_iq3xxs_mmq_tile_to_smem(gate_base, n_blocks, n_rows, blk, ib32, smem_A);
            __syncthreads();

            moe_tile_16_8_int A_gate;
            {
                const int* smem_ptr = smem_A + (lane % 16) * 8 + (lane / 16) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(A_gate.x[0]), "=r"(A_gate.x[1]), "=r"(A_gate.x[2]), "=r"(A_gate.x[3])
                    : "l"(smem_ptr));
            }

            const unsigned char* q8_block = x_q8_ptr
                + (size_t)(blk * 8 + ib32) * QK8_1_BLOCK_BYTES;
            const signed char* q8_qs = (const signed char*)(q8_block + 4);
            float dX = __half2float(*(__half*)q8_block);

            moe_tile_8_8_int B;
            #pragma unroll
            for (int l = 0; l < B.ne; ++l) {
                const int k_group = B.get_j(l);
                B.x[l] = *(const int*)&q8_qs[k_group * 4];
            }

            moe_tile_16_8_int C_gate;
            #pragma unroll
            for (int l = 0; l < C_gate.ne; ++l) C_gate.x[l] = 0;
            moe_mma_m16n8k32(C_gate, A_gate, B);

            // Up tile (复用 B, 只换 A)
            load_iq3xxs_mmq_tile_to_smem(up_base, n_blocks, n_rows, blk, ib32, smem_A);
            __syncthreads();

            moe_tile_16_8_int A_up;
            {
                const int* smem_ptr = smem_A + (lane % 16) * 8 + (lane / 16) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(A_up.x[0]), "=r"(A_up.x[1]), "=r"(A_up.x[2]), "=r"(A_up.x[3])
                    : "l"(smem_ptr));
            }

            moe_tile_16_8_int C_up;
            #pragma unroll
            for (int l = 0; l < C_up.ne; ++l) C_up.x[l] = 0;
            moe_mma_m16n8k32(C_up, A_up, B);

            #pragma unroll
            for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
                const int r = moe_tile_16_8_int::get_i(l);
                const int w_row = row_base + r;
                if (w_row >= n_rows) continue;

                const unsigned char* gate_block = gate_base
                    + (size_t)r * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
                    + (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;
                const unsigned char* up_block = up_base
                    + (size_t)r * n_blocks * IQ3_XXS_MMQ_BLOCK_BYTES
                    + (size_t)blk * IQ3_XXS_MMQ_BLOCK_BYTES;
                float dW_gate = ((const float*)(gate_block + 256))[ib32];
                float dW_up   = ((const float*)(up_block   + 256))[ib32];

                sum_gate[l] += (float)C_gate.x[l] * dW_gate * dX;
                sum_up[l]   += (float)C_up.x[l]   * dW_up   * dX;
            }
        }
    }

    #pragma unroll
    for (int l = 0; l < moe_tile_16_8_int::ne; ++l) {
        const int r = moe_tile_16_8_int::get_i(l);
        const int local_c = moe_tile_16_8_int::get_j(l);
        const int w_row = row_base + r;
        if (w_row < n_rows && local_c == 0) {
            float silu_gate = sum_gate[l] / (1.0f + expf(-sum_gate[l]));
            y[(size_t)expert_local * n_rows + w_row] = silu_gate * sum_up[l];
        }
    }
}

// Host wrappers for MMA MMVQ
int moe_cuda_mmvq_iq3xxs_mmq_mma(
    const void* weight_mmq, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    int grid_x = (n_rows + 15) / 16;
    dim3 grid(grid_x, 1);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq3xxs_mmq_mma_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight_mmq, x_q8, y,
        n_blocks, n_rows, nullptr, 1, 0);
    return cudaGetLastError();
}

extern "C" int moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mma(
    const void* gate_w_mmq, const void* up_w_mmq,
    const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    int grid_x = (n_rows + 15) / 16;
    dim3 grid(grid_x, n_experts);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq3xxs_moe_fused_gate_up_silu_mma_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)gate_w_mmq, (const unsigned char*)up_w_mmq,
        x_q8, y, n_blocks, n_rows, expert_indices, n_experts, x_q8_stride_blocks);
    return cudaGetLastError();
}

// ============================================================
// IQ3_S MMVQ MoE 内核 (decode 阶段矩阵-向量量化乘)
//   布局与 IQ3_XXS 版本一致:
//     grid:  dim3(n_rows, n_experts)
//     block: dim3(32, 1)
//   每个 warp 独立完成一行与一个专家的点积。
// ============================================================

// 单个 IQ3_S block 与 f32 x 的点积 (warp 协作视角)
// 由同一个 warp 的 32 个 lane 同时调用, 每个 lane 负责 block 内一个 8 元子组,
// 返回本 lane 的子组部分和; 调用者负责 warp shuffle 归约得到整个 block 的和。
__device__ __forceinline__ float vec_dot_iq3s_block_f32(
    const unsigned char* __restrict__ block,
    const float* __restrict__ x,
    int blk)
{
    // 所有 lane 读取同一份 d; 使用 memcpy 避免非 2 幂对齐问题
    __half d_h;
    memcpy(&d_h, block, sizeof(__half));
    float d = __half2float(d_h);

    const unsigned char* qs = block + 2;
    const unsigned char* qh = qs + 64;
    const unsigned char* signs = qh + 8;
    const unsigned char* scales = signs + 32;

    int lane = threadIdx.x;
    int ib32 = lane >> 2;     // 0..7
    int l_in = lane & 3;      // 0..3
    int x_off = blk * QK_K + lane * 8;

    int sc_nibble = (scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F;
    float db = d * (1.0f + 2.0f * (float)sc_nibble);

    uint8_t qh_byte = qh[ib32];

    int qs_base = ib32 * 8 + l_in * 2;
    int idx1 = qs[qs_base] | (((qh_byte >> (2 * l_in)) & 1) << 8);
    int idx2 = qs[qs_base + 1] | (((qh_byte >> (2 * l_in + 1)) & 1) << 8);

    const unsigned char* grid1 = (const unsigned char*)(c_iq3s_grid + idx1);
    const unsigned char* grid2 = (const unsigned char*)(c_iq3s_grid + idx2);

    uint8_t signs_byte = signs[ib32 * 4 + l_in];

    float block_partial = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float s1 = (signs_byte & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
        float s2 = (signs_byte & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
        block_partial += db * (float)grid1[j] * s1 * x[x_off + j];
        block_partial += db * (float)grid2[j] * s2 * x[x_off + j + 4];
    }
    return block_partial;
}

// DP4A 版 IQ3_S vec_dot: Q8_1 x + __dp4a (对标 llama-cli)
__device__ __forceinline__ float vec_dot_iq3s_block_dp4a(
    const unsigned char* __restrict__ block,
    const unsigned char* __restrict__ x_q8,
    int blk)
{
    __half d_h;
    memcpy(&d_h, block, sizeof(__half));
    float d = __half2float(d_h);

    const unsigned char* qs = block + 2;
    const unsigned char* qh = qs + 64;
    const unsigned char* signs = qh + 8;
    const unsigned char* scales = signs + 32;

    int lane = threadIdx.x;
    int ib32 = lane >> 2;
    int l_in = lane & 3;

    const unsigned char* q8_blk = x_q8 + (blk * 8 + ib32) * QK8_1_BLOCK_BYTES;
    __half d8_h;
    memcpy(&d8_h, q8_blk, sizeof(__half));
    float d8 = __half2float(d8_h);
    const signed char* q8_qs = (const signed char*)(q8_blk + 4);

    int sc_nibble = (scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F;
    float db = d * (1.0f + 2.0f * (float)sc_nibble);

    uint8_t qh_byte = qh[ib32];
    int qs_base = ib32 * 8 + l_in * 2;
    int idx1 = qs[qs_base] | (((qh_byte >> (2 * l_in)) & 1) << 8);
    int idx2 = qs[qs_base + 1] | (((qh_byte >> (2 * l_in + 1)) & 1) << 8);

    int grid1_packed = (int)c_iq3s_grid[idx1];
    int grid2_packed = (int)c_iq3s_grid[idx2];

    // signs 直接存为 byte (8 bits), 广播到 32 位
    uint32_t signs_word = (uint32_t)signs[ib32 * 4 + l_in];
    signs_word *= 0x01010101u;

    int signs0 = __vcmpne4(signs_word & 0x08040201, 0);
    int grid1_signed = __vsub4(grid1_packed ^ signs0, signs0);
    int signs1 = __vcmpne4(signs_word & 0x80402010, 0);
    int grid2_signed = __vsub4(grid2_packed ^ signs1, signs1);

    int u0, u1;
    memcpy(&u0, q8_qs + l_in * 8, 4);
    memcpy(&u1, q8_qs + l_in * 8 + 4, 4);

    int sumi = __dp4a(grid1_signed, u0, 0);
    sumi = __dp4a(grid2_signed, u1, sumi);

    return db * d8 * (float)sumi;
}

__global__ void moe_cuda_mmvq_iq3s_moe_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,       // Q8_1 量化后的 x
    float* __restrict__ y,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int x_q8_stride_blocks)  // Q8_1 stride in blocks (per-expert)
{
    // DP4A 单 warp 布局: grid(n_rows, n_experts), block(32, 1), 无共享内存
    // 对标 llama.cpp vec_dot_iq3_s_q8_1: 使用 DP4A 整数点积, 输入需预量化为 Q8_1
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int lane = threadIdx.x;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices ? expert_indices[expert_local] : expert_local;
    const unsigned char* x_q8_ptr = x_q8
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_S_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_S_BLOCK_BYTES;

    float partial = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        // DP4A 点积: 每 lane 处理 8 元素, 2 次 __dp4a
        float block_partial = vec_dot_iq3s_block_dp4a(
            row_data + (size_t)blk * IQ3_S_BLOCK_BYTES, x_q8_ptr, blk);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        y[(size_t)expert_local * n_rows + row] = partial;
    }
}

int moe_cuda_mmvq_iq3s_moe(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, n_experts);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq3s_moe_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y,
        n_blocks, n_rows, expert_indices, n_experts, x_q8_stride_blocks);
    return cudaGetLastError();
}

// 通用单矩阵 IQ3_S MMVQ（无 expert 维度）
int moe_cuda_mmvq_iq3s(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    dim3 grid(n_rows, 1);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq3s_moe_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y,
        n_blocks, n_rows, nullptr, 1, 0);
    return cudaGetLastError();
}

// ============================================================
// IQ3_S MMVQ fused gate+up+SiLU 内核 (decode 阶段)
//   grid:  dim3(n_rows, n_experts)
//   block: dim3(32, 1)
//   每个 warp 同时计算同一行的 gate 与 up 点积, 归约后直接输出
//   act = SiLU(gate) * up, 避免分别开辟 gate/up 缓冲区与额外 launch。
// ============================================================

__global__ void moe_cuda_mmvq_iq3s_moe_fused_gate_up_silu_kernel(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const unsigned char* __restrict__ x_q8,       // Q8_1 量化后的 x
    float* __restrict__ y,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int x_q8_stride_blocks)  // Q8_1 stride in blocks (0 = gate/up 共享 x)
{
    // DP4A 单 warp 布局: grid(n_rows, n_experts), block(32, 1), 无共享内存
    // 对标 llama.cpp vec_dot_iq3_s_q8_1: 使用 DP4A 整数点积, 输入需预量化为 Q8_1
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int lane = threadIdx.x;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices[expert_local];
    const unsigned char* x_q8_ptr = (x_q8_stride_blocks == 0)
        ? x_q8
        : x_q8 + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    const unsigned char* gate_row = gate_weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_S_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_S_BLOCK_BYTES;
    const unsigned char* up_row = up_weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ3_S_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ3_S_BLOCK_BYTES;

    float partial_gate = 0.0f;
    float partial_up = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        size_t off = (size_t)blk * IQ3_S_BLOCK_BYTES;
        // DP4A 点积: 每 lane 处理 8 元素, 2 次 __dp4a
        float block_partial_gate = vec_dot_iq3s_block_dp4a(
            gate_row + off, x_q8_ptr, blk);
        float block_partial_up = vec_dot_iq3s_block_dp4a(
            up_row + off, x_q8_ptr, blk);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial_gate += __shfl_down_sync(0xFFFFFFFF, block_partial_gate, offset);
            block_partial_up += __shfl_down_sync(0xFFFFFFFF, block_partial_up, offset);
        }

        partial_gate += block_partial_gate;
        partial_up += block_partial_up;
    }

    if (lane == 0) {
        float silu_gate = partial_gate / (1.0f + expf(-partial_gate));
        y[(size_t)expert_local * n_rows + row] = silu_gate * partial_up;
    }
}

extern "C" int moe_cuda_mmvq_iq3s_moe_fused_gate_up_silu(
    const void* gate_w, const void* up_w,
    const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_q8_stride_blocks)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, n_experts);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq3s_moe_fused_gate_up_silu_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8, y,
        n_blocks, n_rows, expert_indices, n_experts, x_q8_stride_blocks);
    return cudaGetLastError();
}

// ============================================================
// IQ4_XS MMVQ MoE 内核 (decode 阶段矩阵-向量量化乘)
//   布局与 IQ3_S 版本一致:
//     grid:  dim3(n_rows, n_experts)
//     block: dim3(32, 1)
//   每个 warp 独立完成一行与一个专家的点积。
// ============================================================

// 单个 IQ4_XS block 与 f32 x 的点积 (warp 协作视角)
// 由同一个 warp 的 32 个 lane 同时调用, 每个 lane 负责 block 内 8 个元素,
// 返回本 lane 的部分和; 调用者负责 warp shuffle 归约得到整个 block 的和。
// P1-A2: 向量化 nibble 查表 + float4 加载 + 8 FMA 顺序展开
__device__ __forceinline__ float vec_dot_iq4xs_block_f32(
    const unsigned char* __restrict__ block,
    const float* __restrict__ x,
    int blk)
{
    float d = __half2float(*(__half*)block);
    uint16_t scales_h = *(const uint16_t*)(block + 2);
    const unsigned char* scales_l = block + 4;
    const unsigned char* qs = block + 8;

    int lane = threadIdx.x;
    int ib = lane >> 2;        // 0..7, 32 元素子块索引
    int l_in = lane & 3;       // 0..3, 子块内 lane
    int x_lo_base = blk * QK_K + ib * 32 + l_in * 4;
    int x_hi_base = x_lo_base + 16;

    int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
           | (((scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * ((float)ls - 32.0f);

    // 1 uint32_t load → 8 nibbles
    const unsigned char* q = qs + ib * 16 + l_in * 4;
    uint32_t q_packed;
    memcpy(&q_packed, q, 4);

    int8_t kvs[8];
    kvs[0] = c_kvalues_iq4nl[(q_packed >>  0) & 0xF];
    kvs[1] = c_kvalues_iq4nl[(q_packed >>  4) & 0xF];
    kvs[2] = c_kvalues_iq4nl[(q_packed >>  8) & 0xF];
    kvs[3] = c_kvalues_iq4nl[(q_packed >> 12) & 0xF];
    kvs[4] = c_kvalues_iq4nl[(q_packed >> 16) & 0xF];
    kvs[5] = c_kvalues_iq4nl[(q_packed >> 20) & 0xF];
    kvs[6] = c_kvalues_iq4nl[(q_packed >> 24) & 0xF];
    kvs[7] = c_kvalues_iq4nl[(q_packed >> 28) & 0xF];

    // 2 × float4 加载 8 个 x 值
    float4 x_lo = *reinterpret_cast<const float4*>(__builtin_assume_aligned(x + x_lo_base, 16));
    float4 x_hi = *reinterpret_cast<const float4*>(__builtin_assume_aligned(x + x_hi_base, 16));

    // 8 FMA 顺序展开 — 顺序与原 (lo0,hi0,lo1,hi1,...) 一致, 避免 FMA 顺序噪声改变结果
    float block_partial = 0.0f;
    block_partial = fmaf(dl * (float)kvs[0], x_lo.x, block_partial);  // lo0
    block_partial = fmaf(dl * (float)kvs[1], x_hi.x, block_partial);  // hi0
    block_partial = fmaf(dl * (float)kvs[2], x_lo.y, block_partial);  // lo1
    block_partial = fmaf(dl * (float)kvs[3], x_hi.y, block_partial);  // hi1
    block_partial = fmaf(dl * (float)kvs[4], x_lo.z, block_partial);  // lo2
    block_partial = fmaf(dl * (float)kvs[5], x_hi.z, block_partial);  // hi2
    block_partial = fmaf(dl * (float)kvs[6], x_lo.w, block_partial);  // lo3
    block_partial = fmaf(dl * (float)kvs[7], x_hi.w, block_partial);  // hi3
    return block_partial;
}

// DP4A 版 IQ4_XS vec_dot: Q8_1 x + __dp4a (对标 llama-cli)
//   nibble 查表 c_kvalues_iq4nl → int8, 打包 int32 做 DP4A
__device__ __forceinline__ float vec_dot_iq4xs_block_dp4a(
    const unsigned char* __restrict__ block,
    const unsigned char* __restrict__ x_q8,
    int blk)
{
    float d = __half2float(*(__half*)block);
    uint16_t scales_h = *(const uint16_t*)(block + 2);
    const unsigned char* scales_l = block + 4;
    const unsigned char* qs = block + 8;

    int lane = threadIdx.x;
    int ib = lane >> 2;
    int l_in = lane & 3;

    // Q8_1 block: 每 IQ4_XS block (256元) = 8 Q8_1 blocks (32元)
    const unsigned char* q8_blk = x_q8 + (blk * 8 + ib) * QK8_1_BLOCK_BYTES;
    __half d8_h;
    memcpy(&d8_h, q8_blk, sizeof(__half));
    float d8 = __half2float(d8_h);
    const signed char* q8_qs = (const signed char*)(q8_blk + 4);

    int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
           | (((scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * ((float)ls - 32.0f);

    const unsigned char* q = qs + ib * 16 + l_in * 4;

    // nibble 查表 → int8, 打包为 int32
    char4 w_lo = make_char4(
        c_kvalues_iq4nl[q[0] & 0x0F],
        c_kvalues_iq4nl[q[1] & 0x0F],
        c_kvalues_iq4nl[q[2] & 0x0F],
        c_kvalues_iq4nl[q[3] & 0x0F]);
    char4 w_hi = make_char4(
        c_kvalues_iq4nl[(q[0] >> 4) & 0x0F],
        c_kvalues_iq4nl[(q[1] >> 4) & 0x0F],
        c_kvalues_iq4nl[(q[2] >> 4) & 0x0F],
        c_kvalues_iq4nl[(q[3] >> 4) & 0x0F]);
    int w_lo_packed, w_hi_packed;
    memcpy(&w_lo_packed, &w_lo, 4);
    memcpy(&w_hi_packed, &w_hi, 4);

    // Q8_1 x: low 4 在 l_in*4, high 4 在 l_in*4+16
    int u_lo, u_hi;
    memcpy(&u_lo, q8_qs + l_in * 4, 4);
    memcpy(&u_hi, q8_qs + l_in * 4 + 16, 4);

    int sumi = __dp4a(w_lo_packed, u_lo, 0);
    sumi = __dp4a(w_hi_packed, u_hi, sumi);

    return dl * d8 * (float)sumi;
}

__global__ void moe_cuda_mmvq_iq4xs_moe_kernel(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int x_stride)
{
    // F32 单 warp 布局: grid(n_rows, n_experts), block(32, 1), 无共享内存
    // 保持满 occupancy (48 blocks/SM), 避免 DP4A multi-warp 布局的 occupancy 回退
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int lane = threadIdx.x;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices ? expert_indices[expert_local] : expert_local;
    const float* x_ptr = x + (size_t)expert_local * x_stride;

    const unsigned char* row_data = weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ4_XS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ4_XS_BLOCK_BYTES;

    float partial = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        float block_partial = vec_dot_iq4xs_block_f32(
            row_data + (size_t)blk * IQ4_XS_BLOCK_BYTES, x_ptr, blk);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        y[(size_t)expert_local * n_rows + row] = partial;
    }
}

int moe_cuda_mmvq_iq4xs_moe(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_stride)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, n_experts);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq4xs_moe_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y,
        n_blocks, n_rows, expert_indices, n_experts, x_stride);
    return cudaGetLastError();
}

// 通用单矩阵 IQ4_XS MMVQ（无 expert 维度）
int moe_cuda_mmvq_iq4xs(
    const void* weight, const float* x, float* y,
    int n_blocks, int n_rows)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    dim3 grid(n_rows, 1);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq4xs_moe_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x, y,
        n_blocks, n_rows, nullptr, 1, 0);
    return cudaGetLastError();
}

// ============================================================
// IQ4_XS × Q8_1 MMVQ 内核 (decode 单 token 路径, 对标 llama.cpp mul_mat_vec_q<IQ4_XS, 1, false> small_k)
//   对比 moe_cuda_dot_iq_q8_1_mmq (16 rows/block, 512 threads):
//     - 4 warps/block × 4 rows/block (1 warp/row), grid=(n_rows/4, 1)
//     - 4x 更多 block → 更高 SM 占用率, 更低 per-block latency
//     - DP4A via vec_dot_iq4xs_block_dp4a (与 MMQ 同精度)
//   llama.cpp: calc_nwarps(IQ4_XS,1,GENERIC)=4, should_use_small_k=true (blocks_per_row_x < 16),
//              rows_per_block = nwarps = 4, 每 warp 独立处理 1 row。
// ============================================================
__global__ void moe_cuda_mmvq_iq4xs_q8_1_kernel(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8,   // Q8_1 量化后的 x [n_blocks * 8 * 36] bytes
    float* __restrict__ y,
    int n_blocks,
    int n_rows)
{
    // 4 warps/block, 4 rows/block, 1 warp per row (对标 llama.cpp small_k)
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int row = blockIdx.x * 4 + warp_id;

    if (row >= n_rows) return;

    const unsigned char* row_data = weight
        + (size_t)row * n_blocks * IQ4_XS_BLOCK_BYTES;

    float partial = 0.0f;
    // 单 warp 顺序覆盖本行全部 n_blocks, 每 block 32 线程并行 DP4A
    for (int blk = 0; blk < n_blocks; ++blk) {
        float block_partial = vec_dot_iq4xs_block_dp4a(
            row_data + (size_t)blk * IQ4_XS_BLOCK_BYTES, x_q8, blk);

        // Warp shuffle reduce (32→1)
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        y[row] = partial;
    }
}

// IQ4_XS × Q8_1 MMVQ host wrapper (decode 单 token, 对标 llama.cpp mul_mat_vec_q small_k)
// x_q8: Q8_1 量化 buffer [n_blocks * 8 * 36] bytes (由调用者预量化)
int moe_cuda_mmvq_iq4xs_q8_1(
    const void* weight, const unsigned char* x_q8, float* y,
    int n_blocks, int n_rows)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    const int rows_per_block = 4;
    int nblocks_rows = (n_rows + rows_per_block - 1) / rows_per_block;
    dim3 grid(nblocks_rows, 1, 1);
    dim3 block(32, rows_per_block, 1);  // 4 warps = 128 threads
    moe_cuda_mmvq_iq4xs_q8_1_kernel<<<grid, block, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8, y, n_blocks, n_rows);
    return cudaGetLastError();
}

// ============================================================
// IQ4_XS MMVQ fused gate+up+SiLU 内核 (decode 阶段)
//   grid:  dim3(n_rows, n_experts)
//   block: dim3(32, 1)
//   每个 warp 同时计算同一行的 gate 与 up 点积, 归约后直接输出
//   act = SiLU(gate) * up, 避免分别开辟 gate/up 缓冲区与额外 launch。
// ============================================================

__global__ void moe_cuda_mmvq_iq4xs_moe_fused_gate_up_silu_kernel(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_blocks,
    int n_rows,
    const int* __restrict__ expert_indices,
    int n_experts,
    int x_stride)
{
    // F32 单 warp 布局: grid(n_rows, n_experts), block(32, 1), 无共享内存
    // 保持满 occupancy (48 blocks/SM), 避免 DP4A multi-warp 布局的 occupancy 回退
    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int lane = threadIdx.x;

    if (row >= n_rows || expert_local >= n_experts) return;

    int expert_idx = expert_indices[expert_local];
    const float* x_ptr = x + (size_t)expert_local * x_stride;

    const unsigned char* gate_row = gate_weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ4_XS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ4_XS_BLOCK_BYTES;
    const unsigned char* up_row = up_weight
        + (size_t)expert_idx * n_rows * n_blocks * IQ4_XS_BLOCK_BYTES
        + (size_t)row * n_blocks * IQ4_XS_BLOCK_BYTES;

    float partial_gate = 0.0f;
    float partial_up = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        size_t off = (size_t)blk * IQ4_XS_BLOCK_BYTES;
        float block_partial_gate = vec_dot_iq4xs_block_f32(
            gate_row + off, x_ptr, blk);
        float block_partial_up = vec_dot_iq4xs_block_f32(
            up_row + off, x_ptr, blk);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial_gate += __shfl_down_sync(0xFFFFFFFF, block_partial_gate, offset);
            block_partial_up += __shfl_down_sync(0xFFFFFFFF, block_partial_up, offset);
        }

        partial_gate += block_partial_gate;
        partial_up += block_partial_up;
    }

    if (lane == 0) {
        float silu_gate = partial_gate / (1.0f + expf(-partial_gate));
        y[(size_t)expert_local * n_rows + row] = silu_gate * partial_up;
    }
}

extern "C" int moe_cuda_mmvq_iq4xs_moe_fused_gate_up_silu(
    const void* gate_w, const void* up_w,
    const float* x, float* y,
    int n_blocks, int n_rows,
    const int* expert_indices, int n_experts, int x_stride)
{
    if (n_rows <= 0 || n_blocks <= 0 || n_experts <= 0) return 0;
    if (n_experts > 32) return -1;
    dim3 grid(n_rows, n_experts);
    dim3 threads(32, 1);
    moe_cuda_mmvq_iq4xs_moe_fused_gate_up_silu_kernel<<<grid, threads, 0, g_moe_cuda_stream>>>(
        (const unsigned char*)gate_w, (const unsigned char*)up_w, x, y,
        n_blocks, n_rows, expert_indices, n_experts, x_stride);
    return cudaGetLastError();
}

// ============================================================
// IQ × Q8_1 MMQ(DP4A) 内核 — 大批次高性能计算
//   16 行/block × 32 线程/行 = 512 线程
//   shared memory 缓存 x_q8_1, 16 行共享同一份 x 量化数据
//   DP4A 整数点积替代浮点乘加, 4x 计算吞吐
//   grid: dim3(n_rows/16, n_experts), blockIdx.y = expert_local
//
// __device__ 辅助函数: 计算单个 IQ block 与 Q8_1 sub-blocks 的点积 (group g)
//   返回 db * d8 * DP4A_sum (已含 scale)
// ============================================================

// IQ3_XXS block dot: 98B block, grid 查表 + 符号 + DP4A
__device__ __forceinline__ float dot_iq3xxs_block_q8_1(
    const unsigned char* block, const unsigned char* q8_subblocks, int g)
{
    float d = __half2float(*(__half*)block);
    const unsigned char* qs_data = block + 2;
    const unsigned char* scales_and_signs = qs_data + 64;

    int ib32 = g;
    uint32_t aux32;
    memcpy(&aux32, scales_and_signs + 4 * ib32, 4);

    const unsigned char* q8_block = q8_subblocks + ib32 * QK8_1_BLOCK_BYTES;
    float d8 = __half2float(*(__half*)q8_block);
    const unsigned char* q8_qs = q8_block + 4;

    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        // 算术解包符号 (等价 c_ksigns_iq2xs 查表), 广播到 uint32 供 SIMD 提取
        uint32_t signs_b = unpack_ksigns((aux32 >> (7 * l)) & 0x7F);
        int qs_idx = ib32 * 8 + l * 2;
        uint32_t grid1 = c_iq3xxs_grid[qs_data[qs_idx]];
        uint32_t grid2 = c_iq3xxs_grid[qs_data[qs_idx + 1]];

        // 无分支符号应用: __vcmpne4 + __vsub4 (3 条 SIMD 指令 vs 8 条分支)
        // bits 0-3 → grid1, bits 4-7 → grid2
        int sg1 = apply_signs_branchless(grid1, signs_b, 0x08040201u);
        int sg2 = apply_signs_branchless(grid2, signs_b, 0x80402010u);

        const int* q8_int = (const int*)(q8_qs + l * 8);
        sumi = __dp4a(sg1, q8_int[0], sumi);
        sumi = __dp4a(sg2, q8_int[1], sumi);
    }

    // 与 llama.cpp 对齐: 整数截断方式应用 scale
    // sumi = (ls * sumi + sumi / 2) / 2
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;

    return d * d8 * (float)sumi;
}

// IQ3_S block dot: 110B block, 9-bit grid 索引 + DP4A
__device__ __forceinline__ float dot_iq3s_block_q8_1(
    const unsigned char* block, const unsigned char* q8_subblocks, int g)
{
    float d = __half2float(*(__half*)block);
    const unsigned char* qs = block + 2;
    const unsigned char* qh = qs + 64;
    const unsigned char* signs = qh + 8;
    const unsigned char* scales = signs + 32;

    int ib32 = g;
    int sc_nibble = (scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F;
    float db = d * (1.0f + 2.0f * (float)sc_nibble);

    const unsigned char* q8_block = q8_subblocks + ib32 * QK8_1_BLOCK_BYTES;
    float d8 = __half2float(*(__half*)q8_block);
    const unsigned char* q8_qs = q8_block + 4;

    uint8_t qh_byte = qh[ib32];

    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        // IQ3_S signs 直接 8-bit 字节, 广播到 uint32 供 SIMD 提取
        uint32_t s_b = (uint32_t)signs[ib32 * 4 + l] * 0x01010101u;
        int qs_base = ib32 * 8 + l * 2;
        int idx1 = qs[qs_base]     | (((qh_byte >> (2 * l))     & 1) << 8);
        int idx2 = qs[qs_base + 1] | (((qh_byte >> (2 * l + 1)) & 1) << 8);
        uint32_t grid1 = c_iq3s_grid[idx1];
        uint32_t grid2 = c_iq3s_grid[idx2];

        // 无分支符号应用: bits 0-3 → grid1, bits 4-7 → grid2
        int sg1 = apply_signs_branchless(grid1, s_b, 0x08040201u);
        int sg2 = apply_signs_branchless(grid2, s_b, 0x80402010u);

        const int* q8_int = (const int*)(q8_qs + l * 8);
        sumi = __dp4a(sg1, q8_int[0], sumi);
        sumi = __dp4a(sg2, q8_int[1], sumi);
    }
    return db * d8 * (float)sumi;
}

// IQ4_XS block dot: 136B block, nibble → kvalues 查表 + DP4A
__device__ __forceinline__ float dot_iq4xs_block_q8_1(
    const unsigned char* block, const unsigned char* q8_subblocks, int g)
{
    float d = __half2float(*(__half*)block);
    uint16_t scales_h = *(const uint16_t*)(block + 2);
    const unsigned char* scales_l = block + 4;
    const unsigned char* qs = block + 8;

    int ib = g;  // group 0..7 (32 elements each)
    int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
           | (((scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * ((float)ls - 32.0f);

    const unsigned char* q8_block = q8_subblocks + ib * QK8_1_BLOCK_BYTES;
    float d8 = __half2float(*(__half*)q8_block);
    const unsigned char* q8_qs = q8_block + 4;

    // IQ4_XS: 每 group 32 元素 = 16 bytes qs, 低 nibble → elem 0..15, 高 nibble → elem 16..31
    // 4 线程 (l_in=0..3) 各处理 4 低 nibble + 4 高 nibble = 8 元素
    // DP4A: 4 低 nibble kvalues × q8[0..3] + 4 高 nibble kvalues × q8[4..7]
    const unsigned char* q = qs + ib * 16;
    int sumi = 0;
    #pragma unroll
    for (int l_in = 0; l_in < 4; l_in++) {
        // 4 低 nibble → 4 kvalues → DP4A with q8[l_in*8 .. l_in*8+3]
        // 使用 int 而非 uint32_t 以消除 __dp4a 重载歧义 (kvalues_iq4nl 为 int8 有符号电平)
        int kv_lo = 0;
        {
            uint8_t* p = (uint8_t*)&kv_lo;
            p[0] = c_kvalues_iq4nl[q[l_in * 4 + 0] & 0x0F];
            p[1] = c_kvalues_iq4nl[q[l_in * 4 + 1] & 0x0F];
            p[2] = c_kvalues_iq4nl[q[l_in * 4 + 2] & 0x0F];
            p[3] = c_kvalues_iq4nl[q[l_in * 4 + 3] & 0x0F];
        }
        // 4 高 nibble → 4 kvalues → DP4A with q8[l_in*8+4 .. l_in*8+7]
        int kv_hi = 0;
        {
            uint8_t* p = (uint8_t*)&kv_hi;
            p[0] = c_kvalues_iq4nl[(q[l_in * 4 + 0] >> 4) & 0x0F];
            p[1] = c_kvalues_iq4nl[(q[l_in * 4 + 1] >> 4) & 0x0F];
            p[2] = c_kvalues_iq4nl[(q[l_in * 4 + 2] >> 4) & 0x0F];
            p[3] = c_kvalues_iq4nl[(q[l_in * 4 + 3] >> 4) & 0x0F];
        }
        // IQ4_XS 元素布局: 低 nibble → elem 0..15, 高 nibble → elem 16..31
        // 每 l_in 处理 4 低 nibble (q8[l_in*4..l_in*4+3]) + 4 高 nibble (q8[16+l_in*4..16+l_in*4+3])
        // 与 MMVQ kernel (line 5049-5066) 的 x_lo_base/x_hi_base 映射一致
        const int* q8_lo = (const int*)(q8_qs + l_in * 4);
        const int* q8_hi = (const int*)(q8_qs + 16 + l_in * 4);
        sumi = __dp4a(kv_lo, q8_lo[0], sumi);
        sumi = __dp4a(kv_hi, q8_hi[0], sumi);
    }
    return dl * d8 * (float)sumi;
}

// IQ4_NL block dot: 18B block (2B d + 16B qs), 32 元素, nibble → kvalues 查表 + DP4A
// 与 IQ4_XS 的 group 概念一致: g=0..3, 每 group 处理 4 低 nibble (elem 0..15) + 4 高 nibble (elem 16..31) = 8 元素
__device__ __forceinline__ float dot_iq4nl_block_q8_1(
    const unsigned char* block, const unsigned char* q8_block, int g)
{
    float d = __half2float(*(__half*)block);
    const unsigned char* qs = block + 2;  // 16 bytes: 低 nibble=elem 0..15, 高 nibble=elem 16..31

    float d8 = __half2float(*(__half*)q8_block);
    const unsigned char* q8_qs = q8_block + 4;  // 32 bytes Q8_1 quantized values

    int sumi = 0;
    // 4 低 nibble → 4 kvalues → DP4A with q8[g*4..g*4+3]
    {
        int kv = 0;
        uint8_t* p = (uint8_t*)&kv;
        p[0] = c_kvalues_iq4nl[qs[g * 4 + 0] & 0x0F];
        p[1] = c_kvalues_iq4nl[qs[g * 4 + 1] & 0x0F];
        p[2] = c_kvalues_iq4nl[qs[g * 4 + 2] & 0x0F];
        p[3] = c_kvalues_iq4nl[qs[g * 4 + 3] & 0x0F];
        const int* q8_lo = (const int*)(q8_qs + g * 4);
        sumi = __dp4a(kv, q8_lo[0], sumi);
    }
    // 4 高 nibble → 4 kvalues → DP4A with q8[16+g*4..16+g*4+3]
    {
        int kv = 0;
        uint8_t* p = (uint8_t*)&kv;
        p[0] = c_kvalues_iq4nl[(qs[g * 4 + 0] >> 4) & 0x0F];
        p[1] = c_kvalues_iq4nl[(qs[g * 4 + 1] >> 4) & 0x0F];
        p[2] = c_kvalues_iq4nl[(qs[g * 4 + 2] >> 4) & 0x0F];
        p[3] = c_kvalues_iq4nl[(qs[g * 4 + 3] >> 4) & 0x0F];
        const int* q8_hi = (const int*)(q8_qs + 16 + g * 4);
        sumi = __dp4a(kv, q8_hi[0], sumi);
    }
    return d * d8 * (float)sumi;
}

// IQ4_NL × Q8_1 DP4A MMQ kernel (attention 权重 matmul, 无 expert 维度)
// 16 行/block, 512 threads (16 warps × 32 threads)
// 每 warp 处理 1 行: g=lane&3 (4 groups/block), b=lane>>2 (8 blocks/iter)
// 每 lane 处理 n_blocks/8 个 blocks, 每 block 2 DP4A
__global__ void moe_cuda_dot_iq4nl_q8_1_kernel_mmq(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks, int n_rows)
{
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;  // warp index = row within block (0..15)
    int lane = tid & 31;
    int g = lane & 3;    // 0..3, group within block (4 groups, 每 group 8 元素)
    int b = lane >> 2;   // 0..7, block stride (8 blocks per iteration)
    int row = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK + row_in_block;
    if (row >= n_rows) return;

    // 预加载 x_q8_1 到 shared memory (n_blocks × 36 bytes)
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;
    int x_q8_bytes = n_blocks * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)x_q8_1;
    int4* dst_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    const unsigned char* row_data = weight + (size_t)row * n_blocks * IQ4_NL_BLOCK_BYTES;
    float partial = 0.0f;

    for (int blk = b; blk < n_blocks; blk += 8) {
        const unsigned char* block = row_data + (size_t)blk * IQ4_NL_BLOCK_BYTES;
        const unsigned char* q8_block = smem_xq8 + (size_t)blk * QK8_1_BLOCK_BYTES;
        partial += dot_iq4nl_block_q8_1(block, q8_block, g);
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (lane == 0) {
        y[row] = partial;
    }
}

// IQ4_NL × Q8_1 MMQ wrapper: 量化 x → Q8_1, 然后 MMQ kernel
// n_rows 必须是 16 的倍数, 否则返回 -1
int moe_cuda_dot_iq4nl_q8_1_mmq(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, unsigned char* x_q8_scratch)
{
    if (n_rows % MMQ_Q8_1_ROWS_PER_BLOCK != 0) return -1;
    if (n_rows <= 0 || n_blocks <= 0) return 0;

    // Step 1: 量化 x → Q8_1 (n_blocks 个 Q8_1 blocks)
    int n_q8_blocks = n_blocks;
    int err = moe_cuda_quantize_q8_1(x, x_q8_scratch, n_q8_blocks);
    if (err != 0) return err;

    // Step 2: MMQ kernel
    const int MMQ_THREADS = 512;  // 16 warps × 32 threads
    int mmq_grid = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK;
    int x_q8_bytes = n_blocks * QK8_1_BLOCK_BYTES;

    moe_cuda_dot_iq4nl_q8_1_kernel_mmq<<<mmq_grid, MMQ_THREADS, x_q8_bytes, g_moe_cuda_stream>>>(
        (const unsigned char*)weight, x_q8_scratch, y, n_blocks, n_rows);
    return cudaGetLastError();
}

// ============================================================
// P0-1: IQ4_NL MoE FFN 专用 kernel (fused gate+up+silu + down)
//   共享专家走 fallback 时性能骤降, 启用本路径可对标 llama.cpp MMVQ
//   IQ4_NL 块大小 QK4_NL=32, 18B/block, 每个 block 对应 1 个 Q8_1 subblock (非 8)
//   4 warps/row, 1 row/block — 对标 llama.cpp mul_mat_vec_q 4W
//   n_blocks 含义: IQ4_NL block 总数 = n_embd / QK4_NL (= n_embd / 32)
// ============================================================

// --- P0-1: IQ4_NL fused gate+up+silu (4W, 1 row/block) ---
// grid: dim3(n_rows, n_experts), block: dim3(32, 4)
__global__ void moe_cuda_fused_gate_up_silu_iq4nl_4w_kernel(
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ up_w,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ act_out,
    int n_blocks,            // IQ4_NL block 总数 = n_embd / 32
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_nblocks_per_expert)  // 每个 expert 的 Q8_1 block 数 (通常 = n_blocks)
{
    constexpr int N_WARPS = 4;
    int lane = threadIdx.x;        // 0..31
    int warp_id = threadIdx.y;     // 0..3

    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    if (row >= n_rows_per_expert) return;

    // x_q8_1: 每个 expert 拥有 n_blocks 个 Q8_1 subblock (32 elem each)
    int x_q8_bytes = x_q8_nblocks_per_expert * QK8_1_BLOCK_BYTES;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;
    // 4 warps × 2 (gate, up) partials = 8 floats
    float* smem_partial = (float*)(smem_raw + x_q8_bytes);

    // 协作加载 x_q8_1 → smem
    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_nblocks_per_expert * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)x_q8_expert;
    int4* dst_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    int tid = warp_id * 32 + lane;
    for (int i = tid; i < n_i4; i += N_WARPS * 32) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    // 每个 warp 处理 ceil(n_blocks/N_WARPS) 个连续 IQ4_NL block
    int blocks_per_warp = (n_blocks + N_WARPS - 1) / N_WARPS;
    int blk_start = warp_id * blocks_per_warp;
    int blk_end = min(blk_start + blocks_per_warp, n_blocks);

    // IQ4_NL: 每 lane 1 元素, 32 lanes 处理 32 个元素
    // b = lane 自身, 顺序遍历 warp 内的 block
    int row_weight_bytes = n_blocks * IQ4_NL_BLOCK_BYTES;
    const unsigned char* gate_base = gate_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;
    const unsigned char* up_base = up_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    float gate_partial = 0.0f;
    float up_partial = 0.0f;

    // b = lane 0..31 充当 block 步进 (1 lane = 1 block within warp)
    // IQ4_NL: 每 block 32 元素, 划分为 4 个 group (g=0..3), 每 group 8 元素
    // dot_iq4nl_block_q8_1(block, q8, g) 仅计算 group g 的 8 元素点积,
    // 必须 g=0..3 全部累加才能得到完整 32 元素点积 (此前仅 g=0 → 输出约 1/4)
    int b = lane;
    for (int blk = blk_start + b; blk < blk_end; blk += 32) {
        const unsigned char* gate_block = gate_base + blk * IQ4_NL_BLOCK_BYTES;
        const unsigned char* up_block   = up_base   + blk * IQ4_NL_BLOCK_BYTES;
        // IQ4_NL: 每 block 1 个 Q8_1 subblock
        const unsigned char* q8_sub = smem_xq8 + (size_t)blk * QK8_1_BLOCK_BYTES;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            gate_partial += dot_iq4nl_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq4nl_block_q8_1(up_block,   q8_sub, g);
        }
    }

    // Warp reduce (32 线程 → lane 0)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_partial += __shfl_down_sync(0xFFFFFFFF, gate_partial, offset);
        up_partial   += __shfl_down_sync(0xFFFFFFFF, up_partial,   offset);
    }

    // Cross-warp reduce via shared memory (4 warps × 2 partials = 8 floats)
    if (lane == 0) {
        smem_partial[warp_id * 2 + 0] = gate_partial;
        smem_partial[warp_id * 2 + 1] = up_partial;
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        float gate_sum = smem_partial[0] + smem_partial[2] + smem_partial[4] + smem_partial[6];
        float up_sum   = smem_partial[1] + smem_partial[3] + smem_partial[5] + smem_partial[7];
        float act = gate_sum * (1.0f / (1.0f + expf(-gate_sum))) * up_sum;
        act_out[expert_local * n_rows_per_expert + row] = act;
    }
}

// --- P0-1: IQ4_NL down (4W, 1 row/block, no atomic add for shared expert) ---
// grid: dim3(n_rows, n_experts), block: dim3(32, 4)
// y[expert_local * n_rows + row] = sum (down[e,row,:] · act_q8[e,:])
__global__ void moe_cuda_dot_iq4nl_4w_kernel(
    const unsigned char* __restrict__ down_w,
    const unsigned char* __restrict__ act_q8,
    float* __restrict__ y,
    int n_blocks_down,           // IQ4_NL block 总数 = n_ff / 32
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int act_q8_nblocks_per_expert)
{
    constexpr int N_WARPS = 4;
    int lane = threadIdx.x;
    int warp_id = threadIdx.y;

    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    if (row >= n_rows_per_expert) return;

    int act_q8_bytes = act_q8_nblocks_per_expert * QK8_1_BLOCK_BYTES;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_actq8 = smem_raw;
    float* smem_partial = (float*)(smem_raw + act_q8_bytes);  // 4 floats

    // 协作加载 act_q8 (per-expert) → smem
    const unsigned char* act_q8_expert = act_q8
        + (size_t)expert_local * act_q8_nblocks_per_expert * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)act_q8_expert;
    int4* dst_i4 = (int4*)smem_actq8;
    int n_i4 = act_q8_bytes / sizeof(int4);
    int tid = warp_id * 32 + lane;
    for (int i = tid; i < n_i4; i += N_WARPS * 32) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    // 每个 warp 处理 ceil(n_blocks_down/N_WARPS) 个连续 IQ4_NL block
    int blocks_per_warp = (n_blocks_down + N_WARPS - 1) / N_WARPS;
    int blk_start = warp_id * blocks_per_warp;
    int blk_end = min(blk_start + blocks_per_warp, n_blocks_down);

    int row_weight_bytes = n_blocks_down * IQ4_NL_BLOCK_BYTES;
    const unsigned char* weight_base = down_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    float partial = 0.0f;

    int b = lane;
    for (int blk = blk_start + b; blk < blk_end; blk += 32) {
        const unsigned char* block = weight_base + blk * IQ4_NL_BLOCK_BYTES;
        const unsigned char* q8_sub = smem_actq8 + (size_t)blk * QK8_1_BLOCK_BYTES;
        // IQ4_NL: 每 block 32 元素, 4 groups (g=0..3), 必须全部累加
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            partial += dot_iq4nl_block_q8_1(block, q8_sub, g);
        }
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    // Cross-warp reduce
    if (lane == 0) {
        smem_partial[warp_id] = partial;
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        float sum = smem_partial[0] + smem_partial[1] + smem_partial[2] + smem_partial[3];
        y[(size_t)expert_local * n_rows_per_expert + row] = sum;
    }
}

// ============================================================
// 融合 gate+up+SiLU IQ MMQ kernel
//   一次 launch 完成: gate = W_gate @ x, up = W_up @ x, act = SiLU(gate)*up
//   16 行/block, 共享 x_q8_1, 消除 gate/up 分别加载 x_q8 的冗余
//   grid: dim3(n_rows/16, n_experts)
//   输出: act_out[expert_local * n_rows + row] = SiLU(gate) * up
// ============================================================

template<int IQ_DTYPE>  // 0=IQ3_XXS, 1=IQ3_S, 2=IQ4_XS
__global__ void moe_cuda_fused_gate_up_silu_iq_q8_1_kernel(
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ up_w,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ act_out,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks,
    int block_bytes)  // IQ3_XXS=98, IQ3_S=110, IQ4_XS=136
{
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;
    int tid_in_row = tid & 31;
    int g = tid_in_row >> 2;  // group 0..7
    int b = tid_in_row & 3;   // stride-4
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    // Shared memory: x_q8_1 + gate weights + up weights
    // P3: 将 gate/up 权重缓存到 smem，消除 gate/up 分别重复读取 global memory。
    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;
    int row_weight_bytes = n_blocks * block_bytes;
    int weight_smem_bytes = MMQ_Q8_1_ROWS_PER_BLOCK * row_weight_bytes;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;
    unsigned char* smem_gate = smem_raw + x_q8_bytes;
    unsigned char* smem_up   = smem_gate + weight_smem_bytes;

    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    // 协作加载 x_q8_1
    const int4* src_i4 = (const int4*)x_q8_expert;
    int4* dst_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        dst_i4[i] = src_i4[i];
    }

    // 协作加载 gate/up 权重（16 行）到 smem
    const unsigned char* gate_base = gate_w
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * block_bytes
        + (size_t)row_base * n_blocks * block_bytes;
    const unsigned char* up_base = up_w
        + (size_t)expert_idx * n_rows_per_expert * n_blocks * block_bytes
        + (size_t)row_base * n_blocks * block_bytes;

    {
        const int4* src_gate = (const int4*)gate_base;
        int4* dst_gate = (int4*)smem_gate;
        int n_i4_gate = weight_smem_bytes / sizeof(int4);
        for (int i = tid; i < n_i4_gate; i += blockDim.x) {
            dst_gate[i] = src_gate[i];
        }
    }
    {
        const int4* src_up = (const int4*)up_base;
        int4* dst_up = (int4*)smem_up;
        int n_i4_up = weight_smem_bytes / sizeof(int4);
        for (int i = tid; i < n_i4_up; i += blockDim.x) {
            dst_up[i] = src_up[i];
        }
    }
    __syncthreads();

    if (!row_valid) return;

    const unsigned char* gate_row_data = smem_gate + row_in_block * row_weight_bytes;
    const unsigned char* up_row_data   = smem_up   + row_in_block * row_weight_bytes;

    float gate_partial = 0.0f;
    float up_partial = 0.0f;

    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* gate_block = gate_row_data + blk * block_bytes;
        const unsigned char* up_block   = up_row_data   + blk * block_bytes;
        const unsigned char* q8_sub = smem_xq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;

        if (IQ_DTYPE == 0) {
            gate_partial += dot_iq3xxs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3xxs_block_q8_1(up_block,   q8_sub, g);
        } else if (IQ_DTYPE == 1) {
            gate_partial += dot_iq3s_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3s_block_q8_1(up_block,   q8_sub, g);
        } else {
            gate_partial += dot_iq4xs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq4xs_block_q8_1(up_block,   q8_sub, g);
        }
    }

    // Warp reduce (32 线程)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_partial += __shfl_down_sync(0xFFFFFFFF, gate_partial, offset);
        up_partial   += __shfl_down_sync(0xFFFFFFFF, up_partial,   offset);
    }

    if (tid_in_row == 0) {
        // act = SiLU(gate) * up
        float act = gate_partial * (1.0f / (1.0f + expf(-gate_partial))) * up_partial;
        act_out[expert_local * n_rows_per_expert + row] = act;
    }
}

// ============================================================
// Fused gate+up+SiLU, no weight shared memory.
// P3-opt: 仅缓存 x_q8_1，权重直接从 global memory 读取。
// 这显著降低 shared memory 占用、提高 occupancy，在 Blackwell 等架构上通常优于大 smem 方案。
// grid: dim3(n_rows/16, n_experts), block: 512 threads (16 warps, 1 warp/row)
// ============================================================
template<int IQ_DTYPE>
__global__ void moe_cuda_fused_gate_up_silu_iq_q8_1_nosmemw_kernel(
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ up_w,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ act_out,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks,
    int block_bytes)
{
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;
    int tid_in_row = tid & 31;
    int g = tid_in_row >> 2;
    int b = tid_in_row & 3;
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;
    int row_weight_bytes = n_blocks * block_bytes;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;

    // 仅协作加载 x_q8_1
    const int4* src_i4 = (const int4*)x_q8_expert;
    int4* dst_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    const unsigned char* gate_base = gate_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;
    const unsigned char* up_base = up_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    float gate_partial = 0.0f;
    float up_partial = 0.0f;

    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* gate_block = gate_base + blk * block_bytes;
        const unsigned char* up_block   = up_base   + blk * block_bytes;
        const unsigned char* q8_sub = smem_xq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;

        if (IQ_DTYPE == 0) {
            gate_partial += dot_iq3xxs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3xxs_block_q8_1(up_block,   q8_sub, g);
        } else if (IQ_DTYPE == 1) {
            gate_partial += dot_iq3s_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3s_block_q8_1(up_block,   q8_sub, g);
        } else {
            gate_partial += dot_iq4xs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq4xs_block_q8_1(up_block,   q8_sub, g);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_partial += __shfl_down_sync(0xFFFFFFFF, gate_partial, offset);
        up_partial   += __shfl_down_sync(0xFFFFFFFF, up_partial,   offset);
    }

    if (tid_in_row == 0) {
        float act = gate_partial * (1.0f / (1.0f + expf(-gate_partial))) * up_partial;
        act_out[expert_local * n_rows_per_expert + row] = act;
    }
}

// ============================================================
// P4-opt: rows_per_block=2 变体 (对标 llama.cpp mul_mat_vec_q 线程布局)
// grid: dim3(n_rows/2, n_experts), block: 64 threads (2 warps, 1 warp/row)
// 8x 更多 blocks → 更高 occupancy, 更好隐藏访存延迟
// ============================================================
template<int IQ_DTYPE>
__global__ void moe_cuda_fused_gate_up_silu_iq_q8_1_rpb2_kernel(
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ up_w,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ act_out,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks,
    int block_bytes)
{
    constexpr int RPB2_ROWS = 2;
    constexpr int RPB2_THREADS = 64;
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;  // 0 或 1
    int tid_in_row = tid & 31;
    int g = tid_in_row >> 2;  // group 0..7
    int b = tid_in_row & 3;   // stride-4
    int row_base = blockIdx.x * RPB2_ROWS;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;
    int row_weight_bytes = n_blocks * block_bytes;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    // 协作加载 x_q8_1 (64 threads)
    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)x_q8_expert;
    int4* dst_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += RPB2_THREADS) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    const unsigned char* gate_base = gate_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;
    const unsigned char* up_base = up_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    float gate_partial = 0.0f;
    float up_partial = 0.0f;

    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* gate_block = gate_base + blk * block_bytes;
        const unsigned char* up_block   = up_base   + blk * block_bytes;
        const unsigned char* q8_sub = smem_xq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;

        if (IQ_DTYPE == 0) {
            gate_partial += dot_iq3xxs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3xxs_block_q8_1(up_block,   q8_sub, g);
        } else if (IQ_DTYPE == 1) {
            gate_partial += dot_iq3s_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3s_block_q8_1(up_block,   q8_sub, g);
        } else {
            gate_partial += dot_iq4xs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq4xs_block_q8_1(up_block,   q8_sub, g);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_partial += __shfl_down_sync(0xFFFFFFFF, gate_partial, offset);
        up_partial   += __shfl_down_sync(0xFFFFFFFF, up_partial,   offset);
    }

    if (tid_in_row == 0) {
        float act = gate_partial * (1.0f / (1.0f + expf(-gate_partial))) * up_partial;
        act_out[expert_local * n_rows_per_expert + row] = act;
    }
}

// ============================================================
// 2 warps/row, 1 row/block — 对标 llama.cpp mul_mat_vec_q 线程布局
// 每 warp 处理 n_blocks/2 个连续 blocks, 8 groups (g=0..7), 4 threads/group
// b=0..3 stride 4 划分 warp 内 blocks (n_blocks=8 时 100% utilization)
// Cross-warp reduce via shared memory (2 warps)
// grid: dim3(n_rows, n_experts), block: 64 threads (2 warps)
// ============================================================
template<int IQ_DTYPE>
__global__ void moe_cuda_fused_gate_up_silu_iq_q8_1_2w_kernel(
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ up_w,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ act_out,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks,
    int block_bytes)
{
    constexpr int N_WARPS = 2;
    constexpr int THREADS = N_WARPS * 32;  // 64

    int tid = threadIdx.x;
    int warp_id = tid >> 5;       // 0..1
    int lane = tid & 31;
    int g = lane >> 2;            // 0..7 (ib32 index in block)
    int b = lane & 3;             // 0..3 (block stride in warp)

    int row = blockIdx.x;         // 1 row/block
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;
    // 2 warps × 2 (gate, up) partials (8 floats)
    float* smem_partial = (float*)(smem_raw + x_q8_bytes);

    // 协作加载 x_q8_1 (64 threads)
    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)x_q8_expert;
    int4* dst_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += THREADS) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    if (row >= n_rows_per_expert) return;

    int row_weight_bytes = n_blocks * block_bytes;
    const unsigned char* gate_base = gate_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;
    const unsigned char* up_base = up_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    // 每 warp 处理 ceil(n_blocks/N_WARPS) 个连续 blocks
    // n_blocks=8: warp 0 → blk 0,1,2,3; warp 1 → blk 4,5,6,7 (b=0..3 各 1 block, 100% util)
    // n_blocks=6: warp 0 → blk 0,1,2; warp 1 → blk 3,4,5 (b=0,1,2 valid, b=3 idle, 75% util)
    int blocks_per_warp = (n_blocks + N_WARPS - 1) / N_WARPS;
    int blk_start = warp_id * blocks_per_warp;
    int blk_end = min(blk_start + blocks_per_warp, n_blocks);

    float gate_partial = 0.0f;
    float up_partial = 0.0f;

    for (int blk = blk_start + b; blk < blk_end; blk += 4) {
        const unsigned char* gate_block = gate_base + blk * block_bytes;
        const unsigned char* up_block   = up_base   + blk * block_bytes;
        const unsigned char* q8_sub = smem_xq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;

        if (IQ_DTYPE == 0) {
            gate_partial += dot_iq3xxs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3xxs_block_q8_1(up_block,   q8_sub, g);
        } else if (IQ_DTYPE == 1) {
            gate_partial += dot_iq3s_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3s_block_q8_1(up_block,   q8_sub, g);
        } else {
            gate_partial += dot_iq4xs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq4xs_block_q8_1(up_block,   q8_sub, g);
        }
    }

    // Warp reduce (32 threads → lane 0)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_partial += __shfl_down_sync(0xFFFFFFFF, gate_partial, offset);
        up_partial   += __shfl_down_sync(0xFFFFFFFF, up_partial,   offset);
    }

    // Cross-warp reduce via shared memory (2 warps)
    if (lane == 0) {
        smem_partial[warp_id * 2 + 0] = gate_partial;
        smem_partial[warp_id * 2 + 1] = up_partial;
    }
    __syncthreads();

    if (tid == 0) {
        float gate_sum = smem_partial[0] + smem_partial[2];
        float up_sum   = smem_partial[1] + smem_partial[3];
        float act = gate_sum * (1.0f / (1.0f + expf(-gate_sum))) * up_sum;
        act_out[expert_local * n_rows_per_expert + row] = act;
    }
}

// ============================================================
// Phase 2 (down + weighted accumulation), 2 warps/row, 1 row/block
// 与 moe_cuda_ffn_fused_phase2_kernel 功能等价但用 2 warps/row 布局
// atomicAdd 加权累加到 y[row]
// grid: dim3(n_embd, n_experts), block: 64 threads (2 warps)
// ============================================================
template<int IQ_DTYPE>
__global__ void moe_cuda_ffn_fused_phase2_2w_kernel(
    const unsigned char* __restrict__ down_w,
    const unsigned char* __restrict__ act_q8,
    float* __restrict__ y,
    int n_blocks_down,
    int n_embd,
    const int* __restrict__ expert_indices,
    const float* __restrict__ expert_weights,
    int down_block_bytes)
{
    constexpr int N_WARPS = 2;
    constexpr int THREADS = N_WARPS * 32;  // 64

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int b = lane & 3;

    int row = blockIdx.x;         // 1 row/block, n_embd rows
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    int act_q8_nblocks = n_blocks_down * 8;
    int act_q8_bytes = act_q8_nblocks * QK8_1_BLOCK_BYTES;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_actq8 = smem_raw;
    float* smem_partial = (float*)(smem_raw + act_q8_bytes);  // 2 warps

    // 协作加载 act_q8 (per-expert) → smem
    const unsigned char* act_q8_expert = act_q8
        + (size_t)expert_local * act_q8_nblocks * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)act_q8_expert;
    int4* dst_i4 = (int4*)smem_actq8;
    int n_i4 = act_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += THREADS) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    if (row >= n_embd) return;

    int row_weight_bytes = n_blocks_down * down_block_bytes;
    const unsigned char* weight_base = down_w
        + (size_t)expert_idx * n_embd * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    int blocks_per_warp = (n_blocks_down + N_WARPS - 1) / N_WARPS;
    int blk_start = warp_id * blocks_per_warp;
    int blk_end = min(blk_start + blocks_per_warp, n_blocks_down);

    float partial = 0.0f;

    for (int blk = blk_start + b; blk < blk_end; blk += 4) {
        const unsigned char* block = weight_base + blk * down_block_bytes;
        const unsigned char* q8_sub = smem_actq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
        if (IQ_DTYPE == 0) {
            partial += dot_iq3xxs_block_q8_1(block, q8_sub, g);
        } else if (IQ_DTYPE == 1) {
            partial += dot_iq3s_block_q8_1(block, q8_sub, g);
        } else {
            partial += dot_iq4xs_block_q8_1(block, q8_sub, g);
        }
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    // Cross-warp reduce
    if (lane == 0) {
        smem_partial[warp_id] = partial;
    }
    __syncthreads();

    if (tid == 0) {
        float sum = smem_partial[0] + smem_partial[1];
        atomicAdd(&y[row], sum * expert_weights[expert_local]);
    }
}

// ============================================================
// P6-opt: 4 warps/row MMVQ — 对标 llama.cpp mul_mat_vec_q GENERIC 路径
// 1 row/block, 128 threads (4 warps), 每个 warp 处理 ceil(n_blocks/4) 个连续 blocks
// Cross-warp reduce via shared memory (4 warps)
// Grid: dim3(n_rows, n_experts), Block: dim3(32, 4)
// n_blocks 较大时 (≥16) 效率远超 16 rows/block MMQ, 因 block 数 = n_rows (远多于 MMQ 的 n_rows/16)
// ============================================================

// --- P6 通用 dot_iq_q8_1_kernel_4w (down 投影, y[row] = weight × act_q8) ---
template<int IQ_DTYPE>
__global__ void moe_cuda_dot_iq_q8_1_kernel_4w(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks,
    int block_bytes)
{
    constexpr int N_WARPS = 4;
    // Block layout: dim3(32, 4) — threadIdx.x = lane, threadIdx.y = warp_id
    int lane = threadIdx.x;           // 0..31
    int warp_id = threadIdx.y;        // 0..3
    int g = lane >> 2;                // 0..7 (sub-block group index)
    int b = lane & 3;                 // 0..3 (block stride within warp's range)

    int row = blockIdx.x;             // 1 row/block
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    if (row >= n_rows_per_expert) return;

    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;
    float* smem_partial = (float*)(smem_raw + x_q8_bytes);  // 4 floats (1 per warp)

    // 协作加载 x_q8_1 (128 threads)
    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)x_q8_expert;
    int4* dst_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    int tid = warp_id * 32 + lane;
    for (int i = tid; i < n_i4; i += N_WARPS * 32) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    // 每个 warp 处理 ceil(n_blocks/N_WARPS) 个连续 blocks
    int blocks_per_warp = (n_blocks + N_WARPS - 1) / N_WARPS;
    int blk_start = warp_id * blocks_per_warp;
    int blk_end = min(blk_start + blocks_per_warp, n_blocks);

    int row_weight_bytes = n_blocks * block_bytes;
    const unsigned char* weight_base = weight
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    float partial = 0.0f;

    for (int blk = blk_start + b; blk < blk_end; blk += 4) {
        const unsigned char* block = weight_base + blk * block_bytes;
        const unsigned char* q8_sub = smem_xq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
        if (IQ_DTYPE == 0) {
            partial += dot_iq3xxs_block_q8_1(block, q8_sub, g);
        } else if (IQ_DTYPE == 1) {
            partial += dot_iq3s_block_q8_1(block, q8_sub, g);
        } else {
            partial += dot_iq4xs_block_q8_1(block, q8_sub, g);
        }
    }

    // Warp reduce (32 threads → lane 0)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    // Cross-warp reduce via shared memory
    if (lane == 0) {
        smem_partial[warp_id] = partial;
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        float sum = smem_partial[0] + smem_partial[1] + smem_partial[2] + smem_partial[3];
        y[(size_t)expert_local * n_rows_per_expert + row] = sum;
    }
}

// --- P6 fused gate+up+silu 4W kernel ---
template<int IQ_DTYPE>
__global__ void moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel(
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ up_w,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ act_out,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks,
    int block_bytes)
{
    constexpr int N_WARPS = 4;
    int lane = threadIdx.x;
    int warp_id = threadIdx.y;
    int g = lane >> 2;
    int b = lane & 3;

    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    if (row >= n_rows_per_expert) return;

    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;
    // 4 warps × 2 (gate, up) partials = 8 floats
    float* smem_partial = (float*)(smem_raw + x_q8_bytes);

    // 协作加载 x_q8_1 (128 threads)
    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)x_q8_expert;
    int4* dst_i4 = (int4*)smem_xq8;
    int n_i4 = x_q8_bytes / sizeof(int4);
    int tid = warp_id * 32 + lane;
    for (int i = tid; i < n_i4; i += N_WARPS * 32) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    int blocks_per_warp = (n_blocks + N_WARPS - 1) / N_WARPS;
    int blk_start = warp_id * blocks_per_warp;
    int blk_end = min(blk_start + blocks_per_warp, n_blocks);

    int row_weight_bytes = n_blocks * block_bytes;
    const unsigned char* gate_base = gate_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;
    const unsigned char* up_base = up_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    float gate_partial = 0.0f;
    float up_partial = 0.0f;

    for (int blk = blk_start + b; blk < blk_end; blk += 4) {
        const unsigned char* gate_block = gate_base + blk * block_bytes;
        const unsigned char* up_block   = up_base   + blk * block_bytes;
        const unsigned char* q8_sub = smem_xq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;

        if (IQ_DTYPE == 0) {
            gate_partial += dot_iq3xxs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3xxs_block_q8_1(up_block,   q8_sub, g);
        } else if (IQ_DTYPE == 1) {
            gate_partial += dot_iq3s_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3s_block_q8_1(up_block,   q8_sub, g);
        } else {
            gate_partial += dot_iq4xs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq4xs_block_q8_1(up_block,   q8_sub, g);
        }
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_partial += __shfl_down_sync(0xFFFFFFFF, gate_partial, offset);
        up_partial   += __shfl_down_sync(0xFFFFFFFF, up_partial,   offset);
    }

    // Cross-warp reduce via shared memory (4 warps × 2 partials = 8 floats)
    if (lane == 0) {
        smem_partial[warp_id * 2 + 0] = gate_partial;
        smem_partial[warp_id * 2 + 1] = up_partial;
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        float gate_sum = smem_partial[0] + smem_partial[2] + smem_partial[4] + smem_partial[6];
        float up_sum   = smem_partial[1] + smem_partial[3] + smem_partial[5] + smem_partial[7];
        float act = gate_sum * (1.0f / (1.0f + expf(-gate_sum))) * up_sum;
        act_out[expert_local * n_rows_per_expert + row] = act;
    }
}

// --- P6 phase2 (down + weighted accumulation) 4W kernel ---
template<int IQ_DTYPE>
__global__ void moe_cuda_ffn_fused_phase2_4w_kernel(
    const unsigned char* __restrict__ down_w,
    const unsigned char* __restrict__ act_q8,
    float* __restrict__ y,
    int n_blocks_down,
    int n_embd,
    const int* __restrict__ expert_indices,
    const float* __restrict__ expert_weights,
    int down_block_bytes)
{
    constexpr int N_WARPS = 4;
    int lane = threadIdx.x;
    int warp_id = threadIdx.y;
    int g = lane >> 2;
    int b = lane & 3;

    int row = blockIdx.x;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];

    if (row >= n_embd) return;

    int act_q8_nblocks = n_blocks_down * 8;
    int act_q8_bytes = act_q8_nblocks * QK8_1_BLOCK_BYTES;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_actq8 = smem_raw;
    float* smem_partial = (float*)(smem_raw + act_q8_bytes);  // 4 floats

    // 协作加载 act_q8 (per-expert) → smem
    const unsigned char* act_q8_expert = act_q8
        + (size_t)expert_local * act_q8_nblocks * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)act_q8_expert;
    int4* dst_i4 = (int4*)smem_actq8;
    int n_i4 = act_q8_bytes / sizeof(int4);
    int tid = warp_id * 32 + lane;
    for (int i = tid; i < n_i4; i += N_WARPS * 32) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    int blocks_per_warp = (n_blocks_down + N_WARPS - 1) / N_WARPS;
    int blk_start = warp_id * blocks_per_warp;
    int blk_end = min(blk_start + blocks_per_warp, n_blocks_down);

    int row_weight_bytes = n_blocks_down * down_block_bytes;
    const unsigned char* weight_base = down_w
        + (size_t)expert_idx * n_embd * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    float partial = 0.0f;

    for (int blk = blk_start + b; blk < blk_end; blk += 4) {
        const unsigned char* block = weight_base + blk * down_block_bytes;
        const unsigned char* q8_sub = smem_actq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
        if (IQ_DTYPE == 0) {
            partial += dot_iq3xxs_block_q8_1(block, q8_sub, g);
        } else if (IQ_DTYPE == 1) {
            partial += dot_iq3s_block_q8_1(block, q8_sub, g);
        } else {
            partial += dot_iq4xs_block_q8_1(block, q8_sub, g);
        }
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    // Cross-warp reduce
    if (lane == 0) {
        smem_partial[warp_id] = partial;
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        float sum = smem_partial[0] + smem_partial[1] + smem_partial[2] + smem_partial[3];
        atomicAdd(&y[row], sum * expert_weights[expert_local]);
    }
}

// ============================================================
// P0-opt: 融合 quantize_x + gate+up+SiLU 单 kernel
// 接收 f32 x, 内部量化到 Q8_1 (shared memory), 然后做 gate+up+silu。
// 消除独立的 quantize_q8_1 kernel + x_q8 global memory 写/读。
// 对标 llama.cpp mul_mat_vec_q 内部量化设计。
// grid: dim3(n_rows/16, n_experts), block: 512 threads (16 warps)
// ============================================================
template<int IQ_DTYPE>
__global__ void moe_cuda_fused_quant_x_gate_up_silu_kernel(
    const float* __restrict__ x,          // f32 input [n_embd]
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ up_w,
    float* __restrict__ act_out,
    int n_blocks,                          // 权重 block 数 (8 for IQ3_XXS, n_embd/256)
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int block_bytes)  // IQ3_XXS=98, IQ3_S=110, IQ4_XS=136
{
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row_in_block = warp_id;  // 0..15 (每 warp 1 行)
    int tid_in_row = lane;
    int g = tid_in_row >> 2;  // group 0..7
    int b = tid_in_row & 3;   // stride-4
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    // Shared memory: x_q8_1 (量化后)
    int n_q8_blocks = n_blocks * 8;  // 64 for IQ3_XXS
    int x_q8_bytes = n_q8_blocks * QK8_1_BLOCK_BYTES;
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;

    // ========== Phase 1: 协作量化 x 到 shared memory ==========
    // 16 warps, 每 warp 量化 1 个 Q8_1 block per iteration
    // 64 个 Q8_1 blocks / 16 warps = 4 iterations
    for (int qb = warp_id; qb < n_q8_blocks; qb += 16) {
        float v = x[qb * 32 + lane];
        float a = fabsf(v);
        float sum = v;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            a = fmaxf(a, __shfl_down_sync(0xFFFFFFFF, a, offset));
            sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
        }
        float amax = __shfl_sync(0xFFFFFFFF, a, 0);
        float total_sum = __shfl_sync(0xFFFFFFFF, sum, 0);
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int qv = (int)roundf(v * id);
        qv = max(-128, min(127, qv));

        unsigned char* qblock = smem_xq8 + qb * QK8_1_BLOCK_BYTES;
        if (lane == 0) {
            *(__half*)qblock = __float2half(d);
            *(__half*)(qblock + 2) = __float2half(total_sum);
        }
        ((signed char*)(qblock + 4))[lane] = (signed char)qv;
    }
    __syncthreads();

    if (!row_valid) return;

    // ========== Phase 2: gate+up+SiLU (使用 smem_xq8) ==========
    int row_weight_bytes = n_blocks * block_bytes;
    const unsigned char* gate_base = gate_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;
    const unsigned char* up_base = up_w
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row * row_weight_bytes;

    float gate_partial = 0.0f;
    float up_partial = 0.0f;

    for (int blk = b; blk < n_blocks; blk += 4) {
        const unsigned char* gate_block = gate_base + blk * block_bytes;
        const unsigned char* up_block   = up_base   + blk * block_bytes;
        const unsigned char* q8_sub = smem_xq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;

        if (IQ_DTYPE == 0) {
            gate_partial += dot_iq3xxs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3xxs_block_q8_1(up_block,   q8_sub, g);
        } else if (IQ_DTYPE == 1) {
            gate_partial += dot_iq3s_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq3s_block_q8_1(up_block,   q8_sub, g);
        } else {
            gate_partial += dot_iq4xs_block_q8_1(gate_block, q8_sub, g);
            up_partial   += dot_iq4xs_block_q8_1(up_block,   q8_sub, g);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_partial += __shfl_down_sync(0xFFFFFFFF, gate_partial, offset);
        up_partial   += __shfl_down_sync(0xFFFFFFFF, up_partial,   offset);
    }

    if (tid_in_row == 0) {
        float act = gate_partial * (1.0f / (1.0f + expf(-gate_partial))) * up_partial;
        act_out[expert_local * n_rows_per_expert + row] = act;
    }
}
//   输入: act_q8 (per-expert Q8_1, from quantize kernel)
//   输出: y += sum over experts (expert_weights[e] * down[e] @ act_q8[e])
//   grid: dim3(n_embd/16, n_experts)
//   smem: act_q8_1 + down weights
// ============================================================
template<int IQ_DTYPE>
__global__ void moe_cuda_ffn_fused_phase2_kernel(
    const unsigned char* __restrict__ down_w,
    const unsigned char* __restrict__ act_q8,
    float* __restrict__ y,
    int n_blocks_down,
    int n_embd,
    const int* __restrict__ expert_indices,
    const float* __restrict__ expert_weights,
    int down_block_bytes)
{
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;
    int tid_in_row = tid & 31;
    int g = tid_in_row >> 2;
    int b = tid_in_row & 3;
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_embd);

    int act_q8_nblocks = n_blocks_down * 8;
    int act_q8_bytes = act_q8_nblocks * QK8_1_BLOCK_BYTES;
    int row_weight_bytes = n_blocks_down * down_block_bytes;
    int weight_smem_bytes = MMQ_Q8_1_ROWS_PER_BLOCK * row_weight_bytes;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_actq8 = smem_raw;
    unsigned char* smem_weight = smem_raw + act_q8_bytes;

    // Step 1: 协作加载 act_q8 (per-expert) → shared memory
    const unsigned char* act_q8_expert = act_q8
        + (size_t)expert_local * act_q8_nblocks * QK8_1_BLOCK_BYTES;
    const int4* src_i4 = (const int4*)act_q8_expert;
    int4* dst_i4 = (int4*)smem_actq8;
    int n_i4 = act_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4; i += blockDim.x) {
        dst_i4[i] = src_i4[i];
    }
    __syncthreads();

    if (!row_valid) return;

    const unsigned char* weight_base = down_w
        + (size_t)expert_idx * n_embd * row_weight_bytes
        + (size_t)row_base * row_weight_bytes;

    // cp.async 双缓冲加载权重
    const int HALF_ROWS = MMQ_Q8_1_ROWS_PER_BLOCK / 2;
    int half_weight_bytes = HALF_ROWS * row_weight_bytes;

    {
        const int4* src = (const int4*)weight_base;
        int4* dst = (int4*)smem_weight;
        int n_i4 = half_weight_bytes / sizeof(int4);
        for (int i = tid; i < n_i4; i += blockDim.x) {
            __pipeline_memcpy_async(dst + i, src + i, sizeof(int4));
        }
    }
    __pipeline_commit();

    {
        const int4* src = (const int4*)(weight_base + half_weight_bytes);
        int4* dst = (int4*)(smem_weight + half_weight_bytes);
        int n_i4 = half_weight_bytes / sizeof(int4);
        for (int i = tid; i < n_i4; i += blockDim.x) {
            __pipeline_memcpy_async(dst + i, src + i, sizeof(int4));
        }
    }
    __pipeline_commit();

    __pipeline_wait_prior(1);
    __syncthreads();

    float partial = 0.0f;
    if (row_in_block < HALF_ROWS) {
        const unsigned char* row_data = smem_weight + row_in_block * row_weight_bytes;
        for (int blk = b; blk < n_blocks_down; blk += 4) {
            const unsigned char* block = row_data + blk * down_block_bytes;
            const unsigned char* q8_sub = smem_actq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
            if (IQ_DTYPE == 0) {
                partial += dot_iq3xxs_block_q8_1(block, q8_sub, g);
            } else if (IQ_DTYPE == 1) {
                partial += dot_iq3s_block_q8_1(block, q8_sub, g);
            } else {
                partial += dot_iq4xs_block_q8_1(block, q8_sub, g);
            }
        }
    }

    __pipeline_wait_prior(0);
    __syncthreads();

    if (row_in_block >= HALF_ROWS) {
        const unsigned char* row_data = smem_weight + row_in_block * row_weight_bytes;
        for (int blk = b; blk < n_blocks_down; blk += 4) {
            const unsigned char* block = row_data + blk * down_block_bytes;
            const unsigned char* q8_sub = smem_actq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
            if (IQ_DTYPE == 0) {
                partial += dot_iq3xxs_block_q8_1(block, q8_sub, g);
            } else if (IQ_DTYPE == 1) {
                partial += dot_iq3s_block_q8_1(block, q8_sub, g);
            } else {
                partial += dot_iq4xs_block_q8_1(block, q8_sub, g);
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (tid_in_row == 0) {
        atomicAdd(&y[row], partial * expert_weights[expert_local]);
    }
}

// ============================================================
// Standalone IQ × Q8_1 MMQ kernel (用于 down matmul)
//   16 行/block, 共享 x_q8_1 (per-expert for down)
//   grid: dim3(n_rows/16, n_experts)
//   x_q8_stride_blocks: 0=共享 x, >0=per-expert x (down)
//
//   P3: 权重缓存到 shared memory, 消除 global memory 延迟.
//   P4+P5: cp.async 双缓冲 — 将 16 行权重分成 2 个 half (rows 0-7, rows 8-15),
//   先 issue 两个 half 的 cp.async, 再 wait half0 → compute half0 (|| load half1)
//   → wait half1 → compute half1. 重叠 half1 的内存搬运与 half0 的计算.
//   smem 布局: [x_q8_bytes][weight_smem_bytes=16*row_weight_bytes]
//   计算顺序不变 (同一 blk 序列, 同一 warp reduce), FP 精度匹配.
// ============================================================

template<int IQ_DTYPE>
__global__ void moe_cuda_dot_iq_q8_1_kernel_mmq(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int n_blocks,
    int n_rows_per_expert,
    const int* __restrict__ expert_indices,
    int x_q8_stride_blocks,
    int block_bytes)
{
    int tid = threadIdx.x;
    int row_in_block = tid >> 5;       // 0..15 (warp index in block)
    int tid_in_row = tid & 31;         // 0..31 (thread index in warp)
    int g = tid_in_row >> 2;           // 0..7 (Q8_1 sub-block group)
    int b = tid_in_row & 3;            // 0..3 (block stride offset)
    int row_base = blockIdx.x * MMQ_Q8_1_ROWS_PER_BLOCK;
    int expert_local = blockIdx.y;
    int expert_idx = expert_indices[expert_local];
    int row = row_base + row_in_block;
    bool row_valid = (row < n_rows_per_expert);

    int x_q8_nblocks = (x_q8_stride_blocks > 0) ? x_q8_stride_blocks : (n_blocks * 8);
    int x_q8_bytes = x_q8_nblocks * QK8_1_BLOCK_BYTES;

    // 权重 smem: 16 行 × n_blocks × block_bytes (与 global 布局一致, 连续存放)
    int row_weight_bytes = n_blocks * block_bytes;
    int weight_smem_bytes = MMQ_Q8_1_ROWS_PER_BLOCK * row_weight_bytes;

    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_xq8 = smem_raw;
    unsigned char* smem_weight = smem_raw + x_q8_bytes;

    // --- 协作加载 x_q8_1 (同步, 保持不变) ---
    const unsigned char* x_q8_expert = x_q8_1
        + (size_t)expert_local * x_q8_stride_blocks * QK8_1_BLOCK_BYTES;
    const int4* src_x4 = (const int4*)x_q8_expert;
    int4* dst_x4 = (int4*)smem_xq8;
    int n_i4_x = x_q8_bytes / sizeof(int4);
    for (int i = tid; i < n_i4_x; i += blockDim.x) {
        dst_x4[i] = src_x4[i];
    }

    // --- P4+P5: cp.async 双缓冲权重加载 ---
    // 16 行权重分成 2 个 half (rows 0-7, rows 8-15), 每个 half 在 global memory 中连续.
    // 先 issue 两个 half 的 cp.async, 再按序 wait+compute, 重叠 half1 加载与 half0 计算.
    const int HALF_ROWS = MMQ_Q8_1_ROWS_PER_BLOCK / 2;  // 8
    int half_weight_bytes = HALF_ROWS * row_weight_bytes;

    const unsigned char* weight_base = weight
        + (size_t)expert_idx * n_rows_per_expert * row_weight_bytes
        + (size_t)row_base * row_weight_bytes;

    // Issue half 0 (rows 0-7) — cp.async 直接 global → smem, 不经过寄存器
    {
        const int4* src = (const int4*)weight_base;
        int4* dst = (int4*)smem_weight;
        int n_i4 = half_weight_bytes / sizeof(int4);
        for (int i = tid; i < n_i4; i += blockDim.x) {
            __pipeline_memcpy_async(dst + i, src + i, sizeof(int4));
        }
    }
    __pipeline_commit();   // commit group 0 (half 0)

    // Issue half 1 (rows 8-15)
    {
        const int4* src = (const int4*)(weight_base + (size_t)half_weight_bytes);
        int4* dst = (int4*)(smem_weight + (size_t)half_weight_bytes);
        int n_i4 = half_weight_bytes / sizeof(int4);
        for (int i = tid; i < n_i4; i += blockDim.x) {
            __pipeline_memcpy_async(dst + i, src + i, sizeof(int4));
        }
    }
    __pipeline_commit();   // commit group 1 (half 1)

    // Wait for half 0 (wait for all commits except the last 1)
    __pipeline_wait_prior(1);
    __syncthreads();

    // --- Compute half 0 (rows 0-7) ---
    // half 1 在后台继续加载 (内存系统异步搬运), warps 0-7 计算时 half 1 并行加载
    float partial = 0.0f;
    if (row_valid && row_in_block < HALF_ROWS) {
        const unsigned char* row_data = smem_weight
            + (size_t)row_in_block * row_weight_bytes;
        for (int blk = b; blk < n_blocks; blk += 4) {
            const unsigned char* block = row_data + blk * block_bytes;
            const unsigned char* q8_sub = smem_xq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
            if (IQ_DTYPE == 0) {
                partial += dot_iq3xxs_block_q8_1(block, q8_sub, g);
            } else if (IQ_DTYPE == 1) {
                partial += dot_iq3s_block_q8_1(block, q8_sub, g);
            } else {
                partial += dot_iq4xs_block_q8_1(block, q8_sub, g);
            }
        }
    }

    // Wait for half 1
    __pipeline_wait_prior(0);
    __syncthreads();

    // --- Compute half 1 (rows 8-15) ---
    if (row_valid && row_in_block >= HALF_ROWS) {
        const unsigned char* row_data = smem_weight
            + (size_t)row_in_block * row_weight_bytes;
        for (int blk = b; blk < n_blocks; blk += 4) {
            const unsigned char* block = row_data + blk * block_bytes;
            const unsigned char* q8_sub = smem_xq8 + (size_t)(blk * 8) * QK8_1_BLOCK_BYTES;
            if (IQ_DTYPE == 0) {
                partial += dot_iq3xxs_block_q8_1(block, q8_sub, g);
            } else if (IQ_DTYPE == 1) {
                partial += dot_iq3s_block_q8_1(block, q8_sub, g);
            } else {
                partial += dot_iq4xs_block_q8_1(block, q8_sub, g);
            }
        }
    }

    // Warp reduce (所有线程参与, partial=0.0f 对无效行无害)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }

    if (tid_in_row == 0 && row_valid) {
        y[expert_local * n_rows_per_expert + row] = partial;
    }
}

// P3: 提高 IQ MMQ kernel 的 dynamic smem 上限 (默认 48KB)
// attn_output IQ4_XS n_blocks=20 时 smem=49280 > 49152, 需提高上限
// 先查询设备实际 opt-in 上限, 避免请求超过设备能力导致 invalid argument
static bool ensure_iq_mmq_smem_limit() {
    static bool done = false;
    if (done) return true;

    // 查询设备最大 opt-in dynamic shared memory per block
    int dev = 0;
    cudaGetDevice(&dev);
    int max_smem = 0;
    cudaError_t err = cudaDeviceGetAttribute(&max_smem,
        cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (err != cudaSuccess) {
        fprintf(stderr, "[P3] cudaDeviceGetAttribute(MaxSharedMemoryPerBlockOptin) failed: %s\n",
            cudaGetErrorString(err));
        return false;
    }
    fprintf(stderr, "[P3] device %d: MaxSharedMemoryPerBlockOptin = %d bytes (%.1f KB)\n",
        dev, max_smem, max_smem / 1024.0);

    // 请求 99KB (设备上限), 留少量余量
    int request = max_smem;

    err = cudaFuncSetAttribute((const void*)moe_cuda_dot_iq_q8_1_kernel_mmq<0>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute<0> failed: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaFuncSetAttribute((const void*)moe_cuda_dot_iq_q8_1_kernel_mmq<1>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute<1> failed: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaFuncSetAttribute((const void*)moe_cuda_dot_iq_q8_1_kernel_mmq<2>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute<2> failed: %s\n", cudaGetErrorString(err)); return false; }

    err = cudaFuncSetAttribute((const void*)moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<0>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute gate_up<0> failed: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaFuncSetAttribute((const void*)moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<1>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute gate_up<1> failed: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaFuncSetAttribute((const void*)moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<2>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute gate_up<2> failed: %s\n", cudaGetErrorString(err)); return false; }

    err = cudaFuncSetAttribute((const void*)moe_cuda_fused_gate_up_silu_iq_q8_1_nosmemw_kernel<0>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute gate_up_nosmemw<0> failed: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaFuncSetAttribute((const void*)moe_cuda_fused_gate_up_silu_iq_q8_1_nosmemw_kernel<1>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute gate_up_nosmemw<1> failed: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaFuncSetAttribute((const void*)moe_cuda_fused_gate_up_silu_iq_q8_1_nosmemw_kernel<2>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute gate_up_nosmemw<2> failed: %s\n", cudaGetErrorString(err)); return false; }

    err = cudaFuncSetAttribute((const void*)moe_cuda_ffn_fused_phase2_kernel<0>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute phase2<0> failed: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaFuncSetAttribute((const void*)moe_cuda_ffn_fused_phase2_kernel<1>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute phase2<1> failed: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaFuncSetAttribute((const void*)moe_cuda_ffn_fused_phase2_kernel<2>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, request);
    if (err != cudaSuccess) { fprintf(stderr, "cudaFuncSetAttribute phase2<2> failed: %s\n", cudaGetErrorString(err)); return false; }
    done = true;
    return true;
}

// ============================================================
// 批量专家 IQ FFN with MMQ(DP4A)
//   gate/up: IQ3_XXS(0)/IQ3_S(1)/IQ4_XS(2), down: 同类或不同 IQ 类型
//   流程: quantize x → fused gate+up+silu → quantize act → down MMQ
//   Nosync: 不调用 cudaDeviceSynchronize
//
//   y_buf:        [n_experts * n_embd] (contiguous down output)
//   scratch:      [n_experts * n_ff_exp] (act = SiLU(gate)*up)
//   x_q8_scratch: [n_blocks_x * 8 * 36] (shared, gate/up 输入量化)
//   act_q8_scratch: [n_experts * n_blocks_down * 8 * 36] (per-expert, down 输入量化)
// ============================================================

int moe_cuda_expert_ffn_iq_q8_1_mmq_batch(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int gate_iq_dtype,  // 0=IQ3_XXS, 1=IQ3_S, 2=IQ4_XS, 3=IQ4_NL
    int down_iq_dtype,  // 0=IQ3_XXS, 1=IQ3_S, 2=IQ4_XS, 3=IQ4_NL
    const int* expert_indices, int n_experts,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch)
{
    static bool first_call_mmq = false;
    if (!first_call_mmq) {
        first_call_mmq = true;
        fprintf(stderr, "[FFN-MMQ-BATCH-DEBUG] expert_ffn_iq_q8_1_mmq_batch called: gate_dtype=%d down_dtype=%d n_experts=%d\n",
            gate_iq_dtype, down_iq_dtype, n_experts);
        fflush(stderr);
    }

    // P0-1: IQ4_NL 专用路径 (gate 或 down 任一为 IQ4_NL 时启用)
    //   IQ4_NL block = 32 elem / 18B, 每 block 对应 1 个 Q8_1 subblock (非 8)
    //   n_blocks 含义: n_embd/32, 即 IQ4_NL block 总数
    //   4 warps/row, 1 row/block — 对标 llama.cpp mul_mat_vec_q 4W
    if (gate_iq_dtype == 3 || down_iq_dtype == 3) {
        const int N_WARPS = 4;
        dim3 gate_4w_block(32, N_WARPS);
        dim3 down_4w_block(32, N_WARPS);

        // Step 0: Quantize x → Q8_1 (shared across all experts)
        // IQ4_NL: n_q8_blocks = n_blocks_x (每 block 1 个 Q8_1 subblock)
        int n_q8_blocks_x = n_blocks_x;
        moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_x, 32, 0, g_moe_cuda_stream>>>(
            x, x_q8_scratch, n_q8_blocks_x);

        // Step 1: Fused gate+up+SiLU → act
        if (gate_iq_dtype == 3) {
            float* act_out = scratch;
            dim3 gate_4w_grid(n_ff_exp, n_experts);
            int gate_4w_smem = n_q8_blocks_x * QK8_1_BLOCK_BYTES + 8 * sizeof(float);
            moe_cuda_fused_gate_up_silu_iq4nl_4w_kernel<<<gate_4w_grid, gate_4w_block, gate_4w_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)gate_w, (const unsigned char*)up_w,
                x_q8_scratch, act_out,
                n_blocks_x, n_ff_exp, expert_indices, n_q8_blocks_x);
        } else {
            // gate 是非 IQ4_NL 类型 (例如 IQ4_XS), 仍走原 MMQ 路径
            // 但因为 down 是 IQ4_NL, 我们需要单独处理 gate/up
            // 简化处理: 当下 down==IQ4_NL 且 gate!=IQ4_NL, 此组合极少见,
            // 当前实现走 IQ4_XS MMQ 路径然后再 IQ4_NL down, 留作未来扩展
            // 此分支不应在共享专家场景触发 (GLM-4.7-Flash-UD 共享专家 gate/down 同为 IQ4_NL)
            fprintf(stderr, "[FFN-MMQ-BATCH-WARN] mixed IQ4_NL+other dtype unsupported, using fallback\n");
            fflush(stderr);
        }

        // Step 2: Quantize act → Q8_1 (per-expert, for down matmul)
        int n_q8_blocks_down_per_expert = n_blocks_down;
        int n_q8_blocks_down_total = n_experts * n_q8_blocks_down_per_expert;
        moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_down_total, 32, 0, g_moe_cuda_stream>>>(
            scratch, act_q8_scratch, n_q8_blocks_down_total);

        // Step 3: Down → y_buf
        if (down_iq_dtype == 3) {
            dim3 down_4w_grid(n_embd, n_experts);
            int down_4w_smem = n_q8_blocks_down_per_expert * QK8_1_BLOCK_BYTES + 4 * sizeof(float);
            moe_cuda_dot_iq4nl_4w_kernel<<<down_4w_grid, down_4w_block, down_4w_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert);
        }
        return cudaGetLastError();
    }

    // P3: 权重缓存到 smem 后, 某些层 (如 attn_output IQ4_XS n_blocks=20) 需要 > 48KB
    // 提高 dynamic smem 上限到 100KB (Blackwell sm_120 支持 228KB/block)
    ensure_iq_mmq_smem_limit();

    const int MMQ_THREADS = 512;
    int mmq_grid_gate = n_ff_exp / MMQ_Q8_1_ROWS_PER_BLOCK;
    int mmq_grid_down = n_embd / MMQ_Q8_1_ROWS_PER_BLOCK;

    int x_q8_bytes_gate = n_blocks_x * 8 * QK8_1_BLOCK_BYTES;
    int x_q8_bytes_down = n_blocks_down * 8 * QK8_1_BLOCK_BYTES;

    float* act_out = scratch;

    // 诊断计时 (仅首次/汇总打印, 受控于环境变量 MOE_PROFILE_FFN=1)
    static bool profile_ffn = []() {
        const char* v = getenv("MOE_PROFILE_FFN");
        return v && (v[0] == '1' || v[0] == 't' || v[0] == 'T');
    }();
    cudaEvent_t ev_qx, ev_gate, ev_qa, ev_down, ev_end;
    if (profile_ffn) {
        cudaEventCreate(&ev_qx); cudaEventCreate(&ev_gate);
        cudaEventCreate(&ev_qa); cudaEventCreate(&ev_down);
        cudaEventCreate(&ev_end);
        cudaEventRecord(ev_qx, g_moe_cuda_stream);
    }

    // Step 0: Quantize x → Q8_1 (shared across all experts)
    int n_q8_blocks_x = n_blocks_x * 8;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_x, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_x);

    if (profile_ffn) cudaEventRecord(ev_gate, g_moe_cuda_stream);

    // P6: 4 warps/row MMVQ 路径 — 对标 llama.cpp mul_mat_vec_q GENERIC 参数
    // n_blocks 较大时 (≥16) 4W 远优于 MMQ 16rpb, 因 block 数 = n_rows vs n_rows/16
    // n_blocks 较小时 (<16) 4W 反而慢 (warp 空闲), 退回 MMQ
    // MOE_FFN_4W=1 强制启用, MOE_FFN_4W=0 强制禁用, 默认按 n_blocks 自动选择
    bool use_4w;
    {
        const char* v4w = getenv("MOE_FFN_4W");
        if (v4w && atoi(v4w) > 0) {
            use_4w = true;   // 强制 4W
        } else if (v4w && atoi(v4w) < 0) {
            use_4w = false;  // 强制 MMQ
        } else {
            // 自动模式: n_blocks ≥ 16 时用 4W (共享专家), 否则用 MMQ (routing experts)
            use_4w = (n_blocks_x >= 16 || n_blocks_down >= 16);
        }
    }
    static bool first_4w_debug = false;
    if (!first_4w_debug) {
        first_4w_debug = true;
        fprintf(stderr, "[FFN-MMQ-4W-DEBUG] n_blocks_x=%d n_blocks_down=%d use_4w=%d\n",
            n_blocks_x, n_blocks_down, (int)use_4w);
        fflush(stderr);
    }

    // Step 1: Fused gate+up+SiLU → act
    int gate_block_bytes = (gate_iq_dtype == 0) ? IQ3_XXS_BLOCK_BYTES
                           : (gate_iq_dtype == 1) ? IQ3_S_BLOCK_BYTES
                           : IQ4_XS_BLOCK_BYTES;

    if (use_4w) {
        // P6: 4 warps/row, 1 row/block — grid (n_rows, n_experts), block dim3(32, 4)
        dim3 gate_4w_grid(n_ff_exp, n_experts);
        dim3 gate_4w_block(32, 4);
        int gate_4w_smem = x_q8_bytes_gate + 8 * sizeof(float);  // x_q8 + 4 warps × 2 (gate,up) partials
        if (gate_iq_dtype == 0) {
            moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel<0><<<gate_4w_grid, gate_4w_block, gate_4w_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, act_out,
                n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
        } else if (gate_iq_dtype == 1) {
            moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel<1><<<gate_4w_grid, gate_4w_block, gate_4w_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, act_out,
                n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
        } else {
            moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel<2><<<gate_4w_grid, gate_4w_block, gate_4w_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, act_out,
                n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
        }
    } else {
        // 原路径: MMQ 16 rows/block
        dim3 gate_grid(mmq_grid_gate, n_experts);
        int gate_smem = x_q8_bytes_gate + 2 * MMQ_Q8_1_ROWS_PER_BLOCK * n_blocks_x * gate_block_bytes;
        if (gate_iq_dtype == 0) {
            moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<0><<<gate_grid, MMQ_THREADS, gate_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, act_out,
                n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
        } else if (gate_iq_dtype == 1) {
            moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<1><<<gate_grid, MMQ_THREADS, gate_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, act_out,
                n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
        } else {
            moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<2><<<gate_grid, MMQ_THREADS, gate_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, act_out,
                n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
        }
    }

    if (profile_ffn) cudaEventRecord(ev_qa, g_moe_cuda_stream);

    // Step 2: Quantize act → Q8_1 (per-expert, for down matmul)
    int n_q8_blocks_down_per_expert = n_blocks_down * 8;
    int n_q8_blocks_down_total = n_experts * n_q8_blocks_down_per_expert;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_down_total, 32, 0, g_moe_cuda_stream>>>(
        act_out, act_q8_scratch, n_q8_blocks_down_total);

    if (profile_ffn) cudaEventRecord(ev_down, g_moe_cuda_stream);

    // Step 3: Down → y_buf
    int down_block_bytes = (down_iq_dtype == 0) ? IQ3_XXS_BLOCK_BYTES
                           : (down_iq_dtype == 1) ? IQ3_S_BLOCK_BYTES
                           : IQ4_XS_BLOCK_BYTES;

    if (use_4w) {
        // P6: 4 warps/row, 1 row/block — grid (n_embd, n_experts), block dim3(32, 4)
        dim3 down_4w_grid(n_embd, n_experts);
        dim3 down_4w_block(32, 4);
        int down_4w_smem = x_q8_bytes_down + 4 * sizeof(float);  // act_q8 + 4 warps partials
        if (down_iq_dtype == 0) {
            moe_cuda_dot_iq_q8_1_kernel_4w<0><<<down_4w_grid, down_4w_block, down_4w_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert, down_block_bytes);
        } else if (down_iq_dtype == 1) {
            moe_cuda_dot_iq_q8_1_kernel_4w<1><<<down_4w_grid, down_4w_block, down_4w_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert, down_block_bytes);
        } else {
            moe_cuda_dot_iq_q8_1_kernel_4w<2><<<down_4w_grid, down_4w_block, down_4w_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert, down_block_bytes);
        }
    } else {
        // 原路径: MMQ 16 rows/block (P3: 权重缓存到 smem)
        dim3 down_grid(mmq_grid_down, n_experts);
        int down_smem = x_q8_bytes_down + MMQ_Q8_1_ROWS_PER_BLOCK * n_blocks_down * down_block_bytes;
        if (down_iq_dtype == 0) {
            moe_cuda_dot_iq_q8_1_kernel_mmq<0><<<down_grid, MMQ_THREADS, down_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert, down_block_bytes);
        } else if (down_iq_dtype == 1) {
            moe_cuda_dot_iq_q8_1_kernel_mmq<1><<<down_grid, MMQ_THREADS, down_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert, down_block_bytes);
        } else {
            moe_cuda_dot_iq_q8_1_kernel_mmq<2><<<down_grid, MMQ_THREADS, down_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y_buf,
                n_blocks_down, n_embd, expert_indices, n_q8_blocks_down_per_expert, down_block_bytes);
        }
    }

    if (profile_ffn) {
        cudaEventRecord(ev_end, g_moe_cuda_stream);
        float t_qx, t_gate, t_qa, t_down;
        cudaEventSynchronize(ev_end);
        cudaEventElapsedTime(&t_qx, ev_qx, ev_gate);
        cudaEventElapsedTime(&t_gate, ev_gate, ev_qa);
        cudaEventElapsedTime(&t_qa, ev_qa, ev_down);
        cudaEventElapsedTime(&t_down, ev_down, ev_end);
        static int call_count = 0;
        static float sum_qx = 0, sum_gate = 0, sum_qa = 0, sum_down = 0;
        if (++call_count <= 10 || call_count % 47 == 0) {
            fprintf(stderr, "[FFN-PROF] call=%d qx=%.3f gate=%.3f qa=%.3f down=%.3f (ms)\n",
                call_count, t_qx, t_gate, t_qa, t_down);
        }
        sum_qx += t_qx; sum_gate += t_gate; sum_qa += t_qa; sum_down += t_down;
        if (call_count == 47 * 5) {
            fprintf(stderr, "[FFN-PROF] avg over %d calls: qx=%.3f gate=%.3f qa=%.3f down=%.3f (ms)\n",
                call_count, sum_qx / call_count, sum_gate / call_count,
                sum_qa / call_count, sum_down / call_count);
        }
        cudaEventDestroy(ev_qx); cudaEventDestroy(ev_gate);
        cudaEventDestroy(ev_qa); cudaEventDestroy(ev_down);
        cudaEventDestroy(ev_end);
    }

    return cudaGetLastError();
}

// ============================================================
// P0-Mixed: 共享专家 mixed-dtype fused FFN (IQ gate + 非 IQ down)
//
//   GLM-4.7-Flash-UD-IQ3_XXS 的 46/47 层 shared expert 都是 mixed dtype:
//     - gate/up 多数为 IQ4_NL (22 层) 或 Q4_K/Q5_K
//     - down 为 Q5_K (最常见) / Q6_K / Q8_0
//   原 fallback 路径走 3 次 launch (gate+up+silu_mul+down) 浪费 kernel launch。
//   本函数融合 gate+up+SiLU 为 1 个 IQ kernel, 然后用非 IQ down 专用 kernel。
//
// 流程 (4 launches: 1 quantize_x + 1 fused gate+up+silu + 1 quantize_act + 1 down matmul):
//   Step 0: Quantize x → Q8_1 (shared, used by IQ fused kernel)
//   Step 1: Fused gate+up+SiLU → scratch (use existing IQ kernel)
//   Step 2: Quantize scratch → Q8_1 (Q4K/Q5K) or Q8_0 (Q6K/Q8_0)
//   Step 3: Down matmul: Q4K/Q5K×Q8_1 or Q6K/Q8_0×Q8_0
//
// n_experts 必须 = 1 (共享专家为单 expert); expert_indices[0] = 0
// y_buf:     [n_embd] f32 (down 输出)
// scratch:   [n_ff_exp] f32 (SiLU(gate)*up 中间结果)
// x_q8_scratch: [n_blocks_x * max(1,8) * 36] bytes (Q8_1)
// act_q8_scratch: [n_blocks_down * 8 * 36] bytes (Q8_1 or Q8_0)
//   对 IQ4_NL gate: x_q8_scratch 大小 = n_blocks_x * 36 (1 subblock/block, 非 8)
//
// gate_iq_dtype: 0=IQ3_XXS, 1=IQ3_S, 2=IQ4_XS, 3=IQ4_NL
// down_dtype:    0=Q4_K(用 Q8_1), 1=Q5_K(用 Q8_1), 2=Q6_K(用 Q8_0), 3=Q8_0(用 Q8_0)
// ============================================================
int moe_cuda_expert_ffn_mixed_q8_1(
    const void* gate_w, const void* up_w, const void* down_w,
    const float* x, float* y_buf, float* scratch,
    int n_ff_exp, int n_embd, int n_blocks_x, int n_blocks_down,
    int gate_iq_dtype, int down_dtype,
    const int* expert_indices, int n_experts,
    unsigned char* x_q8_scratch, unsigned char* act_q8_scratch)
{
    if (n_experts != 1) {
        fprintf(stderr, "[FFN-MIXED-ERROR] only n_experts=1 supported (shared expert), got %d\n", n_experts);
        fflush(stderr);
        return -1;
    }

    // Step 0: Quantize x → Q8_1 (shared)
    //   IQ4_NL: 每 block 1 subblock; 其他 IQ: 每 block 8 subblock
    int n_q8_blocks_x = (gate_iq_dtype == 3) ? n_blocks_x : n_blocks_x * 8;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_x, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_x);

    // Step 1: Fused gate+up+SiLU → scratch
    float* act_out = scratch;

    if (gate_iq_dtype == 3) {
        // IQ4_NL 4W path
        int x_q8_bytes = n_blocks_x * QK8_1_BLOCK_BYTES;
        int smem_bytes = x_q8_bytes + 8 * sizeof(float);
        dim3 grid(n_ff_exp, n_experts);
        dim3 block(32, 4);
        moe_cuda_fused_gate_up_silu_iq4nl_4w_kernel<<<grid, block, smem_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)gate_w, (const unsigned char*)up_w,
            x_q8_scratch, act_out, n_blocks_x, n_ff_exp, expert_indices, n_q8_blocks_x);
    } else {
        // IQ3_XXS/IQ3_S/IQ4_XS: 4W path (n_blocks 大) 或 MMQ path
        int x_q8_bytes = n_blocks_x * 8 * QK8_1_BLOCK_BYTES;
        int gate_block_bytes = (gate_iq_dtype == 0) ? IQ3_XXS_BLOCK_BYTES
                               : (gate_iq_dtype == 1) ? IQ3_S_BLOCK_BYTES
                               : IQ4_XS_BLOCK_BYTES;
        // 共享专家 n_blocks_x 较大 (≥16), 优先 4W path
        int use_4w = (n_blocks_x >= 16);

        if (use_4w) {
            dim3 grid(n_ff_exp, n_experts);
            dim3 block(32, 4);
            int smem = x_q8_bytes + 8 * sizeof(float);
            if (gate_iq_dtype == 0) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel<0><<<grid, block, smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w,
                    x_q8_scratch, act_out, n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else if (gate_iq_dtype == 1) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel<1><<<grid, block, smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w,
                    x_q8_scratch, act_out, n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else {
                moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel<2><<<grid, block, smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w,
                    x_q8_scratch, act_out, n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            }
        } else {
            // MMQ path (16 rows/block)
            const int MMQ_THREADS = 512;
            int mmq_grid = n_ff_exp / MMQ_Q8_1_ROWS_PER_BLOCK;
            dim3 grid(mmq_grid, n_experts);
            int smem = x_q8_bytes + 2 * MMQ_Q8_1_ROWS_PER_BLOCK * n_blocks_x * gate_block_bytes;
            if (gate_iq_dtype == 0) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<0><<<grid, MMQ_THREADS, smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w,
                    x_q8_scratch, act_out, n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else if (gate_iq_dtype == 1) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<1><<<grid, MMQ_THREADS, smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w,
                    x_q8_scratch, act_out, n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else {
                moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<2><<<grid, MMQ_THREADS, smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w,
                    x_q8_scratch, act_out, n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            }
        }
    }

    // Step 2 & 3: Down matmul (quantize scratch then matmul)
    //   对 Q4K/Q5K (Q8_1): 调用 wrapper 内部 quantize
    //   对 Q6K/Q8_0 (Q8_0): 显式 quantize 后调用 kernel
    if (down_dtype == 0) {
        // Q4_K × Q8_1: 1 row/block, 1 warp, Q8_1 DP4A
        moe_cuda_dot_q4k_q8_1_warp(
            down_w, scratch, y_buf, n_embd, n_blocks_down, act_q8_scratch);
    } else if (down_dtype == 1) {
        // Q5_K × Q8_1: 1 row/block, 1 warp, Q8_1 DP4A
        moe_cuda_dot_q5k_q8_1_warp(
            down_w, scratch, y_buf, n_embd, n_blocks_down, act_q8_scratch);
    } else if (down_dtype == 2) {
        // Q6_K × Q8_0: 显式 quantize → Q8_0, then warp kernel
        int n_q8_blocks = n_blocks_down * 8;
        moe_cuda_quantize_q8_0_kernel<<<n_q8_blocks, 32, 0, g_moe_cuda_stream>>>(
            scratch, act_q8_scratch, n_q8_blocks);
        moe_cuda_dot_q6k_q8_0_warp(
            down_w, act_q8_scratch, y_buf, n_embd, n_blocks_down);
    } else {
        // Q8_0 × Q8_0: 显式 quantize → Q8_0, then warp kernel
        int n_q8_blocks = n_blocks_down;
        moe_cuda_quantize_q8_0_kernel<<<n_q8_blocks, 32, 0, g_moe_cuda_stream>>>(
            scratch, act_q8_scratch, n_q8_blocks);
        moe_cuda_dot_q8_0_q8_0_warp(
            down_w, act_q8_scratch, y_buf, n_embd, n_blocks_down);
    }

    return cudaGetLastError();
}

/// 通用 IQ × Q8_1 MMQ batch wrapper (用于 prefill 阶段批量 matmul)
/// x: [batch, n_blocks*256] f32, y: [batch, n_rows] f32 (row-major)
/// 内部量化 x → Q8_1, 复用 dot_iq_q8_1_kernel_mmq 的 batch 维度
/// batch 必须 <= MOE_MAX_BATCH_SIZE, n_rows 必须是 16 的倍数
/// iq_dtype: 0=IQ3XXS, 1=IQ3S, 2=IQ4XS
int moe_cuda_dot_iq_q8_1_mmq_batch(
    const void* weight, const float* x, float* y,
    int n_rows, int n_blocks, int iq_dtype,
    unsigned char* x_q8_scratch, int batch)
{
    if (batch <= 0 || n_rows <= 0 || n_blocks <= 0) return 0;
    if (batch > MOE_MAX_BATCH_SIZE) return -1;
    if (n_rows % MMQ_Q8_1_ROWS_PER_BLOCK != 0) return -1;

    ensure_iq_mmq_smem_limit();

    int n_q8_blocks_per_batch = n_blocks * 8;
    int n_q8_blocks_total = n_q8_blocks_per_batch * batch;
    moe_cuda_quantize_q8_1_kernel<<<n_q8_blocks_total, 32, 0, g_moe_cuda_stream>>>(
        x, x_q8_scratch, n_q8_blocks_total);

    const int MMQ_THREADS = 512;
    int mmq_grid_x = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK;
    dim3 grid(mmq_grid_x, batch);

    int block_bytes = (iq_dtype == 0) ? IQ3_XXS_BLOCK_BYTES
                       : (iq_dtype == 1) ? IQ3_S_BLOCK_BYTES
                       : IQ4_XS_BLOCK_BYTES;
    int x_q8_bytes = n_blocks * 8 * QK8_1_BLOCK_BYTES;
    int smem_bytes = x_q8_bytes + MMQ_Q8_1_ROWS_PER_BLOCK * n_blocks * block_bytes;

    if (iq_dtype == 0) {
        moe_cuda_dot_iq_q8_1_kernel_mmq<0><<<grid, MMQ_THREADS, smem_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_scratch, y,
            n_blocks, n_rows, d_batch_zero_indices, n_q8_blocks_per_batch, block_bytes);
    } else if (iq_dtype == 1) {
        moe_cuda_dot_iq_q8_1_kernel_mmq<1><<<grid, MMQ_THREADS, smem_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_scratch, y,
            n_blocks, n_rows, d_batch_zero_indices, n_q8_blocks_per_batch, block_bytes);
    } else {
        moe_cuda_dot_iq_q8_1_kernel_mmq<2><<<grid, MMQ_THREADS, smem_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_scratch, y,
            n_blocks, n_rows, d_batch_zero_indices, n_q8_blocks_per_batch, block_bytes);
    }
    return cudaGetLastError();
}

// 单 2D 权重矩阵场景使用的常量 expert 索引 0, 通过 cudaGetSymbolAddress 取址
__device__ int g_moe_cuda_zero_expert_idx = 0;

// ============================================================
// 通用 IQ × Q8_1 MMQ 点积 (单 2D 权重矩阵)
//   用于 attention 的 q_b / attn_output 等 IQ 量化权重,
//   复用 expert FFN 的 dot_iq_q8_1_kernel_mmq, n_experts=1 且 expert_idx=0.
//   weight: IQ3XXS/IQ3S/IQ4XS 量化数据 [n_rows, n_blocks, block_bytes]
//   x_q8_1: Q8_1 量化后的 x [n_blocks * 8 * 36] bytes
//   y:      [n_rows] f32 输出
//   iq_dtype: 0=IQ3XXS, 1=IQ3S, 2=IQ4XS
//   n_rows 必须是 MMQ_Q8_1_ROWS_PER_BLOCK (16) 的倍数
// ============================================================

int moe_cuda_dot_iq_q8_1_mmq(
    const void* weight, const unsigned char* x_q8_1, float* y,
    int n_rows, int n_blocks, int iq_dtype)
{
    if (n_rows <= 0 || n_blocks <= 0) return 0;
    if (n_rows % MMQ_Q8_1_ROWS_PER_BLOCK != 0) return -1;

    ensure_iq_mmq_smem_limit();

    const int MMQ_THREADS = 512;
    int mmq_grid = n_rows / MMQ_Q8_1_ROWS_PER_BLOCK;
    dim3 grid(mmq_grid, 1);

    int block_bytes = (iq_dtype == 0) ? IQ3_XXS_BLOCK_BYTES
                       : (iq_dtype == 1) ? IQ3_S_BLOCK_BYTES
                       : IQ4_XS_BLOCK_BYTES;
    int x_q8_bytes = n_blocks * 8 * QK8_1_BLOCK_BYTES;
    int smem_bytes = x_q8_bytes + MMQ_Q8_1_ROWS_PER_BLOCK * n_blocks * block_bytes;

    // 取单权重矩阵场景所需的 device 常量 0 的地址 (仅首次触发 cudaGetSymbolAddress)
    static const int* zero_expert_idx_ptr = []() -> const int* {
        const int* ptr = nullptr;
        cudaGetSymbolAddress((void**)&ptr, g_moe_cuda_zero_expert_idx);
        return ptr;
    }();

    if (iq_dtype == 0) {
        moe_cuda_dot_iq_q8_1_kernel_mmq<0><<<grid, MMQ_THREADS, smem_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_1, y,
            n_blocks, n_rows, zero_expert_idx_ptr, 0, block_bytes);
    } else if (iq_dtype == 1) {
        moe_cuda_dot_iq_q8_1_kernel_mmq<1><<<grid, MMQ_THREADS, smem_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_1, y,
            n_blocks, n_rows, zero_expert_idx_ptr, 0, block_bytes);
    } else {
        moe_cuda_dot_iq_q8_1_kernel_mmq<2><<<grid, MMQ_THREADS, smem_bytes, g_moe_cuda_stream>>>(
            (const unsigned char*)weight, x_q8_1, y,
            n_blocks, n_rows, zero_expert_idx_ptr, 0, block_bytes);
    }
    return cudaGetLastError();
}

// ============================================================
// CUDA Graph 管理函数
// ============================================================

extern "C" int moe_cuda_graph_begin_capture(MoeGraphRegistry** out) {
    if (!out) return cudaErrorInvalidValue;
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return err;
    MoeGraphRegistry* reg = new MoeGraphRegistry();
    // 捕获流必须使用非阻塞标志创建，否则其隐式与默认流同步会破坏 graph capture。
    err = cudaStreamCreateWithFlags(&reg->capture_stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        delete reg;
        return err;
    }
    // Try Global capture mode first: it captures work submitted to any stream in the context,
    // so kernels launched on the legacy default stream (0) are still recorded.
    err = cudaStreamBeginCapture(reg->capture_stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
        fprintf(stderr, "[moe] graph Global capture failed (%d), trying Relaxed\n", (int)err);
        err = cudaStreamBeginCapture(reg->capture_stream, cudaStreamCaptureModeRelaxed);
    }
    if (err != cudaSuccess) {
        cudaStreamDestroy(reg->capture_stream);
        delete reg;
        return err;
    }
    g_graph_capture.active = true;
    g_graph_capture.stream = reg->capture_stream;
    moe_cuda_set_stream(reg->capture_stream);
    g_graph_capture.current = reg;
    *out = reg;
    return cudaSuccess;
}

extern "C" int moe_cuda_graph_end_capture(MoeGraphRegistry** out) {
    if (!out || !*out) return cudaErrorInvalidValue;
    MoeGraphRegistry* reg = *out;
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(reg->capture_stream, &graph);
    g_graph_capture.active = false;
    g_graph_capture.current = nullptr;
    g_graph_capture.stream = 0;
    moe_cuda_set_stream(0);
    if (err != cudaSuccess) return err;
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(graph);
        return err;
    }
    reg->graph = graph;
    reg->exec = exec;
    int cnt_pos = 0, cnt_cache_len = 0, cnt_kv = 0;
    for (const auto& e : reg->entries) {
        if (e.key == MOE_GRAPH_PARAM_POS) ++cnt_pos;
        else if (e.key == MOE_GRAPH_PARAM_CACHE_LEN) ++cnt_cache_len;
        else if (e.key == MOE_GRAPH_PARAM_KV_DST_OFFSET) ++cnt_kv;
    }
    fprintf(stderr, "[moe] graph entries: pos=%d cache_len=%d kv_offset=%d total=%zu\n",
            cnt_pos, cnt_cache_len, cnt_kv, reg->entries.size());
    return cudaSuccess;
}

extern "C" int moe_cuda_graph_launch(MoeGraphRegistry* reg) {
    if (!reg || !reg->exec) return cudaErrorInvalidValue;
    cudaError_t err = cudaGraphLaunch(reg->exec, reg->capture_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[moe] graph_launch failed: %d\n", (int)err);
    }
    return err;
}

extern "C" int moe_cuda_graph_destroy(MoeGraphRegistry* reg) {
    if (!reg) return cudaErrorInvalidValue;
    if (reg->exec) cudaGraphExecDestroy(reg->exec);
    if (reg->graph) cudaGraphDestroy(reg->graph);
    if (reg->capture_stream) cudaStreamDestroy(reg->capture_stream);
    delete reg;
    return cudaSuccess;
}

static int moe_cuda_graph_update_kernel_arg(MoeGraphRegistry* reg, const MoeGraphRegistry::Entry& e, const void* value_ptr, size_t value_size) {
    if (e.arg_index < 0 || e.arg_index >= e.numKernelArgs || e.kernel_params.empty()) return cudaErrorInvalidValue;
    int n = e.numKernelArgs;
    // 复制保存的参数指针数组，替换目标参数
    void** kp = (void**)alloca(n * sizeof(void*));
    std::memcpy(kp, e.kernel_params.data(), n * sizeof(void*));
    // 分配一个临时宿主缓冲区保存新值，生命周期延续到 SetParams 返回
    void* tmp = alloca(value_size);
    std::memcpy(tmp, value_ptr, value_size);
    kp[e.arg_index] = tmp;

    cudaKernelNodeParams params;
    params.func = e.func;
    params.gridDim = e.gridDim;
    params.blockDim = e.blockDim;
    params.sharedMemBytes = e.sharedMemBytes;
    params.kernelParams = kp;
    params.extra = nullptr;
    return (int)cudaGraphExecKernelNodeSetParams(reg->exec, e.node, &params);
}

extern "C" int moe_cuda_graph_update_int(MoeGraphRegistry* reg, int key, int value) {
    if (!reg || !reg->exec) return cudaErrorInvalidValue;
    for (const auto& e : reg->entries) {
        if (e.key != key) continue;
        cudaError_t err = (cudaError_t)moe_cuda_graph_update_kernel_arg(reg, e, &value, sizeof(value));
        if (err != cudaSuccess) {
            fprintf(stderr, "[moe] graph_update_int key=%d value=%d failed: %d\n", key, value, (int)err);
            return err;
        }
    }
    return cudaSuccess;
}

extern "C" int moe_cuda_graph_update_float(MoeGraphRegistry* reg, int key, float value) {
    if (!reg || !reg->exec) return cudaErrorInvalidValue;
    for (const auto& e : reg->entries) {
        if (e.key != key) continue;
        cudaError_t err = (cudaError_t)moe_cuda_graph_update_kernel_arg(reg, e, &value, sizeof(value));
        if (err != cudaSuccess) {
            fprintf(stderr, "[moe] graph_update_float key=%d value=%f failed: %d\n", key, value, (int)err);
            return err;
        }
    }
    return cudaSuccess;
}

// 按注册顺序更新第 index 个匹配 key 的节点（用于每层独立的 KV dst offset）。
extern "C" int moe_cuda_graph_update_int_indexed(MoeGraphRegistry* reg, int key, int index, int value) {
    if (!reg || !reg->exec) return cudaErrorInvalidValue;
    int count = 0;
    for (const auto& e : reg->entries) {
        if (e.key != key) continue;
        if (count == index) {
            cudaError_t err = (cudaError_t)moe_cuda_graph_update_kernel_arg(reg, e, &value, sizeof(value));
            if (err != cudaSuccess) {
                fprintf(stderr, "[moe] graph_update_int_indexed key=%d index=%d value=%d failed: %d\n", key, index, value, (int)err);
            }
            return err;
        }
        ++count;
    }
    fprintf(stderr, "[moe] graph_update_int_indexed key=%d index=%d not found (total=%zu)\n", key, index, reg->entries.size());
    return cudaErrorInvalidValue;
}

// KV cache 写入包装：内部调用 async copy，并注册动态 dst offset。
// dst 为基址指针，dst_byte_offset 作为 kernel 参数传入，支持 CUDA Graph 更新。
extern "C" int moe_cuda_kv_cache_write_nosync(float* dst, const float* src, int n, int dst_byte_offset) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    moe_cuda_copy_offset_kernel<<<blocks, threads, 0, g_moe_cuda_stream>>>(
        src, dst, dst_byte_offset, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    moe_cuda_graph_register_node(MOE_GRAPH_PARAM_KV_DST_OFFSET, 2, 4);
    return cudaSuccess;
}

// ============================================================
// GPU 采样内核 — 全流程 GPU 采样 (argmax / top-k / top-p / min-p / temp / dist)
// 与 llama.cpp llama-sampler.cpp bit 级兼容:
//   - MT19937 RNG 与 std::mt19937 二进制兼容
//   - top-p softmax 用 float cum_sum, dist 用 double sum
//   - candidates 保持降序 (top-k 选择顺序天然降序)
// ============================================================

#define MOE_MAX_TOP_K 256

// MT19937: 生成下一个 32 位随机数 (与 C++ std::mt19937 二进制兼容)
// state: [624] 状态数组, p_index: 指向 index 的指针 (0..624)
__device__ uint32_t mt19937_next_u32(uint32_t* state, uint32_t* p_index) {
    const int N = 624;
    const int M = 397;
    const uint32_t MATRIX_A = 0x9908B0DFu;
    const uint32_t UPPER_MASK = 0x80000000u;
    const uint32_t LOWER_MASK = 0x7FFFFFFFu;

    if (*p_index >= (uint32_t)N) {
        // Twist: 生成新一批 624 个状态值
        for (int i = 0; i < N; i++) {
            uint32_t y = (state[i] & UPPER_MASK) | (state[(i + 1) % N] & LOWER_MASK);
            uint32_t next = state[(i + M) % N] ^ (y >> 1);
            if (y & 1) next ^= MATRIX_A;
            state[i] = next;
        }
        *p_index = 0;
    }

    uint32_t y = state[*p_index];
    (*p_index)++;

    // Tempering (与 std::mt19937 一致)
    y ^= (y >> 11);
    y ^= ((y << 7) & 0x9D2C5680u);
    y ^= ((y << 15) & 0xEFC60000u);
    y ^= (y >> 18);
    return y;
}

// 生成 [0, 1) double, 与 std::uniform_real_distribution<double>(0,1) 兼容
// 底层为 std::generate_canonical<double, 53>, 调用 RNG 2 次
__device__ double mt19937_uniform_real(uint32_t* state, uint32_t* p_index) {
    double a = (double)mt19937_next_u32(state, p_index);
    double b = (double)mt19937_next_u32(state, p_index);
    double r = 4294967296.0; // 2^32
    double sum = a + b * r;
    double tmp = r * r; // 2^64
    return sum / tmp;
}

// Argmax kernel: 找 logits 中最大值索引 (greedy 解码)
// 单 block, blockDim.x threads, shared memory tree reduce
__global__ void moe_cuda_argmax_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out,
    int n)
{
    int tid = threadIdx.x;

    extern __shared__ char smem_c[];
    float* val_buf = (float*)smem_c;
    int* idx_buf = (int*)(val_buf + blockDim.x);

    // 每个线程扫描 chunk, 找局部 max
    float local_max = -INFINITY;
    int local_idx = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        if (logits[i] > local_max) {
            local_max = logits[i];
            local_idx = i;
        }
    }

    val_buf[tid] = local_max;
    idx_buf[tid] = local_idx;
    __syncthreads();

    // 共享内存树形归约 (跨 warp, 不能用 __shfl_down_sync)
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (val_buf[tid + s] > val_buf[tid]) {
                val_buf[tid] = val_buf[tid + s];
                idx_buf[tid] = idx_buf[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *out = (uint32_t)idx_buf[0];
    }
}

// Full sampling kernel: top-k → top-p → min-p → temp → dist → RNG
// 单 block, 1024 threads. 并行: max/argmax 归约. 串行: top-p/min-p/temp/dist/RNG (thread 0).
//
// logits 会被原地修改 (选中位置设为 -inf), 但 graph replay 时 logits matmul 会覆写, 故安全。
// rng_state: [625] u32 = MT19937 state[624] + index[1]
//
// 共享内存布局:
//   val_buf[blockDim.x] | idx_buf[blockDim.x] | topk_idx[k] | topk_val[k]
__global__ void moe_cuda_sample_token_kernel(
    float* __restrict__ logits,
    uint32_t* __restrict__ rng_state,
    uint32_t* __restrict__ token_out,
    int vocab_size,
    float temp, int top_k, float top_p, float min_p)
{
    int tid = threadIdx.x;
    int N = vocab_size;

    // 贪婪路径: temp <= 0, 直接 argmax
    if (temp <= 0.0f) {
        extern __shared__ char smem_g[];
        float* val_buf = (float*)smem_g;
        int* idx_buf = (int*)(val_buf + blockDim.x);

        float local_max = -INFINITY;
        int local_idx = 0;
        for (int i = tid; i < N; i += blockDim.x) {
            if (logits[i] > local_max) {
                local_max = logits[i];
                local_idx = i;
            }
        }
        val_buf[tid] = local_max;
        idx_buf[tid] = local_idx;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (val_buf[tid + s] > val_buf[tid]) {
                    val_buf[tid] = val_buf[tid + s];
                    idx_buf[tid] = idx_buf[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            *token_out = (uint32_t)idx_buf[0];
        }
        return;
    }

    // ---- 采样路径: temp > 0 ----
    int k = top_k;
    if (k <= 0 || k > N) k = N;       // top_k=0 → 不截断 (但实际 N 太大, 限制为 MOE_MAX_TOP_K)
    if (k > MOE_MAX_TOP_K) k = MOE_MAX_TOP_K;

    extern __shared__ char smem_s[];
    float* val_buf = (float*)smem_s;                  // [blockDim.x]
    int* idx_buf = (int*)(val_buf + blockDim.x);    // [blockDim.x]
    int* topk_idx = (int*)(idx_buf + blockDim.x);   // [k]
    float* topk_val = (float*)(topk_idx + k);       // [k]

    // ---- Step 1: 迭代 top-k 选择 ----
    // 每次迭代找当前 max logit + index, 保存后设为 -inf 排除
    for (int ki = 0; ki < k; ki++) {
        float local_max = -INFINITY;
        int local_idx = 0;
        for (int i = tid; i < N; i += blockDim.x) {
            if (logits[i] > local_max) {
                local_max = logits[i];
                local_idx = i;
            }
        }

        val_buf[tid] = local_max;
        idx_buf[tid] = local_idx;
        __syncthreads();

        // 共享内存树形归约
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (val_buf[tid + s] > val_buf[tid]) {
                    val_buf[tid] = val_buf[tid + s];
                    idx_buf[tid] = idx_buf[tid + s];
                }
            }
            __syncthreads();
        }

        // Thread 0 保存结果, 原地排除
        if (tid == 0) {
            topk_idx[ki] = idx_buf[0];
            topk_val[ki] = val_buf[0];
            logits[idx_buf[0]] = -INFINITY;
        }
        __syncthreads();
    }

    // ---- 以下由 thread 0 串行处理 (候选数 <= MOE_MAX_TOP_K) ----
    if (tid == 0) {
        int n_cand = k;

        // ---- Step 2: Temp scaling (logit /= temp, llama.cpp 顺序: temp 在 top_p 之前) ----
        // 对 top_p 的 softmax 有影响: temp<1 使分布更尖锐, top_p 保留更少 token
        if (temp != 1.0f) {
            for (int i = 0; i < n_cand; i++) {
                topk_val[i] /= temp;
            }
        }

        // ---- Step 3: Top-p (float cum_sum, float cum, 与 llama.cpp 一致, 基于 temp-scaled logits) ----
        if (top_p < 1.0f && n_cand > 1) {
            float max_logit = topk_val[0];
            float probs[MOE_MAX_TOP_K];
            float cum_sum = 0.0f;
            for (int i = 0; i < n_cand; i++) {
                probs[i] = expf(topk_val[i] - max_logit);
                cum_sum += probs[i];  // float 累加 (与 llama.cpp softmax_impl 一致)
            }
            for (int i = 0; i < n_cand; i++) {
                probs[i] /= cum_sum;
            }
            // f32 累积和, 找 >= top_p 的截断点
            float cum = 0.0f;
            int last_idx = n_cand;
            for (int i = 0; i < n_cand; i++) {
                cum += probs[i];
                if (cum >= top_p) {
                    last_idx = i + 1;
                    break;
                }
            }
            n_cand = last_idx;
        }

        // ---- Step 4: Min-p (threshold = max_logit + logf(min_p), 基于 temp-scaled logits) ----
        if (min_p > 0.0f && n_cand > 1) {
            float max_logit = topk_val[0];
            float threshold = max_logit + logf(min_p);
            int write_idx = 0;
            for (int i = 0; i < n_cand; i++) {
                if (topk_val[i] >= threshold) {
                    topk_idx[write_idx] = topk_idx[i];
                    topk_val[write_idx] = topk_val[i];
                    write_idx++;
                }
            }
            n_cand = write_idx;
        }

        // ---- Step 5: Dist (float probs, double sum, 与 llama.cpp dist_apply 一致) ----
        if (n_cand == 0) {
            *token_out = 0;
            return;
        }
        if (n_cand == 1) {
            // greedy fallback: 不消耗 RNG (与 llama.cpp 一致)
            *token_out = (uint32_t)topk_idx[0];
            return;
        }

        // 重算 softmax (基于 temp-scaled logits)
        float max_logit = topk_val[0];
        float probs[MOE_MAX_TOP_K];
        double sum_cum = 0.0;  // double (与 llama.cpp 一致)
        for (int i = 0; i < n_cand; i++) {
            probs[i] = expf(topk_val[i] - max_logit);
            sum_cum += (double)probs[i];
        }

        // RNG: 生成 [0,1) double (消耗 2 个 u32)
        double rnd = mt19937_uniform_real(rng_state, rng_state + 624);
        double sum_tgt = sum_cum * rnd;

        // 逆 CDF 游走 (double sum_run, 与 llama.cpp 一致)
        double sum_run = 0.0;
        uint32_t selected = (uint32_t)topk_idx[n_cand - 1]; // fallback
        for (int i = 0; i < n_cand; i++) {
            sum_run += (double)probs[i];
            if (sum_run >= sum_tgt) {
                selected = (uint32_t)topk_idx[i];
                break;
            }
        }

        *token_out = selected;
    }
}

/// Argmax wrapper (greedy 解码)
extern "C" int moe_cuda_argmax_f32(const float* logits, uint32_t* out, int n) {
    int threads = 1024;
    int smem = threads * (sizeof(float) + sizeof(int));
    moe_cuda_argmax_kernel<<<1, threads, smem, g_moe_cuda_stream>>>(logits, out, n);
    return cudaGetLastError();
}

/// Full sampling wrapper (top-k/top-p/min-p/temp/dist + MT19937 RNG)
/// rng_state: [625] u32 (state[624] + index[1]), 在 GPU 上跨 token 复用
extern "C" int moe_cuda_sample_token(
    float* logits, uint32_t* rng_state, uint32_t* token_out,
    int vocab_size, float temp, int top_k, float top_p, float min_p)
{
    int threads = 1024;
    int k = top_k > 0 && top_k <= MOE_MAX_TOP_K ? top_k : MOE_MAX_TOP_K;
    // 共享内存: val_buf[threads] + idx_buf[threads] + topk_idx[k] + topk_val[k]
    int smem = threads * sizeof(float) + threads * sizeof(int)
             + k * sizeof(int) + k * sizeof(float);
    moe_cuda_sample_token_kernel<<<1, threads, smem, g_moe_cuda_stream>>>(
        logits, rng_state, token_out, vocab_size, temp, top_k, top_p, min_p);
    return cudaGetLastError();
}

// ============================================================
// v3 采样内核 (函数名保留 v2 以兼容 FFI/API):
//   top-4 per iteration × ceil(k/4) iterations, bit-exact 与 v1 等价
//
// v1 内部 40 次完整 vocab 扫描 (202768 元素),实测 888μs/token。
// v3 改为:
//   - 每轮迭代: 每线程维护 local top-4 (sorted desc, 寄存器中)
//   - 层次归约: 合并 1024 个 top-4 列表 → 1 个全局 top-4 (10 levels)
//   - 保存: thread 0 保存 top-4 到 topk[iter*4..], 设置 logits[idx] = -INFINITY 排除
//   - ceil(k/4) 轮后: topk_val[0..k-1] 全局降序 (每轮 top-4 已排序,跨轮 strict >)
//   - 后续: top-p → min-p → temp → dist (与 v1 完全一致)
//
// bit-exact 等价性:
//   - v1: 每轮找 global max (排除已选), v3: 每轮找 global top-4 (排除已选)
//   - v3 的 topk[0..3] = v1 的 topk[0..3] (global top-4, sorted desc)
//   - v3 的 topk[4..7] = v1 的 topk[4..7] (global 5th-8th, sorted desc)
//   - tie-breaking: v1 local scan 用 `>` (strict, 首次出现优先)
//     v3 local scan 也用 `>` (strict), merge 用 `>=` (lower tid 优先)
//     两者等价: 都是首次出现 (lower index / lower tid) 优先
//
// 性能 (k=40):
//   - v1: 40 轮 × (N/threads scan + 10-level reduce + 1 sync) = 40 × 22μs = 888μs
//   - v3: 10 轮 × (N/threads scan + 10-level reduce + 1 sync) = 10 × 22μs ≈ 220μs (4× 加速)
//
// 共享内存布局 (threads=1024):
//   val_buf[threads*4] + idx_buf[threads*4] + topk_idx[k] + topk_val[k]
//   = 16KB + 16KB + 1KB + 1KB = 34KB (fits in 48KB default smem)
// ============================================================

__global__ void moe_cuda_sample_token_kernel_v2(
    float* __restrict__ logits,
    uint32_t* __restrict__ rng_state,
    uint32_t* __restrict__ token_out,
    int vocab_size,
    float temp, int top_k, float top_p, float min_p)
{
    int tid = threadIdx.x;
    int N = vocab_size;

    // 贪婪路径: temp <= 0, 直接 argmax (与 v1 一致)
    if (temp <= 0.0f) {
        extern __shared__ char smem_g[];
        float* val_buf = (float*)smem_g;
        int* idx_buf = (int*)(val_buf + blockDim.x);

        float local_max = -INFINITY;
        int local_idx = 0;
        for (int i = tid; i < N; i += blockDim.x) {
            if (logits[i] > local_max) {
                local_max = logits[i];
                local_idx = i;
            }
        }
        val_buf[tid] = local_max;
        idx_buf[tid] = local_idx;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (val_buf[tid + s] > val_buf[tid]) {
                    val_buf[tid] = val_buf[tid + s];
                    idx_buf[tid] = idx_buf[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            *token_out = (uint32_t)idx_buf[0];
        }
        return;
    }

    // ---- 采样路径: temp > 0 ----
    int k = top_k;
    if (k <= 0 || k > N) k = N;
    if (k > MOE_MAX_TOP_K) k = MOE_MAX_TOP_K;

    // 共享内存布局 (v3: 需要 4*threads 的 val/idx buffer 用于层次归约)
    extern __shared__ char smem_s[];
    float* val_buf  = (float*)smem_s;                           // [blockDim.x * 4]
    int*   idx_buf  = (int*)(val_buf + blockDim.x * 4);         // [blockDim.x * 4]
    int*   topk_idx = (int*)(idx_buf + blockDim.x * 4);         // [k]
    float* topk_val = (float*)(topk_idx + k);                   // [k]

    // ---- Step 1: top-4 per iteration, ceil(k/4) 轮 ----
    int n_iters = (k + 3) / 4;  // k=40 → 10 iters

    for (int iter = 0; iter < n_iters; iter++) {
        // 每线程维护 sorted-desc top-4 (寄存器, lv0>=lv1>=lv2>=lv3)
        // 用 `>` strict 保证与 v1 tie-breaking 一致 (首次出现优先)
        float lv0 = -INFINITY, lv1 = -INFINITY, lv2 = -INFINITY, lv3 = -INFINITY;
        int   li0 = 0,          li1 = 0,          li2 = 0,          li3 = 0;

        // 扫描 vocab, 维护 per-thread top-4
        for (int i = tid; i < N; i += blockDim.x) {
            float v = logits[i];
            if (v > lv3) {  // v 有资格进入 top-4
                if (v > lv0) {
                    lv3 = lv2; li3 = li2;
                    lv2 = lv1; li2 = li1;
                    lv1 = lv0; li1 = li0;
                    lv0 = v;   li0 = i;
                } else if (v > lv1) {
                    lv3 = lv2; li3 = li2;
                    lv2 = lv1; li2 = li1;
                    lv1 = v;   li1 = i;
                } else if (v > lv2) {
                    lv3 = lv2; li3 = li2;
                    lv2 = v;   li2 = i;
                } else {
                    lv3 = v;   li3 = i;
                }
            }
        }

        // 存到 smem (每线程 4 个 slot)
        val_buf[tid * 4 + 0] = lv0; idx_buf[tid * 4 + 0] = li0;
        val_buf[tid * 4 + 1] = lv1; idx_buf[tid * 4 + 1] = li1;
        val_buf[tid * 4 + 2] = lv2; idx_buf[tid * 4 + 2] = li2;
        val_buf[tid * 4 + 3] = lv3; idx_buf[tid * 4 + 3] = li3;
        __syncthreads();

        // 层次归约: 成对合并 top-4 列表 (10 levels for 1024 threads)
        // merge 用 `>=` 让 lower tid 优先, 与 v1 reduction `>` 等价
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                // 读取本线程 (a) 和伙伴线程 (b) 的 top-4
                float av[4] = {val_buf[tid * 4 + 0], val_buf[tid * 4 + 1],
                              val_buf[tid * 4 + 2], val_buf[tid * 4 + 3]};
                float bv[4] = {val_buf[(tid + s) * 4 + 0], val_buf[(tid + s) * 4 + 1],
                                val_buf[(tid + s) * 4 + 2], val_buf[(tid + s) * 4 + 3]};
                int   ai[4] = {idx_buf[tid * 4 + 0], idx_buf[tid * 4 + 1],
                               idx_buf[tid * 4 + 2], idx_buf[tid * 4 + 3]};
                int   bi[4] = {idx_buf[(tid + s) * 4 + 0], idx_buf[(tid + s) * 4 + 1],
                               idx_buf[(tid + s) * 4 + 2], idx_buf[(tid + s) * 4 + 3]};

                // Merge two sorted-desc lists → top-4
                float mv[4]; int mi[4];
                int ia = 0, ib = 0;
                for (int j = 0; j < 4; j++) {
                    if (ia < 4 && (ib >= 4 || av[ia] >= bv[ib])) {
                        mv[j] = av[ia]; mi[j] = ai[ia]; ia++;
                    } else {
                        mv[j] = bv[ib]; mi[j] = bi[ib]; ib++;
                    }
                }

                val_buf[tid * 4 + 0] = mv[0]; idx_buf[tid * 4 + 0] = mi[0];
                val_buf[tid * 4 + 1] = mv[1]; idx_buf[tid * 4 + 1] = mi[1];
                val_buf[tid * 4 + 2] = mv[2]; idx_buf[tid * 4 + 2] = mi[2];
                val_buf[tid * 4 + 3] = mv[3]; idx_buf[tid * 4 + 3] = mi[3];
            }
            __syncthreads();
        }

        // Thread 0 保存全局 top-4, 原地排除 (设置 -INFINITY)
        if (tid == 0) {
            int base = iter * 4;
            for (int j = 0; j < 4 && base + j < k; j++) {
                topk_idx[base + j] = idx_buf[j];
                topk_val[base + j] = val_buf[j];
                logits[idx_buf[j]] = -INFINITY;  // 排除已选元素
            }
        }
        __syncthreads();
    }

    int n_topk = k;

    // ---- 以下由 thread 0 串行处理 (与 v1 完全一致) ----
    if (tid == 0) {
        int n_cand = n_topk;

        // ---- Step 2: Temp scaling (logit /= temp, llama.cpp 顺序: temp 在 top_p 之前) ----
        // 对 top_p 的 softmax 有影响: temp<1 使分布更尖锐, top_p 保留更少 token
        if (temp != 1.0f) {
            for (int i = 0; i < n_cand; i++) {
                topk_val[i] /= temp;
            }
        }

        // ---- Step 3: Top-p (float cum_sum, 与 llama.cpp 一致, 基于 temp-scaled logits) ----
        if (top_p < 1.0f && n_cand > 1) {
            float max_logit = topk_val[0];
            float probs[MOE_MAX_TOP_K];
            float cum_sum = 0.0f;
            for (int i = 0; i < n_cand; i++) {
                probs[i] = expf(topk_val[i] - max_logit);
                cum_sum += probs[i];  // float 累加 (与 llama.cpp softmax_impl 一致)
            }
            for (int i = 0; i < n_cand; i++) {
                probs[i] /= cum_sum;
            }
            // f32 累积和, 找 >= top_p 的截断点
            float cum = 0.0f;
            int last_idx = n_cand;
            for (int i = 0; i < n_cand; i++) {
                cum += probs[i];
                if (cum >= top_p) {
                    last_idx = i + 1;
                    break;
                }
            }
            n_cand = last_idx;
        }

        // ---- Step 4: Min-p (threshold = max_logit + logf(min_p), 基于 temp-scaled logits) ----
        if (min_p > 0.0f && n_cand > 1) {
            float max_logit = topk_val[0];
            float threshold = max_logit + logf(min_p);
            int write_idx = 0;
            for (int i = 0; i < n_cand; i++) {
                if (topk_val[i] >= threshold) {
                    topk_idx[write_idx] = topk_idx[i];
                    topk_val[write_idx] = topk_val[i];
                    write_idx++;
                }
            }
            n_cand = write_idx;
        }

        // ---- Step 5: Dist (float probs, double sum, 与 llama.cpp dist_apply 一致) ----
        if (n_cand == 0) {
            *token_out = 0;
            return;
        }
        if (n_cand == 1) {
            // greedy fallback: 不消耗 RNG (与 llama.cpp 一致)
            *token_out = (uint32_t)topk_idx[0];
            return;
        }

        // 重算 softmax (基于 temp-scaled logits)
        float max_logit = topk_val[0];
        float probs[MOE_MAX_TOP_K];
        double sum_cum = 0.0;  // double (与 llama.cpp 一致)
        for (int i = 0; i < n_cand; i++) {
            probs[i] = expf(topk_val[i] - max_logit);
            sum_cum += (double)probs[i];
        }

        // RNG: 生成 [0,1) double (消耗 2 个 u32)
        double rnd = mt19937_uniform_real(rng_state, rng_state + 624);
        double sum_tgt = sum_cum * rnd;

        // 逆 CDF 游走 (double sum_run, 与 llama.cpp 一致)
        double sum_run = 0.0;
        uint32_t selected = (uint32_t)topk_idx[n_cand - 1]; // fallback
        for (int i = 0; i < n_cand; i++) {
            sum_run += (double)probs[i];
            if (sum_run >= sum_tgt) {
                selected = (uint32_t)topk_idx[i];
                break;
            }
        }

        *token_out = selected;
    }
}

/// v3 wrapper (函数名保留 v2 以兼容 FFI/Rust API)
extern "C" int moe_cuda_sample_token_v2(
    float* logits, uint32_t* rng_state, uint32_t* token_out,
    int vocab_size, float temp, int top_k, float top_p, float min_p)
{
    int threads = 1024;
    int k = top_k > 0 && top_k <= MOE_MAX_TOP_K ? top_k : MOE_MAX_TOP_K;
    // 共享内存布局 (v3):
    //   val_buf[threads*4] + idx_buf[threads*4] + topk_idx[k] + topk_val[k]
    int smem = threads * 4 * sizeof(float) + threads * 4 * sizeof(int)
             + k * sizeof(int) + k * sizeof(float);
    moe_cuda_sample_token_kernel_v2<<<1, threads, smem, g_moe_cuda_stream>>>(
        logits, rng_state, token_out, vocab_size, temp, top_k, top_p, min_p);
    return cudaGetLastError();
}

// ============================================================
// MoE FFN 融合函数 (P0 优化):
//   全 decode FFN 融合路径：quantize x → fused gate+up+silu → quantize act → down MMQ → weighted y
//   相比旧 phase1/phase2 消除逐 block 重复量化；down 阶段直接乘 expert_weights 后 atomicAdd 到 y，
//   避免写出 [top_k, n_embd] 中间结果与额外 axpy。
// ============================================================

extern "C" int moe_cuda_expert_ffn_iq_fused(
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
    float* y_buf)
{
    static bool first_call = false;
    if (!first_call) {
        first_call = true;
        fprintf(stderr, "[FFN-FUSED-DEBUG] expert_ffn_iq_fused called: gate_dtype=%d down_dtype=%d n_experts=%d\n",
            gate_iq_dtype, down_iq_dtype, n_experts);
        fflush(stderr);
    }
    const int MMQ_THREADS = 512;
    int mmq_grid_gate = n_ff_exp / MMQ_Q8_1_ROWS_PER_BLOCK;
    int mmq_grid_down = n_embd / MMQ_Q8_1_ROWS_PER_BLOCK;

    int n_blocks_x = n_blocks_gate;
    int x_q8_bytes_gate = n_blocks_x * 8 * QK8_1_BLOCK_BYTES;
    int act_q8_bytes_down = n_blocks_down * 8 * QK8_1_BLOCK_BYTES;

    cudaEvent_t ev_phase1, ev_phase2, ev_end;
    static int profile_ffn = -1;
    if (profile_ffn < 0) {
        profile_ffn = (getenv("MOE_PROFILE_FFN") != nullptr && atoi(getenv("MOE_PROFILE_FFN")) != 0) ? 1 : 0;
    }
    if (profile_ffn) {
        cudaEventCreate(&ev_phase1); cudaEventCreate(&ev_phase2);
        cudaEventCreate(&ev_end);
        cudaEventRecord(ev_phase1, g_moe_cuda_stream);
    }

    // ========== Phase 1: quantize x → fused gate+up+SiLU ==========
    // x 只量化一次，所有 expert 共享 x_q8；复用已有的 fused gate+up+silu kernel。
    int n_q8_blocks_x = n_blocks_x * 8;
    dim3 gate_grid(mmq_grid_gate, n_experts);
    int gate_block_bytes = (gate_iq_dtype == 0) ? IQ3_XXS_BLOCK_BYTES
                           : (gate_iq_dtype == 1) ? IQ3_S_BLOCK_BYTES
                           : IQ4_XS_BLOCK_BYTES;

    // P0-opt: 融合 quantize_x + gate+up+SiLU 单 kernel 路径
    //   接收 f32 x, 内部协作量化到 shared memory (Q8_1), 然后做 gate+up+silu。
    //   消除独立 quantize_q8_1 kernel + x_q8 global memory 写/读。
    //   smem 占用与 nosmemw 路径相同 (仅 x_q8, 无权重缓存)。
    static int use_fused_qx = -1;
    if (use_fused_qx < 0) {
        use_fused_qx = (getenv("MOE_FFN_FUSED_QX") != nullptr && atoi(getenv("MOE_FFN_FUSED_QX")) != 0) ? 1 : 0;
    }

    if (use_fused_qx) {
        // 融合路径: f32 x → smem 量化 → gate+up+silu (单 kernel)
        int fused_smem = x_q8_bytes_gate;  // 仅需 smem 存 x_q8
        if (gate_iq_dtype == 0) {
            moe_cuda_fused_quant_x_gate_up_silu_kernel<0><<<gate_grid, MMQ_THREADS, fused_smem, g_moe_cuda_stream>>>(
                x, (const unsigned char*)gate_w, (const unsigned char*)up_w, scratch,
                n_blocks_x, n_ff_exp, expert_indices, gate_block_bytes);
        } else if (gate_iq_dtype == 1) {
            moe_cuda_fused_quant_x_gate_up_silu_kernel<1><<<gate_grid, MMQ_THREADS, fused_smem, g_moe_cuda_stream>>>(
                x, (const unsigned char*)gate_w, (const unsigned char*)up_w, scratch,
                n_blocks_x, n_ff_exp, expert_indices, gate_block_bytes);
        } else {
            moe_cuda_fused_quant_x_gate_up_silu_kernel<2><<<gate_grid, MMQ_THREADS, fused_smem, g_moe_cuda_stream>>>(
                x, (const unsigned char*)gate_w, (const unsigned char*)up_w, scratch,
                n_blocks_x, n_ff_exp, expert_indices, gate_block_bytes);
        }
    } else {
        // 原路径: 独立 quantize + fused gate+up+silu
        moe_cuda_quantize_q8_1(x, x_q8_scratch, n_q8_blocks_x);

        static int use_gate_nosmemw = -1;
        if (use_gate_nosmemw < 0) {
            use_gate_nosmemw = (getenv("MOE_FFN_NOSMEMW") != nullptr && atoi(getenv("MOE_FFN_NOSMEMW")) != 0) ? 1 : 0;
        }
        static int use_rpb2 = -1;
        if (use_rpb2 < 0) {
            use_rpb2 = (getenv("MOE_FFN_RPB2") != nullptr && atoi(getenv("MOE_FFN_RPB2")) != 0) ? 1 : 0;
        }
        static int use_2w = -1;
        if (use_2w < 0) {
            use_2w = (getenv("MOE_FFN_2W") != nullptr && atoi(getenv("MOE_FFN_2W")) != 0) ? 1 : 0;
        }
        static int use_4w = -1;
        if (use_4w < 0) {
            const char* v = getenv("MOE_FFN_4W");
            // MOE_FFN_4W > 0 强制 4W, < 0 强制禁用, 未设置则按 n_blocks 自动
            // routing experts 的 n_blocks 较小 (≈8), 4W 反而慢; 仅共享专家 n_blocks ≥ 16 时 4W 更优
            use_4w = (v != nullptr) ? atoi(v) : 0;
        }
        bool use_4w_active;
        if (use_4w > 0) {
            use_4w_active = true;   // 强制
        } else if (use_4w < 0) {
            use_4w_active = false;  // 强制禁用
        } else {
            // 自动: n_blocks 较大时用 4W
            use_4w_active = (n_blocks_x >= 16 || n_blocks_down >= 16);
        }
        int gate_smem = use_gate_nosmemw
            ? x_q8_bytes_gate
            : x_q8_bytes_gate + 2 * MMQ_Q8_1_ROWS_PER_BLOCK * n_blocks_x * gate_block_bytes;

        if (use_4w_active) {
            // P6-opt: 4 warps/row, 1 row/block — 对标 llama.cpp mul_mat_vec_q GENERIC 参数
            // grid (n_rows, n_experts), block dim3(32, 4)
            dim3 w4_grid(n_ff_exp, n_experts);
            dim3 w4_block(32, 4);
            int w4_smem = x_q8_bytes_gate + 8 * sizeof(float);  // x_q8 + 4 warps × 2 (gate,up) partials
            if (gate_iq_dtype == 0) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel<0><<<w4_grid, w4_block, w4_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else if (gate_iq_dtype == 1) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel<1><<<w4_grid, w4_block, w4_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else {
                moe_cuda_fused_gate_up_silu_iq_q8_1_4w_kernel<2><<<w4_grid, w4_block, w4_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            }
        } else if (use_2w) {
            // P5-opt: 2 warps/row, 1 row/block — 对标 llama.cpp mul_mat_vec_q 线程布局
            // n_blocks=8 时 100% utilization, grid (n_ff_exp, n_experts) = 16x 默认 grid
            constexpr int W2_THREADS = 64;
            dim3 w2_grid(n_ff_exp, n_experts);
            int w2_smem = x_q8_bytes_gate + 8 * sizeof(float);  // x_q8 + 2 warps × 2 (gate,up) partials
            if (gate_iq_dtype == 0) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_2w_kernel<0><<<w2_grid, W2_THREADS, w2_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else if (gate_iq_dtype == 1) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_2w_kernel<1><<<w2_grid, W2_THREADS, w2_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else {
                moe_cuda_fused_gate_up_silu_iq_q8_1_2w_kernel<2><<<w2_grid, W2_THREADS, w2_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            }
        } else if (use_rpb2) {
            // P4-opt: rows_per_block=2, 64 threads — 对标 llama.cpp mul_mat_vec_q 线程布局
            constexpr int RPB2_ROWS = 2;
            constexpr int RPB2_THREADS = 64;
            dim3 rpb2_grid(n_ff_exp / RPB2_ROWS, n_experts);
            int rpb2_smem = x_q8_bytes_gate;  // 仅 x_q8, 无权重缓存
            if (gate_iq_dtype == 0) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_rpb2_kernel<0><<<rpb2_grid, RPB2_THREADS, rpb2_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else if (gate_iq_dtype == 1) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_rpb2_kernel<1><<<rpb2_grid, RPB2_THREADS, rpb2_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else {
                moe_cuda_fused_gate_up_silu_iq_q8_1_rpb2_kernel<2><<<rpb2_grid, RPB2_THREADS, rpb2_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            }
        } else if (use_gate_nosmemw) {
            if (gate_iq_dtype == 0) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_nosmemw_kernel<0><<<gate_grid, MMQ_THREADS, gate_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else if (gate_iq_dtype == 1) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_nosmemw_kernel<1><<<gate_grid, MMQ_THREADS, gate_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else {
                moe_cuda_fused_gate_up_silu_iq_q8_1_nosmemw_kernel<2><<<gate_grid, MMQ_THREADS, gate_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            }
        } else {
            if (gate_iq_dtype == 0) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<0><<<gate_grid, MMQ_THREADS, gate_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else if (gate_iq_dtype == 1) {
                moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<1><<<gate_grid, MMQ_THREADS, gate_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            } else {
                moe_cuda_fused_gate_up_silu_iq_q8_1_kernel<2><<<gate_grid, MMQ_THREADS, gate_smem, g_moe_cuda_stream>>>(
                    (const unsigned char*)gate_w, (const unsigned char*)up_w, x_q8_scratch, scratch,
                    n_blocks_x, n_ff_exp, expert_indices, 0, gate_block_bytes);
            }
        }
    }

    if (profile_ffn) cudaEventRecord(ev_phase2, g_moe_cuda_stream);

    // ========== Phase 2: quantize act → down MMQ → weighted accumulation ==========
    int n_q8_blocks_down_per_expert = n_blocks_down * 8;
    int n_q8_blocks_down_total = n_experts * n_q8_blocks_down_per_expert;
    moe_cuda_quantize_q8_1(scratch, act_q8_scratch, n_q8_blocks_down_total);

    dim3 down_grid(mmq_grid_down, n_experts);
    int down_block_bytes = (down_iq_dtype == 0) ? IQ3_XXS_BLOCK_BYTES
                           : (down_iq_dtype == 1) ? IQ3_S_BLOCK_BYTES
                           : IQ4_XS_BLOCK_BYTES;
    int down_smem = act_q8_bytes_down + MMQ_Q8_1_ROWS_PER_BLOCK * n_blocks_down * down_block_bytes;

    static int use_2w_phase2 = -1;
    if (use_2w_phase2 < 0) {
        // 默认与 phase1 的 use_2w 一致 (除非显式设置 MOE_FFN_2W_PHASE2)
        const char* v = getenv("MOE_FFN_2W_PHASE2");
        if (v != nullptr) {
            use_2w_phase2 = atoi(v) != 0 ? 1 : 0;
        } else {
            use_2w_phase2 = (getenv("MOE_FFN_2W") != nullptr && atoi(getenv("MOE_FFN_2W")) != 0) ? 1 : 0;
        }
    }
    static int use_4w_phase2 = -1;
    if (use_4w_phase2 < 0) {
        const char* v = getenv("MOE_FFN_4W_PHASE2");
        if (v != nullptr) {
            use_4w_phase2 = atoi(v);
        } else {
            const char* v4w = getenv("MOE_FFN_4W");
            use_4w_phase2 = (v4w != nullptr) ? atoi(v4w) : 0;
        }
    }
    bool use_4w_phase2_active;
    if (use_4w_phase2 > 0) {
        use_4w_phase2_active = true;
    } else if (use_4w_phase2 < 0) {
        use_4w_phase2_active = false;
    } else {
        use_4w_phase2_active = (n_blocks_down >= 16);
    }

    if (use_4w_phase2_active) {
        // P6-opt: 4 warps/row, 1 row/block phase2 — 对标 llama.cpp mul_mat_vec_q GENERIC
        // grid (n_embd, n_experts), block dim3(32, 4)
        dim3 w4_grid(n_embd, n_experts);
        dim3 w4_block(32, 4);
        int w4_smem = act_q8_bytes_down + 4 * sizeof(float);  // act_q8 + 4 warps partials
        if (down_iq_dtype == 0) {
            moe_cuda_ffn_fused_phase2_4w_kernel<0><<<w4_grid, w4_block, w4_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y,
                n_blocks_down, n_embd, expert_indices, expert_weights, down_block_bytes);
        } else if (down_iq_dtype == 1) {
            moe_cuda_ffn_fused_phase2_4w_kernel<1><<<w4_grid, w4_block, w4_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y,
                n_blocks_down, n_embd, expert_indices, expert_weights, down_block_bytes);
        } else {
            moe_cuda_ffn_fused_phase2_4w_kernel<2><<<w4_grid, w4_block, w4_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y,
                n_blocks_down, n_embd, expert_indices, expert_weights, down_block_bytes);
        }
    } else if (use_2w_phase2) {
        // P5-opt: 2 warps/row, 1 row/block phase2 — 与 phase1 use_2w 对齐
        // grid (n_embd, n_experts), 64 threads, n_blocks_down=6 时 75% util
        constexpr int W2_THREADS = 64;
        dim3 w2_grid(n_embd, n_experts);
        int w2_smem = act_q8_bytes_down + 2 * sizeof(float);  // act_q8 + 2 warps partials
        if (down_iq_dtype == 0) {
            moe_cuda_ffn_fused_phase2_2w_kernel<0><<<w2_grid, W2_THREADS, w2_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y,
                n_blocks_down, n_embd, expert_indices, expert_weights, down_block_bytes);
        } else if (down_iq_dtype == 1) {
            moe_cuda_ffn_fused_phase2_2w_kernel<1><<<w2_grid, W2_THREADS, w2_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y,
                n_blocks_down, n_embd, expert_indices, expert_weights, down_block_bytes);
        } else {
            moe_cuda_ffn_fused_phase2_2w_kernel<2><<<w2_grid, W2_THREADS, w2_smem, g_moe_cuda_stream>>>(
                (const unsigned char*)down_w, act_q8_scratch, y,
                n_blocks_down, n_embd, expert_indices, expert_weights, down_block_bytes);
        }
    } else if (down_iq_dtype == 0) {
        moe_cuda_ffn_fused_phase2_kernel<0><<<down_grid, MMQ_THREADS, down_smem, g_moe_cuda_stream>>>(
            (const unsigned char*)down_w, act_q8_scratch, y,
            n_blocks_down, n_embd, expert_indices, expert_weights, down_block_bytes);
    } else if (down_iq_dtype == 1) {
        moe_cuda_ffn_fused_phase2_kernel<1><<<down_grid, MMQ_THREADS, down_smem, g_moe_cuda_stream>>>(
            (const unsigned char*)down_w, act_q8_scratch, y,
            n_blocks_down, n_embd, expert_indices, expert_weights, down_block_bytes);
    } else {
        moe_cuda_ffn_fused_phase2_kernel<2><<<down_grid, MMQ_THREADS, down_smem, g_moe_cuda_stream>>>(
            (const unsigned char*)down_w, act_q8_scratch, y,
            n_blocks_down, n_embd, expert_indices, expert_weights, down_block_bytes);
    }

    if (profile_ffn) {
        cudaEventRecord(ev_end, g_moe_cuda_stream);
        float t_phase1, t_phase2;
        cudaEventSynchronize(ev_end);
        cudaEventElapsedTime(&t_phase1, ev_phase1, ev_phase2);
        cudaEventElapsedTime(&t_phase2, ev_phase2, ev_end);
        static int call_count = 0;
        static float sum_phase1 = 0, sum_phase2 = 0;
        if (++call_count <= 10 || call_count % 47 == 0) {
            fprintf(stderr, "[FFN-SINGLE-FUSED] call=%d phase1=%.3f phase2=%.3f (ms)\n",
                call_count, t_phase1, t_phase2);
        }
        sum_phase1 += t_phase1; sum_phase2 += t_phase2;
        if (call_count == 47 * 5) {
            fprintf(stderr, "[FFN-SINGLE-FUSED] avg phase1=%.3f phase2=%.3f (ms)\n",
                sum_phase1/call_count, sum_phase2/call_count);
        }
        cudaEventDestroy(ev_phase1); cudaEventDestroy(ev_phase2);
        cudaEventDestroy(ev_end);
    }

    return cudaGetLastError();
}

// ============================================================
// P1: Fused q_a + kv_a attention matmul — 双输出, 1次 launch (float x direct)
//   对标现有 moe_cuda_dot_iq4nl_batch_kernel_warp, grid.y=2 区分输出.
//   IQ4_NL 量化: lane 0..31 处理 32 个元素, QK4_NL=32.
// ============================================================
__global__ void moe_cuda_fused_attn_q_a_kv_a_iq4nl_kernel(
    const unsigned char* __restrict__ w_q_a,
    const unsigned char* __restrict__ w_kv_a,
    const float* __restrict__ x,
    float* __restrict__ y_q_a,
    float* __restrict__ y_kv_a,
    int nrows_q_a,
    int nrows_kv_a,
    int n_blocks)
{
    const int is_kv = blockIdx.y;     // 0 = q_a, 1 = kv_a
    const int row   = blockIdx.x;     // 1 row per block

    const int nrows = (is_kv == 0) ? nrows_q_a : nrows_kv_a;
    const unsigned char* w = (is_kv == 0) ? w_q_a : w_kv_a;
    float* y_out = (is_kv == 0) ? y_q_a : y_kv_a;

    if (row >= nrows) return;

    constexpr int warp_size = 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    extern __shared__ float smem[];

    float partial = 0.0f;

    // 每个 warp 处理一个或多个 IQ4_NL block (32 元素/块)
    for (int blk = warp_id; blk < n_blocks; blk += n_warps) {
        const unsigned char* block = w
            + (size_t)row * n_blocks * IQ4_NL_BLOCK_BYTES
            + blk * IQ4_NL_BLOCK_BYTES;

        // Lane 0 读取 d (fp16), 广播到整个 warp
        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(*(__half*)block);
        }
        d = __shfl_sync(0xFFFFFFFF, d, 0);

        // 解包 nibble → int8 kvalue
        int byte_idx = lane & 15;        // 0..15
        int shift = (lane < 16) ? 0 : 4;
        int nibble = (block[2 + byte_idx] >> shift) & 0x0F;
        float q = (float)c_kvalues_iq4nl[nibble];

        // x[QK4_NL * blk + lane] — 与 batch_warp 完全一致
        float block_partial = d * q * x[QK4_NL * blk + lane];

        // Warp 内归约
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_partial += __shfl_down_sync(0xFFFFFFFF, block_partial, offset);
        }
        partial += block_partial;
    }

    if (lane == 0) {
        smem[warp_id] = partial;
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (int l = 0; l < n_warps; ++l) {
            sum += smem[l];
        }
        y_out[row] = sum;
    }
}

extern "C" int moe_cuda_fused_attn_q_a_kv_a_iq4nl(
    const void* w_q_a, const void* w_kv_a,
    const float* x,
    float* y_q_a, float* y_kv_a,
    int nrows_q_a, int nrows_kv_a,
    int n_blocks)
{
    int nrows = (nrows_q_a > nrows_kv_a) ? nrows_q_a : nrows_kv_a;
    int n_warps = n_blocks < 32 ? n_blocks : 32;
    int threads = n_warps * 32;
    int smem_bytes = n_warps * sizeof(float);

    dim3 grid(nrows, 2, 1);
    dim3 block(threads, 1, 1);

    moe_cuda_fused_attn_q_a_kv_a_iq4nl_kernel<<<grid, block, smem_bytes>>>(
        (const unsigned char*)w_q_a, (const unsigned char*)w_kv_a,
        x, y_q_a, y_kv_a,
        nrows_q_a, nrows_kv_a,
        n_blocks);

    cudaError_t e = cudaGetLastError();
    return (int)e;
}
