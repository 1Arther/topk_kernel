#include <cuda_runtime.h>

#include <cfloat>

// ======================================================
// 编译期配置
// ======================================================

// 普通 Template、TOP-1 Warp、TOP-2 Warp 默认使用 256 threads/block。
// 调参时可通过 -DTOPK_THREADS_PER_BLOCK=... 覆盖。
#ifndef TOPK_THREADS_PER_BLOCK
#define TOPK_THREADS_PER_BLOCK 256
#endif

// TOP-4 / TOP-8 Warp 的专用配置。
// A40 调参结果表明，512 threads/block 在测试 shape 上更快。
// 调参时可通过 -DTOPK_TOP4_TOP8_WARP_THREADS=... 覆盖。
#ifndef TOPK_TOP4_TOP8_WARP_THREADS
#define TOPK_TOP4_TOP8_WARP_THREADS 512
#endif

constexpr int kWarpSize = 32;

// 默认配置：Template、TOP-1 Warp、TOP-2 Warp。
constexpr int kDefaultThreadsPerBlock = TOPK_THREADS_PER_BLOCK;
constexpr int kDefaultWarpsPerBlock =
    kDefaultThreadsPerBlock / kWarpSize;

// 专用配置：TOP-4 Warp、TOP-8 Warp。
constexpr int kTop4Top8WarpThreadsPerBlock =
    TOPK_TOP4_TOP8_WARP_THREADS;

constexpr int kTop4Top8WarpWarpsPerBlock =
    kTop4Top8WarpThreadsPerBlock / kWarpSize;

// 默认 block 配置合法性检查。
static_assert(
    kDefaultThreadsPerBlock >= kWarpSize &&
    kDefaultThreadsPerBlock <= 1024 &&
    kDefaultThreadsPerBlock % kWarpSize == 0,
    "默认 block size 必须是 [32, 1024] 内 32 的倍数"
);

static_assert(
    (kDefaultWarpsPerBlock &
     (kDefaultWarpsPerBlock - 1)) == 0,
    "默认 block 内 warp 数必须是 2 的幂"
);

static_assert(
    kDefaultWarpsPerBlock <= kWarpSize,
    "默认 block 的 warp 数不能超过 32"
);

// TOP-4 / TOP-8 Warp 专用配置合法性检查。
static_assert(
    kTop4Top8WarpThreadsPerBlock >= kWarpSize &&
    kTop4Top8WarpThreadsPerBlock <= 1024 &&
    kTop4Top8WarpThreadsPerBlock % kWarpSize == 0,
    "TOP-4/TOP-8 Warp 的 block size 必须是 [32, 1024] 内 32 的倍数"
);

static_assert(
    (kTop4Top8WarpWarpsPerBlock &
     (kTop4Top8WarpWarpsPerBlock - 1)) == 0,
    "TOP-4/TOP-8 Warp 的 block 内 warp 数必须是 2 的幂"
);

static_assert(
    kTop4Top8WarpWarpsPerBlock <= kWarpSize,
    "最终规约由单个 warp 完成，因此 warp 数不能超过 32"
);

// ======================================================
// 候选元素比较规则
// 1. value 更大者优先。
// 2. value 相同时，index 更小者优先。
// 3. idx == -1 表示无效占位元素。
// ======================================================

__device__ __forceinline__ bool better_candidate(
    float lhs_val,
    int lhs_idx,
    float rhs_val,
    int rhs_idx
) {
    if (lhs_idx < 0) {
        return false;
    }

    if (rhs_idx < 0) {
        return true;
    }

    if (lhs_val != rhs_val) {
        return lhs_val > rhs_val;
    }

    return lhs_idx < rhs_idx;
}

// ======================================================
// 获取逻辑子 warp 对应的 active mask。
// WIDTH 必须是 1 / 2 / 4 / 8 / 16 / 32。
// ======================================================

template <int WIDTH>
__device__ __forceinline__ unsigned int warp_active_mask() {
    static_assert(
        WIDTH > 0 &&
        WIDTH <= kWarpSize &&
        (WIDTH & (WIDTH - 1)) == 0,
        "WIDTH 必须是小于等于 32 的 2 的幂"
    );

    if constexpr (WIDTH == kWarpSize) {
        return 0xffffffffu;
    } else {
        return (1u << WIDTH) - 1u;
    }
}

// ======================================================
// 通用固定小 K 插入。
// vals / idxs 始终按优先级从高到低排列。
// ======================================================

template <int K>
__device__ __forceinline__ void insert_topk(
    float value,
    int index,
    float vals[K],
    int idxs[K]
) {
#pragma unroll
    for (int pos = 0; pos < K; ++pos) {
        if (better_candidate(value, index, vals[pos], idxs[pos])) {
#pragma unroll
            for (int j = K - 1; j > pos; --j) {
                vals[j] = vals[j - 1];
                idxs[j] = idxs[j - 1];
            }

            vals[pos] = value;
            idxs[pos] = index;
            return;
        }
    }
}

// ======================================================
// TOP-2 专用插入。
// 使用标量变量，减少数组访问开销。
// ======================================================

__device__ __forceinline__ void insert_top2(
    float value,
    int index,
    float& top1_val,
    int& top1_idx,
    float& top2_val,
    int& top2_idx
) {
    if (better_candidate(value, index, top1_val, top1_idx)) {
        top2_val = top1_val;
        top2_idx = top1_idx;

        top1_val = value;
        top1_idx = index;
    } else if (better_candidate(value, index, top2_val, top2_idx)) {
        top2_val = value;
        top2_idx = index;
    }
}

// ======================================================
// TOP-4 专用插入。
// ======================================================

__device__ __forceinline__ void insert_top4(
    float value,
    int index,
    float& top1_val,
    int& top1_idx,
    float& top2_val,
    int& top2_idx,
    float& top3_val,
    int& top3_idx,
    float& top4_val,
    int& top4_idx
) {
    if (better_candidate(value, index, top1_val, top1_idx)) {
        top4_val = top3_val;
        top4_idx = top3_idx;

        top3_val = top2_val;
        top3_idx = top2_idx;

        top2_val = top1_val;
        top2_idx = top1_idx;

        top1_val = value;
        top1_idx = index;
    } else if (better_candidate(value, index, top2_val, top2_idx)) {
        top4_val = top3_val;
        top4_idx = top3_idx;

        top3_val = top2_val;
        top3_idx = top2_idx;

        top2_val = value;
        top2_idx = index;
    } else if (better_candidate(value, index, top3_val, top3_idx)) {
        top4_val = top3_val;
        top4_idx = top3_idx;

        top3_val = value;
        top3_idx = index;
    } else if (better_candidate(value, index, top4_val, top4_idx)) {
        top4_val = value;
        top4_idx = index;
    }
}

// ======================================================
// 合并两个已经有序的 Top-8 列表。
// 不进行原地连续插入，避免复杂的数据依赖。
// ======================================================

__device__ __forceinline__ void merge_top8_lists(
    const float lhs_vals[8],
    const int lhs_idxs[8],
    const float rhs_vals[8],
    const int rhs_idxs[8],
    float out_vals[8],
    int out_idxs[8]
) {
    int lhs_pos = 0;
    int rhs_pos = 0;

#pragma unroll
    for (int out_pos = 0; out_pos < 8; ++out_pos) {
        bool take_lhs = false;

        if (lhs_pos >= 8) {
            take_lhs = false;
        } else if (rhs_pos >= 8) {
            take_lhs = true;
        } else {
            take_lhs = better_candidate(
                lhs_vals[lhs_pos],
                lhs_idxs[lhs_pos],
                rhs_vals[rhs_pos],
                rhs_idxs[rhs_pos]
            );
        }

        if (take_lhs) {
            out_vals[out_pos] = lhs_vals[lhs_pos];
            out_idxs[out_pos] = lhs_idxs[lhs_pos];
            ++lhs_pos;
        } else {
            out_vals[out_pos] = rhs_vals[rhs_pos];
            out_idxs[out_pos] = rhs_idxs[rhs_pos];
            ++rhs_pos;
        }
    }
}

// ======================================================
// 通用 Fixed Small-K Template Kernel。
// 一个 block 处理输入矩阵的一行。
// ======================================================

template <int K>
__global__ void topk_fixed_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_val,
    int* __restrict__ out_idx,
    int B,
    int V
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row >= B) {
        return;
    }

    const float* row_x = x + row * V;

    // 第一阶段：每个线程在寄存器中维护局部 Top-K。
    float local_vals[K];
    int local_idxs[K];

#pragma unroll
    for (int k = 0; k < K; ++k) {
        local_vals[k] = -FLT_MAX;
        local_idxs[k] = -1;
    }

    for (int i = tid; i < V; i += blockDim.x) {
        insert_topk<K>(row_x[i], i, local_vals, local_idxs);
    }

    // 动态 shared memory 布局：
    // [float blockDim.x * K][int blockDim.x * K]
    extern __shared__ unsigned char smem[];

    float* s_val = reinterpret_cast<float*>(smem);
    int* s_idx = reinterpret_cast<int*>(
        s_val + blockDim.x * K
    );

    const int base = tid * K;

    // 第二阶段：将每个线程的局部 Top-K 写入 shared memory。
#pragma unroll
    for (int k = 0; k < K; ++k) {
        s_val[base + k] = local_vals[k];
        s_idx[base + k] = local_idxs[k];
    }

    __syncthreads();

    // 第三阶段：block 内树形规约。
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int self_base = tid * K;
            const int other_base = (tid + stride) * K;

            float merged_vals[K];
            int merged_idxs[K];

#pragma unroll
            for (int k = 0; k < K; ++k) {
                merged_vals[k] = s_val[self_base + k];
                merged_idxs[k] = s_idx[self_base + k];
            }

#pragma unroll
            for (int k = 0; k < K; ++k) {
                insert_topk<K>(
                    s_val[other_base + k],
                    s_idx[other_base + k],
                    merged_vals,
                    merged_idxs
                );
            }

#pragma unroll
            for (int k = 0; k < K; ++k) {
                s_val[self_base + k] = merged_vals[k];
                s_idx[self_base + k] = merged_idxs[k];
            }
        }

        __syncthreads();
    }

    // thread 0 写出当前行最终结果。
    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < K; ++k) {
            out_val[row * K + k] = s_val[k];
            out_idx[row * K + k] = s_idx[k];
        }
    }
}

template <int K>
void launch_topk_fixed(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    const size_t smem_size =
        static_cast<size_t>(kDefaultThreadsPerBlock) *
            K * sizeof(float) +
        static_cast<size_t>(kDefaultThreadsPerBlock) *
            K * sizeof(int);

    topk_fixed_kernel<K><<<
        B,
        kDefaultThreadsPerBlock,
        smem_size
    >>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

// ======================================================
// Warp 内 Top-1 规约。
// ======================================================

template <int WIDTH>
__device__ __forceinline__ void warp_reduce_top1(
    float& value,
    int& index
) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const unsigned int active_mask = warp_active_mask<WIDTH>();

    if (lane >= WIDTH) {
        return;
    }

#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(
            active_mask,
            value,
            offset,
            WIDTH
        );

        const int other_idx = __shfl_down_sync(
            active_mask,
            index,
            offset,
            WIDTH
        );

        if (lane < offset &&
            better_candidate(other_val, other_idx, value, index)) {
            value = other_val;
            index = other_idx;
        }
    }
}

// ======================================================
// Warp 内 Top-2 规约。
// ======================================================

template <int WIDTH>
__device__ __forceinline__ void warp_reduce_top2(
    float& top1_val,
    int& top1_idx,
    float& top2_val,
    int& top2_idx
) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const unsigned int active_mask = warp_active_mask<WIDTH>();

    if (lane >= WIDTH) {
        return;
    }

#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        const float other_top1_val = __shfl_down_sync(
            active_mask,
            top1_val,
            offset,
            WIDTH
        );

        const int other_top1_idx = __shfl_down_sync(
            active_mask,
            top1_idx,
            offset,
            WIDTH
        );

        const float other_top2_val = __shfl_down_sync(
            active_mask,
            top2_val,
            offset,
            WIDTH
        );

        const int other_top2_idx = __shfl_down_sync(
            active_mask,
            top2_idx,
            offset,
            WIDTH
        );

        if (lane < offset) {
            insert_top2(
                other_top1_val,
                other_top1_idx,
                top1_val,
                top1_idx,
                top2_val,
                top2_idx
            );

            insert_top2(
                other_top2_val,
                other_top2_idx,
                top1_val,
                top1_idx,
                top2_val,
                top2_idx
            );
        }
    }
}

// ======================================================
// Warp 内 Top-4 规约。
// ======================================================

template <int WIDTH>
__device__ __forceinline__ void warp_reduce_top4(
    float& top1_val,
    int& top1_idx,
    float& top2_val,
    int& top2_idx,
    float& top3_val,
    int& top3_idx,
    float& top4_val,
    int& top4_idx
) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const unsigned int active_mask = warp_active_mask<WIDTH>();

    if (lane >= WIDTH) {
        return;
    }

#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        const float other_top1_val = __shfl_down_sync(
            active_mask,
            top1_val,
            offset,
            WIDTH
        );

        const int other_top1_idx = __shfl_down_sync(
            active_mask,
            top1_idx,
            offset,
            WIDTH
        );

        const float other_top2_val = __shfl_down_sync(
            active_mask,
            top2_val,
            offset,
            WIDTH
        );

        const int other_top2_idx = __shfl_down_sync(
            active_mask,
            top2_idx,
            offset,
            WIDTH
        );

        const float other_top3_val = __shfl_down_sync(
            active_mask,
            top3_val,
            offset,
            WIDTH
        );

        const int other_top3_idx = __shfl_down_sync(
            active_mask,
            top3_idx,
            offset,
            WIDTH
        );

        const float other_top4_val = __shfl_down_sync(
            active_mask,
            top4_val,
            offset,
            WIDTH
        );

        const int other_top4_idx = __shfl_down_sync(
            active_mask,
            top4_idx,
            offset,
            WIDTH
        );

        if (lane < offset) {
            insert_top4(
                other_top1_val,
                other_top1_idx,
                top1_val,
                top1_idx,
                top2_val,
                top2_idx,
                top3_val,
                top3_idx,
                top4_val,
                top4_idx
            );

            insert_top4(
                other_top2_val,
                other_top2_idx,
                top1_val,
                top1_idx,
                top2_val,
                top2_idx,
                top3_val,
                top3_idx,
                top4_val,
                top4_idx
            );

            insert_top4(
                other_top3_val,
                other_top3_idx,
                top1_val,
                top1_idx,
                top2_val,
                top2_idx,
                top3_val,
                top3_idx,
                top4_val,
                top4_idx
            );

            insert_top4(
                other_top4_val,
                other_top4_idx,
                top1_val,
                top1_idx,
                top2_val,
                top2_idx,
                top3_val,
                top3_idx,
                top4_val,
                top4_idx
            );
        }
    }
}

// ======================================================
// Warp 内 Top-8 规约。
// 每轮显式合并两组有序 Top-8。
// ======================================================

template <int WIDTH>
__device__ __forceinline__ void warp_reduce_top8(
    float vals[8],
    int idxs[8]
) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const unsigned int active_mask = warp_active_mask<WIDTH>();

    if (lane >= WIDTH) {
        return;
    }

#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        float other_vals[8];
        int other_idxs[8];

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            other_vals[k] = __shfl_down_sync(
                active_mask,
                vals[k],
                offset,
                WIDTH
            );

            other_idxs[k] = __shfl_down_sync(
                active_mask,
                idxs[k],
                offset,
                WIDTH
            );
        }

        if (lane < offset) {
            float merged_vals[8];
            int merged_idxs[8];

            merge_top8_lists(
                vals,
                idxs,
                other_vals,
                other_idxs,
                merged_vals,
                merged_idxs
            );

#pragma unroll
            for (int k = 0; k < 8; ++k) {
                vals[k] = merged_vals[k];
                idxs[k] = merged_idxs[k];
            }
        }
    }
}

// ======================================================
// TOP-1 Warp Kernel：默认 256 threads/block。
// ======================================================

__global__ void top1_warp_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_val,
    int* __restrict__ out_idx,
    int B,
    int V
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row >= B) {
        return;
    }

    const float* row_x = x + row * V;

    float local_max = -FLT_MAX;
    int local_idx = -1;

    for (int i = tid; i < V; i += blockDim.x) {
        if (better_candidate(row_x[i], i, local_max, local_idx)) {
            local_max = row_x[i];
            local_idx = i;
        }
    }

    // 先完成 warp 内规约。
    warp_reduce_top1<kWarpSize>(local_max, local_idx);

    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid / kWarpSize;

    __shared__ float warp_vals[kDefaultWarpsPerBlock];
    __shared__ int warp_idxs[kDefaultWarpsPerBlock];

    // 每个 warp 的 lane 0 写入一个局部结果。
    if (lane == 0) {
        warp_vals[warp_id] = local_max;
        warp_idxs[warp_id] = local_idx;
    }

    __syncthreads();

    // warp 0 合并所有 warp 的局部结果。
    if (warp_id == 0) {
        float block_max = -FLT_MAX;
        int block_idx = -1;

        if (lane < kDefaultWarpsPerBlock) {
            block_max = warp_vals[lane];
            block_idx = warp_idxs[lane];
        }

        warp_reduce_top1<kDefaultWarpsPerBlock>(
            block_max,
            block_idx
        );

        if (lane == 0) {
            out_val[row] = block_max;
            out_idx[row] = block_idx;
        }
    }
}

// ======================================================
// TOP-2 Warp Kernel：默认 256 threads/block。
// ======================================================

__global__ void top2_warp_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_val,
    int* __restrict__ out_idx,
    int B,
    int V
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row >= B) {
        return;
    }

    const float* row_x = x + row * V;

    float local_top1_val = -FLT_MAX;
    float local_top2_val = -FLT_MAX;

    int local_top1_idx = -1;
    int local_top2_idx = -1;

    // 每个线程维护局部 Top-2。
    for (int i = tid; i < V; i += blockDim.x) {
        insert_top2(
            row_x[i],
            i,
            local_top1_val,
            local_top1_idx,
            local_top2_val,
            local_top2_idx
        );
    }

    warp_reduce_top2<kWarpSize>(
        local_top1_val,
        local_top1_idx,
        local_top2_val,
        local_top2_idx
    );

    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid / kWarpSize;

    __shared__ float warp_top1_vals[kDefaultWarpsPerBlock];
    __shared__ int warp_top1_idxs[kDefaultWarpsPerBlock];
    __shared__ float warp_top2_vals[kDefaultWarpsPerBlock];
    __shared__ int warp_top2_idxs[kDefaultWarpsPerBlock];

    if (lane == 0) {
        warp_top1_vals[warp_id] = local_top1_val;
        warp_top1_idxs[warp_id] = local_top1_idx;

        warp_top2_vals[warp_id] = local_top2_val;
        warp_top2_idxs[warp_id] = local_top2_idx;
    }

    __syncthreads();

    if (warp_id == 0) {
        float block_top1_val = -FLT_MAX;
        float block_top2_val = -FLT_MAX;

        int block_top1_idx = -1;
        int block_top2_idx = -1;

        if (lane < kDefaultWarpsPerBlock) {
            block_top1_val = warp_top1_vals[lane];
            block_top1_idx = warp_top1_idxs[lane];

            block_top2_val = warp_top2_vals[lane];
            block_top2_idx = warp_top2_idxs[lane];
        }

        warp_reduce_top2<kDefaultWarpsPerBlock>(
            block_top1_val,
            block_top1_idx,
            block_top2_val,
            block_top2_idx
        );

        if (lane == 0) {
            out_val[row * 2] = block_top1_val;
            out_idx[row * 2] = block_top1_idx;

            out_val[row * 2 + 1] = block_top2_val;
            out_idx[row * 2 + 1] = block_top2_idx;
        }
    }
}

// ======================================================
// TOP-4 Warp Kernel：固定使用 512 threads/block。
// ======================================================

__global__ void top4_warp_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_val,
    int* __restrict__ out_idx,
    int B,
    int V
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row >= B) {
        return;
    }

    const float* row_x = x + row * V;

    float local_top1_val = -FLT_MAX;
    float local_top2_val = -FLT_MAX;
    float local_top3_val = -FLT_MAX;
    float local_top4_val = -FLT_MAX;

    int local_top1_idx = -1;
    int local_top2_idx = -1;
    int local_top3_idx = -1;
    int local_top4_idx = -1;

    // 第一阶段：每线程在寄存器中维护局部 Top-4。
    for (int i = tid; i < V; i += blockDim.x) {
        insert_top4(
            row_x[i],
            i,
            local_top1_val,
            local_top1_idx,
            local_top2_val,
            local_top2_idx,
            local_top3_val,
            local_top3_idx,
            local_top4_val,
            local_top4_idx
        );
    }

    // 第二阶段：warp 内规约。
    warp_reduce_top4<kWarpSize>(
        local_top1_val,
        local_top1_idx,
        local_top2_val,
        local_top2_idx,
        local_top3_val,
        local_top3_idx,
        local_top4_val,
        local_top4_idx
    );

    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid / kWarpSize;

    // 512 threads/block 对应 16 个 warp。
    __shared__ float warp_top1_vals[
        kTop4Top8WarpWarpsPerBlock
    ];
    __shared__ int warp_top1_idxs[
        kTop4Top8WarpWarpsPerBlock
    ];

    __shared__ float warp_top2_vals[
        kTop4Top8WarpWarpsPerBlock
    ];
    __shared__ int warp_top2_idxs[
        kTop4Top8WarpWarpsPerBlock
    ];

    __shared__ float warp_top3_vals[
        kTop4Top8WarpWarpsPerBlock
    ];
    __shared__ int warp_top3_idxs[
        kTop4Top8WarpWarpsPerBlock
    ];

    __shared__ float warp_top4_vals[
        kTop4Top8WarpWarpsPerBlock
    ];
    __shared__ int warp_top4_idxs[
        kTop4Top8WarpWarpsPerBlock
    ];

    // 每个 warp 的 lane 0 写出一组 Warp Top-4。
    if (lane == 0) {
        warp_top1_vals[warp_id] = local_top1_val;
        warp_top1_idxs[warp_id] = local_top1_idx;

        warp_top2_vals[warp_id] = local_top2_val;
        warp_top2_idxs[warp_id] = local_top2_idx;

        warp_top3_vals[warp_id] = local_top3_val;
        warp_top3_idxs[warp_id] = local_top3_idx;

        warp_top4_vals[warp_id] = local_top4_val;
        warp_top4_idxs[warp_id] = local_top4_idx;
    }

    __syncthreads();

    // 第三阶段：warp 0 的前 16 个 lane
    // 分别读取一个 warp 的结果，再完成最终规约。
    if (warp_id == 0) {
        float block_top1_val = -FLT_MAX;
        float block_top2_val = -FLT_MAX;
        float block_top3_val = -FLT_MAX;
        float block_top4_val = -FLT_MAX;

        int block_top1_idx = -1;
        int block_top2_idx = -1;
        int block_top3_idx = -1;
        int block_top4_idx = -1;

        if (lane < kTop4Top8WarpWarpsPerBlock) {
            block_top1_val = warp_top1_vals[lane];
            block_top1_idx = warp_top1_idxs[lane];

            block_top2_val = warp_top2_vals[lane];
            block_top2_idx = warp_top2_idxs[lane];

            block_top3_val = warp_top3_vals[lane];
            block_top3_idx = warp_top3_idxs[lane];

            block_top4_val = warp_top4_vals[lane];
            block_top4_idx = warp_top4_idxs[lane];
        }

        warp_reduce_top4<kTop4Top8WarpWarpsPerBlock>(
            block_top1_val,
            block_top1_idx,
            block_top2_val,
            block_top2_idx,
            block_top3_val,
            block_top3_idx,
            block_top4_val,
            block_top4_idx
        );

        if (lane == 0) {
            out_val[row * 4] = block_top1_val;
            out_idx[row * 4] = block_top1_idx;

            out_val[row * 4 + 1] = block_top2_val;
            out_idx[row * 4 + 1] = block_top2_idx;

            out_val[row * 4 + 2] = block_top3_val;
            out_idx[row * 4 + 2] = block_top3_idx;

            out_val[row * 4 + 3] = block_top4_val;
            out_idx[row * 4 + 3] = block_top4_idx;
        }
    }
}

// ======================================================
// TOP-8 Warp Kernel：固定使用 512 threads/block。
// ======================================================

__global__ void top8_warp_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_val,
    int* __restrict__ out_idx,
    int B,
    int V
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row >= B) {
        return;
    }

    const float* row_x = x + row * V;

    float local_vals[8];
    int local_idxs[8];

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        local_vals[k] = -FLT_MAX;
        local_idxs[k] = -1;
    }

    // 第一阶段：每线程在寄存器中维护局部 Top-8。
    for (int i = tid; i < V; i += blockDim.x) {
        insert_topk<8>(
            row_x[i],
            i,
            local_vals,
            local_idxs
        );
    }

    // 第二阶段：每个 warp 合并 32 组局部 Top-8。
    warp_reduce_top8<kWarpSize>(
        local_vals,
        local_idxs
    );

    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid / kWarpSize;

    // 维度为 [排名][warp_id]。
    // 同一个排名下，warp 0 的 lane 访问连续地址。
    __shared__ float warp_vals[
        8
    ][
        kTop4Top8WarpWarpsPerBlock
    ];

    __shared__ int warp_idxs[
        8
    ][
        kTop4Top8WarpWarpsPerBlock
    ];

    // 每个 warp 的 lane 0 写出一组 Warp Top-8。
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            warp_vals[k][warp_id] = local_vals[k];
            warp_idxs[k][warp_id] = local_idxs[k];
        }
    }

    __syncthreads();

    // 第三阶段：warp 0 的前 16 个 lane
    // 分别读取一个 warp 的 Top-8，再完成最终规约。
    if (warp_id == 0) {
        float block_vals[8];
        int block_idxs[8];

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            block_vals[k] = -FLT_MAX;
            block_idxs[k] = -1;
        }

        if (lane < kTop4Top8WarpWarpsPerBlock) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                block_vals[k] = warp_vals[k][lane];
                block_idxs[k] = warp_idxs[k][lane];
            }
        }

        warp_reduce_top8<kTop4Top8WarpWarpsPerBlock>(
            block_vals,
            block_idxs
        );

        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                out_val[row * 8 + k] = block_vals[k];
                out_idx[row * 8 + k] = block_idxs[k];
            }
        }
    }
}

// ======================================================
// 对外 Launcher。
// ======================================================

void top1_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    launch_topk_fixed<1>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

void top1_warp_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    top1_warp_kernel<<<B, kDefaultThreadsPerBlock>>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

void top2_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    launch_topk_fixed<2>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

void top2_warp_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    top2_warp_kernel<<<B, kDefaultThreadsPerBlock>>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

void top4_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    launch_topk_fixed<4>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

void top4_warp_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    // TOP-4 Warp 固定使用调参后的 512 threads/block。
    top4_warp_kernel<<<
        B,
        kTop4Top8WarpThreadsPerBlock
    >>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

void top8_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    launch_topk_fixed<8>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

void top8_warp_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    // TOP-8 Warp 固定使用调参后的 512 threads/block。
    top8_warp_kernel<<<
        B,
        kTop4Top8WarpThreadsPerBlock
    >>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}