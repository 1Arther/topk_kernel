#include <cuda_runtime.h>

#include <cfloat>

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;

// ======================================================
// Candidate comparison:
// 1. Larger value wins.
// 2. Equal values: smaller index wins.
// 3. idx == -1 means invalid placeholder.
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
// Generic insertion into sorted fixed-size TOP-K.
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
// Dedicated TOP-2 insertion.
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
// Dedicated TOP-4 insertion.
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
// Generic fixed small-K kernel.
// One block processes one row.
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

    // | float s_val[blockDim.x * K] |
    // | int   s_idx[blockDim.x * K] |
    extern __shared__ unsigned char smem[];

    float* s_val = reinterpret_cast<float*>(smem);
    int* s_idx = reinterpret_cast<int*>(
        s_val + blockDim.x * K
    );

    const int base = tid * K;

#pragma unroll
    for (int k = 0; k < K; ++k) {
        s_val[base + k] = local_vals[k];
        s_idx[base + k] = local_idxs[k];
    }

    __syncthreads();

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
        static_cast<size_t>(kThreadsPerBlock) * K * sizeof(float) +
        static_cast<size_t>(kThreadsPerBlock) * K * sizeof(int);

    topk_fixed_kernel<K><<<B, kThreadsPerBlock, smem_size>>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

// ======================================================
// Warp-level TOP-1 reduction.
// WIDTH can be 32 or 8.
// ======================================================

template <int WIDTH>
__device__ __forceinline__ void warp_reduce_top1(
    float& value,
    int& index
) {
    static_assert(
        WIDTH > 0 &&
        WIDTH <= kWarpSize &&
        (WIDTH & (WIDTH - 1)) == 0,
        "WIDTH must be a power of two no larger than 32"
    );

    constexpr unsigned int full_mask = 0xffffffff;
    const int lane = threadIdx.x & (kWarpSize - 1);

#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        const float other_val =
            __shfl_down_sync(full_mask, value, offset);

        const int other_idx =
            __shfl_down_sync(full_mask, index, offset);

        if (lane < offset &&
            better_candidate(other_val, other_idx, value, index)) {
            value = other_val;
            index = other_idx;
        }
    }
}

// ======================================================
// Warp-level TOP-2 reduction.
// ======================================================

template <int WIDTH>
__device__ __forceinline__ void warp_reduce_top2(
    float& top1_val,
    int& top1_idx,
    float& top2_val,
    int& top2_idx
) {
    static_assert(
        WIDTH > 0 &&
        WIDTH <= kWarpSize &&
        (WIDTH & (WIDTH - 1)) == 0,
        "WIDTH must be a power of two no larger than 32"
    );

    constexpr unsigned int full_mask = 0xffffffff;
    const int lane = threadIdx.x & (kWarpSize - 1);

#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        const float other_top1_val =
            __shfl_down_sync(full_mask, top1_val, offset);

        const int other_top1_idx =
            __shfl_down_sync(full_mask, top1_idx, offset);

        const float other_top2_val =
            __shfl_down_sync(full_mask, top2_val, offset);

        const int other_top2_idx =
            __shfl_down_sync(full_mask, top2_idx, offset);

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
// Warp-level TOP-4 reduction.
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
    static_assert(
        WIDTH > 0 &&
        WIDTH <= kWarpSize &&
        (WIDTH & (WIDTH - 1)) == 0,
        "WIDTH must be a power of two no larger than 32"
    );

    constexpr unsigned int full_mask = 0xffffffff;
    const int lane = threadIdx.x & (kWarpSize - 1);

#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        const float other_top1_val =
            __shfl_down_sync(full_mask, top1_val, offset);

        const int other_top1_idx =
            __shfl_down_sync(full_mask, top1_idx, offset);

        const float other_top2_val =
            __shfl_down_sync(full_mask, top2_val, offset);

        const int other_top2_idx =
            __shfl_down_sync(full_mask, top2_idx, offset);

        const float other_top3_val =
            __shfl_down_sync(full_mask, top3_val, offset);

        const int other_top3_idx =
            __shfl_down_sync(full_mask, top3_idx, offset);

        const float other_top4_val =
            __shfl_down_sync(full_mask, top4_val, offset);

        const int other_top4_idx =
            __shfl_down_sync(full_mask, top4_idx, offset);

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

template <int WIDTH>
__device__ __forceinline__ void warp_reduce_top8(
    float vals[8],
    int idxs[8]
) {
    static_assert(
        WIDTH > 0 &&
        WIDTH <= kWarpSize &&
        (WIDTH & (WIDTH - 1)) == 0,
        "WIDTH must be a power of two no larger than 32"
    );

    constexpr unsigned int full_mask = 0xffffffff;
    constexpr unsigned int active_mask =
        (WIDTH == 32) ? full_mask : ((1u << WIDTH) - 1u);

    const int lane = threadIdx.x & (kWarpSize - 1);

    // WIDTH=8 时，只有 lane 0~7 参加最终的 8-way merge。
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
// Warp-optimized TOP-1.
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

    warp_reduce_top1<kWarpSize>(local_max, local_idx);

    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid / kWarpSize;

    __shared__ float warp_vals[kWarpsPerBlock];
    __shared__ int warp_idxs[kWarpsPerBlock];

    if (lane == 0) {
        warp_vals[warp_id] = local_max;
        warp_idxs[warp_id] = local_idx;
    }

    __syncthreads();

    if (warp_id == 0) {
        float block_max = -FLT_MAX;
        int block_idx = -1;

        if (lane < kWarpsPerBlock) {
            block_max = warp_vals[lane];
            block_idx = warp_idxs[lane];
        }

        warp_reduce_top1<kWarpsPerBlock>(block_max, block_idx);

        if (lane == 0) {
            out_val[row] = block_max;
            out_idx[row] = block_idx;
        }
    }
}

// ======================================================
// Warp-optimized TOP-2.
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

    __shared__ float warp_top1_vals[kWarpsPerBlock];
    __shared__ int warp_top1_idxs[kWarpsPerBlock];
    __shared__ float warp_top2_vals[kWarpsPerBlock];
    __shared__ int warp_top2_idxs[kWarpsPerBlock];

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

        if (lane < kWarpsPerBlock) {
            block_top1_val = warp_top1_vals[lane];
            block_top1_idx = warp_top1_idxs[lane];
            block_top2_val = warp_top2_vals[lane];
            block_top2_idx = warp_top2_idxs[lane];
        }

        warp_reduce_top2<kWarpsPerBlock>(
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
// Warp-optimized TOP-4.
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

    __shared__ float warp_top1_vals[kWarpsPerBlock];
    __shared__ int warp_top1_idxs[kWarpsPerBlock];
    __shared__ float warp_top2_vals[kWarpsPerBlock];
    __shared__ int warp_top2_idxs[kWarpsPerBlock];
    __shared__ float warp_top3_vals[kWarpsPerBlock];
    __shared__ int warp_top3_idxs[kWarpsPerBlock];
    __shared__ float warp_top4_vals[kWarpsPerBlock];
    __shared__ int warp_top4_idxs[kWarpsPerBlock];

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

    if (warp_id == 0) {
        float block_top1_val = -FLT_MAX;
        float block_top2_val = -FLT_MAX;
        float block_top3_val = -FLT_MAX;
        float block_top4_val = -FLT_MAX;

        int block_top1_idx = -1;
        int block_top2_idx = -1;
        int block_top3_idx = -1;
        int block_top4_idx = -1;

        if (lane < kWarpsPerBlock) {
            block_top1_val = warp_top1_vals[lane];
            block_top1_idx = warp_top1_idxs[lane];

            block_top2_val = warp_top2_vals[lane];
            block_top2_idx = warp_top2_idxs[lane];

            block_top3_val = warp_top3_vals[lane];
            block_top3_idx = warp_top3_idxs[lane];

            block_top4_val = warp_top4_vals[lane];
            block_top4_idx = warp_top4_idxs[lane];
        }

        warp_reduce_top4<kWarpsPerBlock>(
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
// Warp-optimized TOP-8.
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

    for (int i = tid; i < V; i += blockDim.x) {
        insert_topk<8>(
            row_x[i],
            i,
            local_vals,
            local_idxs
        );
    }

    warp_reduce_top8<kWarpSize>(
        local_vals,
        local_idxs
    );

    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid / kWarpSize;

    // Layout [rank][warp_id], so final warp reads contiguous addresses.
    __shared__ float warp_vals[8][kWarpsPerBlock];
    __shared__ int warp_idxs[8][kWarpsPerBlock];

    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            warp_vals[k][warp_id] = local_vals[k];
            warp_idxs[k][warp_id] = local_idxs[k];
        }
    }

    __syncthreads();

    if (warp_id == 0) {
        float block_vals[8];
        int block_idxs[8];

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            block_vals[k] = -FLT_MAX;
            block_idxs[k] = -1;
        }

        if (lane < kWarpsPerBlock) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                block_vals[k] = warp_vals[k][lane];
                block_idxs[k] = warp_idxs[k][lane];
            }
        }

        warp_reduce_top8<kWarpsPerBlock>(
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
// Public launchers.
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
    top1_warp_kernel<<<B, kThreadsPerBlock>>>(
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
    top2_warp_kernel<<<B, kThreadsPerBlock>>>(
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
    top4_warp_kernel<<<B, kThreadsPerBlock>>>(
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
    top8_warp_kernel<<<B, kThreadsPerBlock>>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}