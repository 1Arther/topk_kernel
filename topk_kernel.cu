#include <cuda_runtime.h>

#include <cfloat>

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;

// ======================================================
// Candidate comparison:
// 1. Larger value wins.
// 2. For equal values, smaller index wins.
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
// Insert one candidate into sorted fixed-size TOP-K.
// vals[0] >= vals[1] >= ... >= vals[K - 1]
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
// Generic fixed small-K kernel.
// One block handles one row.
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

    // Shared memory:
    // | float s_val[blockDim.x * K] |
    // | int   s_idx[blockDim.x * K] |
    extern __shared__ unsigned char smem[];

    float* s_val = reinterpret_cast<float*>(smem);
    int* s_idx = reinterpret_cast<int*>(s_val + blockDim.x * K);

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

// ======================================================
// Generic host launcher.
// ======================================================

template <int K>
void launch_topk_fixed(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    const int blocks = B;

    const size_t smem_size =
        static_cast<size_t>(kThreadsPerBlock) * K * sizeof(float) +
        static_cast<size_t>(kThreadsPerBlock) * K * sizeof(int);

    topk_fixed_kernel<K><<<blocks, kThreadsPerBlock, smem_size>>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

// ======================================================
// Warp-level TOP-1 reduction.
//
// First: each warp reduces its 32 thread-local maxima
//        using __shfl_down_sync.
//
// Then: lane 0 of each warp writes one candidate to
//       shared memory. Warp 0 reduces those 8 candidates.
// ======================================================
//warp-reduce
__device__ __forceinline__ void warp_reduce_top1(
    float& value,
    int& index
) {
    constexpr unsigned int full_mask = 0xffffffff;

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value =
            __shfl_down_sync(full_mask, value, offset);

        const int other_index =
            __shfl_down_sync(full_mask, index, offset);

        if (better_candidate(
                other_value,
                other_index,
                value,
                index
            )) {
            value = other_value;
            index = other_index;
        }
    }
}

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
        const float value = row_x[i];

        if (better_candidate(value, i, local_max, local_idx)) {
            local_max = value;
            local_idx = i;
        }
    }

    // First-stage reduction inside each warp.
    warp_reduce_top1(local_max, local_idx);

    const int lane = tid % kWarpSize;
    const int warp_id = tid / kWarpSize;

    // Only eight values and eight indices are needed:
    // one result from each warp.
    __shared__ float warp_vals[kWarpsPerBlock];
    __shared__ int warp_idxs[kWarpsPerBlock];

    if (lane == 0) {
        warp_vals[warp_id] = local_max;
        warp_idxs[warp_id] = local_idx;
    }

    __syncthreads();

    // Warp 0 reduces the results from all warps.
    if (warp_id == 0) {
        float block_max = -FLT_MAX;
        int block_idx = -1;

        if (lane < kWarpsPerBlock) {
            block_max = warp_vals[lane];
            block_idx = warp_idxs[lane];
        }

        warp_reduce_top1(block_max, block_idx);

        if (lane == 0) {
            out_val[row] = block_max;
            out_idx[row] = block_idx;
        }
    }
}

// ======================================================
// Public launchers.
// ======================================================

// Generic template baseline.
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

// Specialized warp-shuffle TOP-1.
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