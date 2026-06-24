// #include <cuda_runtime.h>
// #include <float.h>

// __global__ void top1_kernel(
//     const float* x,
//     float* out_val,
//     int* out_idx,
//     int B,
//     int V
// ) {
//     int row = blockIdx.x;//一个block处理一行
//     int tid = threadIdx.x;

//     const float* row_x = x + row * V;//获取当前行的起始地址

//     float local_max = -FLT_MAX;
//     int local_idx = -1;

//     //一个线程处理多个元素
//     for (int i = tid; i < V; i += blockDim.x) {
//         float v = row_x[i];
//         if (v > local_max) {
//             local_max = v;
//             local_idx = i;
//         }
//     }

//     extern __shared__ unsigned char smem[];
//     //共享内存一分为二
//     float* s_val = (float*)smem;
//     int* s_idx = (int*)(s_val + blockDim.x);

//     s_val[tid] = local_max;
//     s_idx[tid] = local_idx;
//     __syncthreads();

//     //block级别归并
//     for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
//         if (tid < stride) {
//             if (s_val[tid + stride] > s_val[tid]) {
//                 s_val[tid] = s_val[tid + stride];
//                 s_idx[tid] = s_idx[tid + stride];
//             }
//         }
//         __syncthreads();
//     }

//     if (tid == 0) {
//         out_val[row] = s_val[0];
//         out_idx[row] = s_idx[0];
//     }
// }

// void top1_launcher(
//     const float* d_x,
//     float* d_out_val,
//     int* d_out_idx,
//     int B,
//     int V
// ) {
//     int threads = 256;
//     int blocks = B;

//     size_t smem_size = threads * sizeof(float) + threads * sizeof(int);

//     top1_kernel<<<blocks, threads, smem_size>>>(
//         d_x,
//         d_out_val,
//         d_out_idx,
//         B,
//         V
//     );
// }

// //交换数值排序
// __device__ __forceinline__ void insert_top2(
//     float v,
//     int idx,
//     float& max1,
//     int& idx1,
//     float& max2,
//     int& idx2
// ) {
//     if (v > max1) {
//         max2 = max1;
//         idx2 = idx1;

//         max1 = v;
//         idx1 = idx;
//     } else if (v > max2) {
//         max2 = v;
//         idx2 = idx;
//     }
// }

// __global__ void top2_kernel(
//     const float* __restrict__ x,
//     float* __restrict__ out_val,
//     int* __restrict__ out_idx,
//     int B,
//     int V
// ) {
//     int row = blockIdx.x;
//     int tid = threadIdx.x;

//     if (row >= B) return;

//     const float* row_x = x + row * V;

//     float max1 = -FLT_MAX;
//     float max2 = -FLT_MAX;
//     int idx1 = -1;
//     int idx2 = -1;

//     for (int i = tid; i < V; i += blockDim.x) {//一个线程处理多个元素
//         float v = row_x[i];
//         insert_top2(v, i, max1, idx1, max2, idx2);
//     }

//     extern __shared__ unsigned char smem[];

//     //一个线程储存2个值和索引
//     float* s_val = reinterpret_cast<float*>(smem);
//     int* s_idx = reinterpret_cast<int*>(s_val + blockDim.x * 2);

//     int base = tid * 2;

//     s_val[base] = max1;
//     s_val[base + 1] = max2;

//     s_idx[base] = idx1;
//     s_idx[base + 1] = idx2;

//     __syncthreads();

//     //线程之间的归并
//     for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
//         if (tid < stride) {
//             int self_base = tid * 2;
//             int other_base = (tid + stride) * 2;

//             float cur_max1 = s_val[self_base];
//             float cur_max2 = s_val[self_base + 1];
//             int cur_idx1 = s_idx[self_base];
//             int cur_idx2 = s_idx[self_base + 1];

//             insert_top2(
//                 s_val[other_base],
//                 s_idx[other_base],
//                 cur_max1,
//                 cur_idx1,
//                 cur_max2,
//                 cur_idx2
//             );

//             insert_top2(
//                 s_val[other_base + 1],
//                 s_idx[other_base + 1],
//                 cur_max1,
//                 cur_idx1,
//                 cur_max2,
//                 cur_idx2
//             );

//             s_val[self_base] = cur_max1;
//             s_val[self_base + 1] = cur_max2;

//             s_idx[self_base] = cur_idx1;
//             s_idx[self_base + 1] = cur_idx2;
//         }

//         __syncthreads();
//     }

//     if (tid == 0) {
//         out_val[row * 2] = s_val[0];
//         out_val[row * 2 + 1] = s_val[1];

//         out_idx[row * 2] = s_idx[0];
//         out_idx[row * 2 + 1] = s_idx[1];
//     }
// }

// void top2_launcher(
//     const float* d_x,
//     float* d_out_val,
//     int* d_out_idx,
//     int B,
//     int V
// ) {
//     int threads = 256;
//     int blocks = B;

//     size_t smem_size =
//         threads * 2 * sizeof(float) +
//         threads * 2 * sizeof(int);

//     top2_kernel<<<blocks, threads, smem_size>>>(
//         d_x,
//         d_out_val,
//         d_out_idx,
//         B,
//         V
//     );
// }

#include <cuda_runtime.h>

#include <cfloat>

// ======================================================
// Candidate comparison rule:
// 1. Larger value wins.
// 2. If values tie, smaller index wins.
// 3. idx == -1 means an invalid placeholder.
// ======================================================

//lhs 候选是否比 rhs 候选更好
__device__ __forceinline__ bool better_candidate(
    float lhs_val,
    int lhs_idx,
    float rhs_val,
    int rhs_idx
) {
    if (lhs_idx < 0) { //lhs无效
        return false;
    }

    if (rhs_idx < 0) { //lhs有效rhs无效
        return true;
    }

    if (lhs_val != rhs_val) {
        return lhs_val > rhs_val;
    }

    return lhs_idx < rhs_idx;  //小索引优先
}

// ======================================================
// Insert one candidate into a sorted fixed-size TOP-K list.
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
        if (better_candidate(value, index, vals[pos], idxs[pos])) {//找到第一个符合条件的位置就行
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
// Fixed small-K TOP-K kernel.
//
// Input:
//   x       : [B, V]
//
// Output:
//   out_val : [B, K]
//   out_idx : [B, K]
//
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

    // Each thread keeps local TOP-K in registers.
    float local_vals[K];
    int local_idxs[K];

#pragma unroll
    for (int k = 0; k < K; ++k) {
        local_vals[k] = -FLT_MAX;
        local_idxs[k] = -1;
    }

    // Grid-stride scan over one row.
    for (int i = tid; i < V; i += blockDim.x) {
        insert_topk<K>(
            row_x[i],
            i,
            local_vals,
            local_idxs
        );
    }

    // Shared memory layout:
    //
    // | float values[blockDim.x * K] |
    // | int   indices[blockDim.x * K] |
    //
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

    // Tree reduction: merge two local TOP-K lists into one TOP-K list.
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
            //比较self_base和other_base的K个元素，合并到merged_vals和merged_idxs中，其中mered_vals和merged_idxs先赋值为self_base
#pragma unroll
            for (int k = 0; k < K; ++k) {
                insert_topk<K>(
                    s_val[other_base + k],
                    s_idx[other_base + k],
                    merged_vals,
                    merged_idxs
                );
            }
            //装回
#pragma unroll
            for (int k = 0; k < K; ++k) {
                s_val[self_base + k] = merged_vals[k];
                s_idx[self_base + k] = merged_idxs[k];
            }
        }

        __syncthreads();
    }

    // Thread 0 writes final TOP-K of this row.
    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < K; ++k) {
            out_val[row * K + k] = s_val[k];
            out_idx[row * K + k] = s_idx[k];
        }
    }
}

// ======================================================
// Host launcher for fixed compile-time K.
// ======================================================

template <int K>
void launch_topk_fixed(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    constexpr int threads = 256;
    const int blocks = B;

    const size_t smem_size =
        static_cast<size_t>(threads) * K * sizeof(float) +
        static_cast<size_t>(threads) * K * sizeof(int);

    topk_fixed_kernel<K><<<blocks, threads, smem_size>>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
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
