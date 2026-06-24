#include <cuda_runtime.h>
#include <float.h>

__global__ void top1_kernel(
    const float* x,
    float* out_val,
    int* out_idx,
    int B,
    int V
) {
    int row = blockIdx.x;//一个block处理一行
    int tid = threadIdx.x;

    const float* row_x = x + row * V;//获取当前行的起始地址

    float local_max = -FLT_MAX;
    int local_idx = -1;

    //一个线程处理多个元素
    for (int i = tid; i < V; i += blockDim.x) {
        float v = row_x[i];
        if (v > local_max) {
            local_max = v;
            local_idx = i;
        }
    }

    extern __shared__ unsigned char smem[];
    //共享内存一分为二
    float* s_val = (float*)smem;
    int* s_idx = (int*)(s_val + blockDim.x);

    s_val[tid] = local_max;
    s_idx[tid] = local_idx;
    __syncthreads();

    //block级别归并
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_val[row] = s_val[0];
        out_idx[row] = s_idx[0];
    }
}

void top1_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    int threads = 256;
    int blocks = B;

    size_t smem_size = threads * sizeof(float) + threads * sizeof(int);

    top1_kernel<<<blocks, threads, smem_size>>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}

//交换数值排序
__device__ __forceinline__ void insert_top2(
    float v,
    int idx,
    float& max1,
    int& idx1,
    float& max2,
    int& idx2
) {
    if (v > max1) {
        max2 = max1;
        idx2 = idx1;

        max1 = v;
        idx1 = idx;
    } else if (v > max2) {
        max2 = v;
        idx2 = idx;
    }
}

__global__ void top2_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_val,
    int* __restrict__ out_idx,
    int B,
    int V
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= B) return;

    const float* row_x = x + row * V;

    float max1 = -FLT_MAX;
    float max2 = -FLT_MAX;
    int idx1 = -1;
    int idx2 = -1;

    for (int i = tid; i < V; i += blockDim.x) {//一个线程处理多个元素
        float v = row_x[i];
        insert_top2(v, i, max1, idx1, max2, idx2);
    }

    extern __shared__ unsigned char smem[];

    //一个线程储存2个值和索引
    float* s_val = reinterpret_cast<float*>(smem);
    int* s_idx = reinterpret_cast<int*>(s_val + blockDim.x * 2);

    int base = tid * 2;

    s_val[base] = max1;
    s_val[base + 1] = max2;

    s_idx[base] = idx1;
    s_idx[base + 1] = idx2;

    __syncthreads();

    //线程之间的归并
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int self_base = tid * 2;
            int other_base = (tid + stride) * 2;

            float cur_max1 = s_val[self_base];
            float cur_max2 = s_val[self_base + 1];
            int cur_idx1 = s_idx[self_base];
            int cur_idx2 = s_idx[self_base + 1];

            insert_top2(
                s_val[other_base],
                s_idx[other_base],
                cur_max1,
                cur_idx1,
                cur_max2,
                cur_idx2
            );

            insert_top2(
                s_val[other_base + 1],
                s_idx[other_base + 1],
                cur_max1,
                cur_idx1,
                cur_max2,
                cur_idx2
            );

            s_val[self_base] = cur_max1;
            s_val[self_base + 1] = cur_max2;

            s_idx[self_base] = cur_idx1;
            s_idx[self_base + 1] = cur_idx2;
        }

        __syncthreads();
    }

    if (tid == 0) {
        out_val[row * 2] = s_val[0];
        out_val[row * 2 + 1] = s_val[1];

        out_idx[row * 2] = s_idx[0];
        out_idx[row * 2 + 1] = s_idx[1];
    }
}

void top2_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
) {
    int threads = 256;
    int blocks = B;

    size_t smem_size =
        threads * 2 * sizeof(float) +
        threads * 2 * sizeof(int);

    top2_kernel<<<blocks, threads, smem_size>>>(
        d_x,
        d_out_val,
        d_out_idx,
        B,
        V
    );
}