#include <cuda_runtime.h>

#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <cfloat>
#include <cstdlib>
#include <iomanip>

// ======================================================
// Launchers implemented in topk_kernel.cu
// ======================================================

void top1_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
);

void top2_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
);

// ======================================================
// CUDA Error Check
// ======================================================

#define CHECK_CUDA(call)                                                   \
    do {                                                                   \
        cudaError_t err = call;                                             \
        if (err != cudaSuccess) {                                           \
            std::cerr << "CUDA error: " << cudaGetErrorString(err)          \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";    \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                  \
    } while (0)

// ======================================================
// Data Init
// ======================================================

void fill_random_data(std::vector<float>& x, int B, int V) {
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for (int i = 0; i < B * V; ++i) {
        x[i] = dist(gen);
    }

    // For every row, manually place two large values.
    // This makes TOP-2 correctness easier to verify.
    for (int b = 0; b < B; ++b) {
        int idx1 = (b * 997 + 13) % V;
        int idx2 = (b * 577 + 29) % V;

        if (idx2 == idx1) {
            idx2 = (idx2 + 1) % V;
        }

        x[b * V + idx1] = 1000.0f + b;
        x[b * V + idx2] = 900.0f + b;
    }
}

// ======================================================
// CPU Reference
// ======================================================

void cpu_top1(
    const std::vector<float>& x,
    std::vector<float>& out_val,
    std::vector<int>& out_idx,
    int B,
    int V
) {
    for (int b = 0; b < B; ++b) {
        float max_val = -FLT_MAX;
        int max_idx = -1;

        for (int i = 0; i < V; ++i) {
            float v = x[b * V + i];

            if (v > max_val) {
                max_val = v;
                max_idx = i;
            }
        }

        out_val[b] = max_val;
        out_idx[b] = max_idx;
    }
}

void cpu_top2(
    const std::vector<float>& x,
    std::vector<float>& out_val,
    std::vector<int>& out_idx,
    int B,
    int V
) {
    for (int b = 0; b < B; ++b) {
        float max1 = -FLT_MAX;
        float max2 = -FLT_MAX;
        int idx1 = -1;
        int idx2 = -1;

        for (int i = 0; i < V; ++i) {
            float v = x[b * V + i];

            if (v > max1) {
                max2 = max1;
                idx2 = idx1;

                max1 = v;
                idx1 = i;
            } else if (v > max2) {
                max2 = v;
                idx2 = i;
            }
        }

        out_val[b * 2] = max1;
        out_val[b * 2 + 1] = max2;

        out_idx[b * 2] = idx1;
        out_idx[b * 2 + 1] = idx2;
    }
}

// ======================================================
// Correctness Check
// ======================================================

bool check_top1_result(
    const std::vector<float>& gpu_val,
    const std::vector<int>& gpu_idx,
    const std::vector<float>& ref_val,
    const std::vector<int>& ref_idx,
    int B
) {
    bool correct = true;

    for (int b = 0; b < B; ++b) {
        float err = std::abs(gpu_val[b] - ref_val[b]);

        if (err > 1e-6f || gpu_idx[b] != ref_idx[b]) {
            correct = false;

            std::cout << "Mismatch at row " << b << "\n";
            std::cout << "GPU: val = " << gpu_val[b]
                      << ", idx = " << gpu_idx[b] << "\n";
            std::cout << "CPU: val = " << ref_val[b]
                      << ", idx = " << ref_idx[b] << "\n";
        }
    }

    return correct;
}

bool check_top2_result(
    const std::vector<float>& gpu_val,
    const std::vector<int>& gpu_idx,
    const std::vector<float>& ref_val,
    const std::vector<int>& ref_idx,
    int B
) {
    bool correct = true;

    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < 2; ++k) {
            int pos = b * 2 + k;
            float err = std::abs(gpu_val[pos] - ref_val[pos]);

            if (err > 1e-6f || gpu_idx[pos] != ref_idx[pos]) {
                correct = false;

                std::cout << "Mismatch at row " << b
                          << ", k = " << k << "\n";
                std::cout << "GPU: val = " << gpu_val[pos]
                          << ", idx = " << gpu_idx[pos] << "\n";
                std::cout << "CPU: val = " << ref_val[pos]
                          << ", idx = " << ref_idx[pos] << "\n";
            }
        }
    }

    return correct;
}

// ======================================================
// TOP-1 Test
// ======================================================

void test_top1(int B, int V) {
    std::cout << "==== Correctness Test TOP-1: B = " << B
              << ", V = " << V << " ====\n";

    std::vector<float> h_x(B * V);
    std::vector<float> h_out_val(B);
    std::vector<int> h_out_idx(B);

    std::vector<float> h_ref_val(B);
    std::vector<int> h_ref_idx(B);

    fill_random_data(h_x, B, V);

    float* d_x = nullptr;
    float* d_out_val = nullptr;
    int* d_out_idx = nullptr;

    CHECK_CUDA(cudaMalloc((void**)&d_x, B * V * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_out_val, B * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_out_idx, B * sizeof(int)));

    CHECK_CUDA(cudaMemcpy(
        d_x,
        h_x.data(),
        B * V * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    top1_launcher(d_x, d_out_val, d_out_idx, B, V);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(
        h_out_val.data(),
        d_out_val,
        B * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    CHECK_CUDA(cudaMemcpy(
        h_out_idx.data(),
        d_out_idx,
        B * sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    cpu_top1(h_x, h_ref_val, h_ref_idx, B, V);

    bool correct = check_top1_result(
        h_out_val,
        h_out_idx,
        h_ref_val,
        h_ref_idx,
        B
    );

    if (correct) {
        std::cout << "TOP-1 check passed!\n";
    } else {
        std::cout << "TOP-1 check failed!\n";
    }

    for (int b = 0; b < std::min(B, 4); ++b) {
        std::cout << "row " << b
                  << ": max_val = " << h_out_val[b]
                  << ", max_idx = " << h_out_idx[b]
                  << "\n";
    }

    std::cout << "\n";

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out_val));
    CHECK_CUDA(cudaFree(d_out_idx));
}

// ======================================================
// TOP-2 Test
// ======================================================

void test_top2(int B, int V) {
    std::cout << "==== Correctness Test TOP-2: B = " << B
              << ", V = " << V << " ====\n";

    std::vector<float> h_x(B * V);
    std::vector<float> h_out_val(B * 2);
    std::vector<int> h_out_idx(B * 2);

    std::vector<float> h_ref_val(B * 2);
    std::vector<int> h_ref_idx(B * 2);

    fill_random_data(h_x, B, V);

    float* d_x = nullptr;
    float* d_out_val = nullptr;
    int* d_out_idx = nullptr;

    CHECK_CUDA(cudaMalloc((void**)&d_x, B * V * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_out_val, B * 2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_out_idx, B * 2 * sizeof(int)));

    CHECK_CUDA(cudaMemcpy(
        d_x,
        h_x.data(),
        B * V * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    top2_launcher(d_x, d_out_val, d_out_idx, B, V);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(
        h_out_val.data(),
        d_out_val,
        B * 2 * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    CHECK_CUDA(cudaMemcpy(
        h_out_idx.data(),
        d_out_idx,
        B * 2 * sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    cpu_top2(h_x, h_ref_val, h_ref_idx, B, V);

    bool correct = check_top2_result(
        h_out_val,
        h_out_idx,
        h_ref_val,
        h_ref_idx,
        B
    );

    if (correct) {
        std::cout << "TOP-2 check passed!\n";
    } else {
        std::cout << "TOP-2 check failed!\n";
    }

    for (int b = 0; b < std::min(B, 4); ++b) {
        std::cout << "row " << b
                  << ": top1 = (" << h_out_val[b * 2]
                  << ", idx " << h_out_idx[b * 2] << "), "
                  << "top2 = (" << h_out_val[b * 2 + 1]
                  << ", idx " << h_out_idx[b * 2 + 1] << ")\n";
    }

    std::cout << "\n";

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out_val));
    CHECK_CUDA(cudaFree(d_out_idx));
}

// ======================================================
// Benchmark TOP-1
// ======================================================

void benchmark_top1(int B, int V, int warmup = 10, int repeat = 100) {
    std::cout << "==== Benchmark TOP-1: B = " << B
              << ", V = " << V << " ====\n";

    std::vector<float> h_x(B * V);
    fill_random_data(h_x, B, V);

    float* d_x = nullptr;
    float* d_out_val = nullptr;
    int* d_out_idx = nullptr;

    CHECK_CUDA(cudaMalloc((void**)&d_x, B * V * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_out_val, B * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_out_idx, B * sizeof(int)));

    CHECK_CUDA(cudaMemcpy(
        d_x,
        h_x.data(),
        B * V * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    for (int i = 0; i < warmup; ++i) {
        top1_launcher(d_x, d_out_val, d_out_idx, B, V);
    }

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));

    for (int i = 0; i < repeat; ++i) {
        top1_launcher(d_x, d_out_val, d_out_idx, B, V);
    }

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    float avg_ms = total_ms / repeat;

    double bytes = static_cast<double>(B) * V * sizeof(float)
                 + static_cast<double>(B) * sizeof(float)
                 + static_cast<double>(B) * sizeof(int);

    double gbps = bytes / avg_ms * 1e-6;

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "avg time: " << avg_ms << " ms\n";
    std::cout << "approx bandwidth: " << gbps << " GB/s\n\n";

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out_val));
    CHECK_CUDA(cudaFree(d_out_idx));
}

// ======================================================
// Benchmark TOP-2
// ======================================================

void benchmark_top2(int B, int V, int warmup = 10, int repeat = 100) {
    std::cout << "==== Benchmark TOP-2: B = " << B
              << ", V = " << V << " ====\n";

    std::vector<float> h_x(B * V);
    fill_random_data(h_x, B, V);

    float* d_x = nullptr;
    float* d_out_val = nullptr;
    int* d_out_idx = nullptr;

    CHECK_CUDA(cudaMalloc((void**)&d_x, B * V * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_out_val, B * 2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_out_idx, B * 2 * sizeof(int)));

    CHECK_CUDA(cudaMemcpy(
        d_x,
        h_x.data(),
        B * V * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    for (int i = 0; i < warmup; ++i) {
        top2_launcher(d_x, d_out_val, d_out_idx, B, V);
    }

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));

    for (int i = 0; i < repeat; ++i) {
        top2_launcher(d_x, d_out_val, d_out_idx, B, V);
    }

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    float avg_ms = total_ms / repeat;

    double bytes = static_cast<double>(B) * V * sizeof(float)
                 + static_cast<double>(B) * 2 * sizeof(float)
                 + static_cast<double>(B) * 2 * sizeof(int);

    double gbps = bytes / avg_ms * 1e-6;

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "avg time: " << avg_ms << " ms\n";
    std::cout << "approx bandwidth: " << gbps << " GB/s\n\n";

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out_val));
    CHECK_CUDA(cudaFree(d_out_idx));
}

// ======================================================
// Main
// ======================================================

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    std::cout << "CUDA TOP-K Kernel Test\n\n";

    // Correctness tests
    test_top1(4, 1024);
    test_top1(8, 32000);

    test_top2(4, 1024);
    test_top2(8, 32000);

    // Benchmarks, LLM-like logits shape
    benchmark_top1(1, 32000);
    benchmark_top1(8, 32000);
    benchmark_top1(32, 32000);
    benchmark_top1(1, 50000);
    benchmark_top1(1, 128000);

    benchmark_top2(1, 32000);
    benchmark_top2(8, 32000);
    benchmark_top2(32, 32000);
    benchmark_top2(1, 50000);
    benchmark_top2(1, 128000);

    return 0;
}