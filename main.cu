// #include <cuda_runtime.h>

// #include <iostream>
// #include <vector>
// #include <random>
// #include <cmath>
// #include <cfloat>
// #include <cstdlib>
// #include <iomanip>

// // ======================================================
// // Launchers implemented in topk_kernel.cu
// // ======================================================

// void top1_launcher(
//     const float* d_x,
//     float* d_out_val,
//     int* d_out_idx,
//     int B,
//     int V
// );

// void top2_launcher(
//     const float* d_x,
//     float* d_out_val,
//     int* d_out_idx,
//     int B,
//     int V
// );

// // ======================================================
// // CUDA Error Check
// // ======================================================

// #define CHECK_CUDA(call)                                                   \
//     do {                                                                   \
//         cudaError_t err = call;                                             \
//         if (err != cudaSuccess) {                                           \
//             std::cerr << "CUDA error: " << cudaGetErrorString(err)          \
//                       << " at " << __FILE__ << ":" << __LINE__ << "\n";    \
//             std::exit(EXIT_FAILURE);                                        \
//         }                                                                  \
//     } while (0)

// // ======================================================
// // Data Init
// // ======================================================

// void fill_random_data(std::vector<float>& x, int B, int V) {
//     std::mt19937 gen(42);
//     std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

//     for (int i = 0; i < B * V; ++i) {
//         x[i] = dist(gen);
//     }

//     // For every row, manually place two large values.
//     // This makes TOP-2 correctness easier to verify.
//     for (int b = 0; b < B; ++b) {
//         int idx1 = (b * 997 + 13) % V;
//         int idx2 = (b * 577 + 29) % V;

//         if (idx2 == idx1) {
//             idx2 = (idx2 + 1) % V;
//         }

//         x[b * V + idx1] = 1000.0f + b;
//         x[b * V + idx2] = 900.0f + b;
//     }
// }

// // ======================================================
// // CPU Reference
// // ======================================================

// void cpu_top1(
//     const std::vector<float>& x,
//     std::vector<float>& out_val,
//     std::vector<int>& out_idx,
//     int B,
//     int V
// ) {
//     for (int b = 0; b < B; ++b) {
//         float max_val = -FLT_MAX;
//         int max_idx = -1;

//         for (int i = 0; i < V; ++i) {
//             float v = x[b * V + i];

//             if (v > max_val) {
//                 max_val = v;
//                 max_idx = i;
//             }
//         }

//         out_val[b] = max_val;
//         out_idx[b] = max_idx;
//     }
// }

// void cpu_top2(
//     const std::vector<float>& x,
//     std::vector<float>& out_val,
//     std::vector<int>& out_idx,
//     int B,
//     int V
// ) {
//     for (int b = 0; b < B; ++b) {
//         float max1 = -FLT_MAX;
//         float max2 = -FLT_MAX;
//         int idx1 = -1;
//         int idx2 = -1;

//         for (int i = 0; i < V; ++i) {
//             float v = x[b * V + i];

//             if (v > max1) {
//                 max2 = max1;
//                 idx2 = idx1;

//                 max1 = v;
//                 idx1 = i;
//             } else if (v > max2) {
//                 max2 = v;
//                 idx2 = i;
//             }
//         }

//         out_val[b * 2] = max1;
//         out_val[b * 2 + 1] = max2;

//         out_idx[b * 2] = idx1;
//         out_idx[b * 2 + 1] = idx2;
//     }
// }

// // ======================================================
// // Correctness Check
// // ======================================================

// bool check_top1_result(
//     const std::vector<float>& gpu_val,
//     const std::vector<int>& gpu_idx,
//     const std::vector<float>& ref_val,
//     const std::vector<int>& ref_idx,
//     int B
// ) {
//     bool correct = true;

//     for (int b = 0; b < B; ++b) {
//         float err = std::abs(gpu_val[b] - ref_val[b]);

//         if (err > 1e-6f || gpu_idx[b] != ref_idx[b]) {
//             correct = false;

//             std::cout << "Mismatch at row " << b << "\n";
//             std::cout << "GPU: val = " << gpu_val[b]
//                       << ", idx = " << gpu_idx[b] << "\n";
//             std::cout << "CPU: val = " << ref_val[b]
//                       << ", idx = " << ref_idx[b] << "\n";
//         }
//     }

//     return correct;
// }

// bool check_top2_result(
//     const std::vector<float>& gpu_val,
//     const std::vector<int>& gpu_idx,
//     const std::vector<float>& ref_val,
//     const std::vector<int>& ref_idx,
//     int B
// ) {
//     bool correct = true;

//     for (int b = 0; b < B; ++b) {
//         for (int k = 0; k < 2; ++k) {
//             int pos = b * 2 + k;
//             float err = std::abs(gpu_val[pos] - ref_val[pos]);

//             if (err > 1e-6f || gpu_idx[pos] != ref_idx[pos]) {
//                 correct = false;

//                 std::cout << "Mismatch at row " << b
//                           << ", k = " << k << "\n";
//                 std::cout << "GPU: val = " << gpu_val[pos]
//                           << ", idx = " << gpu_idx[pos] << "\n";
//                 std::cout << "CPU: val = " << ref_val[pos]
//                           << ", idx = " << ref_idx[pos] << "\n";
//             }
//         }
//     }

//     return correct;
// }

// // ======================================================
// // TOP-1 Test
// // ======================================================

// void test_top1(int B, int V) {
//     std::cout << "==== Correctness Test TOP-1: B = " << B
//               << ", V = " << V << " ====\n";

//     std::vector<float> h_x(B * V);
//     std::vector<float> h_out_val(B);
//     std::vector<int> h_out_idx(B);

//     std::vector<float> h_ref_val(B);
//     std::vector<int> h_ref_idx(B);

//     fill_random_data(h_x, B, V);

//     float* d_x = nullptr;
//     float* d_out_val = nullptr;
//     int* d_out_idx = nullptr;

//     CHECK_CUDA(cudaMalloc((void**)&d_x, B * V * sizeof(float)));
//     CHECK_CUDA(cudaMalloc((void**)&d_out_val, B * sizeof(float)));
//     CHECK_CUDA(cudaMalloc((void**)&d_out_idx, B * sizeof(int)));

//     CHECK_CUDA(cudaMemcpy(
//         d_x,
//         h_x.data(),
//         B * V * sizeof(float),
//         cudaMemcpyHostToDevice
//     ));

//     top1_launcher(d_x, d_out_val, d_out_idx, B, V);

//     CHECK_CUDA(cudaGetLastError());
//     CHECK_CUDA(cudaDeviceSynchronize());

//     CHECK_CUDA(cudaMemcpy(
//         h_out_val.data(),
//         d_out_val,
//         B * sizeof(float),
//         cudaMemcpyDeviceToHost
//     ));

//     CHECK_CUDA(cudaMemcpy(
//         h_out_idx.data(),
//         d_out_idx,
//         B * sizeof(int),
//         cudaMemcpyDeviceToHost
//     ));

//     cpu_top1(h_x, h_ref_val, h_ref_idx, B, V);

//     bool correct = check_top1_result(
//         h_out_val,
//         h_out_idx,
//         h_ref_val,
//         h_ref_idx,
//         B
//     );

//     if (correct) {
//         std::cout << "TOP-1 check passed!\n";
//     } else {
//         std::cout << "TOP-1 check failed!\n";
//     }

//     for (int b = 0; b < std::min(B, 4); ++b) {
//         std::cout << "row " << b
//                   << ": max_val = " << h_out_val[b]
//                   << ", max_idx = " << h_out_idx[b]
//                   << "\n";
//     }

//     std::cout << "\n";

//     CHECK_CUDA(cudaFree(d_x));
//     CHECK_CUDA(cudaFree(d_out_val));
//     CHECK_CUDA(cudaFree(d_out_idx));
// }

// // ======================================================
// // TOP-2 Test
// // ======================================================

// void test_top2(int B, int V) {
//     std::cout << "==== Correctness Test TOP-2: B = " << B
//               << ", V = " << V << " ====\n";

//     std::vector<float> h_x(B * V);
//     std::vector<float> h_out_val(B * 2);
//     std::vector<int> h_out_idx(B * 2);

//     std::vector<float> h_ref_val(B * 2);
//     std::vector<int> h_ref_idx(B * 2);

//     fill_random_data(h_x, B, V);

//     float* d_x = nullptr;
//     float* d_out_val = nullptr;
//     int* d_out_idx = nullptr;

//     CHECK_CUDA(cudaMalloc((void**)&d_x, B * V * sizeof(float)));
//     CHECK_CUDA(cudaMalloc((void**)&d_out_val, B * 2 * sizeof(float)));
//     CHECK_CUDA(cudaMalloc((void**)&d_out_idx, B * 2 * sizeof(int)));

//     CHECK_CUDA(cudaMemcpy(
//         d_x,
//         h_x.data(),
//         B * V * sizeof(float),
//         cudaMemcpyHostToDevice
//     ));

//     top2_launcher(d_x, d_out_val, d_out_idx, B, V);

//     CHECK_CUDA(cudaGetLastError());
//     CHECK_CUDA(cudaDeviceSynchronize());

//     CHECK_CUDA(cudaMemcpy(
//         h_out_val.data(),
//         d_out_val,
//         B * 2 * sizeof(float),
//         cudaMemcpyDeviceToHost
//     ));

//     CHECK_CUDA(cudaMemcpy(
//         h_out_idx.data(),
//         d_out_idx,
//         B * 2 * sizeof(int),
//         cudaMemcpyDeviceToHost
//     ));

//     cpu_top2(h_x, h_ref_val, h_ref_idx, B, V);

//     bool correct = check_top2_result(
//         h_out_val,
//         h_out_idx,
//         h_ref_val,
//         h_ref_idx,
//         B
//     );

//     if (correct) {
//         std::cout << "TOP-2 check passed!\n";
//     } else {
//         std::cout << "TOP-2 check failed!\n";
//     }

//     for (int b = 0; b < std::min(B, 4); ++b) {
//         std::cout << "row " << b
//                   << ": top1 = (" << h_out_val[b * 2]
//                   << ", idx " << h_out_idx[b * 2] << "), "
//                   << "top2 = (" << h_out_val[b * 2 + 1]
//                   << ", idx " << h_out_idx[b * 2 + 1] << ")\n";
//     }

//     std::cout << "\n";

//     CHECK_CUDA(cudaFree(d_x));
//     CHECK_CUDA(cudaFree(d_out_val));
//     CHECK_CUDA(cudaFree(d_out_idx));
// }

// // ======================================================
// // Benchmark TOP-1
// // ======================================================

// void benchmark_top1(int B, int V, int warmup = 10, int repeat = 100) {
//     std::cout << "==== Benchmark TOP-1: B = " << B
//               << ", V = " << V << " ====\n";

//     std::vector<float> h_x(B * V);
//     fill_random_data(h_x, B, V);

//     float* d_x = nullptr;
//     float* d_out_val = nullptr;
//     int* d_out_idx = nullptr;

//     CHECK_CUDA(cudaMalloc((void**)&d_x, B * V * sizeof(float)));
//     CHECK_CUDA(cudaMalloc((void**)&d_out_val, B * sizeof(float)));
//     CHECK_CUDA(cudaMalloc((void**)&d_out_idx, B * sizeof(int)));

//     CHECK_CUDA(cudaMemcpy(
//         d_x,
//         h_x.data(),
//         B * V * sizeof(float),
//         cudaMemcpyHostToDevice
//     ));

//     for (int i = 0; i < warmup; ++i) {
//         top1_launcher(d_x, d_out_val, d_out_idx, B, V);
//     }

//     CHECK_CUDA(cudaGetLastError());
//     CHECK_CUDA(cudaDeviceSynchronize());

//     cudaEvent_t start, stop;
//     CHECK_CUDA(cudaEventCreate(&start));
//     CHECK_CUDA(cudaEventCreate(&stop));

//     CHECK_CUDA(cudaEventRecord(start));

//     for (int i = 0; i < repeat; ++i) {
//         top1_launcher(d_x, d_out_val, d_out_idx, B, V);
//     }

//     CHECK_CUDA(cudaEventRecord(stop));
//     CHECK_CUDA(cudaEventSynchronize(stop));

//     float total_ms = 0.0f;
//     CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

//     float avg_ms = total_ms / repeat;

//     double bytes = static_cast<double>(B) * V * sizeof(float)
//                  + static_cast<double>(B) * sizeof(float)
//                  + static_cast<double>(B) * sizeof(int);

//     double gbps = bytes / avg_ms * 1e-6;

//     std::cout << std::fixed << std::setprecision(6);
//     std::cout << "avg time: " << avg_ms << " ms\n";
//     std::cout << "approx bandwidth: " << gbps << " GB/s\n\n";

//     CHECK_CUDA(cudaEventDestroy(start));
//     CHECK_CUDA(cudaEventDestroy(stop));

//     CHECK_CUDA(cudaFree(d_x));
//     CHECK_CUDA(cudaFree(d_out_val));
//     CHECK_CUDA(cudaFree(d_out_idx));
// }

// // ======================================================
// // Benchmark TOP-2
// // ======================================================

// void benchmark_top2(int B, int V, int warmup = 10, int repeat = 100) {
//     std::cout << "==== Benchmark TOP-2: B = " << B
//               << ", V = " << V << " ====\n";

//     std::vector<float> h_x(B * V);
//     fill_random_data(h_x, B, V);

//     float* d_x = nullptr;
//     float* d_out_val = nullptr;
//     int* d_out_idx = nullptr;

//     CHECK_CUDA(cudaMalloc((void**)&d_x, B * V * sizeof(float)));
//     CHECK_CUDA(cudaMalloc((void**)&d_out_val, B * 2 * sizeof(float)));
//     CHECK_CUDA(cudaMalloc((void**)&d_out_idx, B * 2 * sizeof(int)));

//     CHECK_CUDA(cudaMemcpy(
//         d_x,
//         h_x.data(),
//         B * V * sizeof(float),
//         cudaMemcpyHostToDevice
//     ));

//     for (int i = 0; i < warmup; ++i) {
//         top2_launcher(d_x, d_out_val, d_out_idx, B, V);
//     }

//     CHECK_CUDA(cudaGetLastError());
//     CHECK_CUDA(cudaDeviceSynchronize());

//     cudaEvent_t start, stop;
//     CHECK_CUDA(cudaEventCreate(&start));
//     CHECK_CUDA(cudaEventCreate(&stop));

//     CHECK_CUDA(cudaEventRecord(start));

//     for (int i = 0; i < repeat; ++i) {
//         top2_launcher(d_x, d_out_val, d_out_idx, B, V);
//     }

//     CHECK_CUDA(cudaEventRecord(stop));
//     CHECK_CUDA(cudaEventSynchronize(stop));

//     float total_ms = 0.0f;
//     CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

//     float avg_ms = total_ms / repeat;

//     double bytes = static_cast<double>(B) * V * sizeof(float)
//                  + static_cast<double>(B) * 2 * sizeof(float)
//                  + static_cast<double>(B) * 2 * sizeof(int);

//     double gbps = bytes / avg_ms * 1e-6;

//     std::cout << std::fixed << std::setprecision(6);
//     std::cout << "avg time: " << avg_ms << " ms\n";
//     std::cout << "approx bandwidth: " << gbps << " GB/s\n\n";

//     CHECK_CUDA(cudaEventDestroy(start));
//     CHECK_CUDA(cudaEventDestroy(stop));

//     CHECK_CUDA(cudaFree(d_x));
//     CHECK_CUDA(cudaFree(d_out_val));
//     CHECK_CUDA(cudaFree(d_out_idx));
// }

// // ======================================================
// // Main
// // ======================================================

// int main() {
//     CHECK_CUDA(cudaSetDevice(0));

//     std::cout << "CUDA TOP-K Kernel Test\n\n";

//     // Correctness tests
//     test_top1(4, 1024);
//     test_top1(8, 32000);

//     test_top2(4, 1024);
//     test_top2(8, 32000);

//     // Benchmarks, LLM-like logits shape
//     benchmark_top1(1, 32000);
//     benchmark_top1(8, 32000);
//     benchmark_top1(32, 32000);
//     benchmark_top1(1, 50000);
//     benchmark_top1(1, 128000);

//     benchmark_top2(1, 32000);
//     benchmark_top2(8, 32000);
//     benchmark_top2(32, 32000);
//     benchmark_top2(1, 50000);
//     benchmark_top2(1, 128000);

//     return 0;
// }


#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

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

void top4_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
);

using TopKLauncher = void (*)(
    const float*,
    float*,
    int*,
    int,
    int
);

// ======================================================
// CUDA error check
// ======================================================

#define CHECK_CUDA(call)                                                   \
    do {                                                                   \
        cudaError_t err = call;                                            \
        if (err != cudaSuccess) {                                          \
            std::cerr << "CUDA error: " << cudaGetErrorString(err)        \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";   \
            std::exit(EXIT_FAILURE);                                      \
        }                                                                  \
    } while (0)

// ======================================================
// Same comparison rule as CUDA kernel.
// ======================================================

bool better_candidate_cpu(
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
// CPU fixed-K insertion reference.
// ======================================================

void insert_topk_cpu(
    float value,
    int index,
    std::vector<float>& vals,
    std::vector<int>& idxs
) {
    const int K = static_cast<int>(vals.size());

    for (int pos = 0; pos < K; ++pos) {
        if (better_candidate_cpu(value, index, vals[pos], idxs[pos])) {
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
// Data initialization.
// Each row receives up to four deterministic large values,
// making TOP-1 / TOP-2 / TOP-4 easier to verify.
// ======================================================

void fill_random_data(
    std::vector<float>& x,
    int B,
    int V
) {
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for (int i = 0; i < B * V; ++i) {
        x[i] = dist(gen);
    }

    const int forced_count = std::min(4, V);

    for (int b = 0; b < B; ++b) {
        int selected[4] = {-1, -1, -1, -1};

        for (int k = 0; k < forced_count; ++k) {
            int idx = (b * 997 + k * 577 + 13) % V;

            bool duplicated = true;
            while (duplicated) {
                duplicated = false;

                for (int j = 0; j < k; ++j) {
                    if (selected[j] == idx) {
                        duplicated = true;
                        idx = (idx + 1) % V;
                        break;
                    }
                }
            }

            selected[k] = idx;

            // top1 > top2 > top3 > top4
            x[b * V + idx] = 1000.0f - 100.0f * k + b;
        }
    }
}

// ======================================================
// CPU reference TOP-K.
// ======================================================

void cpu_topk(
    const std::vector<float>& x,
    std::vector<float>& out_val,
    std::vector<int>& out_idx,
    int B,
    int V,
    int K
) {
    for (int b = 0; b < B; ++b) {
        std::vector<float> vals(K, -FLT_MAX);
        std::vector<int> idxs(K, -1);

        for (int i = 0; i < V; ++i) {
            insert_topk_cpu(
                x[b * V + i],
                i,
                vals,
                idxs
            );
        }

        for (int k = 0; k < K; ++k) {
            out_val[b * K + k] = vals[k];
            out_idx[b * K + k] = idxs[k];
        }
    }
}

// ======================================================
// Result check.
// ======================================================

bool check_topk_result(
    const std::vector<float>& gpu_val,
    const std::vector<int>& gpu_idx,
    const std::vector<float>& ref_val,
    const std::vector<int>& ref_idx,
    int B,
    int K
) {
    bool correct = true;

    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < K; ++k) {
            const int pos = b * K + k;
            const float err = std::abs(gpu_val[pos] - ref_val[pos]);

            if (err > 1e-6f || gpu_idx[pos] != ref_idx[pos]) {
                correct = false;

                std::cout << "Mismatch at row " << b
                          << ", rank " << (k + 1) << "\n";

                std::cout << "GPU: value = " << gpu_val[pos]
                          << ", index = " << gpu_idx[pos] << "\n";

                std::cout << "CPU: value = " << ref_val[pos]
                          << ", index = " << ref_idx[pos] << "\n";
            }
        }
    }

    return correct;
}

// ======================================================
// Generic correctness test.
// ======================================================

bool test_topk(
    const std::string& name,
    int K,
    TopKLauncher launcher,
    int B,
    int V
) {
    std::cout << "==== Correctness Test " << name
              << ": B = " << B
              << ", V = " << V
              << " ====\n";

    if (K > V) {
        std::cerr << "Invalid test: K must be <= V\n";
        return false;
    }

    std::vector<float> h_x(B * V);
    std::vector<float> h_out_val(B * K);
    std::vector<int> h_out_idx(B * K);

    std::vector<float> h_ref_val(B * K);
    std::vector<int> h_ref_idx(B * K);

    fill_random_data(h_x, B, V);

    float* d_x = nullptr;
    float* d_out_val = nullptr;
    int* d_out_idx = nullptr;

    CHECK_CUDA(cudaMalloc(
        reinterpret_cast<void**>(&d_x),
        static_cast<size_t>(B) * V * sizeof(float)
    ));

    CHECK_CUDA(cudaMalloc(
        reinterpret_cast<void**>(&d_out_val),
        static_cast<size_t>(B) * K * sizeof(float)
    ));

    CHECK_CUDA(cudaMalloc(
        reinterpret_cast<void**>(&d_out_idx),
        static_cast<size_t>(B) * K * sizeof(int)
    ));

    CHECK_CUDA(cudaMemcpy(
        d_x,
        h_x.data(),
        static_cast<size_t>(B) * V * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    launcher(d_x, d_out_val, d_out_idx, B, V);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(
        h_out_val.data(),
        d_out_val,
        static_cast<size_t>(B) * K * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    CHECK_CUDA(cudaMemcpy(
        h_out_idx.data(),
        d_out_idx,
        static_cast<size_t>(B) * K * sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    cpu_topk(
        h_x,
        h_ref_val,
        h_ref_idx,
        B,
        V,
        K
    );

    const bool correct = check_topk_result(
        h_out_val,
        h_out_idx,
        h_ref_val,
        h_ref_idx,
        B,
        K
    );

    if (correct) {
        std::cout << name << " check passed!\n";
    } else {
        std::cout << name << " check failed!\n";
    }

    for (int b = 0; b < std::min(B, 4); ++b) {
        std::cout << "row " << b << ": ";

        for (int k = 0; k < K; ++k) {
            const int pos = b * K + k;

            std::cout << "top" << (k + 1)
                      << " = (" << h_out_val[pos]
                      << ", idx " << h_out_idx[pos] << ")";

            if (k + 1 < K) {
                std::cout << ", ";
            }
        }

        std::cout << "\n";
    }

    std::cout << "\n";

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out_val));
    CHECK_CUDA(cudaFree(d_out_idx));

    return correct;
}

// ======================================================
// Generic benchmark.
// ======================================================

void benchmark_topk(
    const std::string& name,
    int K,
    TopKLauncher launcher,
    int B,
    int V,
    int warmup = 10,
    int repeat = 100
) {
    std::cout << "==== Benchmark " << name
              << ": B = " << B
              << ", V = " << V
              << " ====\n";

    std::vector<float> h_x(B * V);
    fill_random_data(h_x, B, V);

    float* d_x = nullptr;
    float* d_out_val = nullptr;
    int* d_out_idx = nullptr;

    CHECK_CUDA(cudaMalloc(
        reinterpret_cast<void**>(&d_x),
        static_cast<size_t>(B) * V * sizeof(float)
    ));

    CHECK_CUDA(cudaMalloc(
        reinterpret_cast<void**>(&d_out_val),
        static_cast<size_t>(B) * K * sizeof(float)
    ));

    CHECK_CUDA(cudaMalloc(
        reinterpret_cast<void**>(&d_out_idx),
        static_cast<size_t>(B) * K * sizeof(int)
    ));

    CHECK_CUDA(cudaMemcpy(
        d_x,
        h_x.data(),
        static_cast<size_t>(B) * V * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    for (int i = 0; i < warmup; ++i) {
        launcher(d_x, d_out_val, d_out_idx, B, V);
    }

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;

    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));

    for (int i = 0; i < repeat; ++i) {
        launcher(d_x, d_out_val, d_out_idx, B, V);
    }

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    const float avg_ms = total_ms / repeat;

    const double bytes =
        static_cast<double>(B) * V * sizeof(float) +
        static_cast<double>(B) * K * sizeof(float) +
        static_cast<double>(B) * K * sizeof(int);

    const double gbps = bytes / avg_ms * 1e-6;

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

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    std::cout << "CUDA TOP-K Kernel Test\n";
    std::cout << "GPU: " << prop.name << "\n\n";

    bool all_passed = true;

    // TOP-1 correctness tests
    all_passed &= test_topk(
        "TOP-1", 1, top1_launcher, 4, 1024
    );

    all_passed &= test_topk(
        "TOP-1", 1, top1_launcher, 8, 32000
    );

    // TOP-2 correctness tests
    all_passed &= test_topk(
        "TOP-2", 2, top2_launcher, 4, 1024
    );

    all_passed &= test_topk(
        "TOP-2", 2, top2_launcher, 8, 32000
    );

    // TOP-4 correctness tests, including boundary cases.
    all_passed &= test_topk(
        "TOP-4", 4, top4_launcher, 1, 4
    );

    all_passed &= test_topk(
        "TOP-4", 4, top4_launcher, 1, 257
    );

    all_passed &= test_topk(
        "TOP-4", 4, top4_launcher, 4, 1024
    );

    all_passed &= test_topk(
        "TOP-4", 4, top4_launcher, 8, 32000
    );

    if (!all_passed) {
        std::cerr << "Correctness test failed. Benchmark skipped.\n";
        return EXIT_FAILURE;
    }

    // TOP-1 benchmark
    benchmark_topk("TOP-1", 1, top1_launcher, 1, 32000);
    benchmark_topk("TOP-1", 1, top1_launcher, 8, 32000);
    benchmark_topk("TOP-1", 1, top1_launcher, 32, 32000);
    benchmark_topk("TOP-1", 1, top1_launcher, 1, 50000);
    benchmark_topk("TOP-1", 1, top1_launcher, 1, 128000);

    // TOP-2 benchmark
    benchmark_topk("TOP-2", 2, top2_launcher, 1, 32000);
    benchmark_topk("TOP-2", 2, top2_launcher, 8, 32000);
    benchmark_topk("TOP-2", 2, top2_launcher, 32, 32000);
    benchmark_topk("TOP-2", 2, top2_launcher, 1, 50000);
    benchmark_topk("TOP-2", 2, top2_launcher, 1, 128000);

    // TOP-4 benchmark
    benchmark_topk("TOP-4", 4, top4_launcher, 1, 32000);
    benchmark_topk("TOP-4", 4, top4_launcher, 8, 32000);
    benchmark_topk("TOP-4", 4, top4_launcher, 32, 32000);
    benchmark_topk("TOP-4", 4, top4_launcher, 1, 50000);
    benchmark_topk("TOP-4", 4, top4_launcher, 1, 128000);

    return EXIT_SUCCESS;
}