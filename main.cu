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
// 仅用于 --tune 输出与调参记录。
// 实际 kernel 的 block 配置定义在 topk_kernel.cu。
// ======================================================

#ifndef TOPK_THREADS_PER_BLOCK
#define TOPK_THREADS_PER_BLOCK 256
#endif

#ifndef TOPK_TOP4_TOP8_WARP_THREADS
#define TOPK_TOP4_TOP8_WARP_THREADS 512
#endif

constexpr int kTuningWarpSize = 32;

constexpr int kTuningTemplateThreadsPerBlock =
    TOPK_THREADS_PER_BLOCK;

constexpr int kTuningTemplateWarpsPerBlock =
    kTuningTemplateThreadsPerBlock / kTuningWarpSize;

constexpr int kTuningTop4Top8WarpThreadsPerBlock =
    TOPK_TOP4_TOP8_WARP_THREADS;

constexpr int kTuningTop4Top8WarpWarpsPerBlock =
    kTuningTop4Top8WarpThreadsPerBlock /
    kTuningWarpSize;

void top1_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
);

void top1_warp_launcher(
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

void top2_warp_launcher(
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

void top4_warp_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
);

void top8_launcher(
    const float* d_x,
    float* d_out_val,
    int* d_out_idx,
    int B,
    int V
);

void top8_warp_launcher(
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
// CPU Reference：与 GPU 端保持完全一致的比较规则。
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
// 构造随机输入，并人为注入前 8 个确定的大值。
// 这样既覆盖随机数据，也能稳定验证 Top-K 排名。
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

    const int forced_count = std::min(8, V);

    for (int b = 0; b < B; ++b) {
        int selected[8] = {
            -1, -1, -1, -1,
            -1, -1, -1, -1
        };

        for (int k = 0; k < forced_count; ++k) {
            int idx = (b * 997 + k * 577 + 13) % V;

            // 保证注入位置互不重复。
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
            x[b * V + idx] = 1000.0f - 100.0f * k + b;
        }
    }
}

// ======================================================
// CPU Top-K Reference。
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
            insert_topk_cpu(x[b * V + i], i, vals, idxs);
        }

        for (int k = 0; k < K; ++k) {
            out_val[b * K + k] = vals[k];
            out_idx[b * K + k] = idxs[k];
        }
    }
}

// ======================================================
// 比较 GPU 输出与 CPU Reference。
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

                std::cout << "REF: value = " << ref_val[pos]
                          << ", index = " << ref_idx[pos] << "\n";
            }
        }
    }

    return correct;
}

// ======================================================
// 通用随机正确性测试。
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

    cpu_topk(h_x, h_ref_val, h_ref_idx, B, V, K);

    const bool correct = check_topk_result(
        h_out_val,
        h_out_idx,
        h_ref_val,
        h_ref_idx,
        B,
        K
    );

    std::cout << name
              << (correct ? " check passed!\n" : " check failed!\n");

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
// 显式指定输入与期望输出的测试。
// 用于验证相同 value 下较小 index 优先的 tie-break 规则。
// ======================================================

bool run_explicit_test(
    const std::string& name,
    const std::vector<float>& h_x,
    const std::vector<float>& h_ref_val,
    const std::vector<int>& h_ref_idx,
    int B,
    int V,
    int K,
    TopKLauncher launcher
) {
    std::cout << "==== Tie-Break Test " << name << " ====\n";

    std::vector<float> h_out_val(B * K);
    std::vector<int> h_out_idx(B * K);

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

    const bool correct = check_topk_result(
        h_out_val,
        h_out_idx,
        h_ref_val,
        h_ref_idx,
        B,
        K
    );

    std::cout << name
              << (correct ? " tie-break check passed!\n\n"
                          : " tie-break check failed!\n\n");

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out_val));
    CHECK_CUDA(cudaFree(d_out_idx));

    return correct;
}

// ======================================================
// TOP-2 tie-break 测试。
// ======================================================

bool test_top2_tie_break(
    const std::string& name,
    TopKLauncher launcher
) {
    constexpr int B = 2;
    constexpr int V = 1024;
    constexpr int K = 2;

    std::vector<float> h_x(B * V, -10.0f);

    // Row 0：两个 900，应该选择更小的 idx 9。
    h_x[0 * V + 7] = 1000.0f;
    h_x[0 * V + 9] = 900.0f;
    h_x[0 * V + 800] = 900.0f;

    // Row 1：两个 666，应该选择更小的 idx 5。
    h_x[1 * V + 3] = 777.0f;
    h_x[1 * V + 5] = 666.0f;
    h_x[1 * V + 700] = 666.0f;

    const std::vector<float> h_ref_val = {
        1000.0f, 900.0f,
        777.0f, 666.0f
    };

    const std::vector<int> h_ref_idx = {
        7, 9,
        3, 5
    };

    return run_explicit_test(
        name,
        h_x,
        h_ref_val,
        h_ref_idx,
        B,
        V,
        K,
        launcher
    );
}

// ======================================================
// TOP-4 tie-break 测试。
// ======================================================

bool test_top4_tie_break(
    const std::string& name,
    TopKLauncher launcher
) {
    constexpr int B = 1;
    constexpr int V = 1024;
    constexpr int K = 4;

    std::vector<float> h_x(B * V, -10.0f);

    h_x[7] = 1000.0f;
    h_x[511] = 1000.0f;

    h_x[9] = 900.0f;
    h_x[800] = 900.0f;

    h_x[11] = 800.0f;
    h_x[700] = 800.0f;

    const std::vector<float> h_ref_val = {
        1000.0f,
        1000.0f,
        900.0f,
        900.0f
    };

    const std::vector<int> h_ref_idx = {
        7,
        511,
        9,
        800
    };

    return run_explicit_test(
        name,
        h_x,
        h_ref_val,
        h_ref_idx,
        B,
        V,
        K,
        launcher
    );
}

// ======================================================
// TOP-8 tie-break 测试。
// ======================================================

bool test_top8_tie_break(
    const std::string& name,
    TopKLauncher launcher
) {
    constexpr int B = 1;
    constexpr int V = 1024;
    constexpr int K = 8;

    std::vector<float> h_x(B * V, -10.0f);

    h_x[7] = 1000.0f;
    h_x[511] = 1000.0f;

    h_x[9] = 900.0f;
    h_x[800] = 900.0f;

    h_x[11] = 800.0f;
    h_x[700] = 800.0f;

    h_x[13] = 700.0f;
    h_x[600] = 700.0f;

    const std::vector<float> h_ref_val = {
        1000.0f,
        1000.0f,
        900.0f,
        900.0f,
        800.0f,
        800.0f,
        700.0f,
        700.0f
    };

    const std::vector<int> h_ref_idx = {
        7,
        511,
        9,
        800,
        11,
        700,
        13,
        600
    };

    return run_explicit_test(
        name,
        h_x,
        h_ref_val,
        h_ref_idx,
        B,
        V,
        K,
        launcher
    );
}

// ======================================================
// CUDA Event Benchmark。
// ======================================================

float benchmark_topk(
    const std::string& name,
    int K,
    TopKLauncher launcher,
    int B,
    int V,
    int warmup = 10,
    int repeat = 10000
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

    // 预热，排除首次启动、缓存预热等干扰。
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

    // 有效吞吐量：输入读取 + 输出写回除以 kernel 时间。
    // 该指标不等于真实 DRAM 带宽利用率。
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

    return avg_ms;
}

void benchmark_top1_compare(int B, int V) {
    const float template_ms = benchmark_topk(
        "TOP-1 Template", 1, top1_launcher, B, V
    );

    const float warp_ms = benchmark_topk(
        "TOP-1 Warp", 1, top1_warp_launcher, B, V
    );

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "TOP-1 Warp speedup: "
              << template_ms / warp_ms
              << "x\n\n";
}

void benchmark_top2_compare(int B, int V) {
    const float template_ms = benchmark_topk(
        "TOP-2 Template", 2, top2_launcher, B, V
    );

    const float warp_ms = benchmark_topk(
        "TOP-2 Warp", 2, top2_warp_launcher, B, V
    );

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "TOP-2 Warp speedup: "
              << template_ms / warp_ms
              << "x\n\n";
}

void benchmark_top4_compare(int B, int V) {
    const float template_ms = benchmark_topk(
        "TOP-4 Template", 4, top4_launcher, B, V
    );

    const float warp_ms = benchmark_topk(
        "TOP-4 Warp", 4, top4_warp_launcher, B, V
    );

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "TOP-4 Warp speedup: "
              << template_ms / warp_ms
              << "x\n\n";
}

void benchmark_top8_compare(int B, int V) {
    const float template_ms = benchmark_topk(
        "TOP-8 Template", 8, top8_launcher, B, V
    );

    const float warp_ms = benchmark_topk(
        "TOP-8 Warp", 8, top8_warp_launcher, B, V
    );

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "TOP-8 Warp speedup: "
              << template_ms / warp_ms
              << "x\n\n";
}

// ======================================================
// Block Size Tuning。
// 可对 Template 与 TOP-4/TOP-8 Warp 分别指定 block size。
// ======================================================

int run_block_size_tuning() {
    struct TuningShape {
        int B;
        int V;
    };

    constexpr TuningShape shapes[] = {
        {1, 32000},
        {8, 32000},
        {32, 32000},
        {1, 50000},
        {1, 128000},
    };

    std::cout << "========================================\n";
    std::cout << "Block Size Tuning\n";
    std::cout << "Template threads/block: "
              << kTuningTemplateThreadsPerBlock << "\n";
    std::cout << "Template warps/block: "
              << kTuningTemplateWarpsPerBlock << "\n";
    std::cout << "TOP-4/8 Warp threads/block: "
              << kTuningTop4Top8WarpThreadsPerBlock << "\n";
    std::cout << "TOP-4/8 Warp warps/block: "
              << kTuningTop4Top8WarpWarpsPerBlock << "\n";
    std::cout << "repeat: 10000\n";
    std::cout << "========================================\n\n";

    bool all_passed = true;

    // 边界：多数线程没有元素时，invalid placeholder 是否正常规约。
    all_passed &= test_topk(
        "TOP-4 Template Edge", 4, top4_launcher, 1, 4
    );

    all_passed &= test_topk(
        "TOP-4 Warp Edge", 4, top4_warp_launcher, 1, 4
    );

    all_passed &= test_topk(
        "TOP-8 Template Edge", 8, top8_launcher, 1, 8
    );

    all_passed &= test_topk(
        "TOP-8 Warp Edge", 8, top8_warp_launcher, 1, 8
    );

    all_passed &= test_top4_tie_break(
        "TOP-4 Warp Tuning", top4_warp_launcher
    );

    all_passed &= test_top8_tie_break(
        "TOP-8 Warp Tuning", top8_warp_launcher
    );

    for (const auto& shape : shapes) {
        all_passed &= test_topk(
            "TOP-4 Template Tuning",
            4,
            top4_launcher,
            shape.B,
            shape.V
        );

        all_passed &= test_topk(
            "TOP-4 Warp Tuning",
            4,
            top4_warp_launcher,
            shape.B,
            shape.V
        );

        all_passed &= test_topk(
            "TOP-8 Template Tuning",
            8,
            top8_launcher,
            shape.B,
            shape.V
        );

        all_passed &= test_topk(
            "TOP-8 Warp Tuning",
            8,
            top8_warp_launcher,
            shape.B,
            shape.V
        );
    }

    if (!all_passed) {
        std::cerr
            << "Tuning correctness test failed. Benchmark skipped.\n";
        return EXIT_FAILURE;
    }

    std::cout << "========================================\n";
    std::cout << "Benchmark Results\n";
    std::cout << "========================================\n\n";

    for (const auto& shape : shapes) {
        std::cout << "---------- Shape: B = "
                  << shape.B
                  << ", V = "
                  << shape.V
                  << " ----------\n\n";

        const float top4_template_ms = benchmark_topk(
            "TOP-4 Template Tuning",
            4,
            top4_launcher,
            shape.B,
            shape.V
        );

        const float top4_warp_ms = benchmark_topk(
            "TOP-4 Warp Tuning",
            4,
            top4_warp_launcher,
            shape.B,
            shape.V
        );

        const float top8_template_ms = benchmark_topk(
            "TOP-8 Template Tuning",
            8,
            top8_launcher,
            shape.B,
            shape.V
        );

        const float top8_warp_ms = benchmark_topk(
            "TOP-8 Warp Tuning",
            8,
            top8_warp_launcher,
            shape.B,
            shape.V
        );

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "TUNING_RESULT"
                  << " template_threads="
                  << kTuningTemplateThreadsPerBlock
                  << " warp_threads="
                  << kTuningTop4Top8WarpThreadsPerBlock
                  << " B=" << shape.B
                  << " V=" << shape.V
                  << " top4_template_ms=" << top4_template_ms
                  << " top4_warp_ms=" << top4_warp_ms
                  << " top4_speedup="
                  << top4_template_ms / top4_warp_ms
                  << " top8_template_ms=" << top8_template_ms
                  << " top8_warp_ms=" << top8_warp_ms
                  << " top8_speedup="
                  << top8_template_ms / top8_warp_ms
                  << "\n\n";
    }

    return EXIT_SUCCESS;
}

int main(int argc, char** argv) {
    CHECK_CUDA(cudaSetDevice(0));

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    std::cout << "CUDA TOP-K Kernel Test\n";
    std::cout << "GPU: " << prop.name << "\n\n";

    // --tune 仅运行 TOP-4/TOP-8 的 block size tuning。
    if (argc == 2 && std::string(argv[1]) == "--tune") {
        return run_block_size_tuning();
    }

    if (argc != 1) {
        std::cerr << "Usage:\n";
        std::cerr << "  ./topk_test\n";
        std::cerr << "  ./topk_test --tune\n";
        return EXIT_FAILURE;
    }

    bool all_passed = true;

    all_passed &= test_topk(
        "TOP-1 Template", 1, top1_launcher, 4, 1024
    );

    all_passed &= test_topk(
        "TOP-1 Warp", 1, top1_warp_launcher, 8, 32000
    );

    all_passed &= test_topk(
        "TOP-2 Template", 2, top2_launcher, 4, 1024
    );

    all_passed &= test_topk(
        "TOP-2 Warp", 2, top2_warp_launcher, 1, 2
    );

    all_passed &= test_topk(
        "TOP-2 Warp", 2, top2_warp_launcher, 1, 257
    );

    all_passed &= test_topk(
        "TOP-2 Warp", 2, top2_warp_launcher, 8, 32000
    );

    all_passed &= test_top2_tie_break(
        "TOP-2 Template", top2_launcher
    );

    all_passed &= test_top2_tie_break(
        "TOP-2 Warp", top2_warp_launcher
    );

    all_passed &= test_topk(
        "TOP-4 Template", 4, top4_launcher, 1, 4
    );

    all_passed &= test_topk(
        "TOP-4 Template", 4, top4_launcher, 1, 257
    );

    all_passed &= test_topk(
        "TOP-4 Warp", 4, top4_warp_launcher, 1, 4
    );

    all_passed &= test_topk(
        "TOP-4 Warp", 4, top4_warp_launcher, 1, 257
    );

    all_passed &= test_topk(
        "TOP-4 Warp", 4, top4_warp_launcher, 8, 32000
    );

    all_passed &= test_top4_tie_break(
        "TOP-4 Template", top4_launcher
    );

    all_passed &= test_top4_tie_break(
        "TOP-4 Warp", top4_warp_launcher
    );

    all_passed &= test_topk(
        "TOP-8 Template", 8, top8_launcher, 1, 8
    );

    all_passed &= test_topk(
        "TOP-8 Template", 8, top8_launcher, 1, 257
    );

    all_passed &= test_topk(
        "TOP-8 Warp", 8, top8_warp_launcher, 1, 8
    );

    all_passed &= test_topk(
        "TOP-8 Warp", 8, top8_warp_launcher, 1, 257
    );

    all_passed &= test_topk(
        "TOP-8 Warp", 8, top8_warp_launcher, 8, 32000
    );

    all_passed &= test_top8_tie_break(
        "TOP-8 Template", top8_launcher
    );

    all_passed &= test_top8_tie_break(
        "TOP-8 Warp", top8_warp_launcher
    );

    if (!all_passed) {
        std::cerr << "Correctness test failed. Benchmark skipped.\n";
        return EXIT_FAILURE;
    }

    benchmark_top1_compare(1, 32000);
    benchmark_top1_compare(8, 32000);
    benchmark_top1_compare(32, 32000);
    benchmark_top1_compare(1, 50000);
    benchmark_top1_compare(1, 128000);

    benchmark_top2_compare(1, 32000);
    benchmark_top2_compare(8, 32000);
    benchmark_top2_compare(32, 32000);
    benchmark_top2_compare(1, 50000);
    benchmark_top2_compare(1, 128000);

    benchmark_top4_compare(1, 32000);
    benchmark_top4_compare(8, 32000);
    benchmark_top4_compare(32, 32000);
    benchmark_top4_compare(1, 50000);
    benchmark_top4_compare(1, 128000);

    benchmark_top8_compare(1, 32000);
    benchmark_top8_compare(8, 32000);
    benchmark_top8_compare(32, 32000);
    benchmark_top8_compare(1, 50000);
    benchmark_top8_compare(1, 128000);

    return EXIT_SUCCESS;
}