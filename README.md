# CUDA TOP-K Kernel

基于 CUDA 实现的行级固定小 K TOP-K 算子练习项目。

输入为 `float32` 矩阵：

```text
x[B, V]
```

每一行独立选出最大的 K 个 value 及其 index：

```text
out_val[B, K]
out_idx[B, K]
```

典型场景是 LLM 推理阶段的 logits 处理：对 `[batch_size, vocab_size]` 的 logits 按行执行 Top-K，为后续采样或候选筛选提供结果。

## 已实现

* 固定小 K 模板版本：`TOP-1`、`TOP-2`、`TOP-4`、`TOP-8`
* `TOP-1 Warp` 专用优化版本
* CPU reference correctness check
* CUDA Event benchmark
* 稳定 tie-break：value 相同情况下，较小 index 优先
* 覆盖边界 shape：`V=4`、`V=8`、`V=257`
* 覆盖 LLM-like shape：`V=32000`、`V=50000`、`V=128000`

## 实现思路

每个 CUDA block 负责输入矩阵的一行：

1. 每个线程通过 grid-stride loop 扫描当前行的一部分元素。
2. 每个线程在寄存器中维护局部 Top-K 候选。
3. 将线程局部候选写入 shared memory。
4. 使用 block 内树形规约，持续合并两个局部 Top-K 列表。
5. thread 0 写出当前行的最终 Top-K values 和 indices。

固定小 K 模板版本在编译期实例化：

```cpp
topk_fixed_kernel<1>
topk_fixed_kernel<2>
topk_fixed_kernel<4>
topk_fixed_kernel<8>
```

K 在编译期确定，因此局部数组大小和小循环可被编译器展开。

## Warp TOP-1 优化

通用模板版 TOP-1 使用 shared memory 完成 256 线程的树形规约。

Warp 专用版本将规约拆为两阶段：

1. 每个 warp 内通过 `__shfl_down_sync` 完成 32 个线程的 Top-1 规约。
2. 每个 warp 的 lane 0 将结果写入 shared memory。
3. warp 0 再对 8 个 warp 的候选进行最终规约。

相比模板版，Warp 版本显著减少了 shared memory 访问和 `__syncthreads()` 次数。

## 项目结构

```text
topk_kernel/
├── main.cu          # CPU reference、正确性测试、benchmark
├── topk_kernel.cu   # CUDA kernel 与 launcher
├── README.md
└── .gitignore
```

## 编译与运行

NVIDIA A40：

```bash
nvcc -O3 -std=c++17 -arch=sm_86 main.cu topk_kernel.cu -o topk_test
./topk_test
```

RTX 4090：

```bash
nvcc -O3 -std=c++17 -arch=sm_89 main.cu topk_kernel.cu -o topk_test
./topk_test
```

## 正确性测试

已在 NVIDIA A40 上通过：

```text
TOP-1 Template: B=4, V=1024
TOP-1 Template: B=8, V=32000

TOP-1 Warp: B=4, V=1024
TOP-1 Warp: B=8, V=32000

TOP-2: B=4, V=1024
TOP-2: B=8, V=32000

TOP-4: B=1, V=4
TOP-4: B=1, V=257
TOP-4: B=8, V=32000

TOP-8: B=1, V=8
TOP-8: B=1, V=257
TOP-8: B=4, V=1024
TOP-8: B=8, V=32000
```

GPU 输出的 values 与 indices 均与 CPU reference 完全一致。

其中：

* `V=4, K=4` 和 `V=8, K=8` 验证最小边界。
* `V=257` 验证不能被 256 threads 整除时的 grid-stride loop。
* `V=32000` 模拟常见 LLM vocabulary size。

## A40 Benchmark

### TOP-1 Template vs TOP-1 Warp

|  B |      V | Template (ms) | Warp (ms) | Speedup |
| -: | -----: | ------------: | --------: | ------: |
|  1 |  32000 |      0.030157 |  0.026829 |  1.124x |
|  8 |  32000 |      0.030157 |  0.026900 |  1.121x |
| 32 |  32000 |      0.030136 |  0.026900 |  1.120x |
|  1 |  50000 |      0.045087 |  0.040581 |  1.111x |
|  1 | 128000 |      0.109466 |  0.099717 |  1.098x |

Warp Top-1 相比模板 Top-1 获得约 `9.8% ~ 12.4%` 加速。

### Fixed Small-K Baseline

| Kernel |  B |      V | Avg Time (ms) |
| ------ | -: | -----: | ------------: |
| TOP-2  |  1 |  32000 |      0.041472 |
| TOP-2  |  8 |  32000 |      0.041503 |
| TOP-2  | 32 |  32000 |      0.041482 |
| TOP-2  |  1 |  50000 |      0.060580 |
| TOP-2  |  1 | 128000 |      0.140595 |
| TOP-4  |  1 |  32000 |      0.082575 |
| TOP-4  |  8 |  32000 |      0.082862 |
| TOP-4  | 32 |  32000 |      0.083118 |
| TOP-4  |  1 |  50000 |      0.114575 |
| TOP-4  |  1 | 128000 |      0.241531 |
| TOP-8  |  1 |  32000 |      0.173353 |
| TOP-8  |  8 |  32000 |      0.174653 |
| TOP-8  | 32 |  32000 |      0.175493 |
| TOP-8  |  1 |  50000 |      0.239145 |
| TOP-8  |  1 | 128000 |      0.499610 |

随着 K 增大，寄存器局部候选维护、插入排序及 block 内候选合并的计算开销均增加，因此延迟明显上升。

## 后续计划

* 实现 Warp-optimized TOP-2。
* 探索 TOP-4 Warp 版本或 bitonic merge。
* 实现 `K <= 32` 的通用 small-K 接口。
* 增加 PyTorch / CUB baseline。
* 使用 Nsight Compute 分析 occupancy、寄存器压力、warp 效率与 memory throughput。
