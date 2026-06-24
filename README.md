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

典型应用是 LLM 推理中的 logits Top-K：对 `[batch_size, vocab_size]` 按行选取候选 token，供后续采样或筛选使用。

## 已实现

* 固定小 K 模板版本：`TOP-1`、`TOP-2`、`TOP-4`、`TOP-8`
* Warp 专用优化：`TOP-1 Warp`、`TOP-2 Warp`
* CPU reference correctness check
* CUDA Event benchmark
* 稳定 tie-break：value 相等时，较小 index 优先
* 边界测试：`V=2`、`V=4`、`V=8`、`V=257`
* LLM-like shape：`V=32000`、`V=50000`、`V=128000`

## 项目结构

```text
topk_kernel/
├── main.cu          # CPU reference、正确性测试、benchmark
├── topk_kernel.cu   # CUDA kernels 与 launchers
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

## Fixed Small-K 模板实现

每个 block 处理输入矩阵的一行。

1. 每个线程通过 grid-stride loop 扫描当前行的一部分元素。
2. 每个线程在寄存器中维护局部 Top-K。
3. 局部候选写入 shared memory。
4. block 内进行树形规约，持续合并两个局部 Top-K 列表。
5. thread 0 写出该行最终结果。

模板在编译期实例化：

```cpp
topk_fixed_kernel<1>
topk_fixed_kernel<2>
topk_fixed_kernel<4>
topk_fixed_kernel<8>
```

K 在编译期已知，因此局部数组大小和小循环可以被编译器展开。

## Warp TOP-1 / TOP-2 优化

Warp 版本固定使用 `256 threads/block`，即每个 block 包含 8 个 warp。

规约分为两阶段：

1. 每个线程先得到自己的局部 Top-1 或 Top-2。
2. 每个 warp 使用 `__shfl_down_sync` 完成 warp 内规约。
3. 每个 warp 的 lane 0 将结果写入 shared memory。
4. warp 0 对 8 个 warp 的结果完成最终规约。

相比模板版本，Warp 版本避免了 256 线程的 shared-memory tree reduction，仅需要保存 8 个 warp 的局部结果，并减少 block-wide synchronization。

对于 TOP-2，每个 lane 维护：

```text
[top1_value, top1_index]
[top2_value, top2_index]
```

每轮 shuffle 取到配对 lane 的两个候选，再通过两次 `insert_top2` 合并四个候选，保留新的 Top-2。

## 正确性测试

已在 NVIDIA A40 上通过：

```text
TOP-1 Template: B=4, V=1024
TOP-1 Warp:     B=8, V=32000

TOP-2 Template: B=4, V=1024
TOP-2 Template: B=8, V=32000
TOP-2 Warp:     B=1, V=2
TOP-2 Warp:     B=1, V=257
TOP-2 Warp:     B=8, V=32000
TOP-2 Tie-Break: Template / Warp

TOP-4: B=1, V=4
TOP-4: B=1, V=257
TOP-4: B=8, V=32000

TOP-8: B=1, V=8
TOP-8: B=1, V=257
TOP-8: B=8, V=32000
```

GPU 输出的 values 与 indices 均与 CPU reference 完全一致。

## A40 Benchmark

### TOP-1 Template vs Warp

|  B |      V | Template (ms) | Warp (ms) | Speedup |
| -: | -----: | ------------: | --------: | ------: |
|  1 |  32000 |      0.030116 |  0.029614 |  1.017x |
|  8 |  32000 |      0.030116 |  0.029635 |  1.016x |
| 32 |  32000 |      0.030126 |  0.029635 |  1.017x |
|  1 |  50000 |      0.045046 |  0.044513 |  1.012x |
|  1 | 128000 |      0.109455 |  0.108933 |  1.005x |

### TOP-2 Template vs Warp

|  B |      V | Template (ms) | Warp (ms) | Speedup |
| -: | -----: | ------------: | --------: | ------: |
|  1 |  32000 |      0.041452 |  0.036874 |  1.124x |
|  8 |  32000 |      0.041472 |  0.036864 |  1.125x |
| 32 |  32000 |      0.041421 |  0.036864 |  1.124x |
|  1 |  50000 |      0.060570 |  0.054815 |  1.105x |
|  1 | 128000 |      0.140575 |  0.132250 |  1.063x |

TOP-2 Warp 在 A40 上获得约 `6.3% ~ 12.5%` 加速。随着 V 增大，扫描输入和局部候选维护的占比提高，因此规约优化的相对收益下降。

### Fixed Small-K Baseline

| Kernel |  B |      V | Avg Time (ms) |
| ------ | -: | -----: | ------------: |
| TOP-4  |  1 |  32000 |      0.082186 |
| TOP-4  |  8 |  32000 |      0.082319 |
| TOP-4  | 32 |  32000 |      0.082319 |
| TOP-4  |  1 |  50000 |      0.113746 |
| TOP-4  |  1 | 128000 |      0.241408 |
| TOP-8  |  1 |  32000 |      0.173404 |
| TOP-8  |  8 |  32000 |      0.174787 |
| TOP-8  | 32 |  32000 |      0.175421 |
| TOP-8  |  1 |  50000 |      0.239278 |
| TOP-8  |  1 | 128000 |      0.499661 |

## 当前限制

* 仅支持编译期固定的 small K。
* 当前测试和实现要求 `K <= V`。
* NaN 的排序语义未专门定义。
* `TOP-4`、`TOP-8` 仍使用通用 shared-memory tree reduction，尚未实现 Warp 专用版本。

## 后续计划

* 探索 Warp-optimized TOP-4。
* 实现 `K <= 32` 的通用 small-K 接口。
* 增加 PyTorch / CUB baseline。
* 使用 Nsight Compute 分析寄存器压力、occupancy、warp 效率与 memory throughput。
