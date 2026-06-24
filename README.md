# CUDA TOP-K Kernel

基于 CUDA 实现的行级（row-wise）固定小 K TOP-K 算子练习项目。

输入为 `float32` 矩阵 `x[B, V]`，每一行独立选出最大的 K 个值及其索引：

```text
out_val[B, K]
out_idx[B, K]
```

典型应用是 LLM 推理阶段的 logits 选择：对 `[batch_size, vocab_size]` 的 logits 按行执行 Top-K，为后续采样或候选筛选提供结果。

## 已实现

* `TOP-1`：每行最大值及其索引。
* `TOP-2`：每行前两个最大值及其索引。
* `TOP-4`：每行前四个最大值及其索引。
* CPU reference correctness check。
* CUDA Event benchmark。
* 稳定 tie-break：数值相等时，较小 index 优先。
* 覆盖 `V=4`、`257`、`1024`、`32000` 等边界与 LLM-like shape。

## 实现思路

每个 CUDA block 负责输入的一行。

1. 每个线程通过 grid-stride loop 扫描当前行的一部分元素。
2. 线程在寄存器中维护局部 Top-K 候选。
3. 所有线程将局部候选写入 shared memory。
4. 使用树形规约，持续合并两个局部 Top-K 列表。
5. thread 0 写出该行最终的 Top-K values 和 indices。

当前采用编译期模板固定 K：

```cpp
topk_fixed_kernel<1>
topk_fixed_kernel<2>
topk_fixed_kernel<4>
```

因此 K 在编译时可知，局部数组大小和小循环可被编译器展开。

## 项目结构

```text
topk_kernel/
├── main.cu          # CPU reference、正确性测试、benchmark
├── topk_kernel.cu   # CUDA TOP-1 / TOP-2 / TOP-4 kernel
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

已在 NVIDIA A40 上通过以下测试：

```text
TOP-1: B=4, V=1024
TOP-1: B=8, V=32000

TOP-2: B=4, V=1024
TOP-2: B=8, V=32000

TOP-4: B=1, V=4
TOP-4: B=1, V=257
TOP-4: B=4, V=1024
TOP-4: B=8, V=32000
```

GPU 输出与 CPU reference 的 values 和 indices 完全一致。

`V=257` 用于验证 `V` 不能被 256 threads 整除时的 grid-stride loop；`V=4, K=4` 用于验证最小边界情况。

## A40 Benchmark 结果

| Kernel |  B |      V | Avg Time (ms) | Effective Bandwidth (GB/s) |
| ------ | -: | -----: | ------------: | -------------------------: |
| TOP-1  |  1 |  32000 |      0.030126 |                       4.25 |
| TOP-1  |  8 |  32000 |      0.030167 |                      33.95 |
| TOP-1  | 32 |  32000 |      0.030177 |                     135.74 |
| TOP-1  |  1 |  50000 |      0.045046 |                       4.44 |
| TOP-1  |  1 | 128000 |      0.109517 |                       4.68 |
| TOP-2  |  1 |  32000 |      0.041544 |                       3.08 |
| TOP-2  |  8 |  32000 |      0.041544 |                      24.65 |
| TOP-2  | 32 |  32000 |      0.041533 |                      98.63 |
| TOP-2  |  1 |  50000 |      0.060631 |                       3.30 |
| TOP-2  |  1 | 128000 |      0.140687 |                       3.64 |
| TOP-4  |  1 |  32000 |      0.082360 |                       1.55 |
| TOP-4  |  8 |  32000 |      0.082729 |                      12.38 |
| TOP-4  | 32 |  32000 |      0.082913 |                      49.41 |
| TOP-4  |  1 |  50000 |      0.114688 |                       1.74 |
| TOP-4  |  1 | 128000 |      0.243354 |                       2.10 |

这里的 Effective Bandwidth 是按输入、输出字节数除以 kernel 时间计算得到的有效吞吐，并不等同于 A40 的实际显存峰值带宽。

随着 K 增大，线程局部候选维护、候选插入和 block 内合并的计算开销增加，因此 TOP-4 延迟明显高于 TOP-1。

## 后续计划

* 实现 TOP-8。
* 将固定 K 版本扩展为 `K <= 32` 的 small-K 通用实现。
* 为 TOP-1 增加 warp shuffle reduction 专用优化版本。
* 使用 CUB 或 PyTorch 作为性能 baseline。
* 使用 Nsight Compute 分析寄存器使用、occupancy、warp 效率和 memory throughput。
