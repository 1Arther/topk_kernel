# CUDA TOP-K Kernel

基于 CUDA 实现行级（row-wise）TOP-K 算子的练习项目。当前实现了 `TOP-1` 和 `TOP-2`，输入数据形状为 `[B, V]`，每一行独立返回最大的 K 个值及对应下标。

该项目面向 LLM 推理中的 logits 选择场景：给定 `[batch_size, vocab_size]` 的 logits，在每一行中选取最大的若干候选 token。

## 已实现功能

* `TOP-1`：返回每行最大值及其索引。
* `TOP-2`：返回每行前两个最大值及其索引。
* CPU reference，用于正确性校验。
* CUDA Event benchmark，用于测量 kernel 平均执行时间。
* 支持接近 LLM logits 的测试规模，如 `V=32000`、`50000`、`128000`。

## 实现思路

每个 CUDA block 负责输入矩阵的一行。

1. 每个线程采用 grid-stride loop 扫描该行的一部分数据。
2. 在线程寄存器中维护局部 `TOP-1` 或 `TOP-2` 候选。
3. 将每个线程的局部候选写入 shared memory。
4. 使用树形规约，在 block 内逐步合并候选。
5. thread 0 写出该行的最终结果。

对于 `TOP-1`，本质上是带索引的 max reduction。

对于 `TOP-2`，每个线程维护两个有序候选；规约阶段将两个线程的局部 top-2 合并为新的 top-2，避免对整行执行完整排序。

## 项目结构

```text
topk_kernel/
├── main.cu          # CPU reference、正确性校验与 benchmark
├── topk_kernel.cu   # TOP-1 / TOP-2 CUDA kernel 与 launcher
└── README.md
```

## 编译与运行

A40：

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

已通过以下测试：

```text
TOP-1: B=4, V=1024
TOP-1: B=8, V=32000

TOP-2: B=4, V=1024
TOP-2: B=8, V=32000
```

GPU 输出与 CPU reference 的最大值及索引完全一致。

## Benchmark 结果

在 A40 编译目标（`sm_86`）下，测试结果如下。

| Kernel |  B |      V | Avg Time (ms) | Approx. Bandwidth (GB/s) |
| ------ | -: | -----: | ------------: | -----------------------: |
| TOP-1  |  1 |  32000 |      0.024330 |                     5.26 |
| TOP-1  |  8 |  32000 |      0.024351 |                    42.05 |
| TOP-1  | 32 |  32000 |      0.024371 |                   168.08 |
| TOP-1  |  1 |  50000 |      0.036618 |                     5.46 |
| TOP-1  |  1 | 128000 |      0.089559 |                     5.72 |
| TOP-2  |  1 |  32000 |      0.028908 |                     4.43 |
| TOP-2  |  8 |  32000 |      0.028959 |                    35.37 |
| TOP-2  | 32 |  32000 |      0.028959 |                   141.46 |
| TOP-2  |  1 |  50000 |      0.043028 |                     4.65 |
| TOP-2  |  1 | 128000 |      0.104366 |                     4.91 |

`B=1` 时仅启动一个 block，GPU 并行度不足，因此带宽数据主要反映 kernel launch 和单 block 执行开销。随着 batch 增大，多个 block 并发执行，吞吐得到提升。

## 后续计划

* 实现固定小 K 的 `TOP-4`、`TOP-8`。
* 实现限制 `K <= 32` 的通用 small-K TOP-K。
* 使用 warp shuffle 优化 TOP-1 规约，减少 shared memory 与同步开销。
* 增加 PyTorch 或 CUB baseline。
* 使用 Nsight Compute 分析 occupancy、memory throughput 和 warp 效率。
