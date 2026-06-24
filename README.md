# CUDA Fixed Small-K Top-K Kernel

基于 C++ / CUDA 实现的固定小 K 行级 Top-K 算子，支持 `TOP-1 / TOP-2 / TOP-4 / TOP-8`，面向 LLM 推理中 logits 候选筛选等场景。

输入矩阵：

```text
x[B, V]
```

输出每一行前 K 个最大值及其索引：

```text
out_val[B, K]
out_idx[B, K]
```

---

## 特性

* 支持固定小 K：`1 / 2 / 4 / 8`
* 支持 Template baseline 与 Warp 优化版本
* 稳定排序语义：

  1. value 更大者优先
  2. value 相同时，index 更小者优先
* 覆盖边界输入：

  * `V = K`
  * `V = 257`，不能整除 block size
  * `V = 32000 / 50000 / 128000`
* 内置 CPU Reference、随机正确性测试、tie-break 测试
* 使用 CUDA Event 进行 kernel 级 benchmark
* 对 TOP-4 / TOP-8 完成 block size tuning

---

## 项目结构

```text
topk_kernel/
├── main.cu          # CPU Reference、正确性测试、benchmark、tuning
├── topk_kernel.cu   # CUDA kernel 与 launcher
├── README.md
└── .gitignore
```

---

## 编译与运行

### NVIDIA A40

```bash
nvcc -O3 -std=c++17 -arch=sm_86 main.cu topk_kernel.cu -o topk_test
./topk_test
```

### RTX 4090

```bash
nvcc -O3 -std=c++17 -arch=sm_89 main.cu topk_kernel.cu -o topk_test
./topk_test
```

---

## 算法设计

每个 CUDA block 处理输入矩阵中的一行。

### Template baseline

1. 每个线程通过 grid-stride loop 扫描当前行的一部分元素。
2. 每个线程在寄存器中维护局部 Top-K。
3. 所有线程把局部结果写入 shared memory。
4. 使用 block 内树形规约，持续合并两组有序 Top-K。
5. thread 0 写出最终结果。

Template 版本使用动态 shared memory，主要用于提供结构清晰的 baseline。

### Warp 优化版本

Warp 版本将大部分规约放在寄存器和 shuffle 指令中完成：

1. 每个线程维护局部 Top-K。
2. 每个 warp 用 `__shfl_down_sync` 完成 warp 内规约。
3. 每个 warp 的 lane 0 将 Warp Top-K 写入 shared memory。
4. warp 0 读取各 warp 的局部结果，完成最终规约。
5. lane 0 写出最终 Top-K。

相比 Template 版本，Warp 方案显著减少 shared-memory 读写和 block-wide synchronization。

TOP-8 使用显式的两个有序列表归并：

```text
Warp A Top-8 + Warp B Top-8
            ↓
      merge 后取全局 Top-8
```

这样能保证 value 相同情况下 index 更小者优先。

---

## 生产配置

经过 block-size tuning 后，最终配置如下：

| 算子                    | threads/block |
| --------------------- | ------------: |
| TOP-1 Template / Warp |           256 |
| TOP-2 Template / Warp |           256 |
| TOP-4 Template        |           256 |
| TOP-8 Template        |           256 |
| TOP-4 Warp            |           512 |
| TOP-8 Warp            |           512 |

对于 TOP-4 / TOP-8，512 threads/block 在测试的全部目标 shape 上都优于 256 threads/block。

---

## 正确性验证

已覆盖：

```text
TOP-1 / TOP-2 / TOP-4 / TOP-8
Template / Warp

V = K
V = 257
B = 8, V = 32000
Tie-break：相同 value 时选择较小 index
```

GPU 输出的 values 与 indices 均与 CPU Reference 一致。

---

## Benchmark 配置

* GPU：NVIDIA A40
* 编译参数：`-O3 -std=c++17 -arch=sm_86`
* warm-up：10 次
* timed iterations：10,000 次
* 计时方式：CUDA Events

`approx bandwidth` 为输入读取和输出写回除以 kernel 时间得到的有效吞吐量，不等价于真实 DRAM 带宽利用率。

---

## 最终性能结果

以下数据使用最终生产配置：

* Template baseline：256 threads/block
* TOP-1 / TOP-2 Warp：256 threads/block
* TOP-4 / TOP-8 Warp：512 threads/block

### TOP-1

|  B |      V | Template (ms) | Warp (ms) | Speedup |
| -: | -----: | ------------: | --------: | ------: |
|  1 |  32000 |      0.029906 |  0.029437 |  1.016x |
|  8 |  32000 |      0.029921 |  0.029461 |  1.016x |
| 32 |  32000 |      0.029922 |  0.029462 |  1.016x |
|  1 |  50000 |      0.044764 |  0.044298 |  1.011x |
|  1 | 128000 |      0.108792 |  0.108301 |  1.005x |

### TOP-2

|  B |      V | Template (ms) | Warp (ms) | Speedup |
| -: | -----: | ------------: | --------: | ------: |
|  1 |  32000 |      0.041151 |  0.036651 |  1.123x |
|  8 |  32000 |      0.041175 |  0.036674 |  1.123x |
| 32 |  32000 |      0.041144 |  0.036672 |  1.122x |
|  1 |  50000 |      0.060127 |  0.054475 |  1.104x |
|  1 | 128000 |      0.139604 |  0.131396 |  1.062x |

### TOP-4

|  B |      V | Template (ms) | Warp (ms) | Speedup |
| -: | -----: | ------------: | --------: | ------: |
|  1 |  32000 |      0.081906 |  0.041448 |  1.976x |
|  8 |  32000 |      0.082238 |  0.041658 |  1.974x |
| 32 |  32000 |      0.082389 |  0.041738 |  1.974x |
|  1 |  50000 |      0.113823 |  0.057775 |  1.970x |
|  1 | 128000 |      0.241448 |  0.127074 |  1.900x |

### TOP-8

|  B |      V | Template (ms) | Warp (ms) | Speedup |
| -: | -----: | ------------: | --------: | ------: |
|  1 |  32000 |      0.173395 |  0.077968 |  2.224x |
|  8 |  32000 |      0.174720 |  0.078205 |  2.234x |
| 32 |  32000 |      0.175565 |  0.083397 |  2.105x |
|  1 |  50000 |      0.239174 |  0.108871 |  2.197x |
|  1 | 128000 |      0.499598 |  0.229248 |  2.179x |

---

## Block Size Tuning

对 TOP-4 / TOP-8 Warp 在以下 shape 上比较了 `256` 和 `512` threads/block：

```text
B = 1, V = 32000
B = 8, V = 32000
B = 32, V = 32000
B = 1, V = 50000
B = 1, V = 128000
```

结论：

```text
TOP-4 Warp：512 threads/block 比 256 快约 30% ~ 38%
TOP-8 Warp：512 threads/block 比 256 快约 30% ~ 39%
```

原因是更大的 block 减少了每个线程需要扫描和维护的候选数量；对于 TOP-4 和 TOP-8，这部分局部维护开销较高，因此收益明显。

重新进行对照调参：

```bash
# 对照组：TOP-4 / TOP-8 Warp 使用 256 threads/block
nvcc -O3 -std=c++17 -arch=sm_86 \
  -DTOPK_THREADS_PER_BLOCK=256 \
  -DTOPK_TOP4_TOP8_WARP_THREADS=256 \
  main.cu topk_kernel.cu -o topk_tune_256

./topk_tune_256 --tune

# 调优组：TOP-4 / TOP-8 Warp 使用 512 threads/block
nvcc -O3 -std=c++17 -arch=sm_86 \
  -DTOPK_THREADS_PER_BLOCK=256 \
  -DTOPK_TOP4_TOP8_WARP_THREADS=512 \
  main.cu topk_kernel.cu -o topk_tune_512

./topk_tune_512 --tune
```

---

## 当前限制

* 仅支持编译期固定的小 K：`1 / 2 / 4 / 8`
* 当前假设 `K <= V`
* NaN 的排序语义未单独定义
* 暂未集成 PyTorch extension
* 暂未与 CUB / PyTorch `topk` 做端到端对比
* 未进行 Nsight Compute 的寄存器、occupancy、warp stall 深度分析

---

## 后续可选方向

该项目当前版本已完成。后续可作为独立优化分支继续：

* 使用 Nsight Compute 分析 register pressure、occupancy、shared-memory traffic
* 增加 CUB / PyTorch baseline
* 实现 TOP-16 / TOP-32 的 sorting network 或 bitonic merge
* 封装为 PyTorch CUDA extension
