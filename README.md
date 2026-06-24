# CUDA TOP-K Kernel

基于 CUDA 实现的行级固定小 K Top-K 算子练习项目。

输入为 `float32` 矩阵：

```text
x[B, V]

每一行独立选出最大的 K 个 value 及其 index：

out_val[B, K]
out_idx[B, K]

典型应用是 LLM 推理阶段的 logits Top-K：对 [batch_size, vocab_size] 按行筛选候选 token，供后续采样或候选过滤使用。

已实现功能
固定小 K 模板实现：TOP-1、TOP-2、TOP-4、TOP-8
Warp 专用优化：TOP-1 Warp、TOP-2 Warp、TOP-4 Warp
CPU reference correctness check
CUDA Event benchmark
稳定 tie-break：value 相同时，较小 index 优先
边界测试：V=2、V=4、V=8、V=257
LLM-like shape：V=32000、V=50000、V=128000
项目结构
topk_kernel/
├── main.cu          # CPU reference、correctness test、benchmark
├── topk_kernel.cu   # CUDA kernels 与 launchers
├── README.md
└── .gitignore
编译与运行

NVIDIA A40：

nvcc -O3 -std=c++17 -arch=sm_86 main.cu topk_kernel.cu -o topk_test
./topk_test

RTX 4090：

nvcc -O3 -std=c++17 -arch=sm_89 main.cu topk_kernel.cu -o topk_test
./topk_test
Fixed Small-K 模板实现

每个 CUDA block 处理输入矩阵的一行：

每个线程通过 grid-stride loop 扫描当前行的一部分元素。
每个线程在寄存器中维护局部 Top-K。
线程局部结果写入 shared memory。
block 内通过树形规约持续合并两个局部 Top-K 列表。
thread 0 输出该行最终的 values 与 indices。

模板在编译期实例化：

topk_fixed_kernel<1>
topk_fixed_kernel<2>
topk_fixed_kernel<4>
topk_fixed_kernel<8>

K 在编译期已知，因此局部数组和小循环可被编译器展开。

Warp 专用优化

Warp 版本固定使用 256 threads/block，即每个 block 有 8 个 warp。

规约分为两阶段：

每个线程扫描自己的数据并维护局部 Top-K。
每个 warp 使用 __shfl_down_sync 完成 warp 内规约。
每个 warp 的 lane 0 将 Warp Top-K 写入 shared memory。
warp 0 合并 8 个 Warp Top-K，得到 block 对应行的最终结果。

相比模板版，Warp 版本避免了 256 线程的 shared-memory tree reduction。

以 TOP-4 为例：

模板版：
256 threads × 4 candidates
→ shared-memory tree reduction
→ 7 次 block-wide __syncthreads()

Warp 版：
8 warps 各自产生 Warp Top-4
→ shared memory 仅保留 8 × 4 candidates
→ warp 0 完成最终合并
→ 仅 1 次 block-wide __syncthreads()

TOP-4 模板版初始 shared-memory 候选暂存量：

256 × 4 × (float + int) = 8192 bytes

TOP-4 Warp 版跨 warp 只需要：

8 × 4 × (float + int) = 256 bytes
正确性验证

已在 NVIDIA A40 上通过：

TOP-1 Template: B=4, V=1024
TOP-1 Warp:     B=8, V=32000

TOP-2 Template: B=4, V=1024
TOP-2 Warp:     B=1, V=2
TOP-2 Warp:     B=1, V=257
TOP-2 Warp:     B=8, V=32000
TOP-2 Tie-Break: Template / Warp

TOP-4 Template: B=1, V=4
TOP-4 Template: B=1, V=257
TOP-4 Warp:     B=1, V=4
TOP-4 Warp:     B=1, V=257
TOP-4 Warp:     B=8, V=32000
TOP-4 Tie-Break: Template / Warp

TOP-8: B=1, V=8
TOP-8: B=1, V=257
TOP-8: B=8, V=32000

GPU 输出的 values 与 indices 均与 CPU reference 一致。

Benchmark Protocol
GPU：NVIDIA A40
编译参数：-O3 -std=c++17 -arch=sm_86
warm-up：10 次
timed iterations：10,000 次
计时方式：CUDA Events

文中的 approx bandwidth 是按输入和输出数据量除以 kernel 时间得到的有效吞吐量，不代表实际 DRAM 带宽利用率。

A40 Benchmark
TOP-1 Template vs Warp
B	V	Template (ms)	Warp (ms)	Speedup
1	32000	0.030030	0.029428	1.020x
8	32000	0.029935	0.029438	1.017x
32	32000	0.029928	0.029422	1.017x
1	50000	0.044780	0.044263	1.012x
1	128000	0.108807	0.108267	1.005x
TOP-2 Template vs Warp
B	V	Template (ms)	Warp (ms)	Speedup
1	32000	0.041157	0.036609	1.124x
8	32000	0.041206	0.036623	1.125x
32	32000	0.041164	0.036628	1.124x
1	50000	0.060136	0.054452	1.104x
1	128000	0.139613	0.131364	1.063x
TOP-4 Template vs Warp
B	V	Template (ms)	Warp (ms)	Speedup
1	32000	0.081907	0.059637	1.373x
8	32000	0.082246	0.059723	1.377x
32	32000	0.082353	0.059692	1.380x
1	50000	0.113811	0.087090	1.307x
1	128000	0.241446	0.204718	1.179x
TOP-8 Fixed-K Baseline
B	V	Avg Time (ms)
1	32000	0.173388
8	32000	0.174616
32	32000	0.175565
1	50000	0.239170
1	128000	0.499571
结果分析

Warp 优化收益随 K 增大而变明显：

TOP-1 Warp：约 1.00x ~ 1.02x
TOP-2 Warp：约 1.06x ~ 1.12x
TOP-4 Warp：约 1.18x ~ 1.38x

TOP-1 的 block 规约开销较轻，因此 Warp 化收益有限。

TOP-2 和 TOP-4 中，模板版需要反复通过 shared memory 合并多个候选列表；Warp 版本将大部分规约移入 warp shuffle，显著减少 shared-memory 读写和 block-wide synchronization。

当 V 从 32000 提高到 128000 时，输入扫描和线程局部 Top-K 维护逐渐成为主要成本，因此 Warp 规约优化的相对收益下降。

当前限制
仅支持编译期固定的 small K。
当前实现要求 K <= V。
NaN 的排序语义未单独定义。
TOP-8 暂未实现 Warp 专用优化。
benchmark 未与 PyTorch 或 CUB Top-K 进行端到端对比。
后续计划
实现 Warp-optimized TOP-8。
研究 bitonic merge 或 register-level sorting network。
支持 K <= 32 的通用 small-K 接口。
增加 PyTorch / CUB baseline。
使用 Nsight Compute 分析寄存器压力、occupancy、warp stall 与 shared-memory 指令。
