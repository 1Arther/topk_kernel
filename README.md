# CUDA TOP-K Kernel

基于 CUDA 实现的行级固定小 K Top-K 算子。

输入为 `float32` 矩阵：

```text
x[B, V]

对每一行独立选出最大的 K 个元素及其索引：

out_val[B, K]
out_idx[B, K]

适用于 LLM 推理阶段的 logits Top-K 筛选、候选 token 过滤等场景。

功能
固定小 K 模板实现：TOP-1、TOP-2、TOP-4、TOP-8
Warp 专用优化：TOP-1 Warp、TOP-2 Warp、TOP-4 Warp、TOP-8 Warp
CPU Reference 正确性校验
稳定 tie-break：
value 更大者优先
value 相同时，index 更小者优先
CUDA Event benchmark
覆盖边界场景：
V = K
V 不能整除 block size，例如 V = 257
LLM-like vocabulary size：V = 32000 / 50000 / 128000
项目结构
topk_kernel/
├── main.cu          # CPU reference、正确性测试、benchmark
├── topk_kernel.cu   # CUDA kernel 与 launcher
├── README.md
└── .gitignore
编译与运行
NVIDIA A40
nvcc -O3 -std=c++17 -arch=sm_86 main.cu topk_kernel.cu -o topk_test
./topk_test
RTX 4090
nvcc -O3 -std=c++17 -arch=sm_89 main.cu topk_kernel.cu -o topk_test
./topk_test
实现思路
1. Fixed Small-K 模板实现

每个 block 处理输入矩阵的一行。

每个线程通过 grid-stride loop 扫描当前行的一部分数据。
每个线程在寄存器中维护局部 Top-K。
所有线程将局部结果写入 shared memory。
使用 block 内树形规约，不断合并两个有序 Top-K 列表。
thread 0 写出最终的 value 和 index。

模板在编译期实例化：

topk_fixed_kernel<1>
topk_fixed_kernel<2>
topk_fixed_kernel<4>
topk_fixed_kernel<8>

K 在编译期确定，局部数组和小循环能够被编译器展开。

2. Warp 专用优化

Warp 版本固定使用 256 threads/block，即每个 block 包含 8 个 warp。

执行流程：

每个线程在寄存器中维护局部 Top-K。
每个 warp 使用 __shfl_down_sync 完成 warp 内规约。
每个 warp 的 lane 0 将 Warp Top-K 写入 shared memory。
warp 0 读取 8 组 Warp Top-K，完成最终规约。
lane 0 写出该行最终结果。

相比模板版，Warp 版本将大部分规约从 shared memory 转移到 shuffle 指令，减少 block-wide synchronization 和 shared-memory 读写。

以 TOP-8 为例：

模板版：
256 个线程写入 shared memory
→ 7 层 block tree reduction
→ 每层都需要 __syncthreads()

Warp 版：
每个 warp 先得到一组 Warp Top-8
→ lane 0 写入 8 组结果
→ warp 0 合并 8 组 Top-8
→ 仅需要 1 次 __syncthreads()

TOP-8 的 Warp 规约中，两个有序 Top-8 列表通过显式 merge 合并为新的有序 Top-8，避免原地插入带来的数据覆盖风险。

正确性验证

已在 NVIDIA A40 上通过以下测试：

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

TOP-8 Template: B=1, V=8
TOP-8 Template: B=1, V=257
TOP-8 Warp:     B=1, V=8
TOP-8 Warp:     B=1, V=257
TOP-8 Warp:     B=8, V=32000
TOP-8 Tie-Break: Template / Warp

GPU 输出的 values 和 indices 均与 CPU Reference 一致。

Benchmark 配置
GPU：NVIDIA A40
编译参数：-O3 -std=c++17 -arch=sm_86
warm-up：10 次
timed iterations：10,000 次
计时方式：CUDA Events

approx bandwidth 按输入和输出数据量除以 kernel 时间计算，表示有效吞吐量，不等同于实际 DRAM 带宽利用率。

性能结果
TOP-1 Template vs Warp
B	V	Template (ms)	Warp (ms)	Speedup
1	32000	0.030017	0.029426	1.020x
8	32000	0.029935	0.029440	1.017x
32	32000	0.029928	0.029427	1.017x
1	50000	0.044777	0.044260	1.012x
1	128000	0.108809	0.108263	1.005x
TOP-2 Template vs Warp
B	V	Template (ms)	Warp (ms)	Speedup
1	32000	0.041158	0.036624	1.124x
8	32000	0.041191	0.036632	1.124x
32	32000	0.041144	0.036634	1.123x
1	50000	0.060130	0.054442	1.104x
1	128000	0.139610	0.131358	1.063x
TOP-4 Template vs Warp
B	V	Template (ms)	Warp (ms)	Speedup
1	32000	0.081905	0.059630	1.374x
8	32000	0.082243	0.059721	1.377x
32	32000	0.082342	0.059686	1.380x
1	50000	0.113808	0.087087	1.307x
1	128000	0.241439	0.204720	1.179x
TOP-8 Template vs Warp
B	V	Template (ms)	Warp (ms)	Speedup
1	32000	0.173389	0.116931	1.483x
8	32000	0.174708	0.117693	1.484x
32	32000	0.175505	0.118972	1.475x
1	50000	0.239180	0.169973	1.407x
1	128000	0.499583	0.374508	1.334x
结果分析

Warp 优化的收益会随 K 增大而提升：

TOP-1 Warp：约 1.00x ~ 1.02x
TOP-2 Warp：约 1.06x ~ 1.12x
TOP-4 Warp：约 1.18x ~ 1.38x
TOP-8 Warp：约 1.33x ~ 1.48x

原因是 K 增大后，模板版的 shared-memory tree reduction 成本显著增加；Warp 版本通过 shuffle 完成大部分局部规约，因此节省了更多同步和 shared-memory 访问。

当 V 从 32000 增加到 128000 时，每个线程扫描的数据和局部 Top-K 维护成本占比提高，因此 Warp 规约优化的相对收益有所下降。

当前限制
仅支持编译期固定的小 K。
当前实现要求 K <= V。
NaN 排序语义未单独定义。
尚未与 CUB、PyTorch Top-K 进行端到端对比。
未使用 Nsight Compute 对寄存器压力、occupancy、warp stall 进行完整分析。
后续计划
支持更大的固定 K，例如 K=16、K=32。
尝试 register-level sorting network 或 bitonic merge。
增加 PyTorch / CUB baseline。
使用 Nsight Compute 分析指令、寄存器、occupancy 和访存行为。
支持更通用的 K <= 32 small-K 接口。