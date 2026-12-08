# 基准报告（默认 vs GOEXPERIMENT=simd）

> **注意**：以下数字为**单机单次快照**，仅反映特定日期、特定硬件与特定提交下的相对量级，**不构成性能承诺**。不同机器、负载与 Go 版本下结果会有差异；对比请以同机复现为准。

- CPU：AMD Ryzen 9 7950X 16-Core Processor（32 硬件线程）
- 日期：2026-12-08
- Go：go1.27.0 linux/amd64
- benchtime：`-benchtime 100x`（每基准固定 100 次迭代）
- 命令：`go test -bench . -benchtime 100x -run '^$'`，SIMD 轮加 `GOEXPERIMENT=simd`

## 根包（gotorch）

| 基准 | 默认 (ns/op) | GOEXPERIMENT=simd (ns/op) | SIMD 加速比 |
|------|-------------:|--------------------------:|------------:|
| BenchmarkAdd            | 392 085    | 46 791     | 8.4x |
| BenchmarkBackward       | 1 297 747  | 898 888    | 1.4x |
| BenchmarkBackwardNoGrad | 729 748    | 418 583    | 1.7x |
| BenchmarkMatMul         | 16 306 884 | 3 314 615  | 4.9x |

## nn 包

| 基准 | 默认 (ns/op) | GOEXPERIMENT=simd (ns/op) | SIMD 加速比 |
|------|-------------:|--------------------------:|------------:|
| BenchmarkConv2d            | 2 284 172 | 304 696 | 7.5x |
| BenchmarkConv2dBackward    | 1 295 931 | 881 916 | 1.5x |
| BenchmarkConvTranspose2d   | 206 163   | 695 451 | **0.3x（SIMD 更慢）** |
| BenchmarkLinear            | 218 466   | 226 656 | 1.0x（持平） |
| BenchmarkConv2dGroups      | 3 134 412 | 618 438 | 5.1x |

## optim 包

optim 包当前**没有 benchmark**（两轮构建均无基准输出，仅测试通过），故无对照表。

## 观察

- SIMD 快路径对算子密集型内核收益显著（MatMul、Conv2d、Add 4.9x–8.4x）。
- 反向传播与 ConvTranspose2d 路径收益小甚至为负，瓶颈不在可向量化的内核上；`opsfast_simd.go` 覆盖的算子与其调用占比决定收益。

## 如何复现

```bash
# 默认构建
go test -bench . -benchtime 100x -run '^$' .
go test -bench . -benchtime 100x -run '^$' ./nn
go test -bench . -benchtime 100x -run '^$' ./optim

# SIMD 构建（Go 1.26+ 实验）
GOEXPERIMENT=simd go test -bench . -benchtime 100x -run '^$' .
GOEXPERIMENT=simd go test -bench . -benchtime 100x -run '^$' ./nn
GOEXPERIMENT=simd go test -bench . -benchtime 100x -run '^$' ./optim
```

CPU 型号查询：`lscpu | grep 'Model name'`。建议每轮运行前确认机器空闲，并多跑几轮取中位数以降噪（本报告为单次快照）。
