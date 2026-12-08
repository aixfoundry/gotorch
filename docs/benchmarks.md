# 基准报告（默认 vs GOEXPERIMENT=simd）

> **注意**：以下数字为**单机快照**（每基准 5 轮取中位数），仅反映特定日期、特定硬件与特定提交下的相对量级，**不构成性能承诺**。不同机器、负载与 Go 版本下结果会有差异；对比请以同机复现为准。

- CPU：AMD Ryzen 9 7950X 16-Core Processor（32 硬件线程）
- 日期：2026-12-09
- Go：go1.27.0 linux/amd64
- benchtime：`-benchtime 100x`（每基准固定 100 次迭代），`-count 5` 取中位数
- 命令：`go test -bench . -benchtime 100x -count 5 -run '^$'`，SIMD 轮加 `GOEXPERIMENT=simd`

## 根包（gotorch）

| 基准 | 默认 (ns/op) | GOEXPERIMENT=simd (ns/op) | SIMD 加速比 |
|------|-------------:|--------------------------:|------------:|
| BenchmarkAdd            | 415 594    | 34 328     | 12.1x |
| BenchmarkBackward       | 1 325 451  | 897 205    | 1.5x |
| BenchmarkBackwardNoGrad | 678 395    | 464 129    | 1.5x |
| BenchmarkMatMul         | 16 049 529 | 3 376 619  | 4.8x |

## nn 包

| 基准 | 默认 (ns/op) | GOEXPERIMENT=simd (ns/op) | SIMD 加速比 |
|------|-------------:|--------------------------:|------------:|
| BenchmarkConv2d            | 2 245 781 | 306 657 | 7.3x |
| BenchmarkConv2dBackward    | 1 310 386 | 863 995 | 1.5x |
| BenchmarkConvTranspose2d   | 201 490   | 138 307 | 1.5x |
| BenchmarkLinear            | 218 198   | 231 926 | 1.0x（持平） |
| BenchmarkConv2dGroups      | 3 126 236 | 630 675 | 5.0x |

ConvTranspose2d 旧报告中的 **0.3x（SIMD 更慢）为 batch 14 修复前快照**；该修复后 SIMD 路径稳定快于默认（本表 1.5x）。

## optim 包

optim 包当前**没有 benchmark**（两轮构建均无基准输出，仅测试通过），故无对照表。

## 观察

- SIMD 快路径对算子密集型内核收益显著（MatMul、Conv2d、Add 4.8x–12.1x）。
- ConvTranspose2d 在 batch 14 修复后由 SIMD 负收益（0.3x）翻转为正收益（1.5x）；反向传播类路径（Backward、Conv2dBackward）收益稳定在 1.5x，瓶颈不在可向量化的内核上；`opsfast_simd.go` 覆盖的算子与其调用占比决定收益。

## 如何复现

```bash
# 默认构建
go test -bench . -benchtime 100x -count 5 -run '^$' .
go test -bench . -benchtime 100x -count 5 -run '^$' ./nn
go test -bench . -benchtime 100x -count 5 -run '^$' ./optim

# SIMD 构建（Go 1.26+ 实验）
GOEXPERIMENT=simd go test -bench . -benchtime 100x -count 5 -run '^$' .
GOEXPERIMENT=simd go test -bench . -benchtime 100x -count 5 -run '^$' ./nn
GOEXPERIMENT=simd go test -bench . -benchtime 100x -count 5 -run '^$' ./optim
```

CPU 型号查询：`lscpu | grep 'Model name'`。建议每轮运行前确认机器空闲，并以多轮中位数为准（本报告即 5 轮中位数）。
