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

## 代表性基准（2026-12-10 质量收官补充）

以下为各家族代表算子的规模参考（`-benchtime 10x` 单轮快照，同一台机器
7950X，供量级对比；数值波动大，勿作承诺）。风格沿 bench 文件既有 b.Loop 惯例：

| 家族 | 基准 | 规模 | ns/op | 备注 |
|------|------|------|------:|------|
| linalg | Cholesky3x3 | SPD 3×3 | 4 445 | 闭式/消元，小矩阵常数项主导 |
| linalg | Cholesky64x64 | SPD 64×64 | 71 207 | 未分块消元，O(n³) |
| linalg | Svd3x3 | 3×3 | 1 779 | 闭式特征分解路径 |
| linalg | Svd64x64 | 64×64 | 4 603 721 | 特征分解迭代，最贵家族 |
| linalg | Eigh3x3 | SPD 3×3 | 3 170 |  |
| linalg | Eigh64x64 | SPD 64×64 | 3 227 022 | Jacobi 迭代 |
| linalg | Solve3x3 | 3×3 | 1 377 |  |
| linalg | Solve64x64 | 64×64 | 192 654 | LU 消元 + 回代 |
| FFT | Fft8192（radix-2） | 1D n=8192 | 204 000 | 2 幂走 Cooley-Tukey 快路径（Bluestein 约 3× 开销参照） |
| FFT | Fft8191（Bluestein） | 1D n=8191 | 617 000 | 非 2 幂 chirp-z（O(N log N)），素数长度对 torch ≤7e-13 相对差 |
| FFT | Fft7919（素数） | 1D n=7919 | 714 000 | Bluestein |
| FFT | Fft4097（混合） | 1D n=4097 | 655 000 | Bluestein |
| conv3d | Conv3dGroups | 2×16×8³，k3³，groups=4 | 18 080 795 | 每组独立 GEMM 循环 |
| conv3d | ConvTranspose3d | 2×8×8³，16 出通道 | 2 043 285 | GEMM+col2im |
| optim | SGDStep | 1×1 Linear，y=3x 回归 | 13 528 | 整步：forward+MSE+backward+更新 |
| optim | AdamStep | 同上 | 7 953 | 同 fixture；小图上图开销占主导 |
| data | DataLoaderBatches | 256 样本，batch 32，shuffle | 58 229 | 整轮 8 个 batch 的 Stack 组装 |
| backward | MseLossBackward | 64×64，mean | 33 891 | 反向公式算子抽样 |

优化器 step 里 Adam 快于 SGD 是小模型效应（2 参数、图开销固定），不代表普遍
规律。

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

optim 基准见上表 SGDStep/AdamStep（bench_optim_test.go）；早期构建无基准输出
的历史结论已过时。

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

代表性基准（上表）复现：

```bash
go test -bench 'Cholesky|Svd|Eigh|Solve|Fft8|DataLoader|MseLossBackward' -benchtime 10x -run '^$' .
go test -bench 'SGDStep|AdamStep' -benchtime 10x -run '^$' ./optim
go test -bench 'Conv3dGroups|ConvTranspose3d' -benchtime 10x -run '^$' ./nn
```

CPU 型号查询：`lscpu | grep 'Model name'`。建议每轮运行前确认机器空闲，并以多轮中位数为准（本报告即 5 轮中位数）。
