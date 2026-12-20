# 基准报告（默认 vs GOEXPERIMENT=simd）

> **注意**：以下数字为**单机快照**（每基准多轮取中位数），仅反映特定硬件与构建下的相对量级，**不构成性能承诺**。不同机器、负载与 Go 版本下结果会有差异；对比请以同机复现为准。

- CPU：AMD Ryzen 9 7950X（16C/32T）
- 日期：2026-12-19
- Go：go1.27.5 linux/amd64
- 命令：`go test -bench . -benchtime 100x -count 5 -run '^$'`，SIMD 轮加 `GOEXPERIMENT=simd`

**位级红线**（全部并行/simd 内核的契约）：每个输出元素的浮点累加顺序与串行
内核逐位同序——加速不改变数值。simd 内核禁止跨函数按值传向量（go1.27.5
实验缺陷：新 goroutine 栈上全零向量），op switch 内联进 range 内核规避。

已知不可达项：f32 sigmoid 全值域位级对齐 torch——torch 自身标量/向量化
内核 30/438 不自洽（f64 侧已逐位对齐）。

## matmul

panel-8 内核（8 行 × vl lane 寄存器分块，Mul+Add 两段舍入）+ 输出分区并行。
simd 与默认构建**逐位一致**（MulAdd/FMA 融合舍入已实证 64/64 lane 位差，
全仓禁用）；polyExp 等 poly 路径同理（未保留，见「裁决留档」）。

**方阵（ns/op，w1=强制串行基线）**

| size | f32 w1 | f32 auto | f32↑ | f64 w1 | f64 auto | f64↑ |
|-----:|-------:|---------:|-----:|-------:|---------:|-----:|
| 64³  | 246µs  | 205µs    | 1.0（低于阈值，串行） | 258µs | 214µs | 1.0（同左） |
| 128³ | 1.68ms | 0.258ms  | 6.5x | 1.76ms | 0.275ms | 6.4x |
| 256³ | 14.4ms | 1.36ms   | 10.6x | 16.6ms | 1.56ms | 10.7x |
| 512³ | 134ms  | 10.7ms   | 12.5x | 208ms | 12.8ms | 16.3x |
| 1024³ | 2.31s | 97ms     | 23.8x | 2.25s | 111ms | 20.3x |

| 项 | 数字 |
|---|---|
| simd 构建 f64 1024³（panel-8） | 10.7-10.9ms（聚合 ~200 GFLOP/s）；f32 1024³ 5.4ms |
| simd 组合 256³ | 283µs = 串行 simd 的 7.3×；并行 crossover ≈112³ |
| Bmm [16,256,256] f64 | 20.8ms（13.1× vs 串行） |
| int64 matmul | 256³ **16×**、512³ 15×、1024³ 14×（行块并行） |
| GateMatMul（CI 门禁） | 11.0ms |
| 尾块 m<8（17×64×64） | 7.3ms |

覆盖：MatMul/MM/Bmm/Baddbmm/Addbmm 及 backward 同核。**上限结论**：位级
红线内 matmul 空间已吃尽（~200 GFLOP/s）；进一步需 FMA 融合（位级豁免）
或手写汇编。

## 归约

**全归约 Sum/Mean**（直访内核 + 带槽并行）：

| 项 | 数字 |
|---|---|
| Sum()/Mean() 4M f64 | 2.40ms（**129×** vs 朴素 fold）；f32 126× |
| 带槽归约 Sum(dim) [4096,1024] | dim0 4.9×、dim-1 4.5×（内存带宽墙） |

**极值/argmax/prod**（直访内核 + 输出分区并行）。语义按 torch 2.4.0 钉值：
**NaN 恒胜、值 tie 保留后值、arg tie/NaN 取更小索引、±0 符号随后者**
（fmax/fmin/Maximum 族为 IEEE 语义，不受此规则约束）：

| 项 | 1M f64 | 4M f64 | 4M f32 |
|---|-------:|-------:|-------:|
| max | 0.95ms（8.6×） | 0.368ms（**89×**） | 0.400ms（**83×**） |
| argmax | 1.38ms（2.5×） | 0.503ms（**27.7×**） | 0.478ms（29×） |
| prod（dim 归约） | 0.639ms（11.6×） | 2.59ms（11.5×） | 2.51ms（11.6×） |
| prod 全归约 | 3.88ms | 16.7ms | 10.9ms |

prod 全归约**有意不并行**（乘法舍入不可结合，并行需固定树形归约并重钉
torch 乘序）；dim 归约的每输出元素仍是独立 slice 的串行乘序。

## elementwise

| 项 | 数字 |
|---|---|
| 二元 Add/Sub/Mul/Div（simd+并行） | 1<<20 auto f32 **2.2×**、f64 2.7×；1<<24 封顶 ~1.9×（带宽墙）；in-place/out 变体共享内核自动受益 |
| 二元（默认构建，<1<<20 单线程快档） | 512² add 262µs、1000² 1.24ms（线性扫描 ~1ns/elem）；同形连续 f32/f64 走 binScalarRange，与串行广播循环位级一致 |
| AddRelu（fused） | 协商快档（simd select 形态，位级镜像标量） |
| unary ReLU/ReLU6/Hardtanh/Clamp/ClampMin/ClampMax/Abs（simd） | relu 1M f64 **0.79ms（5.7×** vs 标量 4.53ms）；select 形态位级镜像标量 lambda（NaN 自检路由、clamp 三分支保序、±0 保位） |
| GEMV 8192×8192 @ [8192,1] | 19.5µs（**3.5×**） |

LeakyReLU 未接 simd：标量乘走 f64-staging（scaleFloat），f32 单乘镜像不了
——留待 Convert 原语评估。

**阈值悬崖（已修复，`8a60abe`）**：并行阈值下的同形连续输入曾直接落
`BinaryOp` 泛型广播 odometer（每元素 broadcastIndex/revMapOffset），
1000² add 5.3ms 反而比 1024²（≥阈值走并行）的 1.2ms **慢 4.4×**——
尺寸变大反而更慢的尺寸悬崖。修复为单线程快档（binFastRange/binScalarRange
复用并行档同款 range 内核）；广播/非连续/int64/半精度守卫不变。

## nn 包（simd 构建）

| 基准 | 默认 (ns/op) | simd (ns/op) | 加速比 |
|------|-------------:|-------------:|------------:|
| BenchmarkConv2d            | 2 245 781 | 306 657 | 7.3x |
| BenchmarkConv2dBackward    | 1 310 386 | 863 995 | 1.5x |
| BenchmarkConvTranspose2d   | 201 490   | 138 307 | 1.5x |
| BenchmarkLinear            | 218 198   | 231 926 | 1.0x（持平） |
| BenchmarkConv2dGroups      | 3 126 236 | 630 675 | 5.0x |

conv = im2col + 并行 GEMM（colAxpy simd 对齐 Mul+Add 形态）；im2col 占
~15%，隐式 GEMM 收益上限低（裁决：不做）。

## 代表性基准（量级参考）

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
| FFT | Fft8192（radix-2） | 1D n=8192 | 204 000 | 2 幂走 Cooley-Tukey 快路径 |
| FFT | Fft8191（Bluestein） | 1D n=8191 | 617 000 | 非 2 幂 chirp-z，素数长度对 torch ≤7e-13 相对差 |
| FFT | Fft7919（素数） | 1D n=7919 | 714 000 | Bluestein |
| FFT | Fft4097（混合） | 1D n=4097 | 655 000 | Bluestein |
| conv3d | Conv3dGroups | 2×16×8³，k3³，groups=4 | 18 080 795 | 每组独立 GEMM 循环 |
| conv3d | ConvTranspose3d | 2×8×8³，16 出通道 | 2 043 285 | GEMM+col2im |
| optim | SGDStep | 1×1 Linear，y=3x 回归 | 13 528 | 整步：forward+MSE+backward+更新 |
| optim | AdamStep | 同上 | 7 953 | 小图上图开销占主导（Adam 快于 SGD 是小模型效应，不代表普遍规律） |
| data | DataLoaderBatches | 256 样本，batch 32，shuffle | 58 229 | 整轮 8 个 batch 的 Stack 组装 |
| backward | MseLossBackward | 64×64，mean | 33 891 | 反向公式算子抽样 |

## 裁决留档（探针证伪/拍板不做的候选）

| 候选 | 结论 |
|---|---|
| f64/f32 staging/lane-blocking 归约 | **永久不接**：对抗模式（符号交替强消减）下 lane 间舍入漂移位差实证，违反位级红线且拒绝判据无法廉价 |
| tB matmul 专用核 | 不做：实测 -15%~0%（差距源自并行行分区而非访存序） |
| 标量 blocking/k-outer staging | 不做：被 panel-8 吸收或无独立价值 |
| FMA/MulAdd 融合 | 位级非法：64/64 lane 位差（对照保留）；解锁需位级豁免拍板或手写汇编 |
| 超越函数 poly 基线（simd exp/tanh 族） | **落地后回退**：并行 2.85×（LLM decode 折算 ≈3%）vs 默认构建标量 3.4× 慢（大张量 softmax 系慢 30-40%）+ 人工镜像维护——收益归 opt-in 少数、代价摊默认多数。系数方法与误差数据留档 git 历史（`2ad7e76`/`855f1f7`），未来若改契约（超越函数=跨构建容差档）可直接复用 |
| conv 隐式 GEMM | 低 ROI：im2col 仅占 ~15% |
| goroutine 池 | 不做：门控路径内核 ≥350µs vs spawn µs 级 <2%，带宽墙池无法抬顶 |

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

代表性基准复现：

```bash
go test -bench 'Cholesky|Svd|Eigh|Solve|Fft8|DataLoader|MseLossBackward' -benchtime 10x -run '^$' .
go test -bench 'SGDStep|AdamStep' -benchtime 10x -run '^$' ./optim
go test -bench 'Conv3dGroups|ConvTranspose3d' -benchtime 10x -run '^$' ./nn
```

CPU 型号查询：`lscpu | grep 'Model name'`。建议每轮运行前确认机器空闲，并以多轮中位数为准。
