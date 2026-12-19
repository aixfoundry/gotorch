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

## 内核并行 scaling（2026-12-13 D6 首期补充）

D6 内核多线程首期（`parallel.go`）：输出分区并行（每个输出元素的累加顺序与
串行逐位同序 → 结果位级一致，全部既有钉值原值通过）。阈值门控
`parallelThreshold = 1<<20`（MACs/folds，低于走原串行路径）；
`parallelWorkers` 旋钮（0=auto/GOMAXPROCS，1=强制串行，≥2=指定）。
同机 7950X（16C/32T），benchtime=1s：

**MatMul 方阵（ns/op，w1=强制串行基线）**

| size | f32 w1 | f32 auto | f32↑ | f64 w1 | f64 auto | f64↑ |
|-----:|-------:|---------:|-----:|-------:|---------:|-----:|
| 64³  | 246µs  | 205µs    | 1.0（低于阈值，串行） | 258µs | 214µs | 1.0（同左） |
| 128³ | 1.68ms | 0.258ms  | 6.5x | 1.76ms | 0.275ms | 6.4x |
| 256³ | 14.4ms | 1.36ms   | 10.6x | 16.6ms | 1.56ms | 10.7x |
| 512³ | 134ms  | 10.7ms   | 12.5x | 208ms | 12.8ms | 16.3x |
| 1024³ | 2.31s | 97ms     | 23.8x | 2.25s | 111ms | 20.3x |

- SIMD 组合（GOEXPERIMENT=simd）：256³ auto 455µs = 串行 simd 的 7.3x；
  simd 路径并行 crossover ≈112³（1.9x 起）。
- Bmm [16,256,256] f64：272ms→20.8ms = 13.1x。
- Sum [4096,1024] f64：dim0 4.9x、dim-1 4.5x（内存带宽墙，与核数无关）。
- 覆盖：matmulND（MatMul/MM/Bmm/Baddbmm/Addbmm 及其 backward 同核）、
  reduceKeep（Sum/Mean 全 dims 及 expandReduced 复用路径）。未并行（在案）：
  int64 matmul、分离归约块、全归约 Sum（k 分区禁令）、elementwise 二元 op
  （simd 已覆盖，列为第二波）。

**第二波（2026-12-13 `d207a9b`）**

| 项 | 数字 |
|---|---|
| int64 matmul（行块并行） | 256³ **16×**（29.1→1.79ms）、512³ 15×、1024³ 14× |
| elementwise Add/Sub/Mul/Div（独立阈值 1<<20，simd crossover 标定） | 1<<20 auto f32 **2.2×**、f64 2.7×；1<<24 封顶 ~1.9×（带宽墙）；in-place/out 变体共享内核自动受益 |
| 分离归约块（F-R-F 统一布局） | [4096,1024] Sum(1) 351→72ms = **4.9×** |
| GEMV（首期行单元已覆盖，零新代码钉值） | 8192×8192 @ [8192,1] 68→19.5µs = **3.5×** |
| goroutine 池 | 不做（门控路径内核 ≥350µs vs spawn ~µs 级 <2%；带宽墙池无法抬顶） |
| simd 不回退 | 256³ auto f32 283µs（< 首期参照 455µs） |

第二波附带修复首期潜在 bug：多归约维 + 非规范 stride（转置视图 sum dims{0,1}）
的单 stride 塌缩在并行启用时会算错——统一布局重写（规范块平面步进、其余逐槽
里程计），回归钉已加。

**⚠️ go1.27.5 GOEXPERIMENT=simd 已知缺陷（第二波发现）**：用户函数按值传递
simd 向量（如 `binF32(x,y,op)` 形态）在新 goroutine 栈上返回全零向量（并行
chunk 首向量=0，串行正常；内联后消失）。当前全部并行 simd 内核已按「op switch
内联进 range 内核」规避，**后续 simd 内核禁止跨函数按值传向量**（约束见
opsfast_simd.go 内核注释）。

## M1 panel-8 matmul 内核（2026-12-18 `11ddf19`）

simd 构建 matmul 内核由 MulAdd(FMA) 形态换为 **panel-8（8 行 × vl lane 寄存器
分块，Mul+Add 两段舍入）**。重要语义变更：**simd 构建的 matmul 结果此前与默认
构建位级不同**（MulAdd 融合舍入 vs 两段舍入，实测 64/64 lane 位差——违反
fastpath 条文 4「同链所有档位逐位一致」，被 f64 钉值 1e-12 容差掩盖）；替换后
simd 与默认构建**逐位一致**（条文 4 合规恢复），全仓 simd MulAdd 站点清零
（含 nn colAxpyF32 同批对齐，conv bench 持平）。测试重写为跨构建位级断言 +
对抗全矩阵（subnormal/±0/±inf/NaN/尾块 17/17）。

| 场景（simd 构建 auto） | 修前 | 修后 | 变化 |
|---|------|------|------|
| f64 1024³ | 20.2ms | 10.7-10.9ms | **1.9×**（聚合 ~200 GFLOP/s） |
| f32 1024³ | 9.7ms | 5.4ms | 1.8× |
| f64 512³ | 3.3ms | 1.6ms | 2.1× |
| m<8 尾块 17×64×64 | 12.6ms | 7.3ms | 1.7× |
| GateMatMul（CI 门禁） | 18.3ms | 11.0ms | 1.7× |
| conv2d backward / ConvTranspose2d | — | 883/422µs | 持平（colAxpy 替换无回退） |

纯 Go 余量探针（P lane）裁决留档：tB 专用核 -15%~0%（差距源自并行行分区而非
访存序）、标量 blocking/staging 被 panel 吸收或无独立价值；FMA/MulAdd 形态
64/64 lane 位异（对照保留）。位级红线内 matmul 空间已吃尽（~200 GFLOP/s），
剩余差距需 FMA 融合（位级豁免）或手写汇编才能解锁。

## unary simd 快档（2026-12-18 `4507c8d`）

simd 构建 unary 快路径：ReLU/ReLU6/Hardtanh/Clamp/ClampMin/ClampMax/Abs，
select 形态（IfElse mask 链）**位级镜像**标量 lambda——NaN 经 NotEqual 自检
路由回 v（fnRelu=Go 内建 max：传播 NaN、零 tie 取 +0）、clamp 三分支保序
（退化 min>max 一致）、±0 select 保位。两级协商（并行 > elementwiseParallel
Threshold → 单线程 → 标量）沿 binParallel/binFast 框架。

| 项 | 修前 | 修后 | 加速 |
|---|------|------|------|
| relu 1M f64（默认构建标量基线） | 4.53ms | 0.79ms | **5.7×** |

LeakyReLU 未接：标量乘走 f64-staging（scaleFloat），f32 单乘镜像不了——
留待 Convert 原语评估。

## 归约极值/argmax/prod 直访内核（2026-12-19 `ea9790c`）

Max/Min/ArgMax/ArgMin/Prod 此前走 reduceKeep 泛型 fold（每元素一次 lambda
闭包调用、未并行）。直访内核 + 输出分区并行（slice 内串行 fold 保位级）。
**语义按 torch 2.4.0 实测钉值修正**：NaN 恒胜（旧实现恒败=真分歧）、值 tie
保留后值、arg tie/NaN 取更小索引、±0 符号随后者；scatterExtreme backward
同步。fmax/fmin/Maximum 族 IEEE 语义不动。

| 项 | 修前 | 修后 | 加速（1M/4M） |
|---|------|------|------|
| max f64 | 8.15/32.9ms | 0.95/0.368ms | 8.6× / **89×** |
| max f32 | 8.27/33.1ms | 0.148/0.400ms | 56× / **83×** |
| argmax f64 | 3.47/13.9ms | 1.38/0.503ms | 2.5× / **27.7×** |
| prod_dim f64 | 7.44/29.8ms | 0.639/2.59ms | 11.6× / 11.5× |
| prod 全归约 | 4.75/22.3ms | 3.88/16.7ms | 1.2×/1.3×（**有意不并行**：乘法舍入不可结合） |

## 超越函数 poly 基线实验（2026-12-19 落地后回退）

canonical poly（固定分裂+平方链，标量/向量同数据流图保跨构建位级）接
Exp/Tanh/Sigmoid/Silu/Softmax 系：实测并行 simd exp **1.43ns/e vs math
3.90（2.85×）**、f32 对 math-staged 0 位差、f64 max rel 1.2e-13。**回退裁决**：
收益归 opt-in simd 少数（LLM decode 折算 ≈3%），代价摊默认构建多数
（标量 poly 3.4× 慢于 math → 大张量 softmax/sigmoid 系 **慢 30-40%**）+
标量/向量人工镜像维护——不划算，`1882a9a` 全量回退。系数生成方法与误差
数据留档 git 历史（`2ad7e76`/`855f1f7`）；未来若改契约（超越函数=跨构建
容差档，torch 自身 f32 sigmoid 即不逐位自洽）可直接复用，不必重走探针路。

## D3 全归约直访内核（2026-12-17 `bd26fe2`）

`Sum()/Mean()/SumToSize()` 全归约（无 dims）此前被 IterSeq 闭包+里程计开销支配
（310ms/4M f64，裸 fold 仅 9.4ms），且单输出槽被 D6 位级门正确拒绝并行。
`reduceKeepAdd` 直访内核（连续前缀/后缀块折叠，逐元素同序同 fold=位级平凡一致，
F-R-F 中间块退回 reduceKeep）：

| 项 | 修前 | 修后 | 加速 |
|---|------|------|------|
| Sum()/Mean() 4M f64 全归约 | 310ms | 2.40ms | **129×** |
| 同上 f32 | 310ms | ~2.5ms | 126× |
| 带槽归约（d0/d-1） | 并行档 72ms | 不变（D6 已覆盖） | — |

**裁决留档（探针证伪的候选）**：f64/f32 staging/lane-blocking 归约在对抗模式
（符号交替强消减）下 lane 间舍入漂移（位差实证），违反位级红线且拒绝判据无法
廉价——永久不接；tB matmul k-outer 实测更慢（700 vs 68ms）；conv f64 已走
im2col+并行 GEMM 无独立空间。对标方 conv2d −95%/reduction −85% 的基数是其串行
朴素内核；我方对应收益已由 D6+im2col+本项超额捕获（reduction 6.7×→129×）。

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
