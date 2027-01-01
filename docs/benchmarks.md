# 基准报告（gotorch CPU/SIMD/GPU vs PyTorch CPU/GPU）

> **注意**：以下数字为**单机快照**（多轮取稳态），仅反映特定硬件与构建下的相对
> 量级，**不构成性能承诺**。性能测试机为共享机，绝对值受负载波动 ±30%，
> 相对结论稳定；对比请以同机复现为准。

- CPU：Intel Xeon E5-2680 v4（2×14C/28T，AVX2，无 AVX-512）
- GPU：NVIDIA GeForce RTX 3090（fp32；torch CUDA 用 CUDA_VISIBLE_DEVICES 固定单卡）
- 软件：go1.27.5 linux/amd64（CGO_ENABLED=0 纯 Go 构建）；PyTorch 2.11.0+cu130
- 日期：2026-12-24（多轮取中位数）
- 复现：`bench/perf`（gotorch 三模式）+ `bench/perf_torch.py`（PyTorch 两侧），
  形状/迭代数两侧严格一致，GPU 以末次 Fetch 兜底同步、预热对齐

## 五方对比（ms/iter）

| 基准 | gotorch CPU | gotorch SIMD | gotorch GPU | torch CPU | torch CUDA |
|---|---:|---:|---:|---:|---:|
| matmul 2048³ f32（17.2 GFLOP） | 155.8 | 156.8 | **0.89** | 17.1 | 0.77 |
| elementwise add 4096² | 25.6 | 23.8 | 0.89 | 14.1 | 0.24 |
| softmax 行 (4096,1024) | 96.2 | 96.0 | 3.41 | 2.37 | 0.044 |
| conv2d fwd B16·64ch·56² k3s1p1 | 193.8 | 144.3 | 4.93 | 6.35 | 0.23 |
| MLP fwd+bwd 32×4096→2048→1024 | 1147.4 | 1160.8 | **1.53** | 13.8 | 1.01 |

### GPU 与 torch CUDA 相对量级

| 基准 | 相对 torch CUDA | 结论 |
|---|---:|---|
| matmul | ~1.15× | **持平**（cuBLAS 同核 ~19 TFLOPS fp32） |
| MLP fwd+bwd 端到端 | ~1.5× | 训练主路径可用 |
| elementwise | ~3.7× | launch+同步语义开销（分配池化 A/B 实证非瓶颈：池化无收益，`cuMemFree` 隐式设备同步是管线串行化生命线——移除同步反而劣化；输出缓冲优化需 torch 式显式 Retain/Release 语义，暂不做） |
| conv2d fwd | ~21× | im2col+GEMM vs cudnn implicit（已知差距） |
| softmax | ~77× | 多内核链 + RowReduce 未融合（已知差距） |

## CPU 路径优化

matmul GOMAXPROCS 扫描（1→56 线程 25× 线性扩展——线程层无浪费，
瓶颈在每核内核）：

| GOMAXPROCS | matmul 2048³ | 每 worker |
|---:|---:|---:|
| 1（串行基线） | 14141.6ms | 1.2 GFLOPS |
| 8 | 1815.4ms | 1.2 GFLOPS |
| 28 | 797.3ms | 1.2 GFLOPS |
| 56 | 561.1ms | 1.2 GFLOPS |

| 优化 | 手段 | 效果 |
|---|---|---|
| softmax/log_softmax 前向 | 按行并行（`parallelFor`，切片零依赖） | 253→94ms（2.7×）；simd 构建 1750→91ms（叠加 expF64 修复） |
| `math.Exp` simd intrinsic 病态 | 内嵌 fdlibm expF64（stdlib 原文，位级等价；真值 oracle 钉值 ≤1 ULP） | AVX2-only CPU 上 26× 病态消除；math.Log/Sqrt 实测不受影响 |
| GEMM | gonum 式 64×64 输出块 + 向量化 axpy（`axpy_amd64.s`，内嵌 gonum axpyunitary，MULPS/ADDPS 分离无 FMA） | 串行 14142→193ms（**73×**）；对比上轮 b 转置 packing 路径 288→195ms |

axpy 内核用 MULPS/ADDPS 分离（无 FMA）。全量 mm/conv/transformer
容差测试在 CPU/SIMD 双构建双机全绿。

**CPU 路径已知瓶颈**（后续项）：每核标量 IPC ~1.2 GFLOPS（simd FMA 微
内核可再抬）；MLP 端到端 1147ms 非
GEMM 主导（仅 ~2 GFLOP）= 分配/图构建开销；conv CPU 自有内核未走
mmParallel。

## 已否决的候选（探针证伪或明确不做，机器无关）

| 候选 | 结论 |
|---|---|
| f64/f32 staging/lane-blocking 归约 | 可行：容差契约（rtol 2e-5）下舍入漂移不再是问题；按需采用 |
| tB matmul 专用核 | 不做：实测 -15%~0%（差距源自并行行分区而非访存序） |
| 标量 blocking/k-outer staging | 不做：被 axpy 块内核吸收或无独立价值 |
| b 转置 packing（tile 并行 transpose + 4×4 微块） | 被 axpy 块内核替代（288→195ms），packing 版已删 |
| FMA/MulAdd 融合 | 容差内可用 |
| 超越函数 poly 基线（simd exp/tanh 族） | 按需重评（容差内可用；收益归 opt-in 少数） |
| conv 隐式 GEMM | 低 ROI：im2col 仅占 ~15% |
| goroutine 池 | 不做：门控路径内核 ≥350µs vs spawn µs 级 <2%，带宽墙池无法抬顶 |
| dotT 大段归约 | 多累加器向量内核（nn/dot_tol_*：simd 构建 8×vl-lane 分段，nosimd 4 路标量分段） |

## GPU 训练链：CUDA Graph 图化（现状）

CaptureTrainGraph 双窗（fwd+bwd）在 v8n 640² 已达训练可用现状：

| 口径 | 数字 |
|---|---|
| v8n b16 640² 双窗 capture + 15 iter replay | 稳定 ~1.96 s/iter（eager ~1.86 s/iter，持平） |
| v8n b4 640² 55 iter 长跑 | ~547 ms/iter，零 OOM/901/ILLEGAL，param sum 逐 iter 单调递减 |

验收口径 = 参数真实更新 + loss 正常涨落（图链 param sum 逐 iter 单调演化
断言进常驻钉测 `TestTrainGraphStepMinimal`）。win 区容量 =
(fwd+bwd)×1.3（测量遍实测 ×1.3 覆盖窗内分配余量）。图化可用性依赖的窗
纪律已在代码内固化为默认行为：

- **窗内专属分配区**：capture 窗内分配走 WinAlloc 顺序区（跨 chunk 分块
  追加 + budget 预算硬失败），非 capture 分配独立块路由，不与 capture
  查表布局混用
- **窗内释放延迟队列**：capture 会话期 Free 入 captureFreeQueue，窗关闭
  后排空；OOM 时先排空再单次重试
- **图缓冲 keep-alive**：窗内 NewBuffer 分配的图引用缓冲登记进图
  keep-alive 集合，排空跳过、图 Free 时批量真释（回放图不引用已释放内存）

## 自有 f32 GEMM（gemm_own，cublas 之外的独立执行路径）

`gemm()` 形状规则分派：白名单形状走自有内核（测试面可经
`SetOwnGemmAllForTest(true)` 全量接管）；朴素版（每线程一输出，任意
形状）与 t64 tiling 版（m≥64 且 n≥64，64×64 block + 4×4 寄存器分片）。
parity 契约 rtol 2e-5·atol 1e-5 全形状族绿；定位为 cublas 之外的
可选路径（性能/确定性收益），非必需件。

BenchmarkOwnGemmVsLt（3090，`-benchtime 30x`，逐迭代 Sync；对照路径 =
gemm() 公共入口 Lt 优先 legacy 回落）：

| 形状族 (m,n,k,tB) | own | cublas | own/cublas |
|---|---:|---:|---:|
| square (1024,1024,1024,N) | 401µs | 323µs | 1.24× |
| square (256,256,256,N) | 54µs | 33µs | 1.67× |
| tall (16,25600,144,T) | 460µs | 457µs | ~1.0× |
| tall (32,25600,48,T) | 210µs | 214µs | ~1.0× |
| wide (25600,16,144,N) | 86µs | 62µs | 1.39× |
| dfl (64,144,25600,N) | 4.02ms | 3.75ms | 1.07× |
| convdw (256,256,4096,T) | 576µs | 271µs | 2.13× |
| gemm (16,640,64,N) | 46µs | 260µs | **0.18×** |

t64 为基础版（正确性优先，性能可迭代）；小/中形状与长 k 形状朴素路径
已有优势，大方阵尚落后 cublasLt。



## 如何复现

```bash
# 五方对比（形状/迭代数两侧一致；GPU 需 CUDA_VISIBLE_DEVICES 固定单卡）
CGO_ENABLED=0 go build -o perf_cpu ./bench/perf
CGO_ENABLED=0 GOEXPERIMENT=simd go build -o perf_simd ./bench/perf
CGO_ENABLED=0 go build -o perf_gpu ./bench/perf
./perf_cpu && ./perf_simd && CUDA_VISIBLE_DEVICES=N ./perf_gpu gpu
python3 bench/perf_torch.py cpu && CUDA_VISIBLE_DEVICES=N python3 bench/perf_torch.py cuda

# 内核微基准（go test -bench 族，见各包 _test.go）
go test -bench 'Cholesky|Svd|Eigh|Solve|Fft8|DataLoader|MseLossBackward' -benchtime 10x -run '^$' .
go test -bench 'SGDStep|AdamStep' -benchtime 10x -run '^$' ./optim
```

CPU 型号查询：`lscpu | grep 'Model name'`。建议每轮运行前确认机器空闲，并以多轮稳态为准。
