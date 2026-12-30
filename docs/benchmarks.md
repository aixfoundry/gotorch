# 基准报告（gotorch CPU/SIMD/GPU vs PyTorch CPU/GPU）

> **注意**：以下数字为**单机快照**（多轮取稳态），仅反映特定硬件与构建下的相对
> 量级，**不构成性能承诺**。性能测试机为共享机（另有 llama-server 常驻占 4 卡
> 20-27% util，load ~10-17），绝对值受负载波动 ±30%，相对结论稳定；对比请以
> 同机复现为准。

- CPU：Intel Xeon E5-2680 v4（2×14C/28T，AVX2，无 AVX-512）
- GPU：NVIDIA GeForce RTX 3090（fp32；torch CUDA 用 CUDA_VISIBLE_DEVICES 固定单卡）
- 软件：go1.27.5 linux/amd64（CGO_ENABLED=0 纯 Go 构建）；PyTorch 2.11.0+cu130
- 日期：2026-12-24（llama-server 退场后的空闲机复测，多轮取中位数；v0.5.0 标注数字为高负载快照）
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

## CPU 路径优化战役（同轮落地，均位级等价）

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

**位级红线**（全部并行/simd/汇编内核的契约）：每个输出元素的浮点累加顺序
与串行内核逐位同序——axpy 的 MULPS/ADDPS 分离与标量乘加语义逐位一致
（禁用 FMA：64/64 lane 位差实证）；加速不改变数值。全量 mm/conv/
transformer 钉值测试在 CPU/SIMD 双构建双机全绿。

**CPU 路径已知瓶颈**（后续项）：每核标量 IPC ~1.2 GFLOPS（simd FMA 微
内核可再抬，需位级豁免或全量重钉）；MLP 端到端 1147ms 非 GEMM 主导
（仅 ~2 GFLOP）= 分配/图构建开销；conv CPU 自有内核未走 mmParallel。

## 裁决留档（探针证伪/拍板不做的候选，机器无关）

| 候选 | 结论 |
|---|---|
| f64/f32 staging/lane-blocking 归约 | **永久不接**：对抗模式（符号交替强消减）下 lane 间舍入漂移位差实证，违反位级红线且拒绝判据无法廉价 |
| tB matmul 专用核 | 不做：实测 -15%~0%（差距源自并行行分区而非访存序） |
| 标量 blocking/k-outer staging | 不做：被 axpy 块内核吸收或无独立价值 |
| b 转置 packing（tile 并行 transpose + 4×4 微块） | 被 axpy 块内核替代（288→195ms），packing 版已删 |
| FMA/MulAdd 融合 | 位级非法：64/64 lane 位差（对照保留）；解锁需位级豁免拍板或手写汇编 |
| 超越函数 poly 基线（simd exp/tanh 族） | **落地后回退**：收益归 opt-in 少数、代价摊默认多数；系数与误差数据留档 git 历史（`2ad7e76`/`855f1f7`） |
| conv 隐式 GEMM | 低 ROI：im2col 仅占 ~15% |
| goroutine 池 | 不做：门控路径内核 ≥350µs vs spawn µs 级 <2%，带宽墙池无法抬顶 |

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
