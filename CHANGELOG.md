# Changelog

## v0.2.0 — 2026-12-18

matmul simd 内核重写 + 多项易用性更新。**行为变更**：`GOEXPERIMENT=simd`
构建下的 matmul 结果位型改变（详见下）。

### 性能（AMD 7950X，simd 构建 auto）

- **panel-8 matmul 内核**：8 行 × vl lane 寄存器分块，Mul+Add 两段舍入
- matmul f64 1024³：20.2ms → **10.7ms（1.9×**，聚合 ~200 GFLOP/s）
- matmul f32 1024³：**1.8×**（9.7→5.4ms）；512³ 2.1×；尾块形状 1.7×
- CI 门禁基准 GateMatMul：18.3 → 11.0ms

### 行为变更（重要）

- **simd 构建与默认构建的 matmul 结果恢复逐位一致**：此前 simd 内核使用
  MulAdd（FMA 融合舍入），与默认构建标量核（Mul+Add 两段舍入）位级不同
  （违反 fastpath 契约条文 4，被 f64 钉值 1e-12 容差掩盖）。替换后跨构建
  逐位一致（对抗全矩阵含 subnormal/±0/±inf/NaN/尾块 17/17 断言）。若有
  代码依赖 simd 构建下 matmul 的旧位型，需按新位型重钉。
- 全仓 simd MulAdd 站点清零（含 nn conv colAxpyF32 同批对齐，conv bench
  持平）。

### 其他

- 测试重写为跨构建位级断言 + 对抗全矩阵（subnormal/±0/±inf/NaN/尾块）
- `slices.Backward` 等 gopls modernize 惯用法更新
- docs/benchmarks.md：panel-8 数字与纯 Go 余量裁决记录（位级红线内
  matmul ~200 GFLOP/s 已到纯 Go 形态上限）

## v0.1.0 — 2026-12-18

首个公开版本。纯 Go 零第三方依赖（仅标准库 + `golang.org/x`）的
PyTorch 风格深度学习框架。

### 核心能力

- **算子面**：2067/2599 ATen 算子（含 overload）；功能清单 306/307
  （唯一未做 `torch.compile`，纯 Go 定位不做）
- **autograd**：一阶反向 + 二阶导（create_graph）+ 前向 AD
  （`torch.func.jvp` 全族对齐，193 钉值用例）+ autocast + GradScaler
- **NN**：CNN/RNN/LSTM/GRU/Transformer/SDPA/Embedding/Pad 全族/Norm 全族/
  损失族；`nn.functional`/`nn.initx`
- **优化器**：SGD/Adam/AdamW/Adadelta/Adagrad/Adamax/ASGD/LBFGS/NAdam/RAdam/
  RMSProp/Rprop + 15 种调度器；f16/bf16 half parity
- **dtype 全谱系**：f32/f64/**f16/bf16**（全栈含 NN/优化器）/复数/整型/bool
- **训练**：`train.Fit` 一行训练循环；`nn.Parameters` 自动参数收集
- **序列化**：PyTorch `.pt`/`.pth` 双向 bit-exact；HuggingFace `safetensors`
  读写（含元数据）
- **ONNX 导出**：66 个算子映射（opset 17，动态 shape），手写 wire 零依赖；
  三个训练示例端到端验收（onnx.checker + onnxruntime 对拍 rel ≤3e-07）
- **自检工具**：公共 `GradCheck`（中心差分 vs 解析梯度）、golden 钉值框架、
  FD 差分 harness（83/83 jvp 算子全覆盖）

### 性能（AMD 7950X，多线程输出分区内核——结果与串行逐位一致）

- matmul f64 1024³：多线程 **20-24×**（simd 组合 7.3×）
- 全归约 Sum/Mean：直访内核 **129×**（310ms→2.4ms/4M）
- Bmm 13×、GEMV 3.5×、elementwise 2.2-2.7×
- 可选 simd：`GOEXPERIMENT=simd`（matmul/conv/elementwise 快路径）

### 质量纪律

- 真 PyTorch（2.4.0+cu121）探针钉值 oracle：位级/容差双轨；算子/功能账本
  对拍（ops.md、features.md）
- 测试覆盖 86.5%（跨包语句归因）；`go test -race` 零 data race；
  CI 含 fmt/vet/test/simd 双构建/coverage summary/benchgate 性能告警
- 已知实现差异（divergence）逐条文档化于 README

### 主要已知限制

- 无 GPU/加速器执行（CPU-first；`GOEXPERIMENT=simd` 为唯一加速路径）
- `torch.compile` 不做（纯 Go 定位）；ONNX 仅导出不含执行器
- BatchNorm running 统计有偏（torch 无偏，见 README divergence）
