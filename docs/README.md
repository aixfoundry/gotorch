# 文档

## 架构（PyTorch 转录基线）

调查自本地 PyTorch 源码快照，为纯 Go 转录提供依据，见 [architecture/](architecture/)：

1. [总览](architecture/00-overview.md)——分层、调用路径、总体简化
2. [张量核心](architecture/01-tensor.md)——Storage/TensorImpl/strides/广播
3. [分发器](architecture/02-dispatcher.md)——DispatchKey 机制与砍除方案
4. [自动求导](architecture/03-autograd.md)——计算图/引擎/梯度公式
5. [NN 模块](architecture/04-nn.md)——Module 体系/典型模块/初始化/损失
6. [优化器](architecture/05-optim.md)——param_groups/SGD/Adam 公式
7. [转录映射与路线图](architecture/06-transcription.md)——概念映射总表、P1-P5 阶段

规划中的其他文档：与 PyTorch 数值对照报告。

## 当前状态（对照 reference/ 清单，逐项 grep 核实）

- **算子**：ops.md 勾选 **2067** 个（全量 2599，见 [reference/ops.md](reference/ops.md)）
- **优化器**：13 类全齐——SGD/Adam/AdamW/Adadelta/Adagrad/Adamax/ASGD/
  NAdam/RAdam/RMSProp/Rprop/LBFGS（SparseAdam 不做）
- **学习率调度器**：15 个——StepLR/ExponentialLR/CosineAnnealingLR/
  MultiStepLR/LambdaLR/ConstantLR/LinearLR/MultiplicativeLR/PolynomialLR/
  CosineAnnealingWarmRestarts/CyclicLR/OneCycleLR/SequentialLR/
  ChainedScheduler/ReduceLROnPlateau
- **nn 模块**：features.md 勾选 306/307 项（含全部 Module 类与损失函数，
  未做项 autocast/torch.compile 均 N/A，见 [reference/features.md](reference/features.md)
  与 [usage.md](usage.md) 速查表）；覆盖 Linear/Sequential/Conv(1d/2d/3d/
  转置)/池化(2d/3d/自适应/LP/分数)/BatchNorm/LayerNorm/RNN 系/Transformer/
  MHA/Embedding(含 EmbeddingBag)/Dropout/容器/初始化
- **其他核心能力**：linalg 分解（Cholesky/Svd/Eigh/Solve/LDL）、FFT
  （1D/2D/N-D radix-2 快路径 + 慢路径）、复数 DType、反向公式算子
  （*Backward 系列）、DataLoader、GradScaler、泛型 Module[T]/Optimizer[T]、
  可选 SIMD（GOEXPERIMENT=simd）
- **并发安全**：`go test -race ./...` 全量通过（零 data race；
  P2 引擎按单 goroutine 设计，测试无并发用例）
- **其他能力**：3D 卷积与池化（Conv3d/ConvTranspose3d/MaxPool3d/
  AvgPool3d/自适应 3d/MaxUnpool3d）、变长序列 PackedSequence（pack/pad +
  RNN/LSTM/GRU 单向打包）、分数池化 FractionalMaxPool2d、局部响应归一化
  LocalResponseNorm、CTC 损失、PixelShuffle/ChannelShuffle、EmbeddingBag、
  上采样（nearest/bilinear，align_corners 可选）、反射/复制/常数 3 维填充

## 对照清单（reference/）

- [算子全量清单](reference/ops.md)——2599 个（native_functions.yaml 提取，含再生脚本 `tools/gen_op_list.py`）
- [功能全量清单](reference/features.md)——nn 模块/functional/优化器/调度器/初始化/核心 API

## 使用

- [快速上手](usage.md)——建张量/算子/autograd/训练循环/保存加载/3D 与
  高维/分数池化/变长序列，配套 [examples/](../examples/) 三个可运行程序
- [基准报告](benchmarks.md)——根包/nn 核心算子基准快照（默认 vs GOEXPERIMENT=simd 对照）
- [算子支持矩阵](reference/gpu_ops.md)——全部算子域的 CPU/GPU 支持级别与边界（GPU 面与 `GPUDispatch` 逐字段钉同步）


