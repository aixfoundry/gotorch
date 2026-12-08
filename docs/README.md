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

规划中的其他文档：使用教程、op 支持清单、与 PyTorch 数值对照报告。

## 对照清单（reference/）

- [算子全量清单](reference/ops.md)——2599 个（native_functions.yaml 提取，含再生脚本 `tools/gen_op_list.py`）
- [功能全量清单](reference/features.md)——nn 模块/functional/优化器/调度器/初始化/核心 API

## 使用

- [快速上手](usage.md)——建张量/算子/autograd/训练循环/保存加载，配套 [examples/](../examples/) 两个可运行程序
- [基准报告](benchmarks.md)——根包/nn 核心算子基准快照（默认 vs GOEXPERIMENT=simd 对照）

