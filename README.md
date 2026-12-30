# gotorch

用纯 Go 实现 PyTorch 风格的深度学习框架（不依赖 CGO / libtorch，零第三方
依赖——仅标准库 + `golang.org/x`）。

## 目标

- **Tensor**：多维数组、dtype 全谱系（f32/f64/f16/bf16/复数/整型/bool）、
  广播运算、切片索引/视图（含非连续 offset 语义）
- **Autograd**：动态计算图、反向传播、**二阶导（create_graph）**、
  **前向 AD（`torch.func.jvp` 全族对齐）**、GradScaler（AMP 风格）
- **NN**：常见模块（Linear、Conv1d/2d/3d/Transpose、RNN/LSTM/GRU、
  Transformer/SDPA、Embedding、各类 Norm、Pad、损失等）+ `nn.functional`/
  `nn.initx`
- **Optim**：SGD、Adam、AdamW 等 13 类 + 15 种调度器，f16/bf16 half parity
- **训练**：`train.Fit` 一行训练循环（Loss/Epochs/Eval/Progress options）+
  `nn.Parameters` 自动参数收集 + DataLoader（range-over-func 批迭代）
- **ONNX 导出**：`onnx.Export/ExportN`（66 个算子映射，opset 17，动态 shape
  支持），验收链 = onnx.checker + onnxruntime 三示例端到端对拍
- **设备**：CPU 优先，多线程内核（输出分区，结果与串行**逐位一致**）

## 状态

**可用**：张量/autograd（一阶+二阶+JVP+autocast+GradScaler）/NN（CNN、
RNN/LSTM/GRU、Transformer/SDPA、Embedding、LayerNorm/BatchNorm/GroupNorm/
**RMSNorm**（torch 2.4+ 语义）/
InstanceNorm、Pad 全族）/优化器 13 类 + 15 调度器/泛型 `Module[T]`/
`Optimizer[T]`/linalg 分解（Cholesky/Svd/Eigh/Solve/LDL 等）/FFT（含
Bluestein 非幂长）/反向公式算子（`*Backward` 系列）/DataLoader/**train.Fit**/
序列化（**PyTorch `.pt`/`.pth` 互操作** 双向 bit-exact + **HuggingFace
`safetensors` 互操作** 含 f16/bf16）/ **ONNX 导出**（三个训练示例端到端验收，
`mlp.onnx`/`cnn.onnx`/`transformer.onnx`）。

数值正确性以**真 PyTorch 探针钉值**为 oracle（位级/容差双轨），测试覆盖
**86.5%**（跨包语句归因）；`go test -race ./...` 全量通过（零 data race）。
算子清单 [docs/reference/ops.md](docs/reference/ops.md)（2067/2599）、功能
清单 [docs/reference/features.md](docs/reference/features.md)（306/307，唯一
未做 `torch.compile`——纯 Go 定位不做）。

性能（Xeon E5-2680 v4 ×2 + RTX 3090 空闲机实测，五方对比详见
[docs/benchmarks.md](docs/benchmarks.md)）：

**YOLO 端到端五方矩阵**（goyolo 14 版本 × 推理/训练，gotorch CPU/SIMD/GPU
vs torch CPU/CUDA）：GPU 推理/训练 **14/14 全通**；v8n/v10n 10ep COCO128
收敛级训练对比（mosaic 全程开启双侧对齐口径，v8n goyolo 权重交叉验证
0.747/0.571 与 torch 基线 0.748/0.565 打平）
详见 [docs/bench_matrix.md](docs/bench_matrix.md)。

**GPU（纯 Go CUDA driver，无 CGO）与 PyTorch CUDA 对比**：

- matmul 2048³ f32 **持平**（0.89 vs 0.77ms，cuBLAS 同核）
- MLP 端到端 fwd+bwd 1.5×（1.53 vs 1.01ms）——训练主路径可用
- 红线：驻留但不支持的算子显式报错，绝不静默回落 CPU 错算

**CPU/SIMD**（vs 串行基线，位级等价）：

- matmul 2048³ 串行 14.1s → 多线程 **156ms（91×）**：64×64 块 +
  向量化 axpy 内核（内嵌 gonum 汇编，BSD-3）
- softmax 253→94ms（按行并行）；SIMD 构建 softmax 退化已修复
  （1750→99ms，内嵌 fdlibm exp）
- elementwise 并行 2.2-2.7×、conv2d 反向样本循环并行 2.3-2.5×
- 可选 SIMD：`GOEXPERIMENT=simd`（matmul/conv/elementwise/unary 快路径）

## 包布局（对齐 torch）

| 包 | torch 对应 | 内容 |
|---|---|---|
| `gotorch`（根） | `torch` 顶层 | `Tensor[T]`/DType/autograd 引擎（一阶+二阶+JVP）+ 顶层算子 + GradScaler/Must |
| `gotorch/onnx` | `torch.onnx` | 导出（trace 复用 record 基建；手写 wire，零依赖） |
| `gotorch/fft` | `torch.fft` | Fft/Ifft/Rfft/Hfft 系 + Stft/Istft + Out 形态 |
| `gotorch/special` | `torch.special` | 多项式/Bessel/Gamma 深件 + torch.special 名 wrapper |
| `gotorch/linalg` | `torch.linalg` | 分解/求解/范数 + Out 形态 |
| `gotorch/nn` | `torch.nn` | 泛型 `Module[T]` 与全部层 + `Parameters` |
| `gotorch/nn/functional` | `torch.nn.functional` | 函数面（`import F "…"`） |
| `gotorch/nn/initx` | `torch.nn.init` | Kaiming/Xavier/Orthogonal… 初始化族 |
| `gotorch/train` | —（高层训练） | `Fit` 一行训练循环（Loss/Epochs/Eval/Progress） |
| `gotorch/data` | `torch.utils.data` | DataLoader/TensorDataset |
| `gotorch/optim` | `torch.optim` | 优化器 + 15 调度器 |

```go
import (
    "github.com/aixfoundry/gotorch"
    "github.com/aixfoundry/gotorch/nn"
    "github.com/aixfoundry/gotorch/optim"
    "github.com/aixfoundry/gotorch/onnx"
    "github.com/aixfoundry/gotorch/train"
)

model, _ := nn.NewSequential[float32](l1, nn.NewGELU[float32](), l2)
opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(1e-3))
res, err := train.Fit(model, opt, loader,
    train.WithLoss[float32](lossFn), train.WithEpochs[float32](200),
    train.WithEval[float32](testDS, accFn))
err = onnx.Export[float32](model, "model.onnx", x)
```

## 与 torch 的已知差异（divergence）

对齐以真 torch 探针钉值为准；以下为**有意保留**的实现差异：

- **floor_divide 0 除**：torch 实测 float 0 除 → ±Inf（真除后取 floor）；
  本仓库 `FloorDivide`/`FloorDivideS` 对 0 除数统一报错（进入计算图前校验）。
- **BatchNorm running_var 有偏**：训练态 running 统计用有偏 batch 方差
  （除 n）；torch 用 n/(n−1) 无偏。eval 归一化不受影响。
- **RNG 非同源**：随机流是自有 Go 实现（Seed/ManualSeed 可复现），不追求与
  torch 序列逐位一致；期望值须用 torch 生成后写死钉值。
- **DataLoader 迭代协议**：Go range-over-func（`Batches()`）替代
  `__iter__`/`next`，语义等价。
- **f32 sigmoid 深负数**：torch 自身 kernel 在标量/向量化路径间不一致
  （30/438 实测分歧），f64 侧已与 torch 逐位对齐；f32 全值域位级对齐客观
  不可达（见 docs/benchmarks.md 披露）。
- **ONNX 导出**：BatchNorm 仅 eval 形态（torch.onnx.export 同惯例）；
  transformer 动态批需符号形状传播（暂用静态导出）。

## 使用

```go
import "github.com/aixfoundry/gotorch"
```

快速上手与各能力用法（含 ONNX 导出、train.Fit、linalg 分解、FFT、
DataLoader、GradScaler、GradCheck）见 [docs/usage.md](docs/usage.md)。
端到端示例：[examples/train_mlp](examples/train_mlp)（acc=1.0，含 ONNX
导出段）、[examples/train_cnn](examples/train_cnn)、
[examples/train_transformer](examples/train_transformer)。

## License

[MITNC-1.0](https://github.com/the-shop/mitnc) (MIT + NO CLAUDE) — Copyright 2026 AIX Foundry.
