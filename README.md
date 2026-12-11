# gotorch

用纯 Go 实现 PyTorch 风格的深度学习框架（不依赖 CGO / libtorch）。

## 目标

- **Tensor**：多维数组、dtype（含复数 complex64/128）、广播运算、切片索引
- **Autograd**：动态计算图、反向传播（对标 `torch.Tensor.requires_grad`）
- **NN**：常见模块（Linear、Conv1d/2d/3d、RNN/LSTM/GRU、Transformer、
  Embedding、各类 Norm、损失等）
- **Optim**：SGD、Adam、AdamW 等 13 类 + 5 种调度器
- **设备**：CPU 优先，接口预留后端扩展

## 状态

**可用**：张量/autograd/NN（CNN、RNN/LSTM/GRU、Transformer、Embedding、
LayerNorm/BatchNorm/GroupNorm/InstanceNorm）/优化器（SGD/Adam/AdamW/Adadelta/
Adagrad/Adamax/ASGD/LBFGS/NAdam/RAdam/RMSProp/Rprop + 15 种调度器，含
ChainedScheduler/OneCycleLR/ReduceLROnPlateau 等）/泛型
`Module[T]`/`Optimizer[T]`/linalg 分解（Cholesky/Svd/Eigh/Solve/LDL 等）/
FFT（1D/2D/N-D，2 幂 radix-2 快路径）/反向公式算子（`*Backward` 系列）/
DataLoader（map-style Dataset + range-over-func 批迭代）/GradScaler（AMP 风格
梯度缩放）/序列化（GTCH 自有格式 + **PyTorch `.pt`/`.pth` 互操作**：SavePT/LoadPT 双向 bit-exact，含 legacy 只读与 f16/bf16 精确读入）/可选 SIMD（`GOEXPERIMENT=simd`）。详见 [docs/](docs/) 与
[examples/](examples/)（端到端训练示例）。算子支持清单见
[docs/reference/ops.md](docs/reference/ops.md)（2002/2599）、功能清单见
[docs/reference/features.md](docs/reference/features.md)（304/307，未做项
autocast 与 torch.compile 均 N/A）。

基准参考：[docs/benchmarks.md](docs/benchmarks.md)。并发：`go test -race
./...` 全量通过（零 data race）。

## 包布局（对齐 torch）

| 包 | torch 对应 | 内容 |
|---|---|---|
| `gotorch`（根） | `torch` 顶层 | `Tensor[T]`/DType/autograd 引擎 + 顶层算子（激活/conv/pool/loss/linalg/creation…） |
| `gotorch/fft` | `torch.fft` | Fft/Ifft/Rfft/Hfft 系 + Stft/Istft + Out 形态 |
| `gotorch/special` | `torch.special` | 多项式/Bessel/Gamma 深件 + torch.special 名 wrapper |
| `gotorch/linalg` | `torch.linalg` | 分解（Cholesky/Svd/Eig/Ldl/Geqrf）/求解（Solve/Inv/Tensorinv）/范数（LinalgNorm/Vecdot）+ Out 形态 |
| `gotorch/nn` | `torch.nn` | 泛型 `Module[T]` 与全部层 |
| `gotorch/nn/functional` | `torch.nn.functional` | 函数面（`import F "…"`），激活/conv/pool/loss/pad/归一化/dropout |
| `gotorch/nn/initx` | `torch.nn.init` | Kaiming/Xavier/Orthogonal… 初始化族 |
| `gotorch/data` | `torch.utils.data` | DataLoader/TensorDataset |
| `gotorch/optim` | `torch.optim` | 优化器 + 15 调度器 |

```go
import (
    "github.com/aixfoundry/gotorch"
    "github.com/aixfoundry/gotorch/fft"
    "github.com/aixfoundry/gotorch/special"
)

y, err := fft.Fft[float64, complex128](x, 0, "backward") // torch.fft.fft(t, dim, norm)
v, err := special.Zeta(a, b)                             // torch.special.zeta(a, b)
u, s, vh, err := linalg.Svd(m, true)                     // torch.linalg.svd
h, err := F.Relu(x) // torch.nn.functional.relu
if err != nil {
    panic(err)
}
_ = h
```

## 与 torch 的已知差异（divergence）

对齐以 torch 2.12.1 探针钉值为准；以下为**有意保留**的实现差异：

- **floor_divide 0 除**：torch 2.12.1 实测 float 0 除 → ±Inf（真除后取
  floor）；本仓库 `FloorDivide`/`FloorDivideS` 对 0 除数统一报错（进入计算图
  前校验），in-place 变体在写回前失败，不产生部分写入。
- **BatchNorm running_var 有偏**：训练态 running 统计用有偏 batch 方差
  （除 n）；torch 用 n/(n−1) 无偏。eval 归一化数值不受影响的前提是同源数据
  长训收敛，短训钉值对比会有小偏差（见 nn/norm_rank_test.go 注释）。
- **RNG 非同源**：随机流是自有 Go 实现（Seed/ManualSeed 可复现），不追求与
  torch 的 MT19937/Philox 序列逐位一致；期望值须用 torch 生成后写死钉值，
  不能靠同 seed 复现 torch 随机数。
- **DataLoader 迭代协议**：用 Go range-over-func（`Batches()`）替代
  torch 的 `__iter__`/`next`，语义等价（map-style、shuffle、drop_last）。
- **双向 RNN + PackedSequence**：torch 支持，本移植打包管线止步单向。
- **无 float16/bfloat16**：GradScaler 的溢出跳步逻辑已实现并用注入非有限
  梯度测试，但库内无真 half dtype 可触发自然溢出。

## 使用

```go
import "github.com/aixfoundry/gotorch"
```

快速上手与各能力用法（含 linalg 分解、FFT、DataLoader、GradScaler）见
[docs/usage.md](docs/usage.md)。

## License

MIT
