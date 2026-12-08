# gotorch

用纯 Go 实现 PyTorch 风格的深度学习框架（不依赖 CGO / libtorch）。

## 目标

- **Tensor**：多维数组、dtype、广播运算、切片索引
- **Autograd**：动态计算图、反向传播（对标 `torch.Tensor.requires_grad`）
- **NN**：常见模块（Linear、Conv2d、ReLU、Dropout、BatchNorm 等）
- **Optim**：SGD、Adam、AdamW
- **设备**：CPU 优先，接口预留后端扩展

## 状态

**可用**：张量/autograd/NN（CNN、RNN/LSTM/GRU、Transformer、Embedding、LayerNorm）/优化器（SGD/Adam/AdamW/Adadelta/Adagrad/Adamax/ASGD/LBFGS/NAdam/RAdam/RMSProp/Rprop + 5 种调度器）/序列化/可选 SIMD（`GOEXPERIMENT=simd`）。详见 [docs/](docs/) 与 [examples/](examples/)（端到端训练示例）。算子支持清单见 [docs/reference/ops.md](docs/reference/ops.md)。

## 使用

```go
import "github.com/aixfoundry/gotorch"
```

## License

MIT
