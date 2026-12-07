# gotorch

用纯 Go 实现 PyTorch 风格的深度学习框架（不依赖 CGO / libtorch）。

## 目标

- **Tensor**：多维数组、dtype、广播运算、切片索引
- **Autograd**：动态计算图、反向传播（对标 `torch.Tensor.requires_grad`）
- **NN**：常见模块（Linear、Conv2d、ReLU、Dropout、BatchNorm 等）
- **Optim**：SGD、Adam、AdamW
- **设备**：CPU 优先，接口预留后端扩展

## 状态

🚧 规划中，尚未开始实现。

## 使用

```go
import "github.com/aixfoundry/gotorch"
```

## License

MIT
