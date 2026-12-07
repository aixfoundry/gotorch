# PyTorch 架构总览（转录基线）

> 调查对象：本地快照 `/home/pana/go/src/github.com/pytorch/pytorch/`。文中行号随上游漂移，仅作导航用。

## 分层

```
Python API        torch/nn、torch/optim、torch/functional.py     ← 权威语义
C++ API/binding   torch/csrc（python 绑定 + torch::nn/optim 镜像）
代码生成           torchgen + tools/autograd
                  （aten/src/ATen/native/native_functions.yaml + tools/autograd/derivatives.yaml）
ATen 算子层        aten/src/ATen（Tensor API、native kernels、TensorIterator）
c10 核心库         c10/core（TensorImpl、Storage、DispatchKey、ScalarType）
```

横切系统：**Dispatcher**（算子分发，贯穿所有层）、**Autograd 引擎**（torch/csrc/autograd）。

## 一次 op 调用的完整路径

```
torch.add(a, b)
  → Python binding（torch/csrc）
  → Dispatcher::call：从参数提取 DispatchKeySet，查 OperatorEntry 分发表
  → Autograd kernel（VariableType_*，生成代码）：任一输入 requires_grad 则建图，否则透传
  → ADInplaceOrView：inplace op bump 版本号 / view op 挂 DifferentiableViewMeta
  → CPU backend kernel（native_functions.yaml 的 dispatch 表指向的实现）
  → TensorIterator：广播（stride=0 展开）+ 内层循环
```

## gotorch 的对应简化

| PyTorch | gotorch | 取舍理由 |
|---|---|---|
| 7 层架构 + 双语言 | 单模块 4 个关注点：`tensor` / `ops` / `autograd` / `nn+optim` | 无 Python 绑定、无多语言 |
| YAML + 代码生成 | 手写 op，derivatives.yaml 仅作梯度公式对照表 | 2599 个算子只需先转录 ~30 个核心 |
| DispatchKeySet + TLS + 分发表 | `map[opName]kernel` 注册表 + `GradMode` 开关 | 单 CPU 后端，key 集合的全部复杂度为多后端服务 |
| 多设备线程池引擎 | 调用者线程单就绪队列 | PyTorch 纯 CPU 图本就单线程执行 |
| intrusive_ptr 引用计数 | Go GC + 共享 `*impl` 指针保留 view 共享语义 | GC 天然处理环引用 |

详见各分册：

1. [张量核心](01-tensor.md)
2. [分发器](02-dispatcher.md)
3. [自动求导](03-autograd.md)
4. [NN 模块](04-nn.md)
5. [优化器](05-optim.md)
6. [转录映射与路线图](06-transcription.md)
