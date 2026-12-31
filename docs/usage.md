# gotorch 快速上手

五个最小片段覆盖建张量/算子/autograd/训练循环/保存加载；完整可运行程序见文末
[examples/](../examples/)。库为零第三方依赖、纯 Go，张量均为 float32。

## 从 PyTorch 迁移：import 层次与用法对照

### import 层次

PyTorch 是单包大命名空间（`import torch` 后 `torch.nn`/`torch.optim`/`F` 挂在同一
对象树）；gotorch 是平铺的多 Go 包，各自显式 import：

```go
import (
    "github.com/aixfoundry/gotorch"          // Tensor + 全部算子（≈ torch 根 + F）
    "github.com/aixfoundry/gotorch/nn"       // 模块层（≈ torch.nn + torch.nn.functional）
    "github.com/aixfoundry/gotorch/nn/initx" // 初始化器（≈ torch.nn.init）
    "github.com/aixfoundry/gotorch/optim"    // 优化器（≈ torch.optim）
    "github.com/aixfoundry/gotorch/gpu"      // GPU 驻留/分发（PyTorch 无对应）
    "github.com/aixfoundry/gotorch/onnx"     // ONNX 导出（≈ torch.onnx）
    _   "github.com/aixfoundry/gotorch/data" // 数据集/loader（≈ torch.utils.data）
)
```

层级：`nn`/`optim`/`gpu` 都 import 根包；根包不反向依赖它们——GPU 经
`GPUHook` 反向注入，只 import 根包时 GPU 完全不启用。

### 用法差异速查

| 维度 | PyTorch | gotorch |
|---|---|---|
| 设备 | `tensor.to("cuda")` 隐式跟随 | 显式 opt-in：`gpu.Resident(x)` / `gpu.ToDevice(&model.Module)`；不驻留即纯 CPU |
| 类型 | 动态，dtype 是属性 | Go 泛型 `Tensor[float32]`，dtype 编译期固定 |
| 错误 | 异常 | 每个算子返回 `(*Tensor, error)` |
| 算子形态 | 方法 + 函数 | 同样双形态：`x.Add(y)` / `gotorch.Add(x, y)` |
| 模块 | 继承 `nn.Module` | 组合式：`nn.NewSequential(...)` 或 struct 嵌 `nn.Module[T]`，无继承 |
| no_grad | 上下文管理器 `with torch.no_grad()` | 函数式 `gotorch.NoGrad(func() error)` |
| seed | `torch.manual_seed` 一条流 | 两条独立 RNG：`gotorch.ManualSeed`（算子随机）+ `initx.SetSeed`（权重初始化） |

训练循环刻意保持 torch 形状：`opt.ZeroGrad() → loss.Backward(nil) → opt.Step(nil)`。

### 迁移最易踩的三个差异

1. **GPU 显式 opt-in**：驻留后 GPU 算子经 hook 自动接管，训练循环代码零改动；
   驻留但不支持的算子显式报错（绝不静默回落 CPU 错算）。
2. **无关键字参数**：`Conv2d(in, out, kernel_size=3, padding=1)` 变成按位置传：
   `nn.NewConv2d(in, out, [2]int{3,3}, [2]int{1,1}, [2]int{1,1}, [2]int{1,1}, true, 1)`
   （stride/padding/dilation 各 `[2]int` + bias + groups）。
3. **双 seed 流**：只设 `ManualSeed` 会出现「权重固定但数据变」的假象（或反之）。

完整可跑对照：[examples/train_cnn](../examples/train_cnn/main.go)。

## 1. 建张量

```go
package main

import (
    "github.com/aixfoundry/gotorch"
    "github.com/aixfoundry/gotorch/nn"
    "github.com/aixfoundry/gotorch/nn/initx"
)

func main() {
	// 从数据建张量（形状跟在数据后面）
	x, _ := gotorch.New([]float32{1, 2, 3, 4}, 2, 2)
	// 常用构造器
	z, _ := gotorch.Zeros[float32](2, 3)
	r, _ := gotorch.Randn[float32](2, 3) // N(0,1)，Seed(42) 可固定
	_ = z
	_ = r
	_ = x
}
```

## 2. 算子

```go
y, _ := x.Mat(other)  // 矩阵乘
s, _ := x.Add(y)      // 广播加
m, _ := x.Relu()      // 逐点激活
sm, _ := x.Softmax(1) // 归一化
```

## 3. autograd

```go
w, _ := gotorch.New([]float32{0.5, -0.5}, 2)
w.SetRequiresGrad(true) // 从此 w 参与建图

out, _ := someOp(w)      // 前向
loss, _ := out.Sum()
loss.Backward(nil)       // 反向传播
g := w.Grad()            // d loss/d w
```

非叶中间量的梯度默认不保留；`loss.Backward(nil)` 从 loss 反向走完整张图。

## 4. 训练循环

```go
initx.SetSeed(0)
l1, _ := nn.NewLinear(2, 32, true)
l2, _ := nn.NewLinear(32, 3, true)
model, _ := nn.NewSequential(l1, nn.NewGELU(), l2)

var params []*gotorch.Tensor[float32]
for _, p := range model.Parameters() {
	params = append(params, p)
}
opt := optim.NewAdam(params, optim.WithLR(0.01))

for epoch := 1; epoch <= 200; epoch++ {
	opt.ZeroGrad()                                   // 清梯度
	logits, _ := model.Forward(x)                    // 前向
	loss, _ := nn.CrossEntropyLoss(logits, targets, nn.ReduceMean)
	loss.Backward(nil)                               // 反向
	opt.Step(nil)                                    // 更新参数
}
```

标准范式：**ZeroGrad → forward → loss → Backward → Step**。

### ONNX 导出

```go
model, _ := nn.NewSequential[float32](l1, nn.NewGELU[float32](), l2)
x, _ := gotorch.New([]float32{0.5, -1.2}, 1, 2)
err := onnx.Export[float32](model, "mlp.onnx", x) // torch.onnx.export 语义：
// 跑一次 forward 捕获（trace），序列化写文件；sampleInputs 决定输入签名
```

首期覆盖 f32/f64 的 matmul+元素级图（Linear/激活族，GELU 按 Erf 精确形分解、
AddMM→MatMul+Add，共 25 个 record 名）；参数与常量烘焙为 initializer；算子
映射外 → `onnx.ErrUnsupportedOp` 列名拒绝。验收链=onnx.checker+onnxruntime
对拍（MLP rel 1.7e-07）。控制流按实际执行路径固化（trace 语义）；导出前
`model` 应置 eval（dropout 固化）。Conv/Reduce/Softmax 族为二期扩表项。

**D7.2+D7.3 扩表后（66 个 record 名）**：conv1-3d/convtranspose（stride/pad/
dilation/groups/output_padding 全 attrs）、max/avg/global-avg pool、
BatchNormalization（eval 五输入）、LayerNormalization、Softmax(axis)、激活族
（LeakyRelu/ELU/CELU/Selu/Softplus/Hardsigmoid/Hardswish/ReLU6/Clip/软收缩族
——分解均探针钉等价）、视图族（Reshape/Transpose/Permute/Squeeze/Unsqueeze/
Narrow→Slice）、Embedding→Gather（int64 索引入图输入）。三个 examples 全部
端到端验收：train_mlp rel 1.7e-07、train_cnn rel 1.5e-07、train_transformer
全图 rel 2.5e-07。多输入+动态 shape 用 `ExportN`（transformer 形态：float
激活+int64 索引多输入；dyn 按图输入名→维序号→dim_param 命名，runtime 自行
传播符号 shape）：

```go
err := onnx.ExportN("cnn.onnx",
	map[string]map[int]string{"input": {0: "batch"}},
	func() (*gotorch.Tensor[float32], error) { return model.Forward(x) },
	x) // x 经 markInputs 声明图输入
// 同一 .onnx 用不同 batch 跑 onnxruntime，各与 eager 对拍（rel ~3e-07）
```

限制（文档化）：BatchNorm 仅 eval 形态（torch.onnx.export 同惯例）；
AvgPool `count_include_pad=false` 拒绝；transformer 动态批需符号形状传播
（Reshape 目标 N·H 融合积不可恢复）——静态导出即可。

### 一行训练：train.Fit 与 nn.Parameters

```go
model, _ := nn.NewSequential[float32](l1, nn.NewGELU[float32](), l2)
opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.01))

loader := data.NewDataLoader(ds, 32, true, false) // batch/shuffle/dropLast
res, err := train.Fit(model, opt, loader,
	train.WithLoss[float32](func(logits, target *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		l, err := logits.Reshape(-1, 3) // Loader 批量保样本维 [batch,1,...]
		if err != nil {
			return nil, err
		}
		return nn.CrossEntropyLoss[float32](l, classIds(target), nn.ReduceMean)
	}),
	train.WithEpochs[float32](200),
	train.WithEval[float32](ds, func(in, tg *gotorch.Tensor[float32]) float64 {
		return accuracy(in, tg) // 每 epoch NoGrad 下评分
	}),
	train.WithProgress[float32](func(epoch, step int, loss float64) { ... }))
// res.TrainLoss（每 epoch 均值）/ res.Eval —— 等价于上面的手写循环
//（f32/f64；half 训练留手工）。
```

`nn.Parameters(m)` 走模块注册表（构造期 RegisterParameter，插入序确定性）；
`nn.NamedParameters(m)` 附点分名（对齐 named_parameters）。注意 Sequential
等组合模块取参数要传 `&model.Module`。Fit 是手写循环的封装（non-finite
loss 即中断）；手写范式在需要逐 step 定制时仍然是正当出口。

## 5. 保存加载

```go
// 落盘
var buf bytes.Buffer
model.Save(&buf) // 或写文件：model.Save(f)
os.WriteFile("model.gtch", buf.Bytes(), 0o644)

// 重建同结构模型后加载（strict：键集合与形状必须完全一致）
fresh, _ := newSameStructureModel()
file, _ := os.Open("model.gtch")
nn.LoadModule(&fresh.Module, file)
```

加载后与原模型逐位一致；BatchNorm 的 running 统计等 buffer 一并往返。

## 序列与 Transformer

```go
initx.SetSeed(0)
emb, _ := nn.NewEmbedding(16, 32, 0) // 词表 16、dModel 32、0 = <bos>
tf, _ := nn.NewTransformer(32, 4, 1, 1, 64, false, false) // seq-first、post-norm
head, _ := nn.NewLinear(32, 16, true)

// token 存成 [S,N] → Embedding 输出 indices.shape+[E] = [S,N,E]，
// 正是 MHA/Transformer 的 batch_first=false [L,N,E]，无需 Permute。
src, _ := emb.Forward(srcTokens) // srcTokens [S,N] int64
tgt, _ := emb.Forward(tgtTokens)
out, _ := tf.Forward(src, tgt, nil, causalMask, nil, nil, nil, nil)
logits, _ := head.Forward(out)          // [T,N,V]
logits2d, _ := logits.Reshape(T*N, 16)  // CrossEntropyLoss 要求 [N,C]
loss, _ := nn.CrossEntropyLoss(logits2d, targets, nn.ReduceMean)
```

解码器自注意力用加性 causal mask（[T,T] float32，未来位置填 -1e9）做 teacher
forcing；完整可运行的「序列翻转」seq2seq 示例见
[examples/train_transformer](../examples/train_transformer)。

## 序列与 RNN

```go
initx.SetSeed(0)
lstm, _ := nn.NewLSTM(16, 32, 1, true, true, 0, false) // in, hidden, 层数,
// bias, batch_first, dropout, bidirectional

x, _ := gotorch.Randn[float32](8, 4, 16) // batch_first: [N, seq, in]
out, hN, cN, _ := lstm.Forward(x, nil, nil) // h0/c0 传 nil 即零初始化
// out: [N, seq, hidden]；hN/cN: [层数×方向数, N, hidden]
last, _ := out.Narrow(1, 7, 1) // 末时间步窗口 [N, 1, hidden] → Reshape 即 [N, hidden]
```

cell 级别有 `nn.NewLSTMCell(inputSize, hiddenSize, bias)`，自己控制循环时
用 `Forward(x, h, c)` 单步推进；GRU/RNN 同构（`nn.NewGRU`/`nn.NewRNN`）。

## 优化器与调度器

```go
p, _ := gotorch.Randn[float32](4, 3) // 任意可训练参数

sgd := optim.NewSGD([]*gotorch.Tensor[float32]{p},
	optim.WithLR(0.1), optim.WithMomentum(0.9))
adam := optim.NewAdam(params, optim.WithLR(1e-3)) // 同款 GroupOption
// 其余同构：NewSGD/NewAdamW/NewAdadelta/NewAdagrad/NewAdamax/NewASGD/
// NewNAdam/NewRAdam/NewRMSProp/NewRprop（全部接受 GroupOption）；
// LBFGS 见下（闭包式 Step）。

// LBFGS 不走 ZeroGrad 范式：Step 收一个闭包，内部按线搜索反复求值
// （闭包必须完成 Backward 并返回 loss）。
lbfgs := optim.NewLBFGS(params, optim.LBFGSLineSearchFn("strong_wolfe"))
lbfgs.Step(func() float64 {
	loss, _ := someLoss(model.Forward(x)) // 前向
	loss.Backward(nil)                    // 反向
	return loss.Data()[0]
})

// 调度器挂接任意 Optimizer：构造后每 epoch 调一次 Step()。
sched := optim.NewStepLR(adam, 10, 0.5) // 每 10 epoch 学习率减半
cosine := optim.NewCosineAnnealingLR(adam, 100)
for epoch := 1; epoch <= 100; epoch++ {
	adam.ZeroGrad()
	// ... forward / loss / backward ...
	adam.Step(nil)
	sched.Step() // cosine.Step() 同理；sched.LR() 读当前学习率
}
```

优化器状态可落盘往返（复用模型权重的 `SaveTensors`/`LoadTensors` 格式）：

```go
var buf bytes.Buffer
gotorch.SaveTensors(&buf, adam.StateDict()) // 参数组 + 动量/二阶矩等

loaded, _ := gotorch.LoadTensors(&buf)
fresh := optim.NewAdam(params, optim.WithLR(1e-3)) // 同结构新建
fresh.LoadStateDict(loaded)                        // 恢复后轨迹逐位一致
```

## 损失函数速查表

| 损失 | 签名要点 | 典型用法 |
|------|----------|----------|
| `MSELoss` | (input, target, reduction) | 回归：`nn.MSELoss(pred, y, nn.ReduceMean)` |
| `L1Loss` | 同上 | 稀疏回归/MAE |
| `SmoothL1Loss` | (input, target, beta, reduction) | Huber 平滑 L1，beta=1 与 HuberLoss(delta=1) 等价 |
| `HuberLoss` | (input, target, delta, reduction) | 离群点鲁棒回归 |
| `BCEWithLogitsLoss` | (input, target, reduction) | 二分类：输入是 logits，免手工 sigmoid |
| `BCELoss` | (input, target, weight, reduction) | 输入须已过 sigmoid 的概率 |
| `CrossEntropyLoss` | (logits [N,C], target []int64, reduction) | 多分类标配 |
| `NLLLoss` | (logProbs, target, weight, ignoreIndex, reduction) | 已取对数概率时 |
| `KLDivLoss` | (input, target, reduction "mean"/"sum"/"batchmean"/"none") | 蒸馏/分布对齐，常用 "batchmean" |
| `PoissonNLLLoss` | (input, target, logInput, full, reduction) | 计数回归，logInput=true 时输入是 log-λ |
| `GaussianNLLLoss` | (input, target, var, full, reduction) | 带预测方差的回归 |
| `HingeEmbeddingLoss` | (input, target, margin, reduction) | 度量学习/成对标签 |
| `SoftMarginLoss` | (input, target, reduction) | 逐元素二分类 log-loss |
| `MultiMarginLoss` | (input, target []int64, p, margin, weight, reduction) | 多类 hinge |
| `MultiLabelMarginLoss` | (input, target [][]int64, reduction) | 多标签 hinge（-1 结尾） |
| `MultiLabelSoftMarginLoss` | (input, target, weight, reduction) | 多标签 BCE（one-vs-all） |
| `MarginRankingLoss` | (input1, input2, target, margin, reduction) | 排序：x1 应高于 x2 |
| `CosineEmbeddingLoss` | (input1, input2, target, margin, reduction) | 嵌入相似度 |
| `TripletMarginLoss` | (anchor, positive, negative, margin, p, swap, reduction) | 三元组度量学习 |
| `TripletMarginWithDistanceLoss` | (anchor, positive, negative, distanceFn, margin, swap, reduction) | 自定义距离的三元组 |
| `CTCLoss` | (logProbs, targets *Tensor[int64], inputLengths, targetLengths, blank, reduction, zeroInfinity) | 变长序列对齐（OCR/ASR） |

`reduction` 取 `nn.ReduceMean`/`nn.ReduceSum`/`nn.ReduceNone`（KLDivLoss 用
字符串）。

## 3D 与高维

3D 卷积/池化走 [N,C,D,H,W] 五维张量，几何参数用 [3]int 数组：

```go
conv, _ := nn.NewConv3d(1, 8, [3]int{3, 3, 3}, [3]int{1, 1, 1},
	[3]int{1, 1, 1}, [3]int{1, 1, 1}, true) // kernel/stride/pad/dilation
pool, _ := nn.NewMaxPool3d([3]int{2, 2, 2}, [3]int{2, 2, 2}, 0)

x, _ := gotorch.Randn[float32](2, 1, 8, 8, 8) // [N,C,D,H,W]
h, _ := conv.Forward(x)  // [2, 8, 8, 8, 8]
p, _ := pool.Forward(h)  // [2, 8, 4, 4, 4]
```

同构还有 `nn.NewAvgPool3d`、`nn.NewMaxPool3dWithIndices`、
`nn.NewMaxUnpool3d` 与自适应版 `nn.NewAdaptiveMaxPool3d` /
`nn.NewAdaptiveAvgPool3d`（outputSize [3]int）。根包算子侧对应
`gotorch.MaxPool3d`/`AvgPool3d`/`AdaptiveAvgPool3d` 等函数与同名张量方法。

## 分数池化与 LRN

分数池化的窗口位置由每平面 U[0,1) 随机样本决定（torch `_random_samples`，
不传则由根 RNG 抽取，`Seed` 可复现）；LRN 是跨通道局部响应归一化：

```go
fpool, _ := nn.NewFractionalMaxPool2d([2]int{3, 3}, [2]int{4, 4})
// 可选：固定随机样本 [N,C,2]∈[0,1)，逐位复现
// fpool.SetRandomSamples(samples)

lrn, _ := nn.NewLocalResponseNorm(5, 1e-4, 0.75, 1) // torch 默认超参

x, _ := gotorch.Randn[float32](1, 4, 16, 16) // [N,C,H,W]
y, _ := fpool.Forward(x) // [1, 4, 4, 4]
z, _ := lrn.Forward(y)   // b = a / (k + α/size·Σa²)^β
```

根包同款算子：`FractionalMaxPool2d(x, kernel, outputSize, randomSamples)`、
`LocalResponseNorm(x, size, alpha, beta, k)`（均有张量方法形态）。

## 变长序列 PackedSequence

变长 batch 先打包成 time-major 紧凑格式再喂 RNN/LSTM/GRU（单向），省去
padding 的无效计算；打包前按长度降序稳定排序（`enforceSorted=false` 时）：

```go
initx.SetSeed(0)
lstm, _ := nn.NewLSTM(8, 16, 1, true, true, 0, false, 0)
x, _ := gotorch.Randn[float32](4, 10, 8) // [N, T, in] batch_first

packed, err := nn.PackPaddedSequence(x, []int64{10, 7, 4, 2}, true, false)
out, hN, _, _ := lstm.Forward(packed, nil, nil) // x 传 *PackedSequence 时
// out 也是打包格式——重建后再展开：
packedOut, _ := nn.NewPackedSequence(out, packed.BatchSizes,
	packed.SortedIndices, packed.UnsortedIndices)
padded, lengths, _ := nn.PadPackedSequence(packedOut, 0)
// padded [10,4,16]（totalLength=0 即补到最长），lengths 还原原始顺序 [10 7 4 2]
```

`PackedSequence` 字段：`Data [ΣTᵢ,*]`、`BatchSizes`（每时间步活跃条数）、
`SortedIndices`/`UnsortedIndices`（打包排序置换及其逆）。双向 LSTM/GRU +
packed 报错（torch 支持但本移植止步单向打包管线）；`lengths` 必须 ≥1。


## linalg 分解与求解

```go
a, _ := gotorch.New([]float64{4, 1, 0, 1, 3, 0, 0, 0, 2}, 3, 3) // SPD 示例
b, _ := gotorch.Randn[float64](3, 2)

l, _ := gotorch.Cholesky(a, false)      // 下三角 L，LLᵀ = a（upper=true 取 U）
x, _ := gotorch.Solve(a, b)             // 解 ax = b（LU 消元）
evals, evecs, _ := gotorch.Eigh(a, "L") // 对称特征分解（uplo "L"/"U"）
u, s, v, _ := gotorch.Svd(a, true)      // 奇异值分解，a = u·diag(s)·vᵀ
```

均有张量方法形态（`a.Cholesky(false)` 等）；`CholeskyEx/SolveEx` 额外返回
LAPACK 风格 info；非 SPD/奇异矩阵返回错误。

## FFT

```go
x, _ := gotorch.Randn[float64](1024)
f, _ := gotorch.Fft[float64, complex128](x, -1, "") // dim=-1，norm ""/"backward"/"forward"/"ortho"
t, _ := gotorch.Ifft[complex128, complex128](f, -1, "backward") // 输入已是复数张量

x2, _ := gotorch.Randn[float64](8, 16)
f2, _ := gotorch.Fft2[float64, complex128](x2, []int{-1, -2}, "") // 2D/N-D 用 Fft2/FftN
```

2 幂长度走 radix-2 Cooley-Tukey；非 2 幂走 O(n²) 直接 DFT 慢路径（正确但慢，
见 docs/benchmarks.md 8192 vs 8191）；`FftFreq/FftShift/IfftShift` 辅助。

## DataLoader

```go
type dataset struct{ gotorch.TensorDataset[float32] } // 或直接用 TensorDataset

ds := &gotorch.TensorDataset[float32]{Features: fs, Targets: ts} // 逐样本等形
loader := gotorch.NewDataLoader[float32](ds, 32, true, false)    // batch 32，shuffle，不丢尾

gotorch.ManualSeed(0)                       // shuffle 走根 RNG，可复现
it, _ := loader.Batches()                   // range-over-func 迭代协议
for bf, bt := range it {                    // bf/bt 形状 [batch, ...sample]
	_ = bf
	_ = bt
}
```

`batch < 1` 回退为整数据集一批（torch batch_size=None）；`dropLast=true`
丢弃不满的尾批。

## GradScaler（AMP 风格梯度缩放）

```go
scaler := gotorch.NewGradScaler[float32](65536, 2, 0.5, 100) // init/growth/backoff/interval
opt := optim.NewAdam(params, optim.WithLR(1e-3))

scaled, _ := scaler.Scaled(loss) // loss·scale（记录在图上）
scaled.Backward(nil)
scaler.Unscale(params)           // 叶子梯度除回 scale，非有限置 foundInf
if scaler.Step(opt) {            // foundInf 时跳过 step（权重不动）
	scaler.Update()              // 按.interval 增长 / inf 回退
}
```

库内无 float16，非有限梯度来自用户侧 loss；跳步语义与 torch 一致并有测试。

## GradCheck（自定义算子梯度自查）

中心差分数值梯度 vs autograd 解析梯度对拍（f64 relTol 1e-6 / f32 relTol 1e-3
已标定；f16/bf16/int 明确拒绝；非有限采样点显式报 `ErrGradCheckNonFinite`
不静默；`MaxElements` 默认 4096 防大张量全量差分）：

```go
f := func(xs []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
	m, err := xs[0].Mul(xs[1])
	if err != nil {
		return nil, err
	}
	e, err := m.Exp()
	if err != nil {
		return nil, err
	}
	return e.Mean() // 任意可微复合
}
x1, _ := gotorch.New([]float64{0.3, -1.2, 2.0}, 3)
x2, _ := gotorch.New([]float64{0.7, 0.1, -0.4}, 3)
if err := gotorch.GradCheck(f, []*gotorch.Tensor[float64]{x1, x2},
	gotorch.GradCheckOpts{}); err != nil {
	log.Fatal(err) // 列出解析/数值偏差超容差的坐标
}
```

自定义 `record` 算子建议入库前过一遍 GradCheck；`opscoverage_test.go` 的
FD harness 用同一原语守护全部 jvp 白名单算子（83/83）。


## 调试面（DebugLevel / TraceArea / anomaly）

分级调试：DEBUG（逐 op 值摘要）/ TRACE（逐 op 流量行）/ INFO（生命周期）/
WARN（降级与可疑）/ ERROR（已吞但值得留痕），加区域 trace 位掩码与 anomaly
定位。API-first：`GOTORCH_DEBUG` 是唯一 env（init 读一次作初始分档；运行时
一律走 API）。输出统一为 `<LEVEL> <op> key=value…`，全部经 `SetSink` 落到
一个 writer（默认 stderr；无任何诊断直写 stdout/stderr）。张量摘要记法
`in0=[4,16,160,160]@gpu:f32`（shape@dev:dtype，多输入 in0/in1/in2）。关闭态
record 热路径仅多一次布尔比较。**性能敏感路径勿开**：值摘要走标量归约
（GPU 为 3 标量 D2H，绝不全量拷回），全量 dump 只对 numel ≤ 4096 的小
张量。

```go
gotorch.SetDebug(gotorch.DebugSummary)  // 0=Off 1=Trace 2=+min/max/mean 3=+小张量全量
gotorch.SetTrace(gotorch.AreaHook | gotorch.AreaLT) // 区域 trace 位掩码
gotorch.SetAnomaly(true)                // record 存栈；backward 非有限梯度报定位
gotorch.SetSink(os.Stdout)              // 默认 stderr
gotorch.SetDebugSteps(10, 50)           // level 门只在 step ∈ [10,50) 生效
gotorch.SetDebugSample(4)               // 每 4 step 放行 1 step 全量
gotorch.SetDump(true)                   // 小张量全量 dump（输出体量开关）
log := gotorch.Slogger()                // slog 桥：severity 主轴直写统一 sink
```

窗口/采样语义：`SetDebugSteps(first, last)` 只影响 level 门（窗口外
level 视为 Off，sink 与区域 trace filter 不变）；`SetDebugSample(n)` 每
n step 放行 1 step，与窗口叠加（窗外仍静默）。step 计数由训练循环
`AdvanceDebugStep()` 推进（Fit/Trainer 内建）；不推进即无 step 语境
（推理），窗口默认全开。`SetDebug` 三档语义：Trace=逐 op 流量行、
Summary=值摘要、Dump=输出体量（`SetDump` 独立开关）——severity 主轴
Trace/Debug/Info/Warn/Error 与 slog 桥（`LevelTrace=-8`，`Slogger()`）
共用一套 sink。

输出样例：

```
TRACE MM in0=@gpu in1=@gpu shape=[16,64]·[64,32]
DEBUG MatMul in0=[2,2]@cpu:f32 in1=[2,2]@cpu:f32 -> out=[2,2]@cpu:f32 min=-3 max=11 mean=3 finite=yes
INFO traingraph sum=512.0 MiB peak=380.2 MiB ratio=1.35 pinned=0/72
WARN alloc oom-retry bytes=268435456
```

值摘要含 `finite=yes|no`（min/max 归约结果判定，零额外遍历）与
`zero=true`（min==max==0）；norm 只在 dump 档出现。区域位：
`AreaCapture`（捕获拒绝栈 + 捕获阶段）/ `AreaTrainGraph`（图化训练链阶段）/
`AreaLT`（cublasLt plan 命中）/ `AreaHook`（GPU 分发入口逐 op）/
`AreaAlloc`（分配/释放生命周期）/ `AreaFetch`（D2H run 明细）。逐内核
launch 后同步与缓冲涂 0xAA 由 `internal/gpu.SetLaunchSync` /
`SetAllocDiagnostics`（GPUHook 注册方接线）。分配/释放事件量大的训练链
用聚合模式：`gpu.SetAllocSummary(true)` 后逐事件行折叠，step 边界汇一行
`INFO alloc_summary step=N allocs=… bytes=… frees=… live_delta=+… top=…`
（trainer.Fit 内建接线）。

anomaly 输出形态（backward 梯度非有限时）：

```
anomaly: non-finite gradient in slot 0 of 'MatMul': forward trace (op 'MatMul' recorded at /path/user.go:42):
  main.trainStep
      /path/user.go:42
```

Tensor 文本形态（`String`/`GoString`）：驻留自动 D2H 取宿主副本，数据
每维头尾 3 元素截断（`...` 省略中段），尾行标 dtype/shape/CPU|GPU：

```
tensor([0, 1, 2, ..., 17, 18, 19]), dtype=f32, shape=[20], CPU
```

## 完整示例

- [examples/train_mlp](../examples/train_mlp)——三团簇高斯数据，MLP + Adam，
  200 epoch 后 train acc=1.0
- [examples/train_cnn](../examples/train_cnn)——条纹图像二分类，CNN + Adam +
  checkpoint 往返验证，50 epoch 后 train acc=0.93
- [examples/train_transformer](../examples/train_transformer)——序列翻转
  seq2seq（Embedding + Transformer + causal mask + teacher forcing），
  300 epoch 后 token acc=1.0

```
go run ./examples/train_mlp
go run ./examples/train_cnn
go run ./examples/train_transformer
```
