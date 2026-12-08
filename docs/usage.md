# gotorch 快速上手

五个最小片段覆盖建张量/算子/autograd/训练循环/保存加载；完整可运行程序见文末
[examples/](../examples/)。库为零第三方依赖、纯 Go，张量均为 float32。

## 1. 建张量

```go
package main

import "github.com/aixfoundry/gotorch"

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
nn.SetSeed(0)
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
nn.SetSeed(0)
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
