# 优化器（PyTorch → gotorch）

> 事实来源：`torch/optim/`（Python 侧为权威语义）、`torch/csrc/api/include/torch/optim/`（结构参考）。

## PyTorch 机制

- **Optimizer 模型**（`torch/optim/optimizer.py`）：
  - `param_groups: []Group`——每组 `{params, lr, momentum, weight_decay…}`，顶层标量参数自动包装成单组
  - `state: map[param]dict`——per-param 状态字典
  - `zero_grad(set_to_none=True)`：p.grad 置 None（与置 0 语义不同）
  - `step(closure)`：closure 是「重算 loss」的 Callable
  - `state_dict()` 用参数顺序索引映射，序列化友好
- **SGD**（`sgd.py`，state 只有 momentum_buffer，惰性首步）：

```
if weight_decay: g = g + wd * p
buf = g if buf==nil else buf*m + g*(1-dampening)   # nesterov: 再加 (1-m)*g
p = p - lr * g
```

- **Adam**（`adam.py`，state：step 计数、exp_avg、exp_avg_sq，amsgrad 加 max_exp_avg_sq）：

```
step += 1
exp_avg    = b1*exp_avg    + (1-b1)*g
exp_avg_sq = b2*exp_avg_sq + (1-b2)*g*g
denom = sqrt(exp_avg_sq)/(1-b2^step) + eps
p = p - (lr/(1-b1^step)) * exp_avg / denom
```

## gotorch 设计

```go
type ParamGroup struct {
	Params     []*Parameter
	LR         float64
	Momentum   float64
	WeightDecay float64
	// dampening/nesterov 等按 SGD 原文逐参数补
}

type sgdState struct{ MomentumBuffer *Tensor[float32] }
type adamState struct {
	Step      int
	ExpAvg    *Tensor[float32]
	ExpAvgSq  *Tensor[float32]
}

type SGD struct {
	Groups []ParamGroup
	State  map[*Parameter]sgdState // per-param 状态静态类型化，替代 Python dict
}

func (o *SGD) Step(closure func() float64) float64
func (o *Optimizer) ZeroGrad(setToNone bool)
```

- **per-param dict → 具名 state struct**：Python 的动态字典换成每个优化器自己的 state 类型，公式里的每个字段都有静态归属；这是 Python 动态性静态化的核心一步。
- 更新公式逐条对照 `sgd.py` / `adam.py` 原文转录，corner 参数（dampening、nesterov、amsgrad、maximize）随初版一起做——公式已核实主干，边角需回读原文。
- step 计数用 int（PyTorch 用张量计数是为设备兼容，纯 Go 不需要）。
- state_dict 序列化后置（路线图 Phase 5），机制届时对照 optimizer.py 的顺序索引映射。
- lr_scheduler 不在初版。
