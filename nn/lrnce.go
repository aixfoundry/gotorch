package nn

// LinearCrossEntropyLoss —— linear+CE 融合语义（torch 2.12.1 探针确认：
// torch.nn 无此公开符号，属任务书指定的组合语义实现）：loss =
// CrossEntropyLoss(Linear(x), target)。数值分两步组合——logits = x@Wᵀ+b 走
// 既有 Linear 计算路径（MatMul+Add 图），CE 走根包等价的
// nn.CrossEntropyLoss（fused Custom 节点，backward 散射
// (softmax−onehot)/N），组合图自然把梯度送达 weight/bias/input，无需
// inplace 直写（任务书允许组合语义；torch 的内存优化直写版不在本仓范围）。

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// LinearCrossEntropyLoss computes CrossEntropy(Linear(x), target) in one
// call. Composition graph: MatMul → (bias) Add → fused CE Custom node;
// gradients reach weight/bias and x through the existing kernels (pinned
// against torch 2.12.1 F.cross_entropy(F.linear(...))).
type LinearCrossEntropyLoss[T gotorch.DType] struct {
	Module[T]
	linear *Linear[T]
}

// NewLinearCrossEntropyLoss builds the fused module over an in→out affine
// map (torch语义：weight [out,in], bias [out]).
func NewLinearCrossEntropyLoss[T gotorch.DType](inFeatures, outFeatures int, bias bool) (*LinearCrossEntropyLoss[T], error) {
	lin, err := NewLinear[T](inFeatures, outFeatures, bias)
	if err != nil {
		return nil, err
	}
	m := &LinearCrossEntropyLoss[T]{linear: lin}
	if err := m.Module.RegisterModule("linear", &lin.Module); err != nil {
		return nil, err
	}
	return m, nil
}

// Linear exposes the inner affine layer (parameters weight/bias live there).
func (m *LinearCrossEntropyLoss[T]) Linear() *Linear[T] { return m.linear }

// Forward computes the mean CE over logits = x @ Wᵀ + b against target class
// indices.
func (m *LinearCrossEntropyLoss[T]) Forward(x *gotorch.Tensor[T], target []int64) (*gotorch.Tensor[T], error) {
	logits, err := m.linear.Forward(x)
	if err != nil {
		return nil, err
	}
	if len(logits.Shape()) != 2 {
		return nil, fmt.Errorf("nn: linear_cross_entropy expects [N,in] input, got %v", x.Shape())
	}
	return CrossEntropyLoss(logits, target, ReduceMean)
}
