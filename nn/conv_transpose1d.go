package nn

// LazyConvTranspose1d 的非 Lazy 委托（torch/nn/modules/conv.py
// ConvTranspose1d 是 ConvTranspose2d 的 H=1 视角，与 Conv1d→Conv2d 同构）：
// 计算/梯度全部走根包 ConvTranspose1d（col2im 散射核，已对 torch 2.12.1
// 钉值），模块只做形状校验与参数注册。Weight 遵循 torch 转置布局
// [inC, outC/groups, k]，init 与各 eager 构造一致（kaiming_uniform_(√5)，
// bias U(±1/√fan_in)，fan_in=inC·k）。

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// ConvTranspose1d is the strided transposed 1-D convolution module
// (torch/nn/modules/conv.py ConvTranspose1d, conv.py:1210). Delegates to the
// root functional kernel (conv_funcs.go ConvTranspose1d) whose gradients are
// pinned against torch 2.12.1; output length (L−1)·s − 2p + d·(k−1) +
// outputPadding + 1.
type ConvTranspose1d[T gotorch.DType] struct {
	Module[T]
	InChannels, OutChannels     int
	KernelSize, Stride, Padding int
	Dilation, OutputPadding     int
	Groups                      int

	weight *gotorch.Tensor[T] // [inC, outC/groups, k] (torch order)
	bias   *gotorch.Tensor[T]
}

// NewConvTranspose1d builds the transposed temporal conv. outputPadding must
// be smaller than stride or dilation (torch _output_padding 约束).
func NewConvTranspose1d[T gotorch.DType](inChannels, outChannels, kernel, stride, padding, dilation, outputPadding int, bias bool, groups int) (*ConvTranspose1d[T], error) {
	if dilation < 1 {
		return nil, fmt.Errorf("nn: conv_transpose1d dilation must be ≥1, got %d", dilation)
	}
	if err := validateGroups("conv_transpose1d", groups, inChannels, outChannels); err != nil {
		return nil, err
	}
	if outputPadding < 0 {
		return nil, fmt.Errorf("nn: conv_transpose1d output_padding must be ≥0, got %d", outputPadding)
	}
	if outputPadding >= stride && outputPadding >= dilation {
		return nil, fmt.Errorf("nn: conv_transpose1d output padding must be smaller than either stride or dilation, got output_padding=%d stride=%d dilation=%d", outputPadding, stride, dilation)
	}
	c := &ConvTranspose1d[T]{
		InChannels: inChannels, OutChannels: outChannels, Groups: groups,
		KernelSize: kernel, Stride: stride, Padding: padding,
		Dilation: dilation, OutputPadding: outputPadding,
	}
	w, err := gotorch.New(make([]T, inChannels*(outChannels/groups)*kernel), inChannels, outChannels/groups, kernel)
	if err != nil {
		return nil, fmt.Errorf("nn: conv_transpose1d weight: %w", err)
	}
	if err := KaimingUniform_(w, math.Sqrt(5)); err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	c.weight = w
	if err := c.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		fanIn := inChannels * kernel
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv_transpose1d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		fillUniform_(b, fromF64[T](-bound), fromF64[T](bound))
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		c.bias = b
		if err := c.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// Weight/Bias expose the parameters.
func (c *ConvTranspose1d[T]) Weight() *gotorch.Tensor[T] { return c.weight }
func (c *ConvTranspose1d[T]) Bias() *gotorch.Tensor[T]   { return c.bias }

// Forward validates shapes and delegates to the root functional kernel
// (weight/bias passed directly, so gradients land on the registered
// parameters).
func (c *ConvTranspose1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	if len(s) != 3 || s[1] != c.InChannels {
		return nil, fmt.Errorf("nn: conv_transpose1d expects [N,%d,L], got %v", c.InChannels, s)
	}
	return gotorch.ConvTranspose1d[T](x, c.weight, c.bias, c.Stride, c.Padding, c.Dilation, c.OutputPadding, c.Groups)
}
