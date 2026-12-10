package nn

// Lazy 模块家族（torch/nn/modules/lazy.py）：参数形状在首次 forward 时才
// 由输入形状确定。与 torch materialize() 的差异：torch 在 materialize 后把
// 参数就地写入原 module 属性（state_dict 即含 weight）；本实现把 Lazy 参数
// 寄宿在内部委托 module 上，Uninitialized 状态下 Module.Parameters /
// Buffers / StateDict 枚举为空（跳过未材化条目，见 lazyShell 注释）——
// 调用方在首次 forward 后经 Inner() 访问真实参数表。
//
// 探针（torch 2.12.1 CPU）：LazyLinear(5) 过 [N,7] 输入后 weight [5,7]、
// bias [5]；LazyConv2d(4, k=3) 过 [N,3,8,8] 后 weight [4,3,3,3]；LazyBatchNorm2d
// 过 [N,C,H,W] 后 weight/running_mean [C]、num_batches_tracked []；
// LazyInstanceNorm2d(affine, track) 同构。二次 forward 复用同一参数（指针
// 稳定），梯度经由委托 module 的 Custom 节点直达参数。

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// lazyShell is the shared thin shell every Lazy module embeds: the deferred
// delegate (nil until the first Forward materializes it) plus the dtype
// carrier Module for Train/ZeroGrad recursion.
type lazyShell[T gotorch.DType] struct {
	Module[T]
	inner moduleLike[T] // nil while uninitialized
}

// moduleLike is the delegate surface the shells need (Forward plus the
// embedded Module for Train recursion). Concrete *Linear[T] etc. satisfy it.
type moduleLike[T gotorch.DType] interface {
	Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error)
	modulePtr() *Module[T]
}

// Inner exposes the materialized delegate (nil while uninitialized). After
// the first Forward the caller reaches the real parameter table through it
// (see the file-level torch materialize divergence note).
func (s *lazyShell[T]) Inner() moduleLike[T] { return s.inner }

// Train recurses over the shell registry; the delegate joins once built.
func (s *lazyShell[T]) Train(mode bool) {
	s.Module.Training = mode
	if s.inner != nil {
		s.inner.modulePtr().Train(mode)
	}
}

// materialize builds the delegate on first use; later calls are no-ops so
// the second Forward reuses the same parameters (pointer-stable). The shell's
// training flag propagates to the delegate (it is created after any
// Train(true), unlike torch where flags live on the module itself).
func (s *lazyShell[T]) materialize(build func() (moduleLike[T], error)) error {
	if s.inner != nil {
		return nil
	}
	m, err := build()
	if err != nil {
		return err
	}
	m.modulePtr().Train(s.Training)
	s.inner = m
	s.Module.RegisterModule("inner", m.modulePtr())
	return nil
}

// forward delegates through the built module.
func (s *lazyShell[T]) forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if s.inner == nil {
		return nil, fmt.Errorf("nn: lazy module uninitialized: call Forward first")
	}
	return s.inner.Forward(x)
}

// LazyLinear defers Linear's in_features to the first Forward
// (torch/nn/modules/linear.py LazyLinear). Equivalent output to Linear after
// materialization (pinned: LazyLinear(x) == Linear with same weights).
type LazyLinear[T gotorch.DType] struct {
	lazyShell[T]
	OutFeatures int
	withBias    bool
}

// NewLazyLinear builds an out_features-wide lazy affine layer.
func NewLazyLinear[T gotorch.DType](outFeatures int, bias bool) (*LazyLinear[T], error) {
	if outFeatures < 1 {
		return nil, fmt.Errorf("nn: lazy_linear out_features must be ≥1, got %d", outFeatures)
	}
	return &LazyLinear[T]{OutFeatures: outFeatures, withBias: bias}, nil
}

// Forward materializes the delegate Linear on the first call (in_features =
// x.shape[-1], torch lazy.py:127-140) and delegates afterwards.
func (l *LazyLinear[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := l.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) < 2 {
			return nil, fmt.Errorf("nn: lazy_linear expects rank ≥2 input, got %v", s)
		}
		return NewLinear[T](s[len(s)-1], l.OutFeatures, l.withBias)
	}); err != nil {
		return nil, err
	}
	return l.forward(x)
}

// convLazySpec carries the geometry a lazy conv needs once in_channels is
// known (shared by LazyConv1d/2d/3d and the transposed variants).
type convLazySpec[T gotorch.DType] struct {
	outChannels int
	bias        bool
	groups      int
}

// LazyConv1d defers in_channels to the first Forward (torch lazy.py:199-216).
type LazyConv1d[T gotorch.DType] struct {
	lazyShell[T]
	convLazySpec[T]
	KernelSize, Stride, Padding, Dilation int
}

// NewLazyConv1d builds a lazy temporal conv (delegate Conv1d).
func NewLazyConv1d[T gotorch.DType](outChannels, kernel, stride, padding, dilation int, bias bool, groups int) (*LazyConv1d[T], error) {
	return &LazyConv1d[T]{convLazySpec: convLazySpec[T]{outChannels, bias, groups},
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation}, nil
}

// Forward materializes the delegate Conv1d with in_channels = x.shape[1].
func (c *LazyConv1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := c.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 3 {
			return nil, fmt.Errorf("nn: lazy_conv1d expects [N,C,L], got %v", s)
		}
		return NewConv1d[T](s[1], c.outChannels, c.KernelSize, c.Stride, c.Padding, c.Dilation, c.bias, c.groups)
	}); err != nil {
		return nil, err
	}
	return c.forward(x)
}

// LazyConv2d defers in_channels to the first Forward (torch lazy.py:199-216).
type LazyConv2d[T gotorch.DType] struct {
	lazyShell[T]
	convLazySpec[T]
	KernelSize, Stride, Padding, Dilation [2]int
}

// NewLazyConv2d builds a lazy spatial conv (delegate Conv2d).
func NewLazyConv2d[T gotorch.DType](outChannels int, kernel, stride, padding, dilation [2]int, bias bool, groups int) (*LazyConv2d[T], error) {
	return &LazyConv2d[T]{convLazySpec: convLazySpec[T]{outChannels, bias, groups},
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation}, nil
}

// Forward materializes the delegate Conv2d with in_channels = x.shape[1].
func (c *LazyConv2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := c.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 4 {
			return nil, fmt.Errorf("nn: lazy_conv2d expects [N,C,H,W], got %v", s)
		}
		return NewConv2d[T](s[1], c.outChannels, c.KernelSize, c.Stride, c.Padding, c.Dilation, c.bias, c.groups)
	}); err != nil {
		return nil, err
	}
	return c.forward(x)
}

// LazyConv3d defers in_channels to the first Forward (torch lazy.py:199-216).
type LazyConv3d[T gotorch.DType] struct {
	lazyShell[T]
	convLazySpec[T]
	KernelSize, Stride, Padding, Dilation [3]int
}

// NewLazyConv3d builds a lazy volumetric conv (delegate Conv3d).
func NewLazyConv3d[T gotorch.DType](outChannels int, kernel, stride, padding, dilation [3]int, bias bool, groups int) (*LazyConv3d[T], error) {
	return &LazyConv3d[T]{convLazySpec: convLazySpec[T]{outChannels, bias, groups},
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation}, nil
}

// Forward materializes the delegate Conv3d with in_channels = x.shape[1].
func (c *LazyConv3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := c.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 5 {
			return nil, fmt.Errorf("nn: lazy_conv3d expects [N,C,D,H,W], got %v", s)
		}
		return NewConv3d[T](s[1], c.outChannels, c.KernelSize, c.Stride, c.Padding, c.Dilation, c.bias, c.groups)
	}); err != nil {
		return nil, err
	}
	return c.forward(x)
}

// LazyConvTranspose1d defers in_channels to the first Forward
// (torch lazy.py:219-232). Delegate ConvTranspose1d is a plain struct over
// the root functional kernel, so the shell builds it directly (no New…
// constructor exists in nn).
type LazyConvTranspose1d[T gotorch.DType] struct {
	lazyShell[T]
	convLazySpec[T]
	KernelSize, Stride, Padding, Dilation, OutputPadding int
}

// NewLazyConvTranspose1d builds a lazy transposed temporal conv.
func NewLazyConvTranspose1d[T gotorch.DType](outChannels, kernel, stride, padding, dilation, outputPadding int, bias bool, groups int) (*LazyConvTranspose1d[T], error) {
	return &LazyConvTranspose1d[T]{convLazySpec: convLazySpec[T]{outChannels, bias, groups},
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation, OutputPadding: outputPadding}, nil
}

// Forward materializes the delegate with in_channels = x.shape[1]. Weight
// keeps the torch transposed layout [inC, outC/groups, k] with the same
// kaiming_uniform_(a=√5) init as the eager constructors.
func (c *LazyConvTranspose1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := c.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 3 {
			return nil, fmt.Errorf("nn: lazy_conv_transpose1d expects [N,C,L], got %v", s)
		}
		return NewConvTranspose1d[T](s[1], c.outChannels, c.KernelSize, c.Stride, c.Padding, c.Dilation, c.OutputPadding, c.bias, c.groups)

	}); err != nil {
		return nil, err
	}
	return c.forward(x)
}

// LazyConvTranspose2d defers in_channels to the first Forward.
type LazyConvTranspose2d[T gotorch.DType] struct {
	lazyShell[T]
	convLazySpec[T]
	KernelSize, Stride, Padding, Dilation, OutputPadding [2]int
}

// NewLazyConvTranspose2d builds a lazy transposed spatial conv
// (delegate ConvTranspose2d).
func NewLazyConvTranspose2d[T gotorch.DType](outChannels int, kernel, stride, padding, dilation, outputPadding [2]int, bias bool) (*LazyConvTranspose2d[T], error) {
	return &LazyConvTranspose2d[T]{convLazySpec: convLazySpec[T]{outChannels, bias, 1},
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation, OutputPadding: outputPadding}, nil
}

// Forward materializes the delegate ConvTranspose2d with in_channels = x.shape[1].
func (c *LazyConvTranspose2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := c.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 4 {
			return nil, fmt.Errorf("nn: lazy_conv_transpose2d expects [N,C,H,W], got %v", s)
		}
		return NewConvTranspose2d[T](s[1], c.outChannels, c.KernelSize, c.Stride, c.Padding, c.Dilation, c.OutputPadding, c.bias)
	}); err != nil {
		return nil, err
	}
	return c.forward(x)
}

// LazyConvTranspose3d defers in_channels to the first Forward.
type LazyConvTranspose3d[T gotorch.DType] struct {
	lazyShell[T]
	convLazySpec[T]
	KernelSize, Stride, Padding, Dilation, OutputPadding [3]int
}

// NewLazyConvTranspose3d builds a lazy transposed volumetric conv
// (delegate ConvTranspose3d).
func NewLazyConvTranspose3d[T gotorch.DType](outChannels int, kernel, stride, padding, dilation, outputPadding [3]int, bias bool, groups int) (*LazyConvTranspose3d[T], error) {
	return &LazyConvTranspose3d[T]{convLazySpec: convLazySpec[T]{outChannels, bias, groups},
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation, OutputPadding: outputPadding}, nil
}

// Forward materializes the delegate ConvTranspose3d with in_channels = x.shape[1].
func (c *LazyConvTranspose3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := c.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 5 {
			return nil, fmt.Errorf("nn: lazy_conv_transpose3d expects [N,C,D,H,W], got %v", s)
		}
		return NewConvTranspose3d[T](s[1], c.outChannels, c.KernelSize, c.Stride, c.Padding, c.Dilation, c.OutputPadding, c.bias, c.groups)
	}); err != nil {
		return nil, err
	}
	return c.forward(x)
}

// lazyNormSpec carries the norm options resolved once C is known.
type lazyNormSpec[T gotorch.DType] struct {
	momentum, eps     float64
	affine            bool
	trackRunningStats bool
}

// LazyBatchNorm1d defers num_features to the first Forward
// (torch lazy.py:235-253).
type LazyBatchNorm1d[T gotorch.DType] struct {
	lazyShell[T]
	lazyNormSpec[T]
}

// NewLazyBatchNorm1d builds a lazy 1-D batch norm (delegate BatchNorm1d).
// momentum/eps 0 select the torch defaults 0.1/1e-5.
func NewLazyBatchNorm1d[T gotorch.DType](momentum, eps float64) (*LazyBatchNorm1d[T], error) {
	return &LazyBatchNorm1d[T]{lazyNormSpec: lazyNormSpec[T]{momentum, eps, true, true}}, nil
}

// Forward materializes the delegate with num_features = x.shape[1]
// ([N,C] or [N,C,L] like BatchNorm1d).
func (b *LazyBatchNorm1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := b.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) < 2 {
			return nil, fmt.Errorf("nn: lazy_batchnorm1d expects rank ≥2 input, got %v", s)
		}
		return NewBatchNorm1d[T](s[1], b.momentum, b.eps)
	}); err != nil {
		return nil, err
	}
	return b.forward(x)
}

// LazyBatchNorm2d defers num_features to the first Forward.
type LazyBatchNorm2d[T gotorch.DType] struct {
	lazyShell[T]
	lazyNormSpec[T]
}

// NewLazyBatchNorm2d builds a lazy 2-D batch norm (delegate BatchNorm2d).
func NewLazyBatchNorm2d[T gotorch.DType](momentum, eps float64) (*LazyBatchNorm2d[T], error) {
	return &LazyBatchNorm2d[T]{lazyNormSpec: lazyNormSpec[T]{momentum, eps, true, true}}, nil
}

// Forward materializes the delegate with num_features = x.shape[1].
func (b *LazyBatchNorm2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := b.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 4 {
			return nil, fmt.Errorf("nn: lazy_batchnorm2d expects [N,C,H,W], got %v", s)
		}
		return NewBatchNorm2d[T](s[1], b.momentum, b.eps)
	}); err != nil {
		return nil, err
	}
	return b.forward(x)
}

// LazyBatchNorm3d defers num_features to the first Forward.
type LazyBatchNorm3d[T gotorch.DType] struct {
	lazyShell[T]
	lazyNormSpec[T]
}

// NewLazyBatchNorm3d builds a lazy 3-D batch norm (delegate BatchNorm3d).
func NewLazyBatchNorm3d[T gotorch.DType](momentum, eps float64) (*LazyBatchNorm3d[T], error) {
	return &LazyBatchNorm3d[T]{lazyNormSpec: lazyNormSpec[T]{momentum, eps, true, true}}, nil
}

// Forward materializes the delegate with num_features = x.shape[1].
func (b *LazyBatchNorm3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := b.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 5 {
			return nil, fmt.Errorf("nn: lazy_batchnorm3d expects [N,C,D,H,W], got %v", s)
		}
		return NewBatchNorm3d[T](s[1], b.momentum, b.eps)
	}); err != nil {
		return nil, err
	}
	return b.forward(x)
}

// LazyInstanceNorm1d defers num_features to the first Forward
// (torch lazy.py:256-275).
type LazyInstanceNorm1d[T gotorch.DType] struct {
	lazyShell[T]
	lazyNormSpec[T]
}

// NewLazyInstanceNorm1d builds a lazy 1-D instance norm (delegate
// InstanceNorm1d).
func NewLazyInstanceNorm1d[T gotorch.DType](momentum, eps float64, affine, trackRunningStats bool) (*LazyInstanceNorm1d[T], error) {
	return &LazyInstanceNorm1d[T]{lazyNormSpec: lazyNormSpec[T]{momentum, eps, affine, trackRunningStats}}, nil
}

// Forward materializes the delegate with num_features = x.shape[1].
func (m *LazyInstanceNorm1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := m.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 3 {
			return nil, fmt.Errorf("nn: lazy_instancenorm1d expects [N,C,L], got %v", s)
		}
		return NewInstanceNorm1d[T](s[1], m.momentum, m.eps, m.affine, m.trackRunningStats)
	}); err != nil {
		return nil, err
	}
	return m.forward(x)
}

// LazyInstanceNorm2d defers num_features to the first Forward.
type LazyInstanceNorm2d[T gotorch.DType] struct {
	lazyShell[T]
	lazyNormSpec[T]
}

// NewLazyInstanceNorm2d builds a lazy 2-D instance norm (delegate
// InstanceNorm2d).
func NewLazyInstanceNorm2d[T gotorch.DType](momentum, eps float64, affine, trackRunningStats bool) (*LazyInstanceNorm2d[T], error) {
	return &LazyInstanceNorm2d[T]{lazyNormSpec: lazyNormSpec[T]{momentum, eps, affine, trackRunningStats}}, nil
}

// Forward materializes the delegate with num_features = x.shape[1].
func (m *LazyInstanceNorm2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := m.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 4 {
			return nil, fmt.Errorf("nn: lazy_instancenorm2d expects [N,C,H,W], got %v", s)
		}
		return NewInstanceNorm2d[T](s[1], m.momentum, m.eps, m.affine, m.trackRunningStats)
	}); err != nil {
		return nil, err
	}
	return m.forward(x)
}

// LazyInstanceNorm3d defers num_features to the first Forward.
type LazyInstanceNorm3d[T gotorch.DType] struct {
	lazyShell[T]
	lazyNormSpec[T]
}

// NewLazyInstanceNorm3d builds a lazy 3-D instance norm (delegate
// InstanceNorm3d).
func NewLazyInstanceNorm3d[T gotorch.DType](momentum, eps float64, affine, trackRunningStats bool) (*LazyInstanceNorm3d[T], error) {
	return &LazyInstanceNorm3d[T]{lazyNormSpec: lazyNormSpec[T]{momentum, eps, affine, trackRunningStats}}, nil
}

// Forward materializes the delegate with num_features = x.shape[1].
func (m *LazyInstanceNorm3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if err := m.materialize(func() (moduleLike[T], error) {
		s := x.Shape()
		if len(s) != 5 {
			return nil, fmt.Errorf("nn: lazy_instancenorm3d expects [N,C,D,H,W], got %v", s)
		}
		return NewInstanceNorm3d[T](s[1], m.momentum, m.eps, m.affine, m.trackRunningStats)
	}); err != nil {
		return nil, err
	}
	return m.forward(x)
}
