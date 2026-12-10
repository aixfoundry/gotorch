package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Pooling modules: thin wrappers over the root package's graph-aware ops
// (docs 04-nn.md — "池化直接调根包函数"). Each embeds Module for
// composability inside Sequential.

// MaxPool2d is 2-D max pooling (root MaxPool2d; stride=nil → stride=kernel).
type MaxPool2d[T gotorch.DType] struct {
	Module[T]
	KernelSize [2]int
	Stride     [2]int // zero stride means stride=kernel
	Padding    int
}

// NewMaxPool2d builds the pooling module.
func NewMaxPool2d[T gotorch.DType](kernel, stride [2]int, padding int) (*MaxPool2d[T], error) {
	if kernel[0] <= 0 || kernel[1] <= 0 {
		return nil, fmt.Errorf("nn: maxpool2d kernel %v", kernel)
	}
	return &MaxPool2d[T]{KernelSize: kernel, Stride: stride, Padding: padding}, nil
}

// Forward pools x [N,C,H,W].
func (m *MaxPool2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	var stride []int
	if m.Stride[0] != 0 || m.Stride[1] != 0 {
		stride = m.Stride[:]
	}
	return gotorch.MaxPool2d(x, m.KernelSize[:], stride, m.Padding, 0)
}

// AvgPool2d is 2-D average pooling (root AvgPool2d with countIncludePad).
type AvgPool2d[T gotorch.DType] struct {
	Module[T]
	KernelSize      [2]int
	Stride          [2]int // zero stride means stride=kernel
	Padding         int
	CountIncludePad bool
}

// NewAvgPool2d builds the pooling module.
func NewAvgPool2d[T gotorch.DType](kernel, stride [2]int, padding int, countIncludePad bool) (*AvgPool2d[T], error) {
	if kernel[0] <= 0 || kernel[1] <= 0 {
		return nil, fmt.Errorf("nn: avgpool2d kernel %v", kernel)
	}
	return &AvgPool2d[T]{KernelSize: kernel, Stride: stride, Padding: padding, CountIncludePad: countIncludePad}, nil
}

// Forward pools x [N,C,H,W].
func (m *AvgPool2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	var stride []int
	if m.Stride[0] != 0 || m.Stride[1] != 0 {
		stride = m.Stride[:]
	}
	return gotorch.AvgPool2d(x, m.KernelSize[:], stride, m.Padding, 0, m.CountIncludePad)
}

// AdaptiveAvgPool2d pools to a fixed (oH,oW) (root AdaptiveAvgPool2d).
type AdaptiveAvgPool2d[T gotorch.DType] struct {
	Module[T]
	OutputSize [2]int
}

// NewAdaptiveAvgPool2d builds the adaptive pooling module.
func NewAdaptiveAvgPool2d[T gotorch.DType](outputSize [2]int) (*AdaptiveAvgPool2d[T], error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 {
		return nil, fmt.Errorf("nn: adaptiveavgpool2d output %v", outputSize)
	}
	return &AdaptiveAvgPool2d[T]{OutputSize: outputSize}, nil
}

// Forward pools x [N,C,H,W] to OutputSize.
func (m *AdaptiveAvgPool2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveAvgPool2d(x, m.OutputSize[0], m.OutputSize[1])
}

// MaxUnpool2d is the inverse of MaxPool2d (root MaxUnpool2d): Forward
// scatters a pooled tensor through Indices (set via SetIndices, normally the
// MaxPool2dWithIndices output of the paired pooling stage); OutputSize gives
// the [H,W] of the reconstruction.
type MaxUnpool2d[T gotorch.DType] struct {
	Module[T]
	OutputSize [2]int
	Indices    *gotorch.Tensor[int64]
}

// NewMaxUnpool2d builds the unpooling module.
func NewMaxUnpool2d[T gotorch.DType](outputSize [2]int) (*MaxUnpool2d[T], error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 {
		return nil, fmt.Errorf("nn: maxunpool2d output %v", outputSize)
	}
	return &MaxUnpool2d[T]{OutputSize: outputSize}, nil
}

// SetIndices stores the indices used by Forward (chainable wiring helper).
func (m *MaxUnpool2d[T]) SetIndices(idx *gotorch.Tensor[int64]) *MaxUnpool2d[T] {
	m.Indices = idx
	return m
}

// Forward unpools x [N,C,H',W'] with the stored Indices.
func (m *MaxUnpool2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if m.Indices == nil {
		return nil, fmt.Errorf("nn: maxunpool2d Forward without indices (call SetIndices)")
	}
	return gotorch.MaxUnpool2d(x, m.Indices, m.OutputSize[:])
}

// Unpool scatters a pooled tensor through explicit indices (the
// MaxPool2dWithIndices second result), overriding the stored ones.
func (m *MaxUnpool2d[T]) Unpool(x *gotorch.Tensor[T], indices *gotorch.Tensor[int64]) (*gotorch.Tensor[T], error) {
	return gotorch.MaxUnpool2d(x, indices, m.OutputSize[:])
}

// LPPool1d is 1-D L_p pooling (root LPPool1d; NormType 1 or 2).
type LPPool1d[T gotorch.DType] struct {
	Module[T]
	KernelSize int
	Stride     int // zero stride means stride=kernel
	NormType   float64
}

// NewLPPool1d builds the module; normType must be 1 or 2.
func NewLPPool1d[T gotorch.DType](kernel, stride int, normType float64) (*LPPool1d[T], error) {
	if kernel <= 0 {
		return nil, fmt.Errorf("nn: lppool1d kernel %d", kernel)
	}
	if normType != 1 && normType != 2 {
		return nil, fmt.Errorf("nn: lppool1d norm_type %v, want 1 or 2", normType)
	}
	return &LPPool1d[T]{KernelSize: kernel, Stride: stride, NormType: normType}, nil
}

// Forward pools x [N,C,L].
func (m *LPPool1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	var stride []int
	if m.Stride != 0 {
		stride = []int{m.Stride}
	}
	return gotorch.LPPool1d(x, m.NormType, []int{m.KernelSize}, stride)
}

// LPPool2d is 2-D L_p pooling (root LPPool2d; NormType 1 or 2).
type LPPool2d[T gotorch.DType] struct {
	Module[T]
	KernelSize [2]int
	Stride     [2]int // zero stride means stride=kernel
	NormType   float64
}

// NewLPPool2d builds the module; normType must be 1 or 2.
func NewLPPool2d[T gotorch.DType](kernel, stride [2]int, normType float64) (*LPPool2d[T], error) {
	if kernel[0] <= 0 || kernel[1] <= 0 {
		return nil, fmt.Errorf("nn: lppool2d kernel %v", kernel)
	}
	if normType != 1 && normType != 2 {
		return nil, fmt.Errorf("nn: lppool2d norm_type %v, want 1 or 2", normType)
	}
	return &LPPool2d[T]{KernelSize: kernel, Stride: stride, NormType: normType}, nil
}

// Forward pools x [N,C,H,W].
func (m *LPPool2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	var stride []int
	if m.Stride[0] != 0 || m.Stride[1] != 0 {
		stride = m.Stride[:]
	}
	return gotorch.LPPool2d(x, m.NormType, m.KernelSize[:], stride)
}

// MaxPool1d is 1-D max pooling (root MaxPool1d; stride zero means
// stride=kernel). FractionalMaxPool1d is skipped: torch routes the 1D form
// through the 2D kernel and it trends deprecated — the 2D module exists.
type MaxPool1d[T gotorch.DType] struct {
	Module[T]
	KernelSize int
	Stride     int // zero stride means stride=kernel
	Padding    int
	Dilation   int
}

// NewMaxPool1d builds the module.
func NewMaxPool1d[T gotorch.DType](kernel, stride, padding int) (*MaxPool1d[T], error) {
	if kernel <= 0 {
		return nil, fmt.Errorf("nn: maxpool1d kernel %d", kernel)
	}
	return &MaxPool1d[T]{KernelSize: kernel, Stride: stride, Padding: padding}, nil
}

// Forward pools x [N,C,L].
func (m *MaxPool1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	var stride []int
	if m.Stride != 0 {
		stride = []int{m.Stride}
	}
	return gotorch.MaxPool1d(x, []int{m.KernelSize}, stride, m.Padding, m.Dilation)
}

// MaxPool1dWithIndices is MaxPool1d returning the argmax indices too
// (root MaxPool1dWithIndices, F.max_pool1d_with_indices).
type MaxPool1dWithIndices[T gotorch.DType] struct {
	Module[T]
	KernelSize int
	Stride     int // zero stride means stride=kernel
	Padding    int
	Dilation   int
}

// NewMaxPool1dWithIndices builds the module.
func NewMaxPool1dWithIndices[T gotorch.DType](kernel, stride, padding int) (*MaxPool1dWithIndices[T], error) {
	if kernel <= 0 {
		return nil, fmt.Errorf("nn: maxpool1d kernel %d", kernel)
	}
	return &MaxPool1dWithIndices[T]{KernelSize: kernel, Stride: stride, Padding: padding}, nil
}

// Forward pools x [N,C,L], returning the values and per-plane argmax.
func (m *MaxPool1dWithIndices[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	var stride []int
	if m.Stride != 0 {
		stride = []int{m.Stride}
	}
	return gotorch.MaxPool1dWithIndices(x, []int{m.KernelSize}, stride, m.Padding, m.Dilation)
}

// AvgPool1d is 1-D average pooling (root AvgPool1d with countIncludePad and
// ceilMode — torch nn.AvgPool1d flags).
type AvgPool1d[T gotorch.DType] struct {
	Module[T]
	KernelSize      int
	Stride          int // zero stride means stride=kernel
	Padding         int
	CountIncludePad bool
	CeilMode        bool
}

// NewAvgPool1d builds the module.
func NewAvgPool1d[T gotorch.DType](kernel, stride, padding int, countIncludePad, ceilMode bool) (*AvgPool1d[T], error) {
	if kernel <= 0 {
		return nil, fmt.Errorf("nn: avgpool1d kernel %d", kernel)
	}
	return &AvgPool1d[T]{KernelSize: kernel, Stride: stride, Padding: padding, CountIncludePad: countIncludePad, CeilMode: ceilMode}, nil
}

// Forward pools x [N,C,L].
func (m *AvgPool1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	var stride []int
	if m.Stride != 0 {
		stride = []int{m.Stride}
	}
	return gotorch.AvgPool1d(x, []int{m.KernelSize}, stride, m.Padding, m.CountIncludePad, m.CeilMode)
}

// AdaptiveAvgPool1d pools to a fixed output length (root AdaptiveAvgPool1d).
type AdaptiveAvgPool1d[T gotorch.DType] struct {
	Module[T]
	OutputSize int
}

// NewAdaptiveAvgPool1d builds the module.
func NewAdaptiveAvgPool1d[T gotorch.DType](outputSize int) (*AdaptiveAvgPool1d[T], error) {
	if outputSize <= 0 {
		return nil, fmt.Errorf("nn: adaptiveavgpool1d output %d", outputSize)
	}
	return &AdaptiveAvgPool1d[T]{OutputSize: outputSize}, nil
}

// Forward pools x [N,C,L] to OutputSize.
func (m *AdaptiveAvgPool1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveAvgPool1d(x, m.OutputSize)
}

// AdaptiveMaxPool1d pools to a fixed output length (root AdaptiveMaxPool1d).
type AdaptiveMaxPool1d[T gotorch.DType] struct {
	Module[T]
	OutputSize int
}

// NewAdaptiveMaxPool1d builds the module.
func NewAdaptiveMaxPool1d[T gotorch.DType](outputSize int) (*AdaptiveMaxPool1d[T], error) {
	if outputSize <= 0 {
		return nil, fmt.Errorf("nn: adaptivemaxpool1d output %d", outputSize)
	}
	return &AdaptiveMaxPool1d[T]{OutputSize: outputSize}, nil
}

// Forward pools x [N,C,L] to OutputSize.
func (m *AdaptiveMaxPool1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveMaxPool1d(x, m.OutputSize)
}

// MaxUnpool1d is the inverse of MaxPool1d (root MaxUnpool1d): Forward
// scatters a pooled tensor through Indices (set via SetIndices, normally the
// MaxPool1dWithIndices output of the paired pooling stage); OutputSize gives
// the length of the reconstruction.
type MaxUnpool1d[T gotorch.DType] struct {
	Module[T]
	OutputSize int
	Indices    *gotorch.Tensor[int64]
}

// NewMaxUnpool1d builds the unpooling module.
func NewMaxUnpool1d[T gotorch.DType](outputSize int) (*MaxUnpool1d[T], error) {
	if outputSize <= 0 {
		return nil, fmt.Errorf("nn: maxunpool1d output %d", outputSize)
	}
	return &MaxUnpool1d[T]{OutputSize: outputSize}, nil
}

// SetIndices stores the indices used by Forward (chainable wiring helper).
func (m *MaxUnpool1d[T]) SetIndices(idx *gotorch.Tensor[int64]) *MaxUnpool1d[T] {
	m.Indices = idx
	return m
}

// Forward unpools x [N,C,L'] with the stored Indices.
func (m *MaxUnpool1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if m.Indices == nil {
		return nil, fmt.Errorf("nn: maxunpool1d Forward without indices (call SetIndices)")
	}
	return gotorch.MaxUnpool1d(x, m.Indices, []int{m.OutputSize})
}

// Unpool scatters a pooled tensor through explicit indices (the
// MaxPool1dWithIndices second result), overriding the stored ones.
func (m *MaxUnpool1d[T]) Unpool(x *gotorch.Tensor[T], indices *gotorch.Tensor[int64]) (*gotorch.Tensor[T], error) {
	return gotorch.MaxUnpool1d(x, indices, []int{m.OutputSize})
}

// AdaptiveMaxPool2d pools to a fixed (oH,oW) (root AdaptiveMaxPool2d).
type AdaptiveMaxPool2d[T gotorch.DType] struct {
	Module[T]
	OutputSize [2]int
}

// NewAdaptiveMaxPool2d builds the adaptive pooling module.
func NewAdaptiveMaxPool2d[T gotorch.DType](outputSize [2]int) (*AdaptiveMaxPool2d[T], error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 {
		return nil, fmt.Errorf("nn: adaptivemaxpool2d output %v", outputSize)
	}
	return &AdaptiveMaxPool2d[T]{OutputSize: outputSize}, nil
}

// Forward pools x [N,C,H,W] to OutputSize.
func (m *AdaptiveMaxPool2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveMaxPool2d(x, m.OutputSize[0], m.OutputSize[1])
}
