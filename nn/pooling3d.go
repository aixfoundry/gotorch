package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// 3-D pooling modules: thin wrappers over the root package's graph-aware ops
// (same pattern as the 2-D modules in pooling.go). Constructor argument
// shapes follow torch.nn (kernel_size, stride=None→kernel, padding, dilation,
// count_include_pad, output_size).

// MaxPool3d is 3-D max pooling (root MaxPool3d; stride=0 means stride=kernel).
type MaxPool3d[T gotorch.DType] struct {
	Module[T]
	KernelSize [3]int
	Stride     [3]int // zero stride means stride=kernel
	Padding    int
}

// NewMaxPool3d builds the pooling module.
func NewMaxPool3d[T gotorch.DType](kernel, stride [3]int, padding int) (*MaxPool3d[T], error) {
	if kernel[0] <= 0 || kernel[1] <= 0 || kernel[2] <= 0 {
		return nil, fmt.Errorf("nn: maxpool3d kernel %v", kernel)
	}
	return &MaxPool3d[T]{KernelSize: kernel, Stride: stride, Padding: padding}, nil
}

// Forward pools x [N,C,D,H,W].
func (m *MaxPool3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.MaxPool3d(x, m.KernelSize[:], nz3(m.Stride), m.Padding, 0)
}

// MaxPool3dWithIndices is MaxPool3d additionally exposing the per-output
// argmax (indices are plain data, no gradient — same contract as 2-D).
type MaxPool3dWithIndices[T gotorch.DType] struct {
	Module[T]
	KernelSize [3]int
	Stride     [3]int
	Padding    int
}

// NewMaxPool3dWithIndices builds the pooling module.
func NewMaxPool3dWithIndices[T gotorch.DType](kernel, stride [3]int, padding int) (*MaxPool3dWithIndices[T], error) {
	if kernel[0] <= 0 || kernel[1] <= 0 || kernel[2] <= 0 {
		return nil, fmt.Errorf("nn: maxpool3dwithindices kernel %v", kernel)
	}
	return &MaxPool3dWithIndices[T]{KernelSize: kernel, Stride: stride, Padding: padding}, nil
}

// Forward returns pooled x [N,C,D',H',W'] and flat per-plane indices.
func (m *MaxPool3dWithIndices[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return gotorch.MaxPool3dWithIndices(x, m.KernelSize[:], nz3(m.Stride), m.Padding, 0)
}

// AvgPool3d is 3-D average pooling (root AvgPool3d with countIncludePad).
type AvgPool3d[T gotorch.DType] struct {
	Module[T]
	KernelSize      [3]int
	Stride          [3]int // zero stride means stride=kernel
	Padding         int
	CountIncludePad bool
}

// NewAvgPool3d builds the pooling module.
func NewAvgPool3d[T gotorch.DType](kernel, stride [3]int, padding int, countIncludePad bool) (*AvgPool3d[T], error) {
	if kernel[0] <= 0 || kernel[1] <= 0 || kernel[2] <= 0 {
		return nil, fmt.Errorf("nn: avgpool3d kernel %v", kernel)
	}
	return &AvgPool3d[T]{KernelSize: kernel, Stride: stride, Padding: padding, CountIncludePad: countIncludePad}, nil
}

// Forward pools x [N,C,D,H,W].
func (m *AvgPool3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.AvgPool3d(x, m.KernelSize[:], nz3(m.Stride), m.Padding, 0, m.CountIncludePad)
}

// AdaptiveMaxPool3d pools to a fixed (oD,oH,oW) (root AdaptiveMaxPool3d).
type AdaptiveMaxPool3d[T gotorch.DType] struct {
	Module[T]
	OutputSize [3]int
}

// NewAdaptiveMaxPool3d builds the adaptive pooling module.
func NewAdaptiveMaxPool3d[T gotorch.DType](outputSize [3]int) (*AdaptiveMaxPool3d[T], error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 || outputSize[2] <= 0 {
		return nil, fmt.Errorf("nn: adaptivemaxpool3d output %v", outputSize)
	}
	return &AdaptiveMaxPool3d[T]{OutputSize: outputSize}, nil
}

// Forward pools x [N,C,D,H,W] to OutputSize.
func (m *AdaptiveMaxPool3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveMaxPool3d(x, m.OutputSize[0], m.OutputSize[1], m.OutputSize[2])
}

// AdaptiveAvgPool3d pools to a fixed (oD,oH,oW) (root AdaptiveAvgPool3d).
type AdaptiveAvgPool3d[T gotorch.DType] struct {
	Module[T]
	OutputSize [3]int
}

// NewAdaptiveAvgPool3d builds the adaptive pooling module.
func NewAdaptiveAvgPool3d[T gotorch.DType](outputSize [3]int) (*AdaptiveAvgPool3d[T], error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 || outputSize[2] <= 0 {
		return nil, fmt.Errorf("nn: adaptiveavgpool3d output %v", outputSize)
	}
	return &AdaptiveAvgPool3d[T]{OutputSize: outputSize}, nil
}

// Forward pools x [N,C,D,H,W] to OutputSize.
func (m *AdaptiveAvgPool3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveAvgPool3d(x, m.OutputSize[0], m.OutputSize[1], m.OutputSize[2])
}

// MaxUnpool3d is the inverse of MaxPool3d (root MaxUnpool3d): Forward
// scatters a pooled tensor through Indices (set via SetIndices, normally the
// MaxPool3dWithIndices output of the paired pooling stage); OutputSize gives
// the [D,H,W] of the reconstruction.
type MaxUnpool3d[T gotorch.DType] struct {
	Module[T]
	OutputSize [3]int
	Indices    *gotorch.Tensor[int64]
}

// NewMaxUnpool3d builds the unpooling module.
func NewMaxUnpool3d[T gotorch.DType](outputSize [3]int) (*MaxUnpool3d[T], error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 || outputSize[2] <= 0 {
		return nil, fmt.Errorf("nn: maxunpool3d output %v", outputSize)
	}
	return &MaxUnpool3d[T]{OutputSize: outputSize}, nil
}

// SetIndices stores the indices used by Forward (chainable wiring helper).
func (m *MaxUnpool3d[T]) SetIndices(idx *gotorch.Tensor[int64]) *MaxUnpool3d[T] {
	m.Indices = idx
	return m
}

// Forward unpools x [N,C,D',H',W'] with the stored Indices.
func (m *MaxUnpool3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if m.Indices == nil {
		return nil, fmt.Errorf("nn: maxunpool3d Forward without indices (call SetIndices)")
	}
	return gotorch.MaxUnpool3d(x, m.Indices, m.OutputSize[:])
}

// Unpool scatters a pooled tensor through explicit indices (the
// MaxPool3dWithIndices second result), overriding the stored ones.
func (m *MaxUnpool3d[T]) Unpool(x *gotorch.Tensor[T], indices *gotorch.Tensor[int64]) (*gotorch.Tensor[T], error) {
	return gotorch.MaxUnpool3d(x, indices, m.OutputSize[:])
}

// nz3 is stride-or-nil for [3]int (zero entry means stride=kernel).
func nz3(s [3]int) []int {
	if s[0] == 0 || s[1] == 0 || s[2] == 0 {
		return nil
	}
	return s[:]
}

// LPPool3d is 3-D L_p pooling (root LPPool3d; NormType 1 or 2).
type LPPool3d[T gotorch.DType] struct {
	Module[T]
	KernelSize [3]int
	Stride     [3]int // zero stride means stride=kernel
	NormType   float64
}

// NewLPPool3d builds the module; normType must be 1 or 2.
func NewLPPool3d[T gotorch.DType](kernel, stride [3]int, normType float64) (*LPPool3d[T], error) {
	if kernel[0] <= 0 || kernel[1] <= 0 || kernel[2] <= 0 {
		return nil, fmt.Errorf("nn: lppool3d kernel %v", kernel)
	}
	if normType != 1 && normType != 2 {
		return nil, fmt.Errorf("nn: lppool3d norm_type %v, want 1 or 2", normType)
	}
	return &LPPool3d[T]{KernelSize: kernel, Stride: stride, NormType: normType}, nil
}

// Forward pools x [N,C,D,H,W].
func (m *LPPool3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.LPPool3d(x, m.NormType, m.KernelSize[:], nz3(m.Stride))
}
