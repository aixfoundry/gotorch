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
type MaxPool3d struct {
	Module
	KernelSize [3]int
	Stride     [3]int // zero stride means stride=kernel
	Padding    int
}

// NewMaxPool3d builds the pooling module.
func NewMaxPool3d(kernel, stride [3]int, padding int) (*MaxPool3d, error) {
	if kernel[0] <= 0 || kernel[1] <= 0 || kernel[2] <= 0 {
		return nil, fmt.Errorf("nn: maxpool3d kernel %v", kernel)
	}
	return &MaxPool3d{KernelSize: kernel, Stride: stride, Padding: padding}, nil
}

// Forward pools x [N,C,D,H,W].
func (m *MaxPool3d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.MaxPool3d(x, m.KernelSize[:], nz3(m.Stride), m.Padding, 0)
}

// MaxPool3dWithIndices is MaxPool3d additionally exposing the per-output
// argmax (indices are plain data, no gradient — same contract as 2-D).
type MaxPool3dWithIndices struct {
	Module
	KernelSize [3]int
	Stride     [3]int
	Padding    int
}

// NewMaxPool3dWithIndices builds the pooling module.
func NewMaxPool3dWithIndices(kernel, stride [3]int, padding int) (*MaxPool3dWithIndices, error) {
	if kernel[0] <= 0 || kernel[1] <= 0 || kernel[2] <= 0 {
		return nil, fmt.Errorf("nn: maxpool3dwithindices kernel %v", kernel)
	}
	return &MaxPool3dWithIndices{KernelSize: kernel, Stride: stride, Padding: padding}, nil
}

// Forward returns pooled x [N,C,D',H',W'] and flat per-plane indices.
func (m *MaxPool3dWithIndices) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[int64], error) {
	return gotorch.MaxPool3dWithIndices(x, m.KernelSize[:], nz3(m.Stride), m.Padding, 0)
}

// AvgPool3d is 3-D average pooling (root AvgPool3d with countIncludePad).
type AvgPool3d struct {
	Module
	KernelSize      [3]int
	Stride          [3]int // zero stride means stride=kernel
	Padding         int
	CountIncludePad bool
}

// NewAvgPool3d builds the pooling module.
func NewAvgPool3d(kernel, stride [3]int, padding int, countIncludePad bool) (*AvgPool3d, error) {
	if kernel[0] <= 0 || kernel[1] <= 0 || kernel[2] <= 0 {
		return nil, fmt.Errorf("nn: avgpool3d kernel %v", kernel)
	}
	return &AvgPool3d{KernelSize: kernel, Stride: stride, Padding: padding, CountIncludePad: countIncludePad}, nil
}

// Forward pools x [N,C,D,H,W].
func (m *AvgPool3d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.AvgPool3d(x, m.KernelSize[:], nz3(m.Stride), m.Padding, 0, m.CountIncludePad)
}

// AdaptiveMaxPool3d pools to a fixed (oD,oH,oW) (root AdaptiveMaxPool3d).
type AdaptiveMaxPool3d struct {
	Module
	OutputSize [3]int
}

// NewAdaptiveMaxPool3d builds the adaptive pooling module.
func NewAdaptiveMaxPool3d(outputSize [3]int) (*AdaptiveMaxPool3d, error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 || outputSize[2] <= 0 {
		return nil, fmt.Errorf("nn: adaptivemaxpool3d output %v", outputSize)
	}
	return &AdaptiveMaxPool3d{OutputSize: outputSize}, nil
}

// Forward pools x [N,C,D,H,W] to OutputSize.
func (m *AdaptiveMaxPool3d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.AdaptiveMaxPool3d(x, m.OutputSize[0], m.OutputSize[1], m.OutputSize[2])
}

// AdaptiveAvgPool3d pools to a fixed (oD,oH,oW) (root AdaptiveAvgPool3d).
type AdaptiveAvgPool3d struct {
	Module
	OutputSize [3]int
}

// NewAdaptiveAvgPool3d builds the adaptive pooling module.
func NewAdaptiveAvgPool3d(outputSize [3]int) (*AdaptiveAvgPool3d, error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 || outputSize[2] <= 0 {
		return nil, fmt.Errorf("nn: adaptiveavgpool3d output %v", outputSize)
	}
	return &AdaptiveAvgPool3d{OutputSize: outputSize}, nil
}

// Forward pools x [N,C,D,H,W] to OutputSize.
func (m *AdaptiveAvgPool3d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.AdaptiveAvgPool3d(x, m.OutputSize[0], m.OutputSize[1], m.OutputSize[2])
}

// MaxUnpool3d is the inverse of MaxPool3d (root MaxUnpool3d): Forward
// scatters a pooled tensor through Indices (set via SetIndices, normally the
// MaxPool3dWithIndices output of the paired pooling stage); OutputSize gives
// the [D,H,W] of the reconstruction.
type MaxUnpool3d struct {
	Module
	OutputSize [3]int
	Indices    *gotorch.Tensor[int64]
}

// NewMaxUnpool3d builds the unpooling module.
func NewMaxUnpool3d(outputSize [3]int) (*MaxUnpool3d, error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 || outputSize[2] <= 0 {
		return nil, fmt.Errorf("nn: maxunpool3d output %v", outputSize)
	}
	return &MaxUnpool3d{OutputSize: outputSize}, nil
}

// SetIndices stores the indices used by Forward (chainable wiring helper).
func (m *MaxUnpool3d) SetIndices(idx *gotorch.Tensor[int64]) *MaxUnpool3d {
	m.Indices = idx
	return m
}

// Forward unpools x [N,C,D',H',W'] with the stored Indices.
func (m *MaxUnpool3d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if m.Indices == nil {
		return nil, fmt.Errorf("nn: maxunpool3d Forward without indices (call SetIndices)")
	}
	return gotorch.MaxUnpool3d(x, m.Indices, m.OutputSize[:])
}

// Unpool scatters a pooled tensor through explicit indices (the
// MaxPool3dWithIndices second result), overriding the stored ones.
func (m *MaxUnpool3d) Unpool(x *gotorch.Tensor[float32], indices *gotorch.Tensor[int64]) (*gotorch.Tensor[float32], error) {
	return gotorch.MaxUnpool3d(x, indices, m.OutputSize[:])
}

// nz3 is stride-or-nil for [3]int (zero entry means stride=kernel).
func nz3(s [3]int) []int {
	if s[0] == 0 || s[1] == 0 || s[2] == 0 {
		return nil
	}
	return s[:]
}
