package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Pooling modules: thin wrappers over the root package's graph-aware ops
// (docs 04-nn.md — "池化直接调根包函数"). Each embeds Module for
// composability inside Sequential.

// MaxPool2d is 2-D max pooling (root MaxPool2d; stride=nil → stride=kernel).
type MaxPool2d struct {
	Module
	KernelSize [2]int
	Stride     [2]int // zero stride means stride=kernel
	Padding    int
}

// NewMaxPool2d builds the pooling module.
func NewMaxPool2d(kernel, stride [2]int, padding int) (*MaxPool2d, error) {
	if kernel[0] <= 0 || kernel[1] <= 0 {
		return nil, fmt.Errorf("nn: maxpool2d kernel %v", kernel)
	}
	return &MaxPool2d{KernelSize: kernel, Stride: stride, Padding: padding}, nil
}

// Forward pools x [N,C,H,W].
func (m *MaxPool2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	var stride []int
	if m.Stride[0] != 0 || m.Stride[1] != 0 {
		stride = m.Stride[:]
	}
	return gotorch.MaxPool2d(x, m.KernelSize[:], stride, m.Padding, 0)
}

// AvgPool2d is 2-D average pooling (root AvgPool2d with countIncludePad).
type AvgPool2d struct {
	Module
	KernelSize      [2]int
	Stride          [2]int // zero stride means stride=kernel
	Padding         int
	CountIncludePad bool
}

// NewAvgPool2d builds the pooling module.
func NewAvgPool2d(kernel, stride [2]int, padding int, countIncludePad bool) (*AvgPool2d, error) {
	if kernel[0] <= 0 || kernel[1] <= 0 {
		return nil, fmt.Errorf("nn: avgpool2d kernel %v", kernel)
	}
	return &AvgPool2d{KernelSize: kernel, Stride: stride, Padding: padding, CountIncludePad: countIncludePad}, nil
}

// Forward pools x [N,C,H,W].
func (m *AvgPool2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	var stride []int
	if m.Stride[0] != 0 || m.Stride[1] != 0 {
		stride = m.Stride[:]
	}
	return gotorch.AvgPool2d(x, m.KernelSize[:], stride, m.Padding, 0, m.CountIncludePad)
}

// AdaptiveAvgPool2d pools to a fixed (oH,oW) (root AdaptiveAvgPool2d).
type AdaptiveAvgPool2d struct {
	Module
	OutputSize [2]int
}

// NewAdaptiveAvgPool2d builds the adaptive pooling module.
func NewAdaptiveAvgPool2d(outputSize [2]int) (*AdaptiveAvgPool2d, error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 {
		return nil, fmt.Errorf("nn: adaptiveavgpool2d output %v", outputSize)
	}
	return &AdaptiveAvgPool2d{OutputSize: outputSize}, nil
}

// Forward pools x [N,C,H,W] to OutputSize.
func (m *AdaptiveAvgPool2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.AdaptiveAvgPool2d(x, m.OutputSize[0], m.OutputSize[1])
}

// MaxUnpool2d is the inverse of MaxPool2d (root MaxUnpool2d): Forward
// scatters a pooled tensor through Indices (set via SetIndices, normally the
// MaxPool2dWithIndices output of the paired pooling stage); OutputSize gives
// the [H,W] of the reconstruction.
type MaxUnpool2d struct {
	Module
	OutputSize [2]int
	Indices    *gotorch.Tensor[int64]
}

// NewMaxUnpool2d builds the unpooling module.
func NewMaxUnpool2d(outputSize [2]int) (*MaxUnpool2d, error) {
	if outputSize[0] <= 0 || outputSize[1] <= 0 {
		return nil, fmt.Errorf("nn: maxunpool2d output %v", outputSize)
	}
	return &MaxUnpool2d{OutputSize: outputSize}, nil
}

// SetIndices stores the indices used by Forward (chainable wiring helper).
func (m *MaxUnpool2d) SetIndices(idx *gotorch.Tensor[int64]) *MaxUnpool2d {
	m.Indices = idx
	return m
}

// Forward unpools x [N,C,H',W'] with the stored Indices.
func (m *MaxUnpool2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if m.Indices == nil {
		return nil, fmt.Errorf("nn: maxunpool2d Forward without indices (call SetIndices)")
	}
	return gotorch.MaxUnpool2d(x, m.Indices, m.OutputSize[:])
}

// Unpool scatters a pooled tensor through explicit indices (the
// MaxPool2dWithIndices second result), overriding the stored ones.
func (m *MaxUnpool2d) Unpool(x *gotorch.Tensor[float32], indices *gotorch.Tensor[int64]) (*gotorch.Tensor[float32], error) {
	return gotorch.MaxUnpool2d(x, indices, m.OutputSize[:])
}

// LPPool1d is 1-D L_p pooling (root LPPool1d; NormType 1 or 2).
type LPPool1d struct {
	Module
	KernelSize int
	Stride     int // zero stride means stride=kernel
	NormType   float64
}

// NewLPPool1d builds the module; normType must be 1 or 2.
func NewLPPool1d(kernel, stride int, normType float64) (*LPPool1d, error) {
	if kernel <= 0 {
		return nil, fmt.Errorf("nn: lppool1d kernel %d", kernel)
	}
	if normType != 1 && normType != 2 {
		return nil, fmt.Errorf("nn: lppool1d norm_type %v, want 1 or 2", normType)
	}
	return &LPPool1d{KernelSize: kernel, Stride: stride, NormType: normType}, nil
}

// Forward pools x [N,C,L].
func (m *LPPool1d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	var stride []int
	if m.Stride != 0 {
		stride = []int{m.Stride}
	}
	return gotorch.LPPool1d(x, m.NormType, []int{m.KernelSize}, stride)
}

// LPPool2d is 2-D L_p pooling (root LPPool2d; NormType 1 or 2).
type LPPool2d struct {
	Module
	KernelSize [2]int
	Stride     [2]int // zero stride means stride=kernel
	NormType   float64
}

// NewLPPool2d builds the module; normType must be 1 or 2.
func NewLPPool2d(kernel, stride [2]int, normType float64) (*LPPool2d, error) {
	if kernel[0] <= 0 || kernel[1] <= 0 {
		return nil, fmt.Errorf("nn: lppool2d kernel %v", kernel)
	}
	if normType != 1 && normType != 2 {
		return nil, fmt.Errorf("nn: lppool2d norm_type %v, want 1 or 2", normType)
	}
	return &LPPool2d{KernelSize: kernel, Stride: stride, NormType: normType}, nil
}

// Forward pools x [N,C,H,W].
func (m *LPPool2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	var stride []int
	if m.Stride[0] != 0 || m.Stride[1] != 0 {
		stride = m.Stride[:]
	}
	return gotorch.LPPool2d(x, m.NormType, m.KernelSize[:], stride)
}
