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
