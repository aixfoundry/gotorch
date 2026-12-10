package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Bilinear is y = x1ᵀW x2 + b per batch slot (torch/nn/modules/linear.py
// Bilinear): x1 [N,*,in1Features], x2 [N,*,in2Features], W
// [outFeatures,in1Features,in2Features], b [outFeatures]. Init matches
// linear.py reset_parameters: kaiming_uniform_(W, a=√5) over fan_in =
// in1·in2, bias U(±1/√fan_in).
type Bilinear[T gotorch.DType] struct {
	Module[T]
	In1Features, In2Features, OutFeatures int
	withBias                              bool
	weight, bias                          *gotorch.Tensor[T]
}

// NewBilinear builds an (in1,in2)→out bilinear layer. The dtype is
// explicit: NewBilinear[float32](...) for the classic model.
func NewBilinear[T gotorch.DType](in1Features, in2Features, outFeatures int, bias bool) (*Bilinear[T], error) {
	m := &Bilinear[T]{
		In1Features: in1Features, In2Features: in2Features, OutFeatures: outFeatures,
		withBias: bias,
	}
	fanIn := in1Features * in2Features
	w, err := gotorch.New(make([]T, outFeatures*fanIn), outFeatures, in1Features, in2Features)
	if err != nil {
		return nil, fmt.Errorf("nn: bilinear weight: %w", err)
	}
	if err := initx.KaimingUniform_(w, math.Sqrt(5)); err != nil { // linear.py: a=math.sqrt(5)
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	m.weight = w
	if err := m.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		b, err := gotorch.New(make([]T, outFeatures), outFeatures)
		if err != nil {
			return nil, fmt.Errorf("nn: bilinear bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		initx.Uniform_(b, -bound, bound)
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		m.bias = b
		if err := m.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Weight exposes the weight tensor ([out,in1,in2]).
func (m *Bilinear[T]) Weight() *gotorch.Tensor[T] { return m.weight }

// Bias exposes the bias tensor (nil when bias=false).
func (m *Bilinear[T]) Bias() *gotorch.Tensor[T] { return m.bias }

// Forward computes y = x1ᵀW x2 + b through the root Bilinear graph op.
func (m *Bilinear[T]) Forward(x1, x2 *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Bilinear(x1, x2, m.weight, m.bias)
}

// Fold reshapes [N, C×∏k, L] blocks back to an image [N,C,H,W]
// (torch/nn/modules/fold.py Fold); overlapping windows sum. A thin module
// shell over the root graph op.
type Fold[T gotorch.DType] struct {
	Module[T]
	OutputSize [2]int // H, W
	KernelSize [2]int
	Stride     [2]int
	Padding    [2]int
	Dilation   [2]int
}

// NewFold builds the col2im module (square or per-dim geometry).
func NewFold[T gotorch.DType](outputSize, kernelSize, stride, padding, dilation [2]int) (*Fold[T], error) {
	if kernelSize[0] < 1 || kernelSize[1] < 1 {
		return nil, fmt.Errorf("nn: fold kernel_size must be ≥1, got %v", kernelSize)
	}
	return &Fold[T]{
		OutputSize: outputSize, KernelSize: kernelSize,
		Stride: stride, Padding: padding, Dilation: dilation,
	}, nil
}

// Forward scatters the columns back to [N,C,H,W].
func (m *Fold[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Fold(x, m.OutputSize[:], m.KernelSize[:], m.Stride[:], m.Padding[:], m.Dilation[:])
}

// Unfold reshapes [N,C,H,W] to blocks [N, C×∏k, L] (torch/nn Unfold =
// im2col): the functional inverse of Fold. A thin module shell over the
// root Im2col op.
type Unfold[T gotorch.DType] struct {
	Module[T]
	KernelSize [2]int
	Stride     [2]int
	Padding    [2]int
	Dilation   [2]int
}

// NewUnfold builds the im2col module.
func NewUnfold[T gotorch.DType](kernelSize, stride, padding, dilation [2]int) (*Unfold[T], error) {
	if kernelSize[0] < 1 || kernelSize[1] < 1 {
		return nil, fmt.Errorf("nn: unfold kernel_size must be ≥1, got %v", kernelSize)
	}
	return &Unfold[T]{
		KernelSize: kernelSize, Stride: stride, Padding: padding, Dilation: dilation,
	}, nil
}

// Forward gathers the sliding blocks.
func (m *Unfold[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Im2col(x, m.KernelSize[:], m.Stride[:], m.Padding[:], m.Dilation[:])
}
