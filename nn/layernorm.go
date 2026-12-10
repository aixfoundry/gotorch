package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// LayerNorm wraps the root LayerNorm with registered affine parameters
// (torch/nn/modules/normalization.py): elementwiseAffine=false keeps
// weight/bias nil and the root op normalizes with no affine transform.
type LayerNorm[T gotorch.DType] struct {
	Module[T]
	NormalizedShape   []int
	Eps               float64
	ElementwiseAffine bool

	weight, bias *gotorch.Tensor[T]
}

// NewLayerNorm builds the norm; affine=true registers weight (ones) and bias
// (zeros), affine=false leaves both nil.
func NewLayerNorm[T gotorch.DType](normalizedShape []int, eps float64, elementwiseAffine bool) (*LayerNorm[T], error) {
	l := &LayerNorm[T]{NormalizedShape: append([]int(nil), normalizedShape...), Eps: eps, ElementwiseAffine: elementwiseAffine}
	if !elementwiseAffine {
		return l, nil
	}
	w, err := gotorch.Ones[T](normalizedShape...)
	if err != nil {
		return nil, fmt.Errorf("nn: layernorm weight: %w", err)
	}
	b, err := gotorch.Zeros[T](normalizedShape...)
	if err != nil {
		return nil, fmt.Errorf("nn: layernorm bias: %w", err)
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	if err := b.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	l.weight, l.bias = w, b
	if err := l.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if err := l.Module.RegisterParameter("bias", b); err != nil {
		return nil, err
	}
	return l, nil
}

// Weight exposes the affine parameters (nil when affine=false).
func (l *LayerNorm[T]) Weight() *gotorch.Tensor[T] { return l.weight }

// Bias exposes the affine parameters (nil when affine=false).
func (l *LayerNorm[T]) Bias() *gotorch.Tensor[T] { return l.bias }

// Forward normalizes the last len(NormalizedShape) dims of x.
func (l *LayerNorm[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.LayerNorm(x, l.NormalizedShape, l.weight, l.bias, l.Eps)
}
