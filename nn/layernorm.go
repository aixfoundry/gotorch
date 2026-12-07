package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// LayerNorm wraps the root LayerNorm with registered affine parameters
// (torch/nn/modules/normalization.py): elementwiseAffine=false keeps
// weight/bias nil and the root op normalizes with no affine transform.
type LayerNorm struct {
	Module
	NormalizedShape   []int
	Eps               float64
	ElementwiseAffine bool

	weight, bias *gotorch.Tensor[float32]
}

// NewLayerNorm builds the norm; affine=true registers weight (ones) and bias
// (zeros), affine=false leaves both nil.
func NewLayerNorm(normalizedShape []int, eps float64, elementwiseAffine bool) (*LayerNorm, error) {
	l := &LayerNorm{NormalizedShape: append([]int(nil), normalizedShape...), Eps: eps, ElementwiseAffine: elementwiseAffine}
	if !elementwiseAffine {
		return l, nil
	}
	w, err := gotorch.Ones[float32](normalizedShape...)
	if err != nil {
		return nil, fmt.Errorf("nn: layernorm weight: %w", err)
	}
	b, err := gotorch.Zeros[float32](normalizedShape...)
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

// Weight/Bias expose the affine parameters (nil when affine=false).
func (l *LayerNorm) Weight() *gotorch.Tensor[float32] { return l.weight }
func (l *LayerNorm) Bias() *gotorch.Tensor[float32]   { return l.bias }

// Forward normalizes the last len(NormalizedShape) dims of x.
func (l *LayerNorm) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.LayerNorm(x, l.NormalizedShape, l.weight, l.bias, l.Eps)
}
