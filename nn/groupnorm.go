package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// GroupNorm normalizes [N,C,*] over each sample's channel group
// (torch/nn/modules/normalization.py GroupNorm), with the optional per-channel
// affine transform. The root GroupNorm carries the analytic backward.
type GroupNorm[T gotorch.DType] struct {
	Module[T]
	NumChannels int
	NumGroups   int
	Eps         float64
	Affine      bool

	weight, bias *gotorch.Tensor[T] // nil when affine=false
}

// NewGroupNorm builds the norm; affine=true (torch default) registers weight
// (ones) and bias (zeros).
func NewGroupNorm[T gotorch.DType](numChannels, numGroups int, eps float64, affine bool) (*GroupNorm[T], error) {
	if numChannels <= 0 || numGroups <= 0 || numChannels%numGroups != 0 {
		return nil, fmt.Errorf("nn: groupnorm numGroups=%d must divide numChannels=%d", numGroups, numChannels)
	}
	g := &GroupNorm[T]{NumChannels: numChannels, NumGroups: numGroups, Eps: eps, Affine: affine}
	if !affine {
		return g, nil
	}
	w, err := gotorch.Ones[T](numChannels)
	if err != nil {
		return nil, fmt.Errorf("nn: groupnorm weight: %w", err)
	}
	b, err := gotorch.Zeros[T](numChannels)
	if err != nil {
		return nil, fmt.Errorf("nn: groupnorm bias: %w", err)
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	if err := b.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	g.weight, g.bias = w, b
	if err := g.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if err := g.Module.RegisterParameter("bias", b); err != nil {
		return nil, err
	}
	return g, nil
}

// Weight exposes the affine parameters (nil when affine=false).
func (g *GroupNorm[T]) Weight() *gotorch.Tensor[T] { return g.weight }

// Bias exposes the affine parameters (nil when affine=false).
func (g *GroupNorm[T]) Bias() *gotorch.Tensor[T] { return g.bias }

// Forward normalizes x over its channel groups.
func (g *GroupNorm[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.GroupNorm(x, g.NumGroups, g.weight, g.bias, g.Eps)
}
