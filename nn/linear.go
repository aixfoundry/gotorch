package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Linear is x @ W.T + b (torch/nn/modules/linear.py). W keeps the [out,in]
// layout; init kaiming_uniform_(W, a=sqrt5), bias U(±1/sqrt(fan_in)).
type Linear struct {
	Module
	InFeatures, OutFeatures int
	withBias                bool
	weight, bias            *gotorch.Tensor[float32]
}

// NewLinear builds an in_features→out_features affine layer.
func NewLinear(inFeatures, outFeatures int, bias bool) (*Linear, error) {
	l := &Linear{InFeatures: inFeatures, OutFeatures: outFeatures, withBias: bias}
	wd := make([]float32, outFeatures*inFeatures)
	w, err := gotorch.New(wd, outFeatures, inFeatures)
	if err != nil {
		return nil, fmt.Errorf("nn: linear weight: %w", err)
	}
	if err := KaimingUniform_(w, math.Sqrt(5)); err != nil { // linear.py: a=math.sqrt(5)
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	l.weight = w
	if err := l.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		bd := make([]float32, outFeatures)
		b, err := gotorch.New(bd, outFeatures)
		if err != nil {
			return nil, fmt.Errorf("nn: linear bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(inFeatures))
		fillUniform_(b, float32(-bound), float32(bound))
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		l.bias = b
		if err := l.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// Weight exposes the weight tensor ([out,in]).
func (l *Linear) Weight() *gotorch.Tensor[float32] { return l.weight }

// Bias exposes the bias tensor (nil when bias=false).
func (l *Linear) Bias() *gotorch.Tensor[float32] { return l.bias }

// Forward computes x @ Wᵀ + b. x is [N, in] (or [in]); Wᵀ is the transpose
// view, so matmul consumes the layout directly.
func (l *Linear) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	wt, err := l.weight.T()
	if err != nil {
		return nil, err
	}
	out, err := gotorch.MatMul(x, wt)
	if err != nil {
		return nil, err
	}
	if l.bias != nil {
		out, err = out.Add(l.bias)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
