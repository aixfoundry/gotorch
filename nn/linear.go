package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Linear is x @ W.T + b (torch/nn/modules/linear.py). W keeps the [out,in]
// layout; init kaiming_uniform_(W, a=sqrt5), bias U(±1/sqrt(fan_in)).
type Linear[T gotorch.DType] struct {
	Module[T]
	InFeatures, OutFeatures int
	withBias                bool
	weight, bias            *gotorch.Tensor[T]
}

// NewLinear builds an in_features→out_features affine layer. The dtype is
// explicit: NewLinear[float32](...) for the classic model, NewLinear[float64]
// for double precision.
func NewLinear[T gotorch.DType](inFeatures, outFeatures int, bias bool) (*Linear[T], error) {
	l := &Linear[T]{InFeatures: inFeatures, OutFeatures: outFeatures, withBias: bias}
	wd := make([]T, outFeatures*inFeatures)
	w, err := gotorch.New(wd, outFeatures, inFeatures)
	if err != nil {
		return nil, fmt.Errorf("nn: linear weight: %w", err)
	}
	if err := initx.KaimingUniform_(w, math.Sqrt(5)); err != nil { // linear.py: a=math.sqrt(5)
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	l.weight = w
	l.Module.syncSelf = any(l).(paramSyncer[T])
	if err := l.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		bd := make([]T, outFeatures)
		b, err := gotorch.New(bd, outFeatures)
		if err != nil {
			return nil, fmt.Errorf("nn: linear bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(inFeatures))
		initx.Uniform_(b, -bound, bound)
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
func (l *Linear[T]) Weight() *gotorch.Tensor[T] { return l.weight }

// setWeightTensor re-points the plain weight field (nn utils Remove* hook).
func (l *Linear[T]) setWeightTensor(w *gotorch.Tensor[T]) { l.weight = w }

func (l *Linear[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	switch name {
	case "weight":
		l.weight = t
	case "bias":
		l.bias = t
	}
}

// Bias exposes the bias tensor (nil when bias=false).
func (l *Linear[T]) Bias() *gotorch.Tensor[T] { return l.bias }

// Forward computes x @ Wᵀ + b. x is [N, in] (or [in]); Wᵀ is the transpose
// view, so matmul consumes the layout directly.
func (l *Linear[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	w, err := l.Module.effWeight(l.weight)
	if err != nil {
		return nil, err
	}
	wt, err := w.T()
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
