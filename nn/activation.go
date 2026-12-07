package nn

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// expNeg returns e^(-v) (sigmoid inner term).
func expNeg(v float64) float64 { return math.Exp(-v) }

// Lightweight activations: thin wrappers over the root package's graph-aware
// ops (docs 04-nn.md — "轻激活直接调根包算子"). Each type embeds Module for
// composability inside Sequential.

// ReLU applies max(x, 0).
type ReLU struct{ Module }

// NewReLU builds the activation.
func NewReLU() *ReLU { return &ReLU{} }

// Forward computes max(x,0).
func (r *ReLU) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.Relu()
}

// ReLU6 applies min(max(x, 0), 6) via a Custom node (no root clamp op yet).
type ReLU6 struct{ Module }

// NewReLU6 builds the activation.
func NewReLU6() *ReLU6 { return &ReLU6{} }

// Forward computes min(max(x,0),6) elementwise; backward zeroes the gradient
// outside (0,6).
func (r *ReLU6) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.Custom("nn.ReLU6", []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			in := x.Data()
			out := make([]float32, len(in))
			for i, v := range in {
				out[i] = min(max(v, 0), 6)
			}
			return gotorch.New(out, x.Shape()...)
		},
		func(g, out *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gd, od := g.Data(), out.Data()
			gx := make([]float32, len(gd))
			for i := range gd {
				if od[i] > 0 && od[i] < 6 {
					gx[i] = gd[i]
				}
			}
			gt, err := gotorch.New(gx, x.Shape()...)
			return []*gotorch.Tensor[float32]{gt}, err
		})
}

// Tanh applies tanh(x) (root Tanh).
type Tanh struct{ Module }

// NewTanh builds the activation.
func NewTanh() *Tanh { return &Tanh{} }

// Forward computes tanh(x).
func (a *Tanh) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.Tanh()
}

// GELU applies the exact (erf) GELU (root GELU).
type GELU struct{ Module }

// NewGELU builds the activation.
func NewGELU() *GELU { return &GELU{} }

// Forward computes 0.5·x·(1+erf(x/√2)).
func (a *GELU) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.GELU()
}

// SiLU applies x·σ(x) as a Custom node (root Sigmoid supplies σ).
type SiLU struct{ Module }

// NewSiLU builds the activation.
func NewSiLU() *SiLU { return &SiLU{} }

// Forward computes x·σ(x); backward = g·σ(x)·(1+x·(1−σ(x))).
func (a *SiLU) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	s, err := x.Sigmoid()
	if err != nil {
		return nil, err
	}
	return x.Mul(s)
}

// Sigmoid applies 1/(1+e^-x).
type Sigmoid struct{ Module }

// NewSigmoid builds the activation.
func NewSigmoid() *Sigmoid { return &Sigmoid{} }

// Forward computes σ(x); backward = grad·σ(x)(1-σ(x)).
func (s *Sigmoid) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.Custom("nn.Sigmoid", []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			in := x.Data()
			out := make([]float32, len(in))
			for i, v := range in {
				out[i] = float32(1 / (1 + expNeg(float64(v))))
			}
			return gotorch.New(out, x.Shape()...)
		},
		func(g, out *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gd, od := g.Data(), out.Data()
			gx := make([]float32, len(gd))
			for i := range gd {
				gx[i] = gd[i] * od[i] * (1 - od[i])
			}
			gt, err := gotorch.New(gx, x.Shape()...)
			return []*gotorch.Tensor[float32]{gt}, err
		})
}
