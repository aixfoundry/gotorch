package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestAdamStep matches hand-computed _single_tensor_adam values
// (adam.py:397-547). Defaults: lr 0.01, betas (0.9, 0.999), eps 1e-8.
func TestAdamStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32
		opts  []GroupOption
		adamw bool
		want  []float32
	}{
		{
			// m̂ = g, v̂ = g², denom = |g| (+eps): p -= lr*sign(g).
			name:  "first step bias correction",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			opts:  []GroupOption{WithLR(0.01)},
			want:  []float32{0.99, 2.01},
		},
		{
			// Step 2: m = [0.019,-0.038], v = [2e-5,8e-5];
			// bc1 = 0.19, bc2 = 0.001999.
			name:  "second step",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}, {0.1, -0.2}},
			opts:  []GroupOption{WithLR(0.01)},
			want:  []float32{0.98, 2.02},
		},
		{
			// betas 0 make m = g, v = g²; eps keeps 1e-9 from normalizing.
			name:  "eps in denominator",
			param: []float32{1},
			grads: [][]float32{{1e-9}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0), WithEps(1e-8)},
			want:  []float32{0.9909091},
		},
		{
			// beta2 0.5 lets v drop from 0.5 to 0.255, so max keeps 0.5.
			name:  "amsgrad keeps max v",
			param: []float32{1},
			grads: [][]float32{{1}, {0.1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0.9, 0.5), WithEps(0), WithAmsgrad(true)},
			want:  []float32{0.8355397},
		},
		{
			// Same case without amsgrad normalizes by v = 0.255.
			name:  "amsgrad disabled",
			param: []float32{1},
			grads: [][]float32{{1}, {0.1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0.9, 0.5), WithEps(0)},
			want:  []float32{0.8097376},
		},
		{
			// maximize negates the gradient: p -= 0.1*(-1).
			name:  "maximize",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0), WithMaximize(true)},
			want:  []float32{1.1},
		},
		{
			// Coupled: g' = 0.5 + 0.1*1 = 0.6 → p -= 0.1*0.6/0.6.
			name:  "adam coupled weight decay",
			param: []float32{1},
			grads: [][]float32{{0.5}},
			opts:  []GroupOption{WithLR(0.1), WithWeightDecay(0.1), WithBetas(0, 0)},
			want:  []float32{0.9},
		},
		{
			// Decoupled: p *= 1-0.1*0.1 = 0.99 first, then p -= 0.1.
			name:  "adamw decoupled weight decay order",
			param: []float32{1},
			grads: [][]float32{{0.5}},
			opts:  []GroupOption{WithLR(0.1), WithWeightDecay(0.1), WithBetas(0, 0)},
			adamw: true,
			want:  []float32{0.89},
		},
		{
			// AdamW default weight_decay is 1e-2 (adamw.py:27):
			// p = 1*0.999 - 0.1.
			name:  "adamw default weight decay",
			param: []float32{1},
			grads: [][]float32{{0.5}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0)},
			adamw: true,
			want:  []float32{0.899},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			params := []*gotorch.Tensor[float32]{p}
			var o interface {
				Step(func() float64) float64
				ZeroGrad()
			}
			if tc.adamw {
				o = NewAdamW(params, tc.opts...)
			} else {
				o = NewAdam(params, tc.opts...)
			}
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-6)
		})
	}
}

// TestAdamInvalidBetas mirrors adam.py:63-66.
func TestAdamInvalidBetas(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("want panic for beta = 1")
		}
	}()
	NewAdam([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, WithBetas(0.9, 1.0))
}
