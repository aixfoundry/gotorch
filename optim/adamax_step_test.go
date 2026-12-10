package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestAdamaxStep pins _single_tensor_adamax values
// (adamax.py:227-305). Defaults: lr 2e-3, betas (0.9,0.999), eps 1e-8.
func TestAdamaxStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32
		opts  []GroupOption
		want  []float32
	}{
		{
			// Step 1: m = 0.1*g, inf = |g|+eps, bc = 0.1 → clr = lr/0.1 = 10lr;
			// p -= 10lr*g/(|g|+eps) = 10lr*sign(g); lr 0.01 ⇒ ±0.1.
			name:  "first step bias correction 10x",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			opts:  []GroupOption{WithLR(0.01)},
			want:  []float32{0.99, 2.01},
		},
		{
			// Expected from a Python transcription of adamax.py:278-304
			// (m = 0.9*0.09+0.1*0.3 = 0.111, bc = 0.19, inf = 0.3).
			name:  "second step",
			param: []float32{1},
			grads: [][]float32{{0.1}, {0.3}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0.9, 0.9), WithEps(0)},
			want:  []float32{0.831579},
		},
		{
			// beta1 0 kills m and bias correction: clr = lr, p -= lr*sign(g).
			name:  "beta1 zero",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0.5), WithEps(0)},
			want:  []float32{0.9},
		},
		{
			// weight decay: g' = 0.5+0.1 = 0.6; p -= 0.1*0.6/0.6.
			name:  "weight decay",
			param: []float32{1},
			grads: [][]float32{{0.5}},
			opts:  []GroupOption{WithLR(0.1), WithWeightDecay(0.1), WithBetas(0, 0.5), WithEps(0)},
			want:  []float32{0.9},
		},
		{
			// maximize: p += lr*sign(g).
			name:  "maximize",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0.5), WithEps(0), WithMaximize(true)},
			want:  []float32{1.1},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			o := NewAdamax([]*gotorch.Tensor[float32]{p}, tc.opts...)
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-5)
		})
	}
}

// TestAdamaxInvalidBetas mirrors adamax.py:50-53.
func TestAdamaxInvalidBetas(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("want panic for beta2 = 1")
		}
	}()
	NewAdamax([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, WithBetas(0.9, 1.0))
}
