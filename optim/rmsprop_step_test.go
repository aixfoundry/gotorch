package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestRMSPropStep pins _single_tensor_rmsprop values
// (rmsprop.py:266-340). Defaults: lr 1e-2, alpha 0.99, eps 1e-8.
func TestRMSPropStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32
		opts  []GroupOption
		want  []float32
	}{
		{
			// square_avg = 0.01; denom = 0.1+eps; p -= lr*g/denom ≈ -lr*sign(g).
			name:  "first step",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			opts:  []GroupOption{WithLR(0.01)},
			want:  []float32{0.9, 2.1},
		},
		{
			// alpha=0.5: sq1=0.5, sq2=0.5*0.5+0.5*0.01=0.255, denom=0.50499;
			// p -= 0.1*0.3/0.50499 = 0.059408.
			name:  "second step alpha 0.5",
			param: []float32{1},
			grads: [][]float32{{0.1}, {0.3}},
			opts:  []GroupOption{WithLR(0.1), WithAlpha(0.5), WithEps(0)},
			want:  []float32{0.720929},
		},
		{
			// centered: ga = (1-alpha)*g = 0.05; v- = sq-ga² = 0.9975;
			// denom = sqrt(0.9975)+eps; p -= lr*g/denom.
			name:  "centered",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithAlpha(0.99), WithCentered(true)},
			want:  []float32{-0.005038},
		},
		{
			// momentum: buf = 0.9*0 + g/denom = 1/1.01; p -= lr*buf.
			// Expected values from a Python transcription of rmsprop.py:317-340
			// (sq = 0.99*1+0.01*0.04 = 0.9904; buf = 0.9/1.005 + 0.2/0.9995).
			name:  "momentum",
			param: []float32{1},
			grads: [][]float32{{1}, {0.2}},
			opts:  []GroupOption{WithLR(0.1), WithMomentum(0.9), WithEps(0.01)},
			want:  []float32{-0.906663},
		},
		{
			// centered+momentum: ga = 0.1*0.5 = 0.05; v = 1.0*0.5+0 = 0.5;
			// denom = sqrt(0.5-0.0025) = 0.705357; buf = 0.5/0.705357;
			// p -= 0.1*buf.
			name:  "centered with momentum",
			param: []float32{1},
			grads: [][]float32{{0.5}},
			opts:  []GroupOption{WithLR(0.1), WithAlpha(0.5), WithMomentum(0.5), WithCentered(true), WithEps(0)},
			want:  []float32{0.8},
		},
		{
			// weight decay: g' = 1.1, sq_avg = 1.21 → p -= 0.1*1.1/1.1 ≈ 0.
			name:  "weight decay",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithWeightDecay(0.1), WithEps(0)},
			want:  []float32{0},
		},
		{
			// maximize: p += lr*sign(g).
			name:  "maximize",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithMaximize(true), WithEps(0)},
			want:  []float32{2},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			o := NewRMSProp([]*gotorch.Tensor[float32]{p}, tc.opts...)
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-5)
		})
	}
}

// TestRMSPropInvalidAlpha mirrors rmsprop.py:56-57.
func TestRMSPropInvalidAlpha(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("want panic for alpha = 1.5")
		}
	}()
	NewRMSProp([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, WithAlpha(1.5))
}
