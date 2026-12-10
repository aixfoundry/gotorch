package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestAdagradStep pins _single_tensor_adagrad values
// (adagrad.py:364-430). Defaults: lr 1e-2, lr_decay 0, eps 1e-10.
func TestAdagradStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32
		opts  []GroupOption
		want  []float32
	}{
		{
			// Step 1: sum=g², clr=lr: p -= lr*g/(|g|+eps) = lr*sign(g).
			name:  "first step",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			opts:  []GroupOption{WithLR(0.01)},
			want:  []float32{0.99, 2.01},
		},
		{
			// Step 2: sum=[0.01,0.04]; clr = 0.01/(1+1*0.5) = 1/150;
			// p1 -= (1/150)*0.3/sqrt(0.01) = 0.3/1.5 = 0.2 → 0.8;
			// p2 -= (1/150)*(-0.4)/0.2 → 2.2.
			name:  "lr_decay halves the rate",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}, {0.3, -0.4}},
			opts:  []GroupOption{WithLR(0.01), WithLRDecay(0.5)},
			want:  []float32{0.9836754, 2.015963},
		},
		{
			// g' = 0.1+0.1*1 = 0.2 → p -= 0.01*0.2/sqrt(0.04).
			name:  "weight decay enters the squared sum",
			param: []float32{1},
			grads: [][]float32{{0.1}},
			opts:  []GroupOption{WithLR(0.01), WithWeightDecay(0.1)},
			want:  []float32{0.99},
		},
		{
			// initial accumulator 0.01: sum = 0.01+0.04 = 0.05,
			// p -= 0.1*0.2/sqrt(0.05).
			name:  "initial accumulator value",
			param: []float32{1},
			grads: [][]float32{{0.2}},
			opts:  []GroupOption{WithLR(0.1), WithInitialAccum(0.01)},
			want:  []float32{0.910557},
		},
		{
			// maximize negates the gradient first: p += lr*sign(g).
			name:  "maximize",
			param: []float32{1},
			grads: [][]float32{{0.2}},
			opts:  []GroupOption{WithLR(0.1), WithMaximize(true)},
			want:  []float32{1.1},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			o := NewAdagrad([]*gotorch.Tensor[float32]{p}, tc.opts...)
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-5)
		})
	}
}

// TestAdagradInvalid mirrors adagrad.py:46-57 (negative rates must panic).
func TestAdagradInvalid(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []GroupOption
	}{
		{"lr", []GroupOption{WithLR(-0.1)}},
		{"lr_decay", []GroupOption{WithLRDecay(-1)}},
		{"weight_decay", []GroupOption{WithWeightDecay(-1)}},
		{"initial_accumulator", []GroupOption{WithInitialAccum(-1)}},
		{"eps", []GroupOption{WithEps(-1)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Errorf("want panic for negative %s", tc.name)
				}
			}()
			NewAdagrad([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, tc.opts...)
		})
	}
}
