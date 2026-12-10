package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestAdadeltaStep pins _single_tensor_adadelta values
// (adadelta.py:246-303). Defaults: lr 1, rho 0.9, eps 1e-6.
func TestAdadeltaStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32
		opts  []GroupOption
		want  []float32
	}{
		{
			// First step: acc_delta = 0 so delta = eps/sqrt(eps)*g ≈ g*1e-3
			// (eps 1e-6): p -= lr*g*1e-3.
			name:  "first step tiny delta",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			want:  []float32{0.996839, 2.003162},
		},
		{
			// rho=0.5, eps=0: sq = 0.5*1 + 0.5*0.01 = 0.505, std = 0.710634;
			// delta = 0/0.710634*0.5 = 0. acc = 0. p unchanged.
			name:  "zero eps second step vanishes delta",
			param: []float32{1},
			grads: [][]float32{{1}, {0.5}},
			opts:  []GroupOption{WithRho(0.5), WithEps(0)},
			want:  []float32{1},
		},
		{
			// rho=0.5, eps=0.25, grads [4],[9], lr 1:
			// step1: sq=2, std=sqrt(2.25)=1.5, delta=sqrt(0.25)/1.5*4=1.33333;
			// acc=0.5*1.77778=0.888889. p = 5-1.33333 = 3.666667.
			// step2: sq=0.5*2+0.5*81=41.5, std=sqrt(41.75)=6.461424;
			// delta=sqrt(0.888889+0.25)/6.461424*9=1.482558; p=2.184109.
			name:  "two steps with big eps",
			param: []float32{5},
			grads: [][]float32{{4}, {9}},
			opts:  []GroupOption{WithLR(1), WithRho(0.5), WithEps(0.25)},
			want:  []float32{3.359594},
		},
		{
			// weight decay: g' = 1+0.1 = 1.1; delta ≈ 1.1*sqrt(eps) →
			// p -= 1*1.1*5e-4 (eps 2.5e-7 ⇒ sqrt = 5e-4).
			name:  "weight decay",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithWeightDecay(0.1), WithEps(2.5e-7)},
			want:  []float32{0.998419},
		},
		{
			// maximize negates the gradient: p += lr*|g|*sqrt(eps).
			name:  "maximize",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithMaximize(true), WithEps(2.5e-7)},
			want:  []float32{1.001581},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			o := NewAdadelta([]*gotorch.Tensor[float32]{p}, tc.opts...)
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-5)
		})
	}
}

// TestAdadeltaInvalidRho mirrors adadelta.py:47-48.
func TestAdadeltaInvalidRho(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("want panic for rho = 1.5")
		}
	}()
	NewAdadelta([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, WithRho(1.5))
}
