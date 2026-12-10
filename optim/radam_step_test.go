package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestRAdamStep pins _single_tensor_radam values
// (radam.py:257-361). Defaults: lr 1e-3, betas (0.9,0.999), eps 1e-8.
func TestRAdamStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32
		opts  []GroupOption
		want  []float32
	}{
		{
			// Step 1, beta2 0.5: rho_inf = 3, rho_t = 3-2*0.5/0.5 = 1 ≤ 5 →
			// plain: p -= lr*m/bc1 = lr*sign(g) (betas (0,0): m = g, bc1 = 1).
			name:  "step 1 below rho threshold",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0.5)},
			want:  []float32{0.99, 2.02},
		},
		{
			// Step 2, beta2 0.5: rho_t = 1.6667 ≤ 5 → plain update
			// (betas (0.9, 0.5)); expected from a Python transcription of
			// radam.py:311-358.
			name:  "step 2 still plain",
			param: []float32{1},
			grads: [][]float32{{0.1}, {0.3}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0.9, 0.5)},
			want:  []float32{0.969474},
		},
		{
			// 20 constant gradients at beta2 0.99 drive rho_t > 5, exercising
			// the variance-rectified branch (radam.py:345-356); the expected
			// value comes from the same Python transcription.
			name:  "rectified branch matches inline reference",
			param: []float32{1},
			grads: func() [][]float32 {
				gs := make([][]float32, 0, 20)
				for range 20 {
					gs = append(gs, []float32{0.3})
				}
				return gs
			}(),
			opts: []GroupOption{WithLR(0.1), WithBetas(0.9, 0.99)},
			want: []float32{0.568457},
		},
		{
			// decoupled weight decay multiplies p by 1-lr*wd first.
			name:  "decoupled weight decay",
			param: []float32{1},
			grads: [][]float32{{0.1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0.5), WithWeightDecay(0.1), WithDecoupledWD(true)},
			want:  []float32{0.98},
		},
		{
			// coupled weight decay: g' = 1+0.1 = 1.1 → p -= lr*sign(g').
			name:  "coupled weight decay",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0.5), WithWeightDecay(0.1)},
			want:  []float32{0.89},
		},
		{
			// maximize: p += lr*sign(g).
			name:  "maximize",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0.5), WithMaximize(true)},
			want:  []float32{1.1},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			o := NewRAdam([]*gotorch.Tensor[float32]{p}, tc.opts...)
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-5)
		})
	}
}

// TestRAdamInvalid mirrors radam.py:48-58.
func TestRAdamInvalid(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("want panic for beta1 = 1")
		}
	}()
	NewRAdam([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, WithBetas(1.0, 0.9))
}
