package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestNAdamStep pins _single_tensor_nadam values
// (nadam.py:282-381). Defaults: lr 2e-3, betas (0.9,0.999), eps 1e-8,
// momentum_decay 4e-3.
func TestNAdamStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32
		opts  []GroupOption
		want  []float32
	}{
		{
			// With betas (0,0): m = g, v = g², bc2 = 1, denom = |g|+eps;
			// expected from a Python transcription of nadam.py:348-370.
			name:  "momentum_decay zero first step",
			param: []float32{1},
			grads: [][]float32{{0.1}},
			opts:  []GroupOption{WithLR(0.1), WithMomentumDecay(0)},
			want:  []float32{0.894357},
		},
		{
			// Default momentum_decay 4e-3 warms mu up (nadam.py:348-349);
			// expected from the same Python transcription.
			name:  "default momentum_decay warmup",
			param: []float32{1},
			grads: [][]float32{{0.1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0)},
			want:  []float32{0.9},
		},
		{
			// decoupled weight decay: p *= 1-lr*wd before the moment update
			// (nadam.py:342-343).
			name:  "decoupled weight decay",
			param: []float32{1},
			grads: [][]float32{{0.1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0), WithWeightDecay(0.1), WithDecoupledWD(true)},
			want:  []float32{0.890000},
		},
		{
			// coupled weight decay: g' = 0.2 (0.1+0.1*1); denom = 0.2;
			// p = 1 - 0.1*(1+0.564319) = same numerator over |g'|:
			// p -= 0.1*(1.564319)*1 = 0.843568 (g' = |g| = 0.2 vs 0.1: the
			// g-term is lr*sign but the exp_avg term lr*c2*g/|g| is sign too).
			name:  "coupled weight decay flips sign path only",
			param: []float32{1},
			grads: [][]float32{{0.1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0), WithWeightDecay(0.1)},
			want:  []float32{0.9},
		},
		{
			// maximize: p += lr*(1+0.564319).
			name:  "maximize",
			param: []float32{1},
			grads: [][]float32{{0.1}},
			opts:  []GroupOption{WithLR(0.1), WithBetas(0, 0), WithMaximize(true)},
			want:  []float32{1.1},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			o := NewNAdam([]*gotorch.Tensor[float32]{p}, tc.opts...)
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-5)
		})
	}
}

// TestNAdamInvalid mirrors nadam.py:51-62.
func TestNAdamInvalid(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []GroupOption
	}{
		{"betas", []GroupOption{WithBetas(1, 0.9)}},
		{"momentum_decay", []GroupOption{WithMomentumDecay(-1)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Errorf("want panic for invalid %s", tc.name)
				}
			}()
			NewNAdam([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, tc.opts...)
		})
	}
}
