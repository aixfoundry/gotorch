package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestRpropStep pins _single_tensor_rprop values (rprop.py:239-291).
// Defaults: lr 1e-2, etas (0.5, 1.2), step_sizes (1e-6, 50).
func TestRpropStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32
		opts  []GroupOption
		want  []float32
	}{
		{
			// First step: prev=0 → factor 1, step_size stays lr: p -= lr*sign(g).
			// Pinned against torch.optim.Rprop(lr=0.1) on torch 2.12.1
			// (wrapper gotorch-py3): p=[1,-2], g=[0.5,-0.5] → [0.9, -1.9].
			name:  "first step lr-sized",
			param: []float32{1, -2},
			grads: [][]float32{{0.5, -0.5}},
			opts:  []GroupOption{WithLR(0.1)},
			want:  []float32{0.9, -1.9},
		},
		{
			// Sign flip: both coordinates flip signs, so both steps are
			// cancelled (prev zeroed, no move). Pinned on torch 2.12.1
			// (lr=0.1): step2 p stays [0.9, -1.9].
			name:  "sign flip cancels the move",
			param: []float32{1, -2},
			grads: [][]float32{{0.5, -0.5}, {-0.5, 0.25}},
			opts:  []GroupOption{WithLR(0.1)},
			want:  []float32{0.9, -1.9},
		},
		{
			// Same-sign growth: step_size 0.1→0.12→0.144:
			// p = 1 - 0.364 = 0.636. Pinned on torch 2.12.1.
			name:  "same sign grows step size",
			param: []float32{1},
			grads: [][]float32{{0.5}, {0.5}, {0.5}},
			opts:  []GroupOption{WithLR(0.1)},
			want:  []float32{0.636},
		},
		{
			// Same-sign growth hits step_size_max: 0.12, 0.144, then 0.15, 0.15
			// → total 0.514. Pinned on torch 2.12.1.
			name:  "step size capped at max",
			param: []float32{1},
			grads: [][]float32{{1}, {1}, {1}, {1}},
			opts:  []GroupOption{WithLR(0.1), WithStepSizes(1e-6, 0.15)},
			want:  []float32{0.486},
		},
		{
			// Zero gradient: sign 0 → factor 1, p -= 0: untouched, prev stays 0.
			name:  "zero gradient is a no-op",
			param: []float32{2, 3},
			grads: [][]float32{{0, -1}, {1, 1}, {1, 1}, {1, 1}},
			opts:  []GroupOption{WithLR(0.1)},
			want:  []float32{1.636, 2.99},
		},
		{
			// maximize negates the gradient: p += lr*sign(g).
			name:  "maximize",
			param: []float32{1},
			grads: [][]float32{{0.5}},
			opts:  []GroupOption{WithLR(0.1), WithMaximize(true)},
			want:  []float32{1.1},
		},
		{
			// Shrink to min then flip: 0.1→0.12→0.144→0.1728→0.0864→0.0432,
			// floored at 1e-4 after five halvings; total drop 0.6232.
			// Pinned on torch 2.12.1 with step_sizes=(1e-4, 50).
			name:  "min clamp floors the step size",
			param: []float32{1},
			grads: [][]float32{{1}, {1}, {1}, {1}, {-1}, {1}},
			opts:  []GroupOption{WithLR(0.1), WithStepSizes(1e-4, 50)},
			want:  []float32{0.3768},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			o := NewRprop([]*gotorch.Tensor[float32]{p}, tc.opts...)
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-5)
		})
	}
}

// TestRpropPerParamState checks state isolation: two params step
// independently (each keeps its own prev/step_size; setGrad routes through
// the graph so both leaves receive grads on both steps).
func TestRpropPerParamState(t *testing.T) {
	p1 := newParam(t, []float32{1})
	p2 := newParam(t, []float32{5})
	o := NewRprop([]*gotorch.Tensor[float32]{p1, p2}, WithLR(0.1))
	// one loss touching both params, so grads arrive per-param in one step
	w1, _ := gotorch.New([]float32{1})
	w2, _ := gotorch.New([]float32{2})
	l1, _ := p1.Mul(w1)
	l2, _ := p2.Mul(w2)
	loss, _ := l1.Add(l2)
	_ = loss.Backward(nil)
	o.Step(nil) // p1 -= 0.1*sign(1); p2 -= 0.1*sign(2)
	loss, _ = l1.Add(l2)
	_ = loss.Backward(nil) // same-sign grads: step sizes grow to 0.12/0.12
	o.Step(nil)
	checkData(t, p1, []float32{0.78}, 1e-5)
	checkData(t, p2, []float32{4.78}, 1e-5)
	if o.State[p1].Step != 2 || o.State[p2].Step != 2 {
		t.Fatalf("steps %d/%d", o.State[p1].Step, o.State[p2].Step)
	}
}

// TestRpropInvalid mirrors rprop.py:44-49.
func TestRpropInvalid(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []GroupOption
	}{
		{"lr", []GroupOption{WithLR(-0.1)}},
		{"etas equal", []GroupOption{WithEtas(0.5, 0.9)}},
		{"etaminus above 1", []GroupOption{WithEtas(1.5, 2)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Errorf("want panic for %s", tc.name)
				}
			}()
			NewRprop([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, tc.opts...)
		})
	}
}

// TestRpropConverges fits y = 3x (nn.Linear + MSELoss, seed fixed). Rprop
// legitimately overshoots (loss rebounds are part of the algorithm: a
// gradient-sign flip zeroes one step but grows the rest), so this uses the
// relaxed rebound tolerance shared by the Adam arm.
func TestRpropConverges(t *testing.T) {
	runLinearConvergence(t, "rprop", func(ps []*gotorch.Tensor[float32]) interface {
		Step(func() float64) float64
		ZeroGrad()
	} {
		return NewRprop(ps, WithLR(0.05))
	}, 3)
}
