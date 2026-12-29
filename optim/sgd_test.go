package optim

import (
	"math"

	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestSGDStep matches hand-computed _single_tensor_sgd values (sgd.py:345-381)
// on p = [1, 2] with lr = 0.5.
func TestSGDStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32 // one synthetic gradient per step
		opts  []GroupOption
		want  []float32
	}{
		{
			name:  "lr only",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			want:  []float32{0.95, 2.1},
		},
		{
			// Step 1 buf = g (not scaled by momentum or dampening);
			// step 2 buf = 0.9*[0.1,-0.2] + [0.3,0.4] = [0.39,0.22].
			name:  "momentum lazy first step then buffer formula",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}, {0.3, 0.4}},
			opts:  []GroupOption{WithMomentum(0.9)},
			want:  []float32{0.755, 1.99},
		},
		{
			// g' = [0.1+0.1*1, -0.2+0.1*2] = [0.2, 0].
			name:  "weight decay",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			opts:  []GroupOption{WithWeightDecay(0.1)},
			want:  []float32{0.9, 2.0},
		},
		{
			// buf2 = 0.9*[0.1,-0.2] + (1-0.5)*[0.3,0.4] = [0.24,0.02].
			name:  "dampening starts on the second step",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}, {0.3, 0.4}},
			opts:  []GroupOption{WithMomentum(0.9), WithDampening(0.5)},
			want:  []float32{0.83, 2.09},
		},
		{
			// Step 1 g' = g + 0.9*g = [0.19,-0.38];
			// step 2 buf = [0.39,0.22], g' = [0.3+0.351, 0.4+0.198].
			name:  "nesterov",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}, {0.3, 0.4}},
			opts:  []GroupOption{WithMomentum(0.9), WithNesterov(true)},
			want:  []float32{0.5795, 1.891},
		},
		{
			// maximize negates before the step: g' = [-0.1, 0.2].
			name:  "maximize",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			opts:  []GroupOption{WithMaximize(true)},
			want:  []float32{1.05, 1.9},
		},
		{
			// Branch order: negate first, then add wd*p:
			// g' = [-0.1, 0.2] + [0.1, 0.2] = [0, 0.4].
			name:  "maximize then weight decay",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			opts:  []GroupOption{WithMaximize(true), WithWeightDecay(0.1)},
			want:  []float32{1, 1.8},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			o := NewSGD([]*gotorch.Tensor[float32]{p}, append([]GroupOption{WithLR(0.5)}, tc.opts...)...)
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-6)
		})
	}
}

// TestSGDNesterovValidation mirrors sgd.py:66-67.
func TestSGDNesterovValidation(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []GroupOption
	}{
		{"no momentum", []GroupOption{WithNesterov(true)}},
		{"dampened", []GroupOption{WithMomentum(0.9), WithDampening(0.1), WithNesterov(true)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Error("want panic for invalid Nesterov configuration")
				}
			}()
			NewSGD([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, tc.opts...)
		})
	}
}

// TestSGDClipGradNorm pins clip_grad_norm_ semantics: global L2 norm over
// all grads; no scaling when the norm ≤ max (returns it unchanged), shrink
// by maxNorm/(norm+1e-6) otherwise, applied in place to every grad.
func TestSGDClipGradNorm(t *testing.T) {
	// ‖g‖² = 0.09+0.16 = 0.25 → ‖g‖ = 0.5 per param, global 0.70710678
	p1 := newParam(t, []float32{1, -2, 3})
	p2 := newParam(t, []float32{0.5, 1})
	opt := NewSGDGroups(Hyper{LR: 0.1}, []ParamGroup[float32]{Group([]*gotorch.Tensor[float32]{p1, p2})})
	setGrad(t, p1, []float32{0.3, -0.4, 0})
	setGrad(t, p2, []float32{0.3, -0.4})

	const wantNorm = 0.7071067811865476
	if norm := opt.ClipGradNorm(1.0); math.Abs(norm-wantNorm) > 1e-6 {
		t.Fatalf("norm %v, want %v", norm, wantNorm)
	}
	checkData(t, p1, []float32{1, -2, 3}, 0) // 无缩放：梯度未动
	checkData(t, p1.Grad(), []float32{0.3, -0.4, 0}, 1e-9)

	if norm := opt.ClipGradNorm(0.25); math.Abs(norm-wantNorm) > 1e-6 {
		t.Fatalf("norm %v, want %v", norm, wantNorm)
	}
	s := 0.25 / (wantNorm + 1e-6)
	for i, want := range []float32{0.3, -0.4, 0} {
		if got := p1.Grad().Data()[i]; math.Abs(float64(got)-float64(want)*s) > 1e-7 {
			t.Fatalf("g1[%d]: got %v want %v", i, got, float32(float64(want)*s))
		}
	}
	if got := p2.Grad().Data()[1]; math.Abs(float64(got)-float64(-0.4)*s) > 1e-7 {
		t.Fatalf("g2[1]: got %v want %v", got, float32(float64(-0.4)*s))
	}
}
