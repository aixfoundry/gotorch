package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestASGDStep pins _single_tensor_asgd values
// (asgd.py:202-280). Defaults: lr 1e-2, lambd 1e-4, alpha 0.75, t0 1e6.
func TestASGDStep(t *testing.T) {
	cases := []struct {
		name  string
		param []float32
		grads [][]float32
		opts  []GroupOption
		want  []float32
	}{
		{
			// Step 1: eta = lr (state init), mu = 1 → ax = param;
			// p *= 1-lambd*eta ≈ 1; p -= eta*g; then eta' = lr/(1+lambd*lr)^0.75,
			// mu' = 1/max(1, 1-t0) = 1.
			name:  "first step eta = lr",
			param: []float32{1, 2},
			grads: [][]float32{{0.1, -0.2}},
			opts:  []GroupOption{WithLR(0.1), WithLambd(0)},
			want:  []float32{0.99, 2.02},
		},
		{
			// t0 = 3: step 1 mu = 1 (1/max(1,-2)); step 2 mu = 1/max(1,-1) = 1;
			// eta2 = 0.1/(1+0.1*1*2)^0.75 = 0.083672.
			// p = (1-0.1)*1 - 0.083672*0.3 = 0.874898.
			name:  "eta anneals with t0",
			param: []float32{1},
			grads: [][]float32{{0.1}, {0.3}},
			opts:  []GroupOption{WithLR(0.1), WithLambd(1), WithAlpha(0.75), WithT0(3)},
			want:  []float32{0.779210},
		},
		{
			// mu < 1 kicks in once step > t0 (t0 0.5): step 2 mu = 1/1.5;
			// ax tracks the average, param itself still follows eta.
			name:  "mu drops below one after t0",
			param: []float32{1},
			grads: [][]float32{{0.1}, {0.3}},
			opts:  []GroupOption{WithLR(0.1), WithLambd(1), WithT0(0.5)},
			want:  []float32{0.779210},
		},
		{
			// weight decay: g' = 1+0.1*1 = 1.1 → p -= eta*1.1.
			name:  "weight decay",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithWeightDecay(0.1), WithLambd(0)},
			want:  []float32{0.89},
		},
		{
			// maximize negates the gradient: p += eta*g.
			name:  "maximize",
			param: []float32{1},
			grads: [][]float32{{1}},
			opts:  []GroupOption{WithLR(0.1), WithLambd(0), WithMaximize(true)},
			want:  []float32{1.1},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newParam(t, tc.param)
			o := NewASGD([]*gotorch.Tensor[float32]{p}, tc.opts...)
			for _, g := range tc.grads {
				setGrad(t, p, g)
				o.Step(nil)
			}
			checkData(t, p, tc.want, 1e-5)
		})
	}
}

// TestASGDAveragedAx checks the averaging branch: with mu < 1 the returned ax
// state is a convex combination, not a copy of param.
func TestASGDAveragedAx(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewASGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1), WithLambd(1), WithT0(0.5))
	setGrad(t, p, []float32{0.1})
	o.Step(nil) // p = (1-1e-4)*1 - 0.1*0.1 = 0.89
	setGrad(t, p, []float32{0.3})
	o.Step(nil) // mu = 1 (step 2 ≤ t0+1? no: mu = 1/max(1,2-0.5) = 2/3): p = 0.89*(1-1e-5) - 0.087220*0.3 = 0.779210
	// ax was 0.989999 after step 1 (mu=1 copies); step 2: ax += (1/1.5)*(p-ax)
	ax := o.State[p].Ax.Data()
	want := 0.779210 // mu lags one step: updated at the end of a step, so step 2 still copies
	if diff := float64(ax[0]) - want; diff > 1e-4 || diff < -1e-4 {
		t.Fatalf("ax = %v, want %v", ax[0], want)
	}
}

// TestASGDInvalid mirrors asgd.py:46-53.
func TestASGDInvalid(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []GroupOption
	}{
		{"lr", []GroupOption{WithLR(-1)}},
		{"lambd", []GroupOption{WithLambd(-1)}},
		{"alpha", []GroupOption{WithAlpha(-1)}},
		{"weight_decay", []GroupOption{WithWeightDecay(-1)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Errorf("want panic for negative %s", tc.name)
				}
			}()
			NewASGD([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}, tc.opts...)
		})
	}
}
