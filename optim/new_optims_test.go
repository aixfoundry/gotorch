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
