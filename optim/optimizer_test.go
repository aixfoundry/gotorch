package optim

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestOptimizerInterface pins every group-based optimizer to the Optimizer
// interface (LBFGS is exempt — its Step requires a closure; see the
// Optimizer doc comment and TestLBFGSRejectsNilClosure).
func TestOptimizerInterface(t *testing.T) {
	var _ Optimizer[float32] = (*SGD[float32])(nil)
	var _ Optimizer[float32] = (*Adam[float32])(nil)
	var _ Optimizer[float32] = (*AdamW[float32])(nil)
	var _ Optimizer[float32] = (*Adagrad[float32])(nil)
	var _ Optimizer[float32] = (*RMSProp[float32])(nil)
	var _ Optimizer[float32] = (*Adadelta[float32])(nil)
	var _ Optimizer[float32] = (*Adamax[float32])(nil)
	var _ Optimizer[float32] = (*ASGD[float32])(nil)
	var _ Optimizer[float32] = (*NAdam[float32])(nil)
	var _ Optimizer[float32] = (*RAdam[float32])(nil)
}

// TestPolymorphicStep drives a heterogeneous []Optimizer through the
// interface: one Step with a closure, one without (loss 0), ZeroGrad, and a
// Groups mutation visible on the concrete types.
func TestPolymorphicStep(t *testing.T) {
	p1 := newParam(t, []float32{1})
	p2 := newParam(t, []float32{2})
	opts := []Optimizer[float32]{
		NewSGD([]*gotorch.Tensor[float32]{p1}, WithLR(0.1)),
		NewAdam([]*gotorch.Tensor[float32]{p2}, WithLR(0.1)),
		NewAdamW([]*gotorch.Tensor[float32]{p2}, WithLR(0.1)),
		NewAdagrad([]*gotorch.Tensor[float32]{p2}, WithLR(0.1)),
		NewRMSProp([]*gotorch.Tensor[float32]{p2}, WithLR(0.1)),
		NewAdadelta([]*gotorch.Tensor[float32]{p2}, WithLR(0.1)),
		NewAdamax([]*gotorch.Tensor[float32]{p2}, WithLR(0.1)),
		NewASGD([]*gotorch.Tensor[float32]{newParam(t, []float32{2})}, WithLR(0.1)),
		NewNAdam([]*gotorch.Tensor[float32]{p2}, WithLR(0.1)),
		NewRAdam([]*gotorch.Tensor[float32]{p2}, WithLR(0.1)),
	}
	for i, o := range opts {
		p := o.Groups()[0].Params[0]
		setGrad(t, p, []float32{1})
		if loss := o.Step(func() float64 { return 0.5 }); loss != 0.5 {
			t.Errorf("opt %d: loss = %v, want 0.5", i, loss)
		}
		if loss := o.Step(nil); loss != 0 {
			t.Errorf("opt %d: nil-closure loss = %v, want 0", i, loss)
		}
		if got := len(o.Groups()); got != 1 {
			t.Errorf("opt %d: Groups() = %d entries, want 1", i, got)
		}
		o.ZeroGrad()
		if p.Grad() != nil {
			t.Errorf("opt %d: ZeroGrad left a grad", i)
		}
		// scheduler writes through Groups() must land on the live group
		for g := range o.Groups() {
			o.Groups()[g].LR = 0.07
		}
		if got := o.Groups()[0].LR; got != 0.07 {
			t.Errorf("opt %d: group LR = %v, want 0.07", i, got)
		}
		if math.IsNaN(float64(p.Data()[0])) {
			t.Errorf("opt %d: param is NaN", i)
		}
	}
}

// TestLRSchedulerAllOptimizers: each of the five schedulers over
// Adagrad/RMSProp/NAdam must produce the same LR sequence as over SGD — the
// formulas depend only on the groups (lr_scheduler.py semantics), and the
// writes must land on the live optimizer's groups.
func TestLRSchedulerAllOptimizers(t *testing.T) {
	cases := []struct {
		name string
		newO func(ps []*gotorch.Tensor[float32]) Optimizer[float32]
	}{
		{"adagrad", func(ps []*gotorch.Tensor[float32]) Optimizer[float32] { return NewAdagrad(ps, WithLR(0.1)) }},
		{"rmsprop", func(ps []*gotorch.Tensor[float32]) Optimizer[float32] { return NewRMSProp(ps, WithLR(0.1)) }},
		{"nadam", func(ps []*gotorch.Tensor[float32]) Optimizer[float32] { return NewNAdam(ps, WithLR(0.1)) }},
	}
	type sched struct {
		name string
		newS func(o Optimizer[float32]) *LRScheduler[float32]
		want []float64
	}
	scheds := []sched{
		{"steplr", func(o Optimizer[float32]) *LRScheduler[float32] { return NewStepLR(o, 2, 0.5) },
			[]float64{0.1, 0.05, 0.05, 0.025, 0.025}},
		{"exponentiallr", func(o Optimizer[float32]) *LRScheduler[float32] { return NewExponentialLRSGD(o, 0.9) },
			[]float64{0.09, 0.081, 0.0729, 0.06561, 0.059049}},
		{"cosineannealing", func(o Optimizer[float32]) *LRScheduler[float32] { return NewCosineAnnealingLR(o, 4) },
			[]float64{0.08535533905932738, 0.05, 0.01464466094067262, 0, 0.01464466094067262}},
		{"multisteplr", func(o Optimizer[float32]) *LRScheduler[float32] { return NewMultiStepLR(o, []int{2, 3}, 0.1) },
			[]float64{0.1, 0.01, 0.001, 0.001, 0.001}},
		{"lambdalr", func(o Optimizer[float32]) *LRScheduler[float32] {
			return NewLambdaLR(o, func(e int) float64 { return 1 / float64(1+e) })
		},
			[]float64{0.05, 0.03333333333333333, 0.025, 0.02, 0.016666666666666666}},
	}
	for _, oc := range cases {
		for _, sc := range scheds {
			t.Run(oc.name+"/"+sc.name, func(t *testing.T) {
				p := newParam(t, []float32{1})
				o := oc.newO([]*gotorch.Tensor[float32]{p})
				s := sc.newS(o)
				for e, want := range sc.want {
					s.Step()
					if got := s.LR(); math.Abs(got-want) > 1e-12 {
						t.Fatalf("epoch %d: lr = %v, want %v", e+1, got, want)
					}
					// the write must be visible on the optimizer itself
					if got := o.Groups()[0].LR; math.Abs(got-want) > 1e-12 {
						t.Fatalf("epoch %d: group lr = %v, want %v", e+1, got, want)
					}
				}
			})
		}
	}
}

// TestAdamWSchedulerThroughInterface: AdamW embeds *Adam; as an Optimizer its
// groups are the same slice Adam's scheduler would write.
func TestAdamWSchedulerThroughInterface(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewAdamW([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewExponentialLRSGD(o, 0.9)
	s.Step()
	if got := o.Groups()[0].LR; math.Abs(got-0.09) > 1e-12 {
		t.Fatalf("AdamW group lr = %v, want 0.09", got)
	}
}

// newParam makes a degree-1 leaf from data with requiresGrad set.
func newParam(t *testing.T, data []float32, sizes ...int) *gotorch.Tensor[float32] {
	t.Helper()
	if len(sizes) == 0 {
		sizes = []int{len(data)} // 1-D convenience for literal test data
	}
	p, err := gotorch.New(append([]float32(nil), data...), sizes...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if err := p.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	return p
}

// setGrad installs g as p's .grad through a throwaway p·g loss, so tests use
// only the public autograd surface.
func setGrad(t *testing.T, p *gotorch.Tensor[float32], g []float32) {
	t.Helper()
	p.ZeroGrad()
	gt, err := gotorch.New(append([]float32(nil), g...), p.Shape()...)
	if err != nil {
		t.Fatalf("New grad: %v", err)
	}
	prod, err := p.Mul(gt)
	if err != nil {
		t.Fatalf("Mul: %v", err)
	}
	loss, err := prod.Sum()
	if err != nil {
		t.Fatalf("Sum: %v", err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
}

func checkData(t *testing.T, p *gotorch.Tensor[float32], want []float32, tol float64) {
	t.Helper()
	got := p.Data()
	if len(got) != len(want) {
		t.Fatalf("len(data) = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > tol {
			t.Errorf("data[%d] = %v, want %v (±%v)", i, got[i], want[i], tol)
		}
	}
}

// TestZeroGradSetToNone covers optimizer.py:1109-1113 and the nil-grad skip:
// Step must leave params without a grad untouched instead of panicking.
func TestZeroGradSetToNone(t *testing.T) {
	for _, mk := range []struct {
		name string
		new  func(params []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		}
	}{
		{"SGD", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewSGD(ps, WithLR(0.1))
		}},
		{"Adam", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewAdam(ps, WithLR(0.1), WithBetas(0, 0))
		}},
	} {
		t.Run(mk.name, func(t *testing.T) {
			p := newParam(t, []float32{1, 2})
			q := newParam(t, []float32{3}) // never receives a grad
			o := mk.new([]*gotorch.Tensor[float32]{p, q})

			setGrad(t, p, []float32{1, 1})
			if p.Grad() == nil {
				t.Fatal("grad is nil after Backward")
			}
			o.Step(nil) // gradient present: p moves
			checkData(t, p, []float32{0.9, 1.9}, 1e-6)
			checkData(t, q, []float32{3}, 0) // nil grad: skipped, no panic

			o.ZeroGrad()
			if p.Grad() != nil {
				t.Error("Grad() != nil after ZeroGrad")
			}
			o.Step(nil) // nothing to update: must not panic or move p
			checkData(t, p, []float32{0.9, 1.9}, 1e-6)

			// closure nil returns 0; a non-nil closure returns its loss.
			if got := o.Step(nil); got != 0 {
				t.Errorf("Step(nil) = %v, want 0", got)
			}
			if got := o.Step(func() float64 { return 2.5 }); got != 2.5 {
				t.Errorf("Step(closure) = %v, want 2.5", got)
			}
		})
	}
}

// TestSGDGroupsDifferentLR checks per-group hyperparameters and defaults
// inheritance (optimizer.py:1242-1248): group 2 sets no LR and takes the
// optimizer default, group 1 overrides it and adds momentum.
func TestSGDGroupsDifferentLR(t *testing.T) {
	p1 := newParam(t, []float32{1})
	p2 := newParam(t, []float32{2})
	o := NewSGDGroups(Defaults(WithLR(0.2)), []ParamGroup[float32]{
		Group([]*gotorch.Tensor[float32]{p1}, WithLR(0.1)),
		Group([]*gotorch.Tensor[float32]{p2}, WithMomentum(0.9)),
	})
	for range 2 {
		setGrad(t, p1, []float32{1})
		setGrad(t, p2, []float32{1})
		o.Step(nil)
	}
	// p1: 1 - 0.1 - 0.1. p2: buf 1 then 1.9, 2 - 0.2 - 0.2*1.9.
	checkData(t, p1, []float32{0.8}, 1e-6)
	checkData(t, p2, []float32{1.42}, 1e-6)
}

// TestLinearRegressionConverges fits y = 3x with nn.Linear + MSELoss and
// requires a monotone-ish decreasing loss plus a weight near 3.
func TestLinearRegressionConverges(t *testing.T) {
	cases := []struct {
		name   string
		newOpt func(params []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		}
	}{
		{"SGD", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewSGD(ps, WithLR(0.05))
		}},
		{"Adam", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewAdam(ps, WithLR(0.08))
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runLinearConvergence(t, tc.name, tc.newOpt, 1.01)
		})
	}
}

// runLinearConvergence is the shared y = 3x harness: 300 steps of
// nn.Linear(1,1) + MSELoss driven by the optimizer produced by newOpt, then a
// weight check near 3 (loss must not rise beyond a small rebound; reboundTol
// scales that allowance — Rprop's oscillation needs a looser one).
func runLinearConvergence(t *testing.T, name string, newOpt func(params []*gotorch.Tensor[float32]) interface {
	Step(func() float64) float64
	ZeroGrad()
}, reboundTol float64) {
	t.Helper()
	initx.SetSeed(42)
	lin, err := nn.NewLinear[float32](1, 1, true)
	if err != nil {
		t.Fatalf("NewLinear: %v", err)
	}
	x, err := gotorch.New([]float32{0, 1, 2, 3}, 4, 1)
	if err != nil {
		t.Fatalf("New x: %v", err)
	}
	tgt, err := gotorch.New([]float32{0, 3, 6, 9}, 4, 1)
	if err != nil {
		t.Fatalf("New target: %v", err)
	}
	opt := newOpt([]*gotorch.Tensor[float32]{lin.Weight(), lin.Bias()})

	prev := math.Inf(1)
	for step := range 300 {
		opt.ZeroGrad()
		out, err := lin.Forward(x)
		if err != nil {
			t.Fatalf("step %d Forward: %v", step, err)
		}
		loss, err := nn.MSELoss[float32](out, tgt, nn.ReduceMean)
		if err != nil {
			t.Fatalf("step %d MSELoss: %v", step, err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatalf("step %d Backward: %v", step, err)
		}
		opt.Step(nil)
		lv, err := loss.Item()
		if err != nil {
			t.Fatalf("step %d Item: %v", step, err)
		}
		// Allow a small rebound (Adam overshoots before converging),
		// not a real loss increase.
		if float64(lv) > prev*reboundTol+1e-3 {
			t.Fatalf("step %d: loss rose from %v to %v", step, prev, lv)
		}
		prev = float64(lv)
	}
	if w := float64(lin.Weight().Data()[0]); math.Abs(w-3) >= 0.05 {
		t.Errorf("weight = %v, want 3 ±0.05", w)
	}
}
