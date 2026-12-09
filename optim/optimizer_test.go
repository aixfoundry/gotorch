package optim

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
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
