package optim

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestLRSchedulerSequences pins each scheduler's first five epoch LRs against
// hand-computed values from the lr_scheduler.py formulas. Convention: the
// constructor sets last_epoch 0 with lr = base (lr_scheduler.py:176-180
// _initial_step), each Step() advances to epoch 1, 2, ... and applies
// get_lr (:287).
func TestLRSchedulerSequences(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	cases := []struct {
		name string
		s    *LRScheduler[float32]
		// want[e] = lr after advancing to epoch e (e = number of Step calls)
		want []float64
	}{
		{
			// StepLR(stepSize=2, gamma=0.5): decays when the epoch REACHES a
			// multiple of 2 (lr_scheduler.py:661): e=2 → 0.05, e=4 → 0.025.
			name: "steplr",
			s:    NewStepLR(o, 2, 0.5),
			want: []float64{0.1, 0.05, 0.05, 0.025, 0.025},
		},
		{
			// ExponentialLR(gamma=0.9): ×0.9 each epoch after the initial step.
			name: "exponentiallr",
			s:    NewExponentialLRSGD(o, 0.9),
			want: []float64{0.09, 0.081, 0.0729, 0.06561, 0.059049},
		},
		{
			// MultiStepLR(milestones=[2,3], gamma=0.1): ×0.1 when the epoch
			// reaches 2 and again at 3 (lr_scheduler.py:751-756).
			name: "multisteplr",
			s:    NewMultiStepLR(o, []int{2, 3}, 0.1),
			want: []float64{0.1, 0.01, 0.001, 0.001, 0.001},
		},
		{
			// LambdaLR(fn = 1/(1+epoch)): base·fn(epoch) at epochs 1..4
			// (lr_scheduler.py:464 base_lr * lmbda(last_epoch)).
			name: "lambdalr",
			s:    NewLambdaLR(o, func(e int) float64 { return 1 / float64(1+e) }),
			want: []float64{0.05, 0.03333333333333333, 0.025, 0.02, 0.016666666666666666},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// reset the shared optimizer's group LR for the next scheduler
			o.groups[0].LR = 0.1
			for e, want := range tc.want {
				tc.s.Step()
				if got := tc.s.LR(); math.Abs(got-want) > 1e-12 {
					t.Fatalf("epoch %d: lr = %v, want %v", e+1, got, want)
				}
			}
		})
	}
}

// TestCosineAnnealingLRSequence checks the closed form (lr_scheduler.py
// :1483-1487) with lr0=0.1, T_max=4 over five epochs, against values computed
// with math.Cos at test run time (the formula is the fixture, the arithmetic
// is pinned by the explicit first-epoch constant).
func TestCosineAnnealingLRSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewCosineAnnealingLR(o, 4)
	// closed form b·(1+cos(π·e/4))/2 at e=1..5 (symmetric around the trough
	// at e=4): cos(π/4)=√2/2, cos(π/2)=0, cos(3π/4)=−√2/2, cos(5π/4)=−√2/2.
	want := []float64{0.08535533905932738, 0.05, 0.01464466094067262, 0, 0.01464466094067262}
	for e, w := range want {
		s.Step()
		if got := s.LR(); math.Abs(got-w) > 1e-12 {
			t.Fatalf("epoch %d: lr = %v, want %v", e+1, got, w)
		}
	}
}

// TestSchedulerSGDEndToEnd: three optimizer steps under StepLR — the group's
// live LR must actually change and move the param accordingly.
func TestSchedulerSGDEndToEnd(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewStepLR(o, 2, 0.5) // halve every 2 epochs
	// epoch 1: lr 0.1 → p = 1 − 0.1 = 0.9; scheduler.step() after
	// optimizer.step(): StepLR decays at the END of epoch 2 (2%stepSize==0),
	// so the epoch-2 optimizer step still uses 0.1 (PyTorch call order).
	setGrad(t, p, []float32{1})
	o.Step(nil)
	s.Step()
	if got := o.groups[0].LR; got != 0.1 {
		t.Fatalf("epoch 1 lr = %v, want 0.1", got)
	}
	// epoch 2: still lr 0.1 → p = 0.9 − 0.1 = 0.8; the ×0.5 lands for epoch 3.
	setGrad(t, p, []float32{1})
	o.Step(nil)
	s.Step()
	if got := o.groups[0].LR; got != 0.05 {
		t.Fatalf("epoch 2 lr (after decay) = %v, want 0.05", got)
	}
	checkData(t, p, []float32{0.8}, 1e-6)
	// LR() mirrors the group value.
	if s.LR() != 0.05 {
		t.Fatalf("LR() = %v, want 0.05", s.LR())
	}
}

// TestMultiStepLRInvalidMilestones mirrors lr_scheduler.py:692 ("Must be
// increasing").
func TestMultiStepLRInvalidMilestones(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("want panic for decreasing milestones")
		}
	}()
	p := newParam(t, []float32{1})
	NewMultiStepLR(NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1)), []int{3, 2}, 0.1)
}
