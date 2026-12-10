package optim

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Every sequence below was pinned against real PyTorch 2.12.1
// (torch/optim/lr_scheduler.py) via the repo's reference interpreter
// (gotorch-py3); each value is scheduler.step() count → param group lr,
// starting from the constructor's initial step (lr_scheduler.py:176-180).
// Convention matches TestLRSchedulerSequences: want[e] is the LR after e
// Step() calls.

// stepSeq steps s n times, checking LR() against want after each step.
func stepSeq(t *testing.T, name string, s *LRScheduler[float32], want []float64) {
	t.Helper()
	for e, w := range want {
		s.Step()
		if got := s.LR(); math.Abs(got-w) > 1e-12 {
			t.Fatalf("%s epoch %d: lr = %v, want %v", name, e+1, got, w)
		}
	}
}

// TestConstantLRSequence: factor 0.5, total_iters 4 — lr×0.5 for epochs
// 0..3, restored ×2 at epoch 4 (lr_scheduler.py:858-865); torch pinned
// [0.05, 0.05, 0.05, 0.05, 0.1, 0.1, 0.1].
func TestConstantLRSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewConstantLR(o, 0.5, 4)
	if got := o.groups[0].LR; got != 0.05 { // constructor wrote the scaled LR
		t.Fatalf("constructor lr = %v, want 0.05", got)
	}
	stepSeq(t, "constantlr", s, []float64{0.05, 0.05, 0.05, 0.1, 0.1})
	// boundary: after total_iters the LR stays at base
	s.Step()
	if got := s.LR(); got != 0.1 {
		t.Fatalf("post-totalIters lr = %v, want 0.1", got)
	}
}

// TestLinearLRSequence: 0.1 → 1.0 over 4 iters; recursive multiplicative
// form (lr_scheduler.py:959-976); torch pinned
// [0.01, 0.0325, 0.055, 0.0775, 0.1, 0.1].
func TestLinearLRSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewLinearLR(o, 0.1, 1.0, 4)
	stepSeq(t, "linearlr", s, []float64{0.03250000000000001, 0.055000000000000014, 0.07750000000000003, 0.10000000000000003, 0.10000000000000003})
}

// TestMultiplicativeLRSequence: λ(step)=0.9 applies from step 1 (the
// constructor keeps the LR, lr_scheduler.py:575-585); torch pinned
// [0.1, 0.09, 0.081, 0.0729, ...]. λ receives the epoch argument: with
// λ(step)=0.5^step the factors are 0.5, 0.25, 0.125 (torch pinned).
func TestMultiplicativeLRSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewMultiplicativeLR(o, func(int) float64 { return 0.9 })
	stepSeq(t, "multiplicative", s, []float64{0.09000000000000001, 0.08100000000000002, 0.07290000000000002, 0.06561000000000002, 0.05904900000000002, 0.05314410000000002})

	p2 := newParam(t, []float32{1})
	o2 := NewSGD([]*gotorch.Tensor[float32]{p2}, WithLR(0.1))
	s2 := NewMultiplicativeLR(o2, func(step int) float64 { return math.Pow(0.5, float64(step)) })
	stepSeq(t, "multiplicative-pow", s2, []float64{0.05, 0.0125, 0.0015625, 9.765625e-05})
}

// TestPolynomialLRSequence: power 2, total_iters 4 (endFactor 0): closed
// form base·(1−min(e,T)/T)^power (lr_scheduler.py:1314-1330); torch pinned
// [0.1, 0.05625, 0.025, 0.00625, 0, 0].
func TestPolynomialLRSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewPolynomialLR(o, 2, 4, 0)
	stepSeq(t, "polynomial", s, []float64{0.05625, 0.024999999999999998, 0.0062499999999999995, 0, 0, 0})
	// boundary: epochs beyond total_iters clamp to the end value
	s.Step()
	if got := s.LR(); got != 0 {
		t.Fatalf("post-totalIters lr = %v, want 0", got)
	}
}

// TestPolynomialLREndFactor: endFactor 0.5 floors the decay at half the
// base (generalization of :1318-1322; endFactor 0 reproduces torch).
func TestPolynomialLREndFactor(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewPolynomialLR(o, 1, 4, 0.5)
	stepSeq(t, "poly-endfactor", s, []float64{0.0875, 0.075, 0.0625, 0.05, 0.05})
}

// TestCosineWarmRestartsSequence: T_0=3, T_mult=2 — periods 3 then 6; the
// restart at epoch 3 jumps back to base (SGDR). Closed form
// base·(1+cos(π·T_cur/T_i))/2 (lr_scheduler.py:2222-2227); torch pinned
// across both restart boundaries.
func TestCosineWarmRestartsSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewCosineAnnealingWarmRestarts(o, 3, 2)
	want := []float64{
		0.07500000000000001, 0.025000000000000012, 0.1, // restart at e=3
		0.09330127018922195, 0.07500000000000001, 0.05, 0.025000000000000012, 0.006698729810778065, 0.1, // restart at e=9
		0.09829629131445342, 0.09330127018922195,
	}
	stepSeq(t, "coswarm", s, want)
}

// TestCosineWarmRestartsTMultOne: T_0=2, T_mult=1 — restart every 2 epochs.
func TestCosineWarmRestartsTMultOne(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewCosineAnnealingWarmRestarts(o, 2, 1)
	// cos(π·0/2)=1 → 0.1; cos(π·1/2)=0 → 0.05; restart → 0.1; ...
	stepSeq(t, "coswarm-t1", s, []float64{0.05, 0.1, 0.05, 0.1, 0.05})
}

// TestCyclicLRSequence: triangular, base 0.05 max 0.1, up=down=3 (cycle of
// 6). get_lr lr_scheduler.py:2036-2049; torch pinned through two cycle
// boundaries (peaks at 0.1 at epochs 3 and 9).
func TestCyclicLRSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewCyclicLR(o, 0.05, 0.1, 3, 3, "triangular", 1)
	want := []float64{
		0.06666666666666668, 0.08333333333333333, 0.1,
		0.08333333333333334, 0.06666666666666665, 0.05,
		0.06666666666666671, 0.08333333333333331, 0.1, 0.08333333333333331,
	}
	stepSeq(t, "cycliclr", s, want)
}

// TestCyclicLRModes: triangular2 halves the amplitude per cycle; exp_range
// multiplies by gamma^epoch per iteration (lr_scheduler.py:1998-2003);
// torch pinned for both.
func TestCyclicLRModes(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewCyclicLR(o, 0.05, 0.1, 2, 2, "triangular2", 1)
	stepSeq(t, "cyclic2", s, []float64{
		0.07500000000000001, 0.1, 0.07500000000000001, 0.05,
		0.0625, 0.07500000000000001, 0.0625, 0.05,
		0.05625, 0.0625,
	})

	p2 := newParam(t, []float32{1})
	o2 := NewSGD([]*gotorch.Tensor[float32]{p2}, WithLR(0.1))
	s2 := NewCyclicLR(o2, 0.05, 0.1, 2, 2, "exp_range", 0.9)
	stepSeq(t, "cyclicexp", s2, []float64{
		0.07250000000000001, 0.09050000000000001, 0.06822500000000001, 0.05, 0.06476225000000001,
	})
}

// TestOneCycleLRSequence: max 0.2, total 8, pct_start 0.5, div 10,
// final_div 100. Cosine warmup (0.02→0.2 over steps 0..3) then cosine decay
// to 0.0002 (lr_scheduler.py:2431-2444 phases, :2516-2518 annealing); torch
// pinned including the phase boundary at epoch 4.
func TestOneCycleLRSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewOneCycleLR(o, 0.2, 8, 0.5, 10, 100)
	if got := o.groups[0].LR; math.Abs(got-0.02) > 1e-12 { // constructor wrote maxLR/divFactor
		t.Fatalf("constructor lr = %v, want 0.02", got)
	}
	want := []float64{
		0.065, 0.15499999999999997, 0.2,
		0.1707399674405361, 0.10010000000000001, 0.02946003255946391, 0.0002,
	}
	stepSeq(t, "onecycle", s, want)
	// boundary: stepping past total_steps panics (lr_scheduler.py:2568-2570)
	s.Step() // epoch 8 == total_steps: still fine
	defer func() {
		if recover() == nil {
			t.Error("want panic after total_steps")
		}
	}()
	s.Step() // epoch 9 > total_steps: panic
}

// TestSequentialLRSequence: ConstantLR(0.5, 3) then LinearLR(0.1→1.0, 4)
// at milestone 3. The milestone step re-anchors the incoming scheduler at
// its epoch-0 value from its base LRs (lr_scheduler.py:1191 _update_lr(0),
// closed-form semantics: 0.1·0.1 = 0.01); torch pinned across the boundary.
func TestSequentialLRSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s1 := NewConstantLR(o, 0.5, 3)
	s2 := NewLinearLR(o, 0.1, 1.0, 4)
	s := NewSequentialLR(o, []*LRScheduler[float32]{s1, s2}, []int{3})
	if got := o.groups[0].LR; got != 0.05 { // constructor applies the first schedule
		t.Fatalf("constructor lr = %v, want 0.05", got)
	}
	want := []float64{
		0.05, 0.05, // segment 1
		0.010000000000000002, 0.03250000000000001, 0.055000000000000014, // milestone jump then segment 2
		0.07750000000000003, 0.10000000000000003, 0.10000000000000003,
	}
	stepSeq(t, "sequential", s, want)
}

// TestChainedSchedulerSequence: ExponentialLR(0.9) × MultiStepLR([4], 0.1).
// Every sub-scheduler advances per Step and both write the same groups, so
// factors compound multiplicatively (lr_scheduler.py:1538-1542); LR()
// reports the tail scheduler's value (:1543). Torch pinned including the
// milestone at epoch 4 (0.0729 → ×0.1 → 0.006561).
func TestChainedSchedulerSequence(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	a := NewExponentialLRSGD(o, 0.9)
	b := NewMultiStepLR(o, []int{4}, 0.1)
	s := NewChainedScheduler([]*LRScheduler[float32]{a, b})
	if got := s.LR(); got != 0.1 { // constructor reads the group LR untouched
		t.Fatalf("constructor lr = %v, want 0.1", got)
	}
	stepSeq(t, "chained", s, []float64{
		0.09000000000000001, 0.08100000000000002, 0.07290000000000002,
		0.006561000000000002, // 0.9^4 × 0.1 at the milestone
		0.005904900000000002, 0.005314410000000002, 0.004782969000000002,
	})
}

// TestReduceLROnPlateauMin: min mode, factor 0.1, patience 2, rel threshold
// 1e-4, cooldown 1 (lr_scheduler.py:1688-1716). Torch pinned: two bad steps
// beyond patience trigger one reduction at metric 0.94; the cooldown step
// then swallows the next bad step, so the lr stays 0.01 for the rest.
func TestReduceLROnPlateauMin(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewReduceLROnPlateau(o, "min", 0.1, 2, 1e-4, 1)
	for _, tc := range []struct {
		metric, wantLR float64
	}{
		{1.0, 0.1},   // baseline: best
		{0.9, 0.1},   // improvement (0.9 < 1.0·0.9999)
		{0.95, 0.1},  // bad 1
		{0.95, 0.1},  // bad 2
		{0.94, 0.01}, // bad 3 → > patience → reduce; cooldown starts
		{0.94, 0.01}, // bad step swallowed by cooldown
		{0.5, 0.01},  // improvement resets counters (0.5 < 0.9·0.9999? no → bad but cooldown counter now 0, numBad 1)
		{0.5, 0.01},
		{0.49, 0.01},
	} {
		s.Step(tc.metric)
		if got := s.LR(); math.Abs(got-tc.wantLR) > 1e-12 {
			t.Fatalf("metric %v: lr = %v, want %v", tc.metric, got, tc.wantLR)
		}
		if got := o.groups[0].LR; got != s.LR() {
			t.Fatalf("metric %v: group lr %v diverges from LR() %v", tc.metric, got, s.LR())
		}
	}
}

// TestReduceLROnPlateauMax: max mode, patience 1, no cooldown. Torch
// pinned: reductions at the 3rd and 5th steps (two consecutive bad metrics
// each time).
func TestReduceLROnPlateauMax(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewReduceLROnPlateau(o, "max", 0.5, 1, 1e-4, 0)
	for _, tc := range []struct {
		metric, wantLR float64
	}{
		{0.3, 0.1},   // baseline
		{0.3, 0.1},   // bad 1
		{0.3, 0.05},  // bad 2 → reduce
		{0.3, 0.05},  // bad 1
		{0.3, 0.025}, // bad 2 → reduce
	} {
		s.Step(tc.metric)
		if got := s.LR(); math.Abs(got-tc.wantLR) > 1e-12 {
			t.Fatalf("metric %v: lr = %v, want %v", tc.metric, got, tc.wantLR)
		}
	}
}

// TestReduceLROnPlateauPatienceZero: patience 0 reduces on the first bad
// metric (torch pinned).
func TestReduceLROnPlateauPatienceZero(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewReduceLROnPlateau(o, "min", 0.5, 0, 1e-4, 0)
	for _, tc := range []struct {
		metric, wantLR float64
	}{
		{1.0, 0.1},   // baseline
		{1.0, 0.05},  // bad → reduce (not < 1.0·0.9999)
		{0.9, 0.05},  // improvement
		{1.0, 0.025}, // bad → reduce
	} {
		s.Step(tc.metric)
		if got := s.LR(); math.Abs(got-tc.wantLR) > 1e-12 {
			t.Fatalf("metric %v: lr = %v, want %v", tc.metric, got, tc.wantLR)
		}
	}
}

// TestSchedulerErrors checks the constructor/validation panics mirroring the
// lr_scheduler.py ValueErrors, two per scheduler where the source checks
// them.
func TestSchedulerErrors(t *testing.T) {
	mk := func() Optimizer[float32] {
		p := newParam(t, []float32{1})
		return NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	}
	cases := []struct {
		name string
		fn   func()
	}{
		{"constant-factor>1", func() { NewConstantLR(mk(), 1.5, 4) }},                        // :806-809
		{"constant-factor<0", func() { NewConstantLR(mk(), -0.1, 4) }},                       // :806-809
		{"constant-totalIters", func() { NewConstantLR(mk(), 0.5, 0) }},                      // ctor guard
		{"linear-start>1", func() { NewLinearLR(mk(), 1.2, 1.0, 4) }},                        // :919-922
		{"linear-start<=0", func() { NewLinearLR(mk(), 0, 1.0, 4) }},                         // :919-922
		{"linear-end>1", func() { NewLinearLR(mk(), 0.1, 1.5, 4) }},                          // :924-927
		{"linear-end<0", func() { NewLinearLR(mk(), 0.1, -0.1, 4) }},                         // :924-927
		{"linear-totalIters", func() { NewLinearLR(mk(), 0.1, 1.0, 0) }},                     // ctor guard
		{"multiplicative-nil", func() { NewMultiplicativeLR(mk(), nil) }},                    // :506-508
		{"polynomial-totalIters", func() { NewPolynomialLR(mk(), 1, 0, 0) }},                 // ctor guard
		{"coswarm-t0", func() { NewCosineAnnealingWarmRestarts(mk(), 0, 2) }},                // :2180-2181
		{"coswarm-tmult", func() { NewCosineAnnealingWarmRestarts(mk(), 3, 0) }},             // :2182-2183
		{"cyclic-up", func() { NewCyclicLR(mk(), 0.05, 0.1, 0, 3, "triangular", 1) }},        // ctor guard
		{"cyclic-mode", func() { NewCyclicLR(mk(), 0.05, 0.1, 3, 3, "bogus", 1) }},           // :1970-1972
		{"onecycle-total", func() { NewOneCycleLR(mk(), 0.2, 0, 0.5, 10, 100) }},             // :2351-2353
		{"onecycle-pct", func() { NewOneCycleLR(mk(), 0.2, 8, 1.5, 10, 100) }},               // :2447-2450
		{"onecycle-div", func() { NewOneCycleLR(mk(), 0.2, 8, 0.5, 0, 100) }},                // ctor guard
		{"plateau-factor", func() { NewReduceLROnPlateau(mk(), "min", 1.0, 2, 1e-4, 0) }},    // :1665-1667
		{"plateau-mode", func() { NewReduceLROnPlateau(mk(), "sideways", 0.1, 2, 1e-4, 0) }}, // :1773-1775
		{"sequential-empty", func() { NewSequentialLR(mk(), nil, nil) }},                     // :1115-1117
		{"sequential-count", func() { // :1156-1160
			o := mk()
			s1 := NewConstantLR(o, 0.5, 3)
			NewSequentialLR(o, []*LRScheduler[float32]{s1}, []int{3, 4})
		}},
		{"sequential-milestones", func() { // increasing check
			o := mk()
			s1 := NewConstantLR(o, 0.5, 3)
			s2 := NewConstantLR(o, 0.5, 3)
			NewSequentialLR(o, []*LRScheduler[float32]{s1, s2}, []int{4, 3})
		}},
		{"sequential-opt-mismatch", func() { // :1140-1145
			o := mk()
			other := mk()
			s1 := NewConstantLR(o, 0.5, 3)
			s2 := NewConstantLR(other, 0.5, 3)
			NewSequentialLR(o, []*LRScheduler[float32]{s1, s2}, []int{3})
		}},
		{"chained-empty", func() { NewChainedScheduler([]*LRScheduler[float32]{}) }}, // :1504-1506
		{"chained-opt-mismatch", func() { // :1524-1529
			s1 := NewConstantLR(mk(), 0.5, 3)
			s2 := NewConstantLR(mk(), 0.5, 3)
			NewChainedScheduler([]*LRScheduler[float32]{s1, s2})
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Error("want panic")
				}
			}()
			tc.fn()
		})
	}
}
