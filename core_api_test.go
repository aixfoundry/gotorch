package gotorch

import (
	"math"
	"slices"
	"testing"
)

// enableGradFor wraps a leaf creation with requires_grad=true (shared
// helper shape with autograd_test.go's leafF64; f32 variant lives here to
// keep files independent).
func leafCoreF32(t *testing.T, data []float32, sizes ...int) *Tensor[float32] {
	t.Helper()
	x, err := New(data, sizes...)
	requireNoErr(t, err)
	requireNoErr(t, x.SetRequiresGrad(true))
	return x
}

// TestEnableGradNoGradNesting pins the torch-2.12.1-probed nesting
// semantics: NoGrad inside EnableGrad turns recording off locally;
// EnableGrad inside NoGrad turns it back on locally (probe:
// "enable-in-nograd grad_fn: True", "nograd-in-enable grad_fn: False").
func TestEnableGradNoGradNesting(t *testing.T) {
	if !IsGradEnabled() {
		t.Fatal("default grad mode must be on")
	}
	// EnableGrad inside NoGrad builds a graph locally.
	got := NoGrad(func() bool {
		x := leafCoreF32(t, []float32{1, 2}, 2)
		y := NoGrad(func() *Tensor[float32] { y, err := x.Mul(x); requireNoErr(t, err); return y })
		if y.Impl.GradFn != nil {
			t.Fatal("plain NoGrad multiply must not record")
		}
		z := EnableGrad(func() *Tensor[float32] { z, err := x.Mul(x); requireNoErr(t, err); return z })
		return z.Impl.GradFn != nil
	})
	if !got {
		t.Fatal("EnableGrad inside NoGrad must record (torch: grad_fn != None)")
	}
	if !IsGradEnabled() {
		t.Fatal("NoGrad must restore the outer mode")
	}
	// NoGrad inside EnableGrad suppresses recording locally.
	off := EnableGrad(func() bool {
		x := leafCoreF32(t, []float32{3}, 1)
		y := NoGrad(func() *Tensor[float32] { y, err := x.Mul(x); requireNoErr(t, err); return y })
		return y.Impl.GradFn == nil
	})
	if !off {
		t.Fatal("NoGrad inside EnableGrad must not record")
	}
	if !IsGradEnabled() {
		t.Fatal("EnableGrad must restore the outer mode")
	}
}

// TestEnableGradBackwardFlows checks that a graph built under
// EnableGrad-inside-NoGrad actually backward-propagates.
func TestEnableGradBackwardFlows(t *testing.T) {
	res := NoGrad(func() float64 {
		return EnableGrad(func() float64 {
			x := leafCoreF32(t, []float32{2, 3}, 2)
			y, err := x.Mul(x)
			requireNoErr(t, err)
			s, err := y.Sum()
			requireNoErr(t, err)
			requireNoErr(t, s.Backward(nil))
			g := x.Grad()
			if g == nil {
				t.Fatal("EnableGrad-inside-NoGrad graph produced no leaf grad")
			}
			sg, err := g.Sum()
			requireNoErr(t, err)
			v, err := sg.Item()
			requireNoErr(t, err)
			return float64(v)
		})
	})
	if res != 10 { // d/dx sum(x^2) = 2x = 4+6
		t.Fatalf("grad sum = %v, want 10", res)
	}
}

// TestRNGStateRoundTrip pins bit-exact stream resume: snapshot, consume,
// restore, consume again — the second consumption must equal the first
// (probe contract: "set 后采样流与原流逐位一致").
func TestRNGStateRoundTrip(t *testing.T) {
	ManualSeed(42)
	snap, err := GetRNGState()
	requireNoErr(t, err)

	a1, err := Rand[float64](3, 4)
	requireNoErr(t, err)
	p1, err := RandPerm(17)
	requireNoErr(t, err)

	requireNoErr(t, SetRNGState(snap))
	a2, err := Rand[float64](3, 4)
	requireNoErr(t, err)
	p2, err := RandPerm(17)
	requireNoErr(t, err)

	if !slices.Equal(a1.Data(), a2.Data()) {
		t.Fatal("Rand stream diverged after SetRNGState(GetRNGState())")
	}
	if !slices.Equal(p1.Data(), p2.Data()) {
		t.Fatal("RandPerm stream diverged after state restore")
	}

	// Different consumption point → different values, snapshot still valid.
	a3, err := Rand[float64](3, 4)
	requireNoErr(t, err)
	if slices.Equal(a1.Data(), a3.Data()) {
		t.Fatal("stream did not advance between draws")
	}

	// Snapshot taken after ManualSeed resumes to the same fresh-seed stream.
	ManualSeed(7)
	snap7, err := GetRNGState()
	requireNoErr(t, err)
	b1, err := Randn[float32](5)
	requireNoErr(t, err)
	ManualSeed(99) // move far away
	requireNoErr(t, SetRNGState(snap7))
	b2, err := Randn[float32](5)
	requireNoErr(t, err)
	if !slices.Equal(b1.Data(), b2.Data()) {
		t.Fatal("Randn stream diverged after ManualSeed+SetRNGState round trip")
	}
}

// fakeOpt records Step/ZeroGrad calls for GradScaler tests.
type fakeOpt struct{ steps, zeros int }

func (f *fakeOpt) Step(func() float64) float64 { f.steps++; return 0 }
func (f *fakeOpt) ZeroGrad()                   { f.zeros++ }

// TestGradScalerMathPins the torch-2.12.1-probed scaling arithmetic:
// Scaled multiplies the loss by the scale; Unscale divides gradients back
// so a finite step reproduces the unscaled update; Step skips on
// non-finite gradients and Update backs off by backoffFactor per inf step
// (probe: scale 8→4→2→1 under consecutive found_inf).
func TestGradScalerMath(t *testing.T) {
	scf := NewGradScaler[float64](8, 2, 0.5, 2)
	if scf.Scale() != 8 {
		t.Fatalf("init scale %v, want 8", scf.Scale())
	}

	sc32 := NewGradScaler[float32](8, 2, 0.5, 2)
	x := leafCoreF32(t, []float32{1, 2}, 2)
	loss, err := x.Mul(x)
	requireNoErr(t, err)
	sum, err := loss.Sum()
	requireNoErr(t, err)
	scaled, err := sc32.Scaled(sum)
	requireNoErr(t, err)
	if got := scaled.Data()[0]; got != 8*5 {
		t.Fatalf("scaled loss %v, want 40", got)
	}
	// Backward through the scaled loss: leaf grads are scale×(2x).
	requireNoErr(t, scaled.Backward(nil))
	g := x.Grad().Data()
	if g[0] != 16 || g[1] != 32 {
		t.Fatalf("scaled grads %v, want [16 32]", g)
	}

	// Unscale divides by the scale, recovering [2 2] — here the scaled
	// backward ran through scf (scale 8) and Unscale uses scu's scale 8.
	scu := NewGradScaler[float64](8, 2, 0.5, 2)
	params, err := New([]float64{1, 1}, 2)
	requireNoErr(t, err)
	requireNoErr(t, params.SetRequiresGrad(true))
	l, err := params.Mul(params)
	requireNoErr(t, err)
	s64, err := l.Sum()
	requireNoErr(t, err)
	sl, err := scf.Scaled(s64)
	requireNoErr(t, err)
	requireNoErr(t, sl.Backward(nil))
	scu.Unscale([]*Tensor[float64]{params})
	got := params.Grad().Data()
	if got[0] != 2 || got[1] != 2 {
		t.Fatalf("unscaled grads %v, want [2 2]", got)
	}

	// Update growth: growthInterval clean steps double the scale
	// (growthInterval=2 → two Updates trigger one ×growthFactor).
	opt := &fakeOpt{}
	if !scu.Step(opt) {
		t.Fatal("finite step must run the optimizer")
	}
	scu.Update()
	scu.Update()
	if scu.Scale() != 16 || opt.steps != 1 {
		t.Fatalf("scale %v after 2 clean updates (want 16), steps %d", scu.Scale(), opt.steps)
	}
}

// TestGradScalerInfSkipsStep injects a non-finite gradient and pins:
// the optimizer does not step, gradients are zeroed, and each Update backs
// the scale off by backoffFactor (torch probe: weight delta 0, scale
// 8→4→2→1).
func TestGradScalerInfSkipsStep(t *testing.T) {
	sc := NewGradScaler[float64](8, 2, 0.5, 2)
	p, err := New([]float64{1, 2}, 2)
	requireNoErr(t, err)
	requireNoErr(t, p.SetRequiresGrad(true))
	// Inject inf into the leaf gradient directly (the f16-overflow analog).
	p.Impl.Grad, err = New([]float64{math.Inf(1), 2}, 2)
	requireNoErr(t, err)

	opt := &fakeOpt{}
	sc.Unscale([]*Tensor[float64]{p})
	if stepped := sc.Step(opt); stepped {
		t.Fatal("non-finite grad must skip the step")
	}
	if opt.steps != 0 || opt.zeros != 1 {
		t.Fatalf("skipped step: opts %+v, want steps=0 zeros=1", opt)
	}
	sc.Update()
	if sc.Scale() != 4 {
		t.Fatalf("scale %v after inf update, want 4", sc.Scale())
	}
	// After backoff the clean path resumes growing.
	sc.Unscale([]*Tensor[float64]{p}) // grad still inf in buffer? No: Step zeroed via opt; re-inject clean grad
	p.Impl.Grad, err = New([]float64{1, 2}, 2)
	requireNoErr(t, err)
	sc.Unscale([]*Tensor[float64]{p})
	if !sc.Step(opt) {
		t.Fatal("finite grad after backoff must step")
	}
	sc.Update()
	sc.Update()
	if sc.Scale() != 8 {
		t.Fatalf("scale %v after 2 clean updates, want 8", sc.Scale())
	}
}
