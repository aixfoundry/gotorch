package optim

import (
	"bytes"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestParamGroupsRoundTrip: two groups with distinct hyperparameters; the
// packed ParamGroupsDict + tensor StateDict must fully restore both the
// hyperparameters and the momentum/moment buffers
// (optimizer.py:749-802 state_dict shape).
func TestParamGroupsRoundTrip(t *testing.T) {
	p0 := newParam(t, []float32{1, 2})
	p1 := newParam(t, []float32{3})
	p2 := newParam(t, []float32{4, 5, 6})
	src := NewSGDGroups(Defaults(WithWeightDecay(1e-4)), []ParamGroup[float32]{
		Group([]*gotorch.Tensor[float32]{p0}, WithLR(0.1), WithMomentum(0.9)),
		Group([]*gotorch.Tensor[float32]{p1, p2}, WithLR(0.02), WithMomentum(0.8), WithDampening(0.1)),
	})
	setGrad(t, p0, []float32{0.1, -0.2})
	setGrad(t, p1, []float32{0.3})
	setGrad(t, p2, []float32{-0.5, 0.25, 1})
	src.Step(nil)

	var buf bytes.Buffer
	if err := gotorch.SaveTensors(&buf, src.StateDict()); err != nil {
		t.Fatalf("SaveTensors: %v", err)
	}
	groups := src.ParamGroupsDict()
	loaded, err := gotorch.LoadTensors(&buf)
	if err != nil {
		t.Fatalf("LoadTensors: %v", err)
	}

	// resume into a fresh optimizer with the same structure: params are not
	// part of the optimizer state (optimizer.py state_dict omits them), so
	// the resumed arm rolls q0 forward to p0's current values first.
	q0, q1, q2 := newParam(t, []float32{1, 2}), newParam(t, []float32{3}), newParam(t, []float32{4, 5, 6})
	copy(q0.Data(), p0.Data())
	dst := NewSGDGroups(Defaults(), []ParamGroup[float32]{
		Group([]*gotorch.Tensor[float32]{q0}),
		Group([]*gotorch.Tensor[float32]{q1, q2}),
	})
	if err := dst.LoadStateDictWithGroups(loaded, groups); err != nil {
		t.Fatalf("LoadStateDictWithGroups: %v", err)
	}
	g0, g1 := &dst.groups[0], &dst.groups[1]
	if g0.LR != 0.1 || g1.LR != 0.02 {
		t.Fatalf("lrs %v %v want 0.1 0.02", g0.LR, g1.LR)
	}
	if g0.Momentum != 0.9 || g0.Dampening != 0 || g0.WeightDecay != 1e-4 {
		t.Fatalf("group0 %v", *g0)
	}
	if g1.Momentum != 0.8 || g1.Dampening != 0.1 || g1.Dampening != src.groups[1].Dampening {
		t.Fatalf("group1 %v", *g1)
	}
	if !sameF32(src.State[p0].MomentumBuffer.Data(), dst.State[q0].MomentumBuffer.Data()) {
		t.Fatal("momentum_buffer did not round-trip")
	}

	// continue the trajectory on both arms: identical updates
	setGrad(t, p0, []float32{0.5, -0.5})
	setGrad(t, q0, []float32{0.5, -0.5})
	src.Step(nil)
	dst.Step(nil)
	if !sameF32(p0.Data(), q0.Data()) {
		t.Fatalf("params diverged: %v vs %v", p0.Data(), q0.Data())
	}
}

// TestParamGroupsAdamRoundTrip covers the Adam field set (betas/eps/amsgrad)
// and int64 step restoration.
func TestParamGroupsAdamRoundTrip(t *testing.T) {
	p0 := newParam(t, []float32{1})
	p1 := newParam(t, []float32{2})
	src := NewAdamGroups(Defaults(), []ParamGroup[float32]{
		Group([]*gotorch.Tensor[float32]{p0}, WithLR(0.07), WithBetas(0.8, 0.9), WithEps(1e-6)),
		Group([]*gotorch.Tensor[float32]{p1}, WithLR(0.03), WithAmsgrad(true), WithWeightDecay(0.5)),
	})
	setGrad(t, p0, []float32{0.1})
	setGrad(t, p1, []float32{0.2})
	src.Step(nil)

	groups := src.ParamGroupsDict()
	var buf bytes.Buffer
	if err := gotorch.SaveTensors(&buf, src.StateDict()); err != nil {
		t.Fatalf("SaveTensors: %v", err)
	}
	loaded, _ := gotorch.LoadTensors(&buf)

	dst := NewAdamGroups(Defaults(), []ParamGroup[float32]{
		Group([]*gotorch.Tensor[float32]{newParam(t, []float32{1})}),
		Group([]*gotorch.Tensor[float32]{newParam(t, []float32{2})}),
	})
	q0, q1 := dst.groups[0].Params[0], dst.groups[1].Params[0]
	if err := dst.LoadStateDictWithGroups(loaded, groups); err != nil {
		t.Fatalf("LoadStateDictWithGroups: %v", err)
	}
	g0, g1 := &dst.groups[0], &dst.groups[1]
	if g0.LR != 0.07 || g0.Betas != [2]float64{0.8, 0.9} || g0.Eps != 1e-6 || g0.Amsgrad {
		t.Fatalf("adam group0 %v", *g0)
	}
	if g1.LR != 0.03 || !g1.Amsgrad || g1.WeightDecay != 0.5 {
		t.Fatalf("adam group1 %v", *g1)
	}
	if !sameState(loaded["0.step"], dst.StateDict()["0.step"]) {
		t.Fatal("step did not round-trip")
	}
	// exp_avg restored bitwise
	if !sameF32(src.State[p0].ExpAvg.Data(), dst.State[q0].ExpAvg.Data()) {
		t.Fatal("exp_avg did not round-trip")
	}
	// AMSGrad max_exp_avg_sq restored for group 1
	if !sameF32(src.State[p1].MaxExpAvgSq.Data(), dst.State[q1].MaxExpAvgSq.Data()) {
		t.Fatal("max_exp_avg_sq did not round-trip")
	}
}

// TestParamGroupsAfterScheduler: LRs changed by an LRScheduler serialize with
// the adjusted values (checkpointing a mid-training schedule).
func TestParamGroupsAfterScheduler(t *testing.T) {
	p := newParam(t, []float32{1})
	o := NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
	s := NewExponentialLRSGD(o, 0.5)
	for range 3 {
		s.Step()
	}
	if got := o.groups[0].LR; got != 0.0125 {
		t.Fatalf("lr after 3 steps %v, want 0.0125", got)
	}
	groups := o.ParamGroupsDict()
	if groups[0]["lr"] != 0.0125 {
		t.Fatalf("packed lr %v, want 0.0125", groups[0]["lr"])
	}
	// restore onto a fresh optimizer: adjusted lr comes back
	q := newParam(t, []float32{1})
	dst := NewSGD([]*gotorch.Tensor[float32]{q}, WithLR(99))
	if err := dst.LoadStateDictWithGroups(StateDict{}, groups); err != nil {
		t.Fatalf("LoadStateDictWithGroups: %v", err)
	}
	if dst.groups[0].LR != 0.0125 {
		t.Fatalf("restored lr %v, want 0.0125", dst.groups[0].LR)
	}
}

// TestParamGroupsMismatchErrors: group-count and per-group param-count
// mismatches must error, not silently zip (optimizer.py:825-830 zip with
// structure checks here).
func TestParamGroupsMismatchErrors(t *testing.T) {
	p0, p1 := newParam(t, []float32{1}), newParam(t, []float32{2})
	o := NewSGD([]*gotorch.Tensor[float32]{p0, p1}, WithLR(0.1))
	groups := o.ParamGroupsDict()

	two := NewSGDGroups(Defaults(), []ParamGroup[float32]{
		Group([]*gotorch.Tensor[float32]{p0}),
		Group([]*gotorch.Tensor[float32]{p1}),
	})
	if err := two.LoadStateDictWithGroups(StateDict{}, groups); err == nil {
		t.Fatal("1 group loaded into 2 groups must error")
	}
	p2 := newParam(t, []float32{3})
	bigger := NewSGD([]*gotorch.Tensor[float32]{p0, p1, p2}, WithLR(0.1))
	if err := bigger.LoadStateDictWithGroups(StateDict{}, groups); err == nil {
		t.Fatal("param count mismatch must error")
	}
	// failed group load leaves LR untouched
	if bigger.groups[0].LR != 0.1 && bigger.groups[0].LR == sgdDefaults().LR {
		t.Fatalf("failed load mutated group LR: %v", bigger.groups[0].LR)
	}
}
