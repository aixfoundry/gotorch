package optim

import (
	"bytes"
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestNewOptimsLinearRegressionConverges fits y = 3x with every new optimizer
// (nn.Linear + MSELoss, seed fixed) and requires a weight near 3.
func TestNewOptimsLinearRegressionConverges(t *testing.T) {
	cases := []struct {
		name   string
		newOpt func(params []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		}
	}{
		{"adagrad", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewAdagrad(ps, WithLR(0.5))
		}},
		{"rmsprop", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewRMSProp(ps, WithLR(0.05))
		}},
		{"adadelta", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewAdadelta(ps, WithLR(5.0))
		}},
		{"adamax", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewAdamax(ps, WithLR(0.2))
		}},
		{"asgd", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewASGD(ps, WithLR(0.02))
		}},
		{"nadam", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewNAdam(ps, WithLR(0.2))
		}},
		{"radam", func(ps []*gotorch.Tensor[float32]) interface {
			Step(func() float64) float64
			ZeroGrad()
		} {
			return NewRAdam(ps, WithLR(0.3))
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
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
			opt := tc.newOpt([]*gotorch.Tensor[float32]{lin.Weight(), lin.Bias()})
			for step := range 400 {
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
			}
			if w := float64(lin.Weight().Data()[0]); math.Abs(w-3) >= 0.05 {
				t.Errorf("weight = %v, want 3 ±0.05", w)
			}
		})
	}
}

// TestNewOptimsStateRoundTrip saves state after one step and requires the
// resumed optimizer to reproduce the uninterrupted trajectory bitwise
// (state_dict_test.go style).
func TestNewOptimsStateRoundTrip(t *testing.T) {
	grads := [][]float32{{0.1, -0.2}, {0.3, 0.4}, {-0.5, 0.25}}
	init := []float32{1, 2}
	cases := []struct {
		name   string
		newOpt func(*gotorch.Tensor[float32]) stateful
	}{
		{"adagrad", func(p *gotorch.Tensor[float32]) stateful {
			return NewAdagrad([]*gotorch.Tensor[float32]{p}, WithLR(0.1), WithLRDecay(0.1), WithWeightDecay(0.05))
		}},
		{"rmsprop momentum centered", func(p *gotorch.Tensor[float32]) stateful {
			return NewRMSProp([]*gotorch.Tensor[float32]{p}, WithLR(0.1), WithMomentum(0.9), WithCentered(true))
		}},
		{"adadelta", func(p *gotorch.Tensor[float32]) stateful {
			return NewAdadelta([]*gotorch.Tensor[float32]{p}, WithLR(1), WithRho(0.8))
		}},
		{"adamax", func(p *gotorch.Tensor[float32]) stateful {
			return NewAdamax([]*gotorch.Tensor[float32]{p}, WithLR(0.1), WithWeightDecay(0.05))
		}},
		{"asgd", func(p *gotorch.Tensor[float32]) stateful {
			return NewASGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1), WithT0(3))
		}},
		{"nadam decoupled", func(p *gotorch.Tensor[float32]) stateful {
			return NewNAdam([]*gotorch.Tensor[float32]{p}, WithLR(0.1), WithWeightDecay(0.05), WithDecoupledWD(true))
		}},
		{"radam", func(p *gotorch.Tensor[float32]) stateful {
			return NewRAdam([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runStateRoundTrip(t, tc.newOpt, init, grads)
		})
	}
}

// runStateRoundTrip is the shared 3-step save/resume/compare harness.
func runStateRoundTrip(t *testing.T, newOpt func(*gotorch.Tensor[float32]) stateful, init []float32, grads [][]float32) {
	t.Helper()
	pRef := newParam(t, init)
	pResumed := newParam(t, init)
	ref := newOpt(pRef)
	resumed := newOpt(pResumed)

	setGrad(t, pRef, grads[0])
	setGrad(t, pResumed, grads[0])
	ref.Step(nil)
	resumed.Step(nil)

	var buf bytes.Buffer
	if err := gotorch.SaveTensors(&buf, resumed.StateDict()); err != nil {
		t.Fatalf("SaveTensors: %v", err)
	}
	loaded, err := gotorch.LoadTensors(&buf)
	if err != nil {
		t.Fatalf("LoadTensors: %v", err)
	}
	fresh := newOpt(pResumed)
	if err := fresh.LoadStateDict(loaded); err != nil {
		t.Fatalf("LoadStateDict: %v", err)
	}

	for i, g := range grads[1:] {
		setGrad(t, pRef, g)
		setGrad(t, pResumed, g)
		ref.Step(nil)
		fresh.Step(nil)
		if !sameF32(pRef.Data(), pResumed.Data()) {
			t.Fatalf("step %d: params %v want %v", i+2, pResumed.Data(), pRef.Data())
		}
	}

	sdRef, sdResumed := ref.StateDict(), fresh.StateDict()
	if len(sdRef) != len(sdResumed) {
		t.Fatalf("state sizes %d and %d", len(sdRef), len(sdResumed))
	}
	for k, v := range sdRef {
		if !sameState(v, sdResumed[k]) {
			t.Fatalf("state %q did not round-trip", k)
		}
	}
}

// TestNewOptimsParamGroupsRoundTrip checks that the extended packGroups fields
// (alpha, rho, lambd, t0, centered, momentum_decay, decoupled_weight_decay,
// lr_decay, initial_accumulator_value) survive a dict round-trip.
func TestNewOptimsParamGroupsRoundTrip(t *testing.T) {
	p := newParam(t, []float32{1})
	src := NewRMSProp([]*gotorch.Tensor[float32]{p},
		WithLR(0.07), WithAlpha(0.7), WithMomentum(0.5), WithCentered(true), WithWeightDecay(0.1))
	setGrad(t, p, []float32{0.2})
	src.Step(nil)
	groups := src.ParamGroupsDict()
	q := newParam(t, []float32{1})
	dst := NewRMSProp([]*gotorch.Tensor[float32]{q})
	if err := dst.LoadStateDictWithGroups(StateDict{}, groups); err != nil {
		t.Fatalf("LoadStateDictWithGroups: %v", err)
	}
	g := dst.groups[0]
	if g.LR != 0.07 || g.Alpha != 0.7 || g.Momentum != 0.5 || !g.Centered || g.WeightDecay != 0.1 {
		t.Fatalf("rmsprop group %v", g)
	}

	srcA := NewAdagrad([]*gotorch.Tensor[float32]{p}, WithLR(0.2), WithLRDecay(0.3), WithInitialAccum(0.5))
	groupsA := srcA.ParamGroupsDict()
	dstA := NewAdagrad([]*gotorch.Tensor[float32]{newParam(t, []float32{1})})
	if err := dstA.LoadStateDictWithGroups(StateDict{}, groupsA); err != nil {
		t.Fatalf("adagrad load: %v", err)
	}
	if dstA.groups[0].LRDecay != 0.3 || dstA.groups[0].InitialAccum != 0.5 {
		t.Fatalf("adagrad group %v", dstA.groups[0])
	}

	srcS := NewASGD([]*gotorch.Tensor[float32]{p}, WithLambd(0.4), WithT0(9), WithAlpha(0.6))
	groupsS := srcS.ParamGroupsDict()
	dstS := NewASGD([]*gotorch.Tensor[float32]{newParam(t, []float32{1})})
	if err := dstS.LoadStateDictWithGroups(StateDict{}, groupsS); err != nil {
		t.Fatalf("asgd load: %v", err)
	}
	if dstS.groups[0].Lambd != 0.4 || dstS.groups[0].T0 != 9 || dstS.groups[0].Alpha != 0.6 {
		t.Fatalf("asgd group %v", dstS.groups[0])
	}

	srcN := NewNAdam([]*gotorch.Tensor[float32]{p}, WithMomentumDecay(0.02), WithDecoupledWD(true))
	groupsN := srcN.ParamGroupsDict()
	dstN := NewNAdam([]*gotorch.Tensor[float32]{newParam(t, []float32{1})})
	if err := dstN.LoadStateDictWithGroups(StateDict{}, groupsN); err != nil {
		t.Fatalf("nadam load: %v", err)
	}
	if dstN.groups[0].MomentumDecay != 0.02 || !dstN.groups[0].DecoupledWD {
		t.Fatalf("nadam group %v", dstN.groups[0])
	}
}

// TestNewOptimsStateDictErrors covers incomplete-state loads for the new
// optimizers (strict field validation, no panic).
func TestNewOptimsStateDictErrors(t *testing.T) {
	p := newParam(t, []float32{1})
	tensor := mustTensor([]float32{1}, []int{1})

	if err := NewRMSProp([]*gotorch.Tensor[float32]{p}).LoadStateDict(StateDict{
		"0.step": scalarInt64(1),
	}); err == nil {
		t.Error("rmsprop missing square_avg must error")
	}
	if err := NewAdadelta([]*gotorch.Tensor[float32]{p}).LoadStateDict(StateDict{
		"0.step":       scalarInt64(1),
		"0.square_avg": tensor,
	}); err == nil {
		t.Error("adadelta missing acc_delta must error")
	}
	if err := NewNAdam([]*gotorch.Tensor[float32]{p}).LoadStateDict(StateDict{
		"0.step":       scalarInt64(1),
		"0.exp_avg":    tensor,
		"0.exp_avg_sq": tensor,
	}); err == nil {
		t.Error("nadam missing mu_product must error")
	}
	if err := NewRAdam([]*gotorch.Tensor[float32]{p}).LoadStateDict(StateDict{
		"0.bogus": tensor,
	}); err == nil {
		t.Error("unknown radam field must error")
	}
	if err := NewASGD([]*gotorch.Tensor[float32]{p}).LoadStateDict(StateDict{
		"0.step": scalarInt64(1),
		"0.eta":  scalarF64(0.1),
		"0.mu":   scalarF64(1),
	}); err == nil {
		t.Error("asgd missing ax must error")
	}
}
