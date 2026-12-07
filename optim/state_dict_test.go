package optim

import (
	"bytes"
	"maps"
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// sameF32 compares float32 slices bitwise.
func sameF32(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

// sameState compares optimizer state entries (float32 tensors or int64 steps).
func sameState(a, b any) bool {
	switch x := a.(type) {
	case *gotorch.Tensor[float32]:
		y, ok := b.(*gotorch.Tensor[float32])
		return ok && sameF32(x.Data(), y.Data())
	case *gotorch.Tensor[int64]:
		y, ok := b.(*gotorch.Tensor[int64])
		if !ok {
			return false
		}
		xv, _ := x.Item()
		yv, _ := y.Item()
		return xv == yv
	case *gotorch.Tensor[float64]:
		y, ok := b.(*gotorch.Tensor[float64])
		if !ok {
			return false
		}
		xv, _ := x.Item()
		yv, _ := y.Item()
		return xv == yv
	}
	return false
}

// stateful is the optimizer surface exercised by the state-dict tests.
type stateful interface {
	StateDict() StateDict
	LoadStateDict(StateDict) error
	Step(func() float64) float64
}

// TestStateRoundTrip saves state after one step and requires the resumed
// optimizer to reproduce the uninterrupted trajectory bitwise.
func TestStateRoundTrip(t *testing.T) {
	grads := [][]float32{{0.1, -0.2}, {0.3, 0.4}, {-0.5, 0.25}}
	init := []float32{1, 2}
	cases := []struct {
		name   string
		newOpt func(*gotorch.Tensor[float32]) stateful
	}{
		{"sgd momentum", func(p *gotorch.Tensor[float32]) stateful {
			return NewSGD([]*gotorch.Tensor[float32]{p}, WithLR(0.1), WithMomentum(0.9))
		}},
		{"adam", func(p *gotorch.Tensor[float32]) stateful {
			return NewAdam([]*gotorch.Tensor[float32]{p}, WithLR(0.1))
		}},
		{"adam amsgrad", func(p *gotorch.Tensor[float32]) stateful {
			return NewAdam([]*gotorch.Tensor[float32]{p}, WithLR(0.1), WithAmsgrad(true))
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			pRef := newParam(t, init)
			pResumed := newParam(t, init)
			ref := tc.newOpt(pRef)
			resumed := tc.newOpt(pResumed)

			// Both take step 1; only the resumed arm's state goes to disk.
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
			fresh := tc.newOpt(pResumed) // no state, then loaded from disk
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
		})
	}
}

// TestStateDictKeys pins the index/field naming.
func TestStateDictKeys(t *testing.T) {
	p0 := newParam(t, []float32{1, 2})
	p1 := newParam(t, []float32{3})
	sgd := NewSGD([]*gotorch.Tensor[float32]{p0, p1}, WithMomentum(0.9))
	setGrad(t, p0, []float32{0.1, 0.2})
	setGrad(t, p1, []float32{0.3})
	sgd.Step(nil)
	if got := slices.Sorted(maps.Keys(sgd.StateDict())); !slices.Equal(got, []string{"0.momentum_buffer", "1.momentum_buffer"}) {
		t.Fatalf("SGD keys %v", got)
	}

	adam := NewAdam([]*gotorch.Tensor[float32]{p0})
	setGrad(t, p0, []float32{0.1, 0.2})
	adam.Step(nil)
	want := []string{"0.exp_avg", "0.exp_avg_sq", "0.step"}
	if got := slices.Sorted(maps.Keys(adam.StateDict())); !slices.Equal(got, want) {
		t.Fatalf("Adam keys %v want %v", got, want)
	}
}

// TestStateDictErrors covers strict load failures, all as errors (no panic).
func TestStateDictErrors(t *testing.T) {
	p := newParam(t, []float32{1, 2})
	sgd := NewSGD([]*gotorch.Tensor[float32]{p}, WithMomentum(0.9))
	setGrad(t, p, []float32{0.1, 0.2})
	sgd.Step(nil) // installs momentum state
	valid := sgd.StateDict()

	tensor := mustTensor([]float32{0.1, 0.2}, []int{2})
	cases := []struct {
		name string
		sd   StateDict
	}{
		{"param count mismatch", func() StateDict {
			p2 := newParam(t, []float32{3})
			big := NewSGD([]*gotorch.Tensor[float32]{p, p2}, WithMomentum(0.9))
			setGrad(t, p, []float32{0.1, 0.2})
			setGrad(t, p2, []float32{0.3})
			big.Step(nil)
			return big.StateDict() // has index 1, single-param optimizer has none
		}()},
		{"malformed name", StateDict{"nope": tensor}},
		{"unknown field", StateDict{"0.bogus": tensor}},
		{"wrong type", StateDict{"0.momentum_buffer": scalarInt64(1)}},
		{"wrong shape", StateDict{"0.momentum_buffer": mustTensor([]float32{1}, []int{1})}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := sgd.LoadStateDict(tc.sd); err == nil {
				t.Fatal("LoadStateDict must error")
			}
		})
	}

	t.Run("failed load leaves state untouched", func(t *testing.T) {
		if err := sgd.LoadStateDict(StateDict{"1.momentum_buffer": tensor}); err == nil {
			t.Fatal("want error")
		}
		if !sameState(valid["0.momentum_buffer"], sgd.StateDict()["0.momentum_buffer"]) {
			t.Fatal("failed load mutated optimizer state")
		}
	})

	t.Run("adam incomplete state", func(t *testing.T) {
		adam := NewAdam([]*gotorch.Tensor[float32]{p})
		sd := StateDict{
			"0.exp_avg":    zerosLike(p),
			"0.exp_avg_sq": zerosLike(p),
		}
		if err := adam.LoadStateDict(sd); err == nil {
			t.Fatal("missing step must error")
		}
	})

	t.Run("adam bad step", func(t *testing.T) {
		adam := NewAdam([]*gotorch.Tensor[float32]{p})
		sd := StateDict{
			"0.step":       mustTensor([]float32{1}, []int{1}), // not int64, not 0-dim
			"0.exp_avg":    zerosLike(p),
			"0.exp_avg_sq": zerosLike(p),
		}
		if err := adam.LoadStateDict(sd); err == nil {
			t.Fatal("invalid step must error")
		}
	})
}
