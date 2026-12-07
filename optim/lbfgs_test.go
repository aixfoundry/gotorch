package optim

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// setGradAnalytic installs a precomputed gradient directly through a leaf
// product trick (sum(p*g) backwards fills p.grad = g).
func setGradAnalytic(t *testing.T, p *gotorch.Tensor[float32], g []float32) {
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

// TestLBFGSRosenbrock minimizes the Rosenbrock function with the strong-Wolfe
// line search and requires convergence to (1, 1).
func TestLBFGSRosenbrock(t *testing.T) {
	x := newParam(t, []float32{-1.2})
	y := newParam(t, []float32{1.0})
	params := []*gotorch.Tensor[float32]{x, y}
	closure := func() float64 {
		xv, yv := float64(x.Data()[0]), float64(y.Data()[0])
		dx := 1 - xv
		dy := yv - xv*xv
		loss := dx*dx + 100*dy*dy
		// df/dx = -2(1-x) - 400x(y-x²); df/dy = 200(y-x²).
		setGradAnalytic(t, x, []float32{float32(-2*dx - 400*xv*dy)})
		setGradAnalytic(t, y, []float32{float32(200 * dy)})
		return loss
	}
	o := NewLBFGS(params, LBFGSLineSearchFn("strong_wolfe"), LBFGSMaxIter(50), LBFGSHistorySize(10), LBFGSToleranceGrad(1e-9), LBFGSToleranceChange(1e-14))
	for range 20 {
		o.Step(closure)
	}
	const tol = 1e-2
	if xv := float64(x.Data()[0]); math.Abs(xv-1) > tol {
		t.Errorf("x = %v, want 1 ±%v", xv, tol)
	}
	if yv := float64(y.Data()[0]); math.Abs(yv-1) > tol {
		t.Errorf("y = %v, want 1 ±%v", yv, tol)
	}
}

// TestLBFGSQuadratic minimizes f(w,b) = (w-3)² + 4(b+1)² with both line-search
// and fixed-step variants and requires w → 3, b → -1.
func TestLBFGSQuadratic(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []LBFGSOption
	}{
		{"strong wolfe", []LBFGSOption{LBFGSLineSearchFn("strong_wolfe"), LBFGSToleranceGrad(1e-10), LBFGSToleranceChange(1e-16)}},
		{"fixed step", []LBFGSOption{LBFGSLR(0.5), LBFGSToleranceGrad(1e-10), LBFGSToleranceChange(1e-16)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := newParam(t, []float32{0})
			b := newParam(t, []float32{5})
			params := []*gotorch.Tensor[float32]{w, b}
			closure := func() float64 {
				wv, bv := float64(w.Data()[0]), float64(b.Data()[0])
				loss := (wv-3)*(wv-3) + 4*(bv+1)*(bv+1)
				setGradAnalytic(t, w, []float32{float32(2 * (wv - 3))})
				setGradAnalytic(t, b, []float32{float32(8 * (bv + 1))})
				return loss
			}
			o := NewLBFGS(params, tc.opts...)
			for range 50 {
				o.Step(closure)
			}
			if wv := float64(w.Data()[0]); math.Abs(wv-3) > 1e-3 {
				t.Errorf("w = %v, want 3", wv)
			}
			if bv := float64(b.Data()[0]); math.Abs(bv+1) > 1e-3 {
				t.Errorf("b = %v, want -1", bv)
			}
		})
	}
}

// TestLBFGSMaximize on the negated quadratic must climb to the maximum of
// f = -(w-3)².
func TestLBFGSMaximize(t *testing.T) {
	w := newParam(t, []float32{0})
	closure := func() float64 {
		wv := float64(w.Data()[0])
		loss := -(wv - 3) * (wv - 3)
		setGradAnalytic(t, w, []float32{float32(-2 * (wv - 3))})
		return loss
	}
	o := NewLBFGS([]*gotorch.Tensor[float32]{w}, LBFGSLineSearchFn("strong_wolfe"),
		LBFGSMaximize(true), LBFGSToleranceGrad(1e-10), LBFGSToleranceChange(1e-16))
	for range 30 {
		o.Step(closure)
	}
	if wv := float64(w.Data()[0]); math.Abs(wv-3) > 1e-3 {
		t.Errorf("w = %v, want 3 (maximize)", wv)
	}
}

// TestLBFGSHistoryShift drives more than history_size updates so the memory
// shift branch (lbfgs.py:383-387) runs, and checks the objective still falls.
func TestLBFGSHistoryShift(t *testing.T) {
	w := newParam(t, []float32{0})
	b := newParam(t, []float32{5})
	params := []*gotorch.Tensor[float32]{w, b}
	closure := func() float64 {
		wv, bv := float64(w.Data()[0]), float64(b.Data()[0])
		loss := (wv-3)*(wv-3) + 4*(bv+1)*(bv+1)
		setGradAnalytic(t, w, []float32{float32(2 * (wv - 3))})
		setGradAnalytic(t, b, []float32{float32(8 * (bv + 1))})
		return loss
	}
	o := NewLBFGS(params, LBFGSHistorySize(2), LBFGSLineSearchFn("strong_wolfe"),
		LBFGSToleranceGrad(1e-10), LBFGSToleranceChange(1e-16))
	for range 10 {
		o.Step(closure)
	}
	if len(o.State.OldDirs) > 2 || len(o.State.OldStps) > 2 {
		t.Fatalf("history not shifted: %d pairs", len(o.State.OldDirs))
	}
	if wv := float64(w.Data()[0]); math.Abs(wv-3) > 1e-3 {
		t.Errorf("w = %v, want 3", wv)
	}
}

// TestLBFGSValidation mirrors the constructor guards: only strong_wolfe is a
// valid line-search value and a negative lr panics.
func TestLBFGSValidation(t *testing.T) {
	p := newParam(t, []float32{1})
	func() {
		defer func() {
			if recover() == nil {
				t.Error("want panic for unknown line_search_fn")
			}
		}()
		NewLBFGS([]*gotorch.Tensor[float32]{p}, LBFGSLineSearchFn("backtracking"))
	}()
	func() {
		defer func() {
			if recover() == nil {
				t.Error("want panic for negative lr")
			}
		}()
		NewLBFGS([]*gotorch.Tensor[float32]{p}, LBFGSLR(-1))
	}()
}

// TestLBFGSClosureRequired: Step(nil) must panic, as in torch (closure is not
// optional for LBFGS).
func TestLBFGSClosureRequired(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("want panic for nil closure")
		}
	}()
	p := newParam(t, []float32{1})
	o := NewLBFGS([]*gotorch.Tensor[float32]{p})
	o.Step(nil)
}

// TestLBFGSToleranceGradEarlyExit: starting at the optimum returns the
// original loss without moving (lbfgs.py:345-348).
func TestLBFGSToleranceGradEarlyExit(t *testing.T) {
	w := newParam(t, []float32{3})
	closure := func() float64 {
		wv := float64(w.Data()[0])
		setGradAnalytic(t, w, []float32{float32(2 * (wv - 3))}) // zero grad
		return (wv - 3) * (wv - 3)
	}
	o := NewLBFGS([]*gotorch.Tensor[float32]{w})
	loss := o.Step(closure)
	if loss != 0 {
		t.Errorf("loss = %v, want 0", loss)
	}
	if wv := float64(w.Data()[0]); wv != 3 {
		t.Errorf("w moved to %v, want 3", wv)
	}
}
