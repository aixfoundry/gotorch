package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// lossMoreFD is checkFD (conv2d_test.go) narrowed to this file's style:
// central differences on one leaf, eps and tol 5e-4 supplied by the caller.
func lossMoreFD(t *testing.T, name string, leaf, grad *gotorch.Tensor[float32], eps float64, lossFn func() float32) {
	t.Helper()
	const tol = 5e-4
	if grad == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	d := leaf.Data()
	g := grad.Data()
	for i := range d {
		saved := d[i]
		d[i] = saved + float32(eps)
		lp := float64(lossFn())
		d[i] = saved - float32(eps)
		lm := float64(lossFn())
		d[i] = saved
		num := (lp - lm) / (2 * eps)
		ana := float64(g[i])
		if denom := math.Max(math.Abs(num), math.Abs(ana)); denom > 1e-6 {
			if rel := math.Abs(num-ana) / denom; rel > tol {
				t.Fatalf("%s[%d]: analytic %v vs numeric %v (rel %v)", name, i, ana, num, rel)
			}
		} else if math.Abs(num-ana) > tol {
			t.Fatalf("%s[%d]: analytic %v vs numeric %v (abs)", name, i, ana, num)
		}
	}
}

// fdSum runs the loss with reduction and returns its scalar (backward seed
// shape: sum keeps FD simple).
func fdSum(t *testing.T, loss func(Reduction) (*gotorch.Tensor[float32], error)) float32 {
	t.Helper()
	l, err := loss(ReduceSum)
	if err != nil {
		t.Fatal(err)
	}
	v, err := l.Item()
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// TestNLLLoss covers functional.nll_loss: fixed expectations, all three
// reductions, weight, ignoreIndex (incl. all-ignored), shape/target errors
// and analytic-grad vs FD.
func TestNLLLoss(t *testing.T) {
	logprobs := func() []float64 {
		row := func(vs []float64) float64 {
			mx := vs[0]
			for _, v := range vs {
				if v > mx {
					mx = v
				}
			}
			var s float64
			for _, v := range vs {
				s += math.Exp(v - mx)
			}
			return mx + math.Log(s)
		}
		l0 := row([]float64{1, 2, 3})
		l1 := row([]float64{1, 0, 0})
		return []float64{1 - l0, 2 - l0, 3 - l0, 1 - l1, -l1, -l1}
	}
	lp := logprobs() // row0: [-2.3465, -1.3465, -0.4076]; row1: [-0.5514, -1.5514, -1.5514]

	t.Run("forward", func(t *testing.T) {
		x, _ := gotorch.New([]float32{float32(lp[0]), float32(lp[1]), float32(lp[2]), float32(lp[3]), float32(lp[4]), float32(lp[5])}, 2, 3)
		m, err := NLLLoss(x, []int64{2, 0}, nil, -100, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		want := float32(-(lp[2] + lp[3]) / 2)
		if v, _ := m.Item(); absF32(v, want) > 1e-5 {
			t.Fatalf("mean %v want %v", v, want)
		}
		s, _ := NLLLoss(x, []int64{2, 0}, nil, -100, ReduceSum)
		if v, _ := s.Item(); absF32(v, float32(-(lp[2]+lp[3]))) > 1e-5 {
			t.Fatalf("sum %v want %v", v, -(lp[2] + lp[3]))
		}
		nv, _ := NLLLoss(x, []int64{2, 0}, nil, -100, ReduceNone)
		for i, w := range []float64{-lp[2], -lp[3]} {
			if absF32(nv.Data()[i], float32(w)) > 1e-5 {
				t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], w)
			}
		}
	})

	t.Run("weight", func(t *testing.T) {
		x, _ := gotorch.New([]float32{float32(lp[0]), float32(lp[1]), float32(lp[2]), float32(lp[3]), float32(lp[4]), float32(lp[5])}, 2, 3)
		w, _ := gotorch.New([]float32{1, 2, 4}, 3)
		// none: w[y]·(−logp[y])
		nv, err := NLLLoss(x, []int64{2, 0}, w, -100, ReduceNone)
		if err != nil {
			t.Fatal(err)
		}
		if absF32(nv.Data()[0], float32(-4*lp[2])) > 1e-4 || absF32(nv.Data()[1], float32(-lp[3])) > 1e-4 {
			t.Fatalf("w none %v want [%v %v]", nv.Data(), -4*lp[2], -lp[3])
		}
		// mean divides by Σw over kept = 4+1
		m, err := NLLLoss(x, []int64{2, 0}, w, -100, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := m.Item(); absF32(v, float32(-(4*lp[2]+lp[3])/5)) > 1e-4 {
			t.Fatalf("w mean %v want %v", v, -(4*lp[2]+lp[3])/5)
		}
	})

	t.Run("ignoreIndex", func(t *testing.T) {
		x, _ := gotorch.New([]float32{float32(lp[0]), float32(lp[1]), float32(lp[2]), float32(lp[3]), float32(lp[4]), float32(lp[5]), 0, 0, 0}, 3, 3)
		// row2 ignored: mean/sum see rows 0..1 only
		m, err := NLLLoss(x, []int64{2, 0, -100}, nil, -100, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := m.Item(); absF32(v, float32(-(lp[2]+lp[3])/2)) > 1e-5 {
			t.Fatalf("ii mean %v want %v", v, -(lp[2]+lp[3])/2)
		}
		s, _ := NLLLoss(x, []int64{2, 0, -100}, nil, -100, ReduceSum)
		if v, _ := s.Item(); absF32(v, float32(-(lp[2]+lp[3]))) > 1e-5 {
			t.Fatalf("ii sum %v want %v", v, -(lp[2] + lp[3]))
		}
		nv, _ := NLLLoss(x, []int64{2, 0, -100}, nil, -100, ReduceNone)
		if absF32(nv.Data()[2], 0) > 1e-7 {
			t.Fatalf("ii none row2 = %v want 0", nv.Data()[2])
		}
		// all ignored → mean 0, no NaN
		m2, err := NLLLoss(x, []int64{-100, -100, -100}, nil, -100, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := m2.Item(); v != 0 {
			t.Fatalf("all-ignored mean %v want 0", v)
		}
	})

	t.Run("validation", func(t *testing.T) {
		x, _ := gotorch.New([]float32{0.1, 0.2, 0.3}, 1, 3)
		if _, err := NLLLoss(x, []int64{3}, nil, -100, ReduceMean); err == nil {
			t.Fatal("out-of-range target must error")
		}
		if _, err := NLLLoss(x, []int64{}, nil, -100, ReduceMean); err == nil {
			t.Fatal("wrong target count must error")
		}
		bad, _ := gotorch.New([]float32{0.1, 0.2, 0.3}, 3)
		if _, err := NLLLoss(bad, []int64{0}, nil, -100, ReduceMean); err == nil {
			t.Fatal("1-D input must error")
		}
	})

	t.Run("backward", func(t *testing.T) {
		xs, _ := gotorch.New([]float32{0.4, 0.3, 0.3, 0.2, 0.5, 0.3}, 2, 3)
		_ = xs.SetRequiresGrad(true)
		lossFn := func() float32 {
			return fdSum(t, func(r Reduction) (*gotorch.Tensor[float32], error) {
				return NLLLoss(xs, []int64{1, 2}, nil, -100, r)
			})
		}
		l, _ := NLLLoss(xs, []int64{1, 2}, nil, -100, ReduceSum)
		if err := l.Backward(nil); err != nil {
			t.Fatal(err)
		}
		lossMoreFD(t, "nll.x", xs, xs.Grad(), 1e-2, lossFn)
	})
}

// TestPoissonNLLLoss covers log_input/raw × full combinations and FD.
func TestPoissonNLLLoss(t *testing.T) {
	x, _ := gotorch.New([]float32{0, 1, -0.5}, 3)
	y, _ := gotorch.New([]float32{2, 0, 3}, 3)
	// torch: logT none = [1.0, 2.7182817, 2.1065307]
	nv, err := PoissonNLLLoss(x, y, true, false, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1.0, 2.7182817, 2.1065307}
	for i := range want {
		if absF32(nv.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("logT none[%d]=%v want %v", i, nv.Data()[i], want[i])
		}
	}
	// full adds Stirling for y>1: [1.6518065, 2.7182817, 3.8706121]
	nf, _ := PoissonNLLLoss(x, y, true, true, ReduceNone)
	wantF := []float32{1.6518065, 2.7182817, 3.8706121}
	for i := range wantF {
		if absF32(nf.Data()[i], wantF[i]) > 1e-5 {
			t.Fatalf("full none[%d]=%v want %v", i, nf.Data()[i], wantF[i])
		}
	}
	// raw input (positive x to avoid log(0)): torch raw = [0.6137056, 0.7, 3.1488721]
	xr, _ := gotorch.New([]float32{2.0, 0.7, 0.4}, 3)
	nr, _ := PoissonNLLLoss(xr, y, false, false, ReduceNone)
	wantR := []float32{0.6137056, 0.7, 3.1488721}
	for i := range wantR {
		if absF32(nr.Data()[i], wantR[i]) > 1e-4 {
			t.Fatalf("raw none[%d]=%v want %v", i, nr.Data()[i], wantR[i])
		}
	}
	m, _ := PoissonNLLLoss(x, y, true, false, ReduceMean)
	if v, _ := m.Item(); absF32(v, (1.0+2.7182817+2.1065307)/3) > 1e-4 {
		t.Fatalf("mean %v", v)
	}
	s, _ := PoissonNLLLoss(x, y, true, false, ReduceSum)
	if v, _ := s.Item(); absF32(v, 5.8248124) > 1e-3 {
		t.Fatalf("sum %v", v)
	}
	// backward (log_input): exp(x) − t; FD
	xs, _ := gotorch.New([]float32{0.2, -0.8, 0.5}, 3)
	_ = xs.SetRequiresGrad(true)
	ys, _ := gotorch.New([]float32{2, 0, 3}, 3)
	fn := func() float32 {
		return fdSum(t, func(r Reduction) (*gotorch.Tensor[float32], error) {
			return PoissonNLLLoss(xs, ys, true, false, r)
		})
	}
	l, _ := PoissonNLLLoss(xs, ys, true, false, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	lossMoreFD(t, "pois.x", xs, xs.Grad(), 1e-2, fn)
	// raw backward: 1 − t/(x+eps); one analytic spot check
	xs2, _ := gotorch.New([]float32{2.0, 0.7, 0.4}, 3)
	_ = xs2.SetRequiresGrad(true)
	l2, _ := PoissonNLLLoss(xs2, y, false, false, ReduceMean)
	if err := l2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if absF32(xs2.Grad().Data()[1], 1.0/3) > 1e-5 {
		t.Fatalf("raw grad[1]=%v want %v", xs2.Grad().Data()[1], 1.0/3)
	}
}

// TestGaussianNLLLoss covers heteroscedastic var, full, eps clamp and FD
// (var backward active only above the clamp).
func TestGaussianNLLLoss(t *testing.T) {
	x, _ := gotorch.New([]float32{1, 2, 0.5, -1}, 2, 2)
	y, _ := gotorch.New([]float32{1.5, 1, 0, -0.5}, 2, 2)
	v, _ := gotorch.New([]float32{0.5, 2, 1, 0.25}, 2, 2)
	// torch: none = [[-0.09657359, 0.59657359], [0.125, -0.19314718]]
	nv, err := GaussianNLLLoss(x, y, v, false, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{-0.09657359, 0.59657359, 0.125, -0.19314718}
	for i := range want {
		if absF32(nv.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], want[i])
		}
	}
	// full shifts every element by 0.5·log(2π) ≈ 0.9189385
	nf, _ := GaussianNLLLoss(x, y, v, true, ReduceNone)
	for i := range want {
		if absF32(nf.Data()[i], want[i]+0.9189385) > 1e-5 {
			t.Fatalf("full none[%d]=%v want %v", i, nf.Data()[i], want[i]+0.9189385)
		}
	}
	m, _ := GaussianNLLLoss(x, y, v, false, ReduceMean)
	if val, _ := m.Item(); absF32(val, 0.10796320) > 1e-5 {
		t.Fatalf("mean %v want 0.10796320", val)
	}
	s, _ := GaussianNLLLoss(x, y, v, false, ReduceSum)
	if val, _ := s.Item(); absF32(val, 0.43185282) > 1e-4 {
		t.Fatalf("sum %v want 0.43185282", val)
	}
	// negative var must error
	vneg, _ := gotorch.New([]float32{0.5, 2, 1, -0.1}, 2, 2)
	if _, err := GaussianNLLLoss(x, y, vneg, false, ReduceMean); err == nil {
		t.Fatal("negative var must error")
	}
	// corner: var below eps clamps to 1e-6; spot check value
	vTiny, _ := gotorch.New([]float32{1e-9, 1, 1, 1}, 2, 2)
	nt, _ := GaussianNLLLoss(x, y, vTiny, false, ReduceNone)
	if absF32(nt.Data()[0], float32(0.5*(math.Log(1e-6)+0.25/1e-6))) > 1e-1 {
		t.Fatalf("clamped var %v want %v", nt.Data()[0], 0.5*(math.Log(1e-6)+0.25/1e-6))
	}
	// backward: gx=(x−y)/var, gv=0.5(1−(x−y)²/var)/var where var ≥ eps; FD on x
	xs, _ := gotorch.New([]float32{1, 2, 0.5, -1}, 2, 2)
	_ = xs.SetRequiresGrad(true)
	ys, _ := gotorch.New([]float32{1.5, 1, 0, -0.5}, 2, 2)
	vs, _ := gotorch.New([]float32{0.5, 2, 1, 0.25}, 2, 2)
	fn := func() float32 {
		return fdSum(t, func(r Reduction) (*gotorch.Tensor[float32], error) {
			return GaussianNLLLoss(xs, ys, vs, false, r)
		})
	}
	l, _ := GaussianNLLLoss(xs, ys, vs, false, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	for i, xv := range xs.Data() {
		w := (float64(xv) - float64(ys.Data()[i])) / float64(vs.Data()[i])
		if absF32(xs.Grad().Data()[i], float32(w)) > 1e-5 {
			t.Fatalf("gx[%d]=%v want %v", i, xs.Grad().Data()[i], w)
		}
	}
	lossMoreFD(t, "gauss.x", xs, xs.Grad(), 1e-2, fn)
	// var backward spot check at v=2, d=1: 0.5·(1−0.5)/2 = 0.125
	vs2, _ := gotorch.New([]float32{0.5, 2, 1, 0.25}, 2, 2)
	_ = vs2.SetRequiresGrad(true)
	l2, _ := GaussianNLLLoss(xs, ys, vs2, false, ReduceSum)
	if err := l2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if absF32(vs2.Grad().Data()[1], 0.125) > 1e-5 {
		t.Fatalf("gv[1]=%v want 0.125", vs2.Grad().Data()[1])
	}
	// var below eps → zero grad through the clamp
	vTiny2, _ := gotorch.New([]float32{1e-9, 1, 1, 1}, 2, 2)
	_ = vTiny2.SetRequiresGrad(true)
	l3, _ := GaussianNLLLoss(xs, ys, vTiny2, false, ReduceSum)
	if err := l3.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if absF32(vTiny2.Grad().Data()[0], 0) > 1e-7 {
		t.Fatalf("clamped gv[0]=%v want 0", vTiny2.Grad().Data()[0])
	}
}

// xNLL2d builds the pinned spatial log-prob tensor [1,3,1,4]
// (torch: log_softmax of the fixed logits, 2.12.1).
func xNLL2d() *gotorch.Tensor[float32] {
	x, _ := gotorch.New([]float32{
		-2.1967342, -0.4643688, -0.371539, -0.4643688,
		-0.19673415, -1.4643688, -1.371539, -1.4643688,
		-2.6967342, -1.9643688, -2.8715391, -1.9643688,
	}, 1, 3, 1, 4)
	return x
}

// TestNLLLoss2d covers the spatial alias shell: mean/sum pins, weight +
// ignoreIndex (none reduction skips ignored cells and mean divides by Σw),
// spatial-2d targets [1,2,2], backward FD through the permute-view chain
// and the rank-2 rejection (torch's spatial-target contract).
func TestNLLLoss2d(t *testing.T) {
	t.Run("meanSum", func(t *testing.T) {
		m, _ := NewNLLLoss2d[float32](nil, -100, ReduceMean)
		out, err := m.Forward(xNLL2d(), []int64{0, 2, 1, 0})
		if err != nil {
			t.Fatal(err)
		}
		// torch pin: 1.4992528
		if v, _ := out.Item(); absF32(v, 1.4992528) > 1e-5 {
			t.Fatalf("mean %v want 1.4992528", v)
		}
		s, _ := NewNLLLoss2d[float32](nil, -100, ReduceSum)
		out2, err := s.Forward(xNLL2d(), []int64{0, 2, 1, 0})
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := out2.Item(); absF32(v, 5.9970112) > 1e-4 {
			t.Fatalf("sum %v want 5.9970112", v)
		}
	})

	t.Run("weightIgnore", func(t *testing.T) {
		// weighted mean over targets [0,1,2,0]: (1·lp00 + 2·lp01 + 4·lp02 + 1·lp03)/8
		w, _ := gotorch.New([]float32{1, 2, 4}, 3)
		m, _ := NewNLLLoss2d[float32](w, -100, ReduceMean)
		out, err := m.Forward(xNLL2d(), []int64{0, 1, 2, 0})
		if err != nil {
			t.Fatal(err)
		}
		// torch pin: 2.134500
		if v, _ := out.Item(); absF32(v, 2.1345) > 1e-4 {
			t.Fatalf("w mean %v want 2.1345", v)
		}
		// ignore_index=2 sum (torch pin 3.568273): kept cells are the two
		// positions whose target ≠ 2 — pos0 (t=0 → c0,w0) and pos2 (t=1 →
		// c1,w2); the ignored positions contribute nothing.
		s, _ := NewNLLLoss2d[float32](nil, 2, ReduceSum)
		out2, err := s.Forward(xNLL2d(), []int64{0, 2, 1, 2})
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := out2.Item(); absF32(v, 3.568273) > 1e-4 {
			t.Fatalf("ii sum %v want 3.568273", v)
		}
		// none reduction keeps the target shape
		nv, _ := NewNLLLoss2d[float32](nil, -100, ReduceNone)
		out3, err := nv.Forward(xNLL2d(), []int64{0, 2, 1, 0})
		if err != nil {
			t.Fatal(err)
		}
		if !equalShape(out3.Shape(), []int{1, 1, 4}) {
			t.Fatalf("none shape %v want [1 1 4]", out3.Shape())
		}
		wantCells := []float32{2.1967342, 1.9643688, 1.371539, 0.4643688}
		for i, w := range wantCells {
			if absF32(out3.Data()[i], w) > 1e-5 {
				t.Fatalf("none cell[%d]=%v want %v", i, out3.Data()[i], w)
			}
		}
	})

	t.Run("spatial2d", func(t *testing.T) {
		// [1,3,2,2] input with [1,2,2] targets: cell (0,0)→c0, (0,1)→c1,
		// (1,0)→c2, (1,1)→c0; mean pin recomputed from the same data.
		m, _ := NewNLLLoss2d[float32](nil, -100, ReduceMean)
		out, err := m.Forward(xNLL2d(), []int64{0, 1, 2, 0})
		if err != nil {
			t.Fatal(err)
		}
		// torch pin: 1.7492528 (cells (0,0)→c0, (0,1)→c1, (1,0)→c2, (1,1)→c0)
		if v, _ := out.Item(); absF32(v, 1.7492528) > 1e-5 {
			t.Fatalf("2d mean %v want 1.7492528", v)
		}
	})

	t.Run("validation", func(t *testing.T) {
		m, _ := NewNLLLoss2d[float32](nil, -100, ReduceMean)
		// rank-2 input must error (torch: "only batches of spatial targets
		// supported" — the shell keeps the spatial contract)
		flat, _ := gotorch.New([]float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, 2, 3)
		if _, err := m.Forward(flat, []int64{0, 1}); err == nil {
			t.Fatal("rank-2 input must error")
		}
		// wrong target count must error
		if _, err := m.Forward(xNLL2d(), []int64{0, 1}); err == nil {
			t.Fatal("wrong target count must error")
		}
		// out-of-range target must error
		if _, err := m.Forward(xNLL2d(), []int64{0, 1, 2, 3}); err == nil {
			t.Fatal("out-of-range target must error")
		}
	})

	t.Run("backwardFD", func(t *testing.T) {
		xs := xNLL2d()
		_ = xs.SetRequiresGrad(true)
		m, _ := NewNLLLoss2d[float32](nil, -100, ReduceSum)
		fn := func() float32 {
			l, err := m.Forward(xs, []int64{0, 2, 1, 2})
			if err != nil {
				t.Fatal(err)
			}
			v, _ := l.Item()
			return v
		}
		l, _ := m.Forward(xs, []int64{0, 2, 1, 2})
		if err := l.Backward(nil); err != nil {
			t.Fatal(err)
		}
		lossMoreFD(t, "nll2d.x", xs, xs.Grad(), 1e-2, fn)
	})
}
