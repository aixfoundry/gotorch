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

// TestSmoothL1AndHuber covers both fused losses: fixed expectations per
// reduction, beta/delta branches, corner |d| = beta, beta=0 → L1 and FD.
func TestSmoothL1AndHuber(t *testing.T) {
	build := func() (*gotorch.Tensor[float32], *gotorch.Tensor[float32]) {
		x, _ := gotorch.New([]float32{0.5, -2.0, 1.5, 0.2}, 4)
		y, _ := gotorch.New([]float32{0.0, -1.0, 1.0, 1.0}, 4)
		return x, y
	}
	// diffs: 0.5, -1, 0.5, -0.8

	t.Run("smoothL1", func(t *testing.T) {
		x, y := build()
		// beta=0.5: |d|<0.5 → d²/2β = 0.125/0.5=0.25? d=0.5 boundary → sign branch
		// elements: 0.5→(≥β)0.25, 1→0.75, 0.5→0.25, 0.8→0.55
		nv, err := SmoothL1Loss(x, y, 0.5, ReduceNone)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{0.25, 0.75, 0.25, 0.55}
		for i := range want {
			if absF32(nv.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], want[i])
			}
		}
		m, _ := SmoothL1Loss(x, y, 0.5, ReduceMean)
		if v, _ := m.Item(); absF32(v, 0.45) > 1e-5 {
			t.Fatalf("mean %v want 0.45", v)
		}
		s, _ := SmoothL1Loss(x, y, 0.5, ReduceSum)
		if v, _ := s.Item(); absF32(v, 1.8) > 1e-4 {
			t.Fatalf("sum %v want 1.8", v)
		}
		// beta=0 → plain L1
		l0, _ := SmoothL1Loss(x, y, 0, ReduceSum)
		if v, _ := l0.Item(); absF32(v, 2.8) > 1e-5 {
			t.Fatalf("beta0 %v want 2.8", v)
		}
		// corner |d| = beta uses the linear branch (sign(d)·1 in backward)
		xs, _ := gotorch.New([]float32{0.5}, 1)
		ys, _ := gotorch.New([]float32{0}, 1)
		_ = xs.SetRequiresGrad(true)
		ls, _ := SmoothL1Loss(xs, ys, 0.5, ReduceSum)
		if err := ls.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if absF32(xs.Grad().Data()[0], 1) > 1e-6 {
			t.Fatalf("boundary grad %v want 1 (sign branch)", xs.Grad().Data()[0])
		}
		if _, err := SmoothL1Loss(x, y, -1, ReduceMean); err == nil {
			t.Fatal("negative beta must error")
		}
	})

	t.Run("huber", func(t *testing.T) {
		x, y := build()
		// delta=0.3: |d|>0.3 → δ(d−δ/2): 0.3·0.35=0.105, 0.3·0.85=0.255,
		// 0.105, 0.3·0.65=0.195
		nv, err := HuberLoss(x, y, 0.3, ReduceNone)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{0.105, 0.255, 0.105, 0.195}
		for i := range want {
			if absF32(nv.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], want[i])
			}
		}
		m, _ := HuberLoss(x, y, 0.3, ReduceMean)
		if v, _ := m.Item(); absF32(v, 0.165) > 1e-5 {
			t.Fatalf("mean %v want 0.165", v)
		}
		s, _ := HuberLoss(x, y, 0.3, ReduceSum)
		if v, _ := s.Item(); absF32(v, 0.66) > 1e-4 {
			t.Fatalf("sum %v want 0.66", v)
		}
		if _, err := HuberLoss(x, y, 0, ReduceMean); err == nil {
			t.Fatal("delta=0 must error")
		}
	})

	t.Run("backwardFD", func(t *testing.T) {
		// diffs stay off the |d|=β and |d|=δ kinks (β=0.5, δ=0.3)
		xs, _ := gotorch.New([]float32{0.3, -2.0, 1.2, 0.15}, 4)
		_ = xs.SetRequiresGrad(true)
		ys, _ := gotorch.New([]float32{0.0, -1.0, 1.0, 1.0}, 4)
		l1, _ := SmoothL1Loss(xs, ys, 0.5, ReduceSum)
		if err := l1.Backward(nil); err != nil {
			t.Fatal(err)
		}
		slFn := func() float32 {
			return fdSum(t, func(r Reduction) (*gotorch.Tensor[float32], error) {
				return SmoothL1Loss(xs, ys, 0.5, r)
			})
		}
		lossMoreFD(t, "smoothL1.x", xs, xs.Grad(), 1e-2, slFn)
		xs2, _ := gotorch.New([]float32{0.25, -2.0, 1.2, 0.15}, 4)
		_ = xs2.SetRequiresGrad(true)
		ys2, _ := gotorch.New([]float32{0.0, -1.0, 1.0, 1.0}, 4)
		l2, _ := HuberLoss(xs2, ys2, 0.3, ReduceSum)
		if err := l2.Backward(nil); err != nil {
			t.Fatal(err)
		}
		hbFn := func() float32 {
			return fdSum(t, func(r Reduction) (*gotorch.Tensor[float32], error) {
				return HuberLoss(xs2, ys2, 0.3, r)
			})
		}
		lossMoreFD(t, "huber.x", xs2, xs2.Grad(), 1e-2, hbFn)
	})
}

// TestBCELoss covers probability-input BCE: fixed expectations, clamp
// saturation at 0/1, weight, reductions, input-range validation, FD.
func TestBCELoss(t *testing.T) {
	t.Run("forward", func(t *testing.T) {
		x, _ := gotorch.New([]float32{0.8, 0.4, 0.1}, 3)
		y, _ := gotorch.New([]float32{1, 0, 1}, 3)
		nv, err := BCELoss(x, y, nil, ReduceNone)
		if err != nil {
			t.Fatal(err)
		}
		// −[log x + 0] = 0.22314; −log(1−0.4) = 0.51083; −log(0.1) = 2.30259
		want := []float32{0.2231435, 0.5108256, 2.3025851}
		for i := range want {
			if absF32(nv.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], want[i])
			}
		}
		m, _ := BCELoss(x, y, nil, ReduceMean)
		if v, _ := m.Item(); absF32(v, 1.0121847) > 1e-4 {
			t.Fatalf("mean %v", v)
		}
		s, _ := BCELoss(x, y, nil, ReduceSum)
		if v, _ := s.Item(); absF32(v, 3.0365543) > 1e-4 {
			t.Fatalf("sum %v", v)
		}
		w, _ := gotorch.New([]float32{1, 2, 3}, 3)
		nw, _ := BCELoss(x, y, w, ReduceNone)
		// weighted mean divides by plain numel (torch kernel)
		if absF32(nw.Data()[2], 6.9077554) > 1e-4 {
			t.Fatalf("w none[2]=%v want 6.9077554", nw.Data()[2])
		}
		mw, _ := BCELoss(x, y, w, ReduceMean)
		if v, _ := mw.Item(); absF32(v, 8.15255/3) > 1e-3 {
			t.Fatalf("w mean %v want %v", v, 8.15255/3)
		}
	})

	t.Run("clampSaturation", func(t *testing.T) {
		x, _ := gotorch.New([]float32{0.01, 0.99, 1e-7}, 3)
		y, _ := gotorch.New([]float32{1, 0, 1}, 3)
		nv, err := BCELoss(x, y, nil, ReduceNone)
		if err != nil {
			t.Fatal(err)
		}
		// −log(0.01) clamped fine; log(1e-7) > −100 so real; 0 stays finite
		want := []float32{4.6051702, 4.6051702, float32(-math.Log(1e-7))}
		for i := range want {
			if absF32(nv.Data()[i], float32(want[i])) > 1e-4 {
				t.Fatalf("sat[%d]=%v want %v", i, nv.Data()[i], want[i])
			}
		}
		bad, _ := gotorch.New([]float32{1.5}, 1)
		ok, _ := gotorch.New([]float32{0.5}, 1)
		if _, err := BCELoss(bad, ok, nil, ReduceMean); err == nil {
			t.Fatal("input > 1 must error")
		}
	})

	t.Run("backward", func(t *testing.T) {
		xs, _ := gotorch.New([]float32{0.8, 0.4, 0.1}, 3)
		_ = xs.SetRequiresGrad(true)
		ys, _ := gotorch.New([]float32{1, 0, 1}, 3)
		lossFn := func() float32 {
			return fdSum(t, func(r Reduction) (*gotorch.Tensor[float32], error) {
				return BCELoss(xs, ys, nil, r)
			})
		}
		l, _ := BCELoss(xs, ys, nil, ReduceSum)
		if err := l.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// analytic: (x−y)/max(x(1−x), eps)
		want := []float64{(0.8 - 1) / (0.8 * 0.2), 0.4 / (0.4 * 0.6), (0.1 - 1) / (0.1 * 0.9)}
		for i, w := range want {
			if absF32(xs.Grad().Data()[i], float32(w)) > 1e-3 {
				t.Fatalf("bce grad[%d]=%v want %v", i, xs.Grad().Data()[i], w)
			}
		}
		lossMoreFD(t, "bce.x", xs, xs.Grad(), 1e-3, lossFn)
	})
}

// TestKLDivLoss covers all four reductions (torch batchmean = sum/N) and FD.
func TestKLDivLoss(t *testing.T) {
	build := func() (*gotorch.Tensor[float32], *gotorch.Tensor[float32]) {
		// input log-probs log([0.25,0.75,0.5,0.5]) as [2,2]
		x, _ := gotorch.New([]float32{float32(math.Log(0.25)), float32(math.Log(0.75)),
			float32(math.Log(0.5)), float32(math.Log(0.5))}, 2, 2)
		y, _ := gotorch.New([]float32{0.3, 0.7, 0.4, 0.6}, 2, 2)
		return x, y
	}
	// verified against torch: none = [0.05469647, -0.04829504, -0.08925742, 0.10939297]
	x, y := build()
	nv, err := KLDivLoss(x, y, "none")
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{0.05469647, -0.04829504, -0.08925742, 0.10939297}
	for i := range want {
		if absF32(nv.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], want[i])
		}
	}
	if v, _ := func() (float32, error) {
		m, err := KLDivLoss(x, y, "mean")
		if err != nil {
			return 0, err
		}
		return m.Item()
	}(); absF32(v, 0.00663425) > 1e-6 {
		t.Fatalf("mean %v want 0.00663425", v)
	}
	if v, _ := func() (float32, error) {
		b, err := KLDivLoss(x, y, "batchmean")
		if err != nil {
			return 0, err
		}
		return b.Item()
	}(); absF32(v, 0.01326849) > 1e-6 {
		t.Fatalf("batchmean %v want 0.01326849", v)
	}
	if v, _ := func() (float32, error) {
		s, err := KLDivLoss(x, y, "sum")
		if err != nil {
			return 0, err
		}
		return s.Item()
	}(); absF32(v, 0.02653699) > 1e-6 {
		t.Fatalf("sum %v want 0.02653699", v)
	}
	if _, err := KLDivLoss(x, y, "bad"); err == nil {
		t.Fatal("bad reduction must error")
	}
	// t=0: xlogy(0,0)=0, no NaN
	z, _ := gotorch.New([]float32{-1}, 1)
	z0, _ := gotorch.New([]float32{0}, 1)
	k0, _ := KLDivLoss(z, z0, "none")
	if absF32(k0.Data()[0], 0) > 1e-7 {
		t.Fatalf("zero target %v want 0", k0.Data()[0])
	}
	// backward: d/dinput = −t/batch for batchmean; FD on the same quantity
	xs, ys := build()
	_ = xs.SetRequiresGrad(true)
	l, _ := KLDivLoss(xs, ys, "batchmean")
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	for i := range ys.Data() {
		if absF32(xs.Grad().Data()[i], -ys.Data()[i]/2) > 1e-6 {
			t.Fatalf("bm grad[%d]=%v want %v", i, xs.Grad().Data()[i], -ys.Data()[i]/2)
		}
	}
	fnBM := func() float32 {
		l, err := KLDivLoss(xs, ys, "batchmean")
		if err != nil {
			t.Fatal(err)
		}
		v, err := l.Item()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	lossMoreFD(t, "kl.x", xs, xs.Grad(), 1e-3, fnBM)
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

// TestMarginRankingLoss covers the margin hinge, all reductions, margin=0,
// already-satisfied pairs (zero grad) and FD.
func TestMarginRankingLoss(t *testing.T) {
	x1, _ := gotorch.New([]float32{0.5, 2.0}, 2)
	x2, _ := gotorch.New([]float32{-0.5, 1.0}, 2)
	y, _ := gotorch.New([]float32{1, -1}, 2)
	// torch: none = [0, 1.5] (margin 0.5)
	nv, err := MarginRankingLoss(x1, x2, y, 0.5, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{0, 1.5}
	for i := range want {
		if absF32(nv.Data()[i], want[i]) > 1e-6 {
			t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], want[i])
		}
	}
	m, _ := MarginRankingLoss(x1, x2, y, 0.5, ReduceMean)
	if v, _ := m.Item(); absF32(v, 0.75) > 1e-6 {
		t.Fatalf("mean %v want 0.75", v)
	}
	s, _ := MarginRankingLoss(x1, x2, y, 0.5, ReduceSum)
	if v, _ := s.Item(); absF32(v, 1.5) > 1e-5 {
		t.Fatalf("sum %v want 1.5", v)
	}
	// margin=0 corner: max(0, −t·(x1−x2))
	m0, _ := MarginRankingLoss(x1, x2, y, 0, ReduceNone)
	if absF32(m0.Data()[0], 0) > 1e-6 || absF32(m0.Data()[1], 1) > 1e-6 {
		t.Fatalf("margin0 %v want [0 1]", m0.Data())
	}
	if _, err := MarginRankingLoss(x1, x2, y, -1, ReduceMean); err != nil {
		t.Fatalf("negative margin allowed in torch ranking loss: %v", err)
	}
	// backward: elem0 clamped → 0; elem1: d/dx1 = −t/N = +0.5, d/dx2 = +t/N
	xs1, _ := gotorch.New([]float32{0.5, 2.0}, 2)
	_ = xs1.SetRequiresGrad(true)
	xs2, _ := gotorch.New([]float32{-0.5, 1.0}, 2)
	_ = xs2.SetRequiresGrad(true)
	ys, _ := gotorch.New([]float32{1, -1}, 2)
	fn := func() float32 {
		l, err := MarginRankingLoss(xs1, xs2, ys, 0.5, ReduceSum)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := l.Item()
		return v
	}
	l, _ := MarginRankingLoss(xs1, xs2, ys, 0.5, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if absF32(xs1.Grad().Data()[0], 0) > 1e-7 {
		t.Fatalf("clamped g1[0]=%v want 0", xs1.Grad().Data()[0])
	}
	if absF32(xs1.Grad().Data()[1], 1) > 1e-6 || absF32(xs2.Grad().Data()[1], -1) > 1e-6 {
		t.Fatalf("grads %v %v", xs1.Grad().Data(), xs2.Grad().Data())
	}
	lossMoreFD(t, "mrl.x1", xs1, xs1.Grad(), 1e-2, fn)
	lossMoreFD(t, "mrl.x2", xs2, xs2.Grad(), 1e-2, fn)
}

// TestHingeEmbeddingLoss covers ±1 targets, both branches, margin corner,
// invalid target and FD.
func TestHingeEmbeddingLoss(t *testing.T) {
	x, _ := gotorch.New([]float32{1, -2, 0.5}, 3)
	y, _ := gotorch.New([]float32{1, -1, 1}, 3)
	// torch: none = [1, 3, 0.5]
	nv, err := HingeEmbeddingLoss(x, y, 1.0, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 3, 0.5}
	for i := range want {
		if absF32(nv.Data()[i], want[i]) > 1e-6 {
			t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], want[i])
		}
	}
	m, _ := HingeEmbeddingLoss(x, y, 1.0, ReduceMean)
	if v, _ := m.Item(); absF32(v, 4.5/3) > 1e-6 {
		t.Fatalf("mean %v want 1.5", v)
	}
	s, _ := HingeEmbeddingLoss(x, y, 1.0, ReduceSum)
	if v, _ := s.Item(); absF32(v, 4.5) > 1e-5 {
		t.Fatalf("sum %v want 4.5", v)
	}
	// corner: t=−1, x > margin → 0
	y2, _ := gotorch.New([]float32{-1}, 1)
	x2, _ := gotorch.New([]float32{2}, 1)
	h2, _ := HingeEmbeddingLoss(x2, y2, 1.0, ReduceNone)
	if absF32(h2.Data()[0], 0) > 1e-7 {
		t.Fatalf("x>margin %v want 0", h2.Data()[0])
	}
	// invalid target must error
	ybad, _ := gotorch.New([]float32{0.5}, 1)
	if _, err := HingeEmbeddingLoss(x2, ybad, 1.0, ReduceNone); err == nil {
		t.Fatal("target not ±1 must error")
	}
	// backward: t=1 → +1; t=−1 & x<margin → −1; FD
	xs, _ := gotorch.New([]float32{1, -2, 0.5}, 3)
	_ = xs.SetRequiresGrad(true)
	ys, _ := gotorch.New([]float32{1, -1, 1}, 3)
	fn := func() float32 {
		l, err := HingeEmbeddingLoss(xs, ys, 1.0, ReduceSum)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := l.Item()
		return v
	}
	l, _ := HingeEmbeddingLoss(xs, ys, 1.0, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wg := []float32{1, -1, 1}
	for i := range wg {
		if absF32(xs.Grad().Data()[i], wg[i]) > 1e-6 {
			t.Fatalf("grad[%d]=%v want %v", i, xs.Grad().Data()[i], wg[i])
		}
	}
	lossMoreFD(t, "he.x", xs, xs.Grad(), 1e-2, fn)
}

// TestSoftMarginLoss covers the stable log1p·exp form, all reductions and FD.
func TestSoftMarginLoss(t *testing.T) {
	x, _ := gotorch.New([]float32{1, -2, 0.5}, 3)
	y, _ := gotorch.New([]float32{1, -1, 1}, 3)
	// torch: none = [0.31326169, 0.12692802, 0.47407699]
	nv, err := SoftMarginLoss(x, y, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{0.31326169, 0.12692802, 0.47407699}
	for i := range want {
		if absF32(nv.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], want[i])
		}
	}
	m, _ := SoftMarginLoss(x, y, ReduceMean)
	if v, _ := m.Item(); absF32(v, 0.30475557) > 1e-5 {
		t.Fatalf("mean %v want 0.30475557", v)
	}
	s, _ := SoftMarginLoss(x, y, ReduceSum)
	if v, _ := s.Item(); absF32(v, 0.91426669) > 1e-4 {
		t.Fatalf("sum %v want 0.91426669", v)
	}
	// huge |x| stays finite
	xh, _ := gotorch.New([]float32{1000, -1000}, 2)
	yh, _ := gotorch.New([]float32{1, 1}, 2)
	h, _ := SoftMarginLoss(xh, yh, ReduceNone)
	if v, _ := h.Data()[0], error(nil); v != 0 {
		t.Fatalf("huge x %v want 0", h.Data()[0])
	}
	if h.Data()[1] != 1000 {
		t.Fatalf("huge −x %v want 1000", h.Data()[1])
	}
	// backward: −t·σ(−t·x); FD
	xs, _ := gotorch.New([]float32{0.7, -1.2, 0.3}, 3)
	_ = xs.SetRequiresGrad(true)
	ys, _ := gotorch.New([]float32{1, -1, -1}, 3)
	fn := func() float32 {
		l, err := SoftMarginLoss(xs, ys, ReduceSum)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := l.Item()
		return v
	}
	l, _ := SoftMarginLoss(xs, ys, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	lossMoreFD(t, "sm.x", xs, xs.Grad(), 1e-2, fn)
}

// TestMultiMarginLoss covers p=1/2, weight[target] scaling, margins,
// reductions, target validation and FD.
func TestMultiMarginLoss(t *testing.T) {
	x, _ := gotorch.New([]float32{1, 2, 3, 0.5, -0.5, 0.25}, 2, 3)
	y := []int64{2, 0}
	// torch p1 none = [0, 0.25]; p2 none = [0, 0.1875]
	n1, err := MultiMarginLoss(x, y, 1, 1.0, nil, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	if absF32(n1.Data()[0], 0) > 1e-7 || absF32(n1.Data()[1], 0.25) > 1e-5 {
		t.Fatalf("p1 none %v want [0 0.25]", n1.Data())
	}
	n2, _ := MultiMarginLoss(x, y, 2, 1.0, nil, ReduceNone)
	if absF32(n2.Data()[1], 0.1875) > 1e-5 {
		t.Fatalf("p2 none[1]=%v want 0.1875", n2.Data()[1])
	}
	m, _ := MultiMarginLoss(x, y, 1, 1.0, nil, ReduceMean)
	if v, _ := m.Item(); absF32(v, 0.125) > 1e-6 {
		t.Fatalf("mean %v want 0.125", v)
	}
	s, _ := MultiMarginLoss(x, y, 1, 1.0, nil, ReduceSum)
	if v, _ := s.Item(); absF32(v, 0.25) > 1e-5 {
		t.Fatalf("sum %v want 0.25", v)
	}
	// weight[target]: w=[1,2,0.5], y=0 → w[0]=1 keeps row1 0.25 (torch-verified)
	w, _ := gotorch.New([]float32{1, 2, 0.5}, 3)
	nw, _ := MultiMarginLoss(x, y, 1, 1.0, w, ReduceNone)
	if absF32(nw.Data()[1], 0.25) > 1e-5 {
		t.Fatalf("w none[1]=%v want 0.25", nw.Data()[1])
	}
	// p validation + target validation
	if _, err := MultiMarginLoss(x, y, 3, 1.0, nil, ReduceMean); err == nil {
		t.Fatal("p=3 must error")
	}
	if _, err := MultiMarginLoss(x, []int64{5}, 1, 1.0, nil, ReduceMean); err == nil {
		t.Fatal("out-of-range target must error")
	}
	// backward FD (row1 j=2 violation at p1)
	xs, _ := gotorch.New([]float32{0.1, 0.9, 0.5, 0.3, -0.4, 0.2}, 2, 3)
	_ = xs.SetRequiresGrad(true)
	fn := func() float32 {
		l, err := MultiMarginLoss(xs, []int64{0, 2}, 1, 1.0, nil, ReduceSum)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := l.Item()
		return v
	}
	l, _ := MultiMarginLoss(xs, []int64{0, 2}, 1, 1.0, nil, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	lossMoreFD(t, "mm.x", xs, xs.Grad(), 1e-2, fn)
}

// TestMultiLabelMarginLoss covers the 1 − x[y] + x[j] hinge over non-target
// classes, −1 padding, reductions, inactive hinges and FD.
func TestMultiLabelMarginLoss(t *testing.T) {
	x, _ := gotorch.New([]float32{0.1, 0.2, 0.3, 0.4}, 1, 4)
	tgt := [][]int64{{3, 0, -1, -1}}
	// torch: none = 1.0 (sum 4 / C 4)
	nv, err := MultiLabelMarginLoss(x, tgt, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	if absF32(nv.Data()[0], 1.0) > 1e-5 {
		t.Fatalf("none %v want 1", nv.Data()[0])
	}
	// mean over 1 sample = 1; sum = 1
	m, _ := MultiLabelMarginLoss(x, tgt, ReduceMean)
	if v, _ := m.Item(); absF32(v, 1) > 1e-5 {
		t.Fatalf("mean %v want 1", v)
	}
	s, _ := MultiLabelMarginLoss(x, tgt, ReduceSum)
	if v, _ := s.Item(); absF32(v, 1) > 1e-5 {
		t.Fatalf("sum %v want 1", v)
	}
	// single label, torch-verified 0.75
	x2, _ := gotorch.New([]float32{0.2, 0.2, 0.2, 0.2}, 1, 4)
	n2, _ := MultiLabelMarginLoss(x2, [][]int64{{3, -1, -1, -1}}, ReduceNone)
	if absF32(n2.Data()[0], 0.75) > 1e-5 {
		t.Fatalf("single label %v want 0.75", n2.Data()[0])
	}
	// inactive hinge corner: dominant target → 0 loss and 0 grad
	x3, _ := gotorch.New([]float32{5, 0.1, 0.2, 4}, 1, 4)
	n3, _ := MultiLabelMarginLoss(x3, [][]int64{{0, -1, -1, -1}}, ReduceNone)
	if absF32(n3.Data()[0], 0) > 1e-6 {
		t.Fatalf("inactive %v want 0", n3.Data()[0])
	}
	if _, err := MultiLabelMarginLoss(x, [][]int64{{7}}, ReduceMean); err == nil {
		t.Fatal("out-of-range label must error")
	}
	// backward: violating pairs put −1/C on targets, +1/C on non-targets
	xs, _ := gotorch.New([]float32{0.1, 0.2, 0.3, 0.4}, 1, 4)
	_ = xs.SetRequiresGrad(true)
	fn := func() float32 {
		l, err := MultiLabelMarginLoss(xs, [][]int64{{3, 0, -1, -1}}, ReduceSum)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := l.Item()
		return v
	}
	l, _ := MultiLabelMarginLoss(xs, [][]int64{{3, 0, -1, -1}}, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wg := []float32{-0.5, 0.5, 0.5, -0.5}
	for i := range wg {
		if absF32(xs.Grad().Data()[i], wg[i]) > 1e-5 {
			t.Fatalf("grad[%d]=%v want %v", i, xs.Grad().Data()[i], wg[i])
		}
	}
	lossMoreFD(t, "mlm.x", xs, xs.Grad(), 1e-2, fn)
}

// TestMultiLabelSoftMarginLoss covers the logsigmoid form, per-class weight,
// reductions and FD.
func TestMultiLabelSoftMarginLoss(t *testing.T) {
	x, _ := gotorch.New([]float32{0.5, -1, 2}, 1, 3)
	y, _ := gotorch.New([]float32{1, 0, 1}, 1, 3)
	// torch: none = 0.30475557
	nv, err := MultiLabelSoftMarginLoss(x, y, nil, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	if absF32(nv.Data()[0], 0.30475557) > 1e-5 {
		t.Fatalf("none %v want 0.30475557", nv.Data()[0])
	}
	m, _ := MultiLabelSoftMarginLoss(x, y, nil, ReduceMean)
	if v, _ := m.Item(); absF32(v, 0.30475557) > 1e-5 {
		t.Fatalf("mean %v want 0.30475557", v)
	}
	s, _ := MultiLabelSoftMarginLoss(x, y, nil, ReduceSum)
	if v, _ := s.Item(); absF32(v, 0.30475557) > 1e-5 {
		t.Fatalf("sum %v want 0.30475557", v)
	}
	// weight: torch none = 0.38802146 (sum/C with weight applied per class)
	w, _ := gotorch.New([]float32{1, 2, 0.5}, 3)
	nw, _ := MultiLabelSoftMarginLoss(x, y, w, ReduceNone)
	if absF32(nw.Data()[0], 0.38802146) > 1e-4 {
		t.Fatalf("w none %v want 0.38802146", nw.Data()[0])
	}
	// backward: σ(x)−t per class / C; FD
	xs, _ := gotorch.New([]float32{0.5, -1, 2}, 1, 3)
	_ = xs.SetRequiresGrad(true)
	ys, _ := gotorch.New([]float32{1, 0, 1}, 1, 3)
	fn := func() float32 {
		l, err := MultiLabelSoftMarginLoss(xs, ys, nil, ReduceSum)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := l.Item()
		return v
	}
	l, _ := MultiLabelSoftMarginLoss(xs, ys, nil, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	lossMoreFD(t, "mlsm.x", xs, xs.Grad(), 1e-2, fn)
}

// TestCosineEmbeddingLoss covers both targets, margin clamp, all reductions,
// target validation and FD.
func TestCosineEmbeddingLoss(t *testing.T) {
	a, _ := gotorch.New([]float32{1, 1}, 1, 2)
	b, _ := gotorch.New([]float32{1, 0}, 1, 2)
	one, _ := gotorch.New([]float32{1}, 1)
	minus, _ := gotorch.New([]float32{-1}, 1)
	// t=1: 1 − 1/√2 = 0.29289323
	l1, err := CosineEmbeddingLoss(a, b, one, 0.2, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := l1.Item(); absF32(v, 0.29289323) > 1e-5 {
		t.Fatalf("t1 %v want 0.29289323", v)
	}
	// t=−1: max(0, cos − margin) = 0.20710677
	l2, _ := CosineEmbeddingLoss(a, b, minus, 0.5, ReduceNone)
	if v, _ := l2.Item(); absF32(v, 0.20710677) > 1e-5 {
		t.Fatalf("t−1 %v want 0.20710677", v)
	}
	// margin clamp corner: cos < margin → 0
	l3, _ := CosineEmbeddingLoss(a, b, minus, 1.0, ReduceNone)
	if v, _ := l3.Item(); absF32(v, 0) > 1e-7 {
		t.Fatalf("clamped %v want 0", v)
	}
	// batch of two: mean/sum over per-pair losses
	a2, _ := gotorch.New([]float32{1, 0, 0, 1}, 2, 2)
	b2, _ := gotorch.New([]float32{1, 0, 0, -1}, 2, 2)
	tg, _ := gotorch.New([]float32{1, -1}, 2)
	lb, _ := CosineEmbeddingLoss(a2, b2, tg, 0.5, ReduceNone)
	if absF32(lb.Data()[0], 0) > 1e-7 || absF32(lb.Data()[1], 0) > 1e-7 {
		t.Fatalf("batch none %v want [0 0]", lb.Data())
	}
	lm, _ := CosineEmbeddingLoss(a2, b2, tg, 0.5, ReduceMean)
	if v, _ := lm.Item(); absF32(v, 0) > 1e-7 {
		t.Fatalf("batch mean %v want 0", v)
	}
	ls, _ := CosineEmbeddingLoss(a2, b2, tg, 0.5, ReduceSum)
	if v, _ := ls.Item(); absF32(v, 0) > 1e-7 {
		t.Fatalf("batch sum %v want 0", v)
	}
	// invalid target value
	tbad, _ := gotorch.New([]float32{0}, 1)
	if _, err := CosineEmbeddingLoss(a, b, tbad, 0.5, ReduceNone); err == nil {
		t.Fatal("target 0 must error")
	}
	// backward FD on t=1 (active branch)
	x1, _ := gotorch.New([]float32{0.8, 0.6}, 1, 2)
	_ = x1.SetRequiresGrad(true)
	x2, _ := gotorch.New([]float32{0.3, 0.4}, 1, 2)
	_ = x2.SetRequiresGrad(true)
	fn := func() float32 {
		l, err := CosineEmbeddingLoss(x1, x2, one, 0.2, ReduceSum)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := l.Item()
		return v
	}
	l, _ := CosineEmbeddingLoss(x1, x2, one, 0.2, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	lossMoreFD(t, "cos.x1", x1, x1.Grad(), 1e-3, fn)
	lossMoreFD(t, "cos.x2", x2, x2.Grad(), 1e-3, fn)
}

// TestTripletMarginLoss covers p=1/2, swap, margin clamp, margin
// validation and FD on all three inputs.
func TestTripletMarginLoss(t *testing.T) {
	a, _ := gotorch.New([]float32{1, 2}, 1, 2)
	p, _ := gotorch.New([]float32{0, 0}, 1, 2)
	n, _ := gotorch.New([]float32{1, 1}, 1, 2)
	// torch p1: dp=3, dn=1 → max(0, 1+3−1) = 3
	l1, err := TripletMarginLoss(a, p, n, 1.0, 1, false, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := l1.Item(); absF32(v, 3) > 1e-5 {
		t.Fatalf("p1 %v want 3", v)
	}
	// swap: d(p,n)=2; dn=min(1,2)=1 → still 3
	ls, _ := TripletMarginLoss(a, p, n, 1.0, 1, true, ReduceNone)
	if v, _ := ls.Item(); absF32(v, 3) > 1e-5 {
		t.Fatalf("p1 swap %v want 3", v)
	}
	// p2: dp=√5, dn=1 → 1+√5−1 = √5 ≈ 2.23607
	l2, _ := TripletMarginLoss(a, p, n, 1.0, 2, false, ReduceNone)
	if v, _ := l2.Item(); absF32(v, 2.236068) > 1e-4 {
		t.Fatalf("p2 %v want 2.236068", v)
	}
	// satisfied triplet → 0 (clamp corner)
	a0, _ := gotorch.New([]float32{1, 0}, 1, 2)
	p0, _ := gotorch.New([]float32{0.9, 0.1}, 1, 2)
	n0, _ := gotorch.New([]float32{0, 1}, 1, 2)
	l0, _ := TripletMarginLoss(a0, p0, n0, 0.5, 2, false, ReduceNone)
	if v, _ := l0.Item(); absF32(v, 0) > 1e-7 {
		t.Fatalf("satisfied %v want 0", v)
	}
	if _, err := TripletMarginLoss(a, p, n, 0, 2, false, ReduceMean); err == nil {
		t.Fatal("margin 0 must error")
	}
	// backward FD (active hinge, p1, swap on)
	x1, _ := gotorch.New([]float32{1.2, 0.3}, 1, 2)
	_ = x1.SetRequiresGrad(true)
	x2, _ := gotorch.New([]float32{0.7, 0.9}, 1, 2)
	_ = x2.SetRequiresGrad(true)
	x3, _ := gotorch.New([]float32{0.2, 0.5}, 1, 2)
	_ = x3.SetRequiresGrad(true)
	fn := func() float32 {
		l, err := TripletMarginLoss(x1, x2, x3, 0.5, 1, true, ReduceSum)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := l.Item()
		return v
	}
	l, _ := TripletMarginLoss(x1, x2, x3, 0.5, 1, true, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	lossMoreFD(t, "tm.x1", x1, x1.Grad(), 1e-2, fn)
	lossMoreFD(t, "tm.x2", x2, x2.Grad(), 1e-2, fn)
	lossMoreFD(t, "tm.x3", x3, x3.Grad(), 1e-2, fn)
}

// TestTripletMarginWithDistanceLoss covers the custom-distance hinge, the
// 2-norm default, swap and FD.
func TestTripletMarginWithDistanceLoss(t *testing.T) {
	a, _ := gotorch.New([]float32{1, 2}, 1, 2)
	p, _ := gotorch.New([]float32{0, 0}, 1, 2)
	n, _ := gotorch.New([]float32{1, 1}, 1, 2)
	// default 2-norm: dp=√5, dn=1 → max(0, 1+√5−1) = √5 ≈ 2.23607
	l1, err := TripletMarginWithDistanceLoss(a, p, n, nil, 1.0, false, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := l1.Item(); absF32(v, 2.236068) > 1e-4 {
		t.Fatalf("default dist %v want 2.236068", v)
	}
	// custom L1 distance (forward values only; see doc comment on gradients)
	myDist := func(u, v *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		ud, vd := u.Data(), v.Data()
		out := make([]float32, u.Shape()[0])
		for i := range out {
			var s float32
			for j := range ud {
				s += float32(math.Abs(float64(ud[j] - vd[j])))
			}
			out[i] = s
		}
		return gotorch.New(out, u.Shape()[0])
	}
	lc, _ := TripletMarginWithDistanceLoss(a, p, n, myDist, 1.0, false, ReduceNone)
	if v, _ := lc.Item(); absF32(v, 3) > 1e-5 {
		t.Fatalf("custom dist %v want 3", v)
	}
	m, _ := TripletMarginWithDistanceLoss(a, p, n, myDist, 1.0, false, ReduceMean)
	if v, _ := m.Item(); absF32(v, 3) > 1e-5 {
		t.Fatalf("mean %v want 3", v)
	}
	s, _ := TripletMarginWithDistanceLoss(a, p, n, myDist, 1.0, false, ReduceSum)
	if v, _ := s.Item(); absF32(v, 3) > 1e-5 {
		t.Fatalf("sum %v want 3", v)
	}
	if _, err := TripletMarginWithDistanceLoss(a, p, n, myDist, -1, false, ReduceMean); err == nil {
		t.Fatal("negative margin must error")
	}
	// backward FD on the default 2-norm (swap on; the analytic grad is the
	// 2-norm geometry — see doc comment)
	x1, _ := gotorch.New([]float32{1.2, 0.3}, 1, 2)
	_ = x1.SetRequiresGrad(true)
	x2, _ := gotorch.New([]float32{0.7, 0.9}, 1, 2)
	_ = x2.SetRequiresGrad(true)
	x3, _ := gotorch.New([]float32{0.2, 0.5}, 1, 2)
	_ = x3.SetRequiresGrad(true)
	fn := func() float32 {
		l, err := TripletMarginWithDistanceLoss(x1, x2, x3, nil, 0.5, true, ReduceSum)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := l.Item()
		return v
	}
	l, _ := TripletMarginWithDistanceLoss(x1, x2, x3, nil, 0.5, true, ReduceSum)
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	lossMoreFD(t, "tmwd.x1", x1, x1.Grad(), 1e-2, fn)
	lossMoreFD(t, "tmwd.x2", x2, x2.Grad(), 1e-2, fn)
	lossMoreFD(t, "tmwd.x3", x3, x3.Grad(), 1e-2, fn)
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
