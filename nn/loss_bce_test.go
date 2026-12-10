package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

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
