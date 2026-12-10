package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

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
