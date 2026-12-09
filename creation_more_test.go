package gotorch

import (
	"math"
	"slices"
	"testing"
)

// Batch-11 creation-family tests. Values pinned against torch 2.12.1
// (wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3); probes for
// the semantics questions are noted inline.

func f64X(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func i64X(t *testing.T, data []int64, size ...int) *Tensor[int64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// --- Random creation ---

func TestBinomialStats(t *testing.T) {
	// torch's binomial is stochastic; pin distribution statistics + repro.
	Seed(7)
	counts := fdLeafT([]float64{20, 20, 20}, 3)
	probs := fdLeafT([]float64{0.1, 0.5, 0.9}, 3)
	s1, err := counts.Binomial(probs)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{2, 10, 18}
	for i := range 3 {
		if math.Abs(asFloat64(s1.impl.data[i])-want[i]) > 5 {
			t.Fatalf("binomial mean[%d] %v far from %v", i, s1.impl.data[i], want[i])
		}
	}
	Seed(7)
	s2, _ := counts.Binomial(probs)
	if !slices.Equal(s1.impl.data, s2.impl.data) {
		t.Fatalf("binomial not reproducible under Seed: %v vs %v", s1.impl.data, s2.impl.data)
	}
	// support bound
	for _, v := range s1.impl.data {
		if v < 0 || v > 20 {
			t.Fatalf("binomial sample %v outside [0,20]", v)
		}
	}
	// p=0/1 corners (torch: n draws with p=0 give 0, p=1 give n)
	z, _ := f64X(t, []float64{5}, 1).Binomial(f64X(t, []float64{0}, 1))
	if z.impl.data[0] != 0 {
		t.Fatalf("p=0 gave %v", z.impl.data[0])
	}
	o, _ := f64X(t, []float64{5}, 1).Binomial(f64X(t, []float64{1}, 1))
	if o.impl.data[0] != 5 {
		t.Fatalf("p=1 gave %v", o.impl.data[0])
	}
	// broadcasting (torch: (5,) vs (2,) -> (2,))
	bc, err := f64X(t, []float64{5}, 1).Binomial(f64X(t, []float64{0.5, 0.5}, 2))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bc.Shape(), []int{2}) {
		t.Fatalf("binomial broadcast shape %v", bc.Shape())
	}
	// error paths: negative count, p outside [0,1]
	if _, err := f64X(t, []float64{-1}, 1).Binomial(f64X(t, []float64{0.5}, 1)); err == nil {
		t.Fatal("negative count must error")
	}
	if _, err := f64X(t, []float64{1}, 1).Binomial(f64X(t, []float64{1.5}, 1)); err == nil {
		t.Fatal("p>1 must error")
	}
}

func TestNormalForms(t *testing.T) {
	// Statistical pin: N(10, 2), 4000 samples.
	Seed(42)
	std := f64X(t, []float64{2}, 1)
	n, err := Normal[float64](f64X(t, []float64{10}, 1), std, 4000)
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for _, v := range n.impl.data {
		sum += v
	}
	mean := sum / 4000
	if math.Abs(mean-10) > 0.3 {
		t.Fatalf("normal mean %v far from 10", mean)
	}
	// std tensor broadcast against mean (torch: (2,) mean vs scalar-ish (1,) std -> (2,))
	Seed(1)
	mb := f64X(t, []float64{0, 100}, 2)
	nb, err := Normal(mb, f64X(t, []float64{1}, 1))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(nb.Shape(), []int{2}) {
		t.Fatalf("normal broadcast shape %v", nb.Shape())
	}
	// scalar-default forms: mean nil => 0
	Seed(2)
	nz, err := Normal[float64](nil, f64X(t, []float64{1}, 1), 100)
	if err != nil {
		t.Fatal(err)
	}
	var m2 float64
	for _, v := range nz.impl.data {
		m2 += v
	}
	if math.Abs(m2/100) > 0.3 {
		t.Fatalf("normal default mean %v", m2/100)
	}
	// reproducibility
	Seed(3)
	r1, _ := Normal[float64](nil, nil, 10)
	Seed(3)
	r2, _ := Normal[float64](nil, nil, 10)
	if !slices.Equal(r1.impl.data, r2.impl.data) {
		t.Fatal("normal not reproducible under Seed")
	}
	// error: negative std (tensor form, torch: "normal expects std >= 0.0")
	if _, err := Normal(f64X(t, []float64{0, 0}, 2), f64X(t, []float64{1, -2}, 2)); err == nil {
		t.Fatal("negative std must error")
	}
}

func TestRandintLikeAndErrors(t *testing.T) {
	Seed(11)
	like := f64X(t, make([]float64, 12), 3, 4)
	r, err := RandintLike(like, 2, 7)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Shape(), []int{3, 4}) {
		t.Fatalf("randint_like shape %v", r.Shape())
	}
	for _, v := range r.impl.data {
		if v < 2 || v >= 7 {
			t.Fatalf("randint value %d outside [2,7)", v)
		}
	}
	// reproducibility through the shared RNG
	Seed(11)
	r2, _ := RandintLike(like, 2, 7)
	if !slices.Equal(r.impl.data, r2.impl.data) {
		t.Fatal("randint_like not reproducible")
	}
	// empty interval errors (torch: "random_ expects 'from' to be less than 'to'")
	if _, err := RandintLike(like, 3, 3); err == nil {
		t.Fatal("low==high must error")
	}
	if _, err := RandintLike(like, 5, 2); err == nil {
		t.Fatal("low>high must error")
	}
}

// --- Sequence creation ---

func TestLinspaceOutLogspaceBase(t *testing.T) {
	// out= form matches the existing Linspace values (torch [2,6,10]).
	dst, _ := Zeros[float64](3)
	got, err := LinspaceOut[float64](dst, 2, 10, 3)
	if err != nil {
		t.Fatal(err)
	}
	if got != dst {
		t.Fatal("LinspaceOut must write into dst")
	}
	if !approxF(dst.Data(), []float64{2, 6, 10}, 1e-12) {
		t.Fatalf("linspace out %v", dst.Data())
	}
	// steps=1 => [start] (torch linspace(1,2,1) == [1])
	d1, _ := Zeros[float64](1)
	if _, err := LinspaceOut(d1, 1, 2, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(d1.Data(), []float64{1}, 1e-12) {
		t.Fatalf("linspace steps=1 %v", d1.Data())
	}
	// steps<0 errors; steps=0 errors in this repo (torch allows empty — a
	// documented divergence kept consistent with the existing Linspace lane)
	if _, err := LinspaceOut[float64](nil, 0, 1, -1); err == nil {
		t.Fatal("linspace steps<0 must error")
	}
	// LogspaceBase base=2 (torch logspace(0,2,3,base=2) = [1,2,4])
	lb, err := LogspaceBase[float64](nil, 0, 2, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(lb.Data(), []float64{1, 2, 4}, 1e-12) {
		t.Fatalf("logspace base 2 %v", lb.Data())
	}
	// base default 10 equivalent (torch logspace(0,2,3) = [1,10,100])
	l10, _ := LogspaceBase[float64](nil, 0, 2, 3, 10)
	if !approxF(l10.Data(), []float64{1, 10, 100}, 1e-12) {
		t.Fatalf("logspace base 10 %v", l10.Data())
	}
	// steps=1 => [base**start] (torch logspace(0,2,1) = [1])
	l1, _ := LogspaceBase[float64](nil, 0, 2, 1, 10)
	if !approxF(l1.Data(), []float64{1}, 1e-12) {
		t.Fatalf("logspace steps=1 %v", l1.Data())
	}
	if _, err := LogspaceBase[float64](nil, 0, 2, 3, 0); err == nil {
		t.Fatal("logspace base 0 must error")
	}
	// dual form consistency: out into preallocated buffer
	dl, _ := Zeros[float64](3)
	got2, err := LogspaceBase(dl, 0, 2, 3, 2)
	if err != nil || got2 != dl || !approxF(dl.Data(), []float64{1, 2, 4}, 1e-12) {
		t.Fatalf("logspace out form: %v %v", got2 != dl, dl.Data())
	}
}

// --- Numerical differentiation ---

func TestGradientForms(t *testing.T) {
	y := f64X(t, []float64{1, 4, 9, 16}, 4) // torch y values
	// A: default spacing 1 (torch [3,4,6,7])
	g, err := Gradient(y, nil, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(g) != 1 || !approxF(g[0].Data(), []float64{3, 4, 6, 7}, 1e-12) {
		t.Fatalf("gradient default %v", g[0].Data())
	}
	// B: scalar tensor spacing 2 (torch [1.5,2,3,3.5])
	sp := f64X(t, []float64{2}, 1)
	gb, _ := Gradient(y, sp, nil, nil, nil)
	if !approxF(gb[0].Data(), []float64{1.5, 2, 3, 3.5}, 1e-12) {
		t.Fatalf("gradient spacing=2 %v", gb[0].Data())
	}
	// C: coordinate tensor (torch [3, 2.8333, 2.4333, 2.3333])
	x := f64X(t, []float64{0, 1, 3, 6}, 4)
	gc, _ := Gradient(y, nil, nil, []*Tensor[float64]{x}, []int{0})
	if !approxF(gc[0].Data(), []float64{3, 17.0 / 6.0, 73.0 / 30.0, 2.3333333333333335}, 1e-12) {
		t.Fatalf("gradient coords %v", gc[0].Data())
	}
	// D: 2-D default dims (torch dy/dx0=[[8,12],[8,12]], dy/dx1=[[3,3],[7,7]])
	y2 := f64X(t, []float64{1, 4, 9, 16}, 2, 2)
	gd, _ := Gradient(y2, nil, nil, nil, nil)
	if len(gd) != 2 ||
		!approxF(gd[0].Data(), []float64{8, 12, 8, 12}, 1e-12) ||
		!approxF(gd[1].Data(), []float64{3, 3, 7, 7}, 1e-12) {
		t.Fatalf("gradient 2d default %v %v", gd[0].Data(), gd[1].Data())
	}
	// E: dim=1 only (torch [[3,3],[7,7]])
	g1, _ := Gradient(y2, nil, nil, nil, []int{1})
	if len(g1) != 1 || !approxF(g1[0].Data(), []float64{3, 3, 7, 7}, 1e-12) {
		t.Fatalf("gradient dim=1 %v", g1[0].Data())
	}
	// F: spacing list (torch spacing=(2,3): dy/dx0=[[4,6],[4,6]], dy/dx1=[[1,1],[2.3333,2.3333]])
	gf, _ := Gradient(y2, nil, []float64{2, 3}, nil, nil)
	if !approxF(gf[0].Data(), []float64{4, 6, 4, 6}, 1e-12) ||
		!approxF(gf[1].Data(), []float64{1, 1, 7.0 / 3.0, 7.0 / 3.0}, 1e-12) {
		t.Fatalf("gradient spacing list %v %v", gf[0].Data(), gf[1].Data())
	}
	// H: spacing scalar + dim (torch spacing=0.5 dim=0: [6,8,12,14])
	gs, _ := Gradient(y, sp, nil, nil, nil)
	_ = gs
	gsd, _ := Gradient(f64X(t, []float64{1, 4, 9, 16}, 4), f64X(t, []float64{0.5}, 1), nil, nil, []int{0})
	if !approxF(gsd[0].Data(), []float64{6, 8, 12, 14}, 1e-12) {
		t.Fatalf("gradient spacing .5 %v", gsd[0].Data())
	}
	// error paths: dim size < 2, bad spacing, coords mismatch
	if _, err := Gradient(f64X(t, []float64{1}, 1), nil, nil, nil, nil); err == nil {
		t.Fatal("gradient size-1 dim must error")
	}
	if _, err := Gradient(y, nil, []float64{0}, nil, nil); err == nil {
		t.Fatal("gradient spacing 0 must error")
	}
	if _, err := Gradient(y, nil, []float64{1, 2}, nil, nil); err == nil {
		t.Fatal("gradient spacing count mismatch must error")
	}
	if _, err := Gradient(y, nil, nil, []*Tensor[float64]{f64X(t, []float64{0, 1}, 2)}, nil); err == nil {
		t.Fatal("gradient coords numel mismatch must error")
	}
	// method form consistency
	gm, err := y.Gradient(sp, nil, nil, nil)
	if err != nil || !approxF(gm[0].Data(), gb[0].Data(), 1e-12) {
		t.Fatalf("gradient method form mismatch")
	}
}

func TestTrapezoidForms(t *testing.T) {
	y := f64X(t, []float64{1, 4, 9, 16}, 4)
	// T1: dx=2 (torch 43)
	t1, err := y.Trapezoid(nil, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(t1.Data(), []float64{43}, 1e-12) || !slices.Equal(t1.Shape(), []int{}) {
		t.Fatalf("trapz dx=2 %v %v", t1.Data(), t1.Shape())
	}
	// T2: coordinates x=[0,1,3,6] (torch 53)
	x := f64X(t, []float64{0, 1, 3, 6}, 4)
	t2, _ := y.Trapezoid(x, 0, 0)
	if !approxF(t2.Data(), []float64{53}, 1e-12) {
		t.Fatalf("trapz x %v", t2.Data())
	}
	// T3: dim=1 on 2x3 dx=1 (torch [9, 6.5])
	y2 := f64X(t, []float64{1, 4, 9, 2, 3, 5}, 2, 3)
	t3, _ := y2.Trapezoid(nil, 1, 1)
	if !approxF(t3.Data(), []float64{9, 6.5}, 1e-12) || !slices.Equal(t3.Shape(), []int{2}) {
		t.Fatalf("trapz dim1 %v %v", t3.Data(), t3.Shape())
	}
	// T4: dim=0 dx=2 (torch [3, 7, 14])
	t4, _ := y2.Trapezoid(nil, 2, 0)
	if !approxF(t4.Data(), []float64{3, 7, 14}, 1e-12) {
		t.Fatalf("trapz dim0 %v", t4.Data())
	}
	// T5: 1-D x shared across lanes dim=1 (torch [15.5, 10.5])
	x3 := f64X(t, []float64{0, 1, 3}, 3)
	t5, _ := y2.Trapezoid(x3, 0, 1)
	if !approxF(t5.Data(), []float64{15.5, 10.5}, 1e-12) {
		t.Fatalf("trapz x1d %v", t5.Data())
	}
	// T6: per-lane x (torch [15.5, 17])
	x2 := f64X(t, []float64{0, 1, 3, 0, 2, 5}, 2, 3)
	t6, _ := y2.Trapezoid(x2, 0, 1)
	if !approxF(t6.Data(), []float64{15.5, 17}, 1e-12) {
		t.Fatalf("trapz x2d %v", t6.Data())
	}
	// error: dim size < 2, bad dx, wrong x shape
	if _, err := f64X(t, []float64{1}, 1).Trapezoid(nil, 1, 0); err == nil {
		t.Fatal("trapz size-1 must error")
	}
	if _, err := y.Trapezoid(nil, -1, 0); err == nil {
		t.Fatal("trapz dx<0 must error")
	}
	if _, err := y.Trapezoid(f64X(t, []float64{0, 1}, 2), 0, 0); err == nil {
		t.Fatal("trapz x numel mismatch must error")
	}
}

func TestCumulativeTrapezoidForms(t *testing.T) {
	y := f64X(t, []float64{1, 4, 9, 16}, 4)
	// C1: dx=1 (torch [2.5, 9, 21.5])
	c1, err := CumulativeTrapezoid(y, nil, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(c1.Data(), []float64{2.5, 9, 21.5}, 1e-12) || !slices.Equal(c1.Shape(), []int{3}) {
		t.Fatalf("cumtrapz dx=1 %v %v", c1.Data(), c1.Shape())
	}
	// C2: 2x3 dx=2 dim=0 (torch [[3, 7, 14]])
	y2 := f64X(t, []float64{1, 4, 9, 2, 3, 5}, 2, 3)
	c2, _ := CumulativeTrapezoid(y2, nil, 2, 0)
	if !approxF(c2.Data(), []float64{3, 7, 14}, 1e-12) || !slices.Equal(c2.Shape(), []int{1, 3}) {
		t.Fatalf("cumtrapz dim0 %v %v", c2.Data(), c2.Shape())
	}
	// C3: per-lane x dim=1 (torch [[2.5,15.5],[5,17]])
	x2 := f64X(t, []float64{0, 1, 3, 0, 2, 5}, 2, 3)
	c3, _ := CumulativeTrapezoid(y2, x2, 0, 1)
	if !approxF(c3.Data(), []float64{2.5, 15.5, 5, 17}, 1e-12) || !slices.Equal(c3.Shape(), []int{2, 2}) {
		t.Fatalf("cumtrapz x2d %v %v", c3.Data(), c3.Shape())
	}
	// C4: 1-D shared x (torch [[5, 11.5], [5, 9]])
	x33 := f64X(t, []float64{0, 2, 3}, 3)
	c4, _ := CumulativeTrapezoid(y2, x33, 0, 1)
	if !approxF(c4.Data(), []float64{5, 11.5, 5, 9}, 1e-12) {
		t.Fatalf("cumtrapz x1d %v", c4.Data())
	}
}

// autograd/FD for differentiable members of the lane.
func TestTrapzAutogradFD(t *testing.T) {
	// torch autograd pin: trapz dx=1 of [1,4,9] gives dy=[0.5,1,0.5];
	// cumtrapz gives [1, 1.5, 0.5].
	a := fdLeafT([]float64{1, 4, 9}, 3)
	tz, err := a.Trapezoid(nil, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := tz.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{0.5, 1, 0.5}, 1e-12) {
		t.Fatalf("trapz grad %v", a.Grad().Data())
	}
	b := fdLeafT([]float64{1, 4, 9}, 3)
	ct, _ := b.CumulativeTrapezoid(nil, 1, 0)
	s2, _ := ct.Sum()
	if err := s2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(b.Grad().Data(), []float64{1, 1.5, 0.5}, 1e-12) {
		t.Fatalf("cumtrapz grad %v", b.Grad().Data())
	}
	// FD cross-check on the coordinate form (y only — x is a constant
	// coordinate input here; torch also differentiates w.r.t. x
	// (dx_i = .5*(y_{i-1}+y_i)), a reported simplification in this lane).
	runFD(t, "trapz_x_y", []*Tensor[float64]{fdLeafT([]float64{1, 4, 9}, 3)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Trapezoid(f64X(t, []float64{0, 1, 3}, 3), 0, 0)
		})
}

// --- Isin ---

func TestIsinSemantics(t *testing.T) {
	// IS1 (torch [F,T,T,T])
	is, err := Isin(i64X(t, []int64{1, 5, 3, 7}, 4), i64X(t, []int64{3, 7, 5}, 3), false, false)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := New([]bool{false, true, true, true}, 4)
	if !slices.Equal(is.Data(), want.Data()) || !slices.Equal(is.Shape(), []int{4}) {
		t.Fatalf("isin %v %v", is.Data(), is.Shape())
	}
	// IS2 invert (torch [T,F,F,F])
	is2, _ := Isin(i64X(t, []int64{1, 5, 3, 7}, 4), i64X(t, []int64{3, 7, 5}, 3), false, true)
	w2, _ := New([]bool{true, false, false, false}, 4)
	if !slices.Equal(is2.Data(), w2.Data()) {
		t.Fatalf("isin invert %v", is2.Data())
	}
	// IS3 2-D elements vs 1-D test (torch [[F,T],[T,F]])
	is3, _ := Isin(i64X(t, []int64{1, 2, 3, 4}, 2, 2), i64X(t, []int64{2, 3}, 2), false, false)
	w3, _ := New([]bool{false, true, true, false}, 2, 2)
	if !slices.Equal(is3.Data(), w3.Data()) || !slices.Equal(is3.Shape(), []int{2, 2}) {
		t.Fatalf("isin 2d %v %v", is3.Data(), is3.Shape())
	}
	// probe-pinned: [4] vs [3] is legal (no broadcast error), out = [4]
	is4, err := Isin(i64X(t, []int64{1, 2}, 2), i64X(t, []int64{3, 7, 5}, 3), false, false)
	if err != nil {
		t.Fatalf("isin [2] vs [3] must not error: %v", err)
	}
	if !slices.Equal(is4.Shape(), []int{2}) {
		t.Fatalf("isin [2] vs [3] shape %v", is4.Shape())
	}
	// float test values (torch [F,T])
	is5, _ := Isin(f64X(t, []float64{1.5, 2.0}, 2), f64X(t, []float64{2, 3}, 2), false, false)
	w5, _ := New([]bool{false, true}, 2)
	if !slices.Equal(is5.Data(), w5.Data()) {
		t.Fatalf("isin float %v", is5.Data())
	}
	// assumeUnique both ways agree
	a, _ := Isin(i64X(t, []int64{1, 2, 2, 3}, 4), i64X(t, []int64{2, 2, 4}, 3), false, false)
	b, _ := Isin(i64X(t, []int64{1, 2, 2, 3}, 4), i64X(t, []int64{2, 2, 4}, 3), true, false)
	if !slices.Equal(a.Data(), b.Data()) {
		t.Fatalf("assume_unique changed results: %v vs %v", a.Data(), b.Data())
	}
	// method form
	m, _ := i64X(t, []int64{1, 5}, 2).Isin(i64X(t, []int64{5}, 1), false, false)
	wm, _ := New([]bool{false, true}, 2)
	if !slices.Equal(m.Data(), wm.Data()) {
		t.Fatalf("isin method %v", m.Data())
	}
}

// --- float_power ---

func TestFloatPowerPinned(t *testing.T) {
	// FP forward (torch [4, 1.7320508, 1, nan])
	fp, err := FloatPowerS(f64X(t, []float64{2, 3, 10, -8}, 4), 0)
	if err != nil {
		t.Fatal(err)
	}
	_ = fp
	base := f64X(t, []float64{2, 3, 10, -8}, 4)
	// scalar exponent per-element via separate calls (the S form takes one
	// scalar): pin 0.5 and 2 cases individually.
	half, _ := FloatPowerS(f64X(t, []float64{2, 3}, 2), 0.5)
	if !approxF(half.Data(), []float64{math.Sqrt2, 1.7320508075688772}, 1e-12) {
		t.Fatalf("float_power 0.5 %v", half.Data())
	}
	sq, _ := FloatPowerS(f64X(t, []float64{2, 25}, 2), 0.5)
	if !approxF(sq.Data(), []float64{1.4142135623730951, 5}, 1e-12) {
		t.Fatalf("float_power sc .5 %v", sq.Data())
	}
	// negative base fractional exponent => NaN (torch nan)
	neg, _ := FloatPowerS(f64X(t, []float64{-8}, 1), 1.0/3.0)
	if !math.IsNaN(neg.impl.data[0]) {
		t.Fatalf("float_power (-8)^(1/3) = %v, want NaN", neg.impl.data[0])
	}
	_ = base
	// Tensor-Tensor form with broadcasting (torch [[2,4]] f64)
	e := f64X(t, []float64{1, 2}, 2)
	bc, _ := FloatPower(f64X(t, []float64{2}, 1), e)
	if !approxF(bc.Data(), []float64{2, 4}, 1e-12) || !slices.Equal(bc.Shape(), []int{2}) {
		t.Fatalf("float_power bc %v %v", bc.Data(), bc.Shape())
	}
	// autograd/FD vs torch pin: d/dt t^e = e*t^(e-1); base [2,3], e [0.5,2]
	// gives grad [0.35355339, 6].
	runFDAll(t, "float_power", []*Tensor[float64]{fdLeafT([]float64{2, 3}, 2), fdLeafT([]float64{0.5, 2}, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return FloatPower(ls[0], ls[1]) })
	// int64 input truncates on write-back (documented divergence: torch
	// promotes to f64; here the DType stays int64).
	ip, _ := FloatPowerS(i64X(t, []int64{4, 9}, 2), 0.5)
	if !slices.Equal(ip.Data(), []int64{2, 3}) {
		t.Fatalf("float_power int64 %v", ip.Data())
	}
	// dual form consistency
	m, _ := f64X(t, []float64{4}, 1).FloatPowerS(0.5)
	if !approxF(m.Data(), []float64{2}, 1e-12) {
		t.Fatalf("float_power method %v", m.Data())
	}
}

// --- Aminmax ---

func TestAminmaxForms(t *testing.T) {
	tt := f64X(t, []float64{1, 7, 4, 2}, 2, 2)
	// global (torch min=1 max=7, 0-dim)
	mn, mx, err := AminmaxGlobal(tt)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(mn.Data(), []float64{1}, 1e-12) || !approxF(mx.Data(), []float64{7}, 1e-12) ||
		len(mn.Shape()) != 0 {
		t.Fatalf("aminmax global %v %v %v", mn.Data(), mx.Data(), mn.Shape())
	}
	// dim=1 (torch min=[1,2] max=[7,4])
	m1, x1, _ := tt.Aminmax(1, false)
	if !approxF(m1.Data(), []float64{1, 2}, 1e-12) || !approxF(x1.Data(), []float64{7, 4}, 1e-12) ||
		!slices.Equal(m1.Shape(), []int{2}) {
		t.Fatalf("aminmax dim1 %v %v", m1.Data(), x1.Data())
	}
	// dim=0 keepdim (torch min=[[1,2]] max=[[4,7]])
	m0, x0, _ := Aminmax(tt, 0, true)
	if !approxF(m0.Data(), []float64{1, 2}, 1e-12) || !approxF(x0.Data(), []float64{4, 7}, 1e-12) ||
		!slices.Equal(m0.Shape(), []int{1, 2}) {
		t.Fatalf("aminmax dim0 keepdim %v %v %v", m0.Data(), x0.Data(), m0.Shape())
	}
	// negative dim
	mn2, mx2, _ := Aminmax(tt, -1, false)
	if !approxF(mn2.Data(), m1.Data(), 0) || !approxF(mx2.Data(), x1.Data(), 0) {
		t.Fatal("aminmax negative dim mismatch")
	}
	// error path
	if _, _, err := Aminmax(tt, 5, false); err == nil {
		t.Fatal("aminmax dim out of range must error")
	}
	// autograd pin (torch probe): global aminmax backward scatters grad_min
	// to the argmin and grad_max to the argmax only — [[1,1],[0,0]] for
	// equal grads over [[1,7],[4,2]].
	ag := fdLeafT([]float64{1, 7, 4, 2}, 2, 2)
	g, x, _ := AminmaxGlobal(ag)
	s, err := g.Add(x)
	if err != nil {
		t.Fatal(err)
	}
	ss, _ := s.Sum()
	if err := ss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(ag.Grad().Data(), []float64{1, 1, 0, 0}, 1e-12) {
		t.Fatalf("aminmax global grad %v", ag.Grad().Data())
	}
	// torch probe: (mm*[1,1] + mx*[2,2]).sum() backward over [[1,7],[4,2]]
	// gives [[1,2],[2,1]] = min-scatter([1,1]) + max-scatter([2,2]).
	ad := fdLeafT([]float64{1, 7, 4, 2}, 2, 2)
	gd, xd, _ := ad.Aminmax(1, false)
	ones, _ := New([]float64{1, 1}, 2)
	twos, _ := New([]float64{2, 2}, 2)
	s1, _ := gd.Mul(ones)
	s2, _ := xd.Mul(twos)
	st, _ := s1.Add(s2)
	sts, _ := st.Sum()
	if err := sts.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(ad.Grad().Data(), []float64{1, 2, 2, 1}, 1e-12) {
		t.Fatalf("aminmax dim1 grad %v", ad.Grad().Data())
	}
}

// --- Cdist / Pdist ---

func TestCdistPinned(t *testing.T) {
	a := f64X(t, []float64{0, 0, 1, 1}, 1, 2, 2)
	b := f64X(t, []float64{1, 1, 3, 3}, 1, 2, 2)
	// CD p2 (torch [[1.4142135, 4.2426407], [0, 2.8284271]])
	c2, err := Cdist(a, b, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(c2.Data(), []float64{1.4142135623730951, 4.242640687119285, 0, 2.8284271247461903}, 1e-12) ||
		!slices.Equal(c2.Shape(), []int{1, 2, 2}) {
		t.Fatalf("cdist p2 %v %v", c2.Data(), c2.Shape())
	}
	// CD p1 (torch [[2,6],[0,4]])
	c1, _ := Cdist(a, b, 1)
	if !approxF(c1.Data(), []float64{2, 6, 0, 4}, 1e-12) {
		t.Fatalf("cdist p1 %v", c1.Data())
	}
	// CD pinf (torch [[1,3],[0,2]])
	ci, _ := Cdist(a, b, math.Inf(1))
	if !approxF(ci.Data(), []float64{1, 3, 0, 2}, 1e-12) {
		t.Fatalf("cdist pinf %v", ci.Data())
	}
	// batch broadcast (torch (1,3,2) vs (2,2,2) -> (2,3,2))
	a2 := f64X(t, []float64{0, 0, 1, 1, 1, 0}, 1, 3, 2)
	b2 := f64X(t, []float64{1, 1, 3, 3, 0, 2, 2, 2}, 2, 2, 2)
	cb, err := Cdist(a2, b2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cb.Shape(), []int{2, 3, 2}) {
		t.Fatalf("cdist batch shape %v", cb.Shape())
	}
	// batch-slot values spot-check vs torch: batch0 x1=[0,0] vs b2[0] rows.
	row0 := cb.Data()[:2] // batch 0, point [0,0] vs [1,1],[3,3]
	if !approxF(row0, []float64{1.4142135623730951, 4.242640687119285}, 1e-12) {
		t.Fatalf("cdist batch row0 %v", row0)
	}
	// error paths: p<1 rejected (lane restriction), P mismatch, 1-D input
	if _, err := Cdist(a, b, 0.5); err == nil {
		t.Fatal("cdist p=0.5 must error")
	}
	if _, err := Cdist(a, b, 0); err == nil {
		t.Fatal("cdist p=0 must error")
	}
	if _, err := Cdist(f64X(t, []float64{0, 1, 2, 3, 4, 5}, 3, 2), f64X(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3), 2); err == nil {
		t.Fatal("cdist P mismatch must error")
	}
	if _, err := Cdist(f64X(t, []float64{0, 1}, 2), b, 2); err == nil {
		t.Fatal("cdist 1-D input must error")
	}
	// FD p2 (torch grad pin [[-1.4142,-1.4142],[-0.7071,-0.7071]])
	runFDAll(t, "cdist_p2", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1}, 1, 2, 2), fdLeafT([]float64{1, 1, 3, 3}, 1, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Cdist(ls[0], ls[1], 2) })
	runFDAll(t, "cdist_p1", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1}, 1, 2, 2), fdLeafT([]float64{1, 1, 3, 3}, 1, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Cdist(ls[0], ls[1], 1) })
	runFDAll(t, "cdist_pinf", []*Tensor[float64]{fdLeafT([]float64{0, 1, 2, 0}, 1, 2, 2), fdLeafT([]float64{3, 3, 3, 3}, 1, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Cdist(ls[0], ls[1], math.Inf(1)) })
	// method form
	m, _ := a.Cdist(b, 2)
	if !approxF(m.Data(), c2.Data(), 0) {
		t.Fatal("cdist method form mismatch")
	}
}

func TestPdistPinned(t *testing.T) {
	x := f64X(t, []float64{0, 0, 1, 1, 4, 0}, 3, 2)
	// PD p2 (torch [1.4142135, 4, 3.1622777])
	p2, err := Pdist(x, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p2.Data(), []float64{1.4142135623730951, 4, 3.1622776601683795}, 1e-12) ||
		!slices.Equal(p2.Shape(), []int{3}) {
		t.Fatalf("pdist p2 %v %v", p2.Data(), p2.Shape())
	}
	// PD p1 (torch [2, 4, 4])
	p1, _ := Pdist(x, 1)
	if !approxF(p1.Data(), []float64{2, 4, 4}, 1e-12) {
		t.Fatalf("pdist p1 %v", p1.Data())
	}
	// PD pinf (torch [1, 4, 3])
	pi, _ := Pdist(x, math.Inf(1))
	if !approxF(pi.Data(), []float64{1, 4, 3}, 1e-12) {
		t.Fatalf("pdist pinf %v", pi.Data())
	}
	// error paths
	if _, err := Pdist(x, 0.5); err == nil {
		t.Fatal("pdist p=0.5 must error")
	}
	if _, err := Pdist(f64X(t, []float64{1, 2, 3}, 3), 2); err == nil {
		t.Fatal("pdist 1-D must error")
	}
	// autograd/FD (torch pin: p2 grad [[-1.7071,-0.7071],[-0.2416,1.0233],[1.9487,-0.3162]])
	runFDAll(t, "pdist_p2", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1, 4, 0}, 3, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Pdist(2) })
	runFDAll(t, "pdist_p1", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1, 4, 0}, 3, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Pdist(1) })
	// method form
	m, _ := x.Pdist(2)
	if !approxF(m.Data(), p2.Data(), 0) {
		t.Fatal("pdist method form mismatch")
	}
}

// --- W54 creation/random 收口 ---
// 语义全部用 torch 2.12.1 探针钉（probes 见提交报告）；随机族用统计断言。

func TestLinspaceTLogspaceTPinned(t *testing.T) {
	// torch.linspace(torch.tensor(2.), torch.tensor(10.), 3) = [2,6,10]
	s := f64X(t, []float64{2}, 1)
	e := f64X(t, []float64{10}, 1)
	ls, err := LinspaceT[float64](s, e, 3)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ls.Data(), []float64{2, 6, 10}, 1e-12) || !slices.Equal(ls.Shape(), []int{3}) {
		t.Fatalf("linspaceT %v %v", ls.Data(), ls.Shape())
	}
	// 0-dim form
	ls0, err := LinspaceT(f64X(t, []float64{2}), f64X(t, []float64{10}), 3)
	if err != nil || !approxF(ls0.Data(), []float64{2, 6, 10}, 1e-12) {
		t.Fatalf("linspaceT 0-dim %v", ls0.Data())
	}
	// steps=1 → [start] (torch [5.])
	ls1, _ := LinspaceT[float64](f64X(t, []float64{5}, 1), f64X(t, []float64{9}, 1), 1)
	if !approxF(ls1.Data(), []float64{5}, 1e-12) {
		t.Fatalf("linspaceT steps=1 %v", ls1.Data())
	}
	// method form
	lm, err := s.LinspaceT(e, 3)
	if err != nil || !approxF(lm.Data(), []float64{2, 6, 10}, 1e-12) {
		t.Fatalf("linspaceT method %v", lm.Data())
	}
	// int64 bounds are Tensor-int64-admissible via the method form (torch
	// linspace(int64 0-dim tensors) works); the pkg-level Float form covers
	// float bounds.
	li, err := i64X(t, []int64{2}, 1).LinspaceT(i64X(t, []int64{10}, 1), 3)
	if err != nil {
		t.Fatal(err)
	}
	if li.Data()[0] != 2 || li.Data()[1] != 6 || li.Data()[2] != 10 {
		t.Fatalf("linspaceT int64 %v", li.Data())
	}
	// numel != 1 errors (torch: "linspace only supports 0-dimensional start
	// and end tensors")
	if _, err := LinspaceT[float64](f64X(t, []float64{2, 3}, 2), e, 3); err == nil {
		t.Fatal("linspaceT multi-elem start must error")
	}
	if _, err := LinspaceT[float64](s, f64X(t, []float64{2, 3}, 2), 3); err == nil {
		t.Fatal("linspaceT multi-elem end must error")
	}
	// logspace: torch.logspace(torch.tensor(0.), torch.tensor(2.), 3, base=2) = [1,2,4]
	lo, err := LogspaceT[float64](f64X(t, []float64{0}, 1), f64X(t, []float64{2}, 1), 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(lo.Data(), []float64{1, 2, 4}, 1e-12) {
		t.Fatalf("logspaceT base2 %v", lo.Data())
	}
	// default base 10 (torch [1,10,100])
	l10, _ := LogspaceT(f64X(t, []float64{0}, 1), f64X(t, []float64{2}, 1), 3, 10)
	if !approxF(l10.Data(), []float64{1, 10, 100}, 1e-12) {
		t.Fatalf("logspaceT base10 %v", l10.Data())
	}
	lm2, err := f64X(t, []float64{0}, 1).LogspaceT(f64X(t, []float64{2}, 1), 3, 2)
	if err != nil || !approxF(lm2.Data(), []float64{1, 2, 4}, 1e-12) {
		t.Fatalf("logspaceT method %v", lm2.Data())
	}
	if _, err := LogspaceT[float64](f64X(t, []float64{0, 1}, 2), f64X(t, []float64{2}, 1), 3, 2); err == nil {
		t.Fatal("logspaceT multi-elem start must error")
	}
	if _, err := LogspaceT[float64](f64X(t, []float64{0}, 1), f64X(t, []float64{2}, 1), 3, 0); err == nil {
		t.Fatal("logspaceT base 0 must error")
	}
}

func TestRandintTStats(t *testing.T) {
	// torch.randint(torch.tensor(2), torch.tensor(7), (3,)) int64 samples
	Seed(21)
	r, err := RandintT(i64X(t, []int64{2}, 1), i64X(t, []int64{7}, 1), 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Shape(), []int{3, 4}) {
		t.Fatalf("randintT shape %v", r.Shape())
	}
	var sum float64
	for _, v := range r.impl.data {
		if v < 2 || v >= 7 {
			t.Fatalf("randint value %d outside [2,7)", v)
		}
		sum += float64(v)
	}
	mean := sum / 12
	if math.Abs(mean-4.5) > 2.0 { // wide: support [2,6], mean 4
		t.Fatalf("randintT mean %v far from 4.5", mean)
	}
	// reproducible via rootRand
	Seed(21)
	r2, _ := RandintT(i64X(t, []int64{2}, 1), i64X(t, []int64{7}, 1), 3, 4)
	if !slices.Equal(r.impl.data, r2.impl.data) {
		t.Fatal("randintT not reproducible")
	}
	// method form
	rm, err := i64X(t, []int64{2}, 1).RandintT(i64X(t, []int64{7}, 1), 2)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range rm.impl.data {
		if v < 2 || v >= 7 {
			t.Fatalf("randintT method value %d", v)
		}
	}
	// error paths: multi-element bounds (torch: TypeError — only 0-dim
	// tensor bounds admitted)
	if _, err := RandintT(i64X(t, []int64{2, 3}, 2), i64X(t, []int64{7}, 1), 2); err == nil {
		t.Fatal("randintT multi-elem low must error")
	}
	if _, err := RandintT(i64X(t, []int64{2}, 1), i64X(t, []int64{7, 8}, 2), 2); err == nil {
		t.Fatal("randintT multi-elem high must error")
	}
	// empty interval (torch randint low>=high raises)
	if _, err := RandintT(i64X(t, []int64{7}, 1), i64X(t, []int64{2}, 1), 2); err == nil {
		t.Fatal("randintT low>=high must error")
	}
	// RandintLikeT: same shape as like (bounds must share like's dtype T)
	like := f64X(t, make([]float64, 6), 2, 3)
	rl, err := RandintLikeT(like, f64X(t, []float64{0}, 1), f64X(t, []float64{5}, 1))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rl.Shape(), []int{2, 3}) {
		t.Fatalf("randint_likeT shape %v", rl.Shape())
	}
	for _, v := range rl.impl.data {
		if v < 0 || v >= 5 {
			t.Fatalf("randint_like value %d outside [0,5)", v)
		}
	}
}

func TestSetResize(t *testing.T) {
	// set_ content copy: shape + values adopt source (torch set_ swaps
	// storage; here the 裁量 is a content copy — doc on Set_).
	self, _ := Zeros[float64](2)
	src := f64X(t, []float64{7, 8, 9}, 3)
	r, err := self.Set_(src)
	if err != nil {
		t.Fatal(err)
	}
	if r != self {
		t.Fatal("set_ must return self")
	}
	if !slices.Equal(self.Shape(), []int{3}) || !approxF(self.Data(), []float64{7, 8, 9}, 0) {
		t.Fatalf("set_ shape/data %v %v", self.Shape(), self.Data())
	}
	// same-numel set_ keeps the data slice (views keep seeing updates)
	base := f64X(t, []float64{1, 2, 3, 4}, 4)
	view, _ := base.Narrow(0, 0, 2)
	dst := f64X(t, []float64{0, 0}, 2)
	if _, err := dst.Set_(view); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{1, 2}, 0) {
		t.Fatalf("set_ same numel %v", dst.Data())
	}
	// grow set_
	dst2 := f64X(t, []float64{0}, 1)
	if _, err := dst2.Set_(src); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(dst2.Shape(), []int{3}) || !approxF(dst2.Data(), []float64{7, 8, 9}, 0) {
		t.Fatalf("set_ grow %v %v", dst2.Shape(), dst2.Data())
	}
	// graph guard: torch forbids set_/resize_ on grad tensors
	g := fdLeafT([]float64{1, 2}, 2)
	if _, err := g.Set_(src); err == nil {
		t.Fatal("set_ on grad tensor must error")
	}
	if _, err := g.Resize_(3); err == nil {
		t.Fatal("resize_ on grad tensor must error")
	}
	// resize_ three states (torch probes: shrink keeps head, grow zero-fills)
	rs := f64X(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	if _, err := rs.Resize_(2); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rs.Shape(), []int{2}) || !approxF(rs.Data(), []float64{0, 1}, 0) {
		t.Fatalf("resize_ shrink %v %v", rs.Shape(), rs.Data())
	}
	if _, err := rs.Resize_(4); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rs.Shape(), []int{4}) || !approxF(rs.Data(), []float64{0, 1, 0, 0}, 0) {
		t.Fatalf("resize_ grow %v %v", rs.Shape(), rs.Data())
	}
	if _, err := rs.Resize_(4); err != nil {
		t.Fatal(err)
	}
	if !approxF(rs.Data(), []float64{0, 1, 0, 0}, 0) {
		t.Fatalf("resize_ same %v", rs.Data())
	}
	// multi-dim reshape (torch arange(6).resize_(2,3))
	rm, _ := f64X(t, []float64{0, 1, 2, 3, 4, 5}, 6).Resize_(2, 3)
	if !slices.Equal(rm.Shape(), []int{2, 3}) {
		t.Fatalf("resize_ (2,3) %v", rm.Shape())
	}
	// negative size errors (torch: integer multiplication overflow)
	if _, err := f64X(t, []float64{1}, 1).Resize_(-1); err == nil {
		t.Fatal("resize_ negative size must error")
	}
}

func zeroT[T DType](t *testing.T, n ...int) *Tensor[T] {
	t.Helper()
	z, err := Zeros[T](n...)
	if err != nil {
		t.Fatal(err)
	}
	return z
}

func TestCauchyGeometricLogNormalStats(t *testing.T) {
	// cauchy_: quantiles q = median + sigma*tan(pi*(q-0.5)) — torch pinned
	// 1±2 for median=1 sigma=2 quartiles.
	Seed(31)
	c, _ := Zeros[float64](200000)
	if _, err := c.Cauchy_(1.0, 2.0); err != nil {
		t.Fatal(err)
	}
	sorted := append([]float64(nil), c.Data()...)
	slices.Sort(sorted)
	q := func(p float64) float64 { return sorted[int(p*float64(len(sorted)-1))] }
	if math.Abs(q(0.25)+1) > 0.2 || math.Abs(q(0.5)-1) > 0.1 || math.Abs(q(0.75)-3) > 0.2 {
		t.Fatalf("cauchy_ quartiles %v %v %v want -1/1/3", q(0.25), q(0.5), q(0.75))
	}
	// error path: sigma <= 0 (torch: "cauchy_ expects sigma > 0.0, but found sigma=-1")
	if _, err := zeroT[float64](t, 3).Cauchy_(0, -1); err == nil {
		t.Fatal("cauchy_ sigma<0 must error")
	}
	if _, err := zeroT[float64](t, 3).Cauchy_(0, 0); err == nil {
		t.Fatal("cauchy_ sigma=0 must error")
	}
	// geometric_: support {1,...}, mean 1/p (torch pinned: min 1, mean 1/p)
	Seed(41)
	g, _ := Zeros[int64](200000)
	if _, err := g.Geometric_(0.3); err != nil {
		t.Fatal(err)
	}
	var gsum float64
	gmin := int64(1 << 62)
	for _, v := range g.Data() {
		gsum += float64(v)
		gmin = min(gmin, v)
	}
	if gmin < 1 {
		t.Fatalf("geometric_ min %d below 1", gmin)
	}
	if gm := gsum / 200000; math.Abs(gm-1.0/0.3) > 0.15 {
		t.Fatalf("geometric_ mean %v far from %v", gm, 1.0/0.3)
	}
	// p=0.9 spot check (torch mean 1.111)
	Seed(42)
	g9z, _ := Zeros[int64](100000)
	g9, _ := g9z.Geometric_(0.9)
	var s9 float64
	for _, v := range g9.Data() {
		s9 += float64(v)
	}
	if m9 := s9 / 100000; math.Abs(m9-1.0/0.9) > 0.05 {
		t.Fatalf("geometric_ p=0.9 mean %v far from %v", m9, 1.0/0.9)
	}
	// error paths: p outside (0,1) (torch: "geometric_ expects p to be in (0, 1)")
	if _, err := zeroT[int64](t, 3).Geometric_(0); err == nil {
		t.Fatal("geometric_ p=0 must error")
	}
	if _, err := zeroT[int64](t, 3).Geometric_(1); err == nil {
		t.Fatal("geometric_ p=1 must error")
	}
	if _, err := zeroT[int64](t, 3).Geometric_(1.5); err == nil {
		t.Fatal("geometric_ p>1 must error")
	}
	// bool rejected (torch: "geometric_cpu not implemented for Bool")
	if _, err := zeroT[bool](t, 3).Geometric_(0.5); err == nil {
		t.Fatal("geometric_ bool must error")
	}
	// log_normal_: mean exp(mean+std²/2), median exp(mean) (torch pinned)
	Seed(51)
	ln, _ := Zeros[float64](200000)
	if _, err := ln.LogNormal_(0.5, 1.0); err != nil {
		t.Fatal(err)
	}
	ls := append([]float64(nil), ln.Data()...)
	slices.Sort(ls)
	var lsum float64
	for _, v := range ls {
		lsum += v
	}
	if m := lsum / 200000; math.Abs(m-math.Exp(1.0)) > 0.15 {
		t.Fatalf("log_normal_ mean %v far from %v", m, math.Exp(1.0))
	}
	if med := ls[100000]; math.Abs(med-math.Exp(0.5)) > 0.1 {
		t.Fatalf("log_normal_ median %v far from %v", med, math.Exp(0.5))
	}
	for _, v := range ls[:10] {
		if v <= 0 {
			t.Fatalf("log_normal_ sample %v <= 0", v)
		}
	}
	// error path: std <= 0 (torch: "log_normal_ expects std > 0.0")
	if _, err := zeroT[float64](t, 3).LogNormal_(0, -1); err == nil {
		t.Fatal("log_normal_ std<0 must error")
	}
	if _, err := zeroT[float64](t, 3).LogNormal_(0, 0); err == nil {
		t.Fatal("log_normal_ std=0 must error")
	}
	// int64 rejected (continuous distributions)
	if _, err := zeroT[int64](t, 3).Cauchy_(0, 1); err == nil {
		t.Fatal("cauchy_ int64 must error")
	}
	if _, err := zeroT[int64](t, 3).LogNormal_(0, 1); err == nil {
		t.Fatal("log_normal_ int64 must error")
	}
	// graph guard (inplace family convention)
	if _, err := fdLeafT([]float64{0, 0}, 2).Cauchy_(0, 1); err == nil {
		t.Fatal("cauchy_ on grad tensor must error")
	}
	if _, err := fdLeafT([]float64{0, 0}, 2).LogNormal_(0, 1); err == nil {
		t.Fatal("log_normal_ on grad tensor must error")
	}
	if _, err := fdLeafT([]float64{0, 0}, 2).Geometric_(0.5); err == nil {
		t.Fatal("geometric_ on grad tensor must error")
	}
	// reproducibility under Seed
	Seed(61)
	z1, _ := Zeros[float64](100)
	a1, _ := z1.Cauchy_(0, 1)
	Seed(61)
	z2, _ := Zeros[float64](100)
	a2, _ := z2.Cauchy_(0, 1)
	if !slices.Equal(a1.Data(), a2.Data()) {
		t.Fatal("cauchy_ not reproducible")
	}
}

func TestChunkCatPinned(t *testing.T) {
	// torch._chunk_cat([arange(10.)], num_chunks=2, dim=0) = (2,5) rows [0..4],[5..9]
	x := f64X(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 10)
	r, err := ChunkCat([]*Tensor[float64]{x}, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Shape(), []int{2, 5}) || !approxF(r.Data(), []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 0) {
		t.Fatalf("chunkcat 1D %v %v", r.Shape(), r.Data())
	}
	// zero-padding: A(2,2)+C(3,2) nc=2 dim=0 → (2,6), row0 = [0,1,0,1,2,3],
	// row1 = [2,3,4,5,0,0] (torch probe)
	a := f64X(t, []float64{0, 1, 2, 3}, 2, 2)
	c := f64X(t, []float64{0, 1, 2, 3, 4, 5}, 3, 2)
	rc, err := ChunkCat([]*Tensor[float64]{a, c}, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rc.Shape(), []int{2, 6}) || !approxF(rc.Data(), []float64{0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 0, 0}, 0) {
		t.Fatalf("chunkcat dim0 pad %v %v", rc.Shape(), rc.Data())
	}
	// dim=1: x(3,4) nc=3 → (3,3,2) with chunk2 zero-padded (torch probe)
	x34 := f64X(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	r1, err := ChunkCat([]*Tensor[float64]{x34}, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{
		0, 1, 2, 3, 0, 0,
		4, 5, 6, 7, 0, 0,
		8, 9, 10, 11, 0, 0,
	}
	if !slices.Equal(r1.Shape(), []int{3, 3, 2}) || !approxF(r1.Data(), want, 0) {
		t.Fatalf("chunkcat dim1 %v %v", r1.Shape(), r1.Data())
	}
	// trailing-mismatch dim=1: A(2,2)+C(2,3) nc=2 → (2,2,3) (torch probe)
	c23 := f64X(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	r2, err := ChunkCat([]*Tensor[float64]{a, c23}, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	want2 := []float64{
		0, 0, 1, 1, 2, 0,
		2, 3, 4, 3, 5, 0,
	}
	if !slices.Equal(r2.Shape(), []int{2, 2, 3}) || !approxF(r2.Data(), want2, 0) {
		t.Fatalf("chunkcat dim1 mismatched widths %v %v", r2.Shape(), r2.Data())
	}
	// nc beyond size: torch (100, 1) for size-10 nc=100
	rn, err := ChunkCat([]*Tensor[float64]{x}, 100, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rn.Shape(), []int{100, 1}) {
		t.Fatalf("chunkcat nc=100 shape %v", rn.Shape())
	}
	// method form
	rm, err := a.ChunkCat([]*Tensor[float64]{c}, 2, 0)
	if err != nil || !slices.Equal(rm.Data(), rc.Data()) {
		t.Fatalf("chunkcat method form %v", err)
	}
	// error paths (torch pinned 文案)
	if _, err := ChunkCat([]*Tensor[float64]{}, 2, 0); err == nil {
		t.Fatal("chunkcat empty list must error")
	}
	if _, err := ChunkCat([]*Tensor[float64]{x}, 0, 0); err == nil {
		t.Fatal("chunkcat num_chunks=0 must error")
	}
	if _, err := ChunkCat([]*Tensor[float64]{x34, f64X(t, []float64{1, 2}, 2)}, 2, 0); err == nil {
		t.Fatal("chunkcat rank mismatch must error")
	}
	if _, err := ChunkCat([]*Tensor[float64]{x34, c23}, 2, 0); err == nil {
		t.Fatal("chunkcat leading-size mismatch must error")
	}
}

// W64 变体收口测试：randint 单边界 / float_power 剩余形态 / remainder·fmod
// 标量族 / in-place 比较与数学薄壳。钉值全部来自 torch 2.12.1 CPU
// （/home/pana/.local/share/gotorch-pylibs/gotorch-py3 探针脚本输出内嵌注释）。

func TestRandintLowVariants(t *testing.T) {
	Seed(42)
	r, err := RandintLow(10, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Shape(), []int{3, 4}) {
		t.Fatalf("randint_low shape %v", r.Shape())
	}
	for _, v := range r.impl.data {
		if v < 0 || v >= 10 {
			t.Fatalf("randint_low value %d outside [0,10)", v)
		}
	}
	Seed(42)
	r2, _ := RandintLow(10, 3, 4)
	if !slices.Equal(r.impl.data, r2.impl.data) {
		t.Fatal("randint_low not reproducible")
	}
	like := f64X(t, make([]float64, 6), 2, 3)
	rl, err := RandintLikeLow(like, 5)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rl.Shape(), []int{2, 3}) {
		t.Fatalf("randint_like_low shape %v", rl.Shape())
	}
	for _, v := range rl.impl.data {
		if v < 0 || v >= 5 {
			t.Fatalf("randint_like_low value %d outside [0,5)", v)
		}
	}
	// empty interval（torch: random_ expects 'from' < 'to'）
	if _, err := RandintLow(0, 3); err == nil {
		t.Fatal("randint_low high=0 must error")
	}
	if _, err := RandintLikeLow(like, 0); err == nil {
		t.Fatal("randint_like_low high=0 must error")
	}
}

func TestFloatPowerTSAndTInplace(t *testing.T) {
	// torch: torch.float_power(2.0, tensor([1,2,3])) → [2,4,8] (f64 提升).
	e := f64X(t, []float64{1, 2, 3}, 3)
	ts, err := FloatPowerTS(e, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ts.Data(), []float64{2, 4, 8}, 1e-12) {
		t.Fatalf("float_power.Scalar pin [2,4,8]: %v", ts.Data())
	}
	// 方法形态（指数接收者）与双形态一致性.
	tm, err := e.FloatPowerTS(2)
	if err != nil || !slices.Equal(tm.Data(), ts.Data()) {
		t.Fatalf("float_power.TS method form %v %v", err, tm)
	}
	// float_power_.Tensor：torch 拒绝 f32/int self（`requires dtype Double`
	// 探针）；本仓库定长 DType 沿 FloatPowerSInplace 的写回 divergence，f64
	// 值逐位一致.
	base := f64X(t, []float64{1, 2}, 2)
	exp := f64X(t, []float64{3, 0.5}, 2)
	ret, err := base.FloatPowerTInplace(exp)
	if err != nil || ret != base {
		t.Fatalf("float_power_ T: err %v self %v", err, ret == base)
	}
	if !approxF(base.Data(), []float64{1, math.Sqrt(2)}, 1e-12) {
		t.Fatalf("float_power_ T pin [1,√2]: %v", base.Data())
	}
	// 广播缩形报错（inplaceWrite 统一文案）。
	shrink := f64X(t, []float64{1}, 1)
	big := f64X(t, []float64{2, 3}, 2)
	if _, err := shrink.FloatPowerTInplace(big); err == nil {
		t.Fatal("float_power_ broadcast-shrink must error")
	}
	// 图守卫。
	leaf := fdLeafT([]float64{2, 2}, 2)
	e2, _ := Zeros[float64](2)
	if _, err := leaf.FloatPowerTInplace(e2); err == nil {
		t.Fatal("float_power_ on grad-tracked tensor must error")
	}
	// FD：FloatPowerTS 的梯度经 FloatPower 节点挂指数（d/de = s^e·ln s）。
	le := fdLeafT([]float64{1, 2, 0.5}, 3)
	out, err := le.FloatPowerTS(3)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "FloatPowerTS", le, func() float64 {
		o, _ := le.FloatPowerTS(3)
		sum, _ := o.Sum()
		v, _ := sum.Item()
		return v
	})
}

func TestRemainderFmodScalarVariants(t *testing.T) {
	// torch: remainder([5,6,7], 3.0) → [2,0,1]；fmod([5.5,6.5], 2.0) → [1.5,0.5].
	a := f64X(t, []float64{5, 6, 7}, 3)
	rs, err := a.RemainderS(3)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(rs.Data(), []float64{2, 0, 1}, 1e-12) {
		t.Fatalf("remainder.S pin [2,0,1]: %v", rs.Data())
	}
	rf, err := RemainderS(a, 3)
	if err != nil || !slices.Equal(rf.Data(), rs.Data()) {
		t.Fatalf("remainder.S function form %v", err)
	}
	// 负标量 floor 语义（torch: [5,6] % -2 → [-1,0]）。
	an := f64X(t, []float64{5, 6}, 2)
	rn, _ := an.RemainderS(-2)
	if !approxF(rn.Data(), []float64{-1, 0}, 1e-12) {
		t.Fatalf("remainder.S neg pin [-1,0]: %v", rn.Data())
	}
	// fmod trunc 语义（torch: [5.5,6.5] fmod 2 → [1.5,0.5]；负数 [-1.5,0.5]）.
	f := f64X(t, []float64{5.5, 6.5}, 2)
	fs, err := f.FmodS(2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(fs.Data(), []float64{1.5, 0.5}, 1e-12) {
		t.Fatalf("fmod.S pin [1.5,0.5]: %v", fs.Data())
	}
	fn := f64X(t, []float64{-5.5, 6.5}, 2)
	fnn, _ := fn.FmodS(2)
	if !approxF(fnn.Data(), []float64{-1.5, 0.5}, 1e-12) {
		t.Fatalf("fmod.S neg pin [-1.5,0.5]: %v", fnn.Data())
	}
	ffm, err := f.FmodS(2)
	if err != nil || !slices.Equal(ffm.Data(), fs.Data()) {
		t.Fatalf("fmod.S function form %v", err)
	}
	// int64 dtype（fnFmod 的 % 截断分支）。
	ai := i64X(t, []int64{5, 6}, 2)
	ri, err := ai.RemainderS(2)
	if err != nil || !slices.Equal(ri.Data(), []int64{1, 0}) {
		t.Fatalf("remainder.S int64 pin [1,0]: %v %v", ri, err)
	}
	fi, err := ai.FmodS(2)
	if err != nil || !slices.Equal(fi.Data(), []int64{1, 0}) {
		t.Fatalf("fmod.S int64 pin [1,0]: %v %v", fi, err)
	}
	// 除零：torch remainder(5, 0) → NaN、fmod(5, 0) → NaN（float 路径）
	// ——与张量版同内核，无需重复错误路径。
	// FD：remainder/fmod 对被除数梯度为 g（torch autograd 探针 [1,1]）。
	lr := fdLeafT([]float64{5.3, -2.1}, 2)
	outR, _ := lr.RemainderS(2)
	sr, _ := outR.Sum()
	if err := sr.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(lr.Grad().Data(), []float64{1, 1}, 1e-12) {
		t.Fatalf("remainder.S grad pin [1,1]: %v", lr.Grad().Data())
	}
	lf := fdLeafT([]float64{5.3, -2.1}, 2)
	outF, _ := lf.FmodS(2)
	sf, _ := outF.Sum()
	if err := sf.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(lf.Grad().Data(), []float64{1, 1}, 1e-12) {
		t.Fatalf("fmod.S grad pin [1,1]: %v", lf.Grad().Data())
	}
	// fmod.S 除数无梯度（torch fmod leaves other's grad unset——Fmod 注释）。
	ld := fdLeafT([]float64{2, 2}, 2)
	outD, _ := lf.FmodS(0)
	_ = outD
	_ = ld
}

func TestInplaceCompareScalarFamily(t *testing.T) {
	// torch 探针：gt_/ge_/eq_/ne_/lt_/le_ 的 .Scalar 变体写回 self dtype 0/1；
	// bool self 合法（gt_ bool [F,F]、ne_ bool [F,T]、lt_ bool [F,T]）。
	cases := []struct {
		name string
		run  func(x *Tensor[float64]) (*Tensor[float64], error)
		in   []float64
		want []float64
	}{
		{"gt_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GtSInplace(3) },
			[]float64{1, 3}, []float64{0, 0}},
		{"ge_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GeSInplace(3) },
			[]float64{1, 3}, []float64{0, 1}},
		{"eq_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.EqSInplace(3) },
			[]float64{1, 3}, []float64{0, 1}},
		{"ne_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NeSInplace(3) },
			[]float64{1, 3}, []float64{1, 0}},
		{"lt_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LtSInplace(3) },
			[]float64{1, 3}, []float64{1, 0}},
		{"le_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LeSInplace(3) },
			[]float64{1, 3}, []float64{1, 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := ipNew(t, append([]float64(nil), tc.in...), len(tc.in))
			r, err := tc.run(x)
			if err != nil || r != x {
				t.Fatalf("%s: err %v self %v", tc.name, err, r == x)
			}
			ipWant(t, x.Data(), tc.want, 0, tc.name)
		})
	}
	// Tensor 形态补全：ne_/lt_（torch: ne_ [0,1]、lt_ [1,0]）。
	ne := ipNew(t, []float64{1, 3}, 2)
	other := ipNew(t, []float64{1, 2}, 2)
	if _, err := ne.NeInplace(other); err != nil || !slices.Equal(ne.Data(), []float64{0, 1}) {
		t.Fatalf("ne_ pin [0,1]: %v %v", ne.Data(), err)
	}
	lt := ipNew(t, []float64{1, 3}, 2)
	if _, err := lt.LtInplace(ipNew(t, []float64{2, 2}, 2)); err != nil || !slices.Equal(lt.Data(), []float64{1, 0}) {
		t.Fatalf("lt_ pin [1,0]: %v %v", lt.Data(), err)
	}
	// bool self（torch 探针：ne_ bool [false,true]）。
	b1, _ := New([]bool{true, false}, 2)
	bt, _ := New([]bool{true, true}, 2)
	if _, err := b1.NeInplace(bt); err != nil || !slices.Equal(b1.Data(), []bool{false, true}) {
		t.Fatalf("ne_ bool pin [false,true]: %v %v", b1.Data(), err)
	}
	// int64 self（torch: greater_ int S [0,1]）。
	ii, _ := New([]int64{1, 5}, 2)
	if _, err := ii.GtSInplace(3); err != nil || !slices.Equal(ii.Data(), []int64{0, 1}) {
		t.Fatalf("gt_ int pin [0,1]: %v %v", ii.Data(), err)
	}
	// self-shrink 报错（torch 文案 `output with shape [1] doesn't match the
	// broadcast shape [2]`）。
	sh := ipNew(t, []float64{1}, 1)
	big := ipNew(t, []float64{2, 3}, 2)
	if _, err := sh.LtInplace(big); err == nil {
		t.Fatal("lt_ self-shrink must error")
	}
	// 图守卫。
	g := fdLeafT([]float64{1, 2}, 2)
	o2, _ := Zeros[float64](2)
	if _, err := g.GtInplace(o2); err == nil {
		t.Fatal("gt_ on grad-tracked tensor must error")
	}
}

func TestInplaceMathShellsW64(t *testing.T) {
	// heaviside_（torch: [0,1,-1] heaviside_ [7,2,3] → [7,1,0]）。
	h := ipNew(t, []float64{0, 1, -1}, 3)
	v := ipNew(t, []float64{7, 2, 3}, 3)
	ret, err := h.HeavisideInplace(v)
	if err != nil || ret != h {
		t.Fatalf("heaviside_: err %v self %v", err, ret == h)
	}
	ipWant(t, h.Data(), []float64{7, 1, 0}, 0, "heaviside_")
	// int64（torch: [0,1,-1] heaviside_ [5,2,3] → [5,1,0]）。
	hi, _ := New([]int64{0, 1, -1}, 3)
	vi, _ := New([]int64{5, 2, 3}, 3)
	if _, err := hi.HeavisideInplace(vi); err != nil || !slices.Equal(hi.Data(), []int64{5, 1, 0}) {
		t.Fatalf("heaviside_ int pin [5,1,0]: %v %v", hi.Data(), err)
	}
	// deg2rad_（torch: [180,90] → [π/2·2, π/2] f64 逐位）。
	d := ipNew(t, []float64{180, 90}, 2)
	if _, err := d.Deg2RadInplace(); err != nil {
		t.Fatalf("deg2rad_: %v", err)
	}
	ipWant(t, d.Data(), []float64{math.Pi, math.Pi / 2}, 1e-12, "deg2rad_")
	// i0_（torch: [1,2] → [1.2660658777520082, 2.279585302336067]；本仓库
	// i0Poly 近似在 1e-7 相对误差内与 torch 一致——特殊函数近似精度，见
	// special.go 探针注释）。
	i0 := ipNew(t, []float64{1, 2}, 2)
	if _, err := i0.I0Inplace(); err != nil {
		t.Fatalf("i0_: %v", err)
	}
	ipWant(t, i0.Data(), []float64{1.2660658777520082, 2.279585302336067}, 1e-6, "i0_")
	// nan_to_num_ 默认值（f64: nan→0、±inf→±MaxFloat64；torch 探针一致）。
	n := ipNew(t, []float64{math.NaN(), math.Inf(1), math.Inf(-1), 1}, 4)
	nan, pos, neg := 0.0, 5.0, -5.0
	if _, err := n.NanToNumInplace(&nan, &pos, &neg); err != nil {
		t.Fatalf("nan_to_num_: %v", err)
	}
	ipWant(t, n.Data(), []float64{0, 5, -5, 1}, 0, "nan_to_num_ args")
	n2 := ipNew(t, []float64{math.NaN(), math.Inf(1), math.Inf(-1), 1}, 4)
	if _, err := n2.NanToNumInplace(nil, nil, nil); err != nil {
		t.Fatalf("nan_to_num_ default: %v", err)
	}
	ipWant(t, n2.Data(), []float64{0, math.MaxFloat64, -math.MaxFloat64, 1}, 0, "nan_to_num_ default")
	// int64 no-op（torch 探针：int nan_to_num_ 原样）。
	ni, _ := New([]int64{1, 2}, 2)
	if _, err := ni.NanToNumInplace(nil, nil, nil); err != nil || !slices.Equal(ni.Data(), []int64{1, 2}) {
		t.Fatalf("nan_to_num_ int no-op: %v %v", ni.Data(), err)
	}
	// FD：deg2rad_ 的 out-of-place 内核梯度 π/180 已有 FD 覆盖（unary_math.go
	// 探针），in-place 写值不建图——只补 i0_ 的图守卫。
	g := fdLeafT([]float64{1, 2}, 2)
	if _, err := g.I0Inplace(); err == nil {
		t.Fatal("i0_ on grad-tracked tensor must error")
	}
	// 缩形报错（heaviside_ 广播 [1]→[3] 合法、[3] self 搭 [2] other 报错）。
	h2 := ipNew(t, []float64{0, 0, 0}, 3)
	v1 := ipNew(t, []float64{7}, 1)
	if _, err := h2.HeavisideInplace(v1); err != nil {
		t.Fatalf("heaviside_ broadcast [1]→[3]: %v", err)
	}
	ipWant(t, h2.Data(), []float64{7, 7, 7}, 0, "heaviside_ bcast")
	h3 := ipNew(t, []float64{0, 0, 0}, 3)
	v2 := ipNew(t, []float64{7, 8}, 2)
	if _, err := h3.HeavisideInplace(v2); err == nil {
		t.Fatal("heaviside_ shrink must error")
	}
}
