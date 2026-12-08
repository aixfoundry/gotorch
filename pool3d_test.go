package gotorch

import (
	"slices"
	"testing"
)

// Pool3d family: MaxPool3d(+WithIndices), AvgPool3d, AdaptiveMax/AvgPool3d,
// MaxUnpool3d. Expected values generated with torch 2.12.1
// (max_pool3d_with_indices / avg_pool3d / adaptive_*_pool3d / max_unpool3d)
// unless hand-computed inline.

// TestMaxPool3dForward: [1,1,2,3,4] k=2 s=2 → torch output [18,20],
// indices [17,19] (flat within each [1,1] plane of volume 24).
func TestMaxPool3dForward(t *testing.T) {
	x, _ := New(arange64(24), 1, 1, 2, 3, 4)
	y, err := MaxPool3d(x, []int{2, 2, 2}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Shape(), []int{1, 1, 1, 1, 2}) {
		t.Fatalf("shape %v", y.Shape())
	}
	if !approxF(y.Data(), []float64{18, 20}, 0) {
		t.Fatalf("maxpool3d %v want [18 20]", y.Data())
	}
	out, idx, err := MaxPool3dWithIndices(x, []int{2, 2, 2}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(idx.Data(), []int64{17, 19}) {
		t.Fatalf("idx %v want [17 19]", idx.Data())
	}
	if !slices.Equal(out.Data(), y.Data()) {
		t.Fatalf("WithIndices out %v vs %v", out.Data(), y.Data())
	}
}

// TestMaxPool3dTie: [1,1,2,3,4] k=2 s=1 (torch 2.12.1): outputs
// [7,7,7,9,7,7], indices [5,5,19,8,5,19]; backward gradient scatters to
// first-seen argmax: [0,0,0,0,0,3,0,0,1,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0].
func TestMaxPool3dTie(t *testing.T) {
	data := []float64{
		1, 3, 3, 2, 0, 7, 4, 1, 9, 2, 5, 3,
		4, 1, 0, 2, 5, 3, 2, 7, 1, 0, 6, 4,
	}
	x, _ := New(data, 1, 1, 2, 3, 4)
	out, idx, err := MaxPool3dWithIndices(x, []int{2, 2, 2}, []int{1, 1, 1}, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{7, 7, 7, 9, 7, 7}, 0) {
		t.Fatalf("tie out %v", out.Data())
	}
	if !slices.Equal(idx.Data(), []int64{5, 5, 19, 8, 5, 19}) {
		t.Fatalf("tie idx %v want [5 5 19 8 5 19]", idx.Data())
	}
	// gradient comparison against torch (scatter semantics, 1 torch case)
	xr, _ := New(append([]float64{}, data...), 1, 1, 2, 3, 4)
	_ = xr.SetRequiresGrad(true)
	yr, err := MaxPool3d(xr, []int{2, 2, 2}, []int{1, 1, 1}, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	seed, err := Ones[float64](yr.Shape()...)
	if err != nil {
		t.Fatal(err)
	}
	if err := yr.Backward(seed); err != nil {
		t.Fatal(err)
	}
	wantGrad := []float64{
		0, 0, 0, 0, 0, 3, 0, 0, 1, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0,
	}
	if !approxF(xr.Grad().Data(), wantGrad, 0) {
		t.Fatalf("tie grad %v want %v", xr.Grad().Data(), wantGrad)
	}
}

// TestMaxPool3dDilatedPad: [1,1,4,4,4] k=2 s=2 p=1 d=2 random case pinned
// from torch 2.12.1 (max_pool3d_with_indices with dilation).
func TestMaxPool3dDilatedPad(t *testing.T) {
	in := []float64{
		0.27837984592949944, -1.8736145168964604, 1.4606952818041987, -0.5314479952161992,
		-0.28024234096141765, -0.5534924027429814, 0.5078845851492793, 0.5386378298124714,
		-0.5913690382419431, 0.9057075227226032, -0.3051154259138935, -1.37945639932977,
		-1.281460555263959, 0.17256580880845557, 0.3564301565256936, 0.06826324999477691,
		-1.0130325541351906, 0.370698928077673, -1.1724706208069549, 0.6726287869593468,
		0.9870015081316169, -1.3279542705962208, -1.1830647945389863, -1.1383773971753897,
		-2.232207461237395, -0.1575255824915153, -1.9191085694380012, -0.7641882705016972,
		0.12274320442767346, -1.3252201500281082, -1.315632657951852, -1.818836161403737,
		-0.5250727101814263, -0.025259027797873458, -0.6781695542462807, 1.554078005592025,
		0.9714646586084271, -0.8743988011012553, 0.5455021697316776, -0.028432399278394815,
		0.24781163032368184, -0.23341741641037073, 0.450397129703888, 0.6733398383614413,
		1.2293277437921089, 0.22459959617826433, 0.5600763981546125, 0.45917573840835546,
		-0.800775127315468, 1.1837519326652133, -0.4355211639847646, 0.8711984566595141,
		-1.3268053949606087, -0.8878864640205081, 1.303075524258542, 1.5525859959853427,
		0.19945376945259743, 0.6745317003629232, 1.2928132677245552, -0.08548944108134235,
		-0.9576549410834947, -0.5531905433173872, -1.3426107597960522, 0.8647285545979032,
	}
	x, _ := New(in, 1, 1, 4, 4, 4)
	out, idx, err := MaxPool3dWithIndices(x, []int{2, 2, 2}, []int{2, 2, 2}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	// torch 2.12.1: torch.randn(1,1,4,4,4) seed 11
	wantOut := []float64{
		-1.3279542705962208, -1.1383773971753897, -1.3252201500281082, -1.1383773971753897,
		-0.8878864640205081, 1.5525859959853427, -0.5531905433173872, 1.5525859959853427,
	}
	wantIdx := []int64{21, 23, 29, 23, 53, 55, 61, 55}
	if !approxF(out.Data(), wantOut, 1e-12) {
		t.Fatalf("dil out %v", out.Data())
	}
	if !slices.Equal(idx.Data(), wantIdx) {
		t.Fatalf("dil idx %v want %v", idx.Data(), wantIdx)
	}
}

// TestAvgPool3dForward: countIncludePad semantics on [1,1,2,2,2] k=2 s=1
// p=1 (torch 2.12.1 reference) and a random 2-output case.
func TestAvgPool3dForward(t *testing.T) {
	x, _ := New(arange64(8), 1, 1, 2, 2, 2)
	inc, err := AvgPool3d(x, []int{2, 2, 2}, []int{1, 1, 1}, 1, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	wantInc := []float64{
		0.125, 0.375, 0.25, 0.5, 1.25, 0.75, 0.375, 0.875, 0.5, 0.75,
		1.75, 1.0, 2.0, 4.5, 2.5, 1.25, 2.75, 1.5, 0.625, 1.375, 0.75,
		1.5, 3.25, 1.75, 0.875, 1.875, 1.0,
	}
	if !approxF(inc.Data(), wantInc, 1e-12) {
		t.Fatalf("avg3d inc %v", inc.Data())
	}
	exc, _ := AvgPool3d(x, []int{2, 2, 2}, []int{1, 1, 1}, 1, 0, false)
	wantExc := []float64{
		1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0, 3.0, 3.5, 4.0,
		4.0, 4.5, 5.0, 5.0, 5.5, 6.0, 5.0, 5.5, 6.0, 6.0, 6.5, 7.0, 7.0, 7.5, 8.0,
	}
	if !approxF(exc.Data(), wantExc, 1e-12) {
		t.Fatalf("avg3d exc %v", exc.Data())
	}
	// no-padding random case [1,2,3,3,3] k=2 s=2 → torch: [0.03771105555914665, -0.07378460962774479]
	rand := []float64{
		-0.21774879177876416, 0.1466771298110492, 0.6690811213485476, -0.5141241139283437, -1.5859705131070332, -0.7477303158580806,
		0.653905739227061, 0.9104898970780404, 0.1482982579868126, -0.8088912118682788, 1.5865660172970877, -0.34676114240658795,
		0.5483733310758553, 1.1468065969716013, -0.1245583850711936, 0.554316113203163, -0.46070629578338546, 1.063885293948422,
		-2.2236365609620106, -0.47243610013370785, -1.3464356890265727, -0.2841692588173489, 0.16794475101412973, 0.7580573286215819,
		0.1784727914792875, 0.6258713209428672, 1.0037937230788416, -0.2213963739970204, -0.5840098795893389, -1.224985367308154,
		-0.269718737037564, 0.20366863384122577, -0.0871839957470314, -0.3488669375968167, -0.41901521525315555, -1.6648519629799432,
		-0.34917416934454526, -0.7748311465519169, 0.981056694845131, 1.4228148314560078, -0.017630035798806558, -0.4991425863506597,
		0.9396067903411125, 1.0793294129347062, 0.2923728589007159, 0.07749840486310851, 0.06211835025721126, 0.8037234985203803,
		0.9151048394238892, -0.7553793078667017, 0.06650606340237793, -0.004993541267433588, -0.44727117744441414, 0.9084438717044618,
	}
	xr, _ := New(rand, 1, 2, 3, 3, 3)
	ar, err := AvgPool3d(xr, []int{2, 2, 2}, []int{2, 2, 2}, 0, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ar.Data(), []float64{0.03771105555914665, -0.07378460962774479}, 1e-12) {
		t.Fatalf("avg3d rand %v", ar.Data())
	}
}

// TestAdaptivePool3d: torch 2.12.1 pinned values on [1,1,2,2,2] arange(8):
// avg (1,1,1) → [4.5]; avg (1,1,2) → [4,5]; max (1,2,2) → [5,6,7,8].
func TestAdaptivePool3d(t *testing.T) {
	x, _ := New(arange64(8), 1, 1, 2, 2, 2)
	avg, err := AdaptiveAvgPool3d(x, 1, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(avg.Data(), []float64{4.5}, 1e-12) {
		t.Fatalf("adaptive avg %v", avg.Data())
	}
	avg2, _ := AdaptiveAvgPool3d(x, 1, 1, 2)
	if !approxF(avg2.Data(), []float64{4, 5}, 1e-12) {
		t.Fatalf("adaptive avg112 %v", avg2.Data())
	}
	mx, _ := AdaptiveMaxPool3d(x, 1, 2, 2)
	if !approxF(mx.Data(), []float64{5, 6, 7, 8}, 1e-12) {
		t.Fatalf("adaptive max %v", mx.Data())
	}
	// non-divisible upsample path: [1,1,4,4,4] arange(64) → (2,3,3)
	x4, _ := New(arange64(64), 1, 1, 4, 4, 4)
	a4, err := AdaptiveAvgPool3d(x4, 2, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	want4 := []float64{
		11.5, 12.5, 13.5, 15.5, 16.5, 17.5, 19.5, 20.5, 21.5,
		43.5, 44.5, 45.5, 47.5, 48.5, 49.5, 51.5, 52.5, 53.5,
	}
	if !approxF(a4.Data(), want4, 1e-12) {
		t.Fatalf("adaptive avg 444->233 %v", a4.Data())
	}
}

// TestFDMaxPool3d: FD vs analytic on the stride/pad/dilated geometry (the
// scatter backward is anchored by the torch tie-grad case in TestMaxPool3dTie).
func TestFDMaxPool3d(t *testing.T) {
	data := []float64{
		0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6, 1.1, 1.3, 0.45,
		0.15, 0.95, -0.2, 0.35, 0.25, 0.65, 0.05, 0.75, 0.85, 0.55,
		0.05, 0.35, 0.45, 0.15, 0.95, 0.25, 0.35, 0.65, 0.85, 0.15,
	}
	t.Run("stride", func(t *testing.T) {
		a := fdLeafT(data, 1, 1, 2, 4, 4)
		runFDAll(t, "maxPool3dS", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return MaxPool3d(ls[0], []int{2, 2, 2}, []int{2, 2, 2}, 0, 0)
		})
	})
	t.Run("padDil", func(t *testing.T) {
		// values perturbed to be distinct so ±eps does not flip any argmax
		pd := []float64{
			0.11, 0.92, 0.31, 0.43, 0.23, 0.84, 0.72, 0.53, 0.67, 1.13, 1.34, 0.47,
			0.19, 0.97, -0.23, 0.37, 0.29, 0.61, 0.07, 0.73, 0.81, 0.59, 0.03, 0.31,
			0.47, 0.17, 0.93, 0.23, 0.37, 0.67, 0.89, 0.13,
		}
		a := fdLeafT(pd, 1, 1, 2, 4, 4)
		runFDAll(t, "maxPool3dPD", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return MaxPool3d(ls[0], []int{2, 2, 2}, []int{1, 1, 1}, 1, 2)
		})
	})
}

// TestFDAvgPool3d: FD vs analytic for include/exclude-pad and stride 2.
func TestFDAvgPool3d(t *testing.T) {
	data := []float64{
		0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5,
		0.6, 1.1, 1.3, 0.45, 0.15, 0.95, -0.2, 0.35,
	}
	leafFor := func() *Tensor[float64] { return fdLeafT(data, 1, 1, 2, 2, 4) }
	t.Run("includePad", func(t *testing.T) {
		runFDAll(t, "avg3dIncPad", []*Tensor[float64]{leafFor()}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AvgPool3d(ls[0], []int{2, 2, 2}, []int{1, 1, 1}, 1, 0, true)
		})
	})
	t.Run("excludePad", func(t *testing.T) {
		runFDAll(t, "avg3dExcPad", []*Tensor[float64]{leafFor()}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AvgPool3d(ls[0], []int{2, 2, 2}, []int{1, 1, 1}, 1, 0, false)
		})
	})
	t.Run("stride2", func(t *testing.T) {
		runFDAll(t, "avg3dS2", []*Tensor[float64]{leafFor()}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AvgPool3d(ls[0], []int{2, 2, 2}, []int{2, 2, 2}, 0, 0, true)
		})
	})
}

// TestFDAdaptivePool3d: FD vs analytic for adaptive max (scatter) and avg
// (spread) including the non-divisible 4→(2,3,3) geometry.
func TestFDAdaptivePool3d(t *testing.T) {
	t.Run("avg", func(t *testing.T) {
		a := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6, 1.1, 1.3, 0.45, 0.15, 0.95, -0.2, 0.35}, 1, 1, 2, 2, 4)
		runFDAll(t, "adaptiveAvg3d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AdaptiveAvgPool3d(ls[0], 1, 2, 2)
		})
	})
	t.Run("avgNonDivisible", func(t *testing.T) {
		data := make([]float64, 32)
		for i := range data {
			data[i] = 0.05*float64(i) - 0.7
		}
		a := fdLeafT(data, 1, 1, 2, 4, 4)
		runFDAll(t, "adaptiveAvg3dND", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AdaptiveAvgPool3d(ls[0], 1, 3, 3)
		})
	})
	t.Run("max", func(t *testing.T) {
		a := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6, 1.1, 1.3, 0.45, 0.15, 0.95, -0.2, 0.35}, 1, 1, 2, 2, 4)
		runFDAll(t, "adaptiveMax3d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AdaptiveMaxPool3d(ls[0], 1, 2, 2)
		})
	})
}

// TestMaxUnpool3dRoundtrip: maxpool → unpool restores the maxima at their
// sparse source positions (torch reference for arange(24) reshaped
// [1,1,2,3,4]: values 18/20 back at flats 17/19).
func TestMaxUnpool3dRoundtrip(t *testing.T) {
	x, _ := New(arange64(24), 1, 1, 2, 3, 4)
	o, idx, err := MaxPool3dWithIndices(x, []int{2, 2, 2}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	u, err := MaxUnpool3d(o, idx, []int{2, 3, 4})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(u.Shape(), []int{1, 1, 2, 3, 4}) {
		t.Fatalf("shape %v", u.Shape())
	}
	want := make([]float64, 24)
	for _, p := range []int64{17, 19} {
		want[p] = float64(p + 1)
	}
	if !approxF(u.Data(), want, 0) {
		t.Fatalf("unpool3d %v", u.Data())
	}
}

// TestMaxUnpool3dHand: hand-computed [1,1,1,1,2] → (1,2,3) with indices
// 2 and 5 (torch: value 10 lands at flat 2, 20 at flat 5; per-channel
// independence: same indices scatter into each [n,c] plane separately).
func TestMaxUnpool3dHand(t *testing.T) {
	o, _ := New([]float64{10, 20}, 1, 1, 1, 1, 2)
	idx, _ := int64TT([]int64{2, 5}, 1, 1, 1, 1, 2)
	u, err := MaxUnpool3d(o, idx, []int{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(u.Shape(), []int{1, 1, 1, 2, 3}) {
		t.Fatalf("shape %v", u.Shape())
	}
	if !approxF(u.Data(), []float64{0, 0, 10, 0, 0, 20}, 0) {
		t.Fatalf("unpool %v", u.Data())
	}
	// two channels, plane volume 8, per-plane indices (torch semantics)
	o2, _ := New([]float64{1, 2, 3, 4}, 1, 2, 1, 1, 2)
	idx2, _ := int64TT([]int64{0, 5, 2, 7}, 1, 2, 1, 1, 2)
	u2, err := MaxUnpool3d(o2, idx2, []int{2, 2, 2})
	if err != nil {
		t.Fatal(err)
	}
	// plane 0: 1@0, 2@5 → [1,0,0,0,0,2,0,0]; plane 1: 3@2, 4@7 → [0,0,3,0,0,0,0,4]
	want2 := []float64{1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4}
	if !approxF(u2.Data(), want2, 0) {
		t.Fatalf("unpool ch2 %v", u2.Data())
	}
}

// TestFDMaxUnpool3d: FD on the input leaf against the gather backward.
func TestFDMaxUnpool3d(t *testing.T) {
	data := []float64{0.3, -0.7, 1.2, 0.5}
	idx, _ := int64TT([]int64{5, 2, 22, 9}, 1, 1, 1, 1, 4)
	a := fdLeafT(data, 1, 1, 1, 1, 4)
	runFDAll(t, "maxUnpool3d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return MaxUnpool3d(ls[0], idx, []int{3, 3, 3})
	})
}

// TestPool3dErrors: rank, kernel arity, output size <1, padding too large,
// adaptive output <1, unpool indices/outputSize mismatch and out-of-range
// index (torch rejects indices ≥ plane volume).
func TestPool3dErrors(t *testing.T) {
	x, _ := New(arange64(8), 1, 1, 2, 2, 2)
	tiny, _ := New([]float64{1}, 1, 1, 1, 1, 1)
	if _, err := MaxPool3d(tiny, []int{2, 2, 2}, nil, 0, 0); err == nil {
		t.Fatal("max_pool3d output size <1 must error")
	}
	if _, err := AvgPool3d(tiny, []int{2, 2, 2}, nil, 0, 0, true); err == nil {
		t.Fatal("avg_pool3d output size <1 must error")
	}
	if _, err := MaxPool3d(tiny, []int{2, 2, 2}, nil, 2, 0); err == nil {
		t.Fatal("padding too large must error")
	}
	x3, _ := New(arange64(8), 2, 2, 2)
	if _, err := MaxPool3d(x3, []int{1, 1, 1}, nil, 0, 0); err == nil {
		t.Fatal("non-5D input must error")
	}
	if _, err := MaxPool3d(x, []int{2, 2}, nil, 0, 0); err == nil {
		t.Fatal("bad kernel length must error")
	}
	if _, err := MaxPool3d(x, []int{2, 2, 2}, []int{1, 1}, 0, 0); err == nil {
		t.Fatal("bad stride length must error")
	}
	if _, err := MaxPool3d(x, []int{2, 2, 2}, []int{0, 1, 1}, 0, 0); err == nil {
		t.Fatal("stride 0 must error")
	}
	if _, err := AdaptiveAvgPool3d(x3, 1, 1, 1); err == nil {
		t.Fatal("adaptive non-5D must error")
	}
	if _, err := AdaptiveMaxPool3d(x, 0, 1, 1); err == nil {
		t.Fatal("adaptive zero output must error")
	}
	if _, err := AdaptiveAvgPool3d(x, 1, 1, 0); err == nil {
		t.Fatal("adaptive zero output must error")
	}
	// unpool error paths
	o, _ := New([]float64{10, 20}, 1, 1, 1, 1, 2)
	badIdx, _ := int64TT([]int64{2, 5}, 1, 1, 1, 2) // shape ≠ o
	if _, err := MaxUnpool3d(o, badIdx, []int{1, 2, 3}); err == nil {
		t.Fatal("indices shape mismatch must error")
	}
	idx, _ := int64TT([]int64{2, 5}, 1, 1, 1, 1, 2)
	if _, err := MaxUnpool3d(o, idx, []int{1, 2}); err == nil {
		t.Fatal("outputSize arity must error")
	}
	if _, err := MaxUnpool3d(o, idx, []int{0, 2, 3}); err == nil {
		t.Fatal("output size 0 must error")
	}
	oob, _ := int64TT([]int64{99, 0}, 1, 1, 1, 1, 2)
	if _, err := MaxUnpool3d(o, oob, []int{1, 2, 3}); err == nil {
		t.Fatal("index out of plane volume must error")
	}
}

// arange64 is float64 1..n for pinned-tensor construction.
func arange64(n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = float64(i + 1)
	}
	return out
}
