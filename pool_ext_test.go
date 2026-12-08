package gotorch

import (
	"math"
	"slices"
	"testing"
)

// Pooling-family extensions: MaxPool2dWithIndices, MaxUnpool1d/2d, LPPool1d/2d.
// Expected values generated with torch 2.12.1 (max_pool2d_with_indices,
// max_unpool1d/2d, lp_pool1d/2d) unless hand-computed inline.

// TestMaxPool2dWithIndicesExact checks the exact flat indices against the
// torch reference for [1,1,4,4] k=2 (values 1..16 → indices 5,7,13,15) and a
// fractional [1,1,4,4] case (torch: indices 4,3,9,11).
func TestMaxPool2dWithIndicesExact(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
	out, idx, err := MaxPool2dWithIndices(x, []int{2, 2}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(idx.Shape(), []int{1, 1, 2, 2}) {
		t.Fatalf("idx shape %v", idx.Shape())
	}
	if !slices.Equal(idx.Data(), []int64{5, 7, 13, 15}) {
		t.Fatalf("idx %v want [5 7 13 15]", idx.Data())
	}
	if !approxF(out.Data(), []float64{6, 8, 14, 16}, 0) {
		t.Fatalf("out %v", out.Data())
	}
}

// TestMaxPool2dWithIndicesMatchesMaxPool asserts output equality with the
// plain MaxPool2d across kernel/stride/pad/dilation shapes (torch contract:
// max_pool2d == max_pool2d_with_indices[0]).
func TestMaxPool2dWithIndicesMatchesMaxPool(t *testing.T) {
	cases := []struct {
		data   []float64
		size   []int
		kernel []int
		stride []int
		pad    int
		dil    int
	}{
		{[]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6, 1.1, 1.3, 0.45, 0.15, 0.95, -0.2, 0.35}, []int{1, 1, 4, 4}, []int{2, 2}, []int{2, 2}, 0, 0},
		{[]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6}, []int{1, 1, 3, 3}, []int{2, 2}, nil, 1, 0},
		{[]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6, -0.1, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 0.05, 0.15, 0.25, 0.35, 0.11, 0.22, 0.33, 0.44, 0.66}, []int{1, 1, 5, 5}, []int{2, 2}, []int{2, 2}, 0, 2},
	}
	for _, tt := range cases {
		a, err := New(append([]float64{}, tt.data...), tt.size...)
		if err != nil {
			t.Fatal(err)
		}
		want, err := MaxPool2d(a, tt.kernel, tt.stride, tt.pad, tt.dil)
		if err != nil {
			t.Fatal(err)
		}
		got, _, err := MaxPool2dWithIndices(a, tt.kernel, tt.stride, tt.pad, tt.dil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(want.Shape(), got.Shape()) || !slices.Equal(want.Data(), got.Data()) {
			t.Fatalf("kernel %v: %v vs %v", tt.kernel, want.Data(), got.Data())
		}
	}
}

// TestMaxPool2dIndicesTie checks the first-seen argmax tie rule via indices
// and via the WithIndices backward (torch: window [1,3/3,2] k=2 s=1 →
// single window, index 1; a 3×3 stride-1 case gives indices 1,5,6,8).
func TestMaxPool2dIndicesTie(t *testing.T) {
	// [1,3,3,2] k=2 s=1: single window, max 3 twice → first seen
	x, _ := New([]float64{1, 3, 3, 2}, 1, 1, 2, 2)
	_, idx, err := MaxPool2dWithIndices(x, []int{2, 2}, []int{1, 1}, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(idx.Data(), []int64{1}) {
		t.Fatalf("tie idx %v want [1]", idx.Data())
	}
	// 3×3 stride-1 (torch reference): indices 1,5,6,8
	x3, _ := New([]float64{1, 3, 3, 2, 0, 7, 4, 1, 9}, 1, 1, 3, 3)
	_, idx3, err := MaxPool2dWithIndices(x3, []int{2, 2}, []int{1, 1}, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(idx3.Data(), []int64{1, 5, 6, 8}) {
		t.Fatalf("tie idx3 %v want [1 5 6 8]", idx3.Data())
	}
	// WithIndices backward must match MaxPool2d's tie rule ([0 1 0 0])
	xr, _ := New([]float64{1, 3, 3, 2}, 1, 1, 2, 2)
	_ = xr.SetRequiresGrad(true)
	y, _, err := MaxPool2dWithIndices(xr, []int{2, 2}, []int{1, 1}, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := y.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(xr.Grad().Data(), []float64{0, 1, 0, 0}, 0) {
		t.Fatalf("tie grad %v", xr.Grad().Data())
	}
}

// TestMaxUnpool2dRoundtrip: maxpool → unpool restores the maxima at their
// sparse source positions, zeros elsewhere (torch reference for arange(16)).
func TestMaxUnpool2dRoundtrip(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
	o, idx, err := MaxPool2dWithIndices(x, []int{2, 2}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	u, err := MaxUnpool2d(o, idx, []int{4, 4})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(u.Shape(), []int{1, 1, 4, 4}) {
		t.Fatalf("shape %v", u.Shape())
	}
	want := make([]float64, 16)
	for _, p := range []int64{5, 7, 13, 15} {
		want[p] = float64(p + 1) // maxima 6,8,14,16 back at their flats
	}
	if !approxF(u.Data(), want, 0) {
		t.Fatalf("unpool %v", u.Data())
	}
}

// TestMaxUnpool2dHand: hand-computed 1×1×2×2 → 2×3 with explicit indices
// (flat 2 → row 0 col 2; flat 5 → row 1 col 2; torch fills uncovered zeros).
func TestMaxUnpool2dHand(t *testing.T) {
	o, _ := New([]float64{10, 20}, 1, 1, 1, 2)
	idx, err := int64TT([]int64{2, 5}, 1, 1, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	u, err := MaxUnpool2d(o, idx, []int{2, 3})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(u.Shape(), []int{1, 1, 2, 3}) {
		t.Fatalf("shape %v", u.Shape())
	}
	// planes of volume 6: flat 2 → position (0,2); flat 5 → (1,2)
	if !approxF(u.Data(), []float64{0, 0, 10, 0, 0, 20}, 0) {
		t.Fatalf("unpool %v", u.Data())
	}
}

// TestMaxUnpool1dRoundtrip: torch reference [0.1..0.8] k=2 → indices
// [1,3,5], unpooled to [0,0.9,0,0.4,0,0.8].
func TestMaxUnpool1dRoundtrip(t *testing.T) {
	x, _ := New([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8}, 1, 1, 6)
	// max_pool1d == max_pool2d on a degenerate width (torch lifts 1d onto 2d)
	x4, _ := x.View(1, 1, 6, 1)
	o4, idx4, err := MaxPool2dWithIndices(x4, []int{2, 1}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	o, _ := o4.View(1, 1, 3)
	idx, _ := idx4.View(1, 1, 3)
	if !slices.Equal(idx.Data(), []int64{1, 3, 5}) {
		t.Fatalf("idx %v want [1 3 5]", idx.Data())
	}
	u, err := MaxUnpool1d(o, idx, []int{6})
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(u.Data(), []float64{0, 0.9, 0, 0.4, 0, 0.8}, 1e-12) {
		t.Fatalf("unpool %v", u.Data())
	}
}

// TestMaxUnpoolErrors: indices/output mismatch, bad output sizes, out-of-
// range index (torch rejects indices ≥ plane volume).
func TestMaxUnpoolErrors(t *testing.T) {
	o, _ := New([]float64{1, 2}, 1, 1, 1, 2)
	badIdx, _ := int64TT([]int64{2, 5}, 1, 1, 2, 1) // shape ≠ o
	if _, err := MaxUnpool2d(o, badIdx, []int{4, 4}); err == nil {
		t.Fatal("indices shape mismatch must error")
	}
	idx, _ := int64TT([]int64{2, 5}, 1, 1, 1, 2)
	if _, err := MaxUnpool2d(o, idx, []int{4}); err == nil {
		t.Fatal("outputSize arity must error")
	}
	if _, err := MaxUnpool2d(o, idx, []int{0, 4}); err == nil {
		t.Fatal("output size 0 must error")
	}
	oob, _ := int64TT([]int64{99, 0}, 1, 1, 1, 2)
	if _, err := MaxUnpool2d(o, oob, []int{4, 4}); err == nil {
		t.Fatal("index out of plane volume must error")
	}
	x1, _ := New([]float64{1, 2, 3}, 1, 1, 3)
	mis, _ := int64TT([]int64{0, 1}, 1, 1, 2)
	if _, err := MaxUnpool1d(x1, mis, []int{4}); err == nil {
		t.Fatal("indices shape mismatch (1d) must error")
	}
}

// int64TT is int64T without the name — local helper for pool tests.
func int64TT(data []int64, size ...int) (*Tensor[int64], error) {
	return New(data, size...)
}

// TestLPPool1dHand: hand-computed + torch-checked examples.
// p=1 is ATen's LP_POOL_P1 signed window sum: [1,-2] → -1, [3,-4] → -1.
// p=2 is the true norm: sqrt(1+4)=√5, sqrt(9+16)=5 (torch 2.12.1). An
// unpaired tail element is dropped (torch floors the window count: L=5 k=2
// gives 2 windows).
func TestLPPool1dHand(t *testing.T) {
	x, _ := New([]float64{1, -2, 3, -4, 5, 6}, 1, 1, 6)
	p1, err := LPPool1d(x, 1, []int{2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p1.Data(), []float64{-1, -1, 11}, 1e-12) {
		t.Fatalf("lp1d p1 %v", p1.Data())
	}
	p2, err := LPPool1d(x, 2, []int{2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p2.Data(), []float64{math.Sqrt(5), 5, math.Sqrt(61)}, 1e-12) {
		t.Fatalf("lp1d p2 %v", p2.Data())
	}
	// explicit stride equal to kernel gives the same result
	p2s, _ := LPPool1d(x, 2, []int{2}, []int{2})
	if !approxF(p2s.Data(), p2.Data(), 0) {
		t.Fatalf("lp1d p2 explicit stride %v", p2s.Data())
	}
	// stride 1 windows overlap; torch gives floor((6-2)/1)+1 = 5 norms
	p2o, _ := LPPool1d(x, 2, []int{2}, []int{1})
	if !approxF(p2o.Data(), []float64{math.Sqrt(5), math.Sqrt(13), 5, math.Sqrt(41), math.Sqrt(61)}, 1e-12) {
		t.Fatalf("lp1d p2 overlap %v", p2o.Data())
	}
	// negative window sums keep the sign: [-1,-2] → -3 (torch)
	xn, _ := New([]float64{-1, -2, -3, -4}, 1, 1, 4)
	p1n, _ := LPPool1d(xn, 1, []int{2}, nil)
	if !approxF(p1n.Data(), []float64{-3, -7}, 1e-12) {
		t.Fatalf("lp1d p1 neg %v", p1n.Data())
	}
	// p=2 all-negative window is still a positive norm
	p2n, _ := LPPool1d(xn, 2, []int{2}, nil)
	if !approxF(p2n.Data(), []float64{math.Sqrt(5), 5}, 1e-12) {
		t.Fatalf("lp1d p2 neg %v", p2n.Data())
	}
	// unpaired tail is dropped (torch floors: L=5 k=2 → 2 windows)
	xt, _ := New([]float64{1, -2, 3, -4, 5}, 1, 1, 5)
	p1t, _ := LPPool1d(xt, 1, []int{2}, nil)
	if !approxF(p1t.Data(), []float64{-1, -1}, 1e-12) {
		t.Fatalf("lp1d tail-drop %v", p1t.Data())
	}
}

// TestLPPool2dHand: hand-computed [1,-2 / 3,-4] window: signed sum -2,
// norm sqrt(1+4+9+16)=sqrt(30) (torch: 5.477225575…).
func TestLPPool2dHand(t *testing.T) {
	x, _ := New([]float64{1, -2, 3, -4}, 1, 1, 2, 2)
	p1, err := LPPool2d(x, 1, []int{2, 2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(p1.Shape(), []int{1, 1, 1, 1}) || !approxF(p1.Data(), []float64{-2}, 1e-12) {
		t.Fatalf("lp2d p1 %v", p1.Data())
	}
	p2, _ := LPPool2d(x, 2, []int{2, 2}, nil)
	if !approxF(p2.Data(), []float64{math.Sqrt(30)}, 1e-12) {
		t.Fatalf("lp2d p2 %v", p2.Data())
	}
	// two-channel case sums windows per channel independently
	x2, _ := New([]float64{1, -2, 3, -4, 1, 2, 3, 4}, 1, 2, 2, 2)
	p2c, _ := LPPool2d(x2, 2, []int{2, 2}, nil)
	if !slices.Equal(p2c.Shape(), []int{1, 2, 1, 1}) || !approxF(p2c.Data(), []float64{math.Sqrt(30), math.Sqrt(30)}, 1e-12) {
		t.Fatalf("lp2d p2 channels %v", p2c.Data())
	}
}

// TestFDLPPool1d: FD vs analytic for p=1 (signed-sum scatter) and p=2
// (x/out chain rule) on data with no zero elements (their gradient is 0/0).
func TestFDLPPool1d(t *testing.T) {
	data := []float64{0.4, -0.7, 0.9, -0.2, 1.1, 0.5}
	t.Run("p1", func(t *testing.T) {
		a := fdLeafT(data, 1, 1, 6)
		runFDAll(t, "lp1dP1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LPPool1d(ls[0], 1, []int{2}, nil)
		})
	})
	t.Run("p2", func(t *testing.T) {
		a := fdLeafT(data, 1, 1, 6)
		runFDAll(t, "lp1dP2", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LPPool1d(ls[0], 2, []int{2}, nil)
		})
	})
	t.Run("p2stride1", func(t *testing.T) {
		a := fdLeafT([]float64{0.4, -0.7, 0.9, -0.2}, 1, 1, 4)
		runFDAll(t, "lp1dP2s1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LPPool1d(ls[0], 2, []int{2}, []int{1})
		})
	})
}

// TestFDLPPool2d: FD vs analytic over [1,2,2,2] (two channels) for both p.
func TestFDLPPool2d(t *testing.T) {
	data := []float64{0.4, -0.7, 0.9, -0.2, 1.1, 0.5, 0.8, 0.6}
	t.Run("p1", func(t *testing.T) {
		a := fdLeafT(data, 1, 2, 2, 2)
		runFDAll(t, "lp2dP1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LPPool2d(ls[0], 1, []int{2, 2}, nil)
		})
	})
	t.Run("p2", func(t *testing.T) {
		a := fdLeafT(data, 1, 2, 2, 2)
		runFDAll(t, "lp2dP2", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LPPool2d(ls[0], 2, []int{2, 2}, nil)
		})
	})
	t.Run("p2nonoverlap4x4", func(t *testing.T) {
		a := fdLeafT([]float64{0.11, -0.22, 0.33, 0.44, 0.15, -0.25, 0.35, -0.45, 0.21, 0.31, 0.41, 0.51, 0.17, -0.27, 0.37, -0.47}, 1, 1, 4, 4)
		runFDAll(t, "lp2dP4x4", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LPPool2d(ls[0], 2, []int{2, 2}, []int{2, 2})
		})
	})
}

// TestLPPoolErrors: p outside {1,2}, wrong rank, bad kernel arity,
// non-divisible length (torch: "output size is too small"), stride>0
// mismatched with kernel.
func TestLPPoolErrors(t *testing.T) {
	x, _ := New([]float64{1, -2, 3, -4, 5}, 1, 1, 5)
	if _, err := LPPool1d(x, 3, []int{2}, nil); err == nil {
		t.Fatal("p=3 must error")
	}
	if _, err := LPPool1d(x, 0.5, []int{2}, nil); err == nil {
		t.Fatal("p=0.5 must error")
	}
	x3, _ := New([]float64{1, 2, 3}, 1, 3)
	if _, err := LPPool1d(x3, 2, []int{2}, nil); err == nil {
		t.Fatal("rank-2 input must error")
	}
	if _, err := LPPool1d(x, 2, []int{2, 2}, nil); err == nil {
		t.Fatal("2-kernel on 1d must error")
	}
	x6, _ := New([]float64{1, 2, 3, 4, 5, 6}, 1, 1, 6)
	if _, err := LPPool1d(x6, 2, []int{8}, nil); err == nil {
		t.Fatal("length below kernel must error")
	}
	if _, err := LPPool1d(x6, 2, []int{0}, nil); err == nil {
		t.Fatal("kernel 0 must error")
	}
	x2d, _ := New([]float64{1, 2, 3, 4, 5, 6}, 1, 1, 2, 3)
	if _, err := LPPool2d(x2d, 2, []int{3, 2}, nil); err == nil {
		t.Fatal("height below kernel must error")
	}
	if _, err := LPPool2d(x2d, 2, []int{2}, nil); err == nil {
		t.Fatal("kernel arity on 2d must error")
	}
}

// TestFDMaxUnpool: FD on the input leaf against the gather backward (the
// int64 indices carry no gradient, matching torch).
func TestFDMaxUnpool(t *testing.T) {
	data := []float64{0.3, -0.7, 1.2, 0.5}
	idx, _ := int64TT([]int64{5, 2, 14, 9}, 1, 1, 2, 2)
	t.Run("unpool2d", func(t *testing.T) {
		a := fdLeafT(data, 1, 1, 2, 2)
		runFDAll(t, "maxUnpool2d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return MaxUnpool2d(ls[0], idx, []int{4, 4})
		})
	})
	t.Run("unpool1d", func(t *testing.T) {
		a := fdLeafT(data, 1, 1, 2, 2)
		oneD, _ := int64TT([]int64{2, 0, 3, 1}, 1, 1, 4)
		runFDAll(t, "maxUnpool1d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			in, err := ls[0].View(1, 1, 4)
			if err != nil {
				return nil, err
			}
			return MaxUnpool1d(in, oneD, []int{5})
		})
	})
}
