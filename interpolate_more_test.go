package gotorch

import (
	"testing"
)

// TestUpsample1dPins: 1D nearest vs nearest-exact torch pins (torch 2.12.1
// F.interpolate / aten upsample_nearest1d / upsample_nearest_exact1d).
func TestUpsample1dPins(t *testing.T) {
	t.Run("nearest3to6", func(t *testing.T) {
		// torch: F.interpolate(arange(3).view(1,1,3), size=6, mode='nearest')
		x, _ := New([]float64{0, 1, 2}, 1, 1, 3)
		y, err := UpsampleNearest1d(x, 6)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 1, 2, 2}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("nearest 3→6 %v want %v", y.Data(), want)
		}
	})
	t.Run("exactDiffersNearest", func(t *testing.T) {
		// torch: 4→6 nearest [0,0,1,2,2,3] vs nearest-exact [0,1,1,2,3,3]
		// (exact src = floor((d+0.5)·in/out), nearest src = floor(d·in/out))
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		n, err := UpsampleNearest1d(x, 6)
		if err != nil {
			t.Fatal(err)
		}
		e, err := UpsampleNearestExact1d(x, 6)
		if err != nil {
			t.Fatal(err)
		}
		wantN := []float64{0, 0, 1, 2, 2, 3}
		wantE := []float64{0, 1, 1, 2, 3, 3}
		if !approxF64(n.Data(), wantN, 1e-12) {
			t.Fatalf("nearest 4→6 %v want %v", n.Data(), wantN)
		}
		if !approxF64(e.Data(), wantE, 1e-12) {
			t.Fatalf("exact 4→6 %v want %v", e.Data(), wantE)
		}
		// the two modes genuinely disagree here (probe conclusion)
		same := true
		for i := range wantN {
			if n.Data()[i] != e.Data()[i] {
				same = false
			}
		}
		if same {
			t.Fatal("nearest and nearest-exact must differ on 4→6")
		}
	})
	t.Run("exactDownsample", func(t *testing.T) {
		// torch: F.interpolate(arange(2).view(1,1,2), size=3, mode='nearest-exact')
		x, _ := New([]float64{0, 1}, 1, 1, 2)
		y, err := UpsampleNearestExact1d(x, 3)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 1, 1}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("exact 2→3 %v want %v", y.Data(), want)
		}
	})
	t.Run("fd", func(t *testing.T) {
		runFD(t, "upsampleNearest1dFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 1, 2, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleNearest1d(ls[0], 5)
			})
		runFD(t, "upsampleNearestExact1dFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 1, 2, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleNearestExact1d(ls[0], 5)
			})
		runFD(t, "upsampleLinear1dFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 1, 2, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleLinear1d(ls[0], 5, false)
			})
	})
	t.Run("methodForms", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		a, err := x.UpsampleNearest1d(6)
		if err != nil {
			t.Fatal(err)
		}
		b, err := UpsampleNearest1d(x, 6)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(a.Data(), b.Data(), 0) {
			t.Fatal("method vs function mismatch")
		}
	})
	t.Run("errors", func(t *testing.T) {
		bad, _ := New([]float64{1, 2}, 2)
		if _, err := UpsampleNearest1d(bad, 4); err == nil {
			t.Error("rank-2 input must error")
		}
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		if _, err := UpsampleNearest1d(x, 0); err == nil {
			t.Error("zero output must error")
		}
	})
}

// TestUpsampleVecPins: the .vec scale-factor overloads equal the int-size
// kernels with size = floor(in·scale) (torch 2.12.1 aten .vec probes).
func TestUpsampleVecPins(t *testing.T) {
	t.Run("vec1d", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		sizes := []float64{1.5}
		n, err := UpsampleNearest1dVec(x, sizes)
		if err != nil {
			t.Fatal(err)
		}
		e, err := UpsampleNearestExact1dVec(x, sizes)
		if err != nil {
			t.Fatal(err)
		}
		l, err := UpsampleLinear1dVec(x, sizes, false)
		if err != nil {
			t.Fatal(err)
		}
		// torch: upsample_nearest1d.vec(scale 1.5) == size 6 nearest
		ref, err := UpsampleNearest1d(x, 6)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(n.Data(), ref.Data(), 0) {
			t.Fatalf("nearest1dVec %v want %v", n.Data(), ref.Data())
		}
		refE, _ := UpsampleNearestExact1d(x, 6)
		if !approxF64(e.Data(), refE.Data(), 0) {
			t.Fatalf("exact1dVec %v want %v", e.Data(), refE.Data())
		}
		refL, _ := UpsampleLinear1d(x, 6, false)
		if !approxF64(l.Data(), refL.Data(), 1e-12) {
			t.Fatalf("linear1dVec %v want %v", l.Data(), refL.Data())
		}
	})
	t.Run("vec2d3d", func(t *testing.T) {
		x2, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 2, 6)
		n, err := UpsampleNearest2dVec(x2, []float64{2, 0.5})
		if err != nil {
			t.Fatal(err)
		}
		ref, err := UpsampleNearest2d(x2, 4, 3)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(n.Data(), ref.Data(), 0) {
			t.Fatal("nearest2dVec mismatch")
		}
		e, err := UpsampleNearestExact2dVec(x2, []float64{1.5, 1})
		if err != nil {
			t.Fatal(err)
		}
		refE, err := UpsampleNearestExact2d(x2, 3, 6)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(e.Data(), refE.Data(), 0) {
			t.Fatal("nearestExact2dVec mismatch")
		}
		b, err := UpsampleBilinear2dVec(x2, []float64{1, 1}, false)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(b.Data(), x2.Contiguous().Data(), 0) {
			t.Fatal("bilinear2dVec scale 1 must be identity")
		}
		x3, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		n3, err := UpsampleNearest3dVec(x3, []float64{2, 1, 1})
		if err != nil {
			t.Fatal(err)
		}
		if n3.Shape()[2] != 4 || n3.Shape()[3] != 2 {
			t.Fatalf("nearest3dVec shape %v", n3.Shape())
		}
		e3, err := UpsampleNearestExact3dVec(x3, []float64{2, 2, 2})
		if err != nil {
			t.Fatal(err)
		}
		if e3.Shape()[2] != 4 || e3.Shape()[4] != 4 {
			t.Fatalf("nearestExact3dVec shape %v", e3.Shape())
		}
		tr, err := UpsampleTrilinearVec(x3, []float64{1.5, 1.5, 1.5}, true)
		if err != nil {
			t.Fatal(err)
		}
		refTr, err := UpsampleTrilinear(x3, 3, 3, 3, true)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(tr.Data(), refTr.Data(), 1e-12) {
			t.Fatal("trilinearVec mismatch")
		}
	})
	t.Run("fd", func(t *testing.T) {
		a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8}, 1, 1, 2, 2)
		runFD(t, "nearest2dVecFD", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return UpsampleNearest2dVec(ls[0], []float64{1.5, 2})
		})
	})
	t.Run("errors", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		if _, err := UpsampleNearest1dVec(x, []float64{}); err == nil {
			t.Error("empty scales must error")
		}
		if _, err := UpsampleNearest1dVec(x, []float64{1.5, 1.5}); err == nil {
			t.Error("wrong scale count must error")
		}
		if _, err := UpsampleNearest1dVec(x, []float64{-1}); err == nil {
			t.Error("negative scale must error")
		}
	})
}

// TestUpsampleBilinear2dAA: antialiased bilinear torch pins (torch 2.12.1
// F.interpolate mode='bilinear', antialias=True) + FD backward.
func TestUpsampleBilinear2dAA(t *testing.T) {
	t.Run("downsample4to2", func(t *testing.T) {
		// torch: F.interpolate(arange(16).view(1,1,4,4), (2,2), 'bilinear', antialias=True)
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 1, 1, 4, 4)
		y, err := UpsampleBilinear2dAA(x, 2, 2, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{3.571428571428571, 5.142857142857142, 9.857142857142856, 11.428571428571427}
		if !approxF64(y.Data(), want, 1e-9) {
			t.Fatalf("bilAA 4→2 %v want %v", y.Data(), want)
		}
		// differs from the non-AA result [2.5,4.5,10.5,12.5]
		plain, _ := UpsampleBilinear2d(x, 2, 2, false)
		if approxF64(y.Data(), plain.Data(), 1e-9) {
			t.Fatal("AA must differ from non-AA on downsample")
		}
	})
	t.Run("downsample5to3", func(t *testing.T) {
		// torch: F.interpolate(arange(25).view(1,1,5,5), (3,3), 'bilinear', antialias=True)
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}, 1, 1, 5, 5)
		y, err := UpsampleBilinear2dAA(x, 3, 3, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{
			2.5714285714285716, 4.142857142857144, 5.714285714285716,
			10.42857142857143, 12.000000000000004, 13.571428571428575,
			18.285714285714285, 19.857142857142865, 21.428571428571434,
		}
		if !approxF64(y.Data(), want, 1e-9) {
			t.Fatalf("bilAA 5→3 %v want %v", y.Data(), want)
		}
	})
	t.Run("upsample2to4", func(t *testing.T) {
		// torch: F.interpolate(arange(4).view(1,1,2,2), (4,4), 'bilinear', antialias=True)
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
		y, err := UpsampleBilinear2dAA(x, 4, 4, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.0, 0.25, 0.75, 1.0, 0.5, 0.75, 1.25, 1.5, 1.5, 1.75, 2.25, 2.5, 2.0, 2.25, 2.75, 3.0}
		if !approxF64(y.Data(), want, 1e-9) {
			t.Fatalf("bilAA 2→4 %v want %v", y.Data(), want)
		}
	})
	t.Run("alignCorners3to5", func(t *testing.T) {
		// torch: F.interpolate(arange(9).view(1,1,3,3), (5,5), 'bilinear',
		// align_corners=True, antialias=True)
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 3, 3)
		y, err := UpsampleBilinear2dAA(x, 5, 5, true)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{
			0.0, 0.25, 0.75, 1.25, 1.75,
			0.75, 1.0, 1.5, 2.0, 2.5,
			2.25, 2.5, 3.0, 3.5, 4.0,
			3.75, 4.0, 4.5, 5.0, 5.5,
			5.25, 5.5, 6.0, 6.5, 7.0,
		}
		if !approxF64(y.Data(), want, 1e-9) {
			t.Fatalf("bilAA AC 3→5 %v want %v", y.Data(), want)
		}
	})
	t.Run("fd", func(t *testing.T) {
		runFD(t, "bilAAFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6, -0.4, 1.2, 0.9}, 1, 1, 3, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleBilinear2dAA(ls[0], 2, 2, false)
			})
		runFD(t, "bilAAUpsampleFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6, -0.4, 1.2, 0.9}, 1, 1, 3, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleBilinear2dAA(ls[0], 5, 4, false)
			})
	})
	t.Run("errors", func(t *testing.T) {
		bad, _ := New([]float64{1, 2}, 2)
		if _, err := UpsampleBilinear2dAA(bad, 1, 1, false); err == nil {
			t.Error("rank-2 input must error")
		}
	})
}

// TestUpsampleInterArea2d: mode="area" == adaptive average pooling
// (torch: F.interpolate(x, (2,2), mode='area') == F.adaptive_avg_pool2d).
func TestUpsampleInterArea2d(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 1, 1, 4, 4)
	y, err := UpsampleInterArea2d(x, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	// torch: area 4→2 == [[2.5,4.5],[10.5,12.5]]
	want := []float64{2.5, 4.5, 10.5, 12.5}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("area 4→2 %v want %v", y.Data(), want)
	}
	// equals the AdaptiveAvgPool2d kernel it shares
	ref, err := AdaptiveAvgPool2d(x, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF64(y.Data(), ref.Data(), 0) {
		t.Fatal("area must equal adaptive_avg_pool2d")
	}
	// FD through the shared pool kernel
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6, -0.4, 1.2}, 1, 1, 2, 4)
	runFD(t, "interAreaFD", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return UpsampleInterArea2d(ls[0], 1, 2)
	})
}

// TestPadSequencePins: torch.nn.utils.rnn.pad_sequence pins.
func TestPadSequencePins(t *testing.T) {
	t.Run("timeMajor", func(t *testing.T) {
		// torch: pad_sequence([arange(3), arange(2), arange(5)]) [T,B]
		a, _ := New([]float64{0, 1, 2}, 3)
		b, _ := New([]float64{0, 1}, 2)
		c, _ := New([]float64{0, 1, 2, 3, 4}, 5)
		y, err := PadSequence([]*Tensor[float64]{a, b, c}, false, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !eqInts(y.Shape(), []int{5, 3}) {
			t.Fatalf("shape %v", y.Shape())
		}
		want := []float64{0, 0, 0, 1, 1, 1, 2, 0, 2, 0, 0, 3, 0, 0, 4}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("timeMajor %v want %v", y.Data(), want)
		}
	})
	t.Run("batchFirstValue", func(t *testing.T) {
		// torch: pad_sequence([...], batch_first=True, padding_value=-1)
		a, _ := New([]float64{0, 1, 2}, 3)
		b, _ := New([]float64{0, 1}, 2)
		c, _ := New([]float64{0, 1, 2, 3, 4}, 5)
		y, err := PadSequence([]*Tensor[float64]{a, b, c}, true, -1)
		if err != nil {
			t.Fatal(err)
		}
		if !eqInts(y.Shape(), []int{3, 5}) {
			t.Fatalf("shape %v", y.Shape())
		}
		want := []float64{0, 1, 2, -1, -1, 0, 1, -1, -1, -1, 0, 1, 2, 3, 4}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("batchFirst %v want %v", y.Data(), want)
		}
	})
	t.Run("trailingDims", func(t *testing.T) {
		// torch: pad_sequence([arange(4).view(2,2), arange(2).view(1,2)], True)
		a, _ := New([]float64{0, 1, 2, 3}, 2, 2)
		b, _ := New([]float64{0, 1}, 1, 2)
		y, err := PadSequence([]*Tensor[float64]{a, b}, true, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !eqInts(y.Shape(), []int{2, 2, 2}) {
			t.Fatalf("shape %v", y.Shape())
		}
		want := []float64{0, 1, 2, 3, 0, 1, 0, 0}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("trailing %v want %v", y.Data(), want)
		}
	})
	t.Run("fd", func(t *testing.T) {
		a := fdLeaf64([]float64{0.3, -1.1}, 2)
		b := fdLeaf64([]float64{2.2}, 1)
		runFDAll(t, "padSequenceFD", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return PadSequence([]*Tensor[float64]{ls[0], ls[1]}, true, 0.5)
		})
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := PadSequence([]*Tensor[float64]{}, true, 0); err == nil {
			t.Error("empty list must error")
		}
		a, _ := New([]float64{0, 1}, 2)
		b, _ := New([]float64{0, 1}, 2, 1)
		if _, err := PadSequence([]*Tensor[float64]{a, b}, true, 0); err == nil {
			t.Error("rank mismatch must error")
		}
		c, _ := New([]float64{0, 1, 2, 3}, 2, 2)
		e, _ := New([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
		if _, err := PadSequence([]*Tensor[float64]{c, e}, true, 0); err == nil {
			t.Error("trailing dim mismatch must error")
		}
	})
}
