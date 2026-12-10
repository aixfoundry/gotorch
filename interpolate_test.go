package gotorch

import (
	"math"
	"testing"
)

// Interpolate unified entry: torch-pinned dispatch by rank, error paths.
func TestInterpolate(t *testing.T) {
	t.Run("nearestRank5", func(t *testing.T) {
		// torch: F.interpolate(arange(8).view(1,1,2,2,2), size=(3,3,3), mode='nearest')
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := Interpolate(x, "nearest", []int{3, 3, 3}, nil, false, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 0, 0, 1, 2, 2, 3, 0, 0, 1, 0, 0, 1, 2, 2, 3, 4, 4, 5, 4, 4, 5, 6, 6, 7}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("nearest rank5 %v", y.Data())
		}
	})
	t.Run("trilinearACTrue", func(t *testing.T) {
		// torch: F.interpolate(arange(8).view(1,1,2,2,2), (3,3,3), 'trilinear',
		// align_corners=True)
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := Interpolate(x, "trilinear", []int{3, 3, 3}, nil, true, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3, 2, 2.5, 3, 3, 3.5, 4, 4, 4.5, 5, 4, 4.5, 5, 5, 5.5, 6, 6, 6.5, 7}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("trilinear %v", y.Data())
		}
	})
	t.Run("nearestExactRank4", func(t *testing.T) {
		// torch: F.interpolate(arange(4).view(1,1,2,2), size=(4,4), mode='nearest-exact')
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
		y, err := Interpolate(x, "nearest-exact", []int{4, 4}, nil, false, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("nearest-exact rank4 %v want %v", y.Data(), want)
		}
	})
	t.Run("bilinearAlignCornersTrue", func(t *testing.T) {
		// torch: F.interpolate(arange(4).view(1,1,2,2), size=3, mode='bilinear',
		// align_corners=True)
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
		y, err := Interpolate(x, "bilinear", []int{3, 3}, nil, true, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("bilinear ac=true %v", y.Data())
		}
	})
	t.Run("bilinearScalarSize", func(t *testing.T) {
		// torch allows size=int for 2D: [2,2] applied to H,W
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
		y, err := Interpolate(x, "bilinear", []int{3, 3}, nil, true, false)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(y.Data(), []float64{0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3}, 1e-12) {
			t.Fatalf("bilinear scalar %v", y.Data())
		}
	})
	t.Run("linearRank3ACTrue", func(t *testing.T) {
		// torch: F.interpolate([[[0,1,2,3]]], size=7, mode='linear',
		// align_corners=True)
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		y, err := Interpolate(x, "linear", []int{7}, nil, true, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0.5, 1, 1.5, 2, 2.5, 3}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("linear1d %v", y.Data())
		}
	})
	t.Run("scaleFactorNearest3d", func(t *testing.T) {
		// torch: F.interpolate(arange(8).view(1,1,2,2,2), scale_factor=2,
		// mode='nearest') → 4×4×4
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := Interpolate(x, "nearest", nil, []float64{2}, false, false)
		if err != nil {
			t.Fatal(err)
		}
		if got := y.Shape(); !eqInts(got, []int{1, 1, 4, 4, 4}) {
			t.Fatalf("scale shape %v", got)
		}
		// src=floor(d·2/4)=floor(d/2): each 2×2×2 block replicates one input
		if y.Data()[0] != 0 || y.Data()[7] != 1 || y.Data()[63] != 7 {
			t.Fatalf("scale corners %v %v %v", y.Data()[0], y.Data()[7], y.Data()[63])
		}
	})
	t.Run("methodForm", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
		a, err := Interpolate(x, "bilinear", []int{3, 3}, nil, true, false)
		if err != nil {
			t.Fatal(err)
		}
		b, err := x.Interpolate("bilinear", []int{3, 3}, nil, true, false)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(a.Data(), b.Data(), 0) {
			t.Fatalf("method vs function mismatch")
		}
	})
	t.Run("errors", func(t *testing.T) {
		x4, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
		x5, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		x3, _ := New([]float64{0, 1, 2}, 1, 1, 3)
		cases := []struct {
			name string
			x    *Tensor[float64]
			mode string
			size []int
		}{
			{"unsupportedMode", x4, "bicubic", []int{3, 3}},
			{"trilinearRank4", x4, "trilinear", []int{3, 3, 3}},
			{"linearRank4", x4, "linear", []int{3, 3}},
			{"bilinearRank3", x3, "bilinear", []int{5}},
			{"trilinearRank4b", x4, "trilinear", []int{2, 2}},
			{"alignCornersNearest", x4, "nearest", []int{3, 3}},
			{"alignCornersNearestExact", x4, "nearest-exact", []int{3, 3}},
			{"sizeRankMismatch", x5, "bilinear", []int{3, 3}},
			{"zeroSize", x4, "nearest", []int{0, 3}},
		}
		for _, c := range cases {
			if _, err := Interpolate(c.x, c.mode, c.size, nil, true, false); err == nil {
				t.Errorf("%s: must error", c.name)
			}
		}
		if _, err := Interpolate(x4, "nearest", []int{3, 3}, nil, false, true); err == nil {
			t.Error("recomputeScaleFactor=true must error")
		}
	})
	t.Run("fd", func(t *testing.T) {
		a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8}, 1, 1, 2, 2)
		runFD(t, "interpolateBilinearFD", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Interpolate(ls[0], "bilinear", []int{3, 4}, nil, false, false)
		})
	})
}

func eqInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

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

func TestUpsampleBicubic2dPins(t *testing.T) {
	in, err := tensorFrom([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, []int{1, 1, 3, 3})
	if err != nil {
		t.Fatal(err)
	}
	// torch 2.12.1: F.interpolate(x, (4,4), mode="bicubic")。公式 = ATen cubic
	// 卷积 a=-0.75。ac=false 逐位一致；ac=true torch CPU 内核坐标/权重有
	// ~1e-6 级内部精度差（f32 中间量特征，实测），精确数学值更准——沿 acos/SLEEF
	// 先例放宽 1e-6 并注明。
	pins := map[bool]struct {
		want []float64
		tol  float64
	}{
		false: {[]float64{0.712890625, 1.314453125, 2.2548828125, 2.8564453125, 2.517578125, 3.119140625, 4.0595703125, 4.6611328125,
			5.3388671875, 5.9404296875, 6.880859375, 7.482421875, 7.1435546875, 7.7451171875, 8.685546875, 9.287109375}, 1e-9},
		true: {[]float64{1.0, 1.574074149131775, 2.4259252548217773, 3.0, 2.722222089767456, 3.2962968349456787, 4.148146629333,
			4.722222328186, 5.277776241302, 5.851850986481, 6.703699588776, 7.277775764465, 7.0, 7.574075222015, 8.425924301147, 9.0}, 5e-6},
	}
	for ac, pin := range pins {
		y, err := in.UpsampleBicubic2d(4, 4, ac)
		if err != nil {
			t.Fatal(err)
		}
		for i, w := range pin.want {
			if got := asFloat64(y.impl.data[i]); math.Abs(got-w) > pin.tol {
				t.Fatalf("ac=%v out[%d] = %v want %v", ac, i, got, w)
			}
		}
	}
	// FD 抽查（leaf 重建模式，AccumulateGrad 语义下每点独立 x）。
	for i := range 9 {
		xc, _ := tensorFrom([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, []int{1, 1, 3, 3})
		if err := xc.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := xc.UpsampleBicubic2d(4, 4, false)
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := Ones[float64](1, 1, 4, 4)
		if err := y.Backward(seed); err != nil {
			t.Fatal(err)
		}
		g := xc.impl.grad.impl.data[i]
		h := 1e-5
		xp, _ := tensorFrom([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, []int{1, 1, 3, 3})
		xp.impl.data[i] += h
		xm, _ := tensorFrom([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, []int{1, 1, 3, 3})
		xm.impl.data[i] -= h
		yp, _ := xp.UpsampleBicubic2d(4, 4, false)
		ym, _ := xm.UpsampleBicubic2d(4, 4, false)
		fd := 0.0
		for k := range 16 {
			fd += (yp.impl.data[k] - ym.impl.data[k]) / (2 * h)
		}
		if math.Abs(g-fd) > 1e-4 {
			t.Fatalf("FD grad[%d] = %v want ~%v", i, g, fd)
		}
	}
}
