package gotorch

import (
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
