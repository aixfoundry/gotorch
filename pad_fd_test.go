package gotorch

import (
	"math"
	"math/rand/v2"
	"testing"
)

// fdLeaf64 is fdLeafT's non-test-file alias for float64 leaves built inside
// package tests (fd_extra_test.go already exports runFDAll).
func fdLeaf64(data []float64, size ...int) *Tensor[float64] {
	return fdLeafT(data, size...)
}

// TestFDSigmoid: stable sigmoid forward + FD backward.
func TestFDSigmoid(t *testing.T) {
	a := fdLeaf64([]float64{-3.2, -0.4, 0.9, 2.7}, 4)
	runFD(t, "sigmoid", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Sigmoid()
	})
	// hand values: σ(2.7) ≈ 0.937
	s, _ := New([]float64{2.7}, 1)
	o, err := s.Sigmoid()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := o.Item(); math.Abs(v-0.9370266439) > 1e-9 {
		t.Fatalf("sigmoid(2.7)=%v", v)
	}
}

// TestFDConstantPadNd: forward hand-checks (negative pad crop, multi-dim
// pad) and FD backward on the mixed positive/negative case.
func TestConstantPadNd(t *testing.T) {
	t.Run("cropLastDim", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		y, err := ConstantPadNd(x, []int{1, -1}, -7)
		if err != nil {
			t.Fatal(err)
		}
		// last dim: before 1, after −1 → size unchanged; position 0 is pad
		want := []float64{-7, 1, 2, -7, 4, 5}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("crop %v want %v", y.Data(), want)
		}
	})
	t.Run("twoDimPad", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		// pad order is last-dim-first: [before,after last dim; before,after next dim]
		y, err := ConstantPadNd(x, []int{1, 1, 1, 0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		// last dim [1,1] → 4 wide; next dim [1,0] → 3 tall
		want := []float64{0, 0, 0, 0, 0, 1, 2, 0, 0, 3, 4, 0}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("twoDim %v want %v", y.Data(), want)
		}
	})
	t.Run("fdMixed", func(t *testing.T) {
		a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		runFD(t, "padMixed", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ConstantPadNd(ls[0], []int{1, -1, 2, 1}, 0.5)
		})
	})
}

// TestUpsampleNearest2d: exact index mapping + FD backward.
func TestUpsampleNearest2d(t *testing.T) {
	t.Run("indexExact", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		y, err := UpsampleNearest2d(x, 4, 4)
		if err != nil {
			t.Fatal(err)
		}
		// src = floor(d·2/4) → each 2×2 block replicates one input value
		want := []float64{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("nearest %v want %v", y.Data(), want)
		}
	})
	t.Run("fd", func(t *testing.T) {
		a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 1.2}, 1, 2, 2, 2)
		runFD(t, "upsampleNearest", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return UpsampleNearest2d(ls[0], 3, 5)
		})
	})
}

// TestUpsampleBilinear2dHand: 2×2 → 3×3 alignCorners=false hand computation.
// scale=2/3: src = (d+0.5)·2/3−0.5 → [−1/6, 1/2, 7/6], clamped to
// [0, 1/2, 1] → per-dim weight tables (1,0), (1/2,1/2), (0,1).
func TestUpsampleBilinear2dHand(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
	y, err := UpsampleBilinear2d(x, 3, 3, false)
	if err != nil {
		t.Fatal(err)
	}
	// out(dy,dx) = Σ x[ry,rx]·wy0[i]·wx0[j]-weighted four taps with the
	// clamped tables; e.g. corner d0,d0 reads src(0,0) exactly, center
	// d1,d1 averages all four (2.5).
	want := []float64{1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("bilinear hand %v want %v", y.Data(), want)
	}
	// FD backward through the same op
	runFD(t, "upsampleBilinear", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 1.2}, 1, 2, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return UpsampleBilinear2d(ls[0], 3, 3, false)
		})
}

// TestRepeatInterleave: exact segment values + FD scatter-add.
func TestRepeatInterleave(t *testing.T) {
	t.Run("exactValues1D", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3}, 3)
		y, err := RepeatInterleave(x, 2, 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 1, 2, 2, 3, 3}
		if !approxF64(y.Data(), want, 1e-12) || y.Shape()[0] != 6 {
			t.Fatalf("repeat %v want %v", y.Data(), want)
		}
	})
	t.Run("exactValues2DDim1", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		y, err := RepeatInterleave(x, 3, 1)
		if err != nil {
			t.Fatal(err)
		}
		if y.Shape()[1] != 6 {
			t.Fatalf("shape %v", y.Shape())
		}
		want := []float64{1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("repeat dim1 %v want %v", y.Data(), want)
		}
	})
	t.Run("fd2D", func(t *testing.T) {
		a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		runFD(t, "repeatInterleave", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return RepeatInterleave(ls[0], 3, 1)
		})
	})
}

// TestFDExtraBatch6 keeps a random multi-op chain through the new ops (guard
// against table reuse bugs between forward and backward).
func TestFDExtraBatch6(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 6))
	data := make([]float64, 12)
	for i := range data {
		data[i] = rng.Float64()*2 - 1
	}
	a := fdLeaf64(data, 1, 3, 2, 2)
	runFDAll(t, "batch6Chain", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		up, err := UpsampleNearest2d(ls[0], 4, 4) // [1,3,4,4]
		if err != nil {
			return nil, err
		}
		up, err = UpsampleBilinear2d(up, 3, 3, false) // [1,3,3,3]
		if err != nil {
			return nil, err
		}
		pad, err := ConstantPadNd(up, []int{1, 1, 1, 1}, 0) // [1,3,5,5]
		if err != nil {
			return nil, err
		}
		rep, err := RepeatInterleave(pad, 2, 1) // [1,6,5,5]
		if err != nil {
			return nil, err
		}
		rep, err = rep.Reshape(6, 25)
		if err != nil {
			return nil, err
		}
		// a signed projection keeps every element of the loss informative
		wt, err := New([]float64{1, -2, 3, -1, 2, -3, 1, -1, 1, -2, 2, -1, 1, 1, -1, 2, -2, 1, 3, -3, 1, -1, 2, 2, -1}, 25)
		if err != nil {
			return nil, err
		}
		wt, err = wt.View(25, 1)
		if err != nil {
			return nil, err
		}
		proj, err := MatMul(rep, wt)
		if err != nil {
			return nil, err
		}
		sg, err := proj.Sigmoid()
		if err != nil {
			return nil, err
		}
		// weight the sigmoid output so cells near zero stay differentiable
		w2, err := New([]float64{0.1, -0.2, 0.3, -0.1, 0.2, -0.3}, 6)
		if err != nil {
			return nil, err
		}
		wt2, err := w2.View(1, 6)
		if err != nil {
			return nil, err
		}
		return sg.Mul(wt2)
	})
}

// approxF64 reports |a−b| elementwise within tol (approxF in tensor_test.go
// is the shared generic helper; this keeps this file self-describing).
func approxF64(a, b []float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Abs(a[i]-b[i]) > tol {
			return false
		}
	}
	return true
}
