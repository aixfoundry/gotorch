package gotorch

import (
	"math"
	"testing"
)

// LocalResponseNorm: hand example (the AlexNet formula b=a/(k+α/n·Σa²)^β),
// torch 2.12.1 pinned values (F.local_response_norm, float64), and FD
// backward vs the analytic form.
func TestLocalResponseNorm(t *testing.T) {
	t.Run("hand", func(t *testing.T) {
		// [1,5,1,1]: a=[1..5], size=3, α=0.5, β=0.75, k=1. Channel window
		// sums: c0:{1,4} c1:{1,4,9} c2:{4,9,16} c3:{9,16,25} c4:{16,25}.
		// Matches torch 0.6347006220012119 … exactly.
		x, _ := New([]float64{1, 2, 3, 4, 5}, 1, 5, 1, 1)
		y, err := LocalResponseNorm(x, 3, 0.5, 0.75, 1.0)
		if err != nil {
			t.Fatal(err)
		}
		a := []float64{1, 2, 3, 4, 5}
		sums := []float64{5, 14, 29, 50, 41}
		for i := range 5 {
			want := a[i] / math.Pow(1+0.5/3*sums[i], 0.75)
			if math.Abs(y.Data()[i]-want) > 1e-14 {
				t.Fatalf("hand[%d]=%v want %v", i, y.Data()[i], want)
			}
		}
	})

	t.Run("torchPinned", func(t *testing.T) {
		// torch float64: F.local_response_norm([[[[1]],[[2]],…[[5]]]], 3, 0.5, 0.75, 1.0)
		x, _ := New([]float64{1, 2, 3, 4, 5}, 1, 5, 1, 1)
		y, err := LocalResponseNorm(x, 3, 0.5, 0.75, 1.0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.6347006220012119, 0.8107200928842206, 0.7992518666619656, 0.7490872564325832, 1.0678495000719828}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("torch %v want %v", y.Data(), want)
		}
	})

	t.Run("fd", func(t *testing.T) {
		// torch autograd pin: g=[1,-1,0.5,2,-3] → grad
		// [0.6089545441491815, -0.4911058535745413, 0.14385116484481902,
		//  0.5544812658780097, -0.330153524395117]; FD covers the rest.
		a := fdLeaf64([]float64{1, 2, 3, 4, 5}, 1, 5, 1, 1)
		runFDAll(t, "lrnFD", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LocalResponseNorm(ls[0], 3, 0.5, 0.75, 1.0)
		})
	})

	t.Run("fdWide", func(t *testing.T) {
		// C=4 with spatial dims and a size-3 window: cross-channel coupling
		// exercised through FD.
		a := fdLeaf64([]float64{0.4, 0.1, -1.3, 2.3, 0.05, 0.35, -0.13, 0.36, 0.005, 0.035, -0.013, 0.036, 0.425, 0.064, -0.134, 2.338}, 1, 4, 2, 2)
		runFDAll(t, "lrnFDWide", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LocalResponseNorm(ls[0], 3, 1e-4, 0.75, 1.0)
		})
	})

	t.Run("errors", func(t *testing.T) {
		x, _ := New([]float64{1, 2}, 2)
		if _, err := LocalResponseNorm(x, 3, 1e-4, 0.75, 1); err == nil {
			t.Fatal("rank-2 input must error")
		}
		x4, _ := New([]float64{1, 2, 3, 4}, 1, 2, 1, 2)
		if _, err := LocalResponseNorm(x4, 0, 1e-4, 0.75, 1); err == nil {
			t.Fatal("size 0 must error")
		}
	})
}
