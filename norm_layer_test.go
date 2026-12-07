package gotorch

import (
	"math"
	"slices"
	"testing"
)

// refLayerNorm is an independent scalar reference for forward values.
func refLayerNorm(x []float64, N int, w, b []float64, eps float64) []float64 {
	out := make([]float64, len(x))
	M := len(x) / N
	for m := range M {
		base := m * N
		var mean float64
		for n := range N {
			mean += x[base+n]
		}
		mean /= float64(N)
		var vr float64
		for n := range N {
			d := x[base+n] - mean
			vr += d * d
		}
		vr /= float64(N)
		std := math.Sqrt(vr + eps)
		for n := range N {
			v := (x[base+n] - mean) / std
			if w != nil {
				v *= w[n]
			}
			if b != nil {
				v += b[n]
			}
			out[base+n] = v
		}
	}
	return out
}

func TestLayerNormForward(t *testing.T) {
	t.Run("manual", func(t *testing.T) {
		x, _ := New([]float64{1, 3}, 1, 2)
		w, _ := New([]float64{2, 3}, 2)
		b, _ := New([]float64{1, -1}, 2)
		y, err := LayerNorm(x, []int{2}, w, b, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y.Shape(), []int{1, 2}) || !approxF(y.Data(), []float64{-1, 2}, 1e-12) {
			t.Fatalf("layernorm manual %v shape %v", y.Data(), y.Shape())
		}
	})
	t.Run("last1dim", func(t *testing.T) {
		xd := []float64{1, 2, 3, 4, 6, 8}
		x, _ := New(xd, 2, 3)
		w, _ := New([]float64{1, 1, 1}, 3)
		b, _ := New([]float64{0, 0, 0}, 3)
		y, err := LayerNorm(x, []int{3}, w, b, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		want := refLayerNorm(xd, 3, []float64{1, 1, 1}, []float64{0, 0, 0}, 1e-5)
		if !slices.Equal(y.Shape(), []int{2, 3}) || !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("layernorm last1 %v want %v", y.Data(), want)
		}
	})
	t.Run("last2dims", func(t *testing.T) {
		xd := []float64{1, 2, 3, 4, 5, 6, 7, 8}
		x, _ := New(xd, 2, 2, 2)
		w, _ := New([]float64{0.5, 1, 1.5, 2}, 2, 2)
		b, _ := New([]float64{0.1, -0.1, 0.2, -0.2}, 2, 2)
		y, err := LayerNorm(x, []int{2, 2}, w, b, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		want := refLayerNorm(xd, 4, []float64{0.5, 1, 1.5, 2}, []float64{0.1, -0.1, 0.2, -0.2}, 1e-5)
		if !slices.Equal(y.Shape(), []int{2, 2, 2}) || !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("layernorm last2 %v want %v", y.Data(), want)
		}
	})
}

func TestLayerNormErrors(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	w, _ := New([]float64{1, 1}, 2)
	if _, err := LayerNorm(x, []int{2}, nil, nil, 1e-5); err == nil {
		t.Fatal("normalizedShape size mismatch must error")
	}
	if _, err := LayerNorm(x, []int{}, nil, nil, 1e-5); err == nil {
		t.Fatal("empty normalizedShape must error")
	}
	if _, err := LayerNorm(x, []int{3}, w, nil, 1e-5); err == nil {
		t.Fatal("weight shape mismatch must error")
	}
	if _, err := LayerNorm(x, []int{3}, nil, w, 1e-5); err == nil {
		t.Fatal("bias shape mismatch must error")
	}
}

func TestFDLayerNorm(t *testing.T) {
	t.Run("affineLast1", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		w := fdLeafT([]float64{1.1, 0.7, 1.3}, 3)
		b := fdLeafT([]float64{0.2, -0.3, 0.1}, 3)
		runFDAll(t, "layernormAffine", []*Tensor[float64]{x, w, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LayerNorm(ls[0], []int{3}, ls[1], ls[2], 1e-5)
		})
	})
	t.Run("noAffine", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		runFDAll(t, "layernormNoAffine", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LayerNorm(ls[0], []int{3}, nil, nil, 1e-5)
		})
	})
	t.Run("last2dims", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7}, 2, 2, 2)
		w := fdLeafT([]float64{1.1, 0.7, 1.3, 0.9}, 2, 2)
		b := fdLeafT([]float64{0.2, -0.3, 0.1, 0.05}, 2, 2)
		runFDAll(t, "layernorm2d", []*Tensor[float64]{x, w, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LayerNorm(ls[0], []int{2, 2}, ls[1], ls[2], 1e-5)
		})
	})
}
