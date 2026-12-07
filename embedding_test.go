package gotorch

import (
	"slices"
	"testing"
)

func TestEmbeddingForward(t *testing.T) {
	w, _ := New([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	idx, _ := New([]int64{0, 2, 1}, 3)
	out, err := Embedding(w, idx)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Shape(), []int{3, 2}) || !approxF(out.Data(), []float64{1, 2, 5, 6, 3, 4}, 0) {
		t.Fatalf("embedding %v shape %v", out.Data(), out.Shape())
	}
	idx2, _ := New([]int64{2, 0}, 1, 2)
	out2, err := Embedding(w, idx2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out2.Shape(), []int{1, 2, 2}) || !approxF(out2.Data(), []float64{5, 6, 1, 2}, 0) {
		t.Fatalf("embedding 2-D indices %v shape %v", out2.Data(), out2.Shape())
	}
}

func TestEmbeddingBackwardCounts(t *testing.T) {
	w, _ := New([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	_ = w.SetRequiresGrad(true)
	idx, _ := New([]int64{0, 2, 0}, 3)
	out, err := Embedding(w, idx)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	want := []float64{2, 2, 0, 0, 1, 1}
	if !approxF(w.Grad().Data(), want, 0) {
		t.Fatalf("embedding grad %v want %v", w.Grad().Data(), want)
	}
}

func TestFDEmbedding(t *testing.T) {
	w := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6, 0.15, 0.25, 0.35}, 6, 2)
	idx, _ := New([]int64{0, 5, 2, 2, 1}, 5)
	runFDAll(t, "embedding", []*Tensor[float64]{w}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Embedding(ls[0], idx)
	})
}

func TestEmbeddingErrors(t *testing.T) {
	w, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	bad, _ := New([]int64{0, 2}, 2)
	if _, err := Embedding(w, bad); err == nil {
		t.Fatal("out-of-range index must error")
	}
	neg, _ := New([]int64{-1}, 1)
	if _, err := Embedding(w, neg); err == nil {
		t.Fatal("negative index must error")
	}
	w1, _ := New([]float64{1, 2}, 2)
	if _, err := Embedding(w1, bad); err == nil {
		t.Fatal("non-2-D weight must error")
	}
}
