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

// TestEmbeddingRenorm: 探针钉值（行 2-范数 5 → 缩到 5；p=1 [3,4]→[2.1429,
// 2.8571]；范数内行不动）。

func TestEmbeddingRenorm(t *testing.T) {
	w, _ := tensorFrom([]float64{3, 4, 1, 1, 0.3, 0.4}, []int{3, 2})
	idx, _ := tensorFrom([]int64{0, 1, 2, 0}, []int{4})
	if _, err := EmbeddingRenorm_(w, idx, 5, 2); err != nil {
		t.Fatalf("renorm: %v", err)
	}
	// 行 0：‖(3,4)‖=5 不超（torch 探针恰好 5 不缩 — >maxNorm 才缩）。
	checkPinsF64(t, "row0 kept", []float64{w.Data()[0], w.Data()[1]}, []float64{3, 4}, 0)
	// p=1 探针：[3,4] 1-范数 7 > 5 → ×5/7。
	w1, _ := tensorFrom([]float64{3, 4}, []int{1, 2})
	idx1, _ := tensorFrom([]int64{0, 0}, []int{2})
	if _, err := EmbeddingRenorm_(w1, idx1, 5, 1); err != nil {
		t.Fatalf("renorm p1: %v", err)
	}
	checkPinsF64(t, "p1 row", []float64{w1.Data()[0], w1.Data()[1]}, []float64{2.142857, 2.857143}, 1e-5)
	// 错误路径。
	bad, _ := tensorFrom([]float64{1, 1}, []int{1, 2})
	if _, err := EmbeddingRenorm_(bad, idx1, 0, 2); err == nil {
		t.Fatal("max_norm 0 should error")
	}
	if _, err := EmbeddingRenorm_(bad, idx1, 5, 3); err == nil {
		t.Fatal("norm_type 3 should error")
	}
	idxoob, _ := tensorFrom([]int64{5}, []int{1})
	if _, err := EmbeddingRenorm_(bad, idxoob, 5, 2); err == nil {
		t.Fatal("index out of range should error")
	}
}
