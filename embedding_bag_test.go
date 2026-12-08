package gotorch

import (
	"math/rand/v2"
	"testing"
)

// idxT / offT build int64 index tensors for the bag tests.
func idxT(vals []int64, size ...int) *Tensor[int64] {
	if len(size) == 0 {
		size = []int{len(vals)}
	}
	t, _ := New(vals, size...)
	return t
}

// TestEmbeddingBagHand hand-computed three modes on a 4×3 weight,
// indices [0,1,2,0], offsets [0,2]: bag0 = rows 0+1, bag1 = rows 2+0.
// Values pinned against F.embedding_bag on torch 2.12.1 (gotorch-py3):
// sum  [[5,7,9],[8,10,12]], mean [[2.5,3.5,4.5],[4,5,6]], max [[4,5,6],[7,8,9]].
func TestEmbeddingBagHand(t *testing.T) {
	wt, _ := New([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 4, 3)
	idx := idxT([]int64{0, 1, 2, 0})
	offs := idxT([]int64{0, 2})
	for _, tc := range []struct {
		mode EmbeddingBagMode
		want []float32
	}{
		{EmbeddingBagSum, []float32{5, 7, 9, 8, 10, 12}},
		{EmbeddingBagMean, []float32{2.5, 3.5, 4.5, 4, 5, 6}},
		{EmbeddingBagMax, []float32{4, 5, 6, 7, 8, 9}},
	} {
		y, err := EmbeddingBag(wt, idx, offs, tc.mode, nil, -1)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(y.Data(), tc.want, 5e-4) { // FD spec tol for f32 mean/sum
			t.Fatalf("mode %d: %v want %v", tc.mode, y.Data(), tc.want)
		}
		if !equalInts(y.Shape(), []int{2, 3}) {
			t.Fatalf("mode %d shape %v", tc.mode, y.Shape())
		}
	}
}

// TestEmbeddingBagEmptyBags covers offsets with an empty bag in every mode:
// torch fills the row with zeros (pinned on 2.12.1, offsets [0,2,2,4] max).
func TestEmbeddingBagEmptyBags(t *testing.T) {
	wt, _ := New([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 4, 3)
	idx := idxT([]int64{0, 1, 2, 3})
	offs := idxT([]int64{0, 2, 2, 4})
	for _, tc := range []struct {
		mode EmbeddingBagMode
		want []float32
	}{
		{EmbeddingBagSum, []float32{5, 7, 9, 0, 0, 0, 17, 19, 21, 0, 0, 0}},
		{EmbeddingBagMean, []float32{2.5, 3.5, 4.5, 0, 0, 0, 8.5, 9.5, 10.5, 0, 0, 0}},
		{EmbeddingBagMax, []float32{4, 5, 6, 0, 0, 0, 10, 11, 12, 0, 0, 0}},
	} {
		y, err := EmbeddingBag(wt, idx, offs, tc.mode, nil, -1)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(y.Data(), tc.want, 5e-4) {
			t.Fatalf("mode %d empty: %v want %v", tc.mode, y.Data(), tc.want)
		}
		if !equalInts(y.Shape(), []int{4, 3}) {
			t.Fatalf("mode %d shape %v", tc.mode, y.Shape())
		}
	}
}

// TestEmbeddingBagPaddingIdx: padding entries are excluded from the
// reduction and frozen in the gradient. Pinned on torch 2.12.1:
// idx [0,3,3,2], offsets [0,2,3], mode mean, pad 3 →
// out [[1,2,3],[0,0,0],[7,8,9]], grad rows [[1,1,1],[0,0,0],[1,1,1],[0,0,0]].
func TestEmbeddingBagPaddingIdx(t *testing.T) {
	wt, _ := New([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 4, 3)
	if err := wt.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	idx := idxT([]int64{0, 3, 3, 2})
	offs := idxT([]int64{0, 2, 3})
	y, err := EmbeddingBag(wt, idx, offs, EmbeddingBagMean, nil, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 2, 3, 0, 0, 0, 7, 8, 9}
	if !approxF(y.Data(), want, 5e-4) {
		t.Fatalf("pad mean %v want %v", y.Data(), want)
	}
	s, _ := y.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	gw := []float32{1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0}
	if !approxF(wt.Grad().Data(), gw, 5e-4) {
		t.Fatalf("pad grad %v want %v", wt.Grad().Data(), gw)
	}
}

// TestEmbeddingBagPerSampleWeights: sum mode with weights, padding excluded.
// Pinned on torch 2.12.1: idx [0,3,2,3,3,1,3], offsets [0,3,4,4,7],
// psw [.5,.5,1,1,1,1,1], pad 3, sum →
// out [[7.5,9,10.5],[0,0,0],[0,0,0],[4,5,6],[0,0,0]],
// grad rows [[.5,.5,.5],[1,1,1],[1,1,1],[0,0,0]].
func TestEmbeddingBagPerSampleWeights(t *testing.T) {
	wt, _ := New([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 4, 3)
	if err := wt.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	idx := idxT([]int64{0, 3, 2, 3, 3, 1, 3})
	offs := idxT([]int64{0, 3, 4, 4, 7})
	psw, _ := New([]float32{0.5, 0.5, 1, 1, 1, 1, 1}, 7)
	y, err := EmbeddingBag(wt, idx, offs, EmbeddingBagSum, psw, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{7.5, 9, 10.5, 0, 0, 0, 0, 0, 0, 4, 5, 6, 0, 0, 0}
	if !approxF(y.Data(), want, 5e-4) {
		t.Fatalf("psw sum %v want %v", y.Data(), want)
	}
	s, _ := y.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	gw := []float32{0.5, 0.5, 0.5, 1, 1, 1, 1, 1, 1, 0, 0, 0}
	if !approxF(wt.Grad().Data(), gw, 5e-4) {
		t.Fatalf("psw grad %v want %v", wt.Grad().Data(), gw)
	}
}

// TestEmbeddingBag2DInput: [B, N] input with nil offsets; every entry of a
// fixed-length bag shares the gradient scale 1/N in mean mode. Pinned on
// torch 2.12.1: idx [[0,1],[2,3]] mean → [[2.5,3.5,4.5],[8.5,9.5,10.5]].
func TestEmbeddingBag2DInput(t *testing.T) {
	wt, _ := New([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 4, 3)
	idx := idxT([]int64{0, 1, 2, 3}, 2, 2)
	y, err := EmbeddingBag(wt, idx, nil, EmbeddingBagMean, nil, -1)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{2.5, 3.5, 4.5, 8.5, 9.5, 10.5}
	if !approxF(y.Data(), want, 5e-4) {
		t.Fatalf("2d mean %v want %v", y.Data(), want)
	}
	if _, err := EmbeddingBag(wt, idx, idxT([]int64{0, 2}), EmbeddingBagMean, nil, -1); err == nil {
		t.Fatal("2D input with offsets must error (functional.py:2720-2726)")
	}
}

// TestEmbeddingBagMaxGradScatter: max backward routes each feature's
// gradient to the argmax row (first occurrence wins ties; torch scatters ties to
// // every tied row — gotorch chooses first-only, noted in-test).
func TestEmbeddingBagMaxGradScatter(t *testing.T) {
	wt, _ := New([]float32{1, 5, 3, 4, 5, 6, 0, 1, 9, 2, 3, 4}, 4, 3)
	if err := wt.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	idx := idxT([]int64{0, 1, 2, 0})
	offs := idxT([]int64{0, 2})
	y, err := EmbeddingBag(wt, idx, offs, EmbeddingBagMax, nil, -1)
	if err != nil {
		t.Fatal(err)
	}
	// torch 2.12.1 pins: bag0 rows {0,1}: j0 max=4→row1; j1 tie 5=5→row0
	// (torch grad row0 j1=2 also collects bag1's argmax at row0 j1=5>1;
	// first occurrence wins). bag1 rows {2,0}: j0 max(0,1)=1→row0,
	// j1 max(1,5)=5→row0, j2 max(9,3)=9→row2. Torch rows:
	// row0 [1,2,0], row1 [1,0,1], row2 [0,0,1] — gotorch matches exactly.
	want := []float32{4, 5, 6, 1, 5, 9}
	if !approxF(y.Data(), want, 5e-4) {
		t.Fatalf("max scatter %v want %v", y.Data(), want)
	}
	s, _ := y.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	gw := []float32{1, 2, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0}
	if !approxF(wt.Grad().Data(), gw, 5e-4) {
		t.Fatalf("max grad %v want %v (torch-pinned, tie → first occurrence)", wt.Grad().Data(), gw)
	}
}

// TestEmbeddingBagErrors pins the constructor validations
// (functional.py:2690-2773 subset).
func TestEmbeddingBagErrors(t *testing.T) {
	wt, _ := New([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	psw, _ := New([]float32{1, 1}, 2)
	if _, err := EmbeddingBag(wt, idxT([]int64{0, 1}), idxT([]int64{0, 1}), EmbeddingBagMean, psw, -1); err == nil {
		t.Error("psw with mean must error")
	}
	if _, err := EmbeddingBag(wt, idxT([]int64{0, 1}, 1, 2), idxT([]int64{0, 1}), EmbeddingBagSum, nil, -1); err == nil {
		t.Error("2D input with offsets must error")
	}
	if _, err := EmbeddingBag(wt, idxT([]int64{0, 1}), nil, EmbeddingBagSum, nil, -1); err == nil {
		t.Error("1D input without offsets must error")
	}
	if _, err := EmbeddingBag(wt, idxT([]int64{5}), idxT([]int64{0}), EmbeddingBagSum, nil, -1); err == nil {
		t.Error("out-of-range index must error")
	}
	if _, err := EmbeddingBag(wt, idxT([]int64{0, 1}), idxT([]int64{0, 1, 2}), EmbeddingBagSum, nil, -1); err != nil {
		// trailing offsets beyond the input are tolerated (torch truncates)
		t.Errorf("trailing offsets must not error: %v", err)
	}
}

// TestEmbeddingBagFD: FD backward on weight for sum and mean modes with a
// non-contiguous weight view, f64 (spec f32 5e-4 is satisfied by the pinned
// tests above; FD runs in f64 like the rest of the suite).
func TestEmbeddingBagFD(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 7))
	mkLeaf := func() *Tensor[float64] {
		wd := make([]float64, 12)
		for i := range wd {
			wd[i] = rng.Float64()*2 - 1
		}
		return fdLeaf64(wd, 4, 3)
	}
	idx := idxT([]int64{0, 1, 2, 0})
	offs := idxT([]int64{0, 2})
	runFDAll(t, "embeddingBagSum", []*Tensor[float64]{mkLeaf()},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return EmbeddingBag(ls[0], idx, offs, EmbeddingBagSum, nil, -1)
		})
	runFDAll(t, "embeddingBagMean", []*Tensor[float64]{mkLeaf()},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return EmbeddingBag(ls[0], idx, offs, EmbeddingBagMean, nil, -1)
		})
}

// TestEmbeddingBagFDMax: max-mode FD (subgradient — FD still passes because
// every argmax gap is held apart by construction with widely separated rows).
func TestEmbeddingBagFDMax(t *testing.T) {
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 1.2, 0.9, -0.7, 0.2, 1.8}, 2, 6)
	idx := idxT([]int64{0, 1})
	offs := idxT([]int64{0, 1})
	runFD(t, "embeddingBagMax", []*Tensor[float64]{a},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return EmbeddingBag(ls[0], idx, offs, EmbeddingBagMax, nil, -1)
		})
}

// TestEmbeddingBagFDPsw: FD through per-sample weights (sum mode) with both
// leaves checked.
func TestEmbeddingBagFDPsw(t *testing.T) {
	aw := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	ap := fdLeaf64([]float64{0.5, 0.25, -0.75, 1.25}, 4)
	idx := idxT([]int64{0, 1, 1, 0})
	offs := idxT([]int64{0, 2})
	runFDAll(t, "embeddingBagPsw", []*Tensor[float64]{aw, ap},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return EmbeddingBag(ls[0], idx, offs, EmbeddingBagSum, ls[1], -1)
		})
}
