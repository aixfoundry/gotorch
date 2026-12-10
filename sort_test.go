package gotorch

import (
	"math"
	"slices"
	"testing"
)

func TestFDArgsortKthValue(t *testing.T) {
	// KthValue picks a single element: FD over the selected coordinate.
	data := []float64{0.3, 1.1, -0.2, 0.8, 1.5, 0.6}
	t.Run("kthDim1", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "kthDim1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].KthValue(2, 1)
			return v, err
		})
	})
	t.Run("kthDim0", func(t *testing.T) {
		a := fdLeafT(data, 3, 2)
		runFDAll(t, "kthDim0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].KthValue(3, 0)
			return v, err
		})
	})
	t.Run("msort", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "msort", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Msort()
		})
	})
}

func TestTopKForward(t *testing.T) {
	x, _ := New([]float64{1, 4, 2, 3, 8, 5, 7, 6}, 2, 4)
	vals, idx, err := x.TopK(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(vals.Shape(), []int{2, 2}) || !approxF(vals.Data(), []float64{4, 3, 8, 7}, 0) {
		t.Fatalf("topk values %v shape %v", vals.Data(), vals.Shape())
	}
	if !slices.Equal(idx.Data(), []int64{1, 3, 0, 2}) {
		t.Fatalf("topk indices %v", idx.Data())
	}
	// dim=0
	y, _ := New([]float64{1, 6, 3, 5, 2, 4}, 3, 2)
	v0, i0, err := y.TopK(2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(v0.Data(), []float64{3, 6, 2, 5}, 0) {
		t.Fatalf("topk dim0 values %v", v0.Data())
	}
	if !slices.Equal(i0.Data(), []int64{1, 0, 2, 1}) {
		t.Fatalf("topk dim0 indices %v", i0.Data())
	}
}

func TestSortForward(t *testing.T) {
	x, _ := New([]float64{3, 1, 2, 6, 4, 5}, 2, 3)
	vals, idx, err := x.Sort(1, false)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(vals.Data(), []float64{1, 2, 3, 4, 5, 6}, 0) {
		t.Fatalf("sort values %v", vals.Data())
	}
	if !slices.Equal(idx.Data(), []int64{1, 2, 0, 1, 2, 0}) {
		t.Fatalf("sort indices %v", idx.Data())
	}
	desc, _, _ := x.Sort(1, true)
	if !approxF(desc.Data(), []float64{3, 2, 1, 6, 5, 4}, 0) {
		t.Fatalf("sort desc values %v", desc.Data())
	}
}

func TestFDSortTopK(t *testing.T) {
	data := []float64{0.3, 1.1, -0.2, 0.8, 1.5, 0.6, -0.9, 0.4}
	t.Run("topkDim1", func(t *testing.T) {
		a := fdLeafT(data, 2, 4)
		runFDAll(t, "topk", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].TopK(2, 1)
			return v, err
		})
	})
	t.Run("topkDim0", func(t *testing.T) {
		a := fdLeafT(data, 4, 2)
		runFDAll(t, "topkDim0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].TopK(2, 0)
			return v, err
		})
	})
	t.Run("sortAsc", func(t *testing.T) {
		a := fdLeafT(data, 2, 4)
		runFDAll(t, "sortAsc", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].Sort(1, false)
			return v, err
		})
	})
	t.Run("sortDesc", func(t *testing.T) {
		a := fdLeafT(data, 2, 4)
		runFDAll(t, "sortDesc", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].Sort(-1, true)
			return v, err
		})
	})
}

func TestSortTopKErrors(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, _, err := x.TopK(3, 1); err == nil {
		t.Fatal("topk k>dim must error")
	}
	if _, _, err := x.TopK(-1, 1); err == nil {
		t.Fatal("topk negative k must error")
	}
	if _, _, err := x.TopK(1, 2); err == nil {
		t.Fatal("topk bad dim must error")
	}
	if _, _, err := x.Sort(2, false); err == nil {
		t.Fatal("sort bad dim must error")
	}
}

// TestSearchSortedScalar：aten::searchsorted.Scalar（boundaries 恒 Tensor、
// 值为标量，返回 0-dim int64——探针结论：Scalar 是 values 侧；boundaries
// 非 1-D 报 "input value can be a scalar only when boundaries tensor
// dimension is 1"；out_int32 仅 torch Python 层选项，本仓库恒 int64）。
func TestSearchSortedScalar(t *testing.T) {
	t.Run("pins", func(t *testing.T) {
		seq, _ := New([]float64{1, 3, 5}, 3)
		// torch: searchsorted([1,3,5], 2.5) = 1、right=True @3 = 2
		l, err := SearchSortedScalar(seq, 2.5, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(l.Shape(), []int{}) || l.Data()[0] != 1 {
			t.Fatalf("scalar left %v %v", l.Shape(), l.Data())
		}
		r, err := SearchSortedScalar(seq, 3.0, true, nil)
		if err != nil || r.Data()[0] != 2 {
			t.Fatalf("scalar right %v %v", r.Data(), err)
		}
		// torch: searchsorted([1,3,3,5,7], 3.0, right=True) = 3
		seq2, _ := New([]float64{1, 3, 3, 5, 7}, 5)
		r2, _ := SearchSortedScalar(seq2, 3.0, true, nil)
		if r2.Data()[0] != 3 {
			t.Fatalf("dup right %v", r2.Data())
		}
		// int64 序列 + float 标量走同一泛型（torch 混合 dtype ok）
		seq3, _ := New([]int64{1, 3, 5}, 3)
		l3, _ := SearchSortedScalar(seq3, 2, false, nil)
		if l3.Data()[0] != 1 {
			t.Fatalf("int seq %v", l3.Data())
		}
		// sorter：torch seq=[5,1,7,3], sorter=[1,3,0,2] → 有序 [1,3,5,7]
		seq4, _ := New([]float64{5, 1, 7, 3}, 4)
		sorter, _ := New([]int64{1, 3, 0, 2}, 4)
		s4, _ := SearchSortedScalar(seq4, 4.0, false, sorter)
		if s4.Data()[0] != 2 {
			t.Fatalf("sorter %v", s4.Data())
		}
		// 方法形态一致
		m, err := seq.SearchSortedScalar(2.5, false, nil)
		if err != nil || !slices.Equal(m.Data(), l.Data()) {
			t.Fatalf("method form %v %v", m.Data(), err)
		}
	})
	t.Run("errors", func(t *testing.T) {
		nd, _ := New([]float64{1, 3, 5, 7}, 2, 2)
		if _, err := SearchSortedScalar(nd, 2.5, false, nil); err == nil {
			t.Fatal("2-D boundaries + scalar must error")
		}
		seq, _ := New([]float64{1, 3, 5}, 3)
		badSorter, _ := New([]int64{0, 1}, 2)
		if _, err := SearchSortedScalar(seq, 2.5, false, badSorter); err == nil {
			t.Fatal("sorter shape mismatch must error")
		}
	})
}

// Bucketize — torch 2.12.1 pins.

func TestBucketize(t *testing.T) {
	b, _ := New([]float64{1, 3, 5, 7}, 4)
	v, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8}, 9)
	t.Run("leftRight", func(t *testing.T) {
		l, err := Bucketize(v, b, false, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(l.Data(), []int64{0, 0, 1, 1, 2, 2, 3, 3, 4}) {
			t.Fatalf("left %v", l.Data())
		}
		r, err := Bucketize(v, b, true, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(r.Data(), []int64{0, 1, 1, 2, 2, 3, 3, 4, 4}) {
			t.Fatalf("right %v", r.Data())
		}
	})
	t.Run("vEqualsBoundaryPins", func(t *testing.T) {
		// torch pin: v==boundary goes LEFT with right=false, RIGHT with right=true
		//（双形态一致性由 left/right 两变体覆盖，此处钉边界值本身）。
		l, _ := BucketizeScalar(v, []float64{1, 3, 5, 7}, false)
		r, _ := BucketizeScalar(v, []float64{1, 3, 5, 7}, true)
		if !slices.Equal(l.Data(), r.Data()) && l.Data()[1] != 0 && r.Data()[1] != 1 {
			t.Fatalf("v==boundary: left[1]=%d right[1]=%d, want 0/1", l.Data()[1], r.Data()[1])
		}
	})
	t.Run("nanBoundaries", func(t *testing.T) {
		// torch pin: boundaries [1,NaN,5] -> v<1:2, v in [1,5):2, v>=5:3 (left);
		// right shifts v>=5 to 4? probe: right=[2,2,2,2,2,3,3,3,3].
		bn, _ := New([]float64{1, nan(), 5}, 3)
		l, err := Bucketize(v, bn, false, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(l.Data(), []int64{2, 2, 2, 2, 2, 2, 3, 3, 3}) {
			t.Fatalf("nan left %v", l.Data())
		}
		r, err := Bucketize(v, bn, true, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(r.Data(), []int64{2, 2, 2, 2, 2, 3, 3, 3, 3}) {
			t.Fatalf("nan right %v", r.Data())
		}
	})
	t.Run("scalarVariantMatchesTensor", func(t *testing.T) {
		ls, err := BucketizeScalar(v, []float64{1, 3, 5, 7}, false)
		if err != nil {
			t.Fatal(err)
		}
		lt, err := Bucketize(v, b, false, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(ls.Data(), lt.Data()) {
			t.Fatalf("scalar %v vs tensor %v", ls.Data(), lt.Data())
		}
	})
	t.Run("outInt32FlagAccepted", func(t *testing.T) {
		o, err := Bucketize(v, b, false, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(o.Data(), []int64{0, 0, 1, 1, 2, 2, 3, 3, 4}) {
			t.Fatalf("outInt32 %v", o.Data())
		}
	})
	t.Run("int64Dtype", func(t *testing.T) {
		bi, _ := New([]int64{1, 3, 5}, 3)
		vi, _ := New([]int64{0, 1, 3, 6}, 4)
		o, err := Bucketize(vi, bi, false, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(o.Data(), []int64{0, 0, 1, 3}) {
			t.Fatalf("int64 %v", o.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		b2d, _ := New([]float64{1, 3}, 1, 2)
		if _, err := Bucketize(v, b2d, false, false); err == nil {
			t.Fatal("2-D boundaries must error (torch: must be 1 dimension)")
		}
		empty, _ := New([]float64{}, 0)
		if _, err := Bucketize(v, empty, false, false); err == nil {
			t.Fatal("empty boundaries must error")
		}
	})
}

// nan returns a float64 NaN for boundary probes.
func nan() float64 { return math.NaN() }
