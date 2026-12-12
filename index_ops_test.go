package gotorch

import (
	"slices"
	"testing"
)

func int64T(t *testing.T, data []int64, size ...int) *Tensor[int64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func TestIndexSelectForwardBackward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	t.Run("dim0", func(t *testing.T) {
		idx := int64T(t, []int64{1, 0, 1}, 3)
		out, err := IndexSelect(x, 0, idx)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{3, 3}) || !approxF(out.Data(), []float64{4, 5, 6, 1, 2, 3, 4, 5, 6}, 0) {
			t.Fatalf("index_select dim0 %v shape %v", out.Data(), out.Shape())
		}
	})
	t.Run("dim1negative", func(t *testing.T) {
		idx := int64T(t, []int64{2, 0}, 2)
		out, err := IndexSelect(x, -1, idx)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{3, 1, 6, 4}, 0) {
			t.Fatalf("index_select dim-1 %v shape %v", out.Data(), out.Shape())
		}
	})
	t.Run("backwardAggregates", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
		idx := int64T(t, []int64{0, 0, 1}, 3)
		out, _ := IndexSelect(a, 0, idx)
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !approxF(a.Grad().Data(), []float64{2, 2, 1, 1}, 0) {
			t.Fatalf("index_select grad %v", a.Grad().Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := IndexSelect(x, 2, int64T(t, []int64{0}, 1)); err == nil {
			t.Fatal("bad dim must error")
		}
		if _, err := IndexSelect(x, -3, int64T(t, []int64{0}, 1)); err == nil {
			t.Fatal("negative out-of-range dim must error")
		}
		if _, err := IndexSelect(x, 0, int64T(t, []int64{0, 1}, 1, 2)); err == nil {
			t.Fatal("non 1-D indices must error")
		}
		if _, err := IndexSelect(x, 0, int64T(t, []int64{5}, 1)); err == nil {
			t.Fatal("out-of-range index must error")
		}
	})
}

func TestGatherForwardBackward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	t.Run("dim1", func(t *testing.T) {
		idx := int64T(t, []int64{0, 2, 1, 0}, 2, 2)
		out, err := Gather(x, 1, idx)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{1, 3, 5, 4}, 0) {
			t.Fatalf("gather dim1 %v shape %v", out.Data(), out.Shape())
		}
	})
	t.Run("backwardAggregates", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		idx := int64T(t, []int64{0, 0, 0, 0}, 2, 2)
		out, _ := Gather(a, 1, idx)
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !approxF(a.Grad().Data(), []float64{2, 0, 0, 2, 0, 0}, 0) {
			t.Fatalf("gather grad %v", a.Grad().Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := Gather(x, 0, int64T(t, []int64{0, 0, 0}, 3)); err == nil {
			t.Fatal("rank mismatch must error")
		}
		if _, err := Gather(x, 1, int64T(t, []int64{0, 5}, 1, 2)); err == nil {
			t.Fatal("out-of-range index must error")
		}
		big, _ := New(make([]int64, 16), 4, 4)
		if _, err := Gather(x, 0, big); err == nil {
			t.Fatal("index dim larger than x must error")
		}
	})
}

func TestFDIndexOps(t *testing.T) {
	data := []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}
	t.Run("indexSelectDim0", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		idx := int64T(t, []int64{1, 0}, 2)
		runFDAll(t, "indexSelect", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return IndexSelect(ls[0], 0, idx)
		})
	})
	t.Run("indexSelectDim1", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		idx := int64T(t, []int64{2, 0}, 2)
		runFDAll(t, "indexSelect1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return IndexSelect(ls[0], 1, idx)
		})
	})
	t.Run("gatherDim0", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		idx := int64T(t, []int64{1, 0, 1, 0, 1, 0}, 2, 3)
		runFDAll(t, "gather0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Gather(ls[0], 0, idx)
		})
	})
	t.Run("gatherDim1WithRepeat", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		idx := int64T(t, []int64{0, 0, 2, 2}, 2, 2)
		runFDAll(t, "gather1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Gather(ls[0], 1, idx)
		})
	})
}

// TestIndexFill: 手算 forward + backward（含 dup 索引：写同值无歧义，
// backward 的 index 位置恒 0，dup 不叠加）。
func TestIndexFill(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	idx, _ := New([]int64{0, 2}, 2)
	out, err := x.IndexFill(1, idx, 9)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{9, 2, 9, 9, 5, 9}, 0) {
		t.Fatalf("index_fill %v", out.Data())
	}
	// dup 索引 forward：同值重复写，结果一致。
	idxDup, _ := New([]int64{1, 1}, 2)
	outDup, err := x.IndexFill(1, idxDup, 5)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(outDup.Data(), []float64{1, 5, 3, 4, 5, 6}, 0) {
		t.Fatalf("index_fill dup %v", outDup.Data())
	}
	// backward：leaf 上建图，seed 全 1；index 位置 0，其余 1。
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	g, err := a.IndexFill(1, idx, 9)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](2, 3)
	if err := g.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{0, 1, 0, 0, 1, 0}, 0) {
		t.Fatalf("index_fill grad %v", a.Grad().Data())
	}
	// dup 索引 backward：同预期（index 位置 0，无歧义叠加）。新 leaf，
	// 避免与上一个 backward 的梯度累加。
	b := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	g2, err := b.IndexFill(1, idxDup, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := g2.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !approxF(b.Grad().Data(), []float64{1, 0, 1, 1, 0, 1}, 0) {
		t.Fatalf("index_fill dup grad %v", b.Grad().Data())
	}
	// dim=0 与负 dim。
	idx0, _ := New([]int64{1}, 1)
	out0, err := x.IndexFill(-2, idx0, -1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out0.Data(), []float64{1, 2, 3, -1, -1, -1}, 0) {
		t.Fatalf("index_fill dim0 %v", out0.Data())
	}
	// 越界报错。
	idxBad, _ := New([]int64{3}, 1)
	if _, err := x.IndexFill(1, idxBad, 0); err == nil {
		t.Fatal("out-of-range index must error")
	}
}

// TestTakeAlongDim: 对照 aten take_along_dim 手算 + dup 索引 scatter-add。
func TestTakeAlongDim(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	idx, _ := New([]int64{0, 2, 1, 1}, 2, 2)
	out, err := TakeAlongDim[float64](x, idx, 1)
	if err != nil {
		t.Fatal(err)
	}
	// row0: [x00,x02]=[1,3]; row1: [x11,x11]=[5,5]。
	if !approxF(out.Data(), []float64{1, 3, 5, 5}, 0) {
		t.Fatalf("take_along_dim %v", out.Data())
	}
	// dim=0，index (2,1) 形状 [2,1]（非 d 维广播为 stride-0，输出 (2,3)）。
	idx0, _ := New([]int64{1, 0}, 2, 1)
	out0, err := TakeAlongDim[float64](x, idx0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out0.Shape(), []int{2, 3}) {
		t.Fatalf("take_along_dim dim0 shape %v", out0.Shape())
	}
	if !approxF(out0.Data(), []float64{4, 5, 6, 1, 2, 3}, 0) {
		t.Fatalf("take_along_dim dim0 %v", out0.Data())
	}
	// backward + dup 索引：g 全 1，dup 位置 scatter-add 累加 2。
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	idxDup, _ := New([]int64{0, 0, 2, 2}, 2, 2)
	g, err := TakeAlongDim[float64](a, idxDup, 1)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](2, 2)
	if err := g.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{2, 0, 0, 2, 0, 0}, 0) {
		t.Fatalf("take dup grad %v", a.Grad().Data())
	}
	// 越界报错。
	idxBad, _ := New([]int64{0, 3}, 2, 1)
	if _, err := TakeAlongDim[float64](x, idxBad, 1); err == nil {
		t.Fatal("out-of-range index must error")
	}
}

// IndexPut — torch 2.12.1 钉值：覆盖/累加，重复索引梯度未定义（此处只用
// 无重复场景，见实现注释）。

func TestIndexPut(t *testing.T) {
	t.Run("overwrite", func(t *testing.T) {
		// torch pin: zeros(3).index_put([0,2,2],[1,2,3]) -> [1,0,3]（重复索引
		// 后写胜出）；无重复场景 zeros(3).index_put([0,2],[5,6]) -> [5,0,6]。
		x := mustZeros(3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 2}, 2)}
		v, _ := New([]float64{5, 6}, 2)
		y, err := IndexPut(x, idx, v, false)
		if err != nil {
			t.Fatal(err)
		}
		if !appx(y.Data(), []float64{5, 0, 6}, 0) {
			t.Fatalf("overwrite %v", y.Data())
		}
		if !appx(x.Data(), []float64{0, 0, 0}, 0) {
			t.Fatal("index_put must not modify base")
		}
	})
	t.Run("accumulate", func(t *testing.T) {
		// torch pin: zeros(3).index_put([0,2,2],[1,2,3],accumulate=true) -> [1,0,5].
		x := mustZeros(3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 2, 2}, 3)}
		v, _ := New([]float64{1, 2, 3}, 3)
		y, err := IndexPut(x, idx, v, true)
		if err != nil {
			t.Fatal(err)
		}
		if !appx(y.Data(), []float64{1, 0, 5}, 0) {
			t.Fatalf("accumulate %v", y.Data())
		}
	})
	t.Run("twoIndices2d", func(t *testing.T) {
		// torch pin: zeros(2,3).index_put([[0,1],[2,0]],[1,2]) -> [[0,0,1],[2,0,0]].
		x := mustZeros(2, 3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 1}, 2), int64T(t, []int64{2, 0}, 2)}
		v, _ := New([]float64{1, 2}, 2)
		y, err := IndexPut(x, idx, v, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 2, 0, 0}
		if !appx(y.Data(), want, 0) {
			t.Fatalf("2d %v", y.Data())
		}
	})
	t.Run("scalarValuesBroadcast", func(t *testing.T) {
		// torch pin: values 0-D 广播到 region。
		x := mustZeros(3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 2}, 2)}
		v, _ := New([]float64{7})
		y, err := IndexPut(x, idx, v, false)
		if err != nil {
			t.Fatal(err)
		}
		if !appx(y.Data(), []float64{7, 0, 7}, 0) {
			t.Fatalf("scalar v %v", y.Data())
		}
	})
	t.Run("backwardOverwrite", func(t *testing.T) {
		// torch pin（无重复索引）: grad_x 在被写位置为 0，其余 1；grad_v = 1。
		a := fdLeafT([]float64{1, 2, 3, 4}, 4)
		idx := []*Tensor[int64]{int64T(t, []int64{1, 3}, 2)}
		v := fdLeafT([]float64{5, 6}, 2)
		y, err := IndexPut(a, idx, v, false)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !appx(a.Grad().Data(), []float64{1, 0, 1, 0}, 0) {
			t.Fatalf("grad_x %v", a.Grad().Data())
		}
		if !appx(v.Grad().Data(), []float64{1, 1}, 0) {
			t.Fatalf("grad_v %v", v.Grad().Data())
		}
	})
	t.Run("backwardAccumulate", func(t *testing.T) {
		// torch pin: accumulate=true 恒 scatter-add，重复索引也累加。
		a := fdLeafT([]float64{1, 2, 3}, 3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 2, 2}, 3)}
		v := fdLeafT([]float64{1, 2, 3}, 3)
		y, err := IndexPut(a, idx, v, true)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !appx(a.Grad().Data(), []float64{1, 1, 1}, 0) {
			t.Fatalf("grad_x %v", a.Grad().Data())
		}
		if !appx(v.Grad().Data(), []float64{1, 1, 1}, 0) {
			t.Fatalf("grad_v %v", v.Grad().Data())
		}
	})
	t.Run("fdOverwrite", func(t *testing.T) {
		a := fdLeafT([]float64{0.5, -1, 2, 3.5}, 4)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 3}, 2)}
		b := fdLeafT([]float64{1.5, -2}, 2)
		runFDAll(t, "IndexPut", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return IndexPut(ls[0], idx, ls[1], false)
		})
	})
	t.Run("errors", func(t *testing.T) {
		x := mustZeros(3)
		v, _ := New([]float64{1, 2})
		if _, err := IndexPut(x, nil, v, false); err == nil {
			t.Fatal("empty indices must error")
		}
		badIdx := []*Tensor[int64]{int64T(t, []int64{0, 1, 2, 3}, 4)}
		if _, err := IndexPut(x, badIdx, v, false); err == nil {
			t.Fatal("index out of dim range must error")
		}
		badVals := []*Tensor[int64]{int64T(t, []int64{0, 2}, 2)}
		v3, _ := New([]float64{1, 2, 3}, 3)
		if _, err := IndexPut(x, badVals, v3, false); err == nil {
			t.Fatal("values shape mismatch must error")
		}
		i2d := []*Tensor[int64]{int64T(t, []int64{0, 1, 1, 0}, 2, 2)}
		if _, err := IndexPut(x, i2d, v, false); err == nil {
			t.Fatal("2-D index tensor must error")
		}
	})
}

// mustZeros builds a zero tensor of the given shape (test helper).
func mustZeros(size ...int) *Tensor[float64] {
	x, err := Zeros[float64](size...)
	if err != nil {
		panic(err)
	}
	return x
}

func mfIdx(t *testing.T, data []int64, size ...int) *Tensor[int64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestIndexFillTDim: 探针 index_fill_.int_Tensor dim0 idx=[1] v=7 →
// [[1,1,1],[7,7,7]]；rank-1 value 报错；.int_Scalar 薄壳与 IndexFill 一致。
func TestIndexFillTDim(t *testing.T) {
	x := mfF(t, []float64{1, 1, 1, 1, 1, 1}, 2, 3)
	v := Scalar(7.0)
	out, err := x.IndexFillTDim(0, mfIdx(t, []int64{1}, 1), v)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Data(), []float64{1, 1, 1, 7, 7, 7}) {
		t.Fatalf("index_fill_.int_Tensor %v", out.Data())
	}
	v1, _ := New([]float64{7}, 1)
	if _, err := x.IndexFillTDim(0, mfIdx(t, []int64{1}, 1), v1); err == nil {
		t.Fatal("rank-1 value must error")
	}
	sd, err := x.IndexFillSDim(1, mfIdx(t, []int64{0, 2}, 2), -1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sd.Data(), []float64{-1, 1, -1, -1, 1, -1}) {
		t.Fatalf("index_fill_.int_Scalar %v", sd.Data())
	}
}

// TestPutPins: 探针 put [1,3] v=[10,20] → [0,10,2,20,4,5]、返回拷贝；put_
// 返回 self；accumulate [1,1]+[10,20] → 位 1 = 31；负索引 [-1] → 末位；
// 越界报 "out of range: tried to access index 7 on a tensor of 6 elements."；
// values numel 失配报错；backward torch pin x=[1,0,1,…]（FD 只验未写位）。
func TestPutPins(t *testing.T) {
	x := mfF(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	idx := mfIdx(t, []int64{1, 3}, 2)
	v := mfF(t, []float64{10, 20}, 2)
	out, err := x.Put(idx, v, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Data(), []float64{0, 10, 2, 20, 4, 5}) {
		t.Fatalf("put %v", out.Data())
	}
	if x.Data()[1] != 1 {
		t.Fatal("put must return a copy")
	}
	// accumulate：重复位累加（探针 [1,1]+[10,20] → 31）。
	xa := mfF(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	oa, err := xa.Put(mfIdx(t, []int64{1, 1}, 2), mfF(t, []float64{10, 20}, 2), true)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(oa.Data(), []float64{0, 31, 2, 3, 4, 5}) {
		t.Fatalf("put acc %v", oa.Data())
	}
	// 负索引折叠（探针 [-1] → 99 在末位）。
	xn := mfF(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	on, err := xn.Put(mfIdx(t, []int64{-1}, 1), mfF(t, []float64{99}, 1), false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(on.Data(), []float64{0, 1, 2, 3, 4, 99}) {
		t.Fatalf("put neg %v", on.Data())
	}
	// 越界/失配报错（torch 文本）。
	if _, err := x.Put(mfIdx(t, []int64{7}, 1), mfF(t, []float64{1}, 1), false); err == nil {
		t.Fatal("put oob must error")
	}
	if _, err := x.Put(idx, mfF(t, []float64{10}, 1), false); err == nil {
		t.Fatal("put vlen must error")
	}
	// 2-D flat 索引（探针 [1,4] → [[0,-1,2],[3,-2,5]]）。
	p2 := mfF(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	o2, err := p2.Put(mfIdx(t, []int64{1, 4}, 2), mfF(t, []float64{-1, -2}, 2), false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o2.Data(), []float64{0, -1, 2, 3, -2, 5}) {
		t.Fatalf("put 2d %v", o2.Data())
	}
	// put_ 返回 self。
	xp := mfF(t, []float64{0, 1, 2}, 3)
	ret, err := xp.PutInplace(mfIdx(t, []int64{0}, 1), mfF(t, []float64{9}, 1), false)
	if err != nil || ret != xp || xp.Data()[0] != 9 {
		t.Fatalf("put_ self=%v data=%v err=%v", ret == xp, xp.Data(), err)
	}
	// FD：values 与 x 的未写位（torch pin [1,0,1,…]）。
	leaf := fdLeafT([]float64{0.3, 1.4, -0.2, 0.8, -0.5, 2.1}, 6)
	runFDAll(t, "put", []*Tensor[float64]{leaf, fdLeafT([]float64{0.7, 1.9}, 2)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Put(ls[0], mfIdx(t, []int64{1, 3}, 2), ls[1], false)
	})
}

// TestIndexFillBackwardOffsetSeed：backward 收到连续 offset-view 梯度种子时
// 必须加 Offset 读（torch 2.12.1 探针 p8.py：全 1 offset 种子 → 每行
// [1,0,1,0,1,1]——mask 列 1/3，其余透传种子；修复前读错位得哨兵值）。
func TestIndexFillBackwardOffsetSeed(t *testing.T) {
	ones, err := Zeros[float64](8, 6)
	if err != nil {
		t.Fatal(err)
	}
	for i := range ones.Impl.Data {
		ones.Impl.Data[i] = 1
	}
	seed, err := ones.Narrow(0, 2, 4) // [4,6] 连续 offset 视图，Offset=12
	if err != nil {
		t.Fatal(err)
	}
	if seed.Impl.Offset == 0 || !seed.Impl.Contig {
		t.Fatalf("seed must be a contiguous offset view, offset %d contig %v", seed.Impl.Offset, seed.Impl.Contig)
	}
	x := fdLeafT([]float64{
		0, 1, 2, 3, 4, 5,
		6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17,
		18, 19, 20, 21, 22, 23,
	}, 4, 6)
	idx := mfIdx(t, []int64{1, 3}, 2)
	y, err := x.IndexFill(1, idx, -7.0)
	if err != nil {
		t.Fatal(err)
	}
	if err := y.Backward(seed); err != nil {
		t.Fatal(err)
	}
	want := []float64{
		1, 0, 1, 0, 1, 1,
		1, 0, 1, 0, 1, 1,
		1, 0, 1, 0, 1, 1,
		1, 0, 1, 0, 1, 1,
	}
	if !approxF(x.Grad().Data(), want, 0) {
		t.Fatalf("idxfill offset-seed grad %v, want %v", x.Grad().Data(), want)
	}
}
