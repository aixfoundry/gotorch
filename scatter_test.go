package gotorch

import (
	"errors"
	"slices"
	"testing"
)

// TestScatterFamily forward values plus duplicate-index gradient semantics.
func TestScatterFamily(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4}, 2, 2)

	t.Run("indexAddForward", func(t *testing.T) {
		idx := int64T(t, []int64{1, 0, 1}, 3)
		src := f64T(t, []float64{10, 20, 30, 40, 50, 60}, 3, 2)
		out, err := IndexAdd(x, 0, idx, src)
		if err != nil {
			t.Fatal(err)
		}
		// idx=[1,0,1]：row0 += src row1 [30,40]；row1 += src row0 + row2
		if !approxF(out.Data(), []float64{31, 42, 63, 84}, 0) {
			t.Fatalf("index_add %v", out.Data())
		}
	})
	t.Run("indexAddDupGrad", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
		idx := int64T(t, []int64{1, 1, 0}, 3)
		src := f64T(t, []float64{1, 1, 1, 1, 1, 1}, 3, 2)
		out, _ := IndexAdd(a, 0, idx, src)
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// x 梯度恒等（out 处处含 x）；source 侧 gather：dup 索引行的 src
		// 份数累加，每行 = ind 中该行号出现次数。
		if !approxF(a.Grad().Data(), []float64{1, 1, 1, 1}, 0) {
			t.Fatalf("index_add x grad %v", a.Grad().Data())
		}
	})
	t.Run("scatterForward", func(t *testing.T) {
		idx := int64T(t, []int64{1, 0}, 2)
		src := f64T(t, []float64{10, 20, 30, 40}, 2, 2)
		out, err := Scatter(x, 0, idx, src)
		if err != nil {
			t.Fatal(err)
		}
		// row0 ← src row1 [30,40]（idx 0），row1 ← src row0 [10,20]（idx 1）
		if !approxF(out.Data(), []float64{30, 40, 10, 20}, 0) {
			t.Fatalf("scatter %v", out.Data())
		}
	})
	t.Run("scatterDupLastWrite", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
		idx := int64T(t, []int64{0, 0}, 2)
		src := fdLeafT([]float64{10, 20, 30, 40}, 2, 2)
		out, _ := Scatter(a, 0, idx, src)
		// 前向 last-write：row0 = src row1 = [30,40]
		if !approxF(out.Data(), []float64{30, 40, 3, 4}, 0) {
			t.Fatalf("scatter dup fwd %v", out.Data())
		}
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// src 侧只有最后写入的 row1 收到梯度；x 侧未覆盖位置直传。
		if !approxF(src.Grad().Data(), []float64{0, 0, 1, 1}, 0) {
			t.Fatalf("scatter src grad %v", src.Grad().Data())
		}
		if !approxF(a.Grad().Data(), []float64{0, 0, 1, 1}, 0) {
			t.Fatalf("scatter x grad %v", a.Grad().Data())
		}
	})
	t.Run("scatterAddForward", func(t *testing.T) {
		idx := int64T(t, []int64{1, 1, 0}, 3)
		src := f64T(t, []float64{10, 20, 30, 40, 50, 60}, 3, 2)
		out, err := ScatterAdd(x, 0, idx, src)
		if err != nil {
			t.Fatal(err)
		}
		// idx=[1,1,0]：src row0/row1 加到 x row1、src row2 加到 x row0。
		if !approxF(out.Data(), []float64{51, 62, 43, 64}, 0) {
			t.Fatalf("scatter_add %v", out.Data())
		}
	})
	t.Run("scatterAddDupGrad", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
		b := fdLeafT([]float64{10, 20, 30, 40, 50, 60}, 3, 2)
		idx := int64T(t, []int64{1, 1, 0}, 3)
		out, _ := ScatterAdd(a, 0, idx, b)
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// x 梯度恒等；src 梯度 = g 沿 dim 的 index_select（每 src 行收
		// g[ind[k]] 一份，全 1 g 下全 1）。
		if !approxF(a.Grad().Data(), []float64{1, 1, 1, 1}, 0) {
			t.Fatalf("scatter_add x grad %v", a.Grad().Data())
		}
		if !approxF(b.Grad().Data(), []float64{1, 1, 1, 1, 1, 1}, 0) {
			t.Fatalf("scatter_add src grad %v", b.Grad().Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		idx2d := int64T(t, []int64{0, 0}, 1, 2)
		src := f64T(t, make([]float64, 4), 2, 2)
		if _, err := Scatter(x, 5, int64T(t, []int64{0}, 1), src); err == nil {
			t.Fatal("bad dim must error")
		}
		if _, err := ScatterAdd(x, 0, idx2d, src); err == nil {
			t.Fatal("2-D index must error")
		}
		if _, err := Scatter(x, 0, int64T(t, []int64{9}, 1), src); err == nil {
			t.Fatal("out-of-range index must error")
		}
		badSrc := f64T(t, make([]float64, 6), 3, 2)
		if _, err := Scatter(x, 0, int64T(t, []int64{0, 1}, 2), badSrc); err == nil {
			t.Fatal("wrong src shape must error")
		}
	})
}

// TestFDScatterFamily FD checks through the finite-difference lens
// (dup indices included; Scatter's last-write backward is exact).
func TestFDScatterFamily(t *testing.T) {
	idxDup := int64T(t, []int64{1, 0, 1}, 3)
	idxNo := int64T(t, []int64{0, 1}, 2)
	t.Run("indexAddDup", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		srcData := []float64{0.5, 0.4, -0.9, 1.3, 0.2, 0.5}
		runFDAll(t, "indexAddDup", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			src, err := New(append([]float64{}, srcData...), 3, 2)
			if err != nil {
				return nil, err
			}
			return IndexAdd(ls[0], 0, idxDup, src)
		})
	})
	t.Run("indexAddSrcSide", func(t *testing.T) {
		b := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 3, 2)
		runFDAll(t, "indexAddSrcSide", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			x := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
			return IndexAdd(x, 0, idxDup, ls[0])
		})
	})
	t.Run("scatterNoDup", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		runFDAll(t, "scatterNoDup", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			src := ls[0].Clone()
			return Scatter(ls[0], 0, idxNo, src)
		})
	})
	t.Run("scatterAddDup", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		srcData := []float64{0.5, 0.4, -0.9, 1.3, 0.2, 0.5}
		runFDAll(t, "scatterAddDup", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			src, err := New(append([]float64{}, srcData...), 3, 2)
			if err != nil {
				return nil, err
			}
			return ScatterAdd(ls[0], 0, idxDup, src)
		})
	})
	t.Run("scatterAddSrcSide", func(t *testing.T) {
		b := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 3, 2)
		runFDAll(t, "scatterAddSrc", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			x := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
			return ScatterAdd(x, 0, idxDup, ls[0])
		})
	})
}

// TestBitwiseOps int64 与 bool 两 dtype 手算精确值。
func TestBitwiseOps(t *testing.T) {
	t.Run("int64", func(t *testing.T) {
		a := int64T(t, []int64{0b1100, 0b1010, -3}, 3)
		b := int64T(t, []int64{0b1010, 0b0110, 5}, 3)
		and, err := BitwiseAnd(a, b)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(and.Data(), []int64{0b1000, 0b0010, 5}) {
			t.Fatalf("and %v", and.Data())
		}
		or, _ := BitwiseOr(a, b)
		if !slices.Equal(or.Data(), []int64{0b1110, 0b1110, -3}) {
			t.Fatalf("or %v", or.Data())
		}
		xor, _ := BitwiseXor(a, b)
		if !slices.Equal(xor.Data(), []int64{0b0110, 0b1100, -8}) {
			t.Fatalf("xor %v", xor.Data())
		}
	})
	t.Run("bool", func(t *testing.T) {
		a, _ := New([]bool{true, true, false, false}, 2, 2)
		b, _ := New([]bool{true, false, true, false}, 2, 2)
		and, err := BitwiseAnd(a, b)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(and.Data(), []bool{true, false, false, false}) {
			t.Fatalf("bool and %v", and.Data())
		}
		or, _ := BitwiseOr(a, b)
		if !slices.Equal(or.Data(), []bool{true, true, true, false}) {
			t.Fatalf("bool or %v", or.Data())
		}
		xor, _ := BitwiseXor(a, b)
		if !slices.Equal(xor.Data(), []bool{false, true, true, false}) {
			t.Fatalf("bool xor %v", xor.Data())
		}
	})
	t.Run("floatRejected", func(t *testing.T) {
		a := f64T(t, []float64{1, 2}, 2)
		if _, err := BitwiseAnd(a, a); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("float bitwise must error, got %v", err)
		}
	})
}

// TestBincountOneHot hand-computed non-gradient values.
func TestBincountOneHot(t *testing.T) {
	t.Run("bincount", func(t *testing.T) {
		x := int64T(t, []int64{1, 1, 2, 3, 3, 3}, 6)
		bc, err := Bincount(x, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(bc.Shape(), []int{4}) || !slices.Equal(bc.Data(), []int64{0, 2, 1, 3}) {
			t.Fatalf("bincount %v %v", bc.Shape(), bc.Data())
		}
		// minlength 补零。
		bc5, _ := Bincount(x, 6)
		if !slices.Equal(bc5.Data(), []int64{0, 2, 1, 3, 0, 0}) {
			t.Fatalf("bincount minlength %v", bc5.Data())
		}
	})
	t.Run("bincountErrors", func(t *testing.T) {
		if _, err := Bincount(int64T(t, []int64{1, -1}, 2), 0); err == nil {
			t.Fatal("negative value must error")
		}
		if _, err := Bincount(int64T(t, []int64{1, 2}, 1, 2), 0); err == nil {
			t.Fatal("2-D input must error")
		}
		if _, err := Bincount(int64T(t, []int64{1}, 1), -1); err == nil {
			t.Fatal("negative minlength must error")
		}
	})
	t.Run("oneHot", func(t *testing.T) {
		x := int64T(t, []int64{0, 2, 1}, 3)
		oh, err := OneHot(x, 4)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(oh.Shape(), []int{3, 4}) || !slices.Equal(oh.Data(), []int64{1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0}) {
			t.Fatalf("one_hot %v %v", oh.Shape(), oh.Data())
		}
	})
	t.Run("oneHotErrors", func(t *testing.T) {
		if _, err := OneHot(int64T(t, []int64{3}, 1), 3); err == nil {
			t.Fatal("out-of-range label must error")
		}
		if _, err := OneHot(int64T(t, []int64{-1}, 1), 3); err == nil {
			t.Fatal("negative label must error")
		}
		if _, err := OneHot(int64T(t, []int64{0}, 1), 0); err == nil {
			t.Fatal("numClasses 0 must error")
		}
	})
}
