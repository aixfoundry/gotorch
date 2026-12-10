package gotorch

import (
	"errors"
	"slices"
	"testing"
)

// logical reads a tensor's elements in row-major order, view-safe.
func logical[T DType](x *Tensor[T]) []T {
	out := make([]T, 0, x.Numel())
	for v := range x.IterSeq() {
		out = append(out, v)
	}
	return out
}

func TestCatStack(t *testing.T) {
	t.Run("cat dim0", func(t *testing.T) {
		a, _ := New([]float64{1, 2}, 1, 2)
		b, _ := New([]float64{3, 4}, 1, 2)
		c, err := Cat([]*Tensor[float64]{a, b}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(c.Shape(), []int{2, 2}) || !approxF(c.Data(), []float64{1, 2, 3, 4}, 0) {
			t.Fatalf("cat %v shape %v", c.Data(), c.Shape())
		}
	})
	t.Run("cat dim1", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		b, _ := New([]float64{5, 6}, 2, 1)
		c, err := Cat([]*Tensor[float64]{a, b}, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(c.Data(), []float64{1, 2, 5, 3, 4, 6}, 0) || !slices.Equal(c.Shape(), []int{2, 3}) {
			t.Fatalf("cat %v shape %v", c.Data(), c.Shape())
		}
	})
	t.Run("cat errors", func(t *testing.T) {
		if _, err := Cat([]*Tensor[float64]{}, 0); err == nil {
			t.Fatal("empty cat must error")
		}
		a, _ := New([]float64{1, 2}, 1, 2)
		b, _ := New([]float64{1, 2}, 2)
		if _, err := Cat([]*Tensor[float64]{a, b}, 0); err == nil {
			t.Fatal("rank mismatch must error")
		}
		c, _ := New([]float64{1, 2, 3}, 1, 3)
		if _, err := Cat([]*Tensor[float64]{a, c}, 0); err == nil {
			t.Fatal("non-cat size mismatch must error")
		}
		if _, err := Cat([]*Tensor[float64]{a, a}, 3); err == nil {
			t.Fatal("invalid dim must error")
		}
	})
	t.Run("stack", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 3)
		b, _ := New([]float64{4, 5, 6}, 3)
		s0, err := Stack([]*Tensor[float64]{a, b}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(s0.Data(), []float64{1, 2, 3, 4, 5, 6}, 0) || !slices.Equal(s0.Shape(), []int{2, 3}) {
			t.Fatalf("stack0 %v shape %v", s0.Data(), s0.Shape())
		}
		s1, err := Stack([]*Tensor[float64]{a, b}, -1)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(s1.Data(), []float64{1, 4, 2, 5, 3, 6}, 0) || !slices.Equal(s1.Shape(), []int{3, 2}) {
			t.Fatalf("stack-1 %v shape %v", s1.Data(), s1.Shape())
		}
		if _, err := Stack([]*Tensor[float64]{}, 0); err == nil {
			t.Fatal("empty stack must error")
		}
		if _, err := Stack([]*Tensor[float64]{a, b}, 2); err == nil {
			t.Fatal("stack dim 2 must error")
		}
	})
}

func TestFlattenPermuteNarrow(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
	t.Run("flatten middle", func(t *testing.T) {
		f, err := x.Flatten(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(f.Shape(), []int{4, 2}) || !approxF(logical(f), []float64{1, 2, 3, 4, 5, 6, 7, 8}, 0) {
			t.Fatalf("flatten %v shape %v", logical(f), f.Shape())
		}
	})
	t.Run("flatten all", func(t *testing.T) {
		f, err := x.Flatten(0, -1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(f.Shape(), []int{8}) {
			t.Fatalf("shape %v", f.Shape())
		}
	})
	t.Run("flatten invalid", func(t *testing.T) {
		if _, err := x.Flatten(2, 0); err == nil {
			t.Fatal("start>end must error")
		}
	})
	t.Run("permute", func(t *testing.T) {
		m, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		p, err := m.Permute(1, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(p.Shape(), []int{3, 2}) || !approxF(logical(p), []float64{1, 4, 2, 5, 3, 6}, 0) {
			t.Fatalf("permute %v shape %v", logical(p), p.Shape())
		}
		if _, err := m.Permute(0); err == nil {
			t.Fatal("wrong count must error")
		}
		if _, err := m.Permute(0, 0); err == nil {
			t.Fatal("duplicate dim must error")
		}
	})
	t.Run("narrow", func(t *testing.T) {
		m, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 3, 4)
		n, err := m.Narrow(0, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(n.Shape(), []int{2, 4}) || !approxF(logical(n), []float64{5, 6, 7, 8, 9, 10, 11, 12}, 0) {
			t.Fatalf("narrow %v shape %v", logical(n), n.Shape())
		}
		last, err := m.Narrow(-1, -2, 2)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(logical(last), []float64{3, 4, 7, 8, 11, 12}, 0) {
			t.Fatalf("narrow negative %v", logical(last))
		}
		if _, err := m.Narrow(0, 2, 2); err == nil {
			t.Fatal("out of range narrow must error")
		}
	})
	t.Run("split", func(t *testing.T) {
		m, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
		parts, err := m.Split([]int{1, 3}, 1)
		if err != nil {
			t.Fatal(err)
		}
		if len(parts) != 2 || !slices.Equal(parts[0].Shape(), []int{2, 1}) ||
			!approxF(logical(parts[0]), []float64{1, 5}, 0) ||
			!approxF(logical(parts[1]), []float64{2, 3, 4, 6, 7, 8}, 0) {
			t.Fatalf("split shapes %v %v", parts[0].Shape(), parts[1].Shape())
		}
		if _, err := m.Split([]int{1, 1}, 1); err == nil {
			t.Fatal("split size sum mismatch must error")
		}
	})
}

func TestRepeatFlipRoll(t *testing.T) {
	t.Run("repeat", func(t *testing.T) {
		x, _ := New([]float64{1, 2}, 2)
		r, err := x.Repeat(3)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(r.Data(), []float64{1, 2, 1, 2, 1, 2}, 0) {
			t.Fatalf("repeat %v", r.Data())
		}
		m, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		rm, err := m.Repeat(2, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(rm.Data(), []float64{1, 2, 3, 4, 1, 2, 3, 4}, 0) {
			t.Fatalf("repeat2 %v", rm.Data())
		}
		if _, err := x.Repeat(); err == nil {
			t.Fatal("too few repeats must error")
		}
	})
	t.Run("flip", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		f0, _ := x.Flip(0)
		if !approxF(f0.Data(), []float64{4, 5, 6, 1, 2, 3}, 0) {
			t.Fatalf("flip0 %v", f0.Data())
		}
		f1, _ := x.Flip(-1)
		if !approxF(f1.Data(), []float64{3, 2, 1, 6, 5, 4}, 0) {
			t.Fatalf("flip1 %v", f1.Data())
		}
	})
	t.Run("roll", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3, 4}, 5)
		flat, _ := x.Roll([]int{2}, nil)
		if !approxF(flat.Data(), []float64{3, 4, 0, 1, 2}, 0) {
			t.Fatalf("roll flat %v", flat.Data())
		}
		d0, _ := x.Roll([]int{-1}, []int{0})
		if !approxF(d0.Data(), []float64{1, 2, 3, 4, 0}, 0) {
			t.Fatalf("roll dim %v", d0.Data())
		}
		m, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		md, _ := m.Roll([]int{1}, []int{-1})
		if !approxF(md.Data(), []float64{3, 1, 2, 6, 4, 5}, 0) {
			t.Fatalf("roll last dim %v", md.Data())
		}
		if _, err := x.Roll([]int{1, 2}, []int{0}); err == nil {
			t.Fatal("roll shift/dim count mismatch must error")
		}
	})
}

// TestBatch10Split chunk/tensor_split 余量分布（手算）+ FD。
func TestBatch10Split(t *testing.T) {
	t.Run("chunk even", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 6)
		cs, err := x.Chunk(3, 0)
		if err != nil {
			t.Fatal(err)
		}
		if len(cs) != 3 || !slices.Equal(cs[0].Shape(), []int{2}) {
			t.Fatalf("chunk3 count %d shape %v", len(cs), cs[0].Shape())
		}
		for i, want := range [][]float64{{1, 2}, {3, 4}, {5, 6}} {
			if !approxF(logical(cs[i]), want, 0) {
				t.Fatalf("chunk3[%d] %v want %v", i, logical(cs[i]), want)
			}
		}
	})
	t.Run("chunk remainder to front", func(t *testing.T) {
		// torch.chunk([0..6], 3)：ceil(7/3)=3 → [0,1,2][3,4,5][6]。
		x := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6}, 7)
		cs, err := x.Chunk(3, 0)
		if err != nil {
			t.Fatal(err)
		}
		want := [][]float64{{0, 1, 2}, {3, 4, 5}, {6}}
		if len(cs) != len(want) {
			t.Fatalf("chunk7x3 count %d", len(cs))
		}
		for i := range want {
			if !approxF(logical(cs[i]), want[i], 0) {
				t.Fatalf("chunk7x3[%d] %v want %v", i, logical(cs[i]), want[i])
			}
		}
	})
	t.Run("chunk drops empty", func(t *testing.T) {
		// torch.chunk(x of 2, 4) → 每块 ceil(2/4)=1，只有 2 块。
		x := f64T(t, []float64{5, 6}, 2)
		cs, err := x.Chunk(4, 0)
		if err != nil {
			t.Fatal(err)
		}
		if len(cs) != 2 {
			t.Fatalf("chunk2x4 count %d want 2", len(cs))
		}
	})
	t.Run("chunk 2d dim1", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
		cs, err := x.Chunk(2, 1)
		if err != nil {
			t.Fatal(err)
		}
		if len(cs) != 2 || !slices.Equal(cs[0].Shape(), []int{2, 2}) {
			t.Fatalf("chunk2d shapes %v", cs[0].Shape())
		}
		if !approxF(logical(cs[1]), []float64{3, 4, 7, 8}, 0) {
			t.Fatalf("chunk2d part1 %v", logical(cs[1]))
		}
	})
	t.Run("tensorSplit first r bigger", func(t *testing.T) {
		// torch.tensor_split(7, 3)：前 7%3=1 段大 1 → [0,1,2][3,4][5,6]。
		x := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6}, 7)
		ps, err := x.TensorSplit(3, 0)
		if err != nil {
			t.Fatal(err)
		}
		want := [][]float64{{0, 1, 2}, {3, 4}, {5, 6}}
		if len(ps) != 3 {
			t.Fatalf("split count %d", len(ps))
		}
		for i := range want {
			if !approxF(logical(ps[i]), want[i], 0) {
				t.Fatalf("split[%d] %v want %v", i, logical(ps[i]), want[i])
			}
		}
		// 余量为 0：等分。
		y := f64T(t, []float64{1, 2, 3, 4}, 4)
		ps4, _ := y.TensorSplit(2, 0)
		if !slices.Equal(ps4[0].Shape(), []int{2}) || !slices.Equal(ps4[1].Shape(), []int{2}) {
			t.Fatalf("split even shapes %v %v", ps4[0].Shape(), ps4[1].Shape())
		}
	})
	t.Run("split fd", func(t *testing.T) {
		// 两张叶子：chunk 与 tensorSplit 各自独立 backward，避免 grad 累积串扰。
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 0.9}, 2, 4)
		b := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 0.9}, 2, 4)
		runFDAll(t, "chunk", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			parts, err := ls[0].Chunk(3, 1)
			if err != nil {
				return nil, err
			}
			total, err := parts[0].Sum()
			if err != nil {
				return nil, err
			}
			for _, p := range parts[1:] {
				s, err := p.Sum()
				if err != nil {
					return nil, err
				}
				if total, err = total.Add(s); err != nil {
					return nil, err
				}
			}
			return total, nil
		})
		runFDAll(t, "tensorSplit", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			parts, err := ls[0].TensorSplit(3, 1)
			if err != nil {
				return nil, err
			}
			total, err := parts[0].Sum()
			if err != nil {
				return nil, err
			}
			for _, p := range parts[1:] {
				s, err := p.Sum()
				if err != nil {
					return nil, err
				}
				if total, err = total.Add(s); err != nil {
					return nil, err
				}
			}
			return total, nil
		})
	})
	t.Run("errors", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3}, 3)
		if _, err := x.Chunk(0, 0); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("chunk n=0 must error, got %v", err)
		}
		if _, err := x.Chunk(-1, 0); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("chunk n<0 must error, got %v", err)
		}
		if _, err := x.Chunk(2, 7); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("chunk bad dim must error, got %v", err)
		}
		if _, err := x.TensorSplit(0, 0); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("split sections=0 must error, got %v", err)
		}
		if _, err := x.TensorSplit(5, 0); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("split sections>size must error, got %v", err)
		}
	})
}

// TestFlattenDense: cat/reshape 薄壳钉值（flatten 顺序 + unflatten 还原）。

func TestFlattenDense(t *testing.T) {
	t1, _ := tensorFrom([]float64{1, 2, 3, 4, 5, 6}, []int{2, 3})
	t2, _ := tensorFrom([]float64{7, 8}, []int{2})
	flat, err := FlattenDenseTensors([]*Tensor[float64]{t1, t2})
	if err != nil {
		t.Fatalf("flatten: %v", err)
	}
	checkW67F64(t, "flatten", flat.Data(), []float64{1, 2, 3, 4, 5, 6, 7, 8}, 0)
	back, err := UnflattenDenseTensors(flat, []*Tensor[float64]{t1, t2})
	if err != nil {
		t.Fatalf("unflatten: %v", err)
	}
	if !shapeEq(back[0].Shape(), []int{2, 3}) || !shapeEq(back[1].Shape(), []int{2}) {
		t.Fatalf("unflatten shapes %v %v", back[0].Shape(), back[1].Shape())
	}
	checkW67F64(t, "unflatten", append(logicalFloats(back[0]), logicalFloats(back[1])...), []float64{1, 2, 3, 4, 5, 6, 7, 8}, 0)
	// 错误路径：空表。
	if _, err := FlattenDenseTensors([]*Tensor[float64]{}); err == nil {
		t.Fatal("empty list should error")
	}
	tooBig, _ := tensorFrom(make([]float64, 2), []int{2})
	if _, err := UnflattenDenseTensors(tooBig, []*Tensor[float64]{t1}); err == nil {
		t.Fatal("flat too small should error")
	}
}
