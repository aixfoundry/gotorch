package gotorch

import (
	"slices"
	"testing"
)

// logical reads a tensor's elements in row-major order, view-safe.
func logical[T DType](x *Tensor[T]) []T {
	out := make([]T, 0, x.Numel())
	for v := range x.iterSeq() {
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
