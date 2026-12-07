package gotorch

import (
	"math"
	"testing"
)

func TestArithmeticBroadcast(t *testing.T) {
	t.Run("f32 [2,3]+[3]", func(t *testing.T) {
		a, _ := New([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
		b, _ := New([]float32{10, 20, 30}, 3)
		c, err := a.Add(b)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{11, 22, 33, 14, 25, 36}
		if !approxF(c.Data(), want, 1e-6) {
			t.Fatalf("got %v want %v", c.Data(), want)
		}
		if c.Shape()[0] != 2 || c.Shape()[1] != 3 {
			t.Fatalf("shape %v", c.Shape())
		}
	})
	t.Run("f64 [4,1]+[1,3]", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4}, 4, 1)
		b, _ := New([]float64{10, 20, 30}, 1, 3)
		c, err := a.Add(b)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{11, 21, 31, 12, 22, 32, 13, 23, 33, 14, 24, 34}
		if !approxF(c.Data(), want, 1e-6) || c.Shape()[0] != 4 || c.Shape()[1] != 3 {
			t.Fatalf("got %v shape %v", c.Data(), c.Shape())
		}
	})
	t.Run("f64 0-dim broadcast", func(t *testing.T) {
		a, _ := New([]float64{1, 2}, 2)
		s, _ := New([]float64{10})
		c, err := a.Add(s)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(c.Data(), []float64{11, 12}, 1e-6) {
			t.Fatalf("got %v", c.Data())
		}
	})
	t.Run("broadcast error", func(t *testing.T) {
		a, _ := New([]float32{1, 2, 3}, 3)
		b, _ := New([]float32{1, 2}, 2)
		if _, err := a.Add(b); err == nil {
			t.Fatal("3 vs 2 must error")
		}
	})
	t.Run("i64 four ops", func(t *testing.T) {
		a, _ := New([]int64{10, 20}, 2)
		b, _ := New([]int64{3, 6}, 2)
		sum, _ := a.Add(b)
		if !approxF(toF64(sum.Data()), []float64{13, 26}, 0) {
			t.Fatalf("add %v", sum.Data())
		}
		diff, _ := a.Sub(b)
		if !approxF(toF64(diff.Data()), []float64{7, 14}, 0) {
			t.Fatalf("sub %v", diff.Data())
		}
		prod, _ := a.Mul(b)
		if !approxF(toF64(prod.Data()), []float64{30, 120}, 0) {
			t.Fatalf("mul %v", prod.Data())
		}
		q, _ := a.Div(b)
		if !approxF(toF64(q.Data()), []float64{3, 3}, 0) {
			t.Fatalf("div %v", q.Data())
		}
	})
	t.Run("out variants", func(t *testing.T) {
		a, _ := New([]float32{1, 2}, 2)
		b, _ := New([]float32{3, 4}, 2)
		dst, _ := Zeros[float32](2)
		if _, err := AddTo(dst, a, b); err != nil {
			t.Fatal(err)
		}
		if !approxF(dst.Data(), []float32{4, 6}, 1e-6) {
			t.Fatalf("AddTo %v", dst.Data())
		}
		got, _ := SubTo(nil, a, b)
		if !approxF(got.Data(), []float32{-2, -2}, 1e-6) {
			t.Fatalf("SubTo %v", got.Data())
		}
	})
	t.Run("add over transposed view", func(t *testing.T) {
		a, _ := New([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
		at, _ := a.T() // [3,2]
		col, _ := New([]float32{1, 1}, 2)
		c, err := at.Add(col) // [3,2]+[2] 行广播
		if err != nil {
			t.Fatal(err)
		}
		// at 逻辑 [[1,4],[2,5],[3,6]]，每列 +1 → [[2,5],[3,6],[4,7]]
		want := []float32{2, 5, 3, 6, 4, 7}
		if !approxF(c.Data(), want, 1e-6) {
			t.Fatalf("got %v want %v", c.Data(), want)
		}
	})
}

func TestUnaryOps(t *testing.T) {
	t.Run("f64 exp log sqrt", func(t *testing.T) {
		x, _ := New([]float64{1, math.E}, 2)
		e, _ := x.Exp()
		if !approxF(e.Data(), []float64{math.E, math.Exp(math.E)}, 1e-6) {
			t.Fatalf("exp %v", e.Data())
		}
		l, _ := e.Log()
		if !approxF(l.Data(), []float64{1, math.E}, 1e-6) {
			t.Fatalf("log %v", l.Data())
		}
		s, _ := x.Sqrt()
		if !approxF(s.Data(), []float64{1, math.Sqrt(math.E)}, 1e-6) {
			t.Fatalf("sqrt %v", s.Data())
		}
	})
	t.Run("f32 abs neg relu", func(t *testing.T) {
		x, _ := New([]float32{-2, 0, 3}, 3)
		ab, _ := x.Abs()
		if !approxF(ab.Data(), []float32{2, 0, 3}, 1e-6) {
			t.Fatalf("abs %v", ab.Data())
		}
		n, _ := x.Neg()
		if !approxF(n.Data(), []float32{2, 0, -3}, 1e-6) {
			t.Fatalf("neg %v", n.Data())
		}
		r, _ := x.Relu()
		if !approxF(r.Data(), []float32{0, 0, 3}, 1e-6) {
			t.Fatalf("relu %v", r.Data())
		}
	})
	t.Run("i64 abs neg relu", func(t *testing.T) {
		x, _ := New([]int64{-2, 5}, 2)
		ab, _ := x.Abs()
		if !approxF(toF64(ab.Data()), []float64{2, 5}, 0) {
			t.Fatalf("abs %v", ab.Data())
		}
	})
	t.Run("unary on strided view", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		xt, _ := x.T()
		e, err := xt.Exp()
		if err != nil {
			t.Fatal(err)
		}
		// xt 逻辑 [[1,3],[2,4]] → exp
		want := []float64{math.Exp(1), math.Exp(3), math.Exp(2), math.Exp(4)}
		if !approxF(e.Data(), want, 1e-6) {
			t.Fatalf("got %v want %v", e.Data(), want)
		}
	})
}

// toF64 converts numeric slices for uniform comparison.
func toF64[T float32 | float64 | int64](xs []T) []float64 {
	out := make([]float64, len(xs))
	for i, v := range xs {
		out[i] = float64(v)
	}
	return out
}
