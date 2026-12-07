package gotorch

import "testing"

func TestMatMul(t *testing.T) {
	t.Run("2D x 2D f32", func(t *testing.T) {
		a, _ := New([]float32{1, 2, 3, 4}, 2, 2) // [[1,2],[3,4]]
		b, _ := New([]float32{5, 6, 7, 8}, 2, 2) // [[5,6],[7,8]]
		c, err := MatMul(a, b)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{19, 22, 43, 50}
		if !approxF(c.Data(), want, 1e-6) || c.Shape()[0] != 2 {
			t.Fatalf("got %v shape %v want %v", c.Data(), c.Shape(), want)
		}
	})
	t.Run("2D x 2D f64", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		b, _ := New([]float64{7, 8, 9, 10, 11, 12}, 3, 2)
		c, _ := MatMul(a, b)
		want := []float64{58, 64, 139, 154}
		if !approxF(c.Data(), want, 1e-6) {
			t.Fatalf("got %v want %v", c.Data(), want)
		}
	})
	t.Run("1D x 1D dot", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 3)
		b, _ := New([]float64{4, 5, 6}, 3)
		c, _ := MatMul(a, b)
		if v, _ := c.Item(); v != 32 {
			t.Fatalf("dot %v want 32", v)
		}
		if len(c.Shape()) != 0 {
			t.Fatalf("dot shape %v want 0-dim", c.Shape())
		}
	})
	t.Run("2D x 1D", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		b, _ := New([]float64{5, 6}, 2)
		c, _ := MatMul(a, b)
		want := []float64{17, 39}
		if !approxF(c.Data(), want, 1e-6) || len(c.Shape()) != 1 {
			t.Fatalf("got %v shape %v want %v", c.Data(), c.Shape(), want)
		}
	})
	t.Run("1D x 2D", func(t *testing.T) {
		a, _ := New([]float64{5, 6}, 2)
		b, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		c, _ := MatMul(a, b)
		want := []float64{23, 34}
		if !approxF(c.Data(), want, 1e-6) || len(c.Shape()) != 1 {
			t.Fatalf("got %v shape %v", c.Data(), c.Shape())
		}
	})
	t.Run("batch 3D x 3D", func(t *testing.T) {
		// 两个 2x2 批
		a, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
		b, _ := New([]float64{1, 0, 0, 1, 0, 1, 1, 0}, 2, 2, 2)
		c, _ := MatMul(a, b)
		// 批0: A·I = A；批1: A·[[0,1],[1,0]] = 列交换
		want := []float64{1, 2, 3, 4, 6, 5, 8, 7}
		if !approxF(c.Data(), want, 1e-6) || c.Shape()[0] != 2 {
			t.Fatalf("got %v shape %v want %v", c.Data(), c.Shape(), want)
		}
	})
	t.Run("batch broadcast 3D x 2D", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
		b, _ := New([]float64{1, 0, 0, 1}, 2, 2) // I
		c, _ := MatMul(a, b)
		want := []float64{1, 2, 3, 4, 5, 6, 7, 8}
		if !approxF(c.Data(), want, 1e-6) {
			t.Fatalf("got %v", c.Data())
		}
	})
	t.Run("transposed input no copy", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3) // A^T 作为左操作数
		at, _ := a.T()                                 // [3,2]
		b, _ := New([]float64{1, 0, 1, 0, 1, 0}, 2, 3) // [[1,0,1],[0,1,0]]
		c, _ := MatMul(at, b)
		// at=[[1,4],[2,5],[3,6]]；行 i · col j of b=[[1,0,1],[0,1,0]]
		want := []float64{1, 4, 1, 2, 5, 2, 3, 6, 3}
		if !approxF(c.Data(), want, 1e-6) || c.Shape()[0] != 3 {
			t.Fatalf("got %v want %v", c.Data(), want)
		}
	})
	t.Run("MM", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		c, err := MM(a, a)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{7, 10, 15, 22}
		if !approxF(c.Data(), want, 1e-6) {
			t.Fatalf("got %v want %v", c.Data(), want)
		}
	})
	t.Run("shape mismatch errors", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 1, 3)
		b, _ := New([]float64{1, 2}, 2, 1)
		if _, err := MatMul(a, b); err == nil {
			t.Fatal("3x2 must error")
		}
		one, _ := New([]float64{1, 2, 3}, 3)
		one2, _ := New([]float64{1, 2}, 2)
		if _, err := MatMul(one, one2); err == nil {
			t.Fatal("dot 3 vs 2 must error")
		}
		v, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := MM(v, one); err == nil {
			t.Fatal("mm 1D must error")
		}
	})
}

func BenchmarkMatMul(b *testing.B) {
	a, _ := Zeros[float64](256, 256)
	x, _ := Zeros[float64](256, 256)
	for i := 0; i < b.N; i++ {
		_, _ = MatMul(a, x)
	}
}
