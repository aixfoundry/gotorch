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
	for b.Loop() {
		_, _ = MatMul(a, x)
	}
}

func TestDotAddMM(t *testing.T) {
	t.Run("dot", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 3)
		b, _ := New([]float64{4, 5, 6}, 3)
		d, err := Dot(a, b)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := d.Item(); v != 32 || len(d.Shape()) != 0 {
			t.Fatalf("dot %v shape %v", v, d.Shape())
		}
	})
	t.Run("dot errors", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 3)
		b, _ := New([]float64{4, 5}, 2)
		if _, err := Dot(a, b); err == nil {
			t.Fatal("dot length mismatch must error")
		}
		m, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := Dot(m, a); err == nil {
			t.Fatal("dot 2D must error")
		}
	})
	t.Run("addmm", func(t *testing.T) {
		m1, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		m2, _ := New([]float64{5, 6, 7, 8}, 2, 2)
		in, _ := New([]float64{1, 1, 1, 1}, 2, 2)
		out, err := AddMM(2, 3, m1, m2, in)
		if err != nil {
			t.Fatal(err)
		}
		// mm = [[19,22],[43,50]]; out = 2*1 + 3*mm.
		want := []float64{59, 68, 131, 152}
		if !approxF(out.Data(), want, 1e-9) {
			t.Fatalf("addmm %v want %v", out.Data(), want)
		}
	})
	t.Run("addmm scalar input", func(t *testing.T) {
		m1, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		m2, _ := New([]float64{1, 0, 0, 1}, 2, 2)
		in, _ := New([]float64{10})
		out, err := AddMM(1, 1, m1, m2, in)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(out.Data(), []float64{11, 12, 13, 14}, 1e-9) {
			t.Fatalf("addmm scalar %v", out.Data())
		}
	})
}

func TestFDMatMulExtra(t *testing.T) {
	t.Run("dot", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9}, 3)
		runFDAll(t, "dot", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Dot(ls[0], ls[1])
		})
	})
	t.Run("addmm", func(t *testing.T) {
		m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 3, 2)
		in := fdLeafT([]float64{0.5, -0.2, 1.1, 0.9}, 2, 2)
		runFDAll(t, "addmm", []*Tensor[float64]{m1, m2, in}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMM(0.5, 1.5, ls[0], ls[1], ls[2])
		})
	})
	t.Run("addmm scalar input", func(t *testing.T) {
		m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 3, 2)
		in := fdLeafT([]float64{0.5})
		runFDAll(t, "addmmScalar", []*Tensor[float64]{m1, m2, in}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMM(0.7, 1.2, ls[0], ls[1], ls[2])
		})
	})
}

func TestAddMVForward(t *testing.T) {
	in, _ := New([]float64{1, 1}, 2)
	mat, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	vec, _ := New([]float64{1, 1}, 2)
	out, err := AddMV(in, mat, vec, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{7, 15}, 0) {
		t.Fatalf("addmv %v", out.Data())
	}
}

func TestFDAddMVOuter(t *testing.T) {
	t.Run("addmv", func(t *testing.T) {
		in := fdLeafT([]float64{0.3, -1.1}, 2)
		mat := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4}, 2, 2)
		vec := fdLeafT([]float64{0.7, 0.5}, 2)
		runFDAll(t, "addmv", []*Tensor[float64]{in, mat, vec}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMV(ls[0], ls[1], ls[2], 1.5, 2.5)
		})
	})
	t.Run("addmvScalarInput", func(t *testing.T) {
		in := fdLeafT([]float64{0.7})
		mat := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4}, 2, 2)
		vec := fdLeafT([]float64{0.7, 0.5}, 2)
		runFDAll(t, "addmvScalar", []*Tensor[float64]{in, mat, vec}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMV(ls[0], ls[1], ls[2], 1, 1)
		})
	})
	t.Run("outer", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 0.8}, 3)
		b := fdLeafT([]float64{0.7, 0.5}, 2)
		runFDAll(t, "outer", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Outer(ls[0], ls[1])
		})
	})
}

func TestOuterForward(t *testing.T) {
	a, _ := New([]float64{1, 2}, 2)
	b, _ := New([]float64{3, 4}, 2)
	out, err := Outer(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{3, 4, 6, 8}, 0) {
		t.Fatalf("outer %v", out.Data())
	}
}

func TestAddMVOuterErrors(t *testing.T) {
	in, _ := New([]float64{1, 1}, 2)
	mat, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	vec, _ := New([]float64{1, 1, 1}, 3)
	if _, err := AddMV(in, mat, vec, 1, 1); err == nil {
		t.Fatal("addmv mat@vec mismatch must error")
	}
	m1, _ := New([]float64{1, 2}, 2)
	if _, err := AddMV(in, m1, vec, 1, 1); err == nil {
		t.Fatal("addmv non-2-D mat must error")
	}
	m2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, err := Outer(m2, m1); err == nil {
		t.Fatal("outer non-1-D must error")
	}
}
