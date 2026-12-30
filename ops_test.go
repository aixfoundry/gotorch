package gotorch

import (
	"errors"
	"math"
	"slices"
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

func TestMathExtraForward(t *testing.T) {
	t.Run("pow same shape", func(t *testing.T) {
		a, _ := New([]float64{2, 3}, 2)
		b, _ := New([]float64{3, 2}, 2)
		p, err := a.Pow(b)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(p.Data(), []float64{8, 9}, 1e-9) {
			t.Fatalf("pow %v", p.Data())
		}
	})
	t.Run("pow broadcast", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		b, _ := New([]float64{2, 2, 2}, 3)
		p, err := a.Pow(b)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(p.Data(), []float64{1, 4, 9, 16, 25, 36}, 1e-9) {
			t.Fatalf("pow bcast %v", p.Data())
		}
	})
	t.Run("clamp", func(t *testing.T) {
		x, _ := New([]float64{-2, -0.5, 0.5, 2}, 4)
		c, _ := x.Clamp(-1, 1)
		if !approxF(c.Data(), []float64{-1, -0.5, 0.5, 1}, 0) {
			t.Fatalf("clamp %v", c.Data())
		}
	})
	t.Run("sign", func(t *testing.T) {
		x, _ := New([]float64{-2, 0, 3}, 3)
		s, _ := x.Sign()
		if !approxF(s.Data(), []float64{-1, 0, 1}, 0) {
			t.Fatalf("sign %v", s.Data())
		}
	})
	t.Run("floor ceil round", func(t *testing.T) {
		x, _ := New([]float64{1.7, -1.2, 2.4}, 3)
		f, _ := x.Floor()
		if !approxF(f.Data(), []float64{1, -2, 2}, 0) {
			t.Fatalf("floor %v", f.Data())
		}
		c, _ := x.Ceil()
		if !approxF(c.Data(), []float64{2, -1, 3}, 0) {
			t.Fatalf("ceil %v", c.Data())
		}
		h, _ := New([]float64{0.5, 1.5, -0.5, 2.4}, 4)
		r, _ := h.Round()
		if !approxF(r.Data(), []float64{0, 2, 0, 2}, 0) {
			t.Fatalf("round (half to even) %v", r.Data())
		}
	})
	t.Run("log2 log10", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 8}, 3)
		l2, _ := x.Log2()
		if !approxF(l2.Data(), []float64{0, 1, 3}, 1e-9) {
			t.Fatalf("log2 %v", l2.Data())
		}
		y, _ := New([]float64{1, 10, 100}, 3)
		l10, _ := y.Log10()
		if !approxF(l10.Data(), []float64{0, 1, 2}, 1e-9) {
			t.Fatalf("log10 %v", l10.Data())
		}
	})
	t.Run("round int64 unchanged", func(t *testing.T) {
		x, _ := New([]int64{3, -4}, 2)
		r, _ := x.Floor()
		if r.Data()[0] != 3 || r.Data()[1] != -4 {
			t.Fatalf("int floor identity %v", r.Data())
		}
	})
}

func TestFDMathExtra(t *testing.T) {
	t.Run("powTensor", func(t *testing.T) {
		a := fdLeafT([]float64{2.0, 1.5}, 2)
		b := fdLeafT([]float64{3.0, 2.0}, 2)
		runFDAll(t, "powTensor", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Pow(ls[1])
		})
	})
	t.Run("powBroadcast", func(t *testing.T) {
		a := fdLeafT([]float64{1.2, 1.5, 2.0, 2.5, 1.8, 3.0}, 2, 3)
		b := fdLeafT([]float64{2.0, 1.5, 3.0}, 3)
		runFDAll(t, "powBroadcast", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Pow(ls[1])
		})
	})
	t.Run("clampInside", func(t *testing.T) {
		a := fdLeafT([]float64{-0.5, 0.3, 0.8}, 3)
		runFDAll(t, "clampInside", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Clamp(-1, 1)
		})
	})
	t.Run("clampMask", func(t *testing.T) {
		a := fdLeafT([]float64{-2.0, 0.0, 2.0}, 3)
		runFDAll(t, "clampMask", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Clamp(-1, 1)
		})
	})
	t.Run("sign", func(t *testing.T) {
		a := fdLeafT([]float64{0.4, -0.7, 1.2}, 3)
		runFDAll(t, "sign", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Sign()
		})
	})
	t.Run("floor", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.4, 2.6}, 3)
		runFDAll(t, "floor", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Floor()
		})
	})
	t.Run("ceil", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.4, 2.6}, 3)
		runFDAll(t, "ceil", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Ceil()
		})
	})
	t.Run("round", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.4, 2.6}, 3)
		runFDAll(t, "round", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Round()
		})
	})
	t.Run("log2", func(t *testing.T) {
		a := fdLeafT([]float64{1.2, 2.5, 0.8}, 3)
		runFDAll(t, "log2", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Log2()
		})
	})
	t.Run("log10", func(t *testing.T) {
		a := fdLeafT([]float64{1.2, 2.5, 0.8}, 3)
		runFDAll(t, "log10", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Log10()
		})
	})
}

func TestPointwiseExtraForward(t *testing.T) {
	t.Run("maximum minimum", func(t *testing.T) {
		a, _ := New([]float64{1, 5, 2}, 3)
		b, _ := New([]float64{4, 3, 6}, 3)
		mx, err := a.Maximum(b)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(mx.Data(), []float64{4, 5, 6}, 0) {
			t.Fatalf("maximum %v", mx.Data())
		}
		mn, _ := a.Minimum(b)
		if !approxF(mn.Data(), []float64{1, 3, 2}, 0) {
			t.Fatalf("minimum %v", mn.Data())
		}
	})
	t.Run("maximum broadcast", func(t *testing.T) {
		a, _ := New([]float64{1, 5, 2, 7, 0, 4}, 2, 3)
		b, _ := New([]float64{4, 3, 6}, 3)
		mx, _ := a.Maximum(b)
		if !approxF(mx.Data(), []float64{4, 5, 6, 7, 3, 6}, 0) {
			t.Fatalf("maximum bcast %v", mx.Data())
		}
	})
	t.Run("atan2", func(t *testing.T) {
		a, _ := New([]float64{1, 0, -1}, 3)
		b, _ := New([]float64{1, 1, 1}, 3)
		r, err := Atan2(a, b)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(r.Data(), []float64{math.Pi / 4, 0, -math.Pi / 4}, 1e-12) {
			t.Fatalf("atan2 %v", r.Data())
		}
	})
	t.Run("lerp", func(t *testing.T) {
		s, _ := New([]float64{1, 2}, 2)
		e, _ := New([]float64{3, 4}, 2)
		w, _ := New([]float64{0.5, 0.25}, 2)
		r, err := Lerp(s, e, w)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(r.Data(), []float64{2, 2.5}, 0) {
			t.Fatalf("lerp %v", r.Data())
		}
	})
	t.Run("addcmul addcdiv", func(t *testing.T) {
		in, _ := New([]float64{1, 1}, 2)
		t1, _ := New([]float64{2, 3}, 2)
		t2, _ := New([]float64{4, 2}, 2)
		cm, err := AddCMul(in, t1, t2, 2)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(cm.Data(), []float64{17, 13}, 0) {
			t.Fatalf("addcmul %v", cm.Data())
		}
		cd, _ := AddCDiv(in, t1, t2, 2)
		if !approxF(cd.Data(), []float64{2, 4}, 0) {
			t.Fatalf("addcdiv %v", cd.Data())
		}
	})
	t.Run("fmod remainder", func(t *testing.T) {
		a, _ := New([]float64{5.5, -5.5}, 2)
		b, _ := New([]float64{2, 2}, 2)
		f, err := a.Fmod(b)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(f.Data(), []float64{1.5, -1.5}, 0) {
			t.Fatalf("fmod %v", f.Data())
		}
		r, _ := a.Remainder(b)
		if !approxF(r.Data(), []float64{1.5, 0.5}, 0) {
			t.Fatalf("remainder %v", r.Data())
		}
	})
	t.Run("exp2 log1p expm1", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2}, 3)
		e, _ := x.Exp2()
		if !approxF(e.Data(), []float64{1, 2, 4}, 1e-12) {
			t.Fatalf("exp2 %v", e.Data())
		}
		y, _ := New([]float64{0, 1, -0.5}, 3)
		l, _ := y.Log1p()
		if !approxF(l.Data(), []float64{0, math.Log(2), math.Log(0.5)}, 1e-12) {
			t.Fatalf("log1p %v", l.Data())
		}
		m, _ := y.Expm1()
		if !approxF(m.Data(), []float64{0, math.E - 1, math.Exp(-0.5) - 1}, 1e-12) {
			t.Fatalf("expm1 %v", m.Data())
		}
	})
	t.Run("hypot", func(t *testing.T) {
		a, _ := New([]float64{3, 5}, 2)
		b, _ := New([]float64{4, 12}, 2)
		h, err := Hypot(a, b)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(h.Data(), []float64{5, 13}, 1e-12) {
			t.Fatalf("hypot %v", h.Data())
		}
	})
}

// TestMaximumTie locks the PyTorch tie convention (torch 2.12.1 probe
// 2026-12): on equal elements BOTH inputs receive half the gradient —
// 语义修正（此前钉全量双份，与 torch backward 不符，探针为准标红更新）；
// fmax 平局则是 a 侧全量单侧分配（TestFmaxFminGrad）。
func TestMaximumTie(t *testing.T) {
	a := fdLeafT([]float64{2, 1}, 2)
	b := fdLeafT([]float64{2, 3}, 2)
	c, err := a.Maximum(b)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := c.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{0.5, 0}, 0) {
		t.Fatalf("maximum tie a.grad %v", a.Grad().Data())
	}
	if !approxF(b.Grad().Data(), []float64{0.5, 1}, 0) {
		t.Fatalf("maximum tie b.grad %v", b.Grad().Data())
	}
}

// TestMaxMinBackwardNaN：torch 探针（2026-12）——NaN 位（任一侧 NaN）
// 两输入各收全量 g（比较无序位按 tie 全量处理），严格相等平局各半。
func TestMaxMinBackwardNaN(t *testing.T) {
	// a=NaN, b=3 → 双份全量 7；a==b → 各半 4.5。
	a := fdLeafT([]float64{math.NaN(), 1}, 2)
	b := fdLeafT([]float64{3, 1}, 2)
	m, err := a.Maximum(b)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Backward(fdLeafT([]float64{7, 9}, 2)); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{7, 4.5}, 0) {
		t.Fatalf("maximum NaN a.grad %v", a.Grad().Data())
	}
	if !approxF(b.Grad().Data(), []float64{7, 4.5}, 0) {
		t.Fatalf("maximum NaN b.grad %v", b.Grad().Data())
	}
	// NaN-NaN → 双份全量 8。
	a2 := fdLeafT([]float64{math.NaN()}, 1)
	b2 := fdLeafT([]float64{math.NaN()}, 1)
	m2, err := a2.Minimum(b2)
	if err != nil {
		t.Fatal(err)
	}
	if err := m2.Backward(fdLeafT([]float64{8}, 1)); err != nil {
		t.Fatal(err)
	}
	if !approxF(a2.Grad().Data(), []float64{8}, 0) || !approxF(b2.Grad().Data(), []float64{8}, 0) {
		t.Fatalf("minimum NaN-NaN a.grad %v b.grad %v", a2.Grad().Data(), b2.Grad().Data())
	}
}

// TestMinimumTie locks torch minimum backward ties (torch 2.12.1 探针
// 2026-12)：平局两侧各半量 [7,8,4.5]/[0,0,4.5]（语义修正随 Maximum）。
func TestMinimumTie(t *testing.T) {
	a := fdLeafT([]float64{1, 2, 2}, 3)
	b := fdLeafT([]float64{2, 3, 2}, 3)
	m, err := a.Minimum(b)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Backward(fdLeafT([]float64{7, 8, 9}, 3)); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{7, 8, 4.5}, 0) {
		t.Fatalf("minimum tie a.grad %v", a.Grad().Data())
	}
	if !approxF(b.Grad().Data(), []float64{0, 0, 4.5}, 0) {
		t.Fatalf("minimum tie b.grad %v", b.Grad().Data())
	}
}

func TestFDPointwiseExtra(t *testing.T) {
	t.Run("maximum", func(t *testing.T) {
		a := fdLeafT([]float64{1, 5, 2}, 3)
		b := fdLeafT([]float64{4, 3, 6}, 3)
		runFDAll(t, "maximum", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Maximum(ls[1])
		})
	})
	t.Run("maximumBroadcast", func(t *testing.T) {
		a := fdLeafT([]float64{1, 5, 2, 7, 0, 4}, 2, 3)
		b := fdLeafT([]float64{4, 3, 6}, 3)
		runFDAll(t, "maximumBcast", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Maximum(ls[1])
		})
	})
	t.Run("minimum", func(t *testing.T) {
		a := fdLeafT([]float64{1, 5, 2}, 3)
		b := fdLeafT([]float64{4, 3, 6}, 3)
		runFDAll(t, "minimum", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Minimum(ls[1])
		})
	})
	t.Run("atan2", func(t *testing.T) {
		a := fdLeafT([]float64{1.2, -0.7, 2.1}, 3)
		b := fdLeafT([]float64{0.8, 1.4, -0.9}, 3)
		runFDAll(t, "atan2", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Atan2(ls[0], ls[1])
		})
	})
	t.Run("atan2Broadcast", func(t *testing.T) {
		a := fdLeafT([]float64{1.2, -0.7, 2.1, 0.4, 1.1, -1.3}, 2, 3)
		b := fdLeafT([]float64{0.8, 1.4, -0.9}, 3)
		runFDAll(t, "atan2Bcast", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Atan2(ls[0], ls[1])
		})
	})
	t.Run("lerp", func(t *testing.T) {
		s := fdLeafT([]float64{1, 2, 3}, 3)
		e := fdLeafT([]float64{3, 4, 5}, 3)
		w := fdLeafT([]float64{0.5, 0.25, 0.75}, 3)
		runFDAll(t, "lerp", []*Tensor[float64]{s, e, w}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Lerp(ls[0], ls[1], ls[2])
		})
	})
	t.Run("addcmul", func(t *testing.T) {
		in := fdLeafT([]float64{1, 1, 1}, 3)
		t1 := fdLeafT([]float64{2, 3, 0.5}, 3)
		t2 := fdLeafT([]float64{4, 2, 1.5}, 3)
		runFDAll(t, "addcmul", []*Tensor[float64]{in, t1, t2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddCMul(ls[0], ls[1], ls[2], 1.5)
		})
	})
	t.Run("addcdiv", func(t *testing.T) {
		in := fdLeafT([]float64{1, 1, 1}, 3)
		t1 := fdLeafT([]float64{2, 3, 0.5}, 3)
		t2 := fdLeafT([]float64{4, 2, 1.5}, 3)
		runFDAll(t, "addcdiv", []*Tensor[float64]{in, t1, t2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddCDiv(ls[0], ls[1], ls[2], 1.5)
		})
	})
	t.Run("fmodDividend", func(t *testing.T) {
		a := fdLeafT([]float64{5.5, -5.5, 3.3}, 3)
		b, _ := New([]float64{2, 2, 1.3}, 3)
		runFDAll(t, "fmodA", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Fmod(b)
		})
	})
	t.Run("remainder", func(t *testing.T) {
		a := fdLeafT([]float64{-2.5, 1.3, 7.2}, 3)
		b := fdLeafT([]float64{1.4, 0.7, 2.1}, 3)
		runFDAll(t, "remainder", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Remainder(ls[1])
		})
	})
	t.Run("exp2", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -0.4, 1.1}, 3)
		runFDAll(t, "exp2", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Exp2()
		})
	})
	t.Run("log1p", func(t *testing.T) {
		a := fdLeafT([]float64{0.5, 1.5, -0.5}, 3)
		runFDAll(t, "log1p", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Log1p()
		})
	})
	t.Run("expm1", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -0.4, 1.1}, 3)
		runFDAll(t, "expm1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Expm1()
		})
	})
	t.Run("hypot", func(t *testing.T) {
		a := fdLeafT([]float64{3, 5, -2}, 3)
		b := fdLeafT([]float64{4, 12, 1.5}, 3)
		runFDAll(t, "hypot", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Hypot(ls[0], ls[1])
		})
	})
	t.Run("hypotBroadcast", func(t *testing.T) {
		a := fdLeafT([]float64{3, 5, -2, 1, 2, 3}, 2, 3)
		b := fdLeafT([]float64{4, 12, 1.5}, 3)
		runFDAll(t, "hypotBcast", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Hypot(ls[0], ls[1])
		})
	})
}

// TestFmodDivisorGrad verifies the PyTorch fmod backward formula
// (da = g, db = -trunc(a/b)·g) on a smooth point away from the integer
// discontinuities (|a/b| < 1 → trunc = 0 → db = 0 numerically; golden
// parity钉过一般式).
func TestFmodDivisorGrad(t *testing.T) {
	a := fdLeafT([]float64{0.5}, 1)
	b := fdLeafT([]float64{1.7}, 1)
	c, err := a.Fmod(b)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := c.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if a.Grad() == nil {
		t.Fatal("fmod dividend gradient must exist")
	}
	// |a/b|<1 → trunc(a/b)=0 → db=0；梯度张量存在但为零。
	if approxF(b.Grad().Data(), []float64{0}, 0) {
		return
	}
	t.Fatalf("fmod divisor gradient must be 0 here, got %v", b.Grad().Data())
}

// TestClampMinMax forward and strict-mask backward.
func TestClampMinMax(t *testing.T) {
	x := f64T(t, []float64{-2, 0.5, 3}, 3)
	lo, err := x.ClampMin(-1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(lo.Data(), []float64{-1, 0.5, 3}, 0) {
		t.Fatalf("clampMin %v", lo.Data())
	}
	hi, _ := x.ClampMax(1)
	if !approxF(hi.Data(), []float64{-2, 0.5, 1}, 0) {
		t.Fatalf("clampMax %v", hi.Data())
	}
	a := fdLeafT([]float64{-2, 0.5, 3}, 3)
	out, _ := a.ClampMin(-1)
	if err := out.Backward(fdLeafT([]float64{1, 1, 1}, 3)); err != nil {
		t.Fatal(err)
	}
	// closed-interval mask (torch 2.11 probe): x == min passes the gradient.
	if !approxF(a.Grad().Data(), []float64{0, 1, 1}, 0) {
		t.Fatalf("clampMin grad %v", a.Grad().Data())
	}
}

// TestFDClampMinMax FD over clamped and free regions.
func TestFDClampMinMax(t *testing.T) {
	a := fdLeafT([]float64{-0.8, 0.2, 1.5}, 3)
	runFDAll(t, "clampMin", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].ClampMin(0.0)
	})
	b := fdLeafT([]float64{-0.8, 0.2, 1.5}, 3)
	runFDAll(t, "clampMax", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].ClampMax(0.7)
	})
}

// TestFDPowS FD over the scalar-exponent pow.
func TestFDPowS(t *testing.T) {
	a := fdLeafT([]float64{0.5, 1.2, 2.0}, 3)
	runFDAll(t, "powS3", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].PowS(3)
	})
	b := fdLeafT([]float64{0.9, 1.4, 2.5}, 3)
	runFDAll(t, "powSHalf", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].PowS(0.5)
	})
}

// TestPowSForward checks the exponent-0 edge (grad zero) hand-computed.
func TestPowSForward(t *testing.T) {
	x := f64T(t, []float64{2, 3}, 2)
	p, err := x.PowS(2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p.Data(), []float64{4, 9}, 0) {
		t.Fatalf("powS %v", p.Data())
	}
	a := fdLeafT([]float64{2, 3}, 2)
	p0, _ := a.PowS(0)
	s, _ := p0.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{0, 0}, 0) {
		t.Fatalf("powS0 grad %v", a.Grad().Data())
	}
}

// TestPointwise hand-computed forward values.
func TestPointwise(t *testing.T) {
	t.Run("logAddExp", func(t *testing.T) {
		a := f64T(t, []float64{0, 1, -1}, 3)
		b := f64T(t, []float64{0, 2, 1}, 3)
		out, err := LogAddExp(a, b)
		if err != nil {
			t.Fatal(err)
		}
		// log(e^0+e^0)=ln2；log(e^1+e^2)=1+ln(1+e)；log(e^-1+e^1)=1+ln(1+e^-2)
		want := math.Log(2)
		if !approxF(out.Data(), []float64{want, 1 + math.Log(1+math.E), 1 + math.Log(1+math.Exp(-2))}, 1e-9) {
			t.Fatalf("logaddexp %v", out.Data())
		}
	})
	t.Run("softplus", func(t *testing.T) {
		x := f64T(t, []float64{0, 1, -1, 25}, 4)
		out, err := x.Softplus()
		if err != nil {
			t.Fatal(err)
		}
		// 阈值 20 以上直通 x。
		if !approxF(out.Data(), []float64{math.Log(2), math.Log(1 + math.E), math.Log(1 + 1/math.E), 25}, 1e-9) {
			t.Fatalf("softplus %v", out.Data())
		}
	})
	t.Run("asinh acosh atanh", func(t *testing.T) {
		x := f64T(t, []float64{0.5, -1.5}, 2)
		as, err := x.Asinh()
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(as.Data(), []float64{math.Asinh(0.5), math.Asinh(-1.5)}, 1e-9) {
			t.Fatalf("asinh %v", as.Data())
		}
		one := f64T(t, []float64{1, 2.5}, 2)
		ac, err := one.Acosh()
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(ac.Data(), []float64{0, math.Acosh(2.5)}, 1e-9) {
			t.Fatalf("acosh %v", ac.Data())
		}
		h := f64T(t, []float64{0, 0.9}, 2)
		at, err := h.Atanh()
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(at.Data(), []float64{0, math.Atanh(0.9)}, 1e-9) {
			t.Fatalf("atanh %v", at.Data())
		}
	})
	t.Run("floorDivide int64", func(t *testing.T) {
		// floor 语义：7/2=3、-7/2=-4（Go 截断 -3）、7/-2=-4、-7/-2=3。
		a := int64T(t, []int64{7, -7, 7, -7}, 4)
		b := int64T(t, []int64{2, 2, -2, -2}, 4)
		out, err := a.FloorDivide(b)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Data(), []int64{3, -4, -4, 3}) {
			t.Fatalf("floor_divide %v (torch floor 语义)", out.Data())
		}
	})
	t.Run("floorDivide float", func(t *testing.T) {
		a := f64T(t, []float64{7.5, -7.5}, 2)
		b := f64T(t, []float64{2, -2}, 2)
		out, err := a.FloorDivide(b)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(out.Data(), []float64{3, 3}, 0) {
			t.Fatalf("floor_divide float %v", out.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := f64T(t, []float64{0.5}, 1).Acosh(); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("acosh domain must error, got %v", err)
		}
		if _, err := f64T(t, []float64{0.5, 1}, 2).Atanh(); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("atanh domain must error, got %v", err)
		}
		if _, err := int64T(t, []int64{1}, 1).FloorDivide(int64T(t, []int64{0}, 1)); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("floor_divide by zero must error, got %v", err)
		}
	})
}

// TestFDPointwise FD coverage (f64, 1e-5).
func TestFDPointwise(t *testing.T) {
	t.Run("logAddExp", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9}, 3)
		runFDAll(t, "logAddExp", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LogAddExp(ls[0], ls[1])
		})
	})
	t.Run("logAddExpBroadcast", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 2, 2)
		b := fdLeafT([]float64{0.7, -0.4}, 2)
		runFDAll(t, "logAddExpBcast", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LogAddExp(ls[0], ls[1])
		})
	})
	t.Run("softplus", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 4)
		runFDAll(t, "softplus", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Softplus()
		})
	})
	t.Run("asinh", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		runFDAll(t, "asinh", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Asinh()
		})
	})
	t.Run("acosh", func(t *testing.T) {
		a := fdLeafT([]float64{1.3, 2.2, 1.05}, 3)
		runFDAll(t, "acosh", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Acosh()
		})
	})
	t.Run("atanh", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -0.7, 0.95}, 3)
		runFDAll(t, "atanh", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Atanh()
		})
	})
}
