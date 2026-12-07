package gotorch

import "testing"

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
