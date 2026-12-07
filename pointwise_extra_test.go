package gotorch

import (
	"math"
	"testing"
)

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

// TestMaximumTie locks the PyTorch tie convention: on equal elements both
// inputs receive the full gradient (not split).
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
	if !approxF(a.Grad().Data(), []float64{1, 0}, 0) {
		t.Fatalf("maximum tie a.grad %v", a.Grad().Data())
	}
	if !approxF(b.Grad().Data(), []float64{1, 1}, 0) {
		t.Fatalf("maximum tie b.grad %v", b.Grad().Data())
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

// TestFmodDivisorNoGrad verifies the PyTorch convention that fmod's divisor is
// treated as non-differentiable (nil gradient), using a smooth point away from
// the integer discontinuities (|a/b| < 1, so the true d/db is 0).
func TestFmodDivisorNoGrad(t *testing.T) {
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
	if b.Grad() != nil {
		t.Fatalf("fmod divisor gradient must be nil, got %v", b.Grad().Data())
	}
}
