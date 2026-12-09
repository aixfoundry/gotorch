package gotorch

import (
	"slices"
	"testing"
)

func TestTrilTriuForward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	lo, err := x.Tril(0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(lo.Data(), []float64{1, 0, 0, 4, 5, 0}, 0) {
		t.Fatalf("tril %v", lo.Data())
	}
	up, _ := x.Triu(0)
	if !approxF(up.Data(), []float64{1, 2, 3, 0, 5, 6}, 0) {
		t.Fatalf("triu %v", up.Data())
	}
	lo1, _ := x.Tril(1)
	if !approxF(lo1.Data(), []float64{1, 2, 0, 4, 5, 6}, 0) {
		t.Fatalf("tril(1) %v", lo1.Data())
	}
	upm1, _ := x.Triu(-1)
	if !approxF(upm1.Data(), []float64{1, 2, 3, 4, 5, 6}, 0) {
		t.Fatalf("triu(-1) %v", upm1.Data())
	}
}

func TestFDTriangles(t *testing.T) {
	t.Run("tril2d", func(t *testing.T) {
		a := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8}, 2, 3)
		runFDAll(t, "tril", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Tril(0)
		})
	})
	t.Run("triu2d", func(t *testing.T) {
		a := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8}, 2, 3)
		runFDAll(t, "triu", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Triu(-1)
		})
	})
	t.Run("trilBatched", func(t *testing.T) {
		a := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5}, 2, 2, 2)
		runFDAll(t, "tril3d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Tril(1)
		})
	})
	if _, err := fdLeafT([]float64{1}, 1).Tril(0); err == nil {
		t.Fatal("tril of 1-D must error")
	}
}

func TestDiagForward(t *testing.T) {
	v, _ := New([]float64{1, 2, 3}, 3)
	m, err := v.Diag(0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(m.Shape(), []int{3, 3}) || !approxF(m.Data(), []float64{1, 0, 0, 0, 2, 0, 0, 0, 3}, 0) {
		t.Fatalf("diag embed %v shape %v", m.Data(), m.Shape())
	}
	m1, _ := v.Diag(1)
	if !slices.Equal(m1.Shape(), []int{4, 4}) {
		t.Fatalf("diag k=1 shape %v", m1.Shape())
	}
	w, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	d, _ := w.Diag(0)
	if !approxF(d.Data(), []float64{1, 5}, 0) {
		t.Fatalf("diag extract %v", d.Data())
	}
	d1, _ := w.Diag(1)
	if !approxF(d1.Data(), []float64{2, 6}, 0) {
		t.Fatalf("diag extract k=1 %v", d1.Data())
	}
	if _, err := fdLeafT([]float64{1, 2}, 1, 2).Diag(0); err != nil {
		t.Fatalf("diag 1x2 should work: %v", err)
	}
}

func TestFDDiag(t *testing.T) {
	t.Run("embed", func(t *testing.T) {
		a := fdLeafT([]float64{0.1, 0.9, 0.3}, 3)
		runFDAll(t, "diagEmbed", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Diag(0)
		})
	})
	t.Run("extractNonsquare", func(t *testing.T) {
		a := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8}, 2, 3)
		runFDAll(t, "diagExtract", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Diag(1)
		})
	})
}

func TestWhereForward(t *testing.T) {
	cond, _ := New([]bool{true, false, true}, 3)
	x, _ := New([]float64{1, 2, 3}, 3)
	y, _ := New([]float64{4, 5, 6}, 3)
	out, err := Where(cond, x, y)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{1, 5, 3}, 0) {
		t.Fatalf("where %v", out.Data())
	}
}

func TestFDWhereMaskedFill(t *testing.T) {
	t.Run("whereBroadcast", func(t *testing.T) {
		cond, _ := New([]bool{true, false}, 2, 1)
		x := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8}, 2, 3)
		y := fdLeafT([]float64{0.7, 0.5, 0.6}, 3)
		runFDAll(t, "where", []*Tensor[float64]{x, y}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Where(cond, ls[0], ls[1])
		})
	})
	t.Run("maskedFill", func(t *testing.T) {
		mask, _ := New([]bool{true, false, false, true, false, true}, 2, 3)
		x := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8}, 2, 3)
		runFDAll(t, "maskedFill", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].MaskedFill(mask, 5)
		})
	})
}

func TestSelectErrors(t *testing.T) {
	cond, _ := New([]bool{true, false}, 2)
	x, _ := New([]float64{1, 2, 3}, 3)
	y, _ := New([]float64{1, 2, 3}, 3)
	if _, err := Where(cond, x, y); err == nil {
		t.Fatal("non-broadcastable where must error")
	}
	mask, _ := New([]bool{true, false}, 2)
	z, _ := New([]float64{1, 2, 3}, 3)
	if _, err := z.MaskedFill(mask, 0); err == nil {
		t.Fatal("masked_fill shape mismatch must error")
	}
}

func TestMaskedFillForward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	mask, _ := New([]bool{true, false, false, true}, 2, 2)
	out, err := x.MaskedFill(mask, -1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{-1, 2, 3, -1}, 0) {
		t.Fatalf("masked_fill %v", out.Data())
	}
}

// TestWhereScalarVariants：where 标量三重载（torch 2.12.1 探针钉——标量沿
// 用张量 dtype 不提升、梯度只到张量侧；值见 torch.where 探针输出）。
func TestWhereScalarVariants(t *testing.T) {
	cond, _ := New([]bool{true, false, true}, 3)
	t.Run("scalarSelf", func(t *testing.T) {
		y, _ := New([]float64{1, 2, 3}, 3)
		got, err := WhereScalarSelf(cond, 5.0, y)
		if err != nil {
			t.Fatal(err)
		}
		// torch: where(cond, 5.0, [1,2,3]) = [5,2,5]
		if !approxF(got.Data(), []float64{5, 2, 5}, 0) {
			t.Fatalf("ScalarSelf %v", got.Data())
		}
		// 双形态
		m, err := y.WhereScalarSelf(cond, 5.0)
		if err != nil || !slices.Equal(m.Data(), got.Data()) {
			t.Fatalf("ScalarSelf method %v %v", m, err)
		}
		// FD：梯度只到张量侧
		yl := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		runFDAll(t, "whereScalarSelf", []*Tensor[float64]{yl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return WhereScalarSelf(cond, 5.0, ls[0])
		})
	})
	t.Run("scalarOther", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3}, 3)
		got, err := WhereScalarOther(cond, x, 9.5)
		if err != nil {
			t.Fatal(err)
		}
		// torch: where(cond, [1,2,3], 9.5) = [1, 9.5, 3]
		if !approxF(got.Data(), []float64{1, 9.5, 3}, 0) {
			t.Fatalf("ScalarOther %v", got.Data())
		}
		m, err := x.WhereScalarOther(cond, 9.5)
		if err != nil || !slices.Equal(m.Data(), got.Data()) {
			t.Fatalf("ScalarOther method %v %v", m, err)
		}
		xl := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		runFDAll(t, "whereScalarOther", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return WhereScalarOther(cond, ls[0], 9.5)
		})
	})
	t.Run("scalarScalar", func(t *testing.T) {
		got, err := WhereSS(cond, 7.0, 9.5)
		if err != nil {
			t.Fatal(err)
		}
		// torch: where(cond, 7.0, 9.5) = [7, 9.5, 7]
		if !approxF(got.Data(), []float64{7, 9.5, 7}, 0) {
			t.Fatalf("SS %v", got.Data())
		}
		// 广播 cond：[[T],[F]] 保持 0-dim 标量的广播能力（torch 探针 [2,1]）
		bc, _ := New([]bool{true, false}, 2, 1)
		b, err := WhereSS(bc, 1.0, 2.0)
		if err != nil || !slices.Equal(b.Shape(), []int{2, 1}) || !approxF(b.Data(), []float64{1, 2}, 0) {
			t.Fatalf("SS broadcast %v %v %v", b.Shape(), b.Data(), err)
		}
	})
	t.Run("errors", func(t *testing.T) {
		bad, _ := New([]bool{true, false}, 2)
		y, _ := New([]float64{1, 2, 3}, 3)
		if _, err := WhereScalarSelf(bad, 5.0, y); err == nil {
			t.Fatal("non-broadcastable cond must error")
		}
	})
}
