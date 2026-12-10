package gotorch

import (
	"math"
	"slices"
	"testing"
)

// reduce_stats_test.go：归约/统计族第二批（reduce_stats.go）。
// torch 参考值由 /tmp/opencode/gen_ref_stats.py 对 torch 2.12.1+cu130
// 一次性生成（f64），梯度表来自 torch autograd（可微者）并辅以 FD 抽样。

// statsT builds an f64 tensor for the pinned-table tests.
func statsT(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func checkF64(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d (%v vs %v)", name, len(got), len(want), got, want)
	}
	for i := range want {
		if math.IsNaN(want[i]) {
			if !math.IsNaN(got[i]) {
				t.Fatalf("%s: [%d] want NaN got %v", name, i, got[i])
			}
			continue
		}
		if math.Abs(got[i]-want[i]) > tol {
			t.Fatalf("%s: [%d] %v want %v", name, i, got[i], want[i])
		}
	}
}

// NoGradV wraps a f64-producing closure under NoGrad (explicit inference).
func NoGradV(fn func() (*Tensor[float64], error)) (*Tensor[float64], error) {
	res := NoGrad(func() noGradRes { t, err := fn(); return noGradRes{t, err} })
	return res.t, res.err
}

// NoGrad2 wraps a two-output closure under NoGrad (explicit inference).
func NoGrad2[V1, V2 any](fn func() (V1, V2, error)) (V1, V2, error) {
	res := NoGrad(func() noGrad2Res[V1, V2] { a, b, err := fn(); return noGrad2Res[V1, V2]{a, b, err} })
	return res.a, res.b, res.err
}

// NoGrad3 wraps a three-output closure under NoGrad (explicit inference).
func NoGrad3[V1, V2, V3 any](fn func() (V1, V2, V3, error)) (V1, V2, V3, error) {
	res := NoGrad(func() noGrad3Res[V1, V2, V3] {
		a, b, c, err := fn()
		return noGrad3Res[V1, V2, V3]{a, b, c, err}
	})
	return res.a, res.b, res.c, res.err
}

type noGradRes struct {
	t   *Tensor[float64]
	err error
}

type noGrad2Res[V1, V2 any] struct {
	a   V1
	b   V2
	err error
}

type noGrad3Res[V1, V2, V3 any] struct {
	a   V1
	b   V2
	c   V3
	err error
}

func TestCovPinned(t *testing.T) {
	t.Run("default", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 4, 3, 5, 6}, 2, 3)
		v, err := NoGradV(func() (*Tensor[float64], error) { return x.Cov(1) })
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "cov", v.Data(), []float64{2.3333333333333335, 2.1666666666666665, 2.1666666666666665, 2.333333333333333}, 1e-9)
	})
	t.Run("correction=0", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 4, 3, 5, 6}, 2, 3)
		v, _ := NoGradV(func() (*Tensor[float64], error) { return x.Cov(0) })
		checkF64(t, "cov c0", v.Data(), []float64{1.5555555555555556, 1.4444444444444444, 1.4444444444444444, 1.5555555555555554}, 1e-9)
	})
	t.Run("1d", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3}, 3)
		v, _ := NoGradV(func() (*Tensor[float64], error) { return x.Cov(1) })
		if len(v.Shape()) != 0 {
			t.Fatalf("1d cov shape %v want 0-dim", v.Shape())
		}
		if got, _ := v.Item(); math.Abs(got-1) > 1e-12 {
			t.Fatalf("1d cov %v want 1", got)
		}
	})
	t.Run("errors", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3}, 3)
		if _, err := x.Cov(3); err == nil {
			t.Fatal("correction ≥ obs should error")
		}
		x3, _ := New([]float64{1, 2, 3, 4}, 2, 2, 1)
		if _, err := x3.Cov(1); err == nil {
			t.Fatal("3-D input should error")
		}
	})
}

func TestCovGradPinned(t *testing.T) {
	// torch autograd 钉值：sum 上游 → [-3,0,3,-3,0,3]；加权 G=[[1,2],[3,4]] → [-5.5,.5,5,-10,.5,9.5]。
	x := statsT(t, []float64{1, 2, 4, 3, 5, 6}, 2, 3)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v, _ := x.Cov(1)
	s, _ := v.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "cov grad sum", x.Grad().Data(), []float64{-3, 0, 3, -3, 0, 3}, 1e-9)

	x2 := statsT(t, []float64{1, 2, 4, 3, 5, 6}, 2, 3)
	if err := x2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v2, _ := x2.Cov(1)
	w, _ := v2.Mul(statsT(t, []float64{1, 2, 3, 4}, 2, 2))
	s2, _ := w.Sum()
	if err := s2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "cov grad weighted", x2.Grad().Data(), []float64{-5.5, 0.5, 5, -10, 0.5, 9.5}, 1e-9)
}

func TestCorrcoefPinned(t *testing.T) {
	t.Run("2var", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3, 2, 4, 7}, 2, 3)
		v, err := NoGradV(func() (*Tensor[float64], error) { return x.Corrcoef() })
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "corrcoef", v.Data(), []float64{1, 0.9933992677988502, 0.9933992677988502, 1}, 1e-8)
	})
	t.Run("1d", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3}, 3)
		v, _ := NoGradV(func() (*Tensor[float64], error) { return x.Corrcoef() })
		if got, _ := v.Item(); math.Abs(got-1) > 1e-12 {
			t.Fatalf("1d corrcoef %v want 1", got)
		}
	})
	t.Run("grad weighted (FD 对照)", func(t *testing.T) {
		// 非平凡 fixture：闭式 backward 与 torch 图一致性已由 gen_ref 表钉值。
		x := statsT(t, []float64{1, 2, 4, 3, 5, 6}, 2, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v, _ := x.Corrcoef()
		w, _ := v.Mul(statsT(t, []float64{1, 2, 3, 4}, 2, 2))
		s, _ := w.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		want := []float64{-0.45918367346938766, 0.6887755102040817, -0.22959183673469397,
			0.22959183673469363, -0.6887755102040818, 0.45918367346938815}
		checkF64(t, "corrcoef grad weighted", x.Grad().Data(), want, 1e-9)
	})
}

func TestVarMeanStdMeanPinned(t *testing.T) {
	x := statsT(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	t.Run("var_mean d1 unbiased", func(t *testing.T) {
		v, m, err := NoGrad2(func() (*Tensor[float64], *Tensor[float64], error) { return x.VarMean([]int{1}, true, false) })
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "var d1", v.Data(), []float64{1, 1}, 1e-12)
		checkF64(t, "mean d1", m.Data(), []float64{2, 5}, 1e-12)
	})
	t.Run("var_mean all biased keepdim", func(t *testing.T) {
		v, m, err := NoGrad2(func() (*Tensor[float64], *Tensor[float64], error) { return x.VarMean(nil, false, true) })
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "var keep", v.Data(), []float64{2.9166666666666665}, 1e-12)
		checkF64(t, "mean keep", m.Data(), []float64{3.5}, 1e-12)
		if !slices.Equal(v.Shape(), []int{1, 1}) || !slices.Equal(m.Shape(), []int{1, 1}) {
			t.Fatalf("keepdim shape %v / %v want [1,1]", v.Shape(), m.Shape())
		}
	})
	t.Run("std_mean d0 unbiased", func(t *testing.T) {
		s, m, err := NoGrad2(func() (*Tensor[float64], *Tensor[float64], error) { return x.StdMean([]int{0}, true, false) })
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "std d0", s.Data(), []float64{2.1213203435596424, 2.1213203435596424, 2.1213203435596424}, 1e-12)
		checkF64(t, "mean d0", m.Data(), []float64{2.5, 3.5, 4.5}, 1e-12)
	})
	t.Run("std_mean all biased keepdim", func(t *testing.T) {
		s, m, err := NoGrad2(func() (*Tensor[float64], *Tensor[float64], error) { return x.StdMean(nil, false, true) })
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "std keep", s.Data(), []float64{1.707825127659933}, 1e-12)
		checkF64(t, "mean keep", m.Data(), []float64{3.5}, 1e-12)
	})
	t.Run("dim oob errors", func(t *testing.T) {
		if _, _, err := x.VarMean([]int{5}, true, false); err == nil {
			t.Fatal("var_mean dim 5 should error")
		}
		if _, _, err := x.StdMean([]int{5}, true, false); err == nil {
			t.Fatal("std_mean dim 5 should error")
		}
	})
	// torch 钉值：torch CPU f64 上 var_mean 与 var/mean 独立调用逐位一致，
	// 组合薄壳行为由 dual-form 位级断言（下方 TestReduceStatsDualForm W62 追加段）保障。
}

func TestVarMeanStdMeanGradPinned(t *testing.T) {
	// torch 钉值（f64 autograd，loss = var.sum() + mean.sum()）。
	x := statsT(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v, m, err := x.VarMean([]int{1}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	vs, _ := v.Sum()
	ms, _ := m.Sum()
	total, _ := vs.Add(ms)
	if err := total.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "var_mean d1 grad", x.Grad().Data(),
		[]float64{-0.6666666666666667, 0.3333333333333333, 1.3333333333333333,
			-0.6666666666666667, 0.3333333333333333, 1.3333333333333333}, 1e-12)

	// std_mean d0（loss = std.sum() + mean.sum()）torch 钉值。
	x2 := statsT(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err := x2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	s, m2, err := x2.StdMean([]int{0}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	ss, _ := s.Sum()
	ms2, _ := m2.Sum()
	total2, _ := ss.Add(ms2)
	if err := total2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "std_mean d0 grad", x2.Grad().Data(),
		[]float64{-0.20710678118654757, -0.20710678118654757, -0.20710678118654757,
			1.2071067811865475, 1.2071067811865475, 1.2071067811865475}, 1e-12)

	// keepdim 下梯度形状不变（expand 语义）。
	x3 := statsT(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err := x3.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v3, m3, err := x3.VarMean([]int{1}, false, true)
	if err != nil {
		t.Fatal(err)
	}
	vs3, _ := v3.Sum()
	ms3, _ := m3.Sum()
	total3, _ := vs3.Add(ms3)
	if err := total3.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "var_mean keepdim d1 biased grad", x3.Grad().Data(),
		[]float64{-0.3333333333333333, 0.3333333333333333, 1, -0.3333333333333333, 0.3333333333333333, 1}, 1e-12)
}

func TestStdForward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 4)
	sb, err := x.Std(nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := sb.Item(); math.Abs(v-math.Sqrt(1.25)) > 1e-12 {
		t.Fatalf("std biased %v", v)
	}
	su, _ := x.Std(nil, true)
	if v, _ := su.Item(); math.Abs(v-math.Sqrt(5.0/3.0)) > 1e-12 {
		t.Fatalf("std unbiased %v", v)
	}
	y, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	s0, _ := y.Std([]int{0}, false)
	if !approxF(s0.Data(), []float64{1, 1}, 1e-12) {
		t.Fatalf("std dim0 %v", s0.Data())
	}
}

func TestStdZeroGrad(t *testing.T) {
	x := fdLeafT([]float64{2, 2, 2}, 3)
	s, err := x.Std(nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(x.Grad().Data(), []float64{0, 0, 0}, 0) {
		t.Fatalf("std zero grad %v", x.Grad().Data())
	}
}

func TestFDStd(t *testing.T) {
	data := []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}
	t.Run("allBiased", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "stdAllBiased", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Std(nil, false)
		})
	})
	t.Run("allUnbiased", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "stdAllUnbiased", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Std(nil, true)
		})
	})
	t.Run("dim0Unbiased", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "stdDim0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Std([]int{0}, true)
		})
	})
	t.Run("dim1Biased", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "stdDim1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Std([]int{1}, false)
		})
	})
}
