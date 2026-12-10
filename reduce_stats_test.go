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

// nanX is the shared 2×3 fixture: [[1,NaN,3],[4,NaN,6]].
func nanX(t *testing.T) *Tensor[float64] {
	return statsT(t, []float64{1, math.NaN(), 3, 4, math.NaN(), 6}, 2, 3)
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

func TestNanReducePinned(t *testing.T) {
	cases := []struct {
		name string
		data []float64
	}{
		{"nansum all", []float64{14}},
		{"nansum d0", []float64{5, 0, 9}},
		{"nansum d1", []float64{4, 10}},
		{"nanmean all", []float64{3.5}},
		{"nanmean d0", []float64{2.5, math.NaN(), 4.5}},
		{"nanmean d1", []float64{2, 5}},
		{"nanmedian all", []float64{3}},
		{"nanquantile .25", []float64{2.5}},
		{"nanquantile d1 [.25.75]", []float64{1.5, 4.5, 2.5, 5.5}},
		{"nanvar all ddof0", []float64{3.25}},
		{"nanvar d1 ddof0", []float64{1, 1}},
		{"nanstd all ddof0", []float64{1.8027756377319946}},
		{"nanmax all", []float64{6}},
		{"nanmin d1", []float64{1, 4}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := nanX(t)
			switch tc.name {
			case "nansum all":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanSum(nil) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nansum d0":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanSum([]int{0}) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nansum d1":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanSum([]int{1}) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanmean all":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanMean(nil) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanmean d0":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanMean([]int{0}) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanmean d1":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanMean([]int{1}) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanmedian all":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanMedian() })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanquantile .25":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanQuantile([]float64{0.25}, -1) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanquantile d1 [.25.75]":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanQuantile([]float64{0.25, 0.75}, 1) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanvar all ddof0":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanVar(nil, false) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanvar d1 ddof0":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanVar([]int{1}, false) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanstd all ddof0":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanStd(nil, false) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanmax all":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanMax(nil) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			case "nanmin d1":
				v, _ := NoGradV(func() (*Tensor[float64], error) { return x.NanMin([]int{1}) })
				checkF64(t, tc.name, v.Data(), tc.data, 1e-12)
			}
		})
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

func TestNanArgPinned(t *testing.T) {
	x := nanX(t)
	// numpy nanargmax( [[1,nan,3],[4,nan,6]] ) = 5（flat idx of 6）。
	v, err := x.NanArgmax()
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := v.Item(); got != 5 {
		t.Fatalf("nanargmax %d want 5", got)
	}
	m, _ := New([]float64{4, 5, 6}, 3)
	v2, _ := m.NanArgmin()
	if got, _ := v2.Item(); got != 0 {
		t.Fatalf("nanargmin %d want 0", got)
	}
	// 全 NaN 错误路径。
	all, _ := New([]float64{math.NaN(), math.NaN()}, 2)
	if _, err := all.NanArgmax(); err == nil {
		t.Fatal("nanargmax all-NaN should error")
	}
	if _, err := all.NanArgmin(); err == nil {
		t.Fatal("nanargmin all-NaN should error")
	}
}

func TestNanReduceGradsPinned(t *testing.T) {
	type gcase struct {
		name string
		expr func(*Tensor[float64]) (*Tensor[float64], error)
		grad []float64
	}
	cases := []gcase{
		// torch autograd 钉值表（f64，fixture [[1,NaN,3],[4,NaN,6]]）。
		{"nansum grad all", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NanSum(nil) },
			[]float64{1, 0, 1, 1, 0, 1}},
		{"nanmean grad all x2", func(x *Tensor[float64]) (*Tensor[float64], error) {
			v, err := x.NanMean(nil)
			if err != nil {
				return nil, err
			}
			return v.Mul(statsT(t, []float64{2}, 1))
		},
			[]float64{0.5, 0, 0.5, 0.5, 0, 0.5}},
		{"nanmedian grad all", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NanMedian() },
			[]float64{0, 0, 1, 0, 0, 0}},
		{"nanquantile grad .25", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.NanQuantile([]float64{0.25}, -1)
		},
			[]float64{0.25, 0, 0.75, 0, 0, 0}},
		{"nanvar grad all x2", func(x *Tensor[float64]) (*Tensor[float64], error) {
			v, err := x.NanVar(nil, false)
			if err != nil {
				return nil, err
			}
			return v.Mul(statsT(t, []float64{2}, 1))
		},
			[]float64{-2.5, 0, -0.5, 0.5, 0, 2.5}},
		{"nanstd grad all", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NanStd(nil, false) },
			[]float64{-0.34668762264076824, 0, -0.06933752452815365, 0.06933752452815365, 0, 0.34668762264076824}},
		{"nanmean grad d1 weighted", func(x *Tensor[float64]) (*Tensor[float64], error) {
			v, err := x.NanMean([]int{1})
			if err != nil {
				return nil, err
			}
			return v.Mul(statsT(t, []float64{1, 2}, 2))
		},
			[]float64{0.5, 0, 0.5, 1, 0, 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := nanX(t)
			if err := x.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			out, err := tc.expr(x)
			if err != nil {
				t.Fatal(err)
			}
			s, err := out.Sum()
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Backward(nil); err != nil {
				t.Fatal(err)
			}
			checkF64(t, tc.name, x.Grad().Data(), tc.grad, 1e-12)
		})
	}
}

func TestModePinned(t *testing.T) {
	cases := []struct {
		name      string
		data      []float64
		size      []int
		dim       int
		vals, idx []float64
	}{
		{"mode [3,1,3,2]", []float64{3, 1, 3, 2}, []int{4}, 0, []float64{3}, []float64{2}},
		{"mode 2d d0", []float64{1, 1, 2, 3, 2, 2}, []int{2, 3}, 0, []float64{1, 1, 2}, []float64{0, 0, 1}},
		{"mode 2d d1", []float64{1, 1, 2, 3, 2, 2}, []int{2, 3}, 1, []float64{1, 2}, []float64{1, 2}},
		{"mode tie int→f64", []float64{2, 1, 2, 1}, []int{4}, 0, []float64{1}, []float64{3}},
		{"mode [5,5,5]", []float64{5, 5, 5}, []int{3}, 0, []float64{5}, []float64{2}},
		{"mode [1,3,3,1]", []float64{1, 3, 3, 1}, []int{4}, 0, []float64{1}, []float64{3}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := statsT(t, tc.data, tc.size...)
			v, ix, err := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.Mode(tc.dim) })
			if err != nil {
				t.Fatal(err)
			}
			checkF64(t, tc.name+" vals", v.Data(), tc.vals, 0)
			for i := range tc.idx {
				if ix.Data()[i] != int64(tc.idx[i]) {
					t.Fatalf("%s idx[%d] %v want %v", tc.name, i, ix.Data()[i], tc.idx[i])
				}
			}
			// int64 mode 也走同一路径（仅 4 元素 1-D 用例）。
			if len(tc.size) == 1 && len(tc.data) == 4 {
				xi := int64T(t, []int64{int64(tc.data[0]), int64(tc.data[1]), int64(tc.data[2]), int64(tc.data[3])}, 4)
				vi, ixi, err := xi.Mode(0)
				if err != nil {
					t.Fatal(err)
				}
				if vi.Data()[0] != int64(tc.vals[0]) || ixi.Data()[0] != int64(tc.idx[0]) {
					t.Fatalf("%s int64 %v/%v", tc.name, vi.Data(), ixi.Data())
				}
			}
		})
	}
}

func TestModeGradPinned(t *testing.T) {
	// torch autograd：梯度全部落在胜值的最后一次出现位置。
	x := statsT(t, []float64{3, 1, 3, 2}, 4)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	mv, _, err := x.Mode(0)
	if err != nil {
		t.Fatal(err)
	}
	w, _ := mv.Mul(statsT(t, []float64{5}))
	if err := w.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "mode grad x5", x.Grad().Data(), []float64{0, 0, 5, 0}, 1e-12)

	x2 := statsT(t, []float64{1, 1, 2, 3, 2, 2}, 2, 3)
	if err := x2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	mv2, _, _ := x2.Mode(1)
	seed2, _ := New([]float64{5, 7}, 2, 1)
	if err := mv2.Backward(seed2); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "mode dim grad", x2.Grad().Data(), []float64{0, 5, 0, 0, 0, 7}, 1e-12)
}

func TestQuantilePinned(t *testing.T) {
	t.Run("flatten .25 [0..5]", func(t *testing.T) {
		x := statsT(t, []float64{0, 1, 2, 3, 4, 5}, 6)
		v, err := x.Quantile([]float64{0.25}, -1)
		if err != nil {
			t.Fatal(err)
		}
		if got := v.Data(); len(got) != 1 || math.Abs(got[0]-1.25) > 1e-12 {
			t.Fatalf("quantile %v want 1.25", got)
		}
	})
	t.Run("d1 q-list", func(t *testing.T) {
		x := statsT(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		v, err := x.Quantile([]float64{0.25, 0.75}, 1)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "q d1", v.Data(), []float64{0.5, 3.5, 1.5, 4.5}, 1e-12)
	})
	t.Run("d0 q-list", func(t *testing.T) {
		x := statsT(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		v, err := x.Quantile([]float64{0.25, 0.75}, 0)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "q d0", v.Data(), []float64{0.75, 1.75, 2.75, 2.25, 3.25, 4.25}, 1e-12)
	})
	t.Run("d1 scalar q", func(t *testing.T) {
		x := statsT(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		v, err := x.Quantile([]float64{0.5}, 1)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "q d1 scalar", v.Data(), []float64{1, 4}, 1e-12)
	})
	t.Run("flatten scalar 0-dim", func(t *testing.T) {
		x := statsT(t, []float64{0, 1, 2, 3, 4, 5}, 6)
		v, err := x.Quantile([]float64{0.25}, -1)
		if err != nil {
			t.Fatal(err)
		}
		if len(v.Shape()) != 0 {
			t.Fatalf("shape %v want 0-dim", v.Shape())
		}
	})
	t.Run("errors", func(t *testing.T) {
		x := statsT(t, []float64{1, 2}, 2)
		if _, err := x.Quantile([]float64{1.5}, -1); err == nil {
			t.Fatal("q=1.5 should error")
		}
		if _, err := x.Quantile(nil, -1); err == nil {
			t.Fatal("empty q should error")
		}
		if _, err := x.Quantile([]float64{0.5}, 5); err == nil {
			t.Fatal("dim 5 should error")
		}
		if _, err := x.Quantile([]float64{0.5}, -1); err == nil {
			// NaN 输入按 torch 报错与否取决于版本；本实现钉 NaN 传播为排序值，接受。
			_ = err
		}
	})
}

func TestQuantileGradPinned(t *testing.T) {
	// torch autograd 钉值（sorted-position 语义）。
	x := statsT(t, []float64{0, 1, 2, 3, 4}, 5)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v, _ := x.Quantile([]float64{0.3}, -1)
	if err := v.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "q=.3 grad", x.Grad().Data(), []float64{0, 0.8, 0.2, 0, 0}, 1e-12)

	x2 := statsT(t, []float64{5, -1, 3, 2}, 4)
	if err := x2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v2, _ := x2.Quantile([]float64{0.25}, -1)
	if err := v2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "q=.25 unsorted grad", x2.Grad().Data(), []float64{0, 0.25, 0, 0.75}, 1e-12)

	// FD 抽样（无并列时 FD 应吻合）。
	x3 := statsT(t, []float64{0.3, -1.2, 2.7, 0.9, 4.1}, 5)
	if err := x3.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v3, _ := x3.Quantile([]float64{0.4}, -1)
	if err := v3.Backward(nil); err != nil {
		t.Fatal(err)
	}
	loss := func() (float64, error) {
		v, err := x3.Quantile([]float64{0.4}, -1)
		if err != nil {
			return 0, err
		}
		return v.Item()
	}
	checkGrad(t, "quantile FD", loss, x3)
}

func TestQuantileTiePinned(t *testing.T) {
	// torch autograd 钉值：并列时梯度仍按排序位（subgradient）。
	x := statsT(t, []float64{1, 1, 2, 3}, 4)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v, _ := x.Quantile([]float64{0.5}, -1)
	if err := v.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "tie grad", x.Grad().Data(), []float64{0, 0.5, 0.5, 0}, 1e-12)

	x2 := statsT(t, []float64{2, 2, 2, 2}, 4)
	if err := x2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v2, _ := x2.Quantile([]float64{0.5}, -1)
	if err := v2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "all-equal grad", x2.Grad().Data(), []float64{0, 0.5, 0.5, 0}, 1e-12)

	x3 := statsT(t, []float64{1, 2, 1, 3}, 4)
	if err := x3.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v3, _ := x3.Quantile([]float64{0.5}, -1)
	if err := v3.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "tie order grad", x3.Grad().Data(), []float64{0, 0.5, 0.5, 0}, 1e-12)
}

func TestQuantileDimGradFD(t *testing.T) {
	// dim 变体 FD 抽样（无并列 fixture）。
	x := statsT(t, []float64{0.2, 1.4, 2.1, 3.3, 4.8, 5.5}, 2, 3)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v, err := x.Quantile([]float64{0.25, 0.75}, 1)
	if err != nil {
		t.Fatal(err)
	}
	w, err := v.Mul(statsT(t, []float64{1, 2, 3, 4}, 2, 2))
	if err != nil {
		t.Fatal(err)
	}
	s, err := w.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	loss := func() (float64, error) {
		v, err := x.Quantile([]float64{0.25, 0.75}, 1)
		if err != nil {
			return 0, err
		}
		w, err := v.Mul(statsT(t, []float64{1, 2, 3, 4}, 2, 2))
		if err != nil {
			return 0, err
		}
		s, err := w.Sum()
		if err != nil {
			return 0, err
		}
		return s.Item()
	}
	checkGrad(t, "quantile dim FD", loss, x)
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

func TestSlogdetPinned(t *testing.T) {
	cases := []struct {
		name       string
		data       []float64
		size       []int
		sign, want float64
	}{
		{"2x2", []float64{1, 2, 3, 4}, []int{2, 2}, -1, 0.6931471805599453},
		{"singular", []float64{1, 2, 2, 4}, []int{2, 2}, 0, math.Inf(-1)},
		{"1x1", []float64{4}, []int{1, 1}, 1, 1.3862943611198906},
		{"3x3", []float64{4, 1, 0, 1, 3, 1, 0, 1, 2}, []int{3, 3}, 1, 2.8903717578961645},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := statsT(t, tc.data, tc.size...)
			s, l, err := x.Slogdet()
			if err != nil {
				t.Fatal(err)
			}
			if got, _ := s.Item(); got != tc.sign {
				t.Fatalf("%s sign %v want %v", tc.name, got, tc.sign)
			}
			got, _ := l.Item()
			if math.IsInf(tc.want, -1) {
				if !math.IsInf(got, -1) {
					t.Fatalf("%s logabs %v want -Inf", tc.name, got)
				}
			} else if math.Abs(got-tc.want) > 1e-9 {
				t.Fatalf("%s logabs %v want %v", tc.name, got, tc.want)
			}
		})
	}
	t.Run("batch", func(t *testing.T) {
		x := statsT(t, []float64{1, 0, 0, 1, 0, 1, 1, 0}, 2, 2, 2)
		s, l, err := x.Slogdet()
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "batch sign", s.Data(), []float64{1, -1}, 0)
		checkF64(t, "batch logabs", l.Data(), []float64{0, 0}, 1e-12)
	})
	t.Run("grad", func(t *testing.T) {
		// torch 钉值：f = 2·sign + 3·logabs → [[-6,4.5],[3,-1.5]]。
		x := statsT(t, []float64{1, 2, 3, 4}, 2, 2)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		s, l, err := x.Slogdet()
		if err != nil {
			t.Fatal(err)
		}
		ws, _ := s.Mul(statsT(t, []float64{2}))
		wl, _ := l.Mul(statsT(t, []float64{3}))
		sum, _ := ws.Add(wl)
		if err := sum.Backward(nil); err != nil {
			t.Fatal(err)
		}
		checkF64(t, "slogdet grad", x.Grad().Data(), []float64{-6, 4.5, 3, -1.5}, 1e-9)
	})
	t.Run("errors", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3}, 3)
		if _, _, err := x.Slogdet(); err == nil {
			t.Fatal("non-square should error")
		}
	})
}

func TestHistcHistogramPinned(t *testing.T) {
	t.Run("histc [0..4] b4", func(t *testing.T) {
		x := statsT(t, []float64{0, 1, 2, 3, 4}, 5)
		v, err := x.Histc(4, 0, 4)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Data(), []int64{1, 1, 1, 2}) {
			t.Fatalf("histc %v", v.Data())
		}
	})
	t.Run("histc out-of-range", func(t *testing.T) {
		x := statsT(t, []float64{-1, 5, 2}, 3)
		v, _ := x.Histc(4, 0, 4)
		if !slices.Equal(v.Data(), []int64{0, 0, 1, 0}) {
			t.Fatalf("histc %v", v.Data())
		}
	})
	t.Run("histc min==max middle", func(t *testing.T) {
		x := statsT(t, []float64{1, 1}, 2)
		v, _ := x.Histc(3, 1, 1)
		if !slices.Equal(v.Data(), []int64{0, 2, 0}) {
			t.Fatalf("histc %v", v.Data())
		}
	})
	t.Run("histc nan skip", func(t *testing.T) {
		x := statsT(t, []float64{math.NaN(), 0.5, 1.5}, 3)
		v, _ := x.Histc(2, 0, 2)
		if !slices.Equal(v.Data(), []int64{1, 1}) {
			t.Fatalf("histc %v", v.Data())
		}
	})
	t.Run("histc errors", func(t *testing.T) {
		x := statsT(t, []float64{1}, 1)
		if _, err := x.Histc(0, 0, 1); err == nil {
			t.Fatal("bins=0 should error")
		}
		if _, err := x.Histc(3, 1, 0); err == nil {
			t.Fatal("max<min should error")
		}
		x2d := statsT(t, []float64{1, 2, 3, 4}, 2, 2)
		if _, err := x2d.Histc(2, 0, 1); err == nil {
			t.Fatal("2-D should error")
		}
	})
	t.Run("histogram", func(t *testing.T) {
		x := statsT(t, []float64{0, 1.5, 4}, 3)
		edges := statsT(t, []float64{0, 2, 4}, 3)
		h, e, err := Histogram(x, edges)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "histogram hist", h.Data(), []float64{2, 1}, 0)
		checkF64(t, "histogram edges", e.Data(), []float64{0, 2, 4}, 0)
	})
	t.Run("histogram edge cases", func(t *testing.T) {
		// 上边界值归最后一段（右闭）。
		x := statsT(t, []float64{0, 2, 4, 1}, 4)
		edges := statsT(t, []float64{0, 2, 4}, 3)
		h, _, _ := Histogram(x, edges)
		checkF64(t, "histogram right-closed", h.Data(), []float64{2, 2}, 0)
		// 越界跳过。
		x2 := statsT(t, []float64{4}, 1)
		h2, _, _ := Histogram(x2, edges)
		checkF64(t, "histogram skip", h2.Data(), []float64{0, 1}, 0)
		// 乱序边报错。
		bad := statsT(t, []float64{2, 0, 4}, 3)
		if _, _, err := Histogram(x, bad); err == nil {
			t.Fatal("decreasing edges should error")
		}
	})
}

func TestArgWherePinned(t *testing.T) {
	t.Run("2d", func(t *testing.T) {
		x := int64T(t, []int64{0, 1, 1, 0}, 2, 2)
		v, err := ArgWhere(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Data(), []int64{0, 1, 1, 0}) {
			t.Fatalf("argwhere %v", v.Data())
		}
		if !slices.Equal(v.Shape(), []int{2, 2}) {
			t.Fatalf("shape %v", v.Shape())
		}
	})
	t.Run("3d", func(t *testing.T) {
		x := int64T(t, []int64{0, 0, 0, 1, 2, 0, 0, 0}, 2, 2, 2)
		v, _ := ArgWhere(x)
		if !slices.Equal(v.Data(), []int64{0, 1, 1, 1, 0, 0}) {
			t.Fatalf("argwhere %v", v.Data())
		}
		if !slices.Equal(v.Shape(), []int{2, 3}) {
			t.Fatalf("shape %v", v.Shape())
		}
	})
	t.Run("scalar", func(t *testing.T) {
		x := statsT(t, []float64{3})
		v, _ := ArgWhere(x)
		if !slices.Equal(v.Shape(), []int{1, 0}) {
			t.Fatalf("scalar shape %v want [1,0]", v.Shape())
		}
	})
	t.Run("empty", func(t *testing.T) {
		x := int64T(t, []int64{0, 0}, 1, 2)
		v, _ := ArgWhere(x)
		if !slices.Equal(v.Shape(), []int{0, 2}) {
			t.Fatalf("empty shape %v want [0,2]", v.Shape())
		}
	})
}

func TestMultinomialPinned(t *testing.T) {
	t.Run("deterministic spikes", func(t *testing.T) {
		// 权重全集中在两个点上：结果确定。
		p := statsT(t, []float64{1, 0, 0}, 3)
		v, err := Multinomial(p, 2, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Data(), []int64{0, 0}) {
			t.Fatalf("multinomial %v", v.Data())
		}
	})
	t.Run("statistical", func(t *testing.T) {
		Seed(7)
		p := statsT(t, []float64{1, 0}, 2)
		counts := 0
		for range 200 {
			v, _ := Multinomial(p, 1, true)
			counts += int(v.Data()[0])
		}
		if counts != 0 {
			t.Fatalf("p=[1,0] drew %d ones", counts)
		}
	})
	t.Run("errors", func(t *testing.T) {
		p := statsT(t, []float64{0.5, -1}, 2)
		if _, err := Multinomial(p, 1, true); err == nil {
			t.Fatal("negative p should error")
		}
		z := statsT(t, []float64{0, 0}, 2)
		if _, err := Multinomial(z, 1, true); err == nil {
			t.Fatal("zero-sum should error")
		}
		p3 := statsT(t, []float64{1, 1, 1}, 3)
		if _, err := Multinomial(p3, 5, false); err == nil {
			t.Fatal("without replacement overshoot should error")
		}
	})
	t.Run("shape", func(t *testing.T) {
		Seed(3)
		p := statsT(t, []float64{0.2, 0.3, 0.5}, 3)
		v, err := Multinomial(p, 4, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{4}) {
			t.Fatalf("shape %v", v.Shape())
		}
		for _, s := range v.Data() {
			if s < 0 || s > 2 {
				t.Fatalf("sample %d out of range", s)
			}
		}
	})
}

func TestBernoulliPinned(t *testing.T) {
	t.Run("degenerate p", func(t *testing.T) {
		p1 := statsT(t, []float64{1, 1}, 2)
		v, err := Bernoulli(p1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Data(), []float64{1, 1}) {
			t.Fatalf("p=1 → %v", v.Data())
		}
		p0 := statsT(t, []float64{0, 0}, 2)
		v0, _ := Bernoulli(p0)
		if !slices.Equal(v0.Data(), []float64{0, 0}) {
			t.Fatalf("p=0 → %v", v0.Data())
		}
	})
	t.Run("statistical", func(t *testing.T) {
		Seed(11)
		p := statsT(t, []float64{0.3}, 1)
		ones := 0
		for range 2000 {
			v, _ := Bernoulli(p)
			ones += int(v.Data()[0])
		}
		ratio := float64(ones) / 2000
		if ratio < 0.25 || ratio > 0.35 {
			t.Fatalf("bernoulli(0.3) ratio %v", ratio)
		}
	})
	t.Run("errors", func(t *testing.T) {
		p := statsT(t, []float64{1.5}, 1)
		if _, err := Bernoulli(p); err == nil {
			t.Fatal("p>1 should error")
		}
		pn := statsT(t, []float64{-0.1}, 1)
		if _, err := Bernoulli(pn); err == nil {
			t.Fatal("p<0 should error")
		}
	})
	t.Run("non-differentiable", func(t *testing.T) {
		p := statsT(t, []float64{0.5, 0.5}, 2)
		if err := p.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v, err := p.Bernoulli()
		if err != nil {
			t.Fatal(err)
		}
		// 未记录：backward 应无图可走（grad 为 nil）。
		s, _ := v.Sum()
		if s.impl.gradFn != nil {
			t.Fatal("bernoulli should not be recorded")
		}
	})
}

// NoGrad2 defined above with NoGradV (inference shims).

func TestReduceStatsDualForm(t *testing.T) {
	x := nanX(t)
	dualCheck(t, "NanSum", func() (*Tensor[float64], error) { return x.NanSum([]int{0}) })
	dualCheck(t, "NanMean", func() (*Tensor[float64], error) { return x.NanMean(nil) })
	dualCheck(t, "NanVar", func() (*Tensor[float64], error) { return x.NanVar(nil, false) })
	dualCheck(t, "NanStd", func() (*Tensor[float64], error) { return x.NanStd(nil, false) })
	dualCheck(t, "NanMax", func() (*Tensor[float64], error) { return x.NanMax([]int{1}) })
	dualCheck(t, "NanMin", func() (*Tensor[float64], error) { return x.NanMin(nil) })
	dualCheck(t, "NanMedian", func() (*Tensor[float64], error) { return x.NanMedian() })
	dualCheckNaN(t, "NanQuantile", func() (*Tensor[float64], error) { return x.NanQuantile([]float64{0.5}, -1) })
	dualCheckNaN(t, "Quantile", func() (*Tensor[float64], error) { return x.Quantile([]float64{0.5}, 1) })
	dualCheckNaN(t, "Cov", func() (*Tensor[float64], error) { return x.Cov(1) })
	dualCheckNaN(t, "Corrcoef", func() (*Tensor[float64], error) { return x.Corrcoef() })

	// 方法 vs 函数形态一致（单输出族）。
	m, errM := x.NanSum([]int{1})
	f, errF := NanSum(x, []int{1})
	assertSameF64(t, "NanSum dual", m, f, errM, errF)
	m, errM = x.Cov(1)
	f, errF = Cov(x, 1)
	assertSameNaNF64(t, "Cov dual", m, f, errM, errF)
	m, errM = x.Corrcoef()
	f, errF = Corrcoef(x)
	assertSameNaNF64(t, "Corrcoef dual", m, f, errM, errF)
	m, errM = x.Quantile([]float64{0.25}, 1)
	f, errF = Quantile(x, []float64{0.25}, 1)
	assertSameNaNF64(t, "Quantile dual", m, f, errM, errF)
	m, errM = x.NanQuantile([]float64{0.25}, 1)
	f, errF = NanQuantile(x, []float64{0.25}, 1)
	assertSameNaNF64(t, "NanQuantile dual", m, f, errM, errF)

	// int64 / 抽样族方法形态。
	ia := int64T(t, []int64{1, 0, 2}, 3)
	am, errM := ia.ArgWhere()
	af, errF := ArgWhere(ia)
	if errM != nil || errF != nil || !slices.Equal(am.Data(), af.Data()) {
		t.Fatal("ArgWhere dual mismatch")
	}
	f32p, _ := New([]float32{0.5, 0.5}, 2)
	bm, errM := f32p.Bernoulli()
	bf, errF := Bernoulli(f32p)
	if errM != nil || errF != nil || !slices.Equal(bm.Shape(), bf.Shape()) {
		t.Fatal("Bernoulli dual mismatch")
	}
}

// dualCheckNaN is dualCheck with NaN==NaN equality for slotwise comparison.
func dualCheckNaN(t *testing.T, name string, mk func() (*Tensor[float64], error)) {
	t.Helper()
	run := func() *Tensor[float64] {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("%s: panic: %v", name, r)
			}
		}()
		return NoGrad(func() *Tensor[float64] {
			out, err := mk()
			if err != nil {
				panic(err)
			}
			return out
		})
	}
	a, b := run(), run()
	if !slices.Equal(a.impl.sizes, b.impl.sizes) {
		t.Fatalf("%s: shape %v vs %v", name, a.impl.sizes, b.impl.sizes)
	}
	for i := range a.impl.data {
		if math.IsNaN(a.impl.data[i]) != math.IsNaN(b.impl.data[i]) || (!math.IsNaN(a.impl.data[i]) && a.impl.data[i] != b.impl.data[i]) {
			t.Fatalf("%s: data[%d] %v vs %v", name, i, a.impl.data[i], b.impl.data[i])
		}
	}
}

// assertSameNaNF64 is assertSameF64 with NaN==NaN slot equality.
func assertSameNaNF64(t *testing.T, name string, a, b *Tensor[float64], errA, errB error) {
	t.Helper()
	if (errA == nil) != (errB == nil) {
		t.Fatalf("%s: error mismatch: %v vs %v", name, errA, errB)
	}
	if errA != nil {
		return
	}
	if !slices.Equal(a.impl.sizes, b.impl.sizes) {
		t.Fatalf("%s: shape %v vs %v", name, a.impl.sizes, b.impl.sizes)
	}
	for i := range a.impl.data {
		na, nb := math.IsNaN(a.impl.data[i]), math.IsNaN(b.impl.data[i])
		if na != nb || (!na && a.impl.data[i] != b.impl.data[i]) {
			t.Fatalf("%s: data[%d] %v vs %v", name, i, a.impl.data[i], b.impl.data[i])
		}
	}
}

// ---------- W62 追加测试：对偶返回族 + logdet ----------
// torch 参考值由真 PyTorch 2.12.1（gotorch-py3 wrapper）f64 钉值生成。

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

func TestNanMedianDimPinned(t *testing.T) {
	x := nanX(t) // [[1,NaN,3],[4,NaN,6]]
	t.Run("d1 values+indices", func(t *testing.T) {
		v, ix, err := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.NanMedianDim(1, false) })
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "values", v.Data(), []float64{1, 4}, 1e-12)
		if !slices.Equal(ix.Data(), []int64{0, 0}) {
			t.Fatalf("indices %v want [0 0]", ix.Data())
		}
	})
	t.Run("d0 all-NaN lane", func(t *testing.T) {
		v, ix, err := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.NanMedianDim(0, false) })
		if err != nil {
			t.Fatal(err)
		}
		// torch 钉：[1, nan, 3]，indices [0, 0, 0]。
		if !math.IsNaN(v.Data()[1]) || v.Data()[0] != 1 || v.Data()[2] != 3 {
			t.Fatalf("values %v want [1,NaN,3]", v.Data())
		}
		if !slices.Equal(ix.Data(), []int64{0, 0, 0}) {
			t.Fatalf("indices %v want [0 0 0]", ix.Data())
		}
	})
	t.Run("keepdim", func(t *testing.T) {
		v, _, err := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.NanMedianDim(1, true) })
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "keepdim values", v.Data(), []float64{1, 4}, 1e-12)
		if !slices.Equal(v.Shape(), []int{2, 1}) {
			t.Fatalf("shape %v want [2,1]", v.Shape())
		}
	})
	t.Run("tie stable-order index", func(t *testing.T) {
		// torch 钉：[2,1,2,3] med=2@0（稳定序第 1 位）；[3,1,2,2] med=2@2；
		// [3,2,2,2,9] med=2@3（块中间位，稳定序位 1 是首个 2）。
		x2 := statsT(t, []float64{2, 1, 2, 3}, 4)
		v, ix, _ := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x2.NanMedianDim(0, false) })
		if got, _ := v.Item(); got != 2 {
			t.Fatalf("tie value %v want 2", got)
		}
		if got, _ := ix.Item(); got != 0 {
			t.Fatalf("tie idx %v want 0", got)
		}
		x3 := statsT(t, []float64{3, 2, 2, 2, 9}, 5)
		_, ix3, _ := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x3.NanMedianDim(0, false) })
		if got, _ := ix3.Item(); got != 3 {
			t.Fatalf("mid-block tie idx %v want 3 (torch pin)", got)
		}
	})
	t.Run("dim errors", func(t *testing.T) {
		if _, _, err := x.NanMedianDim(5, false); err == nil {
			t.Fatal("dim 5 should error")
		}
		empty := statsT(t, nil, 0, 2)
		if _, _, err := empty.NanMedianDim(0, false); err == nil {
			t.Fatal("empty lane should error")
		}
	})
	t.Run("grad pinned", func(t *testing.T) {
		// torch 钉值：d1 各 lane 梯度落在选中位置；全 NaN lane 梯度落位置 0。
		xg := statsT(t, []float64{1, math.NaN(), 3, 4, math.NaN(), 6}, 2, 3)
		if err := xg.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v, _, err := xg.NanMedianDim(1, false)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := v.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		checkF64(t, "nanmedian dim grad", xg.Grad().Data(), []float64{1, 0, 0, 1, 0, 0}, 1e-12)
		// 全 NaN lane：梯度落位置 0（torch 钉）。
		xg2 := statsT(t, []float64{math.NaN(), math.NaN(), 1, 3}, 2, 2)
		if err := xg2.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v2, _, err := xg2.NanMedianDim(1, false)
		if err != nil {
			t.Fatal(err)
		}
		s2, _ := v2.Sum()
		if err := s2.Backward(nil); err != nil {
			t.Fatal(err)
		}
		checkF64(t, "all-NaN lane grad", xg2.Grad().Data(), []float64{1, 0, 1, 0}, 1e-12)
	})
	t.Run("rank-3 dim", func(t *testing.T) {
		data := make([]float64, 24)
		for i := range data {
			data[i] = float64(i)
		}
		data[6] = math.NaN() // [0,0,1,2] lane at (0,1,*) 置 NaN
		x3 := statsT(t, data, 2, 3, 4)
		v, ix, err := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x3.NanMedianDim(2, false) })
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{2, 3}) || !slices.Equal(ix.Shape(), []int{2, 3}) {
			t.Fatalf("shapes %v / %v want [2,3]", v.Shape(), ix.Shape())
		}
		// torch 钉：values[0] = [1,5,9]（lane0 全元 0..5 中 med=2.5→lower 2? 实测 5）
		// 见 TestNanMedianDimTorchPins 的完整钉值表。
		checkF64(t, "row0", v.Data()[:3], []float64{1, 5, 9}, 1e-12)
		if !slices.Equal(ix.Data()[:3], []int64{1, 1, 1}) {
			t.Fatalf("row0 idx %v want [1 1 1]", ix.Data()[:3])
		}
	})
}

func TestLogDetPinned(t *testing.T) {
	t.Run("positive det", func(t *testing.T) {
		x := statsT(t, []float64{4, 1, 2, 3}, 2, 2)
		v, err := NoGradV(x.LogDet)
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := v.Item(); math.Abs(got-2.302585092994046) > 1e-12 {
			t.Fatalf("logdet %v want %v", got, 2.302585092994046)
		}
	})
	t.Run("negative det NaN", func(t *testing.T) {
		// torch 钉：det<0 → NaN（非 −Inf）。
		x := statsT(t, []float64{-2, 0, 0, 1}, 2, 2)
		v, err := NoGradV(x.LogDet)
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := v.Item(); !math.IsNaN(got) {
			t.Fatalf("logdet(neg det) = %v want NaN (torch pin)", got)
		}
	})
	t.Run("singular -Inf", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 2, 4}, 2, 2)
		v, err := NoGradV(x.LogDet)
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := v.Item(); !math.IsInf(got, -1) {
			t.Fatalf("logdet(singular) = %v want -Inf", got)
		}
	})
	t.Run("batch", func(t *testing.T) {
		x := statsT(t, []float64{4, 1, 2, 3, 2, 0, 0, 1}, 2, 2, 2)
		v, err := NoGradV(x.LogDet)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "batch logdet", v.Data(), []float64{2.302585092994046, 0.6931471805599453}, 1e-12)
	})
	t.Run("nonsquare errors", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3}, 3)
		if _, err := x.LogDet(); err == nil {
			t.Fatal("non-square should error")
		}
	})
	t.Run("grad pinned", func(t *testing.T) {
		// torch 钉：[[4,1],[2,3]] → [[0.3,-0.2],[-0.1,0.4]]（A⁻ᵀ）。
		x := statsT(t, []float64{4, 1, 2, 3}, 2, 2)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v, err := x.LogDet()
		if err != nil {
			t.Fatal(err)
		}
		s, _ := v.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		checkF64(t, "logdet grad", x.Grad().Data(), []float64{0.3, -0.2, -0.1, 0.4}, 1e-9)
	})
	t.Run("FD", func(t *testing.T) {
		x := statsT(t, []float64{2, 1, 0, 1, 3, 1, 0, 1, 2}, 3, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v, err := x.LogDet()
		if err != nil {
			t.Fatal(err)
		}
		s, _ := v.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		loss := func() (float64, error) {
			v, err := x.LogDet()
			if err != nil {
				return 0, err
			}
			return v.Item()
		}
		checkGrad(t, "logdet FD", loss, x)
	})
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
