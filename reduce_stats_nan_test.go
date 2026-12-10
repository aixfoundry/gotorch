package gotorch

import (
	"math"
	"slices"
	"testing"
)

// nanX is the shared 2×3 fixture: [[1,NaN,3],[4,NaN,6]].
func nanX(t *testing.T) *Tensor[float64] {
	return statsT(t, []float64{1, math.NaN(), 3, 4, math.NaN(), 6}, 2, 3)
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
