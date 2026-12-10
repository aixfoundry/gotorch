package gotorch

import (
	"math"
	"slices"
	"testing"
)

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
		if s.Impl.GradFn != nil {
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
	if !slices.Equal(a.Impl.Sizes, b.Impl.Sizes) {
		t.Fatalf("%s: shape %v vs %v", name, a.Impl.Sizes, b.Impl.Sizes)
	}
	for i := range a.Impl.Data {
		if math.IsNaN(a.Impl.Data[i]) != math.IsNaN(b.Impl.Data[i]) || (!math.IsNaN(a.Impl.Data[i]) && a.Impl.Data[i] != b.Impl.Data[i]) {
			t.Fatalf("%s: data[%d] %v vs %v", name, i, a.Impl.Data[i], b.Impl.Data[i])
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
	if !slices.Equal(a.Impl.Sizes, b.Impl.Sizes) {
		t.Fatalf("%s: shape %v vs %v", name, a.Impl.Sizes, b.Impl.Sizes)
	}
	for i := range a.Impl.Data {
		na, nb := math.IsNaN(a.Impl.Data[i]), math.IsNaN(b.Impl.Data[i])
		if na != nb || (!na && a.Impl.Data[i] != b.Impl.Data[i]) {
			t.Fatalf("%s: data[%d] %v vs %v", name, i, a.Impl.Data[i], b.Impl.Data[i])
		}
	}
}

// ---------- W62 追加测试：对偶返回族 + logdet ----------
// torch 参考值由真 PyTorch 2.12.1（gotorch-py3 wrapper）f64 钉值生成。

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
