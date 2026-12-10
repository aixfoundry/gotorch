package gotorch

import (
	"math"
	"testing"
)

// torch special_* 对照测试：Lgamma/Logit 走 FD（f64，容差 1e-5，沿用
// fdEps/fdTol）；Digamma 与 I0/I0e/I1e 与已知表值对照，容差按 A&S 近似
// 精度写死；定义域报错单独用例。

// TestFDSinc: d/dx sinc(x) = (πx·cos(πx) − sin(πx))/(πx²) against FD（避开 0）。
func TestFDSinc(t *testing.T) {
	x := fdLeafT([]float64{0.25, 0.5, 1.3, -0.7, 2.1}, 5)
	runFD(t, "sinc", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Sinc()
	})
	// x=0 处 backward 恒 0（单侧断言：FD 不落在 0）。
	z, _ := New([]float64{0.0}, 1)
	_ = z.SetRequiresGrad(true)
	out, err := z.Sinc()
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
	if gi, _ := z.Grad().Item(); gi != 0 {
		t.Fatalf("Sinc backward at 0 = %v, want 0", gi)
	}
	// forward x=0 → 1
	v, err := NoGradErr(z.Sinc)
	if err != nil {
		t.Fatal(err)
	}
	if gi, _ := v.Item(); gi != 1 {
		t.Fatalf("Sinc(0) = %v, want 1", gi)
	}
}

// TestSincValues: sinc(0)=1、sinc(0.5)=2/π、sinc(1)=0（torch.special.sinc）。
func TestSincValues(t *testing.T) {
	cases := []struct {
		x, want, tol float64
	}{
		{0, 1, 0},
		{0.5, 2 / math.Pi, 1e-12},
		{1, 0, 1e-12},
		{-0.25, math.Sin(-math.Pi/4) / (-math.Pi / 4), 1e-12},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			x, _ := New([]float64{mk(tc.x)}, 1)
			out, err := NoGradErr(x.Sinc)
			if err != nil {
				t.Fatalf("Sinc(%v): %v", tc.x, err)
			}
			if gi, _ := out.Item(); math.Abs(gi-tc.want) > tc.tol {
				t.Fatalf("Sinc(%v) = %v, want %v", tc.x, gi, tc.want)
			}
		}
	}
}

// NoGradErr runs an op returning (*Tensor[float64], error) with recording off.
func NoGradErr(op func() (*Tensor[float64], error)) (*Tensor[float64], error) {
	SetGradEnabled(false)
	defer SetGradEnabled(true)
	return op()
}

// TestForwardOnlyNoGraph: I0/I0e/I1/I1e 是 forward-only——梯度恒零，不把
// I0±I2 之类拖进图（注释见 special.go）。Digamma 已升级可微（Trigamma）。
func TestForwardOnlyNoGraph(t *testing.T) {
	x, _ := New([]float64{1.0}, 1)
	_ = x.SetRequiresGrad(true)
	out, err := x.I1()
	if err != nil {
		t.Fatal(err)
	}
	if out.impl.gradFn == nil {
		t.Fatal("grad-on I1 should build a (zero-grad) node")
	}
	sum, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatalf("backward over forward-only I1: %v", err)
	}
	if g := x.Grad(); g == nil {
		t.Fatal("expected zero grad tensor")
	} else if gi, _ := g.Item(); gi != 0 {
		t.Fatalf("forward-only grad = %v, want 0", gi)
	}
}

// TestMaskedFillBroadcast: mask (2,1) 广播到 (2,3)。
func TestMaskedFillBroadcast(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	mask, _ := New([]bool{true, false, false}, 1, 3)
	out, err := x.MaskedFill(mask, -7)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{-7, 2, 3, -7, 5, 6}, 0) {
		t.Fatalf("masked_fill bcast %v", out.Data())
	}
	// backward：mask=true 位置 0；广播位置按展开掩码。
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	g, err := a.MaskedFill(mask, -7)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](2, 3)
	if err := g.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{0, 1, 1, 0, 1, 1}, 0) {
		t.Fatalf("masked_fill bcast grad %v", a.Grad().Data())
	}
	// 广播 FD（mask 沿 dim0 重复，梯度沿该维被掩码切分）。新 leaf，
	// 避免 checkGrad 读到上一个 backward 留下的旧梯度。
	mask2, _ := New([]bool{true, false}, 2, 1)
	runFDAll(t, "maskedFillBcast", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].MaskedFill(mask2, 5)
	})
	// 不可广播报错（(4,) 右对齐 dim1: 4≠3 且均非 1）。
	badMask, _ := New([]bool{true, false, true, false}, 4)
	if _, err := x.MaskedFill(badMask, 0); err == nil {
		t.Fatal("non-broadcastable mask must error")
	}
	// 同形旧用例仍成立（升级不回归）。
	same, _ := New([]bool{true, false, false, true}, 2, 2)
	x2 := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
	out2, err := x2.MaskedFill(same, -1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out2.Data(), []float64{-1, 2, 3, -1}, 0) {
		t.Fatalf("masked_fill same %v", out2.Data())
	}
}

// Polygamma/Ndtri 钉值：n=1 表值 ψ'(1)=π²/6、ψ'(2)=π²/6−1 精确；n=2/3 与
// Ndtri 来自真 PyTorch 2.12.1（wrapper gotorch-py3，float64，见各注释）。

// TestEntrValues: 手算 −x·ln(x)（x>0）、0→0、负→−Inf（torch 实测：
// entr(−0.5)=−inf）、NaN→NaN；torch entr(0.7) 钉值交叉确认。
func TestEntrValues(t *testing.T) {
	x, _ := New([]float64{0, 0.7, -0.5, 1, math.E}, 5)
	out, err := NoGradErr(x.Entr)
	if err != nil {
		t.Fatal(err)
	}
	d := out.Data()
	want := []float64{0, 0.2496724607571127, math.Inf(-1), 0, -math.E}
	for i := range want {
		// 显式判等：abs(NaN−x)=NaN 恒不大于 tol，旧写法会把 NaN 误放行；
		// Inf 用 == 判等，NaN 用 IsNaN。
		ok := d[i] == want[i] || (math.IsNaN(d[i]) && math.IsNaN(want[i])) ||
			(math.Abs(d[i]-want[i]) <= 1e-9 && !math.IsInf(d[i], 0) && !math.IsInf(want[i], 0))
		if !ok {
			t.Errorf("entr[%d] = %v, want %v", i, d[i], want[i])
		}
	}
	nan, _ := New([]float64{math.NaN()}, 1)
	on, err := NoGradErr(nan.Entr)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(on.Data()[0]) {
		t.Errorf("entr(NaN) = %v, want NaN", on.Data()[0])
	}
}

// pinTol picks the tolerance for a pin case: f64 inputs get the tight tol,
// f32-rounded inputs a relaxed one (rounding dominates).
func pinTol(x float64, tight float64) float64 {
	if float64(float32(x)) != x {
		return 1e-5
	}
	return tight
}

// runPins runs a scalar table through both f32/f64 input roundings.
func runPins(t *testing.T, name string, cases []struct {
	x    float64
	want float64
	src  string
}, tight float64, op func(*Tensor[float64]) (*Tensor[float64], error)) {
	t.Helper()
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			tol := pinTol(tc.x, tight)
			x, err := New([]float64{mk(tc.x)}, 1)
			if err != nil {
				t.Fatalf("%s: New: %v", name, err)
			}
			got, err := NoGradErr(func() (*Tensor[float64], error) { return op(x) })
			if err != nil {
				t.Fatalf("%s(%v): %v", name, tc.x, err)
			}
			v, _ := got.Item()
			if math.Abs(v-tc.want) > tol*math.Max(1, math.Abs(tc.want)) {
				t.Errorf("%s(%v) [%s] = %v, want %v (tol %g)", name, tc.x, tc.src, v, tc.want, tol)
			}
		}
	}
}

// slices2Equal is a local helper（避免引入 slices 到本测试文件的依赖声明
// 差异；special.go 已用 slices.Equal，这里内联）。
func slices2Equal(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestSpecialMoreDualForm: 抽样每族方法 vs 函数一致性。
func TestSpecialMoreDualForm(t *testing.T) {
	x, _ := New([]float64{0.3, 1.2}, 2)
	y, _ := New([]float64{2.0, 0.7}, 2)
	a, _ := New([]float64{2.0, 0.5}, 2)
	pairs := []struct {
		name   string
		method func() (*Tensor[float64], error)
		free   func() (*Tensor[float64], error)
	}{
		{"bessel_j0", x.BesselJ0, func() (*Tensor[float64], error) { return BesselJ0(x) }},
		{"airy", x.AiryAi, func() (*Tensor[float64], error) { return AiryAi(x) }},
		{"erfcx", x.Erfcx, func() (*Tensor[float64], error) { return Erfcx(x) }},
		{"ndtr", x.Ndtr, func() (*Tensor[float64], error) { return Ndtr(x) }},
		{"log_ndtr", x.LogNdtr, func() (*Tensor[float64], error) { return LogNdtr(x) }},
		{"gammaln", x.Gammaln, func() (*Tensor[float64], error) { return Gammaln(x) }},
		{"expit", x.Expit, func() (*Tensor[float64], error) { return Expit(x) }},
		{"k0", x.ModifiedBesselK0, func() (*Tensor[float64], error) { return ModifiedBesselK0(x) }},
		{"cheb_t", func() (*Tensor[float64], error) { return x.ChebyshevPolynomialT(3) }, func() (*Tensor[float64], error) { return ChebyshevPolynomialT(x, 3) }},
		{"sh_cheb_w", func() (*Tensor[float64], error) { return x.ShiftedChebyshevPolynomialW(2) }, func() (*Tensor[float64], error) { return ShiftedChebyshevPolynomialW(x, 2) }},
		{"herm_h", func() (*Tensor[float64], error) { return x.HermitePolynomialH(4) }, func() (*Tensor[float64], error) { return HermitePolynomialH(x, 4) }},
		{"leg_p", func() (*Tensor[float64], error) { return x.LegendrePolynomialP(5) }, func() (*Tensor[float64], error) { return LegendrePolynomialP(x, 5) }},
		{"gammainc", func() (*Tensor[float64], error) { return a.Gammainc(x) }, func() (*Tensor[float64], error) { return Gammainc(a, x) }},
		{"gammaincc", func() (*Tensor[float64], error) { return a.Gammaincc(x) }, func() (*Tensor[float64], error) { return Gammaincc(a, x) }},
		{"xlogy", func() (*Tensor[float64], error) { return x.Xlogy(y) }, func() (*Tensor[float64], error) { return Xlogy(x, y) }},
		{"xlog1py", func() (*Tensor[float64], error) { return x.Xlog1py(y) }, func() (*Tensor[float64], error) { return Xlog1py(x, y) }},
		{"polygamma_scalar", func() (*Tensor[float64], error) { return x.PolygammaScalar(4) }, func() (*Tensor[float64], error) { return PolygammaScalar(4, x) }},
	}
	for _, p := range pairs {
		m, errM := NoGradErr(p.method)
		f, errF := NoGradErr(p.free)
		if errM != nil || errF != nil {
			t.Fatalf("%s: method/free err %v/%v", p.name, errM, errF)
		}
		for i := range m.Data() {
			// NaN 等值特判（xlogy NaN 域）。
			mn, fn := math.IsNaN(m.Data()[i]), math.IsNaN(f.Data()[i])
			if mn && fn {
				continue
			}
			if m.Data()[i] != f.Data()[i] {
				t.Errorf("%s[%d]: method %v != free %v", p.name, i, m.Data()[i], f.Data()[i])
			}
		}
	}
	// 张量 n 双形态。
	nT, _ := New([]float64{2}, 1)
	xf, _ := New([]float64{0.5}, 1)
	pm, errM := NoGradErr(func() (*Tensor[float64], error) { return PolygammaN(nT, xf) })
	pf, errF := NoGradErr(func() (*Tensor[float64], error) { return PolygammaNFn(nT, xf) })
	if errM != nil || errF != nil || pm.Data()[0] != pf.Data()[0] {
		t.Fatalf("polygamma_n dual form mismatch: %v/%v", errM, errF)
	}
}
