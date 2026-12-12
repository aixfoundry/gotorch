package special

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// special_misc_test.go：misc 纯件测试，逐字迁自 root special_misc_test.go。
// NoGradErr/pinTol/runPins 与 root special_test.go 双份（按使用面两侧都
// 用，root 版未导出，需同步）。

// NoGradErr runs an op returning (*gotorch.Tensor[float64], error) with recording off.
func NoGradErr(op func() (*gotorch.Tensor[float64], error)) (*gotorch.Tensor[float64], error) {
	gotorch.SetGradEnabled(false)
	defer gotorch.SetGradEnabled(true)
	return op()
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
}, tight float64, op func(*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error)) {
	t.Helper()
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			tol := pinTol(tc.x, tight)
			x, err := gotorch.New([]float64{mk(tc.x)}, 1)
			if err != nil {
				t.Fatalf("%s: New: %v", name, err)
			}
			got, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return op(x) })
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

// TestEntrValues: 手算 −x·ln(x)（x>0）、0→0、负→−Inf（torch 实测：
// entr(−0.5)=−inf）、NaN→NaN；torch entr(0.7) 钉值交叉确认。
func TestEntrValues(t *testing.T) {
	x, _ := gotorch.New([]float64{0, 0.7, -0.5, 1, math.E}, 5)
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
	nan, _ := gotorch.New([]float64{math.NaN()}, 1)
	on, err := NoGradErr(nan.Entr)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(on.Data()[0]) {
		t.Errorf("entr(NaN) = %v, want NaN", on.Data()[0])
	}
}

// TestSpecialMoreDualForm: 抽样每族方法 vs 函数一致性。
func TestSpecialMoreDualForm(t *testing.T) {
	x, _ := gotorch.New([]float64{0.3, 1.2}, 2)
	y, _ := gotorch.New([]float64{2.0, 0.7}, 2)
	a, _ := gotorch.New([]float64{2.0, 0.5}, 2)
	pairs := []struct {
		name   string
		method func() (*gotorch.Tensor[float64], error)
		free   func() (*gotorch.Tensor[float64], error)
	}{
		{"bessel_j0", x.BesselJ0, func() (*gotorch.Tensor[float64], error) { return BesselJ0(x) }},
		{"airy", x.AiryAi, func() (*gotorch.Tensor[float64], error) { return AiryAi(x) }},
		{"erfcx", x.Erfcx, func() (*gotorch.Tensor[float64], error) { return Erfcx(x) }},
		{"ndtr", x.Ndtr, func() (*gotorch.Tensor[float64], error) { return Ndtr(x) }},
		{"log_ndtr", x.LogNdtr, func() (*gotorch.Tensor[float64], error) { return LogNdtr(x) }},
		{"gammaln", x.Gammaln, func() (*gotorch.Tensor[float64], error) { return Gammaln(x) }},
		{"expit", x.Expit, func() (*gotorch.Tensor[float64], error) { return Expit(x) }},
		{"k0", x.ModifiedBesselK0, func() (*gotorch.Tensor[float64], error) { return ModifiedBesselK0(x) }},
		{"cheb_t", func() (*gotorch.Tensor[float64], error) { return x.ChebyshevPolynomialT(3) }, func() (*gotorch.Tensor[float64], error) { return ChebyshevPolynomialT(x, 3) }},
		{"sh_cheb_w", func() (*gotorch.Tensor[float64], error) { return x.ShiftedChebyshevPolynomialW(2) }, func() (*gotorch.Tensor[float64], error) { return ShiftedChebyshevPolynomialW(x, 2) }},
		{"herm_h", func() (*gotorch.Tensor[float64], error) { return x.HermitePolynomialH(4) }, func() (*gotorch.Tensor[float64], error) { return HermitePolynomialH(x, 4) }},
		{"leg_p", func() (*gotorch.Tensor[float64], error) { return x.LegendrePolynomialP(5) }, func() (*gotorch.Tensor[float64], error) { return LegendrePolynomialP(x, 5) }},
		{"gammainc", func() (*gotorch.Tensor[float64], error) { return a.Gammainc(x) }, func() (*gotorch.Tensor[float64], error) { return Gammainc(a, x) }},
		{"gammaincc", func() (*gotorch.Tensor[float64], error) { return a.Gammaincc(x) }, func() (*gotorch.Tensor[float64], error) { return Gammaincc(a, x) }},
		{"xlogy", func() (*gotorch.Tensor[float64], error) { return x.Xlogy(y) }, func() (*gotorch.Tensor[float64], error) { return Xlogy(x, y) }},
		{"xlog1py", func() (*gotorch.Tensor[float64], error) { return x.Xlog1py(y) }, func() (*gotorch.Tensor[float64], error) { return Xlog1py(x, y) }},
		{"polygamma_scalar", func() (*gotorch.Tensor[float64], error) { return x.PolygammaScalar(4) }, func() (*gotorch.Tensor[float64], error) { return PolygammaScalar(4, x) }},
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
	nT, _ := gotorch.New([]float64{2}, 1)
	xf, _ := gotorch.New([]float64{0.5}, 1)
	pm, errM := NoGradErr(func() (*gotorch.Tensor[float64], error) { return PolygammaN(nT, xf) })
	pf, errF := NoGradErr(func() (*gotorch.Tensor[float64], error) { return PolygammaNFn(nT, xf) })
	if errM != nil || errF != nil || pm.Data()[0] != pf.Data()[0] {
		t.Fatalf("polygamma_n dual form mismatch: %v/%v", errM, errF)
	}
}

// TestTorchSpecialAliases: torch.special 命名薄壳与其 root 本体逐字一致
// （本批重导出审计收口；modified_bessel_i0e/i1e 在 torch.special 无符号，
// 探针 N/A 不落）。
func TestTorchSpecialAliases(t *testing.T) {
	x, _ := gotorch.New([]float64{-0.7, 0.3, 1.9}, 3)
	for _, c := range []struct {
		name string
		anon func() (*gotorch.Tensor[float64], error)
		ref  func() (*gotorch.Tensor[float64], error)
	}{
		{"psi", func() (*gotorch.Tensor[float64], error) {
			return NoGradErr(func() (*gotorch.Tensor[float64], error) { return Psi(x) })
		}, func() (*gotorch.Tensor[float64], error) {
			return NoGradErr(func() (*gotorch.Tensor[float64], error) { return Digamma(x) })
		}},
	} {
		a, errA := c.anon()
		r, errR := c.ref()
		if errA != nil || errR != nil || a.Data()[0] != r.Data()[0] {
			t.Fatalf("%s alias mismatch: %v/%v", c.name, errA, errR)
		}
	}
	m0, _ := NoGradErr(func() (*gotorch.Tensor[float64], error) { return ModifiedBesselI0(x) })
	r0, _ := NoGradErr(func() (*gotorch.Tensor[float64], error) { return I0(x) })
	m1, _ := NoGradErr(func() (*gotorch.Tensor[float64], error) { return ModifiedBesselI1(x) })
	r1, _ := NoGradErr(func() (*gotorch.Tensor[float64], error) { return I1(x) })
	if m0.Data()[2] != r0.Data()[2] || m1.Data()[2] != r1.Data()[2] {
		t.Fatal("modified_bessel alias mismatch")
	}
	er, _ := NoGradErr(func() (*gotorch.Tensor[float64], error) { return Erf(x) })
	err_, _ := NoGradErr(func() (*gotorch.Tensor[float64], error) { return gotorch.Erf(x) })
	if er.Data()[1] != err_.Data()[1] {
		t.Fatal("erf alias mismatch")
	}
	_, errErfc := NoGradErr(func() (*gotorch.Tensor[float64], error) { return Erfc(x) })
	_, errExp2 := NoGradErr(func() (*gotorch.Tensor[float64], error) { return Exp2(x) })
	_, errExpm1 := NoGradErr(func() (*gotorch.Tensor[float64], error) { return Expm1(x) })
	_, errLog1p := NoGradErr(func() (*gotorch.Tensor[float64], error) { return Log1p(x) })
	_, errRound := NoGradErr(func() (*gotorch.Tensor[float64], error) { return Round(x) })
	if errErfc != nil || errExp2 != nil || errExpm1 != nil || errLog1p != nil || errRound != nil {
		t.Fatal("unary torch.special shells errored")
	}
	sm, _ := NoGradErr(func() (*gotorch.Tensor[float64], error) { return Softmax(x, 0) })
	lsm, _ := NoGradErr(func() (*gotorch.Tensor[float64], error) { return LogSoftmax(x, 0) })
	lse, _ := NoGradErr(func() (*gotorch.Tensor[float64], error) { return Logsumexp(x, []int{0}, false) })
	// torch 语义交叉：softmax 和为 1；log_softmax = x − logsumexp。
	sum := sm.Data()[0] + sm.Data()[1] + sm.Data()[2]
	if math.Abs(sum-1) > 1e-12 || math.Abs(lsm.Data()[2]-(x.Data()[2]-lse.Data()[0])) > 1e-12 {
		t.Fatalf("softmax family shells mismatch: %v %v %v", sm.Data(), lsm.Data(), lse.Data())
	}
}
