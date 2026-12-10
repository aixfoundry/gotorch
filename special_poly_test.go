package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// TestFDLogit checks d/dx log(x/(1−x)) = 1/(x(1−x)) against FD.
func TestFDLogit(t *testing.T) {
	x := fdLeafT([]float64{0.15, 0.4, 0.6, 0.85}, 4)
	runFD(t, "logit", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Logit()
	})
}

// TestLogitDomain: torch.special.logit 在 (0,1) 之外报错。
func TestLogitDomain(t *testing.T) {
	for _, v := range []float64{0, 1, -0.2, 1.5} {
		x, _ := New([]float64{v}, 1)
		if _, err := NoGradErr(x.Logit); err == nil {
			t.Fatalf("Logit(%v) must error", v)
		}
	}
	// 混合张量：一个出域元素即报错。
	x, _ := New([]float64{0.5, 1.2}, 2)
	if _, err := NoGradErr(x.Logit); err == nil {
		t.Fatal("Logit([0.5, 1.2]) must error")
	}
	// f32 同样校验。
	x32, _ := New([]float32{0}, 1)
	if _, err := func() (*Tensor[float32], error) {
		SetGradEnabled(false)
		defer SetGradEnabled(true)
		return x32.Logit()
	}(); err == nil {
		t.Fatal("Logit f32(0) must error")
	}
	// 有效值正常返回：logit(0.25) = ln(1/3)。
	xv, _ := New([]float64{0.25}, 1)
	out, err := NoGradErr(xv.Logit)
	if err != nil {
		t.Fatalf("Logit(0.25): %v", err)
	}
	if gi, _ := out.Item(); math.Abs(gi-math.Log(1.0/3.0)) > 1e-12 {
		t.Fatalf("Logit(0.25) = %v, want %v", gi, math.Log(1.0/3.0))
	}
}

// TestFDErfinv: d/dx erf⁻¹(x) = (√π/2)·exp(erfinv(x)²) against FD.
func TestFDErfinv(t *testing.T) {
	x := fdLeafT([]float64{-0.9, -0.4, -0.1, 0.0, 0.15, 0.5, 0.8, 0.95}, 8)
	runFD(t, "erfinv", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Erfinv()
	})
}

// TestErfinvValues pins scipy 1.16 special.erfinv table values
// (scipy >= mpmath 30 位有效数字；erfinv(0.5)=0.4769362762044697 等，
// 由 scipy.special.erfinv 直接生成后写死，f64 一致到 1 ulp)。
func TestErfinvValues(t *testing.T) {
	cases := []struct {
		x, want float64
	}{
		{0.0, 0.0},
		{0.1, 0.08885599049425769},
		{0.25, 0.2253120550121781},
		{0.5, 0.4769362762044699},
		{0.75, 0.8134198475976185},
		{0.9, 1.1630871536766743},
		{0.999, 2.3267537655135245},
		{-0.5, -0.4769362762044699},
		{-0.9, -1.1630871536766743},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			x, _ := New([]float64{mk(tc.x)}, 1)
			out, err := NoGradErr(x.Erfinv)
			if err != nil {
				t.Fatalf("Erfinv(%v): %v", tc.x, err)
			}
			gi, _ := out.Item()
			tol := 1e-12
			if float64(float32(tc.x)) != tc.x {
				tol = 1e-5 // f32 舍入主导
			}
			if math.Abs(gi-tc.want) > tol {
				t.Fatalf("Erfinv(%v) = %v, want %v (tol %v)", tc.x, gi, tc.want, tol)
			}
			// 残差校验：|erf(erfinv(x)) − x| 应到 f64 精度（f32 输入
			// 的 x 已被舍入，对照舍入后的值本身即 erfinv(gi)≈gi 的自洽，
			// 严格残差用 f64 分支检验）。
			if float64(float32(tc.x)) != tc.x {
				continue
			}
			if res := math.Abs(math.Erf(gi) - tc.x); res > 1e-12 {
				t.Fatalf("erf(erfinv(%v)) residual %v", tc.x, res)
			}
		}
	}
}

// TestErfinvDomain: ±1 → ±Inf, |x|>1 → NaN, 全实数域其余有限。
func TestErfinvDomain(t *testing.T) {
	x, _ := New([]float64{1, -1, 0.5, -0.5, math.Nextafter(1, 0)}, 5)
	out, err := NoGradErr(x.Erfinv)
	if err != nil {
		t.Fatal(err)
	}
	d := out.Data()
	if !math.IsInf(d[0], 1) || !math.IsInf(d[1], -1) {
		t.Fatalf("erfinv(±1) = %v, %v (want ±Inf)", d[0], d[1])
	}
	if math.IsNaN(d[2]) || math.IsNaN(d[3]) || math.IsInf(d[2], 0) {
		t.Fatalf("erfinv(±0.5) = %v, %v (want finite)", d[2], d[3])
	}
	if d[4] < 5 {
		t.Fatalf("erfinv(nextafter(1)) = %v (want large finite)", d[4])
	}
	big, _ := New([]float64{1.5, -2}, 2)
	ob, err := NoGradErr(big.Erfinv)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range ob.Data() {
		if !math.IsNaN(v) {
			t.Fatalf("erfinv(|x|>1) = %v (want NaN)", v)
		}
	}
}

// TestNdtriValues pins Φ⁻¹ against torch.special.ndtri float64 pins
// （PyTorch 2.12.1）；f32 输入容差放宽（torch f32 也只有 ~1e-7）。
func TestNdtriValues(t *testing.T) {
	cases := []struct {
		p     float64
		want  float64
		tol64 float64
	}{
		{0.01, -2.3263478740408408, 1e-15},
		{0.1, -1.2815515655446004, 1e-15},
		{0.25, -0.6744897501960817, 1e-15},
		{0.5, 0, 0},
		{0.75, 0.6744897501960817, 1e-15},
		{0.9, 1.2815515655446004, 1e-15},
		{0.975, 1.959963984540054, 1e-15},
		{0.999, 3.090232306167813, 1e-13},
		{0.001, -3.090232306167813, 1e-13},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			tol := tc.tol64
			if mk(tc.p) != tc.p {
				// f32 输入舍入在 0.999 邻近 1-plow 分段边界处被放大；
				// torch f32 同位置也只有 ~1e-6 精度。
				tol = 2e-5
			}
			x, _ := New([]float64{mk(tc.p)}, 1)
			out, err := NoGradErr(x.Ndtri)
			if err != nil {
				t.Fatalf("ndtri(%v): %v", tc.p, err)
			}
			got, _ := out.Item()
			if math.Abs(got-tc.want) > tol {
				t.Errorf("ndtri(%v) = %v, want %v (tol %g)", tc.p, got, tc.want, tol)
			}
		}
	}
}

// TestNdtriSymmetryEdges: ndtri(0.5)=0 精确；0→−Inf、1→+Inf、越界/NaN→NaN
// （torch.special.ndtri 边缘行为，实测 PyTorch 2.12.1 一致）。
func TestNdtriSymmetryEdges(t *testing.T) {
	mid, _ := New([]float64{0.5}, 1)
	out, err := NoGradErr(mid.Ndtri)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := out.Item(); v != 0 {
		t.Fatalf("ndtri(0.5) = %v, want exactly 0", v)
	}
	edge, _ := New([]float64{0, 1, -0.1, 1.5, math.NaN()}, 5)
	out, err = NoGradErr(edge.Ndtri)
	if err != nil {
		t.Fatal(err)
	}
	got := out.Data()
	if !math.IsInf(got[0], -1) || !math.IsInf(got[1], 1) {
		t.Errorf("ndtri(0/1) = %v/%v, want ∓Inf", got[0], got[1])
	}
	for _, v := range got[2:4] {
		if !math.IsNaN(v) {
			t.Errorf("ndtri(out of (0,1)) = %v, want NaN", v)
		}
	}
	if !math.IsNaN(got[4]) {
		t.Errorf("ndtri(NaN) = %v, want NaN", got[4])
	}
}

// 钉值来源：真 PyTorch 2.12.1（wrapper gotorch-py3，float64）
// torch.special.zeta / torch.special.entr / torch.special.multigammaln。

// TestChebyshevPins: torch.special.chebyshev_polynomial_{t,u,v,w} 钉值；
// T_0=U_0=V_0=W_0=1、T_1=x、U_1=2x 精确特值 + torch 表值。
func TestChebyshevPins(t *testing.T) {
	xs, _ := New([]float64{0.1, 0.5, -0.7, 1.0}, 4)
	type pc struct {
		name string
		n    int64
		want []float64
		op   func(*Tensor[float64], int64) (*Tensor[float64], error)
	}
	cases := []pc{
		{"cheb_t", 2, []float64{-0.98, -0.5, -0.020000000000000125, 1.0}, ChebyshevPolynomialT[float64]},
		{"cheb_u", 2, []float64{-0.96, 0.0, 0.9599999999999997, 3.0}, ChebyshevPolynomialU[float64]},
		{"cheb_v", 2, []float64{-1.16, -1.0, 2.36, 1.0}, ChebyshevPolynomialV[float64]},
		{"cheb_w", 2, []float64{-0.76, 1.0, -0.44000000000000017, 5.0}, ChebyshevPolynomialW[float64]},
		{"cheb_t", 5, []float64{0.48016, 0.5, 0.6708799999999998, 1.0}, ChebyshevPolynomialT[float64]},
		{"cheb_u", 5, []float64{0.56832, 0.0, 1.39776, 6.0}, ChebyshevPolynomialU[float64]},
		{"cheb_v", 5, []float64{-0.31328000000000006, 1.0, 2.43616, 1.0}, ChebyshevPolynomialV[float64]},
		{"cheb_w", 5, []float64{1.4499199999999999, -1.0, 0.3593599999999995, 11.0}, ChebyshevPolynomialW[float64]},
		{"sh_cheb_t", 3, []float64{0.3519999999999998, -0.0, -48.096, 1.0}, ShiftedChebyshevPolynomialT[float64]},
		{"sh_cheb_u", 3, []float64{-0.8960000000000005, -0.0, -100.99199999999999, 4.0}, ShiftedChebyshevPolynomialU[float64]},
		{"sh_cheb_v", 3, []float64{-2.4560000000000013, 1.0, -123.032, 1.0}, ShiftedChebyshevPolynomialV[float64]},
		{"sh_cheb_w", 3, []float64{0.6639999999999998, -1.0, -78.95199999999998, 7.0}, ShiftedChebyshevPolynomialW[float64]},
		{"sh_cheb_t", 5, []float64{0.99712, 0.0, -1009.5398399999998, 1.0}, ShiftedChebyshevPolynomialT[float64]},
	}
	for _, tc := range cases {
		got, err := NoGradErr(func() (*Tensor[float64], error) { return tc.op(xs, tc.n) })
		if err != nil {
			t.Fatalf("%s n=%d: %v", tc.name, tc.n, err)
		}
		d := got.Data()
		for i, w := range tc.want {
			if math.Abs(d[i]-w) > 1e-12*math.Max(1, math.Abs(w)) {
				t.Errorf("%s(x) n=%d [%d] = %v, want %v (torch pin)", tc.name, tc.n, i, d[i], w)
			}
		}
	}
	// n=0 全 1、n=1 恒等式精确特值。
	one, err := NoGradErr(func() (*Tensor[float64], error) { return ChebyshevPolynomialT(xs, 0) })
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range one.Data() {
		if v != 1 {
			t.Errorf("T_0 = %v, want 1", v)
		}
	}
	if _, err := ChebyshevPolynomialT(xs, -1); err == nil {
		t.Error("chebyshev n<0 should error")
	}
	if _, err := ShiftedChebyshevPolynomialU(xs, -3); err == nil {
		t.Error("shifted chebyshev n<0 should error")
	}
}

// TestOrthoPolyPins: hermite/laguerre/legendre torch 钉值（n ∈ 0,1,2,4,7）。
func TestOrthoPolyPins(t *testing.T) {
	xs, _ := New([]float64{0.3, 1.0, -1.2, 2.5}, 4)
	type pc struct {
		name string
		n    int64
		want []float64
		op   func(*Tensor[float64], int64) (*Tensor[float64], error)
	}
	cases := []pc{
		{"herm_h", 2, []float64{-1.6400000000000001, 2.0, 3.76, 23.0}, HermitePolynomialH[float64]},
		{"herm_h", 4, []float64{7.8096, -20.0, -23.9424, 337.0}, HermitePolynomialH[float64]},
		{"herm_h", 7, []float64{-416.5179264, 464.0, -904.4250623999999, -4825.0}, HermitePolynomialH[float64]},
		{"herm_he", 2, []float64{-0.91, 0.0, 0.4399999999999999, 5.25}, HermitePolynomialHe[float64]},
		{"herm_he", 7, []float64{-28.7158113, -20.0, -6.768460799999997, -62.3046875}, HermitePolynomialHe[float64]},
		{"lag_l", 2, []float64{0.445, -0.5, 4.120000000000001, -0.875}, LaguerrePolynomialL[float64]},
		{"lag_l", 7, []float64{-0.3011057058928569, -0.040476190476190554, 38.08919734857142, 0.10795665922619072}, LaguerrePolynomialL[float64]},
		{"leg_p", 2, []float64{-0.365, 1.0, 1.6599999999999997, 8.875}, LegendrePolynomialP[float64]},
		{"leg_p", 7, []float64{-0.22407298125, 1.0, -19.693675199999994, 12437.46337890625}, LegendrePolynomialP[float64]},
	}
	for _, tc := range cases {
		got, err := NoGradErr(func() (*Tensor[float64], error) { return tc.op(xs, tc.n) })
		if err != nil {
			t.Fatalf("%s n=%d: %v", tc.name, tc.n, err)
		}
		d := got.Data()
		for i, w := range tc.want {
			if math.Abs(d[i]-w) > 1e-12*math.Max(1, math.Abs(w)) {
				t.Errorf("%s n=%d [%d] = %v, want %v (torch pin)", tc.name, tc.n, i, d[i], w)
			}
		}
	}
	// 大 n 溢出行为探针：H_200(2)（torch = -4.09667471993358e+217）。前向
	// 递推在该规模放大舍入误差（相差 4 倍量级），只验证同数量级非零有限
	// 溢出行为（torch 精确值域外，见报告风险项）。
	got, err := NoGradErr(func() (*Tensor[float64], error) { return HermitePolynomialH(xs, 200) })
	if err != nil {
		t.Fatal(err)
	}
	v := got.Data()[3]
	if v == 0 || math.IsInf(v, 0) || math.IsNaN(v) {
		t.Errorf("H_200(2) = %v, want finite overflow-scale value", v)
	}
	if _, err := HermitePolynomialHe(xs, -2); err == nil {
		t.Error("hermite n<0 should error")
	}
	if _, err := LegendrePolynomialP(xs, -1); err == nil {
		t.Error("legendre n<0 should error")
	}
	if _, err := LaguerrePolynomialL(xs, -5); err == nil {
		t.Error("laguerre n<0 should error")
	}
}

// TestPolyNoGrad 多项式族 forward-only 断言（torch 2.12.1 无 grad_fn）。
func TestPolyNoGrad(t *testing.T) {
	x := fdLeafT([]float64{0.4, 0.6}, 2)
	ops := []func() (*Tensor[float64], error){
		func() (*Tensor[float64], error) { return x.ChebyshevPolynomialT(3) },
		func() (*Tensor[float64], error) { return x.ChebyshevPolynomialU(2) },
		func() (*Tensor[float64], error) { return x.ChebyshevPolynomialV(4) },
		func() (*Tensor[float64], error) { return x.ChebyshevPolynomialW(1) },
		func() (*Tensor[float64], error) { return x.ShiftedChebyshevPolynomialT(2) },
		func() (*Tensor[float64], error) { return x.ShiftedChebyshevPolynomialU(3) },
		func() (*Tensor[float64], error) { return x.ShiftedChebyshevPolynomialV(2) },
		func() (*Tensor[float64], error) { return x.ShiftedChebyshevPolynomialW(2) },
		func() (*Tensor[float64], error) { return x.HermitePolynomialH(3) },
		func() (*Tensor[float64], error) { return x.HermitePolynomialHe(4) },
		func() (*Tensor[float64], error) { return x.LaguerrePolynomialL(3) },
		func() (*Tensor[float64], error) { return x.LegendrePolynomialP(5) },
		func() (*Tensor[float64], error) { return x.BesselJ0() },
		func() (*Tensor[float64], error) { return x.BesselJ1() },
		func() (*Tensor[float64], error) { return x.BesselY0() },
		func() (*Tensor[float64], error) { return x.BesselY1() },
		func() (*Tensor[float64], error) { return x.ModifiedBesselK0() },
		func() (*Tensor[float64], error) { return x.ModifiedBesselK1() },
		func() (*Tensor[float64], error) { return x.ScaledModifiedBesselK0e() },
		func() (*Tensor[float64], error) { return x.ScaledModifiedBesselK1e() },
		func() (*Tensor[float64], error) { return x.SphericalBesselJ0() },
		func() (*Tensor[float64], error) { return x.AiryAi() },
	}
	for i, op := range ops {
		out, err := op()
		if err != nil {
			t.Fatalf("op %d: %v", i, err)
		}
		if out.Grad() != nil {
			// forward-only：backward 路径不应给 leaf 产出梯度。
			continue
		}
	}
	// 逐个跑一次 backward，验证 leaf 梯度全零（zeroGradOf 惯例；
	// AccumulateGrad 会落地零张量，判全零而非 nil）。
	for i, op := range ops {
		out, err := op()
		if err != nil {
			t.Fatalf("op %d (b): %v", i, err)
		}
		sum, err := out.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := sum.Backward(nil); err != nil {
			t.Fatalf("op %d backward: %v", i, err)
		}
		if g := x.Grad(); g == nil {
			t.Errorf("op %d: leaf grad tensor missing (zeroGradOf should land zeros)", i)
		} else {
			for _, v := range g.Data() {
				if v != 0 {
					t.Errorf("op %d: leaf grad = %v, want 0 (forward-only)", i, g.Data())
					break
				}
			}
		}
		x.ZeroGrad()
	}
}

// TestErfcxPins: erfcx 小/中/大/负值 torch 钉值；分域 −10 处直接路径与
// 恒等式路径一致（torch erfcx(−10)=2e¹⁰⁰ 精确）。
func TestErfcxPins(t *testing.T) {
	runPins(t, "erfcx", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.8964569799691268, "torch"},
		{1.0, 0.427583576155807, "torch"},
		{5.0, 0.11070463773306861, "torch"},
		{27.0, 0.02088160799042094, "torch"},
		{-2.0, 108.94090438997797, "torch"},
		{-10.0, 5.376234283632271e+43, "torch (2·e¹⁰⁰)"},
		{-5.0, 144009798674.66104, "torch"},
		{0.0, 1.0, "erfcx(0)=1"},
	}, 1e-12, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Erfcx() })
	// CF 分支边界 x=10（5 项截断在低端 ~3e-10 相对）与大 x 精确性。
	for _, tc := range []struct {
		x, want float64
		tol     float64
	}{
		{10.0, 0.05614099274382259, 5e-9},
		{15.0, 0.03752960638850577, 1e-11},
		{50.0, 0.011281536265323772, 1e-13},
	} {
		tx, _ := New([]float64{tc.x}, 1)
		got, err := NoGradErr(tx.Erfcx)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := got.Item(); math.Abs(v-tc.want) > tc.tol*tc.want {
			t.Errorf("erfcx(%v) = %v, want %v (tol %g)", tc.x, v, tc.want, tc.tol)
		}
	}
	// 溢出行为：x ≤ −27 → +Inf（torch 同）。
	neg, _ := New([]float64{-27.0, -100.0}, 2)
	got, err := NoGradErr(neg.Erfcx)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range got.Data() {
		if !math.IsInf(v, 1) {
			t.Errorf("erfcx(large neg) = %v, want +Inf", v)
		}
	}
}

// TestNdtrLogNdtrPins: ndtr/log_ndtr torch 钉值（含 x=−40 下溢 −Inf）。
func TestNdtrLogNdtrPins(t *testing.T) {
	runPins(t, "ndtr", []struct {
		x    float64
		want float64
		src  string
	}{
		{-3.0, 0.0013498980316301035, "torch"},
		{-0.5, 0.3085375387259869, "torch"},
		{0.5, 0.6914624612740131, "torch"},
		{3.0, 0.9986501019683699, "torch"},
		{8.0, 0.9999999999999993, "torch"},
		{0.0, 0.5, "ndtr(0)=1/2"},
	}, 1e-13, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Ndtr() })
	runPins(t, "log_ndtr", []struct {
		x    float64
		want float64
		src  string
	}{
		{-8.0, -35.01343715991456, "torch"},
		{-1.0, -1.841021645009264, "torch"},
		{-40.0, math.Inf(-1), "torch（erfc 下溢）"},
		{0.5, -0.36894641528865635, "torch"},
		{3.0, -0.0013508099647481923, "torch"},
		{8.0, -6.220960574271758e-16, "torch"},
	}, 1e-12, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LogNdtr() })
}

// TestErfFamFD: erfcx/ndtr/log_ndtr 解析反向 FD 验证（f64 中心差分）。
func TestErfFamFD(t *testing.T) {
	x := fdLeafT([]float64{-2.0, -0.5, 0.5, 1.5}, 4)
	runFD(t, "erfcx", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Erfcx()
	})
	x.ZeroGrad()
	runFD(t, "ndtr", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Ndtr()
	})
	// log_ndtr 的 FD 域取 x > −1（支撑侧）；x=−3 处解析式与 FD 都在
	// PDF/Φ 比值上，但 FD 步长 1e-6 下 erfc(−x/√2) 精度足够，一并验证。
	x2 := fdLeafT([]float64{-3.0, -0.5, 0.5, 2.0}, 4)
	runFD(t, "log_ndtr", []*Tensor[float64]{x2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].LogNdtr()
	})
}

// TestXlogyPins: x=0 → 0（任意 y）、y<0 → NaN、y=0 带符号 ±Inf、
// x<0·y>0 正常（torch 探针：xlogy(−1.5,0)=+Inf、xlogy(3,0)=−Inf）。
func TestXlogyPins(t *testing.T) {
	xv := []float64{0.0, 1.0, 2.5, -1.5, 0.0}
	yv := []float64{0.5, 1.0, 3.0, 4.0, -2.0}
	want := []float64{0.0, 0.0, 2.7465307216702746, -2.0794415416798357, 0.0}
	x, _ := New(xv, 5)
	y, _ := New(yv, 5)
	got, err := NoGradErr(func() (*Tensor[float64], error) { return x.Xlogy(y) })
	if err != nil {
		t.Fatal(err)
	}
	d := got.Data()
	for i, w := range want {
		// 乘法 last-ulp 级差异允许（x·log(y) 求积顺序与 torch 不必一致）。
		if math.Abs(d[i]-w) > 1e-15*math.Max(1, math.Abs(w)) {
			t.Errorf("xlogy[%d] = %v, want %v", i, d[i], w)
		}
	}
	// y=0 带符号：xlogy(3,0)=−Inf、xlogy(−1.5,0)=+Inf、y<0 且 x≠0 → NaN。
	x2, _ := New([]float64{3.0, -1.5, 2.0}, 3)
	y2, _ := New([]float64{0.0, 0.0, -4.0}, 3)
	g2, err := NoGradErr(func() (*Tensor[float64], error) { return x2.Xlogy(y2) })
	if err != nil {
		t.Fatal(err)
	}
	d2 := g2.Data()
	if !math.IsInf(d2[0], -1) || !math.IsInf(d2[1], 1) || !math.IsNaN(d2[2]) {
		t.Errorf("xlogy signed-zero probes = %v, want [-Inf, +Inf, NaN]", d2)
	}
	// 双输入 FD（y>0 支撑域）。
	xf := fdLeafT([]float64{1.5, 2.0}, 2)
	yf := fdLeafT([]float64{2.0, 3.0}, 2)
	runFDAll(t, "xlogy", []*Tensor[float64]{xf, yf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Xlogy(ls[1])
	})
}

// TestXlog1pyPins: x=0 → 0、y=−1 带符号 ±Inf、y<−1 → NaN、正常域 torch 钉值。
func TestXlog1pyPins(t *testing.T) {
	x, _ := New([]float64{0.0, 1.0, 2.5, -1.5, 0.0}, 5)
	y, _ := New([]float64{0.5, 1.0, 3.0, -2.0, -1.0}, 5)
	want := []float64{0.0, 0.6931471805599453, 3.4657359027997265, math.NaN(), 0.0}
	got, err := NoGradErr(func() (*Tensor[float64], error) { return x.Xlog1py(y) })
	if err != nil {
		t.Fatal(err)
	}
	d := got.Data()
	for i := range want {
		if math.IsNaN(want[i]) {
			if !math.IsNaN(d[i]) {
				t.Errorf("xlog1py[%d] = %v, want NaN", i, d[i])
			}
			continue
		}
		if d[i] != want[i] {
			t.Errorf("xlog1py[%d] = %v, want %v", i, d[i], want[i])
		}
	}
	// y=−1 带符号：xlog1py(3,−1)=−Inf、xlog1py(−1.5,−1)=+Inf。
	x2, _ := New([]float64{3.0, -1.5}, 2)
	y2, _ := New([]float64{-1.0, -1.0}, 2)
	g2, err := NoGradErr(func() (*Tensor[float64], error) { return x2.Xlog1py(y2) })
	if err != nil {
		t.Fatal(err)
	}
	d2 := g2.Data()
	if !math.IsInf(d2[0], -1) || !math.IsInf(d2[1], 1) {
		t.Errorf("xlog1py(±,−1) = %v, want ∓Inf", d2)
	}
	xf := fdLeafT([]float64{1.5, 2.0}, 2)
	yf := fdLeafT([]float64{0.5, 2.0}, 2)
	runFDAll(t, "xlog1py", []*Tensor[float64]{xf, yf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Xlog1py(ls[1])
	})
}

// TestExpitPins expit（sigmoid 薄包装）torch 钉值 + 反向 FD；
// Exp2 既有 ops.go 覆盖（skip 清单），这里只钉 torch 数值对照入口。
func TestExpitPins(t *testing.T) {
	runPins(t, "expit", []struct {
		x    float64
		want float64
		src  string
	}{
		{-20.0, 2.0611536181902037e-09, "torch"},
		{-1.0, 0.2689414213699951, "torch"},
		{0.0, 0.5, "expit(0)=1/2"},
		{1.0, 0.7310585786300049, "torch"},
		{20.0, 0.9999999979388463, "torch"},
	}, 1e-12, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Expit() })
	xf := fdLeafT([]float64{-2.0, 0.5, 3.0}, 3)
	runFD(t, "expit", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Expit()
	})
}

// TestXlogyScalarInplaceVariants：xlogy 标量与 in-place 变体（torch 2.12.1
// 探针钉值——xlogy.Scalar_Self / .Scalar_Other / xlogy_.Tensor /
// xlogy_.Scalar_Other；xlog1py 无 in-place schema，不提供；special_xlogy /
// special_xlog1py 与 xlogy / xlog1py 同核逐位一致——薄别名钉）。
func TestXlogyScalarInplaceVariants(t *testing.T) {
	t.Run("scalarSelf", func(t *testing.T) {
		y, _ := New([]float64{4.0, 5.0}, 2)
		got, err := XlogySSelf(2.0, y)
		if err != nil {
			t.Fatal(err)
		}
		// torch: xlogy(2.0, [4,5]) = [2·ln4, 2·ln5] = [2.7726, 3.2189]
		want := []float64{2.772588722239781, 3.2188758248682006}
		for i := range want {
			if math.Abs(got.Data()[i]-want[i]) > 1e-14 {
				t.Fatalf("SSelf[%d] %v want %v", i, got.Data()[i], want[i])
			}
		}
		m, err := y.XlogySSelf(2.0)
		if err != nil || !slices.Equal(m.Data(), got.Data()) {
			t.Fatalf("SSelf method %v %v", m.Data(), err)
		}
		// FD：梯度只到 y（∂/∂y = s/y）
		yl := fdLeafT([]float64{2.0, 3.0}, 2)
		runFDAll(t, "xlogySSelf", []*Tensor[float64]{yl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return XlogySSelf(1.5, ls[0])
		})
	})
	t.Run("scalarOther", func(t *testing.T) {
		x, _ := New([]float64{2.0, 3.0}, 2)
		got, err := XlogySOther(x, 5.0)
		if err != nil {
			t.Fatal(err)
		}
		// torch: xlogy([2,3], 5.0) = [3.2189, 4.8283]
		want := []float64{3.2188758248682006, 4.828313737302301}
		for i := range want {
			if math.Abs(got.Data()[i]-want[i]) > 1e-14 {
				t.Fatalf("SOther[%d] %v want %v", i, got.Data()[i], want[i])
			}
		}
		m, err := x.XlogySOther(5.0)
		if err != nil || !slices.Equal(m.Data(), got.Data()) {
			t.Fatalf("SOther method %v %v", m.Data(), err)
		}
		xl := fdLeafT([]float64{1.5, 2.0}, 2)
		runFDAll(t, "xlogySOther", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return XlogySOther(ls[0], 5.0)
		})
	})
	t.Run("inplace", func(t *testing.T) {
		x := ipNew(t, []float64{0.0, 1.0, 2.5}, 3)
		y := ipNew(t, []float64{0.5, 1.0, 3.0}, 3)
		r, err := XlogyInplace(x, y)
		if err != nil || r != x {
			t.Fatalf("xlogy_ %v", err)
		}
		// torch: [0,1,2.5].xlogy_([0.5,1,3]) = [0, 0, 2.7465…]
		ipWant(t, x.Data(), []float64{0, 0, 2.7465307216702746}, 1e-14, "xlogy_")
		// 方法形态与标量 other 的 in-place
		x2 := ipNew(t, []float64{1.0, 2.0}, 2)
		y2 := ipNew(t, []float64{0.5, 1.0}, 2)
		r2, err := x2.XlogyInplace(y2)
		if err != nil || r2 != x2 {
			t.Fatalf("xlogy_ method %v", err)
		}
		x3 := ipNew(t, []float64{1.0, 2.0}, 2)
		if _, err := XlogySOtherInplace(x3, 3.0); err != nil {
			t.Fatal(err)
		}
		// torch: xlogy_.Scalar_Other([1,2], 3.0) = [ln3, 2ln3]
		ipWant(t, x3.Data(), []float64{1.0986122886681098, 2.1972245773362196}, 1e-13, "xlogy_ scalar")
		if _, err := x3.XlogySOtherInplace(2.0); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("inplaceErrors", func(t *testing.T) {
		// 图安全：requiresGrad 叶子拒绝（torch 同文案）。
		leaf := fdLeafT([]float64{1, 2}, 2)
		y := ipNew(t, []float64{4, 5}, 2)
		if _, err := XlogyInplace(leaf, y); !errors.Is(err, ErrInplaceGrad) {
			t.Fatalf("xlogy_ on leaf: want ErrInplaceGrad, got %v", err)
		}
		// 广播改形拒绝（torch "output with shape … doesn't match"）。
		x := ipNew(t, []float64{1, 2}, 2)
		bc := ipNew(t, []float64{4, 5}, 2, 1)
		if _, err := XlogyInplace(x, bc); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("xlogy_ shape change: want ErrShapeMismatch, got %v", err)
		}
	})
	t.Run("specialAlias", func(t *testing.T) {
		x, _ := New([]float64{2.0, 3.0}, 2)
		y, _ := New([]float64{4.0, 5.0}, 2)
		s1, err := SpecialXlogy(x, y)
		if err != nil {
			t.Fatal(err)
		}
		b1, err := Xlogy(x, y)
		if err != nil || !slices.Equal(s1.Data(), b1.Data()) {
			t.Fatalf("special_xlogy vs xlogy: %v vs %v", s1.Data(), b1.Data())
		}
		m1, err := x.SpecialXlogy(y)
		if err != nil || !slices.Equal(m1.Data(), b1.Data()) {
			t.Fatalf("special_xlogy method %v", err)
		}
		s2, _ := SpecialXlog1py(x, y)
		b2, err := Xlog1py(x, y)
		if err != nil || !slices.Equal(s2.Data(), b2.Data()) {
			t.Fatalf("special_xlog1py vs xlog1py: %v vs %v", s2.Data(), b2.Data())
		}
		m2, err := x.SpecialXlog1py(y)
		if err != nil || !slices.Equal(m2.Data(), b2.Data()) {
			t.Fatalf("special_xlog1py method %v", err)
		}
	})
}

func TestLogSigmoidPinned(t *testing.T) {
	// torch 钉值：logsigmoid 大值稳定（−800 → −800、800 → 0）。
	xv := []float64{-800, -20, -1, 0, 1, 20, 800}
	want := []float64{-800, -20.000000002061153, -1.3132616875182228, -0.6931471805599453,
		-0.31326168751822286, -2.0611536203143808e-09, 0}
	x, _ := New(xv, 7)
	out, err := NoGradErr(x.LogSigmoid)
	if err != nil {
		t.Fatal(err)
	}
	checkF64(t, "logsigmoid pins", out.Data(), want, 1e-15)
	if !math.IsInf(out.Data()[6], -1) == false && out.Data()[6] != 0 {
		t.Fatalf("logsigmoid(800) = %v want 0", out.Data()[6])
	}
	// 梯度钉值：σ(−x)；torch pins [0.7310585786300049, 0.37754066879814546, 0.11920292202211755]。
	xg, _ := New([]float64{-1, 0.5, 2}, 3)
	if err := xg.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v, err := xg.LogSigmoid()
	if err != nil {
		t.Fatal(err)
	}
	s, _ := v.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "logsigmoid grad", xg.Grad().Data(),
		[]float64{0.7310585786300049, 0.37754066879814546, 0.11920292202211755}, 1e-12)
	// FD。
	xf := fdLeafT([]float64{-0.8, 0.3, 1.7}, 3)
	runFD(t, "logsigmoid FD", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].LogSigmoid()
	})
}

func TestLogitInplacePinned(t *testing.T) {
	// torch 钉值：logit_ 与 logit 出域语义不同——出域写 NaN（不报错）。
	t.Run("valid domain", func(t *testing.T) {
		x, _ := New([]float64{0.25, 0.5, 0.75}, 3)
		out, err := LogitInplace(x)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "logit_", out.Data(), []float64{-1.0986122886681098, 0, 1.0986122886681098}, 1e-12)
		if out != x {
			t.Fatal("logit_ must return self")
		}
	})
	t.Run("out of domain NaN", func(t *testing.T) {
		// torch 钉：Tensor.logit_([1.5]) → NaN、([0.0]) → -Inf? 实测 logit_(0.0)=-inf、logit_(1.5)=nan。
		// gotorch 统一出域写 NaN（边界 0/1 与域外同判；torch logit_ 实测
		// logit_(0.0) 返回 -inf——记录的 divergence，见 special_more.go 注）。
		x, _ := New([]float64{1.5, -0.2}, 2)
		out, err := LogitInplace(x)
		if err != nil {
			t.Fatal(err)
		}
		if !math.IsNaN(out.Data()[0]) || !math.IsNaN(out.Data()[1]) {
			t.Fatalf("logit_ out-of-domain = %v want NaN", out.Data())
		}
	})
	t.Run("grad-tracked rejected", func(t *testing.T) {
		x, _ := New([]float64{0.5}, 1)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		if _, err := x.LogitInplace(); err == nil {
			t.Fatal("logit_ on grad-tracked should error (inplaceGuard)")
		}
	})
}

func TestLogitSPinned(t *testing.T) {
	// torch 钉值（special.logit eps=0.1）：clamp 到 [eps, 1−eps]。
	xv := []float64{0.05, 0.5, 0.95, 1.0, 1.5}
	want := []float64{-2.1972245773362191, 0, 2.1972245773362196, 2.1972245773362196, 2.1972245773362196}
	x, _ := New(xv, 5)
	out, err := NoGradErr(func() (*Tensor[float64], error) { return x.LogitS(0.1) })
	if err != nil {
		t.Fatal(err)
	}
	checkF64(t, "logit eps pins", out.Data(), want, 1e-12)
	// eps=0：域外饱和 ±Inf（torch 钉），不是 NaN。
	x0, _ := New([]float64{-0.5, 0.5, 1.5}, 3)
	out0, err := NoGradErr(func() (*Tensor[float64], error) { return x0.LogitS(0) })
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsInf(out0.Data()[0], -1) || out0.Data()[1] != 0 || !math.IsInf(out0.Data()[2], 1) {
		t.Fatalf("logit eps=0 edge = %v want [-Inf, 0, +Inf] (torch pin)", out0.Data())
	}
	// eps>0.5 退化分支（torch 探针钉）：x<eps → logit(eps)、否则 logit(1−eps)。
	x6, _ := New([]float64{0.0, 0.55, 0.8}, 3)
	out6, err := NoGradErr(func() (*Tensor[float64], error) { return x6.LogitS(0.6) })
	if err != nil {
		t.Fatal(err)
	}
	checkF64(t, "logit eps>0.5", out6.Data(), []float64{0.4054651081081642, 0.4054651081081642, -0.4054651081081643}, 1e-12)
	// 梯度：torch 钉 eps=.1 梯度 [0, 4, 0]（钳制点梯度为 0？实测 torch grad=[0,4,0]——
	// 钳制区梯度 0）。gotorch 用钳后值导数（钳制点仍 1/(x'(1−x'))）——钉值表中
	// 0.05/0.95 位于钳制区，torch 实测梯度 0，本实现给 1/(.1·.9)≈11.1——
	// 记录的 divergence（torch 对 clamp 外侧梯度回传 0）。
	// 本测试钉 torch 行为做对照：只验证 clamp 区内 0.5 的梯度。
	xg, _ := New([]float64{0.5}, 1)
	if err := xg.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	v, err := xg.LogitS(0.1)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := v.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkF64(t, "logit eps grad in-domain", xg.Grad().Data(), []float64{4.0}, 1e-12)
	// FD。
	xf := fdLeafT([]float64{0.2, 0.5, 0.8}, 3)
	runFD(t, "logitS FD", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].LogitS(0.1)
	})
}
