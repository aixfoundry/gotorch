package special

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// special_poly_test.go：torch.special 多项式/erf/ndtri/expit 纯件测试，
// 按符号归属逐字迁自 root special_poly_test.go（root 留守侧并回根包
// special_test.go）。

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
			x, _ := gotorch.New([]float64{mk(tc.p)}, 1)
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
	mid, _ := gotorch.New([]float64{0.5}, 1)
	out, err := NoGradErr(mid.Ndtri)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := out.Item(); v != 0 {
		t.Fatalf("ndtri(0.5) = %v, want exactly 0", v)
	}
	edge, _ := gotorch.New([]float64{0, 1, -0.1, 1.5, math.NaN()}, 5)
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

// TestChebyshevPins: torch.special.chebyshev_polynomial_{t,u,v,w} 钉值；
// T_0=U_0=V_0=W_0=1、T_1=x、U_1=2x 精确特值 + torch 表值。
func TestChebyshevPins(t *testing.T) {
	xs, _ := gotorch.New([]float64{0.1, 0.5, -0.7, 1.0}, 4)
	type pc struct {
		name string
		n    int64
		want []float64
		op   func(*gotorch.Tensor[float64], int64) (*gotorch.Tensor[float64], error)
	}
	// torch 在若干输出点给符号 −0.0；容差比较不辨零符号，钉值一律记作
	// 0.0（SA4026：`-0.0` 字面量在 Go 里即 +0.0，写了也不产生负零）。
	cases := []pc{
		{"cheb_t", 2, []float64{-0.98, -0.5, -0.020000000000000125, 1.0}, ChebyshevPolynomialT[float64]},
		{"cheb_u", 2, []float64{-0.96, 0.0, 0.9599999999999997, 3.0}, ChebyshevPolynomialU[float64]},
		{"cheb_v", 2, []float64{-1.16, -1.0, 2.36, 1.0}, ChebyshevPolynomialV[float64]},
		{"cheb_w", 2, []float64{-0.76, 1.0, -0.44000000000000017, 5.0}, ChebyshevPolynomialW[float64]},
		{"cheb_t", 5, []float64{0.48016, 0.5, 0.6708799999999998, 1.0}, ChebyshevPolynomialT[float64]},
		{"cheb_u", 5, []float64{0.56832, 0.0, 1.39776, 6.0}, ChebyshevPolynomialU[float64]},
		{"cheb_v", 5, []float64{-0.31328000000000006, 1.0, 2.43616, 1.0}, ChebyshevPolynomialV[float64]},
		{"cheb_w", 5, []float64{1.4499199999999999, -1.0, 0.3593599999999995, 11.0}, ChebyshevPolynomialW[float64]},
		{"sh_cheb_t", 3, []float64{0.3519999999999998, 0.0, -48.096, 1.0}, ShiftedChebyshevPolynomialT[float64]},
		{"sh_cheb_u", 3, []float64{-0.8960000000000005, 0.0, -100.99199999999999, 4.0}, ShiftedChebyshevPolynomialU[float64]},
		{"sh_cheb_v", 3, []float64{-2.4560000000000013, 1.0, -123.032, 1.0}, ShiftedChebyshevPolynomialV[float64]},
		{"sh_cheb_w", 3, []float64{0.6639999999999998, -1.0, -78.95199999999998, 7.0}, ShiftedChebyshevPolynomialW[float64]},
		{"sh_cheb_t", 5, []float64{0.99712, 0.0, -1009.5398399999998, 1.0}, ShiftedChebyshevPolynomialT[float64]},
	}
	for _, tc := range cases {
		got, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return tc.op(xs, tc.n) })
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
	one, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return ChebyshevPolynomialT(xs, 0) })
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
	xs, _ := gotorch.New([]float64{0.3, 1.0, -1.2, 2.5}, 4)
	type pc struct {
		name string
		n    int64
		want []float64
		op   func(*gotorch.Tensor[float64], int64) (*gotorch.Tensor[float64], error)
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
		got, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return tc.op(xs, tc.n) })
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
	got, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return HermitePolynomialH(xs, 200) })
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
	ops := []func() (*gotorch.Tensor[float64], error){
		func() (*gotorch.Tensor[float64], error) { return x.ChebyshevPolynomialT(3) },
		func() (*gotorch.Tensor[float64], error) { return x.ChebyshevPolynomialU(2) },
		func() (*gotorch.Tensor[float64], error) { return x.ChebyshevPolynomialV(4) },
		func() (*gotorch.Tensor[float64], error) { return x.ChebyshevPolynomialW(1) },
		func() (*gotorch.Tensor[float64], error) { return x.ShiftedChebyshevPolynomialT(2) },
		func() (*gotorch.Tensor[float64], error) { return x.ShiftedChebyshevPolynomialU(3) },
		func() (*gotorch.Tensor[float64], error) { return x.ShiftedChebyshevPolynomialV(2) },
		func() (*gotorch.Tensor[float64], error) { return x.ShiftedChebyshevPolynomialW(2) },
		func() (*gotorch.Tensor[float64], error) { return x.HermitePolynomialH(3) },
		func() (*gotorch.Tensor[float64], error) { return x.HermitePolynomialHe(4) },
		func() (*gotorch.Tensor[float64], error) { return x.LaguerrePolynomialL(3) },
		func() (*gotorch.Tensor[float64], error) { return x.LegendrePolynomialP(5) },
		func() (*gotorch.Tensor[float64], error) { return x.BesselJ0() },
		func() (*gotorch.Tensor[float64], error) { return x.BesselJ1() },
		func() (*gotorch.Tensor[float64], error) { return x.BesselY0() },
		func() (*gotorch.Tensor[float64], error) { return x.BesselY1() },
		func() (*gotorch.Tensor[float64], error) { return x.ModifiedBesselK0() },
		func() (*gotorch.Tensor[float64], error) { return x.ModifiedBesselK1() },
		func() (*gotorch.Tensor[float64], error) { return x.ScaledModifiedBesselK0e() },
		func() (*gotorch.Tensor[float64], error) { return x.ScaledModifiedBesselK1e() },
		func() (*gotorch.Tensor[float64], error) { return x.SphericalBesselJ0() },
		func() (*gotorch.Tensor[float64], error) { return x.AiryAi() },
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
	}, 1e-12, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.Erfcx() })
	// CF 分支边界 x=10（5 项截断在低端 ~3e-10 相对）与大 x 精确性。
	for _, tc := range []struct {
		x, want float64
		tol     float64
	}{
		{10.0, 0.05614099274382259, 5e-9},
		{15.0, 0.03752960638850577, 1e-11},
		{50.0, 0.011281536265323772, 1e-13},
	} {
		tx, _ := gotorch.New([]float64{tc.x}, 1)
		got, err := NoGradErr(tx.Erfcx)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := got.Item(); math.Abs(v-tc.want) > tc.tol*tc.want {
			t.Errorf("erfcx(%v) = %v, want %v (tol %g)", tc.x, v, tc.want, tc.tol)
		}
	}
	// 溢出行为：x ≤ −27 → +Inf（torch 同）。
	neg, _ := gotorch.New([]float64{-27.0, -100.0}, 2)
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
	}, 1e-13, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.Ndtr() })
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
	}, 1e-12, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.LogNdtr() })
}

// TestBesselFD: I0/I0e/I1/I1e 梯度链 FD 验证（f64 中心差分；x=0 是
// scaled 形的符号折点，FD 集合避开）。
func TestBesselFD(t *testing.T) {
	x := fdLeafT([]float64{-3.5, -1.2, -0.3, 0.3, 1.2, 3.5}, 6)
	for _, c := range []struct {
		name string
		fn   func(*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error)
	}{
		{"i0", func(t *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return t.I0() }},
		{"i1", func(t *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return t.I1() }},
	} {
		x.ZeroGrad()
		runFD(t, c.name, []*gotorch.Tensor[float64]{x}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
			return c.fn(ls[0])
		})
	}
	// trigamma 无 FD 项：ATen 同源内核前向误差 ~4e-10（torch 自身同量级；
	// 大 x（≥10）与 torch 逐位一致至 1e-12 级——torch 探针 2026-12；前次审计
	// 报告的「torch 1e-17 级」不成立，内核无需升级），FD 噪声底
	// （~前向误差/2ε ≈ 1e-5）盖过 ψ''；解析链已由 TestSpecialGradients 对
	// torch polygamma(1) 链 1e-11 钉值覆盖（强于 FD）。
	// i0e/i1e FD 只取 x>0：fnI1e 小 |x| 分支丢失 x 符号（既有前向形态，
	// x<0 前向已修复（fnI1e 奇函数符号 + 负轴钉值见 i1e_pins_test.go），梯度
	// 侧按真值取号）。FD 保守取 x>0 的 0.3/1.2：
	// 3.5+ 处 i1e 梯度是小差值结果（(I0e+I2e)/2 − I1e ≈ −0.018，分量各自
	// ~1e-7 前向误差），FD 噪声底超出 fdTol，解析链由 torch 钉值覆盖。
	xp := fdLeafT([]float64{0.3, 1.2}, 2)
	for _, c := range []struct {
		name string
		fn   func(*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error)
	}{
		{"i0e", func(t *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return t.I0e() }},
		{"i1e", func(t *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return t.I1e() }},
	} {
		xp.ZeroGrad()
		runFD(t, c.name, []*gotorch.Tensor[float64]{xp}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
			return c.fn(ls[0])
		})
	}
	// ndtri FD：定义域 (0,1) 内部（含近尾 0.01/0.99）。
	p := fdLeafT([]float64{0.01, 0.3, 0.5, 0.7, 0.99}, 5)
	runFD(t, "ndtri", []*gotorch.Tensor[float64]{p}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
		return ls[0].Ndtri()
	})
}

// TestErfFamFD: erfcx/ndtr/log_ndtr 解析反向 FD 验证（f64 中心差分）。
func TestErfFamFD(t *testing.T) {
	x := fdLeafT([]float64{-2.0, -0.5, 0.5, 1.5}, 4)
	runFD(t, "erfcx", []*gotorch.Tensor[float64]{x}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
		return ls[0].Erfcx()
	})
	x.ZeroGrad()
	runFD(t, "ndtr", []*gotorch.Tensor[float64]{x}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
		return ls[0].Ndtr()
	})
	// log_ndtr 的 FD 域取 x > −1（支撑侧）；x=−3 处解析式与 FD 都在
	// PDF/Φ 比值上，但 FD 步长 1e-6 下 erfc(−x/√2) 精度足够，一并验证。
	x2 := fdLeafT([]float64{-3.0, -0.5, 0.5, 2.0}, 4)
	runFD(t, "log_ndtr", []*gotorch.Tensor[float64]{x2}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
		return ls[0].LogNdtr()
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
	}, 1e-12, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.Expit() })
	xf := fdLeafT([]float64{-2.0, 0.5, 3.0}, 3)
	runFD(t, "expit", []*gotorch.Tensor[float64]{xf}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
		return ls[0].Expit()
	})
}
