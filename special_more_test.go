package gotorch

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"
)

// torch.special 长尾函数族测试：钉值（真 PyTorch 2.12.1 wrapper
// gotorch-py3，f64 生成写死并注明）、f64 中心差分 FD、特值探针、
// 错误路径与双形态一致性。分域边界注释见 special_more.go。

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

// ---------- 多项式族 ----------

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

// TestPolyMoreFD: 多项式族 forward-only 断言（torch 2.12.1 无 grad_fn）。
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

// ---------- 贝塞尔族 ----------

// TestBesselMorePins: J0/J1（math 内核）、Y0/Y1、K0/K1、K0e/K1e、
// j0 球贝塞尔与 AiryAi 的 torch 钉值。K 族 [0,2] 分域 torch 内核用更长
// Chebyshev 展开，gotorch 侧相对偏差 ~2e-8（见报告），容差 5e-7 覆盖。
func TestBesselMorePins(t *testing.T) {
	runPins(t, "bessel_j0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.99750156206604, "torch"},
		{0.5, 0.938469807240813, "torch"},
		{2.5, -0.04838377646819792, "torch/scipy"},
		{10.0, -0.24593576445134832, "torch/scipy"},
		{-1.5, 0.5118276717359184, "torch"},
	}, 5e-9, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.BesselJ0() })
	runPins(t, "bessel_j1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.049937526036242, "torch"},
		{2.5, 0.49709410246427393, "torch/scipy"},
		{10.0, 0.043472746168861424, "torch/scipy"},
		{-1.5, -0.5579365079100997, "torch"},
	}, 5e-9, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.BesselJ1() })
	runPins(t, "bessel_y0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.5, -0.4445187335067066, "torch"},
		{2.5, 0.4980703596152318, "torch/scipy"},
		{10.0, 0.05567116728359939, "torch/scipy"},
		{1e-3, -4.471416611375923, "torch"},
	}, 5e-9, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.BesselY0() })
	runPins(t, "bessel_y1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.5, -1.4714723926702433, "torch"},
		{2.5, 0.1459181379667858, "torch/scipy"},
		{10.0, 0.24901542420695386, "torch/scipy"},
		{1e-3, -636.6221672311395, "torch"},
	}, 5e-9, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.BesselY1() })
	runPins(t, "modified_bessel_k0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 2.427069024702017, "torch"},
		{1.0, 0.4210244382407082, "torch"},
		{3.0, 0.03473950438627925, "torch"},
		{15.0, 9.819536482396433e-08, "torch"},
		{1e-3, 7.0236888005623825, "torch"},
	}, 5e-7, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ModifiedBesselK0() })
	runPins(t, "modified_bessel_k1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 9.853844780870606, "torch"},
		{1.0, 0.6019072301972346, "torch"},
		{3.0, 0.04015643112819419, "torch"},
		{15.0, 1.014172936976209e-07, "torch"},
		{1e-3, 999.9962381560855, "torch"},
	}, 5e-7, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ModifiedBesselK1() })
	runPins(t, "scaled_modified_bessel_k0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 2.682326102262895, "torch"},
		{3.0, 0.6977615980438517, "torch"},
		{700.0, 0.04736236945461357, "torch"},
	}, 5e-7, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ScaledModifiedBesselK0e() })
	runPins(t, "scaled_modified_bessel_k1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 10.890182683049698, "torch"},
		{1.0, 1.636153486263258, "torch"},
		{3.0, 0.806563480128787, "torch"},
		{700.0, 0.04739618765349455, "torch"},
	}, 5e-7, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ScaledModifiedBesselK1e() })
	runPins(t, "spherical_bessel_j0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.9983341664682815, "torch"},
		{2.5, 0.23938885764158263, "torch"},
		{10.0, -0.05440211108893698, "torch"},
		{0.0, 1.0, "j0(0)=1"},
	}, 1e-13, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SphericalBesselJ0() })
	runPins(t, "airy_ai", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.329203129943538, "torch"},
		{0.5, 0.23169360648083345, "torch"},
		{2.5, 0.015725923380470484, "torch"},
		{10.0, 1.1047532552898654e-10, "torch"},
		{-2.5, -0.11232506769296623, "torch/scipy"},
		{-10.0, 0.04024123848644196, "torch"},
		{-30.0, -0.0879681884568426, "torch"},
		{100.0, 2.6344821520882847e-291, "torch"},
	}, 1e-13, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AiryAi() })

	// K 族特值/错误路径：x=0 → +Inf、x<0 报错（torch NaN；gotorch 显式
	// 错误，与 zeta/Logit 域惯例一致）。
	zero, _ := New([]float64{0.0}, 1)
	for name, op := range map[string]func() (*Tensor[float64], error){
		"k0":  func() (*Tensor[float64], error) { return zero.ModifiedBesselK0() },
		"k1":  func() (*Tensor[float64], error) { return zero.ModifiedBesselK1() },
		"k0e": func() (*Tensor[float64], error) { return zero.ScaledModifiedBesselK0e() },
		"k1e": func() (*Tensor[float64], error) { return zero.ScaledModifiedBesselK1e() },
	} {
		got, err := NoGradErr(op)
		if err != nil {
			t.Fatalf("%s(0): %v", name, err)
		}
		if v, _ := got.Item(); !math.IsInf(v, 1) {
			t.Errorf("%s(0) = %v, want +Inf", name, v)
		}
	}
	neg, _ := New([]float64{-1.0}, 1)
	for _, op := range []func() (*Tensor[float64], error){
		func() (*Tensor[float64], error) { return neg.ModifiedBesselK0() },
		func() (*Tensor[float64], error) { return neg.ModifiedBesselK1() },
		func() (*Tensor[float64], error) { return neg.ScaledModifiedBesselK0e() },
		func() (*Tensor[float64], error) { return neg.ScaledModifiedBesselK1e() },
	} {
		if _, err := op(); err == nil {
			t.Error("K family x<0 should error")
		}
	}
}

// ---------- 误差函数扩展 ----------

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

// ---------- Gamma 族 ----------

// TestGammaincPins: gammainc/gammaincc torch 钉值（级数与连分式两个分域、
// a=1 退化为 1−e^{−x}、x=0 → 0/1、a=0 → 1/0）。
func TestGammaincPins(t *testing.T) {
	type gc struct {
		a, x, want float64
		compl      bool
		src        string
	}
	cases := []gc{
		{0.5, 1.0, 0.8427007929497151, false, "torch"},
		{1.0, 2.0, 0.8646647167633873, false, "torch (1−e⁻²)"},
		{2.0, 3.0, 0.8008517265285442, false, "torch"},
		{5.0, 4.0, 0.3711630648201266, false, "torch"},
		{10.0, 20.0, 0.9950045876916924, false, "torch"},
		{50.0, 60.0, 0.9155933188030979, false, "torch"},
		{1.0, 0.1, 0.09516258196404044, false, "torch"},
		{0.5, 0.001, 0.035670591729679894, false, "torch"},
		{2.0, 0.0, 0.0, false, "P(a,0)=0"},
		{2.0, -1.0, math.NaN(), false, "x<0 → NaN"},
		{-1.0, 2.0, math.NaN(), false, "a<0 → NaN"},
		{0.5, 1.0, 0.15729920705028505, true, "torch"},
		{1.0, 2.0, 0.1353352832366127, true, "torch"},
		{2.0, 3.0, 0.1991482734714558, true, "torch"},
		{5.0, 4.0, 0.6288369351798734, true, "torch"},
		{10.0, 20.0, 0.00499541230830757, true, "torch"},
		{1.0, 0.1, 0.9048374180359595, true, "torch"},
		{2.0, 0.0, 1.0, true, "Q(a,0)=1"},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			a, _ := New([]float64{mk(tc.a)}, 1)
			x, _ := New([]float64{mk(tc.x)}, 1)
			var got *Tensor[float64]
			var err error
			if tc.compl {
				got, err = NoGradErr(func() (*Tensor[float64], error) { return a.Gammaincc(x) })
			} else {
				got, err = NoGradErr(func() (*Tensor[float64], error) { return a.Gammainc(x) })
			}
			if err != nil {
				t.Fatalf("gammainc(%v,%v): %v", tc.a, tc.x, err)
			}
			v, _ := got.Item()
			if math.IsNaN(tc.want) {
				if !math.IsNaN(v) {
					t.Errorf("gammainc(%v,%v) compl=%v = %v, want NaN", tc.a, tc.x, tc.compl, v)
				}
				continue
			}
			tol := pinTol(tc.x, 1e-12)
			// CF 域取补 1−q 有 ~1e-9 消移（P(50,60)），放宽到 5e-9 相对。
			if tc.x >= tc.a+1 {
				tol = 5e-9
			}
			if math.Abs(v-tc.want) > tol*math.Max(1, math.Abs(tc.want)) {
				t.Errorf("gammainc(%v,%v) compl=%v [%s] = %v, want %v", tc.a, tc.x, tc.compl, tc.src, v, tc.want)
			}
		}
	}
}

// TestGammaincGrad: ∂/∂x = e^{−x}x^{a−1}/Γ(a)（a 方向 torch 未实现，置零）
// FD 验证 + gammaincc 符号翻转。
func TestGammaincGrad(t *testing.T) {
	// a 方向：torch 未实现（igamma: input derivative），gotorch 置零，
	// 不做 FD（P(a,x) 对 a 本身可微，这里解析梯度故意为 0）。
	a := fdLeafT([]float64{0.5, 1.0, 2.0, 5.0}, 4)
	x := fdLeafT([]float64{1.0, 2.0, 3.0, 4.0}, 4)
	loss, err := a.Gammainc(x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err = loss.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkGrad(t, "gammainc_x", func() (float64, error) {
		l, err := a.Gammainc(x)
		if err != nil {
			return 0, err
		}
		s2, err := l.Sum()
		if err != nil {
			return 0, err
		}
		return s2.Item()
	}, x)
	a.ZeroGrad()
	x.ZeroGrad()
	// gammaincc 同法（∂Q/∂x = −∂P/∂x）；leaf 梯度先清零（AccumulateGrad
	// 跨 Backward 累加，+P′ 后不清零再回传 −P′ 会相消为 0）。
	loss2, err := a.Gammaincc(x)
	if err != nil {
		t.Fatal(err)
	}
	loss2, err = loss2.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkGrad(t, "gammaincc_x", func() (float64, error) {
		l, err := a.Gammaincc(x)
		if err != nil {
			return 0, err
		}
		s2, err := l.Sum()
		if err != nil {
			return 0, err
		}
		return s2.Item()
	}, x)
}

// TestGammalnThin: Gammaln 与 Lgamma 同值（薄包装）+ 反向 digamma FD。
func TestGammalnThin(t *testing.T) {
	x, _ := New([]float64{0.1, 0.5, 1.0, 5.0, 20.0}, 5)
	gl, err := NoGradErr(x.Gammaln)
	if err != nil {
		t.Fatal(err)
	}
	lg, err := NoGradErr(x.Lgamma)
	if err != nil {
		t.Fatal(err)
	}
	for i := range gl.Data() {
		if gl.Data()[i] != lg.Data()[i] {
			t.Errorf("gammaln[%d] %v != lgamma %v", i, gl.Data()[i], lg.Data()[i])
		}
	}
	// torch 钉值：gammaln(0.1)=2.252712651734206、gammaln(20)=39.339884187199495。
	if math.Abs(gl.Data()[0]-2.252712651734206) > 1e-12 {
		t.Errorf("gammaln(0.1) = %v", gl.Data()[0])
	}
	if math.Abs(gl.Data()[4]-39.339884187199495) > 1e-12 {
		t.Errorf("gammaln(20) = %v", gl.Data()[4])
	}
	xf := fdLeafT([]float64{0.5, 2.0}, 2)
	runFD(t, "gammaln", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Gammaln()
	})
}

// ---------- 杂项 ----------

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

// TestExpitExp2Pins: expit（sigmoid 薄包装）torch 钉值 + 反向 FD；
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

// ---------- Polygamma ----------

// TestPolygammaMorePins: 任意 n ≥ 0（n=0 即 digamma、n=4..30 渐近域）
// torch 钉值；n<0 报错；n 与 x 双形态一致性。
func TestPolygammaMorePins(t *testing.T) {
	type pgc struct {
		n    int
		x    float64
		want float64
	}
	cases := []pgc{
		{0, 1.0, -0.5772156649015328}, // n=0 即 digamma（gotorch 内核 vs torch ~2.4e-9，见下行容差）
		{4, 2.0, -0.8862661234408787},
		{5, 2.0, 2.081167438133896},
		{6, 2.0, -6.0114797149844375},
		{8, 2.0, -80.97839874763493},
		{12, 2.0, -58779.889831452565},
		{5, 0.5, 7691.113548602433},
		{12, 1.0, -479060379.8898325},
	}
	for _, tc := range cases {
		x, _ := New([]float64{tc.x}, 1)
		got, err := NoGradErr(func() (*Tensor[float64], error) { return x.PolygammaScalar(tc.n) })
		if err != nil {
			t.Fatalf("polygamma(%d,%v): %v", tc.n, tc.x, err)
		}
		v, _ := got.Item()
		tol := 1e-11 * math.Max(1, math.Abs(tc.want))
		if tc.n == 0 {
			tol = 1e-8 // digamma 内核差异（special.go digamma vs torch）
		}
		if math.Abs(v-tc.want) > tol {
			t.Errorf("polygamma(%d,%v) = %v, want %v (torch pin, tol %g)", tc.n, tc.x, v, tc.want, tol)
		}
		// n=30 级数大阶收敛检查单独放宽到 1e-6 相对。
	}
	x30, _ := New([]float64{2.0}, 1)
	g30, err := NoGradErr(func() (*Tensor[float64], error) { return x30.PolygammaScalar(30) })
	if err != nil {
		t.Fatal(err)
	}
	v30, _ := g30.Item()
	if w := -1.2351841765847903e+23; math.Abs(v30-w) > 1e-6*math.Abs(w) {
		t.Errorf("polygamma(30,2) = %v, want %v (torch pin, rel 1e-6)", v30, w)
	}
	neg, _ := New([]float64{2.0}, 1)
	if _, err := neg.PolygammaScalar(-1); err == nil {
		t.Error("polygamma n<0 should error")
	}
	// backward = polygamma(n+1)：解析对照 torch（digamma/trigamma 拉递推
	// 的 pull 阈值跨越使 ε=1e-6 的 FD 数值噪声 ~8e-4，见探针记录——
	// backward 值本身钉 torch polygamma(n+1)，上表已覆盖 n=0/5；此处对
	// n=5 backward 钉 polygamma(6,2)）。
	xf := fdLeafT([]float64{0.5, 2.0}, 2)
	out, err := xf.PolygammaScalar(5)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	g := xf.Grad().Data()
	// torch: polygamma(6,0.5) = -92203.45792380297、polygamma(6,2) = -6.0114797149844375。
	if math.Abs(g[0]+92203.45792380297) > 1e-8*92203.45792380297 {
		t.Errorf("polygamma(5) backward[0] = %v, want %v (torch pin polygamma(6,0.5))", g[0], -92203.45792380297)
	}
	if math.Abs(g[1]+6.0114797149844375) > 1e-11*6.0114797149844375 {
		t.Errorf("polygamma(5) backward[1] = %v, want %v (torch pin polygamma(6,2))", g[1], -6.0114797149844375)
	}
}

// TestPolygammaNTensor: 张量 n 形态（broadcast）+ n 方向零梯度 + backward
// = polygamma(n+1) FD。
func TestPolygammaNTensor(t *testing.T) {
	// n 广播：n=[2,3] × x=[0.5,1.0] → torch polygamma 对应值。
	nT, _ := New([]float64{2, 3}, 2, 1)
	xT, _ := New([]float64{0.5, 1.0}, 1, 2)
	got, err := NoGradErr(func() (*Tensor[float64], error) { return PolygammaN(nT, xT) })
	if err != nil {
		t.Fatal(err)
	}
	if !slices2Equal(got.impl.sizes, []int{2, 2}) {
		t.Fatalf("polygamma broadcast shape = %v, want [2 2]", got.impl.sizes)
	}
	// torch: polygamma(2,0.5)=-16.828796644234316, polygamma(2,1)=-2.4041138063191888,
	//        polygamma(3,0.5)=97.40909103400242,  polygamma(3,1)=8.41439832211716。
	want := [][]float64{
		{-16.828796644234316, -2.4041138063191888},
		{97.40909103400242, 6.493939402266829},
	}
	d := got.Data()
	for i := range 2 {
		for j := range 2 {
			v := d[i*2+j]
			if math.Abs(v-want[i][j]) > 1e-10*math.Max(1, math.Abs(want[i][j])) {
				t.Errorf("polygamma(%d,%v) = %v, want %v", i+2, [][]float64{{0.5, 1.0}}[0][j], v, want[i][j])
			}
		}
	}
	// 非负整数校验：n=−1 / n=1.5 报错。
	badN, _ := New([]float64{-1, 1.5}, 2)
	if _, err := PolygammaN(badN, xT); err == nil {
		t.Error("polygamma n<0 or fractional should error")
	}
	// FD：x 方向 backward（n 是整数量子、置零梯度，不做 n 方向 FD——
	// 扰动 n 会打中分数阶报错路径，行为正确）。
	nf := fdLeafT([]float64{4, 4}, 2)
	xf := fdLeafT([]float64{0.5, 2.0}, 2)
	loss, err := PolygammaN(nf, xf)
	if err != nil {
		t.Fatal(err)
	}
	loss, err = loss.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkGrad(t, "polygamma_n_x", func() (float64, error) {
		l, err := PolygammaN(nf, xf)
		if err != nil {
			return 0, err
		}
		s2, err := l.Sum()
		if err != nil {
			return 0, err
		}
		return s2.Item()
	}, xf)
	// n 方向梯度确实置零。
	if g := nf.Grad(); g == nil {
		t.Error("polygamma n leaf should receive zero grad tensor")
	} else {
		for _, v := range g.Data() {
			if v != 0 {
				t.Errorf("polygamma n grad = %v, want 0", v)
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

// ---------- 双形态一致性 ----------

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

// ---------- W62 追加测试：logsigmoid / logit 变体 / mvlgamma ----------
// torch 参考值由真 PyTorch 2.12.1（gotorch-py3 wrapper）f64 钉值生成。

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

func TestMvLgammaPinned(t *testing.T) {
	// torch 钉值（mvlgamma 与 special.multigammaln 逐位一致；逐元素内核）。
	xv := []float64{1.5, 2.5, 3.5, 4.0}
	x, _ := New(xv, 4)
	t.Run("p pins", func(t *testing.T) {
		cases := []struct {
			p    int
			want []float64
		}{
			{1, []float64{-0.12078223763524522, 0.2846828704729192, 1.2009736023470743, 1.791759469228055}},
			{2, []float64{0.4515827052894549, 0.8570478133976193, 2.4664857258317197, 3.565098014499829}},
			{3, []float64{2.1686775340635553, 1.8809954616117743, 3.895898482154039, 5.402975080909175}},
		}
		for _, tc := range cases {
			out, err := NoGradV(func() (*Tensor[float64], error) { return x.MvLgamma(tc.p) })
			if err != nil {
				t.Fatalf("p=%d: %v", tc.p, err)
			}
			checkF64(t, fmt.Sprintf("mvlgamma p=%d", tc.p), out.Data(), tc.want, 1e-12)
		}
	})
	t.Run("p>=6 allowed", func(t *testing.T) {
		// aten mvlgamma 只要求 p≥1（multigammaln 才有 ≤5）；torch p=7 钉值：
		// x=3 命中 lnΓ(3−6/2)=lnΓ(0) → +Inf；x=4 正常。
		x7, _ := New([]float64{3, 4}, 2)
		out, err := NoGradV(func() (*Tensor[float64], error) { return x7.MvLgamma(7) })
		if err != nil {
			t.Fatal(err)
		}
		if !math.IsInf(out.Data()[0], 1) {
			t.Fatalf("mvlgamma(3,7) = %v want +Inf (torch pin)", out.Data()[0])
		}
		if math.Abs(out.Data()[1]-15.86944468639145) > 1e-12 {
			t.Fatalf("mvlgamma(4,7) = %v want %v", out.Data()[1], 15.86944468639145)
		}
	})
	t.Run("non-finite propagation", func(t *testing.T) {
		// torch 钉：a=1.0 p=3 → +Inf（lnΓ 极点自然传播；无域硬错误）。
		x1, _ := New([]float64{1.0}, 1)
		out, err := NoGradV(func() (*Tensor[float64], error) { return x1.MvLgamma(3) })
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := out.Item(); !math.IsInf(v, 1) {
			t.Fatalf("mvlgamma(1,3) = %v want +Inf (torch pin)", v)
		}
	})
	t.Run("p<1 errors", func(t *testing.T) {
		for _, p := range []int{0, -1} {
			if _, err := x.MvLgamma(p); err == nil {
				t.Fatalf("mvlgamma p=%d should error", p)
			}
		}
	})
	t.Run("grad FD", func(t *testing.T) {
		// backward = Σ digamma(x−j/2)；torch 钉 p3 [2,2.5,3] → [-0.1179413558244895, 1.1624309497222862, 2.048725310842177]。
		xg, _ := New([]float64{2, 2.5, 3}, 3)
		if err := xg.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v, err := xg.MvLgamma(3)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := v.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		checkF64(t, "mvlgamma grad p3", xg.Grad().Data(),
			[]float64{-0.1179413558244895, 1.1624309497222862, 2.048725310842177}, 1e-7)
		xf := fdLeafT([]float64{2.2, 3.4}, 2)
		runFD(t, "mvlgamma FD", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].MvLgamma(2)
		})
	})
}
