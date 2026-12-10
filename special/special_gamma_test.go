package special

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// special_gamma_test.go：torch.special gamma 深件（zeta/multigammaln/
// gammainc(c)/polygamma 标量）测试，按符号归属逐字迁自 root
// special_gamma_test.go。

// TestZetaValues: torch.special.zeta 钉值（f64 精度 ~1e-15，容差 1e-6 覆盖
// f32 舍入）；入口域 x ∈ (1,∞)、q > 0，x→1⁺ 发散被域检查挡下。
func TestZetaValues(t *testing.T) {
	cases := []struct {
		x, q, want float64
		src        string
	}{
		{1.5, 1.2, 2.279292436892437, "torch zeta(1.5,1.2)"},
		{2.0, 2.0, 0.6449340668482266, "torch zeta(2,2)=ζ(2)ᴴ"},
		{3.0, 0.5, 8.414398322117158, "torch zeta(3,0.5)"},
		{4.0, 3.3, 0.014308277889480824, "torch zeta(4,3.3)"},
		{2.5, 1.5, 0.5902563850764314, "torch zeta(2.5,1.5)"},
		{10.0, 2.7, 5.087418930812061e-05, "torch zeta(10,2.7)"},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			tol := 1e-6                               // 任务钉值容差；x≈1/q 小时 25.12.1 截断稍慢
			if mk(tc.x) != tc.x || mk(tc.q) != tc.q { // f32 输入：放宽
				tol = 1e-5
			}
			x, _ := gotorch.New([]float64{mk(tc.x)}, 1)
			q, _ := gotorch.New([]float64{mk(tc.q)}, 1)
			out, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return x.Zeta(q) })
			if err != nil {
				t.Fatalf("zeta(%v,%v): %v", tc.x, tc.q, err)
			}
			got, _ := out.Item()
			if math.Abs(got-tc.want) > tol*math.Max(1, math.Abs(tc.want)) {
				t.Errorf("zeta(%v,%v) [%s] = %v, want %v (tol %g)", tc.x, tc.q, tc.src, got, tc.want, tol)
			}
		}
	}
}

// TestZetaDomainErrors: x ≤ 1（含 1 本身发散点）与 q ≤ 0 报错。
func TestZetaDomainErrors(t *testing.T) {
	for _, tc := range []struct{ x, q float64 }{
		{1, 2}, {0.5, 2}, {-1, 2}, {2, 0}, {2, -0.5}, {1, 1},
	} {
		x, _ := gotorch.New([]float64{tc.x}, 1)
		q, _ := gotorch.New([]float64{tc.q}, 1)
		if _, err := x.Zeta(q); err == nil {
			t.Fatalf("zeta(%v,%v) should error", tc.x, tc.q)
		}
	}
	// 形状不一致报错。
	x, _ := gotorch.New([]float64{2, 3}, 2)
	q, _ := gotorch.New([]float64{1.5}, 1)
	if _, err := x.Zeta(q); err == nil {
		t.Fatal("zeta shape mismatch should error")
	}
}

// TestMulGammaValues: torch.special.multigammaln 钉值（p=1 即 lgamma）；
// p 出 1..5 报 torch 风格错误。
func TestMulGammaValues(t *testing.T) {
	cases := []struct {
		p     int
		x     float64
		want  float64
		tol64 float64
	}{
		{1, 3.5, 1.2009736023470743, 1e-13},
		{1, 6.0, 4.787491742782046, 1e-13},
		{1, 2.1, 0.04543773854448518, 1e-12},
		{2, 3.5, 2.4664857258317197, 1e-13},
		{2, 6.0, 9.317670653325463, 1e-13},
		{2, 2.1, 0.5052109157724295, 1e-12},
		{3, 3.5, 3.895898482154039, 1e-13},
		{3, 6.0, 13.64045436952281, 1e-13},
		{3, 2.1, 1.60006836036199, 1e-12},
		{4, 3.5, 5.61299331092814, 1e-13},
		{4, 6.0, 17.811285769139353, 1e-13},
		{4, 2.1, 3.7153970472053253, 1e-12},
		{5, 3.5, 7.7816708449916945, 1e-13},
		{5, 6.0, 21.892505010066206, 1e-13},
		{5, 2.1, 8.25756947063833, 1e-12},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			tol := tc.tol64
			if mk(tc.x) != tc.x {
				tol = 1e-5
			}
			x, _ := gotorch.New([]float64{mk(tc.x)}, 1)
			out, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return x.MulGamma(tc.p) })
			if err != nil {
				t.Fatalf("multigammaln(%v,%d): %v", tc.x, tc.p, err)
			}
			got, _ := out.Item()
			if math.Abs(got-tc.want) > tol {
				t.Errorf("multigammaln(%v,p=%d) = %v, want %v (torch pin, tol %g)", tc.x, tc.p, got, tc.want, tol)
			}
		}
	}
	// torch 域外（x − i/2 ≤ 1，lnΓ 在 1 处 0、越过极小值后为负，取
	// 非有限 即判出域；torch 对 x=1.5,p=5 实测 +Inf）。
	inf5, _ := gotorch.New([]float64{1.5}, 1)
	o5, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return inf5.MulGamma(5) })
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := o5.Item(); !math.IsInf(v, 1) && !math.IsNaN(v) {
		t.Errorf("multigammaln(1.5,p=5) = %v, want non-finite (torch: +Inf)", v)
	}
	// p 越界报错。
	x, _ := gotorch.New([]float64{4}, 1)
	for _, p := range []int{0, -1, 6} {
		if _, err := x.MulGamma(p); err == nil {
			t.Fatalf("multigammaln p=%d should error", p)
		}
	}
}

// TestMulGammaGrad: backward = Σ digamma(x−i/2)，FD 全 leaf 验证。
func TestMulGammaGrad(t *testing.T) {
	runFDAll(t, "mulGamma", []*gotorch.Tensor[float64]{fdLeafT([]float64{3.2, 4.7, 6.5}, 3)},
		func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return ls[0].MulGamma(3) })
}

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
			a, _ := gotorch.New([]float64{mk(tc.a)}, 1)
			x, _ := gotorch.New([]float64{mk(tc.x)}, 1)
			var got *gotorch.Tensor[float64]
			var err error
			if tc.compl {
				got, err = NoGradErr(func() (*gotorch.Tensor[float64], error) { return a.Gammaincc(x) })
			} else {
				got, err = NoGradErr(func() (*gotorch.Tensor[float64], error) { return a.Gammainc(x) })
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
		x, _ := gotorch.New([]float64{tc.x}, 1)
		got, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return x.PolygammaScalar(tc.n) })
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
	x30, _ := gotorch.New([]float64{2.0}, 1)
	g30, err := NoGradErr(func() (*gotorch.Tensor[float64], error) { return x30.PolygammaScalar(30) })
	if err != nil {
		t.Fatal(err)
	}
	v30, _ := g30.Item()
	if w := -1.2351841765847903e+23; math.Abs(v30-w) > 1e-6*math.Abs(w) {
		t.Errorf("polygamma(30,2) = %v, want %v (torch pin, rel 1e-6)", v30, w)
	}
	neg, _ := gotorch.New([]float64{2.0}, 1)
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
