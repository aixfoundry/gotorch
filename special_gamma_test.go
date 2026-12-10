package gotorch

import (
	"fmt"
	"math"
	"testing"
)

// TestFDLgamma checks d/dx ln|Γ(x)| = ψ(x) against central differences.
func TestFDLgamma(t *testing.T) {
	x := fdLeafT([]float64{0.3, 0.7, 1.2, 2.5, 4.1}, 5)
	runFD(t, "lgamma", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Lgamma()
	})
}

// TestLgammaValues pins known ln Γ values (f32/f64): ln Γ(5)=ln 24,
// ln Γ(0.5)=ln √π.
func TestLgammaValues(t *testing.T) {
	for _, tc := range []struct {
		x, want float64
	}{
		{5, math.Log(24)},
		{0.5, math.Log(math.Sqrt(math.Pi))},
		{1, 0},
	} {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			x, _ := New([]float64{mk(tc.x)}, 1)
			got := NoGrad(func() *Tensor[float64] {
				o, err := x.Lgamma()
				if err != nil {
					panic(err)
				}
				return o
			})
			if gi, _ := got.Item(); math.Abs(gi-tc.want) > 1e-6 {
				t.Fatalf("Lgamma(%v) = %v, want %v", tc.x, gi, tc.want)
			}
		}
	}
}

// TestDigammaTrigammaValues: ψ(1) = −γ, ψ(2) = 1 − γ, ψ(0.5) = −γ − 2ln2
// （f64+f32）；ψ' 表值（torch.special.polygamma(1), PyTorch 2.12.1）：
// ψ'(1)=1.6449340668482264 (=π²/6), ψ'(2)=0.6449340668482264,
// ψ'(0.5)=4.934802200544679 (=π²/2), ψ'(10)=0.1051663356816857（手算
// π²/6 − Σ_{k=1..9} 1/k²）。
func TestDigammaValues(t *testing.T) {
	const gamma = 0.5772156649015328606
	cases := []struct {
		x, want, tol float64
	}{
		{1, -gamma, 1e-8},
		{2, 1 - gamma, 1e-8},
		{0.5, -gamma - 2*math.Ln2, 1e-8},
		{10, 2.2517525890667211076, 1e-9},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			x, _ := New([]float64{mk(tc.x)}, 1)
			out := NoGrad(func() *Tensor[float64] {
				o, err := x.Digamma()
				if err != nil {
					panic(err)
				}
				return o
			})
			if gi, _ := out.Item(); math.Abs(gi-tc.want) > tc.tol {
				t.Fatalf("Digamma(%v) = %v, want %v (tol %v)", tc.x, gi, tc.want, tc.tol)
			}
		}
	}
}

// TestTrigammaValues: ψ' 对照 π²/6、π²/2 精确值与 torch 表值（f64+f32）。
func TestTrigammaValues(t *testing.T) {
	cases := []struct {
		x, want, tol float64
	}{
		{1, math.Pi * math.Pi / 6, 1e-9},
		{2, math.Pi*math.Pi/6 - 1, 1e-9},
		{0.5, math.Pi * math.Pi / 2, 1e-9},
		// torch 2.12.1 polygamma(1, 10) = 0.1051663356816857
		{10, 0.1051663356816857, 1e-10},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			x, _ := New([]float64{mk(tc.x)}, 1)
			out, err := NoGradErr(x.Trigamma)
			if err != nil {
				t.Fatalf("Trigamma(%v): %v", tc.x, err)
			}
			if gi, _ := out.Item(); math.Abs(gi-tc.want) > tc.tol {
				t.Fatalf("Trigamma(%v) = %v, want %v (tol %v)", tc.x, gi, tc.want, tc.tol)
			}
		}
	}
}

// TestFDDigamma: d/dx ψ(x) = ψ'(x) against FD（Digamma 升级为可微后）。
func TestFDDigamma(t *testing.T) {
	x := fdLeafT([]float64{0.3, 0.7, 1.2, 2.5, 4.1}, 5)
	runFD(t, "digamma", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Digamma()
	})
}

// TestPolygammaValues pins ψ⁽ⁿ⁾ against exact/derived constants and torch
// 2.12.1 polygamma(n, x) float64 pins（f32 路径经 floatKernel 的 f64 计算
// 后舍入，容差放宽到 f32 ulp 量级）。
func TestPolygammaValues(t *testing.T) {
	cases := []struct {
		n     int
		x     float64
		want  float64
		tol64 float64
		src   string
	}{
		// n=1：复用 trigamma，精确表值。
		{1, 1, math.Pi * math.Pi / 6, 1e-9, "ψ'(1)=π²/6"},
		{1, 2, math.Pi*math.Pi/6 - 1, 1e-9, "ψ'(2)=π²/6−1"},
		// n=2/3：torch.special.polygamma 钉值（PyTorch 2.12.1, float64）。
		{2, 1, -2.404113806319188, 1e-13, "torch polygamma(2,1)"},
		{2, 2, -0.4041138063191886, 1e-13, "torch polygamma(2,2)"},
		{2, 4, -0.0800397322451145, 1e-13, "torch polygamma(2,4)"},
		{2, 0.5, -16.828796644234316, 1e-12, "torch polygamma(2,0.5)"},
		{3, 1, 6.493939402266829, 1e-13, "torch polygamma(3,1)"},
		{3, 2, 0.4939394022668293, 1e-13, "torch polygamma(3,2)"},
		{3, 4, 0.04486532819275508, 1e-12, "torch polygamma(3,4)"},
		{3, 0.5, 97.40909103400242, 1e-12, "torch polygamma(3,0.5)"},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			tol := tc.tol64
			if mk(tc.x) != tc.x { // f32 输入：舍入主导，放宽
				tol = 1e-5
			}
			x, _ := New([]float64{mk(tc.x)}, 1)
			out, err := NoGradErr(func() (*Tensor[float64], error) { return x.Polygamma(tc.n) })
			if err != nil {
				t.Fatalf("polygamma(%d,%v): %v", tc.n, tc.x, err)
			}
			got, _ := out.Item()
			if math.Abs(got-tc.want) > tol {
				t.Errorf("polygamma(%d,%v) [%s] = %v, want %v (tol %g)", tc.n, tc.x, tc.src, got, tc.want, tol)
			}
		}
	}
}

// TestPolygammaOrderErrors: torch 限定 n ∈ {1,2,3}（"polygamma about 0
// only supported"）；0/负/4 一律报错。
func TestPolygammaOrderErrors(t *testing.T) {
	x, _ := New([]float64{1}, 1)
	for _, n := range []int{0, -1, 4, 10} {
		if _, err := x.Polygamma(n); err == nil {
			t.Fatalf("polygamma(%d) should error", n)
		}
	}
}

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
			x, _ := New([]float64{mk(tc.x)}, 1)
			q, _ := New([]float64{mk(tc.q)}, 1)
			out, err := NoGradErr(func() (*Tensor[float64], error) { return x.Zeta(q) })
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
		x, _ := New([]float64{tc.x}, 1)
		q, _ := New([]float64{tc.q}, 1)
		if _, err := x.Zeta(q); err == nil {
			t.Fatalf("zeta(%v,%v) should error", tc.x, tc.q)
		}
	}
	// 形状不一致报错。
	x, _ := New([]float64{2, 3}, 2)
	q, _ := New([]float64{1.5}, 1)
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
			x, _ := New([]float64{mk(tc.x)}, 1)
			out, err := NoGradErr(func() (*Tensor[float64], error) { return x.MulGamma(tc.p) })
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
	inf5, _ := New([]float64{1.5}, 1)
	o5, err := NoGradErr(func() (*Tensor[float64], error) { return inf5.MulGamma(5) })
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := o5.Item(); !math.IsInf(v, 1) && !math.IsNaN(v) {
		t.Errorf("multigammaln(1.5,p=5) = %v, want non-finite (torch: +Inf)", v)
	}
	// p 越界报错。
	x, _ := New([]float64{4}, 1)
	for _, p := range []int{0, -1, 6} {
		if _, err := x.MulGamma(p); err == nil {
			t.Fatalf("multigammaln p=%d should error", p)
		}
	}
}

// TestMulGammaGrad: backward = Σ digamma(x−i/2)，FD 全 leaf 验证。
func TestMulGammaGrad(t *testing.T) {
	runFDAll(t, "mulGamma", []*Tensor[float64]{fdLeafT([]float64{3.2, 4.7, 6.5}, 3)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].MulGamma(3) })
}

// torch.special 长尾函数族测试：钉值（真 PyTorch 2.12.1 wrapper
// gotorch-py3，f64 生成写死并注明）、f64 中心差分 FD、特值探针、
// 错误路径与双形态一致性。分域边界注释见 special.go。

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
	if !slices2Equal(got.Impl.Sizes, []int{2, 2}) {
		t.Fatalf("polygamma broadcast shape = %v, want [2 2]", got.Impl.Sizes)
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

// --- Igamma / Igammac ---

// torch 探针：igamma([0.5,2],[1,3]) = [0.8427,0.8009]；igammac = 1−igamma。
// 与 special Gammainc/Gammaincc 同内核。
func TestIgammaIgammac(t *testing.T) {
	a, _ := New([]float64{0.5, 2}, 2)
	x, _ := New([]float64{1, 3}, 2)
	// 特值钉值沿本仓库 Gammainc 内核（special_more_test.go 同容差约定）。
	lo, err := Igamma(a, x)
	if err != nil {
		t.Fatalf("Igamma: %v", err)
	}
	for i, w := range []float64{0.8427007929497151, 0.8008517265285442} {
		if math.Abs(flatValue(lo, i)-w) > 1e-9*math.Max(1, math.Abs(w)) {
			t.Errorf("igamma[%d] = %v, want %v", i, flatValue(lo, i), w)
		}
	}
	hi, err := Igammac(a, x)
	if err != nil {
		t.Fatalf("Igammac: %v", err)
	}
	for i, w := range []float64{0.15729920705028505, 0.1991482734714558} {
		if math.Abs(flatValue(hi, i)-w) > 1e-9*math.Max(1, math.Abs(w)) {
			t.Errorf("igammac[%d] = %v, want %v", i, flatValue(hi, i), w)
		}
	}
	// 互补恒等：lo + hi ≈ 1。
	for i := range 2 {
		if math.Abs(flatValue(lo, i)+flatValue(hi, i)-1) > 1e-12 {
			t.Errorf("igamma+igammac[%d] = %v, want 1", i, flatValue(lo, i)+flatValue(hi, i))
		}
	}
	// 与既有 special 薄壳一致。
	gm, _ := a.Gammainc(x)
	gc, _ := a.Gammaincc(x)
	for i := range 2 {
		if flatValue(gm, i) != flatValue(lo, i) || flatValue(gc, i) != flatValue(hi, i) {
			t.Errorf("igamma vs Gammainc mismatch at %d", i)
		}
	}
	// 梯度透传：∂/∂x = e^{−x}x^{a−1}/Γ(a)（Gammainc 既有 FD 覆盖；此处锚定图挂载）。
	ag, _ := New([]float64{0.5, 2}, 2)
	xg, _ := New([]float64{1, 3}, 2)
	_ = xg.SetRequiresGrad(true)
	ig, err := Igamma(ag, xg)
	if err != nil {
		t.Fatalf("Igamma grad: %v", err)
	}
	s, _ := ig.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	if xg.Grad() == nil {
		t.Error("igamma x grad missing")
	}
}
