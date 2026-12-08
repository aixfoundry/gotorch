package gotorch

import (
	"math"
	"strings"
	"testing"
)

// torch special_* 对照测试：Lgamma/Logit 走 FD（f64，容差 1e-5，沿用
// fdEps/fdTol）；Digamma 与 I0/I0e/I1e 与已知表值对照，容差按 A&S 近似
// 精度写死；定义域报错单独用例。

// TestFDLgamma checks d/dx ln|Γ(x)| = ψ(x) against central differences.
func TestFDLgamma(t *testing.T) {
	x := fdLeafT([]float64{0.3, 0.7, 1.2, 2.5, 4.1}, 5)
	runFD(t, "lgamma", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Lgamma()
	})
}

// TestFDLogit checks d/dx log(x/(1−x)) = 1/(x(1−x)) against FD.
func TestFDLogit(t *testing.T) {
	x := fdLeafT([]float64{0.15, 0.4, 0.6, 0.85}, 4)
	runFD(t, "logit", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Logit()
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

// TestBesselValues pins I0/I0e/I1e table values; tolerance matches the A&S
// 9.8.1/9.8.2 approximation order (~1e-8 f64, ~1e-7 量级 f32 舍入主导).
func TestBesselValues(t *testing.T) {
	cases := []struct {
		name   string
		x      float64
		want   float64
		tolF64 float64
		tolF32 float64
	}{
		{"I0(0)", 0, 1, 1e-12, 1e-7},
		{"I0(1)", 1, 1.2660658, 1e-7, 1e-6},
		{"I0(2)", 2, 2.279585, 1e-6, 1e-5},
		{"I0(5)", 5, 27.239871, 1e-5, 1e-4},
		{"I0(10)", 10, 2815.716628, 1e-2, 1e-1},
		{"I0e(1)", 1, 0.4657596, 1e-7, 1e-6},
		{"I0e(5)", 5, 0.1835408, 1e-7, 1e-6},
		{"I0e(10)", 10, 0.1278333, 1e-7, 1e-6},
		{"I1e(1)", 1, 0.20791042, 1e-7, 1e-6},
		{"I1e(5)", 5, 0.1639723, 1e-6, 1e-5},
		{"I1e(10)", 10, 0.1212627, 1e-6, 1e-5},
	}
	for _, tc := range cases {
		for _, width := range []struct {
			name string
			mk   func(float64) float64
			tol  float64
		}{
			{"f32", func(v float64) float64 { return float64(float32(v)) }, tc.tolF32},
			{"f64", func(v float64) float64 { return v }, tc.tolF64},
		} {
			x, _ := New([]float64{width.mk(tc.x)}, 1)
			// "I0(1)" → "I0"、"I0e(5)" → "I0e"、"I1e(10)" → "I1e"
			op := map[string]func() (*Tensor[float64], error){
				"I0": x.I0, "I0e": x.I0e, "I1e": x.I1e,
			}[tc.name[:strings.IndexByte(tc.name, '(')]]
			out, err := NoGradErr(op)
			if err != nil {
				t.Fatalf("%s/%s: %v", tc.name, width.name, err)
			}
			if gi, _ := out.Item(); math.Abs(gi-tc.want) > width.tol {
				t.Fatalf("%s/%s = %v, want %v (tol %v)", tc.name, width.name, gi, tc.want, width.tol)
			}
		}
	}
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

// TestFDI1eFD: I1 的 forward 与 I1e 一致性（I1 = I1e·exp(|x|)）+ 已知表值
// （scipy special.i1 / torch 无直接 i1，来源 scipy 0.5.6+；torch 2.12.1
// special.i1e 交叉验证 I1 = I1e·e^|x|）。
func TestI1Values(t *testing.T) {
	cases := []struct {
		x      float64
		want   float64
		tolF64 float64
		tolF32 float64
	}{
		// scipy.special.i1 / I1 = i1e·e^x（torch 2.12.1 special.i1e(1)=0.2079104153
		// → I1(1) = 0.2079104153·e = 0.5651591034）
		{0, 0, 1e-12, 1e-7},
		{1, 0.5651591039924851, 1e-7, 1e-6},
		{2, 1.5906368546373295, 1e-6, 1e-5},
		{5, 24.335642142450524, 1e-4, 1e-3},
		{10, 2670.988303701255, 1, 10},
		{0.5, 0.25789430539089636, 1e-7, 1e-6},
		{-1, -0.5651591039924851, 1e-7, 1e-6}, // I1 奇函数
	}
	for _, tc := range cases {
		for _, width := range []struct {
			name string
			mk   func(float64) float64
			tol  float64
		}{
			{"f32", func(v float64) float64 { return float64(float32(v)) }, tc.tolF32},
			{"f64", func(v float64) float64 { return v }, tc.tolF64},
		} {
			x, _ := New([]float64{width.mk(tc.x)}, 1)
			out, err := NoGradErr(x.I1)
			if err != nil {
				t.Fatalf("I1(%v): %v", tc.x, err)
			}
			if gi, _ := out.Item(); math.Abs(gi-tc.want) > width.tol*max(1, math.Abs(tc.want)) {
				t.Fatalf("I1(%v)/%s = %v, want %v (tol %v)", tc.x, width.name, gi, tc.want, width.tol)
			}
		}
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
