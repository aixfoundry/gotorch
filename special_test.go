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

// TestDigammaValues: ψ(1) = −γ, ψ(2) = 1 − γ, ψ(0.5) = −γ − 2ln2 (f64+f32).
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

// TestForwardOnlyNoGraph: Digamma/I0/I0e/I1e 是 forward-only——梯度恒零，
// 不把 trigamma/I1 之类拖进图（注释见 special.go）。
func TestForwardOnlyNoGraph(t *testing.T) {
	x, _ := New([]float64{1.0}, 1)
	_ = x.SetRequiresGrad(true)
	out, err := x.Digamma()
	if err != nil {
		t.Fatal(err)
	}
	if out.impl.gradFn == nil {
		t.Fatal("grad-on Digamma should build a (zero-grad) node")
	}
	sum, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatalf("backward over forward-only Digamma: %v", err)
	}
	if g := x.Grad(); g == nil {
		t.Fatal("expected zero grad tensor")
	} else if gi, _ := g.Item(); gi != 0 {
		t.Fatalf("forward-only grad = %v, want 0", gi)
	}
}
