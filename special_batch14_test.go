package gotorch

import (
	"math"
	"testing"
)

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
