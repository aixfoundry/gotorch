package gotorch

import (
	"math"
	"testing"
)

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
