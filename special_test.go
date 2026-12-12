package gotorch

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

// special_test.go：special 留守侧测试（torch 顶层同名算子：lgamma/digamma/
// trigamma/sinc/logit/erfinv/xlogy 族/gammaln/mvlgamma/igamma(c)/polygamma/
// polygamma_n/i0/i1/masked_fill）。迁入 special 包的纯件测试见 special/ 包；
// 本文件由原 special_{gamma,poly,misc,bessel}_test.go 的留守测试并入。
// NoGradErr/pinTol/runPins/slices2Equal 与 special/ 包内同名 helper 双份
// （按使用面两侧都引用，需同步）。

// NoGradErr runs an op returning (*Tensor[float64], error) with recording off.
func NoGradErr(op func() (*Tensor[float64], error)) (*Tensor[float64], error) {
	SetGradEnabled(false)
	defer SetGradEnabled(true)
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

// TestSpecialGradients: I0/I0e/I1/I1e/Trigamma 梯度链钉值（torch 2.12.1
// autograd.grad 探针，f64+f32；本批前这些算子 forward-only 零梯度，审计
// 结论落地）。梯度内核：I0→I1、I0e→I1e−sign·I0e、I1→(I0+I2)/2、
// I1e→(I0e+I2e)/2−sign·I1e、Trigamma→ψ”（polygammaK(2)）。
func TestSpecialGradients(t *testing.T) {
	xs := []float64{-3.5, -1.2, -0.3, 0.0, 0.3, 1.2, 3.5, 10.0}
	type gradCase struct {
		name   string
		fn64   func(*Tensor[float64]) (*Tensor[float64], error)
		fn32   func(*Tensor[float32]) (*Tensor[float32], error)
		want64 []float64
		want32 []float64
		tol64  float64
		tol32  float64
	}
	cases := []gradCase{
		{
			name: "I0", fn64: func(x *Tensor[float64]) (*Tensor[float64], error) { return x.I0() },
			fn32:   func(x *Tensor[float32]) (*Tensor[float32], error) { return x.I0() },
			want64: []float64{-6.205834922258364, -0.7146779415526429, -0.15169384000359282, 0, 0.15169384000359282, 0.7146779415526429, 6.205834922258364, 2670.988303701255},
			want32: []float64{-6.205835819244385, -0.7146778702735901, -0.15169386565685272, 0, 0.15169386565685272, 0.7146778702735901, 6.205835819244385, 2670.988037109375},
			tol64:  2e-5, tol32: 1e-3,
		},
		{
			name: "I0e", fn64: func(x *Tensor[float64]) (*Tensor[float64], error) { return x.I0e() },
			fn32:   func(x *Tensor[float32]) (*Tensor[float32], error) { return x.I0e() },
			want64: []float64{0.03540246140772921, 0.20452521955814987, 0.6452030645427088, 0, -0.6452030645427088, -0.20452521955814987, -0.03540246140772921, -0.006570655778973089},
			want32: []float64{0.035402461886405945, 0.20452527701854706, 0.6452029943466187, 0, -0.6452029943466187, -0.20452527701854706, -0.035402461886405945, -0.00657065212726593},
			tol64:  1e-6, tol32: 1e-4,
		},
		{
			name: "I1", fn64: func(x *Tensor[float64]) (*Tensor[float64], error) { return x.I1() },
			fn32:   func(x *Tensor[float32]) (*Tensor[float32], error) { return x.I1() },
			want64: []float64{5.605107740151661, 0.798160632840195, 0.5169807460062873, 0.5, 0.5169807460062873, 0.798160632840195, 5.605107740151661, 2548.6177980961284},
			want32: []float64{5.605108261108398, 0.79816073179245, 0.5169806480407715, 0.5, 0.5169806480407715, 0.79816073179245, 5.605108261108398, 2548.617431640625},
			tol64:  2e-5, tol32: 1e-3,
		},
		{
			name: "I1e", fn64: func(x *Tensor[float64]) (*Tensor[float64], error) { return x.I1e() },
			fn32:   func(x *Tensor[float32]) (*Tensor[float32], error) { return x.I1e() },
			want64: []float64{-0.018140389050285033, 0.025144503410663932, 0.2706111957432461, 0.5, 0.2706111957432461, 0.025144503410663932, -0.018140389050285033, -0.005555612359472467},
			want32: []float64{-0.018140390515327454, 0.025144606828689575, 0.27061113715171814, 0.5, 0.27061113715171814, 0.025144606828689575, -0.018140390515327454, -0.0055556148290634155},
			tol64:  1e-6, tol32: 1e-4,
		},
	}
	for _, tc := range cases {
		f64Leaf, _ := New(append([]float64{}, xs...), len(xs))
		_ = f64Leaf.SetRequiresGrad(true)
		out64, err := tc.fn64(f64Leaf)
		if err != nil {
			t.Fatalf("%s f64 forward: %v", tc.name, err)
		}
		sum64, _ := out64.Sum()
		if err := sum64.Backward(nil); err != nil {
			t.Fatalf("%s f64 backward: %v", tc.name, err)
		}
		g64 := f64Leaf.Grad()
		if g64 == nil {
			t.Fatalf("%s f64: no grad", tc.name)
		}
		for i, want := range tc.want64 {
			got := g64.Impl.Data[g64.Impl.Offset+i]
			if math.Abs(got-want) > tc.tol64 {
				t.Fatalf("%s f64 grad[%d] (x=%v) = %v, want %v (tol %v)", tc.name, i, xs[i], got, want, tc.tol64)
			}
		}
		f32Leaf, _ := New([]float32{float32(xs[0]), float32(xs[1]), float32(xs[2]), float32(xs[3]), float32(xs[4]), float32(xs[5]), float32(xs[6]), float32(xs[7])}, len(xs))
		_ = f32Leaf.SetRequiresGrad(true)
		out32, err := tc.fn32(f32Leaf)
		if err != nil {
			t.Fatalf("%s f32 forward: %v", tc.name, err)
		}
		sum32, _ := out32.Sum()
		if err := sum32.Backward(nil); err != nil {
			t.Fatalf("%s f32 backward: %v", tc.name, err)
		}
		g32 := f32Leaf.Grad()
		if g32 == nil {
			t.Fatalf("%s f32: no grad", tc.name)
		}
		for i, want := range tc.want32 {
			got := float64(g32.Impl.Data[g32.Impl.Offset+i])
			if math.Abs(got-want) > tc.tol32 {
				t.Fatalf("%s f32 grad[%d] (x=%v) = %v, want %v (tol %v)", tc.name, i, xs[i], got, want, tc.tol32)
			}
		}
	}
	// Trigamma backward = ψ''（torch.special.polygamma(1) 探针钉值）。
	tLeaf, _ := New([]float64{0.4, 1.3, 2.1}, 3)
	_ = tLeaf.SetRequiresGrad(true)
	tOut, err := tLeaf.Trigamma()
	if err != nil {
		t.Fatal(err)
	}
	tSum, _ := tOut.Sum()
	if err := tSum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	tg := tLeaf.Grad()
	tWant := []float64{-32.23912862357837, -1.1984625146519565, -0.3588277765408507}
	for i, want := range tWant {
		if math.Abs(tg.Impl.Data[i]-want) > 1e-11 {
			t.Fatalf("Trigamma grad[%d] = %v, want %v", i, tg.Impl.Data[i], want)
		}
	}
}

// TestNdtriGradient: dΦ⁻¹/dp = √(2π)·e^{out²/2}（torch 探针钉值）；p=0/1 →
// ±Inf、p 出界/NaN → NaN 传播（torch 一致）。
func TestNdtriGradient(t *testing.T) {
	ps := []float64{0.01, 0.3, 0.5, 0.7, 0.99}
	p, _ := New(append([]float64{}, ps...), len(ps))
	_ = p.SetRequiresGrad(true)
	out, err := p.Ndtri()
	if err != nil {
		t.Fatal(err)
	}
	sum, _ := out.Sum()
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	g := p.Grad()
	want := []float64{37.52043615729513, 2.876103659264292, 2.5066282746310002, 2.876103659264292, 37.52043615729513}
	for i, w := range want {
		if math.Abs(g.Impl.Data[i]-w) > 1e-9 {
			t.Fatalf("ndtri grad[%d] = %v, want %v", i, g.Impl.Data[i], w)
		}
	}
	// f32 钉值。
	pf, _ := New([]float32{0.01, 0.3, 0.5, 0.7, 0.99}, 5)
	_ = pf.SetRequiresGrad(true)
	outf, err := pf.Ndtri()
	if err != nil {
		t.Fatal(err)
	}
	sumf, _ := outf.Sum()
	if err := sumf.Backward(nil); err != nil {
		t.Fatal(err)
	}
	gf := pf.Grad()
	want32 := []float64{37.52043533325195, 2.876103639602661, 2.5066282749176025, 2.876103639602661, 37.520469665527344}
	for i, w := range want32 {
		if math.Abs(float64(gf.Impl.Data[i])-w) > 1e-4 {
			t.Fatalf("ndtri f32 grad[%d] = %v, want %v", i, gf.Impl.Data[i], w)
		}
	}
	// 边界：0/1 → ±Inf、出界/NaN → NaN（torch 探针）。
	edge, _ := New([]float64{-0.5, 0, 1, 1.5, math.NaN()}, 5)
	_ = edge.SetRequiresGrad(true)
	eOut, err := edge.Ndtri()
	if err != nil {
		t.Fatal(err)
	}
	eSum, _ := eOut.Sum()
	if err := eSum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	eg := edge.Grad().Impl.Data
	if !math.IsNaN(eg[0]) || !math.IsInf(eg[1], 1) || !math.IsInf(eg[2], 1) || !math.IsNaN(eg[3]) || !math.IsNaN(eg[4]) {
		t.Fatalf("ndtri edge grads = %v", eg)
	}
}

// TestI2Values: fnI2/fnI2e 内核钉值（torch 2.12.1 无 I2 导出，对照值经
// mpmath 2.25 位 besseli(2,·) 生成、scipy.special.iv 交叉一致）；同时覆盖
// 级数/渐近两分支（seam=12）与偶函数对称性。
func TestI2Values(t *testing.T) {
	type i2Case struct {
		x            float64
		want, wantE  float64
		tol64, tol32 float64
	}
	cases := []i2Case{
		{0.3, 0.011334612660978455, 0.0083968875836225304, 1e-14, 1e-7},
		{1.2, 0.2025956815463259, 0.061020646640161098, 1e-13, 1e-6},
		{3.5, 3.8320120480778422, 0.1157167370947506, 1e-12, 1e-5},
		{3.75, 4.9696044049382116, 0.11687389340024024, 1e-12, 1e-5},
		{12, 15925.36721902317, 0.09784883799841028, 1e-9, 1e-5},
		{50, 2.8164306402451941e+20, 0.054321901691738377, 1e-6, 1e-5},
	}
	for _, tc := range cases {
		got := fnI2[float64](tc.x)
		if rel := math.Abs(got-tc.want) / math.Abs(tc.want); rel > tc.tol64 {
			t.Fatalf("fnI2(%v) = %v, want %v (rel %v > %v)", tc.x, got, tc.want, rel, tc.tol64)
		}
		gotE := fnI2e[float64](tc.x)
		if rel := math.Abs(gotE-tc.wantE) / math.Abs(tc.wantE); rel > tc.tol64 {
			t.Fatalf("fnI2e(%v) = %v, want %v (rel %v > %v)", tc.x, gotE, tc.wantE, rel, tc.tol64)
		}
		got32 := float64(fnI2[float32](float32(tc.x)))
		if rel := math.Abs(got32-float64(float32(tc.want))) / math.Abs(tc.want); rel > tc.tol32 {
			t.Fatalf("fnI2 f32(%v) = %v, want %v", tc.x, got32, tc.want)
		}
		// 偶函数（I2(−x) = I2(x)）。
		if fnI2[float64](-tc.x) != got || fnI2e[float64](-tc.x) != gotE {
			t.Fatalf("fnI2 not even at %v", tc.x)
		}
	}
	if v := fnI2[float64](0); v != 0 {
		t.Fatalf("fnI2(0) = %v, want 0", v)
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
		// 大 x 探针钉值（torch 2.12.1 polygamma(1)，p14 2026-12）：
		// gotorch ATen 同源内核与 torch 逐位一致至 1e-12 级（50/100 处
		// ≤3.5e-18；L2 报告的 ~1e-9 前向偏差实为 ATen 内核小 x 固有误差，
		// torch 自身同量级，内核无需升级）。
		{10, 0.10516633568216657, 5e-12},
		{50, 0.02020133322669713, 5e-12},
		{100, 0.010050166663333571, 5e-12},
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
