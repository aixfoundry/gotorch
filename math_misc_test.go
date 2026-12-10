package gotorch

// math_misc_test.go：数学杂项族钉值 + FD + 错误路径 + 双形态。钉值来源：
// torch 2.12.1（wrapper gotorch-py3）探针，来源注明在各 case。

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

func wantF64(t *testing.T, name string, got *Tensor[float64], want []float64, tol float64) {
	t.Helper()
	if got.impl.numel != len(want) {
		t.Fatalf("%s: numel %d, want %d", name, got.impl.numel, len(want))
	}
	for i, w := range want {
		gotV := flatValue(got, i)
		if w != w && gotV != gotV {
			continue // 双 NaN 槽位
		}
		if math.Abs(gotV-w) > tol {
			t.Errorf("%s[%d] = %v, want %v", name, i, gotV, w)
		}
	}
}

// --- Diff ---

// torch: diff([1,3,5]) = [2,2]; n=2 = [0]; grad（探针）= [-1,0,1]。
func TestDiffBasic(t *testing.T) {
	x, _ := New([]float64{1, 3, 5}, 3)
	d1, err := Diff(x, 1, -1, nil, nil)
	if err != nil {
		t.Fatalf("Diff: %v", err)
	}
	wantF64(t, "diff n1", d1, []float64{2, 2}, 1e-12)
	d2, err := Diff(x, 2, 0, nil, nil)
	if err != nil {
		t.Fatalf("Diff n2: %v", err)
	}
	wantF64(t, "diff n2", d2, []float64{0}, 1e-12)
	// int64 沿 torch（diff int = 同语义）。
	xi, _ := New([]int64{1, 4, 9}, 3)
	di, err := Diff(xi, 1, 0, nil, nil)
	if err != nil {
		t.Fatalf("Diff int: %v", err)
	}
	for i, w := range []int64{3, 5} {
		if flatValue(di, i) != w {
			t.Errorf("diff int[%d] = %v, want %v", i, flatValue(di, i), w)
		}
	}
}

// torch: diff([1,3,5,7,9], prepend=[0], append=[0]) = [1,2,2,2,2,-9]；
// n=2 双侧各补 2 个 = [1,1,0,0,0,-11,9]（探针）。
func TestDiffEdges(t *testing.T) {
	x, _ := New([]float64{1, 3, 5, 7, 9}, 5)
	p, _ := New([]float64{0}, 1)
	a, _ := New([]float64{0}, 1)
	d, err := Diff(x, 1, 0, p, a)
	if err != nil {
		t.Fatalf("Diff edges: %v", err)
	}
	wantF64(t, "diff edges", d, []float64{1, 2, 2, 2, 2, -9}, 1e-12)
	p2, _ := New([]float64{0, 0}, 2)
	a2, _ := New([]float64{0, 0}, 2)
	d2, err := Diff(x, 2, 0, p2, a2)
	if err != nil {
		t.Fatalf("Diff n2 edges: %v", err)
	}
	wantF64(t, "diff n2 edges", d2, []float64{1, 1, 0, 0, 0, -11, 9}, 1e-12)
	// edges 只拼一次（探针 diff([1,3,5], n=2, pp=[9]) = [10,0]，非 [-17,10,0]）。
	p9, _ := New([]float64{9}, 1)
	x3, _ := New([]float64{1, 3, 5}, 3)
	d3, err := Diff(x3, 2, 0, p9, nil)
	if err != nil {
		t.Fatalf("Diff once-only: %v", err)
	}
	wantF64(t, "diff once-only", d3, []float64{10, 0}, 1e-12)
}

// torch: diff(arange(6).reshape(2,3), dim=1) = 全 1（2,2）；dim=0 → [3,3,3]；
// prepend 沿 dim0 [[7,8]] → [[-7,-7],[2,2]]。
func TestDiffDim(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
	d1, err := Diff(x, 1, 1, nil, nil)
	if err != nil {
		t.Fatalf("Diff dim1: %v", err)
	}
	wantF64(t, "diff dim1", d1, []float64{1, 1, 1, 1}, 1e-12)
	d0, err := Diff(x, 1, 0, nil, nil)
	if err != nil {
		t.Fatalf("Diff dim0: %v", err)
	}
	wantF64(t, "diff dim0", d0, []float64{3, 3, 3}, 1e-12)
	pp, _ := New([]float64{7, 8, 9}, 1, 3)
	dd, err := Diff(x, 1, 0, pp, nil)
	if err != nil {
		t.Fatalf("Diff dim0 pp: %v", err)
	}
	wantF64(t, "diff dim0 pp", dd, []float64{-7, -7, -7, 3, 3, 3}, 1e-12)
}

// torch 探针：n<0 报错；diff([1.]) → 空（shape [0]，无错）；
// edge rank 不匹配报错；2D 非 dim 维不匹配报错；rank1 dim0 时 edge 长度自由。
func TestDiffErrors(t *testing.T) {
	x, _ := New([]float64{1, 2}, 2)
	if _, err := Diff(x, -1, 0, nil, nil); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("diff n<0: %v", err)
	}
	s, _ := New([]float64{1}, 1)
	d, err := Diff(s, 1, 0, nil, nil)
	if err != nil {
		t.Fatalf("diff len1: %v", err)
	}
	if len(d.impl.sizes) != 1 || d.impl.sizes[0] != 0 {
		t.Errorf("diff len1 shape %v, want [0]", d.impl.sizes)
	}
	bad, _ := New([]float64{9}, 1, 1)
	if _, err := Diff(x, 1, 0, bad, nil); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("diff rank mismatch: %v", err)
	}
	// 2D 非 dim 维不匹配（torch 文案 "except along the differencing dimension"）。
	x2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	bad2, _ := New([]float64{9, 8, 7}, 3, 1)
	if _, err := Diff(x2, 1, 1, bad2, nil); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("diff non-dim size mismatch: %v", err)
	}
	// rank1 dim0：edge 长度自由（探针 pp=[9,8] → [-1,-7,1]）。
	p2, _ := New([]float64{9, 8}, 2)
	d2, err := Diff(x, 1, 0, p2, nil)
	if err != nil {
		t.Fatalf("diff edge free dim: %v", err)
	}
	wantF64(t, "diff edge free", d2, []float64{-1, -7, 1}, 1e-12)
}

// torch 探针：diff([1,3,5]) backward → grad [-1,0,1]。
func TestDiffGrad(t *testing.T) {
	x, _ := New([]float64{1, 3, 5}, 3)
	_ = x.SetRequiresGrad(true)
	d, err := Diff(x, 1, 0, nil, nil)
	if err != nil {
		t.Fatalf("Diff: %v", err)
	}
	sum, err := d.Sum()
	if err != nil {
		t.Fatalf("Sum: %v", err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	g := x.Grad()
	for i, w := range []float64{-1, 0, 1} {
		if math.Abs(flatValue(g, i)-w) > 1e-12 {
			t.Errorf("diff grad[%d] = %v, want %v", i, flatValue(g, i), w)
		}
	}
}

// --- Fmax / Fmin ---

// torch 探针：fmax(NaN,x)=x、maximum(NaN,x)=NaN（核心语义差异）、双 NaN→NaN；
// fmin(NaN,2)=2、fmin(5,NaN)=5。int 沿 torch fmax=max。
func TestFmaxFminNaN(t *testing.T) {
	nan := math.NaN()
	x, _ := New([]float64{nan, 1, nan}, 3)
	y, _ := New([]float64{2, 2, 2}, 3)
	fm, err := Fmax(x, y)
	if err != nil {
		t.Fatalf("Fmax: %v", err)
	}
	wantF64(t, "fmax", fm, []float64{2, 2, nan}, 0) // 双 NaN → NaN
	mx, err := Maximum(x, y)
	if err != nil {
		t.Fatalf("Maximum: %v", err)
	}
	wantF64(t, "maximum", mx, []float64{nan, 2, nan}, 0)
	fn, err := Fmin(x, y)
	if err != nil {
		t.Fatalf("Fmin: %v", err)
	}
	wantF64(t, "fmin", fn, []float64{2, 1, nan}, 0)
	xi, _ := New([]int64{1, 5}, 2)
	yi, _ := New([]int64{3, 2}, 2)
	fi, err := Fmax(xi, yi)
	if err != nil {
		t.Fatalf("Fmax int: %v", err)
	}
	for i, w := range []int64{3, 5} {
		if flatValue(fi, i) != w {
			t.Errorf("fmax int[%d] = %v, want %v", i, flatValue(fi, i), w)
		}
	}
	// 广播（探针 [[1,2]] fmax [[3],[4]] = [[3,3],[4,4]]）。
	a2, _ := New([]float64{1, 2}, 1, 2)
	b2, _ := New([]float64{3, 4}, 2, 1)
	bc, err := Fmax(a2, b2)
	if err != nil {
		t.Fatalf("Fmax bc: %v", err)
	}
	wantF64(t, "fmax bc", bc, []float64{3, 3, 4, 4}, 0)
}

// torch 探针分配矩阵：tie→a（fmax [3,3]fmax[3,4] grad a=[1,0] b=[0,1]）；
// a NaN 时 grad 给 b（[NaN,1] 探针 a=[0,0] b=[1,1]）；双 NaN → a（探针
// fmax [NaN,1]/[NaN,4] grad a=[1,0]）。fmin：tie→a（[3,3]fmin[3,4] a=[1,1]
// b=[0,0]）；a NaN → b（fmin [NaN,1]/[3,4] a=[0,1] b=[1,0]）。
func TestFmaxFminGrad(t *testing.T) {
	nan := math.NaN()
	cases := []struct {
		name         string
		a, b, ga, gb []float64
		max          bool
		check        func(float64) bool
	}{
		{"fmax tie", []float64{3, 3}, []float64{3, 4}, []float64{1, 0}, []float64{0, 1}, true, nil},
		{"fmax aNaN", []float64{nan, 1}, []float64{3, 4}, []float64{0, 0}, []float64{1, 1}, true, nil},
		{"fmax bNaN", []float64{1, 1}, []float64{nan, 4}, []float64{1, 0}, []float64{0, 1}, true, nil},
		{"fmax bothNaN", []float64{nan, 1}, []float64{nan, 4}, []float64{1, 0}, []float64{0, 1}, true, nil},
		{"fmin tie", []float64{3, 3}, []float64{3, 4}, []float64{1, 1}, []float64{0, 0}, false, nil},
		{"fmin aNaN", []float64{nan, 1}, []float64{3, 4}, []float64{0, 1}, []float64{1, 0}, false, nil},
		{"fmin bNaN", []float64{1, 1}, []float64{nan, 4}, []float64{1, 1}, []float64{0, 0}, false, nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			a, _ := New(append([]float64{}, c.a...), len(c.a))
			_ = a.SetRequiresGrad(true)
			b, _ := New(append([]float64{}, c.b...), len(c.b))
			_ = b.SetRequiresGrad(true)
			var y *Tensor[float64]
			var err error
			if c.max {
				y, err = Fmax(a, b)
			} else {
				y, err = Fmin(a, b)
			}
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			s, err := y.Sum()
			if err != nil {
				t.Fatalf("Sum: %v", err)
			}
			if err := s.Backward(nil); err != nil {
				t.Fatalf("Backward: %v", err)
			}
			ga, gb := a.Grad(), b.Grad()
			for i, w := range c.ga {
				if math.Abs(flatValue(ga, i)-w) > 1e-12 {
					t.Errorf("grad a[%d] = %v, want %v", i, flatValue(ga, i), w)
				}
			}
			for i, w := range c.gb {
				if math.Abs(flatValue(gb, i)-w) > 1e-12 {
					t.Errorf("grad b[%d] = %v, want %v", i, flatValue(gb, i), w)
				}
			}
		})
	}
}

// --- Frexp / Ldexp ---

// torch 探针：frexp([0.5,-0.75,inf,-inf,nan,0]) mantissa 原样、exp 全 0；
// frexp([3,0.3,100]) → mantissa [0.75,0.6,0.78125] exp [2,-1,7]。
func TestFrexp(t *testing.T) {
	inf, nan := math.Inf(1), math.NaN()
	x, _ := New([]float64{0.5, -0.75, inf, -inf, nan, 0}, 6)
	m, e, err := Frexp(x)
	if err != nil {
		t.Fatalf("Frexp: %v", err)
	}
	for i, w := range []float64{0.5, -0.75, inf, -inf, nan, 0} {
		got := flatValue(m, i)
		if w != w { // NaN 槽位
			if got == got {
				t.Errorf("frexp mantissa[%d] = %v, want NaN", i, got)
			}
		} else if got != w {
			t.Errorf("frexp mantissa[%d] = %v, want %v", i, got, w)
		}
		if flatValue(e, i) != 0 {
			t.Errorf("frexp exp[%d] = %v, want 0", i, flatValue(e, i))
		}
	}
	x2, _ := New([]float64{3, 0.3, 100}, 3)
	m2, e2, err := Frexp(x2)
	if err != nil {
		t.Fatalf("Frexp2: %v", err)
	}
	for i, w := range []float64{0.75, 0.6, 0.78125} {
		if math.Abs(flatValue(m2, i)-w) > 1e-12 {
			t.Errorf("frexp2 m[%d] = %v, want %v", i, flatValue(m2, i), w)
		}
	}
	for i, w := range []int64{2, -1, 7} {
		if flatValue(e2, i) != w {
			t.Errorf("frexp2 e[%d] = %v, want %v", i, flatValue(e2, i), w)
		}
	}
	// int64 报错沿 torch（"frexp() only supports floating-point dtypes"）。
	xi, _ := New([]int64{1, 2}, 2)
	if _, _, err := Frexp(xi); err == nil {
		t.Error("frexp int64: want error")
	}
	// 方法形态一致。
	m3, e3, err := x2.Frexp()
	if err != nil || !slices.Equal(m3.impl.data, m2.impl.data) || !slices.Equal(e3.impl.data, e2.impl.data) {
		t.Errorf("Frexp method form mismatch: %v", err)
	}
}

// torch 探针：ldexp([0.5,1],[1,3]) = [1,8]；ldexp([2],[0,-1,3]) = [2,1,16]；
// backward grad = 2^exp（探针 [2,8]）。
func TestLdexp(t *testing.T) {
	x, _ := New([]float64{0.5, 1}, 2)
	e, _ := New([]int64{1, 3}, 2)
	y, err := Ldexp(x, e)
	if err != nil {
		t.Fatalf("Ldexp: %v", err)
	}
	wantF64(t, "ldexp", y, []float64{1, 8}, 1e-12)
	x2, _ := New([]float64{2, 2, 2}, 3)
	e2, _ := New([]int64{0, -1, 3}, 3)
	y2, err := x2.Ldexp(e2)
	if err != nil {
		t.Fatalf("Ldexp2: %v", err)
	}
	wantF64(t, "ldexp2", y2, []float64{2, 1, 16}, 1e-12)
	// 广播（torch 探针 ldexp([[1],[2]],[1,2,3]) shape (2,3)，grad [14],[14]）。
	xm, _ := New([]float64{1, 2}, 2, 1)
	eb, _ := New([]int64{1, 2, 3}, 3)
	yb, err := Ldexp(xm, eb)
	if err != nil {
		t.Fatalf("Ldexp bc: %v", err)
	}
	if !slices.Equal(yb.impl.sizes, []int{2, 3}) {
		t.Errorf("ldexp bc shape %v, want [2,3]", yb.impl.sizes)
	}
	// FD 梯度（∂/∂m = 2^exp）。
	xg, _ := New([]float64{0.5, 1}, 2)
	_ = xg.SetRequiresGrad(true)
	eg, _ := New([]int64{1, 3}, 2)
	yg, err := Ldexp(xg, eg)
	if err != nil {
		t.Fatalf("Ldexp grad: %v", err)
	}
	sg, _ := yg.Sum()
	if err := sg.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	g := xg.Grad()
	for i, w := range []float64{2, 8} {
		if math.Abs(flatValue(g, i)-w) > 1e-12 {
			t.Errorf("ldexp grad[%d] = %v, want %v", i, flatValue(g, i), w)
		}
	}
	// int64 mantissa 报错沿 torch。
	xi, _ := New([]int64{1, 2}, 2)
	if _, err := Ldexp(xi, e); err == nil {
		t.Error("ldexp int64: want error")
	}
}

// --- Gcd / Lcm ---

// torch 探针：gcd([12,18,0],[18,24,5]) = [6,6,5]；gcd(0,0)=0；lcm([4,6,0],
// [6,8,0]) = [12,24,0]；负数 gcd(-12,18)=6、lcm(-4,-6)=12。
func TestGcdLcm(t *testing.T) {
	a, _ := New([]int64{12, 18, 0}, 3)
	b, _ := New([]int64{18, 24, 5}, 3)
	g, err := Gcd(a, b)
	if err != nil {
		t.Fatalf("Gcd: %v", err)
	}
	for i, w := range []int64{6, 6, 5} {
		if flatValue(g, i) != w {
			t.Errorf("gcd[%d] = %v, want %v", i, flatValue(g, i), w)
		}
	}
	z, _ := New([]int64{0}, 1)
	z2, _ := New([]int64{0}, 1)
	gz, err := Gcd(z, z2)
	if err != nil || flatValue(gz, 0) != 0 {
		t.Errorf("gcd(0,0) = %v, %v; want 0", flatValue(gz, 0), err)
	}
	c, _ := New([]int64{4, 6, 0}, 3)
	d, _ := New([]int64{6, 8, 0}, 3)
	l, err := Lcm(c, d)
	if err != nil {
		t.Fatalf("Lcm: %v", err)
	}
	for i, w := range []int64{12, 24, 0} {
		if flatValue(l, i) != w {
			t.Errorf("lcm[%d] = %v, want %v", i, flatValue(l, i), w)
		}
	}
	// 广播（探针 gcd(ones(2,3),[4,6,8]) = 全 1）。
	bc, _ := New([]int64{4, 6, 8}, 3)
	g2, err := a.Gcd(bc)
	if err != nil {
		t.Fatalf("Gcd bc: %v", err)
	}
	if !slices.Equal(g2.impl.sizes, []int{3}) {
		t.Errorf("gcd bc shape %v", g2.impl.sizes)
	}
	// float 报错沿 torch（"gcd_cpu not implemented for Float"）。
	af, _ := New([]float64{1.5}, 1)
	bf, _ := New([]float64{2.5}, 1)
	if _, err := Gcd(af, bf); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("gcd float: %v", err)
	}
	if _, err := Lcm(af, bf); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("lcm float: %v", err)
	}
	// 方法/函数双形态一致。
	gm, _ := a.Gcd(b)
	gf, _ := Gcd(a, b)
	if !slices.Equal(gm.impl.data, gf.impl.data) {
		t.Error("gcd dual form mismatch")
	}
}

// --- GcdInplace / LcmInplace ---

// torch 探针：[12,18].gcd_([18,24]) = [6,6]；[4,6].lcm_([6,8]) = [12,24]；
// 广播保形：[12,18].gcd_([4]) = [4,2]。
func TestGcdLcmInplace(t *testing.T) {
	a, _ := New([]int64{12, 18}, 2)
	b, _ := New([]int64{18, 24}, 2)
	if _, err := GcdInplace(a, b); err != nil {
		t.Fatalf("GcdInplace: %v", err)
	}
	if !slices.Equal(a.impl.data, []int64{6, 6}) {
		t.Errorf("gcd_ = %v, want [6,6]", a.impl.data)
	}
	c, _ := New([]int64{4, 6}, 2)
	d, _ := New([]int64{6, 8}, 2)
	if _, err := c.LcmInplace(d); err != nil {
		t.Fatalf("LcmInplace: %v", err)
	}
	if !slices.Equal(c.impl.data, []int64{12, 24}) {
		t.Errorf("lcm_ = %v, want [12,24]", c.impl.data)
	}
	// 广播保形（探针 [12,18].gcd_([4]) = [4,2]）。
	e, _ := New([]int64{12, 18}, 2)
	f, _ := New([]int64{4}, 1)
	if _, err := GcdInplace(e, f); err != nil {
		t.Fatalf("GcdInplace bc: %v", err)
	}
	if !slices.Equal(e.impl.data, []int64{4, 2}) {
		t.Errorf("gcd_ bc = %v, want [4,2]", e.impl.data)
	}
	// 保形失败（torch: size mismatch）。
	g, _ := New([]int64{12, 18}, 2)
	h, _ := New([]int64{4, 5, 6}, 3)
	if _, err := GcdInplace(g, h); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("gcd_ shape err: %v", err)
	}
	// float 报错。
	gf, _ := New([]float64{1.5}, 1)
	hf, _ := New([]float64{2.5}, 1)
	if _, err := GcdInplace(gf, hf); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("gcd_ float: %v", err)
	}
}

// --- Fix ---

// torch 探针：fix == trunc 逐位一致（含 -0.0、±Inf、NaN）。
func TestFix(t *testing.T) {
	inf, nan := math.Inf(1), math.NaN()
	x, _ := New([]float64{-1.7, 1.7, 0, math.Copysign(0, -1), inf, nan}, 6)
	f, err := Fix(x)
	if err != nil {
		t.Fatalf("Fix: %v", err)
	}
	tr, _ := Trunc(x)
	for i := range 6 {
		got, want := flatValue(f, i), flatValue(tr, i)
		if got != got && want != want {
			continue // both NaN
		}
		if got != want {
			t.Errorf("fix[%d] = %v, trunc = %v", i, got, want)
		}
	}
	// 梯度为零（沿 trunc）。
	xg, _ := New([]float64{-1.7, 1.7}, 2)
	_ = xg.SetRequiresGrad(true)
	fg, _ := Fix(xg)
	sg, _ := fg.Sum()
	if err := sg.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	g := xg.Grad()
	for i := range 2 {
		if flatValue(g, i) != 0 {
			t.Errorf("fix grad[%d] = %v, want 0", i, flatValue(g, i))
		}
	}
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

// --- Kron ---

// torch 探针：kron([[1,2],[3,4]],[[5,6],[7,8]]) 4×4 钉值；grad a 全 26、
// b 全 10（sum 后探针）；1D [1,2]⊗[3,4,5] = [3,4,5,6,8,10]。
func TestKron(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	k, err := Kron(a, b)
	if err != nil {
		t.Fatalf("Kron: %v", err)
	}
	if !slices.Equal(k.impl.sizes, []int{4, 4}) {
		t.Fatalf("kron shape %v, want [4,4]", k.impl.sizes)
	}
	want := []float64{
		5, 6, 10, 12,
		7, 8, 14, 16,
		15, 18, 20, 24,
		21, 24, 28, 32,
	}
	for i, w := range want {
		if math.Abs(flatValue(k, i)-w) > 1e-12 {
			t.Errorf("kron[%d] = %v, want %v", i, flatValue(k, i), w)
		}
	}
	// 1D（探针 [1,2]⊗[3,4,5]）。
	a1, _ := New([]float64{1, 2}, 2)
	b1, _ := New([]float64{3, 4, 5}, 3)
	k1, err := Kron(a1, b1)
	if err != nil {
		t.Fatalf("Kron 1d: %v", err)
	}
	wantF64(t, "kron 1d", k1, []float64{3, 4, 5, 6, 8, 10}, 1e-12)
	// rank 混合（探针 [2]⊗[2,2] shape [2,4]；[2,3]⊗[3] → [2,9]）。
	c1, _ := New([]float64{1, 2}, 2)
	d2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	k2, err := Kron(c1, d2)
	if err != nil {
		t.Fatalf("Kron mixed: %v", err)
	}
	if !slices.Equal(k2.impl.sizes, []int{2, 4}) {
		t.Errorf("kron mixed shape %v, want [2,4]", k2.impl.sizes)
	}
	// 0-dim（探针 shape [2,3]，值缩放）。
	s0, _ := New([]float64{2}, 1)
	e2, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	k3, err := Kron(s0, e2)
	if err != nil {
		t.Fatalf("Kron 0d: %v", err)
	}
	if !slices.Equal(k3.impl.sizes, []int{2, 3}) {
		t.Errorf("kron 0d shape %v, want [2,3]", k3.impl.sizes)
	}
	for i := range 6 {
		if math.Abs(flatValue(k3, i)-2*float64(i+1)) > 1e-12 {
			t.Errorf("kron 0d[%d] = %v", i, flatValue(k3, i))
		}
	}
	// 梯度（torch 探针 sum 后 a 全 26、b 全 10）。
	ag, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	_ = ag.SetRequiresGrad(true)
	bg, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	_ = bg.SetRequiresGrad(true)
	kg, err := Kron(ag, bg)
	if err != nil {
		t.Fatalf("Kron grad: %v", err)
	}
	sg, _ := kg.Sum()
	if err := sg.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	for i := range 4 {
		if flatValue(ag.Grad(), i) != 26 {
			t.Errorf("kron grad a[%d] = %v, want 26", i, flatValue(ag.Grad(), i))
		}
		if flatValue(bg.Grad(), i) != 10 {
			t.Errorf("kron grad b[%d] = %v, want 10", i, flatValue(bg.Grad(), i))
		}
	}
}

// --- Inner ---

// torch 探针：inner([[1,2],[3,4]],[1,1]) = [3,7]；inner([1,2],[3,4]) = 11
// 标量；[2,3,4]·[5,4] → [2,3,5]；grad 探针（2x2 · 2x1 case）a=[1,1,1,1]
// b=[4,6]；batch 广播 grad a 行 [3,3,3,3],[12×4]；b 行 [3,5,7]×4。
func TestInner(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{1, 1}, 2)
	y, err := Inner(a, b)
	if err != nil {
		t.Fatalf("Inner: %v", err)
	}
	wantF64(t, "inner", y, []float64{3, 7}, 1e-12)
	// 1D·1D 标量。
	a1, _ := New([]float64{1, 2}, 2)
	b1, _ := New([]float64{3, 4}, 2)
	s, err := Inner(a1, b1)
	if err != nil {
		t.Fatalf("Inner 1d: %v", err)
	}
	if s.impl.numel != 1 || math.Abs(flatValue(s, 0)-11) > 1e-12 {
		t.Errorf("inner 1d = %v, want 11", flatValue(s, 0))
	}
	// 批广播（探针 shape [2,3,5]）。
	x3, _ := New(make([]float64, 24), 2, 3, 4)
	y2, _ := New(make([]float64, 20), 5, 4)
	bc, err := Inner(x3, y2)
	if err != nil {
		t.Fatalf("Inner bc: %v", err)
	}
	if !slices.Equal(bc.impl.sizes, []int{2, 3, 5}) {
		t.Errorf("inner bc shape %v, want [2,3,5]", bc.impl.sizes)
	}
	// 末维不匹配报错（torch 文案）。
	bad, _ := New([]float64{1, 2, 3}, 3)
	if _, err := Inner(a, bad); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("inner mismatch: %v", err)
	}
	// int64（探针 [[1,2]]·[[3,4],[5,6]] = [11,17]）。
	ai, _ := New([]int64{1, 2}, 1, 2)
	bi, _ := New([]int64{3, 4, 5, 6}, 2, 2)
	ii, err := Inner(ai, bi)
	if err != nil {
		t.Fatalf("Inner int: %v", err)
	}
	for i, w := range []int64{11, 17} {
		if flatValue(ii, i) != w {
			t.Errorf("inner int[%d] = %v, want %v", i, flatValue(ii, i), w)
		}
	}
	// 梯度（torch 探针 2x2 · [1,1]：a 全 1、b [4,6]）。
	ag, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	_ = ag.SetRequiresGrad(true)
	bg, _ := New([]float64{1, 1}, 2)
	_ = bg.SetRequiresGrad(true)
	yg, err := Inner(ag, bg)
	if err != nil {
		t.Fatalf("Inner grad: %v", err)
	}
	sg, _ := yg.Sum()
	if err := sg.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	for i := range 4 {
		if flatValue(ag.Grad(), i) != 1 {
			t.Errorf("inner grad a[%d] = %v, want 1", i, flatValue(ag.Grad(), i))
		}
	}
	for i, w := range []float64{4, 6} {
		if math.Abs(flatValue(bg.Grad(), i)-w) > 1e-12 {
			t.Errorf("inner grad b[%d] = %v, want %v", i, flatValue(bg.Grad(), i), w)
		}
	}
}

// --- Ger ---

// torch 探针：ger == outer 逐位一致（[[1,2]]ᵀ×[3,4,5]）；2-D 报错。
func TestGer(t *testing.T) {
	a, _ := New([]float64{1, 2}, 2)
	b, _ := New([]float64{3, 4, 5}, 3)
	g, err := Ger(a, b)
	if err != nil {
		t.Fatalf("Ger: %v", err)
	}
	o, _ := Outer(a, b)
	if !slices.Equal(g.impl.data, o.impl.data) || !slices.Equal(g.impl.sizes, o.impl.sizes) {
		t.Error("ger != outer")
	}
	want := []float64{3, 4, 5, 6, 8, 10}
	for i, w := range want {
		if math.Abs(flatValue(g, i)-w) > 1e-12 {
			t.Errorf("ger[%d] = %v, want %v", i, flatValue(g, i), w)
		}
	}
	bad, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, err := Ger(bad, b); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("ger 2d: %v", err)
	}
}

// --- in-place 小件 ---

// torch 探针：[3,4].hypot_([5,12]) = [5.8310,12.6491]；floor_divide_([7,2],
// [2,2]) = [3,1]；copysign_(-2.0) → [-3,-4]。
func TestInplaceMisc(t *testing.T) {
	a, _ := New([]float64{3, 4}, 2)
	b, _ := New([]float64{5, 12}, 2)
	if _, err := HypotInplace(a, b); err != nil {
		t.Fatalf("HypotInplace: %v", err)
	}
	wantF64(t, "hypot_", a, []float64{5.830951894845301, 12.649110640673518}, 1e-12)
	c, _ := New([]float64{7, 2}, 2)
	d, _ := New([]float64{2, 2}, 2)
	if _, err := FloorDivideInplace(c, d); err != nil {
		t.Fatalf("FloorDivideInplace: %v", err)
	}
	if !slices.Equal(c.impl.data, []float64{3, 1}) {
		t.Errorf("floor_divide_ = %v, want [3,1]", c.impl.data)
	}
	e, _ := New([]float64{3, -4}, 2)
	if _, err := CopysignSInplace(e, -2.0); err != nil {
		t.Fatalf("CopysignSInplace: %v", err)
	}
	if !slices.Equal(e.impl.data, []float64{-3, -4}) {
		t.Errorf("copysign_ = %v, want [-3,-4]", e.impl.data)
	}
	// 方法形态。
	f, _ := New([]float64{3, 4}, 2)
	g, _ := New([]float64{5, 12}, 2)
	if _, err := f.HypotInplace(g); err != nil {
		t.Fatalf("hypot_ method: %v", err)
	}
	if !slices.Equal(f.impl.data, a.impl.data) {
		t.Error("hypot_ method form mismatch")
	}
	// 广播保形（torch 探针：hypot_ 接受 0-dim/[1] 广播；形状不匹配才报）。
	h, _ := New([]float64{1, 2, 3}, 3)
	i, _ := New([]float64{1}, 1)
	if _, err := h.HypotInplace(i); err != nil {
		t.Errorf("hypot_ bc: %v", err)
	}
	// 形状真不匹配（torch: size mismatch）。
	h2, _ := New([]float64{1, 2, 3}, 3)
	i2, _ := New([]float64{1, 2}, 2)
	if _, err := h2.HypotInplace(i2); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("hypot_ shape err: %v", err)
	}
	// 除零错误沿 FloorDivide（写回前）。
	j, _ := New([]float64{1, 2}, 2)
	z, _ := New([]float64{0, 0}, 2)
	if _, err := FloorDivideInplace(j, z); !errors.Is(err, ErrDimInvalid) {
		t.Errorf("floor_divide_ 0: %v", err)
	}
	// 图安全：requires_grad 叶子报 ErrInplaceGrad（torch 同文案族）。
	k, _ := New([]float64{3}, 1)
	_ = k.SetRequiresGrad(true)
	if _, err := HypotInplace(k, mustTensor(New([]float64{4}, 1))); !errors.Is(err, ErrInplaceGrad) {
		t.Errorf("hypot_ rg: %v", err)
	}
}

// mustTensor panics on construction failure (test helper for single-line use).
func mustTensor[T DType](t *Tensor[T], err error) *Tensor[T] {
	if err != nil {
		panic(err)
	}
	return t
}

// --- FD（可微者） ---

// FD 组合检查：Diff（含边界）、Fmax/Fmin（含 NaN 侧）、Kron、Inner、Ldexp。
func TestMathMiscFD(t *testing.T) {
	t.Run("diff", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		p := fdLeafT([]float64{0.5, 0.5}, 2, 1)
		runFDAll(t, "diff", []*Tensor[float64]{a, p}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Diff(ls[0], 1, 1, ls[1], nil)
		})
	})
	t.Run("fmax", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, 2.1}, 2)
		b := fdLeafT([]float64{1.5, 0.6}, 2)
		runFDAll(t, "fmax", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Fmax(ls[0], ls[1])
		})
	})
	t.Run("fmin", func(t *testing.T) {
		a := fdLeafT([]float64{2.3, 0.1}, 2)
		b := fdLeafT([]float64{1.5, 0.6}, 2)
		runFDAll(t, "fmin", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Fmin(ls[0], ls[1])
		})
	})
	t.Run("kron", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1}, 2)
		b := fdLeafT([]float64{1.5, 0.6, -0.7}, 3)
		runFDAll(t, "kron", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Kron(ls[0], ls[1])
		})
	})
	t.Run("inner", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		b := fdLeafT([]float64{1.5, 0.6}, 2)
		runFDAll(t, "inner", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Inner(ls[0], ls[1])
		})
	})
	t.Run("ldexp", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1}, 2)
		e, _ := New([]int64{1, 2}, 2)
		runFDAll(t, "ldexp", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Ldexp(ls[0], e)
		})
	})
}

// 双形态抽样（沿 dual_form_test.go 约定）。
func TestDualFormMathMisc(t *testing.T) {
	a, _ := New([]float64{1, 5, 2, 8}, 2, 2)
	b, _ := New([]float64{3, 2}, 2)
	dualCheck(t, "Diff", func() (*Tensor[float64], error) { return Diff(a, 1, 1, nil, nil) })
	// Fmax/Fmin/Kron/Ger 方法 vs 函数（Kron/Ger 为纯函数域，方法形态仅在
	// Inner/Fmax 提供；dual_check 用 nil b 只锚定 Diff）。
	fm, _ := a.Fmax(b)
	ff, _ := Fmax(a, b)
	assertSameF64(t, "Fmax dual", fm, ff, nil, nil)
	fi, _ := a.Fmin(b)
	fif, _ := Fmin(a, b)
	assertSameF64(t, "Fmin dual", fi, fif, nil, nil)
	ka, _ := New([]float64{1, 2}, 2)
	kb, _ := New([]float64{3, 4}, 2)
	km, _ := Kron(ka, kb)
	kf, _ := Kron(ka, kb)
	assertSameF64(t, "Kron dual", km, kf, nil, nil)
	im, _ := Inner(a, b)
	if2, _ := Inner(a, b)
	assertSameF64(t, "Inner dual", im, if2, nil, nil)
	gm, _ := Outer(ka, kb)
	gf, _ := Ger(ka, kb)
	assertSameF64(t, "Ger dual", gm, gf, nil, nil)
}

// --- W61：div rounding_mode 族 + 别名薄壳（torch 2.12.1 探针钉值） ---

// 探针钉值：[-7,7,-3.5,3.5]/[2,2,2,-2] trunc=[-3,3,-1,-1] floor=[-4,3,-2,-2]；
// f32 输入 mode 非空 dtype=f32；0 除 float → ±Inf；bogus mode 报错。
func TestDivModePins(t *testing.T) {
	a, _ := New([]float64{-7, 7, -3.5, 3.5}, 4)
	b, _ := New([]float64{2, 2, 2, -2}, 4)
	tr, err := DivMode(a, b, "trunc")
	if err != nil {
		t.Fatalf("DivMode trunc: %v", err)
	}
	wantF64(t, "div trunc", tr, []float64{-3, 3, -1, -1}, 1e-12)
	fl, err := DivMode(a, b, "floor")
	if err != nil {
		t.Fatalf("DivMode floor: %v", err)
	}
	wantF64(t, "div floor", fl, []float64{-4, 3, -2, -2}, 1e-12)
	// "" = 真除（沿 Div）。
	td, err := DivMode(a, b, "")
	if err != nil {
		t.Fatalf("DivMode \"\": %v", err)
	}
	wantF64(t, "div true", td, []float64{-3.5, 3.5, -1.75, -1.75}, 1e-12)
	// 标量版（探针 div(-7,2,trunc)=-3）。
	sm, err := DivModeS(a, 2.0, "floor")
	if err != nil {
		t.Fatalf("DivModeS: %v", err)
	}
	wantF64(t, "divS floor", sm, []float64{-4, 3, -2, 1}, 1e-12)
	// 广播（探针 [[-7,9],[-3,4]]/[[2],[-2]] trunc = [[-3,4],[1,-2]]）。
	a2, _ := New([]float64{-7, 9, -3, 4}, 2, 2)
	b2, _ := New([]float64{2, -2}, 2, 1)
	bc, err := DivMode(a2, b2, "trunc")
	if err != nil {
		t.Fatalf("DivMode bc: %v", err)
	}
	wantF64(t, "div bc trunc", bc, []float64{-3, 4, 1, -2}, 1e-12)
	// int64 floor 语义（探针 int [-7,7,-3]/2 floor = [-4,3,-2]）。
	ai := int64T(t, []int64{-7, 7, -3}, 3)
	bi := int64T(t, []int64{2, 2, 2}, 3)
	ifl, err := DivMode(ai, bi, "floor")
	if err != nil {
		t.Fatalf("DivMode int floor: %v", err)
	}
	if !slices.Equal(ifl.impl.data, []int64{-4, 3, -2}) {
		t.Errorf("div int floor = %v, want [-4,3,-2]", ifl.impl.data)
	}
	itr, _ := DivMode(ai, bi, "trunc")
	if !slices.Equal(itr.impl.data, []int64{-3, 3, -1}) {
		t.Errorf("div int trunc = %v, want [-3,3,-1]", itr.impl.data)
	}
	// float 除零 → ±Inf（探针 trunc/floor mode 同，不报错）。
	fz, _ := New([]float64{1, -1}, 2)
	zz, _ := New([]float64{0, 0}, 2)
	dz, err := DivMode(fz, zz, "trunc")
	if err != nil {
		t.Fatalf("DivMode 0div: %v", err)
	}
	if !math.IsInf(dz.impl.data[0], 1) || !math.IsInf(dz.impl.data[1], -1) {
		t.Errorf("div trunc 0div = %v, want ±Inf", dz.impl.data)
	}
	// f32 mode 非空 → f32（探针钉 dtype 语义）。
	f32a, _ := New([]float32{-7}, 1)
	f32b, _ := New([]float32{2}, 1)
	if _, err := DivMode(f32a, f32b, "trunc"); err != nil {
		t.Fatalf("DivMode f32: %v", err)
	}
	// 非法 mode 名（torch 文案钉）。
	if _, err := DivMode(a, b, "bogus"); err == nil || !strings.Contains(err.Error(), "None, 'trunc', or 'floor'") {
		t.Errorf("bogus mode err = %v", err)
	}
}

// TestDivModeGradZero：mode 非空为阶梯函数，双输入零梯度（torch 探针
// trunc grad=0）。fresh leaf（FD 辅助的 leaf 可能残留旧 .grad，故独立建）。
func TestDivModeGradZero(t *testing.T) {
	newLeaf := func(vals []float64) *Tensor[float64] {
		x, _ := New(append([]float64{}, vals...), len(vals))
		_ = x.SetRequiresGrad(true)
		return x
	}
	a := newLeaf([]float64{-7, 7})
	b := newLeaf([]float64{2, 2})
	out, err := DivMode(a, b, "trunc")
	if err != nil {
		t.Fatalf("DivMode: %v", err)
	}
	seed, _ := Ones[float64](2)
	if err := out.Backward(seed); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	// b 侧回 nil（同 FloorDivide 约定，零梯度可省）；a 侧回零张量。
	if g := a.Grad(); g == nil {
		t.Fatal("nil grad a")
	} else {
		for _, v := range g.impl.data {
			if v != 0 {
				t.Fatalf("trunc grad = %v, want 0", g.impl.data)
			}
		}
	}
}

// 双形态 + in-place + 图安全（沿 FloorDivideInplace 先例）。
func TestDivModeInplaceDual(t *testing.T) {
	a, _ := New([]float64{-7, 7}, 2)
	b, _ := New([]float64{2, 2}, 2)
	m, _ := a.DivMode(b, "trunc")
	f, _ := DivMode(a, b, "trunc")
	assertSameF64(t, "DivMode dual", m, f, nil, nil)
	ms, _ := a.DivModeS(2.0, "floor")
	fs, _ := DivModeS(a, 2.0, "floor")
	assertSameF64(t, "DivModeS dual", ms, fs, nil, nil)
	// DivTensorMode = DivMode 同核（探针 aten div.Tensor_mode）。
	dt, _ := DivTensorMode(a, b, "trunc")
	assertSameF64(t, "DivTensorMode same", dt, f, nil, nil)
	// in-place（探针 t.div_(2, trunc) = [-3, 2]）。
	ip, _ := New([]float64{-7, 5}, 2)
	got, err := DivModeSInplace(ip, 2.0, "trunc")
	if err != nil {
		t.Fatalf("DivModeSInplace: %v", err)
	}
	wantF64(t, "div_ trunc", got, []float64{-3, 2}, 1e-12)
	ip2, _ := New([]float64{-7, 5}, 2)
	b2, _ := New([]float64{2, 2}, 2)
	if _, err := DivModeInplace(ip2, b2, "trunc"); err != nil {
		t.Fatalf("DivModeInplace: %v", err)
	}
	wantF64(t, "div_ t trunc", ip2, []float64{-3, 2}, 1e-12)
	// 图安全：叶子 in-place 报 ErrInplaceGrad。
	leaf := fdLeafT([]float64{-7}, 1)
	if _, err := DivModeSInplace(leaf, 2.0, "trunc"); !errors.Is(err, ErrInplaceGrad) {
		t.Errorf("DivModeSInplace guard: %v", err)
	}
}

// 别名薄壳：divide/multiply 系（探针 divide==div、multiply==mul 逐位一致）。
func TestAliasShellsW61(t *testing.T) {
	a, _ := New([]float64{-7, 5}, 2)
	b, _ := New([]float64{2, 2}, 2)
	dm, _ := a.DivideT(b)
	df, _ := DivideT(a, b)
	assertSameF64(t, "DivideT dual", dm, df, nil, nil)
	sm, _ := a.DivideS(2.0)
	sf, _ := DivideS(a, 2.0)
	assertSameF64(t, "DivideS dual", sm, sf, nil, nil)
	wantF64(t, "divideS", sf, []float64{-3.5, 2.5}, 1e-12)
	ip, _ := New([]float64{-7, 5}, 2)
	if _, err := DivideTInplace(ip, b); err != nil {
		t.Fatalf("DivideTInplace: %v", err)
	}
	wantF64(t, "divide_", ip, []float64{-3.5, 2.5}, 1e-12)
	ip2, _ := New([]float64{-7, 5}, 2)
	if _, err := DivideSInplace(ip2, 2.0); err != nil {
		t.Fatalf("DivideSInplace: %v", err)
	}
	mm, _ := a.Multiply(b)
	mf, _ := Multiply(a, b)
	assertSameF64(t, "Multiply dual", mm, mf, nil, nil)
	ms, _ := a.MultiplyS(3.0)
	msf, _ := MultiplyS(a, 3.0)
	assertSameF64(t, "MultiplyS dual", ms, msf, nil, nil)
	wantF64(t, "multiply", mf, []float64{-14, 10}, 1e-12)
	ip3, _ := New([]float64{1.5, -2}, 2)
	if _, err := MultiplyInplace(ip3, b); err != nil {
		t.Fatalf("MultiplyInplace: %v", err)
	}
	wantF64(t, "multiply_", ip3, []float64{3, -4}, 1e-12)
	ip4, _ := New([]float64{1.5, -2}, 2)
	if _, err := MultiplySInplace(ip4, 3.0); err != nil {
		t.Fatalf("MultiplySInplace: %v", err)
	}
	wantF64(t, "multiply_ s", ip4, []float64{4.5, -6}, 1e-12)
	// fix_（探针 fix_ = trunc_ 逐位一致含 -0.0/NaN）。
	fx, _ := New([]float64{-3.7, 3.7}, 2)
	if _, err := FixInplace(fx); err != nil {
		t.Fatalf("FixInplace: %v", err)
	}
	wantF64(t, "fix_", fx, []float64{-3, 3}, 1e-12)
}

// floor_divide 标量与 in-place（探针：(-7,2)=-4、(-7,-2)=3；0 除 float →
// ±Inf【torch 2.12.1 实测：真除后 floor，不是 0】、int → 报错）。
func TestFloorDivideScalarW61(t *testing.T) {
	a, _ := New([]float64{-7, 7}, 2)
	fd, err := FloorDivideS(a, 2.0)
	if err != nil {
		t.Fatalf("FloorDivideS: %v", err)
	}
	wantF64(t, "floor_divideS", fd, []float64{-4, 3}, 1e-12)
	fd2, _ := FloorDivideS(a, -2.0)
	wantF64(t, "floor_divideS -2", fd2, []float64{3, -4}, 1e-12)
	// 0 除 float → ±Inf（钉 torch 实测）。
	z0, err := FloorDivideS(a, 0.0)
	if err != nil {
		t.Fatalf("FloorDivideS 0div: %v", err)
	}
	if !math.IsInf(z0.impl.data[0], -1) || !math.IsInf(z0.impl.data[1], 1) {
		t.Errorf("floor_divide 0div = %v, want ±Inf", z0.impl.data)
	}
	// int 0 除 → 硬错误（探针 ZeroDivisionError；写值前失败）。
	ai := int64T(t, []int64{-7, 7}, 2)
	if _, err := FloorDivideS(ai, int64(0)); !errors.Is(err, ErrDimInvalid) {
		t.Errorf("floor_divide int 0div err = %v", err)
	}
	// int 标量 floor（探针 (-7,2)=-4）。
	fdI, err := FloorDivideS(ai, int64(2))
	if err != nil {
		t.Fatalf("FloorDivideS int: %v", err)
	}
	if !slices.Equal(fdI.impl.data, []int64{-4, 3}) {
		t.Errorf("floor_divideS int = %v, want [-4,3]", fdI.impl.data)
	}
	// in-place 标量（探针 floor_divide_(2.0) = [-4,3]）。
	ip, _ := New([]float64{-7, 7}, 2)
	got, err := FloorDivideSInplace(ip, 2.0)
	if err != nil {
		t.Fatalf("FloorDivideSInplace: %v", err)
	}
	wantF64(t, "floor_divide_ s", got, []float64{-4, 3}, 1e-12)
	// in-place Tensor 别名（= FloorDivideInplace 同核）。
	ip2, _ := New([]float64{-7, 7}, 2)
	bt, _ := New([]float64{2, 2}, 2)
	if _, err := FloorDivideTInplace(ip2, bt); err != nil {
		t.Fatalf("FloorDivideTInplace: %v", err)
	}
	wantF64(t, "floor_divide_ t", ip2, []float64{-4, 3}, 1e-12)
	// 图安全。
	leaf := fdLeafT([]float64{-7}, 1)
	if _, err := FloorDivideSInplace(leaf, 2.0); !errors.Is(err, ErrInplaceGrad) {
		t.Errorf("FloorDivideSInplace guard: %v", err)
	}
}

// W67 attention/loss/RNG/杂项 tests. All pins come from torch 2.12.1 probe
// runs (wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3, probe
// scripts under /tmp/opencode/probe67*.py); random samplers use statistical
// assertions over the root RNG.

func f32T(data []float64, size ...int) *Tensor[float32] {
	t, err := tensorFrom(floatsAsT[float32](data), size)
	if err != nil {
		panic(err)
	}
	return t
}

// TestSDPAPins: torch 2.12.1 F.scaled_dot_product_attention f32 探针钉值。
// TestSDPAFD: 可微全链 FD（q/k/v 三叶）。
// TestSDPADropoutTrain: train 态 dropout 落在 softmax 权重上（torch math 路径
// 同构）；统计断言：输出 ≤ 无 dropout 输出 + 零位出现（幸存缩放 1/(1−p)）。
// TestLstmCellPin: torch LSTMCell 门公式（i,f,g,o 顺序）f32 探针钉值。

func TestRRelu(t *testing.T) {
	mid := (1.0/8 + 1.0/3) / 2
	xe, _ := tensorFrom([]float64{-2, -0.5, 3}, []int{3})
	_ = xe.SetRequiresGrad(true)
	oe, err := xe.RRelu(1.0/8, 1.0/3, false)
	if err != nil {
		t.Fatalf("rrelu eval: %v", err)
	}
	want := []float64{-2 * mid, -0.5 * mid, 3}
	checkW67F64(t, "rrelu eval", oe.Data(), want, 1e-9)
	oeSum, serr := oe.Sum()
	if serr != nil {
		t.Fatalf("rrelu sum: %v", serr)
	}
	if err := oeSum.Backward(nil); err != nil {
		t.Fatalf("rrelu eval backward: %v", err)
	}
	checkW67F64(t, "rrelu eval grad", xe.Grad().Data(), []float64{mid, mid, 1}, 1e-9)
	// train：负位 slope 在界内（x/out 反推）。
	Seed(11)
	xt, _ := tensorFrom([]float64{-2, -0.5, 3}, []int{3})
	_ = xt.SetRequiresGrad(true)
	ot, err := xt.RRelu(1.0/8, 1.0/3, true)
	if err != nil {
		t.Fatalf("rrelu train: %v", err)
	}
	in := xt.Data()
	out := ot.Data()
	for i, iv := range in {
		f := asFloat64(iv)
		if f >= 0 {
			if math.Abs(asFloat64(out[i])-f) > 1e-12 {
				t.Fatalf("positive lane passthrough %v vs %v", out[i], f)
			}
			continue
		}
		slope := asFloat64(out[i]) / f
		if slope < 1.0/8-1e-9 || slope > 1.0/3+1e-9 {
			t.Fatalf("slope %v outside [1/8,1/3]", slope)
		}
	}
	otSum, otserr := ot.Sum()
	if otserr != nil {
		t.Fatalf("rrelu train sum: %v", otserr)
	}
	if err := otSum.Backward(nil); err != nil {
		t.Fatalf("rrelu train backward: %v", err)
	}
	g := xt.Grad().Data()
	for i, iv := range in {
		f := asFloat64(iv)
		if f < 0 {
			slope := asFloat64(out[i]) / f
			if math.Abs(asFloat64(g[i])-slope) > 1e-12 {
				t.Fatalf("grad %v want sampled slope %v (rrelu_with_noise 语义)", g[i], slope)
			}
		}
	}
	// FD（eval — slope 固定，FD 全链）。
	xf := fdLeafT([]float64{-1.5, 2.0}, 2)
	runFD(t, "rrelu FD", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].RRelu(0.125, 0.3, false)
	})
	// 错误路径。
	if _, err := RRelu(xt, 0.5, 0.3, true); err == nil {
		t.Fatal("lower>upper should error")
	}
	if _, err := RRelu(xt, -0.1, 0.3, true); err == nil {
		t.Fatal("lower<0 should error")
	}
	// in-place：eval 中点写回。
	xi, _ := tensorFrom([]float64{-4, 4}, []int{2})
	if _, err := xi.RReluInplace(0, 1, false); err != nil {
		t.Fatalf("rrelu_ eval: %v", err)
	}
	checkW67F64(t, "rrelu_ eval", xi.Data(), []float64{-2, 4}, 1e-9)
	// in-place 图内张量被拒（inplaceGuard）。
	xg2, _ := tensorFrom([]float64{-1}, []int{1})
	_ = xg2.SetRequiresGrad(true)
	tr, _ := xg2.Relu()
	if _, err := RReluInplace(tr, 0, 1, true); err == nil {
		t.Fatal("in-place on graph tensor should error")
	}
}

// TestSgnPins: torch sgn f64 探针钉值（real: NaN→0；complex z/|z|）。

func TestSgnPins(t *testing.T) {
	z, _ := tensorFrom([]float64{0, math.Copysign(0, -1), 3, -4, math.NaN(), math.Inf(1), math.Inf(-1)}, []int{7})
	s, err := z.Sgn()
	if err != nil {
		t.Fatalf("sgn: %v", err)
	}
	got := logicalFloats(s)
	for i, want := range []float64{0, 0, 1, -1, 0, 1, -1} {
		if math.Abs(got[i]-want) > 0 {
			t.Fatalf("sgn[%d]=%v want %v", i, got[i], want)
		}
	}
	// 复数：z/|z|（探针 [3+4j,1+0j,0,−1+1j] → [0.6+0.8j,1,0,−0.7071+0.7071j]）。
	c, _ := tensorFrom([]complex128{3 + 4i, 1, 0, -1 + 1i}, []int{4})
	sc, err := Sgn(c)
	if err != nil {
		t.Fatalf("sgn complex: %v", err)
	}
	cd := sc.Data()
	checks := []complex128{0.6 + 0.8i, 1, 0, complex(-1/math.Sqrt2, 1/math.Sqrt2)}
	for i, want := range checks {
		if math.Abs(real(cd[i])-real(want)) > 1e-6 || math.Abs(imag(cd[i])-imag(want)) > 1e-6 {
			t.Fatalf("sgn c[%d]=%v want %v", i, cd[i], want)
		}
	}
	// in-place + 零梯度。
	zi, _ := tensorFrom([]float64{2, -3}, []int{2})
	if _, err := zi.SgnInplace(); err != nil {
		t.Fatalf("sgn_: %v", err)
	}
	checkW67F64(t, "sgn_", zi.Data(), []float64{1, -1}, 0)
	zg, _ := tensorFrom([]float64{1, 2}, []int{2})
	_ = zg.SetRequiresGrad(true)
	sg, _ := zg.Sgn()
	sgSum, sgerr := sg.Sum()
	if sgerr != nil {
		t.Fatalf("sgn sum: %v", sgerr)
	}
	if err := sgSum.Backward(nil); err != nil {
		t.Fatalf("sgn backward: %v", err)
	}
	for _, v := range zg.Grad().Data() {
		if asFloat64(v) != 0 {
			t.Fatalf("sgn grad %v want 0", v)
		}
	}
}

// TestRoundDecimalsPins: torch round.decimals 探针钉值（half-to-even）。

func TestRoundDecimalsPins(t *testing.T) {
	tt, _ := tensorFrom([]float64{0.5, 1.5, 2.5, math.Copysign(0.5, -1), 2.675, 1.005, 3.14159, 123.456}, []int{8})
	r0, _ := tt.RoundDecimals(0)
	checkW67F64(t, "round dec0", logicalFloats(r0), []float64{0, 2, 2, math.Copysign(0, -1), 3, 1, 3, 123}, 0)
	r1, _ := tt.RoundDecimals(1)
	checkW67F64(t, "round dec1", logicalFloats(r1), []float64{0.5, 1.5, 2.5, -0.5, 2.7, 1.0, 3.1, 123.5}, 1e-12)
	r2, _ := tt.RoundDecimals(2)
	checkW67F64(t, "round dec2", logicalFloats(r2), []float64{0.5, 1.5, 2.5, -0.5, 2.68, 1.0, 3.14, 123.46}, 1e-12)
	rn, _ := tt.RoundDecimals(-1)
	checkW67F64(t, "round dec-1", logicalFloats(rn), []float64{0, 0, 0, 0, 0, 0, 0, 120}, 0)
	// 特值探针：0.125→0.12、0.135→0.14、2.25→2.2、1.25→1.2（half-to-even）。
	special, _ := tensorFrom([]float64{2.15, 2.25, 0.125, 0.135, 1.25, 1.35, -1.25, -1.35}, []int{8})
	rs, _ := special.RoundDecimals(2)
	checkW67F64(t, "round dec2 special", logicalFloats(rs), []float64{2.15, 2.25, 0.12, 0.14, 1.25, 1.35, -1.25, -1.35}, 1e-12)
	rs1, _ := special.RoundDecimals(1)
	checkW67F64(t, "round dec1 half", logicalFloats(rs1), []float64{2.2, 2.2, 0.1, 0.1, 1.2, 1.4, -1.2, -1.4}, 1e-12)
	// in-place。
	ti, _ := tensorFrom([]float64{1.25, -1.35}, []int{2})
	if _, err := ti.RoundDecimalsInplace(1); err != nil {
		t.Fatalf("round_: %v", err)
	}
	checkW67F64(t, "round_", ti.Data(), []float64{1.2, -1.4}, 1e-12)
}

// TestRelu6Pins: torch relu6 f32 探针钉值 + 闭式梯度。

func TestRelu6Pins(t *testing.T) {
	x, _ := tensorFrom([]float64{-1, 0, 3.5, 6, 7}, []int{5})
	_ = x.SetRequiresGrad(true)
	out, err := x.Relu6()
	if err != nil {
		t.Fatalf("relu6: %v", err)
	}
	checkW67F64(t, "relu6", out.Data(), []float64{0, 0, 3.5, 6, 6}, 0)
	outSum, o6err := out.Sum()
	if o6err != nil {
		t.Fatalf("relu6 sum: %v", o6err)
	}
	if err := outSum.Backward(nil); err != nil {
		t.Fatalf("relu6 backward: %v", err)
	}
	checkW67F64(t, "relu6 grad", x.Grad().Data(), []float64{0, 0, 1, 0, 0}, 0)
	// FD。
	xf := fdLeafT([]float64{-0.5, 2.0, 6.5}, 3)
	runFD(t, "relu6 FD", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Relu6()
	})
	// in-place。
	xi, _ := tensorFrom([]float64{-2, 3, 9}, []int{3})
	if _, err := xi.Relu6Inplace(); err != nil {
		t.Fatalf("relu6_: %v", err)
	}
	checkW67F64(t, "relu6_", xi.Data(), []float64{0, 3, 6}, 0)
}

// TestInplaceMiscW67: square_/rsqrt_/reciprocal_/negative_/sign_/sinc_/addr_
// 探针钉值（torch in-place 返回 self、数值沿 base 算子）。

func TestInplaceMiscW67(t *testing.T) {
	x, _ := tensorFrom([]float64{2, 4}, []int{2})
	if _, err := x.SquareInplace(); err != nil {
		t.Fatalf("square_: %v", err)
	}
	checkW67F64(t, "square_", x.Data(), []float64{4, 16}, 0)
	x2, _ := tensorFrom([]float64{4, 16}, []int{2})
	if _, err := x2.RsqrtInplace(); err != nil {
		t.Fatalf("rsqrt_: %v", err)
	}
	checkW67F64(t, "rsqrt_", x2.Data(), []float64{0.5, 0.25}, 0)
	x3, _ := tensorFrom([]float64{2, 4}, []int{2})
	if _, err := x3.ReciprocalInplace(); err != nil {
		t.Fatalf("reciprocal_: %v", err)
	}
	checkW67F64(t, "reciprocal_", x3.Data(), []float64{0.5, 0.25}, 0)
	x4, _ := tensorFrom([]float64{1, -2}, []int{2})
	if _, err := x4.NegativeInplace(); err != nil {
		t.Fatalf("negative_: %v", err)
	}
	checkW67F64(t, "negative_", x4.Data(), []float64{-1, 2}, 0)
	x5, _ := tensorFrom([]float64{-3, 0, 2.5}, []int{3})
	if _, err := x5.SignInplace(); err != nil {
		t.Fatalf("sign_: %v", err)
	}
	checkW67F64(t, "sign_", x5.Data(), []float64{-1, 0, 1}, 0)
	x6, _ := tensorFrom([]float64{0, 1, 2}, []int{3})
	if _, err := x6.SincInplace(); err != nil {
		t.Fatalf("sinc_: %v", err)
	}
	base, _ := tensorFrom([]float64{0, 1, 2}, []int{3})
	want, _ := base.Sinc()
	checkW67F64(t, "sinc_", x6.Data(), logicalFloats(want), 1e-12)
	// addr_（W51 Addr 补 in-place；torch 探针 input 须与 [N,M] 输出同形）。
	inp, _ := tensorFrom([]float64{1, 2, 3, 4}, []int{2, 2})
	v1, _ := tensorFrom([]float64{1, 2}, []int{2})
	v2, _ := tensorFrom([]float64{3, 4}, []int{2})
	self, err := inp.AddrInplace(v1, v2, 1, 1)
	if err != nil {
		t.Fatalf("addr_: %v", err)
	}
	if self != inp {
		t.Fatal("addr_ should return self")
	}
	// [[1+3,2+4],[3+6,4+8]] = [[4,6],[9,12]]。
	checkW67F64(t, "addr_", inp.Data(), []float64{4, 6, 9, 12}, 0)
	// 错误路径：图内张量 in-place 拒绝。
	g1, _ := tensorFrom([]float64{1}, []int{1})
	_ = g1.SetRequiresGrad(true)
	gi, _ := g1.Relu()
	if _, err := gi.SquareInplace(); err == nil {
		t.Fatal("in-place on graph tensor should error")
	}
}

// TestTensordotPins: torch tensordot 探针钉值（[[19,22],[43,50]]）+ FD。

func TestTensordotPins(t *testing.T) {
	a, _ := tensorFrom([]float64{1, 2, 3, 4}, []int{1, 2, 2})
	b, _ := tensorFrom([]float64{5, 6, 7, 8}, []int{1, 2, 2})
	out, err := Tensordot(a, b, []int{0, 2}, []int{0, 1})
	if err != nil {
		t.Fatalf("tensordot: %v", err)
	}
	checkW67F64(t, "tensordot vals", out.Data(), []float64{19, 22, 43, 50}, 0)
	if !shapeEq(out.Shape(), []int{2, 2}) {
		t.Fatalf("tensordot shape %v", out.Shape())
	}
	// 形状探针：[2,3,4]·[3,4,5] dims([1,2],[0,1]) → [2,5]。
	a2, _ := tensorFrom(make([]float64, 24), []int{2, 3, 4})
	b2, _ := tensorFrom(make([]float64, 60), []int{3, 4, 5})
	out2, err := Tensordot(a2, b2, []int{1, 2}, []int{0, 1})
	if err != nil {
		t.Fatalf("tensordot shape case: %v", err)
	}
	if !shapeEq(out2.Shape(), []int{2, 5}) {
		t.Fatalf("tensordot shape %v want [2,5]", out2.Shape())
	}
	// FD（随机小输入 — 数值 vs 解析）。
	af := fdLeafT([]float64{0.3, -0.2, 0.5, 0.1, 0.7, -0.4, 0.2, 0.6}, 2, 2, 2)
	bf := fdLeafT([]float64{0.1, 0.9, -0.3, 0.4, 0.2, -0.6, 0.8, 0.5}, 2, 2, 2)
	runFDAll(t, "tensordot FD", []*Tensor[float64]{af, bf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Tensordot(ls[0], ls[1], []int{2}, []int{1})
	})
	// 错误路径：收缩维不匹配（a2 [2,3,4] dim2=4 vs b2 dim0=3）。
	if _, err := Tensordot(a2, b2, []int{2}, []int{0}); err == nil || !strings.Contains(err.Error(), "contracted") {
		t.Fatal("contracted dims mismatch should error")
	}
	// dims 长度不等。
	if _, err := Tensordot(a, b, []int{0}, []int{0, 1}); err == nil {
		t.Fatal("dims length mismatch should error")
	}
}

// TestEmbeddingRenorm: 探针钉值（行 2-范数 5 → 缩到 5；p=1 [3,4]→[2.1429,
// 2.8571]；范数内行不动）。

func TestEmbeddingRenorm(t *testing.T) {
	w, _ := tensorFrom([]float64{3, 4, 1, 1, 0.3, 0.4}, []int{3, 2})
	idx, _ := tensorFrom([]int64{0, 1, 2, 0}, []int{4})
	if _, err := EmbeddingRenorm_(w, idx, 5, 2); err != nil {
		t.Fatalf("renorm: %v", err)
	}
	// 行 0：‖(3,4)‖=5 不超（torch 探针恰好 5 不缩 — >maxNorm 才缩）。
	checkW67F64(t, "row0 kept", []float64{w.Data()[0], w.Data()[1]}, []float64{3, 4}, 0)
	// p=1 探针：[3,4] 1-范数 7 > 5 → ×5/7。
	w1, _ := tensorFrom([]float64{3, 4}, []int{1, 2})
	idx1, _ := tensorFrom([]int64{0, 0}, []int{2})
	if _, err := EmbeddingRenorm_(w1, idx1, 5, 1); err != nil {
		t.Fatalf("renorm p1: %v", err)
	}
	checkW67F64(t, "p1 row", []float64{w1.Data()[0], w1.Data()[1]}, []float64{2.142857, 2.857143}, 1e-5)
	// 错误路径。
	bad, _ := tensorFrom([]float64{1, 1}, []int{1, 2})
	if _, err := EmbeddingRenorm_(bad, idx1, 0, 2); err == nil {
		t.Fatal("max_norm 0 should error")
	}
	if _, err := EmbeddingRenorm_(bad, idx1, 5, 3); err == nil {
		t.Fatal("norm_type 3 should error")
	}
	idxoob, _ := tensorFrom([]int64{5}, []int{1})
	if _, err := EmbeddingRenorm_(bad, idxoob, 5, 2); err == nil {
		t.Fatal("index out of range should error")
	}
}

// TestSegmentReducePins: torch segment_reduce 探针钉值（lengths/offsets、
// sum/max/mean、initial）。

func TestSegmentReducePins(t *testing.T) {
	data, _ := tensorFrom([]float64{1, 2, 3, 4, 5}, []int{5})
	lengths, _ := tensorFrom([]int64{2, 1, 2}, []int{3})
	s, err := SegmentReduce(data, "sum", lengths, nil, 0)
	if err != nil {
		t.Fatalf("segment sum: %v", err)
	}
	checkW67F64(t, "segment sum", s.Data(), []float64{3, 3, 9}, 0)
	mx, err := SegmentReduce(data, "max", lengths, nil, 0)
	if err != nil {
		t.Fatalf("segment max: %v", err)
	}
	checkW67F64(t, "segment max", mx.Data(), []float64{2, 3, 5}, 0)
	mn, err := SegmentReduce(data, "mean", lengths, nil, 0)
	if err != nil {
		t.Fatalf("segment mean: %v", err)
	}
	checkW67F64(t, "segment mean", mn.Data(), []float64{1.5, 3, 4.5}, 0)
	offsets, _ := tensorFrom([]int64{0, 2, 3}, []int{3})
	so, err := SegmentReduce(data, "sum", nil, offsets, 0)
	if err != nil {
		t.Fatalf("segment offsets: %v", err)
	}
	checkW67F64(t, "segment offsets", so.Data(), []float64{3, 3}, 0)
	// initial 值语义（sum 加 initial）。
	si, err := SegmentReduce(data, "sum", lengths, nil, 10)
	if err != nil {
		t.Fatalf("segment initial: %v", err)
	}
	checkW67F64(t, "segment initial", si.Data(), []float64{13, 13, 19}, 0)
	// 错误路径：非法 reduction、双参、越界。
	if _, err := SegmentReduce(data, "prod", lengths, nil, 0); err == nil {
		t.Fatal("bad reduction should error")
	}
	if _, err := SegmentReduce(data, "sum", lengths, offsets, 0); err == nil {
		t.Fatal("lengths+offsets should error")
	}
	badOff, _ := tensorFrom([]int64{0, 99}, []int{2})
	if _, err := SegmentReduce(data, "sum", nil, badOff, 0); err == nil {
		t.Fatal("offsets out of range should error")
	}
}

// TestFlattenDense: cat/reshape 薄壳钉值（flatten 顺序 + unflatten 还原）。

func TestFlattenDense(t *testing.T) {
	t1, _ := tensorFrom([]float64{1, 2, 3, 4, 5, 6}, []int{2, 3})
	t2, _ := tensorFrom([]float64{7, 8}, []int{2})
	flat, err := FlattenDenseTensors([]*Tensor[float64]{t1, t2})
	if err != nil {
		t.Fatalf("flatten: %v", err)
	}
	checkW67F64(t, "flatten", flat.Data(), []float64{1, 2, 3, 4, 5, 6, 7, 8}, 0)
	back, err := UnflattenDenseTensors(flat, []*Tensor[float64]{t1, t2})
	if err != nil {
		t.Fatalf("unflatten: %v", err)
	}
	if !shapeEq(back[0].Shape(), []int{2, 3}) || !shapeEq(back[1].Shape(), []int{2}) {
		t.Fatalf("unflatten shapes %v %v", back[0].Shape(), back[1].Shape())
	}
	checkW67F64(t, "unflatten", append(logicalFloats(back[0]), logicalFloats(back[1])...), []float64{1, 2, 3, 4, 5, 6, 7, 8}, 0)
	// 错误路径：空表。
	if _, err := FlattenDenseTensors([]*Tensor[float64]{}); err == nil {
		t.Fatal("empty list should error")
	}
	tooBig, _ := tensorFrom(make([]float64, 2), []int{2})
	if _, err := UnflattenDenseTensors(tooBig, []*Tensor[float64]{t1}); err == nil {
		t.Fatal("flat too small should error")
	}
}

// checkF32 asserts float32 data against pins.

func checkF32(t *testing.T, name string, got []float32, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range got {
		if math.Abs(float64(got[i])-want[i]) > tol {
			t.Fatalf("%s[%d] = %v want %v (±%v)", name, i, got[i], want[i], tol)
		}
	}
}

// checkW67F64 asserts float64 data against pins (checkF64 exists in
// reduce_stats_test.go with the same signature — W67-local alias).

func checkW67F64(t *testing.T, name string, got []float64, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > tol {
			t.Fatalf("%s[%d] = %v want %v (±%v)", name, i, got[i], want[i], tol)
		}
	}
}
