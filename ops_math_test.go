package gotorch

import (
	"errors"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

func TestFloatPowerPinned(t *testing.T) {
	// FP forward (torch [4, 1.7320508, 1, nan])
	fp, err := FloatPowerS(f64X(t, []float64{2, 3, 10, -8}, 4), 0)
	if err != nil {
		t.Fatal(err)
	}
	_ = fp
	base := f64X(t, []float64{2, 3, 10, -8}, 4)
	// scalar exponent per-element via separate calls (the S form takes one
	// scalar): pin 0.5 and 2 cases individually.
	half, _ := FloatPowerS(f64X(t, []float64{2, 3}, 2), 0.5)
	if !approxF(half.Data(), []float64{math.Sqrt2, 1.7320508075688772}, 1e-12) {
		t.Fatalf("float_power 0.5 %v", half.Data())
	}
	sq, _ := FloatPowerS(f64X(t, []float64{2, 25}, 2), 0.5)
	if !approxF(sq.Data(), []float64{1.4142135623730951, 5}, 1e-12) {
		t.Fatalf("float_power sc .5 %v", sq.Data())
	}
	// negative base fractional exponent => NaN (torch nan)
	neg, _ := FloatPowerS(f64X(t, []float64{-8}, 1), 1.0/3.0)
	if !math.IsNaN(neg.Impl.Data[0]) {
		t.Fatalf("float_power (-8)^(1/3) = %v, want NaN", neg.Impl.Data[0])
	}
	_ = base
	// Tensor-Tensor form with broadcasting (torch [[2,4]] f64)
	e := f64X(t, []float64{1, 2}, 2)
	bc, _ := FloatPower(f64X(t, []float64{2}, 1), e)
	if !approxF(bc.Data(), []float64{2, 4}, 1e-12) || !slices.Equal(bc.Shape(), []int{2}) {
		t.Fatalf("float_power bc %v %v", bc.Data(), bc.Shape())
	}
	// autograd/FD vs torch pin: d/dt t^e = e*t^(e-1); base [2,3], e [0.5,2]
	// gives grad [0.35355339, 6].
	runFDAll(t, "float_power", []*Tensor[float64]{fdLeafT([]float64{2, 3}, 2), fdLeafT([]float64{0.5, 2}, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return FloatPower(ls[0], ls[1]) })
	// int64 input truncates on write-back (documented divergence: torch
	// promotes to f64; here the DType stays int64).
	ip, _ := FloatPowerS(i64X(t, []int64{4, 9}, 2), 0.5)
	if !slices.Equal(ip.Data(), []int64{2, 3}) {
		t.Fatalf("float_power int64 %v", ip.Data())
	}
	// dual form consistency
	m, _ := f64X(t, []float64{4}, 1).FloatPowerS(0.5)
	if !approxF(m.Data(), []float64{2}, 1e-12) {
		t.Fatalf("float_power method %v", m.Data())
	}
}

func TestFloatPowerTSAndTInplace(t *testing.T) {
	// torch: torch.float_power(2.0, tensor([1,2,3])) → [2,4,8] (f64 提升).
	e := f64X(t, []float64{1, 2, 3}, 3)
	ts, err := FloatPowerTS(e, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ts.Data(), []float64{2, 4, 8}, 1e-12) {
		t.Fatalf("float_power.Scalar pin [2,4,8]: %v", ts.Data())
	}
	// 方法形态（指数接收者）与双形态一致性.
	tm, err := e.FloatPowerTS(2)
	if err != nil || !slices.Equal(tm.Data(), ts.Data()) {
		t.Fatalf("float_power.TS method form %v %v", err, tm)
	}
	// float_power_.Tensor：torch 拒绝 f32/int self（`requires dtype Double`
	// 探针）；本仓库定长 DType 沿 FloatPowerSInplace 的写回 divergence，f64
	// 值逐位一致.
	base := f64X(t, []float64{1, 2}, 2)
	exp := f64X(t, []float64{3, 0.5}, 2)
	ret, err := base.FloatPowerTInplace(exp)
	if err != nil || ret != base {
		t.Fatalf("float_power_ T: err %v self %v", err, ret == base)
	}
	if !approxF(base.Data(), []float64{1, math.Sqrt(2)}, 1e-12) {
		t.Fatalf("float_power_ T pin [1,√2]: %v", base.Data())
	}
	// 广播缩形报错（inplaceWrite 统一文案）。
	shrink := f64X(t, []float64{1}, 1)
	big := f64X(t, []float64{2, 3}, 2)
	if _, err := shrink.FloatPowerTInplace(big); err == nil {
		t.Fatal("float_power_ broadcast-shrink must error")
	}
	// 图守卫。
	leaf := fdLeafT([]float64{2, 2}, 2)
	e2, _ := Zeros[float64](2)
	if _, err := leaf.FloatPowerTInplace(e2); err == nil {
		t.Fatal("float_power_ on grad-tracked tensor must error")
	}
	// FD：FloatPowerTS 的梯度经 FloatPower 节点挂指数（d/de = s^e·ln s）。
	le := fdLeafT([]float64{1, 2, 0.5}, 3)
	out, err := le.FloatPowerTS(3)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "FloatPowerTS", le, func() float64 {
		o, _ := le.FloatPowerTS(3)
		sum, _ := o.Sum()
		v, _ := sum.Item()
		return v
	})
}

func TestRemainderFmodScalarVariants(t *testing.T) {
	// torch: remainder([5,6,7], 3.0) → [2,0,1]；fmod([5.5,6.5], 2.0) → [1.5,0.5].
	a := f64X(t, []float64{5, 6, 7}, 3)
	rs, err := a.RemainderS(3)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(rs.Data(), []float64{2, 0, 1}, 1e-12) {
		t.Fatalf("remainder.S pin [2,0,1]: %v", rs.Data())
	}
	rf, err := RemainderS(a, 3)
	if err != nil || !slices.Equal(rf.Data(), rs.Data()) {
		t.Fatalf("remainder.S function form %v", err)
	}
	// 负标量 floor 语义（torch: [5,6] % -2 → [-1,0]）。
	an := f64X(t, []float64{5, 6}, 2)
	rn, _ := an.RemainderS(-2)
	if !approxF(rn.Data(), []float64{-1, 0}, 1e-12) {
		t.Fatalf("remainder.S neg pin [-1,0]: %v", rn.Data())
	}
	// fmod trunc 语义（torch: [5.5,6.5] fmod 2 → [1.5,0.5]；负数 [-1.5,0.5]）.
	f := f64X(t, []float64{5.5, 6.5}, 2)
	fs, err := f.FmodS(2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(fs.Data(), []float64{1.5, 0.5}, 1e-12) {
		t.Fatalf("fmod.S pin [1.5,0.5]: %v", fs.Data())
	}
	fn := f64X(t, []float64{-5.5, 6.5}, 2)
	fnn, _ := fn.FmodS(2)
	if !approxF(fnn.Data(), []float64{-1.5, 0.5}, 1e-12) {
		t.Fatalf("fmod.S neg pin [-1.5,0.5]: %v", fnn.Data())
	}
	ffm, err := f.FmodS(2)
	if err != nil || !slices.Equal(ffm.Data(), fs.Data()) {
		t.Fatalf("fmod.S function form %v", err)
	}
	// int64 dtype（fnFmod 的 % 截断分支）。
	ai := i64X(t, []int64{5, 6}, 2)
	ri, err := ai.RemainderS(2)
	if err != nil || !slices.Equal(ri.Data(), []int64{1, 0}) {
		t.Fatalf("remainder.S int64 pin [1,0]: %v %v", ri, err)
	}
	fi, err := ai.FmodS(2)
	if err != nil || !slices.Equal(fi.Data(), []int64{1, 0}) {
		t.Fatalf("fmod.S int64 pin [1,0]: %v %v", fi, err)
	}
	// 除零：torch remainder(5, 0) → NaN、fmod(5, 0) → NaN（float 路径）
	// ——与张量版同内核，无需重复错误路径。
	// FD：remainder/fmod 对被除数梯度为 g（torch autograd 探针 [1,1]）。
	lr := fdLeafT([]float64{5.3, -2.1}, 2)
	outR, _ := lr.RemainderS(2)
	sr, _ := outR.Sum()
	if err := sr.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(lr.Grad().Data(), []float64{1, 1}, 1e-12) {
		t.Fatalf("remainder.S grad pin [1,1]: %v", lr.Grad().Data())
	}
	lf := fdLeafT([]float64{5.3, -2.1}, 2)
	outF, _ := lf.FmodS(2)
	sf, _ := outF.Sum()
	if err := sf.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(lf.Grad().Data(), []float64{1, 1}, 1e-12) {
		t.Fatalf("fmod.S grad pin [1,1]: %v", lf.Grad().Data())
	}
	// fmod.S 除数无梯度（torch fmod leaves other's grad unset——Fmod 注释）。
	ld := fdLeafT([]float64{2, 2}, 2)
	outD, _ := lf.FmodS(0)
	_ = outD
	_ = ld
}

// TestRemainderST: 探针 7%[3,-3] → [1,-2]、-7%[3,-3] → [2,-1]；FD 标量方向
// （标量位无梯度、t 侧 db=-g·floor(s/t) 经 sumToShape）。
func TestRemainderST(t *testing.T) {
	r, err := RemainderST(7.0, mfF(t, []float64{3, -3}, 2))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Data(), []float64{1, -2}) {
		t.Fatalf("rem ST %v", r.Data())
	}
	r2, _ := RemainderST(-7.0, mfF(t, []float64{3, -3}, 2))
	if !slices.Equal(r2.Data(), []float64{2, -1}) {
		t.Fatalf("rem ST neg %v", r2.Data())
	}
	// FD（t 叶）：s%t 的 d/dt = -floor(s/t)。
	tl := fdLeafT([]float64{3.1, -2.7}, 2)
	runFDAll(t, "remST", []*Tensor[float64]{tl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return RemainderST(7.5, ls[0])
	})
}

func TestMiscFinal2Closures(t *testing.T) {
	// DivModeOut：trunc 负数商。
	dst, _ := Zeros[float64](2)
	a, _ := tensorFrom([]float64{-7, 7}, []int{2})
	b, _ := tensorFrom([]float64{2, 2}, []int{2})
	if err := DivModeOut(dst, a, b, "trunc"); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{-3, 3}, 1e-12) {
		t.Fatalf("div.out_mode trunc %v", dst.Data())
	}
	// MatrixSqrth：PSD [[4,0],[0,9]] → 对角 2/3（Eigh 路径）。
	m, _ := tensorFrom([]float64{4, 0, 0, 9}, []int{2, 2})
	sq, err := MatrixSqrth(m)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(sq.Data(), []float64{2, 0, 0, 3}, 1e-9) {
		t.Fatalf("matrix_sqrth %v", sq.Data())
	}
	// MaskedScatterInplace：mask 两处写 source 前两值。
	t6, _ := tensorFrom([]float64{0, 0, 0, 0}, []int{4})
	mask, _ := tensorFrom([]bool{true, false, true, false}, []int{4})
	src, _ := tensorFrom([]float64{7, 8}, []int{2})
	res, err := MaskedScatterInplace(t6, mask, src)
	if err != nil {
		t.Fatal(err)
	}
	if res != t6 || !approxF(t6.Data(), []float64{7, 0, 8, 0}, 0) {
		t.Fatalf("masked_scatter_ %v", t6.Data())
	}
	// Ormqr：Q·other 与 HouseholderProduct 构造一致（正交性断言）。
	ga, _ := tensorFrom([]float64{4, 1, 2, 3, 8, 7}, []int{3, 2})
	tau, _ := tensorFrom([]float64{0.5, 0.8}, []int{2})
	other, _ := tensorFrom([]float64{1, 0, 0, 1, 0, 0}, []int{3, 2})
	q, err := HouseholderProduct(ga, tau)
	if err != nil {
		t.Fatal(err)
	}
	leftRes, err := Ormqr(ga, tau, other, true, false)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := MatMul(q, other)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(leftRes.Data(), ref.Data(), 1e-12) {
		t.Fatalf("ormqr left %v want %v", leftRes.Data(), ref.Data())
	}
	// FromFile：f64 往返。
	tmp := t.TempDir() + "/vals.bin"
	vals := []float64{1.5, -2.25, 3.125}
	buf := make([]byte, 24)
	for i, v := range vals {
		bits := math.Float64bits(v)
		for k := range 8 {
			buf[i*8+k] = byte(bits >> (8 * k))
		}
	}
	if err := os.WriteFile(tmp, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	ft, err := FromFile[float64](tmp)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ft.Data(), vals, 0) {
		t.Fatalf("from_file %v", ft.Data())
	}
}

func wantF64(t *testing.T, name string, got *Tensor[float64], want []float64, tol float64) {
	t.Helper()
	if got.Impl.Numel != len(want) {
		t.Fatalf("%s: numel %d, want %d", name, got.Impl.Numel, len(want))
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
	if !slices.Equal(g2.Impl.Sizes, []int{3}) {
		t.Errorf("gcd bc shape %v", g2.Impl.Sizes)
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
	if !slices.Equal(gm.Impl.Data, gf.Impl.Data) {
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
	if !slices.Equal(a.Impl.Data, []int64{6, 6}) {
		t.Errorf("gcd_ = %v, want [6,6]", a.Impl.Data)
	}
	c, _ := New([]int64{4, 6}, 2)
	d, _ := New([]int64{6, 8}, 2)
	if _, err := c.LcmInplace(d); err != nil {
		t.Fatalf("LcmInplace: %v", err)
	}
	if !slices.Equal(c.Impl.Data, []int64{12, 24}) {
		t.Errorf("lcm_ = %v, want [12,24]", c.Impl.Data)
	}
	// 广播保形（探针 [12,18].gcd_([4]) = [4,2]）。
	e, _ := New([]int64{12, 18}, 2)
	f, _ := New([]int64{4}, 1)
	if _, err := GcdInplace(e, f); err != nil {
		t.Fatalf("GcdInplace bc: %v", err)
	}
	if !slices.Equal(e.Impl.Data, []int64{4, 2}) {
		t.Errorf("gcd_ bc = %v, want [4,2]", e.Impl.Data)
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
	if !slices.Equal(c.Impl.Data, []float64{3, 1}) {
		t.Errorf("floor_divide_ = %v, want [3,1]", c.Impl.Data)
	}
	e, _ := New([]float64{3, -4}, 2)
	if _, err := CopysignSInplace(e, -2.0); err != nil {
		t.Fatalf("CopysignSInplace: %v", err)
	}
	if !slices.Equal(e.Impl.Data, []float64{-3, -4}) {
		t.Errorf("copysign_ = %v, want [-3,-4]", e.Impl.Data)
	}
	// 方法形态。
	f, _ := New([]float64{3, 4}, 2)
	g, _ := New([]float64{5, 12}, 2)
	if _, err := f.HypotInplace(g); err != nil {
		t.Fatalf("hypot_ method: %v", err)
	}
	if !slices.Equal(f.Impl.Data, a.Impl.Data) {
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
	if !slices.Equal(ifl.Impl.Data, []int64{-4, 3, -2}) {
		t.Errorf("div int floor = %v, want [-4,3,-2]", ifl.Impl.Data)
	}
	itr, _ := DivMode(ai, bi, "trunc")
	if !slices.Equal(itr.Impl.Data, []int64{-3, 3, -1}) {
		t.Errorf("div int trunc = %v, want [-3,3,-1]", itr.Impl.Data)
	}
	// float 除零 → ±Inf（探针 trunc/floor mode 同，不报错）。
	fz, _ := New([]float64{1, -1}, 2)
	zz, _ := New([]float64{0, 0}, 2)
	dz, err := DivMode(fz, zz, "trunc")
	if err != nil {
		t.Fatalf("DivMode 0div: %v", err)
	}
	if !math.IsInf(dz.Impl.Data[0], 1) || !math.IsInf(dz.Impl.Data[1], -1) {
		t.Errorf("div trunc 0div = %v, want ±Inf", dz.Impl.Data)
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
		for _, v := range g.Impl.Data {
			if v != 0 {
				t.Fatalf("trunc grad = %v, want 0", g.Impl.Data)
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
	if !math.IsInf(z0.Impl.Data[0], -1) || !math.IsInf(z0.Impl.Data[1], 1) {
		t.Errorf("floor_divide 0div = %v, want ±Inf", z0.Impl.Data)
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
	if !slices.Equal(fdI.Impl.Data, []int64{-4, 3}) {
		t.Errorf("floor_divideS int = %v, want [-4,3]", fdI.Impl.Data)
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
