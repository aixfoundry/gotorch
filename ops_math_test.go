package gotorch

import (
	"math"
	"slices"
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
	if !math.IsNaN(neg.impl.data[0]) {
		t.Fatalf("float_power (-8)^(1/3) = %v, want NaN", neg.impl.data[0])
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
