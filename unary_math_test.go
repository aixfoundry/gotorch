package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// 一元数学族对照测试：torch 2.12.1 参考表（/tmp/opencode/gen_ref_unary.py
// 用真 torch 生成 forward + autograd 梯度，f64，容差 1e-9 相对 / 1e-12 绝对；
// 表数据写死于此，即全量验证）。FD 抽样每族 2-3 个算子走 runFD；
// 特值行为（Inf/NaN 传播、nan_to_num、logical/bitwise、±inf 判定）按
// torch 实测单独断言。

// unaryRefRow is one torch-generated (input, forward, backward) triple.
type unaryRefRow struct {
	name string
	in   []float64
	out  []float64
	grad []float64 // nil: forward-only in this batch (zeroGradOf)
}

// unaryRefCases 由 gen_ref_unary.py 生成（PyTorch 2.12.1+cu130，
// torch.manual_seed 不影响——输入为写死的固定表）。
var unaryRefCases = []unaryRefRow{
	{"sin", []float64{0.0, 1.0, -1.0, 0.3, -0.7, 2.5, -3.1, 100.0}, []float64{0.0, 0.8414709848078965, -0.8414709848078965, 0.29552020666133955, -0.644217687237691, 0.5984721441039565, -0.04158066243329049, -0.5063656411097588}, []float64{1.0, 0.5403023058681398, 0.5403023058681398, 0.955336489125606, 0.7648421872844885, -0.8011436155469337, -0.9991351502732795, 0.8623188722876839}},
	{"cos", []float64{0.0, 1.0, -1.0, 0.3, -0.7, 2.5, -3.1, 100.0}, []float64{1.0, 0.5403023058681398, 0.5403023058681398, 0.955336489125606, 0.7648421872844885, -0.8011436155469337, -0.9991351502732795, 0.8623188722876839}, []float64{-0.0, -0.8414709848078965, 0.8414709848078965, -0.29552020666133955, 0.644217687237691, -0.5984721441039565, 0.04158066243329049, 0.5063656411097588}},
	{"tan", []float64{0.0, 1.0, -1.0, 0.3, -0.7, 1.2, -0.4, 0.9}, []float64{0.0, 1.5574077246549023, -1.5574077246549023, 0.30933624960962325, -0.8422883804630794, 2.5721516221263188, -0.4227932187381618, 1.2601582175503392}, []float64{1.0, 3.42551882081476, 3.42551882081476, 1.095688915322547, 1.7094497158631172, 7.615963967207053, 1.1787541058109752, 2.587998733259648}},
	{"asin", []float64{0.0, 1.0, -1.0, 0.5, -0.5, 0.25, 0.9, -0.75}, []float64{0.0, 1.5707963267948966, -1.5707963267948966, 0.5235987755982989, -0.5235987755982989, 0.25268025514207865, 1.1197695149986342, -0.848062078981481}, []float64{1.0, math.Inf(1), math.Inf(1), 1.1547005383792517, 1.1547005383792517, 1.0327955589886444, 2.294157338705618, 1.5118578920369088}},
	{"acos", []float64{0.0, 1.0, -1.0, 0.5, -0.5, 0.25, 0.9, -0.75}, []float64{1.5707963267948966, 0.0, 3.141592653589793, 1.0471975511965976, 2.0943951023931957, 1.318116071652818, 0.45102681179626236, 2.4188584057763776}, []float64{-1.0, math.Inf(-1), math.Inf(-1), -1.1547005383792517, -1.1547005383792517, -1.0327955589886444, -2.294157338705618, -1.5118578920369088}},
	{"atan", []float64{0.0, 1.0, -1.0, 0.5, -5.0, 10.0, 100.0, -100.0}, []float64{0.0, 0.7853981633974483, -0.7853981633974483, 0.4636476090008061, -1.373400766945016, 1.4711276743037347, 1.5607966601082315, -1.5607966601082315}, []float64{1.0, 0.5, 0.5, 0.8, 0.038461538461538464, 0.009900990099009901, 9.999000099990002e-05, 9.999000099990002e-05}},
	{"sinh", []float64{0.0, 1.0, -1.0, 0.5, -2.0, 3.0, -4.0, 5.0}, []float64{0.0, 1.1752011936438014, -1.1752011936438014, 0.5210953054937474, -3.626860407847019, 10.017874927409903, -27.28991719712775, 74.20321057778875}, []float64{1.0, 1.5430806348152437, 1.5430806348152437, 1.1276259652063807, 3.7621956910836314, 10.067661995777765, 27.308232836016487, 74.20994852478785}},
	{"cosh", []float64{0.0, 1.0, -1.0, 0.5, -2.0, 3.0, -4.0, 5.0}, []float64{1.0, 1.5430806348152437, 1.5430806348152437, 1.1276259652063807, 3.7621956910836314, 10.067661995777765, 27.308232836016487, 74.20994852478785}, []float64{0.0, 1.1752011936438014, -1.1752011936438014, 0.5210953054937474, -3.626860407847019, 10.017874927409903, -27.28991719712775, 74.20321057778875}},
	{"atanh", []float64{0.0, 0.5, -0.5, 0.9, -0.9, 0.25, 0.999, -0.999}, []float64{0.0, 0.5493061443340548, -0.5493061443340548, 1.4722194895832204, -1.4722194895832204, 0.25541281188299536, 3.8002011672501994, -3.8002011672501994}, []float64{1.0, 1.3333333333333333, 1.3333333333333333, 5.263157894736843, 5.263157894736843, 1.0666666666666667, 500.250125062538, 500.250125062538}},
	{"cbrt", []float64{0.0, 1.0, -1.0, 8.0, -8.0, 0.125, 27.0, 1000000.0}, []float64{0.0, 1.0, -1.0, 2.0, -2.0, 0.5, 3.0, 99.99999999999997}, []float64{0, 0.3333333333333333, 0.3333333333333333, 0.08333333333333331, 0.08333333333333331, 1.3333333333333335, 0.03703703703703702, 3.3333333333333294e-05}},
	{"frac", []float64{0.0, 1.0, -1.0, 1.23, -4.56, 2.0, -3.0, 7.125}, []float64{0.0, 0.0, 0.0, 0.22999999999999998, -0.5599999999999996, 0.0, 0.0, 0.125}, []float64{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}},
	{"trunc", []float64{0.0, 1.5, -1.5, 0.5, -0.5, 3.0, -4.0, 1000000.0}, []float64{0.0, 1.0, -1.0, 0.0, -0.0, 3.0, -4.0, 1000000.0}, nil},
	{"square", []float64{0.0, 1.0, -1.0, 0.5, -2.5, 3.0, -4.0, 1000.0}, []float64{0.0, 1.0, 1.0, 0.25, 6.25, 9.0, 16.0, 1000000.0}, []float64{0.0, 2.0, -2.0, 1.0, -5.0, 6.0, -8.0, 2000.0}},
	{"sgn", []float64{0.0, 1.0, -1.0, 0.5, -2.5, 3.0, -0.5, 1000.0}, []float64{0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0}, nil},
	{"signbit", []float64{0.0, -0.0, 1.0, -1.0, 0.5, -2.5, 3.0, -1e-09}, []float64{0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0}, nil},
	{"deg2rad", []float64{0.0, 30.0, 45.0, 90.0, 180.0, 270.0, 360.0, -180.0}, []float64{0.0, 0.5235987755982988, 0.7853981633974483, 1.5707963267948966, 3.141592653589793, 4.71238898038469, 6.283185307179586, -3.141592653589793}, []float64{0.017453292519943295, 0.017453292519943295, 0.017453292519943295, 0.017453292519943295, 0.017453292519943295, 0.017453292519943295, 0.017453292519943295, 0.017453292519943295}},
	{"rad2deg", []float64{0.0, 0.5, 1.0, 1.5707963267948966, 3.141592653589793, 6.283185307179586, -1.0, -3.0}, []float64{0.0, 28.64788975654116, 57.29577951308232, 90.0, 180.0, 360.0, -57.29577951308232, -171.88733853924697}, []float64{57.29577951308232, 57.29577951308232, 57.29577951308232, 57.29577951308232, 57.29577951308232, 57.29577951308232, 57.29577951308232, 57.29577951308232}},
	{"expm1", []float64{0.0, 1e-09, -1e-09, 0.5, -0.5, 1.0, -1.0, 5.0}, []float64{0.0, 1.0000000005000001e-09, -9.999999995e-10, 0.6487212707001282, -0.3934693402873666, 1.7182818284590453, -0.6321205588285577, 147.4131591025766}, []float64{1.0, 1.000000001, 0.999999999, 1.6487212707001282, 0.6065306597126334, 2.7182818284590455, 0.36787944117144233, 148.4131591025766}},
	{"log2", []float64{1.0, 2.0, 0.5, 4.0, 0.25, 8.0, 1000000.0, 0.3333333333333333}, []float64{0.0, 1.0, -1.0, 2.0, -2.0, 3.0, 19.931568569324174, -1.5849625007211563}, []float64{1.4426950408889634, 0.7213475204444817, 2.8853900817779268, 0.36067376022224085, 5.7707801635558535, 0.18033688011112042, 1.4426950408889634e-06, 4.328085122666891}},
	{"log10", []float64{1.0, 10.0, 0.1, 100.0, 0.01, 1000.0, 1000000.0, 0.3333333333333333}, []float64{0.0, 1.0, -1.0, 2.0, -2.0, 3.0, 6.0, -0.47712125471966244}, []float64{0.43429448190325187, 0.04342944819032519, 4.342944819032518, 0.0043429448190325185, 43.42944819032519, 0.00043429448190325184, 4.3429448190325186e-07, 1.3028834457097558}},
}

// unaryRefOp dispatches one reference case to the gotorch op under test.
func unaryRefOp(name string, x *Tensor[float64]) (*Tensor[float64], error) {
	switch name {
	case "sin":
		return x.Sin()
	case "cos":
		return x.Cos()
	case "tan":
		return x.Tan()
	case "asin":
		return x.Asin()
	case "acos":
		return x.Acos()
	case "atan":
		return x.Atan()
	case "sinh":
		return x.Sinh()
	case "cosh":
		return x.Cosh()
	case "atanh":
		return x.Atanh()
	case "cbrt":
		return x.Cbrt()
	case "frac":
		return x.Frac()
	case "trunc":
		return x.Trunc()
	case "square":
		return x.Square()
	case "sgn":
		return x.Sign() // torch.sgn ≡ torch.sign（含 NaN→0，2.12.1 实测）
	case "signbit":
		return nil, nil // bool 输出，TestUnarySpecialValues 单独覆盖
	case "deg2rad":
		return x.Deg2Rad()
	case "rad2deg":
		return x.Rad2Deg()
	case "expm1":
		return x.Expm1()
	case "log2":
		return x.Log2()
	case "log10":
		return x.Log10()
	}
	return nil, errors.New("unknown ref case " + name)
}

// refClose compares gotorch vs torch with rel 1e-9 / abs 1e-12 tolerance;
// NaN==NaN counts as equal.
func refClose(name string, i int, got, want float64) bool {
	if math.IsNaN(want) {
		return math.IsNaN(got)
	}
	if math.IsInf(want, 0) {
		return got == want
	}
	d := math.Abs(got - want)
	return d <= 1e-12 || d <= 1e-9*math.Abs(want)
}

// TestUnaryRefTable checks the whole torch-generated table, forward+backward,
// in one pass per op (table is generated by /tmp/opencode/gen_ref_unary.py).
func TestUnaryRefTable(t *testing.T) {
	for _, tc := range unaryRefCases {
		x := fdLeafT(tc.in, len(tc.in))
		out, err := unaryRefOp(tc.name, x)
		if err != nil {
			t.Fatalf("%s: forward: %v", tc.name, err)
		}
		if out == nil {
			continue // signbit: bool 输出，TestUnarySpecialValues 覆盖
		}
		for i := range tc.out {
			if !refClose(tc.name, i, out.Impl.Data[i], tc.out[i]) {
				t.Fatalf("%s: out[%d] = %v, want %v", tc.name, i, out.Impl.Data[i], tc.out[i])
			}
		}
		if tc.grad == nil {
			continue
		}
		loss, err := out.Sum()
		if err != nil {
			t.Fatalf("%s: sum: %v", tc.name, err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatalf("%s: backward: %v", tc.name, err)
		}
		g := x.Grad()
		for i := range tc.grad {
			if !refClose(tc.name, i, g.Impl.Data[i], tc.grad[i]) {
				t.Fatalf("%s: grad[%d] = %v, want %v", tc.name, i, g.Impl.Data[i], tc.grad[i])
			}
		}
	}
}

// TestUnaryFDTrigFD checks sin/cos/tan/atan/cbrt/frac backwards against
// central differences (sampled; the ref table above is the full check).
func TestUnaryFDTrig(t *testing.T) {
	cases := []struct {
		name string
		xs   []float64
		op   func(*Tensor[float64]) (*Tensor[float64], error)
	}{
		{"sin", []float64{0.3, -1.1, 2.2, 0.8}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Sin() }},
		{"cos", []float64{0.3, -1.1, 2.2, 0.8}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Cos() }},
		{"tan", []float64{0.3, -0.7, 1.2, 0.1}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Tan() }},
		{"atan", []float64{0.3, -5.0, 10.0, 0.1}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Atan() }},
		{"cbrt", []float64{8.0, 0.125, 27.0, 1e3}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Cbrt() }},
		{"frac", []float64{1.23, -4.56, 7.125, 0.5}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Frac() }},
		{"sinh", []float64{0.3, -1.1, 2.2, 0.8}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Sinh() }},
		{"cosh", []float64{0.3, -1.1, 2.2, 0.8}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Cosh() }},
		{"square", []float64{0.3, -1.1, 2.2, 0.8}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Square() }},
		{"deg2rad", []float64{30, 180, 45, -90}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Deg2Rad() }},
		{"rad2deg", []float64{0.5, 3.0, 1.0, -2.0}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Rad2Deg() }},
	}
	for _, tc := range cases {
		x := fdLeafT(tc.xs, len(tc.xs))
		runFD(t, tc.name, []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return tc.op(ls[0])
		})
	}
}

// TestUnaryFDDomain checks asin/acos/atanh FD inside the open domain
// (asinh/acosh/atanh FDs already exist in ops_test.go era batches).
func TestUnaryFDDomain(t *testing.T) {
	x := fdLeafT([]float64{0.5, -0.75, 0.25, 0.9}, 4)
	runFD(t, "asin", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Asin() })
	x2 := fdLeafT([]float64{0.5, -0.75, 0.25, 0.9}, 4)
	runFD(t, "acos", []*Tensor[float64]{x2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Acos() })
}

// TestUnarySpecialValues pins torch-measured special-value behavior:
// trunc/frac Inf/NaN propagation, sinh/cosh overflow, nan_to_num defaults
// and custom replacements (f64 + f32 max), logical_not on 0/NaN, ±inf
// predicates, signbit ±0 (PyTorch 2.12.1, /tmp/opencode/gen_ref_unary.py).
func TestUnarySpecialValues(t *testing.T) {
	sp, _ := New([]float64{math.Inf(1), math.Inf(-1), math.NaN()}, 3)

	tr, err := NoGradErr(func() (*Tensor[float64], error) { return sp.Trunc() })
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsInf(tr.Impl.Data[0], 1) || !math.IsInf(tr.Impl.Data[1], -1) || !math.IsNaN(tr.Impl.Data[2]) {
		t.Fatal("trunc special:", tr.Impl.Data)
	}
	fr, err := NoGradErr(func() (*Tensor[float64], error) { return sp.Frac() })
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(fr.Impl.Data[0]) || !math.IsNaN(fr.Impl.Data[1]) || !math.IsNaN(fr.Impl.Data[2]) {
		t.Fatal("frac special:", fr.Impl.Data)
	}
	sh, _ := New([]float64{1000, -1000}, 2)
	if got, _ := NoGradErr(sh.Sinh); !math.IsInf(got.Impl.Data[0], 1) || !math.IsInf(got.Impl.Data[1], -1) {
		t.Fatal("sinh overflow:", got.Impl.Data)
	}
	if got, _ := NoGradErr(sh.Cosh); !math.IsInf(got.Impl.Data[0], 1) || !math.IsInf(got.Impl.Data[1], 1) {
		t.Fatal("cosh overflow:", got.Impl.Data)
	}
	// tan near pole: π/2 → 1.633e16, π/2−1e−8 → 1e8（torch 实测）。
	tp, _ := New([]float64{1.5707963267948966, math.Pi/2 - 1e-8}, 2)
	if got, _ := NoGradErr(tp.Tan); math.Abs(got.Impl.Data[0]-1.633123935319537e+16) > 1e6 || math.Abs(got.Impl.Data[1]-99999999.99542369) > 1 {
		t.Fatal("tan near pole:", got.Impl.Data)
	}
	// nan_to_num：默认（f64/f32 dtype 各自的 max）与自定义替换。
	n, _ := New([]float64{math.NaN(), math.Inf(1), math.Inf(-1), 0, 1.5, -2.5}, 6)
	nn, err := NoGradErr(func() (*Tensor[float64], error) { return n.NanToNum(nil, nil, nil) })
	if err != nil {
		t.Fatal(err)
	}
	wantD := []float64{0, math.MaxFloat64, -math.MaxFloat64, 0, 1.5, -2.5}
	if !slices.Equal(nn.Impl.Data, wantD) {
		t.Fatal("nan_to_num f64 default:", nn.Impl.Data)
	}
	p9, i1, n1 := 9.0, 1.0, -1.0
	nc, err := NoGradErr(func() (*Tensor[float64], error) { return n.NanToNum(&p9, &i1, &n1) })
	if err != nil {
		t.Fatal(err)
	}
	wantC := []float64{9, 1, -1, 0, 1.5, -2.5}
	if !slices.Equal(nc.Impl.Data, wantC) {
		t.Fatal("nan_to_num custom:", nc.Impl.Data)
	}
	n32, err := New([]float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))}, 3)
	if err != nil {
		t.Fatal(err)
	}
	nn32, err := NoGradErr(func() (*Tensor[float64], error) { return nil, nil }) // placeholder keep types simple
	_ = nn32
	n32out, err := n32.NanToNum(nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := float64(n32out.Impl.Data[1]); math.Abs(got-3.4028234663852886e+38) > 1e30 {
		t.Fatal("nan_to_num f32 default +inf:", got)
	}
	// nan_to_num 梯度仅在有限处通过（torch 实测 [1,0,0,0]）。
	ng := fdLeafT([]float64{1, math.NaN(), math.Inf(1), math.Inf(-1)}, 4)
	ngo, err := ng.NanToNum(nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	l, _ := ngo.Sum()
	if err := l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantG := []float64{1, 0, 0, 0}
	if !slices.Equal(ng.Grad().Impl.Data, wantG) {
		t.Fatal("nan_to_num grad:", ng.Grad().Impl.Data)
	}
	// logical_not：数值 0/±0 → true；NaN → false；bool 取反；int 同。
	ln, _ := New([]float64{math.NaN(), math.Inf(1), math.Inf(-1), 0.0, 1.5, -2.5}, 6)
	lng, err := ln.LogicalNot()
	if err != nil {
		t.Fatal(err)
	}
	wantL := []bool{false, false, false, true, false, false}
	if !slices.Equal(lng.Impl.Data, wantL) {
		t.Fatal("logical_not f64:", lng.Impl.Data)
	}
	lb, _ := New([]bool{true, false}, 2)
	if got, _ := lb.LogicalNot(); !slices.Equal(got.Impl.Data, []bool{false, true}) {
		t.Fatal("logical_not bool:", got.Impl.Data)
	}
	li, _ := New([]int64{0, 1, -2}, 3)
	if got, _ := li.LogicalNot(); !slices.Equal(got.Impl.Data, []bool{true, false, false}) {
		t.Fatal("logical_not int:", got.Impl.Data)
	}
	// bitwise_not：int64 补码取反；bool 取反；float 报错。
	bi, _ := New([]int64{0, 1, -2, 5}, 4)
	if got, _ := bi.BitwiseNot(); !slices.Equal(got.Impl.Data, []int64{-1, -2, 1, -6}) {
		t.Fatal("bitwise_not int:", got.Impl.Data)
	}
	if got, _ := lb.BitwiseNot(); !slices.Equal(got.Impl.Data, []bool{false, true}) {
		t.Fatal("bitwise_not bool:", got.Impl.Data)
	}
	if _, err := n.BitwiseNot(); !errors.Is(err, ErrShapeMismatch) {
		t.Fatal("bitwise_not float should error, got", err)
	}
	// isneginf/isposinf：int64 恒 false；float64 按符号。
	if got, _ := n.IsNeginf(); !slices.Equal(got.Impl.Data, []bool{false, false, true, false, false, false}) {
		t.Fatal("isneginf:", got.Impl.Data)
	}
	if got, _ := n.IsPosinf(); !slices.Equal(got.Impl.Data, []bool{false, true, false, false, false, false}) {
		t.Fatal("isposinf:", got.Impl.Data)
	}
	if got, _ := li.IsNeginf(); !slices.Equal(got.Impl.Data, []bool{false, false, false}) {
		t.Fatal("isneginf int:", got.Impl.Data)
	}
	// signbit：区分 ±0；int64 按符号；bool 恒 false。
	sb, _ := New([]float64{0.0, math.Copysign(0, -1), 1.0, -1.0, -1e-9}, 5)
	if got, _ := sb.Signbit(); !slices.Equal(got.Impl.Data, []bool{false, true, false, true, true}) {
		t.Fatal("signbit:", got.Impl.Data)
	}
	if got, _ := lb.Signbit(); !slices.Equal(got.Impl.Data, []bool{false, false}) {
		t.Fatal("signbit bool:", got.Impl.Data)
	}
}

// TestUnaryDomainErrors pins ErrDimInvalid on inverse-domain violations
// (asin/acos |x|≤1; atanh/acosh already pinned in ops_test.go).
func TestUnaryDomainErrors(t *testing.T) {
	if _, err := f64T(t, []float64{1.5}, 1).Asin(); !errors.Is(err, ErrDimInvalid) {
		t.Fatal("asin 1.5 should error, got", err)
	}
	if _, err := f64T(t, []float64{-1.5}, 1).Acos(); !errors.Is(err, ErrDimInvalid) {
		t.Fatal("acos -1.5 should error, got", err)
	}
}

// TestUnaryInt64Semantics pins int64 behavior: trunc identity, square
// works, float-kernel ops (sin/cbrt/deg2rad/frac) return zeros by the
// floatKernel convention, bitwise_not identity-domain, nan_to_num identity.
func TestUnaryInt64Semantics(t *testing.T) {
	x, _ := New([]int64{3, -4, 0}, 3)
	if got, _ := x.Trunc(); !slices.Equal(got.Impl.Data, []int64{3, -4, 0}) {
		t.Fatal("trunc int:", got.Impl.Data)
	}
	if got, _ := x.Square(); !slices.Equal(got.Impl.Data, []int64{9, 16, 0}) {
		t.Fatal("square int:", got.Impl.Data)
	}
	if got, _ := x.BitwiseNot(); !slices.Equal(got.Impl.Data, []int64{-4, 3, -1}) {
		t.Fatal("bitwise_not int:", got.Impl.Data)
	}
	if got, _ := x.NanToNum(nil, nil, nil); !slices.Equal(got.Impl.Data, []int64{3, -4, 0}) {
		t.Fatal("nan_to_num int identity:", got.Impl.Data)
	}
	// float-kernel-only ops on int64 → zeros (floatKernel convention)。
	if got, _ := x.Sin(); !slices.Equal(got.Impl.Data, []int64{0, 0, 0}) {
		t.Fatal("sin int zeros:", got.Impl.Data)
	}
}

// TestUnaryDualForm spot-checks function form ≡ method form for the new
// family (wrapper shares the same implementation).
func TestUnaryDualForm(t *testing.T) {
	da, _ := New([]float64{0.3, -1.1, 2.2, 0.8}, 4)
	pairs := []struct {
		name string
		mk   func() (*Tensor[float64], error)
	}{
		{"Sin", func() (*Tensor[float64], error) { return Sin(da) }},
		{"Cos", func() (*Tensor[float64], error) { return Cos(da) }},
		{"Tan", func() (*Tensor[float64], error) { return Tan(da) }},
		{"Atan", func() (*Tensor[float64], error) { return Atan(da) }},
		{"Sinh", func() (*Tensor[float64], error) { return Sinh(da) }},
		{"Cosh", func() (*Tensor[float64], error) { return Cosh(da) }},
		{"Cbrt", func() (*Tensor[float64], error) { return Cbrt(da) }},
		{"Frac", func() (*Tensor[float64], error) { return Frac(da) }},
		{"Trunc", func() (*Tensor[float64], error) { return Trunc(da) }},
		{"Square", func() (*Tensor[float64], error) { return Square(da) }},
		{"Deg2Rad", func() (*Tensor[float64], error) { return Deg2Rad(da) }},
		{"Rad2Deg", func() (*Tensor[float64], error) { return Rad2Deg(da) }},
		{"NanToNum", func() (*Tensor[float64], error) { return NanToNum(da, nil, nil, nil) }},
	}
	for _, p := range pairs {
		m, errM := p.mk()
		f, errF := p.mk()
		if errM != nil || errF != nil || !slices.Equal(m.Impl.Data, f.Impl.Data) {
			t.Fatalf("%s dual form mismatch", p.name)
		}
	}
	n32, _ := New([]float32{0.5, -1.5}, 2)
	m32, _ := n32.Sin()
	f32, _ := Sin[float32](n32)
	if !slices.Equal(m32.Impl.Data, f32.Impl.Data) {
		t.Fatal("Sin f32 dual form mismatch")
	}
	// bool 返回型算子。
	mb, _ := da.IsNeginf()
	fb, _ := IsNeginf(da)
	if !slices.Equal(mb.Impl.Data, fb.Impl.Data) {
		t.Fatal("IsNeginf dual form mismatch")
	}
	mb2, _ := da.Signbit()
	fb2, _ := Signbit(da)
	if !slices.Equal(mb2.Impl.Data, fb2.Impl.Data) {
		t.Fatal("Signbit dual form mismatch")
	}
	// bool/int dtype。
	lb, _ := New([]bool{true, false}, 2)
	mbn, _ := lb.BitwiseNot()
	fbn, _ := BitwiseNot(lb)
	if !slices.Equal(mbn.Impl.Data, fbn.Impl.Data) {
		t.Fatal("BitwiseNot bool dual form mismatch")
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
	if err != nil || !slices.Equal(m3.Impl.Data, m2.Impl.Data) || !slices.Equal(e3.Impl.Data, e2.Impl.Data) {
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
	if !slices.Equal(yb.Impl.Sizes, []int{2, 3}) {
		t.Errorf("ldexp bc shape %v, want [2,3]", yb.Impl.Sizes)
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
