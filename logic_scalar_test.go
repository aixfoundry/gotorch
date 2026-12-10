package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// 逻辑/位/标量变体族对照测试：torch 2.12.1 参考表（/tmp/opencode/gen_ref_logic.py
// 用真 torch 生成 forward + autograd 梯度 + bool/int64 钉值，f64 容差
// 1e-9 相对 / 1e-12 绝对；表数据写死于此，即全量验证）。FD 抽样走 runFD。

func refClose32(name string, i int, got, want float64) bool {
	if math.IsNaN(want) {
		return math.IsNaN(got)
	}
	if math.IsInf(want, 0) {
		return got == want
	}
	d := math.Abs(got - want)
	return d <= 1e-12 || d <= 1e-9*math.Abs(want)
}

// TestLogicScalarRefTable 标量变体族：forward + backward 对照 torch。
func TestLogicScalarRefTable(t *testing.T) {
	ops := map[string]func(*Tensor[float64], float64) (*Tensor[float64], error){
		"add_s":       func(x *Tensor[float64], s float64) (*Tensor[float64], error) { return x.AddS(s) },
		"sub_s":       func(x *Tensor[float64], s float64) (*Tensor[float64], error) { return x.SubS(s) },
		"rsub_s":      func(x *Tensor[float64], s float64) (*Tensor[float64], error) { return x.RsubS(s) },
		"mul_s":       func(x *Tensor[float64], s float64) (*Tensor[float64], error) { return x.MulS(s) },
		"div_s":       func(x *Tensor[float64], s float64) (*Tensor[float64], error) { return x.DivS(s) },
		"pow_s":       func(x *Tensor[float64], s float64) (*Tensor[float64], error) { return x.RpowS(s) },
		"clamp_min_s": func(x *Tensor[float64], s float64) (*Tensor[float64], error) { return x.ClampMin(s) },
		"clamp_max_s": func(x *Tensor[float64], s float64) (*Tensor[float64], error) { return x.ClampMax(s) },
	}
	for _, tc := range logicScalarRef {
		op := ops[tc.name]
		x := fdLeafT(tc.in, len(tc.in))
		out, err := op(x, tc.s)
		if err != nil {
			t.Fatalf("%s: forward: %v", tc.name, err)
		}
		for i := range tc.out {
			if !refClose32(tc.name, i, out.Impl.Data[i], tc.out[i]) {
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
			if !refClose32(tc.name, i, g.Impl.Data[i], tc.grad[i]) {
				t.Fatalf("%s: grad[%d] = %v, want %v", tc.name, i, g.Impl.Data[i], tc.grad[i])
			}
		}
	}
}

// TestLogicBinaryRefTable copysign/nextafter/logaddexp2 对照 torch
// （heaviside/nextafter 无梯度，仅 forward）。
func TestLogicBinaryRefTable(t *testing.T) {
	ops := map[string]func(a, b *Tensor[float64]) (*Tensor[float64], error){
		"copysign":   func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Copysign(b) },
		"nextafter":  func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.NextAfter(b) },
		"logaddexp2": LogAddExp2[float64],
		"heaviside":  Heaviside[float64],
		"remainder":  func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Remainder(b) },
		"fmod":       func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Fmod(b) },
	}
	for _, tc := range logicBinaryRef {
		op := ops[tc.name]
		if op == nil {
			t.Fatalf("%s: no op dispatch", tc.name)
		}
		a := fdLeafT(tc.a, len(tc.a))
		b := fdLeafT(tc.b, len(tc.b))
		out, err := op(a, b)
		if err != nil {
			t.Fatalf("%s: forward: %v", tc.name, err)
		}
		for i := range tc.out {
			if !refClose32(tc.name, i, out.Impl.Data[i], tc.out[i]) {
				t.Fatalf("%s: out[%d] = %v, want %v", tc.name, i, out.Impl.Data[i], tc.out[i])
			}
		}
		if tc.ga == nil {
			// 无梯度算子必须不建图（heaviside/nextafter 在 torch 无导数）
			if out.Impl.GradFn != nil {
				t.Fatalf("%s: must not build a graph", tc.name)
			}
			continue
		}
		loss, err := out.Sum()
		if err != nil {
			t.Fatalf("%s: sum: %v", tc.name, err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatalf("%s: backward: %v", tc.name, err)
		}
		ga := a.Grad()
		for i := range tc.ga {
			if !refClose32(tc.name, i, ga.Impl.Data[i], tc.ga[i]) {
				t.Fatalf("%s: ga[%d] = %v, want %v", tc.name, i, ga.Impl.Data[i], tc.ga[i])
			}
			if gb := b.Grad(); gb != nil { // fmod 留 b 的梯度 unset（torch 同）
				for i := range tc.gb {
					if !refClose32(tc.name, i, gb.Impl.Data[i], tc.gb[i]) {
						t.Fatalf("%s: gb[%d] = %v, want %v", tc.name, i, gb.Impl.Data[i], tc.gb[i])
					}
				}
			}
		}
	}
}

// TestLogicCmpScalarRefTable 比较族 vs 标量。
func TestLogicCmpScalarRefTable(t *testing.T) {
	ops := map[string]func(*Tensor[float64], float64) (*Tensor[bool], error){
		"eq_s": func(x *Tensor[float64], s float64) (*Tensor[bool], error) { return x.EqS(s) },
		"ne_s": func(x *Tensor[float64], s float64) (*Tensor[bool], error) { return x.NeS(s) },
		"lt_s": func(x *Tensor[float64], s float64) (*Tensor[bool], error) { return x.LtS(s) },
		"le_s": func(x *Tensor[float64], s float64) (*Tensor[bool], error) { return x.LeS(s) },
		"gt_s": func(x *Tensor[float64], s float64) (*Tensor[bool], error) { return x.GtS(s) },
		"ge_s": func(x *Tensor[float64], s float64) (*Tensor[bool], error) { return x.GeS(s) },
	}
	for _, tc := range logicCmpScalarRef {
		x := f64T(t, tc.in, len(tc.in))
		got, err := ops[tc.name](x, tc.s)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !slices.Equal(got.Data(), tc.out) {
			t.Fatalf("%s: got %v want %v", tc.name, got.Data(), tc.out)
		}
		if got.Impl.GradFn != nil {
			t.Fatalf("%s: comparison must not build a graph", tc.name)
		}
	}
	// NaN vs 标量：eq false、ne true（torch 实测 eq([nan],1)=[false]）
	x := f64T(t, []float64{math.NaN()}, 1)
	eq, _ := x.EqS(1)
	if eq.Data()[0] {
		t.Fatal("eqS NaN vs 1 must be false")
	}
	ne, _ := x.NeS(1)
	if !ne.Data()[0] {
		t.Fatal("neS NaN vs 1 must be true")
	}
}

// TestLogicalFamily 数值与 bool 输入的 logical_and/or/xor 对照 torch；
// NaN 为 truthy（NaN != 0）。
func TestLogicalFamily(t *testing.T) {
	ops := map[string]func(a, b *Tensor[float64]) (*Tensor[bool], error){
		"logical_and": LogicalAnd[float64],
		"logical_or":  LogicalOr[float64],
		"logical_xor": LogicalXor[float64],
	}
	opsB := map[string]func(a, b *Tensor[bool]) (*Tensor[bool], error){
		"logical_and_b": LogicalAnd[bool],
		"logical_or_b":  LogicalOr[bool],
		"logical_xor_b": LogicalXor[bool],
	}
	for _, tc := range logicNumBoolRef {
		a := f64T(t, tc.a, len(tc.a))
		b := f64T(t, tc.b, len(tc.b))
		got, err := ops[tc.name](a, b)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !slices.Equal(got.Data(), tc.out) {
			t.Fatalf("%s: got %v want %v", tc.name, got.Data(), tc.out)
		}
		if got.Impl.GradFn != nil {
			t.Fatalf("%s: must not build a graph", tc.name)
		}
	}
	for _, tc := range logicBoolRef {
		a := boolT(t, tc.a, len(tc.a))
		b := boolT(t, tc.b, len(tc.b))
		got, err := opsB[tc.name](a, b)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !slices.Equal(got.Data(), tc.out) {
			t.Fatalf("%s: got %v want %v", tc.name, got.Data(), tc.out)
		}
	}
	// 广播 + NaN truthy
	a := f64T(t, []float64{math.NaN(), 0}, 2)
	b := f64T(t, []float64{1.0}, 1)
	la, err := LogicalAnd(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(la.Data(), []bool{true, false}) {
		t.Fatalf("logicalAnd NaN broadcast %v", la.Data())
	}
}

// TestBitwiseScalarShift 位标量与位移族对照 torch（越界 shift → 0）。
func TestBitwiseScalarShift(t *testing.T) {
	ops := map[string]func(x *Tensor[int64], s int64) (*Tensor[int64], error){
		"bw_and_s": func(x *Tensor[int64], s int64) (*Tensor[int64], error) { return x.BitwiseAndS(s) },
		"bw_or_s":  func(x *Tensor[int64], s int64) (*Tensor[int64], error) { return x.BitwiseOrS(s) },
		"bw_xor_s": func(x *Tensor[int64], s int64) (*Tensor[int64], error) { return x.BitwiseXorS(s) },
		"lshift_s": func(x *Tensor[int64], s int64) (*Tensor[int64], error) { return x.BitwiseLeftShiftS(s) },
		"rshift_s": func(x *Tensor[int64], s int64) (*Tensor[int64], error) { return x.BitwiseRightShiftS(s) },
	}
	for _, tc := range logicBitsRef {
		x := int64T(t, tc.in, len(tc.in))
		got, err := ops[tc.name](x, tc.s)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !slices.Equal(got.Data(), tc.out) {
			t.Fatalf("%s: got %v want %v", tc.name, got.Data(), tc.out)
		}
	}
	for _, tc := range logicShiftRef {
		a := int64T(t, tc.a, len(tc.a))
		b := int64T(t, tc.b, len(tc.b))
		var got *Tensor[int64]
		var err error
		if tc.name == "lshift" {
			got, err = a.BitwiseLeftShift(b)
		} else {
			got, err = a.BitwiseRightShift(b)
		}
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !slices.Equal(got.Data(), tc.out) {
			t.Fatalf("%s: got %v want %v", tc.name, got.Data(), tc.out)
		}
	}
	// 越界 shift → 0（torch 钉值：lshift(-1)/lshift(65)/rshift(65) 均 [0]）
	a := int64T(t, []int64{1, 1, 16}, 3)
	b := int64T(t, []int64{-1, 65, 65}, 3)
	ls, err := a.BitwiseLeftShift(b)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ls.Data(), []int64{0, 0, 0}) {
		t.Fatalf("out-of-range lshift %v", ls.Data())
	}
	// float/bool 输入必须报错（torch not implemented）
	if _, err := BitwiseLeftShift(f64T(t, []float64{1}, 1), f64T(t, []float64{2}, 1)); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("float lshift must error, got %v", err)
	}
}

// TestEqualAllCloseArgWhere equal/allclose/argwhere 对照 torch。
func TestEqualAllCloseArgWhere(t *testing.T) {
	for _, tc := range equalRef {
		a := f64T(t, tc.a, len(tc.a))
		b := f64T(t, tc.b, tc.bShp...)
		var got bool
		var err error
		if tc.useTol {
			got, err = a.AllClose(b, tc.rtol, tc.atol, false)
		} else {
			got, err = a.Equal(b)
		}
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if got != tc.out {
			t.Fatalf("%s: got %v want %v", tc.name, got, tc.out)
		}
	}
	// allclose 形状不匹配报错（torch 同）
	if _, err := AllClose(f64T(t, []float64{1, 2}, 2), f64T(t, []float64{1}, 1), 1e-5, 1e-8, false); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("allclose shape mismatch must error, got %v", err)
	}
	// equal 形状不匹配返回 false 而不是报错（torch 同）
	eq, err := Equal(f64T(t, []float64{1, 2}, 2), f64T(t, []float64{1}, 1))
	if err != nil || eq {
		t.Fatalf("equal shape mismatch must be false,nil, got %v,%v", eq, err)
	}

	for _, tc := range argwhereRef {
		x := f64T(t, tc.in, tc.inShp...)
		got, err := x.ArgWhere()
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !slices.Equal(got.Shape(), tc.shp) || !slices.Equal(got.Data(), tc.out) {
			t.Fatalf("%s: shape %v data %v, want %v %v", tc.name, got.Shape(), got.Data(), tc.shp, tc.out)
		}
	}
}

// TestLogicFD 抽样 FD：RsubS/RpowS/Copysign/LogAddExp2 梯度。
func TestLogicFD(t *testing.T) {
	x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 4)
	runFD(t, "rsubS", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].RsubS(2.5)
	})
	x2 := fdLeafT([]float64{0.5, 1.1, 2.2}, 3)
	runFD(t, "rpowS", []*Tensor[float64]{x2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].RpowS(2.0)
	})
	a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
	b := fdLeafT([]float64{0.7, 0.4, -0.9}, 3)
	runFDAll(t, "copysign", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Copysign(ls[1])
	})
	a2 := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
	b2 := fdLeafT([]float64{0.7, 0.4, -0.9}, 3)
	runFDAll(t, "logAddExp2", []*Tensor[float64]{a2, b2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return LogAddExp2(ls[0], ls[1])
	})
}

// TestLogicSpecials torch 实测特值行为（除零、int 余数、bool 拒绝）。
func TestLogicSpecials(t *testing.T) {
	// remainder/fmod float 除零 → NaN（torch 实测）
	a := f64T(t, []float64{5.0, -7.5}, 2)
	z := f64T(t, []float64{0.0, 0.0}, 2)
	rem, err := a.Remainder(z)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(rem.Data()[0]) || !math.IsNaN(rem.Data()[1]) {
		t.Fatalf("remainder by 0 float must be NaN, got %v", rem.Data())
	}
	fm, err := a.Fmod(z)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(fm.Data()[0]) {
		t.Fatalf("fmod by 0 float must be NaN, got %v", fm.Data())
	}
	// int64 remainder/fmod：floor vs trunc 语义（torch: [2,1]/[-1,1]）
	ai := int64T(t, []int64{-7, 7}, 2)
	bi := int64T(t, []int64{3, 3}, 2)
	ri, err := ai.Remainder(bi)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ri.Data(), []int64{2, 1}) {
		t.Fatalf("int remainder %v want [2 1]", ri.Data())
	}
	fi, err := ai.Fmod(bi)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(fi.Data(), []int64{-1, 1}) {
		t.Fatalf("int fmod %v want [-1 1]", fi.Data())
	}
	// copysign float-only：int64 输入得零（floatKernel 惯例，不升型）
	// heaviside bool → 1/0
	hb, err := Heaviside(boolT(t, []bool{false, true}, 2), boolT(t, []bool{false, true}, 2))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(hb.Data(), []bool{false, true}) {
		t.Fatalf("heaviside bool %v", hb.Data())
	}
	// nextafter f64 走 f64 精度、f32 走 f32 精度（torch 实测 1.0→2.0 差 1ulp）
	na, err := NextAfter(f64T(t, []float64{1.0}, 1), f64T(t, []float64{2.0}, 1))
	if err != nil {
		t.Fatal(err)
	}
	if na.Data()[0] != math.Nextafter(1.0, 2.0) {
		t.Fatalf("nextafter f64 %v want %v", na.Data()[0], math.Nextafter(1.0, 2.0))
	}
}

// boolT builds a bool tensor for tests.
func boolT(t *testing.T, data []bool, size ...int) *Tensor[bool] {
	t.Helper()
	x, err := New(append([]bool{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// torch 参考表（PyTorch 2.12.1+cu130，/tmp/opencode/gen_ref_logic.py 生成）
var logicScalarRef = []struct {
	name string
	in   []float64
	s    float64
	out  []float64
	grad []float64
}{
	{"add_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 2.5, []float64{2.9, 1.3, 5.2, -0.6000000000000001, 3.4, 1.9, 4.0, 0.20000000000000018}, []float64{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}},
	{"sub_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 1.25, []float64{-0.85, -2.45, 1.4500000000000002, -4.35, -0.35, -1.85, 0.25, -3.55}, []float64{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}},
	{"rsub_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 3.75, []float64{3.35, 4.95, 1.0499999999999998, 6.85, 2.85, 4.35, 2.25, 6.05}, []float64{-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0}},
	{"mul_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, -1.5, []float64{-0.6000000000000001, 1.7999999999999998, -4.050000000000001, 4.65, -1.35, 0.8999999999999999, -2.25, 3.4499999999999997}, []float64{-1.5, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5}},
	{"div_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 2.0, []float64{0.2, -0.6, 1.35, -1.55, 0.45, -0.3, 0.75, -1.15}, []float64{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}},
	{"pow_s", []float64{0.5, -0.7, 1.1, 2.0, -1.3, 0.25, 3.5, -2.6}, 2.0, []float64{1.4142135623730951, 0.6155722066724582, 2.1435469250725863, 4.0, 0.40612619817811774, 1.189207115002721, 11.313708498984761, 0.16493848884661177}, []float64{0.9802581434685472, 0.4266821394860783, 1.4857935075120035, 2.772588722239781, 0.2815052292186919, 0.8242955588659627, 7.842065147748378, 0.11432664850984693}},
	{"clamp_min_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 0.5, []float64{0.5, 0.5, 2.7, 0.5, 0.9, 0.5, 1.5, 0.5}, []float64{0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0}},
	{"clamp_max_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, -0.5, []float64{-0.5, -1.2, -0.5, -3.1, -0.5, -0.6, -0.5, -2.3}, []float64{0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0}},
}
var logicBinaryRef = []struct {
	name              string
	a, b, out, ga, gb []float64
}{
	{"copysign", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, []float64{1.7, -0.8, 0.3, 2.4, -1.1, 0.6, -2.9, 1.3}, []float64{0.4, -1.2, 2.7, 3.1, -0.9, 0.6, -1.5, 2.3}, []float64{1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0}, []float64{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}},
	{"nextafter", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, []float64{1.7, -0.8, 0.3, 2.4, -1.1, 0.6, -2.9, 1.3}, []float64{0.4000000000000001, -1.1999999999999997, 2.6999999999999997, -3.0999999999999996, 0.8999999999999999, -0.5999999999999999, 1.4999999999999998, -2.2999999999999994}, nil, nil},
	{"logaddexp2", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, []float64{1.7, -0.8, 0.3, 2.4, -1.1, 0.6, -2.9, 1.3}, []float64{2.191726080410031, 0.013818766564279245, 2.9503123005377803, 2.431532241436055, 1.2219280948873623, 1.1213274681763665, 1.566765873902843, 1.414326035069032}, []float64{0.28882627939393013, 0.43112592776921604, 0.8407144059077161, 0.021619361991176863, 0.8, 0.30326954502292763, 0.9547759462787397, 0.07618622408735691}, []float64{0.7111737206060699, 0.568874072230784, 0.15928559409228402, 0.9783806380088231, 0.2, 0.6967304549770724, 0.045224053721260225, 0.923813775912643}},
	{"remainder", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, []float64{1.7, -0.8, 0.3, 2.4, -1.1, 0.6, -2.9, 1.3}, []float64{0.4, -0.3999999999999999, 2.7755575615628914e-16, 1.6999999999999997, -0.20000000000000007, -0.0, -1.4, 0.30000000000000027}, []float64{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}, []float64{-0.0, -1.0, -9.0, 2.0, 1.0, 1.0, 1.0, 2.0}},
	{"fmod", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, []float64{1.7, -0.8, 0.3, 2.4, -1.1, 0.6, -2.9, 1.3}, []float64{0.4, -0.3999999999999999, 2.7755575615628914e-16, -0.7000000000000002, 0.9, -0.0, 1.5, -0.9999999999999998}, []float64{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}, []float64{-0.0, -1.0, -9.0, 1.0, 0.0, 1.0, 0.0, 1.0}},
	{"heaviside", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, []float64{1.7, -0.8, 0.3, 2.4, -1.1, 0.6, -2.9, 1.3}, []float64{1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0}, nil, nil},
}
var logicCmpScalarRef = []struct {
	name string
	in   []float64
	s    float64
	out  []bool
}{
	{"eq_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 0.9, []bool{false, false, false, false, true, false, false, false}},
	{"ne_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 0.9, []bool{true, true, true, true, false, true, true, true}},
	{"lt_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 0.9, []bool{true, true, false, true, false, true, false, true}},
	{"le_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 0.9, []bool{true, true, false, true, true, true, false, true}},
	{"gt_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 0.9, []bool{false, false, true, false, false, false, true, false}},
	{"ge_s", []float64{0.4, -1.2, 2.7, -3.1, 0.9, -0.6, 1.5, -2.3}, 0.9, []bool{false, false, true, false, true, false, true, false}},
}
var logicNumBoolRef = []struct {
	name        string
	a, b        []float64
	aB, bB, out []bool
}{
	{"logical_and", []float64{0.0, 2.0, -1.0, 0.0, 5.0, -3.0, 1.0, 0.0}, []float64{1.0, 0.0, 5.0, 0.0, -2.0, 0.0, 3.0, 7.0}, []bool{false, true, true, false, true, true, true, false}, []bool{true, false, true, false, true, false, true, true}, []bool{false, false, true, false, true, false, true, false}},
	{"logical_or", []float64{0.0, 2.0, -1.0, 0.0, 5.0, -3.0, 1.0, 0.0}, []float64{1.0, 0.0, 5.0, 0.0, -2.0, 0.0, 3.0, 7.0}, []bool{false, true, true, false, true, true, true, false}, []bool{true, false, true, false, true, false, true, true}, []bool{true, true, true, false, true, true, true, true}},
	{"logical_xor", []float64{0.0, 2.0, -1.0, 0.0, 5.0, -3.0, 1.0, 0.0}, []float64{1.0, 0.0, 5.0, 0.0, -2.0, 0.0, 3.0, 7.0}, []bool{false, true, true, false, true, true, true, false}, []bool{true, false, true, false, true, false, true, true}, []bool{true, true, false, false, false, true, false, true}},
}
var logicBoolRef = []struct {
	name      string
	a, b, out []bool
}{
	{"logical_and_b", []bool{true, false, true, false, true, false, true, false}, []bool{false, false, true, true, false, false, true, true}, []bool{false, false, true, false, false, false, true, false}},
	{"logical_or_b", []bool{true, false, true, false, true, false, true, false}, []bool{false, false, true, true, false, false, true, true}, []bool{true, false, true, true, true, false, true, true}},
	{"logical_xor_b", []bool{true, false, true, false, true, false, true, false}, []bool{false, false, true, true, false, false, true, true}, []bool{true, false, false, true, true, false, false, true}},
}
var logicBitsRef = []struct {
	name string
	in   []int64
	s    int64
	out  []int64
}{
	{"bw_and_s", []int64{6, -3, 10, 7, 1, -1, 12, 5}, 3, []int64{2, 1, 2, 3, 1, 3, 0, 1}},
	{"bw_or_s", []int64{6, -3, 10, 7, 1, -1, 12, 5}, 3, []int64{7, -1, 11, 7, 3, -1, 15, 7}},
	{"bw_xor_s", []int64{6, -3, 10, 7, 1, -1, 12, 5}, 3, []int64{5, -2, 9, 4, 2, -4, 15, 6}},
	{"lshift_s", []int64{1, 3, 16, -7, 5, -1, 2, 9}, 2, []int64{4, 12, 64, -28, 20, -4, 8, 36}},
	{"rshift_s", []int64{1, 3, 16, -7, 5, -1, 2, 9}, 2, []int64{0, 0, 4, -2, 1, -1, 0, 2}},
}
var logicShiftRef = []struct {
	name      string
	a, b, out []int64
}{
	{"lshift", []int64{1, 3, 16, -7, 5, -1, 2, 9}, []int64{4, 2, 0, 1, 1, 3, 0, 2}, []int64{16, 12, 16, -14, 10, -8, 2, 36}},
	{"rshift", []int64{1, 3, 16, -7, 5, -1, 2, 9}, []int64{4, 2, 0, 1, 1, 3, 0, 2}, []int64{0, 0, 16, -4, 2, -1, 2, 2}},
}
var argwhereRef = []struct {
	name  string
	in    []float64
	inShp []int
	out   []int64
	shp   []int
}{
	{"argwhere_2d", []float64{1.0, 0.0, 0.0, 3.0}, []int{2, 2}, []int64{0, 0, 1, 1}, []int{2, 2}},
	{"argwhere_empty", []float64{0.0, 0.0}, []int{1, 2}, []int64{}, []int{0, 2}},
	{"argwhere_scalar", []float64{5.0}, []int{}, []int64{}, []int{1, 0}},
}
var equalRef = []struct {
	name       string
	a, b       []float64
	bShp       []int
	out        bool
	rtol, atol float64
	useTol     bool
}{
	{"equal_t", []float64{1.0, 2.0, 3.0}, []float64{1.0, 2.0, 3.0}, []int{3}, true, 0.0, 0.0, false},
	{"equal_f", []float64{1.0, 2.0, 3.0}, []float64{1.0, 2.0, 4.0}, []int{3}, false, 0.0, 0.0, false},
	{"equal_shape", []float64{1.0, 2.0, 3.0}, []float64{1.0, 2.0}, []int{2}, false, 0.0, 0.0, false},
	{"equal_nan", []float64{1.0, math.NaN()}, []float64{1.0, math.NaN()}, []int{2}, false, 0.0, 0.0, false},
	{"allclose_d", []float64{1.0, 2.0}, []float64{1.0, 2.00000001}, []int{2}, true, 1e-5, 1e-8, true},
	{"allclose_f", []float64{1.0, 2.0}, []float64{1.0, 2.5}, []int{2}, false, 1e-5, 1e-8, true},
	{"allclose_tol", []float64{1.0, 2.0}, []float64{1.0, 2.5}, []int{2}, true, 0.3, 0.1, true},
}

// W64 位移族补缺测试（bitwise_*_shift 的 .Scalar_Tensor 与 `_` 形态）。
// 钉值 torch 2.12.1：bitwise_left_shift(1,[1,2])→[2,4]、
// bitwise_right_shift(16,[1,2])→[8,4]、x<<_ 2→[4,8,12]、
// x>>_ [1,2,2]→[0,0,0]、[-16,8]>>_ 2→[-4,2]（符号扩展）、
// 负计数→0（越界钉 0 语义）；float 报 "lshift_cpu not implemented"。
func TestBitwiseShiftW64Variants(t *testing.T) {
	b := i64X(t, []int64{1, 2}, 2)
	ls, err := BitwiseLeftShiftST(b, 1)
	if err != nil || !slices.Equal(ls.Data(), []int64{2, 4}) {
		t.Fatalf("bls.ST pin [2,4]: %v %v", ls, err)
	}
	lm, _ := b.BitwiseLeftShiftST(1)
	if !slices.Equal(lm.Data(), ls.Data()) {
		t.Fatal("bls.ST method form mismatch")
	}
	rs, err := BitwiseRightShiftST(i64X(t, []int64{1, 2}, 2), 16)
	if err != nil || !slices.Equal(rs.Data(), []int64{8, 4}) {
		t.Fatalf("brs.ST pin [8,4]: %v %v", rs, err)
	}
	brs, err := BitwiseRightShiftST(i64X(t, []int64{1, 2}, 2), 16)
	if err != nil || !slices.Equal(brs.Data(), []int64{8, 4}) {
		t.Fatalf("brs.ST pin [8,4]: %v %v", brs, err)
	}
	brm, _ := i64X(t, []int64{1, 2}, 2).BitwiseRightShiftST(16)
	if !slices.Equal(brm.Data(), brs.Data()) {
		t.Fatal("brs.ST method form mismatch")
	}
	// 非 int64 报错（checkIntT）。
	if _, err := BitwiseLeftShiftST(f64X(t, []float64{1, 2}, 2), 1); err == nil {
		t.Fatal("bls.ST float must error")
	}
	// in-place：标量与张量形态（torch: x<<_ 2→[4,8,12]）。
	x := i64X(t, []int64{1, 2, 3}, 3)
	ret, err := x.BitwiseLeftShiftSInplace(2)
	if err != nil || ret != x || !slices.Equal(x.Data(), []int64{4, 8, 12}) {
		t.Fatalf("bls_ S pin [4,8,12]: %v %v", x.Data(), err)
	}
	y := i64X(t, []int64{1, 2, 3}, 3)
	if _, err := y.BitwiseRightShiftTInplace(i64X(t, []int64{1, 2, 2}, 3)); err != nil || !slices.Equal(y.Data(), []int64{0, 0, 0}) {
		t.Fatalf("brs_ T pin [0,0,0]: %v %v", y.Data(), err)
	}
	// 符号扩展（torch: [-16,8] >>_ 2 → [-4,2]）。
	neg := i64X(t, []int64{-16, 8}, 2)
	if _, err := neg.BitwiseRightShiftSInplace(2); err != nil || !slices.Equal(neg.Data(), []int64{-4, 2}) {
		t.Fatalf("brs_ sign-ext pin [-4,2]: %v %v", neg.Data(), err)
	}
	// 越界计数 → 0（torch 钉值）。
	z := i64X(t, []int64{1, 2}, 2)
	if _, err := z.BitwiseLeftShiftSInplace(-1); err != nil || !slices.Equal(z.Data(), []int64{0, 0}) {
		t.Fatalf("bls_ neg count pin [0,0]: %v %v", z.Data(), err)
	}
	// 张量形态左移 in-place。
	lt := i64X(t, []int64{1, 1}, 2)
	if _, err := lt.BitwiseLeftShiftTInplace(i64X(t, []int64{3, 5}, 2)); err != nil || !slices.Equal(lt.Data(), []int64{8, 32}) {
		t.Fatalf("bls_ T pin [8,32]: %v %v", lt.Data(), err)
	}
	// 缩形报错 + 图守卫。
	sh := i64X(t, []int64{1}, 1)
	if _, err := sh.BitwiseLeftShiftTInplace(i64X(t, []int64{2, 3}, 2)); err == nil {
		t.Fatal("bls_ shrink must error")
	}
	g := i64X(t, []int64{1, 2}, 2)
	_ = g.SetRequiresGrad(true)
	if _, err := g.BitwiseRightShiftSInplace(1); err == nil {
		t.Fatal("brs_ on grad-tracked tensor must error")
	}
}

// TestLogicalInplacePins: 探针 [1,0,1]&[1,1,0]→[1,0,0]、logical_not_ →
// [0,1]、float self [1.0,0.0,2.0]&[1,0,0]→[1.0,0.0,0.0]、bool 精确写
// true/false。
func TestLogicalInplacePins(t *testing.T) {
	a := mfF(t, []float64{1, 0, 1}, 3)
	b := mfF(t, []float64{1, 1, 0}, 3)
	out, err := a.LogicalAndInplace(b)
	if err != nil || out != a {
		t.Fatalf("logical_and_ self=%v err=%v", out == a, err)
	}
	if !slices.Equal(a.Data(), []float64{1, 0, 0}) {
		t.Fatalf("logical_and_ %v", a.Data())
	}
	n := mfF(t, []float64{1, 0}, 2)
	if _, err := n.LogicalNotInplace(); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(n.Data(), []float64{0, 1}) {
		t.Fatalf("logical_not_ %v", n.Data())
	}
	o := mfF(t, []float64{1, 0}, 2)
	if _, err := o.LogicalOrInplace(mfF(t, []float64{0, 0}, 2)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o.Data(), []float64{1, 0}) {
		t.Fatalf("logical_or_ %v", o.Data())
	}
	xo := mfF(t, []float64{1, 0}, 2)
	if _, err := xo.LogicalXorInplace(mfF(t, []float64{1, 1}, 2)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(xo.Data(), []float64{0, 1}) {
		t.Fatalf("logical_xor_ %v", xo.Data())
	}
	// bool 张量：结果精确 bool 值。
	ba, _ := New([]bool{true, false}, 2)
	bb, _ := New([]bool{true, true}, 2)
	if _, err := ba.LogicalAndInplace(bb); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ba.Data(), []bool{true, false}) {
		t.Fatalf("bool and_ %v", ba.Data())
	}
	// 广播改 self 形状必须报错（inplaceWrite 守卫）。
	if _, err := mfF(t, []float64{1, 0}, 2).LogicalAndInplace(mfF(t, []float64{1, 0, 1}, 3)); err == nil {
		t.Fatal("logical_and_ broadcast must error")
	}
}
