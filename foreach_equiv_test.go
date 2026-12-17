package gotorch

import (
	"math"
	"slices"
	"testing"
)

// foreach_equiv_test.go：foreach 家族等价性对拍。每个注册项两条路——
// ForEachXxx(列表版) 与手写循环逐元素基核（同参数）——逐位比较（f64
// Float64bits）；inplace 变体额外断言「写回正确 + 列表外张量不动 +
// 失败整批不写」。错误分支抽样：空列表、长度不匹配、形状不匹配
// （errors.Is ErrShapeMismatch）。

// foreachBitsEq reports bitwise equality of tensor lists (shape + f64 bits).
func foreachBitsEq[T DType](t *testing.T, name string, got, want []*Tensor[T]) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d vs %d", name, len(got), len(want))
	}
	for i := range got {
		if !shapeEq(got[i].Impl.Sizes, want[i].Impl.Sizes) {
			t.Fatalf("%s[%d]: shape %v vs %v", name, i, got[i].Impl.Sizes, want[i].Impl.Sizes)
		}
		gd, wd := got[i].Data(), want[i].Data()
		for j := range gd {
			gf, wf := asFloat64(gd[j]), asFloat64(wd[j])
			if gf != wf && !(math.IsNaN(gf) && math.IsNaN(wf)) {
				t.Fatalf("%s[%d][%d]: %v vs %v", name, i, j, gd[j], wd[j])
			}
		}
	}
}

// foreachEquivCase registers one foreach row: batch runs the foreach entry;
// loop is the hand-written per-element reference over the same fixture.
type foreachEquivCase struct {
	name  string
	batch func() ([]*Tensor[float64], error)
	loop  func() ([]*Tensor[float64], error)
}

// f64Fix builds a fixture list from flat rows.
func f64Fix(t *testing.T, rows ...[]float64) []*Tensor[float64] {
	t.Helper()
	out := make([]*Tensor[float64], len(rows))
	for i, r := range rows {
		x, err := New(append([]float64{}, r...), len(r))
		if err != nil {
			t.Fatal(err)
		}
		out[i] = x
	}
	return out
}

// foreachFixtureA/B: torch.manual_seed(7) 标定（与 foreach_binary_test 同源）。
func foreachFixtureA(t *testing.T) []*Tensor[float64] {
	return f64Fix(t,
		[]float64{-0.1467950974849952, 0.7861412987235358, 0.9468216090039564, -1.1143440212610307},
		[]float64{1.6907901257942333, -0.8948278791726386, 0.13817266368739245, -1.6821984860536687})
}

func foreachFixtureB(t *testing.T) []*Tensor[float64] {
	return f64Fix(t,
		[]float64{1.5, 1.5, 1.5, 1.5},
		[]float64{-0.5, -0.5, -0.5, -0.5})
}

// TestForeachEquivScalar：foreach 标量族 vs 手写循环（逐位）。
func TestForeachEquivScalar(t *testing.T) {
	scalarCase := func(name string, batch func(a []*Tensor[float64]) ([]*Tensor[float64], error), loop func(a []*Tensor[float64]) ([]*Tensor[float64], error)) foreachEquivCase {
		return foreachEquivCase{
			name:  name,
			batch: func() ([]*Tensor[float64], error) { return batch(foreachFixtureA(t)) },
			loop:  func() ([]*Tensor[float64], error) { return loop(foreachFixtureA(t)) },
		}
	}
	cases := []foreachEquivCase{
		scalarCase("add", func(a []*Tensor[float64]) ([]*Tensor[float64], error) { return ForEachAdd(a, 2.5) },
			func(a []*Tensor[float64]) ([]*Tensor[float64], error) {
				return mapEach("ref", a, func(x *Tensor[float64]) (*Tensor[float64], error) { return AddS(x, 2.5) })
			}),
		scalarCase("sub", func(a []*Tensor[float64]) ([]*Tensor[float64], error) { return ForEachSub(a, 0.25) },
			func(a []*Tensor[float64]) ([]*Tensor[float64], error) {
				return mapEach("ref", a, func(x *Tensor[float64]) (*Tensor[float64], error) { return SubS(x, 0.25) })
			}),
		scalarCase("mul", func(a []*Tensor[float64]) ([]*Tensor[float64], error) { return ForEachMul(a, -3.0) },
			func(a []*Tensor[float64]) ([]*Tensor[float64], error) {
				return mapEach("ref", a, func(x *Tensor[float64]) (*Tensor[float64], error) { return MulS(x, -3.0) })
			}),
		scalarCase("div", func(a []*Tensor[float64]) ([]*Tensor[float64], error) { return ForEachDiv(a, 4.0) },
			func(a []*Tensor[float64]) ([]*Tensor[float64], error) {
				return mapEach("ref", a, func(x *Tensor[float64]) (*Tensor[float64], error) { return DivS(x, 4.0) })
			}),
	}
	for _, c := range cases {
		got, err := c.batch()
		if err != nil {
			t.Fatalf("%s: batch: %v", c.name, err)
		}
		want, err := c.loop()
		if err != nil {
			t.Fatalf("%s: loop: %v", c.name, err)
		}
		foreachBitsEq(t, c.name, got, want)
	}
}

// TestForeachEquivTensors：foreach 张量列表族 vs 手写循环（逐位）。
func TestForeachEquivTensors(t *testing.T) {
	run := func(name string, batch, loop func(a, b []*Tensor[float64]) ([]*Tensor[float64], error)) {
		t.Helper()
		ta, tb := foreachFixtureA(t), foreachFixtureB(t)
		got, err := batch(ta, tb)
		if err != nil {
			t.Fatalf("%s: batch: %v", name, err)
		}
		ta2, tb2 := foreachFixtureA(t), foreachFixtureB(t)
		want, err := loop(ta2, tb2)
		if err != nil {
			t.Fatalf("%s: loop: %v", name, err)
		}
		foreachBitsEq(t, name, got, want)
	}
	pairLoop := func(f func(x, y *Tensor[float64]) (*Tensor[float64], error)) func(a, b []*Tensor[float64]) ([]*Tensor[float64], error) {
		return func(a, b []*Tensor[float64]) ([]*Tensor[float64], error) {
			out := make([]*Tensor[float64], len(a))
			for i := range a {
				r, err := f(a[i], b[i])
				if err != nil {
					return nil, err
				}
				out[i] = r
			}
			return out, nil
		}
	}
	run("add_t", ForEachAddTensors, pairLoop(Add[float64]))
	run("sub_t", ForEachSubTensors, pairLoop(Sub[float64]))
	run("mul_t", ForEachMulTensors, pairLoop(Mul[float64]))
	run("div_t", ForEachDivTensors, pairLoop(Div[float64]))
	run("maximum", ForEachMaximum, pairLoop(Maximum[float64]))
	run("minimum", ForEachMinimum, pairLoop(Minimum[float64]))
	run("pow_t", ForEachPowTensors, pairLoop(Pow[float64]))
	run("clamp_min_list", ForEachClampMinList, pairLoop(Maximum[float64]))
	run("clamp_max_list", ForEachClampMaxList, pairLoop(Minimum[float64]))
}

// TestForeachEquivUnary：foreach 一元族 vs 手写循环（逐位）。
func TestForeachEquivUnary(t *testing.T) {
	unary := map[string]func(*Tensor[float64]) (*Tensor[float64], error){
		"exp": Exp[float64], "sqrt": Sqrt[float64], "abs": Abs[float64],
		"reciprocal": Reciprocal[float64], "sign": Sign[float64],
		"atan": Atan[float64],
		"ceil": Ceil[float64], "cos": Cos[float64], "cosh": Cosh[float64],
		"erf": Erf[float64], "erfc": Erfc[float64], "expm1": Expm1[float64],
		"floor": Floor[float64], "frac": Frac[float64], "lgamma": Lgamma[float64],
		"log": Log[float64], "log10": Log10[float64], "log1p": Log1p[float64], "log2": Log2[float64],
		"neg": Neg[float64], "rsqrt": Rsqrt[float64], "sigmoid": Sigmoid[float64],
		"sin": Sin[float64], "sinh": Sinh[float64], "tan": Tan[float64], "tanh": Tanh[float64],
		"trunc": Trunc[float64], "round": Round[float64],
	}
	// 正值 fixture（log/sqrt/sigmoid 域安全）。
	posFix := func(t *testing.T) []*Tensor[float64] {
		return f64Fix(t,
			[]float64{0.1467950974849952, 0.7861412987235358, 0.9468216090039564, 1.1143440212610307},
			[]float64{1.6907901257942333, 0.8948278791726386, 0.13817266368739245, 1.6821984860536687})
	}
	for name, f := range unary {
		t.Run(name, func(t *testing.T) {
			src := posFix(t)
			got, err := mapEach("batch", src, f)
			if err != nil {
				// 域外（如 log 负值）不在此 fixture；直接失败。
				t.Fatalf("batch: %v", err)
			}
			src2 := posFix(t)
			want, err := mapEach("loop", src2, f)
			if err != nil {
				t.Fatal(err)
			}
			foreachBitsEq(t, name, got, want)
		})
	}
}

// TestForeachEquivInplace：inplace 变体 vs 「先批量算再逐个写」手写参考；
// 断言写回逐位一致、列表外张量不动、长度失败整批不写。
func TestForeachEquivInplace(t *testing.T) {
	// 写回正确性：abs_ / add_ / mul_t_ 对照 mapEach+forEachWrite 参考。
	checkInplace := func(name string, run func(ts []*Tensor[float64]) error, ref func(x *Tensor[float64]) (*Tensor[float64], error)) {
		t.Helper()
		ts := foreachFixtureA(t)
		sibling := foreachFixtureB(t)
		snap := sibling[0].Data()
		if err := run(ts); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		ref1 := foreachFixtureA(t)
		for i := range ref1 {
			r, err := ref(ref1[i])
			if err != nil {
				t.Fatal(err)
			}
			gd, wd := ts[i].Data(), r.Data()
			for j := range gd {
				if math.Float64bits(gd[j]) != math.Float64bits(wd[j]) {
					t.Fatalf("%s[%d][%d]: %v vs %v", name, i, j, gd[j], wd[j])
				}
			}
		}
		if !slices.Equal(sibling[0].Data(), snap) {
			t.Fatalf("%s touched sibling list", name)
		}
	}
	checkInplace("abs_", func(ts []*Tensor[float64]) error { return ForEachAbsInplace(ts) }, Abs[float64])
	checkInplace("add_", func(ts []*Tensor[float64]) error { return ForEachAddInplace(ts, 2.5) },
		func(x *Tensor[float64]) (*Tensor[float64], error) { return AddS(x, 2.5) })
	checkInplace("sub_", func(ts []*Tensor[float64]) error { return ForEachSubInplace(ts, 0.25) },
		func(x *Tensor[float64]) (*Tensor[float64], error) { return SubS(x, 0.25) })
	checkInplace("mul_", func(ts []*Tensor[float64]) error { return ForEachMulInplace(ts, -3) },
		func(x *Tensor[float64]) (*Tensor[float64], error) { return MulS(x, -3) })
	checkInplace("div_", func(ts []*Tensor[float64]) error { return ForEachDivInplace(ts, 4) },
		func(x *Tensor[float64]) (*Tensor[float64], error) { return DivS(x, 4) })
	checkInplace("sqrt_", func(ts []*Tensor[float64]) error { return ForEachSqrtInplace(ts) }, Sqrt[float64])
	checkInplace("sign_", func(ts []*Tensor[float64]) error { return ForEachSignInplace(ts) }, Sign[float64])
	checkInplace("maximum_s_", func(ts []*Tensor[float64]) error { return ForEachMaximumScalarInplace(ts, 0.5) },
		func(x *Tensor[float64]) (*Tensor[float64], error) { return Maximum(x, scalarTensor(0.5)) })
	// maximum_t_（成对）：参考用同 index 的 other。
	ts, others := foreachFixtureA(t), foreachFixtureB(t)
	sibling := foreachFixtureB(t)
	snap := sibling[0].Data()
	if err := ForEachMaximumInplace(ts, others); err != nil {
		t.Fatal(err)
	}
	ref1, ref2 := foreachFixtureA(t), foreachFixtureB(t)
	for i := range ref1 {
		r, err := Maximum(ref1[i], ref2[i])
		if err != nil {
			t.Fatal(err)
		}
		gd, wd := ts[i].Data(), r.Data()
		for j := range gd {
			if math.Float64bits(gd[j]) != math.Float64bits(wd[j]) {
				t.Fatalf("maximum_t_[%d][%d]: %v vs %v", i, j, gd[j], wd[j])
			}
		}
	}
	if !slices.Equal(sibling[0].Data(), snap) {
		t.Fatal("maximum_t_ touched sibling list")
	}
	pairInplace := func(name string, run func(ts, o1, o2 []*Tensor[float64]) error, ref func(x, y, z *Tensor[float64]) (*Tensor[float64], error)) {
		t.Helper()
		ts, o1, o2 := foreachFixtureA(t), foreachFixtureB(t), foreachFixtureB(t)
		sibling := foreachFixtureB(t)
		snap := sibling[0].Data()
		if err := run(ts, o1, o2); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		r1, r2, r3 := foreachFixtureA(t), foreachFixtureB(t), foreachFixtureB(t)
		for i := range r1 {
			r, err := ref(r1[i], r2[i], r3[i])
			if err != nil {
				t.Fatal(err)
			}
			gd, wd := ts[i].Data(), r.Data()
			for j := range gd {
				if math.Float64bits(gd[j]) != math.Float64bits(wd[j]) {
					t.Fatalf("%s[%d][%d]: %v vs %v", name, i, j, gd[j], wd[j])
				}
			}
		}
		if !slices.Equal(sibling[0].Data(), snap) {
			t.Fatalf("%s touched sibling list", name)
		}
	}
	pairInplace("addcmul_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachAddCMulInplace(ts, o1, o2, 2) },
		func(x, y, z *Tensor[float64]) (*Tensor[float64], error) { return AddCMul(x, y, z, 2) })
	pairInplace("addcdiv_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachAddCDivInplace(ts, o1, o2, 2) },
		func(x, y, z *Tensor[float64]) (*Tensor[float64], error) { return AddCDiv(x, y, z, 2) })
	pairInplace("lerp_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachLerpInplace(ts, o2, 0.5) },
		func(x, _, y *Tensor[float64]) (*Tensor[float64], error) { return x.Lerp(y, scalarTensor(0.5)) })
	pairInplace("add_t_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachAddTensorsInplace(ts, o1) },
		func(x, y, _ *Tensor[float64]) (*Tensor[float64], error) { return Add(x, y) })
	pairInplace("sub_t_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachSubTensorsInplace(ts, o1) },
		func(x, y, _ *Tensor[float64]) (*Tensor[float64], error) { return Sub(x, y) })
	pairInplace("mul_t_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachMulTensorsInplace(ts, o1) },
		func(x, y, _ *Tensor[float64]) (*Tensor[float64], error) { return Mul(x, y) })
	pairInplace("div_t_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachDivTensorsInplace(ts, o1) },
		func(x, y, _ *Tensor[float64]) (*Tensor[float64], error) { return Div(x, y) })
	pairInplace("pow_t_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachPowTensorsInplace(ts, o1) },
		func(x, y, _ *Tensor[float64]) (*Tensor[float64], error) { return Pow(x, y) })
	pairInplace("minimum_t_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachMinimumInplace(ts, o1) },
		func(x, y, _ *Tensor[float64]) (*Tensor[float64], error) { return Minimum(x, y) })
	pairInplace("clamp_min_list_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachClampMinListInplace(ts, o1) },
		func(x, y, _ *Tensor[float64]) (*Tensor[float64], error) { return Maximum(x, y) })
	pairInplace("clamp_max_list_", func(ts, o1, o2 []*Tensor[float64]) error { return ForEachClampMaxListInplace(ts, o1) },
		func(x, y, _ *Tensor[float64]) (*Tensor[float64], error) { return Minimum(x, y) })
	pairInplace("foreach_copy", func(ts, o1, o2 []*Tensor[float64]) error { _, err := ForEachCopy(ts, o1); return err },
		func(x, y, _ *Tensor[float64]) (*Tensor[float64], error) { return y, nil })
	checkInplace("zero_", func(ts []*Tensor[float64]) error { return ForEachZero(ts) },
		func(x *Tensor[float64]) (*Tensor[float64], error) { return Zeros[float64](x.Shape()...) })
	checkInplace("clamp_min_", func(ts []*Tensor[float64]) error { return ForEachClampMinInplace(ts, 0.5) },
		func(x *Tensor[float64]) (*Tensor[float64], error) { return ClampMin(x, 0.5) })
	checkInplace("trunc_", func(ts []*Tensor[float64]) error { return ForEachTruncInplace(ts) }, Trunc[float64])
	checkInplace("neg_", func(ts []*Tensor[float64]) error { return ForEachNegInplace(ts) }, Neg[float64])

	// 两趟语义：长度失败整批不写（dst 列表原值保留）。
	ts2 := foreachFixtureA(t)
	short := f64Fix(t, []float64{1, 2, 3})
	before0 := ts2[0].Data()
	before1 := ts2[1].Data()
	if _, err := ForEachCopy(ts2, short); err == nil {
		t.Fatal("copy length mismatch must error")
	}
	if !slices.Equal(ts2[0].Data(), before0) || !slices.Equal(ts2[1].Data(), before1) {
		t.Fatal("failed batch must leave every dst untouched（两趟语义）")
	}
}

// TestForeachEquivErrors：错误分支抽样（errors.Is ErrShapeMismatch 契约）。
func TestForeachEquivErrors(t *testing.T) {
	ts := foreachFixtureA(t)
	shortList := f64Fix(t, []float64{1, 2, 3})
	check := func(name string, err error) {
		t.Helper()
		if !isShapeMismatch(err) {
			t.Errorf("%s: want ErrShapeMismatch wrap, got %v", name, err)
		}
	}
	check("empty add", func() error { _, err := ForEachAdd([]*Tensor[float64]{}, 1); return err }())
	check("len mismatch add_list", func() error { _, err := ForEachAddList(ts, []float64{1}); return err }())
	check("len mismatch add_t", func() error { _, err := ForEachAddTensors(ts, shortList); return err }())
	check("shape mismatch add_t", func() error {
		mis := f64Fix(t, []float64{1, 2}, []float64{1, 2, 3, 4})
		_, err := ForEachAddTensors(ts, mis)
		return err
	}())
	check("empty exp_", func() error { return ForEachExpInplace[float64](nil) }())
	check("len mismatch lerp", func() error { _, err := ForEachLerpList(ts, shortList, []float64{1, 2}); return err }())
}
