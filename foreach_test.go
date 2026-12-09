package gotorch

import (
	"math"
	"slices"
	"testing"
)

// foreach_test.go：torch._foreach_* 批量算子族。
// 钉值来源：torch 2.12.1（wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3，
// torch.manual_seed(7)，float64，A=randn(2,3) B=randn(4)），生成脚本见 PR 描述。
// 容差：显式写在用例里（1e-12 绝对，标量锚 1e-9）。

func foreachFixture(t *testing.T) ([]*Tensor[float64], []*Tensor[float64]) {
	t.Helper()
	a, err := New([]float64{
		-0.1467950974849952, 0.7861412987235358, 0.9468216090039564,
		-1.1143440212610307, 1.6907901257942333, -0.8948278791726386,
	}, 2, 3)
	if err != nil {
		t.Fatalf("fixture A: %v", err)
	}
	b, err := New([]float64{
		-0.3556250270062136, 1.2323857451651945, 0.13817266368739245, -1.6821984860536687,
	}, 4)
	if err != nil {
		t.Fatalf("fixture B: %v", err)
	}
	// 广播/非连续视图：检查写入与读取都走逻辑序。
	aView, err := a.View(3, 2)
	if err != nil {
		t.Fatalf("fixture view: %v", err)
	}
	aView, err = aView.Transpose(0, 1)
	if err != nil {
		t.Fatalf("fixture transpose: %v", err)
	}
	return []*Tensor[float64]{a, b}, []*Tensor[float64]{aView, b}
}

// foreachWant builds want rows: the first row is 2x3 (torch fixture A shape),
// later rows are 1-D. Pass first23=true for a 2x3 first row.
func foreachWant(t *testing.T, rows ...[]float64) []*Tensor[float64] {
	t.Helper()
	out := make([]*Tensor[float64], len(rows))
	for i, r := range rows {
		var tt *Tensor[float64]
		var err error
		if i == 0 {
			tt, err = New(r, 2, 3)
		} else {
			tt, err = New(r, len(r))
		}
		if err != nil {
			t.Fatalf("want row %d: %v", i, err)
		}
		out[i] = tt
	}
	return out
}

// foreachWantScalar builds all-1-D want rows (single-tensor rows, e.g. norms).
func foreachWantScalar(t *testing.T, rows ...[]float64) []*Tensor[float64] {
	t.Helper()
	out := make([]*Tensor[float64], len(rows))
	for i, r := range rows {
		tt, err := New(r) // 0-dim scalar (Numel 1, sizes nil) like torch._foreach_norm
		if err != nil {
			t.Fatalf("want row %d: %v", i, err)
		}
		out[i] = tt
	}
	return out
}

func foreachCheck[T DType](t *testing.T, name string, got, want []*Tensor[T], tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: list length %d vs %d", name, len(got), len(want))
	}
	for i := range got {
		if !shapeEq(got[i].impl.sizes, want[i].impl.sizes) {
			t.Fatalf("%s[%d]: shape %v vs %v", name, i, got[i].impl.sizes, want[i].impl.sizes)
		}
		gd := got[i].Data()
		for j := range gd {
			gf := asFloat64(gd[j])
			if math.Abs(gf-asFloat64(want[i].Data()[j])) > tol {
				t.Fatalf("%s[%d][%d]: %v vs want %v (tol %v)", name, i, j, gd[j], want[i].Data()[j], tol)
			}
		}
	}
}

// foreachBaseline is the torch.manual_seed(7) float64 fixture.
func foreachBaseline(t *testing.T) []*Tensor[float64] {
	t.Helper()
	ts, _ := foreachFixture(t)
	return ts
}

const foreachTol = 1e-12

// add_s [[1.8532049025150048, 2.786141298723536, 2.9468216090039565], [0.8856559787389693, 3.6907901257942335, 1.1051721208273615]],
// [1.6443749729937864, 3.2323857451651943, 2.1381726636873926, 0.31780151394633127]
func TestForEachAddScalar(t *testing.T) {
	ts := foreachBaseline(t)
	got, err := ForEachAdd(ts, 2.0)
	if err != nil {
		t.Fatalf("ForEachAdd: %v", err)
	}
	want := foreachWant(t,
		[]float64{1.8532049025150048, 2.786141298723536, 2.9468216090039565, 0.8856559787389693, 3.6907901257942335, 1.1051721208273615},
		[]float64{1.6443749729937864, 3.2323857451651943, 2.1381726636873926, 0.31780151394633127})
	foreachCheck(t, "add_s", got, want, foreachTol)
	// 原地版生效且返回前列表其余张量不变（B 被 add 后 A 不回读污染）。
	src := foreachBaseline(t)
	snapshot := src[1].Data()
	if err := ForEachAddInplace(src[:1], 2.0); err != nil {
		t.Fatalf("ForEachAddInplace: %v", err)
	}
	foreachCheck(t, "add_s inplace", src[:1], want[:1], foreachTol)
	if !slices.Equal(src[1].Data(), snapshot) {
		t.Fatal("inplace add touched sibling tensor")
	}
	// in-place 后数据确实写进原 storage（New 共享底层数组）。
	if src[0].Data()[0] != 1.8532049025150048 {
		t.Fatalf("inplace add did not write storage: %v", src[0].Data()[0])
	}
}

// 标量列表 variant：add_l / sub_l / mul_l / div_l。
func TestForEachArithScalarList(t *testing.T) {
	ts := foreachBaseline(t)
	got, err := ForEachAddList(ts, []float64{10.0, -0.5})
	if err != nil {
		t.Fatalf("add_l: %v", err)
	}
	foreachCheck(t, "add_l", got, foreachWant(t,
		[]float64{9.853204902515005, 10.786141298723535, 10.946821609003957, 8.885655978738969, 11.690790125794233, 9.105172120827362},
		[]float64{-0.8556250270062136, 0.7323857451651945, -0.36182733631260755, -2.182198486053669}), foreachTol)

	got, err = ForEachSubList(ts, []float64{0.5, -1.5})
	if err != nil {
		t.Fatalf("sub_l: %v", err)
	}
	foreachCheck(t, "sub_l", got, foreachWant(t,
		[]float64{-0.6467950974849952, 0.2861412987235358, 0.4468216090039564, -1.6143440212610307, 1.1907901257942333, -1.3948278791726385},
		[]float64{1.1443749729937864, 2.7323857451651943, 1.6381726636873926, -0.18219848605366873}), foreachTol)

	got, err = ForEachMulList(ts, []float64{2.0, -3.0})
	if err != nil {
		t.Fatalf("mul_l: %v", err)
	}
	foreachCheck(t, "mul_l", got, foreachWant(t,
		[]float64{-0.2935901949699904, 1.5722825974470716, 1.8936432180079128, -2.2286880425220614, 3.3815802515884665, -1.7896557583452772},
		[]float64{1.066875081018641, -3.6971572354955837, -0.41451799106217735, 5.046595458161006}), foreachTol)

	got, err = ForEachDivList(ts, []float64{2.0, 4.0})
	if err != nil {
		t.Fatalf("div_l: %v", err)
	}
	foreachCheck(t, "div_l", got, foreachWant(t,
		[]float64{-0.0733975487424976, 0.3930706493617679, 0.4734108045019782, -0.5571720106305154, 0.8453950628971166, -0.4474139395863193},
		[]float64{-0.0889062567515534, 0.3080964362912986, 0.03454316592184811, -0.4205496215134172}), foreachTol)

	// 长度不匹配：整批拒绝。
	if _, err := ForEachAddList(ts, []float64{1.0}); err == nil {
		t.Fatal("add list length mismatch: want error")
	}
	// 单标量 vs 标量列表区分：len-1 列表严格拒绝（torch ScalarList overload
	// 要求等长，不用短列表广播；单标量走 ForEachAdd）。
	if _, err := ForEachAddList(ts, []float64{100.0}); err == nil {
		t.Fatal("len-1 scalar list on 2 tensors: want error")
	}
}

// 张量列表 variant（含 in-place）：torch pin add_t_inplace。
func TestForEachArithTensors(t *testing.T) {
	ts := foreachBaseline(t)
	others := foreachWant(t,
		[]float64{1.5, 1.5, 1.5, 1.5, 1.5, 1.5},
		[]float64{-0.5, -0.5, -0.5, -0.5})
	got, err := ForEachAddTensors(ts, others)
	if err != nil {
		t.Fatalf("add_t: %v", err)
	}
	foreachCheck(t, "add_t", got, foreachWant(t,
		[]float64{1.3532049025150048, 2.286141298723536, 2.4468216090039565, 0.3856559787389693, 3.1907901257942335, 0.6051721208273614},
		[]float64{-0.8556250270062136, 0.7323857451651945, -0.36182733631260755, -2.182198486053669}), foreachTol)

	// in-place 写入（torch._foreach_add_ pin 同值）。
	dst := foreachBaseline(t)
	if err := ForEachAddTensorsInplace(dst, others); err != nil {
		t.Fatalf("add_t inplace: %v", err)
	}
	foreachCheck(t, "add_t inplace", dst, foreachWant(t,
		[]float64{1.3532049025150048, 2.286141298723536, 2.4468216090039565, 0.3856559787389693, 3.1907901257942335, 0.6051721208273614},
		[]float64{-0.8556250270062136, 0.7323857451651945, -0.36182733631260755, -2.182198486053669}), foreachTol)

	// sub/mul/div 张量变体：与单算子循环对照（手动循环参考）。
	other := foreachWant(t,
		[]float64{0.1, -0.2, 0.3, -0.4, 0.5, -0.6},
		[]float64{2, 1, 0.5, 0.25})
	got, err = ForEachSubTensors(ts, other)
	if err != nil {
		t.Fatalf("sub_t: %v", err)
	}
	for i := range ts {
		ref, err := Sub(ts[i], other[i])
		if err != nil {
			t.Fatalf("sub ref: %v", err)
		}
		foreachCheck(t, "sub_t ref", got[i:i+1], []*Tensor[float64]{ref}, foreachTol)
	}
	got, err = ForEachMulTensors(ts, other)
	if err != nil {
		t.Fatalf("mul_t: %v", err)
	}
	got, err = ForEachDivTensors(ts, other)
	if err != nil {
		t.Fatalf("div_t: %v", err)
	}
	for i := range ts {
		ref, err := Div(ts[i], other[i])
		if err != nil {
			t.Fatalf("div ref: %v", err)
		}
		foreachCheck(t, "div_t ref", got[i:i+1], []*Tensor[float64]{ref}, foreachTol)
	}
	// 对内形状不一致报错。
	if _, err := ForEachAddTensors(ts, []*Tensor[float64]{MustNew[float64](t, 2, 3), MustNew[float64](t, 3)}); err == nil {
		t.Fatal("pair shape mismatch: want error")
	}
}

// MustNew builds a constant tensor for negative-path tests.
func MustNew[T DType](t *testing.T, n ...int) *Tensor[T] {
	t.Helper()
	numel := 1
	for _, d := range n {
		numel *= d
	}
	data := make([]T, numel)
	tt, err := New(data, n...)
	if err != nil {
		t.Fatalf("MustNew: %v", err)
	}
	return tt
}

// addcmul/addcdiv 三变体，钉值（torch f64，手工列表）。
func TestForEachAddCMulAddCDiv(t *testing.T) {
	mk := func(rows ...[]float64) []*Tensor[float64] { return foreachWant(t, rows...) }
	inputs := mk(
		[]float64{10, 20, 30, 40, 50, 60},
		[]float64{7, 8, 9, 10})
	t1 := mk(
		[]float64{1, -2, 3, 0, 4, -5},
		[]float64{2, -1, 0, 3})
	t2 := mk(
		[]float64{0.5, 1, -1, 2, -0.5, 1},
		[]float64{1, 2, -1, 0.5})

	got, err := ForEachAddCMul(inputs, t1, t2, 2.0)
	if err != nil {
		t.Fatalf("addcmul scalar: %v", err)
	}
	foreachCheck(t, "addcmul_s", got, mk(
		[]float64{11, 16, 24, 40, 46, 50},
		[]float64{11, 4, 9, 13}), 0)

	got, err = ForEachAddCMulList(inputs, t1, t2, []float64{0.5, -1.0})
	if err != nil {
		t.Fatalf("addcmul list: %v", err)
	}
	foreachCheck(t, "addcmul_l", got, mk(
		[]float64{10.25, 19, 28.5, 40, 49, 57.5},
		[]float64{5, 10, 9, 8.5}), foreachTol)

	wv := foreachWantScalar(t, []float64{2}, []float64{3})
	got, err = ForEachAddCMulTensors(inputs, t1, t2, wv)
	if err != nil {
		t.Fatalf("addcmul tensor: %v", err)
	}
	foreachCheck(t, "addcmul_t", got, mk(
		[]float64{11, 16, 24, 40, 46, 50},
		[]float64{13, 2, 9, 14.5}), 0)

	got, err = ForEachAddCDiv(inputs, t1, t2, 2.0)
	if err != nil {
		t.Fatalf("addcdiv scalar: %v", err)
	}
	foreachCheck(t, "addcdiv_s", got, mk(
		[]float64{14, 16, 24, 40, 34, 50},
		[]float64{11, 7, 9, 22}), 0)

	got, err = ForEachAddCDivList(inputs, t1, t2, []float64{0.5, -1.0})
	if err != nil {
		t.Fatalf("addcdiv list: %v", err)
	}
	foreachCheck(t, "addcdiv_l", got, mk(
		[]float64{11, 19, 28.5, 40, 46, 57.5},
		[]float64{5, 8.5, 9, 4}), foreachTol)

	got, err = ForEachAddCDivTensors(inputs, t1, t2, wv)
	if err != nil {
		t.Fatalf("addcdiv tensor: %v", err)
	}
	foreachCheck(t, "addcdiv_t", got, mk(
		[]float64{14, 16, 24, 40, 34, 50},
		[]float64{13, 6.5, 9, 28}), 0)

	// 长度不匹配。
	if _, err := ForEachAddCMul(inputs, t1[:1], t2, 1.0); err == nil {
		t.Fatal("addcmul length mismatch: want error")
	}
}

// clamp / lerp：钉值 torch f64。
func TestForEachClampLerp(t *testing.T) {
	ts := foreachBaseline(t)
	lo := -0.2
	got, err := ForEachClampMin(ts, lo)
	if err != nil {
		t.Fatalf("clampmin: %v", err)
	}
	foreachCheck(t, "clampmin", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0.7861412987235358, 0.9468216090039564, -0.2, 1.6907901257942333, -0.2},
		[]float64{-0.2, 1.2323857451651945, 0.13817266368739245, -0.2}), foreachTol)

	got, err = ForEachClampMax(ts, 0.4)
	if err != nil {
		t.Fatalf("clampmax: %v", err)
	}
	foreachCheck(t, "clampmax", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0.4, 0.4, -1.1143440212610307, 0.4, -0.8948278791726386},
		[]float64{-0.3556250270062136, 0.4, 0.13817266368739245, -1.6821984860536687}), foreachTol)

	got, err = ForEachClampMinMax(ts, -0.3, 0.5)
	if err != nil {
		t.Fatalf("clamp: %v", err)
	}
	foreachCheck(t, "clamp", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0.5, 0.5, -0.3, 0.5, -0.3},
		[]float64{-0.3, 0.5, 0.13817266368739245, -0.3}), foreachTol)

	ends := foreachWant(t,
		[]float64{0, 0, 0, 0, 0, 0},
		[]float64{0, 0, 0, 0})
	got, err = ForEachLerp(ts, ends, 0.25)
	if err != nil {
		t.Fatalf("lerp scalar: %v", err)
	}
	foreachCheck(t, "lerp_s", got, foreachWant(t,
		[]float64{-0.1100963231137464, 0.5896059740426518, 0.7101162067529673, -0.835758015945773, 1.268092594345675, -0.671120909379479},
		[]float64{-0.26671877025466023, 0.9242893088738959, 0.10362949776554434, -1.2616488645402515}), foreachTol)

	got, err = ForEachLerpList(ts, ends, []float64{0.25, 0.5})
	if err != nil {
		t.Fatalf("lerp list: %v", err)
	}
	foreachCheck(t, "lerp_l", got, foreachWant(t,
		[]float64{-0.1100963231137464, 0.5896059740426518, 0.7101162067529673, -0.835758015945773, 1.268092594345675, -0.671120909379479},
		[]float64{-0.1778125135031068, 0.6161928725825973, 0.06908633184369622, -0.8410992430268344}), foreachTol)

	// 张量列表权重（torch._foreach_lerp.Tensor 对内广播；Go 严格同形）。
	w2 := foreachWant(t,
		[]float64{0.25, 0.25, 0.25, 0.25, 0.25, 0.25},
		[]float64{0.5, 0.5, 0.5, 0.5})
	got, err = ForEachLerpTensors(ts, ends, w2)
	if err != nil {
		t.Fatalf("lerp tensor: %v", err)
	}
	foreachCheck(t, "lerp_t", got, foreachWant(t,
		[]float64{-0.1100963231137464, 0.5896059740426518, 0.7101162067529673, -0.835758015945773, 1.268092594345675, -0.671120909379479},
		[]float64{-0.1778125135031068, 0.6161928725825973, 0.06908633184369622, -0.8410992430268344}), foreachTol)
}

// copy/zero：copy_ 钉值 = 源内容；zero_ 全零。
func TestForEachCopyZero(t *testing.T) {
	ts := foreachBaseline(t)
	dst := foreachWant(t,
		[]float64{9, 9, 9, 9, 9, 9},
		[]float64{9, 9, 9, 9})
	got, err := ForEachCopy(dst, ts)
	if err != nil {
		t.Fatalf("copy: %v", err)
	}
	foreachCheck(t, "copy_", got, ts, foreachTol)
	if !slices.Equal(dst[0].Data(), ts[0].Data()) {
		t.Fatal("copy_ must alias/overwrite dst storage")
	}
	// 形状不一致整批拒绝且不写。
	d20, _ := New([]float64{1, 2}, 2)
	d21, _ := New([]float64{3}, 1)
	dst2 := []*Tensor[float64]{d20, d21}
	if _, err := ForEachCopy(dst2, ts); err == nil {
		t.Fatal("copy shape mismatch: want error")
	}
	if dst2[0].Data()[0] != 1 {
		t.Fatal("failed copy must not write")
	}

	zs := foreachBaseline(t)
	if err := ForEachZero(zs); err != nil {
		t.Fatalf("zero: %v", err)
	}
	for i, z := range zs {
		for j := range z.Data() {
			if z.Data()[j] != 0 {
				t.Fatalf("zero_[%d][%d]=%v", i, j, z.Data()[j])
			}
		}
	}
	if err := ForEachZero[float64](nil); err == nil {
		t.Fatal("empty list: want error")
	}
}

// 一元批量 + in-place。
func TestForEachUnary(t *testing.T) {
	ts := foreachBaseline(t)
	got, err := ForEachExp(ts)
	if err != nil {
		t.Fatalf("exp: %v", err)
	}
	foreachCheck(t, "exp", got, foreachWant(t,
		[]float64{0.8634708866474348, 2.1949105603933465, 2.5775043098284103, 0.32813045491846066, 5.423764468760887, 0.40867793457175833},
		[]float64{0.7007353278017706, 3.4294014623053215, 1.1481737810788637, 0.18596468552691572}), foreachTol)

	abs := foreachWant(t,
		[]float64{0.1467950974849952, 0.7861412987235358, 0.9468216090039564, 1.1143440212610307, 1.6907901257942333, 0.8948278791726386},
		[]float64{0.3556250270062136, 1.2323857451651945, 0.13817266368739245, 1.6821984860536687})
	got, err = ForEachAbs(ts)
	if err != nil {
		t.Fatalf("abs: %v", err)
	}
	foreachCheck(t, "abs", got, abs, foreachTol)

	got, err = ForEachSqrt(abs)
	if err != nil {
		t.Fatalf("sqrt: %v", err)
	}
	foreachCheck(t, "sqrt", got, foreachWant(t,
		[]float64{0.383138483429941, 0.8866460955327868, 0.9730475882524742, 1.0556249434628904, 1.300303859024587, 0.9459534233632428},
		[]float64{0.5963430447370152, 1.1101287065764918, 0.3717158372835256, 1.2969959468146648}), foreachTol)

	got, err = ForEachReciprocal(ts)
	if err != nil {
		t.Fatalf("recip: %v", err)
	}
	foreachCheck(t, "recip", got, foreachWant(t,
		[]float64{-6.812216600777257, 1.2720359579425586, 1.0561651640502656, -0.8973889399687943, 0.591439460607365, -1.1175333528103795},
		[]float64{-2.811950577321229, 0.8114342476964918, 7.237321575144859, -0.5944601711929588}), foreachTol)

	got, err = ForEachSign(ts)
	if err != nil {
		t.Fatalf("sign: %v", err)
	}
	foreachCheck(t, "sign", got, foreachWant(t,
		[]float64{-1, 1, 1, -1, 1, -1},
		[]float64{-1, 1, 1, -1}), 0)

	// in-place：abs_ 写回且其余不动。
	src := foreachBaseline(t)
	snap := src[1].Data()
	if err := ForEachAbsInplace(src[:1]); err != nil {
		t.Fatalf("abs inplace: %v", err)
	}
	foreachCheck(t, "abs_", src[:1], abs[:1], foreachTol)
	if !slices.Equal(src[1].Data(), snap) {
		t.Fatal("abs_ touched sibling tensor")
	}
	if err := ForEachExpInplace[float64](nil); err == nil {
		t.Fatal("exp_ empty: want error")
	}
}

// 双列表 max/min + norm。
func TestForEachMinMaxNorm(t *testing.T) {
	ts := foreachBaseline(t)
	zeros := foreachWant(t,
		[]float64{0, 0, 0, 0, 0, 0},
		[]float64{0, 0, 0, 0})
	got, err := ForEachMaximum(ts, zeros)
	if err != nil {
		t.Fatalf("maximum: %v", err)
	}
	foreachCheck(t, "maximum", got, foreachWant(t,
		[]float64{0, 0.7861412987235358, 0.9468216090039564, 0, 1.6907901257942333, 0},
		[]float64{0, 1.2323857451651945, 0.13817266368739245, 0}), foreachTol)

	got, err = ForEachMinimum(ts, zeros)
	if err != nil {
		t.Fatalf("minimum: %v", err)
	}
	foreachCheck(t, "minimum", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0, 0, -1.1143440212610307, 0, -0.8948278791726386},
		[]float64{-0.3556250270062136, 0, 0, -1.6821984860536687}), foreachTol)

	// maximum_ in-place。
	src := foreachBaseline(t)
	if err := ForEachMaximumInplace(src, zeros); err != nil {
		t.Fatalf("maximum_ : %v", err)
	}
	foreachCheck(t, "maximum_", src, foreachWant(t,
		[]float64{0, 0.7861412987235358, 0.9468216090039564, 0, 1.6907901257942333, 0},
		[]float64{0, 1.2323857451651945, 0.13817266368739245, 0}), foreachTol)

	// norm p=2 默认 / p=1 / +Inf（torch._foreach_norm 钉）。
	got, err = ForEachNormScalar(ts)
	if err != nil {
		t.Fatalf("norm: %v", err)
	}
	foreachCheck(t, "norm", got, foreachWantScalar(t,
		[]float64{2.537181286788408},
		[]float64{2.119935663219822}), foreachTol)

	got, err = ForEachNorm(ts, 1)
	if err != nil {
		t.Fatalf("norm1: %v", err)
	}
	foreachCheck(t, "norm1", got, foreachWantScalar(t,
		[]float64{5.579720031440391},
		[]float64{3.4083819219124694}), foreachTol)

	got, err = ForEachNorm(ts, math.Inf(1))
	if err != nil {
		t.Fatalf("norminf: %v", err)
	}
	foreachCheck(t, "norminf", got, foreachWantScalar(t,
		[]float64{1.6907901257942333},
		[]float64{1.6821984860536687}), foreachTol)

	if _, err := ForEachNorm(ts, 3); err == nil {
		t.Fatal("norm p=3: want error")
	}
}

// 错误路径：空列表、长度不匹配、非连续视图的 in-place 写入正确性。
func TestForEachErrorsAndViews(t *testing.T) {
	ts := foreachBaseline(t)
	if _, err := ForEachAdd(nil, 1.0); err == nil {
		t.Fatal("empty list: want error")
	}
	if err := ForEachAddInplace(nil, 1.0); err == nil {
		t.Fatal("inplace empty list: want error")
	}
	if _, err := ForEachAddTensors(ts, ts[:1]); err == nil {
		t.Fatal("tensor list mismatch: want error")
	}
	if _, err := ForEachLerp(ts, ts[:1], 0.5); err == nil {
		t.Fatal("lerp list mismatch: want error")
	}
	// 非连续视图 in-place：写入仍按逻辑序落storage。
	_, views := foreachFixture(t)
	if err := ForEachAddInplace(views, 1.0); err != nil {
		t.Fatalf("view inplace: %v", err)
	}
	got, err := ForEachAdd(ts, 1.0)
	if err != nil {
		t.Fatalf("view ref: %v", err)
	}
	foreachCheck(t, "view write", views, got, foreachTol)
}

// float32 路径编译期实例化 + 数值抽检（SIMD 快路径继承验证）。
func TestForEachF32(t *testing.T) {
	a, err := New([]float32{1, -2, 3}, 3)
	if err != nil {
		t.Fatalf("f32 fixture: %v", err)
	}
	got, err := ForEachAdd([]*Tensor[float32]{a}, 2.5)
	if err != nil {
		t.Fatalf("f32 add: %v", err)
	}
	foreachCheck(t, "f32 add", got, []*Tensor[float32]{mustF32(t, []float32{3.5, 0.5, 5.5})}, 1e-6)
	if err := ForEachMulInplace([]*Tensor[float32]{a}, 2); err != nil {
		t.Fatalf("f32 mul_: %v", err)
	}
	foreachCheck(t, "f32 mul_", []*Tensor[float32]{a}, []*Tensor[float32]{mustF32(t, []float32{2, -4, 6})}, 1e-6)
}

func mustF32(t *testing.T, d []float32) *Tensor[float32] {
	t.Helper()
	tt, err := New(d, len(d))
	if err != nil {
		t.Fatalf("mustF32: %v", err)
	}
	return tt
}

// int64 路径编译期实例化（int64 除法零除 panic 语义随单算子继承）。
func TestForEachInt64(t *testing.T) {
	a, err := New([]int64{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("i64 fixture: %v", err)
	}
	got, err := ForEachMulList([]*Tensor[int64]{a}, []int64{2})
	if err != nil {
		t.Fatalf("i64 mul: %v", err)
	}
	if got[0].Data()[2] != 6 {
		t.Fatalf("i64 mul: %v", got[0].Data())
	}
}
