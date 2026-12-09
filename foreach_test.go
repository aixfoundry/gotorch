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

// ===== W49 收口：一元扩展 / .Tensor 广播 / pow 全套 / 杂项 =====
// 钉值来源：torch 2.12.1 探针（同 fixture，torch.manual_seed(7)）。

// 一元扩展 25 件 + in-place 抽检。
func TestForEachUnaryExtensions(t *testing.T) {
	ts := foreachBaseline(t)
	// acos/asin 根包内核对域外报错（torch 返 NaN，Go ErrShapeMismatch），
	// 用域内 fixture 单独钉值（torch 探针同值）。
	safe, err := New([]float64{
		0.1467950974849952, 0.7861412987235358, 0.9468216090039564,
		-0.1467950974849952, -0.7861412987235358, -0.9468216090039564,
	}, 2, 3)
	if err != nil {
		t.Fatalf("acos fixture: %v", err)
	}
	safeB, err := New([]float64{0.3556250270062136, -0.13817266368739245, 0.5, -0.5}, 4)
	if err != nil {
		t.Fatalf("acos fixture B: %v", err)
	}
	safeTs := []*Tensor[float64]{safe, safeB}
	got, err := ForEachAcos(safeTs)
	if err != nil {
		t.Fatalf("acos: %v", err)
	}
	// 容差 1e-7：Go math.Acos 与 torch 向量化 acos 实现有 ~6.5e-8 相对差。
	foreachCheck(t, "acos", got, foreachWant(t,
		[]float64{1.423468844221437, 0.6662557767276959, 0.3275866096426455, 1.7181238093683562, 2.475336876862097, 2.8140060439471477},
		[]float64{1.2072135940823079, 1.709412461889727, 1.0471975511965976, 2.0943951023931957}), 1e-7)
	got, err = ForEachAsin(safeTs)
	if err != nil {
		t.Fatalf("asin: %v", err)
	}
	foreachCheck(t, "asin", got, foreachWant(t,
		[]float64{0.14732748257345957, 0.9045405500672008, 1.2432097171522511, -0.14732748257345957, -0.9045405500672008, -1.2432097171522511},
		[]float64{0.3635827327125888, -0.13861613509483053, 0.5235987755982989, -0.5235987755982989}), 1e-7)
	if err := ForEachAcosInplace(safeTs[:1]); err != nil {
		t.Fatalf("acos_: %v", err)
	}
	// log/log10/log2/log1p：负数根包内核报错（torch 返 NaN），走正数域内 fixture。
	posLog, err := New([]float64{
		0.1467950974849952, 0.7861412987235358, 0.9468216090039564,
		1.6907901257942333, 0.5, 2.0,
	}, 2, 3)
	if err != nil {
		t.Fatalf("log fixture: %v", err)
	}
	posLogB, err := New([]float64{0.3556250270062136, 0.13817266368739245, 0.5, 2.0}, 4)
	if err != nil {
		t.Fatalf("log fixture B: %v", err)
	}
	logTs := []*Tensor[float64]{posLog, posLogB}
	got, err = ForEachLog(logTs)
	if err != nil {
		t.Fatalf("log: %v", err)
	}
	// 容差 1e-7：Go math.Log 与 torch 向量化 log 有 ~3e-8 相对差。
	foreachCheck(t, "log", got, foreachWant(t,
		[]float64{-1.9187175828886809, -0.24061876178892516, -0.05464455622824065, 0.5251959796578977, -0.6931471805599453, 0.6931471805599453},
		[]float64{-1.0338783802425624, -1.9792512432472016, -0.6931471805599453, 0.6931471805599453}), 1e-7)
	got, err = ForEachLog10(logTs)
	if err != nil {
		t.Fatalf("log10: %v", err)
	}
	foreachCheck(t, "log10", got, foreachWant(t,
		[]float64{-0.8332884585792993, -0.10449940048732323, -0.023731829235976887, 0.22808971588319746, -0.3010299956639812, 0.3010299956639812},
		[]float64{-0.4490076754984168, -0.8595778932424105, -0.3010299956639812, 0.3010299956639812}), 1e-7)
	got, err = ForEachLog2(logTs)
	if err != nil {
		t.Fatalf("log2: %v", err)
	}
	foreachCheck(t, "log2", got, foreachWant(t,
		[]float64{-2.768124341699959, -0.3471394943777251, -0.07883543028206091, 0.7576976353472699, -1.0, 1.0},
		[]float64{-1.4915712120582587, -2.8554559533060533, -1.0, 1.0}), 1e-7)
	// log1p：允许 (>−1) 的负数，用安全 fixture。
	safeLog, err := New([]float64{
		0.1467950974849952, 0.7861412987235358, 0.9468216090039564,
		-0.1467950974849952, -0.7861412987235358, -0.9468216090039564,
	}, 2, 3)
	if err != nil {
		t.Fatalf("log1p fixture: %v", err)
	}
	safeLogB, err := New([]float64{0.3556250270062136, -0.13817266368739245, 0.5, -0.5}, 4)
	if err != nil {
		t.Fatalf("log1p fixture B: %v", err)
	}
	got, err = ForEachLog1p([]*Tensor[float64]{safeLog, safeLogB})
	if err != nil {
		t.Fatalf("log1p: %v", err)
	}
	foreachCheck(t, "log1p", got, foreachWant(t,
		[]float64{0.13697117703851844, 0.5800575814309165, 0.6661981094563632, -0.15875554229975522, -1.5424396518728676, -2.934103544277623},
		[]float64{0.30426262722129827, -0.1487003257097324, 0.4054651081081644, -0.6931471805599453}), 1e-6)
	// 其余一元走全量 fixture（NaN==NaN 按位等比较）。
	cases := []struct {
		name string
		fn   func([]*Tensor[float64]) ([]*Tensor[float64], error)
		want []*Tensor[float64]
	}{
		{"atan", ForEachAtan, foreachWant(t,
			[]float64{-0.1457541045576227, 0.6662332032764942, 0.7580894615822303, -0.8394256739608241, 1.0366951193733065, -0.7299502164511609},
			[]float64{-0.3416771638624254, 0.8891220658816634, 0.13730328459178345, -1.034460187324914})},
		{"ceil", ForEachCeil, foreachWant(t,
			[]float64{-0.0, 1.0, 1.0, -1.0, 2.0, -0.0},
			[]float64{-0.0, 2.0, 1.0, -1.0})},
		{"cos", ForEachCos, foreachWant(t,
			[]float64{0.9892449337354137, 0.7065811099566066, 0.5842654994993479, 0.44076639935436535, -0.11970605087960828, 0.6256530973573202},
			[]float64{0.9374290523182219, 0.3319882399517212, 0.9904693350279187, -0.11117187721123332})},
		{"cosh", ForEachCosh, foreachWant(t,
			[]float64{1.0107937621760539, 1.3252549951474255, 1.4827382515012895, 1.6878494190980355, 2.8040691283504597, 1.4277962614114732},
			[]float64{1.063903831070473, 1.8604987677767801, 1.0095610393483192, 2.781664866454937})},
		{"erf", ForEachErf, foreachWant(t,
			[]float64{-0.1644583971485733, 0.7337636715937085, 0.8194319186209871, -0.884955857503919, 0.9832037766380418, -0.7942998707564579},
			[]float64{-0.3849863265305134, 0.918641339443098, 0.15492461005374333, -0.9826397548283897})},
		{"erfc", ForEachErfc, foreachWant(t,
			[]float64{1.1644583971485734, 0.2662363284062915, 0.18056808137901292, 1.884955857503919, 0.016796223361958223, 1.794299870756458},
			[]float64{1.3849863265305133, 0.08135866055690205, 0.8450753899462566, 1.9826397548283896})},
		{"expm1", ForEachExpm1, foreachWant(t,
			[]float64{-0.13652911335256523, 1.1949105603933465, 1.5775043098284103, -0.6718695450815394, 4.423764468760887, -0.5913220654282416},
			[]float64{-0.2992646721982294, 2.4294014623053215, 0.14817378107886375, -0.8140353144730843})},
		{"floor", ForEachFloor, foreachWant(t,
			[]float64{-1.0, 0.0, 0.0, -2.0, 1.0, -1.0},
			[]float64{-1.0, 1.0, 0.0, -2.0})},
		{"frac", ForEachFrac, foreachWant(t,
			[]float64{-0.1467950974849952, 0.7861412987235358, 0.9468216090039564, -0.11434402126103071, 0.6907901257942333, -0.8948278791726386},
			[]float64{-0.3556250270062136, 0.2323857451651945, 0.13817266368739245, -0.6821984860536687})},
		{"lgamma", ForEachLgamma, foreachWant(t,
			[]float64{2.0225823594032537, 0.1656562557565451, 0.033083802155639004, 2.137682036856344, -0.0976946764691562, 2.3112358930926864},
			[]float64{1.3671895658929418, -0.09407844843280003, 1.9142302934677844, 0.8976532673760556})},
		{"neg", ForEachNeg, foreachWant(t,
			[]float64{0.1467950974849952, -0.7861412987235358, -0.9468216090039564, 1.1143440212610307, -1.6907901257942333, 0.8948278791726386},
			[]float64{0.3556250270062136, -1.2323857451651945, -0.13817266368739245, 1.6821984860536687})},
		{"sigmoid", ForEachSigmoid, foreachWant(t,
			[]float64{0.46336698514292485, 0.6870021926758152, 0.7204755289175421, 0.24706191602134892, 0.8443280408453557, 0.2901145283403601},
			[]float64{0.4120190345592944, 0.7742358626757799, 0.5344883133720325, 0.15680457251076824})},
		{"sin", ForEachSin, foreachWant(t,
			[]float64{-0.14626845551525092, 0.7076320619167067, 0.8115625829809907, -0.8976218475506198, 0.9928093781702552, -0.7801014047976016},
			[]float64{-0.3481763516808118, 0.9432835249985861, 0.137733425025854, -0.9938011942623789})},
		{"sinh", ForEachSinh, foreachWant(t,
			[]float64{-0.14732287552861914, 0.8696555652459211, 1.0947660583271208, -1.359718964179575, 2.619695340410428, -1.0191183268397148},
			[]float64{-0.36316850326870237, 1.5689026945285414, 0.1386127417305445, -2.5957001809280214})},
		{"tan", ForEachTan, foreachWant(t,
			[]float64{-0.14785868547533274, 1.0014873762478091, 1.3890304727498233, -2.0365024395359, -8.293727600860805, -1.2468593348177313},
			[]float64{-0.3714162163203568, 2.841316081364091, 0.13905874735836385, 8.939321878806599})},
		{"tanh", ForEachTanh, foreachWant(t,
			[]float64{-0.14574968805848185, 0.656217534308692, 0.7383407403286842, -0.8055925776282761, 0.9342477736814951, -0.7137701326043867},
			[]float64{-0.34135463437827035, 0.8432699455121466, 0.1373000109235795, -0.9331462651128364})},
		{"trunc", ForEachTrunc, foreachWant(t,
			[]float64{-0.0, 0.0, 0.0, -1.0, 1.0, -0.0},
			[]float64{-0.0, 1.0, 0.0, -1.0})},
		{"round", ForEachRound, foreachWant(t,
			[]float64{-0.0, 1.0, 1.0, -1.0, 2.0, -1.0},
			[]float64{-0.0, 1.0, 0.0, -2.0})},
	}
	for _, c := range cases {
		got, err := c.fn(ts)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		// NaN 对 NaN：foreachCheck 用 != 比较，NaN != NaN 会误报；
		// 逐位比较用按位等（同为 NaN 视为相等）。
		for i := range got {
			gd, wd := got[i].Data(), c.want[i].Data()
			if len(gd) != len(wd) {
				t.Fatalf("%s[%d]: len %d vs %d", c.name, i, len(gd), len(wd))
			}
			for j := range gd {
				g, w := asFloat64(gd[j]), asFloat64(wd[j])
				if math.IsNaN(g) != math.IsNaN(w) || (!math.IsNaN(g) && math.Abs(g-w) > foreachTol) {
					t.Fatalf("%s[%d][%d]: %v vs want %v", c.name, i, j, g, w)
				}
			}
		}
	}
	// rsqrt：只在正数子集上钉（负数 sqrt NaN 语义随单算子继承）。
	posTs := foreachWant(t,
		[]float64{0.7861412987235358, 0.9468216090039564, 1.6907901257942333, 0.7861412987235358, 0.9468216090039564, 1.6907901257942333},
		[]float64{1.2323857451651945, 0.13817266368739245, 1.2323857451651945, 0.13817266368739245})
	gotPos, errPos := ForEachRsqrt(posTs)
	if errPos != nil {
		t.Fatalf("rsqrt: %v", errPos)
	}
	foreachCheck(t, "rsqrt", gotPos, foreachWant(t,
		[]float64{1.127845715487078, 1.0276989656753897, 0.7690510130071769, 1.127845715487078, 1.0276989656753897, 0.7690510130071769},
		[]float64{0.900796451867175, 2.6902270489950952, 0.900796451867175, 2.6902270489950952}), foreachTol)

	// in-place 抽检：neg_ 写回，lgamma_ 编译期实例化。
	src := foreachBaseline(t)
	if err := ForEachNegInplace(src[:1]); err != nil {
		t.Fatalf("neg_ : %v", err)
	}
	wantNeg, _ := ForEachNeg(ts[:1])
	foreachCheck(t, "neg_", src[:1], wantNeg, foreachTol)
	if _, err := ForEachLgamma(ts); err != nil {
		t.Fatalf("lgamma: %v", err)
	}
	if err := ForEachRoundInplace[float64](nil); err == nil {
		t.Fatal("round_ empty: want error")
	}
}

// add/sub/mul/div 的 .Tensor 广播重载：单个 0-dim 张量广播到全组（torch pin）。
func TestForEachArithTensorBroadcast(t *testing.T) {
	ts := foreachBaseline(t)
	o := scalarTensor(100.0)
	got, err := ForEachAddTensor(ts, o, 1)
	if err != nil {
		t.Fatalf("addT: %v", err)
	}
	foreachCheck(t, "addT", got, foreachWant(t,
		[]float64{99.853204902515, 100.78614129872354, 100.94682160900396, 98.88565597873897, 101.69079012579424, 99.10517212082736},
		[]float64{99.64437497299379, 101.23238574516519, 100.1381726636874, 98.31780151394634}), foreachTol)

	got, err = ForEachSubTensor(ts, o, 1)
	if err != nil {
		t.Fatalf("subT: %v", err)
	}
	foreachCheck(t, "subT", got, foreachWant(t,
		[]float64{-100.146795097485, -99.21385870127646, -99.05317839099604, -101.11434402126103, -98.30920987420576, -100.89482787917264},
		[]float64{-100.35562502700621, -98.76761425483481, -99.8618273363126, -101.68219848605366}), foreachTol)

	got, err = ForEachMulTensor(ts, o)
	if err != nil {
		t.Fatalf("mulT: %v", err)
	}
	foreachCheck(t, "mulT", got, foreachWant(t,
		[]float64{-14.67950974849952, 78.61412987235357, 94.68216090039564, -111.43440212610307, 169.07901257942333, -89.48278791726386},
		[]float64{-35.562502700621366, 123.23857451651945, 13.817266368739245, -168.21984860536688}), foreachTol)

	got, err = ForEachDivTensor(ts, o)
	if err != nil {
		t.Fatalf("divT: %v", err)
	}
	foreachCheck(t, "divT", got, foreachWant(t,
		[]float64{-0.001467950974849952, 0.007861412987235358, 0.009468216090039564, -0.011143440212610307, 0.016907901257942334, -0.008948278791726386},
		[]float64{-0.0035562502700621362, 0.012323857451651946, 0.0013817266368739245, -0.01682198486053669}), foreachTol)

	// alpha：sub.Tensor alpha=2 → ti - 2*other（torch pin sub(t, o, alpha=2)）。
	got, err = ForEachSubTensor(ts, o, 2)
	if err != nil {
		t.Fatalf("subT alpha: %v", err)
	}
	ref, err := ForEachSub(ts, 200.0)
	if err != nil {
		t.Fatalf("sub ref: %v", err)
	}
	foreachCheck(t, "subT alpha", got, ref, foreachTol)

	// 非 0-dim 载体拒绝（torch: scalar tensor expected to be 0 dim）。
	// Go 侧 numel-1 载体同样收下（packed unpacking 语义），仅形状 (3,) 拒绝。
	bad := MustNew[float64](t, 3)
	if _, err := ForEachAddTensor(ts, bad, 1); err == nil {
		t.Fatal("addT non-scalar: want error")
	}
	if err := ForEachMulTensorInplace(ts, bad); err == nil {
		t.Fatal("mulT_ non-scalar: want error")
	}
	// in-place。
	dst := foreachBaseline(t)
	if err := ForEachAddTensorInplace(dst, o, 1); err != nil {
		t.Fatalf("addT_: %v", err)
	}
	foreachCheck(t, "addT_", dst, foreachWant(t,
		[]float64{99.853204902515, 100.78614129872354, 100.94682160900396, 98.88565597873897, 101.69079012579424, 99.10517212082736},
		[]float64{99.64437497299379, 101.23238574516519, 100.1381726636874, 98.31780151394634}), foreachTol)
	if err := ForEachSubTensorInplace(dst, o, 1); err != nil {
		t.Fatalf("subT_: %v", err)
	}
	if err := ForEachDivTensorInplace(dst, o); err != nil {
		t.Fatalf("divT_: %v", err)
	}
}

// clamp_min/max 的 .List 与 .ScalarList 重载（torch pin）。
func TestForEachClampListScalarList(t *testing.T) {
	ts := foreachBaseline(t)
	mins := foreachWant(t,
		[]float64{-0.2, -0.2, -0.2, -0.2, -0.2, -0.2},
		[]float64{0.5, 0.5, 0.5, 0.5})
	got, err := ForEachClampMinList(ts, mins)
	if err != nil {
		t.Fatalf("clampmin.List: %v", err)
	}
	foreachCheck(t, "clampmin.List", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0.7861412987235358, 0.9468216090039564, -0.2, 1.6907901257942333, -0.2},
		[]float64{0.5, 1.2323857451651945, 0.5, 0.5}), foreachTol)

	maxs := foreachWant(t,
		[]float64{0.4, 0.4, 0.4, 0.4, 0.4, 0.4},
		[]float64{0.9, 0.9, 0.9, 0.9})
	got, err = ForEachClampMaxList(ts, maxs)
	if err != nil {
		t.Fatalf("clampmax.List: %v", err)
	}
	foreachCheck(t, "clampmax.List", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0.4, 0.4, -1.1143440212610307, 0.4, -0.8948278791726386},
		[]float64{-0.3556250270062136, 0.9, 0.13817266368739245, -1.6821984860536687}), foreachTol)

	got, err = ForEachClampMinScalarList(ts, []float64{-0.5, 0.5})
	if err != nil {
		t.Fatalf("clampmin.ScalarList: %v", err)
	}
	foreachCheck(t, "clampmin.ScalarList", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0.7861412987235358, 0.9468216090039564, -0.5, 1.6907901257942333, -0.5},
		[]float64{0.5, 1.2323857451651945, 0.5, 0.5}), foreachTol)

	got, err = ForEachClampMaxScalarList(ts, []float64{0.5, 0.9})
	if err != nil {
		t.Fatalf("clampmax.ScalarList: %v", err)
	}
	foreachCheck(t, "clampmax.ScalarList", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0.5, 0.5, -1.1143440212610307, 0.5, -0.8948278791726386},
		[]float64{-0.3556250270062136, 0.9, 0.13817266368739245, -1.6821984860536687}), foreachTol)

	// in-place。
	dst := foreachBaseline(t)
	if err := ForEachClampMinListInplace(dst, mins); err != nil {
		t.Fatalf("clampmin.List_: %v", err)
	}
	if err := ForEachClampMaxListInplace(dst, maxs); err != nil {
		t.Fatalf("clampmax.List_: %v", err)
	}
	if err := ForEachClampMinScalarListInplace(dst, []float64{-0.5, 0.5}); err != nil {
		t.Fatalf("clampmin.ScalarList_: %v", err)
	}
	if err := ForEachClampMaxScalarListInplace(dst, []float64{0.5, 0.9}); err != nil {
		t.Fatalf("clampmax.ScalarList_: %v", err)
	}
	// 长度不匹配。
	if _, err := ForEachClampMinScalarList(ts, []float64{1.0}); err == nil {
		t.Fatal("clampmin.ScalarList mismatch: want error")
	}
	if _, err := ForEachClampMinList(ts, mins[:1]); err == nil {
		t.Fatal("clampmin.List mismatch: want error")
	}
	// 对内形状不一致。
	if _, err := ForEachClampMaxList(ts, []*Tensor[float64]{MustNew[float64](t, 2, 3), MustNew[float64](t, 3)}); err == nil {
		t.Fatal("clampmax.List pair shape: want error")
	}
}

// maximum/minimum 的 .Scalar 与 .ScalarList 重载（torch pin）。
func TestForEachMinMaxScalar(t *testing.T) {
	ts := foreachBaseline(t)
	got, err := ForEachMaximumScalar(ts, 0.1)
	if err != nil {
		t.Fatalf("maximum.Scalar: %v", err)
	}
	foreachCheck(t, "maximum.Scalar", got, foreachWant(t,
		[]float64{0.1, 0.7861412987235358, 0.9468216090039564, 0.1, 1.6907901257942333, 0.1},
		[]float64{0.1, 1.2323857451651945, 0.13817266368739245, 0.1}), foreachTol)

	got, err = ForEachMaximumScalarList(ts, []float64{0.1, 0.5})
	if err != nil {
		t.Fatalf("maximum.ScalarList: %v", err)
	}
	foreachCheck(t, "maximum.ScalarList", got, foreachWant(t,
		[]float64{0.1, 0.7861412987235358, 0.9468216090039564, 0.1, 1.6907901257942333, 0.1},
		[]float64{0.5, 1.2323857451651945, 0.5, 0.5}), foreachTol)

	got, err = ForEachMinimumScalar(ts, 0.1)
	if err != nil {
		t.Fatalf("minimum.Scalar: %v", err)
	}
	foreachCheck(t, "minimum.Scalar", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0.1, 0.1, -1.1143440212610307, 0.1, -0.8948278791726386},
		[]float64{-0.3556250270062136, 0.1, 0.1, -1.6821984860536687}), foreachTol)

	got, err = ForEachMinimumScalarList(ts, []float64{0.1, 0.5})
	if err != nil {
		t.Fatalf("minimum.ScalarList: %v", err)
	}
	foreachCheck(t, "minimum.ScalarList", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0.1, 0.1, -1.1143440212610307, 0.1, -0.8948278791726386},
		[]float64{-0.3556250270062136, 0.5, 0.13817266368739245, -1.6821984860536687}), foreachTol)

	// in-place 双写抽检。
	dst := foreachBaseline(t)
	if err := ForEachMaximumScalarInplace(dst, 0.1); err != nil {
		t.Fatalf("maximum.Scalar_: %v", err)
	}
	foreachCheck(t, "maximum.Scalar_", dst, foreachWant(t,
		[]float64{0.1, 0.7861412987235358, 0.9468216090039564, 0.1, 1.6907901257942333, 0.1},
		[]float64{0.1, 1.2323857451651945, 0.13817266368739245, 0.1}), foreachTol)
	if err := ForEachMinimumScalarListInplace(dst, []float64{0.1, 0.5}); err != nil {
		t.Fatalf("minimum.ScalarList_: %v", err)
	}
	if _, err := ForEachMaximumScalarList(ts, []float64{1.0}); err == nil {
		t.Fatal("maximum.ScalarList mismatch: want error")
	}
	if err := ForEachMinimumScalarInplace(nil, 1.0); err == nil {
		t.Fatal("minimum.Scalar_ empty: want error")
	}
}

// pow 全套 + powsum（方向语义 torch pin：ScalarList/List 为 t^e，
// ScalarAndTensor 为 s^t——rpow 方向）。
func TestForEachPow(t *testing.T) {
	ts := foreachBaseline(t)
	got, err := ForEachPowScalar(ts, 2.0)
	if err != nil {
		t.Fatalf("pow.Scalar: %v", err)
	}
	foreachCheck(t, "pow.Scalar", got, foreachWant(t,
		[]float64{0.021548800645629244, 0.6180181415587275, 0.8964711592768408, 1.2417625977202045, 2.8587712494832793, 0.8007169333446024},
		[]float64{0.12646915983317017, 1.5187746248863718, 0.01909168499046926, 2.829791746481255}), foreachTol)

	got, err = ForEachPowScalarList(ts, []float64{2.0, 3.0})
	if err != nil {
		t.Fatalf("pow.ScalarList: %v", err)
	}
	foreachCheck(t, "pow.ScalarList", got, foreachWant(t,
		[]float64{0.021548800645629244, 0.6180181415587275, 0.8964711592768408, 1.2417625977202045, 2.8587712494832793, 0.8007169333446024},
		[]float64{-0.04497559838112429, 1.8717161978285801, 0.0026379489694137474, -4.760271391777935}), foreachTol)

	others := foreachWant(t,
		[]float64{2, 2, 2, 2, 2, 2},
		[]float64{3, 3, 3, 3})
	got, err = ForEachPowTensors(ts, others)
	if err != nil {
		t.Fatalf("pow.List: %v", err)
	}
	foreachCheck(t, "pow.List", got, foreachWant(t,
		[]float64{0.021548800645629244, 0.6180181415587275, 0.8964711592768408, 1.2417625977202045, 2.8587712494832793, 0.8007169333446024},
		[]float64{-0.04497559838112429, 1.87171619782858, 0.0026379489694137474, -4.760271391777935}), foreachTol)

	got, err = ForEachPowScalarAndTensor(2.0, ts)
	if err != nil {
		t.Fatalf("pow.ScalarAndTensor: %v", err)
	}
	foreachCheck(t, "pow.ScalarAndTensor", got, foreachWant(t,
		[]float64{0.9032547881523587, 1.7244559763829255, 1.9276212480331771, 0.4619011293628911, 3.228334626029342, 0.5378113550206334},
		[]float64{0.7815309826460725, 2.3495520773921688, 1.1005103120425475, 0.31160742465495334}), foreachTol)

	// in-place。
	dst := foreachBaseline(t)
	if err := ForEachPowScalarInplace(dst, 2.0); err != nil {
		t.Fatalf("pow_.Scalar: %v", err)
	}
	if err := ForEachPowScalarListInplace(dst, []float64{1.0, 1.0}); err != nil {
		t.Fatalf("pow_.ScalarList: %v", err)
	}
	if err := ForEachPowTensorsInplace(dst, foreachWant(t,
		[]float64{1, 1, 1, 1, 1, 1},
		[]float64{1, 1, 1, 1})); err != nil {
		t.Fatalf("pow_.List: %v", err)
	}
	// powsum：Σ|t|^p（torch pin；p=1/2/±Inf 与 _foreach_norm 重叠故拒绝）。
	got, err = ForEachPowSum(ts, 1)
	if err != nil {
		t.Fatalf("powsum p=1: %v", err)
	}
	foreachCheck(t, "powsum1", got, foreachWantScalar(t,
		[]float64{5.579720031440391},
		[]float64{3.4083819219124694}), foreachTol)
	got, err = ForEachPowSum(ts, 2.5)
	if err != nil {
		t.Fatalf("powsum p=2.5: %v", err)
	}
	foreachCheck(t, "powsum2.5", got, foreachWantScalar(t,
		[]float64{7.214076430479421},
		[]float64{5.438779420933714}), foreachTol)
	// 错误路径。
	if _, err := ForEachPowScalarList(ts, []float64{1.0}); err == nil {
		t.Fatal("pow.ScalarList mismatch: want error")
	}
	if _, err := ForEachPowTensors(ts, ts[:1]); err == nil {
		t.Fatal("pow.List mismatch: want error")
	}
}

// 杂项：clone / max / mm / lerp_ 三变体。
func TestForEachMisc(t *testing.T) {
	ts := foreachBaseline(t)
	// clone：值相等、storage 独立（torch pin clone 不共享 data_ptr）。
	cloned, err := ForEachClone(ts)
	if err != nil {
		t.Fatalf("clone: %v", err)
	}
	foreachCheck(t, "clone", cloned, ts, 0)
	cloned[0].Data()[0] = 42
	if ts[0].Data()[0] == 42 {
		t.Fatal("clone must not share storage")
	}
	if _, err := ForEachClone[float64](nil); err == nil {
		t.Fatal("clone empty: want error")
	}

	// max：reduce 0-dim（torch pin）。Max 返回 keepdims 形状 [1]（根包
	// reduceKeep(true) 语义），torch 是 0-dim；值一致、形状按根包约定。
	maxed, err := ForEachMax(ts)
	if err != nil {
		t.Fatalf("max: %v", err)
	}
	if maxed[0].Data()[0] != 1.6907901257942333 || maxed[1].Data()[0] != 1.2323857451651945 {
		t.Fatalf("max values: %v %v", maxed[0].Data()[0], maxed[1].Data()[0])
	}
	if len(maxed[0].impl.sizes) != 2 || maxed[0].impl.sizes[0] != 1 || maxed[0].impl.sizes[1] != 1 {
		t.Fatalf("max shape: %v", maxed[0].impl.sizes)
	}

	// mm：2D×2D 批（torch.mm 循环参考 pin，seed 11）。
	a1, _ := New([]float64{0.7376294517619426, 1.945929152496269, -0.6995416095669132, -1.3022973799235347, -0.5132622016467678, -0.26961956647214586}, 2, 3)
	a2, _ := New([]float64{0.2461846678351276, 0.48392529622643854, 0.4504177998469279, -0.9568334238175672, 1.5011878764124935, -0.31357366864540154}, 3, 2)
	b1, _ := New([]float64{-0.23428438898919327, -1.0713092182066186, 0.16479844209512995, 0.11565449361668026, 0.38340648063708543, -0.1234158621195476, 0.8928815075677723, -0.489056041024216, -1.4470207510453723, 1.194069485783532, 0.5462408982115257, -2.0750154123646314}, 3, 4)
	b2, _ := New([]float64{-0.9691131798074278, -2.135431543556247, -1.0430931070292613, -1.7073424995875952, 1.38957606046846, 0.17280725211935236}, 2, 3)
	mm, err := ForEachMM([]*Tensor[float64]{a1, a2}, []*Tensor[float64]{b1, b2})
	if err != nil {
		t.Fatalf("mm: %v", err)
	}
	if mm[0].impl.sizes[0] != 2 || mm[0].impl.sizes[1] != 4 || mm[1].impl.sizes[0] != 3 || mm[1].impl.sizes[1] != 3 {
		t.Fatalf("mm shapes: %v %v", mm[0].impl.sizes, mm[1].impl.sizes)
	}
	want0, _ := New([]float64{1.585518007784224, -1.8656890452918993, 1.476926102648632, 0.5852013747285502, 0.4984649991332354, 1.1365633879734487, -0.8201761419050353, 0.6598621922361281}, 2, 4)
	want1, _ := New([]float64{-1.064807031138451, 0.14674050145631834, -0.17316772940317549, 1.1971365432581202, -2.2914291971652974, -0.6351754570094814, -0.9194433051685793, -3.6414184072383753, -1.6200665302573627}, 3, 3)
	foreachCheck(t, "mm", mm, []*Tensor[float64]{want0, want1}, foreachTol)
	if _, err := ForEachMM([]*Tensor[float64]{a1}, []*Tensor[float64]{b1, b2}); err == nil {
		t.Fatal("mm list mismatch: want error")
	}
	if _, err := ForEachMM([]*Tensor[float64]{a1}, []*Tensor[float64]{a1}); err == nil {
		t.Fatal("mm 1D pair: want error")
	}

	// lerp_ 三变体 in-place（torch pin starts=[1..6|1..4], ends=0）。
	starts := foreachWant(t,
		[]float64{1, 2, 3, 4, 5, 6},
		[]float64{1, 2, 3, 4})
	ends := foreachWant(t,
		[]float64{0, 0, 0, 0, 0, 0},
		[]float64{0, 0, 0, 0})
	s1 := foreachWant(t,
		[]float64{1, 2, 3, 4, 5, 6},
		[]float64{1, 2, 3, 4})
	if err := ForEachLerpInplace(s1, ends, 0.25); err != nil {
		t.Fatalf("lerp_.Scalar: %v", err)
	}
	foreachCheck(t, "lerp_.Scalar", s1, foreachWant(t,
		[]float64{0.75, 1.5, 2.25, 3.0, 3.75, 4.5},
		[]float64{0.75, 1.5, 2.25, 3.0}), foreachTol)

	s2 := foreachWant(t,
		[]float64{1, 2, 3, 4, 5, 6},
		[]float64{1, 2, 3, 4})
	if err := ForEachLerpListInplace(s2, ends, []float64{0.25, 0.5}); err != nil {
		t.Fatalf("lerp_.ScalarList: %v", err)
	}
	foreachCheck(t, "lerp_.ScalarList", s2, foreachWant(t,
		[]float64{0.75, 1.5, 2.25, 3.0, 3.75, 4.5},
		[]float64{0.5, 1.0, 1.5, 2.0}), foreachTol)

	ws := foreachWant(t,
		[]float64{0.25, 0.25, 0.25, 0.25, 0.25, 0.25},
		[]float64{0.5, 0.5, 0.5, 0.5})
	s3 := foreachWant(t,
		[]float64{1, 2, 3, 4, 5, 6},
		[]float64{1, 2, 3, 4})
	if err := ForEachLerpTensorsInplace(s3, ends, ws); err != nil {
		t.Fatalf("lerp_.List: %v", err)
	}
	foreachCheck(t, "lerp_.List", s3, foreachWant(t,
		[]float64{0.75, 1.5, 2.25, 3.0, 3.75, 4.5},
		[]float64{0.5, 1.0, 1.5, 2.0}), foreachTol)

	// 长度不匹配。
	if err := ForEachLerpListInplace(starts, ends[:1], []float64{0.5}); err == nil {
		t.Fatal("lerp_ list mismatch: want error")
	}
}

// addcmul/addcdiv Inplace 与 .Tensor packed 载体（torch pin：单堆叠 1-D 张量）。
func TestForEachAddCMulAddCDivInplace(t *testing.T) {
	inputs := foreachWant(t,
		[]float64{10, 20, 30, 40, 50, 60},
		[]float64{7, 8, 9, 10})
	t1 := foreachWant(t,
		[]float64{1, -2, 3, 0, 4, -5},
		[]float64{2, -1, 0, 3})
	t2 := foreachWant(t,
		[]float64{0.5, 1, -1, 2, -0.5, 1},
		[]float64{1, 2, -1, 0.5})

	// in-place Scalar/List。
	dst := foreachWant(t,
		[]float64{10, 20, 30, 40, 50, 60},
		[]float64{7, 8, 9, 10})
	if err := ForEachAddCMulInplace(dst, t1, t2, 2.0); err != nil {
		t.Fatalf("addcmul_ Scalar: %v", err)
	}
	foreachCheck(t, "addcmul_s_", dst, foreachWant(t,
		[]float64{11, 16, 24, 40, 46, 50},
		[]float64{11, 4, 9, 13}), 0)
	if err := ForEachAddCDivInplace(dst, t1, t2, 2.0); err != nil {
		t.Fatalf("addcdiv_ Scalar: %v", err)
	}
	foreachCheck(t, "addcdiv_s_", dst, foreachWant(t,
		[]float64{15, 12, 18, 40, 30, 40},
		[]float64{15, 3, 9, 25}), 0)
	if err := ForEachAddCMulListInplace(dst, t1, t2, []float64{0.5, -1.0}); err != nil {
		t.Fatalf("addcmul_ ScalarList: %v", err)
	}
	if err := ForEachAddCDivListInplace(dst, t1, t2, []float64{0.5, -1.0}); err != nil {
		t.Fatalf("addcdiv_ ScalarList: %v", err)
	}
	// 长度不匹配整批拒绝且不写。
	d2 := foreachWant(t,
		[]float64{9, 9, 9, 9, 9, 9},
		[]float64{9, 9, 9, 9})
	if err := ForEachAddCMulInplace(d2, t1[:1], t2, 1.0); err == nil {
		t.Fatal("addcmul_ mismatch: want error")
	}
	if d2[0].Data()[0] != 9 {
		t.Fatal("failed addcmul_ must not write")
	}

	// .Tensor packed：一个 1-D 张量打包全部 value（torch pin 语义）。
	packed, _ := New([]float64{2, 3}, 2)
	got, err := ForEachAddCDivTensor(inputs, t1, t2, []*Tensor[float64]{packed})
	if err != nil {
		t.Fatalf("addcdiv.Tensor: %v", err)
	}
	foreachCheck(t, "addcdiv.Tensor", got, foreachWant(t,
		[]float64{14, 16, 24, 40, 34, 50},
		[]float64{13, 6.5, 9, 28}), foreachTol)
	got, err = ForEachAddCMulTensor(inputs, t1, t2, []*Tensor[float64]{packed})
	if err != nil {
		t.Fatalf("addcmul.Tensor: %v", err)
	}
	foreachCheck(t, "addcmul.Tensor", got, foreachWant(t,
		[]float64{11, 16, 24, 40, 46, 50},
		[]float64{13, 2, 9, 14.5}), 0)
	if err := ForEachAddCDivTensorInplace(dst, t1, t2, []*Tensor[float64]{packed}); err != nil {
		t.Fatalf("addcdiv_.Tensor: %v", err)
	}
	if err := ForEachAddCMulTensorInplace(dst, t1, t2, []*Tensor[float64]{packed}); err != nil {
		t.Fatalf("addcmul_.Tensor: %v", err)
	}
	// packed 载体校验： numel 不匹配 / 列表非单张量。
	if _, err := ForEachAddCDivTensor(inputs, t1, t2, []*Tensor[float64]{MustNew[float64](t)}); err == nil {
		t.Fatal("addcdiv.Tensor numel mismatch: want error")
	}
	if _, err := ForEachAddCDivTensor(inputs, t1, t2, []*Tensor[float64]{packed, packed}); err == nil {
		t.Fatal("addcdiv.Tensor two carriers: want error")
	}
	if _, err := ForEachAddCMulTensor(nil, nil, nil, []*Tensor[float64]{packed}); err == nil {
		t.Fatal("addcmul.Tensor empty inputs: want error")
	}
}
