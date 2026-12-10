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
