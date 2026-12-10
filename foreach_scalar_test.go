package gotorch

import (
	"slices"
	"testing"
)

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
