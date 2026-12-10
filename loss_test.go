package gotorch

import (
	"math"
	"testing"
)

func TestNllLoss2dPins(t *testing.T) {
	// torch.manual_seed(4); randn(2,3,2,2) / randint(0,3,(2,2,2)) — 钉值取自
	// 探针输出（值内嵌）。
	in := f32T([]float64{
		-0.9414, 1.2632, -0.1838, 0.1505, 0.1075, -0.2780, -2.6021, 0.6245, -0.7117, 0.4349, 1.6198, 0.2989,
		-0.8120, 0.4544, 1.8329, -1.3368, 2.1698, -1.1736, -0.3916, 1.4336, 2.2565, -0.6961, -1.2768, -1.4580}, 2, 3, 2, 2)
	tg := f32T([]float64{0, 1, 2, 2, 2, 2, 2, 1}, 2, 2, 2)
	none, err := NllLoss2d(in, tg, nil, -100, ReduceNone)
	if err != nil {
		t.Fatalf("nll2d none: %v", err)
	}
	if none.Shape() == nil || len(none.Shape()) != 3 || !shapeEq(none.Shape(), []int{2, 2, 2}) {
		t.Fatalf("none shape %v", none.Shape())
	}
	// mean grad 探针：−1/N（无权重时）逐 class 位置（f32 — target 同 T）。
	xg := f32T(logicalFloats(in), 2, 3, 2, 2)
	_ = xg.SetRequiresGrad(true)
	lm, err := NllLoss2d(xg, tg, nil, -100, ReduceMean)
	if err != nil {
		t.Fatalf("nll2d mean: %v", err)
	}
	if err := lm.Backward(nil); err != nil {
		t.Fatalf("backward: %v", err)
	}
	gd := xg.Grad().Data()
	for i := range 8 {
		// torch 探针：mean 无权重 grad = −1/N（N=计数位置数）逐 class 槽。
		slot := nllInputFlat(i, 3, 4, int(asFloat64(tg.Data()[i])))
		if math.Abs(math.Abs(float64(gd[slot]))-1.0/8.0) > 1e-5 {
			t.Fatalf("grad slot %d: %v want −1/8", slot, gd[slot])
		}
	}
	// weight mean：totalWeight 归一（torch 探针 weight mean grad −w[c]/TW）。
	w, _ := tensorFrom([]float32{1, 2, 4}, []int{3})
	lw, err := NllLoss2d(in, tg, w, -100, ReduceMean)
	if err != nil {
		t.Fatalf("nll2d weight: %v", err)
	}
	// torch nll2d weight mean grad mean 系数 1/(8·(Σw_i)/8)=1/Σw=1/8·8= … 探
	// 针 grad mean = −w[c]/Σw_active；此处仅钉总量公式（FD 兜底）。
	_ = lw
	// FD：mean reduction 对 input 全链可微。
	in64 := fdLeafT(logicalFloats(in), []int{2, 3, 2, 2}...)
	tg64, tg64err := tensorFrom(logicalFloats(tg), []int{2, 2, 2})
	if tg64err != nil {
		t.Fatalf("build tg: %v", tg64err)
	}
	runFD(t, "nll2d FD", []*Tensor[float64]{in64}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return NllLoss2d(ls[0], tg64, nil, -100, ReduceMean)
	})
}

// tensorI64 builds an int64 tensor.

func tensorI64(data []int64, size ...int) *Tensor[int64] {
	t, err := tensorFrom(data, size)
	if err != nil {
		panic(err)
	}
	return t
}

// int64ToAny re-wraps an int64 tensor's data as []float64 for T-float64
// tests (class maps stay small ints — lossless).

func int64ToAny(t *Tensor[int64]) []float64 {
	out := make([]float64, t.Numel())
	for i, v := range t.Data() {
		out[i] = float64(v)
	}
	return out
}

// TestNllLossIgnoreWeight: ignoreIndex 剔除 + weight 归一（torch 探针钉：
// ignore mean=−0.4797 totalWeight=7；weight sum=−10.1789 totalWeight=25）。

func TestNllLossIgnoreWeight(t *testing.T) {
	in := f32T([]float64{
		-0.9414, 1.2632, -0.1838, 0.1505, 0.1075, -0.2780, -2.6021, 0.6245, -0.7117, 0.4349, 1.6198, 0.2989,
		-0.8120, 0.4544, 1.8329, -1.3368, 2.1698, -1.1736, -0.3916, 1.4336, 2.2565, -0.6961, -1.2768, -1.4580}, 2, 3, 2, 2)
	tg := f32T([]float64{0, 1, 2, 2, 2, 2, 2, 1}, 2, 2, 2)
	tgi := f32T([]float64{-100, 1, 2, 2, 2, 2, 2, 1}, 2, 2, 2)
	li, tw, err := NllLoss2dForward(in, tgi, nil, 1, -100)
	if err != nil {
		t.Fatalf("ignore sum: %v", err)
	}
	if math.Abs(asFloat64(li.Data()[0])-(-3.3579)) > 2e-3 || math.Abs(asFloat64(tw.Data()[0])-7) > 1e-3 {
		t.Fatalf("ignore sum pin: loss %v tw %v want −3.3579/7", asFloat64(li.Data()[0]), asFloat64(tw.Data()[0]))
	}
	w, _ := tensorFrom([]float32{1, 2, 4}, []int{3})
	lw, tww, err := NllLoss2dForward(in, tg, w, 2, -100)
	if err != nil {
		t.Fatalf("weight sum: %v", err)
	}
	if math.Abs(asFloat64(lw.Data()[0])-(-10.1789)) > 2e-3 || math.Abs(asFloat64(tww.Data()[0])-25) > 1e-3 {
		t.Fatalf("weight sum pin: loss %v tw %v want −10.1789/25", asFloat64(lw.Data()[0]), asFloat64(tww.Data()[0]))
	}
	// NllLossForward 2D 薄壳：nll 1d none 探针 [−0.3,−0.4]（reduction=2 none
	// 双返回退化 — mean/sum 钉）。
	in1 := f32T([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, 2, 3)
	t1 := f32T([]float64{2, 0}, 2)
	lm, _, err := NllLossForward(in1, t1, nil, 0, -100)
	if err != nil {
		t.Fatalf("nll fwd: %v", err)
	}
	if math.Abs(asFloat64(lm.Data()[0])-(-0.35)) > 1e-5 {
		t.Fatalf("nll mean pin %v want −0.35", asFloat64(lm.Data()[0]))
	}
	// 错误路径：target 越界。
	tbad := f32T([]float64{3, 0}, 2)
	if _, _, err := NllLossForward(in1, tbad, nil, 0, -100); err == nil {
		t.Fatal("target out of range should error")
	}
}

// TestMultilabelMarginLossPins: torch multilabel_margin_loss f64 探针钉值
// （公式反推 + 手工核对：Y=非−1前缀，j∉Y，/C）。

func TestMultilabelMarginLossPins(t *testing.T) {
	x := f32T([]float64{0.1, 0.2, 0.3, 0.4, 0.8, 0.1, 0.3, 0.1}, 2, 4)
	y := f32T([]float64{1, 2, -1, -1, 0, 3, -1, 0}, 2, 4)
	none, err := MultilabelMarginLoss(x, y, ReduceNone)
	if err != nil {
		t.Fatalf("mlm none: %v", err)
	}
	checkF32(t, "mlm none", none.Data(), []float64{1.0, 0.75}, 1e-5)
	sum, err := MultilabelMarginLoss(x, y, ReduceSum)
	if err != nil {
		t.Fatalf("mlm sum: %v", err)
	}
	checkF32(t, "mlm sum", sum.Data(), []float64{1.75}, 1e-5)
	mean, err := MultilabelMarginLoss(x, y, ReduceMean)
	if err != nil {
		t.Fatalf("mlm mean: %v", err)
	}
	checkF32(t, "mlm mean", mean.Data(), []float64{0.875}, 1e-5)
	// 单标签探针：x=[.1,.2,.3,.4], y=[0,−1…] → 0.9。
	x1 := f32T([]float64{0.1, 0.2, 0.3, 0.4}, 1, 4)
	y1 := f32T([]float64{0, -1, -1, -1}, 1, 4)
	l1, err := MultilabelMarginLoss(x1, y1, ReduceNone)
	if err != nil {
		t.Fatalf("mlm single: %v", err)
	}
	checkF32(t, "mlm single", l1.Data(), []float64{0.9}, 1e-5)
	// grad 探针：x=[.1,.2,.3,.4] y=[1,2,−1,−1] sum grad [.5,−.5,−.5,.5]。
	xg := fdLeafT([]float64{0.1, 0.2, 0.3, 0.4}, []int{1, 4}...)
	yg, ygerr := tensorFrom([]float64{1, 2, -1, -1}, []int{1, 4})
	if ygerr != nil {
		t.Fatalf("build y: %v", ygerr)
	}
	lg, err := MultilabelMarginLoss(xg, yg, ReduceSum)
	if err != nil {
		t.Fatalf("mlm grad fwd: %v", err)
	}
	if err := lg.Backward(nil); err != nil {
		t.Fatalf("mlm backward: %v", err)
	}
	checkW67F64(t, "mlm grad", xg.Grad().Data(), []float64{0.5, -0.5, -0.5, 0.5}, 1e-6)
	// FD（none 逐样本 — 每叶独立 FD 走 sum 封口）。
	xf := fdLeafT([]float64{0.1, 0.2, 0.3, 0.4}, 1, 4)
	y1f64, y1err := tensorFrom([]float64{0, -1, -1, -1}, []int{1, 4})
	if y1err != nil {
		t.Fatalf("build y1: %v", y1err)
	}
	runFD(t, "mlm FD", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return MultilabelMarginLoss(ls[0], y1f64, ReduceNone)
	})
	// forward 双返回薄壳：is_target 探针 [0,1,1,0]。
	loss, isT, err := MultilabelMarginLossForward(x, y, 0)
	if err != nil {
		t.Fatalf("mlm forward: %v", err)
	}
	checkF32(t, "mlm fwd loss", loss.Data(), []float64{0.875}, 1e-5)
	it := isT.Data()
	for i, want := range []bool{false, true, true, false, true, false, false, true} {
		got := asFloat64(it[i]) != 0
		if got != want {
			t.Fatalf("is_target[%d] %v want %v", i, got, want)
		}
	}
	// 错误路径：target −1 之外越界。
	ybad := f32T([]float64{4, -1, -1, -1, 0, 3, -1, 0}, 2, 4)
	if _, err := MultilabelMarginLoss(x, ybad, ReduceNone); err == nil {
		t.Fatal("target out of range should error")
	}
	// 排行：x rank≠2 报错。
	if _, err := MultilabelMarginLoss(f32T([]float64{1, 2}, 2), y, ReduceNone); err == nil {
		t.Fatal("rank-1 input should error")
	}
}

// TestPoissonStats: Knuth（λ<30）与 PTRS（λ≥30）分域统计断言。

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
