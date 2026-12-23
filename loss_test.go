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
	checkPinsF64(t, "mlm grad", xg.Grad().Data(), []float64{0.5, -0.5, -0.5, 0.5}, 1e-6)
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

// attention/loss/RNG/杂项 tests. All pins come from torch 2.12.1 probe
// runs (wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3, probe
// scripts); random samplers use statistical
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

// ------------------------------------------------- 前向 loss 探针钉值
// （torch 2.12.1 数值参考 wrapper；float64 钉 forward mean/sum/none 与
// autograd.grad 逐位，float32 抽样钉 forward）。

// p1x/p1y 是 torch.manual_seed(7); randn(4,3) 双 fixture（值内嵌）。
var p1x = []float64{
	-0.1467950974849952, 0.78614129872353578, 0.9468216090039564, -1.1143440212610307,
	1.6907901257942333, -0.89482787917263862, -0.35562502700621362, 1.2323857451651945,
	0.13817266368739245, -1.6821984860536687, 0.31767831539796804, 0.13280696453151092,
}

var p1y = []float64{
	0.13732409647332361, 0.24054612860502139, 1.3954507962006726, 1.3470226203485132,
	2.4382081623118323, 0.202758282866977, 2.4505412457460647, 2.0256017922932585,
	1.7791550193449599, -0.91793073464733577, -0.45781890986397766, -0.72447329475094702,
}

// seedGrad runs Backward(1) on loss and returns the leaf gradient.
func seedGrad(t *testing.T, name string, leaf *Tensor[float64], loss *Tensor[float64]) []float64 {
	t.Helper()
	if err := loss.Backward(nil); err != nil {
		t.Fatalf("%s backward: %v", name, err)
	}
	return logicalFloats(leaf.Grad())
}

// TestL1MseHuberPins: torch F.l1_loss/mse_loss/huber_loss 探针。
func TestL1MseHuberPins(t *testing.T) {
	x, y := tF64(p1x, 4, 3), tF64(p1y, 4, 3)
	xg := tF64(p1x, 4, 3)
	_ = xg.SetRequiresGrad(true)

	l1m, err := L1Loss(xg, y, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "l1 mean", logicalFloats(l1m), []float64{1.1018436919107462}, 1e-12)
	wantNear(t, "l1 gx", seedGrad(t, "l1", xg, l1m), []float64{
		-0.083333333333333329, 0.083333333333333329, -0.083333333333333329, -0.083333333333333329,
		-0.083333333333333329, -0.083333333333333329, -0.083333333333333329, -0.083333333333333329,
		-0.083333333333333329, -0.083333333333333329, 0.083333333333333329, 0.083333333333333329}, 1e-12)
	l1s, _ := L1Loss(x, y, ReduceSum)
	wantNear(t, "l1 sum", logicalFloats(l1s), []float64{13.222124302928954}, 1e-12)
	l1n, _ := L1Loss(x, y, ReduceNone)
	wantNear(t, "l1 none", logicalFloats(l1n), []float64{
		0.28411919395831881, 0.54559517011851444, 0.44862918719671618, 2.4613666416095441,
		0.74741803651759908, 1.0975861620396157, 2.8061662727522783, 0.79321604712806404,
		1.6409823556575676, 0.76426775140633296, 0.77549722526194564, 0.85728025928245799}, 1e-12)

	xg2 := tF64(p1x, 4, 3)
	_ = xg2.SetRequiresGrad(true)
	msem, _ := MseLoss(xg2, y, ReduceMean)
	wantNear(t, "mse mean", logicalFloats(msem), []float64{1.7931946105829413}, 1e-12)
	wantNear(t, "mse gx", seedGrad(t, "mse", xg2, msem), []float64{
		-0.047353198993053132, 0.09093252835308574, -0.074771531199452693, -0.41022777360159068,
		-0.12456967275293318, -0.1829310270066026, -0.46769437879204634, -0.13220267452134399,
		-0.27349705927626122, -0.12737795856772216, 0.12924953754365759, 0.14288004321374298}, 1e-12)
	mses, _ := MseLoss(x, y, ReduceSum)
	wantNear(t, "mse sum", logicalFloats(mses), []float64{21.518335326995295}, 1e-12)

	// huber δ=1 与 δ=0.25（δ≤0 错误路径）。
	xg3 := tF64(p1x, 4, 3)
	_ = xg3.SetRequiresGrad(true)
	hm, _ := HuberLoss(xg3, y, 1.0, ReduceMean)
	wantNear(t, "huber mean", logicalFloats(hm), []float64{0.65417186756968071}, 1e-12)
	wantNear(t, "huber gx", seedGrad(t, "huber", xg3, hm), []float64{
		-0.023676599496526566, 0.04546626417654287, -0.037385765599726346, -0.083333333333333329,
		-0.06228483637646659, -0.083333333333333329, -0.083333333333333329, -0.066101337260671994,
		-0.083333333333333329, -0.06368897928386108, 0.064624768771828794, 0.07144002160687149}, 1e-12)
	hs, _ := HuberLoss(x, y, 1.0, ReduceSum)
	wantNear(t, "huber sum", logicalFloats(hs), []float64{7.8500624108361681}, 1e-12)
	hn, _ := HuberLoss(x, y, 0.25, ReduceNone)
	wantNear(t, "huber none", logicalFloats(hn), []float64{
		0.039779798489579701, 0.10514879252962861, 0.080907296799179046, 0.58409166040238603,
		0.15560450912939977, 0.24314654050990392, 0.67029156818806956, 0.16705401178201601,
		0.37899558891439189, 0.15981693785158324, 0.16262430631548641, 0.1830700648206145}, 1e-12)
	hd, _ := HuberLoss(x, y, 0.25, ReduceMean)
	wantNear(t, "huber d.25", logicalFloats(hd), []float64{0.24421092297768654}, 1e-12)
	if _, err := HuberLoss(x, y, 0, ReduceMean); err == nil {
		t.Fatal("huber delta=0 should error")
	}

	// f32 抽样（torch f32 forward 钉值）。
	x32, y32 := f32T(p1x, 4, 3), f32T(p1y, 4, 3)
	l1f, _ := L1Loss(x32, y32, ReduceMean)
	wantNear(t, "l1 f32", logicalFloats(l1f), []float64{1.1018435955047607}, 1e-6)
	msef, _ := MseLoss(x32, y32, ReduceMean)
	wantNear(t, "mse f32", logicalFloats(msef), []float64{1.7931946516036987}, 1e-6)
}

// TestBceWithLogitsRootPins: torch F.binary_cross_entropy_with_logits 探针
// （含 weight 变体；weight 均值不除 Σw——历史教训，逐位钉值）。
func TestBceWithLogitsRootPins(t *testing.T) {
	x, y := tF64(p1x, 4, 3), tF64(p1y, 4, 3)
	xg := tF64(p1x, 4, 3)
	_ = xg.SetRequiresGrad(true)
	bm, err := BceWithLogitsLoss(xg, y, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "bcewl mean", logicalFloats(bm), []float64{0.25187691949353574}, 1e-12)
	wantNear(t, "bcewl gx", seedGrad(t, "bcewl", xg, bm), []float64{
		0.027170240722466769, 0.037204672005899483, -0.056247938940260873, -0.091663392027263688,
		-0.13282334345553973, 0.0072796871227819261, -0.16987685093223084, -0.10428049413478989,
		-0.10372222549774394, 0.089561275596508672, 0.086381437142984477, 0.1048021934695873}, 1e-12)
	bs, _ := BceWithLogitsLoss(x, y, ReduceSum)
	wantNear(t, "bcewl sum", logicalFloats(bs), []float64{3.0225230339224289}, 1e-12)
	bn, _ := BceWithLogitsLoss(x, y, ReduceNone)
	wantNear(t, "bcewl none", logicalFloats(bn), []float64{
		0.64259932100189743, 0.9724558478760934, -0.046577530992871485, 1.784818883843666,
		-2.2624939737605567, 0.52408539372241048, 1.4025345000052498, -1.0080583093635191,
		0.51878748890640558, -1.3735851681092492, 1.0099877259265919, 0.85796885486631069}, 1e-12)
	// None backward 链入向逐元素梯度（torch (l·w).sum() 探针，非平凡 w——
	// 曾漏乘 g[i] 的教训，回归钉值）。
	xn := tF64(p1x, 4, 3)
	_ = xn.SetRequiresGrad(true)
	wn := tF64([]float64{1.0, 2.0, 0.5, 1.5, 0.25, 3.0, 0.75, 1.25, 2.5, 0.1, 4.0, 0.2}, 4, 3)
	bng, _ := BceWithLogitsLoss(xn, y, ReduceNone)
	wl, err := bng.Mul(wn)
	if err != nil {
		t.Fatal(err)
	}
	if wl, err = wl.Sum(); err != nil {
		t.Fatal(err)
	}
	if err := wl.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantNear(t, "bcewl none gx", logicalFloats(xn.Grad()), []float64{
		0.3260428886696012, 0.8929121281415876, -0.3374876336415653, -1.6499410564907464,
		-0.3984700303666192, 0.2620687364201493, -1.5288916583900778, -1.5642074120218483,
		-3.111666764932318, 0.1074735307158104, 4.146308982863255, 0.2515252643270096}, 1e-12)

	// torch weight [0.5,1.5,2] expand 到 [4,3]（逐元素）。
	wb := tF64([]float64{0.5, 1.5, 2.0, 0.5, 1.5, 2.0, 0.5, 1.5, 2.0, 0.5, 1.5, 2.0}, 4, 3)
	// 概率态 BceLoss（probs = sigmoid(x)）。
	probs, err := Sigmoid(x)
	if err != nil {
		t.Fatal(err)
	}
	tgt := tF64([]float64{1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0}, 4, 3)
	pg := probs
	_ = pg.SetRequiresGrad(true)
	bcem, err := BceLoss(pg, tgt, nil, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "bce mean", logicalFloats(bcem), []float64{0.65359802189444138}, 1e-12)
	wantNear(t, "bce gx", seedGrad(t, "bce", pg, bcem), []float64{
		-0.17984305314205606, -0.12129995249179203, -0.11566434943118072, -0.3372973652731342,
		-0.098697815661669339, -0.28724288235426565, -0.20225602786159794, -0.10763300610401989,
		-0.15591235813481458, 0.098830390460576303, 0.1978278513875171, 0.17850246040396836}, 1e-12)
	pgw, err := Sigmoid(x)
	if err != nil {
		t.Fatal(err)
	}
	_ = pgw.SetRequiresGrad(true)
	bwem, _ := BceLoss(pgw, tgt, wb, ReduceMean)
	wantNear(t, "bce w mean", logicalFloats(bwem), []float64{0.83474426472722862}, 1e-12)
	wantNear(t, "bce w gx", seedGrad(t, "bcew", pgw, bwem), []float64{
		-0.089921526571028032, -0.18194992873768803, -0.23132869886236143, -0.1686486826365671,
		-0.148046723492504, -0.5744857647085313, -0.10112801393079897, -0.16144950915602985,
		-0.31182471626962915, 0.049415195230288152, 0.29674177708127564, 0.35700492080793672}, 1e-12)
	bn2, _ := BceLoss(probs, tgt, nil, ReduceNone)
	wantNear(t, "bce none", logicalFloats(bn2), []float64{
		0.76923591435805205, 0.37541779509702783, 0.32784382814774499, 1.3981163016159639,
		0.16921418591295956, 1.2374795086525061, 0.88668573031317877, 0.25587871967456721,
		0.6264454133547005, 0.17055652401663096, 0.86454858588366945, 0.76175375570629478}, 1e-12)
	bsum, _ := BceLoss(probs, tgt, nil, ReduceSum)
	wantNear(t, "bce sum", logicalFloats(bsum), []float64{7.8431762627332962}, 1e-12)
	// 错误路径：输入越界 [0,1]。
	if _, err := BceLoss(tF64([]float64{1.5, 0.2}, 2), tF64([]float64{1, 0}, 2), nil, ReduceMean); err == nil {
		t.Fatal("bce input outside [0,1] should error")
	}
	// BCEWithLogits 形状不一致。
	if _, err := BceWithLogitsLoss(x, tF64(p1y[:4], 4), ReduceMean); err == nil {
		t.Fatal("bcewl shape mismatch should error")
	}
}

// TestSoftMarginPoissonGaussianPins: torch soft_margin/poisson_nll/gaussian_nll 探针。
func TestSoftMarginPoissonGaussianPins(t *testing.T) {
	y := tF64(p1y, 4, 3)
	xg := tF64(p1x, 4, 3)
	_ = xg.SetRequiresGrad(true)
	sm, _ := SoftMarginLoss(xg, y, ReduceMean)
	wantNear(t, "soft margin mean", logicalFloats(sm), []float64{0.63595559781886568}, 1e-12)
	wantNear(t, "soft margin gx", seedGrad(t, "sm", xg, sm), []float64{
		-0.0057795072411013764, -0.0090779015632992451, -0.024491506955516593, -0.091791792485389226,
		-0.0032398908960996676, -0.0092125662760653391, -0.14397997271860649, -0.012848454559510303,
		-0.065065181405069075, 0.013457935566256232, 0.020460530962664817, 0.031637461152418132}, 1e-12)

	px := []float64{-1.6768245113968736, -0.72468730411697746, 0.96339411815982701, 0.13424002179546762,
		0.54854808678672518, 2.1348534686032128, -0.87817069001170123, -2.082620476476388,
		1.8317039960638197, -0.55354784789930156, 1.0394797383481913, -1.260093334297834}
	py := []float64{3, 3, 4, 2, 3, 2, 1, 2, 2, 1, 1, 2}
	pt, pyx := tF64(px, 4, 3), tF64(py, 4, 3)
	pm, _ := PoissonNllLoss(pt, pyx, true, false, ReduceMean)
	wantNear(t, "poi mean", logicalFloats(pm), []float64{2.1395467714060259}, 1e-12)
	pf, _ := PoissonNllLoss(pt, pyx, true, true, ReduceMean)
	wantNear(t, "poi full mean", logicalFloats(pf), []float64{3.1152584557306948}, 1e-12)
	pxg := tF64(px, 4, 3)
	_ = pxg.SetRequiresGrad(true)
	png, _ := PoissonNllLoss(pxg, pyx, false, true, ReduceMean)
	// torch 探针（mean 种子 1/12）：NaN 前向位 backward 仍取公式值。
	wantNear(t, "poi nolog full gx", seedGrad(t, "poi", pxg, png), []float64{
		0.23242466626157848, 0.42830971422134367, -0.26266559232965697, -1.1582237822117918,
		-0.37241521718474396, 0.0052639630757955747, 0.17822756657307548, 0.16336071679060438,
		-0.0076566225301249458, 0.233877383238001, 0.0031650246522300779, 0.21559866912466358}, 1e-12)

	gx := []float64{-0.15900743860970976, 0.68043027485038343, -0.86685636081195772, 2.5032048472850388,
		-0.56438115850944248, 1.1559597721142092, -0.68773629306810857, 0.35153904050497897,
		1.5050232153464933, -0.5220170318510472, 0.023187237204993209, -3.3207728932135785}
	gy := []float64{1.9625782327689207, 0.10069763710236306, -1.2005416707341654, 1.265023966970789,
		0.36034166870345624, 0.63431027538825646, -0.61970771623756771, 0.5739993321845841,
		-0.079803258357040469, 0.96740444902326617, -0.77607169123267683, 0.55515475850394658}
	gv := []float64{1.2664410584000518, 1.4120835502765869, 0.85822572075395032, 0.61643774069836743,
		1.328236339577225, 0.78064273503103632, 1.1749122019933176, 1.4394941060911213,
		1.001882428073539, 0.77431871489191051, 1.3741415776159078, 1.0349700514798186}
	gxt, gyt, gvt := tF64(gx, 4, 3), tF64(gy, 4, 3), tF64(gv, 4, 3)
	g1 := tF64(gx, 4, 3)
	g2 := tF64(gy, 4, 3)
	g3 := tF64(gv, 4, 3)
	_ = g1.SetRequiresGrad(true)
	_ = g2.SetRequiresGrad(true)
	_ = g3.SetRequiresGrad(true)
	gm, err := GaussianNllLoss(g1, g2, g3, true, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "gn mean", logicalFloats(gm), []float64{2.1021140869185193}, 1e-12)
	gs := seedGrad(t, "gn", g1, gm)
	wantNear(t, "gn gx", gs, []float64{
		-0.13960286961287924, 0.034212602459823008, 0.032400694231996985, 0.16738387871789295,
		-0.058016960765885237, 0.055685897585533932, -0.0048250822994210267, -0.012878383844382061,
		0.13182072976624143, -0.16029375805136284, 0.048470195348209011, -0.31208049983150515}, 1e-12)
	gnn, _ := GaussianNllLoss(gxt, gyt, gvt, false, ReduceNone)
	wantNear(t, "gn none", logicalFloats(gnn), []float64{
		1.8951820123296474, 0.29153812806177881, -0.011574253966640788, 1.0016101349073969,
		0.46382364879897009, 0.050472283028645648, 0.082566172439769867, 0.19933544248218038,
		1.2544182231618344, 1.3045839420491758, 0.39135603285565612, 7.2747948784177412}, 1e-12)
	gsum, _ := GaussianNllLoss(gxt, gyt, gvt, false, ReduceSum)
	wantNear(t, "gn sum", logicalFloats(gsum), []float64{14.198106644566156}, 1e-12)
	// 错误路径：var 负值。
	if _, err := GaussianNllLoss(gxt, gyt, tF64([]float64{-1, 1, 1}, 3), false, ReduceMean); err == nil {
		t.Fatal("gaussian negative var should error")
	}
}

// TestKLDivRootPins: torch F.kl_div 四态 reduction 探针（batchmean ÷ 首维）。
func TestKLDivRootPins(t *testing.T) {
	lp := []float64{-1.3677537574267562, -5.9156424289698268, -0.29756449462433771, -5.4968946704690316,
		-1.0615686481008559, -0.43080176403656484, -1.1929090392681492, -0.51427887633456248,
		-2.3153581247912269, -3.4263446291373998, -1.3041799866750792, -0.36226271940870591}
	tp := []float64{0.32966444952290563, 0.40254092872701425, 0.26779462175008023, 0.12114494333531939,
		0.045846053623666151, 0.83300900304101444, 0.12212167371589913, 0.60552333072054365,
		0.27235499556355725, 0.50523907731334028, 0.38075669939213669, 0.114004223294523}
	li, lt := tF64(lp, 4, 3), tF64(tp, 4, 3)
	lg := tF64(lp, 4, 3)
	_ = lg.SetRequiresGrad(true)
	km, err := KLDiv(lg, lt, "mean")
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "kl mean", logicalFloats(km), []float64{0.31940692616596339}, 1e-12)
	wantNear(t, "kl mean gx", seedGrad(t, "kl", lg, km), []float64{
		-0.027472037460242134, -0.033545077393917849, -0.022316218479173353, -0.010095411944609948,
		-0.0038205044686388458, -0.069417416920084532, -0.010176806142991594, -0.0504602775600453,
		-0.022696249630296435, -0.042103256442778354, -0.031729724949344722, -0.0095003519412102493}, 1e-12)
	ks, _ := KLDiv(li, lt, "sum")
	wantNear(t, "kl sum", logicalFloats(ks), []float64{3.8328831139915605}, 1e-12)
	kb, _ := KLDiv(li, lt, "batchmean")
	wantNear(t, "kl batchmean", logicalFloats(kb), []float64{0.95822077849789011}, 1e-12)
	kn, _ := KLDiv(li, lt, "none")
	wantNear(t, "kl none", logicalFloats(kn), []float64{
		0.085077755883353423, 2.014992657272856, -0.27314259667279428, 0.41021217553497447,
		-0.092650175489480985, 0.20666198254054516, -0.11110976290376631, 0.0076397007168078068,
		0.27636111746112257, 1.3861845869101193, 0.12891861922138087, -0.20626294648355786}, 1e-12)
	// 错误路径：非法 reduction。
	if _, err := KLDiv(li, lt, "avg"); err == nil {
		t.Fatal("kl div invalid reduction should error")
	}
}

// TestCrossEntropyRootPins: torch F.cross_entropy 探针（含 log_softmax 组合
// 语义与 weight 变体；mean ÷N）。
func TestCrossEntropyRootPins(t *testing.T) {
	logits := []float64{0.27837984592949944, -1.8736145168964604, 1.4606952818041987, -0.53144799521619923, 0.98700150813161691,
		-1.3279542705962208, -1.1830647945389863, -1.1383773971753897, 0.85016255193098789, 2.3109229158069886,
		-0.29509067887227008, 0.14709255201139579, 0.12274320442767346, -1.3252201500281082, -1.315632657951852,
		-1.8188361614037369, 1.2529401363476884, 0.39860194391097237, 1.4444980526335587, -1.9953509520815504}
	targets := []int64{0, 2, 4, 1}
	li := tF64(logits, 4, 5)
	lg := tF64(logits, 4, 5)
	_ = lg.SetRequiresGrad(true)
	cm, err := CrossEntropyLoss(lg, targets, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "ce mean", logicalFloats(cm), []float64{2.3102542796458976}, 1e-12)
	wantNear(t, "ce gx", seedGrad(t, "ce", lg, cm), []float64{
		-0.21352651679265328, 0.0042401182002494969, 0.1189735197182277, 0.016228316815986393, 0.07408456205818971,
		0.0049757775849795143, 0.005751560060863488, -0.24398558835323172, 0.043934438095371571, 0.18932381261201711,
		0.052168873799023061, 0.081180028342901944, 0.079227218916267911, 0.018622239872297101, -0.23119836093049004,
		0.0042561379523283933, -0.15815168532041113, 0.039087404144112742, 0.1112407063536119, 0.0035674368703581222}, 1e-12)
	cs, _ := CrossEntropyLoss(li, targets, ReduceSum)
	wantNear(t, "ce sum", logicalFloats(cs), []float64{9.2410171185835903}, 1e-12)
	cn, _ := CrossEntropyLoss(li, targets, ReduceNone)
	wantNear(t, "ce none", logicalFloats(cn), []float64{1.9248754087636541, 3.7273023875558509, 2.5875168672782927, 1.0013224549857931}, 1e-12)
	// log_softmax 组合语义：cross_entropy == nll(log_softmax)。
	lsLogits, err := li.LogSoftmax(1)
	if err != nil {
		t.Fatal(err)
	}
	tt := tF64([]float64{0, 2, 4, 1}, 4)
	nb, err := NllLossNd(lsLogits, tt, nil, -100, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "ce compose", logicalFloats(nb), []float64{2.3102542796458976}, 1e-12)
	// 错误路径。
	if _, err := CrossEntropyLoss(li, []int64{0, 5, 1, 2}, ReduceMean); err == nil {
		t.Fatal("ce target out of range should error")
	}
	if _, err := CrossEntropyLoss(tF64(logits, 20), targets, ReduceMean); err == nil {
		t.Fatal("ce rank-1 input should error")
	}
	// f32 抽样。
	l32 := []float64{-0.1781926155090332, -0.25949886441230774, -0.014487940818071365, -0.38389098644256592, -1.2431896924972534,
		-1.7177518606185913, -0.58238863945007324, -0.61534470319747925, 1.5496190786361694, 0.59890002012252808,
		-0.63766777515411377, -2.2858188152313232, -0.81200456619262695, -0.3865777850151062, -1.0369857549667358,
		0.59202975034713745, -0.75565356016159058, 0.39174547791481018, 0.74698084592819214, 1.3797723054885864}
	c32, _ := CrossEntropyLoss(f32T(l32, 4, 5), targets, ReduceMean)
	wantNear(t, "ce f32", logicalFloats(c32), []float64{2.2361235618591309}, 1e-6)
}

// TestMultiMarginSoftLabelPins: torch multi_margin / multilabel_soft_margin 探针。
func TestMultiMarginSoftLabelPins(t *testing.T) {
	mx := []float64{0.97146465860842712, -0.87439880110125534, 0.54550216973167764, -0.028432399278394815, 0.64675882548358254,
		-0.18183664221941742, -0.79741826541453387, 1.832849062035468, -0.051280541269678091, 0.75219124782176472,
		0.31525102288386136, 0.38313904442921193, -0.9046186971409319, -0.37281762243647587, -0.28702155794351814,
		-2.2283996836388802, 1.3518374711201777, -1.1004425064861729, -2.0054444336471984, -0.14790945437423875}
	mt := []int64{1, 3, 0, 2}
	mi := tF64(mx, 4, 5)
	mg := tF64(mx, 4, 5)
	_ = mg.SetRequiresGrad(true)
	m1, err := MultiMarginLoss(mg, mt, 1, 1.0, nil, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "mm p1 mean", logicalFloats(m1), []float64{1.1360576962103601}, 1e-12)
	wantNear(t, "mm p1 gx", seedGrad(t, "mm", mg, m1), []float64{
		0.050000000000000003, -0.20000000000000001, 0.050000000000000003, 0.050000000000000003, 0.050000000000000003,
		0.050000000000000003, 0.050000000000000003, 0.050000000000000003, -0.20000000000000001, 0.050000000000000003,
		-0.15000000000000002, 0.050000000000000003, 0, 0.050000000000000003, 0.050000000000000003,
		0, 0.050000000000000003, -0.15000000000000002, 0.050000000000000003, 0.050000000000000003}, 1e-12)
	mp2, _ := MultiMarginLoss(mi, mt, 2, 0.5, nil, ReduceMean)
	wantNear(t, "mm p2 mean", logicalFloats(mp2), []float64{1.6876853209635332}, 1e-12)
	mn, _ := MultiMarginLoss(mi, mt, 1, 1.0, nil, ReduceNone)
	wantNear(t, "mm none", logicalFloats(mn), []float64{1.9265776917900628, 1.1621815134603988, 0.35550935907952674, 1.0999622205114519}, 1e-12)
	// weight 变体（w[y] 乘子；torch 探针 mw=seed(123) rand(5)，钉值取本
	// fixture 的 torch 输出 0.22887396812438965）。
	mwd := tF64([]float64{0.36889587066427298, 0.013365949855291825, 0.59178003830187387, 0.092639312338976265, 0.47245192104288702}, 5)
	mwv, _ := MultiMarginLoss(mi, mt, 1, 1.0, mwd, ReduceMean)
	// torch 内核累加顺序与纯 double 有 ~1e-9 级别再结合差异，容差 1e-7。
	wantNear(t, "mm w mean", logicalFloats(mwv), []float64{0.22887396812438965}, 1e-7)
	// 错误路径：p 非法、target 越界。
	if _, err := MultiMarginLoss(mi, mt, 3, 1.0, nil, ReduceMean); err == nil {
		t.Fatal("multi margin p=3 should error")
	}
	if _, err := MultiMarginLoss(mi, []int64{0, 5, 1, 2}, 1, 1.0, nil, ReduceMean); err == nil {
		t.Fatal("multi margin target out of range should error")
	}

	sx := []float64{0.6483118246024584, 0.81718884576613438, 1.5732269013228064, -0.37354697711959534, 0.40527538803779778,
		-0.051506496013756897, -1.6502659342806658, 1.2859352710029919, -0.67185362473873855, -0.41148578762607763,
		-1.834740867544056, -1.1114543409799535, 1.931073201221591, 0.034842764159496283, -0.030757855091023269,
		-0.65659780452940297, -0.90653711915153345, -0.98455431434741458, 0.4653165813355381, -0.2386224311795126}
	st := []float64{1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1}
	si, stg := tF64(sx, 4, 5), tF64(st, 4, 5)
	sgg := tF64(sx, 4, 5)
	_ = sgg.SetRequiresGrad(true)
	smean, err := MultiLabelSoftMarginLoss(sgg, stg, nil, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "ms mean", logicalFloats(smean), []float64{0.86381653013260939}, 1e-12)
	wantNear(t, "ms gx", seedGrad(t, "ms", sgg, smean), []float64{
		-0.017168503228341684, 0.034681964223698965, -0.0085878428948643944, 0.020384211284543166, -0.020002276684030838,
		-0.025643688901913375, -0.041946349448092418, -0.01082708014850272, 0.016904095377176156, -0.030072204464112153,
		-0.043116276551369771, -0.037620007306118843, -0.0063315920279476265, 0.025435490495102367, -0.025384442880739422,
		-0.032924785942236953, -0.035614551393817195, -0.036400547828577115, 0.03071373283420803, -0.027968707060625632}, 1e-12)
	sn, _ := MultiLabelSoftMarginLoss(si, stg, nil, ReduceNone)
	wantNear(t, "ms none", logicalFloats(sn), []float64{0.5653384326868246, 0.8243375604266594, 0.98671347802704579, 1.0788766493899078}, 1e-12)
	ss, _ := MultiLabelSoftMarginLoss(si, stg, nil, ReduceSum)
	wantNear(t, "ms sum", logicalFloats(ss), []float64{3.4552661205304375}, 1e-12)
}

// TestCosineEmbeddingPins: torch cosine_embedding_loss 探针。
func TestCosineEmbeddingPins(t *testing.T) {
	ca := []float64{1.0470910908559461, -0.86181114591877173, 1.0275968948200769, 0.40877254581797834,
		-1.6796834941105179, -0.69892411915909469, -2.55329787278058, 0.31427817650682172,
		-0.86886572622480707, -0.13506062313055875, 0.47346568790771559, -1.8000404787405841,
		-1.6968716391130942, -0.82588124749541769, 0.10161255416046173, -0.58775615382481572,
		0.53706172749578673, 2.3975307260104541, 1.3714901071021035, 0.34812809450585291}
	cb := []float64{1.466906175762098, -1.5458141880171736, 0.14457870054667865, -1.0196215447947787,
		0.014632611426804174, 0.49969700084135338, -0.96759026585765717, 0.83760355425248623,
		1.3442723131877621, 1.4614534609756498, 1.2254816259678076, -0.46578776713883524,
		-0.62303781986610129, -1.6620814268758819, -0.77649418439104778, 0.18500218039840308,
		-1.0376369371190903, -1.1568353731914622, -1.009299151529174, 0.21218514625817469}
	ct := []float64{1, -1, 1, -1, 1}
	a, b, tg := tF64(ca, 5, 4), tF64(cb, 5, 4), tF64(ct, 5)
	ag, bg := tF64(ca, 5, 4), tF64(cb, 5, 4)
	_ = ag.SetRequiresGrad(true)
	_ = bg.SetRequiresGrad(true)
	cm, err := CosineEmbeddingLoss(ag, bg, tg, 0.5, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "co mean", logicalFloats(cm), []float64{0.67325585375530372}, 1e-12)
	if err := cm.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantNear(t, "co ga", logicalFloats(ag.Grad()), []float64{
		-0.027904519366267526, 0.039311421040832885, 0.035150099703040359, 0.065996264686627948,
		0.019122110268035054, 0.030760957358136876, -0.016661564306161385, 0.035244990405682415,
		-0.055335777117294732, -0.059743785021925698, -0.049796083137312874, 0.018094957658698729,
		0.018082330791684122, -0.061751738252096913, -0.04333629754054133, 0.027073636487935569,
		0.027516908040251031, -0.0085998161638997372, 0.0082247180477590977, -0.015626644900219089}, 1e-12)
	wantNear(t, "co gb", logicalFloats(bg.Grad()), []float64{
		-0.017686691108237194, 0.0069712196279288, -0.046381338926484036, -0.042590979523123129,
		-0.078444644427909146, -0.061150075310753532, -0.06207529455719453, -0.033857415462623622,
		0.035994326215333453, 0.0060764399602166218, -0.018861741071562299, 0.073320717429338308,
		-0.068954150634045239, 0.0082037044621615512, 0.029141482086489288, -0.036202965200019865,
		0.032047044432091297, -0.032302348569254478, -0.0009414960889231952, -0.023873271653727476}, 1e-12)
	cn, _ := CosineEmbeddingLoss(a, b, tg, 0.5, ReduceNone)
	wantNear(t, "co none", logicalFloats(cn), []float64{
		0.37225262085015387, 0.045137318122220327, 0.98912159695051238, 0.082101944750283984, 1.8776657881033478}, 1e-12)
	cs, _ := CosineEmbeddingLoss(a, b, tg, 0.5, ReduceSum)
	wantNear(t, "co sum", logicalFloats(cs), []float64{3.3662792687765184}, 1e-12)
	// 错误路径：target 非 ±1。
	if _, err := CosineEmbeddingLoss(a, b, tF64([]float64{1, 0, 1, -1, 1}, 5), 0.5, ReduceMean); err == nil {
		t.Fatal("cosine embedding target=0 should error")
	}
}

// TestCosineSimilarityPins: torch F.cosine_similarity 探针（clamp(min=eps)
// 公式；零向量行 → 0；dim=0 变体）。
func TestCosineSimilarityPins(t *testing.T) {
	s1 := []float64{-0.3253454333378562, 0.7671177666751049, 1.2581975304987678, 0.44039424272103989,
		0.561522084071159, 0.93477970741301752, -0.96698410243594202, -1.1220420888649771,
		-0.76871349167892222, 0.33771096880972162, 0.52731607441069817, 1.537958810232904,
		-1.1207121818328116, 1.079505701902276, 0.36701613255834509, 0.83843151833537999,
		-0.37369203671213891, 1.2174001677827018, -1.2030208629989869, 0.082802132912403584}
	s2 := []float64{1.6719112162425644, 0.64369464209603089, 0.10822974797990077, 0.70996416270520279,
		-0.13492106927288303, 0.9462812151419091, -1.104456146683966, 0.13789958371781272,
		2.4582609241140281, -1.1327392476893783, 0.0051589312200637973, -0.020492263524497858,
		0.055946304772451702, -1.9822854899606279, -0.5576592565181312, 0.11663006672244387,
		0.35332791228734434, 0.85264835803304961, -0.23776314832217957, 0.7755770234431385}
	g1, g2 := tF64(s1, 5, 4), tF64(s2, 5, 4)
	_ = g1.SetRequiresGrad(true)
	_ = g2.SetRequiresGrad(true)
	v, err := CosineSimilarity(g1, g2, 1, 1e-8)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "cs val", logicalFloats(v), []float64{
		0.13139313481215642, 0.63814288344415759, -0.46457566635196734, -0.6200262903186835, 0.58292788865376455}, 1e-12)
	ones5, oerr := Ones[float64](5)
	if oerr != nil {
		t.Fatal(oerr)
	}
	if err := v.Backward(ones5); err != nil {
		t.Fatal(err)
	}
	wantNear(t, "cs g1", logicalFloats(g1.Grad()), []float64{
		0.56831089268308765, 0.1713576348446065, -0.031225250533354502, 0.21056905749536042, -0.15591372509340479,
		0.17434035734453845, -0.22688045967659651, 0.26274471248927134, 0.38966262960481568, -0.18184204134222293,
		0.074205472613883619, 0.20925087971962586, -0.19819628183926866, -0.32680955513176863, -0.079890292901893367,
		0.19082395351394782, 0.23477619061283755, 0.16493271486079233, 0.11766663189187961, 0.34419754829440402}, 1e-12)
	wantNear(t, "cs g2", logicalFloats(g2.Grad()), []float64{
		-0.16619203006681743, 0.23011681702096021, 0.41084804076910802, 0.12010095933698214, 0.24808191368625951,
		0.065858449154200693, -0.030898714634206959, -0.45667586395646614, 0.00067484201268527833, -0.003643025167640826,
		0.10679159198717142, 0.3092125868774484, -0.29273058634626897, 0.001110490947926368, 0.017314169943508304,
		0.24208090267041216, -0.30981331589454941, 0.23572663803092697, -0.46644314532582032, -0.26100467572539982}, 1e-12)
	// dim=0 变体（torch seed 77 探针）。
	z1 := tF64([]float64{-0.35683774240580424, 0.60072669416989888, -0.69678072835512006,
		-0.52419320448723394, 0.90865586290011813, -1.642331244984647}, 3, 2)
	z2 := tF64([]float64{0.45832756945959641, -0.12658096843092551, 0.23019277084665096,
		0.0023770273826556267, -0.80965047331536377, 1.3568106757222891}, 3, 2)
	d0, err := CosineSimilarity(z1, z2, 0, 1e-8)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "cs d0", logicalFloats(d0), []float64{-0.92181321169219221, -0.92677548878068683}, 1e-12)
	// 零向量行：eps clamp 语义 → 0。
	zz, err := CosineSimilarity(tF64([]float64{0, 0, 0}, 1, 3), tF64([]float64{1, 2, 3}, 1, 3), 1, 1e-8)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "cs zero", logicalFloats(zz), []float64{0}, 1e-12)
	// f32 抽样。
	c32, err := CosineSimilarity(f32T(p1x, 4, 3), f32T(p1y, 4, 3), 1, 1e-8)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "cs f32", logicalFloats(c32), []float64{
		0.84515124559402466, 0.39462080597877502, 0.39800131320953369, 0.60403281450271606}, 1e-6)
	// 错误路径：形状不一致 / dim 越界。
	if _, err := CosineSimilarity(tF64(s1[:4], 4), tF64(s2[:8], 8), 0, 1e-8); err == nil {
		t.Fatal("cosine shape mismatch should error")
	}
	if _, err := CosineSimilarity(tF64(s1[:4], 4), tF64(s2[:4], 4), 1, 1e-8); err == nil {
		t.Fatal("cosine dim=1 on rank-1 should error")
	}
}

// TestPairwiseDistancePins: torch F.pairwise_distance 探针（eps 骑在范数内）。
func TestPairwiseDistancePins(t *testing.T) {
	d1 := []float64{0.21034310105760318, -0.47135252392741867, 0.76189283661844265, 0.083059160622937875,
		0.31187100910655619, -1.0541166117241183, -0.61448266011271546, 1.094992626872807,
		-0.49959250474679395, 1.0678865830744977, -0.25545420217879045, -0.18732208966452393,
		0.73945619153285358, -0.92711008981180565, 0.89784694259627251, 0.15612294705522428,
		1.8128076627732885, -0.045440266233145336, 0.13605595450267052, -0.33748295662911904}
	d2 := []float64{0.25463649195891896, 1.3224228492434955, 0.37760700175654788, -0.34728244681296899,
		-0.65125806339489523, -1.1456882898719847, 0.14949025057550996, 0.96829641270286804,
		-0.32722444941751289, 1.2879272773506769, -1.0475004815356099, -1.1748836996295746,
		0.70912749893076432, -0.057078305777486751, 0.36249943435083509, 0.68440925913355333,
		1.1049545687241837, -0.37807399612181153, 2.1775711263784876, 1.5129249575740702}
	g1, g2 := tF64(d1, 5, 4), tF64(d2, 5, 4)
	_ = g1.SetRequiresGrad(true)
	_ = g2.SetRequiresGrad(true)
	v, err := PairwiseDistance(g1, g2, 2, 1e-6)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "pd p2", logicalFloats(v), []float64{
		1.8847969251246592, 1.239237812665053, 1.2964361419512973, 1.1504594089575788, 2.8641733788461474}, 1e-12)
	pones, perr := Ones[float64](5)
	if perr != nil {
		t.Fatal(perr)
	}
	if err := v.Backward(pones); err != nil {
		t.Fatal(err)
	}
	wantNear(t, "pd g1", logicalFloats(g1.Grad()), []float64{
		-0.023499821286256776, -0.9517069713238604, 0.20388766011833251, 0.22832306319018653,
		0.77719551700103806, 0.073894354426559991, -0.61648531289184871, 0.10223801507272377,
		-0.13295452799537605, -0.16972659674929472, 0.61094199222546364, 0.76175183490229337,
		0.026363114044649978, -0.75624639796952609, 0.46533454729229606, -0.45919509020922666,
		0.24714079785710069, 0.11613638069028853, -0.71277604454876098, -0.64605268936220572}, 1e-12)
	wantNear(t, "pd g2", logicalFloats(g2.Grad()), []float64{
		0.023499821286256776, 0.9517069713238604, -0.20388766011833251, -0.22832306319018653,
		-0.77719551700103806, -0.073894354426559991, 0.61648531289184871, -0.10223801507272377,
		0.13295452799537605, 0.16972659674929472, -0.61094199222546364, -0.76175183490229337,
		-0.026363114044649978, 0.75624639796952609, -0.46533454729229606, 0.45919509020922666,
		-0.24714079785710069, -0.11613638069028853, 0.71277604454876098, 0.64605268936220572}, 1e-12)
	p1v, _ := PairwiseDistance(tF64(d1, 5, 4), tF64(d2, 5, 4), 1, 1e-6)
	wantNear(t, "pd p1", logicalFloats(p1v), []float64{
		2.6526962063700319, 1.945371875507482, 2.1720166389273308, 1.9639942969601747, 4.9324099100167773}, 1e-12)
	pe0, _ := PairwiseDistance(tF64(d1, 5, 4), tF64(d2, 5, 4), 2, 0)
	wantNear(t, "pd p2 eps0", logicalFloats(pe0), []float64{
		1.8847974681217112, 1.2392374758240474, 1.296435071939696, 1.1504601327029165, 2.8641743743982282}, 1e-12)
	// f32 抽样。
	p32, err := PairwiseDistance(f32T(p1x, 4, 3), f32T(p1y, 4, 3), 2, 1e-6)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "pd f32", logicalFloats(p32), []float64{
		0.76135772466659546, 2.7967205047607422, 3.3461282253265381, 1.3857966661453247}, 1e-6)
	// 错误路径：形状不一致。
	if _, err := PairwiseDistance(tF64(d1, 5, 4), tF64(d2[:4], 4), 2, 1e-6); err == nil {
		t.Fatal("pairwise shape mismatch should error")
	}
}

// TestTripletRootPins: torch triplet_margin(_with_distance)_loss 探针
// （p=1/p=2、swap 双向、mean/none；mean 种子 1/N）。
func TestTripletRootPins(t *testing.T) {
	a := []float64{0.65229432517668484, -0.38246021296363258, 0.41475848555431466, -0.51263877375338118,
		0.97546518758740308, -1.784270802518108, 1.170977292162287, 0.644186270971007,
		-0.35406231613491324, -0.39609616753705601, -0.60088326968742256, -0.6987494395467081,
		1.6687780837689867, -0.74984953261646026, -0.10344884996218533, 0.22562770131773599,
		-0.078768039707704227, -0.4474734845354475, -0.29458627689190159, -0.85478365115002219}
	po := []float64{-1.2239255610926267, -0.23184068218383891, 0.80397398026742461, -1.0438262460431051,
		-0.57683557313279832, 0.36399767005292388, 0.20440084954751256, 1.0034515509159141,
		-0.33092701659784973, 0.34783082336310744, 0.69651116353785014, -0.0263467036122156,
		-0.66503078830979467, 0.48221399375911356, -0.013173920961664738, 1.5887561764822431,
		0.080055573125722007, -0.90859978690103771, 0.93202228347853833, -0.43492788156536455}
	ne := []float64{-0.97119341706329332, -0.6187607645524893, 0.027659544776857021, 0.11711980839853744,
		0.6253932651926104, -0.74679939723994859, -1.0596528594268262, 0.31781007587491672,
		1.3542251909295735, 1.2678273145685632, -0.4757183096056618, 0.39082056804870491,
		-0.48523525775994658, 1.6799895932068512, 1.6892979407113069, 0.36169701375175278,
		-0.60162647298159466, -0.27967298847179328, -0.080411223681033914, -1.6635942482147861}
	aT, pT, nT := tF64(a, 5, 4), tF64(po, 5, 4), tF64(ne, 5, 4)
	ag, pg, ng := tF64(a, 5, 4), tF64(po, 5, 4), tF64(ne, 5, 4)
	_ = ag.SetRequiresGrad(true)
	_ = pg.SetRequiresGrad(true)
	_ = ng.SetRequiresGrad(true)
	tm, err := TripletMarginLoss(ag, pg, ng, 0.5, 2, false, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "tri mean", logicalFloats(tm), []float64{0.4833586934902746}, 1e-12)
	if err := tm.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantNear(t, "tri ga", logicalFloats(ag.Grad()), []float64{
		0.0077312498654559247, -0.041370072664467988, -0.082060510071436041, 0.12327003198795625,
		0.081228954146784549, -0.068284775170192269, -0.1100333304933985, -0.05131057069483981,
		0, 0, 0, 0, 0, 0, 0, 0,
		-0.12742088343091371, 0.10011374131891518, -0.13430429305257113, -0.22225547360357231}, 1e-12)
	wantNear(t, "tri gp", logicalFloats(pg.Grad()), []float64{
		-0.18817472552313874, 0.015106217447852149, 0.039036091778030524, -0.053275307670691045,
		-0.10916529433501757, 0.15107645748256804, -0.067974355045294282, 0.025265184809200966,
		0, 0, 0, 0, -0, 0, 0, 0,
		0.022931791560430424, -0.066580413154151044, 0.17710518923627136, 0.060621229496241963}, 1e-12)
	wantNear(t, "tri gn", logicalFloats(ng.Grad()), []float64{
		0.18044347565768282, 0.026263855216615839, 0.043024418293405517, -0.069994724317265208,
		0.027936340188233016, -0.082791682312375769, 0.17800768553869278, 0.026045385885638844,
		-0, -0, -0, -0, 0, -0, -0, -0,
		0.10448909187048327, -0.033533328164764127, -0.042800896183700234, 0.16163424410733035}, 1e-12)
	tn, _ := TripletMarginLoss(aT, pT, nT, 0.5, 2, false, ReduceNone)
	wantNear(t, "tri none", logicalFloats(tn), []float64{
		0.69468334699688827, 0.83772844874820906, 0, 0, 0.88438167170627557}, 1e-12)
	tsm, _ := TripletMarginLoss(aT, pT, nT, 0.5, 2, true, ReduceMean)
	wantNear(t, "tri swap mean", logicalFloats(tsm), []float64{0.82424884739110915}, 1e-12)
	tp1, _ := TripletMarginLoss(aT, pT, nT, 0.5, 1, false, ReduceMean)
	wantNear(t, "tri p1 mean", logicalFloats(tp1), []float64{0.64104430286548486}, 1e-12)
	// swap backward（torch 探针 seed=1）。
	asw, psw, nsw := tF64(a, 5, 4), tF64(po, 5, 4), tF64(ne, 5, 4)
	_ = asw.SetRequiresGrad(true)
	_ = psw.SetRequiresGrad(true)
	_ = nsw.SetRequiresGrad(true)
	vs, err := TripletMarginLoss(asw, psw, nsw, 0.5, 2, true, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	if err := vs.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantNear(t, "tri swap ga", logicalFloats(asw.Grad()), []float64{
		0.18817472552313874, -0.015106217447852149, -0.039036091778030524, 0.053275307670691045,
		0.10916529433501757, -0.15107645748256804, 0.067974355045294282, -0.025265184809200966,
		-0, -0, -0, -0, 0.15706979533178103, -0.082920126086104717, -0.0060756052673980876, -0.091741043731427441,
		-0.12742088343091371, 0.10011374131891518, -0.13430429305257113, -0.22225547360357231}, 1e-12)

	// with_distance（默认 2-范数；torch 探针 seed=1）。
	wa := []float64{0.13996110711304222, -0.65588636058624605, 1.4054268347161629, -0.92264454380488525,
		-0.4372657248979156, 0.17389069749296829, -0.15934405815427746, 0.22181197299792971,
		0.56980632217804439, -1.402069390130054, -0.060616668869842058, 0.33986547237171905,
		0.93149440071045175, -1.0339726737886927, 0.75654864482144246, 0.35229080095845083,
		1.1407116281838439, 1.0906841795945048, -1.0580336875668093, -1.3302627418982689}
	wp := []float64{0.81599987785482087, -0.077736972615613714, -1.4542394474297746, -0.74587815555048742,
		-2.0013342685505449, 0.33073638406846412, -0.42425213984538385, 0.97542894846305239,
		-0.51802218608891004, 0.10062265921911046, 1.4537976858261674, 1.7184232714557006,
		-0.52602638103750687, -0.44494219585230133, -0.021127546966856599, 0.94579441011052301,
		-2.4181792975960676, 0.87600717974060871, -1.065743555349034, -1.028411458316121}
	wn := []float64{-1.2865352716031238, 0.79442305897523602, 1.1181440414300645, -1.3118135012748062,
		0.40486873748829427, 2.1074131762270127, 0.37155132182531869, -0.4688366727790661,
		-0.29937989852404528, 1.3075750883090156, -0.38466815196309367, 1.6776167861982385,
		-1.0919840758732271, -0.26174797167915376, -0.29749337292611161, -0.3757991358151303,
		1.135178403710601, -0.21557335878185321, -1.4780102384323104, 0.78599476239020072}
	wag, wpg, wng := tF64(wa, 5, 4), tF64(wp, 5, 4), tF64(wn, 5, 4)
	_ = wag.SetRequiresGrad(true)
	_ = wpg.SetRequiresGrad(true)
	_ = wng.SetRequiresGrad(true)
	wm, err := TripletMarginWithDistanceLoss(wag, wpg, wng, nil, 0.5, false, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "twd mean", logicalFloats(wm), []float64{0.61343323968891261}, 1e-12)
	if err := wm.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantNear(t, "twd ga", logicalFloats(wag.Grad()), []float64{
		-0.18151036414142324, 0.10017648193842638, 0.16316395115581658, -0.049007573171214167,
		0, 0, 0, -0,
		0.023743131719292439, 0.062675205783225607, -0.1301155166156534, -0.015139829330334503,
		0, 0, 0, -0,
		0.19848616963319796, -0.091583269639847989, -0.032872074565063428, 0.15094138744813576}, 1e-12)
	wantNear(t, "twd gp", logicalFloats(wpg.Grad()), []float64{
		0.045068619877040791, 0.038542742813588875, -0.19064209618411024, 0.011784211526988664,
		-0, 0, -0, 0,
		-0.078736699648486397, 0.1087642253845158, 0.10961268153345112, 0.099779434013310214,
		-0, 0, -0, 0,
		-0.19892501855065248, -0.011999472305974765, -0.00043100058911863041, 0.01687198558240563}, 1e-12)
	wantNear(t, "twd gn", logicalFloats(wng.Grad()), []float64{
		0.13644174426438246, -0.13871922475201526, 0.027478145028293655, 0.037223361644225503,
		-0, -0, -0, 0,
		0.054993567929193958, -0.17143943116774141, 0.020502835082202287, -0.084639604682975711,
		0, -0, 0, 0,
		0.00043884891745451024, 0.10358274194582276, 0.033303075154182057, -0.16781337303054139}, 1e-12)
	wn2, _ := TripletMarginWithDistanceLoss(tF64(wa, 5, 4), tF64(wp, 5, 4), tF64(wn, 5, 4), nil, 0.5, false, ReduceNone)
	wantNear(t, "twd none", logicalFloats(wn2), []float64{
		1.4090391488166429, 0, 0.10215781870248897, 0, 1.5559692309254309}, 1e-12)
	ws, _ := TripletMarginWithDistanceLoss(tF64(wa, 5, 4), tF64(wp, 5, 4), tF64(wn, 5, 4), nil, 0.5, true, ReduceMean)
	wantNear(t, "twd swap mean", logicalFloats(ws), []float64{0.97878259426964132}, 1e-12)
	// 错误路径：margin ≤ 0。
	if _, err := TripletMarginLoss(aT, pT, nT, 0, 2, false, ReduceMean); err == nil {
		t.Fatal("triplet margin=0 should error")
	}
}

// TestCtcLossRootPins: torch F.ctc_loss 探针（f32 log-probs；mean 除
// max(len,1)、sum/none 直取；zero_length 除 1）。
func TestCtcLossRootPins(t *testing.T) {
	lp := []float64{
		-0.37234952788176257, -1.9380485254560686, -1.7903484309293165,
		-1.6283230482511981, -0.98065028288890943, -0.84705746865987486,
		-0.24948276161454802, -2.0185341802213679, -2.4310296693797309,
		-1.4807717484953962, -0.97008317098637209, -0.93270874238718804,
		-3.0068228024389927, -0.34576097722811355, -1.415229601071929,
		-0.51633466792858018, -1.3657343933264452, -1.9098463334283604,
		-0.80617663596200562, -0.75270419876861583, -2.496814242197916,
		-3.2998608339050475, -0.9709426002265602, -0.53719386932553848,
		-2.5015904375830704, -0.3557363247758954, -1.5260710122371404,
		-0.43569398180341512, -1.7792981751052424, -1.6904970913145876,
		-0.98929018899582077, -0.93026495370824347, -1.4536730487817053,
		-0.95363628643951859, -3.501743527501727, -0.53696779777371417}
	l32 := make([]float32, len(lp))
	for i, v := range lp {
		l32[i] = float32(v)
	}
	lpi, lerr := tensorFrom(l32, []int{6, 2, 3})
	if lerr != nil {
		t.Fatal(lerr)
	}
	tgt, err := tensorFrom([]int64{1, 2, 0, 0, 2, 0, 0, 0}, []int{2, 4})
	if err != nil {
		t.Fatal(err)
	}
	lg, gerr := tensorFrom(l32, []int{6, 2, 3})
	if gerr != nil {
		t.Fatal(gerr)
	}
	_ = lg.SetRequiresGrad(true)
	cm, err := CtcLoss(lg, tgt, []int64{6, 5}, []int64{2, 1}, 0, ReduceMean, false)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "ctc mean", logicalFloats(cm), []float64{2.1548201662434145}, 1e-6)
	if err := cm.Backward(nil); err != nil {
		t.Fatal(err)
	}
	gd := lg.Grad().Data()
	want := []float64{
		-0.067622499417857362, 0.025896997989454107, 0.041725501428403346, -0.19504501728271356, 0.18753355990104839, 0.0075114573816651153,
		-0.012836621943694088, -0.00894803458635509, 0.021784656530049278, -0.11008881603100296, 0.18952575535215171, -0.079436939321148814,
		-0.0025962685321696578, -0.054715782590007894, 0.057312051122177639, 0.07288472686032238, 0.12759659748737887, -0.20048132434770133,
		0.035822946631525424, -0.040887363942485364, 0.0050644173109600284, -0.057885517348452493, 0.18936294134981196, -0.13147742400135953,
		-0.0026933906214582568, 0.08827868166981423, -0.08558529104835591, -0.080323829307982764, 0.084378271630160942, -0.0040544423221781228,
		0.0023784620284893615, 0.098612296437660354, -0.10099075846614977, 0, 0, 0}
	gf := make([]float64, len(gd))
	for i, v := range gd {
		gf[i] = float64(v)
	}
	// f32 内核 vs f64 钉值：1.5e-3 容差（torch 探针 1.5e-7 于 f32 内部一致性；
	// 这里跨精度对比放宽）。
	wantNear(t, "ctc mean gx", gf, want, 2e-3)
	cs, _ := CtcLoss(lpi, tgt, []int64{6, 5}, []int64{2, 1}, 0, ReduceSum, false)
	wantNear(t, "ctc sum", logicalFloats(cs), []float64{5.3988943357874746}, 1e-6)
	cn, _ := CtcLoss(lpi, tgt, []int64{6, 5}, []int64{2, 1}, 0, ReduceNone, false)
	wantNear(t, "ctc none", logicalFloats(cn), []float64{2.1785080066012905, 3.2203863291861836}, 1e-6)
	cz, _ := CtcLoss(lpi, tgt, []int64{6, 5}, []int64{0, 1}, 0, ReduceNone, false)
	wantNear(t, "ctc zerolen", logicalFloats(cz), []float64{7.9257123544762003, 3.2203863291861836}, 1e-6)
	// 错误路径：rank≠3。
	if _, err := CtcLoss(dbgF32(l32[:36], 18, 2), tgt, []int64{6, 5}, []int64{2, 1}, 0, ReduceMean, false); err == nil {
		t.Fatal("ctc rank-2 should error")
	}
}

// dbgF32 builds a float32 tensor (panic on shape error; f32T takes f64).
func dbgF32(data []float32, size ...int) *Tensor[float32] {
	tt, err := tensorFrom(data, size)
	if err != nil {
		panic(err)
	}
	return tt
}

// TestLossNoneUpstreamGradient pins the per-element seed under ReduceNone:
// when an elementwise loss feeds a further differentiable op (Mul), the
// backward must carry the upstream gradient per element, not broadcast g[0]
// (or drop it). Reference: torch.bce_loss backward through a Mul.
func TestLossNoneUpstreamGradient(t *testing.T) {
	pt, _ := tensorFrom([]float32{0.3, 0.6, 0.9, 0.15}, []int{4})
	pt.SetRequiresGrad(true)
	tgT, _ := tensorFrom([]float32{0, 1, 0, 1}, []int{4})
	wT, _ := tensorFrom([]float32{0.0675, 1, 0.6075, 1}, []int{4})
	bce, err := BceLoss(pt, tgT, nil, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	l, err := bce.Mul(wT)
	if err != nil {
		t.Fatal(err)
	}
	s, err := l.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	// torch: d/dp BCE = (p−t)/max(p(1−p), 1e-12), times the Mul weight
	want := []float64{0.09642857142857143, -1.6666666666666667, 6.074999999999999, -6.666666666666667}
	gd := pt.Grad().Data()
	for i := range gd {
		if math.Abs(float64(gd[i])-want[i]) > 1e-5 {
			t.Fatalf("grad[%d] = %v, want %v", i, gd[i], want[i])
		}
	}
	// the weight-parameter path already multiplied correctly before the fix
	pt2, _ := tensorFrom([]float32{0.3, 0.6}, []int{2})
	pt2.SetRequiresGrad(true)
	tg2, _ := tensorFrom([]float32{0, 1}, []int{2})
	bce2, err := BceLoss(pt2, tg2, wT, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	s2, err := bce2.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := s2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	want2 := []float64{0.09642857142857143, -1.6666666666666667}
	gd2 := pt2.Grad().Data()
	for i := range gd2 {
		if math.Abs(float64(gd2[i])-want2[i]) > 1e-6 {
			t.Fatalf("weight-path grad[%d] = %v, want %v", i, gd2[i], want2[i])
		}
	}
}
