package gotorch

import (
	"math"
	"slices"
	"strings"
	"testing"
)

// TestInplaceScatterPinned：scatter_/index_add_ 钉值。
// torch：[1,2,3].scatter_(0,[2,0],[9,8])=[8,2,9]（重复 index 最后写赢：
// zeros(4).scatter_(0,[1,1],[5,7])=[0,7,0,0]）；index_add_ 重复 index 累加。
func TestInplaceScatterPinned(t *testing.T) {
	x := outF64(t, []float64{1, 2, 3}, 3)
	ind, _ := New([]int64{2, 0}, 2)
	src, _ := New([]float64{9, 8}, 2)
	if r, err := x.ScatterInplace(0, ind, src); err != nil || r != x {
		t.Fatalf("scatter_: %v", err)
	}
	ipWant(t, x.Data(), []float64{8, 2, 9}, 1e-12, "scatter_")
	y := outF64(t, []float64{1, 2, 3}, 3)
	if _, err := y.IndexAddInplace(0, ind, src); err != nil {
		t.Fatalf("index_add_: %v", err)
	}
	ipWant(t, y.Data(), []float64{9, 2, 12}, 1e-12, "index_add_")
	// 注：本仓库 scatter 族（scatterDims）只支持 1-D index；torch 的 2-D index
	// scatter_ 超出该家族能力，与 out-of-place Scatter 一致继承此限制。
	// 重复 index 最后写赢。
	dup := make([]float64, 4)
	for i := range dup {
		dup[i] = 0
	}
	w, _ := New(dup, 4)
	indDup, _ := New([]int64{1, 1}, 2)
	srcDup, _ := New([]float64{5, 7}, 2)
	if _, err := w.ScatterInplace(0, indDup, srcDup); err != nil {
		t.Fatalf("scatter_ dup: %v", err)
	}
	ipWant(t, w.Data(), []float64{0, 7, 0, 0}, 1e-12, "scatter_ dup")
	// index 越界（torch "index out of range in self"）。
	oob, _ := New([]int64{5}, 1)
	if _, err := y.IndexAddInplace(0, oob, src); err == nil {
		t.Fatal("index_add_ oob: want error")
	}
}

// TestInplaceRandomRange：随机族非确定采样按区间断言（rootRand）。
func TestInplaceRandomRange(t *testing.T) {
	Seed(7)
	b, _ := Ones[float64](64)
	if r, err := b.BernoulliInplace(0.5); err != nil || r != b {
		t.Fatalf("bern_: %v", err)
	}
	ones, zeros := 0, 0
	for _, v := range b.Data() {
		if v == 1 {
			ones++
		} else if v == 0 {
			zeros++
		}
	}
	if ones+zeros != 64 {
		t.Fatalf("bern_: only 0/1 allowed, got %d ones %d zeros", ones, zeros)
	}
	Seed(7)
	p, _ := Ones[float64](8)
	if _, err := p.BernoulliInplace(1); err != nil {
		t.Fatalf("bern_ p=1: %v", err)
	}
	ipWant(t, p.Data(), []float64{1, 1, 1, 1, 1, 1, 1, 1}, 0, "bern_ p=1")
	if _, err := p.BernoulliInplace(0); err != nil {
		t.Fatalf("bern_ p=0: %v", err)
	}
	ipWant(t, p.Data(), make([]float64, 8), 0, "bern_ p=0")
	if _, err := p.BernoulliInplace(1.5); err == nil {
		t.Fatal("bern_ p=1.5: want error")
	}
	Seed(7)
	u, _ := Zeros[float64](64)
	if _, err := u.UniformInplace(2, 3); err != nil {
		t.Fatalf("uniform_: %v", err)
	}
	for _, v := range u.Data() {
		if v < 2 || v >= 3 {
			t.Fatalf("uniform_ out of [2,3): %v", v)
		}
	}
	eq, _ := Zeros[float64](3)
	if _, err := eq.UniformInplace(2, 2); err != nil { // torch: low==high 填 low
		t.Fatalf("uniform_ equal: %v", err)
	}
	ipWant(t, eq.Data(), []float64{2, 2, 2}, 1e-12, "uniform_ equal")
	if _, err := u.UniformInplace(3, 2); err == nil { // torch from>to 报错
		t.Fatal("uniform_ low>high: want error")
	}
	Seed(7)
	n, _ := Zeros[float64](64)
	if _, err := n.NormalInplace(5, 0.5); err != nil {
		t.Fatalf("normal_: %v", err)
	}
	var sum float64
	for _, v := range n.Data() {
		sum += v
	}
	mean := sum / 64
	if mean < 4.5 || mean > 5.5 {
		t.Fatalf("normal_ mean %v too far from 5", mean)
	}
	z0, _ := Zeros[float64](3)
	if _, err := z0.NormalInplace(5, 0); err != nil { // std==0 → 全 mean
		t.Fatalf("normal_ std=0: %v", err)
	}
	ipWant(t, z0.Data(), []float64{5, 5, 5}, 1e-12, "normal_ std=0")
	if _, err := z0.NormalInplace(0, -1); err == nil {
		t.Fatal("normal_ std<0: want error")
	}
	ri, _ := Zeros[int64](64)
	if _, err := ri.RandomInplace(5, 10); err != nil {
		t.Fatalf("random_: %v", err)
	}
	for _, v := range ri.Data() {
		if v < 5 || v >= 10 {
			t.Fatalf("random_ out of [5,10): %d", v)
		}
	}
	if _, err := ri.RandomInplace(7, 3); err == nil {
		t.Fatal("random_ low>=high: want error")
	}
	rf, _ := Zeros[float64](16)
	if _, err := rf.RandomInplace(3, 7); err != nil { // float dtype 落整数值
		t.Fatalf("random_ f: %v", err)
	}
	for _, v := range rf.Data() {
		if v != float64(int64(v)) || v < 3 || v >= 7 {
			t.Fatalf("random_ f not integral in [3,7): %v", v)
		}
	}
	// 非 float dtype 拒绝（torch "not implemented for 'Long'"）。
	lng, _ := New([]int64{1, 2}, 2)
	if _, err := lng.UniformInplace(0, 1); err == nil {
		t.Fatal("uniform_ int: want error")
	}
	if _, err := lng.NormalInplace(0, 1); err == nil {
		t.Fatal("normal_ int: want error")
	}
}

// TestNuclearNormPinned：nuclear_norm 钉值（torch 2.12.1）。
// [[1,2],[3,4]] → 5.8309518948453（=Σsvdvals [5.464985704219043,0.36596619062625746]）；
// batch [2,3,4]（seed 3）dim=(1,2)→[4.513948794907883,4.842579389943897]、
// dim=(0,1)→[3.1369788167372263,2.425246239264119,3.2198071736700618,2.09284826606883]。
func TestNuclearNormPinned(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	v, err := a.NuclearNorm(nil, false)
	if err != nil {
		t.Fatalf("nuclear 2x2: %v", err)
	}
	if s, _ := v.Item(); s-s5 < -1e-9 || s-s5 > 1e-9 {
		t.Fatalf("nuclear 2x2: %v != %v", s, s5)
	}
	// batch 固定矩阵：手算两片 3x4/2x4…… 用 svdvals 等价断言（同内核）。
	b := outF64(t, []float64{
		-0.21774879177876416, 0.1466771298110492, 0.6690811213485476, -0.5141241139283437,
		-1.5859705131070332, -0.7477303158580806, 0.653905739227061, 0.9104898970780404,
		1.0784352439814244, 0.34363379791442283, 0.7198251676658504, 0.8306180904619974,
		0.5086538773635347, -1.5265849021757647, -1.9011297009275108, 0.2482403276470407,
		0.028752867895017985, 0.24243710319485537, 0.7841722963522199, -0.9984183369540185,
		1.1860480205849184, 0.4136633498764265, 0.18411092659478248, -0.15401259447374294,
	}, 2, 3, 4)
	vb, err := NuclearNorm(b, []int{1, 2}, false)
	if err != nil {
		t.Fatalf("nuclear batch: %v", err)
	}
	ipWant(t, vb.Data(), []float64{4.513948794907883, 4.842579389943897}, 1e-9, "nuclear dim12")
	// dim=(2,1) 同值（nuclear 对 dim 顺序对称）。
	vb21, err := NuclearNorm(b, []int{2, 1}, false)
	if err != nil {
		t.Fatalf("nuclear dim21: %v", err)
	}
	ipWant(t, vb21.Data(), []float64{4.513948794907883, 4.842579389943897}, 1e-9, "nuclear dim21")
	// dim=(0,1)：shape [4]。
	vd01, err := NuclearNorm(b, []int{0, 1}, false)
	if err != nil {
		t.Fatalf("nuclear dim01: %v", err)
	}
	ipWant(t, vd01.Data(), []float64{3.1369788167372263, 2.425246239264119, 3.2198071736700618, 2.09284826606883}, 1e-9, "nuclear dim01")
	// 负 dim 等价。
	vneg, err := NuclearNorm(b, []int{-2, -1}, false)
	if err != nil {
		t.Fatalf("nuclear neg: %v", err)
	}
	ipWant(t, vneg.Data(), []float64{4.513948794907883, 4.842579389943897}, 1e-9, "nuclear neg")
	// keepdim：[2,1,1]。
	vk, err := NuclearNorm(b, []int{1, 2}, true)
	if err != nil {
		t.Fatalf("nuclear keepdim: %v", err)
	}
	if !slices.Equal(vk.Impl.Sizes, []int{2, 1, 1}) {
		t.Fatalf("keepdim shape %v", vk.Impl.Sizes)
	}
	// nil dims 对 2-D 归约成标量；错误路径：重复/越界 dim、rank<2。
	if _, err := a.NuclearNorm([]int{0, 0}, false); err == nil {
		t.Fatal("dup dims: want error")
	}
	if _, err := a.NuclearNorm([]int{1, 3}, false); err == nil {
		t.Fatal("dim oob: want error")
	}
	if _, err := a.NuclearNorm([]int{0}, false); err == nil {
		t.Fatal("single dim: want error")
	}
	one, _ := New([]float64{1}, 1)
	if _, err := NuclearNorm(one, nil, false); err == nil {
		t.Fatal("1d: want error")
	}
}

// s5 pins Σσ([[1,2],[3,4]]) = 5.8309518948453.
const s5 = 5.8309518948453

// TestNuclearNormGrad：backward = U·diag(g)·Vh（torch autograd 探针钉：
// [[1,2],[3,4]] → [[-0.5144957554275261,0.8574929257125442],
// [0.8574929257125441,0.5144957554275263]]）+ FD。
func TestNuclearNormGrad(t *testing.T) {
	x := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
	y, err := x.NuclearNorm(nil, false)
	if err != nil {
		t.Fatalf("forward: %v", err)
	}
	seed, _ := Ones[float64]() // 0-dim 标量种子（output shape []）
	if err := y.Backward(seed); err != nil {
		t.Fatalf("backward: %v", err)
	}
	ipWant(t, x.Grad().Data(),
		[]float64{-0.5144957554275261, 0.8574929257125442, 0.8574929257125441, 0.5144957554275263},
		1e-9, "nuclear grad 2x2")
	runFDAll(t, "nuclear", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3, 4}, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].NuclearNorm(nil, false) })
	runFDAll(t, "nuclear_batch", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return NuclearNorm(ls[0], []int{1, 2}, false) })
	runFDAll(t, "nuclear_dim01", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return NuclearNorm(ls[0], []int{0, 1}, false) })
}

// --- 激活 in-place / dropout in-place / 一元尾巴 / cum_ / lerp_ / exponential_ ---

// TestSmoothL1LossBase：根包 SmoothL1Loss 钉值（torch 2.12.1 f32 探针：
// inp=[0.1,1,2], tgt=0：β=1 none=[0.005,0.5,1.5]、β=0.5 none=[0.01,0.75,1.75]；
// β=1 mean=0.6683333516120911 grad=[0.03333334,1/3,1/3]；β<0 报错文案）。
func TestSmoothL1LossBase(t *testing.T) {
	in, _ := New([]float64{0.1, 1, 2}, 3)
	tg, _ := New([]float64{0, 0, 0}, 3)
	l1, err := SmoothL1Loss(in, tg, 1.0, ReduceNone)
	if err != nil {
		t.Fatalf("sl1: %v", err)
	}
	ipWant(t, l1.Data(), []float64{0.005000000353902578, 0.5, 1.5}, 1e-9, "sl1 b=1 none")
	l2, err := SmoothL1Loss(in, tg, 0.5, ReduceNone)
	if err != nil {
		t.Fatalf("sl1 b=0.5: %v", err)
	}
	ipWant(t, l2.Data(), []float64{0.010000000707805157, 0.75, 1.75}, 1e-9, "sl1 b=0.5 none")
	lm, err := SmoothL1Loss(in, tg, 1.0, ReduceMean)
	if err != nil {
		t.Fatalf("sl1 mean: %v", err)
	}
	if got := lm.Impl.Data[0]; math.Abs(got-0.6683333333333333) > 1e-9 {
		t.Fatalf("sl1 mean: %v != 0.6683333...", got)
	}
	// β=0 → L1。
	l0, err := SmoothL1Loss(in, tg, 0, ReduceSum)
	if err != nil {
		t.Fatalf("sl1 b=0: %v", err)
	}
	if got := l0.Impl.Data[0]; math.Abs(got-3.1) > 1e-12 {
		t.Fatalf("sl1 b=0 sum: %v != 3.1", got)
	}
	// 梯度（torch 探针 β=1 mean grad=[0.03333334,1/3,1/3]；target grad=0）。
	gi := fdLeafT([]float64{0.1, 1, 2}, 3)
	gt := fdLeafT([]float64{0, 0, 0}, 3)
	lg, err := SmoothL1Loss(gi, gt, 1.0, ReduceMean)
	if err != nil {
		t.Fatalf("sl1 graph: %v", err)
	}
	seed, _ := Ones[float64]()
	if err := lg.Backward(seed); err != nil {
		t.Fatalf("sl1 bwd: %v", err)
	}
	// mean 图路径：seed → Mean 节点除 numel → 局部导数 d/beta（0.1/3/3）。
	ipWant(t, gi.Grad().Data(), []float64{1.0 / 30, 1.0 / 3, 1.0 / 3}, 1e-12, "sl1 grad")
	ipWant(t, gt.Grad().Data(), []float64{-1.0 / 30, -1.0 / 3, -1.0 / 3}, 1e-12, "sl1 tgt grad")
	// none 路径局部导数（无 reduction 除法）：d/beta。
	ni := fdLeafT([]float64{0.1, 1, 2}, 3)
	nt, _ := New([]float64{0, 0, 0}, 3)
	ln, err := SmoothL1Loss(ni, nt, 1.0, ReduceNone)
	if err != nil {
		t.Fatalf("sl1 none: %v", err)
	}
	ns, _ := Ones[float64](3)
	if err := ln.Backward(ns); err != nil {
		t.Fatalf("sl1 none bwd: %v", err)
	}
	ipWant(t, ni.Grad().Data(), []float64{0.1, 1, 1}, 1e-12, "sl1 none grad")
	runFDAll(t, "smooth_l1", []*Tensor[float64]{fdLeafT([]float64{0.1, 1, 2}, 3), fdLeafT([]float64{0, 0, 0}, 3)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return SmoothL1Loss(ls[0], ls[1], 0.5, ReduceMean)
		})
	// 错误路径：β<0（torch 文案）、shape 不匹配。
	if _, err := SmoothL1Loss(in, tg, -1, ReduceMean); err == nil || !strings.Contains(err.Error(), "negative") {
		t.Fatalf("beta<0: got %v", err)
	}
	t3, _ := New([]float64{0, 0, 0, 0}, 4)
	if _, err := SmoothL1Loss(in, t3, 1, ReduceMean); err == nil {
		t.Fatal("shape mismatch: want error")
	}
	// 方法形态。
	m, err := in.SmoothL1Loss(tg, 1.0, ReduceNone)
	if err != nil {
		t.Fatalf("method: %v", err)
	}
	ipWant(t, m.Data(), []float64{0.005000000353902578, 0.5, 1.5}, 1e-9, "sl1 method")
}

func TestInplaceMathShells(t *testing.T) {
	// heaviside_（torch: [0,1,-1] heaviside_ [7,2,3] → [7,1,0]）。
	h := outF64(t, []float64{0, 1, -1}, 3)
	v := outF64(t, []float64{7, 2, 3}, 3)
	ret, err := h.HeavisideInplace(v)
	if err != nil || ret != h {
		t.Fatalf("heaviside_: err %v self %v", err, ret == h)
	}
	ipWant(t, h.Data(), []float64{7, 1, 0}, 0, "heaviside_")
	// int64（torch: [0,1,-1] heaviside_ [5,2,3] → [5,1,0]）。
	hi, _ := New([]int64{0, 1, -1}, 3)
	vi, _ := New([]int64{5, 2, 3}, 3)
	if _, err := hi.HeavisideInplace(vi); err != nil || !slices.Equal(hi.Data(), []int64{5, 1, 0}) {
		t.Fatalf("heaviside_ int pin [5,1,0]: %v %v", hi.Data(), err)
	}
	// deg2rad_（torch: [180,90] → [π/2·2, π/2] f64 逐位）。
	d := outF64(t, []float64{180, 90}, 2)
	if _, err := d.Deg2RadInplace(); err != nil {
		t.Fatalf("deg2rad_: %v", err)
	}
	ipWant(t, d.Data(), []float64{math.Pi, math.Pi / 2}, 1e-12, "deg2rad_")
	// i0_（torch: [1,2] → [1.2660658777520082, 2.279585302336067]；本仓库
	// i0Poly 近似在 1e-7 相对误差内与 torch 一致——特殊函数近似精度，见
	// special.go 探针注释）。
	i0 := outF64(t, []float64{1, 2}, 2)
	if _, err := i0.I0Inplace(); err != nil {
		t.Fatalf("i0_: %v", err)
	}
	ipWant(t, i0.Data(), []float64{1.2660658777520082, 2.279585302336067}, 1e-6, "i0_")
	// nan_to_num_ 默认值（f64: nan→0、±inf→±MaxFloat64；torch 探针一致）。
	n := outF64(t, []float64{math.NaN(), math.Inf(1), math.Inf(-1), 1}, 4)
	nan, pos, neg := 0.0, 5.0, -5.0
	if _, err := n.NanToNumInplace(&nan, &pos, &neg); err != nil {
		t.Fatalf("nan_to_num_: %v", err)
	}
	ipWant(t, n.Data(), []float64{0, 5, -5, 1}, 0, "nan_to_num_ args")
	n2 := outF64(t, []float64{math.NaN(), math.Inf(1), math.Inf(-1), 1}, 4)
	if _, err := n2.NanToNumInplace(nil, nil, nil); err != nil {
		t.Fatalf("nan_to_num_ default: %v", err)
	}
	ipWant(t, n2.Data(), []float64{0, math.MaxFloat64, -math.MaxFloat64, 1}, 0, "nan_to_num_ default")
	// int64 no-op（torch 探针：int nan_to_num_ 原样）。
	ni, _ := New([]int64{1, 2}, 2)
	if _, err := ni.NanToNumInplace(nil, nil, nil); err != nil || !slices.Equal(ni.Data(), []int64{1, 2}) {
		t.Fatalf("nan_to_num_ int no-op: %v %v", ni.Data(), err)
	}
	// FD：deg2rad_ 的 out-of-place 内核梯度 π/180 已有 FD 覆盖（unary_math.go
	// 探针），in-place 写值不建图——只补 i0_ 的图守卫。
	g := fdLeafT([]float64{1, 2}, 2)
	if _, err := g.I0Inplace(); err == nil {
		t.Fatal("i0_ on grad-tracked tensor must error")
	}
	// 缩形报错（heaviside_ 广播 [1]→[3] 合法、[3] self 搭 [2] other 报错）。
	h2 := outF64(t, []float64{0, 0, 0}, 3)
	v1 := outF64(t, []float64{7}, 1)
	if _, err := h2.HeavisideInplace(v1); err != nil {
		t.Fatalf("heaviside_ broadcast [1]→[3]: %v", err)
	}
	ipWant(t, h2.Data(), []float64{7, 7, 7}, 0, "heaviside_ bcast")
	h3 := outF64(t, []float64{0, 0, 0}, 3)
	v2 := outF64(t, []float64{7, 8}, 2)
	if _, err := h3.HeavisideInplace(v2); err == nil {
		t.Fatal("heaviside_ shrink must error")
	}
}
