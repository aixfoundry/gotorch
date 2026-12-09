package gotorch

// matmul_more_test.go：Bmm/Addmm/Addbmm/Baddbmm/Addmv/ChainMatmul 具名
// 函数与 in-place 版的钉值 + FD + 错误路径。钉值来源：torch 2.12.1（wrapper
// gotorch-py3）探针（seed 固定后写死，来源注明在各 case）。

import (
	"errors"
	"math"
	"strings"
	"testing"
)

// torch: torch.bmm([[[1,2],[3,4]]], [[[5,6],[7,8]]]) = [[[19,22],[43,50]]]；
// int64 同值。梯度 FD 对照。
func TestBmmPins(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 1, 2, 2)
	b, _ := New([]float64{5, 6, 7, 8}, 1, 2, 2)
	got, err := Bmm(a, b)
	if err != nil {
		t.Fatalf("Bmm: %v", err)
	}
	want := []float64{19, 22, 43, 50}
	for i, w := range want {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("Bmm[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	ai, _ := New([]int64{1, 2, 3, 4}, 1, 2, 2)
	bi, _ := New([]int64{5, 6, 7, 8}, 1, 2, 2)
	gi, err := Bmm(ai, bi)
	if err != nil {
		t.Fatalf("Bmm int64: %v", err)
	}
	if flatValue(gi, 0) != 19 || flatValue(gi, 3) != 50 {
		t.Errorf("Bmm int64 = %v, want [19 22 43 50] flat", gi.impl.data)
	}
	// batch=2 独立批乘：b1=[[1,2,3],[4,5,6]], b2=[[5,6],[7,8],[9,10]] → [[46,54],[118,136]]；
	// b=[[7,8,9],[1,2,3]], b2=[[11,12],[13,14],[15,16]] → [[248,284],[310,356]]。
	a2, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3}, 2, 2, 3)
	b2, _ := New([]float64{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 2, 3, 2)
	g2, err := Bmm(a2, b2)
	if err != nil {
		t.Fatalf("Bmm b=2: %v", err)
	}
	want2 := []float64{46, 52, 109, 124, 316, 340, 82, 88}
	for i, w := range want2 {
		if math.Abs(flatValue(g2, i)-w) > 1e-12 {
			t.Errorf("Bmm2[%d] = %v, want %v", i, flatValue(g2, i), w)
		}
	}
}

func TestBmmErrors(t *testing.T) {
	m2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, err := Bmm(m2, m2); err == nil {
		t.Error("Bmm 2-D: want error")
	}
	a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	b, _ := New([]float64{1, 2, 3, 4}, 1, 2, 2)
	if _, err := Bmm(a, b); err == nil {
		t.Error("Bmm k mismatch: want error")
	}
	b3, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 2, 2, 3)
	if _, err := Bmm(a, b3); err == nil {
		t.Error("Bmm batch mismatch: want error")
	}
}

func TestBmmGradFD(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2, 1.1, 0.4, -0.6, 0.9, -0.3, 0.7}, 2, 2, 3)
	b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2, -0.5, 0.8, 0.1, 0.6, -1.4, 0.9, 0.3, -0.7}, 2, 3, 2)
	runFDAll(t, "Bmm", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Bmm(ls[0], ls[1])
	})
}

// torch seed42 pin（addbmm/baddbmm beta=2 alpha=3）：
// b1/b2/inp 为 randn 钉值；addbmm = [[-5.883757,-5.834682],[5.165355,-2.898602]]，
// baddbmm 第一批 [[2.232322,-0.649502],[4.404968,-5.328154]]。
func w53PinB1() []float64 {
	return []float64{
		0.33669036626815796, 0.12880940735340118, 0.23446236550807953,
		0.23033303022384644, -1.1228563785552979, -0.18632829189300537,
		2.2082014083862305, -0.637997031211853, 0.46165722608566284,
		0.2673508822917938, 0.5349046587944031, 0.809357225894928}
}

func w53PinB2() []float64 {
	return []float64{
		1.110290288925171, -1.6897989511489868,
		-0.9889599084854126, 0.9579718112945557,
		1.322135090827942, 0.8171897530555725,
		-0.765838623046875, -0.7506223320960999,
		1.3525477647781372, 0.6863219141960144,
		-0.32775864005088806, 0.7949687242507935}
}

func w53PinInp() []float64 {
	return []float64{0.2815195620059967, 0.056163541972637177, 0.5227160453796387, -0.23835687339305878}
}

func TestAddbmmBaddbmmPins(t *testing.T) {
	b1, _ := New(w53PinB1(), 2, 2, 3)
	b2, _ := New(w53PinB2(), 2, 3, 2)
	inp, _ := New(w53PinInp(), 2, 2)
	ab, err := Addbmm(inp, b1, b2, 2, 3)
	if err != nil {
		t.Fatalf("Addbmm: %v", err)
	}
	abWant := []float64{-5.883756637573242, -5.834682464599609, 5.165355205535889, -2.898601531982422}
	for i, w := range abWant {
		if math.Abs(flatValue(ab, i)-w) > 1e-5 {
			t.Errorf("Addbmm[%d] = %v, want %v", i, flatValue(ab, i), w)
		}
	}
	ba, err := Baddbmm(inp, b1, b2, 2, 3)
	if err != nil {
		t.Fatalf("Baddbmm: %v", err)
	}
	baWant := []float64{2.2323219776153564, -0.6495019793510437, 4.404967784881592, -5.32815408706665, -7.553039073944092, -5.072853088378906, 1.805820107460022, 1.9528390169143677}
	for i, w := range baWant {
		if math.Abs(flatValue(ba, i)-w) > 1e-5 {
			t.Errorf("Baddbmm[%d] = %v, want %v", i, flatValue(ba, i), w)
		}
	}
	// int64 钉值（整型 b1/b2 探针）：baddbmm zeros(2,2,2) += bmm → [[[46,52],[109,124]],[[316,340],[82,88]]]，
	// addbmm zeros(2,2) → [[362,392],[191,212]]。
	i1, _ := New([]int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3}, 2, 2, 3)
	i2, _ := New([]int64{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 2, 3, 2)
	zi, _ := Zeros[int64](2, 2)
	ga, err := Addbmm(zi, i1, i2, 1, 1)
	if err != nil {
		t.Fatalf("Addbmm int64: %v", err)
	}
	if flatValue(ga, 0) != 362 || flatValue(ga, 3) != 212 {
		t.Errorf("Addbmm int64 = %v", ga.impl.data)
	}
	zb, _ := Zeros[int64](2, 2, 2)
	gb, err := Baddbmm(zb, i1, i2, 1, 1)
	if err != nil {
		t.Fatalf("Baddbmm int64: %v", err)
	}
	if flatValue(gb, 0) != 46 || flatValue(gb, 4) != 316 {
		t.Errorf("Baddbmm int64 = %v", gb.impl.data)
	}
}

func TestAddbmmBaddbmmErrors(t *testing.T) {
	b1, _ := New(w53PinB1(), 2, 2, 3)
	b2, _ := New(w53PinB2(), 2, 3, 2)
	inp2, _ := New(w53PinInp(), 2, 2)
	// input 3-D to addbmm（torch expand 报错；torch expand 的 rank 约束）
	inp3, _ := Zeros[float64](2, 2, 2)
	if _, err := Addbmm(inp3, b1, b2, 1, 1); err == nil {
		t.Error("Addbmm 3-D input: want error")
	}
	// baddbmm 2-D input 可广播（torch 探针 OK，逐批广播）→ 不报错
	if _, err := Baddbmm(inp2, b1, b2, 1, 1); err != nil {
		t.Errorf("Baddbmm 2-D input broadcast: %v", err)
	}
	// input batch 维不可广播到批数
	inpBad, _ := Zeros[float64](3, 3)
	if _, err := Baddbmm(inpBad, b1, b2, 1, 1); err == nil {
		t.Error("Baddbmm broadcast mismatch: want error")
	}
	// k 不匹配
	b3, _ := Zeros[float64](2, 2, 2)
	if _, err := Addbmm(inp2, b1, b3, 1, 1); err == nil {
		t.Error("Addbmm k mismatch: want error")
	}
	// 2-D batch operands
	if _, err := Addbmm(inp2, Must2x3(t), b3, 1, 1); err == nil {
		t.Error("Addbmm 2-D batch1: want error")
	}
}

// Must2x3 is a 2x3 test helper.
func Must2x3(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestAddbmmBaddbmmGradFD(t *testing.T) {
	runFDAll(t, "Addbmm", []*Tensor[float64]{fdLeafT(w53PinB1(), 2, 2, 3), fdLeafT(w53PinB2(), 2, 3, 2), fdLeafT(w53PinInp(), 2, 2)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Addbmm(ls[2], ls[0], ls[1], 2, 3)
	})
	runFDAll(t, "Baddbmm", []*Tensor[float64]{fdLeafT(w53PinB1(), 2, 2, 3), fdLeafT(w53PinB2(), 2, 3, 2), fdLeafT(w53PinInp(), 2, 2)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Baddbmm(ls[2], ls[0], ls[1], 2, 3)
	})
}

// torch: beta=0 不读 input（NaN 不传播；探针 addmm(inp=NaN, beta=0) 结果与
// alpha·mm 一致；grad input 恒零）。
func TestAddmmBetaZero(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	nanInp, _ := Full(math.NaN(), 2, 2)
	got, err := Addmm(nanInp, a, b, 0, 1)
	if err != nil {
		t.Fatalf("Addmm beta0: %v", err)
	}
	for i, w := range []float64{1, 2, 3, 4} {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("Addmm beta0[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	// beta=0 时 input 无梯度（torch 探针 i2.grad 全零——恒零语义一致）
	inp := fdLeafT([]float64{1, 1, 1, 1}, 2, 2)
	out, err := Addmm(inp, a, b, 0, 1)
	if err != nil {
		t.Fatalf("Addmm: %v", err)
	}
	ones, _ := Ones[float64](2, 2)
	if err := out.Backward(ones); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	if g := inp.Grad(); g != nil {
		for i := range g.impl.numel {
			if flatValue(g, i) != 0 {
				t.Errorf("beta0 input grad[%d] = %v, want 0", i, flatValue(g, i))
			}
		}
	}
}

// torch: torch.addmm(scalar 1.0, [[1,2],[3,4]], I) = [[2,3],[4,5]]（input 0-d
// 广播）。
func TestAddmmBroadcastInput(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	s, _ := New([]float64{1})
	got, err := Addmm(s, a, b, 1, 1)
	if err != nil {
		t.Fatalf("Addmm broadcast: %v", err)
	}
	want := []float64{2, 3, 4, 5}
	for i, w := range want {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("Addmm broadcast[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
}

// torch seed0 pin（W51 Addr 域同源）：addmm grads alpha=3 beta=2：
// ga=[[3,6],[9,12]] gb=[[30,42],[42,60]] ginp=[[2,4],[6,8]]。
func TestAddmmGradPins(t *testing.T) {
	a, err := New([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	inp, _ := New([]float64{0.5, 0.5, 0.5, 0.5}, 2, 2)
	for _, x := range []*Tensor[float64]{a, b, inp} {
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
	}
	out, err := Addmm(inp, a, b, 2, 3)
	if err != nil {
		t.Fatalf("Addmm: %v", err)
	}
	g, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if err := out.Backward(g); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	gaWant := []float64{3, 6, 9, 12}
	for i, w := range gaWant {
		if math.Abs(flatValue(a.Grad(), i)-w) > 1e-12 {
			t.Errorf("ga[%d]=%v want %v", i, flatValue(a.Grad(), i), w)
		}
	}
	gbWant := []float64{30, 42, 42, 60}
	for i, w := range gbWant {
		if math.Abs(flatValue(b.Grad(), i)-w) > 1e-12 {
			t.Errorf("gb[%d]=%v want %v", i, flatValue(b.Grad(), i), w)
		}
	}
	giWant := []float64{2, 4, 6, 8}
	for i, w := range giWant {
		if math.Abs(flatValue(inp.Grad(), i)-w) > 1e-12 {
			t.Errorf("ginp[%d]=%v want %v", i, flatValue(inp.Grad(), i), w)
		}
	}
}

func TestAddmmGradFD(t *testing.T) {
	m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2, 1.1, 0.4, -0.6, 0.9, -0.3, 0.7}, 2, 6)
	m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2, -0.5, 0.8, 0.1, 0.6, -1.4, 0.9, 0.3, -0.7}, 6, 2)
	inp := fdLeafT([]float64{0.2, -0.4, 0.6, -0.8}, 2, 2)
	runFDAll(t, "Addmm", []*Tensor[float64]{m1, m2, inp}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Addmm(ls[2], ls[0], ls[1], 2, 3)
	})
}

// torch: torch.addmv(inp, [[1,2],[3,4],[5,6]], [1,2], beta=2, alpha=3) 梯度
// ga=[[3,6],[3,6],[3,6]] gv=[27,36] ginp=[2,2,2]；beta=0 NaN 不传播。
func TestAddmvPins(t *testing.T) {
	m, _ := New([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	v, _ := New([]float64{1, 2}, 2)
	inp, _ := New([]float64{1, 2, 3}, 3)
	got, err := Addmv(inp, m, v, 2, 3)
	if err != nil {
		t.Fatalf("Addmv: %v", err)
	}
	// mm = [5, 11, 17]; out = 2*[1,2,3] + 3*[5,11,17] = [17,37,57]
	want := []float64{17, 37, 57}
	for i, w := range want {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("Addmv[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	nanInp, _ := Full(math.NaN(), 2)
	g0, err := Addmv(nanInp, Must2x2(t), Must2Vec(t), 0, 1)
	if err != nil {
		t.Fatalf("Addmv beta0: %v", err)
	}
	if math.Abs(flatValue(g0, 0)-3) > 1e-12 || math.Abs(flatValue(g0, 1)-7) > 1e-12 {
		t.Errorf("Addmv beta0 NaN = %v, want [3,7]", g0.impl.data)
	}
	// int64: torch.addmv(zeros(2), [[1,2],[3,4]], [5,6]) = [11, 39]... 探针 [11, 29]？手动：1*5+2*6=17, 3*5+4*6=39
	zi, _ := Zeros[int64](2)
	mi, _ := New([]int64{1, 2, 3, 4}, 2, 2)
	vi, _ := New([]int64{5, 6}, 2)
	gi, err := Addmv(zi, mi, vi, 1, 1)
	if err != nil {
		t.Fatalf("Addmv int64: %v", err)
	}
	if flatValue(gi, 0) != 17 || flatValue(gi, 1) != 39 {
		t.Errorf("Addmv int64 = %v, want [17 39]", gi.impl.data)
	}
}

func Must2x2(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func Must2Vec(t *testing.T) *Tensor[float64] {
	t.Helper()
	v, err := New([]float64{1, 1}, 2)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestAddmvErrors(t *testing.T) {
	m3, _ := Zeros[float64](3, 4)
	v5, _ := New([]float64{1, 2, 3, 4, 5}, 5)
	i2, _ := Zeros[float64](2)
	// torch: "size mismatch, got input (2), mat (3x4), vec (5)"
	_, err := Addmv(i2, m3, v5, 1, 1)
	if err == nil {
		t.Error("Addmv size mismatch: want error")
	}
	m2, _ := Zeros[float64](2, 2)
	v3, _ := Zeros[float64](3)
	if _, err := Addmv(i2, m3, v3, 1, 1); err == nil {
		t.Error("Addmv k mismatch: want error")
	}
	// 2-D mat @ 2-D vec 大小不匹配（n≠m）
	if _, err := Addmv(i2, m2, v3, 1, 1); err == nil {
		t.Error("Addmv k mismatch (2x2 @ 3): want error")
	}
	// 2x2 @ vec(2) + input(2) 是合法组合（torch 探针 OK）→ 不报错
	m2d := Must2x2(t)
	vv := Must2Vec(t)
	if _, err := Addmv(i2, m2d, vv, 1, 1); err != nil {
		t.Errorf("Addmv valid combo: %v", err)
	}
	// vec rank 2
	vv2, _ := Zeros[float64](2, 2)
	if _, err := Addmv(i2, m2d, vv2, 1, 1); err == nil {
		t.Error("Addmv 2-D vec: want error")
	}
}

func TestAddmvGradFD(t *testing.T) {
	m := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2}, 3, 2)
	v := fdLeafT([]float64{0.7, 0.4}, 2)
	inp := fdLeafT([]float64{0.2, -0.4, 0.6}, 3)
	runFDAll(t, "Addmv", []*Tensor[float64]{m, v, inp}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Addmv(ls[2], ls[0], ls[1], 2, 3)
	})
}

// torch: chain_matmul([ones(2,3), ones(3,4), ones(4,2)]) = ones(2,2)*12。
func TestChainMatmulPins(t *testing.T) {
	m1, _ := Ones[float64](2, 3)
	m2, _ := Ones[float64](3, 4)
	m3, _ := Ones[float64](4, 2)
	got, err := ChainMatmul([]*Tensor[float64]{m1, m2, m3})
	if err != nil {
		t.Fatalf("ChainMatmul: %v", err)
	}
	for i := range 4 {
		if math.Abs(flatValue(got, i)-12) > 1e-12 {
			t.Errorf("ChainMatmul[%d] = %v, want 12", i, flatValue(got, i))
		}
	}
	// 双形态
	mc, err := m1.ChainMatmul(m2, m3)
	if err != nil {
		t.Fatalf("ChainMatmul method: %v", err)
	}
	if mc.impl.numel != got.impl.numel || flatValue(mc, 0) != 12 {
		t.Errorf("ChainMatmul method = %v", mc.impl.data)
	}
}

func TestChainMatmulErrors(t *testing.T) {
	// 空表（torch: expected Tensor ... / 本壳 "expected at least 2 matrices"）
	if _, err := ChainMatmul([]*Tensor[float64]{}); err == nil {
		t.Error("ChainMatmul empty: want error")
	}
	// 单矩阵（torch 允许返回自身，本壳按 >=2 契约报错——记录的 divergence）
	m1, _ := Ones[float64](2, 3)
	if _, err := ChainMatmul([]*Tensor[float64]{m1}); err == nil {
		t.Error("ChainMatmul single: want error")
	}
	// 1-D 混入（torch: "Tensor dimension is 1, expected 2 instead"）
	v, _ := Ones[float64](3)
	if _, err := ChainMatmul([]*Tensor[float64]{v, m1}); err == nil {
		t.Error("ChainMatmul 1-D: want error")
	}
	// 形状不匹配文案钉 torch multi_dot
	m2, _ := Ones[float64](2, 3)
	_, err := ChainMatmul([]*Tensor[float64]{m1, m2})
	if err == nil {
		t.Fatal("ChainMatmul mismatch: want error")
	}
	wantSub := "multi_dot(): tensors 0 and 1 with shapes [2, 3] and [2, 3] cannot be multiplied"
	if !containsAll(err.Error(), []string{"multi_dot(): tensors 0 and 1", "cannot be multiplied"}) {
		t.Errorf("ChainMatmul err = %q, want contains %q", err.Error(), wantSub)
	}
}

func containsAll(s string, subs []string) bool {
	for _, sub := range subs {
		if !stringContains(s, sub) {
			return false
		}
	}
	return true
}

func stringContains(s, sub string) bool {
	return len(sub) == 0 || (len(s) >= len(sub) && indexOf(s, sub) >= 0)
}

func indexOf(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

func TestChainMatmulGradFD(t *testing.T) {
	m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2}, 2, 3)
	m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2, -0.5, 0.8, 0.1, 0.6, -1.4, 0.9, 0.3, -0.7}, 3, 4)
	runFDAll(t, "ChainMatmul", []*Tensor[float64]{m1, m2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ChainMatmul([]*Tensor[float64]{ls[0], ls[1]})
	})
}

// --- in-place 版 ---

func TestAddmmInplacePins(t *testing.T) {
	// torch: input.addmm_(a, b, beta=2, alpha=3) 即 out = 2*input + 3*a@b
	inp, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	got, err := AddmmInplace(inp, a, b, 2, 3)
	if err != nil {
		t.Fatalf("AddmmInplace: %v", err)
	}
	want := []float64{5, 6, 9, 14}
	for i, w := range want {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("AddmmInplace[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	if got != inp {
		t.Error("AddmmInplace must return self")
	}
	// shape 不匹配：torch 报 "output with shape ... doesn't match the broadcast shape"
	bad, _ := Zeros[float64](3, 3)
	if _, err := AddmmInplace(bad, a, b, 1, 1); err == nil {
		t.Error("AddmmInplace shape mismatch: want error")
	}
}

func TestAddmmInplaceGradGuard(t *testing.T) {
	leaf, _ := Ones[float64](2, 2)
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	a, _ := Must2x2(t).Clone(), error(nil)
	if _, err := AddmmInplace(leaf, a, a, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("AddmmInplace on leaf: want ErrInplaceGrad, got %v", err)
	}
	// 非 leaf：out-of-place 结果带 grad_fn
	x, _ := Ones[float64](2, 2)
	_ = x.SetRequiresGrad(true)
	nonLeaf, err := x.MulS(2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AddmmInplace(nonLeaf, a, a, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("AddmmInplace on nonleaf: want ErrInplaceGrad, got %v", err)
	}
}

func TestAddbmmBaddbmmAddmvInplacePins(t *testing.T) {
	b1, _ := New(w53PinB1(), 2, 2, 3)
	b2, _ := New(w53PinB2(), 2, 3, 2)
	inp, _ := New(w53PinInp(), 2, 2)
	got, err := AddbmmInplace(inp, b1, b2, 2, 3)
	if err != nil {
		t.Fatalf("AddbmmInplace: %v", err)
	}
	abWant := []float64{-5.883756637573242, -5.834682464599609, 5.165355205535889, -2.898601531982422}
	for i, w := range abWant {
		if math.Abs(flatValue(got, i)-w) > 1e-5 {
			t.Errorf("AddbmmInplace[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	if got != inp {
		t.Error("AddbmmInplace must return self")
	}
	// baddbmm_：input 3-D（torch 探针 inp3=0.5 → 2·0.5+3·bmm）
	inp3, _ := New([]float64{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, 2, 2, 2)
	g3, err := BaddbmmInplace(inp3, b1, b2, 2, 3)
	if err != nil {
		t.Fatalf("BaddbmmInplace: %v", err)
	}
	baWant := []float64{2.669282913208008, 0.23817092180252075, 4.3595356941223145, -3.8514404296875, -7.1160783767700195, -4.185180187225342, 1.7603880167007446, 3.4295527935028076}
	for i, w := range baWant {
		if math.Abs(flatValue(g3, i)-w) > 1e-5 {
			t.Errorf("BaddbmmInplace[%d] = %v, want %v", i, flatValue(g3, i), w)
		}
	}
	// addmv_
	m, _ := New([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	v, _ := New([]float64{1, 2}, 2)
	iv, _ := New([]float64{1, 2, 3}, 3)
	gv, err := AddmvInplace(iv, m, v, 2, 3)
	if err != nil {
		t.Fatalf("AddmvInplace: %v", err)
	}
	for i, w := range []float64{17, 37, 57} {
		if math.Abs(flatValue(gv, i)-w) > 1e-12 {
			t.Errorf("AddmvInplace[%d] = %v, want %v", i, flatValue(gv, i), w)
		}
	}
	// shape 不匹配（torch: "size mismatch, got input (4), mat (3x2), vec (2)"）
	bad, _ := Zeros[float64](4)
	if _, err := AddmvInplace(bad, m, v, 1, 1); err == nil {
		t.Error("AddmvInplace shape mismatch: want error")
	}
}

func TestInplaceFamilyGradGuardW53(t *testing.T) {
	a, _ := Must2x2(t).Clone(), error(nil)
	b1, _ := New(w53PinB1(), 2, 2, 3)
	b2, _ := New(w53PinB2(), 2, 3, 2)
	leaf3, _ := Zeros[float64](2, 2, 2)
	_ = leaf3.SetRequiresGrad(true)
	m, _ := Must2x2(t).Clone(), error(nil)
	v, _ := Must2Vec(t).Clone(), error(nil)
	inpV, _ := Zeros[float64](2)
	_ = inpV.SetRequiresGrad(true)
	if _, err := AddbmmInplace(leaf3, b1, b2, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Errorf("AddbmmInplace guard: got %v", err)
	}
	if _, err := BaddbmmInplace(leaf3, b1, b2, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Errorf("BaddbmmInplace guard: got %v", err)
	}
	if _, err := AddmvInplace(inpV, m, v, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Errorf("AddmvInplace guard: got %v", err)
	}
	_ = a
}

// --- W61：matmul out_dtype 变体（torch 2.12.1 探针钉语义） ---
// 探针结论：aten::mm.dtype/addmm.dtype/bmm.dtype/baddbmm.dtype 只在 CUDA 有
// kernel；meta 校验 out_dtype 必须与输入 dtype 相同、或 f16/bf16 输入配
// f32 输出（"out_dtype only supported for torch.float32 output with
// float16/bfloat16 inputs or same as input dtypes"）。f32→f64 直接报不支持
// ——无「算完 cast」路径。本仓库无 f16/bf16，故 C==T 为唯一合法组合（native
// 计算），跨 dtype 报 torch 同文案。
func TestOutDtypeMatmulW61(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	inp, _ := New([]float64{1, 1, 1, 1}, 2, 2)
	// C==T（探针 same-dtype out_dtype 与 default 逐位一致）。
	md, err := MmDtype[float64, float64](a, b)
	if err != nil {
		t.Fatalf("MmDtype: %v", err)
	}
	mref, _ := MM(a, b)
	assertSameF64(t, "MmDtype == MM", md, mref, nil, nil)
	bd, err := BmmDtype[float64, float64](b1x3(t), b3x2(t))
	if err != nil {
		t.Fatalf("BmmDtype: %v", err)
	}
	bref, _ := Bmm(b1x3(t), b3x2(t))
	assertSameF64(t, "BmmDtype == Bmm", bd, bref, nil, nil)
	ad, err := AddmmDtype[float64, float64](inp, a, b, 1, 1)
	if err != nil {
		t.Fatalf("AddmmDtype: %v", err)
	}
	aref, _ := Addmm(inp, a, b, 1, 1)
	assertSameF64(t, "AddmmDtype == Addmm", ad, aref, nil, nil)
	bad, err := BaddbmmDtype[float64, float64](inp3x2x2(t), b1x3(t), b3x2(t), 1, 1)
	if err != nil {
		t.Fatalf("BaddbmmDtype: %v", err)
	}
	baref, _ := Baddbmm(inp3x2x2(t), b1x3(t), b3x2(t), 1, 1)
	assertSameF64(t, "BaddbmmDtype == Baddbmm", bad, baref, nil, nil)
	// 跨 dtype（f32 输入 f64 目标）报不支持（钉 torch meta 校验文案）。
	a32, _ := New([]float32{1, 2, 3, 4}, 2, 2)
	b32, _ := New([]float32{5, 6, 7, 8}, 2, 2)
	if _, err := MmDtype[float32, float64](a32, b32); err == nil || !strings.Contains(err.Error(), "float16/bfloat16") {
		t.Errorf("MmDtype f32→f64 err = %v", err)
	}
	if _, err := BmmDtype[float32, float64](b1x3f32(t), b3x2f32(t)); err == nil {
		t.Error("BmmDtype f32→f64: want error")
	}
	i32, _ := New([]float32{1, 1, 1, 1}, 2, 2)
	if _, err := AddmmDtype[float32, float64](i32, a32, b32, 1, 1); err == nil {
		t.Error("AddmmDtype f32→f64: want error")
	}
	if _, err := BaddbmmDtype[float32, float64](inp3f32(t), b1x3f32(t), b3x2f32(t), 1, 1); err == nil {
		t.Error("BaddbmmDtype f32→f64: want error")
	}
	// 方法形态抽查。
	mdM, _ := a.MmDtype[float64](b)
	assertSameF64(t, "MmDtype method", mdM, mref, nil, nil)
}

// 方法形态补齐 + FD（out_dtype 可微者沿同核算子梯度）。
func TestOutDtypeFDW61(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 2, 2)
	b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2}, 2, 2)
	runFDAll(t, "MmDtype", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return MmDtype[float64, float64](ls[0], ls[1])
	})
	i := fdLeafT([]float64{0.1, 0.2, 0.3, 0.4}, 2, 2)
	ia := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 2, 2)
	ib := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2}, 2, 2)
	runFDAll(t, "AddmmDtype", []*Tensor[float64]{i, ia, ib}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return AddmmDtype[float64, float64](ls[0], ls[1], ls[2], 1, 1)
	})
}

// 小 fixture（W61 测试专用；避免与 W53 pin 交叉）。
func b1x3(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func b3x2(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{7, 8, 9, 10, 11, 12}, 1, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func inp3x2x2(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func b1x3f32(t *testing.T) *Tensor[float32] {
	t.Helper()
	m, err := New([]float32{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func b3x2f32(t *testing.T) *Tensor[float32] {
	t.Helper()
	m, err := New([]float32{7, 8, 9, 10, 11, 12}, 1, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func inp3f32(t *testing.T) *Tensor[float32] {
	t.Helper()
	m, err := New([]float32{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}
