package gotorch

import (
	"math"
	"slices"
	"testing"
)

// MaskedSelect/NonZero：手算值（含空结果）；无梯度（无 requiresGrad 路径
// 可测——变长输出本就不建图）。

// TestMaskedSelectHand: 2×2 掩码取上三角；全 false → 形状 [0]；
// 广播掩码 [2,1] 逐行筛选。
func TestMaskedSelectHand(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	m, _ := New([]bool{true, false, true, true}, 2, 2)
	out, err := x.MaskedSelect(m)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Shape(), []int{3}) || !slices.Equal(out.Data(), []float64{1, 3, 4}) {
		t.Fatalf("masked_select = %v %v, want [1 3 4] shape [3]", out.Data(), out.Shape())
	}
	// 全 false → 形状 [0] 的空张量
	fm, _ := New([]bool{false, false, false, false}, 2, 2)
	empty, err := x.MaskedSelect(fm)
	if err != nil {
		t.Fatal(err)
	}
	if len(empty.Data()) != 0 || !slices.Equal(empty.Shape(), []int{0}) {
		t.Fatalf("empty select = %v %v, want [] [0]", empty.Data(), empty.Shape())
	}
	// 广播：行掩码 [2,1]
	rm, _ := New([]bool{true, false}, 2, 1)
	rb, err := x.MaskedSelect(rm)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rb.Data(), []float64{1, 2}) {
		t.Fatalf("row broadcast select = %v, want [1 2]", rb.Data())
	}
}

// TestMaskedSelectNoGrad: GradMode 关闭时 output 不带 grad_fn（零图开销
// 兼容路径）；requiresGrad 开启时正常建图（torch masked_select 同样可微）。
func TestMaskedSelectNoGrad(t *testing.T) {
	x, _ := New([]float64{1, 2}, 2)
	x.SetRequiresGrad(true)
	m, _ := New([]bool{true, true}, 2)
	out, err := NoGradErr(func() (*Tensor[float64], error) { return x.MaskedSelect(m) })
	if err != nil {
		t.Fatal(err)
	}
	if out.Impl.GradFn != nil {
		t.Fatalf("masked_select built a graph node %v under NoGrad", out.Impl.GradFn.Name)
	}
	// 有图路径前向值不变。
	out2, err := x.MaskedSelect(m)
	if err != nil {
		t.Fatal(err)
	}
	if out2.Impl.GradFn == nil {
		t.Fatal("masked_select missing grad_fn with grad enabled")
	}
	if !slices.Equal(out2.Data(), out.Data()) {
		t.Fatalf("masked_select grad-path data %v vs no-grad %v", out2.Data(), out.Data())
	}
}

// TestNonZeroHand: torch 形态 [N,2] 坐标对；1-D → 行 0；全零 → [0,2]；
// int64 输入同样可用（DType 泛型）。
func TestNonZeroHand(t *testing.T) {
	x, _ := New([]float64{0, 7, 0, 9}, 2, 2)
	nz, err := NonZero(x)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(nz.Shape(), []int{2, 2}) || !slices.Equal(nz.Data(), []int64{0, 1, 1, 1}) {
		t.Fatalf("nonzero = %v %v, want [[0,1],[1,1]]", nz.Data(), nz.Shape())
	}
	v, _ := New([]float64{0, 3, 0, 5, 0}, 5)
	nz1, _ := NonZero(v)
	if !slices.Equal(nz1.Shape(), []int{2, 2}) || !slices.Equal(nz1.Data(), []int64{1, 0, 3, 0}) {
		t.Fatalf("nonzero 1-D = %v %v, want [[1,0],[3,0]]", nz1.Data(), nz1.Shape())
	}
	z, _ := New([]float64{0, 0}, 2)
	empty, err := NonZero(z)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(empty.Shape(), []int{0, 2}) || len(empty.Data()) != 0 {
		t.Fatalf("empty nonzero = %v %v, want [] [0,2]", empty.Data(), empty.Shape())
	}
	i, _ := New([]int64{0, 0, 4}, 3)
	nzi, err := NonZero(i)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(nzi.Data(), []int64{2, 0}) {
		t.Fatalf("nonzero int64 = %v, want [2 0]", nzi.Data())
	}
}

// W27 批次 FD + torch 钉值（真 PyTorch 2.12.1，wrapper gotorch-py3）：
// MaskedSelect 可微散射、Entr backward、PReLU 多通道、MaskedFill 广播。

// TestFDMaskedSelect: 同形、广播 mask（[2,1]→[2,3]）、空选择。
// torch 钉值：x=[1,2,3,4](f64, rg), m=[T,F,T,T], g=[10,20,30] →
// gx=[10,0,20,30]；广播 m=[[T],[F]] → gx=[[5,6],[0,0]]。
func TestFDMaskedSelect(t *testing.T) {
	t.Run("sameShape", func(t *testing.T) {
		m, _ := New([]bool{true, false, true, true}, 2, 2)
		runFDAll(t, "maskedSelect", []*Tensor[float64]{fdLeafT([]float64{0.1, -0.7, 0.5, 1.2}, 2, 2)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].MaskedSelect(m) })
		// torch 钉值：seed [10,20,30] → gx [10,0,20,30]。
		x := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
		y, err := x.MaskedSelect(m)
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := New([]float64{10, 20, 30}, 3)
		if err := y.Backward(seed); err != nil {
			t.Fatal(err)
		}
		want := []float64{10, 0, 20, 30}
		for i, w := range want {
			if x.Grad().Data()[i] != w {
				t.Fatalf("masked_select pin gx[%d]=%v want %v (torch 2.12.1)", i, x.Grad().Data()[i], w)
			}
		}
	})
	t.Run("broadcastMask", func(t *testing.T) {
		// mask [2,1] 沿 dim1 广播：整行选/不选；FD 逐位验证。
		m, _ := New([]bool{true, false}, 2, 1)
		runFDAll(t, "maskedSelectBcast", []*Tensor[float64]{fdLeafT([]float64{0.3, -0.4, 0.8, 0.2, -0.9, 0.6}, 2, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].MaskedSelect(m) })
		// torch 钉值：m=[[T],[F]]，seed [5,6] → gx=[[5,6],[0,0]]。
		x := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
		y, err := x.MaskedSelect(m)
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := New([]float64{5, 6}, 2)
		if err := y.Backward(seed); err != nil {
			t.Fatal(err)
		}
		want := []float64{5, 6, 0, 0}
		for i, w := range want {
			if x.Grad().Data()[i] != w {
				t.Fatalf("masked_select bcast pin gx[%d]=%v want %v (torch 2.12.1)", i, x.Grad().Data()[i], w)
			}
		}
		// dim0 广播 [1,3]（列掩码展开索引同样要正确）。
		mc, _ := New([]bool{true, false, true}, 1, 3)
		runFDAll(t, "maskedSelectBcastCols", []*Tensor[float64]{fdLeafT([]float64{0.3, -0.4, 0.8, 0.2, -0.9, 0.6}, 2, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].MaskedSelect(mc) })
	})
	t.Run("emptySelection", func(t *testing.T) {
		// 空选择：backward 梯度全 0、形状 [2,2]，无 panic。
		x := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
		fm, _ := New([]bool{false, false, false, false}, 2, 2)
		y, err := x.MaskedSelect(fm)
		if err != nil {
			t.Fatal(err)
		}
		if !equalShapes(y.Shape(), []int{0}) {
			t.Fatalf("empty select shape %v want [0]", y.Shape())
		}
		seed, _ := New([]float64{}, 0)
		if err := y.Backward(seed); err != nil {
			t.Fatal(err)
		}
		g := x.Grad()
		if g == nil || !equalShapes(g.Shape(), []int{2, 2}) {
			t.Fatalf("empty select grad shape %v want [2,2]", g.Shape())
		}
		for i, v := range g.Data() {
			if v != 0 {
				t.Fatalf("empty select gx[%d]=%v want 0", i, v)
			}
		}
	})
}

// TestEntrGradPins: torch entr backward 钉值（f64）：x=[0.5,0.7,1,2.5,e] →
// gx=−(ln x+1)=[−0.3068528194400547, −0.6433250560612676, −1,
// −1.916290731874155, −2]；x≤0 梯度 0（gotorch 约定，torch 非正处为 NaN/Inf
// 无法训练）。FD 覆盖 x>0 区；前向 x<0 = −Inf（torch entr(−0.5) 实测）。
func TestEntrGradPins(t *testing.T) {
	pins := []struct {
		x, gx float64
	}{
		{0.5, -0.3068528194400547},
		{0.7, -0.6433250560612676},
		{1.0, -1},
		{2.5, -1.916290731874155},
		{math.E, -2},
	}
	// FD（x>0 区，全正数据避非正梯度 0 位）。
	xs := make([]float64, len(pins))
	for i, p := range pins {
		xs[i] = p.x
	}
	runFDAll(t, "entr", []*Tensor[float64]{fdLeafT(xs, len(xs))},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Entr() })
	// torch 钉值。
	x := fdLeafT(xs, len(xs))
	y, err := x.Entr()
	if err != nil {
		t.Fatal(err)
	}
	ones, _ := Ones[float64](y.Shape()...)
	if err := y.Backward(ones); err != nil {
		t.Fatal(err)
	}
	for i, p := range pins {
		if got := x.Grad().Data()[i]; math.Abs(got-p.gx) > 1e-12 {
			t.Fatalf("entr gx[%d]=%v want %v (torch 2.12.1)", i, got, p.gx)
		}
	}
	// 前向 −Inf 语义 + 非正处梯度 0。
	xn, _ := New([]float64{0, -0.5, 1.5}, 3)
	xn.SetRequiresGrad(true)
	yn, err := xn.Entr()
	if err != nil {
		t.Fatal(err)
	}
	d := yn.Data()
	if d[0] != 0 || !math.IsInf(d[1], -1) || math.Abs(d[2]-(-1.5*math.Log(1.5))) > 1e-12 {
		t.Fatalf("entr nonpos forward %v want [0, -Inf, -0.6082]", d)
	}
	onesN, _ := Ones[float64](yn.Shape()...)
	if err := yn.Backward(onesN); err != nil {
		t.Fatal(err)
	}
	gn := xn.Grad().Data()
	for i := range 2 {
		if gn[i] != 0 {
			t.Fatalf("entr gx[%d]=%v want 0 (x≤0)", i, gn[i])
		}
	}
	if math.Abs(gn[2]-(-(math.Log(1.5) + 1))) > 1e-12 {
		t.Fatalf("entr gx[2]=%v want %v", gn[2], -(math.Log(1.5) + 1))
	}
}

// TestPReLUChannel: torch nn.functional.prelu 多通道钉值（f64）：
// x=[[-1,0.5,-2],[3,-0.4,0]], w=[-0.5,0.8,1.5], seed ones →
// gx=[[-0.5,1,1.5],[1,0.8,1.5]], gw=[-1,-0.4,-2]（torch 2.12.1 实测）。
// FD 双叶（x 与 weight 各通道）。
func TestPReLUChannel(t *testing.T) {
	t.Run("forwardAndPins", func(t *testing.T) {
		x := fdLeafT([]float64{-1, 0.5, -2, 3, -0.4, 0}, 2, 3)
		w := fdLeafT([]float64{-0.5, 0.8, 1.5}, 3)
		y, err := x.PReLU(w)
		if err != nil {
			t.Fatal(err)
		}
		wantY := []float64{0.5, 0.5, -3, 3, -0.32, 0}
		for i, wv := range wantY {
			if math.Abs(y.Data()[i]-wv) > 1e-12 {
				t.Fatalf("prelu out[%d]=%v want %v (torch 2.12.1)", i, y.Data()[i], wv)
			}
		}
		ones, _ := Ones[float64](y.Shape()...)
		if err := y.Backward(ones); err != nil {
			t.Fatal(err)
		}
		wantGX := []float64{-0.5, 1, 1.5, 1, 0.8, 1.5}
		for i, wv := range wantGX {
			if math.Abs(x.Grad().Data()[i]-wv) > 1e-12 {
				t.Fatalf("prelu gx[%d]=%v want %v (torch 2.12.1)", i, x.Grad().Data()[i], wv)
			}
		}
		wantGW := []float64{-1, -0.4, -2}
		for i, wv := range wantGW {
			if math.Abs(w.Grad().Data()[i]-wv) > 1e-12 {
				t.Fatalf("prelu gw[%d]=%v want %v (torch 2.12.1)", i, w.Grad().Data()[i], wv)
			}
		}
	})
	t.Run("fdDoubleLeaf", func(t *testing.T) {
		x := fdLeafT([]float64{-1.2, 0.4, -0.3, 0.8, -1.5, 0.2}, 2, 3)
		w := fdLeafT([]float64{0.35, -0.6, 1.1}, 3)
		runFDAll(t, "preluChannel", []*Tensor[float64]{x, w},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].PReLU(ls[1]) })
	})
	t.Run("rank4NCHW", func(t *testing.T) {
		// torch 钉值（f64）：x=[1,[[-1]],[[2]]] w=[-2,0.3] → out [[2],[2]]，
		// gx=[-2,1]，gw=[-1,0]。
		x := fdLeafT([]float64{-1, 2}, 1, 2, 1, 1)
		w := fdLeafT([]float64{-2, 0.3}, 2)
		y, err := x.PReLU(w)
		if err != nil {
			t.Fatal(err)
		}
		ones4, _ := Ones[float64](y.Shape()...)
		if err := y.Backward(ones4); err != nil {
			t.Fatal(err)
		}
		if math.Abs(x.Grad().Data()[0]-(-2)) > 1e-12 || math.Abs(x.Grad().Data()[1]-1) > 1e-12 {
			t.Fatalf("prelu rank4 gx %v want [-2 1]", x.Grad().Data())
		}
		if w.Grad().Data()[0] != -1 || w.Grad().Data()[1] != 0 {
			t.Fatalf("prelu rank4 gw %v want [-1 0]", w.Grad().Data())
		}
	})
	t.Run("shapeMismatch", func(t *testing.T) {
		// torch: "Mismatch of parameter numbers and input channel size.
		// Found parameter numbers = 2 and channel size = 3."
		x := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
		w := f64T(t, []float64{1, 2}, 2)
		if _, err := x.PReLU(w); err == nil {
			t.Fatal("prelu channel mismatch must error")
		}
		// rank-1 输入配 C>1 同样报错（torch 同）。
		x1 := f64T(t, []float64{1, 2, 3}, 3)
		if _, err := x1.PReLU(w); err == nil {
			t.Fatal("prelu rank-1 with C>1 must error")
		}
	})
}

// TestFDMaskedFillBcastExtra: 广播 mask 下梯度只回传到 x 的未被覆盖格
// （已有实现复查，dim1 广播 [1,3] 用例补齐；dim0 版本在 special_test.go）。
func TestFDMaskedFillBcastExtra(t *testing.T) {
	mask, _ := New([]bool{true, false, false}, 1, 3)
	runFDAll(t, "maskedFillBcastCols", []*Tensor[float64]{fdLeafT([]float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8}, 2, 3)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].MaskedFill(mask, 5) })
}

// equalShapes compares two shape slices (test helper for this file).
func equalShapes(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestMaskedFamilyAutogradPins: masked 家族 autograd 完整性钉值（torch
// 2.12.1 实测值，w41/w43 审计复核）。五算子（MaskedSelect/MaskedFill/
// MaskedScatter/IndexFill/Where）record 链已各由 FD/hand 钉值覆盖
// （TestFDMaskedSelect、TestFDWhereMaskedFill、TestFDMaskedFillBcastExtra、
// TestMaskedScatter、TestIndexFill）；这里补 torch 同输入的交叉对照：
// 同一 x/m 下各算子 backward 数值与 torch 一致。
func TestMaskedFamilyAutogradPins(t *testing.T) {
	// torch: x=[[1,2,3],[4,5,6]] requires_grad; m=[[T,F,T],[F,T,F]]
	// masked_select seed ones → grad [1,0,1,0,1,0]（torch seed=ones 时）。
	x := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	m, _ := New([]bool{true, false, true, false, true, false}, 2, 3)
	y, err := x.MaskedSelect(m)
	if err != nil {
		t.Fatal(err)
	}
	s, err := y.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(x.Grad().Data(), []float64{1, 0, 1, 0, 1, 0}, 0) {
		t.Fatalf("masked_select grad %v (torch 2.12.1)", x.Grad().Data())
	}
	// masked_scatter out=[[10,2,20],[4,30,6]]; w=[[1,2,1],[1,1,1]] 加权和
	// backward → t grad [0,2,0,1,0,1]（torch：填充位 0、其余恒等）。
	x2 := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	src, _ := New([]float64{10, 20, 30}, 3)
	y2, err := x2.MaskedScatter(m, src)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(y2.Data(), []float64{10, 2, 20, 4, 30, 6}, 0) {
		t.Fatalf("masked_scatter out %v (torch 2.12.1)", y2.Data())
	}
	w2, _ := New([]float64{1, 2, 1, 1, 1, 1}, 2, 3)
	wy2, err := y2.Mul(w2)
	if err != nil {
		t.Fatal(err)
	}
	seed2, _ := Ones[float64](2, 3)
	if err := wy2.Backward(seed2); err != nil {
		t.Fatal(err)
	}
	if !approxF(x2.Grad().Data(), []float64{0, 2, 0, 1, 0, 1}, 0) {
		t.Fatalf("masked_scatter grad %v (torch 2.12.1)", x2.Grad().Data())
	}
	// index_fill(dim=1,[0,2],7)：torch 2.12.1 backward = 填充位 0；
	// w=[[1,2,1],[1,1,1]] 加权和 backward → [0,2,0,0,1,0]。
	x5 := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	idx, _ := New([]int64{0, 2}, 2)
	y5, err := x5.IndexFill(1, idx, 7)
	if err != nil {
		t.Fatal(err)
	}
	wy5, err := y5.Mul(w2)
	if err != nil {
		t.Fatal(err)
	}
	if err := wy5.Backward(seed2); err != nil {
		t.Fatal(err)
	}
	if !approxF(x5.Grad().Data(), []float64{0, 2, 0, 0, 1, 0}, 0) {
		t.Fatalf("index_fill grad %v (torch 2.12.1)", x5.Grad().Data())
	}
	// masked_fill(0.5) + (y²).sum：torch grad = 2y·mask false = [0,4,0,8,0,12]。
	x3 := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	y3, err := x3.MaskedFill(m, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	sq3, err := y3.Mul(y3)
	if err != nil {
		t.Fatal(err)
	}
	tot3, err := sq3.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := tot3.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(x3.Grad().Data(), []float64{0, 4, 0, 8, 0, 12}, 0) {
		t.Fatalf("masked_fill grad %v (torch 2.12.1)", x3.Grad().Data())
	}
}

// TestMaskedFillFamily: 探针 masked_fill.Tensor [[T,F,T],[F,T,F]] v=-2.5 →
// [[-2.5,1,-2.5],[1,-2.5,1]]；rank-1 value（含 numel-1）报 "only supports a
// 0-dimensional value tensor"；masked_fill_ 返回 self。
func TestMaskedFillFamily(t *testing.T) {
	x := mfF(t, []float64{1, 1, 1, 1, 1, 1}, 2, 3)
	mask, _ := New([]bool{true, false, true, false, true, false}, 2, 3)
	v0 := Scalar(-2.5)
	out, err := x.MaskedFillT(mask, v0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Data(), []float64{-2.5, 1, -2.5, 1, -2.5, 1}) {
		t.Fatalf("masked_fill.Tensor %v", out.Data())
	}
	v1r, _ := New([]float64{2.0}, 1)
	if _, err := x.MaskedFillT(mask, v1r); err == nil {
		t.Fatal("rank-1 value must error")
	}
	tt := mfF(t, []float64{1, 1}, 2)
	ret, err := tt.MaskedFillSInplace(NewMask(t, []bool{true, false}, 2), -3.5)
	if err != nil || ret != tt || !slices.Equal(tt.Data(), []float64{-3.5, 1}) {
		t.Fatalf("masked_fill_ self=%v data=%v err=%v", ret == tt, tt.Data(), err)
	}
	tt2 := mfF(t, []float64{1, 1}, 2)
	if _, err := tt2.MaskedFillTInplace(NewMask(t, []bool{false, true}, 2), v0); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tt2.Data(), []float64{1, -2.5}) {
		t.Fatalf("masked_fill_.Tensor %v", tt2.Data())
	}
}

func NewMask(t *testing.T, b []bool, size ...int) *Tensor[bool] {
	t.Helper()
	m, err := New(b, size...)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// Scalar wraps a scalar as a 0-D tensor (test helper).
func Scalar[T DType](v T) *Tensor[T] { return scalarTensor(v) }

// TestNonzeroStaticPins: 探针 [[1,0,2],[0,3,0]] size=5 → 首行 (0,0),(0,2),
// (1,1) 余填 -1；fill=7 填 7；size=2 截断；1-D 输出 [size,1]；size<0 报
// "'size' must be an non-negative integer"。
func TestNonzeroStaticPins(t *testing.T) {
	x, _ := New([]int64{1, 0, 2, 0, 3, 0}, 2, 3)
	z, err := NonzeroStatic(x, 5)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(z.Shape(), []int{5, 2}) {
		t.Fatalf("nz shape %v", z.Shape())
	}
	if !slices.Equal(z.Data(), []int64{0, 0, 0, 2, 1, 1, -1, -1, -1, -1}) {
		t.Fatalf("nz %v", z.Data())
	}
	zf, _ := NonzeroStaticFill(x, 3, 7)
	if !slices.Equal(zf.Data(), []int64{0, 0, 0, 2, 1, 1}) {
		t.Fatalf("nz fill rows %v", zf.Data())
	}
	zt, _ := NonzeroStatic(x, 2)
	if !slices.Equal(zt.Data(), []int64{0, 0, 0, 2}) {
		t.Fatalf("nz trunc %v", zt.Data())
	}
	z1, _ := NonzeroStatic(mfF(t, []float64{0, 1, 0, 2}, 4), 2)
	if !slices.Equal(z1.Shape(), []int{2, 1}) || !slices.Equal(z1.Data(), []int64{1, 3}) {
		t.Fatalf("nz 1d %v %v", z1.Shape(), z1.Data())
	}
	zf7, _ := NonzeroStaticFill(mfF(t, []float64{0, 0}, 2), 3, 3)
	if !slices.Equal(zf7.Data(), []int64{3, 3, 3}) {
		t.Fatalf("nz allzero fill %v", zf7.Data())
	}
	if _, err := NonzeroStatic(x, -1); err == nil {
		t.Fatal("negative size must error")
	}
}
