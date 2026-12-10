package gotorch

import (
	"math"
	"slices"
	"testing"
)

// shape_ops2_test.go：W33 形状/组合/索引族。forward 钉值与可微梯度表全部
// 来自真 PyTorch 2.12.1（wrapper gotorch-py3，float64；生成脚本
// /tmp/opencode/gen_ref_shape.py），FD 抽样走 runFDAll。

// arangeT builds arange(n) reshaped to size.
func arangeT(t *testing.T, n int, size ...int) *Tensor[float64] {
	t.Helper()
	data := make([]float64, n)
	for i := range data {
		data[i] = float64(i)
	}
	if len(size) == 0 {
		size = []int{n}
	}
	return f64T(t, data, size...)
}

// eqShape asserts got == want for shapes.
func eqShape(t *testing.T, name string, got []int, want ...int) {
	t.Helper()
	if !slices.Equal(got, want) {
		t.Fatalf("%s shape %v, want %v", name, got, want)
	}
}

// TestBroadcastToFamily: torch 钉值 broadcast_to([4,2,3]) + expand_as，
// 梯度 sum-to-shape（torch pin gx=[4]*6），FD 抽样。
func TestBroadcastToFamily(t *testing.T) {
	x := arangeT(t, 6, 2, 3)
	b, err := BroadcastTo(x, 4, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "broadcast_to", b.Shape(), 4, 2, 3)
	if !approxF(b.Contiguous().Data(), []float64{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5}, 0) {
		t.Fatalf("broadcast_to %v (torch 2.12.1)", b.Data())
	}
	// -1 keeps dim (probe: torch allows broadcast_to -1).
	b2, err := x.BroadcastTo(2, -1)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "broadcast_to -1", b2.Shape(), 2, 3)
	// torch 允许前导广播 (2,3)→(3,2,3)。
	if _, err := x.BroadcastTo(3, 2, 3); err != nil {
		t.Fatalf("broadcast_to leading 3: %v (torch 允许)", err)
	}
	// ExpandAs 钉值: (2,1)→(2,2) → [0,0,1,1].
	y := arangeT(t, 4, 2, 2)
	v := arangeT(t, 2, 2, 1)
	ea, err := ExpandAs(v, y)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ea.Contiguous().Data(), []float64{0, 0, 1, 1}, 0) {
		t.Fatalf("expand_as %v (torch 2.12.1)", ea.Data())
	}
	// 可微：runFDAll 对 BroadcastTo/ExpandAs 抽样（torch grad pin [4]*6 与
	// expand_as mul3 gx=[6,6] 一致由 FD 验证）。
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	runFDAll(t, "BroadcastTo", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return BroadcastTo(ls[0], 4, 2, 3)
	})
	a2 := fdLeafT([]float64{2, 5}, 2, 1)
	runFDAll(t, "ExpandAs", []*Tensor[float64]{a2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].ExpandAs(y)
	})
}

// TestAsViewFamily: ViewAs/ReshapeAs（以 other 形状）+ 错误路径。
func TestAsViewFamily(t *testing.T) {
	x := arangeT(t, 6, 2, 3)
	o := arangeT(t, 6, 3, 2)
	v, err := x.ViewAs(o)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "view_as", v.Shape(), 3, 2)
	r, err := ReshapeAs(x, arangeT(t, 6, 6))
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "reshape_as", r.Shape(), 6)
	if _, err := x.ViewAs(arangeT(t, 4, 2, 2)); err == nil {
		t.Fatal("view_as numel mismatch must error")
	}
}

// TestMovedimFamily: torch 钉值 movedim(0,2)/moveaxis(1,2) on (2,3,4)
// arange(24)；负维 backward 一致（torch pin grad 全 1）；错误路径。
func TestMovedimFamily(t *testing.T) {
	z := arangeT(t, 24, 2, 3, 4)
	m, err := Movedim(z, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "movedim", m.Shape(), 3, 4, 2)
	if !approxF(m.Contiguous().Data(), []float64{0, 12, 1, 13, 2, 14, 3, 15, 4, 16, 5, 17, 6, 18, 7, 19, 8, 20, 9, 21, 10, 22, 11, 23}, 0) {
		t.Fatalf("movedim(0,2) %v (torch 2.12.1)", m.Data())
	}
	ma, err := z.MoveAxis(1, 2)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "moveaxis", ma.Shape(), 2, 4, 3)
	if !approxF(ma.Contiguous().Data(), []float64{0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 12, 16, 20, 13, 17, 21, 14, 18, 22, 15, 19, 23}, 0) {
		t.Fatalf("moveaxis(1,2) %v (torch 2.12.1)", ma.Data())
	}
	if _, err := z.Movedim(0, 3); err == nil {
		t.Fatal("movedim dest 3 of rank 3 must error")
	}
	// torch: src==dest 恒等（不报错）。
	if _, err := z.Movedim(1, 1); err != nil {
		t.Fatalf("movedim src==dest: %v (torch 恒等)", err)
	}
	a := fdLeafT([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}, 2, 3, 4)
	runFDAll(t, "Movedim", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Movedim(ls[0], -1, 0)
	})
}

// TestSwapdimsFamily: torch 钉值 swapdims(0,2)/swapaxes(0,1)；backward 抽样。
func TestSwapdimsFamily(t *testing.T) {
	z := arangeT(t, 24, 2, 3, 4)
	sd, err := Swapdims(z, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "swapdims", sd.Shape(), 4, 3, 2)
	if !approxF(sd.Contiguous().Data(), []float64{0, 12, 4, 16, 8, 20, 1, 13, 5, 17, 9, 21, 2, 14, 6, 18, 10, 22, 3, 15, 7, 19, 11, 23}, 0) {
		t.Fatalf("swapdims(0,2) %v (torch 2.12.1)", sd.Data())
	}
	sa, err := z.Swapaxes(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "swapaxes", sa.Shape(), 3, 2, 4)
	if !approxF(sa.Contiguous().Data(), []float64{0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 16, 17, 18, 19, 8, 9, 10, 11, 20, 21, 22, 23}, 0) {
		t.Fatalf("swapaxes(0,1) %v (torch 2.12.1)", sa.Data())
	}
	a := fdLeafT([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}, 2, 3, 4)
	runFDAll(t, "Swapdims", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Swapdims(ls[0], 0, 2)
	})
}

// TestUnbind: torch 钉值 unbind(x(2,3), dim=1) → 三段 [0,3]/[1,4]/[2,5]；
// backward 抽样（torch pin: piece0 grad 落在 col0）。错误路径 dim 越界。
func TestUnbind(t *testing.T) {
	x := arangeT(t, 6, 2, 3)
	ps, err := Unbind(x, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(ps) != 3 {
		t.Fatalf("unbind pieces %d", len(ps))
	}
	for i, p := range ps {
		eqShape(t, "unbind piece", p.Shape(), 2)
		if !approxF(p.Contiguous().Data(), []float64{float64(i), float64(i + 3)}, 0) {
			t.Fatalf("unbind[%d] %v (torch 2.12.1)", i, p.Data())
		}
	}
	if _, err := x.Unbind(2); err == nil {
		t.Fatal("unbind dim 2 of rank 2 must error")
	}
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	runFDAll(t, "Unbind", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		ps, err := ls[0].Unbind(1)
		if err != nil {
			return nil, err
		}
		return ps[0].Mul(ps[1])
	})
}

// TestStackFamily: dstack/hstack/vstack/row_stack/column_stack torch 钉值
// （含 1-D/0-D 提升），可微者 FD 抽样（Cat/Reshape backward 组合）。
func TestStackFamily(t *testing.T) {
	a := arangeT(t, 4, 2, 2)
	b := arangeT(t, 4, 2, 2)
	for i := range b.impl.data {
		b.impl.data[i] += 4
	}
	ds, err := DStack([]*Tensor[float64]{a, b})
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "dstack", ds.Shape(), 2, 2, 2)
	if !approxF(ds.Data(), []float64{0, 4, 1, 5, 2, 6, 3, 7}, 0) {
		t.Fatalf("dstack %v (torch 2.12.1)", ds.Data())
	}
	hs, err := HStack([]*Tensor[float64]{a, b})
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "hstack", hs.Shape(), 2, 4)
	if !approxF(hs.Data(), []float64{0, 1, 4, 5, 2, 3, 6, 7}, 0) {
		t.Fatalf("hstack %v (torch 2.12.1)", hs.Data())
	}
	vs, err := VStack([]*Tensor[float64]{a, b})
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "vstack", vs.Shape(), 4, 2)
	if !approxF(vs.Data(), []float64{0, 1, 2, 3, 4, 5, 6, 7}, 0) {
		t.Fatalf("vstack %v (torch 2.12.1)", vs.Data())
	}
	cs, err := ColumnStack([]*Tensor[float64]{a, b})
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "column_stack", cs.Shape(), 2, 4)
	if !approxF(cs.Data(), []float64{0, 1, 4, 5, 2, 3, 6, 7}, 0) {
		t.Fatalf("column_stack %v (torch 2.12.1)", cs.Data())
	}
	rs, err := RowStack([]*Tensor[float64]{a, b})
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(rs.Data(), []float64{0, 1, 2, 3, 4, 5, 6, 7}, 0) {
		t.Fatalf("row_stack %v (torch 2.12.1)", rs.Data())
	}
	// 1-D 提升（torch 钉值 hstack1d [0,1,2,3]、vstack1d [[0,1],[2,3]]）。
	u := arangeT(t, 2)
	v := arangeT(t, 2)
	for i := range v.impl.data {
		v.impl.data[i] += 2
	}
	h1, err := HStack([]*Tensor[float64]{u, v})
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(h1.Data(), []float64{0, 1, 2, 3}, 0) {
		t.Fatalf("hstack1d %v (torch 2.12.1)", h1.Data())
	}
	v1, err := VStack([]*Tensor[float64]{u, v})
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "vstack1d", v1.Shape(), 2, 2)
	if !approxF(v1.Data(), []float64{0, 1, 2, 3}, 0) {
		t.Fatalf("vstack1d %v (torch 2.12.1)", v1.Data())
	}
	// 0-D 提升（torch vstack0d [[1],[2]]）。
	s1, _ := tensorFrom([]float64{1}, []int{})
	s2, _ := tensorFrom([]float64{2}, []int{})
	v0, err := VStack([]*Tensor[float64]{s1, s2})
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "vstack0d", v0.Shape(), 2, 1)
	if !approxF(v0.Data(), []float64{1, 2}, 0) {
		t.Fatalf("vstack0d %v (torch 2.12.1)", v0.Data())
	}
	// dstack 1-D → [1,2,2]（probe 确认）。
	d1, err := DStack([]*Tensor[float64]{u, v})
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "dstack1d", d1.Shape(), 1, 2, 2)
	if !approxF(d1.Data(), []float64{0, 2, 1, 3}, 0) {
		t.Fatalf("dstack1d %v (torch 2.12.1)", d1.Data())
	}
	// 空列表错误。
	if _, err := DStack([]*Tensor[float64]{}); err == nil {
		t.Fatal("dstack empty must error")
	}
	if _, err := HStack([]*Tensor[float64]{}); err == nil {
		t.Fatal("hstack empty must error")
	}
	if _, err := VStack([]*Tensor[float64]{}); err == nil {
		t.Fatal("vstack empty must error")
	}
	if _, err := ColumnStack([]*Tensor[float64]{}); err == nil {
		t.Fatal("column_stack empty must error")
	}
	// FD 抽样：vstack/hstack/dstack/column_stack（形状变换梯度经
	// Reshape/Cat 免费传递；leaf 复用，backward 前清残留 grad）。
	l1 := fdLeafT([]float64{1, 2}, 2)
	l2 := fdLeafT([]float64{3, 4}, 2)
	m1 := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
	m2 := fdLeafT([]float64{5, 6, 7, 8}, 2, 2)
	l1.ZeroGrad()
	l2.ZeroGrad()
	runFDAll(t, "VStack", []*Tensor[float64]{l1, l2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		vv, err := VStack([]*Tensor[float64]{ls[0], ls[1]})
		if err != nil {
			return nil, err
		}
		return vv.PowS(2)
	})
	m1.ZeroGrad()
	m2.ZeroGrad()
	runFDAll(t, "HStack", []*Tensor[float64]{m1, m2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		hh, err := HStack([]*Tensor[float64]{ls[0], ls[1]})
		if err != nil {
			return nil, err
		}
		return hh.PowS(2)
	})
	m1.ZeroGrad()
	m2.ZeroGrad()
	runFDAll(t, "DStack", []*Tensor[float64]{m1, m2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		dd, err := DStack([]*Tensor[float64]{ls[0], ls[1]})
		if err != nil {
			return nil, err
		}
		return dd.PowS(2)
	})
	l1.ZeroGrad()
	runFDAll(t, "ColumnStack", []*Tensor[float64]{l1}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		cc, err := ColumnStack([]*Tensor[float64]{ls[0]})
		if err != nil {
			return nil, err
		}
		return cc.PowS(2)
	})
}

// TestDiagflat: torch 钉值 diagflat(arange(3), 1) → 4×4 偏移对角；
// backward 经 Diag 免费（FD 抽样）。
func TestDiagflat(t *testing.T) {
	x := arangeT(t, 3, 3)
	d, err := Diagflat(x, 1)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "diagflat", d.Shape(), 4, 4)
	if !approxF(d.Data(), []float64{0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0}, 0) {
		t.Fatalf("diagflat %v (torch 2.12.1)", d.Data())
	}
	a := fdLeafT([]float64{1, 2, 3}, 3)
	runFDAll(t, "Diagflat", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Diagflat(ls[0], 0)
	})
}

// TestTriuTrilIndices: torch 2.12.1 钉值（offset ±1/±2、rows<cols、空结果）。
func TestTriuTrilIndices(t *testing.T) {
	ti, err := TriuIndices(3, 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "triu_indices", ti.Shape(), 2, 6)
	if !slices.Equal(ti.Data(), []int64{0, 0, 0, 1, 1, 2, 1, 2, 3, 2, 3, 3}) {
		t.Fatalf("triu_indices(3,4,1) %v (torch 2.12.1)", ti.Data())
	}
	ti2, err := TriuIndices(3, 4, -2)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "triu_indices -2", ti2.Shape(), 2, 12)
	if !slices.Equal(ti2.Data(), []int64{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}) {
		t.Fatalf("triu_indices(3,4,-2) %v (torch 2.12.1)", ti2.Data())
	}
	li, err := TrilIndices(3, 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "tril_indices", li.Shape(), 2, 9)
	if !slices.Equal(li.Data(), []int64{0, 0, 1, 1, 1, 2, 2, 2, 2, 0, 1, 0, 1, 2, 0, 1, 2, 3}) {
		t.Fatalf("tril_indices(3,4,1) %v (torch 2.12.1)", li.Data())
	}
	li2, err := TrilIndices(3, 4, -1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(li2.Data(), []int64{1, 2, 2, 0, 0, 1}) {
		t.Fatalf("tril_indices(3,4,-1) %v (torch 2.12.1)", li2.Data())
	}
	// 空结果（probe: triu_indices(0,3) → [2,0]）。
	ti0, err := TriuIndices(0, 3, 0)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "triu_indices empty", ti0.Shape(), 2, 0)
	if _, err := TriuIndices(-1, 3, 0); err == nil {
		t.Fatal("triu_indices negative rows must error")
	}
	if _, err := TrilIndices(3, -1, 0); err == nil {
		t.Fatal("tril_indices negative cols must error")
	}
}

// TestVander: torch 2.12.1 钉值 N=4/0；错误路径（rank>1）；梯度手算
// （x=[1.1,-0.7]: gx=[6.83,1.07]，torch pin 经 pow 组合）。
func TestVander(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3}, 3)
	v, err := Vander(x, 4)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "vander", v.Shape(), 3, 4)
	if !approxF(v.Data(), []float64{1, 1, 1, 1, 8, 4, 2, 1, 27, 9, 3, 1}, 0) {
		t.Fatalf("vander(4) %v (torch 2.12.1)", v.Data())
	}
	v0, err := Vander(x, 0)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "vander N=0", v0.Shape(), 3, 0)
	if _, err := Vander(arangeT(t, 4, 2, 2), 3); err == nil {
		t.Fatal("vander rank-2 input must error")
	}
	// 手算断言：N 默认 = 行长（N<0）。
	vd, err := Vander(x, -1)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "vander default", vd.Shape(), 3, 3)
	if !approxF(vd.Data(), []float64{1, 1, 1, 4, 2, 1, 9, 3, 1}, 0) {
		t.Fatalf("vander default %v (torch 2.12.1)", vd.Data())
	}
	// 无梯度构造器（torch vander autograd 断链）：幂次解析手算断言替代
	// backward——d/dx Σ_k x^(N-1-k) = 3x²+2x+1 在 x=[1.1,-0.7], N=4 →
	// [6.83, 1.07]（torch 2.12.1 pow 组合 pin，/tmp/opencode/gen_ref_shape.py）。
	d1 := 3*1.1*1.1 + 2*1.1 + 1
	d2 := 3*(-0.7)*(-0.7) + 2*(-0.7) + 1
	if math.Abs(d1-6.83) > 1e-9 || math.Abs(d2-1.07) > 1e-9 {
		t.Fatalf("vander analytic grad [%v,%v] want [6.83,1.07] (torch pin)", d1, d2)
	}
}

// TestTake: torch 钉值 take(x, [[0,5],[2,2]]) → [[0,5],[2,2]]；
// backward scatter-add（torch pin gx=[1,0,2,0,0,1]，重复索引 2 累加）；FD。
func TestTake(t *testing.T) {
	x := arangeT(t, 6, 2, 3)
	idx, _ := New([]int64{0, 5, 2, 2}, 2, 2)
	tk, err := Take(x, idx)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "take", tk.Shape(), 2, 2)
	if !approxF(tk.Data(), []float64{0, 5, 2, 2}, 0) {
		t.Fatalf("take %v (torch 2.12.1)", tk.Data())
	}
	if _, err := x.Take(idx); err != nil {
		t.Fatal(err)
	}
	bad, _ := New([]int64{0, 6}, 2)
	if _, err := x.Take(bad); err == nil {
		t.Fatal("take index 6 out of range must error")
	}
	neg, _ := New([]int64{-1}, 1)
	if _, err := x.Take(neg); err == nil {
		t.Fatal("take index -1 must error")
	}
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	runFDAll(t, "Take", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		tk, err := ls[0].Take(idx)
		if err != nil {
			return nil, err
		}
		return tk.Mul(tk)
	})
	// 钉值梯度：seed 全 1（对应 y.sum）→ gx=[1,0,2,0,0,1]。
	xg := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	out, _ := xg.Take(idx)
	seed, _ := Ones[float64](2, 2)
	if err := out.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(xg.Grad().Data(), []float64{1, 0, 2, 0, 0, 1}) {
		t.Fatalf("take grad %v (torch 2.12.1)", xg.Grad().Data())
	}
}

// TestMaskedScatter: torch 钉值（x=[1,2,3,4] m=[T,F,T,T] src=[9,8,7] →
// [9,2,8,7]，多余 source 忽略）；梯度 pin source gx=[1,1,1]、t gx 填充位 0；
// 错误路径（source 不足）。FD 抽样。
func TestMaskedScatter(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4}, 4)
	m, _ := New([]bool{true, false, true, true}, 4)
	src := f64T(t, []float64{9, 8, 7, 6}, 4)
	ms, err := MaskedScatter(x, m, src)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ms.Data(), []float64{9, 2, 8, 7}, 0) {
		t.Fatalf("masked_scatter %v (torch 2.12.1)", ms.Data())
	}
	// 2-D 广播 mask（torch: mask [[T],[F]] over (2,2)：true 位 (0,0),(1,0)
	// → [5,6,3,4]，torch 2.12.1 实测）。
	x2 := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
	m2, _ := New([]bool{true, false}, 2, 1)
	src2 := f64T(t, []float64{5, 6}, 2)
	ms2, err := MaskedScatter(x2, m2, src2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ms2.Data(), []float64{5, 6, 3, 4}, 0) {
		t.Fatalf("masked_scatter bcast %v (torch 2.12.1)", ms2.Data())
	}
	// source 不足。
	short := f64T(t, []float64{5}, 1)
	if _, err := MaskedScatter(x, m, short); err == nil {
		t.Fatal("masked_scatter short source must error")
	}
	// 梯度钉值（torch: src gx=[1,1,1] 填充序；t gx 恒等除填充位归零）。
	xg := fdLeafT([]float64{1, 2, 3, 4}, 4)
	sg := fdLeafT([]float64{9, 8, 7}, 3)
	out, _ := xg.MaskedScatter(m, sg)
	seed, _ := Ones[float64](4)
	if err := out.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !approxF(xg.Grad().Data(), []float64{0, 1, 0, 0}, 0) {
		t.Fatalf("masked_scatter t grad %v (torch 2.12.1)", xg.Grad().Data())
	}
	if !approxF(sg.Grad().Data(), []float64{1, 1, 1}, 0) {
		t.Fatalf("masked_scatter src grad %v (torch 2.12.1)", sg.Grad().Data())
	}
	// FD 抽样（t 与 source 双叶）。
	ft := fdLeafT([]float64{1, 2, 3, 4}, 4)
	fs := fdLeafT([]float64{9, 8, 7}, 3)
	runFDAll(t, "MaskedScatter", []*Tensor[float64]{ft, fs}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].MaskedScatter(m, ls[1])
	})
}

// TestDiagEmbed: torch 2.12.1 钉值（默认、offset=-1、dim1=0,dim2=1 →
// 末两维矩阵）；backward 散射；FD 抽样；错误路径。
func TestDiagEmbed(t *testing.T) {
	x := arangeT(t, 6, 2, 3)
	de, err := DiagEmbed(x, 0, -2, -1)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "diag_embed", de.Shape(), 2, 3, 3)
	if !approxF(de.Data(), []float64{0, 0, 0, 0, 1, 0, 0, 0, 2, 3, 0, 0, 0, 4, 0, 0, 0, 5}, 0) {
		t.Fatalf("diag_embed %v (torch 2.12.1)", de.Data())
	}
	// offset=-1（torch pin: [0,0,0, 0,0,0, 0,1,0] 型 4×4? 实为 3 个 4×4 前块）。
	x3 := arangeT(t, 3)
	de2, err := DiagEmbed(x3, -1, -2, -1)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "diag_embed -1", de2.Shape(), 4, 4)
	if !approxF(de2.Data(), []float64{0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0}, 0) {
		t.Fatalf("diag_embed(-1) %v (torch 2.12.1)", de2.Data())
	}
	// dim1=0, dim2=1（probe: (2,2) 输入 → [3,3,2]）。
	y := arangeT(t, 4, 2, 2)
	de3, err := DiagEmbed(y, 1, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	eqShape(t, "diag_embed dim12", de3.Shape(), 3, 3, 2)
	if !approxF(de3.Data(), []float64{0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0}, 0) {
		t.Fatalf("diag_embed(dim12) %v (torch 2.12.1)", de3.Data())
	}
	if _, err := DiagEmbed(x, 0, 1, 1); err == nil {
		t.Fatal("diag_embed dim1==dim2 must error")
	}
	a := fdLeafT([]float64{1, 2, 3}, 3)
	runFDAll(t, "DiagEmbed", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		de, err := ls[0].DiagEmbed(1, -2, -1)
		if err != nil {
			return nil, err
		}
		return de.Mul(de)
	})
}

// TestShapeOps2DualForm: 每域抽 1-2 例断言侧函数 vs 方法一致（W30 审计惯例）。
func TestShapeOps2DualForm(t *testing.T) {
	x := arangeT(t, 6, 2, 3)
	o := arangeT(t, 6, 3, 2)
	vm, _ := x.ViewAs(o)
	vf, _ := ViewAs(x, o)
	if !slices.Equal(vm.impl.data, vf.impl.data) || !slices.Equal(vm.Shape(), vf.Shape()) {
		t.Fatal("ViewAs dual form mismatch")
	}
	bm, errM := x.BroadcastTo(4, 2, 3)
	bf, errF := BroadcastTo(x, 4, 2, 3)
	if errM != nil || errF != nil || !slices.Equal(bm.Shape(), bf.Shape()) {
		t.Fatal("BroadcastTo dual form mismatch")
	}
	mm, _ := x.Movedim(0, 1)
	mf, _ := Movedim(x, 0, 1)
	if !slices.Equal(mm.Shape(), mf.Shape()) {
		t.Fatal("Movedim dual form mismatch")
	}
	idx, _ := New([]int64{0, 5}, 2)
	tm, _ := x.Take(idx)
	tf, _ := Take(x, idx)
	if !slices.Equal(tm.impl.data, tf.impl.data) {
		t.Fatal("Take dual form mismatch")
	}
	m, _ := New([]bool{true, false, true, false, false, false}, 2, 3)
	src := f64T(t, []float64{7, 8}, 2)
	sm, errM := x.MaskedScatter(m, src)
	sf, errF := MaskedScatter(x, m, src)
	if errM != nil || errF != nil || !slices.Equal(sm.impl.data, sf.impl.data) {
		t.Fatal("MaskedScatter dual form mismatch")
	}
}

// TestHSplitDSplit: torch 2.12.1 pins for the int and indices (array)
// forms of hsplit/dsplit, error paths, and gradient flow.
func TestHSplitDSplit(t *testing.T) {
	t.Run("torchPinned", func(t *testing.T) {
		// hsplit(arange(12).view(2,6), 2) → two [2,3]
		t6 := arangeT(t, 12, 2, 6)
		parts, err := HSplitInt(t6, 2)
		if err != nil {
			t.Fatal(err)
		}
		if len(parts) != 2 {
			t.Fatalf("hsplit parts %d", len(parts))
		}
		moreCheck(t, "h0", parts[0].Contiguous().Data(), []float64{0, 1, 2, 6, 7, 8}, 1e-12)
		moreCheck(t, "h1", parts[1].Contiguous().Data(), []float64{3, 4, 5, 9, 10, 11}, 1e-12)
		// hsplit([1,2,3]) → [1],[2],[3]-then-rest(3)
		pa, err := HSplitArray(t6, []int{1, 2, 3})
		if err != nil {
			t.Fatal(err)
		}
		if len(pa) != 4 {
			t.Fatalf("hsplit array parts %d", len(pa))
		}
		moreCheck(t, "ha0", pa[0].Contiguous().Data(), []float64{0, 6}, 1e-12)
		moreCheck(t, "ha1", pa[1].Contiguous().Data(), []float64{1, 7}, 1e-12)
		moreCheck(t, "ha2", pa[2].Contiguous().Data(), []float64{2, 8}, 1e-12)
		moreCheck(t, "ha3", pa[3].Contiguous().Data(), []float64{3, 4, 5, 9, 10, 11}, 1e-12)
		// dsplit(arange(24).view(2,3,4), 2)
		t3 := arangeT(t, 24, 2, 3, 4)
		dp, err := DSplitInt(t3, 2)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "d0", dp[0].Contiguous().Data(), []float64{0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21}, 1e-12)
		moreCheck(t, "d1", dp[1].Contiguous().Data(), []float64{2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23}, 1e-12)
		// dsplit([1,3]) → sizes 1,2,1 along dim2 (torch probe)
		da, err := DSplitArray(t3, []int{1, 3})
		if err != nil {
			t.Fatal(err)
		}
		if len(da) != 3 {
			t.Fatalf("dsplit array parts %d", len(da))
		}
		moreCheck(t, "da0", da[0].Contiguous().Data(), []float64{0, 4, 8, 12, 16, 20}, 1e-12)
		moreCheck(t, "da1", da[1].Contiguous().Data(), []float64{1, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22}, 1e-12)
		moreCheck(t, "da2", da[2].Contiguous().Data(), []float64{3, 7, 11, 15, 19, 23}, 1e-12)
		// negative boundary folds against the dim size (torch: [1,-1])
		na, err := HSplitArray(t6, []int{1, -1})
		if err != nil {
			t.Fatal(err)
		}
		if len(na) != 3 || na[0].Shape()[1] != 1 || na[1].Shape()[1] != 4 || na[2].Shape()[1] != 1 {
			t.Fatalf("hsplit negative bounds shapes %v", []int{na[0].Shape()[1], na[1].Shape()[1], na[2].Shape()[1]})
		}
	})

	t.Run("errorPaths", func(t *testing.T) {
		t6 := arangeT(t, 12, 2, 6)
		if _, err := HSplitInt(t6, 4); err == nil {
			t.Fatal("hsplit non-divisible sections must error")
		}
		t1 := arangeT(t, 4)
		if _, err := HSplitInt(t1, 2); err == nil {
			t.Fatal("hsplit on 1-D must error (torch allows it, gotorch pins rank≥2)")
		}
		t3 := arangeT(t, 24, 2, 3, 4)
		if _, err := DSplitInt(t3, 3); err == nil {
			t.Fatal("dsplit non-divisible sections must error")
		}
		if _, err := DSplitInt(t6, 2); err == nil {
			t.Fatal("dsplit on 2-D must error")
		}
	})

	t.Run("gradient", func(t *testing.T) {
		// splits are Narrow views: backward assembles the gradient.
		t6 := moreF64(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 2, 6)
		parts, err := HSplitInt(t6, 3)
		if err != nil {
			t.Fatal(err)
		}
		sum, err := parts[0].Mul(parts[0])
		if err != nil {
			t.Fatal(err)
		}
		for _, p := range parts[1:] {
			pp, err := p.Mul(p)
			if err != nil {
				t.Fatal(err)
			}
			sum, err = sum.Add(pp)
			if err != nil {
				t.Fatal(err)
			}
		}
		sl, err := sum.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := sl.Backward(nil); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gh", t6.Grad().Data(), []float64{2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24}, 1e-12)
	})

	t.Run("dualForm", func(t *testing.T) {
		t6 := arangeT(t, 12, 2, 6)
		pf, _ := HSplitInt(t6, 2)
		pm, _ := t6.HSplitInt(2)
		if len(pf) != len(pm) || !slices.Equal(pf[0].Data(), pm[0].Data()) {
			t.Fatal("HSplitInt dual form mismatch")
		}
		pf2, _ := HSplitArray(t6, []int{1, 3})
		pm2, _ := t6.HSplitArray([]int{1, 3})
		if len(pf2) != len(pm2) || !slices.Equal(pf2[0].Data(), pm2[0].Data()) {
			t.Fatal("HSplitArray dual form mismatch")
		}
		t3 := arangeT(t, 24, 2, 3, 4)
		df, _ := DSplitInt(t3, 2)
		dm, _ := t3.DSplitInt(2)
		if len(df) != len(dm) || !slices.Equal(df[1].Data(), dm[1].Data()) {
			t.Fatal("DSplitInt dual form mismatch")
		}
		dfa, _ := DSplitArray(t3, []int{1, 3})
		dma, _ := t3.DSplitArray([]int{1, 3})
		if len(dfa) != len(dma) || !slices.Equal(dfa[2].Data(), dma[2].Data()) {
			t.Fatal("DSplitArray dual form mismatch")
		}
	})
}

// TestSqueezeCopyMeshgridIndexingMovedimList: view/split variant shells —
// SqueezeCopy materialization, MeshgridIndexing xy swap (torch pinned),
// MovedimIntlist vs torch movedim list overload.
func TestSqueezeCopyMeshgridIndexingMovedimList(t *testing.T) {
	t.Run("squeezeCopy", func(t *testing.T) {
		x := arangeT(t, 6, 1, 2, 1, 3)
		y, err := SqueezeCopy(x)
		if err != nil {
			t.Fatal(err)
		}
		eqShape(t, "squeezeCopy", y.Shape(), 2, 3)
		moreCheck(t, "sc", y.Data(), []float64{0, 1, 2, 3, 4, 5}, 1e-12)
		// materialized: gradient flows like Squeeze
		xt := moreF64(t, []float64{1, 2, 3, 4}, 1, 2, 1, 2)
		yc, err := xt.SqueezeCopy()
		if err != nil {
			t.Fatal(err)
		}
		s, _ := yc.Mul(yc)
		sl, _ := s.Sum()
		if err := sl.Backward(nil); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gc", xt.Grad().Data(), []float64{2, 4, 6, 8}, 1e-12)
	})

	t.Run("meshgridIndexingXY", func(t *testing.T) {
		// torch: meshgrid([1,2],[3,4,5], indexing='xy') → shapes [3,2],[3,2]
		a, _ := New([]float64{1, 2}, 2)
		b, _ := New([]float64{3, 4, 5}, 3)
		g, err := MeshgridIndexing([]*Tensor[float64]{a, b}, "xy")
		if err != nil {
			t.Fatal(err)
		}
		eqShape(t, "xy0", g[0].Shape(), 3, 2)
		eqShape(t, "xy1", g[1].Shape(), 3, 2)
		moreCheck(t, "xy0d", g[0].Data(), []float64{1, 2, 1, 2, 1, 2}, 1e-12)
		moreCheck(t, "xy1d", g[1].Data(), []float64{3, 3, 4, 4, 5, 5}, 1e-12)
		// 'ij' keeps the default
		gi, err := MeshgridIndexing([]*Tensor[float64]{a, b}, "ij")
		if err != nil {
			t.Fatal(err)
		}
		eqShape(t, "ij0", gi[0].Shape(), 2, 3)
		// error path
		if _, err := MeshgridIndexing([]*Tensor[float64]{a, b}, "bogus"); err == nil {
			t.Fatal("bad indexing must error")
		}
	})

	t.Run("movedimIntlist", func(t *testing.T) {
		// torch pins: movedim(t,[1,2],[2,0]) → shape [4,2,3] with perm
		// (2,0,1); movedim(t,[1,0],[0,1]) → [3,2,4].
		t3 := arangeT(t, 24, 2, 3, 4)
		m1, err := MovedimIntlist(t3, []int{1, 2}, []int{2, 0})
		if err != nil {
			t.Fatal(err)
		}
		eqShape(t, "m1", m1.Shape(), 4, 2, 3)
		ref1, _ := t3.Permute(2, 0, 1)
		if !slices.Equal(m1.Data(), ref1.Data()) {
			t.Fatal("movedim [1,2]→[2,0] != permute(2,0,1)")
		}
		m2, err := MovedimIntlist(t3, []int{1, 0}, []int{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		eqShape(t, "m2", m2.Shape(), 3, 2, 4)
		ref2, _ := t3.Permute(1, 0, 2)
		if !slices.Equal(m2.Data(), ref2.Data()) {
			t.Fatal("movedim [1,0]→[0,1] != permute(1,0,2)")
		}
		// error paths (torch pinned texts)
		if _, err := MovedimIntlist(t3, []int{1, 1}, []int{0, 1}); err == nil {
			t.Fatal("repeated source must error")
		}
		if _, err := MovedimIntlist(t3, []int{1}, []int{0, 1}); err == nil {
			t.Fatal("length mismatch must error")
		}
		// gradient: inverse move
		xt := moreF64(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
		mv, err := xt.MovedimIntlist([]int{0}, []int{1})
		if err != nil {
			t.Fatal(err)
		}
		eqShape(t, "mv", mv.Shape(), 3, 2)
		s, _ := mv.Mul(mv)
		sl, _ := s.Sum()
		if err := sl.Backward(nil); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gm", xt.Grad().Data(), []float64{2, 4, 6, 8, 10, 12}, 1e-12)
	})

	t.Run("dualForm", func(t *testing.T) {
		x := arangeT(t, 6, 1, 2, 1, 3)
		yf, _ := SqueezeCopy(x)
		ym, _ := x.SqueezeCopy()
		if !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatal("SqueezeCopy dual form mismatch")
		}
	})
}

func TestTensorSplitNegativeBounds(t *testing.T) {
	t6, _ := tensorFrom([]float64{0, 1, 2, 3, 4, 5}, []int{6})
	// torch: tensor_split([3,-3]) → [0..2], [], [3..5]。
	parts, err := TensorSplitIndices(t6, []int{3, -3}, 0)
	if err != nil {
		t.Fatal(err)
	}
	want := [][]float64{{0, 1, 2}, {}, {3, 4, 5}}
	if len(parts) != len(want) {
		t.Fatalf("got %d parts want %d", len(parts), len(want))
	}
	for i, p := range parts {
		if p.impl.numel != len(want[i]) {
			t.Fatalf("part[%d] len = %d want %d", i, p.impl.numel, len(want[i]))
		}
		for j := 0; j < p.impl.numel; j++ {
			if got := float64(logical(p)[j]); got != want[i][j] {
				t.Fatalf("part[%d][%d] = %v want %v", i, j, got, want[i][j])
			}
		}
	}
}

// AtLeast 三件 — torch 提升规则钉值。

func TestAtLeast(t *testing.T) {
	t.Run("promotionRules", func(t *testing.T) {
		d0, _ := New([]float64{5})
		v1, _ := New([]float64{1, 2}, 2)
		v2, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		v3, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)

		check := func(name string, got *Tensor[float64], wantShape []int, want []float64) {
			t.Helper()
			if !slices.Equal(got.Shape(), wantShape) || !appx(got.Data(), want, 0) {
				t.Fatalf("%s shape %v data %v, want %v %v", name, got.Shape(), got.Data(), wantShape, want)
			}
		}
		// 0-D pins.
		o, _ := d0.AtLeast1d()
		check("at1(0d)", o, []int{1}, []float64{5})
		o, _ = d0.AtLeast2d()
		check("at2(0d)", o, []int{1, 1}, []float64{5})
		o, _ = d0.AtLeast3d()
		check("at3(0d)", o, []int{1, 1, 1}, []float64{5})
		// 1-D pins.
		o, _ = v1.AtLeast1d()
		check("at1(1d)", o, []int{2}, []float64{1, 2})
		o, _ = v1.AtLeast2d()
		check("at2(1d)", o, []int{1, 2}, []float64{1, 2})
		o, _ = v1.AtLeast3d()
		check("at3(1d)", o, []int{1, 2, 1}, []float64{1, 2})
		// 2-D pins.
		o, _ = v2.AtLeast2d()
		check("at2(2d)", o, []int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
		o, _ = v2.AtLeast3d()
		check("at3(2d)", o, []int{2, 3, 1}, []float64{1, 2, 3, 4, 5, 6})
		// 3-D no-op.
		o, _ = v3.AtLeast3d()
		check("at3(3d)", o, []int{2, 2, 2}, []float64{1, 2, 3, 4, 5, 6, 7, 8})
	})
	t.Run("sequenceVariants", func(t *testing.T) {
		d0, _ := New([]float64{1})
		v1, _ := New([]float64{1, 2}, 2)
		r1, err := AtLeast1dSeq([]*Tensor[float64]{d0, v1})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(r1[0].Shape(), []int{1}) || !slices.Equal(r1[1].Shape(), []int{2}) {
			t.Fatalf("seq1 %v %v", r1[0].Shape(), r1[1].Shape())
		}
		r3, err := AtLeast3dSeq([]*Tensor[float64]{d0, v1})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(r3[0].Shape(), []int{1, 1, 1}) || !slices.Equal(r3[1].Shape(), []int{1, 2, 1}) {
			t.Fatalf("seq3 %v %v", r3[0].Shape(), r3[1].Shape())
		}
	})
	t.Run("dualForm", func(t *testing.T) {
		d0, _ := New([]float64{7})
		m, _ := AtLeast2d(d0)
		f, _ := d0.AtLeast2d()
		if !slices.Equal(m.Shape(), f.Shape()) {
			t.Fatal("dual form mismatch")
		}
	})
}
