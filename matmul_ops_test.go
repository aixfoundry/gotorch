package gotorch

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

// TestBilinearOps torch 2.12.1 F.bilinear pinned values + all four
// gradients; einsum equivalence; broadcast batch dims.
func TestBilinearOps(t *testing.T) {
	x1 := []float64{1, 2, 3, 4, 5, 6}
	x2 := []float64{10, 11, 12, 13, 14, 15, 16, 17}
	w := make([]float64, 24)
	for i := range w {
		w[i] = float64(i)*0.1 - 0.5
	}
	b := []float64{0.1, -0.2}

	t.Run("torchPinnedForward", func(t *testing.T) {
		a, _ := New(x1, 2, 3)
		c, _ := New(x2, 2, 4)
		wt, _ := New(append([]float64{}, w...), 2, 3, 4)
		bt, _ := New(b, 2)
		y, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "bilinear", y.Data(), []float64{53.7, 384.6, 103.7, 1219.4}, 1e-9)
	})

	t.Run("torchPinnedGradients", func(t *testing.T) {
		a := moreF64(t, x1, 2, 3)
		c := moreF64(t, x2, 2, 4)
		wt := moreF64(t, w, 2, 3, 4)
		bt := moreF64(t, b, 2)
		y, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		ys, err := y.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := ys.Backward(nil); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gx1", a.Grad().Data(), []float64{24, 60.8, 97.6, 32, 81.6, 131.2}, 1e-9)
		moreCheck(t, "gx2", c.Grad().Data(), []float64{7.6, 8.8, 10, 11.2, 16.6, 19.6, 22.6, 25.6}, 1e-9)
		// W 梯度两 batch 槽位相同（对 Σ loss）。
		moreCheck(t, "gw", wt.Grad().Data(), []float64{
			66, 71, 76, 81, 90, 97, 104, 111, 114, 123, 132, 141,
			66, 71, 76, 81, 90, 97, 104, 111, 114, 123, 132, 141}, 1e-9)
		moreCheck(t, "gb", bt.Grad().Data(), []float64{2, 2}, 1e-9)
	})

	t.Run("einsumEquivalence", func(t *testing.T) {
		a, _ := New(x1, 2, 3)
		c, _ := New(x2, 2, 4)
		wt, _ := New(append([]float64{}, w...), 2, 3, 4)
		bt, _ := New(b, 2)
		y, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		y2, err := Einsum("bi,oij,bj->bo", []*Tensor[float64]{a, wt, c})
		if err != nil {
			t.Fatal(err)
		}
		y2, err = y2.Add(bt)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y.Data(), y2.Data()) {
			t.Fatalf("einsum mismatch %v vs %v", y.Data(), y2.Data())
		}
	})

	t.Run("batchBroadcast", func(t *testing.T) {
		// x1 [2,3,3]（ones），x2 [2,3,4]：torch pin [2,3,2]。
		a, _ := New([]float64{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 2, 3, 3)
		c, _ := New([]float64{
			10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
			22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33}, 2, 3, 4)
		wt, _ := New(append([]float64{}, w...), 2, 3, 4)
		bt, _ := New(b, 2)
		y, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "bilinear bc", y.Data(), []float64{
			8.5, 173.8, 10.9, 233.8, 13.3, 293.8,
			15.7, 353.8, 18.1, 413.8, 20.5, 473.8}, 1e-9)
	})

	t.Run("errorPaths", func(t *testing.T) {
		a, _ := New(x1, 2, 3)
		c, _ := New(x2, 2, 4)
		wt, _ := New(make([]float64, 24), 2, 3, 4)
		badW, _ := New(make([]float64, 40), 2, 5, 4) // P1≠W 维
		if _, err := Bilinear(a, c, badW, nil); err == nil {
			t.Fatal("P1 mismatch should error")
		}
		badB, _ := New(make([]float64, 3), 3)
		if _, err := Bilinear(a, c, wt, badB); err == nil {
			t.Fatal("bias size mismatch should error")
		}
		a3, _ := New(make([]float64, 12), 2, 2, 3)
		c3, _ := New(make([]float64, 16), 4, 4)
		if _, err := Bilinear(a3, c3, wt, nil); err == nil {
			t.Fatal("batch mismatch should error")
		}
	})

	t.Run("dualForm", func(t *testing.T) {
		a, _ := New(x1, 2, 3)
		c, _ := New(x2, 2, 4)
		wt, _ := New(append([]float64{}, w...), 2, 3, 4)
		bt, _ := New(b, 2)
		yf, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := a.Bilinear(c, wt, bt)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})

	t.Run("finiteDifference", func(t *testing.T) {
		runFDAll(t, "bilinear", []*Tensor[float64]{
			moreF64(t, x1, 2, 3), moreF64(t, x2, 2, 4), moreF64(t, w, 2, 3, 4), moreF64(t, b, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Bilinear(ls[0], ls[1], ls[2], ls[3])
		})
	})
}

// TestAddrOps: outer-product accumulation, beta=0 skips the input read
// (NaN does not propagate), torch-pinned values and FD backward.
func TestAddrOps(t *testing.T) {
	v1 := []float64{1, 2, 3}
	v2 := []float64{4, 5}

	t.Run("torchPinned", func(t *testing.T) {
		inp, _ := New([]float64{2, 2, 2, 2, 2, 2}, 3, 2)
		a, _ := New(v1, 3)
		b, _ := New(v2, 2)
		y, err := Addr(inp, a, b, 2, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "addr", y.Data(), []float64{6, 6.5, 8, 9, 10, 11.5}, 1e-12)
	})

	t.Run("betaZeroNaN", func(t *testing.T) {
		inp, _ := New([]float64{math.NaN(), math.NaN(), math.NaN(), math.NaN(), math.NaN(), math.NaN()}, 3, 2)
		a, _ := New(v1, 3)
		b, _ := New(v2, 2)
		y, err := Addr(inp, a, b, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "addr beta0", y.Data(), []float64{4, 5, 8, 10, 12, 15}, 1e-12)
	})

	t.Run("gradientsAndFD", func(t *testing.T) {
		runFDAll(t, "addr", []*Tensor[float64]{
			moreF64(t, make([]float64, 6), 3, 2), moreF64(t, v1, 3), moreF64(t, v2, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Addr(ls[0], ls[1], ls[2], 1, 2)
		})
	})

	t.Run("betaZeroNoInputGrad", func(t *testing.T) {
		// torch: beta=0 时 input 不参与计算（梯度为 0/无贡献）。
		inp := moreF64(t, make([]float64, 6), 3, 2)
		a := moreF64(t, v1, 3)
		b := moreF64(t, v2, 2)
		y, err := Addr(inp, a, b, 0, 2)
		if err != nil {
			t.Fatal(err)
		}
		ys, err := y.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := ys.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if inp.Grad() != nil {
			t.Fatal("beta=0 input must not join the graph (no grad)")
		}
		moreCheck(t, "addr alpha=2", y.Data(), []float64{8, 10, 16, 20, 24, 30}, 1e-12)
	})

	t.Run("errorAndDualForm", func(t *testing.T) {
		a2, _ := New(make([]float64, 4), 2, 2)
		a, _ := New(v1, 3)
		b, _ := New(v2, 2)
		if _, err := Addr(a2, a, b, 1, 1); err == nil {
			t.Fatal("non-1D input should error")
		}
		badV, _ := New(make([]float64, 4), 2, 2)
		if _, err := Addr(a, badV, b, 1, 1); err == nil {
			t.Fatal("non-1D vec1 should error")
		}
		inp2, _ := New([]float64{1, 1, 1, 1, 1, 1}, 3, 2)
		yf, err := Addr(inp2, a, b, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := inp2.Addr(a, b, 1, 1)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// torch 探针：kron([[1,2],[3,4]],[[5,6],[7,8]]) 4×4 钉值；grad a 全 26、
// b 全 10（sum 后探针）；1D [1,2]⊗[3,4,5] = [3,4,5,6,8,10]。
func TestKron(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	k, err := Kron(a, b)
	if err != nil {
		t.Fatalf("Kron: %v", err)
	}
	if !slices.Equal(k.Impl.Sizes, []int{4, 4}) {
		t.Fatalf("kron shape %v, want [4,4]", k.Impl.Sizes)
	}
	want := []float64{
		5, 6, 10, 12,
		7, 8, 14, 16,
		15, 18, 20, 24,
		21, 24, 28, 32,
	}
	for i, w := range want {
		if math.Abs(flatValue(k, i)-w) > 1e-12 {
			t.Errorf("kron[%d] = %v, want %v", i, flatValue(k, i), w)
		}
	}
	// 1D（探针 [1,2]⊗[3,4,5]）。
	a1, _ := New([]float64{1, 2}, 2)
	b1, _ := New([]float64{3, 4, 5}, 3)
	k1, err := Kron(a1, b1)
	if err != nil {
		t.Fatalf("Kron 1d: %v", err)
	}
	wantF64(t, "kron 1d", k1, []float64{3, 4, 5, 6, 8, 10}, 1e-12)
	// rank 混合（探针 [2]⊗[2,2] shape [2,4]；[2,3]⊗[3] → [2,9]）。
	c1, _ := New([]float64{1, 2}, 2)
	d2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	k2, err := Kron(c1, d2)
	if err != nil {
		t.Fatalf("Kron mixed: %v", err)
	}
	if !slices.Equal(k2.Impl.Sizes, []int{2, 4}) {
		t.Errorf("kron mixed shape %v, want [2,4]", k2.Impl.Sizes)
	}
	// 0-dim（探针 shape [2,3]，值缩放）。
	s0, _ := New([]float64{2}, 1)
	e2, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	k3, err := Kron(s0, e2)
	if err != nil {
		t.Fatalf("Kron 0d: %v", err)
	}
	if !slices.Equal(k3.Impl.Sizes, []int{2, 3}) {
		t.Errorf("kron 0d shape %v, want [2,3]", k3.Impl.Sizes)
	}
	for i := range 6 {
		if math.Abs(flatValue(k3, i)-2*float64(i+1)) > 1e-12 {
			t.Errorf("kron 0d[%d] = %v", i, flatValue(k3, i))
		}
	}
	// 梯度（torch 探针 sum 后 a 全 26、b 全 10）。
	ag, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	_ = ag.SetRequiresGrad(true)
	bg, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	_ = bg.SetRequiresGrad(true)
	kg, err := Kron(ag, bg)
	if err != nil {
		t.Fatalf("Kron grad: %v", err)
	}
	sg, _ := kg.Sum()
	if err := sg.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	for i := range 4 {
		if flatValue(ag.Grad(), i) != 26 {
			t.Errorf("kron grad a[%d] = %v, want 26", i, flatValue(ag.Grad(), i))
		}
		if flatValue(bg.Grad(), i) != 10 {
			t.Errorf("kron grad b[%d] = %v, want 10", i, flatValue(bg.Grad(), i))
		}
	}
}

// --- Inner ---

// torch 探针：inner([[1,2],[3,4]],[1,1]) = [3,7]；inner([1,2],[3,4]) = 11
// 标量；[2,3,4]·[5,4] → [2,3,5]；grad 探针（2x2 · 2x1 case）a=[1,1,1,1]
// b=[4,6]；batch 广播 grad a 行 [3,3,3,3],[12×4]；b 行 [3,5,7]×4。
func TestInner(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{1, 1}, 2)
	y, err := Inner(a, b)
	if err != nil {
		t.Fatalf("Inner: %v", err)
	}
	wantF64(t, "inner", y, []float64{3, 7}, 1e-12)
	// 1D·1D 标量。
	a1, _ := New([]float64{1, 2}, 2)
	b1, _ := New([]float64{3, 4}, 2)
	s, err := Inner(a1, b1)
	if err != nil {
		t.Fatalf("Inner 1d: %v", err)
	}
	if s.Impl.Numel != 1 || math.Abs(flatValue(s, 0)-11) > 1e-12 {
		t.Errorf("inner 1d = %v, want 11", flatValue(s, 0))
	}
	// 批广播（探针 shape [2,3,5]）。
	x3, _ := New(make([]float64, 24), 2, 3, 4)
	y2, _ := New(make([]float64, 20), 5, 4)
	bc, err := Inner(x3, y2)
	if err != nil {
		t.Fatalf("Inner bc: %v", err)
	}
	if !slices.Equal(bc.Impl.Sizes, []int{2, 3, 5}) {
		t.Errorf("inner bc shape %v, want [2,3,5]", bc.Impl.Sizes)
	}
	// 末维不匹配报错（torch 文案）。
	bad, _ := New([]float64{1, 2, 3}, 3)
	if _, err := Inner(a, bad); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("inner mismatch: %v", err)
	}
	// int64（探针 [[1,2]]·[[3,4],[5,6]] = [11,17]）。
	ai, _ := New([]int64{1, 2}, 1, 2)
	bi, _ := New([]int64{3, 4, 5, 6}, 2, 2)
	ii, err := Inner(ai, bi)
	if err != nil {
		t.Fatalf("Inner int: %v", err)
	}
	for i, w := range []int64{11, 17} {
		if flatValue(ii, i) != w {
			t.Errorf("inner int[%d] = %v, want %v", i, flatValue(ii, i), w)
		}
	}
	// 梯度（torch 探针 2x2 · [1,1]：a 全 1、b [4,6]）。
	ag, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	_ = ag.SetRequiresGrad(true)
	bg, _ := New([]float64{1, 1}, 2)
	_ = bg.SetRequiresGrad(true)
	yg, err := Inner(ag, bg)
	if err != nil {
		t.Fatalf("Inner grad: %v", err)
	}
	sg, _ := yg.Sum()
	if err := sg.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	for i := range 4 {
		if flatValue(ag.Grad(), i) != 1 {
			t.Errorf("inner grad a[%d] = %v, want 1", i, flatValue(ag.Grad(), i))
		}
	}
	for i, w := range []float64{4, 6} {
		if math.Abs(flatValue(bg.Grad(), i)-w) > 1e-12 {
			t.Errorf("inner grad b[%d] = %v, want %v", i, flatValue(bg.Grad(), i), w)
		}
	}
}

// --- Ger ---

// torch 探针：ger == outer 逐位一致（[[1,2]]ᵀ×[3,4,5]）；2-D 报错。
func TestGer(t *testing.T) {
	a, _ := New([]float64{1, 2}, 2)
	b, _ := New([]float64{3, 4, 5}, 3)
	g, err := Ger(a, b)
	if err != nil {
		t.Fatalf("Ger: %v", err)
	}
	o, _ := Outer(a, b)
	if !slices.Equal(g.Impl.Data, o.Impl.Data) || !slices.Equal(g.Impl.Sizes, o.Impl.Sizes) {
		t.Error("ger != outer")
	}
	want := []float64{3, 4, 5, 6, 8, 10}
	for i, w := range want {
		if math.Abs(flatValue(g, i)-w) > 1e-12 {
			t.Errorf("ger[%d] = %v, want %v", i, flatValue(g, i), w)
		}
	}
	bad, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, err := Ger(bad, b); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("ger 2d: %v", err)
	}
}

// TestTensordotPins: torch tensordot 探针钉值（[[19,22],[43,50]]）+ FD。

func TestTensordotPins(t *testing.T) {
	a, _ := tensorFrom([]float64{1, 2, 3, 4}, []int{1, 2, 2})
	b, _ := tensorFrom([]float64{5, 6, 7, 8}, []int{1, 2, 2})
	out, err := Tensordot(a, b, []int{0, 2}, []int{0, 1})
	if err != nil {
		t.Fatalf("tensordot: %v", err)
	}
	checkPinsF64(t, "tensordot vals", out.Data(), []float64{19, 22, 43, 50}, 0)
	if !shapeEq(out.Shape(), []int{2, 2}) {
		t.Fatalf("tensordot shape %v", out.Shape())
	}
	// 形状探针：[2,3,4]·[3,4,5] dims([1,2],[0,1]) → [2,5]。
	a2, _ := tensorFrom(make([]float64, 24), []int{2, 3, 4})
	b2, _ := tensorFrom(make([]float64, 60), []int{3, 4, 5})
	out2, err := Tensordot(a2, b2, []int{1, 2}, []int{0, 1})
	if err != nil {
		t.Fatalf("tensordot shape case: %v", err)
	}
	if !shapeEq(out2.Shape(), []int{2, 5}) {
		t.Fatalf("tensordot shape %v want [2,5]", out2.Shape())
	}
	// FD（随机小输入 — 数值 vs 解析）。
	af := fdLeafT([]float64{0.3, -0.2, 0.5, 0.1, 0.7, -0.4, 0.2, 0.6}, 2, 2, 2)
	bf := fdLeafT([]float64{0.1, 0.9, -0.3, 0.4, 0.2, -0.6, 0.8, 0.5}, 2, 2, 2)
	runFDAll(t, "tensordot FD", []*Tensor[float64]{af, bf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Tensordot(ls[0], ls[1], []int{2}, []int{1})
	})
	// 错误路径：收缩维不匹配（a2 [2,3,4] dim2=4 vs b2 dim0=3）。
	if _, err := Tensordot(a2, b2, []int{2}, []int{0}); err == nil || !strings.Contains(err.Error(), "contracted") {
		t.Fatal("contracted dims mismatch should error")
	}
	// dims 长度不等。
	if _, err := Tensordot(a, b, []int{0}, []int{0, 1}); err == nil {
		t.Fatal("dims length mismatch should error")
	}
}
