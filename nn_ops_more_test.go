package gotorch

import (
	"math"
	"slices"
	"testing"
)

// f64 helper building a requires-grad leaf.
func moreF64(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	return x
}

// moreCheck compares got/want elementwise.
func moreCheck(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > tol {
			t.Fatalf("%s[%d]=%v want %v", name, i, got[i], want[i])
		}
	}
}

// TestBilinearFusedPins: torch 2.12.1 F.bilinear pinned values + all four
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

// TestAddMMActivation: relu/gelu fused shells over AddMM (torch pins).
func TestAddMMActivation(t *testing.T) {
	m1 := []float64{0.5, -1, 2, 0.3}
	m2 := []float64{1.5, -0.5, 0.25, 2}
	inp := []float64{0.1, -0.2, 0.3, 0.4}

	t.Run("torchPinned", func(t *testing.T) {
		a, _ := New(m1, 2, 2)
		b, _ := New(m2, 2, 2)
		i, _ := New(inp, 2, 2)
		r, err := AddMMActivation(2, 3, a, b, i, false)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "relu", r.Data(), []float64{1.7, 0, 9.825, 0}, 1e-12)
		g, err := AddMMActivation(2, 3, a, b, i, true)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gelu", g.Data(), []float64{1.624238713310477, 0, 9.825, -0.1378313033558704}, 1e-9)
	})

	t.Run("gradFD", func(t *testing.T) {
		// (1,1) 位恰在 0（kink）会让 FD 跨子梯度分歧——数据微调避开。
		runFDAll(t, "addmm_act", []*Tensor[float64]{
			moreF64(t, []float64{0.5, -1, 2, 0.31}, 2, 2), moreF64(t, m2, 2, 2), moreF64(t, inp, 2, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMMActivation(1, 1, ls[0], ls[1], ls[2], false)
		})
	})

	t.Run("dualForm", func(t *testing.T) {
		a, _ := New(m1, 2, 2)
		b, _ := New(m2, 2, 2)
		i, _ := New(inp, 2, 2)
		yf, err := AddMMActivation(1, 1, a, b, i, false)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := i.AddMMActivation(a, b, 1, 1, false)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// TestAddRelu: thin add+relu shell (torch pin + FD).
func TestAddRelu(t *testing.T) {
	a, _ := New([]float64{1, -2}, 2)
	b, _ := New([]float64{3, 4}, 2)
	y, err := AddRelu(a, b)
	if err != nil {
		t.Fatal(err)
	}
	moreCheck(t, "add_relu", y.Data(), []float64{4, 2}, 1e-12)
	runFD(t, "add_relu", []*Tensor[float64]{moreF64(t, []float64{1, -2}, 2), moreF64(t, []float64{3, 4}, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return AddRelu(ls[0], ls[1]) })
	am, _ := New([]float64{1, -2}, 2)
	ym, err := am.AddRelu(b)
	if err != nil || !slices.Equal(y.Data(), ym.Data()) {
		t.Fatalf("dual form mismatch err=%v", err)
	}
}

// TestLinearCombination: torch _compute_linear_combination pins (forward
// values from the f32 op; gradients analytic — torch ships no derivative).
func TestLinearCombination(t *testing.T) {
	t.Run("torchPinned3D", func(t *testing.T) {
		ts, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 2, 3)
		cs, _ := New([]float64{1, 0.5, 2, -1, 0, 1, 1, 1}, 2, 2, 2)
		y, err := LinearCombination(ts, cs)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "clc3", y.Data(), []float64{
			1.5, 3, 4.5, -3, -2, -1,
			9, 10, 11, 15, 17, 19}, 1e-9)
	})

	t.Run("torchPinned2D", func(t *testing.T) {
		ts, _ := New([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
		cs, _ := New([]float64{1, 0.5, 2, -1}, 2, 2)
		y, err := LinearCombination(ts, cs)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "clc2", y.Data(), []float64{1.5, 3, 4.5, -3, -2, -1}, 1e-9)
	})

	t.Run("gradientsAndFD", func(t *testing.T) {
		runFDAll(t, "clc", []*Tensor[float64]{
			moreF64(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 2, 3),
			moreF64(t, []float64{1, 0.5, 2, -1, 0, 1, 1, 1}, 2, 2, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LinearCombination(ls[0], ls[1])
		})
	})

	t.Run("errorAndDualForm", func(t *testing.T) {
		bad, _ := New(make([]float64, 6), 3, 2)
		cs, _ := New(make([]float64, 8), 2, 2, 2)
		if _, err := LinearCombination(bad, cs); err == nil {
			t.Fatal("channel mismatch should error")
		}
		ts, _ := New([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
		c2, _ := New([]float64{1, 0.5, 2, -1}, 2, 2)
		yf, err := LinearCombination(ts, c2)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := ts.LinearCombination(c2)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// TestTile: tile = repeat with right-padded repeats (torch pins).
func TestTile(t *testing.T) {
	t.Run("torchPinned", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		y, err := Tile(a, 2)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "tile r2", y.Data(), []float64{1, 2, 1, 2, 3, 4, 3, 4}, 1e-12)
		if !slices.Equal(y.Shape(), []int{2, 4}) {
			t.Fatalf("shape %v", y.Shape())
		}
		y2, err := Tile(a, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "tile 2x2", y2.Data(), []float64{
			1, 2, 1, 2, 3, 4, 3, 4, 1, 2, 1, 2, 3, 4, 3, 4}, 1e-12)
		b, _ := New([]float64{1, 2}, 2)
		y3, err := Tile(b, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "tile rankup", y3.Data(), []float64{1, 2, 1, 2, 1, 2, 1, 2}, 1e-12)
		if !slices.Equal(y3.Shape(), []int{2, 4}) {
			t.Fatalf("rankup shape %v", y3.Shape())
		}
	})

	t.Run("gradAndDualForm", func(t *testing.T) {
		runFD(t, "tile", []*Tensor[float64]{moreF64(t, []float64{1, -2, 3, -4}, 2, 2)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Tile(ls[0], 1, 2) })
		a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		yf, err := Tile(a, 2)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := a.Tile(2)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// TestAffineGrid: torch pins for grid values and θ gradients, both
// alignCorners states.
func TestAffineGrid(t *testing.T) {
	theta := []float64{0.5, 0, -0.2, 0, 0.5, 0.1}
	up := make([]float64, 24)
	for i := range up {
		up[i] = float64(i + 1)
	}

	t.Run("torchPinnedGrid", func(t *testing.T) {
		th, _ := New(append([]float64{}, theta...), 1, 2, 3)
		g, err := AffineGrid(th, []int{3, 4}, true)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "grid", g.Data(), []float64{
			-0.7, -0.4, -0.3666666666666667, -0.4, -0.033333333333333326, -0.4, 0.3, -0.4,
			-0.7, 0.1, -0.3666666666666667, 0.1, -0.033333333333333326, 0.1, 0.3, 0.1,
			-0.7, 0.6, -0.3666666666666667, 0.6, -0.033333333333333326, 0.6, 0.3, 0.6}, 1e-9)
		// 半像素网格（ac=false）第一行 y=-2/3、x 从 -0.575 起。
		g2, err := AffineGrid(th, []int{3, 4}, false)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(g2.Data()[0]-(-0.575)) > 1e-9 || math.Abs(g2.Data()[1]-(-0.2333333333333333)) > 1e-9 {
			t.Fatalf("acF grid %v %v", g2.Data()[0], g2.Data()[1])
		}
	})

	t.Run("torchPinnedThetaGrad", func(t *testing.T) {
		th := moreF64(t, theta, 1, 2, 3)
		g, err := AffineGrid(th, []int{3, 4}, true)
		if err != nil {
			t.Fatal(err)
		}
		gu, _ := New(up, 1, 3, 4, 2)
		if err := g.Backward(gu); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gθ acT", th.Grad().Data(), []float64{20, 64, 144, 20, 64, 156}, 1e-9)
		th2 := moreF64(t, theta, 1, 2, 3)
		g2, err := AffineGrid(th2, []int{3, 4}, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := g2.Backward(gu); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gθ acF", th2.Grad().Data(), []float64{15, 42.666666666666664, 144, 15, 42.666666666666664, 156}, 1e-9)
	})

	t.Run("identityTheta", func(t *testing.T) {
		th, _ := New([]float64{1, 0, 0, 0, 1, 0}, 1, 2, 3)
		g, err := AffineGrid(th, []int{4, 4}, true)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "corners", g.Data()[:8], []float64{
			-1, -1, -0.33333333333333337, -1, 0.33333333333333337, -1, 1, -1}, 1e-9)
	})

	t.Run("errorAndDualForm", func(t *testing.T) {
		bad, _ := New(make([]float64, 6), 1, 3, 2)
		if _, err := AffineGrid(bad, []int{3, 4}, true); err == nil {
			t.Fatal("theta rank should error")
		}
		th, _ := New(append([]float64{}, theta...), 1, 2, 3)
		yf, err := AffineGrid(th, []int{3, 4}, true)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := th.AffineGrid([]int{3, 4}, true)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// TestGridSample: torch pins for forward + both gradients across the three
// padding modes and both alignCorners states.
func TestGridSample(t *testing.T) {
	x := []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	grid := []float64{-0.5, 0.5, 0.5, -0.5, 0.6, -0.7, -0.9, 0.8}
	up := []float64{1, 2, 3, 4, 5, 6, 7, 8}

	cases := []struct {
		pm        string
		ac        bool
		out       []float64
		gx, ggrid []float64
	}{
		{"zeros", true,
			[]float64{2.75, 2.25, 2.05, 2.8, 8.75, 8.25, 8.05, 8.8},
			[]float64{0.485, 1.935, 2.28, 3.615, 1.165, 0.52, 1.345, 5.335, 5.82, 8.355, 3.765, 1.38},
			[]float64{6, 9, 8, 12, 10, 15, 12, 18}},
		{"zeros", false,
			[]float64{3.25, 1.75, 1.52, 1.365, 9.25, 7.75, 6.32, 4.095},
			[]float64{0, 0.74, 3.66, 2.57, 0.25, 0, 0, 2.06, 9.54, 7.39, 1.25, 0},
			[]float64{9, -49.5, 12, 24, 12, 61, 88.2, -54.6}},
		{"border", true,
			[]float64{2.75, 2.25, 2.05, 2.8, 8.75, 8.25, 8.05, 8.8},
			[]float64{0.485, 1.935, 2.28, 3.615, 1.165, 0.52, 1.345, 5.335, 5.82, 8.355, 3.765, 1.38},
			[]float64{6, 9, 8, 12, 10, 15, 12, 18}},
		{"border", false,
			[]float64{3.25, 1.75, 1.9, 3, 9.25, 7.75, 7.9, 9},
			[]float64{0, 0.8, 4.2, 4.75, 0.25, 0, 0, 2.2, 10.8, 11.75, 1.25, 0},
			[]float64{9, 0, 12, 0, 15, 0, 0, 0}},
		{"reflection", true,
			[]float64{2.75, 2.25, 2.05, 2.8, 8.75, 8.25, 8.05, 8.8},
			[]float64{0.485, 1.935, 2.28, 3.615, 1.165, 0.52, 1.345, 5.335, 5.82, 8.355, 3.765, 1.38},
			[]float64{6, 9, 8, 12, 10, 15, 12, 18}},
		{"reflection", false,
			[]float64{3.25, 1.75, 1.9, 3, 9.25, 7.75, 7.9, 9},
			[]float64{0, 0.8, 4.2, 4.75, 0.25, 0, 0, 2.2, 10.8, 11.75, 1.25, 0},
			[]float64{9, 0, 12, 0, 15, 0, 0, 0}},
	}
	for _, tc := range cases {
		t.Run(tc.pm+"/ac", func(t *testing.T) {
			xt := moreF64(t, x, 1, 2, 2, 3)
			gt := moreF64(t, grid, 1, 2, 2, 2)
			y, err := GridSample(xt, gt, tc.pm, tc.ac)
			if err != nil {
				t.Fatal(err)
			}
			moreCheck(t, "fwd", y.Data(), tc.out, 1e-9)
			gu, _ := New(up, 1, 2, 2, 2)
			if err := y.Backward(gu); err != nil {
				t.Fatal(err)
			}
			moreCheck(t, "gx", xt.Grad().Data(), tc.gx, 1e-9)
			moreCheck(t, "ggrid", gt.Grad().Data(), tc.ggrid, 1e-9)
		})
	}

	t.Run("reflectionModel", func(t *testing.T) {
		// 反射探针：img [0,1,2,3]，torch pin（模型 = 中心平移折叠）。
		img, _ := New([]float64{0, 1, 2, 3}, 1, 1, 1, 4)
		for _, tc := range []struct {
			x    float64
			want float64
		}{
			{-3, 3}, {-1, 0}, {-0.5, 0.75}, {0, 1.5}, {0.5, 2.25}, {0.75, 2.625},
			{1, 3}, {1.2, 2.7}, {2, 1.5}, {3, 0},
		} {
			g, _ := New([]float64{tc.x, 0}, 1, 1, 1, 2)
			y, err := GridSample(img, g, "reflection", true)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(y.Data()[0]-tc.want) > 1e-9 {
				t.Fatalf("refl(%v)=%v want %v", tc.x, y.Data()[0], tc.want)
			}
		}
	})

	t.Run("errorPaths", func(t *testing.T) {
		x4, _ := New(make([]float64, 12), 1, 2, 2, 3)
		g4, _ := New(make([]float64, 8), 1, 2, 2, 2)
		if _, err := GridSample(x4, g4, "bogus", true); err == nil {
			t.Fatal("bad padding mode should error")
		}
		g8, _ := New(make([]float64, 16), 2, 2, 2, 2)
		if _, err := GridSample(x4, g8, "zeros", true); err == nil {
			t.Fatal("batch mismatch should error")
		}
	})

	t.Run("dualForm", func(t *testing.T) {
		x4, _ := New(x, 1, 2, 2, 3)
		g4, _ := New(grid, 1, 2, 2, 2)
		yf, err := GridSample(x4, g4, "zeros", true)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := x4.GridSample(g4, "zeros", true)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})

	t.Run("finiteDifference", func(t *testing.T) {
		// 内部网格点上双向 FD（输入与网格都有梯度）。
		runFDAll(t, "grid_sample", []*Tensor[float64]{
			moreF64(t, x, 1, 2, 2, 3),
			moreF64(t, []float64{-0.5, 0.5, 0.5, -0.5, 0.4, -0.6, -0.8, 0.7}, 1, 2, 2, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return GridSample(ls[0], ls[1], "zeros", true)
		})
	})
}

// TestFoldIm2col: torch pins for Fold (col2im, overlapping windows sum),
// Im2col, round-trip, gradients, and error paths.
func TestFoldIm2col(t *testing.T) {
	t.Run("foldTorchPinned", func(t *testing.T) {
		inp, _ := New(func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 1, 8, 9)
		y, err := Fold(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{
			0, 10, 12, 11, 21, 62, 66, 43, 27, 74, 78, 49, 24, 58, 60, 35,
			36, 82, 84, 47, 93, 206, 210, 115, 99, 218, 222, 121, 60, 130, 132, 71}
		moreCheck(t, "fold", y.Data(), want, 1e-9)
		if !slices.Equal(y.Shape(), []int{1, 2, 4, 4}) {
			t.Fatalf("shape %v", y.Shape())
		}
	})

	t.Run("foldStridePaddingDilation", func(t *testing.T) {
		inp, _ := New(func() []float64 {
			d := make([]float64, 144)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 2, 6, 12)
		y, err := Fold(inp, []int{6, 7}, []int{2, 3}, []int{2, 2}, []int{1, 1}, []int{2, 1})
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{
			0, 0, 0, 0, 0, 0, 0, 64, 130, 66, 134, 68, 138, 70,
			0, 0, 0, 0, 0, 0, 0, 72, 146, 74, 150, 76, 154, 78,
			0, 0, 0, 0, 0, 0, 0, 56, 113, 57, 115, 58, 117, 59,
			0, 0, 0, 0, 0, 0, 0, 208, 418, 210, 422, 212, 426, 214,
			0, 0, 0, 0, 0, 0, 0, 216, 434, 218, 438, 220, 442, 222,
			0, 0, 0, 0, 0, 0, 0, 128, 257, 129, 259, 130, 261, 131}
		moreCheck(t, "fold3", y.Data(), want, 1e-9)
	})

	t.Run("foldGradSum", func(t *testing.T) {
		// 重叠窗口求和语义的反向：uniform 上游 → 每个 block 权重 1（torch pin）。
		inp := moreF64(t, func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 1, 8, 9)
		y, err := Fold(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		ones, _ := New(func() []float64 {
			d := make([]float64, 32)
			for i := range d {
				d[i] = 1
			}
			return d
		}(), 1, 2, 4, 4)
		if err := y.Backward(ones); err != nil {
			t.Fatal(err)
		}
		g := inp.Grad().Data()
		for i := range g {
			if g[i] != 1 {
				t.Fatalf("fold grad[%d]=%v want 1 (sum semantics)", i, g[i])
			}
		}
	})

	t.Run("im2colTorchPinned", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
		u, err := Im2col(x, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "im2col", u.Data(), []float64{
			1, 2, 3, 5, 6, 7, 9, 10, 11, 2, 3, 4, 6, 7, 8, 10, 11, 12,
			5, 6, 7, 9, 10, 11, 13, 14, 15, 6, 7, 8, 10, 11, 12, 14, 15, 16}, 1e-12)
	})

	t.Run("im2colGradTorchPinned", func(t *testing.T) {
		x := moreF64(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
		u, err := Im2col(x, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		ones, _ := New(func() []float64 {
			d := make([]float64, 36)
			for i := range d {
				d[i] = 1
			}
			return d
		}(), 1, 4, 9)
		if err := u.Backward(ones); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "im2col gx", x.Grad().Data(), []float64{
			1, 2, 2, 1, 2, 4, 4, 2, 2, 4, 4, 2, 1, 2, 2, 1}, 1e-12)
	})

	t.Run("foldIm2colRoundTrip", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
		u, err := Im2col(x, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		f, err := Fold(u, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		// 4×4 图 2×2 kernel stride 1：内部 2×2 重叠求和，torch col2im 语义。
		moreCheck(t, "roundtrip", f.Data(), []float64{
			1, 4, 6, 4, 10, 24, 28, 16, 18, 40, 44, 24, 13, 28, 30, 16}, 1e-12)
	})

	t.Run("col2imAlias", func(t *testing.T) {
		inp, _ := New(func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 1, 8, 9)
		yf, err := Fold(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		yc, err := Col2im(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil || !slices.Equal(yf.Data(), yc.Data()) {
			t.Fatalf("col2im alias mismatch err=%v", err)
		}
		ym, err := inp.Col2im([]int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("col2im method mismatch err=%v", err)
		}
		if _, err := inp.Im2col(nil, nil, nil, nil); err == nil {
			t.Fatal("im2col expects 4-D input")
		}
	})

	t.Run("foldErrorPaths", func(t *testing.T) {
		badL, _ := New(make([]float64, 56), 1, 8, 7)
		if _, err := Fold(badL, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1}); err == nil {
			t.Fatal("L mismatch should error")
		}
		badC, _ := New(make([]float64, 63), 1, 7, 9)
		if _, err := Fold(badC, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1}); err == nil {
			t.Fatal("C divisibility should error")
		}
	})

	t.Run("foldFD", func(t *testing.T) {
		runFD(t, "fold", []*Tensor[float64]{moreF64(t, func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i) * 0.25
			}
			return d
		}(), 1, 8, 9)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Fold(ls[0], []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		})
	})

	t.Run("dualFormFold", func(t *testing.T) {
		inp, _ := New(func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 1, 8, 9)
		yf, err := Fold(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		ym, err := inp.Fold([]int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}
