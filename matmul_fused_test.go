package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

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

// --- Kron ---
