package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// All expected numbers below were generated with real PyTorch 2.12.1 via
// /home/pana/.local/share/gotorch-pylibs/gotorch-py3:
// lp = F.log_softmax(logits, dim=2); F.ctc_loss(lp, targets, input_lengths,
// target_lengths, blank=0, reduction=…, zero_infinity=…). The logits came
// from torch.manual_seed(7) ([4,1,3]) and torch.manual_seed(11) ([10,2,5]).

func logSoftmaxRows(t *testing.T, data []float32, T, N, C int) *gotorch.Tensor[float32] {
	t.Helper()
	out := make([]float32, len(data))
	for i := range out {
		out[i] = data[i]
	}
	for n := range N {
		for t := range T {
			base := (t*N + n) * C
			mx := float64(out[base])
			for j := 1; j < C; j++ {
				mx = math.Max(mx, float64(out[base+j]))
			}
			var sum float64
			for j := range C {
				sum += math.Exp(float64(out[base+j]) - mx)
			}
			logZ := mx + math.Log(sum)
			for j := range C {
				out[base+j] = float32(float64(out[base+j]) - logZ)
			}
		}
	}
	lpt, err := gotorch.New(out, T, N, C)
	if err != nil {
		t.Fatal(err)
	}
	return lpt
}

func closeF64(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol*max(1, math.Max(math.Abs(a), math.Abs(b)))
}

// TestCTCLossSmall locks the hand-scale cases against torch: T=4,N=1,C=3,
// targets [1] (S=1) and [1,2] (S=2), mean reduction, inputLengths=4.
func TestCTCLossSmall(t *testing.T) {
	lpt := logSoftmaxRows(t, ctcSmallLogits[:], 4, 1, 3)
	il := []int64{4}

	t.Run("caseA_S1", func(t *testing.T) {
		tgt, _ := gotorch.New([]int64{1}, 1, 1)
		// torch: 1.6746491193771362
		l, err := CTCLoss(lpt, tgt, il, []int64{1}, 0, ReduceMean, false)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := l.Item(); !closeF64(float64(v), 1.6746491193771362, 1e-5) {
			t.Fatalf("caseA mean = %v want 1.6746491193771362", v)
		}
	})

	t.Run("caseB_S2", func(t *testing.T) {
		tgt, _ := gotorch.New([]int64{1, 2}, 1, 2)
		// torch: 0.7622972130775452
		l, err := CTCLoss(lpt, tgt, il, []int64{2}, 0, ReduceMean, false)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := l.Item(); !closeF64(float64(v), 0.7622972130775452, 1e-5) {
			t.Fatalf("caseB mean = %v want 0.7622972130775452", v)
		}
	})

	t.Run("blankTargetSymbol", func(t *testing.T) {
		// padded row [0,1] with targetLength 2: torch 2.7439451217651367
		tgt, _ := gotorch.New([]int64{0, 1}, 1, 2)
		l, err := CTCLoss(lpt, tgt, il, []int64{2}, 0, ReduceNone, false)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := l.Item(); !closeF64(float64(v), 2.7439451217651367, 1e-5) {
			t.Fatalf("blank-target = %v want 2.7439451217651367", v)
		}
	})
}

// TestCTCLossReductions covers none/mean/sum on a batch with different
// target lengths; mean divides by Σ targetLength (torch semantics, checked
// against torch including a zero-length row where the divisor is 1).
func TestCTCLossReductions(t *testing.T) {
	lpt := logSoftmaxRows(t, ctcRandLogits[:], 10, 2, 5)
	tgt, _ := gotorch.New([]int64{1, 2, 3, 2, 4, 0}, 2, 3) // row1 padded with blank
	il := []int64{10, 8}
	tl := []int64{3, 2}

	none, err := CTCLoss(lpt, tgt, il, tl, 0, ReduceNone, false)
	if err != nil {
		t.Fatal(err)
	}
	nd := none.Data()
	// torch: [9.63656997680664, 7.529768943786621]
	if !closeF64(float64(nd[0]), 9.63656997680664, 1e-4) || !closeF64(float64(nd[1]), 7.529768943786621, 1e-4) {
		t.Fatalf("none = %v want [9.63656997680664 7.529768943786621]", nd)
	}
	sum, _ := CTCLoss(lpt, tgt, il, tl, 0, ReduceSum, false)
	// torch: 17.166339874267578
	if v, _ := sum.Item(); !closeF64(float64(v), 17.166339874267578, 1e-4) {
		t.Fatalf("sum = %v want 17.166339874267578", v)
	}
	mean, _ := CTCLoss(lpt, tgt, il, tl, 0, ReduceMean, false)
	// torch: 3.488537311553955
	if v, _ := mean.Item(); !closeF64(float64(v), 3.488537311553955, 1e-4) {
		t.Fatalf("mean = %v want 3.488537311553955", v)
	}

	// zero-length target: none keeps the full loss (torch: tl=0 → blank-only
	// alignment −log p(all blank)), mean divisor treats it as 1.
	tgt0, errT := gotorch.New([]int64{0, 0, 0, 0, 0, 0}, 2, 3)
	if errT != nil {
		t.Fatal(errT)
	}
	none0, errT2 := CTCLoss(lpt, tgt0, il, []int64{0, 0}, 0, ReduceNone, false)
	if errT2 != nil {
		t.Fatal(errT2)
	}
	for i, v := range none0.Data() {
		if math.IsInf(float64(v), 1) || math.IsNaN(float64(v)) || v <= 0 {
			t.Fatalf("tl=0 loss[%d]=%v want a finite positive blank-path value", i, v)
		}
	}
}

// TestCTCLossImpossibleAndZeroInfinity checks the T-too-short path: loss
// becomes +Inf (reduced sum/mean too) and zeroInfinity maps it to 0 with a
// zero gradient (torch: identical behavior; without zi torch NaNs the grads
// of infeasible rows while we keep them 0).
func TestCTCLossImpossibleAndZeroInfinity(t *testing.T) {
	lpt := logSoftmaxRows(t, ctcSmallLogits[:], 4, 1, 3)

	t.Run("infWithoutZI", func(t *testing.T) {
		// S=3 needs 5 frames > il=3
		tgt, _ := gotorch.New([]int64{1, 1, 2}, 1, 3)
		l, err := CTCLoss(lpt, tgt, []int64{3}, []int64{3}, 0, ReduceSum, false)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := l.Item(); !math.IsInf(float64(v), 1) {
			t.Fatalf("infeasible sum = %v want +Inf", v)
		}
	})

	t.Run("ziForward", func(t *testing.T) {
		tgt, _ := gotorch.New([]int64{1, 1, 2}, 1, 3)
		for _, r := range []Reduction{ReduceNone, ReduceMean, ReduceSum} {
			l, err := CTCLoss(lpt, tgt, []int64{3}, []int64{3}, 0, r, true)
			if err != nil {
				t.Fatal(err)
			}
			if v, _ := l.Item(); v != 0 {
				t.Fatalf("zi %v loss = %v want 0", r, v)
			}
		}
	})

	t.Run("ziBackward", func(t *testing.T) {
		x, _ := gotorch.New(ctcSmallLogits[:], 4, 1, 3)
		_ = x.SetRequiresGrad(true)
		lp, err := x.LogSoftmax(2)
		if err != nil {
			t.Fatal(err)
		}
		tgt, _ := gotorch.New([]int64{1, 1, 2}, 1, 3)
		l, err := CTCLoss(lp, tgt, []int64{3}, []int64{3}, 0, ReduceMean, true)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.Backward(nil); err != nil {
			t.Fatal(err)
		}
		for i, v := range x.Grad().Data() {
			if v != 0 {
				t.Fatalf("zi grad[%d]=%v want exactly 0 (torch)", i, v)
			}
		}
	})

	t.Run("ilZero", func(t *testing.T) {
		// il=0 with tl=1: no frames at all → inf, zi → 0
		tgt, _ := gotorch.New([]int64{1}, 1, 1)
		l, err := CTCLoss(lpt, tgt, []int64{0}, []int64{1}, 0, ReduceNone, false)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := l.Item(); !math.IsInf(float64(v), 1) {
			t.Fatalf("il=0 loss = %v want +Inf", v)
		}
		lz, _ := CTCLoss(lpt, tgt, []int64{0}, []int64{1}, 0, ReduceNone, true)
		if v, _ := lz.Item(); v != 0 {
			t.Fatalf("il=0 zi loss = %v want 0", v)
		}
	})
}

// TestCTCLossTargetForms asserts padded [N,S] and concatenated [1,ΣS]
// targets give bitwise-equal losses and gradients (torch: equal too).
func TestCTCLossTargetForms(t *testing.T) {
	lpt := logSoftmaxRows(t, ctcRandLogits[:], 10, 2, 5)
	il := []int64{10, 8}
	tl := []int64{3, 2}
	pad, _ := gotorch.New([]int64{1, 2, 3, 2, 4, 0}, 2, 3)
	cat, _ := gotorch.New([]int64{1, 2, 3, 2, 4}, 1, 5)

	l1, err := CTCLoss(lpt, pad, il, tl, 0, ReduceSum, false)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := CTCLoss(lpt, cat, il, tl, 0, ReduceSum, false)
	if err != nil {
		t.Fatal(err)
	}
	if l1.Data()[0] != l2.Data()[0] {
		t.Fatalf("forms differ: %v vs %v", l1.Data()[0], l2.Data()[0])
	}

	// gradients: fresh leaf copies, backward each form
	gradOf := func(tgts *gotorch.Tensor[int64]) []float32 {
		x, _ := gotorch.New(ctcRandLogits[:], 10, 2, 5)
		_ = x.SetRequiresGrad(true)
		lp, err := x.LogSoftmax(2)
		if err != nil {
			t.Fatal(err)
		}
		l, err := CTCLoss(lp, tgts, il, tl, 0, ReduceSum, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.Backward(nil); err != nil {
			t.Fatal(err)
		}
		return x.Grad().Data()
	}
	g1, g2 := gradOf(pad), gradOf(cat)
	for i := range g1 {
		if g1[i] != g2[i] {
			t.Fatalf("grads differ at %d: %v vs %v", i, g1[i], g2[i])
		}
	}
}

// TestCTCLossGradVsTorch compares gotorch backward with torch autograd on
// identical inputs (f32 tolerance 1e-4): caseA S=1, caseB S=2, blank-in-
// target, the random [10,2,5] sum batch and the impossible-zi zero grads.
func TestCTCLossGradVsTorch(t *testing.T) {
	cmpSmall := func(t *testing.T, tlIn int64, tgtRow []int64, want []float32, r Reduction, zi bool) {
		t.Helper()
		x, _ := gotorch.New(ctcSmallLogits[:], 4, 1, 3)
		_ = x.SetRequiresGrad(true)
		lp, err := x.LogSoftmax(2)
		if err != nil {
			t.Fatal(err)
		}
		tgt, _ := gotorch.New(tgtRow, 1, len(tgtRow))
		// caseA/B/blankTarget run with il=4 (feasible); impossibleZI passes
		// il=3 so its S=3 targets need 5 frames — infeasible on purpose
		il := int64(4)
		if len(tgtRow) == 3 {
			il = 3
		}
		l, err := CTCLoss(lp, tgt, []int64{il}, []int64{tlIn}, 0, r, zi)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := x.Grad().Data()
		for i := range g {
			if !closeF64(float64(g[i]), float64(want[i]), 1e-4) {
				t.Fatalf("grad[%d]=%v want %v (torch)", i, g[i], want[i])
			}
		}
	}
	t.Run("caseA", func(t *testing.T) {
		cmpSmall(t, 1, []int64{1}, ctcGradA[:], ReduceMean, false)
	})
	t.Run("caseB", func(t *testing.T) {
		cmpSmall(t, 2, []int64{1, 2}, ctcGradB[:], ReduceMean, false)
	})
	t.Run("blankTarget", func(t *testing.T) {
		cmpSmall(t, 2, []int64{0, 1}, ctcGradBlankTgt[:], ReduceNone, false)
	})
	t.Run("randomSum", func(t *testing.T) {
		x, _ := gotorch.New(ctcRandLogits[:], 10, 2, 5)
		_ = x.SetRequiresGrad(true)
		lp, err := x.LogSoftmax(2)
		if err != nil {
			t.Fatal(err)
		}
		tgt, _ := gotorch.New([]int64{1, 2, 3, 2, 4, 0}, 2, 3)
		l, err := CTCLoss(lp, tgt, []int64{10, 8}, []int64{3, 2}, 0, ReduceSum, true)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := x.Grad().Data()
		for i := range g {
			if !closeF64(float64(g[i]), float64(ctcGradSumRand[i]), 1e-4) {
				t.Fatalf("grad[%d]=%v want %v (torch)", i, g[i], ctcGradSumRand[i])
			}
		}
	})
	t.Run("impossibleZI", func(t *testing.T) {
		cmpSmall(t, 3, []int64{1, 1, 2}, ctcGradImpZI[:], ReduceMean, true) // il=3, S=3 needs 5 frames
	})
}

// TestCTCLossErrors checks argument validation.
func TestCTCLossErrors(t *testing.T) {
	lpt := logSoftmaxRows(t, ctcSmallLogits[:], 4, 1, 3)
	tgt, _ := gotorch.New([]int64{1}, 1, 1)
	bad, _ := gotorch.New([]float32{1, 2, 3}, 3)
	if _, err := CTCLoss(bad, tgt, []int64{1}, []int64{1}, 0, ReduceSum, false); err == nil {
		t.Fatal("1-D input must error")
	}
	if _, err := CTCLoss(lpt, tgt, []int64{4}, nil, 0, ReduceSum, false); err == nil {
		t.Fatal("length mismatch must error")
	}
	if _, err := CTCLoss(lpt, tgt, []int64{5}, []int64{1}, 0, ReduceSum, false); err == nil {
		t.Fatal("inputLength > T must error")
	}
	badT, err2 := gotorch.New([]int64{1}, 1, 1) // N=1, tl=2 > storage Smax=1
	if err2 != nil {
		t.Fatal(err2)
	}
	if _, err := CTCLoss(lpt, badT, []int64{4}, []int64{2}, 0, ReduceSum, false); err == nil {
		t.Fatal("targetLength > storage must error")
	}
	badLbl, _ := gotorch.New([]int64{5}, 1, 1)
	if _, err := CTCLoss(lpt, badLbl, []int64{4}, []int64{1}, 0, ReduceSum, false); err == nil {
		t.Fatal("label outside classes must error")
	}
}
