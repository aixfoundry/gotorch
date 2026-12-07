package gotorch

import (
	"slices"
	"testing"
)

// f64T builds a plain float64 tensor.
func f64T(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestEinsumForward hand-computed values for every path of the support
// matrix: 2-op contraction (mm), batched contraction (bmm), single-operand
// permutation, matrix×vector, single-operand reduction, outer product, and
// the elementwise-product degenerate contraction.
func TestEinsumForward(t *testing.T) {
	t.Run("ij,jk->ik (mm)", func(t *testing.T) {
		a := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
		b := f64T(t, []float64{5, 6, 7, 8}, 2, 2)
		out, err := Einsum("ij,jk->ik", []*Tensor[float64]{a, b})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{19, 22, 43, 50}, 1e-9) {
			t.Fatalf("einsum mm %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("bij,bjk->bik (bmm)", func(t *testing.T) {
		a := f64T(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
		b := f64T(t, []float64{1, 0, 0, 1, 2, 0, 0, 2}, 2, 2, 2)
		out, err := Einsum("bij,bjk->bik", []*Tensor[float64]{a, b})
		if err != nil {
			t.Fatal(err)
		}
		// batch0: a0·I = a0；batch1: [[5,6],[7,8]]·diag(2) = [[10,12],[14,16]]
		if !slices.Equal(out.Shape(), []int{2, 2, 2}) || !approxF(out.Data(), []float64{1, 2, 3, 4, 10, 12, 14, 16}, 1e-9) {
			t.Fatalf("einsum bmm %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("bij->bji (transpose)", func(t *testing.T) {
		a := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
		out, err := Einsum("bij->bji", []*Tensor[float64]{a})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{1, 3, 2}) || !approxF(out.Data(), []float64{1, 4, 2, 5, 3, 6}, 0) {
			t.Fatalf("einsum transpose %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("bi,i->b (matvec)", func(t *testing.T) {
		a := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
		b := f64T(t, []float64{1, 1, 1}, 3)
		out, err := Einsum("bi,i->b", []*Tensor[float64]{a, b})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2}) || !approxF(out.Data(), []float64{6, 15}, 1e-9) {
			t.Fatalf("einsum matvec %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("bi->b (sum)", func(t *testing.T) {
		a := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
		out, err := Einsum("bi->b", []*Tensor[float64]{a})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2}) || !approxF(out.Data(), []float64{3, 7}, 0) {
			t.Fatalf("einsum sum %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("i,j->ij (outer)", func(t *testing.T) {
		a := f64T(t, []float64{1, 2}, 2)
		b := f64T(t, []float64{3, 4}, 2)
		out, err := Einsum("i,j->ij", []*Tensor[float64]{a, b})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{3, 4, 6, 8}, 0) {
			t.Fatalf("einsum outer %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("ij,ij->ij (elementwise)", func(t *testing.T) {
		a := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
		out, err := Einsum("ij,ij->ij", []*Tensor[float64]{a, a})
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(out.Data(), []float64{1, 4, 9, 16}, 0) {
			t.Fatalf("einsum elementwise %v", out.Data())
		}
	})
	t.Run("implicit output", func(t *testing.T) {
		a := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
		out, err := Einsum("ji", []*Tensor[float64]{a})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{1, 3, 2, 4}, 0) {
			t.Fatalf("einsum implicit %v %v", out.Shape(), out.Data())
		}
	})
}

// TestEinsumErrors covers the documented restrictions.
func TestEinsumErrors(t *testing.T) {
	a := f64T(t, make([]float64, 4), 2, 2)
	three := []*Tensor[float64]{a, a, a}
	if _, err := Einsum("ij,jk,kl->il", three); err == nil {
		t.Fatal("3 operands must error")
	}
	if _, err := Einsum("ii->i", []*Tensor[float64]{a}); err == nil {
		t.Fatal("repeated letter in one operand must error")
	}
	if _, err := Einsum("ij->i", []*Tensor[float64]{f64T(t, make([]float64, 2), 2)}); err == nil {
		t.Fatal("rank/operand mismatch must error")
	}
	if _, err := Einsum("ij,jk->ik", []*Tensor[float64]{a, f64T(t, make([]float64, 4), 2, 2)}); err != nil {
		t.Fatalf("matching shapes must pass: %v", err)
	}
	bad := f64T(t, make([]float64, 6), 2, 3)
	if _, err := Einsum("ij,jk->ik", []*Tensor[float64]{bad, a}); err == nil {
		t.Fatal("contracted-letter size conflict must error")
	}
	if _, err := Einsum[float64]("ij->ij", nil); err == nil {
		t.Fatal("empty operand list must error")
	}
}

// TestFDEinsum finite-difference checks every einsum path (f64, 1e-5).
func TestFDEinsum(t *testing.T) {
	t.Run("mm", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3}, 2, 2)
		runFDAll(t, "einsumMM", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("ij,jk->ik", ls)
		})
	})
	t.Run("bmm", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7}, 2, 2, 2)
		b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5, -0.6, 1.1}, 2, 2, 2)
		runFDAll(t, "einsumBMM", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("bij,bjk->bik", ls)
		})
	})
	t.Run("transpose", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		runFDAll(t, "einsumT", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("ij->ji", ls)
		})
	})
	t.Run("matvec", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		b := fdLeafT([]float64{0.7, -0.4, 0.9}, 3)
		runFDAll(t, "einsumMatVec", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("bi,i->b", ls)
		})
	})
	t.Run("sumDim", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		runFDAll(t, "einsumSum", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("bi->b", ls)
		})
	})
	t.Run("outer", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1}, 2)
		b := fdLeafT([]float64{0.7, 0.4}, 2)
		runFDAll(t, "einsumOuter", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("i,j->ij", ls)
		})
	})
	t.Run("dropLetterBothSides", func(t *testing.T) {
		// "bij,cj->bci"：j 在两侧收缩，b/c 自由——混合 batch/free 桶路径。
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 2, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9}, 1, 3)
		runFDAll(t, "einsumBCI", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("bij,cj->bci", ls)
		})
	})
}
