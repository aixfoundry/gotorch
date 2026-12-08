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
	// 隐式输出 torch 语义（torch 2.12.1 einsum('ba', x(3,4)) → shape (4,3)，
	// 即默认输出 = 出现一次的字母按字母序）：b=4 在前。
	t.Run("implicit ba (sorted)", func(t *testing.T) {
		x := f64T(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		out, err := Einsum("ba", []*Tensor[float64]{x})
		if err != nil {
			t.Fatal(err)
		}
		// torch: shape (3,2), x 转置 [0,3,1,4,2,5]
		if !slices.Equal(out.Shape(), []int{3, 2}) || !approxF(out.Data(), []float64{0, 3, 1, 4, 2, 5}, 0) {
			t.Fatalf("einsum implicit ba %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("ellipsis batch broadcast ...ij,...jk->...ik", func(t *testing.T) {
		// torch 2.12.1: x1 (2,2,3) '...ij', x2 (1,3,2) '...jk' → (2,2,2)
		// values [10,13,28,40,46,67,64,94]
		x1 := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 2, 3)
		x2 := f64T(t, []float64{0, 1, 2, 3, 4, 5}, 1, 3, 2)
		out, err := Einsum("...ij,...jk->...ik", []*Tensor[float64]{x1, x2})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2, 2}) ||
			!approxF(out.Data(), []float64{10, 13, 28, 40, 46, 67, 64, 94}, 1e-9) {
			t.Fatalf("einsum ell bmm %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("ellipsis one-sided ...ij,i->...j", func(t *testing.T) {
		// y (2,3,4) '...ij' ell=(2,), x (3,) 'i' → (2,4)：右侧对齐广播
		y := f64T(t, []float64{
			0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
			12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
		}, 2, 3, 4)
		x := f64T(t, []float64{1, 1, 1}, 3)
		out, err := Einsum("...ij,i->...j", []*Tensor[float64]{y, x})
		if err != nil {
			t.Fatal(err)
		}
		// o[b,j] = Σ_i y[b,i,j] = y 每列求和
		want := []float64{12, 15, 18, 21, 48, 51, 54, 57}
		if !slices.Equal(out.Shape(), []int{2, 4}) || !approxF(out.Data(), want, 0) {
			t.Fatalf("einsum one-sided ell %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("ellipsis summed in output ...ij,...jk->ik", func(t *testing.T) {
		// torch 2.12.1: 输出无省略号 → 省略号维求和（广播后）
		x1 := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 2, 3)
		x2 := f64T(t, []float64{0, 1, 2, 3, 4, 5}, 1, 3, 2)
		out, err := Einsum("...ij,...jk->ik", []*Tensor[float64]{x1, x2})
		if err != nil {
			t.Fatal(err)
		}
		// torch: [56, 80, 92, 134]
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{56, 80, 92, 134}, 1e-9) {
			t.Fatalf("einsum ell summed %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("ellipsis transposed output ...ij->ji...", func(t *testing.T) {
		w := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
			12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}, 2, 3, 4)
		out, err := Einsum("...ij->ji...", []*Tensor[float64]{w})
		if err != nil {
			t.Fatal(err)
		}
		// torch: shape (4,3,2)；out[k,j,b] = w[b,j,k]
		want := []float64{
			0, 12, 4, 16, 8, 20,
			1, 13, 5, 17, 9, 21,
			2, 14, 6, 18, 10, 22,
			3, 15, 7, 19, 11, 23,
		}
		if !slices.Equal(out.Shape(), []int{4, 3, 2}) || !approxF(out.Data(), want, 0) {
			t.Fatalf("einsum ell transpose %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("three operands ij,jk,kl->il", func(t *testing.T) {
		// m = [[1,2],[3,4]]: m³ = [[37,54],[81,118]]（torch 2.12.1 同值；
		// 手算 m²=[[7,10],[15,22]]，m³=m²·m）
		m := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
		out, err := Einsum("ij,jk,kl->il", []*Tensor[float64]{m, m, m})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{37, 54, 81, 118}, 1e-9) {
			t.Fatalf("einsum 3op %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("three operands with trailing reduction bi,ij,j->b", func(t *testing.T) {
		// 中间字母 i 保留给第 3 操作数：逐对策略须在前两步 keep住 i。
		x := f64T(t, []float64{1, 2, 3, 4}, 2, 2) // x[b,i]
		w := f64T(t, []float64{1, 0, 0, 1}, 2, 2) // w[i,j] = I
		v := f64T(t, []float64{1, 1}, 2)          // v[j]
		out, err := Einsum("bi,ij,j->b", []*Tensor[float64]{x, w, v})
		if err != nil {
			t.Fatal(err)
		}
		// Σ_j Σ_i x[b,i]·I[i,j]·v[j] = x·[1,1] = [3, 7]
		if !slices.Equal(out.Shape(), []int{2}) || !approxF(out.Data(), []float64{3, 7}, 1e-9) {
			t.Fatalf("einsum 3op chain %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("implicit 3 operands ij,jk,kl", func(t *testing.T) {
		// torch: 重复字母 j,k 隐式收缩，输出 [i,l]（排序）= m³
		m := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
		out, err := Einsum("ij,jk,kl", []*Tensor[float64]{m, m, m})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{37, 54, 81, 118}, 1e-9) {
			t.Fatalf("einsum implicit 3op %v %v", out.Shape(), out.Data())
		}
	})
}

// TestEinsumErrors covers the documented restrictions.
func TestEinsumErrors(t *testing.T) {
	a := f64T(t, make([]float64, 4), 2, 2)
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
	if _, err := Einsum("i..j,jk->ik", []*Tensor[float64]{a, a}); err == nil {
		t.Fatal("single dot must error (only '...')")
	}
	if _, err := Einsum("...ij,...jk->...ik", []*Tensor[float64]{f64T(t, make([]float64, 12), 2, 2, 3), f64T(t, make([]float64, 100), 5, 4, 5)}); err == nil {
		t.Fatal("ellipsis broadcast conflict must error")
	}
	if _, err := Einsum("...ij,...jk->ikl", []*Tensor[float64]{a, a}); err == nil {
		t.Fatal("unknown output letter must error")
	}
	if _, err := Einsum("...a...b", []*Tensor[float64]{f64T(t, make([]float64, 24), 2, 3, 4)}); err == nil {
		t.Fatal("repeated ellipsis in one operand must error")
	}
	if _, err := Einsum("ij,jk,kl->il", []*Tensor[float64]{a, a}); err == nil {
		t.Fatal("operand count must match commas")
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
	t.Run("ellipsisBroadcast", func(t *testing.T) {
		// "...ij,...jk->...ik"：第二操作数省略号秩 1 广播到 2。
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 1.2, 0.9, -0.7, 0.5, 1.1}, 2, 2, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 1, 3, 2)
		runFDAll(t, "einsumEllBMM", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("...ij,...jk->...ik", ls)
		})
	})
	t.Run("ellipsisSingle", func(t *testing.T) {
		// "...ij->ji..."：单操作数 + 省略号转置输出（Sum/Permute 路径）。
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 1.2, 0.9, -0.7, 0.5, 1.1}, 2, 2, 3)
		runFDAll(t, "einsumEllT", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("...ij->ji...", ls)
		})
	})
	t.Run("threeOperands", func(t *testing.T) {
		// "ij,jk,kl->il"：中间字母 j/k 逐步收缩。
		m := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		runFDAll(t, "einsum3op", []*Tensor[float64]{m}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("ij,jk,kl->il", []*Tensor[float64]{ls[0], ls[0], ls[0]})
		})
	})
	t.Run("threeOperandsDistinct", func(t *testing.T) {
		// "bi,ij,j->b"：i 保留给第三操作数（中间步 keep 集合含未来字母）。
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		w := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3}, 2, 2)
		v := fdLeafT([]float64{0.5, -0.6}, 2)
		runFDAll(t, "einsum3opChain", []*Tensor[float64]{x, w, v}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Einsum("bi,ij,j->b", ls)
		})
	})
}
