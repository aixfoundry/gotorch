package gotorch

// linalg_ldl.go：LDLᵀ 分解族（torch.linalg.ldl_factor / ldl_ldl_solve，
// LAPACK dsytrf 1x1 主元布局）。spd 输入：D 对角（torch LD 打包的对角）+
// 严格下三角放 L 乘子（torch pin 逐位复现，见 linalg_test.go）。不定阵
// torch 走 Bunch–Kaufman 2x2 主元（piv 负值，探针钉死）——本实现对不定阵
// 报错（shortcut：2x2 块 pivoting 未实现，报告注明）。无 backward（LU 族
// 同判：导数公式 deferred）。

import (
	"fmt"
)

// ldlKernel factors symmetric m (n x n row-major, reads only; the lower
// triangle is mirrored in) as L·D·Lᵀ (unit-lower L, diagonal D). Returns
// the torch-style packed LD (D on the diagonal, L strictly below), info.
func ldlKernel(m []float64, n int) (ld []float64, info int) {
	a := append([]float64(nil), m...)
	// 对称化（torch 读 UPLO='L'）。
	for i := range n {
		for j := i + 1; j < n; j++ {
			a[i*n+j] = a[j*n+i]
		}
	}
	ld = make([]float64, n*n)
	for k := range n {
		d := a[k*n+k]
		ld[k*n+k] = d
		if d == 0 {
			if info == 0 {
				info = k + 1
			}
			continue
		}
		for i := k + 1; i < n; i++ {
			ld[i*n+k] = a[i*n+k] / d
		}
		for i := k + 1; i < n; i++ {
			for j := k + 1; j <= i; j++ {
				// Schur 更新：a -= d·l_i·l_j（乘子×D 对角）。
				a[i*n+j] -= d * ld[i*n+k] * ld[j*n+k]
			}
		}
	}
	return ld, info
}

// ldlIsIndefinite reports whether the symmetric matrix (reads the diagonal)
// has negative entries — proxy for "torch would produce negative pivots"
// (its Bunch–Kaufman pivoting). D>0 ∀k is exactly positive semidefinite for
// the no-pivot path.
func ldlIsIndefinite(m []float64, n int) bool {
	for i := range n {
		d := m[i*n+i]
		if d < 0 {
			return true
		}
	}
	return false
}

// LdlFactor computes the LDLᵀ factorization (aten::linalg_ldl_factor):
// returns (LD, pivots). shortcut: indefinite input errors (torch uses
// Bunch–Kaufman with negative piv entries; reported). piv is 1-based
// sequential (all-positive for SPD input, matching the torch SPD pin).
func (t *Tensor[T]) LdlFactor() (*Tensor[T], *Tensor[int64], error) {
	const op = "ldl_factor"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, err
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	all := make([]float64, 0, batch*n*n)
	pivs := make([]int64, 0, batch*n)
	for b := range batch {
		m := matToF64(t, bases[b], n, n)
		if ldlIsIndefinite(m, n) {
			return nil, nil, fmt.Errorf("%w: ldl_factor: indefinite matrix (Bunch–Kaufman 2x2 pivoting unsupported)", ErrShapeMismatch)
		}
		ld, info := ldlKernel(m, n)
		if info != 0 {
			return nil, nil, fmt.Errorf("%w: ldl_factor: zero pivot at %d", ErrShapeMismatch, info)
		}
		all = append(all, ld...)
		for k := range n {
			pivs = append(pivs, int64(k+1))
		}
	}
	out, err := f64ToMat[T](all, shape, n, n)
	if err != nil {
		return nil, nil, err
	}
	pivT, err := tensorFrom(pivs, []int{len(pivs)})
	if err != nil {
		return nil, nil, err
	}
	return out, pivT, nil
}

// LdlFactorEx is the check_errors=False LDLᵀ factorization
// (aten::linalg_ldl_factor_ex): returns (LD, piv, info); zero pivot →
// info=k+1（LdlFactor 同况报错）；不定阵仍报错（Bunch–Kaufman 未实现，
// LdlFactor 同款 shortcut，报告注明）。
func (t *Tensor[T]) LdlFactorEx() (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	return ldlFactorExImpl(t)
}

// LdlFactorEx is the function form of (*Tensor[T]).LdlFactorEx.
func LdlFactorEx[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	return t.LdlFactorEx()
}

// LdlSolve solves A·X = B given packed LD + piv (aten::linalg_ldl_solve):
// L y = B, D z = y, Lᵀ x = z. Composition-free float64 kernel; no backward
// (LU-family stance).
func (ld *Tensor[T]) LdlSolve(b, piv *Tensor[T]) (*Tensor[T], error) {
	const op = "ldl_solve"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	n, _, batch, err := lastMatDims(ld, op, true)
	if err != nil {
		return nil, err
	}
	bn := len(b.Impl.Sizes)
	if bn < 2 || b.Impl.Sizes[bn-2] != n {
		return nil, fmt.Errorf("%w: ldl_solve B %v against LD %v", ErrShapeMismatch, b.Impl.Sizes, ld.Impl.Sizes)
	}
	cols := b.Impl.Sizes[bn-1]
	bBases := matBases(b, batch)
	ldBases := matBases(ld, batch)
	sr := b.Impl.Strides[bn-2]
	sc := b.Impl.Strides[bn-1]
	outData := make([]T, batch*n*cols)
	for bi := range batch {
		lu := matToF64(ld, ldBases[bi], n, n)
		x := make([]float64, n*cols)
		base := bBases[bi]
		for r := range n {
			for c := range cols {
				x[r*cols+c] = asFloat64(b.Impl.Data[base+r*sr+c*sc])
			}
		}
		// L y = b（unit lower）。
		for i := range n {
			for c := range cols {
				s := x[i*cols+c]
				for j := range i {
					if lu[i*n+j] != 0 {
						s -= lu[i*n+j] * x[j*cols+c]
					}
				}
				x[i*cols+c] = s
			}
		}
		// D z = y。
		for i := range n {
			d := lu[i*n+i]
			for c := range cols {
				x[i*cols+c] /= d
			}
		}
		// Lᵀ x = z。
		for i := n - 1; i >= 0; i-- {
			for c := range cols {
				s := x[i*cols+c]
				for j := i + 1; j < n; j++ {
					if lu[j*n+i] != 0 {
						s -= lu[j*n+i] * x[j*cols+c]
					}
				}
				x[i*cols+c] = s
			}
		}
		for i, v := range x {
			outData[bi*n*cols+i] = fromFloat64[T](v)
		}
	}
	return tensorFrom(outData, b.Impl.Sizes)
}
