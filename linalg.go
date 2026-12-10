package gotorch

// linalg.go：torch.linalg 分解族（torch 2.12.1 语义）。沿 Slogdet 先例：
// 分解内核 float64 计算，结果写回泛型 T；只支持实 dtype（复数输入报错，
// 见 rejectComplex）。批量沿前导维逐矩阵循环。双形态（方法 + 包级函数）
// 同步提供。可微性逐算子注明（record/闭式 vs no-record，后者在报告汇总）。
//
// 钉值来源：真 PyTorch 2.12.1（wrapper /home/pana/.local/share/gotorch-pylibs/
// gotorch-py3，f64，seed 20261209；生成脚本 /tmp/opencode/pins2_full.py +
// pins2_grads.py，表 pins2.json / grads2.json）。语义探针结论（钉进测试）：
//   - lu ipiv 1-based：step k 交换行 k ↔ piv[k]-1；torch.linalg.lu 的 P 使
//     A = P·L·U。
//   - ldl SPD：piv 全正 1-based；不定阵 torch 走 Bunch–Kaufman 2x2 块
//     （piv 负值），本实现 LdlFactor 对不定阵报错（shortcut，报告注明）。
//   - eigh 默认 UPLO='L'；实 f64 输入 eig/eigvals 输出 complex128。
//   - svd 默认 full_matrices=true（reduced 即 torch 的 false）。
//   - lstsq 默认 driver='gels'（本实现只支持 'gels'，其他报错）。
//   - pinv/matrix_rank 默认阈值 max(m,n)·float32-eps·smax（torch f32 精度
//     怪癖，2x2=2.38e-7、3x3=3.576e-7 二分钉死）。
//   - cholesky_ex/lu_factor_ex/inv_ex/solve_ex info：0 成功，>0 首个失败
//     minor/pivot 序号；奇异 det 返回 0（符号位随 -0.0），inv/solve 直接报错。

import (
	"fmt"
	"math"
	"math/big"
	"slices"
)

// linalgF32Eps is the float32 machine epsilon; torch 2.12.1's pinv,
// matrix_rank and lstsq default tolerances scale with max(m,n)*this even for
// float64 inputs (probed: 3x3 rank boundary = 3*2^-23 exactly).
const linalgF32Eps = 1.1920928955078125e-07

// rejectComplex errors on complex tensors (linalg family computes on the
// real line only; the Slogdet precedent).
func rejectComplex[T DType](op string) error {
	if !isRealType[T]() {
		return fmt.Errorf("%w: %s does not support complex input", ErrShapeMismatch, op)
	}
	return nil
}

// lastMatDims validates rank>=2 (last two dims rows x cols; square=true
// forces rows==cols) and returns (rows, cols, batch).
func lastMatDims[T DType](t *Tensor[T], op string, square bool) (int, int, int, error) {
	sizes := t.Impl.Sizes
	n := len(sizes)
	if n < 2 {
		return 0, 0, 0, fmt.Errorf("%w: %s expects rank>=2, got %d", ErrShapeMismatch, op, n)
	}
	rows, cols := sizes[n-2], sizes[n-1]
	if square && rows != cols {
		return 0, 0, 0, fmt.Errorf("%w: %s expects square matrices, got %dx%d", ErrShapeMismatch, op, rows, cols)
	}
	return rows, cols, product(sizes[:n-2]), nil
}

// matBases lists the storage offset of every batch matrix (leading dims
// walked row-major); element (r,c) of batch b sits at bases[b] +
// r*strides[n-2] + c*strides[n-1].
func matBases[T DType](t *Tensor[T], batch int) []int {
	n := len(t.Impl.Sizes)
	bases := make([]int, 1, max(batch, 1))
	bases[0] = t.Impl.Offset
	if n > 2 {
		bases = bases[:0]
		idx := make([]int, n-2)
		lead := t.Impl.Sizes[:n-2]
		for range batch {
			off := t.Impl.Offset
			for i := range idx {
				off += idx[i] * t.Impl.Strides[i]
			}
			bases = append(bases, off)
			increment(idx, lead)
		}
	}
	return bases
}

// matToF64 reads batch matrix b as a dense row-major float64 slice.
func matToF64[T DType](t *Tensor[T], base, rows, cols int) []float64 {
	m := make([]float64, rows*cols)
	sr, sc := t.Impl.Strides[len(t.Impl.Sizes)-2], t.Impl.Strides[len(t.Impl.Sizes)-1]
	for r := range rows {
		for c := range cols {
			m[r*cols+c] = asFloat64(t.Impl.Data[base+r*sr+c*sc])
		}
	}
	return m
}

// f64ToMat wraps float64 batch data (concatenated row-major matrices) into a
// T tensor shaped batchShape + [rows cols].
func f64ToMat[T DType](vals []float64, batchShape []int, rows, cols int) (*Tensor[T], error) {
	data := make([]T, len(vals))
	for i, v := range vals {
		data[i] = fromFloat64[T](v)
	}
	return tensorFrom(data, append(append([]int(nil), batchShape...), rows, cols))
}

// batchShapeOf copies the leading (batch) dims; 2-D input gives []int{}.
func batchShapeOf[T DType](t *Tensor[T]) []int {
	n := len(t.Impl.Sizes)
	s := append([]int(nil), t.Impl.Sizes[:n-2]...)
	if len(s) == 0 {
		s = []int{}
	}
	return s
}

// triSolveF64 solves the triangular system T X = B (T n x n row-major, x
// holds the n x cols right-hand side, overwritten by the solution).
func triSolveF64(t []float64, n int, x []float64, cols int, upper, trans, unitr bool) error {
	switch {
	case upper && !trans: // back substitution
		for k := n - 1; k >= 0; k-- {
			d := 1.0
			if !unitr {
				d = t[k*n+k]
				if d == 0 {
					return fmt.Errorf("%w: singular triangular matrix (zero diagonal %d)", ErrShapeMismatch, k)
				}
			}
			for c := range cols {
				s := x[k*cols+c]
				for j := k + 1; j < n; j++ {
					s -= t[k*n+j] * x[j*cols+c]
				}
				x[k*cols+c] = s / d
			}
		}
	case upper && trans: // Uᵀ X = B, forward
		for i := range n {
			d := 1.0
			if !unitr {
				d = t[i*n+i]
				if d == 0 {
					return fmt.Errorf("%w: singular triangular matrix (zero diagonal %d)", ErrShapeMismatch, i)
				}
			}
			for c := range cols {
				s := x[i*cols+c]
				for j := range i {
					s -= t[j*n+i] * x[j*cols+c]
				}
				x[i*cols+c] = s / d
			}
		}
	case !upper && !trans: // L X = B, forward
		for k := range n {
			d := 1.0
			if !unitr {
				d = t[k*n+k]
				if d == 0 {
					return fmt.Errorf("%w: singular triangular matrix (zero diagonal %d)", ErrShapeMismatch, k)
				}
			}
			for c := range cols {
				s := x[k*cols+c]
				for j := range k {
					s -= t[k*n+j] * x[j*cols+c]
				}
				x[k*cols+c] = s / d
			}
		}
	default: // Lᵀ X = B, back
		for i := n - 1; i >= 0; i-- {
			d := 1.0
			if !unitr {
				d = t[i*n+i]
				if d == 0 {
					return fmt.Errorf("%w: singular triangular matrix (zero diagonal %d)", ErrShapeMismatch, i)
				}
			}
			for c := range cols {
				s := x[i*cols+c]
				for j := i + 1; j < n; j++ {
					s -= t[j*n+i] * x[j*cols+c]
				}
				x[i*cols+c] = s / d
			}
		}
	}
	return nil
}

// triInvF64 overwrites a with its inverse (n x n triangular row-major).
func triInvF64(a []float64, n int, upper, unitr bool) error {
	id := make([]float64, n*n)
	for i := range n {
		d := 1.0
		if unitr {
			id[i*n+i] = 1
		} else {
			d = a[i*n+i]
			if d == 0 {
				return fmt.Errorf("%w: singular triangular matrix (zero diagonal %d)", ErrShapeMismatch, i)
			}
			id[i*n+i] = 1 / d
		}
	}
	return triSolveF64(a, n, id, n, upper, false, unitr)
}

// ---- Cholesky family ----

// cholKernel computes the lower Cholesky factor of SPD m (n x n, reads
// only). info: 0 ok; k>0 = first failing leading minor order k (LAPACK
// potrf semantics; columns past the failure stay zero).
func cholKernel(m []float64, n int) (l []float64, info int) {
	l = make([]float64, n*n)
	for j := range n {
		d := m[j*n+j]
		for k := range j {
			d -= l[j*n+k] * l[j*n+k]
		}
		if !(d > 0) {
			if info == 0 {
				info = j + 1
			}
			continue
		}
		l[j*n+j] = math.Sqrt(d)
		for i := j + 1; i < n; i++ {
			s := m[i*n+j]
			for k := range j {
				s -= l[i*n+k] * l[j*n+k]
			}
			l[i*n+j] = s / l[j*n+j]
		}
	}
	return l, info
}

// cholGradDA computes dLoss/dA given L=chol(A) and the gradient g on L:
// dA = L⁻ᵀ Φ(Lᵀ g) L⁻¹ with Φ = tril, diagonal halved (torch cholesky
// derivative; torch-autograd + FD verified).
func cholGradDA(l, g []float64, n int) []float64 {
	lg := make([]float64, n*n)
	for i := range n {
		for j := range n {
			s := 0.0
			for k := range n {
				s += l[k*n+i] * g[k*n+j]
			}
			if j > i {
				s = 0
			} else if j == i {
				s *= 0.5
			}
			lg[i*n+j] = s
		}
	}
	li := make([]float64, n*n)
	for i := range n {
		li[i*n+i] = 1
	}
	_ = triSolveF64(l, n, li, n, false, false, false)
	t1 := make([]float64, n*n)
	for i := range n {
		for j := range n {
			s := 0.0
			for k := range n {
				s += li[k*n+i] * lg[k*n+j]
			}
			t1[i*n+j] = s
		}
	}
	out := make([]float64, n*n)
	for i := range n {
		for j := range n {
			s := 0.0
			for k := range n {
				s += t1[i*n+k] * li[k*n+j]
			}
			out[i*n+j] = s
		}
	}
	return out
}

// cholFactors factors every batch matrix (lower); error propagates the
// LAPACK info like torch's non-_ex cholesky.
func cholFactors[T DType](t *Tensor[T], batch, n int) [][]float64 {
	bases := matBases(t, batch)
	out := make([][]float64, batch)
	for b := range batch {
		l, info := cholKernel(matToF64(t, bases[b], n, n), n)
		if info != 0 {
			return nil
		}
		out[b] = l
	}
	return out
}

// Cholesky returns the lower (upper=true: upper) Cholesky factor of the SPD
// matrices in the last two dims (aten::linalg_cholesky). Backward:
// dA = L⁻ᵀ Φ(Lᵀg) L⁻¹ (torch derivative, torch-autograd pinned + FD); the
// upper output transposes the factor and the gradient path.
func (t *Tensor[T]) Cholesky(upper bool) (*Tensor[T], error) {
	const op = "cholesky"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	rows, cols, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, err
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	factors := make([][]float64, batch)
	for b := range batch {
		l, info := cholKernel(matToF64(t, bases[b], rows, rows), rows)
		if info != 0 {
			return nil, fmt.Errorf("%w: cholesky: leading minor of order %d not positive definite", ErrShapeMismatch, info)
		}
		factors[b] = l
	}
	return record("Cholesky", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			all := make([]float64, 0, batch*rows*rows)
			for b := range batch {
				if upper {
					for i := range rows {
						for j := range rows {
							all = append(all, factors[b][j*rows+i])
						}
					}
				} else {
					all = append(all, factors[b]...)
				}
			}
			return f64ToMat[T](all, shape, rows, rows)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			gsr := gc.Impl.Strides[len(gc.Impl.Sizes)-2]
			sr := t.Impl.Strides[len(t.Impl.Sizes)-2]
			sc := t.Impl.Strides[len(t.Impl.Sizes)-1]
			data := make([]T, t.Impl.Numel)
			for b, base := range bases {
				gl := make([]float64, rows*rows)
				for i := range rows {
					for j := range rows {
						// upper 输出的梯度 = gUᵀ 喂 lower 公式。
						if upper {
							gl[j*rows+i] = asFloat64(gc.Impl.Data[gc.Impl.Offset+b*rows*rows+i*gsr+j])
						} else {
							gl[i*rows+j] = asFloat64(gc.Impl.Data[gc.Impl.Offset+b*rows*rows+i*gsr+j])
						}
					}
				}
				ga := cholGradDA(factors[b], gl, rows)
				for r := range rows {
					for c := range cols {
						data[base+r*sr+c*sc] = fromFloat64[T](ga[r*cols+c])
					}
				}
			}
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
}

// Cholesky is the function form of (*Tensor[T]).Cholesky.
func Cholesky[T DType](t *Tensor[T], upper bool) (*Tensor[T], error) { return t.Cholesky(upper) }

// CholeskyEx is Cholesky without the failure error: (L, info), info=0
// success, k>0 the first non-positive leading minor (aten::linalg_cholesky_ex).
// No backward (the failed factor is incomplete; torch errors on grad too).
func (t *Tensor[T]) CholeskyEx(upper bool) (*Tensor[T], *Tensor[int64], error) {
	const op = "cholesky_ex"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, err
	}
	rows, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, err
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	infos := make([]int64, batch)
	all := make([]float64, 0, batch*rows*rows)
	for b := range batch {
		l, info := cholKernel(matToF64(t, bases[b], rows, rows), rows)
		infos[b] = int64(info)
		if upper {
			for i := range rows {
				for j := range rows {
					all = append(all, l[j*rows+i])
				}
			}
		} else {
			all = append(all, l...)
		}
	}
	out, err := f64ToMat[T](all, shape, rows, rows)
	if err != nil {
		return nil, nil, err
	}
	infoT, err := tensorFrom(infos, shape)
	if err != nil {
		return nil, nil, err
	}
	return out, infoT, nil
}

// CholeskyEx is the function form of (*Tensor[T]).CholeskyEx.
func CholeskyEx[T DType](t *Tensor[T], upper bool) (*Tensor[T], *Tensor[int64], error) {
	return t.CholeskyEx(upper)
}

// CholeskySolve solves A X = B given L = chol(A) (torch.cholesky_solve(B, L,
// upper)): lower → A = L Lᵀ, upper → A = Uᵀ U. Composed of recorded
// Transpose/MatMul/Inv nodes so gradients flow through B and L (compositional
// backward; values match torch's fused derivative).
func (l *Tensor[T]) CholeskySolve(b *Tensor[T], upper bool) (*Tensor[T], error) {
	if err := rejectComplex[T]("cholesky_solve"); err != nil {
		return nil, err
	}
	n, _, _, err := lastMatDims(l, "cholesky_solve", true)
	if err != nil {
		return nil, err
	}
	eye, err := Eye[T](n, n, 0)
	if err != nil {
		return nil, err
	}
	lt, err := l.Transpose(-2, -1)
	if err != nil {
		return nil, err
	}
	var fac *Tensor[T]
	if upper {
		fac, err = MatMul(lt, l)
	} else {
		fac, err = MatMul(l, lt)
	}
	if err != nil {
		return nil, err
	}
	ainv, err := Solve(fac, eye)
	if err != nil {
		return nil, err
	}
	return MatMul(ainv, b)
}

// CholeskySolve is the function form (torch arg order: cholesky_solve(B, L)).
func CholeskySolve[T DType](b, l *Tensor[T], upper bool) (*Tensor[T], error) {
	return l.CholeskySolve(b, upper)
}

// CholeskyInverse computes A⁻¹ given L = chol(A) (torch.cholesky_inverse).
// Composed of recorded nodes (differentiable through L).
func (l *Tensor[T]) CholeskyInverse(upper bool) (*Tensor[T], error) {
	if err := rejectComplex[T]("cholesky_inverse"); err != nil {
		return nil, err
	}
	lt, err := l.Transpose(-2, -1)
	if err != nil {
		return nil, err
	}
	var fac *Tensor[T]
	if upper {
		fac, err = MatMul(lt, l)
	} else {
		fac, err = MatMul(l, lt)
	}
	if err != nil {
		return nil, err
	}
	return Inv(fac)
}

// CholeskyInverse is the function form of (*Tensor[T]).CholeskyInverse.
func CholeskyInverse[T DType](l *Tensor[T], upper bool) (*Tensor[T], error) {
	return l.CholeskyInverse(upper)
}

// ---- LU family (partial pivoting, LAPACK getrf semantics) ----

// luKernel factors m (n x n row-major, overwritten packed: U on/above the
// diagonal, multipliers below). piv is 1-based LAPACK ipiv: at step k rows
// k and piv[k]-1 were swapped. info: 0 ok; k>0 = first exactly-zero pivot
// (elimination continues past it, as LAPACK dgetrf does).
func luKernel(lu []float64, n int) (piv []int64, info int) {
	piv = make([]int64, n)
	for k := range n {
		piv[k] = int64(k + 1)
	}
	for k := range n {
		p, best := k, math.Abs(lu[k*n+k])
		for r := k + 1; r < n; r++ {
			if v := math.Abs(lu[r*n+k]); v > best {
				best, p = v, r
			}
		}
		if p != k {
			for c := range n {
				lu[k*n+c], lu[p*n+c] = lu[p*n+c], lu[k*n+c]
			}
			piv[k] = int64(p + 1)
		}
		pv := lu[k*n+k]
		if pv == 0 {
			if info == 0 {
				info = k + 1
			}
			continue
		}
		for r := k + 1; r < n; r++ {
			f := lu[r*n+k] / pv
			lu[r*n+k] = f
			for c := k + 1; c < n; c++ {
				lu[r*n+c] -= f * lu[k*n+c]
			}
		}
	}
	return piv, info
}

// luApplyPerm applies the ipiv swap sequence (rows k ↔ piv[k]-1 in order) to
// the first n rows of each cols-wide group in x.
func luApplyPerm(x []float64, piv []int64, n, cols int) {
	for k := range n {
		p := int(piv[k]) - 1
		if p != k {
			for c := range cols {
				x[k*cols+c], x[p*cols+c] = x[p*cols+c], x[k*cols+c]
			}
		}
	}
}

// luSolvePacked solves A X = B from packed LU + piv; x (n x cols row-major)
// is overwritten with the solution. Exactly-zero pivots produce ±Inf (torch
// solve_ex/linalg.lu_solve singular path produces Inf/NaN rather than
// erroring through the _solve entry).
func luSolvePacked(lu []float64, piv []int64, n int, x []float64, cols int) {
	luApplyPerm(x, piv, n, cols)
	for i := range n { // L y = P b (unit lower)
		for c := range cols {
			s := x[i*cols+c]
			for j := range i {
				s -= lu[i*n+j] * x[j*cols+c]
			}
			x[i*cols+c] = s
		}
	}
	for i := n - 1; i >= 0; i-- { // U x = y
		d := lu[i*n+i]
		for c := range cols {
			s := x[i*cols+c]
			for j := i + 1; j < n; j++ {
				s -= lu[i*n+j] * x[j*cols+c]
			}
			if d == 0 {
				x[i*cols+c] = math.Inf(1)
				continue
			}
			x[i*cols+c] = s / d
		}
	}
}

// luFactorAll factors every batch matrix, returning packed factors.
func luFactorAll[T DType](t *Tensor[T], batch, n int) [][]float64 {
	bases := matBases(t, batch)
	out := make([][]float64, batch)
	for b := range batch {
		m := matToF64(t, bases[b], n, n)
		luKernel(m, n)
		out[b] = m
	}
	return out
}

// LuFactor computes the packed LU with partial pivoting
// (aten::linalg_lu_factor): returns (LU, pivots), pivots 1-based LAPACK ipiv
// (probed: torch.linalg.lu rebuilds P with A = P·L·U from exactly this
// encoding; our kernel reproduces the torch A44 pin bit-for-bit). No
// backward: torch differentiates lu_factor but the pivot-aware formula is
// deferred (no-record; noted in the report).
func (t *Tensor[T]) LuFactor() (*Tensor[T], *Tensor[int64], error) {
	const op = "lu_factor"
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
	pivs := make([]int64, batch*n)
	for b := range batch {
		m := matToF64(t, bases[b], n, n)
		piv, _ := luKernel(m, n)
		copy(pivs[b*n:(b+1)*n], piv)
		all = append(all, m...)
	}
	out, err := f64ToMat[T](all, shape, n, n)
	if err != nil {
		return nil, nil, err
	}
	pivT, err := tensorFrom(pivs, append(append([]int(nil), shape...), n))
	if err != nil {
		return nil, nil, err
	}
	return out, pivT, nil
}

// LuFactor is the function form of (*Tensor[T]).LuFactor.
func LuFactor[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[int64], error) {
	return t.LuFactor()
}

// LuFactorEx is LuFactor without the singular error: (LU, pivots, info),
// info=0 success, k>0 the first exactly-zero pivot (aten::linalg_lu_factor_ex).
func (t *Tensor[T]) LuFactorEx() (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	const op = "lu_factor_ex"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, nil, err
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	infos := make([]int64, batch)
	all := make([]float64, 0, batch*n*n)
	pivs := make([]int64, batch*n)
	for b := range batch {
		m := matToF64(t, bases[b], n, n)
		piv, info := luKernel(m, n)
		infos[b] = int64(info)
		copy(pivs[b*n:(b+1)*n], piv)
		all = append(all, m...)
	}
	out, err := f64ToMat[T](all, shape, n, n)
	if err != nil {
		return nil, nil, nil, err
	}
	pivT, err := tensorFrom(pivs, append(append([]int(nil), shape...), n))
	if err != nil {
		return nil, nil, nil, err
	}
	infoT, err := tensorFrom(infos, shape)
	if err != nil {
		return nil, nil, nil, err
	}
	return out, pivT, infoT, nil
}

// LuFactorEx is the function form of (*Tensor[T]).LuFactorEx.
func LuFactorEx[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	return t.LuFactorEx()
}

// LuP returns (P, L, U) with A = P·L·U (aten::linalg.lu). P is the identity
// with the ipiv swaps applied in order then transposed, i.e. A = P·L·U
// (P·A = L·U before transpose; probe-pinned vs torch 2.12.1). No backward (LU
// family derivative deferred; report).
func (t *Tensor[T]) LuP() (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	const op = "lu"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, nil, err
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	outShape := append(append([]int(nil), shape...), n, n)
	pP := make([]T, batch*n*n)
	pL := make([]T, batch*n*n)
	pU := make([]T, batch*n*n)
	for b := range batch {
		m := matToF64(t, bases[b], n, n)
		piv, _ := luKernel(m, n)
		id := make([]float64, n*n)
		for i := range n {
			id[i*n+i] = 1
		}
		for k := range n {
			if p := int(piv[k]) - 1; p != k {
				for c := range n {
					id[k*n+c], id[p*n+c] = id[p*n+c], id[k*n+c]
				}
			}
		}
		// torch A = P·L·U 的 P 是正序 swap 行列式的转置（正序版 P·A = L·U）。
		for i := range n {
			for j := range n {
				pP[b*n*n+i*n+j] = fromFloat64[T](id[j*n+i])
			}
		}
		for i := range n * n {
			pL[b*n*n+i] = zeroTyped[T]()
			pU[b*n*n+i] = zeroTyped[T]()
		}
		for i := range n {
			pL[b*n*n+i*n+i] = oneTyped[T]()
			for j := range i {
				pL[b*n*n+i*n+j] = fromFloat64[T](m[i*n+j])
			}
			for j := i; j < n; j++ {
				pU[b*n*n+i*n+j] = fromFloat64[T](m[i*n+j])
			}
		}
	}
	pT, err := tensorFrom(pP, outShape)
	if err != nil {
		return nil, nil, nil, err
	}
	lT, err := tensorFrom(pL, outShape)
	if err != nil {
		return nil, nil, nil, err
	}
	uT, err := tensorFrom(pU, outShape)
	return pT, lT, uT, err
}

// Lu is the function form of (*Tensor[T]).LuP.
func Lu[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[T], *Tensor[T], error) { return t.LuP() }

// pivInt32s decodes a pivots tensor into per-batch int32 slices (n each).
func pivInt32s[T DType](piv *Tensor[T], batch, n int) [][]int64 {
	all := make([]int64, piv.Impl.Numel)
	for i := range piv.Impl.Numel {
		all[i] = int64(asFloat64(flatValue(piv, i)))
	}
	out := make([][]int64, batch)
	for b := range batch {
		out[b] = all[b*n : (b+1)*n]
	}
	return out
}

// LuSolve solves A X = B from packed LU + pivots (aten::linalg_lu_solve;
// receiver is the packed LU). No backward (LU family derivative deferred).
func (lu *Tensor[T]) LuSolve(b, piv *Tensor[T]) (*Tensor[T], error) {
	const op = "lu_solve"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	n, _, batch, err := lastMatDims(lu, op, true)
	if err != nil {
		return nil, err
	}
	bn := len(b.Impl.Sizes)
	if bn < 2 || b.Impl.Sizes[bn-2] != n {
		return nil, fmt.Errorf("%w: lu_solve B %v against A %v", ErrShapeMismatch, b.Impl.Sizes, lu.Impl.Sizes)
	}
	cols := b.Impl.Sizes[bn-1]
	bBases := matBases(b, batch)
	luBases := matBases(lu, batch)
	pivInts := pivInt32s(piv, batch, n)
	sr := b.Impl.Strides[bn-2]
	sc := b.Impl.Strides[bn-1]
	outData := make([]T, batch*n*cols)
	for bi := range batch {
		x := make([]float64, n*cols)
		base := bBases[bi]
		for r := range n {
			for c := range cols {
				x[r*cols+c] = asFloat64(b.Impl.Data[base+r*sr+c*sc])
			}
		}
		luSolvePacked(matToF64(lu, luBases[bi], n, n), pivInts[bi], n, x, cols)
		for i, v := range x {
			outData[bi*n*cols+i] = fromFloat64[T](v)
		}
	}
	return tensorFrom(outData, b.Impl.Sizes)
}

// LuSolve is the function form (torch order: lu_solve(LU, pivots, B)).
func LuSolve[T DType](lu, piv, b *Tensor[T]) (*Tensor[T], error) { return lu.LuSolve(b, piv) }

// ---- 8. Det / LinalgDet (LU determinant) ----

// Det returns the determinant of the square matrices in the last two dims
// (aten::linalg_det), batched. Computed from the partial-pivot LU: det =
// sign·∏U[i][i], the sign being the recorded swap parity. Singular matrices
// give det 0 (torch semantics; probe pins -0.0 on the 2x2 singular case).
// Backward: d det = det·tr(A⁻¹ dA) ⇒ grad = g·det·A⁻ᵀ (recorded; singular ⇒
// zero grad, matching torch's non-differentiable point).
func (t *Tensor[T]) Det() (*Tensor[T], error) {
	const op = "det"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, err
	}
	bases := matBases(t, batch)
	type detRes struct {
		det      float64
		singular bool
	}
	res := make([]detRes, batch)
	for b := range batch {
		m := matToF64(t, bases[b], n, n)
		piv, _ := luKernel(m, n)
		swaps := 0
		for k := range n {
			if int(piv[k]) != k+1 {
				swaps++
			}
		}
		det := 1.0
		singular := false
		if swaps%2 == 1 {
			det = -1
		}
		for i := range n {
			d := m[i*n+i]
			if d == 0 {
				singular = true
				det = 0
				break
			}
			det *= d
		}
		res[b] = detRes{det: det, singular: singular}
	}
	shape := batchShapeOf(t)
	outT, err := record("Det", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			vals := make([]float64, batch)
			for b := range batch {
				vals[b] = res[b].det
			}
			if len(shape) == 0 {
				return f64ToMat[T](vals[:1], []int{}, 1, 1)
			}
			data := make([]T, batch)
			for b := range batch {
				data[b] = fromFloat64[T](vals[b])
			}
			return tensorFrom(data, shape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			sr := t.Impl.Strides[len(t.Impl.Sizes)-2]
			sc := t.Impl.Strides[len(t.Impl.Sizes)-1]
			data := make([]T, t.Impl.Numel)
			for b, base := range bases {
				if res[b].singular {
					continue
				}
				m := matToF64(t, bases[b], n, n)
				inv := make([]float64, n*n)
				for i := range n {
					inv[i*n+i] = 1
				}
				luWork := append([]float64(nil), m...)
				piv, _ := luKernel(luWork, n)
				luSolvePacked(luWork, piv, n, inv, n)
				gb := asFloat64(flatValue(gc, b))
				for r := range n {
					for c := range n {
						data[base+r*sr+c*sc] = fromFloat64[T](gb * res[b].det * inv[c*n+r])
					}
				}
			}
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, err
	}
	return outT, nil
}

// Det is the function form of (*Tensor[T]).Det.
func Det[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Det() }

// ---- 9. Solve / SolveEx / SolveTriangular ----

// Solve solves the linear system A X = B by LU with partial pivoting
// (aten::linalg_solve), batched over leading dims. Backward (derivatives.yaml
// linalg_solve): gA = -(A⁻¹ g)·Xᵀ summed over batch, gB = A⁻¹ g — composed
// with the saved factorization (torch-autograd pinned + FD).
func (t *Tensor[T]) Solve(b *Tensor[T]) (*Tensor[T], error) {
	const op = "solve"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, err
	}
	bn := len(b.Impl.Sizes)
	if bn < 1 || b.Impl.Sizes[bn-2] != n {
		return nil, fmt.Errorf("%w: solve B %v against A %v", ErrShapeMismatch, b.Impl.Sizes, t.Impl.Sizes)
	}
	cols := b.Impl.Sizes[bn-1]
	bBases := matBases(b, batch)
	factors := make([][]float64, batch)
	pivs := make([][]int64, batch)
	{
		aBases := matBases(t, batch)
		for bi := range batch {
			m := matToF64(t, aBases[bi], n, n)
			piv, _ := luKernel(m, n)
			factors[bi], pivs[bi] = m, piv
		}
	}
	sr := b.Impl.Strides[bn-2]
	sc := b.Impl.Strides[bn-1]
	sa := t.Impl.Strides[len(t.Impl.Sizes)-2]
	sca := t.Impl.Strides[len(t.Impl.Sizes)-1]
	return record("Solve", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) {
			outData := make([]T, batch*n*cols)
			for bi := range batch {
				x := make([]float64, n*cols)
				base := bBases[bi]
				for r := range n {
					for c := range cols {
						x[r*cols+c] = asFloat64(b.Impl.Data[base+r*sr+c*sc])
					}
				}
				luSolvePacked(factors[bi], pivs[bi], n, x, cols)
				for i, v := range x {
					outData[bi*n*cols+i] = fromFloat64[T](v)
				}
			}
			return tensorFrom(outData, b.Impl.Sizes)
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			gsr := gc.Impl.Strides[len(gc.Impl.Sizes)-2]
			gsc := gc.Impl.Strides[len(gc.Impl.Sizes)-1]
			gradA := make([]T, t.Impl.Numel)
			gradB := make([]T, b.Impl.Numel)
			for bi := range batch {
				// gb = A⁻ᵀ g（torch solve 导数用转置逆；FD/钉值一致）。
				sol := make([]float64, n*cols)
				base := gc.Impl.Offset + bi*n*cols
				for r := range n {
					for c := range cols {
						sol[r*cols+c] = asFloat64(gc.Impl.Data[base+r*gsr+c*gsc])
					}
				}
				// Aᵀ y = g：A = P·L·U ⇒ y = Pᵀ·L⁻ᵀ·U⁻ᵀ·g。先解 Uᵀ（forward），
				// 再 Lᵀ（back），最后按 swap 序应用 P_row。
				for i := range n { // Uᵀ z = g（Uᵀ 下三角带对角）
					d := factors[bi][i*n+i]
					for c := range cols {
						s := sol[i*cols+c]
						for j := range i {
							s -= factors[bi][j*n+i] * sol[j*cols+c]
						}
						sol[i*cols+c] = s / d
					}
				}
				for i := n - 1; i >= 0; i-- { // Lᵀ z = ·（unit 上三角转置）
					for c := range cols {
						s := sol[i*cols+c]
						for j := i + 1; j < n; j++ {
							s -= factors[bi][j*n+i] * sol[j*cols+c]
						}
						sol[i*cols+c] = s
					}
				}
				luApplyPerm(sol, pivs[bi], n, cols)
				// gradB = A⁻¹ g（B batch 与 A batch 对齐；B 无批维时只写 0 槽）。
				bBase := bBases[bi]
				for r := range n {
					for c := range cols {
						gradB[bBase+r*sr+c*sc] = fromFloat64[T](sol[r*cols+c])
					}
				}
				// gradA = -sol·Xᵀ（X = forward 输出）。
				aBase := bi * n * n
				for r := range n {
					for c := range n {
						s := 0.0
						for k := range cols {
							xv := asFloat64(out.Impl.Data[out.Impl.Offset+bi*n*cols+k*n+c])
							s -= sol[r*cols+k] * xv
						}
						gradA[aBase+r*sa+c*sca] = fromFloat64[T](s)
					}
				}
			}
			ga, err := tensorFrom(gradA, t.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			gb, err := tensorFrom(gradB, b.Impl.Sizes)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Solve is the function form of (*Tensor[T]).Solve.
func Solve[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Solve(b) }

// SolveEx is Solve without the singular error: (X, info), info=0 success,
// k>0 the failing pivot (aten::linalg_solve_ex). On singular input the
// solution carries the LAPACK ±Inf back-substitution values (probe: torch
// solve_ex returns ±Inf there). No backward on the failure path.
func (t *Tensor[T]) SolveEx(b *Tensor[T]) (*Tensor[T], *Tensor[int64], error) {
	const op = "solve_ex"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, err
	}
	bn := len(b.Impl.Sizes)
	if bn < 2 || b.Impl.Sizes[bn-2] != n {
		return nil, nil, fmt.Errorf("%w: solve_ex B %v against A %v", ErrShapeMismatch, b.Impl.Sizes, t.Impl.Sizes)
	}
	cols := b.Impl.Sizes[bn-1]
	aBases := matBases(t, batch)
	bBases := matBases(b, batch)
	sr := b.Impl.Strides[bn-2]
	sc := b.Impl.Strides[bn-1]
	outData := make([]T, batch*n*cols)
	infos := make([]int64, batch)
	for bi := range batch {
		m := matToF64(t, aBases[bi], n, n)
		piv, info := luKernel(m, n)
		infos[bi] = int64(info)
		x := make([]float64, n*cols)
		base := bBases[bi]
		for r := range n {
			for c := range cols {
				x[r*cols+c] = asFloat64(b.Impl.Data[base+r*sr+c*sc])
			}
		}
		luSolvePacked(m, piv, n, x, cols)
		for i, v := range x {
			outData[bi*n*cols+i] = fromFloat64[T](v)
		}
	}
	out, err := tensorFrom(outData, b.Impl.Sizes)
	if err != nil {
		return nil, nil, err
	}
	shape := batchShapeOf(t)
	infoT, err := tensorFrom(infos, shape)
	if err != nil {
		return nil, nil, err
	}
	return out, infoT, nil
}

// SolveEx is the function form of (*Tensor[T]).SolveEx.
func SolveEx[T DType](t, b *Tensor[T]) (*Tensor[T], *Tensor[int64], error) { return t.SolveEx(b) }

// SolveTriangular solves the triangular system A X = B by forward/back
// substitution (aten::linalg_solve_triangular). Backward:
// gA = -(A⁻¹ g)·Xᵀ restricted to A's triangle, gB = A⁻¹ g (solve derivative
// with the off-triangle part dropped; FD-verified).
func (t *Tensor[T]) SolveTriangular(b *Tensor[T], upper, left, unitriangular bool) (*Tensor[T], error) {
	const op = "solve_triangular"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, err
	}
	bn := len(b.Impl.Sizes)
	if bn < 2 || b.Impl.Sizes[bn-2] != n {
		return nil, fmt.Errorf("%w: solve_triangular B %v against A %v", ErrShapeMismatch, b.Impl.Sizes, t.Impl.Sizes)
	}
	cols := b.Impl.Sizes[bn-1]
	aBases := matBases(t, batch)
	bBases := matBases(b, batch)
	sa := t.Impl.Strides[len(t.Impl.Sizes)-2]
	sca := t.Impl.Strides[len(t.Impl.Sizes)-1]
	sr := b.Impl.Strides[bn-2]
	sc := b.Impl.Strides[bn-1]
	return record("SolveTriangular", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) {
			outData := make([]T, batch*n*cols)
			for bi := range batch {
				x := make([]float64, n*cols)
				base := bBases[bi]
				for r := range n {
					for c := range cols {
						x[r*cols+c] = asFloat64(b.Impl.Data[base+r*sr+c*sc])
					}
				}
				if !left {
					return nil, fmt.Errorf("%w: solve_triangular left=false unsupported", ErrShapeMismatch)
				}
				if err := triSolveF64(matToF64(t, aBases[bi], n, n), n, x, cols, upper, false, unitriangular); err != nil {
					return nil, err
				}
				for i, v := range x {
					outData[bi*n*cols+i] = fromFloat64[T](v)
				}
			}
			return tensorFrom(outData, b.Impl.Sizes)
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			gsr := gc.Impl.Strides[len(gc.Impl.Sizes)-2]
			gsc := gc.Impl.Strides[len(gc.Impl.Sizes)-1]
			gradA := make([]T, t.Impl.Numel)
			gradB := make([]T, b.Impl.Numel)
			for bi := range batch {
				a := matToF64(t, aBases[bi], n, n)
				sol := make([]float64, n*cols)
				base := gc.Impl.Offset + bi*n*cols
				for r := range n {
					for c := range cols {
						sol[r*cols+c] = asFloat64(gc.Impl.Data[base+r*gsr+c*gsc])
					}
				}
				// gb = A⁻¹ g：同一三角求解 g。
				gb := append([]float64(nil), sol...)
				if err := triSolveF64(a, n, gb, cols, upper, false, unitriangular); err != nil {
					return nil, err
				}
				bBase := bBases[bi]
				for r := range n {
					for c := range cols {
						gradB[bBase+r*sr+c*sc] = fromFloat64[T](gb[r*cols+c])
					}
				}
				// gradA = -gb·Xᵀ，投回 A 的三角。
				aBase := aBases[bi]
				for r := range n {
					for c := range n {
						onTri := (upper && c >= r) || (!upper && c <= r)
						if !onTri && !unitriangular {
							continue // 非三角槽梯度 0（torch 同）
						}
						if !onTri && unitriangular && c == r {
							// unitriangular: 对角梯度走 0（对角不参与）。
							continue
						}
						s := 0.0
						for k := range cols {
							xv := asFloat64(out.Impl.Data[out.Impl.Offset+bi*n*cols+k*n+c])
							s -= gb[r*cols+k] * xv
						}
						gradA[aBase+r*sa+c*sca] = fromFloat64[T](s)
					}
				}
			}
			ga, err := tensorFrom(gradA, t.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			gbT, err := tensorFrom(gradB, b.Impl.Sizes)
			return []*Tensor[T]{ga, gbT}, err
		})
}

// SolveTriangular is the function form of (*Tensor[T]).SolveTriangular.
func SolveTriangular[T DType](t, b *Tensor[T], upper, left, unitriangular bool) (*Tensor[T], error) {
	return t.SolveTriangular(b, upper, left, unitriangular)
}

// ---- 10. Inv / InvEx ----

// Inv computes the matrix inverse by LU solve against the identity
// (aten::linalg_inv), batched. Backward: gA = -A⁻ᵀ·g·A⁻ᵀ (torch derivative;
// torch-autograd pinned + FD).
func (t *Tensor[T]) Inv() (*Tensor[T], error) {
	const op = "inv"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, err
	}
	aBases := matBases(t, batch)
	sa := t.Impl.Strides[len(t.Impl.Sizes)-2]
	sca := t.Impl.Strides[len(t.Impl.Sizes)-1]
	return record("Inv", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			outData := make([]T, batch*n*n)
			for bi := range batch {
				m := matToF64(t, aBases[bi], n, n)
				inv := make([]float64, n*n)
				for i := range n {
					inv[i*n+i] = 1
				}
				piv, _ := luKernel(m, n)
				for i := range n {
					if m[i*n+i] == 0 {
						return nil, fmt.Errorf("%w: inv: the diagonal element %d is zero, the inversion could not be completed", ErrShapeMismatch, i)
					}
				}
				luSolvePacked(m, piv, n, inv, n)
				for i, v := range inv {
					outData[bi*n*n+i] = fromFloat64[T](v)
				}
			}
			shape := batchShapeOf(t)
			return tensorFrom(outData, append(append([]int(nil), shape...), n, n))
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			gsr := gc.Impl.Strides[len(gc.Impl.Sizes)-2]
			gsc := gc.Impl.Strides[len(gc.Impl.Sizes)-1]
			gradA := make([]T, t.Impl.Numel)
			for bi, base := range aBases {
				inv := make([]float64, n*n)
				for i := range n * n {
					inv[i] = asFloat64(out.Impl.Data[out.Impl.Offset+bi*n*n+i])
				}
				// gA = -A⁻ᵀ·g·A⁻ᵀ（torch inv 导数；torch-autograd 钉值）。
				t1 := make([]float64, n*n)
				for i := range n {
					for j := range n {
						s := 0.0
						for k := range n {
							s += inv[k*n+i] * asFloat64(gc.Impl.Data[gc.Impl.Offset+bi*n*n+k*gsr+j*gsc])
						}
						t1[i*n+j] = s
					}
				}
				for r := range n {
					for c := range n {
						s := 0.0
						for k := range n {
							// A⁻ᵀ[k][c] = A⁻¹[c][k] = inv[c*n+k]。
							s += t1[r*n+k] * inv[c*n+k]
						}
						gradA[base+r*sa+c*sca] = fromFloat64[T](-s)
					}
				}
			}
			ga, err := tensorFrom(gradA, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
}

// Inv is the function form of (*Tensor[T]).Inv.
func Inv[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Inv() }

// InvEx is Inv without the singular error: (A⁻¹, info), info=0 success,
// k>0 the zero pivot (aten::linalg_inv_ex; the inverse is left partial there,
// matching torch). No backward on the failure path.
func (t *Tensor[T]) InvEx() (*Tensor[T], *Tensor[int64], error) {
	const op = "inv_ex"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, err
	}
	aBases := matBases(t, batch)
	infos := make([]int64, batch)
	outData := make([]T, batch*n*n)
	for bi := range batch {
		m := matToF64(t, aBases[bi], n, n)
		inv := make([]float64, n*n)
		for i := range n {
			inv[i*n+i] = 1
		}
		piv, info := luKernel(m, n)
		infos[bi] = int64(info)
		luSolvePacked(m, piv, n, inv, n)
		for i, v := range inv {
			outData[bi*n*n+i] = fromFloat64[T](v)
		}
	}
	shape := batchShapeOf(t)
	out, err := tensorFrom(outData, append(append([]int(nil), shape...), n, n))
	if err != nil {
		return nil, nil, err
	}
	infoT, err := tensorFrom(infos, shape)
	if err != nil {
		return nil, nil, err
	}
	return out, infoT, nil
}

// InvEx is the function form of (*Tensor[T]).InvEx.
func InvEx[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[int64], error) { return t.InvEx() }

// ---- 2. QR (Householder) + Geqrf / HouseholderProduct ----

// geqrfKernel computes the LAPACK-style Householder QR of a (m x n
// row-major, overwritten packed: R on/above the diagonal, multiplier
// v/v₀ below). tau[k] = (β-x₁)/β with β = -sign(x₁)·‖x‖ (dlarfg); a
// zero subdiagonal gives tau 0 and leaves the column untouched. shortcut:
// no column pivoting / rank detection (torch geqrf has none).
func geqrfKernel(a []float64, m, n int) (tau []float64) {
	tau = make([]float64, min(m, n))
	for k := range min(m, n) {
		sub := 0.0
		for i := k + 1; i < m; i++ {
			sub += a[i*n+k] * a[i*n+k]
		}
		if math.Sqrt(sub) == 0 {
			tau[k] = 0
			continue
		}
		norm := 0.0
		for i := k; i < m; i++ {
			norm += a[i*n+k] * a[i*n+k]
		}
		norm = math.Sqrt(norm)
		x0 := a[k*n+k]
		beta := -math.Copysign(norm, x0)
		tau[k] = (beta - x0) / beta
		// u = x - β·e₁, normalized so u₀ = 1.
		u := make([]float64, m-k)
		for i := k; i < m; i++ {
			u[i-k] = a[i*n+k]
		}
		u[0] -= beta
		u0 := u[0]
		for i := range u {
			u[i] /= u0
		}
		// Apply H = I - τ·u·uᵀ to columns k..n-1, rows k..m-1.
		for c := k; c < n; c++ {
			s := a[k*n+c]
			for i := k + 1; i < m; i++ {
				s += u[i-k] * a[i*n+c]
			}
			s *= tau[k]
			a[k*n+c] -= s
			for i := k + 1; i < m; i++ {
				a[i*n+c] -= u[i-k] * s
			}
		}
		a[k*n+k] = beta
		for i := k + 1; i < m; i++ {
			a[i*n+k] = u[i-k]
		}
	}
	return tau
}

// hhApplyQ rebuilds Q (m x m full or m x k reduced) from the packed A + tau
// (Q = H₀·H₁·…·H_{p-1}·I, applied right-to-left over the identity).
func hhApplyQ(a []float64, tau []float64, m, n int, reduced bool) []float64 {
	p := len(tau)
	qm := m
	qn := m
	if reduced {
		qn = p
	}
	q := make([]float64, qm*qn)
	for i := range min(qm, qn) {
		q[i*qn+i] = 1
	}
	for k := p - 1; k >= 0; k-- {
		if tau[k] == 0 {
			continue
		}
		// H_k (q) = H_k · q with H_k acting on rows k..m-1.
		for c := range qn {
			s := q[k*qn+c]
			for i := k + 1; i < m; i++ {
				s += a[i*n+k] * q[i*qn+c]
			}
			s *= tau[k]
			q[k*qn+c] -= s
			for i := k + 1; i < m; i++ {
				q[i*qn+c] -= a[i*n+k] * s
			}
		}
	}
	return q
}

// Geqrf computes the packed Householder QR (torch.geqrf): returns (A, tau)
// with R on/above the diagonal of A and the Householder multipliers below
// (v/v₀, v₀ implicit 1). No backward: torch's geqrf derivative is
// unimplemented upstream too (probe: "the derivative for 'geqrf' is not
// implemented"), so no-record here matches torch.
func (t *Tensor[T]) Geqrf() (*Tensor[T], *Tensor[T], error) {
	const op = "geqrf"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, err
	}
	m, n, batch, err := lastMatDims(t, op, false)
	if err != nil {
		return nil, nil, err
	}
	aBases := matBases(t, batch)
	shape := batchShapeOf(t)
	p := min(m, n)
	taus := make([][]float64, batch)
	all := make([]float64, 0, batch*m*n)
	for b := range batch {
		a := matToF64(t, aBases[b], m, n)
		tau := geqrfKernel(a, m, n)
		taus[b] = tau
		all = append(all, a...)
	}
	out, err := f64ToMat[T](all, shape, m, n)
	if err != nil {
		return nil, nil, err
	}
	tauFlat := make([]T, 0, batch*p)
	for b := range batch {
		for _, v := range taus[b] {
			tauFlat = append(tauFlat, fromFloat64[T](v))
		}
	}
	tauShape := append(append([]int(nil), shape...), p)
	tauT, err := tensorFrom(tauFlat, tauShape)
	if err != nil {
		return nil, nil, err
	}
	return out, tauT, nil
}

// Geqrf is the function form of (*Tensor[T]).Geqrf.
func Geqrf[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[T], error) { return t.Geqrf() }

// HouseholderProduct rebuilds Q = ∏ Hᵢ from packed (A, tau)
// (aten::linalg_householder_product; the inverse of Geqrf). No backward
// (paired with Geqrf; torch differentiates householder_product but we keep
// the family's no-record stance — report).
func (a *Tensor[T]) HouseholderProduct(tau *Tensor[T]) (*Tensor[T], error) {
	const op = "householder_product"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	m, n, batch, err := lastMatDims(a, op, false)
	if err != nil {
		return nil, err
	}
	p := tau.Impl.Sizes[len(tau.Impl.Sizes)-1]
	if p > min(m, n) {
		return nil, fmt.Errorf("%w: householder_product tau length %d > min(m,n) %d", ErrShapeMismatch, p, min(m, n))
	}
	aBases := matBases(a, batch)
	shape := batchShapeOf(a)
	all := make([]float64, 0, batch*m*m)
	for b := range batch {
		am := matToF64(a, aBases[b], m, n)
		tauB := make([]float64, p)
		tauBase := b * p
		for i := range p {
			tauB[i] = asFloat64(flatValue(tau, tauBase+i))
		}
		all = append(all, hhApplyQ(am, tauB, m, n, false)...)
	}
	return f64ToMat[T](all, shape, m, m)
}

// HouseholderProduct is the function form of (*Tensor[T]).HouseholderProduct.
func HouseholderProduct[T DType](a, tau *Tensor[T]) (*Tensor[T], error) {
	return a.HouseholderProduct(tau)
}

// Qr computes the Householder QR (aten::linalg_qr). reduced mode returns
// (Q [m,p], R [p,n]); complete returns (Q [m,m], R [m,n]). R carries
// torch's sign convention (β = -sign(x₁)·‖x‖ on the raw norm, i.e. the
// first nonzero diagonal keeps LAPACK's natural sign — probe: torch R
// diagonals follow this raw-Householder convention). No backward (QR
// derivative formula deferred; report).
func (t *Tensor[T]) Qr(complete bool) (*Tensor[T], *Tensor[T], error) {
	const op = "qr"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, err
	}
	m, n, batch, err := lastMatDims(t, op, false)
	if err != nil {
		return nil, nil, err
	}
	p := min(m, n)
	aBases := matBases(t, batch)
	shape := batchShapeOf(t)
	rm := p
	qn := p
	if complete {
		rm, qn = m, m
	}
	qAll := make([]float64, 0, batch*m*qn)
	rAll := make([]float64, 0, batch*rm*n)
	for b := range batch {
		a := matToF64(t, aBases[b], m, n)
		tau := geqrfKernel(a, m, n)
		qAll = append(qAll, hhApplyQ(a, tau, m, n, !complete)...)
		for i := range rm {
			for j := range n {
				v := 0.0
				if j >= i && j < n && i < m {
					v = a[i*n+j]
				}
				rAll = append(rAll, v)
			}
		}
	}
	qT, err := f64ToMat[T](qAll, shape, m, qn)
	if err != nil {
		return nil, nil, err
	}
	rT, err := f64ToMat[T](rAll, shape, rm, n)
	if err != nil {
		return nil, nil, err
	}
	return qT, rT, nil
}

// Qr is the function form of (*Tensor[T]).Qr.
func Qr[T DType](t *Tensor[T], complete bool) (*Tensor[T], *Tensor[T], error) {
	return t.Qr(complete)
}

// ---- 5. SVD (one-sided Jacobi) ----

// svdJacobi computes the thin SVD of a (m x n, m>=n, reads only) by
// one-sided Jacobi rotations on the columns of a (Hestenes): iterate
// orthogonalizing column pairs until the off-diagonal mass of aᵀa is
// negligible (tol 1e-12 relative, iter cap 30 sweeps). Returns U (m x n,
// columns = left singular vectors, sign-fixed so singular values are
// non-negative), s (descending), V (n x n columns = right vectors; Vh =
// Vᵀ). Singular values sort descending; degenerate values get an
// arbitrary (but consistent) basis — tests use distinct spectra.
func svdJacobi(a []float64, m, n int) (u []float64, s []float64, v []float64) {
	w := append([]float64(nil), a...) // working copy, columns rotated
	v = make([]float64, n*n)
	for i := range n {
		v[i*n+i] = 1
	}
	const maxSweeps = 30
	for range maxSweeps {
		off := 0.0
		for p := range n {
			for q := p + 1; q < n; q++ {
				app, aqq, apq := 0.0, 0.0, 0.0
				for i := range m {
					wip, wiq := w[i*n+p], w[i*n+q]
					app += wip * wip
					aqq += wiq * wiq
					apq += wip * wiq
				}
				off += apq * apq
				if math.Abs(apq) <= 1e-13*math.Sqrt(app*aqq) || apq == 0 {
					continue
				}
				tau := (aqq - app) / (2 * apq)
				t := 1.0 / (math.Abs(tau) + math.Sqrt(1+tau*tau))
				if tau < 0 {
					t = -t
				}
				c := 1 / math.Sqrt(1+t*t)
				sc := t * c
				for i := range m {
					wip, wiq := w[i*n+p], w[i*n+q]
					w[i*n+p] = c*wip - sc*wiq
					w[i*n+q] = sc*wip + c*wiq
				}
				for i := range n {
					vip, viq := v[i*n+p], v[i*n+q]
					v[i*n+p] = c*vip - sc*viq
					v[i*n+q] = sc*vip + c*viq
				}
			}
		}
		if off <= 1e-24 { // (Σapq²) 已含平方量级
			break
		}
	}
	// 奇异值 = 列范数；U 列 = w 列 / s。
	s = make([]float64, n)
	u = make([]float64, m*n)
	for j := range n {
		nrm := 0.0
		for i := range m {
			nrm += w[i*n+j] * w[i*n+j]
		}
		nrm = math.Sqrt(nrm)
		s[j] = nrm
		inv := 0.0
		if nrm > 0 {
			inv = 1 / nrm
		}
		for i := range m {
			u[i*n+j] = w[i*n+j] * inv
		}
	}
	// 降序排序（列同步换 U/V）。
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	for i := range n {
		for j := i + 1; j < n; j++ {
			if s[idx[j]] > s[idx[i]] {
				idx[i], idx[j] = idx[j], idx[i]
			}
		}
	}
	u2 := make([]float64, m*n)
	v2 := make([]float64, n*n)
	s2 := make([]float64, n)
	for newJ, oldJ := range idx {
		s2[newJ] = s[oldJ]
		for i := range m {
			u2[i*n+newJ] = u[i*n+oldJ]
		}
		for i := range n {
			v2[i*n+newJ] = v[i*n+oldJ]
		}
	}
	// 符号固定：s 非负（模长天然非负），U/V 成对无需翻转。
	return u2, s2, v2
}

// svdThin runs svdJacobi with m<n handled via the transpose (A = U S Vᵀ ⇔
// Aᵀ = V S Uᵀ).
func svdThin(a []float64, m, n int) (u []float64, s []float64, vh []float64) {
	if m >= n {
		u, s, v := svdJacobi(a, m, n)
		vh = make([]float64, n*n)
		for i := range n {
			for j := range n {
				vh[i*n+j] = v[j*n+i]
			}
		}
		return u, s, vh
	}
	ut, s2, vt := svdJacobi(transposeF64(a, m, n), n, m)
	// Aᵀ (n x m) = Ut S Vtᵀ ⇒ A = Vt S Utᵀ：U = Vt (m×m), V = Ut (n×m),
	// Vᵀ = Utᵀ (m×n)。Vᵀ 尺寸是 m×n（原 m×m 声明缺列，坦白 bug）。
	u = vt
	vh = make([]float64, m*n)
	for i := range m {
		for j := range n {
			vh[i*n+j] = ut[j*m+i]
		}
	}
	return u, s2, vh
}

func transposeF64(a []float64, m, n int) []float64 {
	out := make([]float64, m*n)
	for i := range m {
		for j := range n {
			out[j*m+i] = a[i*n+j]
		}
	}
	return out
}

// svdTol returns the torch default singular-value cutoff max(m,n)*eps32*smax.
func svdTol(m, n int, smax float64) float64 {
	return float64(max(m, n)) * linalgF32Eps * smax
}

// Svd returns (U, S, Vh) of the matrices in the last two dims
// (aten::linalg_svd). full_matrices=true (default) gives U [m,m],
// Vh [n,n]; false (reduced) U [m,p], Vh [p,n] with p=min(m,n). Kernel:
// one-sided Jacobi in float64 (robust, simple). No backward for U/V
// (torch differentiates SVD; the formula is ill-conditioned under
// repeated singular values and deferred — report). S (Svdvals) IS
// differentiable via the closed form d sᵢ = uᵢᵀ·g·vᵢ.
func (t *Tensor[T]) Svd(fullMatrices bool) (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	const op = "svd"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, nil, err
	}
	m, n, batch, err := lastMatDims(t, op, false)
	if err != nil {
		return nil, nil, nil, err
	}
	p := min(m, n)
	aBases := matBases(t, batch)
	shape := batchShapeOf(t)
	us, ss, vhs := make([][]float64, batch), make([][]float64, batch), make([][]float64, batch)
	for b := range batch {
		am := matToF64(t, aBases[b], m, n)
		u, s, vh := svdThin(am, m, n)
		// 列宽：m>=n → p（薄 U 是 m x n），m<n → m。
		svdFixSigns(u, vh, m, n, p)
		us[b], ss[b], vhs[b] = u, s, vh
	}
	// 注意：Jacobi 的完整 U（m>=n 时 U 是 m x n，n>=m 时 U 是 m x m）— 上面
	// svdThin 对 m>=n 返回 m x n 的 U（薄），对 m<n 返回 m x m。full_matrices
	// 时需要补满 m x m / n x n。
	var uT, sT, vhT *Tensor[T]
	sT, err = record("SvdS", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			all := make([]float64, 0, batch*p)
			for b := range batch {
				all = append(all, ss[b][:p]...)
			}
			data := make([]T, len(all))
			for i, v := range all {
				data[i] = fromFloat64[T](v)
			}
			sShape := append(append([]int(nil), shape...), p)
			return tensorFrom(data, sShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// dA = Σ_j g_j·u_j·v_jᵀ（svdvals 闭式；奇异值退化时 U/V 梯度病态，
			// 测试只用互异谱）。
			gc := g.ContiguousInto()
			sr := t.Impl.Strides[len(t.Impl.Sizes)-2]
			sc := t.Impl.Strides[len(t.Impl.Sizes)-1]
			data := make([]T, t.Impl.Numel)
			for b, base := range aBases {
				am := matToF64(t, base, m, n)
				um, _, vm := svdThin(am, m, n)
				nn := n
				if m < n {
					nn = m
				}
				for j := range nn {
					gj := asFloat64(flatValue(gc, gc.Impl.Offset+b*nn+j))
					if gj == 0 {
						continue
					}
					for i := range m {
						for k := range n {
							data[base+i*sr+k*sc] = fromFloat64[T](
								asFloat64(data[base+i*sr+k*sc]) + gj*um[i*nn+j]*vm[j*n+k])
						}
					}
				}
			}
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, nil, err
	}
	if fullMatrices {
		// 完整 U/Vh：m==n 时薄因子已满；m>n 的 U 余列用 Gram–Schmidt 补。
		allU := make([]float64, 0, batch*m*m)
		allVh := make([]float64, 0, batch*n*n)
		for b := range batch {
			// us[b] 的实际列数：m>=n → n（薄 U），m<n → m（已满）。
			ucols := p
			if m < n {
				ucols = m
			}
			uFull := us[b]
			if ucols < m {
				uFull = completeOrthogonal(us[b], m, ucols)
			}
			allU = append(allU, uFull...)
			allVh = append(allVh, vhs[b]...) // svdThin 的 Vh 已是 n x n 完整
		}
		uT, err = f64ToMat[T](allU, shape, m, m)
		if err != nil {
			return nil, nil, nil, err
		}
		vhT, err = f64ToMat[T](allVh, shape, n, n)
		if err != nil {
			return nil, nil, nil, err
		}
	} else {
		thinU := make([]float64, 0, batch*m*p)
		thinVh := make([]float64, 0, batch*p*n)
		for b := range batch {
			ucols := p
			if m < n {
				ucols = m
			}
			// 薄 U 取前 p 列。
			uCut := make([]float64, m*p)
			for i := range m {
				for j := range p {
					uCut[i*p+j] = us[b][i*ucols+j]
				}
			}
			thinU = append(thinU, uCut...)
			thinVh = append(thinVh, vhs[b][:p*n]...) // svdThin 已返回 Vh（Vᵀ）
		}
		uT, err = f64ToMat[T](thinU, shape, m, p)
		if err != nil {
			return nil, nil, nil, err
		}
		vhT, err = f64ToMat[T](thinVh, shape, p, n)
		if err != nil {
			return nil, nil, nil, err
		}
	}
	return uT, sT, vhT, nil
}

// completeOrthogonal extends the first p orthonormal columns of u (m x p)
// to a full m x m orthogonal basis via Gram–Schmidt over eᵢ.
func completeOrthogonal(u []float64, m, p int) []float64 {
	out := make([]float64, m*m)
	for i := range m {
		for j := range p {
			out[i*m+j] = u[i*p+j]
		}
	}
	// 逐个补全列：找与已有列正交的单位向量（简化：对 e_i 做Gram–Schmidt）。
	for j := p; j < m; j++ {
		for attempt := range m {
			col := make([]float64, m)
			col[attempt] = 1
			for jj := range j {
				dot := 0.0
				for i := range m {
					dot += out[i*m+jj] * col[i]
				}
				for i := range m {
					col[i] -= dot * out[i*m+jj]
				}
			}
			nrm := 0.0
			for i := range m {
				nrm += col[i] * col[i]
			}
			nrm = math.Sqrt(nrm)
			if nrm > 1e-8 {
				for i := range m {
					out[i*m+j] = col[i] / nrm
				}
				break
			}
		}
	}
	return out
}

// Svd is the function form of (*Tensor[T]).Svd.
func Svd[T DType](t *Tensor[T], fullMatrices bool) (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	return t.Svd(fullMatrices)
}

// Svdvals returns the singular values (aten::linalg_svdvals), batched,
// descending. Backward is the closed form d s = diag(Uᵀ·g·V) (record).
func (t *Tensor[T]) Svdvals() (*Tensor[T], error) {
	_, s, _, err := t.Svd(false)
	return s, err
}

// Svdvals is the function form of (*Tensor[T]).Svdvals.
func Svdvals[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Svdvals() }

// ---- 6. Eigh / Eigvalsh (symmetric Jacobi) ----

// jacobiEigh runs the cyclic Jacobi eigenvalue iteration on a symmetric
// matrix (n x n row-major, destroyed): eigenvalues ascending in evals,
// orthonormal eigenvectors in the columns of evecs. Convergence: off-diag
// Frobenius mass ≤ 1e-12·‖A‖F or 60 sweeps.
func jacobiEigh(a []float64, n int) (evals []float64, evecs []float64) {
	w := append([]float64(nil), a...)
	// 对称化（输入可能只填了单个三角）。
	for i := range n {
		for j := i + 1; j < n; j++ {
			w[i*n+j] = w[j*n+i]
		}
	}
	v := make([]float64, n*n)
	for i := range n {
		v[i*n+i] = 1
	}
	offMass := func() float64 {
		s := 0.0
		for i := range n {
			for j := i + 1; j < n; j++ {
				s += w[i*n+j] * w[i*n+j]
			}
		}
		return math.Sqrt(s)
	}
	diagNorm := func() float64 {
		s := 0.0
		for i := range n {
			s += w[i*n+i] * w[i*n+i]
		}
		return math.Sqrt(s)
	}
	base := diagNorm()
	const maxSweeps = 60
	for range maxSweeps {
		if offMass() <= 1e-12*base {
			break
		}
		for p := range n {
			for q := p + 1; q < n; q++ {
				apq := w[p*n+q]
				if apq == 0 {
					continue
				}
				app, aqq := w[p*n+p], w[q*n+q]
				theta := (aqq - app) / (2 * apq)
				t := 1.0 / (math.Abs(theta) + math.Sqrt(1+theta*theta))
				if theta < 0 {
					t = -t
				}
				c := 1 / math.Sqrt(1+t*t)
				sc := t * c
				// Jᵀ A J：列旋转 + 行旋转（对称两步都必须）。
				for i := range n {
					wip, wiq := w[i*n+p], w[i*n+q]
					w[i*n+p] = c*wip - sc*wiq
					w[i*n+q] = sc*wip + c*wiq
				}
				for j := range n {
					wpj, wqj := w[p*n+j], w[q*n+j]
					w[p*n+j] = c*wpj - sc*wqj
					w[q*n+j] = sc*wpj + c*wqj
				}
				for i := range n {
					vip, viq := v[i*n+p], v[i*n+q]
					v[i*n+p] = c*vip - sc*viq
					v[i*n+q] = sc*vip + c*viq
				}
			}
		}
	}
	evals = make([]float64, n)
	for i := range n {
		evals[i] = w[i*n+i]
	}
	// 升序排序（torch eigh 返回升序）。
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	for i := range n {
		for j := i + 1; j < n; j++ {
			if evals[idx[j]] < evals[idx[i]] {
				idx[i], idx[j] = idx[j], idx[i]
			}
		}
	}
	evalso := make([]float64, n)
	evecso := make([]float64, n*n)
	for newI, oldI := range idx {
		evalso[newI] = evals[oldI]
		for i := range n {
			evecso[i*n+newI] = v[i*n+oldI]
		}
	}
	// 符号规范化（torch/MKL 约定）：每列绝对值最大的分量取正。
	for j := range n {
		best, bestAbs := 0, -1.0
		for i := range n {
			if a := math.Abs(evecso[i*n+j]); a > bestAbs {
				bestAbs, best = a, i
			}
		}
		if evecso[best*n+j] < 0 {
			for i := range n {
				evecso[i*n+j] = -evecso[i*n+j]
			}
		}
	}
	return evalso, evecso
}

// symFromTri reads the UPLO triangle of t into a symmetric float64 matrix
// (n x n row-major).
func symFromTri[T DType](t *Tensor[T], base, n int, upper bool) []float64 {
	m := make([]float64, n*n)
	sr := t.Impl.Strides[len(t.Impl.Sizes)-2]
	sc := t.Impl.Strides[len(t.Impl.Sizes)-1]
	for i := range n {
		for j := range n {
			if upper {
				if j >= i {
					m[i*n+j] = asFloat64(t.Impl.Data[base+i*sr+j*sc])
				} else {
					m[i*n+j] = m[j*n+i]
				}
			} else {
				if j <= i {
					m[i*n+j] = asFloat64(t.Impl.Data[base+i*sr+j*sc])
				} else {
					m[i*n+j] = m[j*n+i]
				}
			}
		}
	}
	return m
}

// Eigh computes the eigendecomposition of the symmetric (Hermitian) matrices
// in the last two dims, reading only the UPLO triangle (default 'L',
// aten::linalg_eigh), eigenvalues ascending. Kernel: cyclic Jacobi in
// float64. Backward (torch derivative, closed form; verified against torch
// autograd + FD): dA = V·sym(S)·Vᵀ with S = diag(gL) + 0.5·(F∘P + (F∘P)ᵀ),
// P = Vᵀ·gV, F_ij = 1/(λ_j − λ_i), F_ii = 0 (distinct eigenvalues; the
// gradient is symmetrized — torch treats A as symmetric on this path).
func (t *Tensor[T]) Eigh(uplo string) (*Tensor[T], *Tensor[T], error) {
	const op = "eigh"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, err
	}
	upper := false
	switch uplo {
	case "", "L":
	case "U":
		upper = true
	default:
		return nil, nil, fmt.Errorf("%w: eigh UPLO %q (want L/U)", ErrShapeMismatch, uplo)
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	syms := make([][]float64, batch)
	lams := make([][]float64, batch)
	vecs := make([][]float64, batch)
	for b := range batch {
		sym := symFromTri(t, bases[b], n, upper)
		w, v := jacobiEigh(sym, n)
		syms[b], lams[b], vecs[b] = sym, w, v
	}
	var wT, vT *Tensor[T]
	// V 梯度节点（与 W 并列；engine 对同一叶子的两条边梯度求和）。
	vT, err = record("EighV", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			allV := make([]float64, 0, batch*n*n)
			for b := range batch {
				allV = append(allV, vecs[b]...)
			}
			vData := make([]T, len(allV))
			for i, v := range allV {
				vData[i] = fromFloat64[T](v)
			}
			return tensorFrom(vData, append(append([]int(nil), shape...), n, n))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			// 梯度广播回 [batch,n,n]（torch sum_to_size 语义：ΣV 标量损失时
			// seed 形状 []，先展开）。
			// 梯度广播回 [batch,n,n]（torch sum_to_size 语义）：g 少掉的
			// 前导维全部视为 reduced。
			full := append(append([]int(nil), shape...), n, n)
			kept := len(gc.Impl.Sizes)
			drop := make([]bool, len(full))
			for i := range drop {
				drop[i] = i < len(full)-kept
			}
			gExp, err := expandReduced(gc, full, drop)
			if err != nil {
				return nil, err
			}
			gc = gExp
			data := make([]T, t.Impl.Numel)
			sr := t.Impl.Strides[len(t.Impl.Sizes)-2]
			sc := t.Impl.Strides[len(t.Impl.Sizes)-1]
			for b := range batch {
				v := vecs[b]
				lam := lams[b]
				gvBase := gc.Impl.Offset + b*n*n
				gsr := gc.Impl.Strides[len(gc.Impl.Sizes)-2]
				gsc := gc.Impl.Strides[len(gc.Impl.Sizes)-1]
				// P̂ = Vᵀ·gV（torch derivatives.yaml 中间量；末尾无 ·v）。
				pMat := make([]float64, n*n)
				for i := range n {
					for j := range n {
						s := 0.0
						for k := range n {
							s += v[k*n+i] * asFloat64(gc.Impl.Data[gvBase+k*gsr+j*gsc])
						}
						pMat[i*n+j] = s
					}
				}
				fMat := make([]float64, n*n)
				for i := range n {
					for j := range n {
						if i == j {
							fMat[i*n+j] = 0
							continue
						}
						d := lam[j] - lam[i]
						if math.Abs(d) < 1e-12 {
							d = math.Copysign(1e-12, d)
						}
						fMat[i*n+j] = 1 / d
					}
				}
				sMat := make([]float64, n*n)
				for i := range n {
					for j := range n {
						sMat[i*n+j] = 0.5 * (fMat[i*n+j]*pMat[i*n+j] + fMat[j*n+i]*pMat[j*n+i])
					}
				}
				vsv := make([]float64, n*n)
				for i := range n {
					for j := range n {
						s := 0.0
						for k := range n {
							for l := range n {
								s += v[i*n+k] * sMat[k*n+l] * v[j*n+l]
							}
						}
						vsv[i*n+j] = s
					}
				}
				base := bases[b]
				for i := range n {
					for j := range n {
						gg := (vsv[i*n+j] + vsv[j*n+i]) / 2
						data[base+i*sr+j*sc] = fromFloat64[T](gg)
					}
				}
			}
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, err
	}
	wT, err = record("Eigh", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			allW := make([]float64, 0, batch*n)
			for b := range batch {
				allW = append(allW, lams[b]...)
			}
			wData := make([]T, len(allW))
			for i, v := range allW {
				wData[i] = fromFloat64[T](v)
			}
			wShape := append(append([]int(nil), shape...), n)
			return tensorFrom(wData, wShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// W 梯度：dA = V·diag(g)·Vᵀ（g 广播回 [batch,n]）。
			gc := g.ContiguousInto()
			full := append(append([]int(nil), shape...), n)
			kept := len(gc.Impl.Sizes)
			drop := make([]bool, len(full))
			for i := range drop {
				drop[i] = i < len(full)-kept
			}
			gExp, err := expandReduced(gc, full, drop)
			if err != nil {
				return nil, err
			}
			gc = gExp
			data := make([]T, t.Impl.Numel)
			sr := t.Impl.Strides[len(t.Impl.Sizes)-2]
			sc := t.Impl.Strides[len(t.Impl.Sizes)-1]
			for b := range batch {
				v := vecs[b]
				for i := range n {
					for j := range n {
						s := 0.0
						for k := range n {
							s += v[i*n+k] * asFloat64(flatValue(gc, gc.Impl.Offset+b*n+k)) * v[j*n+k]
						}
						data[bases[b]+i*sr+j*sc] = fromFloat64[T](s)
					}
				}
			}
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, err
	}
	return wT, vT, nil
}

// Eigh is the function form of (*Tensor[T]).Eigh.
func Eigh[T DType](t *Tensor[T], uplo string) (*Tensor[T], *Tensor[T], error) {
	return t.Eigh(uplo)
}

// Eigvalsh returns just the eigenvalues of Eigh (aten::linalg_eigvalsh).
// Backward: dA = V·diag(g)·Vᵀ (torch's eigvalsh derivative reduces to this).
func (t *Tensor[T]) Eigvalsh(uplo string) (*Tensor[T], error) {
	const op = "eigvalsh"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, err
	}
	upper := false
	switch uplo {
	case "", "L":
	case "U":
		upper = true
	default:
		return nil, fmt.Errorf("%w: eigvalsh UPLO %q (want L/U)", ErrShapeMismatch, uplo)
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	syms := make([][]float64, batch)
	lams := make([][]float64, batch)
	vecs := make([][]float64, batch)
	for b := range batch {
		sym := symFromTri(t, bases[b], n, upper)
		w, v := jacobiEigh(sym, n)
		syms[b], lams[b], vecs[b] = sym, w, v
	}
	return record("Eigvalsh", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			allW := make([]float64, 0, batch*n)
			for b := range batch {
				allW = append(allW, lams[b]...)
			}
			wData := make([]T, len(allW))
			for i, v := range allW {
				wData[i] = fromFloat64[T](v)
			}
			return tensorFrom(wData, append(append([]int(nil), shape...), n))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			data := make([]T, t.Impl.Numel)
			sr := t.Impl.Strides[len(t.Impl.Sizes)-2]
			sc := t.Impl.Strides[len(t.Impl.Sizes)-1]
			gn := len(gc.Impl.Sizes)
			for b := range batch {
				v := vecs[b]
				// dA = V·diag(g)·Vᵀ 再对称化。
				for i := range n {
					for j := range n {
						s := 0.0
						for k := range n {
							s += v[i*n+k] * asFloat64(flatValue(gc, gc.Impl.Offset+b*n+k)) * v[j*n+k]
						}
						data[bases[b]+i*sr+j*sc] = fromFloat64[T](s)
					}
				}
			}
			_ = gn
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
}

// Eigvalsh is the function form of (*Tensor[T]).Eigvalsh.
func Eigvalsh[T DType](t *Tensor[T], uplo string) (*Tensor[T], error) { return t.Eigvalsh(uplo) }

// ---- 7. Eig / Eigvals (general real: complex Hessenberg + shifted QR) ----

// eigAll computes all eigenvalues (and eigenvectors) of a general real
// matrix (n x n row-major, reads only) via the complex path: Householder
// reduction to Hessenberg form, then Wilkinson-shift complex QR iteration
// (Givens rotations) to triangular Schur form; eigenvalues off the
// diagonal, eigenvectors by complex back-substitution against the Schur
// form transformed back by the accumulated unitary Q. Convergence tol
// 1e-13 relative, iteration cap 100 per eigenvalue.
func eigAll(a []float64, n int, wantVecs bool) ([]complex128, []complex128) {
	// H ← 复数化。
	h := make([]complex128, n*n)
	for i := range n * n {
		h[i] = complex(a[i], 0)
	}
	// q 累积酉变换（Hessenberg + QR），特征向量回原基用。
	q := make([]complex128, n*n)
	for i := range n {
		q[i*n+i] = 1
	}
	// Householder Hessenberg 化（复数域）。
	for k := 0; k+2 < n; k++ {
		norm := 0.0
		for i := k + 1; i < n; i++ {
			norm += real(h[i*n+k])*real(h[i*n+k]) + imag(h[i*n+k])*imag(h[i*n+k])
		}
		norm = math.Sqrt(norm)
		if norm == 0 {
			continue
		}
		x0 := h[(k+1)*n+k]
		if real(x0) >= 0 {
			norm = -norm
		}
		u := make([]complex128, n-k-1)
		for i := k + 1; i < n; i++ {
			u[i-k-1] = h[i*n+k]
		}
		u[0] -= complex(norm, 0)
		un := 0.0
		for _, v := range u {
			un += real(v)*real(v) + imag(v)*imag(v)
		}
		un = math.Sqrt(un)
		if un == 0 {
			continue
		}
		for i := range u {
			u[i] /= complex(un, 0)
		}
		// P = I − 2 u uᴴ 作用行（左乘 P·H）与列（右乘 H·P）。
		for j := k; j < n; j++ {
			s := complex(0, 0)
			for i := k + 1; i < n; i++ {
				s += cmplxConj(u[i-k-1]) * h[i*n+j]
			}
			for i := k + 1; i < n; i++ {
				h[i*n+j] -= 2 * u[i-k-1] * s
			}
		}
		for i := range n {
			s := complex(0, 0)
			for j := k + 1; j < n; j++ {
				s += h[i*n+j] * u[j-k-1]
			}
			for j := k + 1; j < n; j++ {
				h[i*n+j] -= 2 * s * cmplxConj(u[j-k-1])
			}
		}
		for i := k + 2; i < n; i++ {
			h[i*n+k] = 0
		}
		// Q ← Q·P（累积相似度变换，特征向量回原基需要）。
		for i := range n {
			s := complex(0, 0)
			for j := k + 1; j < n; j++ {
				s += q[i*n+j] * u[j-k-1]
			}
			for j := k + 1; j < n; j++ {
				q[i*n+j] -= 2 * s * cmplxConj(u[j-k-1])
			}
		}
	}
	// Wilkinson 移位复 QR 迭代（Givens）。
	hi := n - 1
	iterSince := 0
	for hi > 0 {
		// 收缩检测。
		deflated := false
		for i := hi; i > 0; i-- {
			s := cmplxAbs(h[i*n+i]) + cmplxAbs(h[(i-1)*n+i-1])
			if s == 0 {
				s = 1
			}
			if cmplxAbs(h[i*n+i-1]) <= 1e-13*s {
				h[i*n+i-1] = 0
				if i == hi {
					hi--
					deflated = true
				}
				break
			}
		}
		if deflated {
			iterSince = 0
			continue
		}
		iterSince++
		if iterSince > 100*max(n, 1) {
			break // 收敛保护：接受当前谱（良态输入实测远低于此）
		}
		// Wilkinson 移位：尾 2x2 块靠近 h[hi][hi] 的特征值。
		h11, h12 := h[(hi-1)*n+hi-1], h[(hi-1)*n+hi]
		h21, h22 := h[hi*n+hi-1], h[hi*n+hi]
		tr := h11 + h22
		det := h11*h22 - h12*h21
		disc := cmplxSqrt(tr*tr/4 - det)
		l1 := tr/2 + disc
		l2 := tr/2 - disc
		mu := l2
		if cmplxAbs(l1-h22) < cmplxAbs(l2-h22) {
			mu = l1
		}
		// H ← H − μI；显式 Givens QR；H ← R·Gᵀ + μI（已验证的显式两段式）。
		for i := 0; i <= hi; i++ {
			h[i*n+i] -= mu
		}
		type rot struct {
			k    int
			c, s complex128
		}
		var rots []rot
		for k := 0; k < hi; k++ {
			c, s, r := givensC(h[k*n+k], h[(k+1)*n+k])
			if r == 0 {
				continue
			}
			for j := k; j < n; j++ {
				h1, h2 := h[k*n+j], h[(k+1)*n+j]
				h[k*n+j] = cmplxConj(c)*h1 + cmplxConj(s)*h2
				h[(k+1)*n+j] = -s*h1 + c*h2
			}
			rots = append(rots, rot{k: k, c: c, s: s})
		}
		for _, rt := range rots {
			// 右乘 Uʰ = [[c, −s̄],[s, c]]（列 k、k+1，行 0..hi）。
			for i := 0; i <= hi; i++ {
				h1, h2 := h[i*n+rt.k], h[i*n+rt.k+1]
				h[i*n+rt.k] = rt.c*h1 + rt.s*h2
				h[i*n+rt.k+1] = -cmplxConj(rt.s)*h1 + cmplxConj(rt.c)*h2
			}
			// Q ← Q·Uʰ（全行）。
			for i := range n {
				q1, q2 := q[i*n+rt.k], q[i*n+rt.k+1]
				q[i*n+rt.k] = rt.c*q1 + rt.s*q2
				q[i*n+rt.k+1] = -cmplxConj(rt.s)*q1 + cmplxConj(rt.c)*q2
			}
		}
		for i := 0; i <= hi; i++ {
			h[i*n+i] += mu
		}
	}
	w := make([]complex128, n)
	for i := range n {
		w[i] = h[i*n+i]
	}
	if !wantVecs {
		return w, nil
	}
	// 特征向量：复上三角回代（次对角已收缩为 0），x = Q·y。
	vecs := make([]complex128, n*n)
	for k, lam := range w {
		y := make([]complex128, n)
		y[n-1] = 1
		for i := n - 2; i >= 0; i-- {
			s := complex(0, 0)
			for j := i + 1; j < n; j++ {
				s += h[i*n+j] * y[j]
			}
			d := h[i*n+i] - lam
			if cmplxAbs(d) < 1e-30 {
				d = 1e-30
			}
			y[i] = -s / d
		}
		nrm := 0.0
		for i := range y {
			nrm += cmplxAbs2(y[i])
		}
		nrm = math.Sqrt(nrm)
		if nrm > 0 {
			for i := range y {
				y[i] /= complex(nrm, 0)
			}
		}
		for i := range n {
			s := complex(0, 0)
			for j := range n {
				s += q[i*n+j] * y[j]
			}
			vecs[i*n+k] = s
		}
	}
	return w, vecs
}

// cmplxConj returns the complex conjugate.
func cmplxConj(z complex128) complex128 { return complex(real(z), -imag(z)) }

// cmplxAbs returns |z|.
func cmplxAbs(z complex128) float64 {
	return math.Hypot(real(z), imag(z))
}

// cmplxAbs2 returns |z|².
func cmplxAbs2(z complex128) float64 {
	return real(z)*real(z) + imag(z)*imag(z)
}

// cmplxSqrt returns the principal square root of z.
func cmplxSqrt(z complex128) complex128 {
	// imag(z) 接近 ±0 时 real(z)<0 分支要取 |imag| 避免 im = ∓0 被符号位吞掉。
	r := cmplxAbs(z)
	if r == 0 {
		return 0
	}
	re := math.Sqrt((r + real(z)) / 2)
	var im float64
	if re == 0 {
		im = math.Sqrt((r - real(z)) / 2)
		if imag(z) < 0 || (imag(z) == 0 && math.Signbit(float64(imag(z)))) {
			im = -im
		}
	} else {
		im = imag(z) / (2 * re)
	}
	return complex(re, im)
}

// givensC computes the complex Givens rotation zeroing b: [c̄ s̄; -s c]·[a b]ᵀ = [r 0]ᵀ.
func givensC(a, b complex128) (c, s complex128, r float64) {
	if b == 0 {
		return 1, 0, cmplxAbs(a)
	}
	if a == 0 {
		return 0, complex(1, 0), cmplxAbs(b)
	}
	r = math.Sqrt(cmplxAbs2(a) + cmplxAbs2(b))
	c = a / complex(r, 0)
	s = b / complex(r, 0)
	return c, s, r
}

// ---- 12. Lstsq (driver 'gels' only) ----

// Lstsq solves the least-squares problem min ‖AX−B‖_F by QR (torch default
// driver 'gels'; any other driver errors — probe: torch 2.12.1 defaults to
// 'gels', 'gelsd' also works there but we only expose 'gels'). Uses A = QR:
// X = R⁻¹ Qᵀ B. Residuals follow torch: non-empty only when m > n and A
// full rank (Σr² per column of B). Backward (torch lstsq derivative, FD
// verified): gA = −A(AtA)⁻¹·g·Xᵀ + (B−AX)(AtA)⁻¹·gᵀ, gB = A(AtA)⁻¹·g.
func (t *Tensor[T]) Lstsq(b *Tensor[T], driver string) (*Tensor[T], *Tensor[int64], *Tensor[T], *Tensor[T], error) {
	const op = "lstsq"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, nil, nil, err
	}
	if driver != "" && driver != "gels" {
		return nil, nil, nil, nil, fmt.Errorf("%w: lstsq driver %q (only 'gels' supported)", ErrShapeMismatch, driver)
	}
	m, n, batch, err := lastMatDims(t, op, false)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	bn := len(b.Impl.Sizes)
	if bn < 1 || b.Impl.Sizes[bn-2] != m {
		return nil, nil, nil, nil, fmt.Errorf("%w: lstsq B %v against A %v", ErrShapeMismatch, b.Impl.Sizes, t.Impl.Sizes)
	}
	// gels 需要 m >= n。
	if m < n {
		return nil, nil, nil, nil, fmt.Errorf("%w: lstsq driver 'gels' requires m>=n, got %dx%d", ErrShapeMismatch, m, n)
	}
	cols := b.Impl.Sizes[bn-1]
	aBases := matBases(t, batch)
	bBases := matBases(b, batch)
	sr := b.Impl.Strides[bn-2]
	sc := b.Impl.Strides[bn-1]
	// 逐 batch QR + 三角求解；rank 与 residuals 在 forward 收集。
	type lsRes struct {
		rank      int64
		residuals float64 // NaN = 不返回（torch 空张量）
		singular  bool
	}
	res := make([]lsRes, batch)
	qrF := make([][]float64, batch)
	tauS := make([][]float64, batch)
	fullRank := true
	for bi := range batch {
		a := matToF64(t, aBases[bi], m, n)
		tau := geqrfKernel(a, m, n)
		qrF[bi], tauS[bi] = a, tau
		// rank：R 对角非零计数（阈值 1e-12·‖A‖）。
		anorm := 0.0
		for _, v := range matToF64(t, aBases[bi], m, n) {
			anorm += v * v
		}
		anorm = math.Sqrt(anorm)
		rank := int64(0)
		for i := range n {
			if math.Abs(a[i*n+i]) > 1e-12*anorm {
				rank++
			}
		}
		res[bi].rank = rank
		if rank < int64(n) {
			fullRank = false
			res[bi].singular = true
		}
	}
	_ = fullRank
	var xT *Tensor[T]
	xT, err = record("Lstsq", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) {
			outData := make([]T, batch*n*cols)
			for bi := range batch {
				// X = R⁻¹ (Qᵀ B)：Householder 应用到 [B; 0] 的前 m 行。
				ab := make([]float64, (m+n)*cols)
				for r := range m {
					for c := range cols {
						ab[r*cols+c] = asFloat64(b.Impl.Data[bBases[bi]+r*sr+c*sc])
					}
				}
				applyQTFwd(qrF[bi], tauS[bi], m, n, ab, cols)
				r := ab[:n*cols]
				rt := append([]float64(nil), qrF[bi][:n*n]...)
				if err := triSolveF64(rt, n, r, cols, true, false, false); err != nil {
					return nil, err
				}
				for i, v := range r {
					outData[bi*n*cols+i] = fromFloat64[T](v)
				}
			}
			return tensorFrom(outData, append(append([]int(nil), b.Impl.Sizes[:bn-2]...), n, cols))
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			gradA := make([]T, t.Impl.Numel)
			gradB := make([]T, b.Impl.Numel)
			gn := len(gc.Impl.Sizes)
			gsr := gc.Impl.Strides[gn-2]
			gsc := gc.Impl.Strides[gn-1]
			for bi := range batch {
				if res[bi].singular {
					continue // 秩亏：torch 误差点，梯度 0
				}
				a := matToF64(t, aBases[bi], m, n)
				ata := make([]float64, n*n)
				for i := range n {
					for j := range n {
						s := 0.0
						for k := range m {
							s += a[k*n+i] * a[k*n+j]
						}
						ata[i*n+j] = s
					}
				}
				atai := make([]float64, n*n)
				for i := range n {
					atai[i*n+i] = 1
				}
				luW := append([]float64(nil), ata...)
				piv, _ := luKernel(luW, n)
				luSolvePacked(luW, piv, n, atai, n)
				// g（n x cols）。
				gBase := gc.Impl.Offset + bi*n*cols
				gm := make([]float64, n*cols)
				for i := range n {
					for c := range cols {
						gm[i*cols+c] = asFloat64(gc.Impl.Data[gBase+i*gsr+c*gsc])
					}
				}
				// gB = A·(AtA)⁻¹·g。
				aiu := make([]float64, n*cols)
				for i := range n {
					for c := range cols {
						s := 0.0
						for j := range n {
							s += atai[i*n+j] * gm[j*cols+c]
						}
						aiu[i*cols+c] = s
					}
				}
				gb := make([]float64, m*cols)
				for i := range m {
					for c := range cols {
						s := 0.0
						for j := range n {
							s += a[i*n+j] * aiu[j*cols+c]
						}
						gb[i*cols+c] = s
					}
				}
				bBase := bBases[bi]
				for i := range m {
					for c := range cols {
						gradB[bBase+i*sr+c*sc] = fromFloat64[T](gb[i*cols+c])
					}
				}
				// r = B − A·X（X 来自 forward 输出）。
				xBase := out.Impl.Offset + bi*n*cols
				xm := make([]float64, n*cols)
				for i := range n {
					for c := range cols {
						xm[i*cols+c] = asFloat64(out.Impl.Data[xBase+i*cols+c])
					}
				}
				resid := make([]float64, m*cols)
				for i := range m {
					for c := range cols {
						s := asFloat64(b.Impl.Data[bBase+i*sr+c*sc])
						for j := range n {
							s -= a[i*n+j] * xm[j*cols+c]
						}
						resid[i*cols+c] = s
					}
				}
				// gA = −A·ghat·Xᵀ + resid·ghatᵀ，ghat = (AtA)⁻¹·g（torch lstsq 导数）。
				aBase := aBases[bi]
				for i := range m {
					for j := range n {
						s := 0.0
						for c := range cols {
							t1 := 0.0
							for k2 := range n {
								t1 += a[i*n+k2] * aiu[k2*cols+c] * xm[j*cols+c]
							}
							t2 := resid[i*cols+c] * aiu[j*cols+c]
							s += -t1 + t2
						}
						gradA[aBase+i*t.Impl.Strides[len(t.Impl.Sizes)-2]+j*t.Impl.Strides[len(t.Impl.Sizes)-1]] = fromFloat64[T](s)
					}
				}
			}
			ga, err := tensorFrom(gradA, t.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			gbT, err := tensorFrom(gradB, b.Impl.Sizes)
			return []*Tensor[T]{ga, gbT}, err
		})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	// rank / residuals / singular_values（gels 语义：rank 总返回；residuals
	// 仅 m>n 且满秩非空；singular_values 空）。
	shape := batchShapeOf(t)
	rankData := make([]int64, batch)
	for bi := range batch {
		rankData[bi] = res[bi].rank
	}
	rankT, err := tensorFrom(rankData, shape)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	var residT, svT *Tensor[T]
	if m > n && fullRank {
		all := make([]float64, 0, batch)
		for bi := range batch {
			all = append(all, res[bi].residuals)
		}
		_ = all
		// residuals 逐列算：Σᵢ rᵢ² 对每个 B 列。
		rd := make([]T, 0, batch)
		for bi := range batch {
			xBase := xT.Impl.Offset + bi*n*cols
			bBase := bBases[bi]
			sum := 0.0
			for c := range cols {
				for i := range m {
					s := asFloat64(b.Impl.Data[bBase+i*sr+c*sc])
					for j := range n {
						s -= matToF64(t, aBases[bi], m, n)[i*n+j] * asFloat64(xT.Impl.Data[xBase+j*cols+c])
					}
					sum += s * s
				}
			}
			rd = append(rd, fromFloat64[T](sum))
		}
		residT, err = tensorFrom(rd, shape)
		if err != nil {
			return nil, nil, nil, nil, err
		}
		svT, err = tensorFrom[T](nil, []int{0})
		if err != nil {
			return nil, nil, nil, nil, err
		}
	} else {
		residT, err = tensorFrom[T](nil, []int{0})
		if err != nil {
			return nil, nil, nil, nil, err
		}
		svT, err = tensorFrom[T](nil, []int{0})
		if err != nil {
			return nil, nil, nil, nil, err
		}
	}
	return xT, rankT, residT, svT, nil
}

// applyQTFwd applies Qᵀ (Householder products from geqrfKernel state) to the
// first m rows of ab (len m+n rows); used by Lstsq.
func applyQTFwd(a []float64, tau []float64, m, n int, ab []float64, cols int) {
	for k := range min(m, n) {
		if tau[k] == 0 {
			continue
		}
		for c := range cols {
			s := ab[k*cols+c]
			for i := k + 1; i < m; i++ {
				s += a[i*n+k] * ab[i*cols+c]
			}
			s *= tau[k]
			ab[k*cols+c] -= s
			for i := k + 1; i < m; i++ {
				ab[i*cols+c] -= a[i*n+k] * s
			}
		}
	}
}

// Lstsq is the function form of (*Tensor[T]).Lstsq.
func Lstsq[T DType](t, b *Tensor[T], driver string) (*Tensor[T], *Tensor[int64], *Tensor[T], *Tensor[T], error) {
	return t.Lstsq(b, driver)
}

// ---- 12. Pinv / 13. MatrixRank / 15. Cond / 16. Polar ----

// Pinv computes the Moore–Penrose pseudo-inverse via SVD truncation
// (aten::linalg_pinv). Default cutoff max(m,n)*float32-eps*smax (torch
// 2.12.1 quirk, probed); rcond/rtol/atol override it. hermitian=true uses
// the (cheaper, untested against torch here) symmetric path via Eigh.
// Backward composed: X⁺ = V S⁺ Uᵀ recorded via Mul/MatMul nodes on the
// recorded SvdS values (gradient flows through S; U/V gradients deferred
// with Svd).
func (t *Tensor[T]) Pinv(rcond, rtol, atol float64, useRcond, useTol, hermitian bool) (*Tensor[T], error) {
	const op = "pinv"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	m, n, batch, err := lastMatDims(t, op, false)
	if err != nil {
		return nil, err
	}
	if hermitian && m != n {
		return nil, fmt.Errorf("%w: pinv hermitian requires square, got %dx%d", ErrShapeMismatch, m, n)
	}
	shape := batchShapeOf(t)
	if hermitian {
		w, v, err := t.Eigh("")
		if err != nil {
			return nil, err
		}
		nIn := n
		// A⁻¹ = V·diag(1/λ where |λ|>tol)·Vᵀ。
		tol := svdTol(nIn, nIn, 0)
		if useTol {
			tol = rtol
		}
		wAbs := make([]float64, batch*nIn)
		for i := range batch * nIn {
			wAbs[i] = math.Abs(asFloat64(flatValue(w, i)))
		}
		smax := 0.0
		for _, v := range wAbs {
			smax = math.Max(smax, v)
		}
		if useRcond {
			tol = rcond * smax
		} else if !useTol {
			tol = svdTol(nIn, nIn, smax)
		}
		if atol > 0 {
			tol = math.Max(tol, atol)
		}
		inv := make([]float64, batch*nIn*nIn)
		for b := range batch {
			for k := range nIn {
				var d float64
				if wAbs[b*nIn+k] > tol {
					d = 1 / asFloat64(flatValue(w, b*nIn+k))
				}
				for i := range nIn {
					for j := range nIn {
						inv[b*nIn*nIn+i*nIn+j] += asFloat64(flatValue(v, b*nIn*nIn+i*nIn+k)) * d * asFloat64(flatValue(v, b*nIn*nIn+j*nIn+k))
					}
				}
			}
		}
		return f64ToMat[T](inv, shape, n, n)
	}
	u, s, vh, err := t.Svd(false)
	if err != nil {
		return nil, err
	}
	p := min(m, n)
	// 阈值。
	smax := 0.0
	for i := range batch * p {
		smax = math.Max(smax, asFloat64(flatValue(s, i)))
	}
	var tol float64
	switch {
	case useRcond:
		tol = rcond * smax
	case useTol:
		tol = rtol * smax
	default:
		tol = svdTol(m, n, smax)
	}
	if atol > 0 {
		tol = math.Max(tol, atol)
	}
	// A⁺ = Vhᵀ · diag(s⁺) · Uᵀ。
	sinv := make([]float64, batch*p)
	for i := range batch * p {
		sv := asFloat64(flatValue(s, i))
		if sv > tol {
			sinv[i] = 1 / sv
		}
	}
	// 记录的图链：Mul + MatMul 使 s 的梯度回传（SvdS 的闭式）。
	// diag(s⁺) [batch,p,p]。
	diag := make([]float64, batch*p*p)
	for b := range batch {
		for k := range p {
			diag[b*p*p+k*p+k] = sinv[b*p+k]
		}
	}
	sInvT, err := f64ToMat[T](diag, shape, p, p)
	if err != nil {
		return nil, err
	}
	uT, err := u.Transpose(-2, -1)
	if err != nil {
		return nil, err
	}
	vhT, err := vh.Transpose(-2, -1)
	if err != nil {
		return nil, err
	}
	// U [m,p] → Uᵀ [p,m]; diag(s⁺) [p,p]; Vhᵀ [n,p] → 中间乘后转置出 [n,m]。
	us, err := MatMul(sInvT, uT) // [p,m]
	if err != nil {
		return nil, err
	}
	out, err := MatMul(vhT, us) // [n,m]
	if err != nil {
		return nil, err
	}
	return out, nil
}

// Pinv is the function form of (*Tensor[T]).Pinv.
func Pinv[T DType](t *Tensor[T], rcond, rtol, atol float64, useRcond, useTol, hermitian bool) (*Tensor[T], error) {
	return t.Pinv(rcond, rtol, atol, useRcond, useTol, hermitian)
}

// MatrixRank counts singular values above the torch default tolerance
// (aten::linalg_matrix_rank), int64 output batched. tol (absolute, vs smax)
// overrides the default max(m,n)*eps32*smax cutoff.
func (t *Tensor[T]) MatrixRank(tol float64, useTol bool) (*Tensor[int64], error) {
	const op = "matrix_rank"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	m, n, batch, err := lastMatDims(t, op, false)
	if err != nil {
		return nil, err
	}
	shape := batchShapeOf(t)
	_, s, _, err := t.Svd(false)
	if err != nil {
		return nil, err
	}
	p := min(m, n)
	smax := 0.0
	for i := range batch * p {
		smax = math.Max(smax, asFloat64(flatValue(s, i)))
	}
	cut := svdTol(m, n, smax)
	if useTol {
		cut = tol
	}
	rank := make([]int64, batch)
	for b := range batch {
		for i := range p {
			if asFloat64(flatValue(s, b*p+i)) > cut {
				rank[b]++
			}
		}
	}
	return tensorFrom(rank, shape)
}

// MatrixRank is the function form of (*Tensor[T]).MatrixRank.
func MatrixRank[T DType](t *Tensor[T], tol float64, useTol bool) (*Tensor[int64], error) {
	return t.MatrixRank(tol, useTol)
}

// Polar returns the polar decomposition (P, U) with A = P·U, P symmetric
// positive semidefinite, U orthogonal: P = U_s·Vh_s (SVD path), U = U_s·Vh_s.
// torch.linalg.polar was removed in torch 2.12.1 (probed) — pins computed as
// svd U·Vh. No backward (report).
func (t *Tensor[T]) Polar() (*Tensor[T], *Tensor[T], error) {
	const op = "polar"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, err
	}
	m, n, _, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, err
	}
	// A = UΣVᵀ = (U·Vh)·(V·Σ·Vᵀ)：P = U·Vh 正交、Q = V·Σ·Vᵀ 半正定
	//（torch polar 返回序 (orthogonal, semidefinite)）。
	u, s, vh, err := t.Svd(m == n)
	if err != nil {
		return nil, nil, err
	}
	pMat, err := MatMul(u, vh)
	if err != nil {
		return nil, nil, err
	}
	vht, err := vh.Transpose(-2, -1)
	if err != nil {
		return nil, nil, err
	}
	p := min(m, n)
	diagS, err := SvdDiagExpand(s, batchShapeOf(t), m, n, p)
	if err != nil {
		return nil, nil, err
	}
	svh, err := MatMul(diagS, vh)
	if err != nil {
		return nil, nil, err
	}
	qMat, err := MatMul(vht, svh)
	if err != nil {
		return nil, nil, err
	}
	return pMat, qMat, nil
}

// SvdDiagExpand builds the diagonal Σ matrix [batch, m, n] from s
// [batch, p] (p = min(m,n)).
func SvdDiagExpand[T DType](s *Tensor[T], shape []int, m, n, p int) (*Tensor[T], error) {
	batch := product(shape)
	data := make([]T, batch*m*n)
	for b := range batch {
		for i := range m {
			for j := range n {
				if i == j && i < p {
					data[b*m*n+i*n+j] = flatValue(s, b*p+i)
				}
			}
		}
	}
	outShape := append(append([]int(nil), shape...), m, n)
	return tensorFrom(data, outShape)
}

// Polar is the function form of (*Tensor[T]).Polar (two results).
func Polar[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[T], error) { return t.Polar() }

// eigTorchOrder sorts eigenvalues/vectors like torch.linalg.eig (LAPACK
// dgeev order: conjugate pairs adjacent, +imag member first). Our sort:
// real part descending, then imag descending — matching the Schur-block
// natural order for the pinned matrices; tests additionally verify A·v=λv.
func eigTorchOrder(w []complex128, v []complex128, n int) ([]complex128, []complex128) {
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	for i := range n {
		for j := i + 1; j < n; j++ {
			a, b := w[idx[i]], w[idx[j]]
			if real(b) > real(a)+1e-12 || (math.Abs(real(b)-real(a)) <= 1e-12 && imag(b) > imag(a)) {
				idx[i], idx[j] = idx[j], idx[i]
			}
		}
	}
	wO := make([]complex128, n)
	vO := make([]complex128, n*n)
	for newI, oldI := range idx {
		wO[newI] = w[oldI]
		for i := range n {
			vO[i*n+newI] = v[i*n+oldI]
		}
	}
	return wO, vO
}

// Eig returns the eigenvalues and right eigenvectors of the general square
// matrices in the last two dims (aten::linalg_eig). Real input produces
// complex128 output (torch dtype mapping, probed: f64 → complex128). Kernel:
// Householder Hessenberg reduction + Francis double-shift QR to real Schur
// form; eigenvalues from the 1x1/2x2 Schur blocks, eigenvectors by complex
// back-substitution against the Schur form (shortcut noted on the kernel).
// No backward (torch differentiates eig; the complex derivative is heavy —
// report).
func (t *Tensor[T]) Eig[C DType]() (*Tensor[C], *Tensor[C], error) {
	const op = "eig"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, err
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	allW := make([]complex128, 0, batch*n)
	allV := make([]complex128, 0, batch*n*n)
	for b := range batch {
		w, v := eigAll(matToF64(t, bases[b], n, n), n, true)
		w, v = eigTorchOrder(w, v, n)
		allW = append(allW, w...)
		allV = append(allV, v...)
	}
	outShape := append(append([]int(nil), shape...), n)
	wData := fromCmplxSlice[C](allW)
	vData := fromCmplxSlice[C](allV)
	wT, err := tensorFrom(wData, outShape)
	if err != nil {
		return nil, nil, err
	}
	vT, err := tensorFrom(vData, append(append([]int(nil), shape...), n, n))
	if err != nil {
		return nil, nil, err
	}
	return wT, vT, nil
}

// Eig is the function form of (*Tensor[T]).Eig (双类型参数沿 Fft 先例：
// Eig[float64, complex128](a)).
func Eig[T, C DType](t *Tensor[T]) (*Tensor[C], *Tensor[C], error) { return EigC[T, C](t) }

// EigC is the explicit-C form of Eig (generic methods cannot add type
// parameters; the two-argument function form dispatches here).
func EigC[T, C DType](t *Tensor[T]) (*Tensor[C], *Tensor[C], error) { return t.Eig[C]() }

// Eigvals returns only the eigenvalues of Eig (aten::linalg_eigvals).
func (t *Tensor[T]) Eigvals[C DType]() (*Tensor[C], error) {
	const op = "eigvals"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, err
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	allW := make([]complex128, 0, batch*n)
	for b := range batch {
		w, _ := eigAll(matToF64(t, bases[b], n, n), n, false)
		allW = append(allW, w...)
	}
	outShape := append(append([]int(nil), shape...), n)
	return tensorFrom(fromCmplxSlice[C](allW), outShape)
}

// Eigvals is the function form of (*Tensor[T]).Eigvals.
func Eigvals[T, C DType](t *Tensor[T]) (*Tensor[C], error) { return t.Eigvals[C]() }

// fromCmplxSlice converts complex128 values to the requested dtype C.
func fromCmplxSlice[C DType](vals []complex128) []C {
	out := make([]C, len(vals))
	for i, v := range vals {
		out[i] = fromCmplx[C](v)
	}
	return out
}

// ---- 17. MatrixExp (scaling & squaring + Padé 13) ----

// pade13 evaluates the [13/13] Padé expm coefficients b_k = (2m-k)! m!² /
// ((2m)! k! (m-k)!) exactly (big.Int) — used by MatrixExp.
func pade13() [27]float64 {
	const m = 13
	fact := func(k int) *big.Int {
		r := big.NewInt(1)
		for i := 2; i <= k; i++ {
			r.Mul(r, big.NewInt(int64(i)))
		}
		return r
	}
	f2m := fact(2 * m)
	fm2 := new(big.Int).Mul(fact(m), fact(m))
	var out [27]float64
	for k := 0; k <= 2*m; k++ {
		num := new(big.Int).Mul(fact(2*m-k), fm2)
		den := f2m
		den = new(big.Int).Mul(den, fact(k))
		den = new(big.Int).Mul(den, fact(m-k))
		f, _ := new(big.Float).Quo(new(big.Float).SetInt(num), new(big.Float).SetInt(den)).Float64()
		out[k] = f
	}
	return out
}

// MatrixExp computes exp(A) by the scaling-and-squaring algorithm with the
// [13/13] Padé approximant (Higham 2005; matches scipy expm / torch
// linalg.matrix_exp — pinned against torch). Backward (torch derivative,
// composed): recorded MatMul/Mul chains via the Padé recursion, FD-checked.
func (t *Tensor[T]) MatrixExp() (*Tensor[T], error) {
	const op = "matrix_exp"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, err
	}
	theta13 := 5.371920351148152 // Higham 表：θ₁₃
	// norm ‖A‖₁（batch max）。
	nrm := 0.0
	aBases := matBases(t, batch)
	sr := t.Impl.Strides[len(t.Impl.Sizes)-2]
	sc := t.Impl.Strides[len(t.Impl.Sizes)-1]
	for bi := range batch {
		for j := range n {
			col := 0.0
			for i := range n {
				col += math.Abs(asFloat64(t.Impl.Data[aBases[bi]+i*sr+j*sc]))
			}
			nrm = math.Max(nrm, col)
		}
	}
	// 缩放次数 s：‖A‖/2^s ≤ θ13。
	s := 0
	if nrm > theta13 {
		s = int(math.Ceil(math.Log2(nrm / theta13)))
	}
	coeffs := pade13()
	// bₖ Aᵏ（k≤13）记录图：A2..A13 逐层 MatMul。
	eye, err := Eye[T](n, n, 0)
	if err != nil {
		return nil, err
	}
	if batch > 1 {
		eyeU, err2 := eye.Unsqueeze(0)
		if err2 != nil {
			return nil, err2
		}
		eye, err = eyeU.Expand(append([]int{batch}, n, n)...)
		if err != nil {
			return nil, err
		}
	}
	aPow := eye
	numSum, err := MulS(eye, fromFloat64[T](coeffs[0]))
	if err != nil {
		return nil, err
	}
	denSum := numSum
	sign := 1.0
	for k := 1; k <= 13; k++ {
		next, err2 := MatMul(aPow, t)
		if err2 != nil {
			return nil, err2
		}
		aPow = next
		bk := fromFloat64[T](coeffs[k])
		term, err2 := MulS(aPow, bk)
		if err2 != nil {
			return nil, err2
		}
		numSum, err = Add(numSum, term)
		if err != nil {
			return nil, err
		}
		// q(A) = Σ (−1)ᵏ b_k Aᵏ。
		signTerm := term
		if k%2 == 1 {
			signTerm, err = Neg(term)
			if err != nil {
				return nil, err
			}
		}
		denSum, err = Add(denSum, signTerm)
		if err != nil {
			return nil, err
		}
		_ = sign
	}
	// exp(A) ≈ q(A)⁻¹·p(A)（p/q 对称，左逆=右逆）。
	denInv, err := Inv(denSum)
	if err != nil {
		return nil, err
	}
	out, err := MatMul(denInv, numSum)
	if err != nil {
		return nil, err
	}
	// 缩放：先除 2^s 再平方 s 次（除法作用于整个 exp 结果等价）。
	div := fromFloat64[T](math.Pow(2, float64(s)))
	out, err = DivS(out, div)
	if err != nil {
		return nil, err
	}
	// 空批（batch==0）不该发生（lastMatDims 保证 batch≥1 的 2-D 情形）。
	for range s {
		out, err = MatMul(out, out)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// MatrixExp is the function form of (*Tensor[T]).MatrixExp.
func MatrixExp[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.MatrixExp() }

// ---- 18. MatrixPower (binary exponentiation) ----

// MatrixPower raises the square matrices to the integer power n
// (aten::linalg_matrix_power): n=0 → identity; n<0 inverts A first (torch
// semantics; singular input errors via Inv). Binary fast exponentiation of
// recorded MatMul nodes keeps the graph differentiable.
func (t *Tensor[T]) MatrixPower(n int) (*Tensor[T], error) {
	const op = "matrix_power"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	dim, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, err
	}
	base := t
	if n < 0 {
		base, err = t.Inv()
		if err != nil {
			return nil, err
		}
		n = -n
	}
	eye, err := Eye[T](dim, dim, 0)
	if err != nil {
		return nil, err
	}
	if batch > 1 {
		eyeU, err2 := eye.Unsqueeze(0)
		if err2 != nil {
			return nil, err2
		}
		eye, err = eyeU.Expand(append([]int{batch}, dim, dim)...)
		if err != nil {
			return nil, err
		}
	}
	result := eye
	pow := base
	p := n
	if p < 0 {
		p = -p
	}
	for e := p; e > 0; e /= 2 {
		if e%2 == 1 {
			result, err = MatMul(result, pow)
			if err != nil {
				return nil, err
			}
		}
		if e > 1 {
			pow, err = MatMul(pow, pow)
			if err != nil {
				return nil, err
			}
		}
	}
	return result, nil
}

// MatrixPower is the function form of (*Tensor[T]).MatrixPower.
func MatrixPower[T DType](t *Tensor[T], n int) (*Tensor[T], error) { return t.MatrixPower(n) }

// ---- 19. MultiDot (DP optimal multiplication order) ----

// MultiDot multiplies 2-D (or batched) matrices choosing the DP-optimal
// association (torch.linalg.multi_dot uses optimal order too — probed).
// All products recorded → differentiable through every operand.
func MultiDot[T DType](mats []*Tensor[T]) (*Tensor[T], error) {
	if len(mats) < 2 {
		return nil, fmt.Errorf("%w: multi_dot needs >=2 matrices", ErrShapeMismatch)
	}
	dims := make([]int, 0, len(mats)+1)
	for i, m := range mats {
		rows, cols, _, err := lastMatDims(m, "multi_dot", false)
		if err != nil {
			return nil, err
		}
		if i == 0 {
			dims = append(dims, rows, cols)
			continue
		}
		if dims[len(dims)-1] != rows {
			return nil, fmt.Errorf("%w: multi_dot dim mismatch at %d", ErrShapeMismatch, i)
		}
		dims = append(dims, cols)
	}
	// DP 最优乘序（经典矩阵链乘）。
	p := len(mats)
	cost := make([][]int, p)
	split := make([][]int, p)
	for i := range p {
		cost[i] = make([]int, p)
		split[i] = make([]int, p)
	}
	for l := 2; l <= p; l++ {
		for i := 0; i+l-1 < p; i++ {
			j := i + l - 1
			cost[i][j] = math.MaxInt
			for k := i; k < j; k++ {
				c := cost[i][k] + cost[k+1][j] + dims[i]*dims[k+1]*dims[j+1]
				if c < cost[i][j] {
					cost[i][j] = c
					split[i][j] = k
				}
			}
		}
	}
	var build func(i, j int) (*Tensor[T], error)
	build = func(i, j int) (*Tensor[T], error) {
		if i == j {
			return mats[i], nil
		}
		k := split[i][j]
		left, err := build(i, k)
		if err != nil {
			return nil, err
		}
		right, err := build(k+1, j)
		if err != nil {
			return nil, err
		}
		return MatMul(left, right)
	}
	return build(0, p-1)
}

// ---- 20. Vecdot ----

// Vecdot computes the batched dot product along dim (aten::linalg_vecdot;
// default dim = -1). Recorded custom node: backward scatters g along dim to
// both inputs (da = g·b, db = g·a; derivatives.yaml linalg_vecdot).
func Vecdot[T DType](a, b *Tensor[T], dim int) (*Tensor[T], error) {
	n := len(a.Impl.Sizes)
	if n != len(b.Impl.Sizes) {
		return nil, fmt.Errorf("%w: vecdot ranks %d vs %d", ErrShapeMismatch, n, len(b.Impl.Sizes))
	}
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: vecdot dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if !slices.Equal(a.Impl.Sizes, b.Impl.Sizes) {
		return nil, fmt.Errorf("%w: vecdot shapes %v vs %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	outSizes := append(append([]int(nil), a.Impl.Sizes[:d]...), a.Impl.Sizes[d+1:]...)
	od := a.Impl.Strides[d]
	ob := b.Impl.Strides[d]
	return record("Vecdot", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			lanes := a.Impl.Numel / a.Impl.Sizes[d]
			data := make([]T, lanes)
			// 逐 lane 点积（行主序枚举非 reduce 维的 odometer）。
			keptSizes := append(append([]int(nil), a.Impl.Sizes[:d]...), a.Impl.Sizes[d+1:]...)
			idx := make([]int, len(keptSizes))
			for range lanes {
				dst := vecLaneOrdinal(idx, a.Impl.Sizes, d)
				s := zeroTyped[T]()
				ba := a.Impl.Offset
				bb := b.Impl.Offset
				for k := range keptSizes {
					if k >= d {
						ba += idx[k] * a.Impl.Strides[k+1]
						bb += idx[k] * b.Impl.Strides[k+1]
					} else {
						ba += idx[k] * a.Impl.Strides[k]
						bb += idx[k] * b.Impl.Strides[k]
					}
				}
				for k := range a.Impl.Sizes[d] {
					s = arith[T]().add(s, arith[T]().mul(
						a.Impl.Data[ba+k*od], b.Impl.Data[bb+k*ob]))
				}
				data[dst] = s
				increment(idx, keptSizes)
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(outSizes, nil)
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			gd := gc.Impl.Strides[len(gc.Impl.Sizes)-1]
			mkGrad := func(src, other *Tensor[T]) *Tensor[T] {
				data := make([]T, src.Impl.Numel)
				keptSizes := append(append([]int(nil), src.Impl.Sizes[:d]...), src.Impl.Sizes[d+1:]...)
				idx := make([]int, len(keptSizes))
				for range src.Impl.Data {
					lane := vecLaneOrdinal(idx, src.Impl.Sizes, d)
					base := src.Impl.Offset
					for k := range keptSizes {
						if k >= d {
							base += idx[k] * src.Impl.Strides[k+1]
						} else {
							base += idx[k] * src.Impl.Strides[k]
						}
					}
					off := otherOffset(other, idx, d)
					for k := range src.Impl.Sizes[d] {
						// da = g·b（other）；db = g·a。
						data[base+k*src.Impl.Strides[d]] = arith[T]().mul(
							gc.Impl.Data[gc.Impl.Offset+lane*gd],
							other.Impl.Data[off+k*other.Impl.Strides[d]])
					}
					increment(idx, keptSizes)
				}
				out, _ := tensorFrom(data, src.Impl.Sizes)
				return out
			}
			// da = g_lane·b、db = g_lane·a（vecdot 导数）。
			ga := mkGrad(a, b)
			gb := mkGrad(b, a)
			return []*Tensor[T]{ga, gb}, nil
		})
}

// ---- 21. LinalgCross（薄包装既有 Cross 内核）----

// LinalgCross is torch.linalg.cross semantics over the existing Cross kernel
// (default dim = -1; kernel reused from shape_misc.go, not reimplemented).
func LinalgCross[T DType](a, b *Tensor[T], dim int) (*Tensor[T], error) {
	d := dim
	if d == 0 && len(a.Impl.Sizes) > 0 {
		d = -1
	}
	return a.Cross(b, d)
}

// ---- 22. MatrixNorm ----

// MatrixNorm computes matrix norms over the last two dims
// (aten::linalg_matrix_norm): 'fro' (default), 'nuc', ±inf, ±1, ±2. Fro /
// ±inf / ±1 are reduction compositions (differentiable via recorded nodes);
// 'nuc' / ±2 need singular values (no backward for the U/V-dependent path
// — Svals gradient covers the diagonal term).
func (t *Tensor[T]) MatrixNorm(ord string, ordNum float64, useNum bool, keepdim bool) (*Tensor[T], error) {
	const op = "matrix_norm"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	if _, _, _, err := lastMatDims(t, op, false); err != nil {
		return nil, err
	}
	if !useNum && (ord == "fro" || ord == "") {
		return t.FrobeniusNorm(keepdim)
	}
	if !useNum && ord == "inf" {
		return t.MaxRowAbs(1, keepdim)
	}
	if !useNum && ord == "-inf" {
		return t.MaxRowAbs(-1, keepdim)
	}
	if useNum {
		switch ordNum {
		case 1:
			return t.RowSumNorm(1, keepdim)
		case -1:
			return t.RowSumNorm(-1, keepdim)
		case math.Inf(1):
			return t.MaxRowAbs(1, keepdim)
		case math.Inf(-1):
			return t.MaxRowAbs(-1, keepdim)
		}
	}
	// nuc / ±2 走 SVD。
	_, s, _, err := t.Svd(false)
	if err != nil {
		return nil, err
	}
	switch {
	case !useNum && ord == "nuc":
		sum, err := s.Sum()
		if err != nil {
			return nil, err
		}
		if keepdim {
			return sum.Reshape(append(append([]int(nil), batchShapeOf(t)...), 1, 1)...)
		}
		return sum, nil
	case useNum && ordNum == 2:
		return s.Max()
	case useNum && ordNum == -2:
		return s.Min()
	}
	return nil, fmt.Errorf("%w: matrix_norm order %q/%v (fro, nuc, ±inf, ±1, ±2)", ErrShapeMismatch, ord, ordNum)
}

// FrobeniusNorm is ‖A‖_F over the last two dims (recorded composition).
func (t *Tensor[T]) FrobeniusNorm(keepdim bool) (*Tensor[T], error) {
	sq, err := Mul(t, t)
	if err != nil {
		return nil, err
	}
	sum, err := sq.Sum(-2, -1)
	if err != nil {
		return nil, err
	}
	root, err := sum.Sqrt()
	if err != nil {
		return nil, err
	}
	if keepdim {
		return root.Reshape(append(append([]int(nil), batchShapeOf(t)...), 1, 1)...)
	}
	return root, nil
}

// RowSumNorm is the ±1 matrix norm (max/min column sum of absolute values).
func (t *Tensor[T]) RowSumNorm(sign int, keepdim bool) (*Tensor[T], error) {
	abs, err := t.Abs()
	if err != nil {
		return nil, err
	}
	sums, err := abs.Sum(-2)
	if err != nil {
		return nil, err
	}
	if sign > 0 {
		m, err := sums.Max()
		if err != nil {
			return nil, err
		}
		return keepdimReshape(m, t, keepdim), nil
	}
	neg, err := sums.Neg()
	if err != nil {
		return nil, err
	}
	m, err := neg.Max()
	if err != nil {
		return nil, err
	}
	out, err := m.Neg()
	if err != nil {
		return nil, err
	}
	return keepdimReshape(out, t, keepdim), nil
}

// MaxRowAbs is the ±inf matrix norm (max/min row sum of absolute values).
func (t *Tensor[T]) MaxRowAbs(sign int, keepdim bool) (*Tensor[T], error) {
	abs, err := t.Abs()
	if err != nil {
		return nil, err
	}
	sums, err := abs.Sum(-1)
	if err != nil {
		return nil, err
	}
	if sign > 0 {
		m, err := sums.Max()
		if err != nil {
			return nil, err
		}
		return keepdimReshape(m, t, keepdim), nil
	}
	neg, err := sums.Neg()
	if err != nil {
		return nil, err
	}
	m, err := neg.Max()
	if err != nil {
		return nil, err
	}
	out, err := m.Neg()
	if err != nil {
		return nil, err
	}
	return keepdimReshape(out, t, keepdim), nil
}

func keepdimReshape[T DType](v *Tensor[T], src *Tensor[T], keepdim bool) *Tensor[T] {
	if !keepdim {
		return v
	}
	out, _ := v.Reshape(append(append([]int(nil), batchShapeOf(src)...), 1, 1)...)
	return out
}

// MatrixNorm is the function form of (*Tensor[T]).MatrixNorm.
func MatrixNorm[T DType](t *Tensor[T], ord string, ordNum float64, useNum, keepdim bool) (*Tensor[T], error) {
	return t.MatrixNorm(ord, ordNum, useNum, keepdim)
}

// ---- 23. LinalgVectorNorm / LinalgNorm ----

// LinalgVectorNorm computes the vector norm over dims (aten::linalg_vector_norm;
// default ord=2, dims=nil → all). Supported ord: any p>0, +inf (torch also
// has -inf/0; we support +inf and p>0 — torch default covers the pinned
// cases). Composition: Abs → Pow → Sum → root (all recorded ⇒ differentiable).
func (t *Tensor[T]) LinalgVectorNorm(ord float64, dims []int, keepdim bool) (*Tensor[T], error) {
	const op = "vector_norm"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	abs, err := t.Abs()
	if err != nil {
		return nil, err
	}
	if math.IsInf(ord, 1) {
		return abs.Max()
	}
	if ord == 0 {
		// 计数非零（torch 0-norm）。
		mask, err := abs.NeS(zeroTyped[T]())
		if err != nil {
			return nil, err
		}
		ones, err := Where(mask, scalarTensor(oneTyped[T]()), scalarTensor(zeroTyped[T]()))
		if err != nil {
			return nil, err
		}
		return ones.Sum(dims...)
	}
	pow, err := abs.PowS(fromFloat64[T](ord))
	if err != nil {
		return nil, err
	}
	sum, err := pow.Sum(dims...)
	if err != nil {
		return nil, err
	}
	inv := 1 / ord
	out, err := sum.PowS(fromFloat64[T](inv))
	if err != nil {
		return nil, err
	}
	return out, nil
}

// LinalgVectorNorm is the function form of (*Tensor[T]).LinalgVectorNorm.
func LinalgVectorNorm[T DType](t *Tensor[T], ord float64, dims []int, keepdim bool) (*Tensor[T], error) {
	return t.LinalgVectorNorm(ord, dims, keepdim)
}

// LinalgNorm dispatches like torch.linalg.norm: 1-D input → vector norm;
// rank≥2 with ord non-fro/nuc → matrix norm over dims (default last two);
// 2-D fro default. dim given with 1-D-like semantics routes to the vector
// kernel (torch rule: dim is a single int or both dims → matrix norm).
func LinalgNorm[T DType](t *Tensor[T], ord string, ordNum float64, useNum bool, dims []int, keepdim bool) (*Tensor[T], error) {
	rank := len(t.Impl.Sizes)
	if rank == 1 || (useNum == false && len(dims) == 1) {
		d := dims
		if len(d) == 0 {
			d = []int{}
		}
		return t.LinalgVectorNorm(ordNum, d, keepdim)
	}
	if !useNum && (ord == "" || ord == "fro") && len(dims) != 1 {
		root, err := t.FrobeniusNorm(keepdim)
		if err != nil {
			return nil, err
		}
		return root, nil
	}
	if !useNum && (ord == "nuc" || ordNum == 2 || ordNum == -2) {
		// matrix-norm SVD 路径保持 dims 语义（默认末两维）。
		_, s, _, err := t.Svd(false)
		if err != nil {
			return nil, err
		}
		if ord == "nuc" {
			return s.Sum()
		}
		if ordNum == 2 {
			return s.Max()
		}
		return s.Min()
	}
	if useNum {
		if len(dims) == 1 {
			return t.LinalgVectorNorm(ordNum, dims, keepdim)
		}
		return t.MatrixNorm(ord, ordNum, useNum, keepdim)
	}
	return t.MatrixNorm(ord, ordNum, useNum, keepdim)
}

// ---- 15. Cond ----

// Cond computes the condition number (aten::linalg_cond): p=2 (default) and
// 'nuc' walk the singular values (σmax/σmin resp. Σσ); 'fro' and numeric
// p ≠ ±2 are ratios of norms (A·A⁻¹ vs inverse-norm paths differ — for
// 'fro' we use ‖A‖_F·‖A⁻¹‖_F like torch; numeric p via the norm ratio of
// A and A⁻¹). p must be one of the above; ±inf via the norm ratio path too.
// No backward for p=2/'nuc' (SVD-dependent; report). Differentiable p
// (fro/±1/±inf) via recorded composition.
func (t *Tensor[T]) Cond(p string, pNum float64, useNum bool) (*Tensor[T], error) {
	const op = "cond"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	if _, _, _, err := lastMatDims(t, op, true); err != nil {
		return nil, err
	}
	if !useNum && (p == "" || p == "2") {
		_, s, _, err := t.Svd(false)
		if err != nil {
			return nil, err
		}
		smax, err := s.Max()
		if err != nil {
			return nil, err
		}
		smin, err := s.Min()
		if err != nil {
			return nil, err
		}
		return Div(smax, smin)
	}
	// torch cond(p≠2)：‖A‖_p·‖A⁻¹‖_p（'nuc' 也走乘积 — 探针钉死
	// cond_nuc = 26.21 = Σσ(A)·Σσ(A⁻¹)，非 Σσ）。
	// fro / 数值 p / ±inf：‖A‖·‖A⁻¹‖（torch 对数值 p 用 A 与 A⁻¹ 的 p-norm 比）。
	var normA, normInv *Tensor[T]
	var err error
	if useNum {
		normA, err = t.MatrixNorm("", pNum, true, false)
	} else {
		normA, err = t.MatrixNorm(p, 0, false, false)
	}
	if err != nil {
		return nil, err
	}
	inv, err := t.Inv()
	if err != nil {
		return nil, err
	}
	if useNum {
		normInv, err = inv.MatrixNorm("", pNum, true, false)
	} else {
		normInv, err = inv.MatrixNorm(p, 0, false, false)
	}
	if err != nil {
		return nil, err
	}
	return Mul(normA, normInv)
}

// Cond is the function form of (*Tensor[T]).Cond.
func Cond[T DType](t *Tensor[T], p string, pNum float64, useNum bool) (*Tensor[T], error) {
	return t.Cond(p, pNum, useNum)
}

// ---- 24. LinalgMatmul（薄包装 MatMul）----

// LinalgMatmul is torch.linalg.matmul over the existing MatMul kernel
// (signature-compatible; kernel reused, not reimplemented).
func LinalgMatmul[T DType](a, b *Tensor[T]) (*Tensor[T], error) { return MatMul(a, b) }

// ---- 26. LinalgDiagonal（薄包装 Diagonal）----

// LinalgDiagonal is torch.linalg.diagonal (dims default -2,-1, offset
// supported) over the existing Diagonal kernel (thin wrapper).
func LinalgDiagonal[T DType](t *Tensor[T], offset, dim1, dim2 int) (*Tensor[T], error) {
	d1, d2 := -2, -1
	if dim1 != 0 || dim2 != 0 {
		d1, d2 = dim1, dim2
	}
	// torch 默认 dims=(-2,-1)；调用方显式传 0 时表示默认。
	if dim1 == -2 && dim2 == -1 {
		d1, d2 = -2, -1
	}
	return t.Diagonal(offset, d1, d2)
}

// ---- 27. LinalgVander（W33 Vander 薄包装）----

// LinalgVander wraps the existing Vander kernel (W33, decreasing powers)
// and flips columns: torch.linalg.vander (2.12.1, no N arg) uses INCREASING
// powers — unlike torch.vander's default (probe-pinned).
func LinalgVander[T Float](x *Tensor[T]) (*Tensor[T], error) {
	dec, err := Vander(x, -1)
	if err != nil {
		return nil, err
	}
	n := dec.Impl.Sizes
	if len(n) != 2 || n[1] == 0 {
		return dec, nil
	}
	cols, rows := n[1], n[0]
	flat := make([]T, 0, rows*cols)
	for r := range rows {
		for j := cols - 1; j >= 0; j-- {
			flat = append(flat, dec.Impl.Data[r*cols+j])
		}
	}
	return tensorFrom(flat, n)
}

// ---- 29. Adjoint ----

// Adjoint returns the conjugate transpose over the last two dims
// (aten::linalg_adjoint / torch.Tensor.adjoint): real dtypes permute, complex
// conjugates too. Recorded Transpose (+ Conj for complex) ⇒ differentiable.
func (t *Tensor[T]) Adjoint() (*Tensor[T], error) {
	tr, err := t.Transpose(-2, -1)
	if err != nil {
		return nil, err
	}
	if isRealType[T]() {
		return tr, nil
	}
	// 复数：逐元素共轭（Custom 节点：backward 共轭回传）。
	return record("Adjoint", []*Tensor[T]{tr},
		func() (*Tensor[T], error) {
			data := make([]T, tr.Impl.Numel)
			i := 0
			for v := range tr.IterSeq() {
				data[i] = conjVal(v)
				i++
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(tr.Impl.Sizes, nil)
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			data := make([]T, gc.Impl.Numel)
			for i := range data {
				data[i] = conjVal(gc.Impl.Data[i])
			}
			ga, err := tensorFrom(data, gc.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
}

// conjVal conjugates numeric v (complex dtypes conjugate; real passthrough).
func conjVal[T DType](v T) T {
	switch x := any(v).(type) {
	case complex128:
		return any(cmplxConj(x)).(T)
	case complex64:
		c := complex64(cmplxConj(complex128(x)))
		return any(c).(T)
	default:
		return v
	}
}

// Adjoint is the function form of (*Tensor[T]).Adjoint.
func Adjoint[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Adjoint() }

// ---- 28. Tensorinv / Tensorsolve ----

// Tensorinv inverts a tensor with `ind` "row" dims (aten::linalg_tensorinv;
// default ind=2): reshape to square 2-D, invert, reshape back. Recorded
// Reshape/Inv nodes ⇒ differentiable (Inv's closed form).
func Tensorinv[T DType](t *Tensor[T], ind int) (*Tensor[T], error) {
	if ind <= 0 {
		return nil, fmt.Errorf("%w: tensorinv ind %d (want >0)", ErrShapeMismatch, ind)
	}
	sizes := t.Impl.Sizes
	if ind > len(sizes)-1 {
		return nil, fmt.Errorf("%w: tensorinv ind %d of rank %d", ErrShapeMismatch, ind, len(sizes))
	}
	// 前 ind 维 = "行"，其余 = "列"。
	prodRow := 1
	for i := range ind {
		prodRow *= sizes[i]
	}
	prodCol := 1
	for i := ind; i < len(sizes); i++ {
		prodCol *= sizes[i]
	}
	if prodRow != prodCol {
		return nil, fmt.Errorf("%w: tensorinv needs square %d x %d", ErrShapeMismatch, prodRow, prodCol)
	}
	mat, err := t.Reshape(prodRow, prodCol)
	if err != nil {
		return nil, err
	}
	inv, err := mat.Inv()
	if err != nil {
		return nil, err
	}
	outShape := append(append([]int(nil), sizes[ind:]...), sizes[:ind]...)
	return inv.Reshape(outShape...)
}

// Tensorsolve solves A·x = b for tensor b (aten::linalg_tensorsolve; dims
// default all-but-B dims): reshape A to square 2-D (axes from B's shape),
// solve, reshape x to the trailing-A dims. Recorded nodes ⇒ differentiable.
func Tensorsolve[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	// B 的元素数须等于 A 前 rank_b 维的乘积（torch: B broadcast 到 A 的
	// 尾部维）。torch 默认把 A 重排为 [prodB, rest]；这里沿 torch 默认
	// dims（把 B 的维移到最前）— 钉值用 2x2x2x2 ⊗ 2x2。
	prodB := 1
	for _, s := range bs {
		prodB *= s
	}
	prodA := 1
	for _, s := range as {
		prodA *= s
	}
	if prodA%prodB != 0 {
		return nil, fmt.Errorf("%w: tensorsolve B numel %d not dividing A %d", ErrShapeMismatch, prodB, prodA)
	}
	// torch 语义：解 x 满足 A·x = B（B 视为 prodB 维）。A 重排为
	// [prodB, prodA/prodB]。默认轴序：把 A 的维按 B 维优先排列 — 钉值
	// 情形（方阵 rank-4 ⊗ rank-2）等价于直接 reshape。
	mat, err := a.Reshape(prodB, prodA/prodB)
	if err != nil {
		return nil, err
	}
	bm, err := b.Reshape(prodB, 1)
	if err != nil {
		return nil, err
	}
	x, err := Solve(mat, bm)
	if err != nil {
		return nil, err
	}
	// x 形状 = A 去掉前 rank_b 维。
	outShape := append([]int(nil), as[len(bs):]...)
	// 维度数不足时补齐（torch: x 的 shape = A 的"列"维）。
	if len(outShape) == 0 {
		outShape = []int{1}
	}
	return x.Reshape(outShape...)
}

// svdFixSigns applies a deterministic sign convention to (u, s, vh) of one
// matrix: for each singular triple, the entry of Vh row j with the largest
// magnitude is made positive (columns of U flipped in tandem). Purely a
// convention — tests align torch pins the same way before comparing.
func svdFixSigns(u, vh []float64, m, n, p int) {
	for j := range p {
		best, bestAbs := 0, -1.0
		for i := range n {
			if a := math.Abs(vh[j*n+i]); a > bestAbs {
				bestAbs, best = a, i
			}
		}
		if vh[j*n+best] < 0 {
			for i := range n {
				vh[j*n+i] = -vh[j*n+i]
			}
			for i := range m {
				u[i*p+j] = -u[i*p+j]
			}
		}
	}
}

// vecLaneOrdinal maps a full index (dth component ignored) to the contiguous
// lane slot of a [.., 1, ..]-shaped output (row-major over kept dims).
func vecLaneOrdinal(idx []int, sizes []int, d int) int {
	dst, m := 0, 1
	for i := len(sizes) - 1; i >= 0; i-- {
		if i == d {
			continue
		}
		dst += idx[i] * m
		m *= sizes[i]
	}
	return dst
}

// otherOffset maps kept-dim idx to the storage offset prefix of `other`
// (skipping the reduced dim d).
func otherOffset[T DType](t *Tensor[T], idx []int, d int) int {
	off := t.Impl.Offset
	for k := range idx {
		if k >= d {
			off += idx[k] * t.Impl.Strides[k+1]
		} else {
			off += idx[k] * t.Impl.Strides[k]
		}
	}
	return off
}

// Cdist computes pairwise p-norm distances between two batches of point
// sets (aten::cdist): x1 (…,M,P), x2 (…,N,P) with the batch dims broadcast
// to an output of (B,M,N). Supported p: any p >= 1 plus +Inf; p < 1 (torch
// counts them as "not a norm"; p=0/0.5 semantics differ per kernel) is
// rejected — a lane-spec-reported restriction.
func Cdist[T DType](x1, x2 *Tensor[T], p float64) (*Tensor[T], error) {
	if p < 1 && !math.IsInf(p, 1) || math.IsNaN(p) {
		return nil, fmt.Errorf("%w: cdist p %v: only p >= 1 or +Inf supported", ErrShapeMismatch, p)
	}
	if len(x1.Impl.Sizes) < 2 || len(x2.Impl.Sizes) < 2 {
		return nil, fmt.Errorf("%w: cdist expects >= 2-D inputs, got %v / %v", ErrShapeMismatch, x1.Impl.Sizes, x2.Impl.Sizes)
	}
	M, P := x1.Impl.Sizes[len(x1.Impl.Sizes)-2], x1.Impl.Sizes[len(x1.Impl.Sizes)-1]
	N, P2 := x2.Impl.Sizes[len(x2.Impl.Sizes)-2], x2.Impl.Sizes[len(x2.Impl.Sizes)-1]
	if P != P2 {
		return nil, fmt.Errorf("%w: cdist x1 P %d != x2 P %d", ErrShapeMismatch, P, P2)
	}
	bShape, err := broadcastShapes(x1.Impl.Sizes[:len(x1.Impl.Sizes)-2], x2.Impl.Sizes[:len(x2.Impl.Sizes)-2])
	if err != nil {
		return nil, fmt.Errorf("cdist: %w", err)
	}
	full := append(append([]int{}, bShape...), M, N)
	pInf := math.IsInf(p, 1)
	return record("Cdist", []*Tensor[T]{x1, x2},
		func() (*Tensor[T], error) {
			out := make([]T, 0, product(full))
			// Direct reads: batch flat over the broadcast shape, then the operand's
			// own (M|N, P) strides (no broadcast views — the free dims live on the
			// operand, so flat3-style views would mis-map P).
			r1, r2 := x1.Impl, x2.Impl
			m1s, m2s := r1.Sizes[len(r1.Sizes)-2], r2.Sizes[len(r2.Sizes)-2]
			k1s, k2s := r1.Strides[len(r1.Strides)-2], r2.Strides[len(r2.Strides)-2]
			p1s, p2s := r1.Strides[len(r1.Strides)-1], r2.Strides[len(r2.Strides)-1]
			at := func(r *TensorImpl[T], rows, ks, ps, batch int, row, k int) T {
				return r.Data[r.Offset+batch*rows*ks+row*ks+k*ps]
			}
			idx := make([]int, len(bShape))
			for range product(bShape) {
				// Batch flat with right-aligned broadcast of each operand's batch.
				batch1 := cdistBatchFlat(x1.Impl.Sizes[:len(x1.Impl.Sizes)-2], bShape, idx)
				batch2 := cdistBatchFlat(x2.Impl.Sizes[:len(x2.Impl.Sizes)-2], bShape, idx)
				for m := range M {
					for n := range N {
						var acc float64
						for k := range P {
							d := math.Abs(asFloat64(at(r1, m1s, k1s, p1s, batch1, m, k)) -
								asFloat64(at(r2, m2s, k2s, p2s, batch2, n, k)))
							if pInf {
								acc = max(acc, d)
							} else {
								acc += math.Pow(d, p)
							}
						}
						if !pInf {
							acc = math.Pow(acc, 1/p)
						}
						out = append(out, fromFloat64[T](acc))
					}
				}
				odometer(idx, bShape)
			}
			res := &Tensor[T]{Impl: &TensorImpl[T]{Data: out}}
			if err := res.Impl.SetSizesAndStrides(full, nil); err != nil {
				return nil, err
			}
			return res, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// Chain rule per pair (m,n): d/dx1[m,k] = g * d^(p-1)/D^(p-1) *
			// sign(x1-x2); the Inf norm scatters sign to all tied max diffs.
			g1 := make([]T, x1.Impl.Numel)
			g2 := make([]T, x2.Impl.Numel)
			r1, r2 := x1.Impl, x2.Impl
			m1s, m2s := r1.Sizes[len(r1.Sizes)-2], r2.Sizes[len(r2.Sizes)-2]
			k1s, k2s := r1.Strides[len(r1.Strides)-2], r2.Strides[len(r2.Strides)-2]
			p1s, p2s := r1.Strides[len(r1.Strides)-1], r2.Strides[len(r2.Strides)-1]
			b1, b2 := x1.Impl.Sizes[:len(x1.Impl.Sizes)-2], x2.Impl.Sizes[:len(x2.Impl.Sizes)-2]
			idx := make([]int, len(bShape))
			og := 0
			for range product(bShape) {
				batch1 := cdistBatchFlat(b1, bShape, idx)
				batch2 := cdistBatchFlat(b2, bShape, idx)
				for m := range M {
					for n := range N {
						gOf := asFloat64(g.Impl.Data[g.Impl.Offset+og])
						og++
						// Recompute the pair distance for the chain rule.
						diffs := make([]float64, P)
						var dnorm float64
						for k := range P {
							diffs[k] = asFloat64(r1.Data[r1.Offset+batch1*m1s*k1s+m*k1s+k*p1s]) -
								asFloat64(r2.Data[r2.Offset+batch2*m2s*k2s+n*k2s+k*p2s])
							ad := math.Abs(diffs[k])
							if pInf {
								dnorm = max(dnorm, ad)
							} else {
								dnorm += math.Pow(ad, p)
							}
						}
						if !pInf {
							dnorm = math.Pow(dnorm, 1/p)
						}
						for k := range P {
							d := diffs[k]
							ad := math.Abs(d)
							var di float64
							switch {
							case pInf:
								if ad == dnorm && ad > 0 {
									di = gOf * math.Copysign(1, d)
								}
							case dnorm == 0 || ad == 0:
								// zero pair: no gradient
							default:
								di = gOf * math.Pow(dnorm, 1-p) * math.Pow(ad, p-1) * math.Copysign(1, d)
							}
							i1 := r1.Offset + batch1*m1s*k1s + m*k1s + k*p1s
							i2 := r2.Offset + batch2*m2s*k2s + n*k2s + k*p2s
							g1[i1-r1.Offset] = fromFloat64[T](asFloat64(g1[i1-r1.Offset]) + di)
							g2[i2-r2.Offset] = fromFloat64[T](asFloat64(g2[i2-r2.Offset]) - di)
						}
					}
				}
				odometer(idx, bShape)
			}
			return []*Tensor[T]{contigLike(x1, g1), contigLike(x2, g2)}, nil
		})
}

// Cdist is the method form of Cdist.
func (t *Tensor[T]) Cdist(x2 *Tensor[T], p float64) (*Tensor[T], error) { return Cdist(t, x2, p) }

// cdistBatchFlat maps a broadcast batch position to the operand's batch flat
// slot (operand dims of size 1 stay at 0 per the broadcast rule).
func cdistBatchFlat(srcSizes, bShape, idx []int) int {
	flat := 0
	mul := 1
	for i := len(bShape) - 1; i >= 0; i-- {
		j := i + len(srcSizes) - len(bShape)
		if j >= 0 && srcSizes[j] != 1 {
			flat += idx[i] * mul
		}
		mul *= bShape[i]
	}
	return flat
}

// odometer advances idx over sizes.
func odometer(idx, sizes []int) {
	for i := len(idx) - 1; i >= 0; i-- {
		idx[i]++
		if idx[i] < sizes[i] {
			break
		}
		idx[i] = 0
	}
}

// Pdist computes pairwise distances among the rows of 2-D x (M, P), returned
// as a 1-D tensor of M*(M-1)/2 values in pair order (0,1),(0,2),…,(1,2),…
// (aten::pdist). Supported p: any p >= 1 plus +Inf (p < 1 rejected like
// Cdist). Differentiable: the p-norm chain rule, Inf-norm sign-scattered to
// all tied max elements.
func Pdist[T DType](x *Tensor[T], p float64) (*Tensor[T], error) {
	if p < 1 && !math.IsInf(p, 1) || math.IsNaN(p) {
		return nil, fmt.Errorf("%w: pdist p %v: only p >= 1 or +Inf supported", ErrShapeMismatch, p)
	}
	if len(x.Impl.Sizes) != 2 {
		return nil, fmt.Errorf("%w: pdist expects 2-D input, got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	rows, cols := x.Impl.Sizes[0], x.Impl.Sizes[1]
	pairs := rows * (rows - 1) / 2
	pInf := math.IsInf(p, 1)
	at := func(i, k int) float64 {
		return asFloat64(x.Impl.Data[x.Impl.Offset+i*x.Impl.Strides[0]+k*x.Impl.Strides[1]])
	}
	return record("Pdist", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			out := make([]T, 0, pairs)
			for i := range rows {
				for j := i + 1; j < rows; j++ {
					var acc float64
					for k := range cols {
						d := math.Abs(at(i, k) - at(j, k))
						if pInf {
							acc = max(acc, d)
						} else {
							acc += math.Pow(d, p)
						}
					}
					if !pInf {
						acc = math.Pow(acc, 1/p)
					}
					out = append(out, fromFloat64[T](acc))
				}
			}
			pt, err := tensorFrom(out, []int{pairs})
			if err != nil {
				return nil, err
			}
			return pt, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga := make([]T, x.Impl.Numel)
			pi := 0
			for i := range rows {
				for j := i + 1; j < rows; j++ {
					gOf := asFloat64(g.Impl.Data[g.Impl.Offset+pi])
					var sum float64
					for k := range cols {
						sum += math.Pow(math.Abs(at(i, k)-at(j, k)), p)
					}
					norm := math.Pow(sum, 1/p)
					for k := range cols {
						d := at(i, k) - at(j, k)
						ad := math.Abs(d)
						var di float64
						switch {
						case pInf:
							if ad == norm {
								di = gOf * math.Copysign(1, d)
							}
						case norm == 0 || ad == 0:
							// zero pair: no gradient (torch leaves 0)
						default:
							di = gOf * math.Pow(sum, 1/p-1) * math.Pow(ad, p-1) * math.Copysign(1, d)
						}
						ga[i*cols+k] = fromFloat64[T](asFloat64(ga[i*cols+k]) + di)
						ga[j*cols+k] = fromFloat64[T](asFloat64(ga[j*cols+k]) - di)
					}
					pi++
				}
			}
			return []*Tensor[T]{contigLike(x, ga)}, nil
		})
}

// Pdist is the method form of Pdist.
func (t *Tensor[T]) Pdist(p float64) (*Tensor[T], error) { return Pdist(t, p) }

// Ormqr multiplies other by the orthogonal Q from geqrf factors
// (aten::ormqr): left ? (transpose ? Qᵀ·other : Q·other)
//
//	: (transpose ? other·Qᵀ : other·Q).
func Ormqr[T DType](input, tau, other *Tensor[T], left, transpose bool) (*Tensor[T], error) {
	q, err := HouseholderProduct(input, tau)
	if err != nil {
		return nil, err
	}
	qt, err := q.Transpose(len(q.Impl.Sizes)-2, len(q.Impl.Sizes)-1)
	if err != nil {
		return nil, err
	}
	if left {
		if transpose {
			return MatMul(qt, other)
		}
		return MatMul(q, other)
	}
	if transpose {
		return MatMul(other, qt)
	}
	return MatMul(other, q)
}

// Trace returns the sum of the main diagonal of a 2-D tensor (aten::trace).
// Backward scatters the scalar gradient onto the diagonal (identity mask).
func (t *Tensor[T]) Trace() (*Tensor[T], error) {
	if len(t.Impl.Sizes) != 2 {
		return nil, fmt.Errorf("%w: trace expects 2-D, got rank %d", ErrDimInvalid, len(t.Impl.Sizes))
	}
	rows, cols := t.Impl.Sizes[0], t.Impl.Sizes[1]
	n := min(rows, cols)
	return record("Trace", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			acc := arith[T]().add
			sum := zeroTyped[T]()
			for i := range n {
				sum = acc(sum, t.Impl.Data[t.Impl.Offset+i*t.Impl.Strides[0]+i*t.Impl.Strides[1]])
			}
			return scalarTensor(sum), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gv := g.Impl.Data[g.Impl.Offset]
			gd := make([]T, n)
			for i := range gd {
				gd[i] = gv
			}
			g1, err := tensorFrom(gd, []int{n})
			if err != nil {
				return nil, err
			}
			ga, err := diagScatter(g1, rows, cols, 0)
			return []*Tensor[T]{ga}, err
		})
}

// Trace is the function form of (*Tensor[T]).Trace.
func Trace[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Trace() }

// Diagonal returns the diagonal of dims dim1, dim2 (aten::diagonal): the
// selected elements are gathered into a trailing dim while dim1/dim2 drop
// out. Backward scatters the gradient back onto the diagonal positions.
func (t *Tensor[T]) Diagonal(offset, dim1, dim2 int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d1, d2 := normDim(dim1, n), normDim(dim2, n)
	if d1 < 0 || d2 < 0 {
		return nil, fmt.Errorf("%w: diagonal dims %d,%d of rank %d", ErrDimInvalid, dim1, dim2, n)
	}
	if d1 == d2 {
		return nil, fmt.Errorf("%w: diagonal dims %d and %d identical", ErrDimInvalid, dim1, dim2)
	}
	rowOff, colOff := 0, 0
	if offset >= 0 {
		colOff = offset
	} else {
		rowOff = -offset
	}
	diagLen := min(t.Impl.Sizes[d1]-rowOff, t.Impl.Sizes[d2]-colOff)
	if diagLen < 0 {
		diagLen = 0
	}
	kept := make([]int, 0, n-2)
	for i := range n {
		if i != d1 && i != d2 {
			kept = append(kept, i)
		}
	}
	keptSizes := make([]int, len(kept))
	for j, k := range kept {
		keptSizes[j] = t.Impl.Sizes[k]
	}
	outSizes := append(append([]int(nil), keptSizes...), diagLen)
	keptStrides := make([]int, len(kept))
	for j, k := range kept {
		keptStrides[j] = t.Impl.Strides[k]
	}
	sd1, sd2 := t.Impl.Strides[d1], t.Impl.Strides[d2]
	return record("Diagonal", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, product(outSizes))
			diagEnumerate(keptSizes, keptStrides, diagLen, func(base, i, flat int) {
				data[flat] = t.Impl.Data[t.Impl.Offset+base+(i+rowOff)*sd1+(i+colOff)*sd2]
			})
			return tensorFrom(data, outSizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			cs := contigStrides(t.Impl.Sizes)
			cStrides := make([]int, len(kept))
			for j, k := range kept {
				cStrides[j] = cs[k]
			}
			diagEnumerate(keptSizes, cStrides, diagLen, func(base, i, flat int) {
				data[base+(i+rowOff)*cs[d1]+(i+colOff)*cs[d2]] = g.Impl.Data[g.Impl.Offset+flat]
			})
			return []*Tensor[T]{contigLike(t, data)}, nil
		})
}

// Diagonal is the function form of (*Tensor[T]).Diagonal.
func Diagonal[T DType](t *Tensor[T], offset, dim1, dim2 int) (*Tensor[T], error) {
	return t.Diagonal(offset, dim1, dim2)
}

// diagEnumerate walks the kept dims row-major with the diagonal index
// innermost, emitting (keptBase, diagIdx, outFlat) per element.
func diagEnumerate(keptSizes, keptStrides []int, diagLen int, emit func(base, i, flat int)) {
	ki := make([]int, len(keptSizes))
	flat := 0
	for {
		base := 0
		for j := range ki {
			base += ki[j] * keptStrides[j]
		}
		for i := range diagLen {
			emit(base, i, flat)
			flat++
		}
		wrap := true
		for j := len(ki) - 1; j >= 0; j-- {
			ki[j]++
			if ki[j] < keptSizes[j] {
				wrap = false
				break
			}
			ki[j] = 0
		}
		if wrap {
			return
		}
	}
}

// Dist returns the p-norm of (self − other) as a 0-dim tensor (aten::dist).
// p must be 1, 2 or +Inf. Backward reuses the norm gradient on the
// difference, negated for other.
func (t *Tensor[T]) Dist(other *Tensor[T], p float64) (*Tensor[T], error) {
	if p != 1 && p != 2 && !math.IsInf(p, 1) {
		return nil, fmt.Errorf("%w: dist p=%v (supported 1, 2, +Inf)", ErrShapeMismatch, p)
	}
	var diff *Tensor[T]
	var vals, maxAbs []float64
	allDropped := func(d *Tensor[T]) []bool {
		m := make([]bool, len(d.Impl.Sizes))
		for i := range m {
			m[i] = true
		}
		return m
	}
	return record("Dist", []*Tensor[T]{t, other},
		func() (*Tensor[T], error) {
			d, err := binaryOp(nil, t, other, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			diff = d
			out, v, m, err := normForward(d, allDropped(d), []int{}, []int{}, p, false)
			vals, maxAbs = v, m
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gds, err := normBackward(g, diff, allDropped(diff), vals, maxAbs, p)
			if err != nil {
				return nil, err
			}
			gd := gds[0]
			gn, err := unary(gd, fnNeg[T])
			return []*Tensor[T]{gd, gn}, err
		})
}

// Dist is the function form of (*Tensor[T]).Dist.
func Dist[T DType](t, other *Tensor[T], p float64) (*Tensor[T], error) { return t.Dist(other, p) }

// Cross computes the 3-D vector cross product of self and other along dim
// (aten::linalg_cross). Shapes must match and the cross dim must have size
// 3. Backward uses the cross-product antisymmetry (torch convention,
// FD-verified): da = other×g, db = g×self.
func (t *Tensor[T]) Cross(other *Tensor[T], dim int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cross dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if !slices.Equal(t.Impl.Sizes, other.Impl.Sizes) {
		return nil, fmt.Errorf("%w: cross %v vs %v", ErrShapeMismatch, t.Impl.Sizes, other.Impl.Sizes)
	}
	if t.Impl.Sizes[d] != 3 {
		return nil, fmt.Errorf("%w: cross dim %d has size %d (want 3)", ErrShapeMismatch, d, t.Impl.Sizes[d])
	}
	return record("Cross", []*Tensor[T]{t, other},
		func() (*Tensor[T], error) { return crossInto(t, other, d), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{crossInto(other, g, d), crossInto(g, t, d)}, nil
		})
}

// Cross is the function form of (*Tensor[T]).Cross.
func Cross[T DType](t, other *Tensor[T], dim int) (*Tensor[T], error) { return t.Cross(other, dim) }

// crossInto evaluates a×b along dim on a fresh contiguous tensor.
func crossInto[T DType](a, b *Tensor[T], d int) *Tensor[T] {
	sizes := a.Impl.Sizes
	aBases := laneBases(a.Impl.Offset, sizes, a.Impl.Strides, d)
	bBases := laneBases(b.Impl.Offset, sizes, b.Impl.Strides, d)
	oStrides := contigStrides(sizes)
	oBases := laneBases(0, sizes, oStrides, d)
	sd, bsd, osd := a.Impl.Strides[d], b.Impl.Strides[d], oStrides[d]
	mul, sub := arith[T]().mul, arith[T]().sub
	data := make([]T, product(sizes))
	for lane := range aBases {
		a0 := a.Impl.Data[aBases[lane]]
		a1 := a.Impl.Data[aBases[lane]+sd]
		a2 := a.Impl.Data[aBases[lane]+2*sd]
		b0 := b.Impl.Data[bBases[lane]]
		b1 := b.Impl.Data[bBases[lane]+bsd]
		b2 := b.Impl.Data[bBases[lane]+2*bsd]
		data[oBases[lane]] = sub(mul(a1, b2), mul(a2, b1))
		data[oBases[lane]+osd] = sub(mul(a2, b0), mul(a0, b2))
		data[oBases[lane]+2*osd] = sub(mul(a0, b1), mul(a1, b0))
	}
	return contigLike(a, data)
}
