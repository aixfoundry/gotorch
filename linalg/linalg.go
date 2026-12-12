// Package linalg 对齐 torch.linalg。包级函数与根包方法共享同一实现（算子
// 双形态：实现即根包 Tensor 方法，这里逐字委托；linalg.go 定义的全部
// Tensor 方法留 root——Go 方法不能跨包）。root 留守符号（torch 顶层同名
// 算子：Eigh/Svdvals/MultiDot/Qr/Pinv/Det/Lu 族/Polar/MatrixExp/Cdist/
// Pdist/Dist/Cross/Trace/Diagonal/Adjoint 等）出 wrapper 薄壳；Svd 出
// linalg.Svd（torch.linalg.svd）。out= 形态见 linalg_out.go。
package linalg

import (
	"fmt"
	"slices"

	"github.com/aixfoundry/gotorch"
)

// increment advances idx over sizes（与 root reduce.go increment 同款；
// root 版未导出无法跨包引用，双份需同步）。
func increment(idx, sizes []int) {
	for i := len(idx) - 1; i >= 0; i-- {
		idx[i]++
		if idx[i] < sizes[i] {
			break
		}
		idx[i] = 0
	}
}

// Cholesky is the function form of (*gotorch.Tensor[T]).Cholesky.
func Cholesky[T gotorch.DType](t *gotorch.Tensor[T], upper bool) (*gotorch.Tensor[T], error) {
	return t.Cholesky(upper)
}

// CholeskyEx is the function form of (*gotorch.Tensor[T]).CholeskyEx.
func CholeskyEx[T gotorch.DType](t *gotorch.Tensor[T], upper bool) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return t.CholeskyEx(upper)
}

// CholeskySolve is the function form (torch arg order: cholesky_solve(B, L)).
func CholeskySolve[T gotorch.DType](b, l *gotorch.Tensor[T], upper bool) (*gotorch.Tensor[T], error) {
	return l.CholeskySolve(b, upper)
}

// CholeskyInverse is the function form of (*gotorch.Tensor[T]).CholeskyInverse.
func CholeskyInverse[T gotorch.DType](l *gotorch.Tensor[T], upper bool) (*gotorch.Tensor[T], error) {
	return l.CholeskyInverse(upper)
}

// Geqrf is the function form of (*gotorch.Tensor[T]).Geqrf.
func Geqrf[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	return t.Geqrf()
}

// HouseholderProduct is the function form of (*gotorch.Tensor[T]).HouseholderProduct.
func HouseholderProduct[T gotorch.DType](a, tau *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return a.HouseholderProduct(tau)
}

// Svd is the function form of (*gotorch.Tensor[T]).Svd.
func Svd[T gotorch.DType](t *gotorch.Tensor[T], fullMatrices bool) (*gotorch.Tensor[T], *gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	return t.Svd(fullMatrices)
}

// Eig is the function form of (*gotorch.Tensor[T]).Eig (双类型参数沿 Fft 先例：
// Eig[float64, complex128](a)).
func Eig[T, C gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[C], *gotorch.Tensor[C], error) {
	return EigC[T, C](t)
}

// EigC is the explicit-C form of Eig (generic methods cannot add type
// parameters; the two-argument function form dispatches here).
func EigC[T, C gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[C], *gotorch.Tensor[C], error) {
	return t.Eig[C]()
}

// Eigvals is the function form of (*gotorch.Tensor[T]).Eigvals.
func Eigvals[T, C gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[C], error) {
	return t.Eigvals[C]()
}

// Eigvalsh is the function form of (*gotorch.Tensor[T]).Eigvalsh.
func Eigvalsh[T gotorch.DType](t *gotorch.Tensor[T], uplo string) (*gotorch.Tensor[T], error) {
	return t.Eigvalsh(uplo)
}

// Solve is the function form of (*gotorch.Tensor[T]).Solve.
func Solve[T gotorch.DType](t, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.Solve(b) }

// SolveEx is the function form of (*gotorch.Tensor[T]).SolveEx.
func SolveEx[T gotorch.DType](t, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return t.SolveEx(b)
}

// SolveTriangular is the function form of (*gotorch.Tensor[T]).SolveTriangular.
func SolveTriangular[T gotorch.DType](t, b *gotorch.Tensor[T], upper, left, unitriangular bool) (*gotorch.Tensor[T], error) {
	return t.SolveTriangular(b, upper, left, unitriangular)
}

// Inv is the function form of (*gotorch.Tensor[T]).Inv.
func Inv[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.Inv() }

// InvEx is the function form of (*gotorch.Tensor[T]).InvEx.
func InvEx[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return t.InvEx()
}

// Lstsq is the function form of (*gotorch.Tensor[T]).Lstsq.
func Lstsq[T gotorch.DType](t, b *gotorch.Tensor[T], driver string) (*gotorch.Tensor[T], *gotorch.Tensor[int64], *gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	return t.Lstsq(b, driver)
}

// MatrixRank is the function form of (*gotorch.Tensor[T]).MatrixRank.
func MatrixRank[T gotorch.DType](t *gotorch.Tensor[T], tol float64, useTol bool) (*gotorch.Tensor[int64], error) {
	return t.MatrixRank(tol, useTol)
}

// MatrixPower is the function form of (*gotorch.Tensor[T]).MatrixPower.
func MatrixPower[T gotorch.DType](t *gotorch.Tensor[T], n int) (*gotorch.Tensor[T], error) {
	return t.MatrixPower(n)
}

// MatrixNorm is the function form of (*gotorch.Tensor[T]).MatrixNorm.
func MatrixNorm[T gotorch.DType](t *gotorch.Tensor[T], ord string, ordNum float64, useNum, keepdim bool) (*gotorch.Tensor[T], error) {
	return t.MatrixNorm(ord, ordNum, useNum, keepdim)
}

// LinalgVectorNorm is the function form of (*gotorch.Tensor[T]).LinalgVectorNorm.
func LinalgVectorNorm[T gotorch.DType](t *gotorch.Tensor[T], ord float64, dims []int, keepdim bool) (*gotorch.Tensor[T], error) {
	return t.LinalgVectorNorm(ord, dims, keepdim)
}

// Cond is the function form of (*gotorch.Tensor[T]).Cond.
func Cond[T gotorch.DType](t *gotorch.Tensor[T], p string, pNum float64, useNum bool) (*gotorch.Tensor[T], error) {
	return t.Cond(p, pNum, useNum)
}

// LinalgMatmul is torch.linalg.matmul over the existing MatMul kernel
// (signature-compatible; kernel reused, not reimplemented).
func LinalgMatmul[T gotorch.DType](a, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.MatMul(a, b)
}

// LinalgCross is torch.linalg.cross semantics over the existing Cross kernel
// (default dim = -1; kernel reused from shape_misc.go, not reimplemented).
func LinalgCross[T gotorch.DType](a, b *gotorch.Tensor[T], dim int) (*gotorch.Tensor[T], error) {
	d := dim
	if d == 0 && len(a.Impl.Sizes) > 0 {
		d = -1
	}
	return a.Cross(b, d)
}

// LinalgDiagonal is torch.linalg.diagonal (dims default -2,-1, offset
// supported) over the existing Diagonal kernel (thin wrapper).
func LinalgDiagonal[T gotorch.DType](t *gotorch.Tensor[T], offset, dim1, dim2 int) (*gotorch.Tensor[T], error) {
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

// LinalgVander wraps the existing Vander kernel (W33, decreasing powers)
// and flips columns: torch.linalg.vander (2.12.1) uses INCREASING powers
// columns x⁰..x^{N−1} — unlike torch.vander's default (probe-pinned).
// N 是 torch.linalg.vander 的 keyword-only 实参的定位映射：N<0（None）=
// 全宽 numel（既有形态）；N=2 → 截断 [1, x]；N=5 → 补列 x³/x⁴
// （torch.linalg.vander(x, N=2/5) 探针钉值）。
func LinalgVander[T gotorch.Float](x *gotorch.Tensor[T], N int) (*gotorch.Tensor[T], error) {
	dec, err := gotorch.Vander(x, N)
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
	return gotorch.TensorFrom(flat, n)
}

// Vecdot computes the batched dot product along dim (aten::linalg_vecdot;
// default dim = -1). Recorded custom node: backward scatters g along dim to
// both inputs (da = g·b, db = g·a; derivatives.yaml linalg_vecdot).
func Vecdot[T gotorch.DType](a, b *gotorch.Tensor[T], dim int) (*gotorch.Tensor[T], error) {
	n := len(a.Impl.Sizes)
	if n != len(b.Impl.Sizes) {
		return nil, fmt.Errorf("%w: vecdot ranks %d vs %d", gotorch.ErrShapeMismatch, n, len(b.Impl.Sizes))
	}
	d := gotorch.NormDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: vecdot dim %d of rank %d", gotorch.ErrDimInvalid, dim, n)
	}
	if !slices.Equal(a.Impl.Sizes, b.Impl.Sizes) {
		return nil, fmt.Errorf("%w: vecdot shapes %v vs %v", gotorch.ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	outSizes := append(append([]int(nil), a.Impl.Sizes[:d]...), a.Impl.Sizes[d+1:]...)
	od := a.Impl.Strides[d]
	ob := b.Impl.Strides[d]
	return gotorch.Record("Vecdot", []*gotorch.Tensor[T]{a, b},
		func() (*gotorch.Tensor[T], error) {
			lanes := a.Impl.Numel / a.Impl.Sizes[d]
			data := make([]T, lanes)
			// 逐 lane 点积（行主序枚举非 reduce 维的 odometer）。
			keptSizes := append(append([]int(nil), a.Impl.Sizes[:d]...), a.Impl.Sizes[d+1:]...)
			idx := make([]int, len(keptSizes))
			for range lanes {
				dst := vecLaneOrdinal(idx, a.Impl.Sizes, d)
				s := gotorch.ZeroTyped[T]()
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
					s = gotorch.Arith[T]().Add()(s, gotorch.Arith[T]().Mul()(
						a.Impl.Data[ba+k*od], b.Impl.Data[bb+k*ob]))
				}
				data[dst] = s
				increment(idx, keptSizes)
			}
			out := &gotorch.Tensor[T]{Impl: &gotorch.TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(outSizes, nil)
			return out, nil
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gc := g.ContiguousInto()
			gd := gc.Impl.Strides[len(gc.Impl.Sizes)-1]
			mkGrad := func(src, other *gotorch.Tensor[T]) *gotorch.Tensor[T] {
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
						data[base+k*src.Impl.Strides[d]] = gotorch.Arith[T]().Mul()(
							gc.Impl.Data[gc.Impl.Offset+lane*gd],
							other.Impl.Data[off+k*other.Impl.Strides[d]])
					}
					increment(idx, keptSizes)
				}
				out, _ := gotorch.TensorFrom(data, src.Impl.Sizes)
				return out
			}
			// da = g_lane·b、db = g_lane·a（vecdot 导数）。
			ga := mkGrad(a, b)
			gb := mkGrad(b, a)
			return []*gotorch.Tensor[T]{ga, gb}, nil
		})
}

// Tensorinv inverts a tensor with `ind` "row" dims (aten::linalg_tensorinv;
// default ind=2): reshape to square 2-D, invert, reshape back. Recorded
// Reshape/Inv nodes ⇒ differentiable (Inv's closed form).
func Tensorinv[T gotorch.DType](t *gotorch.Tensor[T], ind int) (*gotorch.Tensor[T], error) {
	if ind <= 0 {
		return nil, fmt.Errorf("%w: tensorinv ind %d (want >0)", gotorch.ErrShapeMismatch, ind)
	}
	sizes := t.Impl.Sizes
	if ind > len(sizes)-1 {
		return nil, fmt.Errorf("%w: tensorinv ind %d of rank %d", gotorch.ErrShapeMismatch, ind, len(sizes))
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
		return nil, fmt.Errorf("%w: tensorinv needs square %d x %d", gotorch.ErrShapeMismatch, prodRow, prodCol)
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
func Tensorsolve[T gotorch.DType](a, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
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
		return nil, fmt.Errorf("%w: tensorsolve B numel %d not dividing A %d", gotorch.ErrShapeMismatch, prodB, prodA)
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

// LinalgNorm dispatches like torch.linalg.norm: 1-D input → vector norm;
// rank≥2 with ord non-fro/nuc → matrix norm over dims (default last two);
// 2-D fro default. dim given with 1-D-like semantics routes to the vector
// kernel (torch rule: dim is a single int or both dims → matrix norm).
func LinalgNorm[T gotorch.DType](t *gotorch.Tensor[T], ord string, ordNum float64, useNum bool, dims []int, keepdim bool) (*gotorch.Tensor[T], error) {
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

// Ormqr multiplies other by the orthogonal Q from geqrf factors
// (aten::ormqr): left ? (transpose ? Qᵀ·other : Q·other)
//
//	: (transpose ? other·Qᵀ : other·Q).
func Ormqr[T gotorch.DType](input, tau, other *gotorch.Tensor[T], left, transpose bool) (*gotorch.Tensor[T], error) {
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
			return gotorch.MatMul(qt, other)
		}
		return gotorch.MatMul(q, other)
	}
	if transpose {
		return gotorch.MatMul(other, qt)
	}
	return gotorch.MatMul(other, q)
}

// vecLaneOrdinal maps a full index (dth component ignored) to the contiguous
// lane slot of a [.., 1, ..]-shaped output (row-major over kept dims).
func vecLaneOrdinal(idx []int, sizes []int, d int) int {
	dst, m := 0, 1
	for i, size := range slices.Backward(sizes) {
		if i == d {
			continue
		}
		dst += idx[i] * m
		m *= size
	}
	return dst
}

// otherOffset maps kept-dim idx to the storage offset prefix of `other`
// (skipping the reduced dim d).
func otherOffset[T gotorch.DType](t *gotorch.Tensor[T], idx []int, d int) int {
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

// LdlFactorEx is the function form of (*gotorch.Tensor[T]).LdlFactorEx
// (aten::linalg_ldl_factor_ex): returns the (LD, piv, info) triple —
// cholesky_ex/inv_ex 同款 info 姿态（cholesky_ex/inv_ex 先例签名）.
func LdlFactorEx[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[int64], *gotorch.Tensor[int64], error) {
	return t.LdlFactorEx()
}

// LdlFactor is the function form of (*gotorch.Tensor[T]).LdlFactor.
func LdlFactor[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return t.LdlFactor()
}

// LdlSolve is the function form (torch order: ldl_solve(LD, piv, B)).
func LdlSolve[T gotorch.DType](ld, piv, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return ld.LdlSolve(b, piv)
}

// FrobeniusNorm is the function form of (*gotorch.Tensor[T]).FrobeniusNorm
// (root 方法留置，包函数补齐 torch.linalg 名称面).
func FrobeniusNorm[T gotorch.DType](t *gotorch.Tensor[T], keepdim bool) (*gotorch.Tensor[T], error) {
	return t.FrobeniusNorm(keepdim)
}

// RowSumNorm is the function form of (*gotorch.Tensor[T]).RowSumNorm.
func RowSumNorm[T gotorch.DType](t *gotorch.Tensor[T], sign int, keepdim bool) (*gotorch.Tensor[T], error) {
	return t.RowSumNorm(sign, keepdim)
}

// MaxRowAbs is the function form of (*gotorch.Tensor[T]).MaxRowAbs.
func MaxRowAbs[T gotorch.DType](t *gotorch.Tensor[T], sign int, keepdim bool) (*gotorch.Tensor[T], error) {
	return t.MaxRowAbs(sign, keepdim)
}

// --- root 留守符号 wrapper（torch.linalg 同名件对齐；本体留 root）---

// Eigh is the function form of (*gotorch.Tensor[T]).Eigh（本体留 root，
// unary_math 依赖；torch.linalg.eigh 对齐薄壳）.
func Eigh[T gotorch.DType](t *gotorch.Tensor[T], uplo string) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	return gotorch.Eigh(t, uplo)
}

// Svdvals is the function form of (*gotorch.Tensor[T]).Svdvals（本体留
// root，norm_prod 依赖；torch.linalg.svdvals 对齐薄壳）.
func Svdvals[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Svdvals(t)
}

// Qr is the function form of (*gotorch.Tensor[T]).Qr（本体留 root，
// nn/initx 依赖；torch.linalg.qr 对齐薄壳）.
func Qr[T gotorch.DType](t *gotorch.Tensor[T], complete bool) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	return gotorch.Qr(t, complete)
}

// MultiDot multiplies 2-D (or batched) matrices choosing the DP-optimal
// association（本体留 root，matmul 依赖；torch.linalg.multi_dot 对齐薄壳）.
func MultiDot[T gotorch.DType](mats []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.MultiDot(mats)
}

// SvdDiagExpand builds the diagonal Σ matrix from s（本体留 root，Polar
// 方法依赖；薄壳对齐）.
func SvdDiagExpand[T gotorch.DType](s *gotorch.Tensor[T], shape []int, m, n, p int) (*gotorch.Tensor[T], error) {
	return gotorch.SvdDiagExpand(s, shape, m, n, p)
}
