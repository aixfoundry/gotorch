package linalg

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// linalg_out.go：torch.linalg 纯件的 out= 写入形态，逐字迁自 root
// out_reduce.go / out_dual.go / out_nn.go / out_math.go（迁入符号的 Out
// 段；outInto/gotorch.OutWrite 等前缀化）。root 留守符号（Det/Lu 族/
// Pinv 族/Polar/Qr/Svdvals/Slogdet/LdlFactorEx）的 Out 件跟随基核留
// root。

// outInto 是本包统一的 out= 写入（与 root out_reduce.go outInto 同款；
// root 版未导出无法跨包引用，双份需同步）：dst 非 nil 时校验形状一致与
// 连续，拷入数据后返回 dst；nil dst 原样返回 src（惰性分配）。
func outInto[T gotorch.DType](dst, src *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if dst == nil {
		return src, nil
	}
	if !gotorch.ShapeEq(dst.Impl.Sizes, src.Impl.Sizes) {
		return nil, fmt.Errorf("%w: out dst %v vs result %v", gotorch.ErrShapeMismatch, dst.Impl.Sizes, src.Impl.Sizes)
	}
	if !dst.Impl.Contig {
		return nil, fmt.Errorf("%w: out dst must be contiguous, got %v", gotorch.ErrShapeMismatch, dst.Impl.Sizes)
	}
	if len(dst.Impl.Data) < src.Impl.Numel {
		return nil, fmt.Errorf("%w: out dst storage %d < %d", gotorch.ErrShapeMismatch, len(dst.Impl.Data), src.Impl.Numel)
	}
	copy(dst.Impl.Data, src.Impl.Data)
	return dst, nil
}

// LdlFactorExOut is the thin shell over root LdlFactorExOut（本体留
// root：ldlFactorExImpl 与 root 留守方法共享 ldlKernel/lastMatDims 等
// 非导出内核，见报告）.
func LdlFactorExOut[T gotorch.DType](dstLD *gotorch.Tensor[T], dstPiv, dstInfo *gotorch.Tensor[int64], t *gotorch.Tensor[T]) error {
	return gotorch.LdlFactorExOut(dstLD, dstPiv, dstInfo, t)
}

// CholeskyOut writes the Cholesky factor into dst (aten::linalg_cholesky.out).
func CholeskyOut[T gotorch.DType](dst, t *gotorch.Tensor[T], upper bool) error {
	out, err := Cholesky(t, upper)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// CondOut writes the condition number into dst (aten::linalg_cond.out).
func CondOut[T gotorch.DType](dst, t *gotorch.Tensor[T], p string, pNum float64, useNum bool) error {
	out, err := Cond(t, p, pNum, useNum)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgCrossOut writes a×b along dim into dst (aten::linalg_cross.out).
func LinalgCrossOut[T gotorch.DType](dst, a, b *gotorch.Tensor[T], dim int) error {
	out, err := LinalgCross(a, b, dim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// EigOut writes the (eigenvalues, eigenvectors) pair into dstW/dstV
// (aten::linalg_eig.out; C 是复数输出 dtype — 双类型沿 Eig 先例).
func EigOut[T, C gotorch.DType](dstW, dstV *gotorch.Tensor[C], t *gotorch.Tensor[T]) error {
	w, v, err := Eig[T, C](t)
	if err != nil {
		return err
	}
	if _, err := outInto(dstW, w); err != nil {
		return err
	}
	_, err = outInto(dstV, v)
	return err
}

// EigvalsOut writes the eigenvalues into dst (aten::linalg_eigvals.out).
func EigvalsOut[T, C gotorch.DType](dst *gotorch.Tensor[C], t *gotorch.Tensor[T]) error {
	out, err := Eigvals[T, C](t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// EigvalshOut writes the Hermitian eigenvalues (ascending) into dst
// (aten::linalg_eigvalsh.out).
func EigvalshOut[T gotorch.DType](dst, t *gotorch.Tensor[T], uplo string) error {
	out, err := Eigvalsh(t, uplo)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// HouseholderProductOut writes Q = ∏ Hᵢ from packed (a, tau) into dst
// (aten::linalg_householder_product.out).
func HouseholderProductOut[T gotorch.DType](dst, a, tau *gotorch.Tensor[T]) error {
	out, err := HouseholderProduct(a, tau)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// OrgqrOut is the same-kernel alias of HouseholderProductOut
// (aten::orgqr.out — LAPACK orgqr 旧名，同核薄别名).
func OrgqrOut[T gotorch.DType](dst, a, tau *gotorch.Tensor[T]) error {
	return HouseholderProductOut(dst, a, tau)
}

// InvOut writes the matrix inverse into dst (aten::inverse.out).
func InvOut[T gotorch.DType](dst, t *gotorch.Tensor[T]) error {
	out, err := Inv(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgInvOut is the same-kernel alias of InvOut
// (aten::linalg_inv.out — 与 inverse 同核，薄别名).
func LinalgInvOut[T gotorch.DType](dst, t *gotorch.Tensor[T]) error { return InvOut(dst, t) }

// LdlFactorOut writes the packed LDLᵀ (LD, pivots) into dst/dstPiv
// (aten::linalg_ldl_factor.out; piv int64).
func LdlFactorOut[T gotorch.DType](dst *gotorch.Tensor[T], dstPiv *gotorch.Tensor[int64], t *gotorch.Tensor[T]) error {
	ld, piv, err := LdlFactor(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dst, ld); err != nil {
		return err
	}
	_, err = outInto(dstPiv, piv)
	return err
}

// LdlSolveOut writes the LDLᵀ solve X = A⁻¹B into dst
// (aten::linalg_ldl_solve.out; torch 参数序 ldl_solve(LD, piv, B)).
func LdlSolveOut[T gotorch.DType](dst, ld, piv, b *gotorch.Tensor[T]) error {
	out, err := LdlSolve(ld, piv, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LstsqOut writes the least-squares (solution, rank, residuals, singular
// values) into the four dsts in torch 返回序 (aten::linalg_lstsq.out;
// rank int64 特例).
func LstsqOut[T gotorch.DType](dstSol *gotorch.Tensor[T], dstRank *gotorch.Tensor[int64], dstResid, dstSV *gotorch.Tensor[T], t, b *gotorch.Tensor[T], driver string) error {
	sol, rank, resid, sv, err := Lstsq(t, b, driver)
	if err != nil {
		return err
	}
	if _, err := outInto(dstSol, sol); err != nil {
		return err
	}
	if _, err := outInto(dstRank, rank); err != nil {
		return err
	}
	if resid != nil {
		if _, err := outInto(dstResid, resid); err != nil {
			return err
		}
	}
	if sv != nil {
		if _, err := outInto(dstSV, sv); err != nil {
			return err
		}
	}
	return nil
}

// LinalgMatmulOut writes torch.linalg.matmul(a,b) into dst
// (aten::linalg_matmul.out; MatMul 同核).
func LinalgMatmulOut[T gotorch.DType](dst, a, b *gotorch.Tensor[T]) error {
	out, err := LinalgMatmul(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MatrixNormOut writes the matrix norm into dst (aten::linalg_matrix_norm.out
// — .str_ord_out 的字符串/数值 ord 重载归并入主签名参数齐全版).
func MatrixNormOut[T gotorch.DType](dst, t *gotorch.Tensor[T], ord string, ordNum float64, useNum, keepdim bool) error {
	out, err := MatrixNorm(t, ord, ordNum, useNum, keepdim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MatrixPowerOut writes Aⁿ into dst (aten::matrix_power.out).
func MatrixPowerOut[T gotorch.DType](dst, t *gotorch.Tensor[T], n int) error {
	out, err := MatrixPower(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgMatrixPowerOut is the same-kernel alias of MatrixPowerOut
// (aten::linalg_matrix_power.out — torch 双注册名，薄别名).
func LinalgMatrixPowerOut[T gotorch.DType](dst, t *gotorch.Tensor[T], n int) error {
	return MatrixPowerOut(dst, t, n)
}

// MatrixRankOut writes the rank into dst (aten::linalg_matrix_rank.out 与
// .atol_rtol_float_out 归并 — torch 的 atol/rtol float 对并入仓库 base 的
// (tol, useTol) 参数；int64 输出特例).
func MatrixRankOut[T gotorch.DType](dst *gotorch.Tensor[int64], t *gotorch.Tensor[T], tol float64, useTol bool) error {
	out, err := MatrixRank(t, tol, useTol)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MatrixRankTolTensorOut writes the rank with a tensor tolerance into dst
// (aten::linalg_matrix_rank.atol_rtol_tensor_out 与 .out_tol_tensor 归并 —
// tol 张量取首元素；int64 输出特例).
func MatrixRankTolTensorOut[T gotorch.DType](dst *gotorch.Tensor[int64], t *gotorch.Tensor[T], tol *gotorch.Tensor[float64]) error {
	if tol == nil || tol.Impl.Numel != 1 {
		return fmt.Errorf("%w: matrix_rank tol tensor must hold exactly 1 element", gotorch.ErrShapeMismatch)
	}
	out, err := MatrixRank(t, gotorch.AsFloat64(gotorch.FlatValue(tol, 0)), true)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgNormOut writes the vector/matrix norm into dst
// (aten::linalg_norm.out — ord 字符串/数值重载归并入参数齐全版).
func LinalgNormOut[T gotorch.DType](dst, t *gotorch.Tensor[T], ord string, ordNum float64, useNum bool, dims []int, keepdim bool) error {
	out, err := LinalgNorm(t, ord, ordNum, useNum, dims, keepdim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgVectorNormOut writes the vector norm into dst
// (aten::linalg_vector_norm.out).
func LinalgVectorNormOut[T gotorch.DType](dst, t *gotorch.Tensor[T], ord float64, dims []int, keepdim bool) error {
	out, err := LinalgVectorNorm(t, ord, dims, keepdim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SolveOut writes the square solve X = A⁻¹B into dst (aten::linalg_solve.out).
func SolveOut[T gotorch.DType](dst, t, b *gotorch.Tensor[T]) error {
	out, err := Solve(t, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SolveExOut writes the (solution, info) pair into dst/dstInfo
// (aten::linalg_solve_ex.out; info int64).
func SolveExOut[T gotorch.DType](dst *gotorch.Tensor[T], dstInfo *gotorch.Tensor[int64], t, b *gotorch.Tensor[T]) error {
	sol, info, err := SolveEx(t, b)
	if err != nil {
		return err
	}
	if _, err := outInto(dst, sol); err != nil {
		return err
	}
	_, err = outInto(dstInfo, info)
	return err
}

// SolveTriangularOut writes the triangular solve into dst
// (aten::linalg_solve_triangular.out).
func SolveTriangularOut[T gotorch.DType](dst, t, b *gotorch.Tensor[T], upper, left, unitriangular bool) error {
	out, err := SolveTriangular(t, b, upper, left, unitriangular)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TensorinvOut writes the tensor inverse into dst (aten::linalg_tensorinv.out).
func TensorinvOut[T gotorch.DType](dst, t *gotorch.Tensor[T], ind int) error {
	out, err := Tensorinv(t, ind)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TensorsolveOut writes the tensor solve into dst
// (aten::linalg_tensorsolve.out).
func TensorsolveOut[T gotorch.DType](dst, a, b *gotorch.Tensor[T]) error {
	out, err := Tensorsolve(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// VecdotOut writes the dot product along dim into dst
// (aten::linalg_vecdot.out).
func VecdotOut[T gotorch.DType](dst, a, b *gotorch.Tensor[T], dim int) error {
	out, err := Vecdot(a, b, dim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

func SvdOut[T gotorch.DType](dstU, dstS, dstVh, t *gotorch.Tensor[T], fullMatrices bool) error {
	u, s, vh, err := Svd(t, fullMatrices)
	if err != nil {
		return err
	}
	if _, err := outInto(dstU, u); err != nil {
		return err
	}
	if _, err := outInto(dstS, s); err != nil {
		return err
	}
	_, err = outInto(dstVh, vh)
	return err
}

// OrmqrOut writes the Householder product Q·other (or its transpose/side
// variants) into dst (aten::ormqr.out).
func OrmqrOut[T gotorch.DType](dst, input, tau, other *gotorch.Tensor[T], left, transpose bool) error {
	return gotorch.OutWrite("ormqr.out", dst, func() (*gotorch.Tensor[T], error) {
		return Ormqr(input, tau, other, left, transpose)
	})
}

// CholeskyInverseOut writes the inverse from a Cholesky factor into dst
// (aten::cholesky_inverse.out).
func CholeskyInverseOut[T gotorch.DType](dst, l *gotorch.Tensor[T], upper bool) error {
	return gotorch.OutWrite("cholesky_inverse.out", dst, func() (*gotorch.Tensor[T], error) {
		return CholeskyInverse(l, upper)
	})
}

// CholeskySolveOut writes the Cholesky solve into dst
// (aten::cholesky_solve.out).
func CholeskySolveOut[T gotorch.DType](dst, b, l *gotorch.Tensor[T], upper bool) error {
	return gotorch.OutWrite("cholesky_solve.out", dst, func() (*gotorch.Tensor[T], error) {
		return CholeskySolve(b, l, upper)
	})
}
