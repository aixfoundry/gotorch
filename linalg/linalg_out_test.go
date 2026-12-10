package linalg

import (
	"errors"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// linalg_out_test.go：迁入符号的 out= 写入段（root out_reduce_test.go/
// out_dual_test.go/out_math_test.go/out_nn_test.go 对应段随迁；断言
// helper 与 root 同名各自维护，双份需同步）。

// --- out_reduce_test.go TestOutLinalg 迁入段 ---

func TestOutLinalg(t *testing.T) {
	m := outR64(t, []float64{4, 0, 0, 9}, 2, 2)
	dst, _ := gotorch.Zeros[float64](2, 2)
	if err := CholeskyOut(dst, m, false); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{2, 0, 0, 3}, "linalg_cholesky.out")

	i, _ := gotorch.Zeros[float64](2, 2)
	if err := InvOut(i, m); err != nil {
		t.Fatal(err)
	}
	outRWant(t, i.Data(), []float64{0.25, 0, 0, 1.0 / 9}, "inverse.out") // torch 探针

	dstSol, _ := gotorch.Zeros[float64](2, 1)
	bv := outR64(t, []float64{1, 2}, 2, 1)
	if err := SolveOut(dstSol, m, bv); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dstSol.Data(), []float64{0.25, 0.2222222}, "linalg_solve.out") // torch 探针
	checkOutErrors(t, "inverse.out", func(d *gotorch.Tensor[float64]) error { return InvOut(d, m) }, []int{2, 2}, 4)
}

// --- out_reduce_test.go TestOutBatch2Smoke 迁入段（linalg 抽样 must 行）---

func TestOutBatch2SmokeLinalg(t *testing.T) {
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	a2 := outR64(t, []float64{1, 2, 3, 4}, 2, 2)
	b2 := outR64(t, []float64{5, 6, 7, 8}, 2, 2)
	zLinalgMatmulOut, _ := gotorch.Zeros[float64](2, 2)
	must(LinalgMatmulOut(zLinalgMatmulOut, a2, b2))
	zCondOut, _ := gotorch.Zeros[float64](1)
	must(CondOut(zCondOut, outR64(t, []float64{4, 0, 0, 2}, 2, 2), "", 0, false))
	zLinalgCrossOut, _ := gotorch.Zeros[float64](3)
	must(LinalgCrossOut(zLinalgCrossOut, outR64(t, []float64{1, 0, 0}, 3), outR64(t, []float64{0, 1, 0}, 3), 0))
	zEigvalshOut, _ := gotorch.Zeros[float64](2)
	must(EigvalshOut(zEigvalshOut, outR64(t, []float64{2, 0, 0, 3}, 2, 2), ""))
	ev, evv, eerr := Eig[float64, complex128](outR64(t, []float64{2, 1, 0, 3}, 2, 2))
	if eerr != nil {
		t.Fatal(eerr)
	}
	zW, _ := gotorch.Zeros[complex128](ev.Shape()...)
	zV, _ := gotorch.Zeros[complex128](evv.Shape()...)
	must(EigOut(zW, zV, outR64(t, []float64{2, 1, 0, 3}, 2, 2)))
	must(EigvalsOut(zW, outR64(t, []float64{2, 1, 0, 3}, 2, 2)))
	zHouseholderProductOut, _ := gotorch.Zeros[float64](2, 2)
	must(HouseholderProductOut(zHouseholderProductOut, outR64(t, []float64{1, 0, 0, 1}, 2, 2), outR64(t, []float64{0, 0}, 2)))
	zOrgqrOut, _ := gotorch.Zeros[float64](2, 2)
	must(OrgqrOut(zOrgqrOut, outR64(t, []float64{1, 0, 0, 1}, 2, 2), outR64(t, []float64{0, 0}, 2)))
	zLinalgInvOut, _ := gotorch.Zeros[float64](2, 2)
	must(LinalgInvOut(zLinalgInvOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2)))
	zLdlFactorOut, _ := gotorch.Zeros[float64](2, 2)
	z2LdlFactorOut, _ := gotorch.Zeros[int64](2)
	must(LdlFactorOut(zLdlFactorOut, z2LdlFactorOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2)))
	zLdlSolveOut, _ := gotorch.Zeros[float64](2, 1)
	must(LdlSolveOut(zLdlSolveOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2), outR64(t, []float64{1, 2}, 2), outR64(t, []float64{1, 2}, 2, 1)))
	zMatrixNormOut, _ := gotorch.Zeros[float64]()
	must(MatrixNormOut(zMatrixNormOut, outR64(t, []float64{1, 2, 3, 4}, 2, 2), "fro", 0, false, false))
	zMatrixPowerOut, _ := gotorch.Zeros[float64](2, 2)
	must(MatrixPowerOut(zMatrixPowerOut, outR64(t, []float64{2, 0, 0, 3}, 2, 2), 2))
	zLinalgMatrixPowerOut, _ := gotorch.Zeros[float64](2, 2)
	must(LinalgMatrixPowerOut(zLinalgMatrixPowerOut, outR64(t, []float64{2, 0, 0, 3}, 2, 2), 2))
	zMatrixRankOut, _ := gotorch.Zeros[int64]()
	must(MatrixRankOut(zMatrixRankOut, outR64(t, []float64{4, 0, 0, 2}, 2, 2), 0.1, true))
	zMatrixRankTolTensorOut, _ := gotorch.Zeros[int64]()
	must(MatrixRankTolTensorOut(zMatrixRankTolTensorOut, outR64(t, []float64{4, 0, 0, 2}, 2, 2), outR64(t, []float64{0.1}, 1)))
	zLinalgNormOut, _ := gotorch.Zeros[float64]()
	must(LinalgNormOut(zLinalgNormOut, outR64(t, []float64{1, 2, 3, 4}, 2, 2), "", 0, false, nil, false))
	zLinalgVectorNormOut, _ := gotorch.Zeros[float64](2)
	must(LinalgVectorNormOut(zLinalgVectorNormOut, outR64(t, []float64{1, 2, 3, 4}, 2, 2), 2, []int{1}, false))
	zSolveExOut, _ := gotorch.Zeros[float64](2, 1)
	z2SolveExOut, _ := gotorch.Zeros[int64]()
	must(SolveExOut(zSolveExOut, z2SolveExOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2), outR64(t, []float64{1, 2}, 2, 1)))
	zSolveTriangularOut, _ := gotorch.Zeros[float64](2, 1)
	must(SolveTriangularOut(zSolveTriangularOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2), outR64(t, []float64{1, 2}, 2, 1), false, true, false))
	zTensorinvOut, _ := gotorch.Zeros[float64](2, 2)
	must(TensorinvOut(zTensorinvOut, outR64(t, []float64{4, 1, 2, 1}, 2, 2), 1))
	zTensorsolveOut, _ := gotorch.Zeros[float64](2)
	must(TensorsolveOut(zTensorsolveOut, outR64(t, []float64{1, 0, 0, 1}, 2, 2), outR64(t, []float64{1, 2}, 2)))
	zVecdotOut, _ := gotorch.Zeros[float64]()
	must(VecdotOut(zVecdotOut, outR64(t, []float64{1, 2}, 2), outR64(t, []float64{3, 4}, 2), 0))
}

// --- out_dual_test.go TestOutDualQrSvdSlogdetFrexp 迁入段 ---

func TestOutDualSvd(t *testing.T) {
	a, _ := gotorch.New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 10}, 3, 3)
	// torch: svd S=[17.4125, 0.8752, 0.1969]
	du, _ := gotorch.Zeros[float64](3, 3)
	ds, _ := gotorch.Zeros[float64](3)
	dvh, _ := gotorch.Zeros[float64](3, 3)
	if err := SvdOut(du, ds, dvh, a, false); err != nil {
		t.Fatal(err)
	}
	// 重构校验 A = U·diag(S)·Vh
	diagS, _ := gotorch.New([]float64{ds.Data()[0], 0, 0, 0, ds.Data()[1], 0, 0, 0, ds.Data()[2]}, 3, 3)
	us, err := gotorch.MatMul(du, diagS)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := gotorch.MatMul(us, dvh)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(rec.Data(), a.Data(), 1e-9) {
		t.Fatalf("svd reconstruction %v", rec.Data())
	}
	// S 因子恒正钉 [17.4125, 0.8752, 0.1969]；U/Vh 符号约定随仓库
	// svdFixSigns（与 torch 可差全局列符号——S 与重构不变），测试按
	// U·S·Vh 重构校验而非逐符号钉。
	if !approxF(ds.Data(), []float64{17.412506103515625, 0.8751605153083801, 0.19686631858348846}, 1e-6) {
		t.Fatalf("svd S %v", ds.Data())
	}
	// 双 dst 形状不匹配
	dbad, _ := gotorch.Zeros[float64](4)
	if err := SvdOut(dbad, ds, dvh, a, false); !errors.Is(err, gotorch.ErrShapeMismatch) {
		t.Fatalf("svd dstU mismatch: %v", err)
	}
	if err := SvdOut(du, dbad, dvh, a, false); !errors.Is(err, gotorch.ErrShapeMismatch) {
		t.Fatalf("svd dstS mismatch: %v", err)
	}
}

// --- out_math_test.go CholeskySolveOut / CholeskyInverseOut（单位阵）迁入段 ---

func TestOutCholSolveInverse(t *testing.T) {
	eye2, _ := gotorch.Eye[float64](2, 2, 0)
	bcol, _ := gotorch.Ones[float64](2, 1)
	csdst, _ := gotorch.Zeros[float64](2, 1)
	if err := CholeskySolveOut(csdst, bcol, eye2, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, csdst.Data(), []float64{1, 1}, 1e-12, "cholesky_solve.out")
	cidst, _ := gotorch.Zeros[float64](2, 2)
	if err := CholeskyInverseOut(cidst, eye2, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, cidst.Data(), []float64{1, 0, 0, 1}, 1e-9, "cholesky_inverse.out")
}

// --- out_nn_test.go TestOutFinalLinalg ormqr 段迁入 ---

func TestOutFinalOrmqr(t *testing.T) {
	// ormqr 的 input 是 geqrf 的输出 A/tau（torch 探针 geqrf([[1,2],[3,4]])
	// 后 ormqr(ones(2,2)) = [[-1.2649,-1.2649],[-0.6325,-0.6325]]）。
	a0, _ := gotorch.New([]float64{1, 2, 3, 4}, 2, 2)
	g, tau, err := Geqrf(a0)
	if err != nil {
		t.Fatal(err)
	}
	other, _ := gotorch.New([]float64{1, 1, 1, 1}, 2, 2)
	do, _ := gotorch.Zeros[float64](2, 2)
	if err := OrmqrOut(do, g, tau, other, true, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, do.Data(), []float64{-1.2649110640673518, -1.2649110640673518, -0.6324555320336759, -0.6324555320336759}, 1e-9, "ormqr.out")
	// Ormqr：Q·other 与 HouseholderProduct 构造一致（正交性断言；root
	// ops_math_test.go 同款段随迁）。
	ga2, _ := gotorch.TensorFrom([]float64{4, 1, 2, 3, 8, 7}, []int{3, 2})
	tau2, _ := gotorch.TensorFrom([]float64{0.5, 0.8}, []int{2})
	other2, _ := gotorch.TensorFrom([]float64{1, 0, 0, 1, 0, 0}, []int{3, 2})
	q2, err := HouseholderProduct(ga2, tau2)
	if err != nil {
		t.Fatal(err)
	}
	leftRes, err := Ormqr(ga2, tau2, other2, true, false)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := gotorch.MatMul(q2, other2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(leftRes.Data(), ref.Data(), 1e-12) {
		t.Fatalf("ormqr left %v want %v", leftRes.Data(), ref.Data())
	}
}
