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

// TestOrmqrRectPins: 矩形 geqrf(4×2) + ormqr 裁定钉值（torch 2.12.1 探针：
// a=[[1.541,-0.2934],[-2.1788,0.5684],[-1.0845,-1.3986],[0.4033,0.8380]]，
// g/tau 见 TestOutFinalOrmqr 段同源；LAPACK 只施加 k=tau.numel 个反射，
// HouseholderProduct 的全 m×m Q 与其数学等价——探针 r1-r4 逐值一致，
// 裁定为一致，钉值收口）。f64 四方向 + f32 left/no-transpose。
func TestOrmqrRectPins(t *testing.T) {
	a, _ := gotorch.New([]float64{
		1.5409961082440433, -0.2934289057609464,
		-2.1787893820745574, 0.5684312772806678,
		-1.084522342424021, -1.3985953953708767,
		0.4033468476292993, 0.8380263329976598}, 4, 2)
	g, tau, err := Geqrf(a)
	if err != nil {
		t.Fatal(err)
	}
	other, _ := gotorch.New([]float64{
		-0.7192575784693592, -0.40334352493217457, -0.5966353626151273,
		0.18203648506130554, -0.8566745932963743, 1.100604170903427,
		-1.0711873631091473, 0.12270123916331216, -0.5663174751548546,
		0.37311463418249957, -0.8919953148065625, -1.509107744632202}, 4, 3)
	o4, _ := gotorch.New([]float64{
		0.3703935333738153, 1.4565026067903366, 0.9398099079535257, 0.7748488177844168,
		0.19186942747902466, 1.2637947253235853, -1.29043510317847, -0.7911026902762878,
		-0.020879472995974358, -0.7184800423600348, 0.5186367489510352, -1.3125219619835629}, 3, 4)
	want := map[string][]float64{
		"left":   {-0.5182683622593937, 0.4670845388344222, 0.6384873255011954, -1.219827050827555, 0.3352345623695602, -0.6193806606601696, -0.25846249267545746, -1.1591811426829992, -0.1300847952792335, -0.11722906565888033, -0.18176219039214794, -1.8322675685934162},
		"leftT":  {0.06627342976775208, -0.25856947137757436, 1.1386121452618103, -1.2162562804540409, 0.743956986227801, -0.22411626673771073, -0.5925119678155523, -1.0176271295970463, -0.6751821470694275, 0.04882319083398984, -0.22670123479093895, -1.5371689283979604},
		"right":  {1.1377327510689499, -0.06762324400279285, 1.5119962831650127, 0.3963370918454551, 0.47356023821370496, -1.0457569078207831, 0.07657018409222571, -1.6128631077901894, -0.15173901441907836, 1.277397683842947, -0.726585275546723, -0.5706590644933639},
		"rightT": {0.49577517138706173, -0.03636945626500168, 1.8556028835414073, 0.22769880838871148, -0.5469230733114769, -0.6499991587668412, 0.39399129689366913, -1.7459107395535505, 0.7362417405842245, 0.8908763054339026, -0.9749261153420219, -0.47133223863429186},
	}
	for _, tc := range []struct {
		name     string
		other    *gotorch.Tensor[float64]
		left, tr bool
	}{{"left", other, true, false}, {"leftT", other, true, true}, {"right", o4, false, false}, {"rightT", o4, false, true}} {
		got, err := Ormqr(g, tau, tc.other, tc.left, tc.tr)
		if err != nil {
			t.Fatalf("ormqr %s: %v", tc.name, err)
		}
		if !approxF(got.Data(), want[tc.name], 1e-9) {
			t.Fatalf("ormqr %s = %v, want %v", tc.name, got.Data(), want[tc.name])
		}
	}
	// f32：geqrf/ormqr 全 f32 流（torch f32 探针）。
	af, _ := gotorch.New([]float32{1.5409961, -0.2934289, -2.1787894, 0.5684313, -1.0845223, -1.3985954, 0.40334685, 0.83802634}, 4, 2)
	gf, tauf, err := Geqrf(af)
	if err != nil {
		t.Fatal(err)
	}
	otherf, _ := gotorch.New([]float32{
		-0.7192576, -0.4033435, -0.59663536,
		0.18203649, -0.8566746, 1.1006042,
		-1.0711874, 0.12270124, -0.5663175,
		0.37311463, -0.8919953, -1.5091077}, 4, 3)
	r1f, err := Ormqr(gf, tauf, otherf, true, false)
	if err != nil {
		t.Fatal(err)
	}
	wantF32 := []float32{-0.51826835, 0.46708462, 0.6384872, -1.2198271, 0.33523458, -0.6193806, -0.25846264, -1.159181, -0.13008481, -0.117229044, -0.1817622, -1.8322675}
	if !approxF(r1f.Data(), wantF32, 1e-5) {
		t.Fatalf("ormqr f32 = %v, want %v", r1f.Data(), wantF32)
	}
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
