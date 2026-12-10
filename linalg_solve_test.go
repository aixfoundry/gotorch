package gotorch

import (
	"math"
	"testing"
)

// TestLinalgSolveInvDetPinned: solve/solve_ex/solve_triangular/inv/inv_ex/det。
// TestLinalgLstsqPinned: lstsq（driver=gels）forward + 梯度（torch 钉值）。
func TestLinalgLstsqPinned(t *testing.T) {
	m43 := linMat(t, pinM43)
	r41 := linMat(t, pinR41)
	x, rank, resid, sv, err := m43.Lstsq(r41, "gels")
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "lstsq_solution", x.Data(), []float64{0.144710749388, -0.282268434763, -0.224040403962}, tolCompose)
	if rank.Impl.Data[0] != 3 {
		t.Fatalf("lstsq rank %v", rank.Data())
	}
	if math.Abs(resid.Impl.Data[0]-3.3426599502563477) > 1e-4 {
		t.Fatalf("lstsq residuals %v want 3.3426599502563477", resid.Data())
	}
	if sv.Numel() != 0 {
		t.Fatalf("lstsq singular_values should be empty (gels), got %d", sv.Numel())
	}
	// 非 gels driver 报错。
	if _, _, _, _, err := m43.Lstsq(r41, "gelsd"); err == nil {
		t.Fatal("lstsq driver gelsd should error (only 'gels' supported)")
	}
	// 梯度（torch gradpin lstsq）。
	a2 := linMat(t, [][]float64{{-0.793380618095398, 0.9403117895126343}, {0.8961402177810669, 0.9574174880981445}, {-0.3464726209640503, 0.8400545120239258}, {-0.8994500637054443, -0.08336591720581055}})
	b2 := linMat(t, [][]float64{{0.7215811014175415}, {-0.02369070053100586}, {0.596115231513977}, {-0.5977908372879028}})
	if err := a2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := b2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	x2, _, _, _, err := a2.Lstsq(b2, "gels")
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](2, 1)
	if err := x2.Backward(seed); err != nil {
		t.Fatal(err)
	}
	wantA := []float64{0.09301237761974335, 0.06471441686153412, -0.104563869535923, -0.5442862510681152, 0.0905279666185379, -0.02501600980758667, -0.3213657736778259, -0.060239315032958984}
	linCheck(t, "lstsq gradA", a2.Grad().Data(), wantA, 1e-4)
	wantB := []float64{0.0408056378364563, 0.7943445444107056, 0.19652432203292847, -0.43206486105918884}
	linCheck(t, "lstsq gradB", b2.Grad().Data(), wantB, 1e-4)
}

// TestLinalgPinvRankPinned: pinv（默认 rcond = max(m,n)·eps32 探针钉死）。
func TestLinalgExpPowerPinned(t *testing.T) {
	m33 := linMat(t, pinM33)
	me, err := m33.MatrixExp()
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "matrix_exp", me.Data(), []float64{2.506875514984, -0.38455414772, -0.421244382858, -1.021807909012, 0.669914364815, -0.028034597635, -1.312350273132, 0.369391590357, 1.239033699036}, 1e-5)
	// exp(0) = I。
	z, _ := Zeros[float64](3, 3)
	mz, err := z.MatrixExp()
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "matrix_exp_zero", mz.Data(), []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}, 1e-9)
	// exp 梯度 FD。
	if err := m33.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	me2, err := m33.MatrixExp()
	if err != nil {
		t.Fatal(err)
	}
	ones9, _ := Ones[float64](3, 3)
	if err := me2.Backward(ones9); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "matrix_exp FD", m33, func() float64 {
		e, _ := m33.MatrixExp()
		return realDot(e, ones9)
	})
	// matrix_power：0/3/-2（torch 钉值）。
	mp0, err := m33.MatrixPower(0)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "matrix_power_0", mp0.Data(), []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}, 0)
	mp3, err := m33.MatrixPower(3)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "matrix_power_3", mp3.Data(), []float64{1.023264050484, -0.245825529099, -0.266760289669, -0.672577440739, -0.158766418695, -0.038475207984, -0.813368558884, 0.241004452109, 0.239145338535}, 1e-5)
	mpn2, err := m33.MatrixPower(-2)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "matrix_power_-2", mpn2.Data(), []float64{4.914801120758, 0.887218475342, 4.502027511597, -24.809377670288, -1.715195655823, -28.735317230225, 38.826282501221, 5.973651885986, 44.756320953369}, 1e-4)
	// mp 梯度 FD（新叶子：m33 的 grad 已被 exp 用过）。
	mpIn := linMat(t, pinM33)
	if err := mpIn.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	mp, err := mpIn.MatrixPower(3)
	if err != nil {
		t.Fatal(err)
	}
	if err := mp.Backward(ones9); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "matrix_power FD", mpIn, func() float64 {
		p, _ := mpIn.MatrixPower(3)
		return realDot(p, ones9)
	})
	// 奇异阵 n<0 报错（exactly-singular 2x2；pinSing 经 f32 舍入仅数值奇异）。
	if _, err := linMat(t, [][]float64{{1, 2}, {2, 4}}).MatrixPower(-1); err == nil {
		t.Fatal("matrix_power(-1) singular should error")
	}
}

// TestLinalgMultiDotVecdotPinned: multi_dot（DP 最优序）+ vecdot + cross。
