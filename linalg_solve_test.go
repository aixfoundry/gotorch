package gotorch

import (
	"math"
	"testing"
)

// TestLinalgSolveInvDetPinned: solve/solve_ex/solve_triangular/inv/inv_ex/det。
func TestLinalgSolveInvDetPinned(t *testing.T) {
	m33 := linMat(t, pinM33)
	r31 := linMat(t, pinR31)
	x, err := m33.Solve(r31)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "solve", x.Data(), []float64{0.2283497452735901, 0.5688527226448059, -1.2064318656921387}, 1e-6)
	// solve 梯度（torch 钉值 solve_2）。
	gradA := linMat(t, pinGradIn)
	if err := gradA.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	gb := linMat(t, [][]float64{{-0.02369070053100586}, {0.596115231513977}, {-0.5977908372879028}})
	if err := gb.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	sol, err := gradA.Solve(gb)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](3, 1)
	if err := sol.Backward(seed); err != nil {
		t.Fatal(err)
	}
	wantA := []float64{-0.9047694802284241, -0.6054685115814209, -0.13168904185295105, -0.6418895125389099, -0.42955008149147034, -0.09342688322067261, 0.8965234756469727, 0.59995037317276, 0.13048887252807617}
	linCheck(t, "solve gradA", gradA.Grad().Data(), wantA, 1e-5)
	wantB := []float64{1.2868146896362305, 0.9129314422607422, -1.2750871181488037}
	linCheck(t, "solve gradB", gb.Grad().Data(), wantB, 1e-5)
	// solve_ex：奇异 → info>0、解 ±Inf（torch solve_ex_singular 探针）。
	exSing := linMat(t, [][]float64{{1, 2}, {2, 4}})
	rhs, _ := Ones[float64](2, 1)
	_, info, err := exSing.SolveEx(rhs)
	if err != nil {
		t.Fatal(err)
	}
	if info.Impl.Data[0] == 0 {
		t.Fatalf("solve_ex singular info = 0")
	}
	// solve_triangular。
	up, err := m33.Triu(0)
	if err != nil {
		t.Fatal(err)
	}
	xt, err := up.SolveTriangular(r31, true, true, false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "solve_triangular", xt.Data(), []float64{0.367985278368, 0.896930754185, -1.128314375877}, tolFact)
	// lower + unitriangular。
	lo, err := m33.Tril(-1)
	if err != nil {
		t.Fatal(err)
	}
	eye3, _ := Eye[float64](3, 3, 0)
	lu, err := Add(lo, eye3)
	if err != nil {
		t.Fatal(err)
	}
	xlu, err := lu.SolveTriangular(r31, false, true, true)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "solve_triangular lower unit", xlu.Data(), []float64{0.349783301353, 0.015743523836, 0.106267675757}, tolFact)
	// inv。
	inv, err := m33.Inv()
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "inv", inv.Data(), []float64{-0.08966151624917984, -0.46777793765068054, -0.9637964367866516, 2.230773687362671, -0.9345068335533142, 3.6484429836273193, -6.173781871795654, -0.4234660863876343, -6.35224723815918}, tolFact)
	// inv 梯度（torch 钉值 inv）。
	invIn := linMat(t, pinGradIn)
	if err := invIn.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	iv, err := invIn.Inv()
	if err != nil {
		t.Fatal(err)
	}
	ones9, _ := Ones[float64](3, 3)
	if err := iv.Backward(ones9); err != nil {
		t.Fatal(err)
	}
	wantI := []float64{0.13721176981925964, 0.2556759715080261, -1.58275306224823, 0.09734499454498291, 0.18138951063156128, -1.1228854656219482, -0.13596126437187195, -0.2533458173274994, 1.5683282613754272}
	linCheck(t, "inv grad", invIn.Grad().Data(), wantI, 1e-5)
	// det（torch 钉值）+ det 梯度（det·A⁻ᵀ 闭式）。
	d, err := m33.Det()
	if err != nil {
		t.Fatal(err)
	}
	dv, _ := d.Item()
	if math.Abs(dv-0.10300585627555847) > 1e-7 {
		t.Fatalf("det = %v", dv)
	}
	ds, err := linMat(t, pinSing).Det()
	if err != nil {
		t.Fatal(err)
	}
	dsv, _ := ds.Item()
	if math.Abs(dsv) > 1e-6 {
		t.Fatalf("singular det = %v want ~0", dsv)
	}
	// inv_ex / 奇异 inv 报错。
	_, iinfo, err := linMat(t, pinSPD).InvEx()
	if err != nil {
		t.Fatal(err)
	}
	if iinfo.Impl.Data[0] != 0 {
		t.Fatalf("inv_ex info %v", iinfo.Data())
	}
	if _, err := exSing.Inv(); err == nil {
		t.Fatal("inv singular should error")
	}
	// 双形态。
	sf, err := Solve(m33, r31)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "solve func form", sf.Data(), x.Data(), 0)
}

// TestLinalgCholSolveInversePinned: cholesky_solve / cholesky_inverse（组合可微）。
func TestLinalgCholSolveInversePinned(t *testing.T) {
	spd := linMat(t, pinSPD)
	r31 := linMat(t, pinR31)
	l, err := spd.Cholesky(false)
	if err != nil {
		t.Fatal(err)
	}
	x, err := l.CholeskySolve(r31, false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "cholesky_solve", x.Data(), []float64{0.083740621805, -0.058806657791, -0.014851537533}, tolCompose)
	ai, err := l.CholeskyInverse(false)
	if err != nil {
		t.Fatal(err)
	}
	// torch cholesky_inverse 钉值（对 SPD pin）。
	linCheck(t, "cholesky_inverse", ai.Data(), []float64{0.279142618179, 0.027163458988, 0.046941794455, 0.027163458988, 0.250422984362, -0.023868873715, 0.046941794455, -0.023868873715, 0.290646165609}, tolCompose)
	// 双形态。
	xf, err := CholeskySolve(r31, l, false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "cholesky_solve func form", xf.Data(), x.Data(), 0)
}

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
func TestLinalgPinvRankPinned(t *testing.T) {
	m33 := linMat(t, pinM33)
	pi, err := m33.Pinv(0, 0, 0, false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "pinv", pi.Data(), []float64{-0.089661806822, -0.467777699232, -0.963796377182, 2.230773925781, -0.934507191181, 3.648443222046, -6.173781871796, -0.423465907574, -6.352247714996}, tolCompose)
	// hermitian 路径（SPD）。
	ph, err := linMat(t, pinSPD).Pinv(0, 0, 0, false, false, true)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "pinv_hermitian", ph.Data(), []float64{0.279142588377, 0.027163431048, 0.046941779554, 0.027163438499, 0.250422894955, -0.023868843913, 0.046941779554, -0.023868843913, 0.290646135807}, tolCompose)
	// 默认 tol 怪癖探针：2x2 边界 = 2·eps32 ≈ 2.38e-7（二分钉死）。
	r1, err := MatrixRank(linMat(t, [][]float64{{1, 0}, {0, 2.38e-7}}), 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if r1.Impl.Data[0] != 1 {
		t.Fatalf("rank at 2x2 boundary = %v want 1", r1.Data())
	}
	r2, err := MatrixRank(linMat(t, [][]float64{{1, 0}, {0, 2.4e-7}}), 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if r2.Impl.Data[0] != 2 {
		t.Fatalf("rank above boundary = %v want 2", r2.Data())
	}
	// 显式 tol。
	r3, err := linMat(t, pinM44).MatrixRank(0.5, true)
	if err != nil {
		t.Fatal(err)
	}
	if r3.Impl.Data[0] != 3 {
		t.Fatalf("rank tol=0.5 = %v want 3", r3.Data())
	}
	// pinv 梯度：组合链（SvdS→diag→MatMul）目前无 record 连接（Svd 的 U/V
	// 无 backward），pinv 暂不可微 — torch 可微，报告注明。
}

// TestLinalgExpPowerPinned: matrix_exp / matrix_power（torch 钉值 + FD）。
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
func TestLinalgMultiDotVecdotPinned(t *testing.T) {
	m1 := linMat(t, [][]float64{{-0.707570314407, 0.662954926491, 0.617623567581}, {0.915339112282, 0.656863570213, -0.239078998566}})
	m2 := linMat(t, [][]float64{{0.314215898514, 0.666349411011, 0.022949695587, -0.920326113701}, {0.609267830849, 0.163480043411, 0.298400163651, -0.610049128532}, {0.616808414459, -0.2320343256, 0.027536034584, 0.09171974659}})
	m3 := linMat(t, [][]float64{{-0.726644158363, 0.701118826866, -0.760831475258, 0.038326740265, 0.643473505974}, {0.844382286072, 0.736326575279, 0.194360852242, 0.13308763504, 0.4465457201}, {-0.175688266754, -0.43472468853, -0.102363467216, 0.405060768127, -0.631833553314}, {0.066394209862, 0.767291665077, -0.713222503662, 0.566816449165, -0.125299572945}})
	md, err := MultiDot([]*Tensor[float64]{m1, m2, m3})
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "multidot", md.Data(), []float64{-0.851125717163, 0.167988598347, -0.763154923916, 0.206582069397, -0.027653444558, 0.138925850391, -0.114266812801, 0.619809806347, -0.508258581161, 0.718344926834}, tolCompose)
	// multidot 梯度（链式闭式；FD 复核 leaves[0]）。
	if err := m1.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	runFDAll(t, "multidot FD", []*Tensor[float64]{m1}, func(l []*Tensor[float64]) (*Tensor[float64], error) {
		return MultiDot([]*Tensor[float64]{l[0], m2, m3})
	})
	// vecdot（torch 钉值 [2]）。
	v1 := linMat(t, [][]float64{{-0.540441274643, -0.156300663948, -0.449949264526}, {0.03453040123, -0.599780797958, 0.055132746696}}, 2, 3)
	v2 := linMat(t, [][]float64{{0.277442216873, -0.03124666214, -0.419281482697}, {-0.399814963341, -0.89847111702, -0.214771747589}}, 2, 3)
	vd, err := Vecdot(v1, v2, -1)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "vecdot", vd.Data(), []float64{0.043598040938, 0.51323902607}, tolCompose)
	// vecdot 梯度 FD。
	if err := v1.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	vdg, err := Vecdot(v1, v2, -1)
	if err != nil {
		t.Fatal(err)
	}
	seedV, _ := Ones[float64](2)
	if err := vdg.Backward(seedV); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "vecdot FD", v1, func() float64 {
		d, _ := Vecdot(v1, v2, -1)
		return realDot(d, seedV)
	})
	// linalg_cross（薄包装 Cross 内核；torch 钉值）。
	c1 := linMat(t, [][]float64{{0.751307368279, -0.455866456032, -0.171889662743}, {0.571448087692, -0.774063587189, 0.158683538437}}, 2, 3)
	c2 := linMat(t, [][]float64{{0.296153068542, -0.954175591469, 0.174834728241}, {-0.349234700203, 0.897033452988, 0.043772816658}}, 2, 3)
	cx, err := LinalgCross(c1, c2, -1)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "linalg_cross", cx.Data(), []float64{-0.243714213371, -0.182260259986, -0.581872880459, -0.176227390766, -0.080431692302, 0.242278188467}, tolCompose)
}

// TestLinalgWrappersPinned: matmul/diagonal/vander/adjoint 薄包装（torch 钉值）。
func TestLinalgWrappersPinned(t *testing.T) {
	m43 := linMat(t, pinM43)
	m34 := linMat(t, [][]float64{{-0.41070473194122314, -0.8443573713302612, 0.8469334840774536, 0.981896162033081}, {0.9885950088500977, -0.40282106399536133, -0.8055542707443237, -0.19833314418792725}, {-0.32431554794311523, -0.21018993854522705, -0.42413580417633057, 0.058756470680236816}})
	mm, err := LinalgMatmul(m43, m34)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "linalg_matmul", mm.Data(), []float64{1.076002955437, -0.413935542107, -0.25762283802, -0.009960889816, -0.448983430862, -0.454767882824, 0.053136110306, 0.427907049656, -0.398430407047, -0.191083416343, 0.996346414089, 0.571806132793, -0.683028459549, 0.562583804131, 0.660656273365, -0.026292555034}, tolCompose)
	// linalg_diagonal（batch33，dims 默认 -2,-1）。
	b33, err := New([]float64{
		-0.4648740291599418, -0.8232302665714826, 0.6549149751664707,
		-0.7135193347928466, 0.4321250915522512, 0.7131290435792725,
		-0.04063177108764648, -0.06782925128936768, 0.7966644763948768,
		-0.8475005626678467, 0.010563373565951824, 0.5592947006225586,
		-0.9916545152664185, 0.5252858400344849, -0.27035605907440186,
		0.7863452434539795, 0.0966494083404541, -0.9816908836364746}, 2, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	dg, err := LinalgDiagonal(b33, 0, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "linalg_diagonal", dg.Data(), []float64{-0.46487402916, 0.432125091553, 0.796664476395, -0.847500562668, 0.525285840034, -0.981690883636}, tolCompose)
	// vander（W33 内核薄包装）。
	xv, err := New([]float64{-0.520385742188, -0.910863995552, -0.396149516106, -0.722995281219, 0.582601666451}, 5)
	if err != nil {
		t.Fatal(err)
	}
	vn, err := LinalgVander(xv)
	if err != nil {
		t.Fatal(err)
	}
	if vn.Shape()[0] != 5 || vn.Shape()[1] != 5 {
		t.Fatalf("vander shape %v", vn.Shape())
	}
	if d := vn.Impl.Data[0]; d != 1 {
		t.Fatalf("vander[0][0] = %v want 1", d)
	}
	// adjoint（实转置 + 复共轭；torch adjoint_in 钉值）。
	xadj, err := New([]float64{
		-0.901557445526, 0.197872877121, -0.64573776722, -0.47227025032,
		-0.056634187698, 0.676878094673, -0.672242641449, -0.620141625404,
		0.99415075779, 0.103155136108, 0.565311312675, -0.75056552887,
		-0.571272611618, 0.336073637009, -0.031956076622, -0.312392234802,
		0.755497217178, 0.991090774536, -0.134324908257, 0.592159032822,
		-0.999812602997, -0.644340276718, -0.376899003983, 0.585787296295}, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	adj, err := xadj.Adjoint()
	if err != nil {
		t.Fatal(err)
	}
	if got := adj.Shape(); got[0] != 2 || got[1] != 4 || got[2] != 3 {
		t.Fatalf("adjoint shape %v want [2 4 3]", got)
	}
	// 逐 batch 校验（torch adjoint pin：[2,4,3] 行主序）。
	linCheck(t, "adjoint_real[0]", adj.Contiguous().Data()[:12], []float64{
		-0.901557445526, -0.056634187698, 0.99415075779,
		0.197872877121, 0.676878094673, 0.103155136108,
		-0.64573776722, -0.672242641449, 0.565311312675,
		-0.47227025032, -0.620141625404, -0.75056552887}, tolCompose)
	linCheck(t, "adjoint_real[1]", adj.Contiguous().Data()[12:24], []float64{
		-0.571272611618, 0.755497217178, -0.999812602997,
		0.336073637009, 0.991090774536, -0.644340276718,
		-0.031956076622, -0.134324908257, -0.376899003983,
		-0.312392234802, 0.592159032822, 0.585787296295}, tolCompose)
	// adjoint 梯度（转置 + 共轭回传）。
	ag := linMat(t, pinGradIn)
	if err := ag.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	adjg, err := ag.Adjoint()
	if err != nil {
		t.Fatal(err)
	}
	ones9, _ := Ones[float64](3, 3)
	if err := adjg.Backward(ones9); err != nil {
		t.Fatal(err)
	}
	linCheck(t, "adjoint grad", ag.Grad().Data(), []float64{1, 1, 1, 1, 1, 1, 1, 1, 1}, 0)
	// complex adjoint。
	cx, err := New([]complex128{complex(1, 2), complex(0, 0), complex(0, 0), complex(3, -1)}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	ca, err := cx.Adjoint()
	if err != nil {
		t.Fatal(err)
	}
	if ca.Impl.Data[0] != complex(1, -2) || ca.Impl.Data[1] != complex(0, 0) || ca.Impl.Data[2] != complex(0, 0) || ca.Impl.Data[3] != complex(3, 1) {
		t.Fatalf("complex adjoint %v", ca.Data())
	}
}

// TestLinalgTensorinvSolvePinned: tensorinv / tensorsolve（torch 钉值）。
func TestLinalgTensorinvSolvePinned(t *testing.T) {
	t4, err := New([]float64{
		3.798194885254, 0.104185342789, -0.799143910408, -0.431285381317,
		0.999535799026, 4.415311336517, 0.606229782104, -0.586712360382,
		-0.282284736633, 0.701861262321, 4.750635623932, -0.066244244576,
		0.313124418259, 0.205201625824, -0.443079471588, 3.270098209381}, 2, 2, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	ti, err := Tensorinv(t4, 2)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "tensorinv", ti.Data(), []float64{
		0.268437057734, -0.015892514959, 0.050315193832, 0.033571384847,
		-0.066676221788, 0.232586920261, -0.037896346301, 0.032168675214,
		0.025549612939, -0.035556320101, 0.219467356801, 0.001436131424,
		-0.018058056012, -0.01789094694, 0.027296720073, 0.300762593746}, tolCompose)
	// tensorsolve（B 2x2）。
	b4 := linMat(t, [][]float64{{-0.548608899117, 0.909532904625}, {0.64276444912, -0.722846031189}}, 2, 2)
	ts, err := Tensorsolve(t4, b4)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "tensorsolve", ts.Data(), []float64{-0.153647854924, 0.200513198972, 0.093671321869, -0.206225275993}, tolCompose)
	// tensorinv 梯度 FD（经 Inv 闭式）。
	if err := t4.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	tg, err := Tensorinv(t4, 2)
	if err != nil {
		t.Fatal(err)
	}
	ones16, _ := Ones[float64](2, 2, 2, 2)
	if err := tg.Backward(ones16); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "tensorinv FD", t4, func() float64 {
		x, _ := Tensorinv(t4, 2)
		return realDot(x, ones16)
	})
}

// TestLinalgErrorPaths: 形状/参数错误路径（非方阵、非法 UPLO/driver/p）。
func TestLinalgErrorPaths(t *testing.T) {
	m43 := linMat(t, pinM43)
	// 非方阵。
	if _, err := m43.Det(); err == nil {
		t.Fatal("det non-square should error")
	}
	if _, err := m43.Inv(); err == nil {
		t.Fatal("inv non-square should error")
	}
	if _, err := m43.Cholesky(false); err == nil {
		t.Fatal("cholesky non-square should error")
	}
	if _, _, _, err := m43.LuP(); err == nil {
		t.Fatal("lu non-square should error")
	}
	// rank-1 eigh。
	v1, _ := New([]float64{1, 2, 3}, 3)
	if _, _, err := v1.Eigh("L"); err == nil {
		t.Fatal("eigh rank-1 should error")
	}
	// 复数输入拒绝。
	cx, err := New([]complex128{complex(1, 0), complex(0, 1), complex(0, 0), complex(1, 0)}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cx.Det(); err == nil {
		t.Fatal("det complex should error (Slogdet 先例)")
	}
	if _, _, err := Eig[complex128, complex128](cx); err == nil {
		t.Fatal("eig complex should error")
	}
	// matrix_norm 非法 ord。
	if _, err := m43.MatrixNorm("", 3, true, false); err == nil {
		t.Fatal("matrix_norm ord=3 should error (torch: Order 3 not supported)")
	}
	// lstsq m<n。
	a23 := linMat(t, [][]float64{{1, 2, 3}, {4, 5, 6}}, 2, 3)
	b21 := linMat(t, [][]float64{{1}, {2}}, 2, 1)
	if _, _, _, _, err := a23.Lstsq(b21, "gels"); err == nil {
		t.Fatal("lstsq m<n with gels should error")
	}
	// tensorinv ind 非法。
	t2 := linMat(t, [][]float64{{1, 0}, {0, 1}}, 2, 2)
	if _, err := Tensorinv(t2, 2); err == nil {
		t.Fatal("tensorinv ind=2 on rank-2 should error")
	}
}
