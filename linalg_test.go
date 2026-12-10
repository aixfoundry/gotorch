package gotorch

import (
	"math"
	"slices"
	"testing"
)

// linalg_test.go：torch.linalg 分解族测试。钉值全部来自真 PyTorch 2.12.1
// （wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3，f64，
// seed 20261209；生成脚本 /tmp/opencode/pins2_full.py 与 pins2_grads.py，
// 表 pins2.json / grads2.json）。SVD 特征向量符号按 svdFixSigns 的约定
// （Vh 行最大 |·| 取正）对齐 torch 因子后再钉值。

// linMat builds a f64 matrix test tensor from rows.
func linMat(t *testing.T, rows [][]float64, size ...int) *Tensor[float64] {
	t.Helper()
	flat := make([]float64, 0)
	for _, r := range rows {
		flat = append(flat, r...)
	}
	sz := []int{len(rows), len(rows[0])}
	if len(size) > 0 {
		sz = size
	}
	tt, err := New(flat, sz...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// linCheck compares got vs want elementwise.
func linCheck(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > tol {
			t.Fatalf("%s[%d] = %v, want %v (diff %v)", name, i, got[i], want[i], math.Abs(got[i]-want[i]))
		}
	}
}

// linF64List flattens a nested pin literal.
func linF64List(v [][]float64) []float64 {
	out := make([]float64, 0)
	for _, r := range v {
		out = append(out, r...)
	}
	return out
}

// pin matrices (torch 2.12.1, seed 20261209)。
var (
	pinM22 = [][]float64{{-0.7902437448501587, -0.21704161167144775}, {0.15886878967285156, -0.8751378059387207}}
	pinM33 = [][]float64{{0.7706084251403809, -0.2640354633331299, -0.26857078075408936},
		{-0.8605380058288574, -0.5542452335357666, -0.18776798248291016},
		{-0.6915913820266724, 0.29356563091278076, 0.11611807346343994}}
	pinM43 = [][]float64{{0.22377431392696379, 0.9409528970727356, -0.7328875064854888},
		{0.3807495832436913, -0.054009675979949825, 0.7375967502590567},
		{0.5428189039228019, -0.3650932312011271, -0.5717803239818475},
		{-0.18358886241912842, -0.8616018295288086, -0.2878246307373047}}
	pinM44 = [][]float64{{-0.9509888887405396, -0.14390742778778076, -0.6291769742965698, -0.5647552013397217},
		{0.2567269802093506, 0.164436936378479, -0.49760866165161133, -0.5116086006164551},
		{-0.2273545265197754, 0.3675246238708496, -0.9582972526550293, 0.72676682472229},
		{0.22641849517822266, -0.9390840530395508, 0.9643834829330444, -0.5333937406539917}}
	pinSPD    = [][]float64{{3.735682249069214, -0.4663684368133545, -0.6416438221931458}, {-0.4663684368133545, 4.082970142364502, 0.41063007712364197}, {-0.6416438221931458, 0.41063007712364197, 3.577962875366211}}
	pinSing   = [][]float64{{-0.6813918352130608, 0.8740560412416262, 0.4339385628698935}, {-0.41533398628227855, 0.028399407864028225, 0.3892850279812467}, {0.6383516192442593, -0.2709765732289195, -0.5420736670492747}}
	pinB33    = [][]float64{{0.9885950088500977, -0.40282106399536133, -0.8055542707443237}, {-0.19833314418792725, -0.32431554794311523, -0.21018993854522705}, {-0.42413580417633057, 0.058756470680236816, 0.14621460437774658}}
	pinR31    = [][]float64{{0.3497833013534546}, {-0.28525829315185547}, {-0.13101768493652344}}
	pinR41    = [][]float64{{-0.9674179553985596}, {-0.9850115776062012}, {0.905994176864624}, {-0.8968878984451294}}
	pinB33x   = [][]float64{{0.22377431392696379, 0.9409528970727356}, {0.3807495832436913, -0.054009675979949825}}
	pinGradIn = [][]float64{{-0.793380618095398, 0.9403117895126343, 0.8961402177810669},
		{0.9574174880981445, -0.3464726209640503, 0.8400545120239258},
		{-0.8994500637054443, -0.08336591720581055, 0.7215811014175415}}
)

// LAPACK blocked kernels (MKL) vs our naive elimination agree to ~1e-8 on
// well-conditioned 3x3/4x4; factor-family pins use 1e-6, closed-form
// formulas 1e-7, compositions 1e-5.
const (
	tolFact    = 1e-6
	tolForm    = 1e-7
	tolCompose = 1e-5
)

// TestLinalgCholeskyPinned: cholesky/cholesky_ex + backward（torch 钉值）。
func TestLinalgCholeskyPinned(t *testing.T) {
	spd := linMat(t, pinSPD)
	l, err := spd.Cholesky(false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "chol_lower", l.Data(), linF64List([][]float64{{1.9327913522723017, 0, 0}, {-0.24129270017062553, 2.0061774253853332, 0}, {-0.3319778144360315, 0.16475425660631875, 1.8548880815510116}}), tolFact)
	u, err := spd.Cholesky(true)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "chol_upper", u.Data(), []float64{1.9327913522723017, -0.24129270017062553, -0.3319778144360315, 0, 2.0061774253853332, 0.16475425660631875, 0, 0, 1.8548880815510116}, tolFact)
	// ex：info 语义。
	lx, info, err := spd.CholeskyEx(false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "chol_ex", lx.Data(), l.Data(), 0)
	if info.impl.data[0] != 0 {
		t.Fatalf("chol_ex info = %v", info.Data())
	}
	_, badInfo, err := linMat(t, pinB33).CholeskyEx(false)
	if err != nil {
		t.Fatal(err)
	}
	if badInfo.impl.data[0] != 2 {
		t.Fatalf("chol_ex indefinite info = %v want 2", badInfo.Data())
	}
	// 非正定报错。
	if _, err := linMat(t, pinB33).Cholesky(false); err == nil {
		t.Fatal("cholesky on indefinite should error")
	}
	// backward：torch 钉值（chol_spd_input：输入 = M·Mᵀ+I，loss = ΣL）。
	mIn := linMat(t, pinGradIn)
	if err := mIn.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	mT, err := mIn.Transpose(-2, -1)
	if err != nil {
		t.Fatal(err)
	}
	a, err := MatMul(mIn, mT)
	if err != nil {
		t.Fatal(err)
	}
	eyeChol, err2 := Eye[float64](3, 3, 0)
	if err2 != nil {
		t.Fatal(err2)
	}
	a, err = Add(a, eyeChol)
	if err != nil {
		t.Fatal(err)
	}
	lt, err := a.Cholesky(false)
	if err != nil {
		t.Fatal(err)
	}
	ones, _ := Ones[float64](3, 3)
	if err := lt.Backward(ones); err != nil {
		t.Fatal(err)
	}
	// torch grads2.json 'chol_spd_input'。
	want := []float64{-0.3074656128883362, 0.27735286951065063, 0.9564753770828247, -0.2581608295440674, 0.07402483373880386, 1.3162345886230469, -0.316267192363739, 0.026825550943613052, 1.3585532903671265}
	linCheck(t, "chol grad (wrt M)", mIn.Grad().Data(), want, 1e-4)
	// 双形态。
	lf, err := Cholesky(spd, false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "chol func form", lf.Data(), l.Data(), 0)
}

// TestLinalgQrPinned: qr reduced/complete/m<n + geqrf + householder_product。
func TestLinalgQrPinned(t *testing.T) {
	m33 := linMat(t, pinM33)
	q, r, err := m33.Qr(false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "qr_Q", q.Data(), []float64{-0.5723679065692, -0.4332979023463, 0.6961663961411, 0.6391630768784, -0.7675874233249, 0.0477508306499, 0.5136782526973, 0.4722949564459, 0.7162905931471}, tolFact)
	linCheck(t, "qr_R", r.Data(), []float64{-1.3463512659073, -0.0523293763401, 0.0933542847631, 0, 0.6784871816643, 0.3153414726259, 0, 0, -0.1127617657180}, tolFact)
	// complete。
	m43 := linMat(t, pinM43)
	qc, rc, err := m43.Qr(true)
	if err != nil {
		t.Fatal(err)
	}
	if got := qc.Shape(); got[0] != 4 || got[1] != 4 {
		t.Fatalf("qr complete Q shape %v", got)
	}
	if got := rc.Shape(); got[0] != 4 || got[1] != 3 {
		t.Fatalf("qr complete R shape %v", got)
	}
	// m<n：Q [3,3] R [3,4]。
	m34 := linMat(t, [][]float64{{-0.41070473194122314, -0.8443573713302612, 0.8469334840774536, 0.981896162033081}, {0.9885950088500977, -0.40282106399536133, -0.8055542707443237, -0.19833314418792725}, {-0.32431554794311523, -0.21018993854522705, -0.42413580417633057, 0.058756470680236816}})
	q2, r2, err := m34.Qr(false)
	if err != nil {
		t.Fatal(err)
	}
	if got := q2.Shape(); got[0] != 3 || got[1] != 3 {
		t.Fatalf("qr m<n Q shape %v", got)
	}
	if got := r2.Shape(); got[0] != 3 || got[1] != 4 {
		t.Fatalf("qr m<n R shape %v", got)
	}
	// geqrf + householder_product 配对（torch geqrf_A/tau 钉值）。
	ga, tau, err := m43.Geqrf()
	if err != nil {
		t.Fatal(err)
	}
	wantGA := []float64{-0.723465621471, -0.207332491875, 0.194471597672, 0.401956856251, 1.311858534813, -0.177142858505, 0.573053240776, 0.559869408607, 1.192371726036, -0.193814530969, 0.349697470665, 0.469807237387}
	linCheck(t, "geqrf_A", ga.Data(), wantGA, tolFact)
	wantTau := []float64{1.309308886528, 1.393007993698, 1.638378858566}
	linCheck(t, "geqrf_tau", tau.Data(), wantTau, tolFact)
	qh, err := ga.HouseholderProduct(tau)
	if err != nil {
		t.Fatal(err)
	}
	// torch householder_product pin = thin [4,3]：本实现 full [4,4]，取前 3 列
	// （4x4 行主序 → 每 4 项取前 3）。
	thin := make([]float64, 0, 12)
	for r := range 4 {
		thin = append(thin, qh.impl.data[r*4:r*4+3]...)
	}
	linCheck(t, "householder_Q thin", thin, []float64{-0.309308886528, 0.668382287025, -0.464902549982, -0.526285707951, -0.124347150326, 0.685958385468, -0.750303685665, -0.396883934736, -0.416122466326, 0.253763079643, -0.616673588753, -0.374391198158}, tolFact)
	// 双形态。
	qf, rf, err := Qr(m33, false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "qr func form", qf.Data(), q.Data(), 0)
	_ = rf
}

// TestLinalgLuPinned: lu/lu_factor/lu_factor_ex/lu_solve + piv 语义探针钉值。
func TestLinalgLuPinned(t *testing.T) {
	m44 := linMat(t, pinM44)
	lu, piv, err := m44.LuFactor()
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "lu_factor_LU", lu.Data(), []float64{
		-0.9509888887405396, -0.14390742778778076, -0.6291769742965698, -0.5647552013397217,
		-0.23808743059635162, -0.9733465909957886, 0.8145843744277954, -0.6678548455238342,
		-0.26995792984962463, -0.12902699410915375, -0.5623565912246704, -0.7502400875091553,
		0.23907171189785004, -0.41293489933013916, 0.8384511470794678, 1.2150428295135498}, tolFact)
	// ipiv 1-based：step k 交换行 k ↔ piv[k]-1。
	wantPiv := []float64{1, 4, 4, 4}
	for i, w := range wantPiv {
		if float64(piv.impl.data[i]) != w {
			t.Fatalf("piv[%d] = %v want %v", i, piv.impl.data[i], w)
		}
	}
	// lu_solve（torch 钉值）。
	pivF, err := tensorFrom(fromFloat64s[float64]([]float64{1, 4, 4, 4}), []int{4})
	if err != nil {
		t.Fatal(err)
	}
	x, err := lu.LuSolve(linMat(t, pinR41), pivF)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "lu_solve", x.Data(), []float64{-0.258805513381958, 0.5013015866279602, 0.4558449685573578, 1.5132060050964355}, 1e-5)
	// lu：P 使 A = P·L·U。
	m33 := linMat(t, pinM33)
	p, l, u, err := m33.LuP()
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "lu_P", p.Data(), []float64{0, 1, 0, 1, 0, 0, 0, 0, 1}, 0)
	// 回归：A = P·L·U（LuP 正序 swap 未转置的历史 bug 防线）。
	pl1, err := MatMul(p, l)
	if err != nil {
		t.Fatal(err)
	}
	plu, err := MatMul(pl1, u)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "lu_P·L·U==A", plu.Data(), []float64{
		pinM33[0][0], pinM33[0][1], pinM33[0][2],
		pinM33[1][0], pinM33[1][1], pinM33[1][2],
		pinM33[2][0], pinM33[2][1], pinM33[2][2]}, tolFact)
	linCheck(t, "lu_L", l.Data(), []float64{1, 0, 0, -0.895496070385, 1, 0, 0.803673267365, -0.971905171871, 1}, tolFact)
	linCheck(t, "lu_U", u.Data(), []float64{-0.860538005829, -0.554245233536, -0.187767982483, 0, -0.760359883308, -0.436716258526, 0, 0, -0.157424598932}, tolFact)
	// ex：奇异 info。
	_, _, info, err := linMat(t, pinSing).LuFactorEx()
	if err != nil {
		t.Fatal(err)
	}
	_ = info
	// 奇异 lu_factor_ex：torch pin lu_singular_info = 0（LAPACK dgetrf 对
	// 数值奇异 ~1e-8 不报 exactly-zero pivot；exp exactly singular 才 >0）。
	// exactly-singular 2x2。
	exSing := linMat(t, [][]float64{{1, 2}, {2, 4}})
	_, _, singInfo, err := exSing.LuFactorEx()
	if err != nil {
		t.Fatal(err)
	}
	if singInfo.impl.data[0] == 0 {
		t.Fatalf("exactly singular lu_factor_ex info = 0, want >0")
	}
	// 双形态。
	luf, pivf, err := LuFactor(m44)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "lu_factor func form", luf.Data(), lu.Data(), 0)
	_ = pivf
}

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
	if info.impl.data[0] == 0 {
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
	if iinfo.impl.data[0] != 0 {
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

// TestLinalgSvdPinned: svd full/thin + svdvals（batch）+ svdvals 梯度闭式。
func TestLinalgSvdPinned(t *testing.T) {
	m33 := linMat(t, pinM33)
	u, s, vh, err := m33.Svd(true)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "svd_S", s.Data(), []float64{1.350630879392, 0.749709069726, 0.101726107302}, tolFact)
	// 符号对齐后钉 U/Vh（torch svd_U 首行 [-0.574…, -0.480…, 0.663…]; 对齐
	// Vh 行最大 |·| 取正后与 svdFixSigns 约定一致 → torch U 首行取负）。
	linCheck(t, "svd_U row0", u.Data()[:3], []float64{0.574325492594, -0.479847301283, -0.663247160573}, tolFact)
	linCheck(t, "svd_Vh row0", vh.Data()[:3], []float64{0.996804458858, 0.041072571838, -0.068512149605}, tolFact)
	// 重构 A = U·diag(S)·Vh。
	diag, err := New([]float64{1.350630879392, 0, 0, 0, 0.749709069726, 0, 0, 0, 0.101726107302}, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	rec2, err := MatMul(u, diag)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := MatMul(rec2, vh)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "svd recon", rec.Data(), m33.Data(), tolFact)
	// thin 4x3。
	m43 := linMat(t, pinM43)
	ut, st, vht, err := m43.Svd(false)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "svd_thin_S", st.Data(), []float64{1.400261640548, 1.150832414627, 0.702255666256}, tolFact)
	if got := ut.Shape(); got[0] != 4 || got[1] != 3 {
		t.Fatalf("thin U shape %v", got)
	}
	_ = vht
	// svdvals batch [2,3,3]。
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
	sv, err := b33.Svdvals()
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "svdvals_batch", sv.Data(), []float64{1.468752622604, 0.90437567234, 0.439227432013, 1.718540430069, 0.998440623283, 0.068613193929}, tolFact)
	// svdvals 梯度（闭式 diag(Uᵀ g V)，FD 复核）。
	svb := linMat(t, pinM33)
	if err := svb.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	sv1, err := svb.Svdvals()
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](3)
	if err := sv1.Backward(seed); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "svdvals FD", svb, func() float64 {
		sv2, _ := svb.Svdvals()
		return realDot(sv2, seed)
	})
	// 双形态。
	uf, sf, vf, err := Svd(m33, true)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "svd func form", sf.Data(), s.Data(), 0)
	_ = uf
	_ = vf
}

// TestLinalgEighPinned: eigh/eigvalsh UPLO + batch + 闭式梯度（torch 钉值）。
func TestLinalgEighPinned(t *testing.T) {
	spd := linMat(t, pinSPD)
	w, v, err := spd.Eigh("L")
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "eigh_w", w.Data(), []float64{3.010348558426, 3.562064409256, 4.824204444885}, 1e-5)
	// 重构 A = V·Λ·Vᵀ（特征向量符号不定 → 用重构钉值）。
	lamData := []float64{3.010348558426, 0, 0, 0, 3.562064409256, 0, 0, 0, 4.824204444885}
	lam, err := New(lamData, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	vt, err := v.Transpose(-2, -1)
	if err != nil {
		t.Fatal(err)
	}
	rec2, err := MatMul(lam, vt)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := MatMul(v, rec2)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "eigh recon", rec.Data(), spd.Data(), 1e-5)
	// UPLO='U'（torch eigh_w_uploU 钉值）。
	wu, _, err := spd.Eigh("U")
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "eigh_w_uploU", wu.Data(), []float64{3.010348081589, 3.562063694, 4.824203014374}, 1e-5)
	// 非法 UPLO。
	if _, _, err := spd.Eigh("X"); err == nil {
		t.Fatal("eigh UPLO=X should error")
	}
	// batch [2,3,3]（torch eigh_batch_w 钉值）。
	spdb, err := New([]float64{
		4.322729587555, 0.442997038364, 0.596475243568,
		0.442997038364, 4.204395294189, 0.567805409431,
		0.596475243568, 0.567805409431, 3.640926122665,
		4.031179428101, 0.694767832756, -1.214461565018,
		0.694767832756, 4.332396507263, -0.463608205318,
		-1.214461565018, -0.463608205318, 4.591396808624}, 2, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	wb, _, err := spdb.Eigh("L")
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "eigh_batch_w", wb.Data(), []float64{3.192920923233, 3.817896604538, 5.157236099243, 3.004707098007, 3.996883392334, 5.953380584717}, 1e-5)
	// eigvalsh + 梯度（dA = V diag(g) Vᵀ；torch 钉值 eigvalsh ≈ 全 1）。
	if err := spd.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	wv, err := spd.Eigvalsh("L")
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](3)
	if err := wv.Backward(seed); err != nil {
		t.Fatal(err)
	}
	linCheck(t, "eigvalsh grad", spd.Grad().Data(), []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}, 1e-6)
	fdCheckRealLeaf(t, "eigvalsh FD", spd, func() float64 {
		w2, _ := spd.Eigvalsh("L")
		return realDot(w2, seed)
	})
	// eigh 梯度（torch 钉值 eigh：F∘P 对称公式）。
	a2 := linMat(t, pinGradIn)
	if err := a2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	w2, v2, err := a2.Eigh("L")
	if err != nil {
		t.Fatal(err)
	}
	// Σw + ΣV：对齐 torch gradpin（loss = w.sum() + v.sum()）。
	wSum, err := w2.Sum()
	if err != nil {
		t.Fatal(err)
	}
	vSum, err := v2.Sum()
	if err != nil {
		t.Fatal(err)
	}
	total, err := Add(wSum, vSum)
	if err != nil {
		t.Fatal(err)
	}
	if err := total.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantG := []float64{0.5406768321990967, -0.4582056999206543, -0.10554826259613037, -0.4582056403160095, 0.9661135077476501, 0.26709112524986267, -0.10554829984903336, 0.2670910358428955, 1.4932098388671875}
	linCheck(t, "eigh grad", a2.Grad().Data(), wantG, 1e-4)
	// 双形态。
	wf, vf, err := Eigh(spd, "L")
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "eigh func form", wf.Data(), w.Data(), 0)
	_ = vf
}

// TestLinalgEigPinned: 一般实矩阵特征分解（torch 钉值；复输出 complex128）。
func TestLinalgEigPinned(t *testing.T) {
	m33 := linMat(t, pinM33)
	w, v, err := Eig[float64, complex128](m33)
	if err != nil {
		t.Fatal(err)
	}
	// torch eig_w（升序实部）：{1.104693651199, -0.622398793697, -0.149813726544}。
	wantW := []complex128{complex(1.104693651199, 0), complex(-0.622398793697, 0), complex(-0.149813726544, 0)}
	// 本实现按实部降序排列 → 反向对齐集合（集合匹配 + A·v=λv 复核）。
	got := w.Data()
	setMatch := func(want complex128, all []complex128) bool {
		for _, g := range all {
			if cmplxAbs(want-g) < 1e-6 {
				return true
			}
		}
		return false
	}
	for _, want := range wantW {
		if !setMatch(want, w.Data()) {
			t.Fatalf("eig w missing %v in %v", want, w.Data())
		}
	}
	for k := range 3 {
		lam := got[k]
		for i := range 3 {
			av := complex(0, 0)
			for j := range 3 {
				av += complex(m33.impl.data[i*3+j], 0) * v.impl.data[j*3+k]
			}
			if d := cmplxAbs(av - lam*v.impl.data[i*3+k]); d > 1e-7 {
				t.Fatalf("eigvec %d row %d err %v", k, i, d)
			}
		}
	}
	// 复对（rotation ±i；torch eig_rot_w 钉值）。
	rot := linMat(t, [][]float64{{0, -1}, {1, 0}})
	wr, _, err := Eig[float64, complex128](rot)
	if err != nil {
		t.Fatal(err)
	}
	if cmplxAbs(wr.impl.data[0]-complex(0, 1)) > 1e-8 || cmplxAbs(wr.impl.data[1]-complex(0, -1)) > 1e-8 {
		t.Fatalf("rot eig %v want ±i", wr.Data())
	}
	// A44（复对 + 实根；torch eigvals 钉值集合）。
	m44 := linMat(t, pinM44)
	w44, v44, err := Eig[float64, complex128](m44)
	if err != nil {
		t.Fatal(err)
	}
	want44 := []complex128{complex(0.736144423485, 0), complex(-1.652547121048, 0), complex(-0.680920541286, 0.237189859152), complex(-0.680920541286, -0.237189859152)}
	for _, want := range want44 {
		found := false
		for _, g := range w44.Data() {
			if cmplxAbs(want-g) < 1e-6 {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("eig44 missing %v in %v", want, w44.Data())
		}
	}
	for k := range 4 {
		lam := w44.impl.data[k]
		for i := range 4 {
			av := complex(0, 0)
			for j := range 4 {
				av += complex(m44.impl.data[i*4+j], 0) * v44.impl.data[j*4+k]
			}
			if d := cmplxAbs(av - lam*v44.impl.data[i*4+k]); d > 1e-6 {
				t.Fatalf("eigvec44 %d row %d err %v", k, i, d)
			}
		}
	}
	// eigvals（值路径）。
	wv, err := Eigvals[float64, complex128](m33)
	if err != nil {
		t.Fatal(err)
	}
	if len(wv.Data()) != 3 {
		t.Fatalf("eigvals len %d", len(wv.Data()))
	}
}

// TestLinalgLdlPinned: ldl_factor/ldl_solve（SPD；不定阵报错 shortcut）。
func TestLinalgLdlPinned(t *testing.T) {
	spd := linMat(t, pinSPD)
	ld, piv, err := spd.LdlFactor()
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "ldl_LD", ld.Data(), []float64{3.735682249069, 0, 0, -0.124841570854, 4.024747848511, 0, -0.171760812402, 0.082123465836, 3.440609693527}, tolFact)
	if piv.impl.data[0] != 1 || piv.impl.data[1] != 2 || piv.impl.data[2] != 3 {
		t.Fatalf("ldl_piv %v want {1,2,3}", piv.Data())
	}
	// ldl_solve（torch 钉值 r31 RHS）。
	pivF, err := tensorFrom(fromFloat64s[float64]([]float64{1, 2, 3}), []int{3})
	if err != nil {
		t.Fatal(err)
	}
	x, err := LdlSolve(ld, pivF, linMat(t, pinR31))
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "ldl_solve", x.Data(), []float64{0.083740621805, -0.058806657791, -0.014851537533}, tolFact)
	// 不定阵：torch 走 Bunch–Kaufman（piv 负值），本实现报错（shortcut 注明）。
	if _, _, err := linMat(t, pinB33).LdlFactor(); err == nil {
		t.Fatal("ldl_factor indefinite should error (Bunch–Kaufman unsupported)")
	}
	// 双形态。
	ldf, pivf, err := LdlFactor(spd)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "ldl func form", ldf.Data(), ld.Data(), 0)
	_ = pivf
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
	if rank.impl.data[0] != 3 {
		t.Fatalf("lstsq rank %v", rank.Data())
	}
	if math.Abs(resid.impl.data[0]-3.3426599502563477) > 1e-4 {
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
	if r1.impl.data[0] != 1 {
		t.Fatalf("rank at 2x2 boundary = %v want 1", r1.Data())
	}
	r2, err := MatrixRank(linMat(t, [][]float64{{1, 0}, {0, 2.4e-7}}), 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if r2.impl.data[0] != 2 {
		t.Fatalf("rank above boundary = %v want 2", r2.Data())
	}
	// 显式 tol。
	r3, err := linMat(t, pinM44).MatrixRank(0.5, true)
	if err != nil {
		t.Fatal(err)
	}
	if r3.impl.data[0] != 3 {
		t.Fatalf("rank tol=0.5 = %v want 3", r3.Data())
	}
	// pinv 梯度：组合链（SvdS→diag→MatMul）目前无 record 连接（Svd 的 U/V
	// 无 backward），pinv 暂不可微 — torch 可微，报告注明。
}

// TestLinalgNormsPinned: matrix_norm/vector_norm/norm/cond（torch 钉值）。
func TestLinalgNormsPinned(t *testing.T) {
	m43 := linMat(t, pinM43)
	cases := []struct {
		name string
		ord  string
		num  float64
		useN bool
		want float64
	}{
		{"fro", "fro", 0, false, 1.943787932395935},
		{"1", "", 1, true, 2.3300890922546387},
		{"inf", "inf", 0, false, 1.8976147174835205},
		{"nuc", "nuc", 0, false, 3.253349781036377},
		{"2", "", 2, true, 1.4002615213394165},
		{"-1", "1", -1, true, 1.3309316635131836},
		{"-inf", "inf", math.Inf(-1), true, 1.1723560094833374},
		{"-2", "2", -2, true, 0.7022556662559509},
	}
	for _, tc := range cases {
		mn, err := m43.MatrixNorm(tc.ord, tc.num, tc.useN, false)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		got, _ := mn.Item()
		if math.Abs(got-tc.want) > tolCompose {
			t.Fatalf("%s = %v want %v", tc.name, got, tc.want)
		}
	}
	// fro 梯度（组合闭式；FD 复核）。
	mg := linMat(t, pinM43)
	if err := mg.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	fn, err := mg.FrobeniusNorm(false)
	if err != nil {
		t.Fatal(err)
	}
	if err := fn.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "fro norm FD", mg, func() float64 {
		f2, _ := mg.FrobeniusNorm(false)
		s, _ := f2.Sum()
		v, _ := s.Item()
		return v
	})
	// vector_norm（torch 钉值）。
	vn, err := m43.LinalgVectorNorm(2, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	vnv, _ := vn.Item()
	if math.Abs(vnv-1.943787932395935) > tolCompose {
		t.Fatalf("vector_norm %v", vnv)
	}
	vn1, err := m43.LinalgVectorNorm(1, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	vn1v, _ := vn1.Item()
	if math.Abs(vn1v-5.882678508758545) > tolCompose {
		t.Fatalf("vector_norm_1 %v", vn1v)
	}
	// linalg.norm 分发（1-D → 向量；2-D → fro；3-D → 全元素 fro）。
	v5, err := New([]float64{-0.520385742188, -0.910863995552, -0.396149516106, -0.722995281219, 0.582601666451}, 5)
	if err != nil {
		t.Fatal(err)
	}
	n1, err := LinalgNorm(v5, "", 2, true, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	n1v, _ := n1.Item()
	if math.Abs(n1v-1.455869436264038) > tolCompose {
		t.Fatalf("norm 1d %v want 1.455869436264038", n1v)
	}
	n2, err := LinalgNorm(m43, "", 0, false, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	n2v, _ := n2.Item()
	if math.Abs(n2v-1.943787932395935) > tolCompose {
		t.Fatalf("norm 2d %v", n2v)
	}
	// cond（p=2/1/inf/nuc/-1；torch 钉值）。
	m33 := linMat(t, pinM33)
	c2, err := m33.Cond("", 0, false)
	if err != nil {
		t.Fatal(err)
	}
	c2v, _ := c2.Item()
	if math.Abs(c2v-13.277129173278809) > 1e-4 {
		t.Fatalf("cond2 %v want 13.277129173278809", c2v)
	}
	cn, err := m33.Cond("nuc", 0, false)
	if err != nil {
		t.Fatal(err)
	}
	cnv, _ := cn.Item()
	if math.Abs(cnv-26.214632034301758) > 1e-4 {
		t.Fatalf("cond nuc %v want 26.214632034301758", cnv)
	}
	c1, err := m33.Cond("", 1, true)
	if err != nil {
		t.Fatal(err)
	}
	c1v, _ := c1.Item()
	if math.Abs(c1v-25.467626571655273) > 1e-4 {
		t.Fatalf("cond 1 %v want 25.467626571655273", c1v)
	}
	ci, err := m33.Cond("", math.Inf(1), true)
	if err != nil {
		t.Fatal(err)
	}
	civ, _ := ci.Item()
	if math.Abs(civ-20.752229690551758) > 1e-4 {
		t.Fatalf("cond inf %v want 20.752229690551758", civ)
	}
	cm1, err := m33.Cond("", -1, true)
	if err != nil {
		t.Fatal(err)
	}
	cm1v, _ := cm1.Item()
	if math.Abs(cm1v-1.0451635122299194) > 1e-4 {
		t.Fatalf("cond -1 %v want 1.0451635122299194", cm1v)
	}
	// cond 梯度（p=1 组合闭式；FD 复核）。
	if err := m33.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	cg, err := m33.Cond("", 1, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := cg.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "cond-1 FD", m33, func() float64 {
		c, err := m33.Cond("", 1, true)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := c.Sum()
		v, _ := s.Item()
		return v
	})
	// 非法 p。
	if _, err := m33.Cond("xyz", 0, false); err == nil {
		t.Fatal("cond invalid p should error")
	}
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
	if d := vn.impl.data[0]; d != 1 {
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
	if ca.impl.data[0] != complex(1, -2) || ca.impl.data[1] != complex(0, 0) || ca.impl.data[2] != complex(0, 0) || ca.impl.data[3] != complex(3, 1) {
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

// TestLinalgPolarPinned: polar（torch 2.12.1 移除了 linalg.polar；钉值按
// SVD U·Vh 生成）。
func TestLinalgPolarPinned(t *testing.T) {
	m33 := linMat(t, pinM33)
	p, u, err := m33.Polar()
	if err != nil {
		t.Fatal(err)
	}
	// P（正交）= U·Vh 钉值；Q（半正定）满足 P·Q = A。
	linCheck(t, "polar_P row0", p.Data()[:3], []float64{0.523421287537, -0.125685423613, -0.842753171921}, tolCompose)
	pq, err := MatMul(p, u)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "P·Q = A", pq.Data(), m33.Data(), tolCompose)
	// 双形态。
	pf, uf, err := Polar(m33)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "polar func form", pf.Data(), p.Data(), 0)
	_ = uf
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

func TestCdistPinned(t *testing.T) {
	a := f64X(t, []float64{0, 0, 1, 1}, 1, 2, 2)
	b := f64X(t, []float64{1, 1, 3, 3}, 1, 2, 2)
	// CD p2 (torch [[1.4142135, 4.2426407], [0, 2.8284271]])
	c2, err := Cdist(a, b, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(c2.Data(), []float64{1.4142135623730951, 4.242640687119285, 0, 2.8284271247461903}, 1e-12) ||
		!slices.Equal(c2.Shape(), []int{1, 2, 2}) {
		t.Fatalf("cdist p2 %v %v", c2.Data(), c2.Shape())
	}
	// CD p1 (torch [[2,6],[0,4]])
	c1, _ := Cdist(a, b, 1)
	if !approxF(c1.Data(), []float64{2, 6, 0, 4}, 1e-12) {
		t.Fatalf("cdist p1 %v", c1.Data())
	}
	// CD pinf (torch [[1,3],[0,2]])
	ci, _ := Cdist(a, b, math.Inf(1))
	if !approxF(ci.Data(), []float64{1, 3, 0, 2}, 1e-12) {
		t.Fatalf("cdist pinf %v", ci.Data())
	}
	// batch broadcast (torch (1,3,2) vs (2,2,2) -> (2,3,2))
	a2 := f64X(t, []float64{0, 0, 1, 1, 1, 0}, 1, 3, 2)
	b2 := f64X(t, []float64{1, 1, 3, 3, 0, 2, 2, 2}, 2, 2, 2)
	cb, err := Cdist(a2, b2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cb.Shape(), []int{2, 3, 2}) {
		t.Fatalf("cdist batch shape %v", cb.Shape())
	}
	// batch-slot values spot-check vs torch: batch0 x1=[0,0] vs b2[0] rows.
	row0 := cb.Data()[:2] // batch 0, point [0,0] vs [1,1],[3,3]
	if !approxF(row0, []float64{1.4142135623730951, 4.242640687119285}, 1e-12) {
		t.Fatalf("cdist batch row0 %v", row0)
	}
	// error paths: p<1 rejected (lane restriction), P mismatch, 1-D input
	if _, err := Cdist(a, b, 0.5); err == nil {
		t.Fatal("cdist p=0.5 must error")
	}
	if _, err := Cdist(a, b, 0); err == nil {
		t.Fatal("cdist p=0 must error")
	}
	if _, err := Cdist(f64X(t, []float64{0, 1, 2, 3, 4, 5}, 3, 2), f64X(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3), 2); err == nil {
		t.Fatal("cdist P mismatch must error")
	}
	if _, err := Cdist(f64X(t, []float64{0, 1}, 2), b, 2); err == nil {
		t.Fatal("cdist 1-D input must error")
	}
	// FD p2 (torch grad pin [[-1.4142,-1.4142],[-0.7071,-0.7071]])
	runFDAll(t, "cdist_p2", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1}, 1, 2, 2), fdLeafT([]float64{1, 1, 3, 3}, 1, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Cdist(ls[0], ls[1], 2) })
	runFDAll(t, "cdist_p1", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1}, 1, 2, 2), fdLeafT([]float64{1, 1, 3, 3}, 1, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Cdist(ls[0], ls[1], 1) })
	runFDAll(t, "cdist_pinf", []*Tensor[float64]{fdLeafT([]float64{0, 1, 2, 0}, 1, 2, 2), fdLeafT([]float64{3, 3, 3, 3}, 1, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Cdist(ls[0], ls[1], math.Inf(1)) })
	// method form
	m, _ := a.Cdist(b, 2)
	if !approxF(m.Data(), c2.Data(), 0) {
		t.Fatal("cdist method form mismatch")
	}
}

func TestPdistPinned(t *testing.T) {
	x := f64X(t, []float64{0, 0, 1, 1, 4, 0}, 3, 2)
	// PD p2 (torch [1.4142135, 4, 3.1622777])
	p2, err := Pdist(x, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p2.Data(), []float64{1.4142135623730951, 4, 3.1622776601683795}, 1e-12) ||
		!slices.Equal(p2.Shape(), []int{3}) {
		t.Fatalf("pdist p2 %v %v", p2.Data(), p2.Shape())
	}
	// PD p1 (torch [2, 4, 4])
	p1, _ := Pdist(x, 1)
	if !approxF(p1.Data(), []float64{2, 4, 4}, 1e-12) {
		t.Fatalf("pdist p1 %v", p1.Data())
	}
	// PD pinf (torch [1, 4, 3])
	pi, _ := Pdist(x, math.Inf(1))
	if !approxF(pi.Data(), []float64{1, 4, 3}, 1e-12) {
		t.Fatalf("pdist pinf %v", pi.Data())
	}
	// error paths
	if _, err := Pdist(x, 0.5); err == nil {
		t.Fatal("pdist p=0.5 must error")
	}
	if _, err := Pdist(f64X(t, []float64{1, 2, 3}, 3), 2); err == nil {
		t.Fatal("pdist 1-D must error")
	}
	// autograd/FD (torch pin: p2 grad [[-1.7071,-0.7071],[-0.2416,1.0233],[1.9487,-0.3162]])
	runFDAll(t, "pdist_p2", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1, 4, 0}, 3, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Pdist(2) })
	runFDAll(t, "pdist_p1", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1, 4, 0}, 3, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Pdist(1) })
	// method form
	m, _ := x.Pdist(2)
	if !approxF(m.Data(), p2.Data(), 0) {
		t.Fatal("pdist method form mismatch")
	}
}

// TestTrace hand value and the diagonal-scatter backward.
func TestTrace(t *testing.T) {
	m := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	tr, err := m.Trace()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := tr.Item(); v != 1+5 {
		t.Fatalf("trace %v", v)
	}
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	out, _ := a.Trace()
	if err := out.Backward(nil); err != nil {
		t.Fatal(err)
	}
	// gradient lands on the diagonal only.
	if !approxF(a.Grad().Data(), []float64{1, 0, 0, 0, 1, 0}, 0) {
		t.Fatalf("trace grad %v", a.Grad().Data())
	}
}

// TestDiagonal hand values with offset over a 3-D tensor.
func TestDiagonal(t *testing.T) {
	m := f64T(t, []float64{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
	}, 3, 3)
	d, err := m.Diagonal(0, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(d.Data(), []float64{1, 5, 9}, 0) {
		t.Fatalf("diag %v", d.Data())
	}
	// offset=1: [2,6]; offset=-1: [4,8].
	d1, _ := m.Diagonal(1, 0, 1)
	if !approxF(d1.Data(), []float64{2, 6}, 0) {
		t.Fatalf("diag+1 %v", d1.Data())
	}
	dm1, _ := m.Diagonal(-1, 0, 1)
	if !approxF(dm1.Data(), []float64{4, 8}, 0) {
		t.Fatalf("diag-1 %v", dm1.Data())
	}
	// 3-D: dims (0,2) of a [2,2,2] tensor: kept dim1 first, diag trailing
	// → out[j,i] = c[i,j,i] = [1,6,3,8].
	c := f64T(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
	d3, err := c.Diagonal(0, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(d3.Shape(), []int{2, 2}) || !approxF(d3.Data(), []float64{1, 6, 3, 8}, 0) {
		t.Fatalf("diag3 %v %v", d3.Shape(), d3.Data())
	}
}

// TestDiagonalGrad checks backward scatters onto diagonal positions.
func TestDiagonalGrad(t *testing.T) {
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3)
	out, err := a.Diagonal(0, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := out.Backward(fdLeafT([]float64{10, 20, 30}, 3)); err != nil {
		t.Fatal(err)
	}
	want := []float64{10, 0, 0, 0, 20, 0, 0, 0, 30}
	if !approxF(a.Grad().Data(), want, 0) {
		t.Fatalf("diag grad %v", a.Grad().Data())
	}
}

// TestFDTrace FD over the trace of a non-square matrix.
func TestFDTrace(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)
	runFDAll(t, "trace", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Trace()
	})
}

// TestFDDiagonal FD over offsets on 2-D and 3-D inputs.
func TestFDDiagonal(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)
	runFDAll(t, "diagOffset1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Diagonal(1, 0, 1)
	})
	b := fdLeafT([]float64{0.5, 1.2, 0.3, 1.8, -0.4, 1.0, 0.7, 2.1}, 2, 2, 2)
	runFDAll(t, "diag3D", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Diagonal(0, 0, 2)
	})
	c := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)
	runFDAll(t, "diagNegOffset", []*Tensor[float64]{c}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Diagonal(-1, 0, 1)
	})
}

// TestDist hand values for each supported p.
func TestDist(t *testing.T) {
	x := f64T(t, []float64{1, 2, 2}, 3)
	y := f64T(t, []float64{0, 2, 0}, 3)
	d2, err := x.Dist(y, 2)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := d2.Item(); math.Abs(v-math.Sqrt(1+4)) > 1e-12 {
		t.Fatalf("dist2 %v", v)
	}
	d1, _ := x.Dist(y, 1)
	if v, _ := d1.Item(); v != 3 {
		t.Fatalf("dist1 %v", v)
	}
	di, _ := x.Dist(y, math.Inf(1))
	if v, _ := di.Item(); v != 2 {
		t.Fatalf("distInf %v", v)
	}
	if _, err := x.Dist(y, 3); err == nil {
		t.Fatal("p=3 must error")
	}
	if _, err := x.Dist(y, -math.Inf(1)); err == nil {
		t.Fatal("p=-Inf must error")
	}
}

// TestFDDist FD over all p values, both leaves (norm backward on x−y).
func TestFDDist(t *testing.T) {
	cases := []struct {
		name string
		p    float64
	}{
		{"p1", 1}, {"p2", 2}, {"pInf", math.Inf(1)},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			x := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
			y := fdLeafT([]float64{0.8, 0.5, -0.4}, 3)
			runFDAll(t, "dist"+tt.name, []*Tensor[float64]{x, y}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return ls[0].Dist(ls[1], tt.p)
			})
		})
	}
}

// TestCross hand-computed 3-D cross product and antisymmetric backward.
func TestCross(t *testing.T) {
	a := f64T(t, []float64{1, 2, 3}, 3)
	b := f64T(t, []float64{4, 5, 6}, 3)
	c, err := a.Cross(b, 0)
	if err != nil {
		t.Fatal(err)
	}
	// (1,2,3)×(4,5,6) = (2·6−3·5, 3·4−1·6, 1·5−2·4) = (−3, 6, −3).
	if !approxF(c.Data(), []float64{-3, 6, -3}, 0) {
		t.Fatalf("cross %v", c.Data())
	}
	// batched along the last dim.
	x := f64T(t, []float64{1, 0, 0, 0, 1, 0}, 2, 3)
	y := f64T(t, []float64{0, 1, 0, 0, 0, 1}, 2, 3)
	z, err := x.Cross(y, 1)
	if err != nil {
		t.Fatal(err)
	}
	// ex×ey = ez; ey×ez = ex.
	if !approxF(z.Data(), []float64{0, 0, 1, 1, 0, 0}, 0) {
		t.Fatalf("cross batch %v", z.Data())
	}
	if _, err := a.Cross(f64T(t, []float64{1, 2}, 2), 0); err == nil {
		t.Fatal("shape mismatch must error")
	}
	if _, err := f64T(t, []float64{1, 2, 3, 4}, 4).Cross(f64T(t, []float64{1, 2, 3, 4}, 4), 0); err == nil {
		t.Fatal("cross dim size 4 must error")
	}
	if _, err := a.Cross(b, 3); err == nil {
		t.Fatal("bad dim must error")
	}
}

// TestCrossGrad asserts the antisymmetry backward by hand:
// da = b×g, db = g×a.
func TestCrossGrad(t *testing.T) {
	a := fdLeafT([]float64{1, 2, 3}, 3)
	b := fdLeafT([]float64{4, 5, 6}, 3)
	g := fdLeafT([]float64{7, 8, 9}, 3)
	out, err := a.Cross(b, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := out.Backward(g); err != nil {
		t.Fatal(err)
	}
	// da = b×g = (5·9−6·8, 6·7−4·9, 4·8−5·7) = (−3, 6, −3).
	if !approxF(a.Grad().Data(), []float64{-3, 6, -3}, 0) {
		t.Fatalf("cross da %v", a.Grad().Data())
	}
	// db = g×a = (8·3−9·2, 9·1−7·3, 7·2−8·1) = (6, −12, 6).
	if !approxF(b.Grad().Data(), []float64{6, -12, 6}, 0) {
		t.Fatalf("cross db %v", b.Grad().Data())
	}
}

// TestFDCross FD over a batched 3-D cross (last dim).
func TestFDCross(t *testing.T) {
	x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)
	y := fdLeafT([]float64{0.5, 1.2, -0.4, 1.8, 0.7, 2.1}, 2, 3)
	runFDAll(t, "cross", []*Tensor[float64]{x, y}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Cross(ls[1], 1)
	})
	// 1-D single cross product too.
	a := fdLeafT([]float64{1.0, -0.5, 2.0}, 3)
	b := fdLeafT([]float64{0.7, 0.3, -1.2}, 3)
	runFDAll(t, "cross1D", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Cross(ls[1], 0)
	})
}

// TestTraceDiagonalErrors covers the rank error paths required by spec.
func TestTraceDiagonalErrors(t *testing.T) {
	v := f64T(t, []float64{1, 2}, 2)
	if _, err := v.Trace(); err == nil {
		t.Fatal("trace on 1-D must error")
	}
	if _, err := v.Unfold(3, 1, 1); err == nil {
		t.Fatal("unfold bad dim must error")
	}
	m := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
	if _, err := m.Diagonal(0, 0, 0); err == nil {
		t.Fatal("diagonal same dims must error")
	}
	if _, err := m.Diagonal(0, 0, 5); err == nil {
		t.Fatal("diagonal bad dims must error")
	}
	// diagonal on 1-D errors (normDim(-1) guard).
	if _, err := v.Diagonal(0, 0, 1); err == nil {
		t.Fatal("diagonal on 1-D must error")
	}
}
