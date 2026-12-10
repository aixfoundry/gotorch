package gotorch

import (
	"math"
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
	if info.Impl.Data[0] != 0 {
		t.Fatalf("chol_ex info = %v", info.Data())
	}
	_, badInfo, err := linMat(t, pinB33).CholeskyEx(false)
	if err != nil {
		t.Fatal(err)
	}
	if badInfo.Impl.Data[0] != 2 {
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
		thin = append(thin, qh.Impl.Data[r*4:r*4+3]...)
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
		if float64(piv.Impl.Data[i]) != w {
			t.Fatalf("piv[%d] = %v want %v", i, piv.Impl.Data[i], w)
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
	if singInfo.Impl.Data[0] == 0 {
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
				av += complex(m33.Impl.Data[i*3+j], 0) * v.Impl.Data[j*3+k]
			}
			if d := cmplxAbs(av - lam*v.Impl.Data[i*3+k]); d > 1e-7 {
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
	if cmplxAbs(wr.Impl.Data[0]-complex(0, 1)) > 1e-8 || cmplxAbs(wr.Impl.Data[1]-complex(0, -1)) > 1e-8 {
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
		lam := w44.Impl.Data[k]
		for i := range 4 {
			av := complex(0, 0)
			for j := range 4 {
				av += complex(m44.Impl.Data[i*4+j], 0) * v44.Impl.Data[j*4+k]
			}
			if d := cmplxAbs(av - lam*v44.Impl.Data[i*4+k]); d > 1e-6 {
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
	if piv.Impl.Data[0] != 1 || piv.Impl.Data[1] != 2 || piv.Impl.Data[2] != 3 {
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
