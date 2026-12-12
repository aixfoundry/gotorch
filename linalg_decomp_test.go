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

// TestLdlFactorExPinned: ldl_factor_ex 函数态三元（torch 探针 [[4,1],[1,3]]
// → LD [[4,0],[0.25,2.75]]、piv [1,2]、info 0；零矩阵 → info=1
// check_errors=False 姿态；LdlFactorExOut 同源探针）。
func TestLdlFactorExPinned(t *testing.T) {
	b, _ := New([]float64{4, 1, 1, 3}, 2, 2)
	ld, piv, info, err := LdlFactorEx(b)
	if err != nil {
		t.Fatal(err)
	}
	linCheck(t, "ldl_factor_ex LD", ld.Data(), []float64{4, 0, 0.25, 2.75}, 1e-12)
	if piv.Data()[0] != 1 || piv.Data()[1] != 2 {
		t.Fatalf("ldl_factor_ex piv %v", piv.Data())
	}
	if info.Data()[0] != 0 {
		t.Fatalf("ldl_factor_ex info %v", info.Data())
	}
	// 零主元 → info=k+1，不报错。
	z, _ := Zeros[float64](2, 2)
	_, _, infoZ, err := LdlFactorEx(z)
	if err != nil {
		t.Fatal(err)
	}
	if infoZ.Data()[0] != 1 {
		t.Fatalf("ldl_factor_ex zero pivot info %v, want 1", infoZ.Data())
	}
}

// TestLinalgEigPinned: 一般实矩阵特征分解（torch 钉值；复输出 complex128）。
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
