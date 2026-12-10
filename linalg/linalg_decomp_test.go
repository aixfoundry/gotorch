// linalg_decomp_test.go：torch.linalg 分解族测试（root 拆分迁入；钉值注释
// 与 helper 见 linalg_helpers_test.go——root 同名件各自维护，双份需同步）。
package linalg

import (
	"testing"

	"github.com/aixfoundry/gotorch"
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
	a, err := gotorch.MatMul(mIn, mT)
	if err != nil {
		t.Fatal(err)
	}
	eyeChol, err2 := gotorch.Eye[float64](3, 3, 0)
	if err2 != nil {
		t.Fatal(err2)
	}
	a, err = gotorch.Add(a, eyeChol)
	if err != nil {
		t.Fatal(err)
	}
	lt, err := a.Cholesky(false)
	if err != nil {
		t.Fatal(err)
	}
	ones, _ := gotorch.Ones[float64](3, 3)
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
	diag, err := gotorch.New([]float64{1.350630879392, 0, 0, 0, 0.749709069726, 0, 0, 0, 0.101726107302}, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	rec2, err := gotorch.MatMul(u, diag)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := gotorch.MatMul(rec2, vh)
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
	b33, err := gotorch.New([]float64{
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
	seed, _ := gotorch.Ones[float64](3)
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
	pivF, err := gotorch.TensorFrom(fromFloat64s[float64]([]float64{1, 2, 3}), []int{3})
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
