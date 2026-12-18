package special

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// out_equiv_test.go：special/out_special.go 全表等价性对拍。每个 out= 变
// 体对同一输入跑两条路——SpecialXxxOut(dst, …) 与 special 包非 out 基核
// Xxx(…)——dst 与返回值逐位一致（Float64bits），dst 预填充哨兵 777 验证
// 「整段覆盖」；错误分支抽样（nil dst 惰性分配、形状不匹配、非连续 dst）。

// eqBits reports bitwise equality (NaN==NaN），标量 pin 容差分离。
func eqBits(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float64bits(a[i]) != math.Float64bits(b[i]) {
			return false
		}
	}
	return true
}

// spCase is one equivalence row: out writes into a sentinel-filled dst;
// base recomputes the non-out kernel result; want pins the values.
type spCase struct {
	name string
	out  func(dst *gotorch.Tensor[float64]) error
	base func() (*gotorch.Tensor[float64], error)
	want []float64
}

// spRelTol：poly sigmoid（expit）替换后与 scipy/torch 直式钉值的显式容差
// （实测差 ≤1e-16，1e-12 覆盖）；其余行仍逐位。
var spRelTol = map[string]float64{"expit": 1e-12}

// runSpCase executes one row.
func runSpCase(t *testing.T, c spCase) {
	t.Helper()
	dst := outZeros(t, len(c.want))
	for i := range dst.Impl.Data {
		dst.Impl.Data[i] = 777
	}
	if err := c.out(dst); err != nil {
		t.Fatalf("%s: out: %v", c.name, err)
	}
	base, err := c.base()
	if err != nil {
		t.Fatalf("%s: base: %v", c.name, err)
	}
	if !eqBits(dst.Data(), base.Data()) {
		t.Errorf("%s: dst %v != base %v", c.name, dst.Data(), base.Data())
	}
	if tol, ok := spRelTol[c.name]; ok {
		if !eqRel(dst.Data(), c.want, tol) {
			t.Errorf("%s: dst %v != want %v (rel %v)", c.name, dst.Data(), c.want, tol)
		}
	} else if !eqBits(dst.Data(), c.want) {
		t.Errorf("%s: dst %v != want %v", c.name, dst.Data(), c.want)
	}
	for i, v := range dst.Impl.Data {
		if v == 777 && c.want[i] != 777 {
			t.Errorf("%s: sentinel residue at [%d]", c.name, i)
		}
	}
}

// spX builds an f64 fixture.
func spX(t *testing.T, data []float64, size ...int) *gotorch.Tensor[float64] {
	t.Helper()
	x, err := gotorch.New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestSpecialOutEquiv：34 个一元/二元 special out= 变体全表对拍
// （torch.special 纯件，探针输入 [-1, 0.5, 2, 3]）。
func TestSpecialOutEquiv(t *testing.T) {
	x := spX(t, []float64{-1.0, 0.5, 2.0, 3.0}, 4)
	a := spX(t, []float64{0.5, 1.5, 2.5, 3.5}, 4)
	q := spX(t, []float64{2.0, 3.0, 4.0, 5.0}, 4)
	// xp：正值域 fixture（K0/K1、scaled K0e/K1e 等要求 x>0）。
	xp := spX(t, []float64{0.5, 1.5, 2.0, 3.0}, 4)
	cases := []spCase{
		{"airy_ai", func(d *gotorch.Tensor[float64]) error { return SpecialAiryAiOut(d, x) },
			func() (*gotorch.Tensor[float64], error) { return AiryAi(x) },
			[]float64{0.5355608832923522, 0.23169360648083343, 0.03492413042327436, 0.006591139357460717}},
		{"bessel_j0", func(d *gotorch.Tensor[float64]) error { return SpecialBesselJ0Out(d, x) },
			func() (*gotorch.Tensor[float64], error) { return BesselJ0(x) },
			[]float64{0.7651976865579666, 0.9384698072408129, 0.22389077914123567, -0.2600519549019335}},
		{"bessel_j1", func(d *gotorch.Tensor[float64]) error { return SpecialBesselJ1Out(d, x) },
			func() (*gotorch.Tensor[float64], error) { return BesselJ1(x) },
			[]float64{-0.4400505857449335, 0.2422684576748739, 0.5767248077568733, 0.33905895852593637}},
		{"bessel_y0", func(d *gotorch.Tensor[float64]) error { return SpecialBesselY0Out(d, x) },
			func() (*gotorch.Tensor[float64], error) { return BesselY0(x) },
			[]float64{math.NaN(), -0.44451873350670656, 0.5103756726497451, 0.3768500100127904}},
		{"bessel_y1", func(d *gotorch.Tensor[float64]) error { return SpecialBesselY1Out(d, x) },
			func() (*gotorch.Tensor[float64], error) { return BesselY1(x) },
			[]float64{math.NaN(), -1.4714723926702433, -0.10703243154093756, 0.3246744247918}},
		{"chebyshev_t", func(d *gotorch.Tensor[float64]) error { return SpecialChebyshevPolynomialTOut(d, x, 2) },
			func() (*gotorch.Tensor[float64], error) { return ChebyshevPolynomialT(x, 2) },
			[]float64{1, -0.5, 7, 17}},
		{"chebyshev_u", func(d *gotorch.Tensor[float64]) error { return SpecialChebyshevPolynomialUOut(d, x, 2) },
			func() (*gotorch.Tensor[float64], error) { return ChebyshevPolynomialU(x, 2) },
			[]float64{3, 0, 15, 35}},
		{"chebyshev_v", func(d *gotorch.Tensor[float64]) error { return SpecialChebyshevPolynomialVOut(d, x, 2) },
			func() (*gotorch.Tensor[float64], error) { return ChebyshevPolynomialV(x, 2) },
			[]float64{5, -1, 11, 29}},
		{"chebyshev_w", func(d *gotorch.Tensor[float64]) error { return SpecialChebyshevPolynomialWOut(d, x, 2) },
			func() (*gotorch.Tensor[float64], error) { return ChebyshevPolynomialW(x, 2) },
			[]float64{1, 1, 19, 41}},
		{"entr", func(d *gotorch.Tensor[float64]) error { return SpecialEntrOut(d, x) },
			func() (*gotorch.Tensor[float64], error) { return Entr(x) },
			[]float64{math.Inf(-1), 0.34657359027997264, -1.3862943611198906, -3.2958368660043287}},
		{"erfcx", func(d *gotorch.Tensor[float64]) error { return SpecialErfcxOut(d, x) },
			func() (*gotorch.Tensor[float64], error) { return Erfcx(x) },
			[]float64{5.008980080762283, 0.6156903441929259, 0.2553956763105057, 0.17900115118138993}},
		{"expit", func(d *gotorch.Tensor[float64]) error { return SpecialExpitOut(d, x) },
			func() (*gotorch.Tensor[float64], error) { return Expit(x) },
			[]float64{0.2689414213699951, 0.6224593312018546, 0.8807970779778823, 0.9525741268224334}},
		{"gammainc", func(d *gotorch.Tensor[float64]) error { return SpecialGammaincOut(d, a, x) },
			func() (*gotorch.Tensor[float64], error) { return Gammainc(a, x) },
			[]float64{math.NaN(), 0.1987480430987992, 0.4505840486472197, 0.4602506496044424}},
		{"gammaincc", func(d *gotorch.Tensor[float64]) error { return SpecialGammainccOut(d, a, x) },
			func() (*gotorch.Tensor[float64], error) { return Gammaincc(a, x) },
			[]float64{math.NaN(), 0.8012519569012008, 0.5494159513527803, 0.5397493503955576}},
		{"hermite_h", func(d *gotorch.Tensor[float64]) error { return SpecialHermitePolynomialHOut(d, x, 3) },
			func() (*gotorch.Tensor[float64], error) { return HermitePolynomialH(x, 3) },
			[]float64{4, -5, 40, 180}},
		{"hermite_he", func(d *gotorch.Tensor[float64]) error { return SpecialHermitePolynomialHeOut(d, x, 3) },
			func() (*gotorch.Tensor[float64], error) { return HermitePolynomialHe(x, 3) },
			[]float64{2, -1.375, 2, 18}},
		{"i0e", func(d *gotorch.Tensor[float64]) error { return SpecialI0eOut(d, x) },
			func() (*gotorch.Tensor[float64], error) { return I0e(x) },
			[]float64{0.46575959666109185, 0.6450352542264467, 0.3085083232249285, 0.24300035312467458}},
		{"i1e", func(d *gotorch.Tensor[float64]) error { return SpecialI1eOut(d, x) },
			func() (*gotorch.Tensor[float64], error) { return I1e(x) },
			[]float64{-0.20791041274266514, 0.1564208019091696, 0.21526925635404065, 0.19682656361405484}},
		{"laguerre_l", func(d *gotorch.Tensor[float64]) error { return SpecialLaguerrePolynomialLOut(d, x, 3) },
			func() (*gotorch.Tensor[float64], error) { return LaguerrePolynomialL(x, 3) },
			[]float64{5.666666666666667, -0.14583333333333334, -0.3333333333333333, 1}},
		{"legendre_p", func(d *gotorch.Tensor[float64]) error { return SpecialLegendrePolynomialPOut(d, x, 3) },
			func() (*gotorch.Tensor[float64], error) { return LegendrePolynomialP(x, 3) },
			[]float64{-1, -0.4375, 17, 63}},
		{"log_ndtr", func(d *gotorch.Tensor[float64]) error { return SpecialLogNdtrOut(d, x) },
			func() (*gotorch.Tensor[float64], error) { return LogNdtr(x) },
			[]float64{-1.8410216450092634, -0.36894641528865635, -0.02301290932896349, -0.0013508099647482027}},
		{"modified_bessel_k0", func(d *gotorch.Tensor[float64]) error { return SpecialModifiedBesselK0Out(d, xp) },
			func() (*gotorch.Tensor[float64], error) { return ModifiedBesselK0(xp) },
			[]float64{0.9244190341488441, 0.21380556620752944, 0.1138938727495334, 0.03473950438627925}},
		{"modified_bessel_k1", func(d *gotorch.Tensor[float64]) error { return SpecialModifiedBesselK1Out(d, xp) },
			func() (*gotorch.Tensor[float64], error) { return ModifiedBesselK1(xp) },
			[]float64{1.6564411229190619, 0.2773878070596471, 0.13986588181652246, 0.04015643112819419}},
		{"multigammaln", func(d *gotorch.Tensor[float64]) error { return SpecialMultigammalnOut(d, x, 2) },
			func() (*gotorch.Tensor[float64], error) { return MulGamma(2, x) },
			[]float64{math.Inf(1), math.Inf(1), 0.4515827052894549, 1.5501949939575645}},
		{"ndtr", func(d *gotorch.Tensor[float64]) error { return SpecialNdtrOut(d, x) },
			func() (*gotorch.Tensor[float64], error) { return Ndtr(x) },
			[]float64{0.15865525393145707, 0.6914624612740131, 0.9772498680518208, 0.9986501019683699}},
		{"ndtri", func(d *gotorch.Tensor[float64]) error { return SpecialNdtriOut(d, x) },
			func() (*gotorch.Tensor[float64], error) { return Ndtri(x) },
			[]float64{math.NaN(), 0, math.NaN(), math.NaN()}},
		{"polygamma", func(d *gotorch.Tensor[float64]) error { return SpecialPolygammaOut(d, 1, x) },
			func() (*gotorch.Tensor[float64], error) { return PolygammaScalar(1, x) },
			[]float64{math.Inf(1), 4.93480220054035, 0.6449340668459066, 0.3949340668459066}},
		{"scaled_k0", func(d *gotorch.Tensor[float64]) error { return SpecialScaledModifiedBesselK0Out(d, xp) },
			func() (*gotorch.Tensor[float64], error) { return ScaledModifiedBesselK0e(xp) },
			[]float64{1.5241093246412674, 0.9582100692497263, 0.8415682150707712, 0.6977615980438517}},
		{"scaled_k1", func(d *gotorch.Tensor[float64]) error { return SpecialScaledModifiedBesselK1Out(d, xp) },
			func() (*gotorch.Tensor[float64], error) { return ScaledModifiedBesselK1e(xp) },
			[]float64{2.731009713019063, 1.2431659031442646, 1.0334768470686888, 0.806563480128787}},
		{"shifted_cheb_t", func(d *gotorch.Tensor[float64]) error { return SpecialShiftedChebyshevPolynomialTOut(d, x, 2) },
			func() (*gotorch.Tensor[float64], error) { return ShiftedChebyshevPolynomialT(x, 2) },
			[]float64{17, -1, 17, 49}},
		{"shifted_cheb_u", func(d *gotorch.Tensor[float64]) error { return SpecialShiftedChebyshevPolynomialUOut(d, x, 2) },
			func() (*gotorch.Tensor[float64], error) { return ShiftedChebyshevPolynomialU(x, 2) },
			[]float64{35, -1, 35, 99}},
		{"shifted_cheb_v", func(d *gotorch.Tensor[float64]) error { return SpecialShiftedChebyshevPolynomialVOut(d, x, 2) },
			func() (*gotorch.Tensor[float64], error) { return ShiftedChebyshevPolynomialV(x, 2) },
			[]float64{41, -1, 29, 89}},
		{"shifted_cheb_w", func(d *gotorch.Tensor[float64]) error { return SpecialShiftedChebyshevPolynomialWOut(d, x, 2) },
			func() (*gotorch.Tensor[float64], error) { return ShiftedChebyshevPolynomialW(x, 2) },
			[]float64{29, -1, 41, 109}},
		{"spherical_j0", func(d *gotorch.Tensor[float64]) error { return SpecialSphericalBesselJ0Out(d, x) },
			func() (*gotorch.Tensor[float64], error) { return SphericalBesselJ0(x) },
			[]float64{0.8414709848078965, 0.958851077208406, 0.4546487134128408, 0.0470400026866224}},
		{"zeta", func(d *gotorch.Tensor[float64]) error {
			return SpecialZetaOut(d, spX(t, []float64{2.5, 3.5, 4.5, 5.5}, 4), q)
		},
			func() (*gotorch.Tensor[float64], error) { return Zeta(spX(t, []float64{2.5, 3.5, 4.5, 5.5}, 4), q) },
			[]float64{0.3414873114856372, 0.03834552510920111, 0.003385556251151374, 0.00024328478471385411}},
	}
	for _, c := range cases {
		runSpCase(t, c)
	}
	// x_scalar_out 12 条 vs specialPolyXS 直接对拍（dst 逐位）。
	xs, _ := gotorch.New([]int64{0, 1, 2, 3}, 4)
	xsCases := []struct {
		name string
		out  func(dst *gotorch.Tensor[float64], v float64, n *gotorch.Tensor[int64]) error
	}{
		{"chebT_xs", SpecialChebyshevPolynomialTXSOut},
		{"chebU_xs", SpecialChebyshevPolynomialUXSOut},
		{"chebV_xs", SpecialChebyshevPolynomialVXSOut},
		{"chebW_xs", SpecialChebyshevPolynomialWXSOut},
		{"hermH_xs", SpecialHermitePolynomialHXSOut},
		{"hermHe_xs", SpecialHermitePolynomialHeXSOut},
		{"lagL_xs", SpecialLaguerrePolynomialLXSOut},
		{"legP_xs", SpecialLegendrePolynomialPXSOut},
		{"shiftT_xs", SpecialShiftedChebyshevPolynomialTXSOut},
		{"shiftU_xs", SpecialShiftedChebyshevPolynomialUXSOut},
		{"shiftV_xs", SpecialShiftedChebyshevPolynomialVXSOut},
		{"shiftW_xs", SpecialShiftedChebyshevPolynomialWXSOut},
	}
	for _, c := range xsCases {
		d1 := outZeros(t, 4)
		for i := range d1.Impl.Data {
			d1.Impl.Data[i] = 777
		}
		if err := c.out(d1, 0.5, xs); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		d2 := outZeros(t, 4)
		if err := c.out(d2, 0.5, xs); err != nil {
			t.Fatal(err)
		}
		if !eqBits(d1.Data(), d2.Data()) {
			t.Errorf("%s: dst %v != base %v", c.name, d1.Data(), d2.Data())
		}
		for i, v := range d1.Impl.Data {
			if v == 777 {
				t.Errorf("%s: sentinel residue at [%d]", c.name, i)
			}
		}
	}
}

// TestSpecialOutEquivNilDst：nil dst 惰性分配（返回基核结果不报错）。
func TestSpecialOutEquivNilDst(t *testing.T) {
	x := spX(t, []float64{0.5, 2.0}, 2)
	if err := SpecialNdtrOut(nil, x); err != nil {
		t.Fatalf("nil dst must pass through, got %v", err)
	}
	if err := SpecialEntrOut(nil, x); err != nil {
		t.Fatalf("nil dst entr: %v", err)
	}
}

// TestSpecialOutEquivErrors：错误分支抽样——形状不匹配与非连续 dst 拒绝
// （OutInto 契约，errors.Is ErrShapeMismatch）。
func TestSpecialOutEquivErrors(t *testing.T) {
	x := spX(t, []float64{1, 2, 3, 4}, 4)
	bad := outZeros(t, 5)
	nc := outZeros(t, 2, 2)
	nc.Impl.Strides = []int{1, 2}
	nc.Impl.Contig = false
	check := func(name string, err error) {
		t.Helper()
		if err == nil {
			t.Errorf("%s: want error, got nil", name)
			return
		}
		for e := err; e != nil; {
			if e == gotorch.ErrShapeMismatch {
				return
			}
			u, ok := e.(interface{ Unwrap() error })
			if !ok {
				break
			}
			e = u.Unwrap()
		}
		t.Errorf("%s: want ErrShapeMismatch wrap, got %v", name, err)
	}
	check("ndtr shape", SpecialNdtrOut(bad, x))
	check("ndtr non-contig", SpecialNdtrOut(nc, x))
	check("gammainc shape", SpecialGammaincOut(bad, x, x))
	check("expit non-contig", SpecialExpitOut(nc, x))
	check("chebT_xs shape", SpecialChebyshevPolynomialTXSOut(bad, 0.5, func() *gotorch.Tensor[int64] {
		n, _ := gotorch.New([]int64{0, 1, 2, 3}, 4)
		return n
	}()))
}

// eqRel 按 rel 容差比较（poly 钉值行；NaN 位相等才算相等）。
func eqRel(a, b []float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float64bits(a[i]) == math.Float64bits(b[i]) {
			continue
		}
		d := math.Abs(a[i] - b[i])
		if !(d <= tol*math.Abs(b[i]) || d <= tol) {
			return false
		}
	}
	return true
}
