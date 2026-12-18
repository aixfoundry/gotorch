package gotorch

import (
	"math"
	"testing"
)

// out_equiv_test.go：out= 家族等价性对拍（equivalence pin，非逐形状测试）。
// 每个注册项对同一输入跑两条路——XxxOut(dst, …) 与非 out 基核 Xxx(…)——
// 断言 dst 与基核返回值逐位一致（f64 Float64bits / int64 直接比较、bool
// 直接比较），并预填充非零哨兵 777 验证「整段覆盖」语义（dst 旧值不得残
// 留）。错误分支与非连续 dst 拒绝每域抽样。
// 已知偏差（报告单列）：OutInto 连续 src 拷贝未加 Offset（对拍基核自身产
// 出 offset=0 张量，等价性不受影响；narrow 视图 src 才触发，单列 pin）。

// eqF64Bits reports bitwise equality of two float64 slices (NaN==NaN via
// Float64bits，-0 与 +0 视为不同位型).
func eqF64Bits(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float64bits(a[i]) != math.Float64bits(b[i]) {
			return false
		}
	}
	return len(a) == len(b)
}

// eqF64Rel 按 rel 容差比较（poly 钉值行用；NaN 位相等才算相等）。
func eqF64Rel(a, b []float64, tol float64) bool {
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

// outEquivCase is one registered out= equivalence row: out runs XxxOut(dst,
// …) with the sentinel-filled dst; base re-computes the non-out kernel; the
// check compares dst vs base bitwise and asserts the sentinel is fully
// overwritten.
type outEquivCase[T DType] struct {
	name string
	// out writes into dst (shape pre-arranged by the row).
	out func(dst *Tensor[T]) error
	// base recomputes the non-out result.
	base func() (*Tensor[T], error)
	// want is the expected logical payload (compared bitwise as f64/int64;
	// bool rows use the bool specialization below).
	want []T
}

// outRelTol：poly 超越函数替换后与旧 math.Exp 钉值的显式相对容差
// （torch f64 钉值保持原样；实测差 ≤2e-15，1e-12 覆盖）。dst vs base
// 仍逐位——out= 变体等价红线不变。
var outRelTol = map[string]float64{
	"sigmoid":     1e-12,
	"silu":        1e-12,
	"glu":         1e-12,
	"softmax":     1e-12,
	"log_softmax": 1e-12, // 2026-12-19 poly exp 基线（实测 rel ≤2.5e-15）
	"softplus":    1e-12, // 2026-12-19 poly log1p 基线（实测 rel ≤4.6e-14）
}

// sentinel is the pre-fill value proving whole-buffer overwrite (non-zero).
const outSentinel = 777.0

// runOutEquivF64 executes one f64 row: sentinel pre-fill, out write, bitwise
// compare against base and want. 0-dim rows (want 的 sizes 为 nil) 走标量
// 通道：New 单元素 sizes==nil。
func runOutEquivF64(t *testing.T, c outEquivCase[float64]) {
	t.Helper()
	tol := outRelTol[c.name]
	n := len(c.want)
	var dst *Tensor[float64]
	var err error
	if n == 0 {
		dst, err = New[float64](nil)
	} else {
		dst, err = Zeros[float64](n)
	}
	if err != nil {
		t.Fatalf("%s: dst: %v", c.name, err)
	}
	for i := range dst.Impl.Data {
		dst.Impl.Data[i] = outSentinel
	}
	if err := c.out(dst); err != nil {
		t.Fatalf("%s: out: %v", c.name, err)
	}
	base, err := c.base()
	if err != nil {
		t.Fatalf("%s: base: %v", c.name, err)
	}
	if !shapeEq(dst.Impl.Sizes, base.Impl.Sizes) {
		t.Errorf("%s: dst shape %v != base shape %v", c.name, dst.Impl.Sizes, base.Impl.Sizes)
	}
	if !eqF64Bits(dst.Data(), base.Data()) {
		t.Errorf("%s: dst %v != base %v", c.name, dst.Data(), base.Data())
	}
	if tol > 0 && !eqF64Rel(dst.Data(), c.want, tol) {
		t.Errorf("%s: dst %v != want %v (rel %v)", c.name, dst.Data(), c.want, tol)
	}
	if tol == 0 && !eqF64Bits(dst.Data(), c.want) {
		t.Errorf("%s: dst %v != want %v", c.name, dst.Data(), c.want)
	}
	for i, v := range dst.Impl.Data {
		if v == outSentinel && c.want[i] != outSentinel {
			t.Errorf("%s: sentinel residue at [%d]（out= 必须整段覆盖）", c.name, i)
		}
	}
}

// TestOutEquivUnary：一元 out= 变体 vs 基核（f64 逐位 + 哨兵覆盖）。
func TestOutEquivUnary(t *testing.T) {
	x := f64T(t, []float64{-1.5, 0.25, 2.0, -3.75}, 4)
	cases := []outEquivCase[float64]{
		{"abs", func(d *Tensor[float64]) error { return AbsOut(d, x) },
			func() (*Tensor[float64], error) { return Abs(x) }, []float64{1.5, 0.25, 2, 3.75}},
		{"acos", func(d *Tensor[float64]) error { return AcosOut(d, f64T(t, []float64{0.5}, 1)) },
			func() (*Tensor[float64], error) { return Acos(f64T(t, []float64{0.5}, 1)) }, []float64{1.0471975511965976}},
		{"neg", func(d *Tensor[float64]) error { return NegOut(d, x) },
			func() (*Tensor[float64], error) { return Neg(x) }, []float64{1.5, -0.25, -2, 3.75}},
		{"deg2rad", func(d *Tensor[float64]) error { return Deg2RadOut(d, x) },
			func() (*Tensor[float64], error) { return Deg2Rad(x) },
			[]float64{-0.02617993877991494, 0.004363323129985824, 0.03490658503988659, -0.06544984694978735}},
		{"erf", func(d *Tensor[float64]) error { return ErfOut(d, x) },
			func() (*Tensor[float64], error) { return Erf(x) },
			[]float64{-0.9661051464753108, 0.27632639016823696, 0.9953222650189527, -0.9999998862727434}},
		{"erfc", func(d *Tensor[float64]) error { return ErfcOut(d, x) },
			func() (*Tensor[float64], error) { return Erfc(x) },
			[]float64{1.9661051464753108, 0.7236736098317631, 0.004677734981047265, 1.9999998862727435}},
		{"exp2", func(d *Tensor[float64]) error { return Exp2Out(d, x) },
			func() (*Tensor[float64], error) { return Exp2(x) },
			[]float64{0.35355339059327373, 1.189207115002721, 4, 0.07432544468767006}},
		{"expm1", func(d *Tensor[float64]) error { return Expm1Out(d, x) },
			func() (*Tensor[float64], error) { return Expm1(x) },
			[]float64{-0.7768698398515702, 0.2840254166877415, 6.38905609893065, -0.9764822541439909}},
		{"floor", func(d *Tensor[float64]) error { return FloorOut(d, x) },
			func() (*Tensor[float64], error) { return Floor(x) }, []float64{-2, 0, 2, -4}},
		{"ceil", func(d *Tensor[float64]) error { return CeilOut(d, x) },
			func() (*Tensor[float64], error) { return Ceil(x) }, []float64{-1, 1, 2, -3}},
		{"trunc", func(d *Tensor[float64]) error { return TruncOut(d, x) },
			func() (*Tensor[float64], error) { return Trunc(x) }, []float64{-1, 0, 2, -3}},
		{"frac", func(d *Tensor[float64]) error { return FracOut(d, x) },
			func() (*Tensor[float64], error) { return Frac(x) }, []float64{-0.5, 0.25, 0, -0.75}},
		{"lgamma", func(d *Tensor[float64]) error { return LgammaOut(d, x) },
			func() (*Tensor[float64], error) { return Lgamma(x) },
			[]float64{0.8600470153764809, 1.2880225246980774, 0, -1.3172679424463634}},
		{"log10", func(d *Tensor[float64]) error { return Log10Out(d, f64T(t, []float64{1, 10, 100, 1000}, 4)) },
			func() (*Tensor[float64], error) { return Log10(f64T(t, []float64{1, 10, 100, 1000}, 4)) },
			[]float64{0, 1, 2, 3}},
		{"log1p", func(d *Tensor[float64]) error { return Log1pOut(d, x) },
			func() (*Tensor[float64], error) { return Log1p(x) },
			[]float64{math.NaN(), 0.22314355131420976, 1.0986122886681096, math.NaN()}},
		{"log2", func(d *Tensor[float64]) error { return Log2Out(d, f64T(t, []float64{1, 2, 4, 8}, 4)) },
			func() (*Tensor[float64], error) { return Log2(f64T(t, []float64{1, 2, 4, 8}, 4)) },
			[]float64{0, 1, 2, 3}},
		{"rad2deg", func(d *Tensor[float64]) error { return Rad2DegOut(d, x) },
			func() (*Tensor[float64], error) { return Rad2Deg(x) },
			[]float64{-85.94366926962348, 14.32394487827058, 114.59155902616465, -214.85917317405872}},
		{"reciprocal", func(d *Tensor[float64]) error { return ReciprocalOut(d, x) },
			func() (*Tensor[float64], error) { return Reciprocal(x) },
			[]float64{-0.6666666666666666, 4, 0.5, -0.26666666666666666}},
		{"round", func(d *Tensor[float64]) error { return RoundOut(d, x) },
			func() (*Tensor[float64], error) { return Round(x) }, []float64{-2, 0, 2, -4}},
		{"round_decimals", func(d *Tensor[float64]) error { return RoundDecimalsOut(d, x, 0) },
			func() (*Tensor[float64], error) { return RoundDecimals(x, 0) }, []float64{-2, 0, 2, -4}},
		{"rsqrt", func(d *Tensor[float64]) error { return RsqrtOut(d, f64T(t, []float64{4, 1, 0.25, 9}, 4)) },
			func() (*Tensor[float64], error) { return Rsqrt(f64T(t, []float64{4, 1, 0.25, 9}, 4)) },
			[]float64{0.5, 1, 2, 0.3333333333333333}},
		{"sgn", func(d *Tensor[float64]) error { return SgnOut(d, x) },
			func() (*Tensor[float64], error) { return Sgn(x) }, []float64{-1, 1, 1, -1}},
		{"sign", func(d *Tensor[float64]) error { return SignOut(d, x) },
			func() (*Tensor[float64], error) { return Sign(x) }, []float64{-1, 1, 1, -1}},
		{"sigmoid", func(d *Tensor[float64]) error { return SigmoidOut(d, x) },
			func() (*Tensor[float64], error) { return Sigmoid(x) },
			[]float64{0.18242552380635632, 0.5621765008857981, 0.8807970779778823, 0.022977369910025615}},
		{"sin", func(d *Tensor[float64]) error { return SinOut(d, x) },
			func() (*Tensor[float64], error) { return Sin(x) },
			[]float64{-0.9974949866040544, 0.24740395925452294, 0.9092974268256816, 0.5715613187423438}},
		{"sinc", func(d *Tensor[float64]) error { return SincOut(d, x) },
			func() (*Tensor[float64], error) { return Sinc(x) },
			[]float64{-0.2122065907891938, 0.9003163161571061, -3.89817183251937e-17, -0.060021087743807156}},
		{"sinh", func(d *Tensor[float64]) error { return SinhOut(d, x) },
			func() (*Tensor[float64], error) { return Sinh(x) },
			[]float64{-2.1292794550948178, 0.2526123168081683, 3.626860407847019, -21.248782127103386}},
		{"sqrt", func(d *Tensor[float64]) error { return SqrtOut(d, f64T(t, []float64{4, 9, 0.25, 16}, 4)) },
			func() (*Tensor[float64], error) { return Sqrt(f64T(t, []float64{4, 9, 0.25, 16}, 4)) },
			[]float64{2, 3, 0.5, 4}},
		{"square", func(d *Tensor[float64]) error { return SquareOut(d, x) },
			func() (*Tensor[float64], error) { return Square(x) },
			[]float64{2.25, 0.0625, 4, 14.0625}},
		{"softplus", func(d *Tensor[float64]) error { return SoftplusOut(d, x) },
			func() (*Tensor[float64], error) { return Softplus(x) },
			[]float64{0.2014132779827524, 0.8259394198788436, 2.1269280110429727, 0.02324546437242503}},
		{"digamma", func(d *Tensor[float64]) error { return DigammaOut(d, x) },
			func() (*Tensor[float64], error) { return Digamma(x) },
			[]float64{0.7031566393904947, -4.227453535087945, 0.42278433273427146, -1.6923886000230104}},
		{"gammaln", func(d *Tensor[float64]) error { return SpecialGammalnOut(d, f64T(t, []float64{1, 2, 3, 4}, 4)) },
			func() (*Tensor[float64], error) { return Gammaln(f64T(t, []float64{1, 2, 3, 4}, 4)) },
			[]float64{0, 0, 0.6931471805599453, 1.791759469228055}},
		{"i0", func(d *Tensor[float64]) error { return I0Out(d, x) },
			func() (*Tensor[float64], error) { return I0(x) },
			[]float64{1.6467232021476756, 1.0156861326120836, 2.279585307296026, 9.118945993790991}},
		{"i1", func(d *Tensor[float64]) error { return SpecialI1Out(d, x) },
			func() (*Tensor[float64], error) { return I1(x) },
			[]float64{-0.9816664056261708, 0.1259791086229945, 1.5906366115750896, -7.78001515135595}},
		{"logit", func(d *Tensor[float64]) error { return LogitOut(d, f64T(t, []float64{0.2, 0.8, 0.5, 0.9}, 4)) },
			func() (*Tensor[float64], error) { return Logit(f64T(t, []float64{0.2, 0.8, 0.5, 0.9}, 4)) },
			[]float64{-1.3862943611198906, 1.3862943611198908, 0, 2.1972245773362196}},
		{"nantonum", func(d *Tensor[float64]) error {
			return NanToNumOut(d, f64T(t, []float64{math.NaN(), 1, math.Inf(1), math.Inf(-1)}, 4), nil, nil, nil)
		},
			func() (*Tensor[float64], error) {
				return NanToNum(f64T(t, []float64{math.NaN(), 1, math.Inf(1), math.Inf(-1)}, 4), nil, nil, nil)
			},
			[]float64{0, 1, math.MaxFloat64, -math.MaxFloat64}},
		{"nextafter", func(d *Tensor[float64]) error {
			return NextAfterOut(d, f64T(t, []float64{1, 1, 1, 1}, 4), f64T(t, []float64{2, 0, 1, 0.5}, 4))
		},
			func() (*Tensor[float64], error) {
				return NextAfter(f64T(t, []float64{1, 1, 1, 1}, 4), f64T(t, []float64{2, 0, 1, 0.5}, 4))
			},
			[]float64{math.Nextafter(1, 2), math.Nextafter(1, 0), 1, math.Nextafter(1, 0.5)}},
		{"polygamma", func(d *Tensor[float64]) error { return PolygammaOut(d, 1, x) },
			func() (*Tensor[float64], error) { return Polygamma(1, x) },
			[]float64{9.379246644984793, 17.197329154505393, 0.6449340668459066, 19.50498006059786}},
		{"copysign_s", func(d *Tensor[float64]) error { return CopysignSOut(d, x, 2) },
			func() (*Tensor[float64], error) { return Copysign(x, scalarTensor(2.0)) },
			[]float64{1.5, 0.25, 2, 3.75}},
		{"fmod_s", func(d *Tensor[float64]) error { return FmodSOut(d, x, 1.0) },
			func() (*Tensor[float64], error) { return FmodS(x, 1.0) }, []float64{-0.5, 0.25, 0, -0.75}},
		{"hypot", func(d *Tensor[float64]) error {
			return HypotOut(d, x, f64T(t, []float64{1, 1, 1, 1}, 4))
		},
			func() (*Tensor[float64], error) { return Hypot(x, f64T(t, []float64{1, 1, 1, 1}, 4)) },
			[]float64{1.8027756377319948, 1.0307764064044151, 2.23606797749979, 3.881043674065006}},
		{"logaddexp", func(d *Tensor[float64]) error {
			return LogAddExpOut(d, x, f64T(t, []float64{1, 1, 1, 1}, 4))
		},
			func() (*Tensor[float64], error) { return LogAddExp(x, f64T(t, []float64{1, 1, 1, 1}, 4)) },
			[]float64{1.0788897342925496, 1.3868710061148999, 2.313261687518223, 1.0086144837621756}},
		{"logaddexp2", func(d *Tensor[float64]) error {
			return LogAddExp2Out(d, x, f64T(t, []float64{1, 1, 1, 1}, 4))
		},
			func() (*Tensor[float64], error) { return LogAddExp2(x, f64T(t, []float64{1, 1, 1, 1}, 4)) },
			[]float64{1.2348405810792018, 1.673197792818954, 2.584962500721156, 1.0526422589550621}},
		{"heaviside", func(d *Tensor[float64]) error {
			return HeavisideOut(d, x, f64T(t, []float64{7, 7, 7, 7}, 4))
		},
			func() (*Tensor[float64], error) { return Heaviside(x, f64T(t, []float64{7, 7, 7, 7}, 4)) },
			[]float64{0, 1, 1, 0}},
		{"threshold", func(d *Tensor[float64]) error { return ThresholdOut(d, x, 0, 5) },
			func() (*Tensor[float64], error) { return Threshold(x, 0, 5) },
			[]float64{5, 0.25, 2, 5}},
		{"elu", func(d *Tensor[float64]) error { return ELUOut(d, x, 1) },
			func() (*Tensor[float64], error) { return ELU(x, 1) },
			[]float64{-0.7768698398515702, 0.25, 2, -0.9764822541439909}},
		{"silu", func(d *Tensor[float64]) error { return SiluOut(d, x) },
			func() (*Tensor[float64], error) { return SiLU(x) },
			[]float64{-0.27363828570953447, 0.14054412522144952, 1.7615941559557646, -0.08616513716259605}},
		{"leaky_relu", func(d *Tensor[float64]) error { return LeakyReLUOut(d, x, 0.01) },
			func() (*Tensor[float64], error) { return LeakyReLU(x, 0.01) },
			[]float64{-0.015, 0.25, 2, -0.0375}},
		{"mish", func(d *Tensor[float64]) error { return MishOut(d, x) },
			func() (*Tensor[float64], error) { return Mish(x) },
			[]float64{-0.2980997421668068, 0.1695724096638176, 1.9439589595339946, -0.08715479388421901}},
		{"hardsigmoid", func(d *Tensor[float64]) error { return HardsigmoidOut(d, x) },
			func() (*Tensor[float64], error) { return Hardsigmoid(x) },
			[]float64{0.25, 0.5416666666666666, 0.8333333333333333, 0}},
		{"hardswish", func(d *Tensor[float64]) error { return HardswishOut(d, x) },
			func() (*Tensor[float64], error) { return Hardswish(x) },
			[]float64{-0.375, 0.13541666666666666, 1.6666666666666667, math.Copysign(0, -1)}},
		{"hardtanh", func(d *Tensor[float64]) error { return HardtanhOut(d, x, -1, 1) },
			func() (*Tensor[float64], error) { return Hardtanh(x, -1, 1) },
			[]float64{-1, 0.25, 1, -1}},
		{"hardshrink", func(d *Tensor[float64]) error { return HardshrinkOut(d, x, 0.5) },
			func() (*Tensor[float64], error) { return Hardshrink(x, 0.5) }, []float64{-1.5, 0, 2, -3.75}},
		{"softshrink", func(d *Tensor[float64]) error { return SoftshrinkOut(d, x, 0.5) },
			func() (*Tensor[float64], error) { return Softshrink(x, 0.5) }, []float64{-1, 0, 1.5, -3.25}},
		{"glu", func(d *Tensor[float64]) error { return GLUOut(d, f64T(t, []float64{1, 2, 3, 4}, 4), 0) },
			func() (*Tensor[float64], error) { return GLU(f64T(t, []float64{1, 2, 3, 4}, 4), 0) },
			[]float64{0.9525741268224334, 1.964027580075817}},
	}
	for _, c := range cases {
		runOutEquivF64(t, c)
	}
}

// TestOutEquivSpecialOutFamily：special_* Out 薄壳 vs root 基核（f64 逐位）。
func TestOutEquivSpecialOutFamily(t *testing.T) {
	x := f64T(t, []float64{-1.0, 0.5, 2.0, 3.0}, 4)
	cases := []outEquivCase[float64]{
		{"special_round", func(d *Tensor[float64]) error { return SpecialRoundOut(d, x) },
			func() (*Tensor[float64], error) { return Round(x) }, []float64{-1, 0, 2, 3}},
		{"special_digamma", func(d *Tensor[float64]) error { return SpecialDigammaOut(d, x) },
			func() (*Tensor[float64], error) { return Digamma(x) },
			[]float64{math.Inf(-1), -1.9635100272761714, 0.42278433273427146, 0.9227843327342714}},
		{"special_erf", func(d *Tensor[float64]) error { return SpecialErfOut(d, x) },
			func() (*Tensor[float64], error) { return Erf(x) },
			[]float64{-0.8427007929497149, 0.5204998778130465, 0.9953222650189527, 0.9999779095030014}},
		{"special_erfc", func(d *Tensor[float64]) error { return SpecialErfcOut(d, x) },
			func() (*Tensor[float64], error) { return Erfc(x) },
			[]float64{1.8427007929497148, 0.4795001221869535, 0.004677734981047265, 2.2090496998585438e-05}},
		{"special_erfinv", func(d *Tensor[float64]) error { return SpecialErfinvOut(d, x) },
			func() (*Tensor[float64], error) { return Erfinv(x) },
			[]float64{math.Inf(-1), 0.4769362762044699, math.NaN(), math.NaN()}},
		{"special_exp2", func(d *Tensor[float64]) error { return SpecialExp2Out(d, x) },
			func() (*Tensor[float64], error) { return Exp2(x) },
			[]float64{0.5, 1.414213562373095, 4, 8}},
		{"special_expm1", func(d *Tensor[float64]) error { return SpecialExpm1Out(d, x) },
			func() (*Tensor[float64], error) { return Expm1(x) },
			[]float64{-0.6321205588285577, 0.6487212707001282, 6.38905609893065, 19.085536923187668}},
		{"special_gammaln", func(d *Tensor[float64]) error { return SpecialGammalnOut(d, x) },
			func() (*Tensor[float64], error) { return Gammaln(x) },
			[]float64{math.Inf(1), 0.5723649429247001, 0, 0.6931471805599453}},
		{"special_i0", func(d *Tensor[float64]) error { return SpecialI0Out(d, x) },
			func() (*Tensor[float64], error) { return I0(x) },
			[]float64{1.2660658480342601, 1.0634833439946074, 2.279585307296026, 4.880792565033293}},
		{"special_i1", func(d *Tensor[float64]) error { return SpecialI1Out(d, x) },
			func() (*Tensor[float64], error) { return I1(x) },
			[]float64{-0.5651590969058066, 0.25789430328761914, 1.5906366115750896, 3.9533672109342453}},
		{"special_i0_alias", func(d *Tensor[float64]) error { return SpecialModifiedBesselI0Out(d, x) },
			func() (*Tensor[float64], error) { return I0(x) },
			[]float64{1.2660658480342601, 1.0634833439946074, 2.279585307296026, 4.880792565033293}},
		{"special_i1_alias", func(d *Tensor[float64]) error { return SpecialModifiedBesselI1Out(d, x) },
			func() (*Tensor[float64], error) { return I1(x) },
			[]float64{-0.5651590969058066, 0.25789430328761914, 1.5906366115750896, 3.9533672109342453}},
		{"special_log1p", func(d *Tensor[float64]) error { return SpecialLog1pOut(d, x) },
			func() (*Tensor[float64], error) { return Log1p(x) },
			[]float64{math.Inf(-1), 0.4054651081081644, 1.0986122886681096, 1.3862943611198906}},
		{"special_logit", func(d *Tensor[float64]) error { return SpecialLogitOut(d, f64T(t, []float64{0.2, 0.8, 0.5, 0.9}, 4)) },
			func() (*Tensor[float64], error) { return Logit(f64T(t, []float64{0.2, 0.8, 0.5, 0.9}, 4)) },
			[]float64{-1.3862943611198906, 1.3862943611198908, 0, 2.1972245773362196}},
		{"special_logsumexp", func(d *Tensor[float64]) error {
			return SpecialLogsumexpOut(d, x, nil, true)
		},
			func() (*Tensor[float64], error) { return LogSumExp(x, nil, true) },
			[]float64{3.3840917012886904}},
		{"special_sinc", func(d *Tensor[float64]) error { return SpecialSincOut(d, x) },
			func() (*Tensor[float64], error) { return Sinc(x) },
			[]float64{3.89817183251937e-17, 0.6366197723675814, -3.89817183251937e-17, 3.89817183251937e-17}},
		{"special_psi", func(d *Tensor[float64]) error { return SpecialPsiOut(d, x) },
			func() (*Tensor[float64], error) { return Digamma(x) },
			[]float64{math.Inf(-1), -1.9635100272761714, 0.42278433273427146, 0.9227843327342714}},
		{"pow_s", func(d *Tensor[float64]) error { return PowSOut(d, x, 2) },
			func() (*Tensor[float64], error) { return PowS(x, 2) }, []float64{1, 0.25, 4, 9}},
		{"pow_ts", func(d *Tensor[float64]) error { return PowTSOut(d, x, 2) },
			func() (*Tensor[float64], error) { return PowS(x, 2) }, []float64{1, 0.25, 4, 9}},
		{"sinc_out", func(d *Tensor[float64]) error { return SincOut(d, x) },
			func() (*Tensor[float64], error) { return Sinc(x) },
			[]float64{3.89817183251937e-17, 0.6366197723675814, -3.89817183251937e-17, 3.89817183251937e-17}},
		{"xlogy_sself", func(d *Tensor[float64]) error { return XlogySSelfOut(d, 2, f64T(t, []float64{2, 4, 6, 8}, 4)) },
			func() (*Tensor[float64], error) { return XlogySSelf(2, f64T(t, []float64{2, 4, 6, 8}, 4)) },
			[]float64{1.3862943611198906, 2.772588722239781, 3.58351893845611, 4.1588830833596715}},
		{"xlogy_sother", func(d *Tensor[float64]) error { return XlogySOtherOut(d, x, 2.0) },
			func() (*Tensor[float64], error) { return XlogySOther(x, 2.0) },
			[]float64{-0.6931471805599453, 0.34657359027997264, 1.3862943611198906, 2.0794415416798357}},
		{"xlog1py_sself", func(d *Tensor[float64]) error { return Xlog1pySSelfOut(d, 2, x) },
			func() (*Tensor[float64], error) { return Xlog1py(scalarTensor[float64](2), x) },
			[]float64{math.Inf(-1), 0.8109302162163288, 2.197224577336219, 2.772588722239781}},
		{"xlog1py_sother", func(d *Tensor[float64]) error { return Xlog1pySOtherOut(d, x, 2.0) },
			func() (*Tensor[float64], error) { return Xlog1py(x, scalarTensor[float64](2)) },
			[]float64{-1.0986122886681096, 0.5493061443340548, 2.197224577336219, 3.2958368660043287}},
	}
	for _, c := range cases {
		runOutEquivF64(t, c)
	}
}

// TestOutEquivBinary：二元 out= 变体 vs 基核（f64 逐位 + 哨兵覆盖）。
func TestOutEquivBinary(t *testing.T) {
	a := f64T(t, []float64{1.5, -2.0, 3.5, 4.0}, 4)
	b := f64T(t, []float64{0.5, 4.0, -1.5, 2.0}, 4)
	cases := []outEquivCase[float64]{
		{"add", func(d *Tensor[float64]) error { return AddOut(d, a, b) },
			func() (*Tensor[float64], error) { return Add(a, b) }, []float64{2, 2, 2, 6}},
		{"sub", func(d *Tensor[float64]) error { return SubOut(d, a, b) },
			func() (*Tensor[float64], error) { return Sub(a, b) }, []float64{1, -6, 5, 2}},
		{"mul", func(d *Tensor[float64]) error { return MulOut(d, a, b) },
			func() (*Tensor[float64], error) { return Mul(a, b) }, []float64{0.75, -8, -5.25, 8}},
		{"div", func(d *Tensor[float64]) error { return DivOut(d, a, b) },
			func() (*Tensor[float64], error) { return Div(a, b) }, []float64{3, -0.5, -2.3333333333333335, 2}},
		{"divide_alias", func(d *Tensor[float64]) error { return DivideOut(d, a, b) },
			func() (*Tensor[float64], error) { return Div(a, b) }, []float64{3, -0.5, -2.3333333333333335, 2}},
		{"true_divide_alias", func(d *Tensor[float64]) error { return TrueDivideOut(d, a, b) },
			func() (*Tensor[float64], error) { return Div(a, b) }, []float64{3, -0.5, -2.3333333333333335, 2}},
		{"multiply_alias", func(d *Tensor[float64]) error { return MultiplyOut(d, a, b) },
			func() (*Tensor[float64], error) { return Mul(a, b) }, []float64{0.75, -8, -5.25, 8}},
		{"subtract_alias", func(d *Tensor[float64]) error { return SubtractOut(d, a, b) },
			func() (*Tensor[float64], error) { return Sub(a, b) }, []float64{1, -6, 5, 2}},
		{"pow_tt", func(d *Tensor[float64]) error { return PowTTOut(d, a, b) },
			func() (*Tensor[float64], error) { return Pow(a, b) },
			[]float64{1.224744871391589, 16, 0.1527207096642425, 16}},
		{"atan2", func(d *Tensor[float64]) error { return Atan2Out(d, a, b) },
			func() (*Tensor[float64], error) { return Atan2(a, b) },
			[]float64{1.2490457723982544, -0.4636476090008061, 1.97568811307998, 1.1071487177940904}},
		{"copysign", func(d *Tensor[float64]) error { return CopysignOut(d, a, b) },
			func() (*Tensor[float64], error) { return Copysign(a, b) }, []float64{1.5, 2, -3.5, 4}},
		{"maximum", func(d *Tensor[float64]) error { return MaximumOut(d, a, b) },
			func() (*Tensor[float64], error) { return Maximum(a, b) }, []float64{1.5, 4, 3.5, 4}},
		{"minimum", func(d *Tensor[float64]) error { return MinimumOut(d, a, b) },
			func() (*Tensor[float64], error) { return Minimum(a, b) }, []float64{0.5, -2, -1.5, 2}},
		{"fmax", func(d *Tensor[float64]) error { return FmaxOut(d, a, b) },
			func() (*Tensor[float64], error) { return Fmax(a, b) }, []float64{1.5, 4, 3.5, 4}},
		{"fmin", func(d *Tensor[float64]) error { return FminOut(d, a, b) },
			func() (*Tensor[float64], error) { return Fmin(a, b) }, []float64{0.5, -2, -1.5, 2}},
		{"floor_divide", func(d *Tensor[float64]) error { return FloorDivideOut(d, a, b) },
			func() (*Tensor[float64], error) { return FloorDivide(a, b) }, []float64{3, -1, -3, 2}},
		{"addcdiv", func(d *Tensor[float64]) error { return AddCDivOut(d, a, a, b, 2) },
			func() (*Tensor[float64], error) { return AddCDiv(a, a, b, 2) },
			[]float64{7.5, -3, -1.166666666666667, 8}},
		{"addcmul", func(d *Tensor[float64]) error { return AddCMulOut(d, a, a, b, 2) },
			func() (*Tensor[float64], error) { return AddCMul(a, a, b, 2) },
			[]float64{3, -18, -7, 20}},
		{"hypot_b", func(d *Tensor[float64]) error { return HypotOut(d, a, b) },
			func() (*Tensor[float64], error) { return Hypot(a, b) },
			[]float64{1.5811388300841898, 4.47213595499958, 3.8078865529319543, 4.47213595499958}},
		{"nextafter_b", func(d *Tensor[float64]) error { return NextAfterOut(d, a, b) },
			func() (*Tensor[float64], error) { return NextAfter(a, b) },
			[]float64{math.Nextafter(1.5, 0.5), math.Nextafter(-2, 4), math.Nextafter(3.5, -1.5), math.Nextafter(4, 2)}},
		{"clip", func(d *Tensor[float64]) error { return ClampOut(d, a, 0, 2) },
			func() (*Tensor[float64], error) { return Clamp(a, 0, 2) }, []float64{1.5, 0, 2, 2}},
		{"clamp_min", func(d *Tensor[float64]) error { return ClampMinOut(d, a, 1) },
			func() (*Tensor[float64], error) { return ClampMin(a, 1) }, []float64{1.5, 1, 3.5, 4}},
		{"clamp_max", func(d *Tensor[float64]) error { return ClampMaxOut(d, a, 3) },
			func() (*Tensor[float64], error) { return ClampMax(a, 3) }, []float64{1.5, -2, 3, 3}},
	}
	for _, c := range cases {
		runOutEquivF64(t, c)
	}
}

// TestOutEquivBoolOut：bool 输出 out= 变体 vs 基核（哨兵 true 预填充，
// 覆盖语义对 bool 同样成立）。
func TestOutEquivBoolOut(t *testing.T) {
	a := f64T(t, []float64{1.5, -2.0, 3.5, 4.0}, 4)
	b := f64T(t, []float64{0.5, 4.0, -1.5, 2.0}, 4)
	s := 2.0
	type boolCase struct {
		name string
		out  func(dst *Tensor[bool]) error
		base func() (*Tensor[bool], error)
		want []bool
	}
	run := func(c boolCase) {
		dst, err := Ones[bool](len(c.want))
		if err != nil {
			t.Fatal(err)
		}
		if err := c.out(dst); err != nil {
			t.Fatalf("%s: out: %v", c.name, err)
		}
		base, err := c.base()
		if err != nil {
			t.Fatalf("%s: base: %v", c.name, err)
		}
		for i := range c.want {
			if dst.Data()[i] != base.Data()[i] || dst.Data()[i] != c.want[i] {
				t.Errorf("%s[%d]: dst=%v base=%v want=%v", c.name, i, dst.Data()[i], base.Data()[i], c.want[i])
			}
		}
	}
	cases := []boolCase{
		{"gt", func(d *Tensor[bool]) error { return GtOut(d, a, b) },
			func() (*Tensor[bool], error) { return Gt(a, b) }, []bool{true, false, true, true}},
		{"ge", func(d *Tensor[bool]) error { return GeOut(d, a, b) },
			func() (*Tensor[bool], error) { return Ge(a, b) }, []bool{true, false, true, true}},
		{"lt", func(d *Tensor[bool]) error { return LtOut(d, a, b) },
			func() (*Tensor[bool], error) { return Lt(a, b) }, []bool{false, true, false, false}},
		{"le", func(d *Tensor[bool]) error { return LeOut(d, a, b) },
			func() (*Tensor[bool], error) { return Le(a, b) }, []bool{false, true, false, false}},
		{"ne", func(d *Tensor[bool]) error { return NeOut(d, a, b) },
			func() (*Tensor[bool], error) { return Ne(a, b) }, []bool{true, true, true, true}},
		{"eq_s", func(d *Tensor[bool]) error { return EqSOut(d, a, s) },
			func() (*Tensor[bool], error) { return EqS(a, s) }, []bool{false, false, false, false}},
		{"gt_s", func(d *Tensor[bool]) error { return GtSOut(d, a, s) },
			func() (*Tensor[bool], error) { return GtS(a, s) }, []bool{false, false, true, true}},
		{"ge_s", func(d *Tensor[bool]) error { return GeSOut(d, a, s) },
			func() (*Tensor[bool], error) { return GeS(a, s) }, []bool{false, false, true, true}},
		{"lt_s", func(d *Tensor[bool]) error { return LtSOut(d, a, s) },
			func() (*Tensor[bool], error) { return LtS(a, s) }, []bool{true, true, false, false}},
		{"le_s", func(d *Tensor[bool]) error { return LeSOut(d, a, s) },
			func() (*Tensor[bool], error) { return LeS(a, s) }, []bool{true, true, false, false}},
		{"ne_s", func(d *Tensor[bool]) error { return NeSOut(d, a, s) },
			func() (*Tensor[bool], error) { return NeS(a, s) }, []bool{true, true, true, true}},
		{"signbit", func(d *Tensor[bool]) error { return SignbitOut(d, a) },
			func() (*Tensor[bool], error) { return Signbit(a) }, []bool{false, true, false, false}},
	}
	for _, c := range cases {
		run(c)
	}
	// 逻辑族（bool 张量输入）。
	ba, err := New([]bool{true, false, true, false}, 4)
	if err != nil {
		t.Fatal(err)
	}
	bb, err := New([]bool{true, true, false, false}, 4)
	if err != nil {
		t.Fatal(err)
	}
	logical := []boolCase{
		{"logical_and", func(d *Tensor[bool]) error { return LogicalAndOut(d, ba, bb) },
			func() (*Tensor[bool], error) { return LogicalAnd(ba, bb) }, []bool{true, false, false, false}},
		{"logical_or", func(d *Tensor[bool]) error { return LogicalOrOut(d, ba, bb) },
			func() (*Tensor[bool], error) { return LogicalOr(ba, bb) }, []bool{true, true, true, false}},
		{"logical_xor", func(d *Tensor[bool]) error { return LogicalXorOut(d, ba, bb) },
			func() (*Tensor[bool], error) { return LogicalXor(ba, bb) }, []bool{false, true, true, false}},
		{"logical_not", func(d *Tensor[bool]) error { return LogicalNotOut(d, ba) },
			func() (*Tensor[bool], error) { return LogicalNot(ba) }, []bool{false, true, false, true}},
		{"is_neginf", func(d *Tensor[bool]) error {
			return IsNeginfOut(d, f64T(t, []float64{math.Inf(-1), 1, 2, 3}, 4))
		},
			func() (*Tensor[bool], error) { return IsNeginf(f64T(t, []float64{math.Inf(-1), 1, 2, 3}, 4)) },
			[]bool{true, false, false, false}},
		{"is_posinf", func(d *Tensor[bool]) error {
			return IsPosinfOut(d, f64T(t, []float64{math.Inf(1), 1, 2, 3}, 4))
		},
			func() (*Tensor[bool], error) { return IsPosinf(f64T(t, []float64{math.Inf(1), 1, 2, 3}, 4)) },
			[]bool{true, false, false, false}},
	}
	for _, c := range logical {
		run(c)
	}
}

// TestOutEquivInt64Out：int64 输出变体（argmax/argmin/nonzero/histc 等）vs
// 基核（int64 直接比较）。
func TestOutEquivInt64Out(t *testing.T) {
	x := f64T(t, []float64{1, 5, 3, 2}, 4)
	i64Want := func(name string, out func(dst *Tensor[int64]) error, base func() (*Tensor[int64], error), want []int64) {
		t.Helper()
		dst, err := Full[int64](7, len(want))
		if err != nil {
			t.Fatal(err)
		}
		if err := out(dst); err != nil {
			t.Fatalf("%s: out: %v", name, err)
		}
		bs, err := base()
		if err != nil {
			t.Fatalf("%s: base: %v", name, err)
		}
		for i := range want {
			if dst.Data()[i] != bs.Data()[i] || dst.Data()[i] != want[i] {
				t.Errorf("%s[%d]: dst=%d base=%d want=%d", name, i, dst.Data()[i], bs.Data()[i], want[i])
			}
		}
	}
	i64ScalarWant := func(name string, out func(dst *Tensor[int64]) error, base func() (*Tensor[int64], error), want int64) {
		t.Helper()
		dst, err := New[int64]([]int64{7})
		if err != nil {
			t.Fatal(err)
		}
		dst.Impl.Data[0] = 7
		if err := out(dst); err != nil {
			t.Fatalf("%s: out: %v", name, err)
		}
		bs, err := base()
		if err != nil {
			t.Fatalf("%s: base: %v", name, err)
		}
		if dst.Impl.Numel != 1 || dst.Data()[0] != bs.Data()[0] || dst.Data()[0] != want {
			t.Errorf("%s: dst=%d base=%d want=%d", name, dst.Data()[0], bs.Data()[0], want)
		}
	}
	i64ScalarWant("argmax", func(d *Tensor[int64]) error { return ArgMaxOut(d, x) },
		func() (*Tensor[int64], error) { return ArgMax(x) }, 1)
	i64ScalarWant("argmin", func(d *Tensor[int64]) error { return ArgMinOut(d, x) },
		func() (*Tensor[int64], error) { return ArgMin(x) }, 0)
	x1 := f64T(t, []float64{1, 5, 3, 2}, 4, 1)
	dstNz, _ := Zeros[int64](4, 2)
	if err := NonzeroStaticOut(dstNz, x1, 4); err != nil {
		t.Fatal(err)
	}
	bsNz, err := NonzeroStatic(x1, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i := range dstNz.Data() {
		if dstNz.Data()[i] != bsNz.Data()[i] {
			t.Errorf("nonzero_static[%d]: dst=%d base=%d", i, dstNz.Data()[i], bsNz.Data()[i])
		}
	}
	i64Want("searchsorted", func(d *Tensor[int64]) error {
		sorted := f64T(t, []float64{0, 2, 4, 6}, 4)
		return SearchSortedOut(d, sorted, f64T(t, []float64{1, 3, 5, 7}, 4), false, nil)
	},
		func() (*Tensor[int64], error) {
			sorted := f64T(t, []float64{0, 2, 4, 6}, 4)
			return SearchSorted(sorted, f64T(t, []float64{1, 3, 5, 7}, 4), false, nil)
		}, []int64{1, 2, 3, 4})
	i64Want("histc", func(d *Tensor[int64]) error { return HistcOut(d, x, 2, 0, 6) },
		func() (*Tensor[int64], error) { return Histc(x, 2, 0, 6) }, []int64{2, 2})
	// bit 级变体：bitwise（int64 直接数值比较）。
	ib := i64(t, []int64{5, 6, 9, 12}, 4)
	i64Want("bitwise_and", func(d *Tensor[int64]) error { return BitwiseAndOut(d, ib, ib) },
		func() (*Tensor[int64], error) { return BitwiseAnd(ib, ib) }, []int64{5, 6, 9, 12})
	i64Want("bitwise_or_s", func(d *Tensor[int64]) error { return BitwiseOrSOut(d, ib, 2) },
		func() (*Tensor[int64], error) { return BitwiseOrS(ib, 2) }, []int64{7, 6, 11, 14})
	i64Want("bitwise_left_shift_s", func(d *Tensor[int64]) error { return BitwiseLeftShiftSOut(d, ib, 1) },
		func() (*Tensor[int64], error) { return BitwiseLeftShiftS(ib, 1) }, []int64{10, 12, 18, 24})
}

// TestOutEquivReduce：归约/统计/矩阵 out= 变体 vs 基核（f64 逐位）。
func TestOutEquivReduce(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4}, 4)
	m := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	cases := []outEquivCase[float64]{
		{"max", func(d *Tensor[float64]) error { return MaxOut(d, x) },
			func() (*Tensor[float64], error) { return Max(x) }, []float64{4}},
		{"min", func(d *Tensor[float64]) error { return MinOut(d, x) },
			func() (*Tensor[float64], error) { return Min(x) }, []float64{1}},
		{"mean_dim1", func(d *Tensor[float64]) error { return MeanOut(d, m, 1) },
			func() (*Tensor[float64], error) { return Mean(m, 1) }, []float64{2, 5}},
		{"sum_dim1", func(d *Tensor[float64]) error { return SumIntListOut(d, m, []int{1}) },
			func() (*Tensor[float64], error) { return Sum(m, 1) }, []float64{6, 15}},
		{"std_dim1", func(d *Tensor[float64]) error { return StdOut(d, m, []int{1}, true) },
			func() (*Tensor[float64], error) { return Std(m, []int{1}, true) }, []float64{1, 1}},
		{"var_dim1", func(d *Tensor[float64]) error { return VarOut(d, m, []int{1}, true) },
			func() (*Tensor[float64], error) { return Var(m, []int{1}, true) }, []float64{1, 1}},
		{"var_correction", func(d *Tensor[float64]) error { return VarCorrectionOut(d, m, []int{1}, false) },
			func() (*Tensor[float64], error) { return Var(m, []int{1}, false) }, []float64{0.6666666666666666, 0.6666666666666666}},
		{"amax_dim1", func(d *Tensor[float64]) error { return AmaxOut(d, m, []int{1}, false) },
			func() (*Tensor[float64], error) { return Amax(m, []int{1}, false) }, []float64{3, 6}},
		{"amin_dim1", func(d *Tensor[float64]) error { return AminOut(d, m, []int{1}, false) },
			func() (*Tensor[float64], error) { return Amin(m, []int{1}, false) }, []float64{1, 4}},
		{"logsumexp_dim1", func(d *Tensor[float64]) error { return LogSumExpOut(d, m, []int{1}, false) },
			func() (*Tensor[float64], error) { return LogSumExp(m, []int{1}, false) },
			[]float64{3.4076059644443806, 6.407605964444381}},
		{"nanmean", func(d *Tensor[float64]) error {
			return NanMeanOut(d, m, []int{1})
		},
			func() (*Tensor[float64], error) { return NanMean(m, []int{1}) }, []float64{2, 5}},
		{"nansum", func(d *Tensor[float64]) error {
			return NanSumOut(d, m, []int{1})
		},
			func() (*Tensor[float64], error) { return NanSum(m, []int{1}) }, []float64{6, 15}},
		{"quantile", func(d *Tensor[float64]) error { return QuantileOut(d, x, []float64{0.25, 0.75}, 0) },
			func() (*Tensor[float64], error) { return Quantile(x, []float64{0.25, 0.75}, 0) }, []float64{1.75, 3.25}},
		{"quantile_scalar", func(d *Tensor[float64]) error { return QuantileScalarOut(d, m, 0.5, 1) },
			func() (*Tensor[float64], error) { return Quantile(m, []float64{0.5}, 1) }, []float64{2, 5}},
		{"nanquantile", func(d *Tensor[float64]) error { return NanQuantileOut(d, m, []float64{0.5}, 1) },
			func() (*Tensor[float64], error) { return NanQuantile(m, []float64{0.5}, 1) }, []float64{2, 5}},
		{"prod", func(d *Tensor[float64]) error { return ProdIntOut(d, m, 1, false) },
			func() (*Tensor[float64], error) { return ProdDims(m, []int{1}, false) }, []float64{6, 120}},
		{"full", func(d *Tensor[float64]) error { return FullOut(d, 9) },
			func() (*Tensor[float64], error) { return Full(9.0, 4) }, []float64{9, 9, 9, 9}},
		{"ones", func(d *Tensor[float64]) error { return OnesOut(d, 4) },
			func() (*Tensor[float64], error) { return Ones[float64](4) }, []float64{1, 1, 1, 1}},
		{"arange", func(d *Tensor[float64]) error { return ArangeOut(d, 0, 4, 1) },
			func() (*Tensor[float64], error) { return Arange[float64](0, 4, 1) }, []float64{0, 1, 2, 3}},
		{"arange_start", func(d *Tensor[float64]) error { return ArangeStartOut(d, 1, 4) },
			func() (*Tensor[float64], error) { return ArangeStart[float64](1, 4) }, []float64{1, 2, 3}},
		{"range", func(d *Tensor[float64]) error { return RangeOut(d, 0, 3, 1) },
			func() (*Tensor[float64], error) { return Range[float64](0, 3, 1) }, []float64{0, 1, 2, 3}},
		{"linspace_t", func(d *Tensor[float64]) error {
			return LinspaceTOut(d, f64T(t, []float64{0}, 1), f64T(t, []float64{2}, 1), 3)
		},
			func() (*Tensor[float64], error) {
				return LinspaceT(f64T(t, []float64{0}, 1), f64T(t, []float64{2}, 1), 3)
			},
			[]float64{0, 1, 2}},
		{"logspace", func(d *Tensor[float64]) error { return LogspaceOut(d, 0, 2, 3, 10) },
			func() (*Tensor[float64], error) { return Logspace[float64](0, 2, 3, 10) }, []float64{1, 10, 100}},
		{"logspace_t", func(d *Tensor[float64]) error {
			return LogspaceTOut(d, f64T(t, []float64{0}, 1), f64T(t, []float64{2}, 1), 3, 10)
		},
			func() (*Tensor[float64], error) {
				return LogspaceT(f64T(t, []float64{0}, 1), f64T(t, []float64{2}, 1), 3, 10)
			},
			[]float64{1, 10, 100}},
		{"cumsum", func(d *Tensor[float64]) error { return CumSumOut(d, x, 0) },
			func() (*Tensor[float64], error) { return CumSum(x, 0) }, []float64{1, 3, 6, 10}},
		{"cumprod", func(d *Tensor[float64]) error { return CumProdOut(d, x, 0) },
			func() (*Tensor[float64], error) { return CumProd(x, 0) }, []float64{1, 2, 6, 24}},
		{"log_softmax", func(d *Tensor[float64]) error { return LogSoftmaxOut(d, x, 0) },
			func() (*Tensor[float64], error) { return LogSoftmax(x, 0) },
			[]float64{-3.4401896985611957, -2.4401896985611957, -1.4401896985611957, -0.4401896985611957}},
		{"softmax", func(d *Tensor[float64]) error { return SoftmaxOut(d, x, 0) },
			func() (*Tensor[float64], error) { return Softmax(x, 0) },
			[]float64{0.03205860328008499, 0.08714431874203257, 0.23688281808991013, 0.6439142598879724}},
	}
	for _, c := range cases {
		runOutEquivF64(t, c)
	}
}

// i64 builds an int64 fixture tensor.
func i64(t *testing.T, data []int64, size ...int) *Tensor[int64] {
	t.Helper()
	x, err := New(append([]int64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestOutEquivDual：双输出 out=（values+indices）vs 基核对拍。
func TestOutEquivDual(t *testing.T) {
	x := f64T(t, []float64{3, 1, 4, 1, 5, 9}, 6)
	type dualCase struct {
		name string
		out  func(dv *Tensor[float64], di *Tensor[int64]) error
		base func() (*Tensor[float64], *Tensor[int64], error)
		wv   []float64
		wi   []int64
	}
	run := func(c dualCase) {
		dv, err := Full[float64](outSentinel, len(c.wv))
		if err != nil {
			t.Fatal(err)
		}
		di, err := Full[int64](7, len(c.wi))
		if err != nil {
			t.Fatal(err)
		}
		if err := c.out(dv, di); err != nil {
			t.Fatalf("%s: out: %v", c.name, err)
		}
		bv, bi, err := c.base()
		if err != nil {
			t.Fatalf("%s: base: %v", c.name, err)
		}
		for i := range c.wv {
			if math.Float64bits(dv.Data()[i]) != math.Float64bits(bv.Data()[i]) || dv.Data()[i] != c.wv[i] {
				t.Errorf("%s values[%d]: dst=%v base=%v want=%v", c.name, i, dv.Data()[i], bv.Data()[i], c.wv[i])
			}
			if di.Data()[i] != bi.Data()[i] || di.Data()[i] != c.wi[i] {
				t.Errorf("%s indices[%d]: dst=%d base=%d want=%d", c.name, i, di.Data()[i], bi.Data()[i], c.wi[i])
			}
		}
	}
	cases := []dualCase{
		{"topk", func(dv *Tensor[float64], di *Tensor[int64]) error { return TopKOut(dv, di, x, 2, 0) },
			func() (*Tensor[float64], *Tensor[int64], error) { return TopK(x, 2, 0) },
			[]float64{9, 5}, []int64{5, 4}},
		{"sort", func(dv *Tensor[float64], di *Tensor[int64]) error { return SortOut(dv, di, x, 0, true) },
			func() (*Tensor[float64], *Tensor[int64], error) { return Sort(x, 0, true) },
			[]float64{9, 5, 4, 3, 1, 1}, []int64{5, 4, 2, 0, 1, 3}},
		{"cummax", func(dv *Tensor[float64], di *Tensor[int64]) error { return CummaxOut(dv, di, x, 0) },
			func() (*Tensor[float64], *Tensor[int64], error) { return CumMax(x, 0) },
			[]float64{3, 3, 4, 4, 5, 9}, []int64{0, 0, 2, 2, 4, 5}},
		{"cummin", func(dv *Tensor[float64], di *Tensor[int64]) error { return CumminOut(dv, di, x, 0) },
			func() (*Tensor[float64], *Tensor[int64], error) { return CumMin(x, 0) },
			[]float64{3, 1, 1, 1, 1, 1}, []int64{0, 1, 1, 1, 1, 1}},
		{"frexp", func(dv *Tensor[float64], di *Tensor[int64]) error {
			return FrexpOut(dv, di, f64T(t, []float64{1.5, 2.5, 3.5, 4.5}, 4))
		},
			func() (*Tensor[float64], *Tensor[int64], error) {
				return Frexp(f64T(t, []float64{1.5, 2.5, 3.5, 4.5}, 4))
			},
			[]float64{0.75, 0.625, 0.875, 0.5625}, []int64{1, 2, 2, 3}},
	}
	for _, c := range cases {
		run(c)
	}
}

// TestOutEquivNonContiguousSrc：非连续 src 的 out= 写入按逻辑序（本仓刚修
// 的 OutInto 逻辑序拷贝——经转置视图基核三例）。
func TestOutEquivNonContiguousSrc(t *testing.T) {
	// 基核在转置视图上：abs(T(m))，out= 与基核逐位一致。
	m := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	tm, err := m.T()
	if err != nil {
		t.Fatal(err)
	}
	dst, err := Zeros[float64](4, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i := range dst.Impl.Data {
		dst.Impl.Data[i] = outSentinel
	}
	if err := AbsOut(dst, tm); err != nil {
		t.Fatal(err)
	}
	base, err := Abs(tm)
	if err != nil {
		t.Fatal(err)
	}
	if !eqF64Bits(dst.Data(), base.Data()) {
		t.Fatalf("non-contig src: dst %v != base %v", dst.Data(), base.Data())
	}
	// 逻辑序钉：arange(12).view(3,4).t() 的逻辑值。
	want := []float64{0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11}
	if !eqF64Bits(dst.Data(), want) {
		t.Fatalf("non-contig src logical order: %v want %v", dst.Data(), want)
	}
	// copy.out 广播路径（OutWrite 逻辑序迭代）。
	d2, _ := Zeros[float64](2, 3)
	b2, _ := New([]float64{7, 8, 9}, 1, 3)
	if err := CopyOut(d2, b2); err != nil {
		t.Fatal(err)
	}
	if !eqF64Bits(d2.Data(), []float64{7, 8, 9, 7, 8, 9}) {
		t.Fatalf("copy broadcast: %v", d2.Data())
	}
}

// TestOutEquivErrors：错误分支抽样（每域 1-2 代表，errors.Is 契约）。
func TestOutEquivErrors(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4}, 4)
	m := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	bad, _ := Zeros[float64](5)
	nc, _ := Zeros[float64](2, 2)
	nc.Impl.Strides = []int{1, 2}
	nc.Impl.Contig = false
	type pair struct {
		name string
		err  error
	}
	check := func(p pair) {
		t.Helper()
		if !isShapeMismatch(p.err) {
			t.Errorf("%s: want ErrShapeMismatch, got %v", p.name, p.err)
		}
	}
	// 数学域。
	check(pair{"abs wrong shape", AbsOut(bad, x)})
	check(pair{"abs non-contig dst", AbsOut(nc, x)})
	check(pair{"add wrong shape", AddOut(bad, x, x)})
	check(pair{"erf non-contig dst", ErfOut(nc, x)})
	// 归约域。
	check(pair{"mean wrong shape", MeanOut(bad, m, 1)})
	check(pair{"mm wrong shape", MMOut(bad, x, x)})
	// nn 域。
	check(pair{"relu wrong shape", LeakyReLUOut(bad, x, 0.01)})
	check(pair{"softmax non-contig dst", SoftmaxOut(nc, x, 0)})
	// 双输出域。
	x2 := f64T(t, []float64{3, 1, 4, 1, 5, 9}, 2, 3)
	dvBad, _ := Zeros[float64](3, 2)
	diBad, _ := Zeros[int64](3, 2)
	check(pair{"topk wrong shape", TopKOut(dvBad, diBad, x2, 2, 1)})
	check(pair{"sort wrong shape", SortOut(dvBad, diBad, x2, 1, false)})
	// outInto 正本契约直测（连续/形状/存储不足三错误类）。
	check(pair{"out_into shape", func() error { _, err := OutInto(bad, x); return err }()})
	check(pair{"out_into non-contig", func() error { _, err := OutInto(nc, x); return err }()})
	if r, err := OutInto(nil, x); err != nil || r != x {
		t.Errorf("out_into nil dst must pass src through, got err=%v", err)
	}
}

// TestOutEquivOffsetSrc：OutInto 对「连续但带 Offset」的 src 拷逻辑序
// （torch 探针钉：narrow 视图 src 的 out= 得逻辑值）。历史行为曾写存储
// 前缀（与非连续 bug 同族），已于同批修复。
func TestOutEquivOffsetSrc(t *testing.T) {
	full, _ := Arange[float64](0, 6, 1)
	v, err := full.View(6)
	if err != nil {
		t.Fatal(err)
	}
	nv, err := Narrow(v, 0, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	if !nv.Impl.Contig || nv.Impl.Offset == 0 {
		t.Skipf("fixture not a contiguous offset view (contig=%v offset=%d)", nv.Impl.Contig, nv.Impl.Offset)
	}
	dst, _ := Zeros[float64](3)
	if _, err := OutInto(dst, nv); err != nil {
		t.Fatal(err)
	}
	if !eqF64Bits(dst.Data(), []float64{1, 2, 3}) {
		t.Fatalf("offset-src: %v, want logical [1 2 3]", dst.Data())
	}
}
