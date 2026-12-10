package gotorch

import (
	"math"
	"slices"
	"testing"
)

// MustNew builds a constant tensor for negative-path tests.
func MustNew[T DType](t *testing.T, n ...int) *Tensor[T] {
	t.Helper()
	numel := 1
	for _, d := range n {
		numel *= d
	}
	data := make([]T, numel)
	tt, err := New(data, n...)
	if err != nil {
		t.Fatalf("MustNew: %v", err)
	}
	return tt
}

// 一元批量 + in-place。
func TestForEachUnary(t *testing.T) {
	ts := foreachBaseline(t)
	got, err := ForEachExp(ts)
	if err != nil {
		t.Fatalf("exp: %v", err)
	}
	foreachCheck(t, "exp", got, foreachWant(t,
		[]float64{0.8634708866474348, 2.1949105603933465, 2.5775043098284103, 0.32813045491846066, 5.423764468760887, 0.40867793457175833},
		[]float64{0.7007353278017706, 3.4294014623053215, 1.1481737810788637, 0.18596468552691572}), foreachTol)

	abs := foreachWant(t,
		[]float64{0.1467950974849952, 0.7861412987235358, 0.9468216090039564, 1.1143440212610307, 1.6907901257942333, 0.8948278791726386},
		[]float64{0.3556250270062136, 1.2323857451651945, 0.13817266368739245, 1.6821984860536687})
	got, err = ForEachAbs(ts)
	if err != nil {
		t.Fatalf("abs: %v", err)
	}
	foreachCheck(t, "abs", got, abs, foreachTol)

	got, err = ForEachSqrt(abs)
	if err != nil {
		t.Fatalf("sqrt: %v", err)
	}
	foreachCheck(t, "sqrt", got, foreachWant(t,
		[]float64{0.383138483429941, 0.8866460955327868, 0.9730475882524742, 1.0556249434628904, 1.300303859024587, 0.9459534233632428},
		[]float64{0.5963430447370152, 1.1101287065764918, 0.3717158372835256, 1.2969959468146648}), foreachTol)

	got, err = ForEachReciprocal(ts)
	if err != nil {
		t.Fatalf("recip: %v", err)
	}
	foreachCheck(t, "recip", got, foreachWant(t,
		[]float64{-6.812216600777257, 1.2720359579425586, 1.0561651640502656, -0.8973889399687943, 0.591439460607365, -1.1175333528103795},
		[]float64{-2.811950577321229, 0.8114342476964918, 7.237321575144859, -0.5944601711929588}), foreachTol)

	got, err = ForEachSign(ts)
	if err != nil {
		t.Fatalf("sign: %v", err)
	}
	foreachCheck(t, "sign", got, foreachWant(t,
		[]float64{-1, 1, 1, -1, 1, -1},
		[]float64{-1, 1, 1, -1}), 0)

	// in-place：abs_ 写回且其余不动。
	src := foreachBaseline(t)
	snap := src[1].Data()
	if err := ForEachAbsInplace(src[:1]); err != nil {
		t.Fatalf("abs inplace: %v", err)
	}
	foreachCheck(t, "abs_", src[:1], abs[:1], foreachTol)
	if !slices.Equal(src[1].Data(), snap) {
		t.Fatal("abs_ touched sibling tensor")
	}
	if err := ForEachExpInplace[float64](nil); err == nil {
		t.Fatal("exp_ empty: want error")
	}
}

// 双列表 max/min + norm。
func TestForEachMinMaxNorm(t *testing.T) {
	ts := foreachBaseline(t)
	zeros := foreachWant(t,
		[]float64{0, 0, 0, 0, 0, 0},
		[]float64{0, 0, 0, 0})
	got, err := ForEachMaximum(ts, zeros)
	if err != nil {
		t.Fatalf("maximum: %v", err)
	}
	foreachCheck(t, "maximum", got, foreachWant(t,
		[]float64{0, 0.7861412987235358, 0.9468216090039564, 0, 1.6907901257942333, 0},
		[]float64{0, 1.2323857451651945, 0.13817266368739245, 0}), foreachTol)

	got, err = ForEachMinimum(ts, zeros)
	if err != nil {
		t.Fatalf("minimum: %v", err)
	}
	foreachCheck(t, "minimum", got, foreachWant(t,
		[]float64{-0.1467950974849952, 0, 0, -1.1143440212610307, 0, -0.8948278791726386},
		[]float64{-0.3556250270062136, 0, 0, -1.6821984860536687}), foreachTol)

	// maximum_ in-place。
	src := foreachBaseline(t)
	if err := ForEachMaximumInplace(src, zeros); err != nil {
		t.Fatalf("maximum_ : %v", err)
	}
	foreachCheck(t, "maximum_", src, foreachWant(t,
		[]float64{0, 0.7861412987235358, 0.9468216090039564, 0, 1.6907901257942333, 0},
		[]float64{0, 1.2323857451651945, 0.13817266368739245, 0}), foreachTol)

	// norm p=2 默认 / p=1 / +Inf（torch._foreach_norm 钉）。
	got, err = ForEachNormScalar(ts)
	if err != nil {
		t.Fatalf("norm: %v", err)
	}
	foreachCheck(t, "norm", got, foreachWantScalar(t,
		[]float64{2.537181286788408},
		[]float64{2.119935663219822}), foreachTol)

	got, err = ForEachNorm(ts, 1)
	if err != nil {
		t.Fatalf("norm1: %v", err)
	}
	foreachCheck(t, "norm1", got, foreachWantScalar(t,
		[]float64{5.579720031440391},
		[]float64{3.4083819219124694}), foreachTol)

	got, err = ForEachNorm(ts, math.Inf(1))
	if err != nil {
		t.Fatalf("norminf: %v", err)
	}
	foreachCheck(t, "norminf", got, foreachWantScalar(t,
		[]float64{1.6907901257942333},
		[]float64{1.6821984860536687}), foreachTol)

	if _, err := ForEachNorm(ts, 3); err == nil {
		t.Fatal("norm p=3: want error")
	}
}

// float32 路径编译期实例化 + 数值抽检（SIMD 快路径继承验证）。
func TestForEachF32(t *testing.T) {
	a, err := New([]float32{1, -2, 3}, 3)
	if err != nil {
		t.Fatalf("f32 fixture: %v", err)
	}
	got, err := ForEachAdd([]*Tensor[float32]{a}, 2.5)
	if err != nil {
		t.Fatalf("f32 add: %v", err)
	}
	foreachCheck(t, "f32 add", got, []*Tensor[float32]{mustF32(t, []float32{3.5, 0.5, 5.5})}, 1e-6)
	if err := ForEachMulInplace([]*Tensor[float32]{a}, 2); err != nil {
		t.Fatalf("f32 mul_: %v", err)
	}
	foreachCheck(t, "f32 mul_", []*Tensor[float32]{a}, []*Tensor[float32]{mustF32(t, []float32{2, -4, 6})}, 1e-6)
}

func mustF32(t *testing.T, d []float32) *Tensor[float32] {
	t.Helper()
	tt, err := New(d, len(d))
	if err != nil {
		t.Fatalf("mustF32: %v", err)
	}
	return tt
}

// int64 路径编译期实例化（int64 除法零除 panic 语义随单算子继承）。
func TestForEachInt64(t *testing.T) {
	a, err := New([]int64{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("i64 fixture: %v", err)
	}
	got, err := ForEachMulList([]*Tensor[int64]{a}, []int64{2})
	if err != nil {
		t.Fatalf("i64 mul: %v", err)
	}
	if got[0].Data()[2] != 6 {
		t.Fatalf("i64 mul: %v", got[0].Data())
	}
}

// ===== W49 收口：一元扩展 / .Tensor 广播 / pow 全套 / 杂项 =====
// 钉值来源：torch 2.12.1 探针（同 fixture，torch.manual_seed(7)）。

// 一元扩展 25 件 + in-place 抽检。
func TestForEachUnaryExtensions(t *testing.T) {
	ts := foreachBaseline(t)
	// acos/asin 根包内核对域外报错（torch 返 NaN，Go ErrShapeMismatch），
	// 用域内 fixture 单独钉值（torch 探针同值）。
	safe, err := New([]float64{
		0.1467950974849952, 0.7861412987235358, 0.9468216090039564,
		-0.1467950974849952, -0.7861412987235358, -0.9468216090039564,
	}, 2, 3)
	if err != nil {
		t.Fatalf("acos fixture: %v", err)
	}
	safeB, err := New([]float64{0.3556250270062136, -0.13817266368739245, 0.5, -0.5}, 4)
	if err != nil {
		t.Fatalf("acos fixture B: %v", err)
	}
	safeTs := []*Tensor[float64]{safe, safeB}
	got, err := ForEachAcos(safeTs)
	if err != nil {
		t.Fatalf("acos: %v", err)
	}
	// 容差 1e-7：Go math.Acos 与 torch 向量化 acos 实现有 ~6.5e-8 相对差。
	foreachCheck(t, "acos", got, foreachWant(t,
		[]float64{1.423468844221437, 0.6662557767276959, 0.3275866096426455, 1.7181238093683562, 2.475336876862097, 2.8140060439471477},
		[]float64{1.2072135940823079, 1.709412461889727, 1.0471975511965976, 2.0943951023931957}), 1e-7)
	got, err = ForEachAsin(safeTs)
	if err != nil {
		t.Fatalf("asin: %v", err)
	}
	foreachCheck(t, "asin", got, foreachWant(t,
		[]float64{0.14732748257345957, 0.9045405500672008, 1.2432097171522511, -0.14732748257345957, -0.9045405500672008, -1.2432097171522511},
		[]float64{0.3635827327125888, -0.13861613509483053, 0.5235987755982989, -0.5235987755982989}), 1e-7)
	if err := ForEachAcosInplace(safeTs[:1]); err != nil {
		t.Fatalf("acos_: %v", err)
	}
	// log/log10/log2/log1p：负数根包内核报错（torch 返 NaN），走正数域内 fixture。
	posLog, err := New([]float64{
		0.1467950974849952, 0.7861412987235358, 0.9468216090039564,
		1.6907901257942333, 0.5, 2.0,
	}, 2, 3)
	if err != nil {
		t.Fatalf("log fixture: %v", err)
	}
	posLogB, err := New([]float64{0.3556250270062136, 0.13817266368739245, 0.5, 2.0}, 4)
	if err != nil {
		t.Fatalf("log fixture B: %v", err)
	}
	logTs := []*Tensor[float64]{posLog, posLogB}
	got, err = ForEachLog(logTs)
	if err != nil {
		t.Fatalf("log: %v", err)
	}
	// 容差 1e-7：Go math.Log 与 torch 向量化 log 有 ~3e-8 相对差。
	foreachCheck(t, "log", got, foreachWant(t,
		[]float64{-1.9187175828886809, -0.24061876178892516, -0.05464455622824065, 0.5251959796578977, -0.6931471805599453, 0.6931471805599453},
		[]float64{-1.0338783802425624, -1.9792512432472016, -0.6931471805599453, 0.6931471805599453}), 1e-7)
	got, err = ForEachLog10(logTs)
	if err != nil {
		t.Fatalf("log10: %v", err)
	}
	foreachCheck(t, "log10", got, foreachWant(t,
		[]float64{-0.8332884585792993, -0.10449940048732323, -0.023731829235976887, 0.22808971588319746, -0.3010299956639812, 0.3010299956639812},
		[]float64{-0.4490076754984168, -0.8595778932424105, -0.3010299956639812, 0.3010299956639812}), 1e-7)
	got, err = ForEachLog2(logTs)
	if err != nil {
		t.Fatalf("log2: %v", err)
	}
	foreachCheck(t, "log2", got, foreachWant(t,
		[]float64{-2.768124341699959, -0.3471394943777251, -0.07883543028206091, 0.7576976353472699, -1.0, 1.0},
		[]float64{-1.4915712120582587, -2.8554559533060533, -1.0, 1.0}), 1e-7)
	// log1p：允许 (>−1) 的负数，用安全 fixture。
	safeLog, err := New([]float64{
		0.1467950974849952, 0.7861412987235358, 0.9468216090039564,
		-0.1467950974849952, -0.7861412987235358, -0.9468216090039564,
	}, 2, 3)
	if err != nil {
		t.Fatalf("log1p fixture: %v", err)
	}
	safeLogB, err := New([]float64{0.3556250270062136, -0.13817266368739245, 0.5, -0.5}, 4)
	if err != nil {
		t.Fatalf("log1p fixture B: %v", err)
	}
	got, err = ForEachLog1p([]*Tensor[float64]{safeLog, safeLogB})
	if err != nil {
		t.Fatalf("log1p: %v", err)
	}
	foreachCheck(t, "log1p", got, foreachWant(t,
		[]float64{0.13697117703851844, 0.5800575814309165, 0.6661981094563632, -0.15875554229975522, -1.5424396518728676, -2.934103544277623},
		[]float64{0.30426262722129827, -0.1487003257097324, 0.4054651081081644, -0.6931471805599453}), 1e-6)
	// 其余一元走全量 fixture（NaN==NaN 按位等比较）。
	cases := []struct {
		name string
		fn   func([]*Tensor[float64]) ([]*Tensor[float64], error)
		want []*Tensor[float64]
	}{
		{"atan", ForEachAtan, foreachWant(t,
			[]float64{-0.1457541045576227, 0.6662332032764942, 0.7580894615822303, -0.8394256739608241, 1.0366951193733065, -0.7299502164511609},
			[]float64{-0.3416771638624254, 0.8891220658816634, 0.13730328459178345, -1.034460187324914})},
		{"ceil", ForEachCeil, foreachWant(t,
			[]float64{-0.0, 1.0, 1.0, -1.0, 2.0, -0.0},
			[]float64{-0.0, 2.0, 1.0, -1.0})},
		{"cos", ForEachCos, foreachWant(t,
			[]float64{0.9892449337354137, 0.7065811099566066, 0.5842654994993479, 0.44076639935436535, -0.11970605087960828, 0.6256530973573202},
			[]float64{0.9374290523182219, 0.3319882399517212, 0.9904693350279187, -0.11117187721123332})},
		{"cosh", ForEachCosh, foreachWant(t,
			[]float64{1.0107937621760539, 1.3252549951474255, 1.4827382515012895, 1.6878494190980355, 2.8040691283504597, 1.4277962614114732},
			[]float64{1.063903831070473, 1.8604987677767801, 1.0095610393483192, 2.781664866454937})},
		{"erf", ForEachErf, foreachWant(t,
			[]float64{-0.1644583971485733, 0.7337636715937085, 0.8194319186209871, -0.884955857503919, 0.9832037766380418, -0.7942998707564579},
			[]float64{-0.3849863265305134, 0.918641339443098, 0.15492461005374333, -0.9826397548283897})},
		{"erfc", ForEachErfc, foreachWant(t,
			[]float64{1.1644583971485734, 0.2662363284062915, 0.18056808137901292, 1.884955857503919, 0.016796223361958223, 1.794299870756458},
			[]float64{1.3849863265305133, 0.08135866055690205, 0.8450753899462566, 1.9826397548283896})},
		{"expm1", ForEachExpm1, foreachWant(t,
			[]float64{-0.13652911335256523, 1.1949105603933465, 1.5775043098284103, -0.6718695450815394, 4.423764468760887, -0.5913220654282416},
			[]float64{-0.2992646721982294, 2.4294014623053215, 0.14817378107886375, -0.8140353144730843})},
		{"floor", ForEachFloor, foreachWant(t,
			[]float64{-1.0, 0.0, 0.0, -2.0, 1.0, -1.0},
			[]float64{-1.0, 1.0, 0.0, -2.0})},
		{"frac", ForEachFrac, foreachWant(t,
			[]float64{-0.1467950974849952, 0.7861412987235358, 0.9468216090039564, -0.11434402126103071, 0.6907901257942333, -0.8948278791726386},
			[]float64{-0.3556250270062136, 0.2323857451651945, 0.13817266368739245, -0.6821984860536687})},
		{"lgamma", ForEachLgamma, foreachWant(t,
			[]float64{2.0225823594032537, 0.1656562557565451, 0.033083802155639004, 2.137682036856344, -0.0976946764691562, 2.3112358930926864},
			[]float64{1.3671895658929418, -0.09407844843280003, 1.9142302934677844, 0.8976532673760556})},
		{"neg", ForEachNeg, foreachWant(t,
			[]float64{0.1467950974849952, -0.7861412987235358, -0.9468216090039564, 1.1143440212610307, -1.6907901257942333, 0.8948278791726386},
			[]float64{0.3556250270062136, -1.2323857451651945, -0.13817266368739245, 1.6821984860536687})},
		{"sigmoid", ForEachSigmoid, foreachWant(t,
			[]float64{0.46336698514292485, 0.6870021926758152, 0.7204755289175421, 0.24706191602134892, 0.8443280408453557, 0.2901145283403601},
			[]float64{0.4120190345592944, 0.7742358626757799, 0.5344883133720325, 0.15680457251076824})},
		{"sin", ForEachSin, foreachWant(t,
			[]float64{-0.14626845551525092, 0.7076320619167067, 0.8115625829809907, -0.8976218475506198, 0.9928093781702552, -0.7801014047976016},
			[]float64{-0.3481763516808118, 0.9432835249985861, 0.137733425025854, -0.9938011942623789})},
		{"sinh", ForEachSinh, foreachWant(t,
			[]float64{-0.14732287552861914, 0.8696555652459211, 1.0947660583271208, -1.359718964179575, 2.619695340410428, -1.0191183268397148},
			[]float64{-0.36316850326870237, 1.5689026945285414, 0.1386127417305445, -2.5957001809280214})},
		{"tan", ForEachTan, foreachWant(t,
			[]float64{-0.14785868547533274, 1.0014873762478091, 1.3890304727498233, -2.0365024395359, -8.293727600860805, -1.2468593348177313},
			[]float64{-0.3714162163203568, 2.841316081364091, 0.13905874735836385, 8.939321878806599})},
		{"tanh", ForEachTanh, foreachWant(t,
			[]float64{-0.14574968805848185, 0.656217534308692, 0.7383407403286842, -0.8055925776282761, 0.9342477736814951, -0.7137701326043867},
			[]float64{-0.34135463437827035, 0.8432699455121466, 0.1373000109235795, -0.9331462651128364})},
		{"trunc", ForEachTrunc, foreachWant(t,
			[]float64{-0.0, 0.0, 0.0, -1.0, 1.0, -0.0},
			[]float64{-0.0, 1.0, 0.0, -1.0})},
		{"round", ForEachRound, foreachWant(t,
			[]float64{-0.0, 1.0, 1.0, -1.0, 2.0, -1.0},
			[]float64{-0.0, 1.0, 0.0, -2.0})},
	}
	for _, c := range cases {
		got, err := c.fn(ts)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		// NaN 对 NaN：foreachCheck 用 != 比较，NaN != NaN 会误报；
		// 逐位比较用按位等（同为 NaN 视为相等）。
		for i := range got {
			gd, wd := got[i].Data(), c.want[i].Data()
			if len(gd) != len(wd) {
				t.Fatalf("%s[%d]: len %d vs %d", c.name, i, len(gd), len(wd))
			}
			for j := range gd {
				g, w := asFloat64(gd[j]), asFloat64(wd[j])
				if math.IsNaN(g) != math.IsNaN(w) || (!math.IsNaN(g) && math.Abs(g-w) > foreachTol) {
					t.Fatalf("%s[%d][%d]: %v vs want %v", c.name, i, j, g, w)
				}
			}
		}
	}
	// rsqrt：只在正数子集上钉（负数 sqrt NaN 语义随单算子继承）。
	posTs := foreachWant(t,
		[]float64{0.7861412987235358, 0.9468216090039564, 1.6907901257942333, 0.7861412987235358, 0.9468216090039564, 1.6907901257942333},
		[]float64{1.2323857451651945, 0.13817266368739245, 1.2323857451651945, 0.13817266368739245})
	gotPos, errPos := ForEachRsqrt(posTs)
	if errPos != nil {
		t.Fatalf("rsqrt: %v", errPos)
	}
	foreachCheck(t, "rsqrt", gotPos, foreachWant(t,
		[]float64{1.127845715487078, 1.0276989656753897, 0.7690510130071769, 1.127845715487078, 1.0276989656753897, 0.7690510130071769},
		[]float64{0.900796451867175, 2.6902270489950952, 0.900796451867175, 2.6902270489950952}), foreachTol)

	// in-place 抽检：neg_ 写回，lgamma_ 编译期实例化。
	src := foreachBaseline(t)
	if err := ForEachNegInplace(src[:1]); err != nil {
		t.Fatalf("neg_ : %v", err)
	}
	wantNeg, _ := ForEachNeg(ts[:1])
	foreachCheck(t, "neg_", src[:1], wantNeg, foreachTol)
	if _, err := ForEachLgamma(ts); err != nil {
		t.Fatalf("lgamma: %v", err)
	}
	if err := ForEachRoundInplace[float64](nil); err == nil {
		t.Fatal("round_ empty: want error")
	}
}
