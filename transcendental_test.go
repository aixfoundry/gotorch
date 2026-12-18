package gotorch

import (
	"math"
	"testing"
)

// 超越函数 poly 标量基准的精度与语义验证（双构建同文件：标量基准与构建
// 无关，simd 档的向量内核位级一致性由 opsfast_simd 内的跨档断言与下面的
// 跨构建 golden 位表共同钉住）。
//
// 系数与实测误差来源：numpy 生成（polygen.py，gotorch-py3 wrapper），
// 详见 transcendental.go 头注。

// advExp 是 exp/tanh/sigmoid/silu/gelu 的对抗输入矩阵（常规+边界）。
var advExp = []float64{
	math.NaN(), math.Inf(1), math.Inf(-1), 0, math.Copysign(0, -1),
	math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
	1e-300, -1e-300, 1e-15, -1e-15, 1, -1, 0.5, -0.5,
	tanhTh, -tanhTh, math.Nextafter(tanhTh, 0), math.Nextafter(tanhTh, 2),
	10, -10, 20, -20, 100, -100, 300, -300, 500, -500,
	700, -700, 709, -709, 709.782712893384, -709.782712893384,
	745, -745, 745.1332191019411, -745.1332191019411, 746, -746,
	math.MaxFloat64, -math.MaxFloat64,
	// erf/gelu 分段边界（t = x·invSqrt2 落段）。
	erfT1, -erfT1, math.Nextafter(erfT1, 0), math.Nextafter(erfT1, 2),
	erfTh, -erfTh, math.Nextafter(erfTh, 0), math.Nextafter(erfTh, 2),
	4.24, -4.24, 7.36, -7.36,
	// log1p u 域边界（x = ln(1e-3)）与 softplus 阈值 20。
	-6.907755278982137, math.Nextafter(-6.907755278982137, 0),
	math.Nextafter(-6.907755278982137, -7), 20, math.Nextafter(20, 21),
}

func relDiff(got, want float64) float64 {
	if want == 0 {
		return math.Abs(got - want)
	}
	return math.Abs(got-want) / math.Abs(want)
}

// TestPolyExp64Accuracy 扫描全值域：正常输出点相对误差 ≤1e-12（钉值容差，
// 实测 4.1e-14），并核对边界语义。
func TestPolyExp64Accuracy(t *testing.T) {
	worst, at := 0.0, 0.0
	n := 0
	check := func(x float64) {
		p := polyExp64(x)
		m := math.Exp(x)
		if p == 0 || m == 0 || math.IsInf(p, 1) && math.IsInf(m, 1) {
			return
		}
		if p >= 2.2250738585072014e-308 && m >= 2.2250738585072014e-308 {
			n++
			if r := relDiff(p, m); r > worst {
				worst, at = r, x
			}
		}
	}
	for x := -40.0; x <= 40; x += 0.0005 {
		check(x)
	}
	for x := -745.5; x <= -300; x += 0.003 {
		check(x)
	}
	for x := 300.0; x <= 709.5; x += 0.003 {
		check(x)
	}
	if worst > 1e-12 {
		t.Fatalf("polyExp64 max rel err %v at %v > 1e-12", worst, at)
	}
	t.Logf("polyExp64: %d normal pts, max rel err %.3e at %.3f (实测基准 1.2e-13)", n, worst, at)
}

// TestPolyExp64Semantics 钉死边界语义（自然涌现：overflow→+Inf、
// deep underflow→0、NaN→NaN、exp(±0)=1）。
func TestPolyExp64Semantics(t *testing.T) {
	cases := []struct {
		x, want float64
	}{
		{0, 1}, {math.Copysign(0, -1), 1},
		{math.Inf(1), math.Inf(1)}, {math.Inf(-1), 0},
		{746, math.Inf(1)}, {-746, 0},
		{745.1332191019411, math.Inf(1)}, {-745.1332191019411, 0},
		{math.MaxFloat64, math.Inf(1)}, {-math.MaxFloat64, 0},
	}
	for _, c := range cases {
		if got := polyExp64(c.x); got != c.want {
			t.Fatalf("polyExp64(%v) = %v want %v", c.x, got, c.want)
		}
	}
	if !math.IsNaN(polyExp64(math.NaN())) {
		t.Fatal("polyExp64(NaN) not NaN")
	}
}

// TestPolyExp32Accuracy f32 分级核与 float32(math.Exp(f64(x))) 参考对比：
// 随机 20 万点 max ulp diff ≤1（实测 1 点 1ulp 位差），对抗点逐位。
func TestPolyExp32Accuracy(t *testing.T) {
	rng := uint64(88172645463325952)
	next := func() float64 {
		rng ^= rng << 13
		rng ^= rng >> 7
		rng ^= rng << 17
		return float64(int64(rng)) / float64(math.MaxInt64) * 88
	}
	worst := 0.0
	mismatch := 0
	for range 200000 {
		x := float32(next())
		got := polyExp32(x)
		want := float32(math.Exp(float64(x)))
		if got != want {
			mismatch++
			if r := relDiff(float64(got), float64(want)); r > worst {
				worst = r
			}
		}
	}
	if worst > 1.2e-7 { // 2^-23 的两倍：1ulp
		t.Fatalf("polyExp32 max rel diff vs math-staged %v > 1ulp", worst)
	}
	t.Logf("polyExp32: 200k pts, %d bit mismatches (max rel %.3e)", mismatch, worst)
	for _, x := range []float32{0, float32(math.Copysign(0, -1)), 88, -88, 88.5, -89,
		-104, 104, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()),
		1e-45, -1e-45, 3.4e38, -3.4e38} {
		got := polyExp32(x)
		want := float32(math.Exp(float64(x)))
		if got != want && !(isNaN32(got) && isNaN32(want)) {
			t.Fatalf("polyExp32(%v) = %v want %v", x, got, want)
		}
	}
}

func isNaN32(v float32) bool { return v != v }

// TestPolyTanhAccuracy 全值域扫点 vs math.Tanh：≤1e-12（实测 9e-15），
// 并钉死衔接点行为：阈值两侧与 math.Tanh 均在容差内，衔接跳变已实测
// （4.7e-15 ≈ 85 ulp@0.4，标量/向量同分支故档位间无差异）。
func TestPolyTanhAccuracy(t *testing.T) {
	worst, at := 0.0, 0.0
	for x := -20.0; x <= 20; x += 0.0002 {
		p := polyTanh64(x)
		m := math.Tanh(x)
		if r := relDiff(p, m); r > worst {
			worst, at = r, x
		}
	}
	if worst > 1e-12 {
		t.Fatalf("polyTanh64 max rel err %v at %v > 1e-12", worst, at)
	}
	t.Logf("polyTanh64: max rel err %.3e at %.6f (实测基准 6.5e-14)", worst, at)
	// 衔接点钉值：阈值两侧、阈值本身、阈值 ±1ulp。
	for _, x := range []float64{tanhTh, math.Nextafter(tanhTh, 0), math.Nextafter(tanhTh, 2), -tanhTh} {
		if r := relDiff(polyTanh64(x), math.Tanh(x)); r > 1e-12 {
			t.Fatalf("tanh seam: polyTanh64(%v)=%v math=%v rel=%v", x, polyTanh64(x), math.Tanh(x), r)
		}
	}
	seam := func() float64 {
		e2 := expPos64(2 * tanhTh)
		return math.Abs(polyTanh64(tanhTh) - (1 - 2/(e2+1)))
	}()
	t.Logf("seam gap at ln3/2: %.3e (~%.0f ulp@0.4)", seam, seam/math.Nextafter(0.4, 1)/0.4*0.4)
}

// TestPolyErf64Accuracy 全值域扫点 vs math.Erf：abs/rel ≤1e-12（钉值容差；
// 实测 1.9e-13，钉值界 5.2 处 erfc 本身），并核对三段衔接与 ±1 钉值。
func TestPolyErf64Accuracy(t *testing.T) {
	worst, at := 0.0, 0.0
	for x := -8.0; x <= 8; x += 0.0002 {
		p := polyErf64(x)
		m := math.Erf(x)
		r := relDiff(p, m)
		if r > worst {
			worst, at = r, x
		}
	}
	// 尾部（|x|>8）：erf 恒 ±1 钉值，比较 abs。
	for x := 8.0; x <= 30; x += 0.001 {
		if a := math.Abs(polyErf64(x) - 1); a > worst {
			worst, at = a, x
		}
		if a := math.Abs(polyErf64(-x) + 1); a > worst {
			worst, at = a, x
		}
	}
	if worst > 1e-12 {
		t.Fatalf("polyErf64 max err %v at %v > 1e-12", worst, at)
	}
	t.Logf("polyErf64: max err %.3e at %.4f (实测基准 1.9e-13 @ 5.2 钉值界)", worst, at)
	// 衔接点钉值：三段边界与 ±1ulp。
	for _, x := range []float64{erfT1, math.Nextafter(erfT1, 0), math.Nextafter(erfT1, 2),
		-erfT1, -math.Nextafter(erfT1, 0), erfTh, math.Nextafter(erfTh, 0), -erfTh} {
		if r := relDiff(polyErf64(x), math.Erf(x)); r > 1e-12 {
			t.Fatalf("erf seam: polyErf64(%v)=%v math=%v rel=%v", x, polyErf64(x), math.Erf(x), r)
		}
	}
}

// TestPolyErf64Semantics 钉死 erf 边界：±Inf→±1、erf(−0)=−0（奇式保号）、
// NaN→NaN、钉值界外恒 ±1。
func TestPolyErf64Semantics(t *testing.T) {
	cases := []struct {
		x, want float64
	}{
		{math.Inf(1), 1}, {math.Inf(-1), -1},
		{math.Copysign(0, -1), math.Copysign(0, -1)},
		{1e300, 1}, {-1e300, -1},
		{math.MaxFloat64, 1}, {-math.MaxFloat64, -1},
	}
	for _, c := range cases {
		if got := polyErf64(c.x); math.Float64bits(got) != math.Float64bits(c.want) {
			t.Fatalf("polyErf64(%v) = %v want %v", c.x, got, c.want)
		}
	}
	if !math.IsNaN(polyErf64(math.NaN())) {
		t.Fatal("polyErf64(NaN) not NaN")
	}
}

// TestPolyLog1pAccuracy 全值域扫点 vs math.Log1p（契约 0 ≤ u ≤ ~2^29）：
// rel ≤5e-13（钉值容差；实测 1.1e-13，fl(1+u) 参数损失主导 @ u≈logTh）。
func TestPolyLog1pAccuracy(t *testing.T) {
	worst, at := 0.0, 0.0
	check := func(u float64) {
		got := polyLog1p64(u)
		want := math.Log1p(u)
		r := relDiff(got, want)
		if r > worst {
			worst, at = r, u
		}
	}
	for u := 1e-3; u <= 60; u += 0.00023 {
		check(u)
	}
	for u := 60.0; u <= 4.9e8; u *= 1.0005 {
		check(u)
	}
	for u := 0.0; u < 1e-3; u += 1e-6 {
		check(u)
	}
	if worst > 5e-13 {
		t.Fatalf("polyLog1p64 max rel err %v at %v > 5e-13", worst, at)
	}
	t.Logf("polyLog1p64: max rel err %.3e at %.6g (实测基准 1.1e-13 @ u≈logTh)", worst, at)
	// 分支衔接：阈值两侧与 ±1ulp。
	for _, u := range []float64{logTh, math.Nextafter(logTh, 0), math.Nextafter(logTh, 1)} {
		if r := relDiff(polyLog1p64(u), math.Log1p(u)); r > 5e-13 {
			t.Fatalf("log1p seam: polyLog1p64(%v)=%v math=%v rel=%v", u, polyLog1p64(u), math.Log1p(u), r)
		}
	}
}

// TestPolyLog1pSemantics 钉死边界：NaN→NaN、log1p(0)=0、大 u 有限。
func TestPolyLog1pSemantics(t *testing.T) {
	if !math.IsNaN(polyLog1p64(math.NaN())) {
		t.Fatal("polyLog1p64(NaN) not NaN")
	}
	if polyLog1p64(0) != 0 {
		t.Fatal("polyLog1p64(0) != 0")
	}
	if math.Float64bits(polyLog1p64(math.Copysign(0, -1))) != math.Float64bits(math.Copysign(0, -1)) {
		t.Fatal("polyLog1p64(-0) != -0")
	}
	if got := polyLog1p64(4.9e8); math.Abs(got-math.Log1p(4.9e8)) > 1e-12*math.Log1p(4.9e8) {
		t.Fatalf("polyLog1p64(4.9e8) = %v want %v", got, math.Log1p(4.9e8))
	}
}

// TestPolyTanhSemantics 钉死 tanh 边界：±1 钉符号、tanh(−0)=−0、NaN、
// subnormal 保号且精确。
func TestPolyTanhSemantics(t *testing.T) {
	cases := []struct {
		x, want float64
	}{
		{math.Inf(1), 1}, {math.Inf(-1), -1},
		{math.Copysign(0, -1), math.Copysign(0, -1)},
		{math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64},
		{-math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64},
		{1e300, 1}, {-1e300, -1},
	}
	for _, c := range cases {
		if got := polyTanh64(c.x); math.Float64bits(got) != math.Float64bits(c.want) {
			t.Fatalf("polyTanh64(%v) = %v want %v", c.x, got, c.want)
		}
	}
	if !math.IsNaN(polyTanh64(math.NaN())) {
		t.Fatal("polyTanh64(NaN) not NaN")
	}
}

// TestSigmoidPoly 语义与精度：tanh 形态 0.5·(tanh(x/2)+1)。
func TestSigmoidPoly(t *testing.T) {
	if SigmoidStable(math.Inf(1)) != 1 || SigmoidStable(math.Inf(-1)) != 0 {
		t.Fatal("sigmoid ±Inf limits wrong")
	}
	if got := SigmoidStable(math.Copysign(0, -1)); got != 0.5 {
		t.Fatalf("sigmoid(-0) = %v want 0.5", got)
	}
	if !math.IsNaN(SigmoidStable(math.NaN())) {
		t.Fatal("sigmoid(NaN) not NaN")
	}
	// tanh 形态的量化阶梯：sigmoid 值 ≲1e-12 时相对误差按 q/val 增长
	// （q=2^-54；实测 [-30,30] 最坏 2.9e-4 @ x≈−29.98，abs 误差 <3e-16）。
	// 主域 [-10,10] 以绝对误差钉值，量化行为记录在 log 里。
	// 容差 3e-15→2e-14（2026-12-19 s=8 Estrin 基线：exp 链 rel 4.1e-14→
	// 1.3e-13，经 tanh 大 |x| 分支传导至 sigmoid 的 abs 误差实测 1.37e-14）。
	worstAbs := 0.0
	for x := -10.0; x <= 10; x += 0.001 {
		got := SigmoidStable(x)
		want := 1 / (1 + math.Exp(-x))
		if a := math.Abs(got - want); a > worstAbs {
			worstAbs = a
		}
	}
	if worstAbs > 2e-14 {
		t.Fatalf("sigmoid max abs err %v > 2e-14 on [-10,10]", worstAbs)
	}
	worst, worstRelAt := 0.0, 0.0
	for x := -30.0; x <= 30; x += 0.001 {
		got := SigmoidStable(x)
		want := 1 / (1 + math.Exp(-x))
		if r := relDiff(got, want); r > worst {
			worst, worstRelAt = r, x
		}
	}
	t.Logf("sigmoid tanh-form: abs ≤%.3e on [-10,10]; rel worst %.3e at %.2f (量化阶梯)", worstAbs, worst, worstRelAt)
	// f32 同式核对（对抗点 1ulp 内）。
	for _, x := range []float32{0, -0, 1, -1, 20, -20, 88, -88, float32(math.Inf(1)), float32(math.NaN())} {
		got := sigmoidK32(x)
		want := float32(0.5 * (math.Tanh(float64(x)*0.5) + 1))
		if math.Abs(float64(got-want)) > 2e-7*max(1, math.Abs(float64(want))) {
			t.Fatalf("sigmoidK32(%v) = %v want %v", x, got, want)
		}
	}
}

// TestTransBuildGolden 跨构建一致性的 golden 位表：默认构建（标量 poly）
// 与 simd 构建（向量内核）对同一对抗矩阵产出的位模式必须与此表逐位一致
// （表由默认构建生成——标量 poly 与构建无关，向量内核与其逐位同构）。
func TestTransBuildGolden(t *testing.T) {
	type entry struct {
		name string
		f    func(float64) float64
		gold []uint64
	}
	goldF64 := []entry{
		{"exp", polyExp64, goldenExp64[:]},
		{"tanh", polyTanh64, goldenTanh64[:]},
		{"sigmoid", SigmoidStable, goldenSigmoid64[:]},
		{"silu", func(x float64) float64 { return x * SigmoidStable(x) }, goldenSilu64[:]},
		{"gelu", geluF64, goldenGelu64[:]},
		{"softplus", softplusF64, goldenSoftplus64[:]},
		{"logsigmoid", logSigmoidF64, goldenLogSigmoid64[:]},
	}
	for _, e := range goldF64 {
		if len(e.gold) != len(advExp) {
			t.Fatalf("%s: golden table has %d entries want %d", e.name, len(e.gold), len(advExp))
		}
		for i, x := range advExp {
			got := math.Float64bits(e.f(x))
			if got != e.gold[i] {
				t.Fatalf("%s[%d](%v): bits %#x want %#x（跨构建一致被破坏）", e.name, i, x, got, e.gold[i])
			}
		}
	}
	// f32 位表（同一矩阵按 f32 解码）。
	goldF32 := []struct {
		name string
		f    func(float32) float32
		gold []uint32
	}{
		{"exp32", polyExp32, goldenExp32[:]},
		{"tanh32", polyTanh32, goldenTanh32[:]},
		{"sigmoid32", sigmoidK32, goldenSigmoid32[:]},
		{"silu32", siluK32, goldenSilu32[:]},
		{"gelu32", geluK32, goldenGelu32[:]},
		{"softplus32", softplusK32, goldenSoftplus32[:]},
		{"logsigmoid32", logSigmoidK32, goldenLogSigmoid32[:]},
	}
	for _, e := range goldF32 {
		for i, xf := range advExp {
			x := float32(xf)
			got := math.Float32bits(e.f(x))
			if got != e.gold[i] {
				t.Fatalf("%s[%d](%v): bits %#x want %#x（跨构建一致被破坏）", e.name, i, x, got, e.gold[i])
			}
		}
	}
}

// golden 位表由默认构建生成（TestDumpGolden 一次性输出，2026-12-18）：
// 标量 poly 与构建无关；simd 构建的向量内核若与标量 lane 序列有任何位级
// 偏离，TestTransBuildGolden 即失败——这就是跨构建一致性的钉值。

// golden 位表由默认构建生成（TestDumpGolden 一次性输出，2026-12-19，
// s=8 Estrin exp 基线 + poly erf gelu；55 点对抗矩阵）：标量 poly 与构建
// 无关；simd 构建的向量内核若与标量 lane 序列有任何位级偏离，
// TestTransBuildGolden 即失败——这就是跨构建一致性的钉值。

// golden 位表由默认构建生成（2026-12-19，s=8 Estrin exp + poly erf gelu
// + poly log1p softplus/logsigmoid；66 点对抗矩阵）：标量 poly 与构建无关；
// simd 构建的向量内核若与标量 lane 序列有任何位级偏离，TestTransBuildGolden
// 即失败——这就是跨构建一致性的钉值。

var goldenExp64 = [...]uint64{
	0x7ff8000000000001, 0x7ff0000000000000, 0x0000000000000000, 0x3ff0000000000000,
	0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000,
	0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000, 0x4005bf0a8b14587f,
	0x3fd78b56362cee0b, 0x3ffa61298e1e0655, 0x3fe368b2fc6f963e, 0x3ffbb67ae8584e3f,
	0x3fe279a74590320f, 0x3ffbb67ae8584e3f, 0x3ffbb67ae8584e3f, 0x40d5829dcf9505da,
	0x3f07cd79b5647c13, 0x41bceb088b68e7f8, 0x3e21b48655f3726e, 0x48f3494a9b171bed,
	0x36ea8c1f14e2af67, 0x5afc05c0a7166b97, 0x24e245639c3a49c5, 0x6d045ba2a9f7e3f4,
	0x12d9265e78d443e2, 0x7f0d945df4f8ec1a, 0x00d14f2b0fb930c3, 0x7fdd422d2be5dd33,
	0x0008bfe55de0230b, 0x7fefffffffffff00, 0x0004000000000020, 0x7ff0000000000000,
	0x0000000000000000, 0x7ff0000000000000, 0x0000000000000000, 0x7ff0000000000000,
	0x0000000000000000, 0x7ff0000000000000, 0x0000000000000000, 0x403415e5bf6fb1a9,
	0x3fa97db0ccceafe0, 0x403415e5bf6fb1a9, 0x403415e5bf6fb1a9, 0x4066a8b63497cc7c,
	0x3f7698897c60071a, 0x4066a8b63497cc7c, 0x4066a8b63497cc7c, 0x40515a1a3e994549,
	0x3f8d81ba3e3e03cd, 0x40988f58a3f5c28c, 0x3f44d8d1c9eaf9bd, 0x3f50624dd2f1aa84,
	0x3f50624dd2f1aa84, 0x3f50624dd2f1a989, 0x41bceb088b68e7f8, 0x41bceb088b68e7f8,
}

var goldenTanh64 = [...]uint64{
	0x7ff8000000000001, 0x3ff0000000000000, 0xbff0000000000000, 0x0000000000000000,
	0x8000000000000000, 0x0000000000000001, 0x8000000000000001, 0x01a56e1fc2f8f35c,
	0x81a56e1fc2f8f35c, 0x3cd203af9ee75618, 0xbcd203af9ee75618, 0x3fe85efab514f34c,
	0xbfe85efab514f34c, 0x3fdd9353d7568afd, 0xbfdd9353d7568afd, 0x3fe0000000000001,
	0xbfe0000000000001, 0x3fe0000000000000, 0x3fdfffffffffffac, 0x3feffffffdc96f35,
	0xbfeffffffdc96f35, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3fefd77d111a0b00,
	0xbfefd77d111a0b00, 0x3fefd77d111a0b00, 0x3fefd77d111a0b00, 0x3fefff805c5d5589,
	0xbfefff805c5d5589, 0x3fefff805c5d5589, 0x3fefff805c5d5589, 0x3feffc998852677d,
	0xbfeffc998852677d, 0x3feffffe4d67a14a, 0xbfeffffe4d67a14a, 0xbfeffffbce425e31,
	0xbfeffffbce425e31, 0xbfeffffbce425e31, 0x3ff0000000000000, 0x3ff0000000000000,
}

var goldenSigmoid64 = [...]uint64{
	0x7ff8000000000001, 0x3ff0000000000000, 0x0000000000000000, 0x3fe0000000000000,
	0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000,
	0x3fe0000000000000, 0x3fe0000000000002, 0x3fdffffffffffffb, 0x3fe764d4f5d5a2bf,
	0x3fd136561454ba82, 0x3fe3eb2fd4d34392, 0x3fd829a0565978dc, 0x3fe4498517a7b356,
	0x3fd76cf5d0b09954, 0x3fe4498517a7b356, 0x3fe4498517a7b356, 0x3fefffa0cb346f88,
	0x3f07cd32e41de000, 0x3feffffffee4b79a, 0x3e21b48658000000, 0x3ff0000000000000,
	0x0000000000000000, 0x3ff0000000000000, 0x0000000000000000, 0x3ff0000000000000,
	0x0000000000000000, 0x3ff0000000000000, 0x0000000000000000, 0x3ff0000000000000,
	0x0000000000000000, 0x3ff0000000000000, 0x0000000000000000, 0x3ff0000000000000,
	0x0000000000000000, 0x3ff0000000000000, 0x0000000000000000, 0x3ff0000000000000,
	0x0000000000000000, 0x3ff0000000000000, 0x0000000000000000, 0x3fee7b7cbc36fac8,
	0x3fa848343c905388, 0x3fee7b7cbc36fac8, 0x3fee7b7cbc36fac8, 0x3fefd30e65b4d331,
	0x3f7678cd25966780, 0x3fefd30e65b4d331, 0x3fefd30e65b4d331, 0x3fef8ba63b2cbbf4,
	0x3f8d167134d10300, 0x3feffacaa4b65c26, 0x3f44d56d268f6800, 0x3f505e1d27a3ef00,
	0x3f505e1d27a3ef00, 0x3f505e1d27a3ee00, 0x3feffffffee4b79a, 0x3feffffffee4b79a,
}

var goldenSilu64 = [...]uint64{
	0x7ff8000000000001, 0x7ff0000000000000, 0xfff8000000000000, 0x0000000000000000,
	0x8000000000000000, 0x0000000000000000, 0x8000000000000000, 0x01956e1fc2f8f359,
	0x81956e1fc2f8f359, 0x3cc203af9ee75618, 0xbcc203af9ee75613, 0x3fe764d4f5d5a2bf,
	0xbfd136561454ba82, 0x3fd3eb2fd4d34392, 0xbfc829a0565978dc, 0x3fd649aa2eb1f2df,
	0xbfc9bc558d50266e, 0x3fd649aa2eb1f2de, 0x3fd649aa2eb1f2e0, 0x4023ffc47f00c5b5,
	0xbf3dc07f9d255800, 0x4033ffffff4ef2c0, 0xbe6621a7ee000000, 0x4059000000000000,
	0x8000000000000000, 0x4072c00000000000, 0x8000000000000000, 0x407f400000000000,
	0x8000000000000000, 0x4085e00000000000, 0x8000000000000000, 0x4086280000000000,
	0x8000000000000000, 0x40862e42fefa39ef, 0x8000000000000000, 0x4087480000000000,
	0x8000000000000000, 0x40874910d52d3051, 0x8000000000000000, 0x4087500000000000,
	0x8000000000000000, 0x7fefffffffffffff, 0x8000000000000000, 0x4006dc9d8d293c16,
	0xbfc236272d6c3ea6, 0x4006dc9d8d293c15, 0x4006dc9d8d293c15, 0x4014af9628825613,
	0xbf9d36a44a76b9c0, 0x4014af9628825612, 0x4014af9628825612, 0x4010b8181a3e1bf0,
	0xbfaed53a8f06832f, 0x401d6bd926e5360f, 0xbf732ac0941d88a4, 0xbf7c44120116403a,
	0xbf7c441201164039, 0xbf7c441201163e81, 0x4033ffffff4ef2c0, 0x4033ffffff4ef2c1,
}

var goldenGelu64 = [...]uint64{
	0x7ff8000000000001, 0x7ff0000000000000, 0xfff8000000000000, 0x0000000000000000,
	0x8000000000000000, 0x0000000000000000, 0x8000000000000000, 0x01956e1fc2f8f359,
	0x81956e1fc2f8f359, 0x3cc203af9ee7561b, 0xbcc203af9ee75612, 0x3feaec4bd120d384,
	0xbfc44ed0bb7cb1ee, 0x3fd62075e232ac78, 0xbfc3bf143b9aa70f, 0x3fd8e94d3b94a0b5,
	0xbfc47d0f738acac2, 0x3fd8e94d3b94a0b2, 0x3fd8e94d3b94a0b6, 0x4024000000000000,
	0x8000000000000000, 0x4034000000000000, 0x8000000000000000, 0x4059000000000000,
	0x8000000000000000, 0x4072c00000000000, 0x8000000000000000, 0x407f400000000000,
	0x8000000000000000, 0x4085e00000000000, 0x8000000000000000, 0x4086280000000000,
	0x8000000000000000, 0x40862e42fefa39ef, 0x8000000000000000, 0x4087480000000000,
	0x8000000000000000, 0x40874910d52d3051, 0x8000000000000000, 0x4087500000000000,
	0x8000000000000000, 0x7fefffffffffffff, 0x8000000000000000, 0x4007f7b4cb426dd9,
	0xbf7096697b244e80, 0x4007f7b4cb426dd7, 0x4007f7b4cb426dd7, 0x4014ccccaa070c41,
	0xbea162e0465ccccd, 0x4014ccccaa070c40, 0x4014ccccaa070c40, 0x4010f5b6235388c3,
	0xbf08d81140650f5d, 0x401d70a3d70a3d71, 0x8000000000000000, 0xbdb2b2dbc957809f,
	0xbdb2b2dbc957809e, 0xbdb2b2dbc95780a0, 0x4034000000000000, 0x4034000000000001,
}

var goldenSoftplus64 = [...]uint64{
	0x7ff8000000000001, 0x7ff0000000000000, 0x0000000000000000, 0x3fe62e42fefa39ef,
	0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef,
	0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef, 0x3ff5031eafefb0de,
	0x3fd40c7abfbec048, 0x3fef2ba37edadffc, 0x3fde5746fdb5c0a5, 0x3ff014b1f88a912a,
	0x3fdd2af2ecd03aef, 0x3ff014b1f88a912a, 0x3ff014b1f88a912a, 0x40240005f3559333,
	0x3f07cd564c9e0c91, 0x403400000008da43, 0x3e21b48655a51425, 0x4059000000000000,
	0x36ea8c1f14e2af67, 0x4072c00000000000, 0x24e245639c3a49c5, 0x407f400000000000,
	0x12d9265e78d443e2, 0x4085e00000000000, 0x00d14f2b0fb930c3, 0x4086280000000000,
	0x0008bfe55de0230b, 0x40862e42fefa39ef, 0x0004000000000020, 0x4087480000000000,
	0x0000000000000000, 0x40874910d52d3051, 0x0000000000000000, 0x4087500000000000,
	0x0000000000000000, 0x7fefffffffffffff, 0x0000000000000000, 0x40086381c3f0119a,
	0x3fa8e070fc04563a, 0x40086381c3f0119a, 0x40086381c3f0119a, 0x4014d26ef5c44bec,
	0x3f7688a3ddfc2b01, 0x4014d26ef5c44bec, 0x4014d26ef5c44bec, 0x40110468797b827a,
	0x3f8d4bd43eb29434, 0x401d714a900542e8, 0x3f44d71f60aaf59c, 0x3f5060354f8c40c4,
	0x3f5060354f8c40c4, 0x3f5060354f8c3e4c, 0x403400000008da43, 0x4034000000000001,
}

var goldenLogSigmoid64 = [...]uint64{
	0xfff8000000000001, 0x8000000000000000, 0xfff0000000000000, 0xbfe62e42fefa39ef,
	0xbfe62e42fefa39ef, 0xbfe62e42fefa39ef, 0xbfe62e42fefa39ef, 0xbfe62e42fefa39ef,
	0xbfe62e42fefa39ef, 0xbfe62e42fefa39ef, 0xbfe62e42fefa39f8, 0xbfd40c7abfbec048,
	0xbff5031eafefb012, 0xbfde5746fdb5c0a5, 0xbfef2ba37edae052, 0xbfdd2af2ecd03aef,
	0xbff014b1f88a9041, 0xbfdd2af2ecd03aef, 0xbfdd2af2ecd03aef, 0xbf07cd564c9e0c91,
	0xc0240005f3559328, 0xbe21b48655a51425, 0xc03400000008da43, 0xb6ea8c1f14e2af67,
	0xc059000000000000, 0xa4e245639c3a49c5, 0xc072c00000000000, 0x92d9265e78d443e2,
	0xc07f400000000000, 0x80d14f2b0fb930c3, 0xc085e00000000000, 0x8008bfe55de0230b,
	0xc086280000000000, 0x8004000000000020, 0xc0862e42fefa39ef, 0x8000000000000000,
	0xc087480000000000, 0x8000000000000000, 0xc0874910d52d3051, 0x8000000000000000,
	0xc087500000000000, 0x8000000000000000, 0xffefffffffffffff, 0xbfa8e070fc04563a,
	0xc0086381c3f01159, 0xbfa8e070fc04563a, 0xbfa8e070fc04563a, 0xbf7688a3ddfc2b01,
	0xc014d26ef5c44bd8, 0xbf7688a3ddfc2b01, 0xbf7688a3ddfc2b01, 0xbf8d4bd43eb29434,
	0xc0110468797b8240, 0xbf44d71f60aaf59c, 0xc01d714a900542c9, 0xc01ba2909ce4f864,
	0xc01ba2909ce4f863, 0xc01ba2909ce4f865, 0xbe21b48655a51425, 0xbe21b48655a51425,
}

var goldenExp32 = [...]uint32{
	0x7fc00000, 0x7f800000, 0x00000000, 0x3f800000, 0x3f800000, 0x3f800000,
	0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x402df854,
	0x3ebc5ab2, 0x3fd3094c, 0x3f1b4598, 0x3fddb3d7, 0x3f13cd3a, 0x3fddb3d7,
	0x3fddb3d7, 0x46ac14ee, 0x383e6bce, 0x4de75844, 0x310da433, 0x7f800000,
	0x0000001b, 0x7f800000, 0x00000000, 0x7f800000, 0x00000000, 0x7f800000,
	0x00000000, 0x7f800000, 0x00000000, 0x7f800000, 0x00000000, 0x7f800000,
	0x00000000, 0x7f800000, 0x00000000, 0x7f800000, 0x00000000, 0x7f800000,
	0x00000000, 0x41a0af2e, 0x3d4bed86, 0x41a0af2e, 0x41a0af2e, 0x433545af,
	0x3bb4c44e, 0x433545af, 0x433545af, 0x428ad0d0, 0x3c6c0dd5, 0x44c47ac7,
	0x3a26c68d, 0x3a83126e, 0x3a83126e, 0x3a83126e, 0x4de75844, 0x4de75844,
}

var goldenTanh32 = [...]uint32{
	0x7fc00000, 0x3f800000, 0xbf800000, 0x00000000, 0x80000000, 0x00000000,
	0x80000000, 0x00000000, 0x80000000, 0x26901d7d, 0xa6901d7d, 0x3f42f7d6,
	0xbf42f7d6, 0x3eec9a9f, 0xbeec9a9f, 0x3f000000, 0xbf000000, 0x3f000000,
	0x3f000000, 0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000,
	0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000,
	0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000,
	0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000,
	0xbf800000, 0x3f7ebbe9, 0xbf7ebbe9, 0x3f7ebbe9, 0x3f7ebbe9, 0x3f7ffc03,
	0xbf7ffc03, 0x3f7ffc03, 0x3f7ffc03, 0x3f7fe4cc, 0xbf7fe4cc, 0x3f7ffff2,
	0xbf7ffff2, 0xbf7fffde, 0xbf7fffde, 0xbf7fffde, 0x3f800000, 0x3f800000,
}

var goldenSigmoid32 = [...]uint32{
	0x7fc00000, 0x3f800000, 0x00000000, 0x3f000000, 0x3f000000, 0x3f000000,
	0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000, 0x3f3b26a8,
	0x3e89b2b1, 0x3f1f597f, 0x3ec14d03, 0x3f224c29, 0x3ebb67ae, 0x3f224c29,
	0x3f224c29, 0x3f7ffd06, 0x383e6997, 0x3f800000, 0x310da433, 0x3f800000,
	0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000,
	0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000,
	0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000,
	0x00000000, 0x3f73dbe6, 0x3d4241a2, 0x3f73dbe6, 0x3f73dbe6, 0x3f7e9873,
	0x3bb3c66b, 0x3f7e9873, 0x3f7e9873, 0x3f7c5d32, 0x3c68b38d, 0x3f7fd655,
	0x3a26ab68, 0x3a82f0e8, 0x3a82f0e8, 0x3a82f0e8, 0x3f800000, 0x3f800000,
}

var goldenSilu32 = [...]uint32{
	0x7fc00000, 0x7f800000, 0xffc00000, 0x00000000, 0x80000000, 0x00000000,
	0x80000000, 0x00000000, 0x80000000, 0x26101d7d, 0xa6101d7d, 0x3f3b26a8,
	0xbe89b2b1, 0x3e9f597f, 0xbe414d03, 0x3eb24d52, 0xbe4de2ad, 0x3eb24d52,
	0x3eb24d52, 0x411ffe24, 0xb9ee03fd, 0x41a00000, 0xb3310d3f, 0x42c80000,
	0x80000000, 0x43960000, 0x80000000, 0x43fa0000, 0x80000000, 0x442f0000,
	0x80000000, 0x44314000, 0x80000000, 0x44317218, 0x80000000, 0x443a4000,
	0x80000000, 0x443a4887, 0x80000000, 0x443a8000, 0x80000000, 0x7f800000,
	0xffc00000, 0x4036e4ec, 0xbe11b139, 0x4036e4ec, 0x4036e4ec, 0x40a57cb1,
	0xbce9b525, 0x40a57cb1, 0x40a57cb1, 0x4085c0c0, 0xbd76a9d7, 0x40eb5ec9,
	0xbb995603, 0xbbe2208f, 0xbbe2208f, 0xbbe2208f, 0x41a00000, 0x41a00000,
}

var goldenGelu32 = [...]uint32{
	0x7fc00000, 0x7f800000, 0xffc00000, 0x00000000, 0x80000000, 0x00000000,
	0x80000000, 0x00000000, 0x80000000, 0x26101d7d, 0xa6101d7d, 0x3f57625f,
	0xbe227686, 0x3eb103af, 0xbe1df8a2, 0x3ec74a6a, 0xbe23e87c, 0x3ec74a6a,
	0x3ec74a6a, 0x41200000, 0x80000000, 0x41a00000, 0x80000000, 0x42c80000,
	0x80000000, 0x43960000, 0x80000000, 0x43fa0000, 0x80000000, 0x442f0000,
	0x80000000, 0x44314000, 0x80000000, 0x44317218, 0x80000000, 0x443a4000,
	0x80000000, 0x443a4887, 0x80000000, 0x443a8000, 0x80000000, 0x7f800000,
	0xffc00000, 0x403fbda6, 0xbb84b34c, 0x403fbda6, 0x403fbda6, 0x40a66665,
	0xb50b170b, 0x40a66665, 0x40a66665, 0x4087adb1, 0xb846c097, 0x40eb851f,
	0x80000000, 0xad9596de, 0xad9596de, 0xad9596de, 0x41a00000, 0x41a00000,
}

var goldenSoftplus32 = [...]uint32{
	0x7fc00000, 0x7f800000, 0x00000000, 0x3f317218, 0x3f317218, 0x3f317218,
	0x3f317218, 0x3f317218, 0x3f317218, 0x3f317218, 0x3f317218, 0x3fa818f5,
	0x3ea063d6, 0x3f795d1c, 0x3ef2ba38, 0x3f80a590, 0x3ee95797, 0x3f80a590,
	0x3f80a590, 0x41200030, 0x383e6ab2, 0x41a00000, 0x310da433, 0x42c80000,
	0x0000001b, 0x43960000, 0x00000000, 0x43fa0000, 0x00000000, 0x442f0000,
	0x00000000, 0x44314000, 0x00000000, 0x44317218, 0x00000000, 0x443a4000,
	0x00000000, 0x443a4887, 0x00000000, 0x443a8000, 0x00000000, 0x7f800000,
	0x00000000, 0x40431c0e, 0x3d470388, 0x40431c0e, 0x40431c0e, 0x40a69377,
	0x3bb44521, 0x40a69377, 0x40a69377, 0x40882343, 0x3c6a5ea5, 0x40eb8a55,
	0x3a26b8fa, 0x3a8301aa, 0x3a8301aa, 0x3a8301aa, 0x41a00000, 0x41a00000,
}

var goldenLogSigmoid32 = [...]uint32{
	0xffc00000, 0x80000000, 0xff800000, 0xbf317218, 0xbf317218, 0xbf317218,
	0xbf317218, 0xbf317218, 0xbf317218, 0xbf317218, 0xbf317218, 0xbea063d6,
	0xbfa818f5, 0xbef2ba38, 0xbf795d1c, 0xbee95797, 0xbf80a590, 0xbee95797,
	0xbee95797, 0xb83e6ab2, 0xc1200030, 0xb10da433, 0xc1a00000, 0x8000001b,
	0xc2c80000, 0x80000000, 0xc3960000, 0x80000000, 0xc3fa0000, 0x80000000,
	0xc42f0000, 0x80000000, 0xc4314000, 0x80000000, 0xc4317218, 0x80000000,
	0xc43a4000, 0x80000000, 0xc43a4887, 0x80000000, 0xc43a8000, 0x80000000,
	0xff800000, 0xbd470388, 0xc0431c0e, 0xbd470388, 0xbd470388, 0xbbb44521,
	0xc0a69377, 0xbbb44521, 0xbbb44521, 0xbc6a5ea5, 0xc0882343, 0xba26b8fa,
	0xc0eb8a55, 0xc0dd1485, 0xc0dd1485, 0xc0dd1485, 0xb10da433, 0xb10da433,
}
