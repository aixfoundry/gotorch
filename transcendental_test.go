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

// advExp 是 exp/tanh/sigmoid/silu 的对抗输入矩阵（常规+边界）。
var advExp = []float64{
	math.NaN(), math.Inf(1), math.Inf(-1), 0, math.Copysign(0, -1),
	math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
	1e-300, -1e-300, 1e-15, -1e-15, 1, -1, 0.5, -0.5,
	tanhTh, -tanhTh, math.Nextafter(tanhTh, 0), math.Nextafter(tanhTh, 2),
	10, -10, 20, -20, 100, -100, 300, -300, 500, -500,
	700, -700, 709, -709, 709.782712893384, -709.782712893384,
	745, -745, 745.1332191019411, -745.1332191019411, 746, -746,
	math.MaxFloat64, -math.MaxFloat64,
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
	t.Logf("polyExp64: %d normal pts, max rel err %.3e at %.3f (实测基准 4.1e-14)", n, worst, at)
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
	t.Logf("polyTanh64: max rel err %.3e at %.6f (实测基准 9.0e-15)", worst, at)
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
	worstAbs := 0.0
	for x := -10.0; x <= 10; x += 0.001 {
		got := SigmoidStable(x)
		want := 1 / (1 + math.Exp(-x))
		if a := math.Abs(got - want); a > worstAbs {
			worstAbs = a
		}
	}
	if worstAbs > 3e-15 {
		t.Fatalf("sigmoid max abs err %v > 3e-15 on [-10,10]", worstAbs)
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

var goldenExp64 = [...]uint64{
	0x7ff8000000000001, 0x7ff0000000000000, 0x0000000000000000, 0x3ff0000000000000,
	0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000,
	0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000, 0x4005bf0a8b14574e,
	0x3fd78b56362cef55, 0x3ffa61298e1e06ba, 0x3fe368b2fc6f95f4, 0x3ffbb67ae8584ce1,
	0x3fe279a7459032f8, 0x3ffbb67ae8584ce1, 0x3ffbb67ae8584ce1, 0x40d5829dcf95055b,
	0x3f07cd79b5647ca0, 0x41bceb088b68e83b, 0x3e21b48655f37245, 0x48f3494a9b171bed,
	0x36ea8c1f14e2af67, 0x5afc05c0a7166ad6, 0x24e245639c3a4a43, 0x6d045ba2a9f7e434,
	0x12d9265e78d44393, 0x7f0d945df4f8ec1a, 0x00d14f2b0fb930c3, 0x7fdd422d2be5dcc7,
	0x0008bfe55de0232b, 0x7fefffffffffffc0, 0x0004000000000008, 0x7ff0000000000000,
	0x0000000000000000, 0x7ff0000000000000, 0x0000000000000000, 0x7ff0000000000000,
	0x0000000000000000, 0x7ff0000000000000, 0x0000000000000000,
}

var goldenTanh64 = [...]uint64{
	0x7ff8000000000001, 0x3ff0000000000000, 0xbff0000000000000, 0x0000000000000000,
	0x8000000000000000, 0x0000000000000001, 0x8000000000000001, 0x01a56e1fc2f8f35c,
	0x81a56e1fc2f8f35c, 0x3cd203af9ee75618, 0xbcd203af9ee75618, 0x3fe85efab514f39b,
	0xbfe85efab514f39b, 0x3fdd9353d7568afd, 0xbfdd9353d7568afd, 0x3fe0000000000001,
	0xbfe0000000000001, 0x3fe0000000000000, 0x3fe0000000000006, 0x3feffffffdc96f35,
	0xbfeffffffdc96f35, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
	0xbff0000000000000, 0x3ff0000000000000, 0xbff0000000000000,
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
	0x0000000000000000, 0x3ff0000000000000, 0x0000000000000000,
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
	0x8000000000000000, 0x7fefffffffffffff, 0x8000000000000000,
}

var goldenExp32 = [...]uint32{
	0x7fc00000, 0x7f800000, 0x00000000, 0x3f800000, 0x3f800000, 0x3f800000,
	0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x402df854,
	0x3ebc5ab2, 0x3fd3094c, 0x3f1b4598, 0x3fddb3d7, 0x3f13cd3a, 0x3fddb3d7,
	0x3fddb3d7, 0x46ac14ee, 0x383e6bce, 0x4de75844, 0x310da433, 0x7f800000,
	0x0000001b, 0x7f800000, 0x00000000, 0x7f800000, 0x00000000, 0x7f800000,
	0x00000000, 0x7f800000, 0x00000000, 0x7f800000, 0x00000000, 0x7f800000,
	0x00000000, 0x7f800000, 0x00000000, 0x7f800000, 0x00000000, 0x7f800000,
	0x00000000,
}

var goldenTanh32 = [...]uint32{
	0x7fc00000, 0x3f800000, 0xbf800000, 0x00000000, 0x80000000, 0x00000000,
	0x80000000, 0x00000000, 0x80000000, 0x26901d7d, 0xa6901d7d, 0x3f42f7d6,
	0xbf42f7d6, 0x3eec9a9f, 0xbeec9a9f, 0x3f000000, 0xbf000000, 0x3f000000,
	0x3f000000, 0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000,
	0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000,
	0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000,
	0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000,
	0xbf800000,
}

var goldenSigmoid32 = [...]uint32{
	0x7fc00000, 0x3f800000, 0x00000000, 0x3f000000, 0x3f000000, 0x3f000000,
	0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000, 0x3f3b26a8,
	0x3e89b2b1, 0x3f1f597f, 0x3ec14d03, 0x3f224c29, 0x3ebb67ae, 0x3f224c29,
	0x3f224c29, 0x3f7ffd06, 0x383e6997, 0x3f800000, 0x310da433, 0x3f800000,
	0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000,
	0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000,
	0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000,
	0x00000000,
}

var goldenSilu32 = [...]uint32{
	0x7fc00000, 0x7f800000, 0xffc00000, 0x00000000, 0x80000000, 0x00000000,
	0x80000000, 0x00000000, 0x80000000, 0x26101d7d, 0xa6101d7d, 0x3f3b26a8,
	0xbe89b2b1, 0x3e9f597f, 0xbe414d03, 0x3eb24d52, 0xbe4de2ad, 0x3eb24d52,
	0x3eb24d52, 0x411ffe24, 0xb9ee03fd, 0x41a00000, 0xb3310d3f, 0x42c80000,
	0x80000000, 0x43960000, 0x80000000, 0x43fa0000, 0x80000000, 0x442f0000,
	0x80000000, 0x44314000, 0x80000000, 0x44317218, 0x80000000, 0x443a4000,
	0x80000000, 0x443a4887, 0x80000000, 0x443a8000, 0x80000000, 0x7f800000,
	0xffc00000,
}
