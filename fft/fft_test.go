package fft

import (
	gotorch "github.com/aixfoundry/gotorch"
	"math"
	"testing"
)

// fft_test.go：FFT 族测试。钉值全部来自真 PyTorch 2.12.1（wrapper
// /home/pana/.local/share/gotorch-pylibs/gotorch-py3，torch.float64，
// 生成脚本 /tmp/opencode/gen_fft_pins.py，种子 20261209）。
// 复数以 [re, im] 对表示；实张量以 []float64 表示。

// cpxPin 是 [re, im] 对的切片。
type cpxPin = [][2]float64

// fftT 构造复数测试张量。
func fftT(t *testing.T, p cpxPin, size ...int) *gotorch.Tensor[complex128] {
	t.Helper()
	data := make([]complex128, len(p))
	for i, v := range p {
		data[i] = complex(v[0], v[1])
	}
	tt, err := gotorch.New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// realT 构造实数测试张量。
func realT(t *testing.T, data []float64, size ...int) *gotorch.Tensor[float64] {
	t.Helper()
	tt, err := gotorch.New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// checkCpx 逐元素比较复数张量与钉值。
func checkCpx(t *testing.T, name string, got *gotorch.Tensor[complex128], want cpxPin, tol float64) {
	t.Helper()
	if got.Numel() != len(want) {
		t.Fatalf("%s: numel %d, want %d", name, got.Numel(), len(want))
	}
	for i := range got.Impl.Numel {
		g := got.Impl.Data[i]
		if math.Abs(real(g)-want[i][0]) > tol || math.Abs(imag(g)-want[i][1]) > tol {
			t.Fatalf("%s[%d] = (%v,%v), want (%v,%v)", name, i, real(g), imag(g), want[i][0], want[i][1])
		}
	}
}

// checkReal 逐元素比较实张量与钉值。
func checkReal(t *testing.T, name string, got *gotorch.Tensor[float64], want []float64, tol float64) {
	t.Helper()
	if got.Numel() != len(want) {
		t.Fatalf("%s: numel %d, want %d", name, got.Numel(), len(want))
	}
	for i, w := range want {
		if math.Abs(got.Impl.Data[i]-w) > tol {
			t.Fatalf("%s[%d] = %v, want %v", name, i, got.Impl.Data[i], w)
		}
	}
}

// TestFftForwardPins: fft/ifft 1-D 钉值（2 幂 + 非 2 幂 + norm 三种）。
func TestFftForwardPins(t *testing.T) {
	x7 := realT(t, []float64{0.7538750073877215, -1.2041570760174727, 1.9812053818304713, 1.128972617158384, 0.15026687049370777, -0.7138718440278867, -1.0249139619595085}, 7)
	x8 := realT(t, []float64{0.2326659952131284, -0.08295309591708765, -1.4620311306071747, 1.0793735325429616, -0.3241620983324427, 0.6235282261239139, -0.41200985298098064, 1.1348698399762884}, 8)

	f7, err := Fft[float64, complex128](x7, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "fft7", f7, cpxPin{
		{1.0713769948654166, 0.0}, {-2.070491247841555, -2.9120126122474574},
		{0.9056546884906389, 2.109282263742324}, {3.267710587775233, 1.2306993451610642},
		{3.267710587775233, -1.2306993451610642}, {0.9056546884906389, -2.109282263742324},
		{-2.070491247841555, 2.9120126122474574},
	}, 1e-9)

	f8, err := Fft[float64, complex128](x8, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "fft8", f8, cpxPin{
		{0.7892814160186066, 0.0}, {0.09651217526566047, 1.5888208265399424},
		{1.782544880468841, 1.6736682423124236}, {1.0171440118254815, -0.511221728712446},
		{-4.720355589433545, 0.0}, {1.0171440118254815, 0.511221728712446},
		{1.782544880468841, -1.6736682423124236}, {0.09651217526566047, -1.5888208265399424},
	}, 1e-9)

	fo, err := Fft[float64, complex128](x8, -1, "ortho")
	if err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "fft8 ortho", fo, cpxPin{
		{0.2790531207656386, 0.0}, {0.03412220679870657, 0.5617329902684042},
		{0.6302247863744406, 0.5917310817978422}, {0.3596147141025439, -0.18074417553124006},
		{-1.668897723450141, 0.0}, {0.3596147141025439, 0.18074417553124006},
		{0.6302247863744406, -0.5917310817978422}, {0.03412220679870657, -0.5617329902684042},
	}, 1e-9)

	ff, err := Fft[float64, complex128](x8, -1, "forward")
	if err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "fft8 forward", ff, cpxPin{
		{0.09866017700232582, 0.0}, {0.012064021908207559, 0.1986026033174928},
		{0.22281811005860513, 0.20920853028905295}, {0.1271430014781852, -0.06390271608905575},
		{-0.5900444486791931, 0.0}, {0.1271430014781852, 0.06390271608905575},
		{0.22281811005860513, -0.20920853028905295}, {0.012064021908207559, -0.1986026033174928},
	}, 1e-9)

	// ifft 钉值（backward norm = forward × n）。
	i8, err := Ifft[float64, complex128](x8, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "ifft8", i8, cpxPin{
		{0.09866017700232582, 0.0}, {0.012064021908207559, -0.1986026033174928},
		{0.22281811005860513, -0.20920853028905295}, {0.1271430014781852, 0.06390271608905575},
		{-0.5900444486791931, 0.0}, {0.1271430014781852, -0.06390271608905575},
		{0.22281811005860513, 0.20920853028905295}, {0.012064021908207559, 0.1986026033174928},
	}, 1e-9)
}

// TestFftComplexRoundtrip: 复数输入 fft/ifft 双向 + norm 三种全还原。
func TestFftComplexRoundtrip(t *testing.T) {
	pins := cpxPin{
		{0.45396799562211454, 0.5172199679573548}, {0.537620107144611, 0.4925413516753062},
		{-0.802940200190074, -1.4223259691256087}, {-0.04104000199952832, -0.49552366280537524},
		{0.3562751440629254, 0.4105176725942568},
	}
	// torch pin: fft(z5) 非 2 幂 5 点。
	z := fftT(t, pins, 5)
	fz, err := Fft[complex128, complex128](z, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "fft z5", fz, cpxPin{
		{0.5038830446400486, -0.497570639704066}, {0.9462395729585484, 2.6232178896471856},
		{0.3996410024574103, -1.6372203016554168}, {-1.4596663608342828, 0.025183784609833393},
		{1.8797427188888483, 2.072489106889237},
	}, 1e-9)
	iz, err := Ifft[complex128, complex128](fz, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "ifft roundtrip", iz, pins, 1e-12)

	zo, err := Fft[complex128, complex128](z, -1, "ortho")
	if err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "fft z5 ortho", zo, cpxPin{
		{0.22534334810494194, -0.22252035479726948}, {0.42317120162713723, 1.1731387042089296},
		{0.17872488961818594, -0.7321871777288447}, {-0.6527826414590386, 0.011262530863660147},
		{0.8406464999291485, 0.9268453051264327},
	}, 1e-9)
	// ortho 双向还原。
	back, err := Ifft[complex128, complex128](zo, -1, "ortho")
	if err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "ortho roundtrip", back, pins, 1e-12)
	// forward norm 双向还原。
	zf, _ := Fft[complex128, complex128](z, -1, "forward")
	bf, _ := Ifft[complex128, complex128](zf, -1, "forward")
	checkCpx(t, "forward roundtrip", bf, pins, 1e-12)
}

// TestRfftFamilyPins: rfft/irfft/hfft/ihfft 前向钉值。
func TestRfftFamilyPins(t *testing.T) {
	x8 := realT(t, []float64{0.2326659952131284, -0.08295309591708765, -1.4620311306071747, 1.0793735325429616, -0.3241620983324427, 0.6235282261239139, -0.41200985298098064, 1.1348698399762884}, 8)
	x7 := realT(t, []float64{0.7538750073877215, -1.2041570760174727, 1.9812053818304713, 1.128972617158384, 0.15026687049370777, -0.7138718440278867, -1.0249139619595085}, 7)

	r8, err := Rfft[float64, complex128](x8, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if !eqShapeFFT(r8.Shape(), 5) {
		t.Fatalf("rfft8 shape %v", r8.Shape())
	}
	checkCpx(t, "rfft8", r8, cpxPin{
		{0.7892814160186066, 0.0}, {0.09651217526566047, 1.5888208265399424},
		{1.782544880468841, 1.6736682423124236}, {1.0171440118254815, -0.511221728712446},
		{-4.720355589433545, 0.0},
	}, 1e-9)

	r7, _ := Rfft[float64, complex128](x7, -1, "ortho")
	checkCpx(t, "rfft7 ortho", r7, cpxPin{
		{0.4049424412585167, 0.0}, {-0.7825721333606506, -1.1006373123843334},
		{0.34230529706370016, 0.7972337592430772}, {1.235078510255138, 0.46516062942660263},
	}, 1e-9)

	// irfft(rfft(x)) = x（backward norm）。
	ir, err := Irfft[complex128, float64](r8, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	checkReal(t, "irfft roundtrip", ir, []float64{
		0.23266599521312842, -0.08295309591708777, -1.4620311306071747, 1.0793735325429614,
		-0.3241620983324425, 0.623528226123914, -0.4120098529809806, 1.1348698399762884,
	}, 1e-9)

	// irfft forward norm pin（值 = backward × n）。
	irf, _ := Irfft[complex128, float64](r8, -1, "forward")
	checkReal(t, "irfft forward", irf, []float64{
		1.8613279617050273, -0.6636247673367022, -11.696249044857398, 8.634988260343691,
		-2.59329678665954, 4.988225808991312, -3.2960788238478447, 9.078958719810307,
	}, 1e-9)

	// hfft pin（注意 hfft ≠ irfft，顺序翻转的实重建）。
	hp, _ := Hfft[complex128, float64](r8, -1, "")
	checkReal(t, "hfft(rfft8)", hp, []float64{
		1.8613279617050273, 9.078958719810307, -3.2960788238478447, 4.988225808991312,
		-2.59329678665954, 8.634988260343691, -11.696249044857398, -0.6636247673367022,
	}, 1e-9)

	// hfft ortho(ihfft ortho) = x。
	ih, _ := IHfft[float64, complex128](x8, -1, "ortho")
	ho, _ := Hfft[complex128, float64](ih, -1, "ortho")
	checkReal(t, "hfft ortho roundtrip", ho, []float64{
		0.23266599521312845, -0.08295309591708769, -1.4620311306071745, 1.0793735325429612,
		-0.3241620983324425, 0.6235282261239137, -0.41200985298098036, 1.134869839976288,
	}, 1e-9)

	// ihfft 钉值。
	ihb, _ := IHfft[float64, complex128](x8, -1, "")
	checkCpx(t, "ihfft8", ihb, cpxPin{
		{0.09866017700232582, 0.0}, {0.012064021908207559, -0.1986026033174928},
		{0.22281811005860513, -0.20920853028905295}, {0.1271430014781852, 0.06390271608905575},
		{-0.5900444486791931, 0.0},
	}, 1e-9)
}

// TestFftNDPins: fft2/ifft2/rfft2/irfft2/fftn/ifftn/rfftn/irfftn 钉值。
func TestFftNDPins(t *testing.T) {
	x35 := realT(t, []float64{
		0.8112922812497151, -1.1360238016265902, 0.8912217206568815, -0.4360166930707494, 0.15838497118530157,
		0.5672863077660709, 0.18594250499265463, 1.9705204505959797, 0.9553334304668496, 1.0215418314953026,
		-0.3231455987706055, 1.1065393482588102, -1.4154021431972188, 1.7349058256975323, -0.7720641681152325,
	}, 3, 5)
	f2, err := Fft2[float64, complex128](x35, nil, "")
	if err != nil {
		t.Fatal(err)
	}
	if f2.Numel() != 15 {
		t.Fatalf("fft2 numel %d", f2.Numel())
	}
	// torch fft2_35 钉值 [re,im] 扁平 [3][5]（gen 脚本输出）。
	flat := [][2]float64{
		{5.320316267584702, 0.0}, {-1.7640003524326557, 0.713961406512013},
		{1.7424246942532555, -0.6205700431377634}, {1.7424246942532555, 0.6205700431377634},
		{-1.7640003524326557, -0.713961406512013},
		{-2.226870416200513, -3.78435024164538}, {1.2085078621230285, 1.1407232650310122},
		{6.555608974986249, 2.487971337727532}, {-3.069379272579715, -4.201938092859436},
		{0.9782424854308619, 0.5019104747414092},
		{-2.226870416200513, 3.78435024164538}, {0.9782424854308619, -0.5019104747414092},
		{-3.069379272579715, 4.201938092859437}, {6.555608974986249, -2.487971337727532},
		{1.2085078621230285, -1.1407232650310122},
	}
	checkCpx(t, "fft2", f2, flat, 1e-9)

	// ifft2 ortho 钉值。
	if2, err := Ifft2[float64, complex128](x35, nil, "ortho")
	if err != nil {
		t.Fatal(err)
	}
	w00, _ := if2.Index(0, 0)
	if math.Abs(real(w00)-1.3736997533941302) > 1e-9 || math.Abs(imag(w00)) > 1e-9 {
		t.Fatalf("ifft2 ortho[0][0] = %v", w00)
	}
	w01, _ := if2.Index(0, 1)
	if math.Abs(real(w01)-(-0.4554629325117126)) > 1e-9 || math.Abs(imag(w01)-(-0.18434404248372332)) > 1e-9 {
		t.Fatalf("ifft2 ortho[0][1] = %v", w01)
	}

	// rfft2 → [3,3]。
	r2, err := Rfft2[float64, complex128](x35, nil, "")
	if err != nil {
		t.Fatal(err)
	}
	if !eqShapeFFT(r2.Shape(), 3, 3) {
		t.Fatalf("rfft2 shape %v", r2.Shape())
	}
	a00, _ := r2.Index(0, 0)
	if math.Abs(real(a00)-5.320316267584703) > 1e-9 || math.Abs(imag(a00)) > 1e-9 {
		t.Fatalf("rfft2[0][0] = %v", a00)
	}
	// torch 2.12.1 pin: rfft2 row1 = [(-2.2268704162005135,-3.7843502416453805),
	// (1.2085078621230279,1.1407232650310113), (6.55560897498625,2.4879713377275325)]。
	a10, _ := r2.Index(1, 0)
	if math.Abs(real(a10)-(-2.2268704162005135)) > 1e-9 || math.Abs(imag(a10)-(-3.7843502416453805)) > 1e-9 {
		t.Fatalf("rfft2[1][0] = %v", a10)
	}
	a12, _ := r2.Index(1, 2)
	if math.Abs(real(a12)-6.55560897498625) > 1e-9 || math.Abs(imag(a12)-2.4879713377275325) > 1e-9 {
		t.Fatalf("rfft2[1][2] = %v", a12)
	}

	// irfft2 钉值（torch n 语义：last dim 重建为 4）。
	ir2, err := Irfft2[complex128, float64](r2, nil, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !eqShapeFFT(ir2.Shape(), 3, 4) {
		t.Fatalf("irfft2 shape %v", ir2.Shape())
	}
	checkReal(t, "irfft2", ir2, []float64{
		0.5783941518404947, -0.5889689462566122, 0.437477486800083, -0.13804421398940703,
		0.5854705018545723, 0.9525236356104277, 2.0121165265098897, 1.1505138613419679,
		-0.2801795894519048, 0.1739375007230396, 0.19809140336584435, 0.23898394923630745,
	}, 1e-9)

	// fftn dims=[0,2] on (2,3,4)。
	x234 := realT(t, []float64{
		1.4040661663305676, 0.29589461404924083, 1.1994932518843904, 1.6062996205038238,
		-0.42993245668458835, 0.24241724815675755, 0.3329714150883417, 0.40464022627553947,
		-1.2254957032127551, -0.6825525230583473, -0.16245711396577986, -0.7939799730464007,
		0.3558926346305872, -0.0536222078139805, -0.2211498365346066, 1.1524140185548708,
		0.7206334511188539, 0.13275625312726633, -0.4157617643726986, 0.6051870041834219,
		0.056983713589956395, -1.213157372530771, 0.9032821010200537, -1.1647288656745398,
	}, 2, 3, 4)
	fn, err := FftN[float64, complex128](x234, []int{0, 2}, "")
	if err != nil {
		t.Fatal(err)
	}
	b000, _ := fn.Index(0, 0, 0)
	if math.Abs(real(b000)-5.739288261604894) > 1e-9 || math.Abs(imag(b000)) > 1e-9 {
		t.Fatalf("fftn[0][0][0] = %v", b000)
	}
	// torch pin: fftn[0][1][0]=(1.5929113768928937,0)、[0][1][1]=(0.37349134371862236,0.6346537291749375)。
	b010, _ := fn.Index(0, 1, 0)
	if math.Abs(real(b010)-1.5929113768928937) > 1e-9 || math.Abs(imag(b010)) > 1e-9 {
		t.Fatalf("fftn[0][1][0] = %v", b010)
	}
	b011, _ := fn.Index(0, 1, 1)
	if math.Abs(real(b011)-0.37349134371862236) > 1e-9 || math.Abs(imag(b011)-0.6346537291749375) > 1e-9 {
		t.Fatalf("fftn[0][1][1] = %v", b011)
	}
	// fftn 全维 forward norm。
	fall, _ := FftN[float64, complex128](x234, nil, "forward")
	c000, _ := fall.Index(0, 0, 0)
	if math.Abs(real(c000)-0.12708724590080017) > 1e-9 || math.Abs(imag(c000)) > 1e-9 {
		t.Fatalf("fftn fwd[0][0][0] = %v", c000)
	}
	// ifftn 还原（dims=[0,2]）。
	back, _ := IfftN[complex128, complex128](fn, []int{0, 2}, "")
	for i, w := range x234.Impl.Data {
		if math.Abs(real(back.Impl.Data[i])-w) > 1e-9 {
			t.Fatalf("ifftn roundtrip[%d] = %v want %v", i, real(back.Impl.Data[i]), w)
		}
	}
	// rfftn 全维（one-sided last = dim2: 4→3）。
	rn, err := Rfftn[float64, complex128](x234, nil, "")
	if err != nil {
		t.Fatal(err)
	}
	if !eqShapeFFT(rn.Shape(), 2, 3, 3) {
		t.Fatalf("rfftn shape %v", rn.Shape())
	}
	d000, _ := rn.Index(0, 0, 0)
	if math.Abs(real(d000)-3.050093901619204) > 1e-9 || math.Abs(imag(d000)) > 1e-9 {
		t.Fatalf("rfftn[0][0][0] = %v", d000)
	}
	// irfftn 还原。
	irn, err := Irfftn[complex128, float64](rn, nil, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !eqShapeFFT(irn.Shape(), 2, 3, 4) {
		t.Fatalf("irfftn shape %v", irn.Shape())
	}
	checkReal(t, "irfftn roundtrip", irn, x234.Impl.Data, 1e-9)
}

// TestParsevalFft: Parseval 定理（能量守恒）——ortho 归一化下
// Σ|x|² = Σ|X|²；backward/forward 用 n 因子校正。
func TestParsevalFft(t *testing.T) {
	x := realT(t, []float64{0.7538750073877215, -1.2041570760174727, 1.9812053818304713, 1.128972617158384, 0.15026687049370777, -0.7138718440278867, -1.0249139619595085}, 7)
	// ortho: 严格守恒（非 2 幂慢路径也必须满足）。
	fo, _ := Fft[float64, complex128](x, -1, "ortho")
	energyIn := 0.0
	for _, v := range x.Impl.Data {
		energyIn += v * v
	}
	energyOut := 0.0
	for _, v := range fo.Impl.Data {
		energyOut += real(v)*real(v) + imag(v)*imag(v)
	}
	if math.Abs(energyIn-energyOut) > 1e-9 {
		t.Fatalf("parseval ortho: in %v out %v", energyIn, energyOut)
	}
	// backward: Σ|X|² = n·Σ|x|²。
	fb, _ := Fft[float64, complex128](x, -1, "")
	eb := 0.0
	for _, v := range fb.Impl.Data {
		eb += real(v)*real(v) + imag(v)*imag(v)
	}
	if math.Abs(eb-7*energyIn) > 1e-9 {
		t.Fatalf("parseval backward: %v want %v", eb, 7*energyIn)
	}
	// forward: Σ|X|² = Σ|x|²/n。
	ff, _ := Fft[float64, complex128](x, -1, "forward")
	ef := 0.0
	for _, v := range ff.Impl.Data {
		ef += real(v)*real(v) + imag(v)*imag(v)
	}
	if math.Abs(ef-energyIn/7) > 1e-9 {
		t.Fatalf("parseval forward: %v want %v", ef, energyIn/7)
	}
	// rfft 一 sided 同样守恒（共轭对折半恰被 Nyquist 端点补偿）。
	x8 := realT(t, []float64{0.2326659952131284, -0.08295309591708765, -1.4620311306071747, 1.0793735325429616, -0.3241620983324427, 0.6235282261239139, -0.41200985298098064, 1.1348698399762884}, 8)
	ro, _ := Rfft[float64, complex128](x8, -1, "ortho")
	eo := 0.0
	for i := range ro.Impl.Numel {
		v := gotorch.FlatValue(ro, i)
		w := 1.0
		if i > 0 && i < ro.Impl.Numel-1 {
			w = 2 // 共轭对两端各计一次
		}
		eo += w * (real(v)*real(v) + imag(v)*imag(v))
	}
	in8 := 0.0
	for _, v := range x8.Impl.Data {
		in8 += v * v
	}
	if math.Abs(eo-in8) > 1e-9 {
		t.Fatalf("parseval rfft ortho weighted: %v want %v", eo, in8)
	}
}

// TestFftGradPins: torch autograd 钉值（backward/adjoint 与 norm 因子取逆）。
func TestFftGradPins(t *testing.T) {
	x8data := []float64{0.2326659952131284, -0.08295309591708765, -1.4620311306071747, 1.0793735325429616, -0.3241620983324427, 0.6235282261239139, -0.41200985298098064, 1.1348698399762884}
	g8 := fftT(t, cpxPin{
		{0.5414913800388729, -0.9275323389911173}, {0.34854521519788406, 0.19776904231161263},
		{-0.35008197983449646, 0.23087659672933197}, {-0.3087651669393226, -1.0114625722023998},
		{1.0266208984548282, 0.19020580706677884}, {-0.5224943697614644, -0.23013174312991508},
		{-1.1274427251067896, 0.6574049116506255}, {-0.6720846612881854, 0.5183701038962344},
	}, 8)

	// 实叶子 fft backward（实部投影）。
	x := realT(t, x8data, 8)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	f, err := Fft[float64, complex128](x, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Backward(g8); err != nil {
		t.Fatal(err)
	}
	checkReal(t, "grad fft8 real", x.Grad(), []float64{
		-1.0642114092386732, 1.0795946278100144, 2.5849072159471245, -0.49148664006321824,
		1.2453865563435034, -1.1967970347993377, 3.50636675092285, -1.3318290266112793,
	}, 1e-9)

	// 复叶子 fft backward。
	zdata := cpxPin{
		{0.4997323251001151, -0.7073875055285161}, {2.0024872095539377, -0.2603527440660545},
		{-0.458962481746372, 1.763009040028281}, {-0.13763351656162093, -0.44573414847194387},
		{1.6431741048982016, -0.2751907684434791}, {-0.1593860525833637, 0.999718830667346},
		{-0.7778101254568773, -0.1566579648842153}, {-0.941455769305485, 1.3510869386805482},
	}
	z := fftT(t, zdata, 8)
	if err := z.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	fz, err := Fft[complex128, complex128](z, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := fz.Backward(g8); err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "grad fft8 cplx", z.Grad(), cpxPin{
		{-1.0642114092386732, -0.3745001926688487}, {1.0795946278100144, 1.9167728810232783},
		{2.5849072159471245, -0.8187073666403684}, {-0.49148664006321824, -2.406601822343031},
		{1.2453865563435034, 0.6764101455800868}, {-1.1967970347993377, -2.5975276825944844},
		{3.50636675092285, -2.4325087139682235}, {-1.3318290266112793, -1.383595960317347},
	}, 1e-9)

	// 复叶子 ifft backward。
	z2 := fftT(t, zdata, 8)
	if err := z2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	iz, err := Ifft[complex128, complex128](z2, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := iz.Backward(g8); err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "grad ifft8 cplx", z2.Grad(), cpxPin{
		{-0.13302642615483415, -0.04681252408360609}, {-0.16647862832640992, -0.1729494950396684},
		{0.43829584386535625, -0.30406358924602794}, {-0.14959962934991722, -0.32469096032431055},
		{0.15567331954293792, 0.08455126819751085}, {-0.06143583000790228, -0.3008252277928789},
		{0.32311340199339056, -0.10233842083004605}, {0.1349493284762518, 0.23959661012790978},
	}, 1e-9)

	// rfft backward（ortho norm 取 1/√n）。
	gr5 := fftT(t, cpxPin{
		{-1.3825729128422932, 0.21016517643379293}, {0.10332048824280214, -0.26772026602018145},
		{-0.10969600446698027, 0.06345027178125617}, {0.802867650818219, -0.7836826125240165},
		{0.7704701319159708, -0.5901148043803688},
	}, 5)
	xr := realT(t, x8data, 8)
	if err := xr.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	r8, err := Rfft[float64, complex128](xr, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := r8.Backward(gr5); err != nil {
		t.Fatal(err)
	}
	checkReal(t, "grad rfft8", xr.Grad(), []float64{
		0.18438935366771847, -1.9676937537787471, -1.0183691229631773, -0.8514841253824639,
		-1.6279869244543237, -2.465292879300293, 0.013555570044492815, -3.3277014205715516,
	}, 1e-9)

	xro := realT(t, x8data, 8)
	if err := xro.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	r8o, _ := Rfft[float64, complex128](xro, -1, "ortho")
	if err := r8o.Backward(gr5); err != nil {
		t.Fatal(err)
	}
	checkReal(t, "grad rfft8 ortho", xro.Grad(), []float64{
		0.06519148117852416, -0.6956847982976824, -0.36004785629912983, -0.30104509956531833,
		-0.5755802969823419, -0.8716126562820729, 0.004792617750655049, -1.1765201201251256,
	}, 1e-9)
}

// TestIrfftHfftIhfftGradPins: irfft/hfft/ihfft backward 钉值。
func TestIrfftHfftIhfftGradPins(t *testing.T) {
	gir8 := realT(t, []float64{
		-1.125105995094284, 1.493757541506481, 0.7183126664752166, 0.22113202252714476,
		0.7004845389148324, 0.20752884325069182, -1.1404152287349982, 0.22075412223368387,
	}, 8)
	gc5 := cpxPin{
		{-0.9470208921033128, -0.8273254779309179}, {-0.6574598053064954, -0.17532238551969148},
		{-0.8531400250143728, -1.0384361268931315}, {-1.4525317394523498, 0.11127760841088807},
		{-0.19298752460140978, 0.632850521524228},
	}

	// irfft backward（实种子；one-sided 权重 [1,2,…,2,1]）。
	c := fftT(t, gc5, 5)
	if err := c.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	ir, err := Irfft[complex128, float64](c, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := ir.Backward(gir8); err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "grad irfft5", c.Grad(), cpxPin{
		{0.16205606388484606, 0.0}, {-0.22908917879395524, -0.6921240364409369},
		{-0.0006297234799175211, -0.31485005999908605}, {-0.683706088210603, 0.2372399111641705},
		{-0.3737370684946544, 0.0},
	}, 1e-9)

	// hfft backward。
	ch := fftT(t, cpxPin{
		{-0.3791180246686215, -0.6053146541501121}, {-0.41207202240161533, -0.9706500013033617},
		{-0.2389478662382927, 0.0031948568552213176}, {2.050908699704385, 0.6246287673765967},
		{2.231222366074673, -0.6402922466998866},
	}, 5)
	if err := ch.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	hf, err := Hfft[complex128, float64](ch, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := hf.Backward(gir8); err != nil {
		t.Fatal(err)
	}
	checkCpx(t, "grad hfft5", ch.Grad(), cpxPin{
		{1.2964485110787685, 0.0}, {-1.832713430351642, 5.536992291527495},
		{-0.005037787839340169, 2.5188004799926884}, {-5.469648705684824, -1.897919289313364},
		{-2.989896547957235, 0.0},
	}, 1e-9)

	// ihfft backward（实叶子）。
	x8 := realT(t, []float64{0.2326659952131284, -0.08295309591708765, -1.4620311306071747, 1.0793735325429616, -0.3241620983324427, 0.6235282261239139, -0.41200985298098064, 1.1348698399762884}, 8)
	if err := x8.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	ih, err := IHfft[float64, complex128](x8, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	gih5 := fftT(t, cpxPin{
		{-0.607123669188458, 0.1284081438013512}, {0.6484316120048702, -0.5953396388980167},
		{1.1274991260147518, 0.15841141910725362}, {-0.25552439772152563, -1.4592839039052024},
		{-1.0008429353094626, -1.1372165941501566},
	}, 5)
	if err := ih.Backward(gih5); err != nil {
		t.Fatal(err)
	}
	checkReal(t, "grad ihfft8", x8.Grad(), []float64{
		-0.010945033024978006, -0.032689266287694946, -0.23394018318818582, -0.23209047715747516,
		-0.10917183659581414, 0.1707219375947595, -0.4499262494399822, 0.29091743891091293,
	}, 1e-9)
}

// TestFftFreqShiftPins: fftfreq/rfftfreq/fftshift/ifftshift 钉值 + shift backward。
func TestFftFreqShiftPins(t *testing.T) {
	fr, err := FftFreq[float64](8, 1.0)
	if err != nil {
		t.Fatal(err)
	}
	checkReal(t, "fftfreq8", fr, []float64{0.0, 0.125, 0.25, 0.375, -0.5, -0.375, -0.25, -0.125}, 0)
	fr7, _ := FftFreq[float64](7, 0.5)
	checkReal(t, "fftfreq7 d=0.5", fr7, []float64{
		0.0, 0.2857142857142857, 0.5714285714285714, 0.8571428571428571,
		-0.8571428571428571, -0.5714285714285714, -0.2857142857142857,
	}, 1e-15)
	rfr, _ := RfftFreq[float64](8, 2.0)
	checkReal(t, "rfftfreq8 d=2", rfr, []float64{0.0, 0.0625, 0.125, 0.1875, 0.25}, 1e-15)

	xs := realT(t, []float64{0.30332571130768315, 0.23371339363730262, -0.4213558860336835, 0.9067532294675509, -0.33963998206102014}, 5)
	sh, err := FftShift[float64](xs, nil)
	if err != nil {
		t.Fatal(err)
	}
	checkReal(t, "fftshift5", sh, []float64{
		0.9067532294675509, -0.33963998206102014, 0.30332571130768315,
		0.23371339363730262, -0.4213558860336835,
	}, 1e-15)
	ish, _ := IfftShift[float64](xs, nil)
	checkReal(t, "ifftshift5", ish, []float64{
		-0.4213558860336835, 0.9067532294675509, -0.33963998206102014,
		0.30332571130768315, 0.23371339363730262,
	}, 1e-15)
	// shift↔unshift 互逆。
	back, _ := IfftShift[float64](sh, nil)
	checkReal(t, "shift inverse", back, xs.Impl.Data, 0)
	// 2-D dim 指定。
	x34 := realT(t, []float64{
		-2.8834102513799644, -1.209238335877607, -0.805694778191409, 0.0745336875772685,
		-0.4156531569256687, 0.2707636385173682, -0.15745826281339786, -1.5454146863541673,
		0.34357344366500775, -0.9138364896476927, -0.9349477523542182, 0.1454072026463508,
	}, 3, 4)
	sh0, _ := FftShift[float64](x34, []int{0})
	row0, _ := sh0.Index(0, 0)
	if math.Abs(row0-0.34357344366500775) > 1e-15 {
		t.Fatalf("fftshift dim0[0][0] = %v", row0)
	}
	ishAll, _ := IfftShift[float64](x34, nil)
	w00, _ := ishAll.Index(0, 0)
	if math.Abs(w00-(-0.15745826281339786)) > 1e-15 {
		t.Fatalf("ifftshift[0][0] = %v", w00)
	}
	// shift backward：roll 反向（无 resize，梯度恒等重排）。
	if err := x34.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	sh2, _ := FftShift[float64](x34, nil)
	ones, _ := gotorch.Ones[float64](3, 4)
	if err := sh2.Backward(ones); err != nil {
		t.Fatal(err)
	}
	for i, v := range x34.Grad().Impl.Data {
		if v != 1 {
			t.Fatalf("shift grad[%d] = %v want 1", i, v)
		}
	}
}

// TestFftDualForm: 方法/函数形态一致性抽样（fft/irfft/shift）。
func TestFftDualForm(t *testing.T) {
	x := realT(t, []float64{1, 2, 3, 4}, 4)
	a, err := Fft[float64, complex128](x, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	b, err := FftN[float64, complex128](x, []int{-1}, "")
	if err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		if a.Impl.Data[i] != b.Impl.Data[i] {
			t.Fatalf("fft vs fftn mismatch at %d", i)
		}
	}
	// fftshift = roll(n/2)。
	sh, _ := FftShift[float64](x, nil)
	ro, _ := x.Roll([]int{2}, []int{0})
	for i := range 4 {
		if sh.Impl.Data[i] != ro.Impl.Data[i] {
			t.Fatalf("fftshift vs roll mismatch at %d", i)
		}
	}
}

// TestFftErrorPaths: dims 越界/重复、norm 非法、零长度维（torch 错误信息对照）。
func TestFftErrorPaths(t *testing.T) {
	x := realT(t, []float64{1, 2, 3, 4}, 4)
	if _, err := Fft[float64, complex128](x, 5, ""); err == nil {
		t.Fatal("fft dim out of range must error")
	}
	if _, err := FftN[float64, complex128](x, []int{0, 0}, ""); err == nil {
		t.Fatal("duplicate fft dims must error")
	}
	if _, err := Fft[float64, complex128](x, -1, "bogus"); err == nil {
		t.Fatal("invalid norm must error")
	}
	empty, _ := gotorch.Zeros[float64](0)
	if _, err := Fft[float64, complex128](empty, -1, ""); err == nil {
		t.Fatal("fft of zero-length must error")
	}
	// IrfftN 负维越界。
	c, _ := gotorch.Zeros[complex128](2, 2)
	if _, err := Irfftn[complex128, float64](c, []int{5}, "", nil); err == nil {
		t.Fatal("irfftn dim out of range must error")
	}
	if _, err := FftN[float64, complex128](x, []int{-5}, ""); err == nil {
		t.Fatal("fftn dim out of range must error")
	}
}

// eqInts 检查 shape。
func eqShapeFFT(got []int, want ...int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}
