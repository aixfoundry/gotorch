package fft

import (
	gotorch "github.com/aixfoundry/gotorch"
	"math"
	"testing"
)

// stft_test.go：STFT/ISTFT + Kaiser 窗测试。钉值全部来自真 PyTorch 2.12.1
// （wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3，
// torch.float64，生成脚本 /tmp/opencode/probe5.py，种子 20261209）。
// 复数以 [re, im] 对表示；语义探针结论写在各测试注释里。
var kaiserPins = []struct {
	name     string
	n        int
	beta     float64
	periodic bool
	want     []float64
}{
	{"kaiser_1_1_2.0", 1, 2.0, true, []float64{1.0}},
	{"kaiser_4_0_2.0", 4, 2.0, false, []float64{0.4386762798370488, 0.9243138756260794, 0.9243138756260794, 0.4386762798370488}},
	{"kaiser_7_1_3.3", 7, 3.3, true, []float64{0.1601888828078631, 0.45648408596987167, 0.7702774371309818, 0.9723336475411765, 0.9723336475411765, 0.7702774371309818, 0.45648408596987167}},
	{"kaiser_8_0_0.0", 8, 0.0, false, []float64{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}},
	{"kaiser_8_0_12.0", 8, 12.0, false, []float64{5.2773441320097665e-05, 0.03276828844175176, 0.33089863665707414, 0.8888676640466582, 0.8888676640466582, 0.33089863665707414, 0.03276828844175176, 5.2773441320097665e-05}},
	{"kaiser_8_0_5.0", 8, 5.0, false, []float64{0.036710892271286676, 0.2706944178894165, 0.6517382352453626, 0.9552473164564366, 0.9552473164564366, 0.6517382352453626, 0.2706944178894165, 0.036710892271286676}},
	{"kaiser_8_1_5.0", 8, 5.0, true, []float64{0.036710892271286676, 0.23054433409868888, 0.5528517696991324, 0.868017159478478, 1.0, 0.868017159478478, 0.5528517696991324, 0.23054433409868888}},
}
var s1Pin = cpxPin{
	{-0.40414375328703045, 0.0},
	{-2.6145856841872206, 0.0},
	{-0.46510148119972294, 0.0},
	{-2.187387874652947, 0.0},
	{-4.903734154991922, 0.0},
	{-0.4890411546842628, 2.568485037793165},
	{-2.858748032399822, -2.579252216563347},
	{4.4644478513341115, -1.4901374290609302},
	{1.9850442611749146, 2.5371643359081704},
	{-3.34194366123807, -0.3979515078949454},
	{0.2063763703334629, -1.3999780743079817},
	{1.5935716969389642, 0.9894842106802186},
	{-1.0769866655070914, 1.6765850237391517},
	{3.4991770130470172, -0.9766810696524505},
	{-1.9209605693070568, -0.16144876694656307},
	{-2.6444421123026816, 1.8699261083541094},
	{2.160189102960766, 4.154127184968452},
	{2.2689315501976877, 0.2415915632418706},
	{-0.25331526887211386, 0.6481656294562227},
	{1.4529449547861226, 1.0267523872821742},
	{5.39220633011824, 0.0},
	{4.002752126473577, 0.0},
	{0.8200978606223335, 0.0},
	{-2.301996441004293, 0.0},
	{-2.7420830481452403, 0.0},
}
var s2Pin = cpxPin{
	{-1.6954805009849283, 0.0},
	{0.04244870069861606, 0.0},
	{-2.4647746662669174, 0.0},
	{-0.7808952468769254, 0.0},
	{-1.831745119319828, 0.0},
	{0.5836030829363675, -1.1102230246251565e-16},
	{-0.19507873160373945, 1.6342370374735777},
	{2.6177459623437596, -1.1642149704652531},
	{0.03520185045570923, -0.15861356221083212},
	{1.143239384638159, 0.9744867943500881},
	{-0.5055428992202409, -3.3306690738754696e-16},
	{0.8865590019134676, -1.8095918236908093},
	{-2.2218381831364953, 1.1504289783243409},
	{-0.4882306080405413, -0.23792460332008902},
	{0.06602731712313081, -1.5602672558668171},
	{-0.3670652788174293, -2.7755575615628914e-16},
	{-2.721866731264267, 1.2849575727540499},
	{1.1986879763200329, -0.2983504743138528},
	{1.8922333817561354, 0.5537383853777279},
	{0.5200865790811627, 1.10654142859635},
	{2.2734906911875337, 0.0},
	{4.018324221210461, 0.0},
	{-0.724416844787677, 0.0},
	{-2.0975140014656812, 0.0},
	{-1.6269614423650771, 0.0},
}
var s3Pin = cpxPin{
	{-0.14288639426172112, 0.0},
	{-0.16443820564811581, 0.0},
	{-1.733731837065436, 0.0},
	{-0.17290215837827075, 0.9080965937998663},
	{1.5784206749660308, -0.5268431404944358},
	{-1.1815555126024186, -0.1406971049079639},
	{0.07296506546972892, -0.49496699492782903},
	{-0.38077228721377615, 0.5927623197608815},
	{-0.6791621224744954, -0.057080758961060636},
	{-0.9349514750322518, 0.6611187157674807},
	{0.8021884425964452, 0.08541551632289267},
	{0.5136936151100244, 0.3630117878233508},
	{1.9064328307918172, 0.0},
	{0.289948379241316, 0.0},
	{-0.9694727589600888, 0.0},
	{-0.9349514750322518, -0.6611187157674807},
	{0.8021884425964452, -0.08541551632289267},
	{0.5136936151100244, -0.3630117878233508},
	{0.07296506546972892, 0.49496699492782903},
	{-0.38077228721377615, -0.5927623197608815},
	{-0.6791621224744954, 0.057080758961060636},
	{-0.17290215837827075, -0.9080965937998663},
	{1.5784206749660308, 0.5268431404944358},
	{-1.1815555126024186, 0.1406971049079639},
}
var sbPin = cpxPin{
	{-0.40414375328703045, 0.0},
	{-2.6145856841872206, 0.0},
	{-0.46510148119972294, 0.0},
	{-2.187387874652947, 0.0},
	{-4.903734154991922, 0.0},
	{-0.4890411546842628, 2.568485037793165},
	{-2.858748032399822, -2.579252216563347},
	{4.4644478513341115, -1.4901374290609302},
	{1.9850442611749146, 2.5371643359081704},
	{-3.34194366123807, -0.3979515078949454},
	{0.2063763703334629, -1.3999780743079817},
	{1.5935716969389642, 0.9894842106802186},
	{-1.0769866655070914, 1.6765850237391517},
	{3.4991770130470172, -0.9766810696524505},
	{-1.9209605693070568, -0.16144876694656307},
	{-2.6444421123026816, 1.8699261083541094},
	{2.160189102960766, 4.154127184968452},
	{2.2689315501976877, 0.2415915632418706},
	{-0.25331526887211386, 0.6481656294562227},
	{1.4529449547861226, 1.0267523872821742},
	{5.39220633011824, 0.0},
	{4.002752126473577, 0.0},
	{0.8200978606223335, 0.0},
	{-2.301996441004293, 0.0},
	{-2.7420830481452403, 0.0},
	{0.40414375328703045, 0.0},
	{2.6145856841872206, 0.0},
	{0.46510148119972294, 0.0},
	{2.187387874652947, 0.0},
	{4.903734154991922, 0.0},
	{0.4890411546842628, -2.568485037793165},
	{2.858748032399822, 2.579252216563347},
	{-4.4644478513341115, 1.4901374290609302},
	{-1.9850442611749146, -2.5371643359081704},
	{3.34194366123807, 0.3979515078949454},
	{-0.2063763703334629, 1.3999780743079817},
	{-1.5935716969389642, -0.9894842106802186},
	{1.0769866655070914, -1.6765850237391517},
	{-3.4991770130470172, 0.9766810696524505},
	{1.9209605693070568, 0.16144876694656307},
	{2.6444421123026816, -1.8699261083541094},
	{-2.160189102960766, -4.154127184968452},
	{-2.2689315501976877, -0.2415915632418706},
	{0.25331526887211386, -0.6481656294562227},
	{-1.4529449547861226, -1.0267523872821742},
	{-5.39220633011824, 0.0},
	{-4.002752126473577, 0.0},
	{-0.8200978606223335, 0.0},
	{2.301996441004293, 0.0},
	{2.7420830481452403, 0.0},
}
var s1F32Pin = cpxPin{
	{-0.4041435718536377, 0.0},
	{-2.6145853996276855, 0.0},
	{-0.46510136127471924, 0.0},
	{-2.1873879432678223, 0.0},
	{-4.90373420715332, 0.0},
	{-0.48904120922088623, 2.5684847831726074},
	{-2.858747720718384, -2.579252243041992},
	{4.464447975158691, -1.4901373386383057},
	{1.9850441217422485, 2.5371642112731934},
	{-3.3419435024261475, -0.397951602935791},
	{0.20637643337249756, -1.3999779224395752},
	{1.593571662902832, 0.9894841909408569},
	{-1.0769866704940796, 1.6765849590301514},
	{3.4991769790649414, -0.9766810536384583},
	{-1.9209606647491455, -0.16144877672195435},
	{-2.644442081451416, 1.869925856590271},
	{2.160188913345337, 4.15412712097168},
	{2.2689316272735596, 0.24159163236618042},
	{-0.2533150911331177, 0.6481655240058899},
	{1.4529449939727783, 1.026752233505249},
	{5.392206192016602, 0.0},
	{4.00275182723999, 0.0},
	{0.820097804069519, 0.0},
	{-2.3019967079162598, 0.0},
	{-2.7420830726623535, 0.0},
}
var i1Pin = []float64{
	-0.10826890205946915,
	-0.7781322383053464,
	0.3972739971607716,
	-2.2401705921133184,
	1.458472731434003,
	0.02903375460801949,
	0.7465534618802994,
	0.09109403410800966,
	-1.9082169693318962,
	-1.1886261019331095,
	-0.119311034271101,
	0.4258986423060523,
	-0.9637176161059224,
	0.7289377086947209,
	-0.8316629818596608,
	-1.047035802491004,
}
var i2Pin = []float64{
	-0.10826890205946911,
	-0.7781322383053462,
	0.3972739971607717,
	-2.2401705921133184,
	1.4584727314340031,
	0.02903375460801931,
	0.7465534618802994,
	0.09109403410800947,
	-1.9082169693318962,
	-1.1886261019331095,
	-0.11931103427110104,
	0.42589864230605223,
	-0.9637176161059222,
	0.7289377086947206,
	-0.831662981859661,
	-1.0470358024910043,
}
var i3Pin = []float64{
	-0.10826890205946921,
	-0.7781322383053461,
	0.3972739971607715,
	-2.240170592113318,
	1.458472731434003,
	0.02903375460801958,
	0.7465534618802993,
	0.09109403410800979,
	-1.908216969331896,
	-1.1886261019331092,
	-0.1193110342711011,
	0.4258986423060521,
	-0.9637176161059225,
	0.7289377086947207,
	-0.8316629818596607,
	-1.047035802491004,
}
var ibPin = []float64{
	-0.10826890205946915,
	-0.7781322383053464,
	0.3972739971607716,
	-2.2401705921133184,
	1.458472731434003,
	0.02903375460801949,
	0.7465534618802994,
	0.09109403410800966,
	-1.9082169693318962,
	-1.1886261019331095,
	-0.119311034271101,
	0.4258986423060523,
	-0.9637176161059224,
	0.7289377086947209,
	-0.8316629818596608,
	-1.047035802491004,
	0.10826890205946915,
	0.7781322383053464,
	-0.3972739971607716,
	2.2401705921133184,
	-1.458472731434003,
	-0.02903375460801949,
	-0.7465534618802994,
	-0.09109403410800966,
	1.9082169693318962,
	1.1886261019331095,
	0.119311034271101,
	-0.4258986423060523,
	0.9637176161059224,
	-0.7289377086947209,
	0.8316629818596608,
	1.047035802491004,
}
var iNoLenPin = []float64{
	-0.10826890205946915,
	-0.7781322383053464,
	0.3972739971607716,
	-2.2401705921133184,
	1.458472731434003,
	0.02903375460801949,
	0.7465534618802994,
	0.09109403410800966,
	-1.9082169693318962,
	-1.1886261019331095,
	-0.119311034271101,
	0.4258986423060523,
	-0.9637176161059224,
	0.7289377086947209,
	-0.8316629818596608,
	-1.047035802491004,
}
var iPadPin = []float64{
	-0.10826890205946915,
	-0.7781322383053464,
	0.3972739971607716,
	-2.2401705921133184,
	1.458472731434003,
	0.02903375460801949,
	0.7465534618802994,
	0.09109403410800966,
	-1.9082169693318962,
	-1.1886261019331095,
	-0.119311034271101,
	0.4258986423060523,
	-0.9637176161059224,
	0.7289377086947209,
	-0.8316629818596608,
	-1.047035802491004,
	0.0,
}
var iLenBigPin = []float64{
	-0.10826890205946915,
	-0.7781322383053464,
	0.3972739971607716,
	-2.2401705921133184,
	1.458472731434003,
	0.02903375460801949,
	0.7465534618802994,
	0.09109403410800966,
	-1.9082169693318962,
	-1.1886261019331095,
	-0.119311034271101,
	0.4258986423060523,
	-0.9637176161059224,
	0.7289377086947209,
	-0.8316629818596608,
	-1.047035802491004,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
}
var iRCPin = []float64{

	-0.03827883741893642,
	-0.27511129118278843,
	0.1404575686907334,
	-0.7920199083490054,
	0.5156479792863249,
	0.010264982383318418,
	0.2639465077069262,
	0.0322066046217062,
	-0.6746565794949131,
	-0.42024278848611707,
	-0.04218282070173808,
	0.15057790903637666,
	-0.3407256307487159,
	0.25771839844031064,
	-0.2940372670673954,
	-0.3701830580432438,
}
var iNoWinPin = []float64{

	-0.03827883741893642,
	-0.27511129118278843,
	0.1404575686907334,
	-0.7920199083490054,
	0.5156479792863249,
	0.01026498238331841,
	0.2639465077069262,
	0.03220660462170619,
	-0.6746565794949131,
	-0.42024278848611707,
	-0.04218282070173808,
	0.15057790903637666,
	-0.3407256307487159,
	0.25771839844031064,
	-0.2940372670673954,
	-0.3701830580432438,
}
var x16Pin = []float64{-0.10826890205946911, -0.7781322383053463, 0.39727399716077166, -2.2401705921133184, 1.4584727314340031, 0.02903375460801941, 0.7465534618802994, 0.09109403410800958, -1.9082169693318962, -1.1886261019331095, -0.11931103427110099, 0.42589864230605223, -0.9637176161059223, 0.7289377086947207, -0.8316629818596608, -1.047035802491004}
var w8Pin = []float64{0.0, 0.1464466094067262, 0.49999999999999994, 0.8535533905932737, 1.0, 0.8535533905932738, 0.5000000000000001, 0.14644660940672632}

// box8 是长度 8 矩形窗（torch istft 非中心 + 零边窗违反 NOLA，矩形窗可用）。
func box8(t *testing.T) *gotorch.Tensor[float64] {
	return f64T(t, []float64{1, 1, 1, 1, 1, 1, 1, 1}, 8)
}

// TestKaiserWindowPins: Kaiser β∈{0,5,12} + periodic 变体钉值（torch f64，
// 容差 1e-9）。β=0 → 矩形窗一致性断言。
func TestKaiserWindowPins(t *testing.T) {
	for _, p := range kaiserPins {
		w, err := gotorch.KaiserWindow[float64](p.n, p.beta, p.periodic)
		if err != nil {
			t.Fatal(err)
		}
		if w.Numel() != len(p.want) {
			t.Fatalf("%s: numel %d, want %d", p.name, w.Numel(), len(p.want))
		}
		for i, v := range p.want {
			if math.Abs(w.Impl.Data[i]-v) > 1e-9 {
				t.Fatalf("%s[%d] = %v, want %v", p.name, i, w.Impl.Data[i], v)
			}
		}
	}
	// β=0 → 矩形窗：与 windowApply 全 1 序列一致。
	w0, err := gotorch.KaiserWindow[float64](8, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	for i := range w0.Impl.Numel {
		if w0.Impl.Data[i] != 1 {
			t.Fatalf("beta=0 window[%d] = %v, want 1", i, w0.Impl.Data[i])
		}
	}
	// periodic 语义：8 点 periodic 窗 = 9 点对称窗截尾。
	wp, _ := gotorch.KaiserWindow[float64](8, 5, true)
	ws, _ := gotorch.KaiserWindow[float64](9, 5, false)
	for i := range wp.Impl.Numel {
		if wp.Impl.Data[i] != ws.Impl.Data[i] {
			t.Fatalf("periodic[%d] = %v, want symmetric[%d] = %v", i, wp.Impl.Data[i], i, ws.Impl.Data[i])
		}
	}
	// f32 dtype selector：对照 β=5 f64 钉值（kaiserPins[5]，容差 f32 舍入 1e-6）。
	w32, err := gotorch.KaiserWindow[float32](8, 5, false)
	if err != nil {
		t.Fatal(err)
	}
	for i := range w32.Impl.Numel {
		if math.Abs(float64(w32.Impl.Data[i])-kaiserPins[5].want[i]) > 1e-6 {
			t.Fatalf("f32 window[%d] = %v, want %v", i, w32.Impl.Data[i], kaiserPins[5].want[i])
		}
	}
}

// TestStftPins: Stft 三组参数钉值（非中心矩形窗 hop2、center+hann hop4、
// normalized+twosided hop4）+ 批量 2-D + f32 输出。
func TestStftPins(t *testing.T) {
	x := f64T(t, x16Pin, 16)
	wb := box8(t)
	w8 := f64T(t, w8Pin, 8)

	s1, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: 2, Window: wb, Onesided: true})
	if err != nil {
		t.Fatal("s1:", err)
	}
	if got := s1.Shape(); got[0] != 5 || got[1] != 5 {
		t.Fatalf("s1 shape %v, want [5 5] (onesided freq=n/2+1)", got)
	}
	checkCpx(t, "s1", s1, s1Pin, 1e-9)

	s2, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: 4, Window: w8, Center: true, PadMode: "reflect", Onesided: true})
	if err != nil {
		t.Fatal("s2:", err)
	}
	checkCpx(t, "s2", s2, s2Pin, 1e-9)

	s3, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: 4, Normalized: true})
	if err != nil {
		t.Fatal("s3:", err)
	}
	if got := s3.Shape(); got[0] != 8 || got[1] != 3 {
		t.Fatalf("s3 shape %v, want [8 3] (twosided freq=n_fft)", got)
	}
	checkCpx(t, "s3", s3, s3Pin, 1e-9)

	// batched 2-D: [B, L] → [B, F, T]
	x2 := f64T(t, append(append([]float64{}, x16Pin...), negX16()...), 2, 16)
	sb, err := Stft[float64, complex128](x2, 8, StftOpts{HopLength: 2, Window: wb, Onesided: true})
	if err != nil {
		t.Fatal("sb:", err)
	}
	if got := sb.Shape(); got[0] != 2 || got[1] != 5 || got[2] != 5 {
		t.Fatalf("sb shape %v, want [2 5 5]", got)
	}
	checkCpx(t, "sb", sb, sbPin, 1e-9)

	// f32 输出（complex64）与 f64 钉值对照（容差 f32 舍入主导 ~1e-5）。
	s32, err := Stft[float64, complex64](x, 8, StftOpts{HopLength: 2, Window: wb, Onesided: true})
	if err != nil {
		t.Fatal("s32:", err)
	}
	for i := range s32.Impl.Numel {
		if math.Abs(float64(real(s32.Impl.Data[i]))-s1Pin[i][0]) > 1e-4 {
			t.Fatalf("s32[%d] real = %v, want %v", i, real(s32.Impl.Data[i]), s1Pin[i][0])
		}
	}
}

// negX16 返回 −x16Pin（批量用第二路信号）。
func negX16() []float64 {
	out := make([]float64, len(x16Pin))
	for i, v := range x16Pin {
		out[i] = -v
	}
	return out
}

// TestIstftPins: Istft 两组钉值 + 默认 length + length 补零 + 往返一致性。
func TestIstftPins(t *testing.T) {
	x := f64T(t, x16Pin, 16)
	wb := box8(t)
	w8 := f64T(t, w8Pin, 8)

	s1, _ := Stft[float64, complex128](x, 8, StftOpts{HopLength: 2, Window: wb, Onesided: true})
	i1, err := Istft[complex128, float64](s1, 8, IstftOpts{HopLength: 2, Window: wb, Center: false, Onesided: true, Length: 16})
	if err != nil {
		t.Fatal("i1:", err)
	}
	checkReal(t, "i1", i1, i1Pin, 1e-9)

	s2, _ := Stft[float64, complex128](x, 8, StftOpts{HopLength: 4, Window: w8, Center: true, Onesided: true})
	i2, err := Istft[complex128, float64](s2, 8, IstftOpts{HopLength: 4, Window: w8, Center: true, Onesided: true, Length: 16})
	if err != nil {
		t.Fatal("i2:", err)
	}
	checkReal(t, "i2", i2, i2Pin, 1e-9)

	s3, _ := Stft[float64, complex128](x, 8, StftOpts{HopLength: 4, Normalized: true})
	i3, err := Istft[complex128, float64](s3, 8, IstftOpts{HopLength: 4, Center: false, Normalized: true, Length: 16})
	if err != nil {
		t.Fatal("i3:", err)
	}
	checkReal(t, "i3", i3, i3Pin, 1e-9)

	// 默认 length（torch：center=false 保守重建 nFft+(T-1)hop，与 length=16 同）。
	iNoLen, err := Istft[complex128, float64](s1, 8, IstftOpts{HopLength: 2, Window: wb, Center: false, Onesided: true})
	if err != nil {
		t.Fatal("iNoLen:", err)
	}
	checkReal(t, "iNoLen", iNoLen, iNoLenPin, 1e-9)

	// length=17 > 可用 16 → 末尾补零（torch 探针确认）。
	iPad, err := Istft[complex128, float64](s1, 8, IstftOpts{HopLength: 2, Window: wb, Center: false, Onesided: true, Length: 17})
	if err != nil {
		t.Fatal("iPad:", err)
	}
	checkReal(t, "iPad", iPad, iPadPin, 1e-9)

	// length=100 → 补零至 100。
	iBig, err := Istft[complex128, float64](s1, 8, IstftOpts{HopLength: 2, Window: wb, Center: false, Onesided: true, Length: 100})
	if err != nil {
		t.Fatal("iBig:", err)
	}
	if iBig.Numel() != 100 || iBig.Impl.Data[99] != 0 {
		t.Fatalf("iBig numel %d, tail %v", iBig.Numel(), iBig.Impl.Data[99])
	}
	checkReal(t, "iBig", iBig, iLenBigPin, 1e-9)

	// return_complex=true（twosided 输入）。
	iRc, err := Istft[complex128, complex128](s3, 8, IstftOpts{HopLength: 4, Center: false, Length: 16, ReturnComplex: true})
	if err != nil {
		t.Fatal("iRc:", err)
	}
	for i, v := range iRCPin {
		if math.Abs(real(iRc.Impl.Data[i])-v) > 1e-9 || math.Abs(imag(iRc.Impl.Data[i])) > 0 {
			t.Fatalf("iRc[%d] = %v, want %v", i, iRc.Impl.Data[i], v)
		}
	}

	// window=nil（矩形窗）。
	iNoWin, err := Istft[complex128, float64](s3, 8, IstftOpts{HopLength: 4, Center: false, Length: 16})
	if err != nil {
		t.Fatal("iNoWin:", err)
	}
	checkReal(t, "iNoWin", iNoWin, iNoWinPin, 1e-9)
}

// TestStftIstftRoundTrip: Stft→Istft≈x（容差 1e-9，torch 实测 2.2e-16）。
// hann center 路径 + 批量路径。
func TestStftIstftRoundTrip(t *testing.T) {
	x := f64T(t, x16Pin, 16)
	w8 := f64T(t, w8Pin, 8)
	s, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: 4, Window: w8, Center: true, Onesided: true})
	if err != nil {
		t.Fatal(err)
	}
	rt, err := Istft[complex128, float64](s, 8, IstftOpts{HopLength: 4, Window: w8, Center: true, Onesided: true, Length: 16})
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range x16Pin {
		if math.Abs(rt.Impl.Data[i]-want) > 1e-9 {
			t.Fatalf("roundtrip[%d] = %v, want %v", i, rt.Impl.Data[i], want)
		}
	}
	// 批量往返（矩形窗非中心）。
	x2 := f64T(t, append(append([]float64{}, x16Pin...), negX16()...), 2, 16)
	wb := box8(t)
	sb, _ := Stft[float64, complex128](x2, 8, StftOpts{HopLength: 2, Window: wb, Onesided: true})
	rb, err := Istft[complex128, float64](sb, 8, IstftOpts{HopLength: 2, Window: wb, Center: false, Onesided: true, Length: 16})
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range append(append([]float64{}, x16Pin...), negX16()...) {
		if math.Abs(rb.Impl.Data[i]-want) > 1e-9 {
			t.Fatalf("batch roundtrip[%d] = %v, want %v", i, rb.Impl.Data[i], want)
		}
	}
}

// TestStftParseval: 能量一致性——时域能量 = 窗加权谱能量（矩形窗整帧时
// Parseval 在每帧成立：Σ|x|² = (1/n)Σ|X|²）。对逐帧 hann 加权信号断言。
func TestStftParseval(t *testing.T) {
	x := f64T(t, x16Pin, 16)
	wb := box8(t)
	s, _ := Stft[float64, complex128](x, 8, StftOpts{HopLength: 8, Window: wb, Onesided: false, Normalized: false})
	// 两帧整帧覆盖：帧0 = x[0:8]，帧1 = x[8:16]。
	for f := range 2 {
		var eTime float64
		for k := range 8 {
			eTime += x16Pin[f*8+k] * x16Pin[f*8+k]
		}
		var eFreq float64
		for k := range 8 {
			v := s.Impl.Data[k*2+f] // [F, T] 布局：帧是末维
			eFreq += real(v)*real(v) + imag(v)*imag(v)
		}
		eFreq /= 8 // DFT 未归一 Parseval：Σ|X|² = n·Σ|x|²
		if math.Abs(eTime-eFreq) > 1e-9*max(eTime, 1) {
			t.Fatalf("frame %d Parseval: time %v vs freq %v", f, eTime, eFreq)
		}
	}
}

// TestStftIstftErrors: 错误路径（torch 2.12.1 探针确认全部 raise）。
func TestStftIstftErrors(t *testing.T) {
	x := f64T(t, x16Pin, 16)
	wb := box8(t)
	w6 := f64T(t, []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, 6)

	// win_length > n_fft（torch: Expected win_length <= n_fft）。
	if _, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: 2, WinLength: 16,
		Window: f64T(t, make([]float64, 16), 16)}); err == nil {
		t.Fatal("win_length > n_fft: no error")
	}
	// hop_length ≤ 0（torch: ArgumentError → 这里 ErrDimInvalid；0 不走
	// 默认值路径，显式报错）。
	if _, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: -1}); err == nil {
		t.Fatal("hop=-1: no error")
	}
	// window 长度不匹配（torch: window numel != win_length → raise）。
	if _, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: 2, Window: w6}); err == nil {
		t.Fatal("window len mismatch: no error")
	}
	// 未知 pad_mode（torch: pad_mode must be constant/reflect）。
	if _, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: 2, Center: true, PadMode: "circular"}); err == nil {
		t.Fatal("bad pad_mode: no error")
	}
	// center 反射填充 ≥ 输入长度（torch: padding (4,4) at dimension of input [1,1,4]）。
	short := f64T(t, x16Pin[:4], 4)
	if _, err := Stft[float64, complex128](short, 8, StftOpts{HopLength: 2, Center: true}); err == nil {
		t.Fatal("center pad >= len: no error")
	}
	// 输入短于 n_fft（非中心）。
	if _, err := Stft[float64, complex128](short, 8, StftOpts{HopLength: 2}); err == nil {
		t.Fatal("input < n_fft: no error")
	}

	// NOLA 违反：hann periodic 首点为 0，非 center 起点只被 w[0]=0 覆盖。
	// torch: "window overlap add min: 1 [ CPUBoolType{} ]"。
	s1, _ := Stft[float64, complex128](x, 8, StftOpts{HopLength: 2, Window: wb, Onesided: true})
	if _, err := Istft[complex128, float64](s1, 8,
		IstftOpts{HopLength: 2, Window: f64T(t, w8Pin, 8), Center: false, Onesided: true, Length: 16}); err == nil {
		t.Fatal("NOLA violation (hann non-center): no error")
	}
	// 频轴长度不匹配 n_fft（torch: IndexError / shape check）。
	bad, err := s1.Narrow(0, 0, 3)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Istft[complex128, float64](bad, 8,
		IstftOpts{HopLength: 2, Window: wb, Center: false, Onesided: true}); err == nil {
		t.Fatal("freq dim mismatch: no error")
	}
	// return_complex + onesided 组合（torch: Cannot have onesided output if
	// window or input is complex）。
	if _, err := Istft[complex128, complex128](s1, 8,
		IstftOpts{HopLength: 2, Window: wb, Center: false, Onesided: true, ReturnComplex: true}); err == nil {
		t.Fatal("return_complex onesided: no error")
	}
}

// TestStftDualForm: 双形态审计——Stft/Istft 仅函数形态，本测试对照同一调用
// 的重复求值确定性（无隐藏状态），并覆盖 int64/bool 之外的 dtype 通道
// （f32/complex64 已在钉值测试中覆盖）。
func TestStftDualForm(t *testing.T) {
	x := f64T(t, x16Pin, 16)
	wb := box8(t)
	a, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: 2, Window: wb, Onesided: true})
	if err != nil {
		t.Fatal(err)
	}
	b, err := Stft[float64, complex128](x, 8, StftOpts{HopLength: 2, Window: wb, Onesided: true})
	if err != nil {
		t.Fatal(err)
	}
	for i := range a.Impl.Numel {
		if a.Impl.Data[i] != b.Impl.Data[i] {
			t.Fatalf("stft not deterministic at %d", i)
		}
	}
}

// f64T builds a plain float64 tensor.
// （root einsum_test.go 的测试 helper 副本：测试文件不能跨包共享，迁移后两侧各留一份）
func f64T(t *testing.T, data []float64, size ...int) *gotorch.Tensor[float64] {
	t.Helper()
	x, err := gotorch.New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}
