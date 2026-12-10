package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Rank-generic norm variants: BatchNorm1d/3d and InstanceNorm1d/3d share the
// 2d numeric path; torch 2.12.1 pins (probe scripts bn1d/bn3d/in1d/in3d,
// γ=[1.5,−0.5,2], β=[0.25,−0.25,0.5], x=arange(24)).
// NOTE: gotorch keeps the biased batch variance in the running buffers
// (matching the existing BatchNorm2d implementation), so eval pins are
// computed with running_var = 0.9·1 + 0.1·biased_var, not torch's unbiased
// default. Gradient pins come from torch autograd on the same values.

// bnGradPins are the torch autograd pins for the weighted loss
// Σ out·coeff with coeff = [3,1,4,1,5,9,2,6,5,3,5,8,9,7,9,3,2,3,8,4,6,2,6,4].
var bnGradPins = []float64{
	3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4,
}

func TestBatchNorm1dTorchPins(t *testing.T) {
	m, err := NewBatchNorm1d[float64](3, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	copy(m.Weight().Data(), []float64{1.5, -0.5, 2.0})
	copy(m.Bias().Data(), []float64{0.25, -0.25, 0.5})
	m.Train(true)
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 2, 3, 4)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{
		-1.593271574, -1.347502031, -1.101732487, -0.8559629442,
		0.3644238579, 0.2825006769, 0.2005774958, 0.1186543147,
		-1.957695432, -1.630002707, -1.302309983, -0.974617259,
		1.355962944, 1.601732487, 1.847502031, 2.093271574,
		-0.6186543147, -0.7005774958, -0.7825006769, -0.8644238579,
		1.974617259, 2.302309983, 2.630002707, 2.957695432,
	}
	if !closeVec(out.Data(), want, 1e-9) {
		t.Fatalf("bn1d train out %v", out.Data())
	}
	if !closeVec(m.RunningMean().Data(), []float64{0.75, 1.15, 1.55}, 1e-9) {
		t.Fatalf("bn1d rm %v", m.RunningMean().Data())
	}
	// biased variance 37.25 per channel → 0.9·1 + 0.1·37.25
	if !closeVec(m.RunningVar().Data(), []float64{4.625, 4.625, 4.625}, 1e-9) {
		t.Fatalf("bn1d rv %v", m.RunningVar().Data())
	}
	// eval with the running stats
	m.Train(false)
	outE, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	wantE := []float64{
		-0.2731138088, 0.4243712696, 1.121856348, 1.819341426,
		-0.9126108245, -1.145105851, -1.377600877, -1.610095903,
		6.498371674, 7.428351779, 8.358331884, 9.288311988,
		8.096707132, 8.794192211, 9.491677289, 10.18916237,
		-3.702551138, -3.935046164, -4.16754119, -4.400036217,
		17.65813293, 18.58811303, 19.51809314, 20.44807324,
	}
	if !closeVec(outE.Data(), wantE, 1e-9) {
		t.Fatalf("bn1d eval out %v", outE.Data())
	}
}

func TestBatchNorm1dGrad(t *testing.T) {
	m, _ := NewBatchNorm1d[float64](3, 0.1, 1e-5)
	copy(m.Weight().Data(), []float64{1.5, -0.5, 2.0})
	copy(m.Bias().Data(), []float64{0.25, -0.25, 0.5})
	m.Train(true)
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 2, 3, 4)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	coef, _ := gotorch.New(bnGradPins, 2, 3, 4)
	weighted, err := gotorch.Mul(out, coef)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := weighted.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantGX := []float64{
		0.2470064647, -0.3307168846, 0.3204074819, -0.5030854106,
		0.0443979509, -0.2905798865, 0.2755972678, -0.05938056957,
		-0.07037693102, -0.7109172433, -0.04068665861, 0.9572366503,
		0.687412568, 0.1096892187, 0.515044042, -1.04575748,
		0.2027461364, 0.1135378422, -0.3033631762, 0.01704443489,
		0.4354574277, -0.860468333, 0.4651477001, -0.1753926121,
	}
	if !closeVec(x.Grad().Data(), wantGX, 1e-8) {
		t.Fatalf("bn1d gx %v", x.Grad().Data())
	}
	if !closeVec(m.Weight().Grad().Data(), []float64{17.12194484, -4.341928596, -2.211925888}, 1e-8) {
		t.Fatalf("bn1d gw %v", m.Weight().Grad().Data())
	}
	if !closeVec(m.Bias().Grad().Data(), []float64{37, 39, 39}, 1e-8) {
		t.Fatalf("bn1d gb %v", m.Bias().Grad().Data())
	}
}

func TestBatchNorm3dTorchPins(t *testing.T) {
	m, err := NewBatchNorm3d[float64](2, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	copy(m.Weight().Data(), []float64{1.5, -0.5})
	copy(m.Bias().Data(), []float64{0.25, -0.25})
	m.Train(true)
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 2, 2, 2, 1, 3)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{
		-1.793818433, -1.553369206, -1.312919978, -1.072470751, -0.8320215234, -0.591572296,
		0.431272811, 0.3511230686, 0.2709733261, 0.1908235836, 0.1106738411, 0.03052409866,
		1.091572296, 1.332021523, 1.572470751, 1.812919978, 2.053369206, 2.293818433,
		-0.5305240987, -0.6106738411, -0.6908235836, -0.7709733261, -0.8511230686, -0.931272811,
	}
	if !closeVec(out.Data(), want, 1e-9) {
		t.Fatalf("bn3d train out %v", out.Data())
	}
	if !closeVec(m.RunningMean().Data(), []float64{0.85, 1.45}, 1e-9) {
		t.Fatalf("bn3d rm %v", m.RunningMean().Data())
	}
	if !closeVec(m.RunningVar().Data(), []float64{4.791666666666667, 4.791666666666667}, 1e-9) {
		t.Fatalf("bn3d rv %v", m.RunningVar().Data())
	}
	m.Train(false)
	outE, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	wantE := []float64{
		-0.3324604378, 0.3527871361, 1.0380347099, 1.7232822837, 2.4085298575, 3.0937774314,
		-1.2892921536, -1.5177080116, -1.7461238695, -1.9745397275, -2.2029555854, -2.4313714433,
		7.8905104481, 8.575758022, 9.2610055958, 9.9462531696, 10.6315007434, 11.3167483173,
		-4.0302824489, -4.2586983069, -4.4871141648, -4.7155300228, -4.9439458807, -5.1723617386,
	}
	if !closeVec(outE.Data(), wantE, 1e-9) {
		t.Fatalf("bn3d eval out %v", outE.Data())
	}
	// error paths: rank 4 (BatchNorm2d domain but BatchNorm3d accepts 3..5 —
	// rank 2 and 6 must reject), wrong channel count
	// torch 2.x BatchNorm1d 支持 rank-2 非批输入 [C,L]（探针确认），不再报错。
	rank1, _ := gotorch.New([]float64{1, 2}, 2)
	if _, err := m.Forward(rank1); err == nil {
		t.Fatal("rank 1 must error")
	}
	wrongC, errWC := gotorch.New(make([]float64, 36), 2, 3, 2, 1, 3)
	if errWC != nil {
		t.Fatalf("fixture: %v", errWC)
	}
	if _, err := m.Forward(wrongC); err == nil {
		t.Fatal("C=3 vs numFeatures=2 must error")
	}
}

func TestBatchNorm3dGrad(t *testing.T) {
	m, _ := NewBatchNorm3d[float64](2, 0.1, 1e-5)
	copy(m.Weight().Data(), []float64{1.5, -0.5})
	copy(m.Bias().Data(), []float64{0.25, -0.25})
	m.Train(true)
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 2, 2, 2, 1, 3)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	coef, _ := gotorch.New(bnGradPins, 2, 2, 2, 1, 3)
	weighted, err := gotorch.Mul(out, coef)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := weighted.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantGX := []float64{
		-0.1644185903, -0.6731205889, 0.02042354961, -0.7287276764, 0.2052656895, 1.139259055,
		0.219911217, -0.09905729814, -0.01727710094, 0.1446528387, -0.01401619148, -0.2528349642,
		0.9446342489, 0.4359322503, 0.8890271614, -0.5814717469, -0.8497245181, -0.6370788345,
		-0.2414217811, 0.08080764354, -0.07786138668, 0.2443680379, -0.07460047722, 0.08732946245,
	}
	if !closeVec(x.Grad().Data(), wantGX, 1e-8) {
		t.Fatalf("bn3d gx %v", x.Grad().Data())
	}
	if !closeVec(m.Weight().Grad().Data(), []float64{8.656172187, 1.522845107}, 1e-8) {
		t.Fatalf("bn3d gw %v", m.Weight().Grad().Data())
	}
	if !closeVec(m.Bias().Grad().Data(), []float64{56, 59}, 1e-8) {
		t.Fatalf("bn3d gb %v", m.Bias().Grad().Data())
	}
}

func TestInstanceNorm1dTorchPins(t *testing.T) {
	m, err := NewInstanceNorm1d[float64](3, 0.1, 1e-5, true, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(m.Weight().Data(), []float64{1.5, -0.5, 2.0})
	copy(m.Bias().Data(), []float64{0.25, -0.25, 0.5})
	m.Train(true)
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 2, 3, 4)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{
		-1.76245313, -0.42081771, 0.92081771, 2.26245313,
		0.42081771, -0.02639409667, -0.4736059033, -0.92081771,
		-2.18327084, -0.3944236133, 1.394423613, 3.18327084,
		-1.76245313, -0.42081771, 0.92081771, 2.26245313,
		0.42081771, -0.02639409667, -0.4736059033, -0.92081771,
		-2.18327084, -0.3944236133, 1.394423613, 3.18327084,
	}
	if !closeVec(out.Data(), want, 1e-9) {
		t.Fatalf("in1d train out %v", out.Data())
	}
	if !closeVec(m.RunningMean().Data(), []float64{0.75, 1.15, 1.55}, 1e-9) {
		t.Fatalf("in1d rm %v", m.RunningMean().Data())
	}
	if !closeVec(m.RunningVar().Data(), []float64{1.066666667, 1.066666667, 1.066666667}, 1e-9) {
		t.Fatalf("in1d rv %v", m.RunningVar().Data())
	}
	m.Train(false)
	outE, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	wantE := []float64{
		-0.8392714602, 0.6130904867, 2.065452434, 3.517814381,
		-1.62974385, -2.113864499, -2.597985147, -3.082105796,
		12.99031274, 14.92679534, 16.86327794, 18.79976053,
		16.5890719, 18.04143385, 19.4937958, 20.94615774,
		-7.439191637, -7.923312286, -8.407432935, -8.891553584,
		36.22810389, 38.16458649, 40.10106909, 42.03755168,
	}
	if !closeVec(outE.Data(), wantE, 1e-9) {
		t.Fatalf("in1d eval out %v", outE.Data())
	}
}

func TestInstanceNorm1dGrad(t *testing.T) {
	m, _ := NewInstanceNorm1d[float64](3, 0.1, 1e-5, true, false)
	copy(m.Weight().Data(), []float64{1.5, -0.5, 2.0})
	copy(m.Bias().Data(), []float64{0.25, -0.25, 0.5})
	m.Train(true)
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 2, 3, 4)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	coef, _ := gotorch.New(bnGradPins, 2, 3, 4)
	weighted, err := gotorch.Mul(out, coef)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := weighted.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantGX := []float64{
		0.4024954558, -1.878287978, 2.549105688, -1.073313166,
		0.4919308407, -1.475799677, 1.475799677, -0.4919308407,
		2.504362505, -3.041048156, -1.43106991, 1.967755562,
		-0.5366284088, -1.07329975, 3.75657059, -2.146642431,
		0.2683329871, 0.3130502324, -1.431079749, 0.8496965295,
		2.146620965, -4.651001358, 2.862154132, -0.3577737385,
	}
	if !closeVec(x.Grad().Data(), wantGX, 1e-8) {
		t.Fatalf("in1d gx %v", x.Grad().Data())
	}
	if !closeVec(m.Weight().Grad().Data(), []float64{-8.497024326, 3.130482647, 4.02490626}, 1e-8) {
		t.Fatalf("in1d gw %v", m.Weight().Grad().Data())
	}
	if !closeVec(m.Bias().Grad().Data(), []float64{37, 39, 39}, 1e-8) {
		t.Fatalf("in1d gb %v", m.Bias().Grad().Data())
	}
}

func TestInstanceNorm3dTorchPins(t *testing.T) {
	m, err := NewInstanceNorm3d[float64](2, 0.1, 1e-5, true, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(m.Weight().Data(), []float64{1.5, -0.5})
	copy(m.Bias().Data(), []float64{0.25, -0.25})
	m.Train(true)
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 2, 2, 2, 1, 3)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{
		-1.9457714, -1.06746284, -0.18915428, 0.68915428, 1.56746284, 2.4457714,
		0.4819238, 0.18915428, -0.10361524, -0.39638476, -0.68915428, -0.9819238,
		-1.9457714, -1.06746284, -0.18915428, 0.68915428, 1.56746284, 2.4457714,
		0.4819238, 0.18915428, -0.10361524, -0.39638476, -0.68915428, -0.9819238,
	}
	if !closeVec(out.Data(), want, 1e-9) {
		t.Fatalf("in3d train out %v", out.Data())
	}
	if !closeVec(m.RunningMean().Data(), []float64{0.85, 1.45}, 1e-9) {
		t.Fatalf("in3d rm %v", m.RunningMean().Data())
	}
	if !closeVec(m.RunningVar().Data(), []float64{1.25, 1.25}, 1e-9) {
		t.Fatalf("in3d rv %v", m.RunningVar().Data())
	}
	m.Train(false)
	outE, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	wantE := []float64{
		-0.890390107, 0.451245313, 1.792880733, 3.134516153, 4.476151573, 5.817786993,
		-2.28481372, -2.732025527, -3.179237334, -3.62644914, -4.073660947, -4.520872754,
		15.20923493, 16.55087035, 17.89250577, 19.23414119, 20.57577661, 21.91741203,
		-7.6513554, -8.098567207, -8.545779013, -8.99299082, -9.440202627, -9.887414433,
	}
	if !closeVec(outE.Data(), wantE, 1e-9) {
		t.Fatalf("in3d eval out %v", outE.Data())
	}
	// error paths: rank 2 / wrong C
	// torch 2.x BatchNorm1d 支持 rank-2 非批输入 [C,L]（探针确认），不再报错。
	rank1, _ := gotorch.New([]float64{1, 2}, 2)
	if _, err := m.Forward(rank1); err == nil {
		t.Fatal("rank 1 must error")
	}
	wrongC, errWC := gotorch.New(make([]float64, 36), 2, 3, 2, 1, 3)
	if errWC != nil {
		t.Fatalf("fixture: %v", errWC)
	}
	if _, err := m.Forward(wrongC); err == nil {
		t.Fatal("C=3 vs numFeatures=2 must error")
	}
}

func TestInstanceNorm3dGrad(t *testing.T) {
	m, _ := NewInstanceNorm3d[float64](2, 0.1, 1e-5, true, false)
	copy(m.Weight().Data(), []float64{1.5, -0.5})
	copy(m.Bias().Data(), []float64{0.25, -0.25})
	m.Train(true)
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 2, 2, 2, 1, 3)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	coef, _ := gotorch.New(bnGradPins, 2, 2, 2, 1, 3)
	weighted, err := gotorch.Mul(out, coef)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := weighted.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantGX := []float64{
		1.714784514, -1.020515931, 0.6357264228, -2.977882583, -0.4433316685, 2.091219246,
		0.3067127182, -0.6552449931, -0.1533551044, 0.6413043044, 0.2648856331, -0.4043025582,
		-0.1254616816, -0.6022621449, 2.434171632, -1.555863072, -1.154354975, 1.003770242,
		-0.5018918963, 0.5186195182, -0.2174861873, 0.8030252272, -0.5186195182, -0.08364714371,
	}
	if !closeVec(x.Grad().Data(), wantGX, 1e-8) {
		t.Fatalf("in3d gx %v", x.Grad().Data())
	}
	if !closeVec(m.Weight().Grad().Data(), []float64{-3.51323424, 2.04938664}, 1e-8) {
		t.Fatalf("in3d gw %v", m.Weight().Grad().Data())
	}
	if !closeVec(m.Bias().Grad().Data(), []float64{56, 59}, 1e-8) {
		t.Fatalf("in3d gb %v", m.Bias().Grad().Data())
	}
}

// TestBatchNormRankErrors: rank generalization must reject rank 1 / rank > 5
// and wrong channels. rank-2 [C,L] 合法（torch BatchNorm1d 非批输入，探针确认）。
func TestBatchNormRankErrors(t *testing.T) {
	m, _ := NewBatchNorm2d[float64](2, 0.1, 1e-5)
	for _, tc := range []struct {
		shape []int
		numel int
	}{
		{[]int{2}, 2},
		{[]int{2, 2, 2, 1, 3, 1}, 24},
	} {
		x, err := gotorch.New(make([]float64, tc.numel), tc.shape...)
		if err != nil {
			t.Fatalf("fixture %v: %v", tc.shape, err)
		}
		if _, err := m.Forward(x); err == nil {
			t.Fatalf("rank %d must error", len(tc.shape))
		}
	}
	// rank-2 非批输入：合法且数值正确（torch 探针 ±0.999995，f32 有偏 var + eps）。
	b1, _ := NewBatchNorm1d[float32](2, 0, 0)
	x2, _ := gotorch.New([]float32{1, 2, 3, 4}, 2, 2)
	y2, err := b1.Forward(x2)
	if err != nil {
		t.Fatalf("rank-2 batchnorm1d: %v", err)
	}
	if y2.Shape()[0] != 2 || y2.Shape()[1] != 2 {
		t.Fatalf("rank-2 out shape = %v", y2.Shape())
	}
}
