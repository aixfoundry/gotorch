package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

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
