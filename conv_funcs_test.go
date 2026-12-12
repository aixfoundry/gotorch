package gotorch

// conv_funcs_test.go：conv 具名函数（Conv1d/Conv2d/Conv3d/Convolution/
// ConvTBC/ConvDepthwise3d）torch 2.12.1 钉值 + FD + 错误路径 + 双形态。
// 钉值来源：wrapper gotorch-py3 探针（torch.manual_seed 固定后写死）。

import (
	"errors"
	"math"
	"slices"
	"testing"
)

const convTol = 1e-4

func convCheck(t *testing.T, name string, got []float64, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d, want %d", name, len(got), len(want))
	}
	for i, w := range want {
		if math.Abs(got[i]-w) > convTol {
			t.Errorf("%s[%d] = %v, want %v", name, i, got[i], w)
		}
	}
}

// torch F.conv1d(x,w,b,stride=2,padding=1)，seed5。
func TestConv1dPins(t *testing.T) {
	x, _ := New([]float64{
		-0.486781, -0.603822, -0.558096, 0.667524, -0.197415, 1.942783,
		-1.401702, -0.762557, 0.631213, -0.899135, -0.557793, 0.690719}, 1, 2, 6)
	w, _ := New([]float64{
		2.614577, -0.434023, 0.265266, -1.566038, -1.640676, -0.019670,
		0.227798, -0.398505, 0.816792, 0.409642, -0.177705, 0.431373,
		1.241702, 2.150258, -2.228085, -1.289669, -1.792726, 0.877188}, 3, 2, 3)
	b, _ := New([]float64{1.216218, -1.244015, 0.732453}, 3)
	out, err := Conv1d(x, w, b, 2, 1, 1, 1)
	if err != nil {
		t.Fatalf("Conv1d: %v", err)
	}
	if !shapeEq(out.Shape(), []int{1, 3, 3}) {
		t.Fatalf("Conv1d shape %v, want [1,3,3]", out.Shape())
	}
	convCheck(t, "Conv1d", out.Data(), []float64{3.582057, 0.233041, 5.872201, -1.623085, -1.426339, 0.602322, 2.875076, -3.641522, -0.426412})
	// groups=4 钉值（seed 随机 xg/wg/bg）
	xg, _ := New([]float64{-0.2571, -1.773481, 3.486975, 0.437058, -0.430619, -0.273053, -0.52601, 1.252698, 1.464144, -1.433901, -1.829981, -0.607642, -0.372978, 0.652948, -1.1314, 1.797016, -0.30542, -0.836529, -0.573274, -1.102234, -0.376178, -0.050636, -0.012015, 0.860392}, 1, 4, 6)
	wg, _ := New([]float64{-0.919497, -0.713911, -1.705806, -2.18146, -1.097299, 0.871344, 0.608108, -0.580951, 2.130141, 2.393789, -0.765657, -0.937856}, 4, 1, 3)
	bg, _ := New([]float64{-0.670842, -0.878783, -1.665517, -0.181713}, 4)
	og, err := Conv1d(xg, wg, bg, 1, 0, 1, 4)
	if err != nil {
		t.Fatalf("Conv1d groups=4: %v", err)
	}
	convCheck(t, "Conv1d groups", og.Data(), []float64{-5.116437, -2.275058, -3.454575, -0.299518, 0.169875, -6.467517, -4.093879, 3.727785, -4.6817, 3.216733, -4.048097, -2.177227, -0.357277, -2.484716, -1.032166, -1.10065})
	// 双形态
	om, err := x.Conv1d(w, b, 2, 1, 1, 1)
	if err != nil {
		t.Fatalf("Conv1d method: %v", err)
	}
	convCheck(t, "Conv1d method", om.Data(), out.Data())
}

// torch F.conv2d(x,w,b) 与 groups=2，seed5。
func TestConv2dPins(t *testing.T) {
	x, _ := New([]float64{1.84233, 0.518887, -1.711921, -1.701379, 2.019419, -0.268614, -0.130718, -1.437414, 0.390768, -0.018968, -1.352687, -0.730818, 0.987922, -0.419408, -0.584896, -0.782335, 2.779863, 1.222025, -0.336449, -0.96506, -0.129663, -0.601766, 0.144999, -0.149827, -0.437398, 0.779234, -0.058339, -2.030495, 1.482932, 0.494038, 0.249219, 1.747031}, 1, 2, 4, 4)
	w, _ := New([]float64{-0.261668, -0.732389, 1.698047, -0.179166, 1.92306, 0.28795, 0.936796, -2.403135, 0.989516, 0.51972, -0.686107, -0.37137, 0.488462, 0.311851, 0.70311, 0.002724, 1.558462, -0.357672, -0.25059, -2.6642, -0.514485, 0.621681, -0.64633, 0.908937}, 3, 2, 2, 2)
	b, _ := New([]float64{-0.995934, 1.156274, -0.39918}, 3)
	out, err := Conv2d(x, w, b, []int{1}, []int{0}, []int{1}, 1)
	if err != nil {
		t.Fatalf("Conv2d: %v", err)
	}
	if !shapeEq(out.Shape(), []int{1, 3, 3, 3}) {
		t.Fatalf("Conv2d shape %v, want [1,3,3,3]", out.Shape())
	}
	convCheck(t, "Conv2d", out.Data(), []float64{8.641537, 1.030346, 0.304651, -3.365665, -0.865061, 2.985628, 0.25359, 0.737963, -5.621505, 3.609324, 1.082122, -1.162198, 2.19744, 1.636907, 1.456919, 2.084385, 1.649932, -0.351937, 1.362375, 1.120217, 0.746944, 3.480277, 2.680605, 0.221609, 1.286482, 1.188497, 0.179526})
	// groups=2
	w4, _ := New([]float64{-0.815645, -0.383867, 0.402061, -1.433809, -0.072579, -0.54705, 0.487822, -0.651947, -0.364208, 1.047423, 0.997567, 0.926718, 1.925181, -0.047434, 0.518631, 0.651877}, 4, 1, 2, 2)
	b4, _ := New([]float64{1.215348, -0.548989, -0.083812, -0.13871}, 4)
	outG, err := Conv2d(x, w4, b4, []int{1}, []int{0}, []int{1}, 2)
	if err != nil {
		t.Fatalf("Conv2d groups: %v", err)
	}
	convCheck(t, "Conv2d groups", outG.Data(), []float64{0.710548, 1.528696, 5.273194, -0.144361, 3.41649, 2.377734, 1.902457, 2.420073, 3.485754, 0.19368, 0.304043, 1.379351, -0.345619, 0.414643, 0.06342, 0.188388, 0.369101, 0.173697, -0.503298, -1.347217, -0.966302, -0.381095, 1.010504, -2.233449, 2.828837, 0.29507, -0.321733, 4.69554, 2.012296, -0.763127, -0.078674, -0.937991, -1.206343, 0.073403, 1.782907, 1.113392})
	// stride/padding/dilation 组合钉值（seed9）：stride=(2,2), padding=(1,1), dilation=(2,2)
	xs, _ := New([]float64{-1.067395, -0.717245, 1.089719, -1.574684, 1.446011, 0.619126, -0.773689, -2.465565, 0.996817, 0.452434, -0.346362, -0.724494, 1.705947, 2.228218, -0.067745, 0.233069, -1.143321, 0.828859, 0.953419, 0.294768, 1.51588, -1.526085, -1.540931, -0.791609, 0.397141, 0.405795, -0.527398, -1.382043, -0.274464, -1.056911, -1.570537, -1.415338, 1.943732, 0.938712, 0.264753, -0.800791, 0.375456, -0.169974, 0.448852, 0.647273, -0.795772, 1.588702, -1.587499, -0.634521, 0.063336, 1.258511, -0.813779, -1.111698, 1.239061, 0.261243, 0.860866, -1.00792, 0.812134, -0.608169, -0.520857, 1.629969, 0.054409, -0.075527, 0.799937, -0.303949}, 1, 2, 5, 6)
	ws, _ := New([]float64{-1.167815, 0.288457, -1.478568, 1.961574, 0.379397, -0.849649, 0.305971, 0.085018, 1.387554, -0.269215, -0.020415, 1.944025, -0.75016, -0.289101, -0.070793, 0.006906, -0.15878, 1.244791, -0.254935, -0.365311, 0.997791, 0.003094, -1.020859, -0.762531, 0.99348, 1.966629, -0.253222, -1.551296, 0.200783, -1.060049, -0.964883, -1.827416, 0.684776, -1.350429, 0.887376, 0.214991}, 2, 2, 3, 3)
	bs, _ := New([]float64{-1.474558, -1.177972}, 2)
	outs, err := Conv2d(xs, ws, bs, []int{2, 2}, []int{1, 1}, []int{2, 2}, 1)
	if err != nil {
		t.Fatalf("Conv2d strided: %v", err)
	}
	convCheck(t, "Conv2d strided", outs.Data(), []float64{-6.179674, -7.428974, -0.188637, 6.537786, 2.729143, -4.911838, -0.850937, 0.607772})
	// 双形态
	om, err := x.Conv2d(w, b, []int{1}, []int{0}, []int{1}, 1)
	if err != nil {
		t.Fatalf("Conv2d method: %v", err)
	}
	convCheck(t, "Conv2d method", om.Data(), out.Data())
}

// torch F.conv3d(x,w,b,stride=2,padding=1)，seed13。
func TestConv3dPins(t *testing.T) {
	x, _ := New([]float64{0.437159, 0.370061, 1.581573, -0.15564, 0.151091, -1.349492, -0.708944, -0.243382, -0.038874, 1.080984, 0.908791, 0.078874, -0.089521, 0.171373, -0.157469, 1.98004, 0.757307, -0.427376, -1.591762, -0.073611, -2.514113, 0.113995, 0.982176, 0.068138, -0.099557, 0.803344, 1.044137, -0.520128, 0.805882, 1.086697, 0.25927, 1.851373, 1.340581, 1.765873, 0.564014, -0.67492, 0.091414, 0.394756, 1.545711, -0.360961, -0.272262, 0.627857, -2.754378, 0.420759, -1.022637, -0.747149, -0.50513, 0.463584, 0.07122, -1.217762, 1.048985, -0.986726, 0.626341, -1.739613, -1.149364, -0.848933, 0.600986, -1.541219, 1.032923, -0.881299, 0.382962, 1.459635, 1.030542, 0.879253, 0.328567, -0.074203, 0.141405, -1.253806, -0.955384, 1.069196, 1.171325, -0.248284, 0.006363, 0.232634, 0.952704, -0.413932, 1.698076, 2.349224, 0.774758, -0.234972, -0.275298, -0.133018, 0.026622, 0.238254, 0.439627, -1.159601, 0.099524, 1.708459, 2.182645, -0.723363, -0.261817, -2.459183, 0.360546, -1.241664, -1.323938, 0.97851, -0.728411, 0.375466, -0.190375, 0.809975, 0.929847, 0.186762, 0.584576, 0.304166, 1.442364, 1.34799, 0.970642, -0.772675, -1.079995, -0.314324, -0.730749, 0.443816, -0.335033, -1.151364, -0.345114, -1.881632, 1.871529, -0.249305, 0.105021, -0.719716, 0.004619, -0.213618, -0.327063, -1.445109, -0.413659, 1.343533, -1.415143, -0.27602}, 1, 2, 4, 4, 4)
	w, _ := New([]float64{0.263055, 0.627238, 1.922232, -2.917903, 0.039928, -0.935565, -0.414038, -1.843147, 0.335833, 1.52989, -0.687367, 0.478942, -1.360314, -0.376393, 0.693324, -0.735778, 1.461336, -0.077014, -1.037624, 0.078003, -0.100811, 0.535055, -0.602155, -0.015255, -0.956774, -1.12591, -0.08706, 0.941657, 0.053615, -1.294268, 0.690074, -0.448812, -0.850903, 2.33217, 0.242916, -1.375623, 0.133541, -1.825562, 1.224509, -0.176607, -0.782346, -0.078245, -0.020127, 0.453199, -0.094216, -1.757652, 0.971773, -2.072783, 1.376261, 1.649702, -1.152368, -1.18208, -0.584636, 1.189282, -0.059203, -1.473137, -0.155814, -0.519143, -0.76118, 0.338033, 0.349321, -0.930318, -0.956107, 0.193126, -1.680239, -0.264329, -2.421057, -0.484743, 0.875133, -0.317342, 0.973891, 1.282813, 1.991, 1.242693, -0.839237, -0.335546, 0.608599, -2.849125, -2.535205, -0.529667, 0.842821, -0.255216, -0.343368, 0.473412, 0.639524, -0.61304, 0.674924, 1.10279, 0.802733, -0.029276, 0.947838, 1.097304, -0.695433, -2.074296, 0.492478, 0.2149, 1.280518, 1.292444, 0.18369, 0.870925, -1.211231, 1.793006, 0.932016, -1.507466, 1.299833, 0.457041, 1.251487, -1.362679, -0.305196, -0.229049, -1.131086, -1.062603, -1.028931, -0.507779, -0.423115, -0.497511, 1.408494, -0.185252, -1.357148, 0.236881, 0.974057, -1.703044, 1.167662, -1.735149, 0.359292, -0.159074, 0.881136, -1.888068, 1.769714, -0.32211, 0.235109, 0.120439, -0.875484, 0.827908, 0.210629, -0.378379, 1.677831, 1.020443, 1.270767, -1.181427, 0.583441, -0.236592, -1.23582, -0.304796, 0.356356, 1.316836, 0.6033, -0.639297, -0.207091, 1.386491, -2.829913, -0.626818, 2.164668, 0.607913, -0.597677, 1.031882, -1.489628, 0.50097, -0.60922, -1.041194, -3.05121, 0.34435}, 3, 2, 3, 3, 3)
	b, _ := New([]float64{1.351698, 0.779062, -2.121633}, 3)
	out, err := Conv3d(x, w, b, []int{2}, []int{1}, []int{1}, 1)
	if err != nil {
		t.Fatalf("Conv3d: %v", err)
	}
	if !shapeEq(out.Shape(), []int{1, 3, 2, 2, 2}) {
		t.Fatalf("Conv3d shape %v, want [1,3,2,2,2]", out.Shape())
	}
	convCheck(t, "Conv3d", out.Data(), []float64{1.417747, 3.094847, 9.215778, -3.66311, 8.965237, -4.24588, 0.894994, -8.988959, 3.893206, -2.757975, -6.912455, 4.258264, 8.608283, 2.35031, 2.404693, -20.129601, -3.151136, -6.487852, 6.816862, -1.771004, -6.213384, 3.013592, -3.741957, 8.03543})
	// 双形态
	om, err := x.Conv3d(w, b, []int{2}, []int{1}, []int{1}, 1)
	if err != nil {
		t.Fatalf("Conv3d method: %v", err)
	}
	convCheck(t, "Conv3d method", om.Data(), out.Data())
}

// torch F.conv3d(x,w,b,groups=3)（depthwise），seed5。
func TestConvDepthwise3dPins(t *testing.T) {
	x, _ := New([]float64{1.84233, 0.518887, -1.711921, -1.701379, 2.019419, -0.268614, -0.130718, -1.437414, 0.390768, -0.018968, -1.352687, -0.730818, 0.987922, -0.419408, -0.584896, -0.782335, 2.779863, 1.222025, -0.336449, -0.96506, -0.129663, -0.601766, 0.144999, -0.149827, -0.437398, 0.779234, -0.058339, -2.030495, 1.482932, 0.494038, 0.249219, 1.747031, -0.261668, -0.732389, 1.698047, -0.179166, 1.92306, 0.28795, 0.936796, -2.403135, -0.147894, 0.896704, 0.548135, -1.639119, -1.815305, -0.206629, -0.525951, -1.697733, 0.816792, 0.409642, 0.216235, 1.089809, 0.173027, 0.166767, -1.137244, -0.820834, -1.792726, 0.877188, 2.164123, -0.185534, 0.990644, 0.742589, 1.270192, 1.32272, -0.518114, -0.383867, 0.402061, -1.433809, -0.072579, -0.54705, 0.487822, -0.651947, -0.517564, 1.047423, 0.997567, 0.926718, 1.925181, -0.047434, 0.518631, 0.651877, 1.185504}, 1, 3, 3, 3, 3)
	w, _ := New([]float64{-0.185558, 1.236149, -1.438908, -0.89084, -0.259739, -0.232017, 0.444919, 1.090464, -0.62113, 1.446249, 0.447272, -0.652266, -2.034435, 1.193106, 1.166992, 0.386473, 0.518285, 1.289639, 0.741176, 0.315008, -1.413874, 0.760461, -0.103274, -0.423451}, 3, 1, 2, 2, 2)
	b, _ := New([]float64{-0.232213, 1.333133, -0.024304}, 3)
	out, err := ConvDepthwise3d(x, w, b, []int{1}, []int{0}, []int{1})
	if err != nil {
		t.Fatalf("ConvDepthwise3d: %v", err)
	}
	if !shapeEq(out.Shape(), []int{1, 3, 2, 2, 2}) {
		t.Fatalf("ConvDepthwise3d shape %v", out.Shape())
	}
	convCheck(t, "ConvDepthwise3d", out.Data(), []float64{1.017469, -5.414655, 6.572365, 3.595247, -2.747042, 0.421807, -1.506907, -5.685823, -2.719418, 2.784461, 6.988586, -0.497747, 0.481082, 1.464137, 4.091912, 2.863754, -2.038973, -0.596708, 2.380539, 4.006289, 0.456769, -2.774502, -2.092648, -4.032193})
	// 双形态
	om, err := x.ConvDepthwise3d(w, b, []int{1}, []int{0}, []int{1})
	if err != nil {
		t.Fatalf("ConvDepthwise3d method: %v", err)
	}
	convCheck(t, "ConvDepthwise3d method", om.Data(), out.Data())
	// weight 不满足 [C,1,kD,kH,kW]
	wBad, _ := New(make([]float64, 3*2*8), 3, 2, 2, 2, 2)
	if _, err := ConvDepthwise3d(x, wBad, nil, []int{1}, []int{0}, []int{1}); err == nil {
		t.Error("ConvDepthwise3d bad weight: want error")
	}
}

// torch convolution 分发：dim=2 与 Conv2d 数值一致；dim 非法报错；
// transposed=true 明确报错；outputPadding≠0 报错；后三参数被忽略。
func TestConvolutionDispatch(t *testing.T) {
	x, _ := New([]float64{1.84233, 0.518887, -1.711921, -1.701379, 2.019419, -0.268614, -0.130718, -1.437414, 0.390768, -0.018968, -1.352687, -0.730818, 0.987922, -0.419408, -0.584896, -0.782335, 2.779863, 1.222025, -0.336449, -0.96506, -0.129663, -0.601766, 0.144999, -0.149827, -0.437398, 0.779234, -0.058339, -2.030495, 1.482932, 0.494038, 0.249219, 1.747031}, 1, 2, 4, 4)
	w, _ := New([]float64{-0.261668, -0.732389, 1.698047, -0.179166, 1.92306, 0.28795, 0.936796, -2.403135, 0.989516, 0.51972, -0.686107, -0.37137, 0.488462, 0.311851, 0.70311, 0.002724, 1.558462, -0.357672, -0.25059, -2.6642, -0.514485, 0.621681, -0.64633, 0.908937}, 3, 2, 2, 2)
	ref, err := Conv2d(x, w, nil, []int{1}, []int{0}, []int{1}, 1)
	if err != nil {
		t.Fatalf("Conv2d ref: %v", err)
	}
	got, err := Convolution(2, x, w, nil, []int{1}, []int{0}, []int{1}, false, nil, 1, false, false, true)
	if err != nil {
		t.Fatalf("Convolution dim=2: %v", err)
	}
	convCheck(t, "Convolution", got.Data(), ref.Data())
	// dim=1
	x1, _ := New([]float64{-0.486781, -0.603822, -0.558096, 0.667524, -0.197415, 1.942783, -1.401702, -0.762557, 0.631213, -0.899135, -0.557793, 0.690719}, 1, 2, 6)
	w1, _ := New([]float64{2.614577, -0.434023, 0.265266, -1.566038, -1.640676, -0.019670}, 1, 2, 3)
	ref1, err := Conv1d(x1, w1, nil, 1, 0, 1, 1)
	if err != nil {
		t.Fatalf("Conv1d ref: %v", err)
	}
	got1, err := Convolution(1, x1, w1, nil, []int{1}, []int{0}, []int{1}, false, nil, 1, true, false, false)
	if err != nil {
		t.Fatalf("Convolution dim=1: %v", err)
	}
	convCheck(t, "Convolution dim=1", got1.Data(), ref1.Data())
	// dim=3
	x3, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27}, 1, 1, 3, 3, 3)
	w3, _ := New([]float64{1, 1, 1, 1, 1, 1, 1, 1}, 1, 1, 2, 2, 2)
	got3, err := Convolution(3, x3, w3, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{1, 1, 1}, false, []int{0, 0, 0}, 1, false, false, false)
	if err != nil {
		t.Fatalf("Convolution dim=3: %v", err)
	}
	s3, _ := got3.Sum()
	v3, _ := s3.Item()
	// torch: conv3d(arange 1..27, ones 2³) = [[[60,68],[84,92]],[[132,140],[156,164]]]，sum=896。
	if math.Abs(v3-896) > 1e-12 {
		t.Errorf("Convolution dim=3 sum = %v, want 896", v3)
	}
	// dim 非法
	if _, err := Convolution(4, x3, w3, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{1, 1, 1}, false, nil, 1, false, false, false); err == nil {
		t.Error("Convolution dim=4: want error")
	}
	// transposed=true 明确报错
	if _, err := Convolution(2, x, w, nil, []int{1}, []int{0}, []int{1}, true, nil, 1, false, false, false); err == nil {
		t.Error("Convolution transposed: want error")
	}
	// outputPadding≠0 报错
	if _, err := Convolution(2, x, w, nil, []int{1}, []int{0}, []int{1}, false, []int{1, 0}, 1, false, false, false); err == nil {
		t.Error("Convolution outputPadding: want error")
	}
}

// torch F.conv_tbc：与 Conv1d(permute 布局) 数值一致；无 padding（stride 1、
// 窗口 k）。seed3 钉值。
func TestConvTBCPins(t *testing.T) {
	x, _ := New([]float64{
		-0.076644, 0.359882, -0.782017, 0.071528, 0.664839, -0.28678,
		1.620551, -1.596708, 0.404607, 0.6113, 0.76039, -0.033643,
		-0.344845, 0.493654, -0.077581, -1.805364, 0.485114, 0.205234,
		0.338428, 1.352754, 0.373635, 0.013416, 0.773673, -0.109244}, 4, 2, 3)
	w, _ := New([]float64{
		-1.19632, 1.027997, 0.071891, -0.184476, -1.515885, 0.912517, 0.253887, -0.692364, 0.561594,
		-0.248147, -1.079961, -0.257645, -1.583494, 1.39601, -1.031888, 1.139089, 0.724746, 1.079544,
		1.730247, -0.489067, -0.633628, -0.789338, -0.897733, -1.887572, 0.33604, 0.500926, 0.546641}, 3, 3, 3)
	b, _ := New([]float64{0.17605559527873993, 1.1801283359527588, -1.3966079950332642}, 3)
	out, err := ConvTBC(x, w, b, 0)
	if err != nil {
		t.Fatalf("ConvTBC: %v", err)
	}
	if !shapeEq(out.Shape(), []int{2, 2, 3}) {
		t.Fatalf("ConvTBC shape %v, want [2,2,3]", out.Shape())
	}
	// out 是 permute 视图：按逻辑序读取（Contiguous 物化）。
	convCheck(t, "ConvTBC", out.Contiguous().Data(), []float64{1.5775421857833862, -2.902054786682129, -0.601719856262207, -4.936738967895508, 1.3715941905975342, -1.5838669538497925, -2.5065183639526367, 4.798914909362793, -5.577816486358643, -1.4146555662155151, 2.6990251541137695, -2.0201475620269775})
	// padding=1 钉值（同 seed，conv_tbc pad=1）
	outP, err := ConvTBC(x, w, b, 1)
	if err != nil {
		t.Fatalf("ConvTBC pad=1: %v", err)
	}
	if !shapeEq(outP.Shape(), []int{4, 2, 3}) {
		t.Fatalf("ConvTBC pad=1 shape %v, want [4,2,3]", outP.Shape())
	}
	convCheck(t, "ConvTBC pad1", outP.Contiguous().Data(), []float64{2.934677, 2.042074, -0.384191, -0.77494, 0.824714, -4.251686, 1.577542, -2.902055, -0.601721, -4.936737, 1.371593, -1.583867, -2.506521, 4.798917, -5.577817, -1.414657, 2.699025, -2.020149, -1.322618, 1.92478, -2.09423, 0.945589, -0.566862, -1.888199})
	// 双形态
	om, err := x.ConvTBC(w, b, 0)
	if err != nil {
		t.Fatalf("ConvTBC method: %v", err)
	}
	convCheck(t, "ConvTBC method", om.Contiguous().Data(), out.Contiguous().Data())
}

// conv 全家 FD：三向梯度（x/w/b）。
func TestConvGradFD(t *testing.T) {
	// Conv1d
	x := fdLeafT([]float64{-0.486781, -0.603822, -0.558096, 0.667524, -0.197415, 1.942783, -1.401702, -0.762557, 0.631213, -0.899135, -0.557793, 0.690719}, 1, 2, 6)
	w := fdLeafT([]float64{2.614577, -0.434023, 0.265266, -1.566038, -1.640676, -0.01967, 0.227798, -0.398505, 0.816792, 0.409642, -0.177705, 0.431373, 1.241702, 2.150258, -2.228085, -1.289669, -1.792726, 0.877188}, 3, 2, 3)
	b := fdLeafT([]float64{1.216218, -1.244015, 0.732453}, 3)
	runFDAll(t, "Conv1d", []*Tensor[float64]{x, w, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Conv1d(ls[0], ls[1], ls[2], 2, 1, 1, 1)
	})
	// Conv2d（含 padding，重叠 tap 求和路径）
	x2 := fdLeafT([]float64{1.84233, 0.518887, -1.711921, -1.701379, 2.019419, -0.268614, -0.130718, -1.437414, 0.390768, -0.018968, -1.352687, -0.730818, 0.987922, -0.419408, -0.584896, -0.782335, 2.779863, 1.222025, -0.336449, -0.96506, -0.129663, -0.601766, 0.144999, -0.149827, -0.437398, 0.779234, -0.058339, -2.030495, 1.482932, 0.494038, 0.249219, 1.747031}, 1, 2, 4, 4)
	w2 := fdLeafT([]float64{-0.261668, -0.732389, 1.698047, -0.179166, 1.92306, 0.28795, 0.936796, -2.403135, 0.989516, 0.51972, -0.686107, -0.37137, 0.488462, 0.311851, 0.70311, 0.002724, 1.558462, -0.357672, -0.25059, -2.6642, -0.514485, 0.621681, -0.64633, 0.908937}, 3, 2, 2, 2)
	runFDAll(t, "Conv2d", []*Tensor[float64]{x2, w2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Conv2d(ls[0], ls[1], nil, []int{1}, []int{1}, []int{1}, 1)
	})
	// ConvTBC
	xt := fdLeafT([]float64{
		-0.076644, 0.359882, -0.782017, 0.071528, 0.664839, -0.28678,
		1.620551, -1.596708, 0.404607, 0.6113, 0.76039, -0.033643,
		-0.344845, 0.493654, -0.077581, -1.805364, 0.485114, 0.205234,
		0.338428, 1.352754, 0.373635, 0.013416, 0.773673, -0.109244}, 4, 2, 3)
	wt := fdLeafT([]float64{
		-1.19632, 1.027997, 0.071891, -0.184476, -1.515885, 0.912517, 0.253887, -0.692364, 0.561594,
		-0.248147, -1.079961, -0.257645, -1.583494, 1.39601, -1.031888, 1.139089, 0.724746, 1.079544,
		1.730247, -0.489067, -0.633628, -0.789338, -0.897733, -1.887572, 0.33604, 0.500926, 0.546641}, 3, 3, 3)
	runFDAll(t, "ConvTBC", []*Tensor[float64]{xt, wt}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ConvTBC(ls[0], ls[1], nil, 1)
	})
	// ConvDepthwise3d（小形状）
	x3 := fdLeafT([]float64{1.84233, 0.518887, -1.711921, -1.701379, 2.019419, -0.268614, -0.130718, -1.437414, 0.390768, -0.018968, -1.352687, -0.730818, 0.987922, -0.419408, -0.584896, -0.782335, 2.779863, 1.222025, -0.336449, -0.96506, -0.129663, -0.601766, 0.144999, -0.149827, -0.437398, 0.779234, -0.058339, -2.030495, 1.482932, 0.494038, 0.249219, 1.747031, -0.261668, -0.732389, 1.698047, -0.179166, 1.92306, 0.28795, 0.936796, -2.403135, -0.147894, 0.896704, 0.548135, -1.639119, -1.815305, -0.206629, -0.525951, -1.697733, 0.816792, 0.409642, 0.216235, 1.089809, 0.173027, 0.166767, -1.137244, -0.820834, -1.792726, 0.877188, 2.164123, -0.185534, 0.990644, 0.742589, 1.270192, 1.32272, -0.518114, -0.383867, 0.402061, -1.433809, -0.072579, -0.54705, 0.487822, -0.651947, -0.517564, 1.047423, 0.997567, 0.926718, 1.925181, -0.047434, 0.518631, 0.651877, 1.185504}, 1, 3, 3, 3, 3)
	w3 := fdLeafT([]float64{-0.185558, 1.236149, -1.438908, -0.89084, -0.259739, -0.232017, 0.444919, 1.090464, -0.62113, 1.446249, 0.447272, -0.652266, -2.034435, 1.193106, 1.166992, 0.386473, 0.518285, 1.289639, 0.741176, 0.315008, -1.413874, 0.760461, -0.103274, -0.423451}, 3, 1, 2, 2, 2)
	runFDAll(t, "ConvDepthwise3d", []*Tensor[float64]{x3, w3}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ConvDepthwise3d(ls[0], ls[1], nil, []int{1}, []int{0}, []int{1})
	})
}

// conv 错误路径：通道数、groups 不整除、输出过小、bias 形状。
func TestConvErrors(t *testing.T) {
	// 通道不匹配（torch: "expected input ... to have 3 channels, but got 2"）
	x, _ := New(make([]float64, 12), 1, 2, 6)
	w, _ := New(make([]float64, 27), 3, 3, 3)
	_, err := Conv1d(x, w, nil, 1, 0, 1, 1)
	if err == nil {
		t.Error("Conv1d channel mismatch: want error")
	} else if !stringContains(err.Error(), "to have 3 channels") {
		t.Errorf("Conv1d err = %q", err.Error())
	}
	// groups 不整除 outC（torch: "expected weight to be divisible by 2 at dimension 0"）
	x2, _ := New(make([]float64, 32), 1, 2, 4, 4)
	w2, _ := New(make([]float64, 24), 3, 2, 2, 2)
	_, err = Conv2d(x2, w2, nil, []int{1}, []int{0}, []int{1}, 2)
	if err == nil {
		t.Error("Conv2d groups: want error")
	} else if !stringContains(err.Error(), "divisible by 2") {
		t.Errorf("Conv2d err = %q", err.Error())
	}
	// 输出过小（kernel 大于 padded 输入）
	x3, _ := New(make([]float64, 8), 1, 1, 2, 2, 2)
	w3, _ := New(make([]float64, 27), 1, 1, 3, 3, 3)
	_, err = Conv3d(x3, w3, nil, []int{1}, []int{0}, []int{1}, 1)
	if err == nil {
		t.Error("Conv3d too small: want error")
	}
	// bias 形状
	bBad, _ := New([]float64{1, 2}, 2)
	x4, _ := New(make([]float64, 32), 1, 2, 4, 4)
	w4, _ := New(make([]float64, 24), 3, 2, 2, 2)
	if _, err := Conv2d(x4, w4, bBad, []int{1}, []int{0}, []int{1}, 1); err == nil {
		t.Error("Conv2d bias shape: want error")
	}
	// rank 错误
	if _, err := Conv1d(x4, w, nil, 1, 0, 1, 1); err == nil {
		t.Error("Conv1d rank: want error")
	}
	// transposed 语义单独报错
	if _, err := Convolution(2, x4, w4, nil, []int{1}, []int{0}, []int{1}, true, nil, 1, false, false, false); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("Convolution transposed: got %v", err)
	}
}

// conv grad 钉值对照（torch F.conv1d backward，seed5 钉值）：
// gx/gw/gb 与探针一致（全 sum 上游）。
func TestConv1dGradPins(t *testing.T) {
	x, _ := New([]float64{-0.486781, -0.603822, -0.558096, 0.667524, -0.197415, 1.942783, -1.401702, -0.762557, 0.631213, -0.899135, -0.557793, 0.690719}, 1, 2, 6)
	w, _ := New([]float64{2.614577, -0.434023, 0.265266, -1.566038, -1.640676, -0.01967, 0.227798, -0.398505, 0.816792, 0.409642, -0.177705, 0.431373, 1.241702, 2.150258, -2.228085, -1.289669, -1.792726, 0.877188}, 3, 2, 3)
	b, _ := New([]float64{1.216218, -1.244015, 0.732453}, 3)
	for _, tt := range []*Tensor[float64]{x, w, b} {
		if err := tt.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
	}
	out, err := Conv1d(x, w, b, 2, 1, 1, 1)
	if err != nil {
		t.Fatalf("Conv1d: %v", err)
	}
	ones, _ := Ones[float64](1, 3, 3)
	if err := out.Backward(ones); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	convCheck(t, "C1GX", x.Grad().Data(), []float64{1.31773, 2.93805, 1.31773, 2.93805, 1.31773, -1.146027, -3.611107, -1.157174, -3.611107, -1.157174, -3.611107, 1.288891})
	convCheck(t, "C1GW", w.Grad().Data(), []float64{0.063703, -1.242292, 2.006486, -1.661692, -1.328282, -0.970974, 0.063703, -1.242292, 2.006486, -1.661692, -1.328282, -0.970974, 0.063703, -1.242292, 2.006486, -1.661692, -1.328282, -0.970974})
	convCheck(t, "C1GB", b.Grad().Data(), []float64{3, 3, 3})
}

// TestConvNDBatchGradOc2: B>1 && oc>1 时 convND 前向图 backward 与 torch 逐位一致
// （内核曾出现串批缺陷并已修复——本回归测试防线）。
func TestConvNDBatchGradOc2(t *testing.T) {
	x, _ := tensorFrom(fromFloat64s[float64](func() []float64 {
		v := make([]float64, 16)
		for i := range v {
			v[i] = float64(i)
		}
		return v
	}()), []int{2, 2, 4})
	w, _ := tensorFrom(fromFloat64s[float64](make([]float64, 18)), []int{3, 2, 3})
	for i := range 18 {
		w.Impl.Data[i] = 1
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := w.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, err := Conv1d(x, w, nil, 1, 1, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](y.Shape()...)
	if err := y.Backward(seed); err != nil {
		t.Fatal(err)
	}
	gw := w.Impl.Grad.Impl.Data
	gx := x.Impl.Grad.Impl.Data
	wantGW := []float64{30, 44, 36, 54, 76, 60, 30, 44, 36, 54, 76, 60, 30, 44, 36, 54, 76, 60}
	wantGX := []float64{6, 9, 9, 6, 6, 9, 9, 6, 6, 9, 9, 6, 6, 9, 9, 6}
	for i := range wantGW {
		if gw[i] != wantGW[i] {
			t.Fatalf("gw[%d]=%v want %v", i, gw[i], wantGW[i])
		}
	}
	for i := range wantGX {
		if gx[i] != wantGX[i] {
			t.Fatalf("gx[%d]=%v want %v", i, gx[i], wantGX[i])
		}
	}
}

// TestConvTranspose1d: torch 2.12.1 pins for the forward and all three
// gradients (F.conv_transpose1d autograd), groups, bias, stride/pad/op/dil.
func TestConvTranspose1d(t *testing.T) {
	t.Run("torchPinned", func(t *testing.T) {
		// torch: F.conv_transpose1d(arange(3).view(1,1,3), ones(1,1,2))
		x, _ := New([]float64{0, 1, 2}, 1, 1, 3)
		w, _ := New([]float64{1, 1}, 1, 1, 2)
		y, err := ConvTranspose1d(x, w, nil, 1, 0, 1, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "simple", y.Data(), []float64{0, 1, 3, 2}, 1e-12)
		// stride 2, pad 1, op 1: [0,1,1,2,2]
		y2, err := ConvTranspose1d(x, w, nil, 2, 1, 1, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "s2p1op1", y2.Data(), []float64{0, 1, 1, 2, 2}, 1e-12)
		// dilation 2: taps at y=i*1+{0,2} → [0,1,2,1,2]
		y3, err := ConvTranspose1d(x, w, nil, 1, 0, 2, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "dil2", y3.Data(), []float64{0, 1, 2, 1, 2}, 1e-12)
		// in=2, out=3, k=2, stride 2, pad 1, op 1 (torch pin [14,18,22,...])
		x4, _ := New([]float64{0, 1, 2, 3}, 1, 2, 2)
		w4, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 3, 2)
		y4, err := ConvTranspose1d(x4, w4, nil, 2, 1, 1, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "full", y4.Data(),
			[]float64{14, 18, 22, 18, 26, 30, 22, 34, 38}, 1e-12)
		// groups=2: torch pin [0,0,1,0,2,3,8,22,15,12,32,21]
		wg2, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 2, 2, 2)
		y5, err := ConvTranspose1d(x4, wg2, nil, 1, 0, 1, 0, 2)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "groups2", y5.Data(),
			[]float64{0, 0, 1, 0, 2, 3, 8, 22, 15, 12, 32, 21}, 1e-12)
		// bias [1,-1,0.5] (torch pin [13,33,23,15,43,29,20.5,56.5,38.5])
		b, _ := New([]float64{1, -1, 0.5}, 3)
		y6, err := ConvTranspose1d(x4, w4, b, 1, 0, 1, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "bias", y6.Data(),
			[]float64{13, 33, 23, 15, 43, 29, 20.5, 56.5, 38.5}, 1e-12)
	})

	t.Run("gradientsMatchTorch", func(t *testing.T) {
		// torch autograd pins: x=[0,1,2,3] in=2 L=2, w=arange(12) [2,3,2],
		// b=[1,-1,0.5], stride 2 pad 1 op 1, upstream ones.
		xt := moreF64(t, []float64{0, 1, 2, 3}, 1, 2, 2)
		wt := moreF64(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 3, 2)
		bt := moreF64(t, []float64{1, -1, 0.5}, 3)
		y, err := ConvTranspose1d(xt, wt, bt, 2, 1, 1, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		if err := y.Backward(OnesValue(y)); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gx", xt.Grad().Data(), []float64{9, 15, 27, 51}, 1e-12)
		moreCheck(t, "gw", wt.Grad().Data(),
			[]float64{1, 1, 1, 1, 1, 1, 3, 5, 3, 5, 3, 5}, 1e-12)
		moreCheck(t, "gb", bt.Grad().Data(), []float64{3, 3, 3}, 1e-12)
	})

	t.Run("fd", func(t *testing.T) {
		xt := fdLeaf64([]float64{0.5, -1, 2, 0.25, -0.5, 1.5}, 1, 2, 3)
		wt := fdLeaf64([]float64{0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1, 1.1, -1.2}, 2, 3, 2)
		runFDAll(t, "convT1d", []*Tensor[float64]{xt, wt}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ConvTranspose1d(ls[0], ls[1], nil, 2, 1, 1, 1, 1)
		})
	})

	t.Run("errors", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2}, 1, 1, 3)
		w, _ := New([]float64{1, 1}, 1, 1, 2)
		if _, err := ConvTranspose1d(x, w, nil, 0, 0, 1, 0, 1); err == nil {
			t.Fatal("stride 0 must error")
		}
		wg, _ := New(make([]float64, 6), 3, 2, 1)
		if _, err := ConvTranspose1d(x, wg, nil, 1, 0, 1, 0, 2); err == nil {
			t.Fatal("groups not dividing inC must error")
		}
		badB, _ := New([]float64{1, 2}, 2)
		if _, err := ConvTranspose1d(x, w, badB, 1, 0, 1, 0, 1); err == nil {
			t.Fatal("bias size mismatch must error")
		}
	})

	t.Run("dualForm", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2}, 1, 1, 3)
		w, _ := New([]float64{1, 1}, 1, 1, 2)
		yf, err := ConvTranspose1d(x, w, nil, 1, 0, 1, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := x.ConvTranspose1d(w, nil, 1, 0, 1, 0, 1)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// TestFoldIm2col: torch pins for Fold (col2im, overlapping windows sum),
// Im2col, round-trip, gradients, and error paths.
func TestFoldIm2col(t *testing.T) {
	t.Run("foldTorchPinned", func(t *testing.T) {
		inp, _ := New(func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 1, 8, 9)
		y, err := Fold(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{
			0, 10, 12, 11, 21, 62, 66, 43, 27, 74, 78, 49, 24, 58, 60, 35,
			36, 82, 84, 47, 93, 206, 210, 115, 99, 218, 222, 121, 60, 130, 132, 71}
		moreCheck(t, "fold", y.Data(), want, 1e-9)
		if !slices.Equal(y.Shape(), []int{1, 2, 4, 4}) {
			t.Fatalf("shape %v", y.Shape())
		}
	})

	t.Run("foldStridePaddingDilation", func(t *testing.T) {
		inp, _ := New(func() []float64 {
			d := make([]float64, 144)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 2, 6, 12)
		y, err := Fold(inp, []int{6, 7}, []int{2, 3}, []int{2, 2}, []int{1, 1}, []int{2, 1})
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{
			0, 0, 0, 0, 0, 0, 0, 64, 130, 66, 134, 68, 138, 70,
			0, 0, 0, 0, 0, 0, 0, 72, 146, 74, 150, 76, 154, 78,
			0, 0, 0, 0, 0, 0, 0, 56, 113, 57, 115, 58, 117, 59,
			0, 0, 0, 0, 0, 0, 0, 208, 418, 210, 422, 212, 426, 214,
			0, 0, 0, 0, 0, 0, 0, 216, 434, 218, 438, 220, 442, 222,
			0, 0, 0, 0, 0, 0, 0, 128, 257, 129, 259, 130, 261, 131}
		moreCheck(t, "fold3", y.Data(), want, 1e-9)
	})

	t.Run("foldGradSum", func(t *testing.T) {
		// 重叠窗口求和语义的反向：uniform 上游 → 每个 block 权重 1（torch pin）。
		inp := moreF64(t, func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 1, 8, 9)
		y, err := Fold(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		ones, _ := New(func() []float64 {
			d := make([]float64, 32)
			for i := range d {
				d[i] = 1
			}
			return d
		}(), 1, 2, 4, 4)
		if err := y.Backward(ones); err != nil {
			t.Fatal(err)
		}
		g := inp.Grad().Data()
		for i := range g {
			if g[i] != 1 {
				t.Fatalf("fold grad[%d]=%v want 1 (sum semantics)", i, g[i])
			}
		}
	})

	t.Run("im2colTorchPinned", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
		u, err := Im2col(x, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "im2col", u.Data(), []float64{
			1, 2, 3, 5, 6, 7, 9, 10, 11, 2, 3, 4, 6, 7, 8, 10, 11, 12,
			5, 6, 7, 9, 10, 11, 13, 14, 15, 6, 7, 8, 10, 11, 12, 14, 15, 16}, 1e-12)
	})

	t.Run("im2colGradTorchPinned", func(t *testing.T) {
		x := moreF64(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
		u, err := Im2col(x, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		ones, _ := New(func() []float64 {
			d := make([]float64, 36)
			for i := range d {
				d[i] = 1
			}
			return d
		}(), 1, 4, 9)
		if err := u.Backward(ones); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "im2col gx", x.Grad().Data(), []float64{
			1, 2, 2, 1, 2, 4, 4, 2, 2, 4, 4, 2, 1, 2, 2, 1}, 1e-12)
	})

	t.Run("foldIm2colRoundTrip", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
		u, err := Im2col(x, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		f, err := Fold(u, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		// 4×4 图 2×2 kernel stride 1：内部 2×2 重叠求和，torch col2im 语义。
		moreCheck(t, "roundtrip", f.Data(), []float64{
			1, 4, 6, 4, 10, 24, 28, 16, 18, 40, 44, 24, 13, 28, 30, 16}, 1e-12)
	})

	t.Run("col2imAlias", func(t *testing.T) {
		inp, _ := New(func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 1, 8, 9)
		yf, err := Fold(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		yc, err := Col2im(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil || !slices.Equal(yf.Data(), yc.Data()) {
			t.Fatalf("col2im alias mismatch err=%v", err)
		}
		ym, err := inp.Col2im([]int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("col2im method mismatch err=%v", err)
		}
		if _, err := inp.Im2col(nil, nil, nil, nil); err == nil {
			t.Fatal("im2col expects 4-D input")
		}
	})

	t.Run("foldErrorPaths", func(t *testing.T) {
		badL, _ := New(make([]float64, 56), 1, 8, 7)
		if _, err := Fold(badL, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1}); err == nil {
			t.Fatal("L mismatch should error")
		}
		badC, _ := New(make([]float64, 63), 1, 7, 9)
		if _, err := Fold(badC, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1}); err == nil {
			t.Fatal("C divisibility should error")
		}
	})

	t.Run("foldFD", func(t *testing.T) {
		runFD(t, "fold", []*Tensor[float64]{moreF64(t, func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i) * 0.25
			}
			return d
		}(), 1, 8, 9)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Fold(ls[0], []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		})
	})

	t.Run("dualFormFold", func(t *testing.T) {
		inp, _ := New(func() []float64 {
			d := make([]float64, 72)
			for i := range d {
				d[i] = float64(i)
			}
			return d
		}(), 1, 8, 9)
		yf, err := Fold(inp, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		ym, err := inp.Fold([]int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// TestConvPaddingModePins: 探针 conv1d same k3 d2 [1..8] →
// [3,4,6,8,10,12,5,6]（pad (2,2)）；k4 d1 → pad (1,2)（out=[5,8,11,14,17,6]
// 用 [1..6] x）；valid 同 Conv1d p=0；same+stride>1 报 "padding='same' is
// not supported for strided convolutions"；conv2d same k2 pads (0,1,0,1)
// 逐位钉 [44,54,64,28, ...]。
func TestConvPaddingModePins(t *testing.T) {
	// conv1d same k3 d2（探针逐位值，x=[1..8] w=[1,0,1] d=2）。
	x8 := f64T(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 8)
	w3 := f64T(t, []float64{1, 0, 1}, 1, 1, 3)
	o, err := Conv1dPaddingMode(x8, w3, nil, 1, "same", 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o.Shape(), []int{1, 1, 8}) {
		t.Fatalf("same shape %v", o.Shape())
	}
	if !slices.Equal(o.Data(), []float64{3, 4, 6, 8, 10, 12, 5, 6}) {
		t.Fatalf("same k3d2 %v", o.Data())
	}
	// conv1d same k4 d1（探针 [20,30,40,50,32,17]，x=[1..6] w=[1,2,3,4]，
	// pads (1,2)）。
	x6 := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 1, 1, 6)
	w4 := f64T(t, []float64{1, 2, 3, 4}, 1, 1, 4)
	o4, err := Conv1dPaddingMode(x6, w4, nil, 1, "same", 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o4.Data(), []float64{20, 30, 40, 50, 32, 17}) {
		t.Fatalf("same k4 %v", o4.Data())
	}
	// valid。
	wv := f64T(t, []float64{1, 0, 1}, 1, 1, 3)
	ov, err := Conv1dPaddingMode(x6, wv, nil, 1, "valid", 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ov.Data(), []float64{4, 6, 8, 10}) {
		t.Fatalf("valid %v", ov.Data())
	}
	// same + stride 2 报 torch 文本。
	if _, err := Conv1dPaddingMode(x6, wv, nil, 2, "same", 1, 1); err == nil {
		t.Fatal("same stride2 must error")
	}
	// 非法字符串。
	if _, err := Conv1dPaddingMode(x6, wv, nil, 1, "zeros", 1, 1); err == nil {
		t.Fatal("bad padding must error")
	}
	// conv2d same k2（探针 [44,54,64,28, 84,94,104,44, 124,134,144,60,
	// 41,44,47,16]，x=[1..16] w=[[1,2],[3,4]]，pads (0,1,0,1)）。
	x2d := f64T(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
	w2d := f64T(t, []float64{1, 2, 3, 4}, 1, 1, 2, 2)
	o2, err := Conv2dPaddingMode(x2d, w2d, nil, []int{1, 1}, "same", []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{44, 54, 64, 28, 84, 94, 104, 44, 124, 134, 144, 60, 41, 44, 47, 16}
	if !slices.Equal(o2.Data(), want) {
		t.Fatalf("conv2d same %v", o2.Data())
	}
	// conv2d same k3（探针 pads (1,1,1,1)，与 Conv2d p=1 一致）。
	w3d := f64T(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 1, 1, 3, 3)
	o3, err := Conv2dPaddingMode(x2d, w3d, nil, []int{1, 1}, "same", []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := Conv2d(x2d, w3d, nil, []int{1, 1}, []int{1, 1}, []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o3.Data(), ref.Data()) {
		t.Fatalf("conv2d same k3 %v vs %v", o3.Data(), ref.Data())
	}
	// conv2d same 混合 stride 报错。
	if _, err := Conv2dPaddingMode(x2d, w2d, nil, []int{1, 2}, "same", []int{1, 1}, 1); err == nil {
		t.Fatal("conv2d same mixed stride must error")
	}
	// conv2d valid。
	v2, err := Conv2dPaddingMode(x2d, w2d, nil, []int{1, 1}, "valid", []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	rv, _ := Conv2d(x2d, w2d, nil, []int{1, 1}, []int{0, 0}, []int{1, 1}, 1)
	if !slices.Equal(v2.Data(), rv.Data()) {
		t.Fatalf("conv2d valid %v vs %v", v2.Data(), rv.Data())
	}
	// 方法形态。
	m, err := x6.Conv1dPaddingMode(wv, nil, 1, "valid", 1, 1)
	if err != nil || !slices.Equal(m.Data(), ov.Data()) {
		t.Fatalf("conv1d method %v", err)
	}
}
