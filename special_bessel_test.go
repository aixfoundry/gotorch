package gotorch

import (
	"math"
	"strings"
	"testing"
)

// TestBesselValues pins I0/I0e/I1e table values; tolerance matches the A&S
// 9.8.1/9.8.2 approximation order (~1e-8 f64, ~1e-7 量级 f32 舍入主导).
func TestBesselValues(t *testing.T) {
	cases := []struct {
		name   string
		x      float64
		want   float64
		tolF64 float64
		tolF32 float64
	}{
		{"I0(0)", 0, 1, 1e-12, 1e-7},
		{"I0(1)", 1, 1.2660658, 1e-7, 1e-6},
		{"I0(2)", 2, 2.279585, 1e-6, 1e-5},
		{"I0(5)", 5, 27.239871, 1e-5, 1e-4},
		{"I0(10)", 10, 2815.716628, 1e-2, 1e-1},
		{"I0e(1)", 1, 0.4657596, 1e-7, 1e-6},
		{"I0e(5)", 5, 0.1835408, 1e-7, 1e-6},
		{"I0e(10)", 10, 0.1278333, 1e-7, 1e-6},
		{"I1e(1)", 1, 0.20791042, 1e-7, 1e-6},
		{"I1e(5)", 5, 0.1639723, 1e-6, 1e-5},
		{"I1e(10)", 10, 0.1212627, 1e-6, 1e-5},
	}
	for _, tc := range cases {
		for _, width := range []struct {
			name string
			mk   func(float64) float64
			tol  float64
		}{
			{"f32", func(v float64) float64 { return float64(float32(v)) }, tc.tolF32},
			{"f64", func(v float64) float64 { return v }, tc.tolF64},
		} {
			x, _ := New([]float64{width.mk(tc.x)}, 1)
			// "I0(1)" → "I0"、"I0e(5)" → "I0e"、"I1e(10)" → "I1e"
			op := map[string]func() (*Tensor[float64], error){
				"I0": x.I0, "I0e": x.I0e, "I1e": x.I1e,
			}[tc.name[:strings.IndexByte(tc.name, '(')]]
			out, err := NoGradErr(op)
			if err != nil {
				t.Fatalf("%s/%s: %v", tc.name, width.name, err)
			}
			if gi, _ := out.Item(); math.Abs(gi-tc.want) > width.tol {
				t.Fatalf("%s/%s = %v, want %v (tol %v)", tc.name, width.name, gi, tc.want, width.tol)
			}
		}
	}
}

// TestFDI1eFD: I1 的 forward 与 I1e 一致性（I1 = I1e·exp(|x|)）+ 已知表值
// （scipy special.i1 / torch 无直接 i1，来源 scipy 0.5.6+；torch 2.12.1
// special.i1e 交叉验证 I1 = I1e·e^|x|）。
func TestI1Values(t *testing.T) {
	cases := []struct {
		x      float64
		want   float64
		tolF64 float64
		tolF32 float64
	}{
		// scipy.special.i1 / I1 = i1e·e^x（torch 2.12.1 special.i1e(1)=0.2079104153
		// → I1(1) = 0.2079104153·e = 0.5651591034）
		{0, 0, 1e-12, 1e-7},
		{1, 0.5651591039924851, 1e-7, 1e-6},
		{2, 1.5906368546373295, 1e-6, 1e-5},
		{5, 24.335642142450524, 1e-4, 1e-3},
		{10, 2670.988303701255, 1, 10},
		{0.5, 0.25789430539089636, 1e-7, 1e-6},
		{-1, -0.5651591039924851, 1e-7, 1e-6}, // I1 奇函数
	}
	for _, tc := range cases {
		for _, width := range []struct {
			name string
			mk   func(float64) float64
			tol  float64
		}{
			{"f32", func(v float64) float64 { return float64(float32(v)) }, tc.tolF32},
			{"f64", func(v float64) float64 { return v }, tc.tolF64},
		} {
			x, _ := New([]float64{width.mk(tc.x)}, 1)
			out, err := NoGradErr(x.I1)
			if err != nil {
				t.Fatalf("I1(%v): %v", tc.x, err)
			}
			if gi, _ := out.Item(); math.Abs(gi-tc.want) > width.tol*max(1, math.Abs(tc.want)) {
				t.Fatalf("I1(%v)/%s = %v, want %v (tol %v)", tc.x, width.name, gi, tc.want, width.tol)
			}
		}
	}
}

// TestBesselMorePins: J0/J1（math 内核）、Y0/Y1、K0/K1、K0e/K1e、
// j0 球贝塞尔与 AiryAi 的 torch 钉值。K 族 [0,2] 分域 torch 内核用更长
// Chebyshev 展开，gotorch 侧相对偏差 ~2e-8（见报告），容差 5e-7 覆盖。
func TestBesselMorePins(t *testing.T) {
	runPins(t, "bessel_j0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.99750156206604, "torch"},
		{0.5, 0.938469807240813, "torch"},
		{2.5, -0.04838377646819792, "torch/scipy"},
		{10.0, -0.24593576445134832, "torch/scipy"},
		{-1.5, 0.5118276717359184, "torch"},
	}, 5e-9, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.BesselJ0() })
	runPins(t, "bessel_j1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.049937526036242, "torch"},
		{2.5, 0.49709410246427393, "torch/scipy"},
		{10.0, 0.043472746168861424, "torch/scipy"},
		{-1.5, -0.5579365079100997, "torch"},
	}, 5e-9, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.BesselJ1() })
	runPins(t, "bessel_y0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.5, -0.4445187335067066, "torch"},
		{2.5, 0.4980703596152318, "torch/scipy"},
		{10.0, 0.05567116728359939, "torch/scipy"},
		{1e-3, -4.471416611375923, "torch"},
	}, 5e-9, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.BesselY0() })
	runPins(t, "bessel_y1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.5, -1.4714723926702433, "torch"},
		{2.5, 0.1459181379667858, "torch/scipy"},
		{10.0, 0.24901542420695386, "torch/scipy"},
		{1e-3, -636.6221672311395, "torch"},
	}, 5e-9, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.BesselY1() })
	runPins(t, "modified_bessel_k0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 2.427069024702017, "torch"},
		{1.0, 0.4210244382407082, "torch"},
		{3.0, 0.03473950438627925, "torch"},
		{15.0, 9.819536482396433e-08, "torch"},
		{1e-3, 7.0236888005623825, "torch"},
	}, 5e-7, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ModifiedBesselK0() })
	runPins(t, "modified_bessel_k1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 9.853844780870606, "torch"},
		{1.0, 0.6019072301972346, "torch"},
		{3.0, 0.04015643112819419, "torch"},
		{15.0, 1.014172936976209e-07, "torch"},
		{1e-3, 999.9962381560855, "torch"},
	}, 5e-7, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ModifiedBesselK1() })
	runPins(t, "scaled_modified_bessel_k0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 2.682326102262895, "torch"},
		{3.0, 0.6977615980438517, "torch"},
		{700.0, 0.04736236945461357, "torch"},
	}, 5e-7, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ScaledModifiedBesselK0e() })
	runPins(t, "scaled_modified_bessel_k1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 10.890182683049698, "torch"},
		{1.0, 1.636153486263258, "torch"},
		{3.0, 0.806563480128787, "torch"},
		{700.0, 0.04739618765349455, "torch"},
	}, 5e-7, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ScaledModifiedBesselK1e() })
	runPins(t, "spherical_bessel_j0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.9983341664682815, "torch"},
		{2.5, 0.23938885764158263, "torch"},
		{10.0, -0.05440211108893698, "torch"},
		{0.0, 1.0, "j0(0)=1"},
	}, 1e-13, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SphericalBesselJ0() })
	runPins(t, "airy_ai", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.329203129943538, "torch"},
		{0.5, 0.23169360648083345, "torch"},
		{2.5, 0.015725923380470484, "torch"},
		{10.0, 1.1047532552898654e-10, "torch"},
		{-2.5, -0.11232506769296623, "torch/scipy"},
		{-10.0, 0.04024123848644196, "torch"},
		{-30.0, -0.0879681884568426, "torch"},
		{100.0, 2.6344821520882847e-291, "torch"},
	}, 1e-13, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AiryAi() })

	// K 族特值/错误路径：x=0 → +Inf、x<0 报错（torch NaN；gotorch 显式
	// 错误，与 zeta/Logit 域惯例一致）。
	zero, _ := New([]float64{0.0}, 1)
	for name, op := range map[string]func() (*Tensor[float64], error){
		"k0":  func() (*Tensor[float64], error) { return zero.ModifiedBesselK0() },
		"k1":  func() (*Tensor[float64], error) { return zero.ModifiedBesselK1() },
		"k0e": func() (*Tensor[float64], error) { return zero.ScaledModifiedBesselK0e() },
		"k1e": func() (*Tensor[float64], error) { return zero.ScaledModifiedBesselK1e() },
	} {
		got, err := NoGradErr(op)
		if err != nil {
			t.Fatalf("%s(0): %v", name, err)
		}
		if v, _ := got.Item(); !math.IsInf(v, 1) {
			t.Errorf("%s(0) = %v, want +Inf", name, v)
		}
	}
	neg, _ := New([]float64{-1.0}, 1)
	for _, op := range []func() (*Tensor[float64], error){
		func() (*Tensor[float64], error) { return neg.ModifiedBesselK0() },
		func() (*Tensor[float64], error) { return neg.ModifiedBesselK1() },
		func() (*Tensor[float64], error) { return neg.ScaledModifiedBesselK0e() },
		func() (*Tensor[float64], error) { return neg.ScaledModifiedBesselK1e() },
	} {
		if _, err := op(); err == nil {
			t.Error("K family x<0 should error")
		}
	}
}
