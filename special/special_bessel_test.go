package special

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// special_bessel_test.go：Bessel/Airy 纯件测试，逐字迁自 root
// special_bessel_test.go（TestBesselValues/I1Values 测 root 留守 I0/I1
// 方法，留 root special_test.go）。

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
	}, 5e-9, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.BesselJ0() })
	runPins(t, "bessel_j1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.049937526036242, "torch"},
		{2.5, 0.49709410246427393, "torch/scipy"},
		{10.0, 0.043472746168861424, "torch/scipy"},
		{-1.5, -0.5579365079100997, "torch"},
	}, 5e-9, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.BesselJ1() })
	runPins(t, "bessel_y0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.5, -0.4445187335067066, "torch"},
		{2.5, 0.4980703596152318, "torch/scipy"},
		{10.0, 0.05567116728359939, "torch/scipy"},
		{1e-3, -4.471416611375923, "torch"},
	}, 5e-9, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.BesselY0() })
	runPins(t, "bessel_y1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.5, -1.4714723926702433, "torch"},
		{2.5, 0.1459181379667858, "torch/scipy"},
		{10.0, 0.24901542420695386, "torch/scipy"},
		{1e-3, -636.6221672311395, "torch"},
	}, 5e-9, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.BesselY1() })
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
	}, 5e-7, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.ModifiedBesselK0() })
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
	}, 5e-7, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.ModifiedBesselK1() })
	runPins(t, "scaled_modified_bessel_k0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 2.682326102262895, "torch"},
		{3.0, 0.6977615980438517, "torch"},
		{700.0, 0.04736236945461357, "torch"},
	}, 5e-7, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.ScaledModifiedBesselK0e() })
	runPins(t, "scaled_modified_bessel_k1", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 10.890182683049698, "torch"},
		{1.0, 1.636153486263258, "torch"},
		{3.0, 0.806563480128787, "torch"},
		{700.0, 0.04739618765349455, "torch"},
	}, 5e-7, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.ScaledModifiedBesselK1e() })
	runPins(t, "spherical_bessel_j0", []struct {
		x    float64
		want float64
		src  string
	}{
		{0.1, 0.9983341664682815, "torch"},
		{2.5, 0.23938885764158263, "torch"},
		{10.0, -0.05440211108893698, "torch"},
		{0.0, 1.0, "j0(0)=1"},
	}, 1e-13, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.SphericalBesselJ0() })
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
	}, 1e-13, func(x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) { return x.AiryAi() })

	// K 族特值/错误路径：x=0 → +Inf、x<0 报错（torch NaN；gotorch 显式
	// 错误，与 zeta/Logit 域惯例一致）。
	zero, _ := gotorch.New([]float64{0.0}, 1)
	for name, op := range map[string]func() (*gotorch.Tensor[float64], error){
		"k0":  func() (*gotorch.Tensor[float64], error) { return zero.ModifiedBesselK0() },
		"k1":  func() (*gotorch.Tensor[float64], error) { return zero.ModifiedBesselK1() },
		"k0e": func() (*gotorch.Tensor[float64], error) { return zero.ScaledModifiedBesselK0e() },
		"k1e": func() (*gotorch.Tensor[float64], error) { return zero.ScaledModifiedBesselK1e() },
	} {
		got, err := NoGradErr(op)
		if err != nil {
			t.Fatalf("%s(0): %v", name, err)
		}
		if v, _ := got.Item(); !math.IsInf(v, 1) {
			t.Errorf("%s(0) = %v, want +Inf", name, v)
		}
	}
	neg, _ := gotorch.New([]float64{-1.0}, 1)
	for _, op := range []func() (*gotorch.Tensor[float64], error){
		func() (*gotorch.Tensor[float64], error) { return neg.ModifiedBesselK0() },
		func() (*gotorch.Tensor[float64], error) { return neg.ModifiedBesselK1() },
		func() (*gotorch.Tensor[float64], error) { return neg.ScaledModifiedBesselK0e() },
		func() (*gotorch.Tensor[float64], error) { return neg.ScaledModifiedBesselK1e() },
	} {
		if _, err := op(); err == nil {
			t.Error("K family x<0 should error")
		}
	}
}
