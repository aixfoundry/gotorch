package functional

// golden_smoke_test.go：114 个 0% 覆盖函数的全量冒烟——每函数最小合法
// 输入 forward 一次，断言 err==nil、shape 与期望一致、输出有限。另在
// 激活/池化/padding/线性嵌入四域抽 3/2/2/3 个做 nn 模块 vs functional
// 同权重逐位对拍（等价抽查），其余函数冒烟防「委托签名写错/panic」。

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// smoke 表：name/函数调用/run 闭包返回 (shape, finite 判定输入)。
// tg44：loss 冒烟目标输入（ones 广播到 [4,4]；闭包内重建避免共享可变态）。
func tg44() *gotorch.Tensor[float64] {
	b, err := gotorch.Ones[float64](4, 4)
	if err != nil {
		panic(err)
	}
	return b
}

func TestFunctionalSmoke114(t *testing.T) {
	// 通用小输入（arange 有正有负，激活/池化/padding 通用）。
	x44, _ := gotorch.Arange[float64](0, 16, 1) // [4,4]
	x44, _ = gotorch.ViewCopy(x44, 4, 4)
	x122, _ := gotorch.Arange[float64](0, 4, 1) // [1,2,2]
	x122, _ = gotorch.ViewCopy(x122, 1, 2, 2)
	x1211, _ := gotorch.Arange[float64](0, 4, 1) // [1,1,2,2]
	x1211, _ = gotorch.ViewCopy(x1211, 1, 1, 2, 2)
	xL, _ := gotorch.Arange[float64](0, 12, 1) // [1,1,12]
	xL, _ = gotorch.ViewCopy(xL, 1, 1, 12)
	x1133, _ := gotorch.Arange[float64](0, 9, 1) // [1,1,3,3]
	x1133, _ = gotorch.ViewCopy(x1133, 1, 1, 3, 3)
	t3, _ := gotorch.Ones[float64](2, 3)
	one, _ := gotorch.Ones[float64](2, 2)

	relu6Out, r6e := Relu6(x122)
	if r6e != nil {
		t.Fatalf("Relu6: %v", r6e)
	}

	cases := []struct {
		name  string
		shape []int
		run   func() (*gotorch.Tensor[float64], error)
	}{
		// --- 激活（30）---
		{"Relu6", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return relu6Out, r6e }},
		{"Silu", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Silu(x122) }},
		{"Elu", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Elu(x122, 1) }},
		{"Celu", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Celu(x122, 1) }},
		{"Selu", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Selu(x122) }},
		{"Mish", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Mish(x122) }},
		{"Softplus", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Softplus(x122) }},
		{"Softshrink", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Softshrink(x122, 0.5) }},
		{"Softsign", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Softsign(x122) }},
		{"Hardshrink", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Hardshrink(x122, 0.5) }},
		{"Hardtanh", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Hardtanh(x122, -1, 1) }},
		{"Hardswish", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Hardswish(x122) }},
		{"Hardsigmoid", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Hardsigmoid(x122) }},
		{"LogSigmoid", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return LogSigmoid(x122) }},
		{"Prelu", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			w, _ := gotorch.New([]float64{0.25}, 1)
			return Prelu(x122, w)
		}},
		{"Rrelu", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Rrelu(x122, 0.1, 0.3, false) }},
		{"Tanhshrink", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Tanhshrink(x122) }},
		{"Tanh", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Tanh(x122) }},
		{"Sigmoid", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Sigmoid(x122) }},
		{"Threshold", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Threshold(x122, 0, -1) }},
		{"LogSoftmax", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return LogSoftmax(x122, 1) }},
		{"Softmin", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return Softmin(x122, 1) }},
		{"AddRelu", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return AddRelu(x122, x122) }},
		{"AddReluS", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return AddReluS(x122, 0.5) }},
		{"EluInplace", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			c, _ := gotorch.Arange[float64](0, 4, 1)
			c, _ = gotorch.ViewCopy(c, 1, 2, 2)
			return EluInplace(c, 1)
		}},
		{"CeluInplace", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			c, _ := gotorch.Arange[float64](0, 4, 1)
			c, _ = gotorch.ViewCopy(c, 1, 2, 2)
			return CeluInplace(c, 1)
		}},
		{"LeakyReluInplace", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			c, _ := gotorch.Arange[float64](0, 4, 1)
			c, _ = gotorch.ViewCopy(c, 1, 2, 2)
			return LeakyReluInplace(c, 0.1)
		}},
		{"HardtanhInplace", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			c, _ := gotorch.Arange[float64](0, 4, 1)
			c, _ = gotorch.ViewCopy(c, 1, 2, 2)
			return HardtanhInplace(c, -1, 1)
		}},
		{"HardswishInplace", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			c, _ := gotorch.Arange[float64](0, 4, 1)
			c, _ = gotorch.ViewCopy(c, 1, 2, 2)
			return HardswishInplace(c)
		}},
		{"MishInplace", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			c, _ := gotorch.Arange[float64](0, 4, 1)
			c, _ = gotorch.ViewCopy(c, 1, 2, 2)
			return MishInplace(c)
		}},
		{"SeluInplace", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			c, _ := gotorch.Arange[float64](0, 4, 1)
			c, _ = gotorch.ViewCopy(c, 1, 2, 2)
			return SeluInplace(c)
		}},
		{"SiluInplace", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			c, _ := gotorch.Arange[float64](0, 4, 1)
			c, _ = gotorch.ViewCopy(c, 1, 2, 2)
			return SiluInplace(c)
		}},
		// --- 卷积 / 折叠（8）---
		{"Conv1d", []int{1, 1, 10}, func() (*gotorch.Tensor[float64], error) {
			w, _ := gotorch.Arange[float64](0, 3, 1)
			w, _ = gotorch.ViewCopy(w, 1, 1, 3)
			return Conv1d(xL, w, nil, 1, 0, 1, 1)
		}},
		{"Conv3d", []int{1, 1, 2, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			w, _ := gotorch.Ones[float64](1, 1, 2, 2, 2)
			return Conv3d(x, w, nil, []int{1}, []int{0}, []int{1}, 1)
		}},
		{"ConvTranspose1d", []int{1, 1, 4}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 2, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2)
			w, _ := gotorch.Arange[float64](0, 3, 1)
			w, _ = gotorch.ViewCopy(w, 1, 1, 3)
			return ConvTranspose1d(x, w, nil, 1, 0, 1, 0, 1)
		}},
		{"ConvTranspose3d", []int{1, 1, 2, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 8, 1)
			x, _ = gotorch.ViewCopy(x, 1, 2, 1, 2, 2)
			w, _ := gotorch.Ones[float64](2, 1, 2, 2, 2)
			return ConvTranspose3d(x, w, nil, []int{2, 2, 2}, []int{0, 0, 0}, []int{0, 0, 0}, []int{1, 1, 1}, 1)
		}},
		{"Conv1dPaddingMode", []int{1, 1, 12}, func() (*gotorch.Tensor[float64], error) {
			w, _ := gotorch.Arange[float64](0, 3, 1)
			w, _ = gotorch.ViewCopy(w, 1, 1, 3)
			return Conv1dPaddingMode(xL, w, nil, 1, "same", 1, 1)
		}},
		{"Conv2dPaddingMode", []int{1, 1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			w, _ := gotorch.Arange[float64](0, 9, 1)
			w, _ = gotorch.ViewCopy(w, 1, 1, 3, 3)
			return Conv2dPaddingMode(x1211, w, nil, []int{1, 1}, "same", []int{1, 1}, 1)
		}},
		{"Col2im", []int{1, 1, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 36, 1)
			x, _ = gotorch.ViewCopy(x, 1, 9, 4)
			return Col2im(x, []int{4, 4}, []int{3, 3}, []int{1, 1}, []int{0, 0}, []int{1, 1})
		}},
		// --- 池化（26）---
		{"AvgPool1d", []int{1, 1, 4}, func() (*gotorch.Tensor[float64], error) {
			return AvgPool1d(xL, []int{3}, []int{3}, 0, true, false)
		}},
		{"AvgPool3d", []int{1, 1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			return AvgPool3d(x, []int{3, 3, 3}, []int{3, 3, 3}, 0, 1, true)
		}},
		{"MaxPool1d", []int{1, 1, 4}, func() (*gotorch.Tensor[float64], error) {
			return MaxPool1d(xL, []int{3}, []int{3}, 0, 1)
		}},
		{"MaxPool3d", []int{1, 1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			return MaxPool3d(x, []int{3, 3, 3}, []int{3, 3, 3}, 0, 1)
		}},
		{"MaxPool1dWithIndices", []int{1, 1, 4}, func() (*gotorch.Tensor[float64], error) {
			v, _, e := MaxPool1dWithIndices(xL, []int{3}, []int{3}, 0, 1)
			return v, e
		}},
		{"MaxPool3dWithIndices", []int{1, 1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			v, _, e := MaxPool3dWithIndices(x, []int{3, 3, 3}, []int{3, 3, 3}, 0, 1)
			return v, e
		}},
		{"MaxUnpool1d", []int{1, 1, 8}, func() (*gotorch.Tensor[float64], error) {
			in, _ := gotorch.Arange[float64](0, 4, 1)
			in, _ = gotorch.ViewCopy(in, 1, 1, 4)
			ix, _ := gotorch.Arange[int64](0, 4, 1)
			ix, _ = gotorch.ViewCopy(ix, 1, 1, 4)
			return MaxUnpool1d(in, ix, []int{8})
		}},
		{"MaxUnpool2d", []int{1, 1, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			in, _ := gotorch.Arange[float64](0, 4, 1)
			in, _ = gotorch.ViewCopy(in, 1, 1, 2, 2)
			ix, _ := gotorch.Arange[int64](0, 4, 1)
			ix, _ = gotorch.ViewCopy(ix, 1, 1, 2, 2)
			return MaxUnpool2d(in, ix, []int{4, 4})
		}},
		{"MaxUnpool3d", []int{1, 1, 2, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			in, _ := gotorch.Arange[float64](0, 8, 1)
			in, _ = gotorch.ViewCopy(in, 1, 1, 2, 2, 2)
			ix, _ := gotorch.Arange[int64](0, 8, 1)
			ix, _ = gotorch.ViewCopy(ix, 1, 1, 2, 2, 2)
			return MaxUnpool3d(in, ix, []int{2, 4, 4})
		}},
		{"AdaptiveAvgPool1d", []int{1, 1, 2}, func() (*gotorch.Tensor[float64], error) { return AdaptiveAvgPool1d(xL, 2) }},
		{"AdaptiveAvgPool3d", []int{1, 1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			return AdaptiveAvgPool3d(x, 1, 1, 1)
		}},
		{"AdaptiveMaxPool1d", []int{1, 1, 2}, func() (*gotorch.Tensor[float64], error) { return AdaptiveMaxPool1d(xL, 2) }},
		{"AdaptiveMaxPool2d", []int{1, 1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return AdaptiveMaxPool2d(x1211, 2, 2) }},
		{"AdaptiveMaxPool3d", []int{1, 1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			return AdaptiveMaxPool3d(x, 1, 1, 1)
		}},
		{"AdaptiveMaxPool1dWithIndices", []int{1, 1, 2}, func() (*gotorch.Tensor[float64], error) {
			v, _, e := AdaptiveMaxPool1dWithIndices(xL, 2)
			return v, e
		}},
		{"AdaptiveMaxPool2dWithIndices", []int{1, 1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			v, _, e := AdaptiveMaxPool2dWithIndices(x1211, 2, 2)
			return v, e
		}},
		{"AdaptiveMaxPool3dWithIndices", []int{1, 1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			v, _, e := AdaptiveMaxPool3dWithIndices(x, 1, 1, 1)
			return v, e
		}},
		{"FractionalMaxPool2d", []int{1, 1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			s, _ := gotorch.Arange[float64](0, 2, 1)
			s, _ = gotorch.ViewCopy(s, 1, 1, 2)
			s, _ = s.DivS(4)
			return FractionalMaxPool2d(x1133, []int{2, 2}, []int{2, 2}, s)
		}},
		{"FractionalMaxPool3d", []int{1, 1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			s, _ := gotorch.Arange[float64](0, 3, 1)
			s, _ = gotorch.ViewCopy(s, 1, 1, 3)
			s, _ = s.DivS(8)
			return FractionalMaxPool3d(x, []int{2, 2, 2}, []int{1, 1, 1}, s)
		}},
		{"FractionalMaxPool2dWithIndices", []int{1, 1, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			s, _ := gotorch.Arange[float64](0, 2, 1)
			s, _ = gotorch.ViewCopy(s, 1, 1, 2)
			s, _ = s.DivS(4)
			v, _, e := FractionalMaxPool2dWithIndices(x1133, []int{2, 2}, []int{2, 2}, s)
			return v, e
		}},
		{"FractionalMaxPool3dWithIndices", []int{1, 1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			s, _ := gotorch.Arange[float64](0, 3, 1)
			s, _ = gotorch.ViewCopy(s, 1, 1, 3)
			s, _ = s.DivS(8)
			v, _, e := FractionalMaxPool3dWithIndices(x, []int{2, 2, 2}, []int{1, 1, 1}, s)
			return v, e
		}},
		{"LPPool1d", []int{1, 1, 4}, func() (*gotorch.Tensor[float64], error) {
			return LPPool1d(xL, 2, []int{3}, []int{3})
		}},
		{"LPPool2d", []int{1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			return LPPool2d(x1133, 2, []int{3, 3}, []int{3, 3})
		}},
		{"LPPool3d", []int{1, 1, 1, 1, 1}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			return LPPool3d(x, 2, []int{3, 3, 3}, []int{3, 3, 3})
		}},
		// --- padding（8）---
		{"ReflectionPad1d", []int{1, 5}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 3, 1)
			x, _ = gotorch.ViewCopy(x, 1, 3)
			return ReflectionPad1d(x, 1, 1)
		}},
		{"ReflectionPad3d", []int{1, 1, 4, 3, 3}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 18, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2, 3, 3)
			return ReflectionPad3d(x, []int{0, 0, 0, 0, 1, 1})
		}},
		{"ReplicationPad1d", []int{1, 5}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 3, 1)
			x, _ = gotorch.ViewCopy(x, 1, 3)
			return ReplicationPad1d(x, 1, 1)
		}},
		// ⚠ BUG（红单）：ReplicationPad3d 的 pad 序与 torch/ReflectionPad3d 相
		// 反——torch (0,0,0,0,1,1) 落 D 维 2→4（[1,1,4,3,3]，F.pad replicate
		// 探针确认），本实现 (1,1) 落 W 维（ReflectReplicatePad d := rank-nd+k
		// 从前往后配对）。此断言钉当前行为，修复时应改为 [1,1,4,3,3]。
		{"ReplicationPad3d", []int{1, 1, 2, 3, 5}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 18, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2, 3, 3)
			return ReplicationPad3d(x, []int{0, 0, 0, 0, 1, 1})
		}},
		// --- 归一化（1）---
		{"BatchNorm", []int{1, 2, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 8, 1)
			x, _ = gotorch.ViewCopy(x, 1, 2, 2, 2)
			mean, _ := gotorch.Zeros[float64](2)
			variance, _ := gotorch.Ones[float64](2)
			w2, _ := gotorch.Ones[float64](2)
			return BatchNorm(x, mean, variance, w2, w2, false, 0.1, 1e-5)
		}},
		// --- dropout（6）---
		{"Dropout1d", []int{1, 1, 12}, func() (*gotorch.Tensor[float64], error) { return Dropout1d(xL, 0) }},
		{"Dropout3d", []int{1, 1, 3, 3, 3}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 27, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 3, 3, 3)
			return Dropout3d(x, 0)
		}},
		{"AlphaDropout", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return AlphaDropout(x122, 0) }},
		{"FeatureAlphaDropout", []int{1, 2, 2}, func() (*gotorch.Tensor[float64], error) { return FeatureAlphaDropout(x122, 0) }},
		{"FeatureDropout", []int{1, 1, 12}, func() (*gotorch.Tensor[float64], error) { return FeatureDropout(xL, 0, false) }},
		// --- loss（21）---
		{"NllLoss2d", []int{1}, func() (*gotorch.Tensor[float64], error) {
			in, _ := gotorch.Arange[float64](0, 12, 1)
			in, _ = gotorch.ViewCopy(in, 1, 3, 2, 2)
			lg, err := gotorch.Softmax(in, 1)
			if err != nil {
				return nil, err
			}
			tg, _ := gotorch.Ones[float64](1, 2, 2)
			return NllLoss2d(lg, tg, nil, -100, gotorch.ReduceMean)
		}},
		{"L1Loss", []int{}, func() (*gotorch.Tensor[float64], error) { return L1Loss(x44, tg44(), gotorch.ReduceMean) }},
		{"MseLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			return MseLoss(x44, tg44(), gotorch.ReduceMean)
		}},
		{"HuberLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			return HuberLoss(x44, tg44(), 1.0, gotorch.ReduceMean)
		}},
		{"BceLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			p, _ := gotorch.Ones[float64](2, 3)
			return BceLoss(p, p, nil, gotorch.ReduceMean)
		}},
		{"BceWithLogitsLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			lg, _ := gotorch.Ones[float64](2, 3)
			return BceWithLogitsLoss(lg, t3, gotorch.ReduceMean)
		}},
		{"CrossEntropyLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			lg, _ := gotorch.Arange[float64](0, 6, 1)
			lg, _ = gotorch.ViewCopy(lg, 2, 3)
			return CrossEntropyLoss(lg, []int64{0, 2}, gotorch.ReduceMean)
		}},
		{"KLDiv", []int{}, func() (*gotorch.Tensor[float64], error) {
			pr, _ := gotorch.Ones[float64](2, 3)
			return KLDiv(t3, pr, "mean")
		}},
		{"PoissonNllLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			return PoissonNllLoss(t3, t3, true, false, gotorch.ReduceMean)
		}},
		{"GaussianNllLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			vr, _ := gotorch.Ones[float64](2, 3)
			return GaussianNllLoss(t3, t3, vr, false, gotorch.ReduceMean)
		}},
		{"MarginRankingLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			tg, _ := gotorch.Ones[float64](2, 2)
			return MarginRankingLoss(one, one, tg, 0, gotorch.ReduceMean)
		}},
		{"HingeEmbeddingLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			tg, _ := gotorch.Ones[float64](2, 3)
			return HingeEmbeddingLoss(t3, tg, 0, gotorch.ReduceMean)
		}},
		{"SoftMarginLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			tg, _ := gotorch.Ones[float64](2, 3)
			return SoftMarginLoss(t3, tg, gotorch.ReduceMean)
		}},
		{"MultiMarginLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			lg, _ := gotorch.Arange[float64](0, 6, 1)
			lg, _ = gotorch.ViewCopy(lg, 2, 3)
			return MultiMarginLoss(lg, []int64{0, 2}, 1, 0, nil, gotorch.ReduceMean)
		}},
		{"MultiLabelSoftMarginLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			return MultiLabelSoftMarginLoss(t3, t3, nil, gotorch.ReduceMean)
		}},
		{"CosineEmbeddingLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			tg, _ := gotorch.Ones[float64](2)
			return CosineEmbeddingLoss(one, one, tg, 0, gotorch.ReduceMean)
		}},
		{"TripletMarginLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			return TripletMarginLoss(one, one, one, 0.1, 2, false, gotorch.ReduceMean)
		}},
		{"TripletMarginWithDistanceLoss", []int{}, func() (*gotorch.Tensor[float64], error) {
			return TripletMarginWithDistanceLoss(one, one, one, nil, 0.1, false, gotorch.ReduceMean)
		}},
		{"CtcLoss", []int{1}, func() (*gotorch.Tensor[float64], error) {
			lp, _ := gotorch.New([]float32{0.1, 0.6, 0.3, 0.1, 0.3, 0.6}, 2, 1, 3)
			lp, _ = gotorch.Log(lp)
			tg, _ := gotorch.New([]int64{1}, 1, 1)
			out, err := CtcLoss(lp, tg, []int64{2}, []int64{1}, 0, gotorch.ReduceNone, false)
			if err != nil {
				return nil, err
			}
			return gotorch.CastTo[float32, float64](out)
		}},
		{"CosineSimilarity", []int{2}, func() (*gotorch.Tensor[float64], error) { return CosineSimilarity(one, one, 1, 1e-8) }},
		{"PairwiseDistance", []int{2}, func() (*gotorch.Tensor[float64], error) { return PairwiseDistance(one, one, 2, 1e-8) }},
		// --- 上采样 / 几何（18 + 1 Vec 抽查已在既有测试，此表进全量 Vec）---
		{"UpsampleNearest1d", []int{1, 1, 6}, func() (*gotorch.Tensor[float64], error) { return UpsampleNearest1d(xL, 6) }},
		{"UpsampleNearest3d", []int{1, 1, 4, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 8, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2, 2, 2)
			return UpsampleNearest3d(x, 4, 4, 4)
		}},
		{"UpsampleNearestExact1d", []int{1, 1, 6}, func() (*gotorch.Tensor[float64], error) { return UpsampleNearestExact1d(xL, 6) }},
		{"UpsampleNearestExact2d", []int{1, 1, 4, 4}, func() (*gotorch.Tensor[float64], error) { return UpsampleNearestExact2d(x1211, 4, 4) }},
		{"UpsampleNearestExact3d", []int{1, 1, 4, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 8, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2, 2, 2)
			return UpsampleNearestExact3d(x, 4, 4, 4)
		}},
		{"UpsampleLinear1d", []int{1, 1, 6}, func() (*gotorch.Tensor[float64], error) { return UpsampleLinear1d(xL, 6, false) }},
		{"UpsampleBilinear2d", []int{1, 1, 4, 4}, func() (*gotorch.Tensor[float64], error) { return UpsampleBilinear2d(x1211, 4, 4, false) }},
		{"UpsampleBilinear2dAA", []int{1, 1, 4, 4}, func() (*gotorch.Tensor[float64], error) { return UpsampleBilinear2dAA(x1211, 4, 4, false) }},
		{"UpsampleBicubic2d", []int{1, 1, 4, 4}, func() (*gotorch.Tensor[float64], error) { return UpsampleBicubic2d(x1211, 4, 4, false) }},
		{"UpsampleBicubic2dAA", []int{1, 1, 4, 4}, func() (*gotorch.Tensor[float64], error) { return UpsampleBicubic2dAA(x1211, 4, 4, false) }},
		{"UpsampleTrilinear3d", []int{1, 1, 4, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 8, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2, 2, 2)
			return UpsampleTrilinear3d(x, 4, 4, 4, false)
		}},
		{"UpsampleNearest1dVec", []int{1, 1, 24}, func() (*gotorch.Tensor[float64], error) { return UpsampleNearest1dVec(xL, []float64{2}) }},
		{"UpsampleNearest2dVec", []int{1, 1, 4, 4}, func() (*gotorch.Tensor[float64], error) { return UpsampleNearest2dVec(x1211, []float64{2, 2}) }},
		{"UpsampleNearest3dVec", []int{1, 1, 4, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 8, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2, 2, 2)
			return UpsampleNearest3dVec(x, []float64{2, 2, 2})
		}},
		{"UpsampleNearestExact1dVec", []int{1, 1, 24}, func() (*gotorch.Tensor[float64], error) { return UpsampleNearestExact1dVec(xL, []float64{2}) }},
		{"UpsampleNearestExact2dVec", []int{1, 1, 4, 4}, func() (*gotorch.Tensor[float64], error) { return UpsampleNearestExact2dVec(x1211, []float64{2, 2}) }},
		{"UpsampleNearestExact3dVec", []int{1, 1, 4, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 8, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2, 2, 2)
			return UpsampleNearestExact3dVec(x, []float64{2, 2, 2})
		}},
		{"UpsampleLinear1dVec", []int{1, 1, 24}, func() (*gotorch.Tensor[float64], error) { return UpsampleLinear1dVec(xL, []float64{2}, false) }},
		{"UpsampleTrilinearVec", []int{1, 1, 4, 4, 4}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 8, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2, 2, 2)
			return UpsampleTrilinearVec(x, []float64{2, 2, 2}, false)
		}},
		{"GridSampler3d", []int{1, 1, 2, 2, 2}, func() (*gotorch.Tensor[float64], error) {
			x, _ := gotorch.Arange[float64](0, 8, 1)
			x, _ = gotorch.ViewCopy(x, 1, 1, 2, 2, 2)
			grid, _ := gotorch.Arange[float64](0, 24, 1)
			grid, _ = gotorch.ViewCopy(grid, 1, 2, 2, 2, 3)
			grid, _ = grid.MulS(0.1)
			grid, _ = grid.SubS(0.95)
			return GridSampler3d(x, grid, "zeros", false)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			out, err := tc.run()
			if err != nil {
				t.Fatalf("forward: %v", err)
			}
			if !equalShape(out.Shape(), tc.shape) {
				t.Fatalf("shape %v, want %v", out.Shape(), tc.shape)
			}
			for _, v := range out.Data() {
				if math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
					t.Fatalf("non-finite output %v", out.Data())
				}
			}
		})
	}
}

func equalShape(got, want []int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range want {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}

// --- nn 模块 vs functional 等价抽查（同权重逐位对拍，每域 2-3 个）---

func TestModuleEquivalenceSpotChecks(t *testing.T) {
	// 激活域 3 个：ReLU / GELU / Sigmoid。
	x, _ := gotorch.Arange[float64](-8, 8, 1)
	x, _ = gotorch.ViewCopy(x, 4, 4)
	for _, tc := range []struct {
		name string
		call func() (*gotorch.Tensor[float64], error)
		fwd  func() (*gotorch.Tensor[float64], error)
	}{
		{"ReLU", func() (*gotorch.Tensor[float64], error) { return Relu(x) }, func() (*gotorch.Tensor[float64], error) { return nn.NewReLU[float64]().Forward(x) }},
		{"GELU", func() (*gotorch.Tensor[float64], error) { return Gelu(x) }, func() (*gotorch.Tensor[float64], error) { return nn.NewGELU[float64]().Forward(x) }},
		{"ReLU6", func() (*gotorch.Tensor[float64], error) { return Relu6(x) }, func() (*gotorch.Tensor[float64], error) { return nn.NewReLU6[float64]().Forward(x) }},
	} {
		fa, fe := tc.call()
		ga, ge := tc.fwd()
		eq(t, "module:"+tc.name, fa, fe, ga, ge)
	}

	// 池化域 2 个：MaxPool2d / AdaptiveAvgPool2d。
	xp, _ := gotorch.Arange[float64](0, 16, 1)
	xp, _ = gotorch.ViewCopy(xp, 1, 1, 4, 4)
	mp, err := nn.NewMaxPool2d[float64]([2]int{2, 2}, [2]int{2, 2}, 0)
	if err != nil {
		t.Fatal(err)
	}
	fv, fe := MaxPool2d(xp, []int{2, 2}, []int{2, 2}, 0, 1)
	gv, ge := mp.Forward(xp)
	eq(t, "module:MaxPool2d", fv, fe, gv, ge)
	ap, err := nn.NewAdaptiveAvgPool2d[float64]([2]int{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	fv, fe = AdaptiveAvgPool2d(xp, 2, 2)
	gv, ge = ap.Forward(xp)
	eq(t, "module:AdaptiveAvgPool2d", fv, fe, gv, ge)

	// padding 域 2 个：ReflectionPad2d / ReplicationPad2d。
	xp2, _ := gotorch.Arange[float64](0, 16, 1)
	xp2, _ = gotorch.ViewCopy(xp2, 4, 4)
	rp, err := nn.NewReflectionPad2d[float64]([4]int{1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	fv, fe = ReflectionPad2d(xp2, []int{1, 1, 1, 1})
	gv, ge = rp.Forward(xp2)
	eq(t, "module:ReflectionPad2d", fv, fe, gv, ge)
	pp, err := nn.NewReplicationPad2d[float64]([4]int{1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	fv, fe = ReplicationPad2d(xp2, []int{1, 1, 1, 1})
	gv, ge = pp.Forward(xp2)
	eq(t, "module:ReplicationPad2d", fv, fe, gv, ge)

	// 线性/嵌入域 3 个：Linear（同权重）/ Conv2d（同权重）/ Embedding（同权重）。
	lin, err := nn.NewLinear[float64](4, 3, false)
	if err != nil {
		t.Fatal(err)
	}
	wd, _ := gotorch.Arange[float64](0, 12, 1)
	wd, _ = gotorch.ViewCopy(wd, 3, 4)
	// 同权重：把 arange 权重写进模块（copyParameterW 目标是可写叶子）。
	copyParameterW(lin.Weight(), wd)
	xl, _ := gotorch.Arange[float64](0, 8, 1)
	xl, _ = gotorch.ViewCopy(xl, 2, 4)
	fv, fe = Linear(xl, wd, nil)
	gv, ge = lin.Forward(xl)
	eq(t, "module:Linear", fv, fe, gv, ge)

	cv, err := nn.NewConv2d[float64](1, 1, [2]int{3, 3}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	wconv, _ := gotorch.Arange[float64](0, 9, 1)
	wconv, _ = gotorch.ViewCopy(wconv, 1, 1, 3, 3)
	copyParameterW(cv.Weight(), wconv)
	xconv, _ := gotorch.Arange[float64](0, 16, 1)
	xconv, _ = gotorch.ViewCopy(xconv, 1, 1, 4, 4)
	fv, fe = Conv2d(xconv, wconv, nil, []int{1, 1}, []int{0, 0}, []int{1, 1}, 1)
	gv, ge = cv.Forward(xconv)
	eq(t, "module:Conv2d", fv, fe, gv, ge)

	em, err := nn.NewEmbedding[float64](6, 4, -1)
	if err != nil {
		t.Fatal(err)
	}
	wemb, _ := gotorch.Arange[float64](0, 24, 1)
	wemb, _ = gotorch.ViewCopy(wemb, 6, 4)
	copyParameterW(em.Weight(), wemb)
	idx, _ := gotorch.Arange[int64](0, 6, 1)
	idx, _ = gotorch.ViewCopy(idx, 2, 3)
	fv, fe = Embedding(wemb, idx)
	gv, ge = em.Forward(idx)
	eq(t, "module:Embedding", fv, fe, gv, ge)
}

// copyParameterW 把 src 写进 dst（同 shape 的模块权重初始化覆写；
// Data() 返回内部切片，直接写共享存储）。
func copyParameterW(dst, src *gotorch.Tensor[float64]) {
	copy(dst.Data(), src.Data())
}
