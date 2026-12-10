package gotorch

// out_dual.go：out= 双输出收口批（前批跳过的多输出项）。约定：XxxOut(dst1,
// dst2…, <基础算子参数>) error，各 dst 按基础算子返回序对应（值在前、
// indices/int64 特例随后），复用根包 outInto（nil/形状/连续校验 + 拷入）。
// 仅包级函数（out= 缓冲写入 API 变体，双形态豁免沿 out_math.go 裁量）。
// torch 2.12.1 探针钉值随各条注明。

// AminmaxOut writes the (min, max) pair into dstMin/dstMax
// (aten::aminmax.out；dim==aminmaxNoDim 请求全局归约，0-dim 输出).
func AminmaxOut[T DType](dstMin, dstMax, t *Tensor[T], dim int, keepDim bool) error {
	mn, mx, err := Aminmax(t, dim, keepDim)
	if err != nil {
		return err
	}
	if _, err := outInto(dstMin, mn); err != nil {
		return err
	}
	_, err = outInto(dstMax, mx)
	return err
}

// CummaxOut writes the (values, indices) running maximum into dstV/dstI
// (aten::cummax.out; indices int64, plain data).
func CummaxOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], t *Tensor[T], dim int) error {
	v, i, err := CumMax(t, dim)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}

// CumminOut writes the (values, indices) running minimum into dstV/dstI
// (aten::cummin.out; indices int64, plain data).
func CumminOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], t *Tensor[T], dim int) error {
	v, i, err := CumMin(t, dim)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}

// SvdOut writes the (U, S, Vh) factorization into the three dsts
// (aten::linalg_svd.out；fullMatrices=false 精简形态).
func SvdOut[T DType](dstU, dstS, dstVh, t *Tensor[T], fullMatrices bool) error {
	u, s, vh, err := Svd(t, fullMatrices)
	if err != nil {
		return err
	}
	if _, err := outInto(dstU, u); err != nil {
		return err
	}
	if _, err := outInto(dstS, s); err != nil {
		return err
	}
	_, err = outInto(dstVh, vh)
	return err
}

// FrexpOut writes the (mantissa, exponent) split into dstM/dstE
// (aten::frexp.out; exponent int64 特例；torch 返回 int32，仓库约定 int64).
func FrexpOut[T DType](dstM *Tensor[T], dstE *Tensor[int64], t *Tensor[T]) error {
	m, e, err := Frexp(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dstM, m); err != nil {
		return err
	}
	_, err = outInto(dstE, e)
	return err
}

// FractionalMaxPool3dOut writes the (values, indices) fractional pool pair
// into dstV/dstI (aten::fractional_max_pool3d.out; indices per-plane flat
// int64；W42 内核 FractionalMaxPool3dWithIndices).
func FractionalMaxPool3dOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], x *Tensor[T], kernel, outputSize []int, randomSamples *Tensor[T]) error {
	v, i, err := FractionalMaxPool3dWithIndices(x, kernel, outputSize, randomSamples)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}

// FractionalMaxPool2dOut writes the (values, indices) fractional pool pair
// into dstV/dstI (aten::fractional_max_pool2d.out；内核
// FractionalMaxPool2dWithIndices，本批 functional_audit.go 补).
func FractionalMaxPool2dOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], x *Tensor[T], kernel, outputSize []int, randomSamples *Tensor[T]) error {
	v, i, err := FractionalMaxPool2dWithIndices(x, kernel, outputSize, randomSamples)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}

// AdaptiveMaxPool2dWithIndicesOut writes the (values, indices) adaptive
// pool pair into dstV/dstI (aten::adaptive_max_pool2d.out + return_indices；
// 内核 AdaptiveMaxPool2dWithIndices).
func AdaptiveMaxPool2dWithIndicesOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], x *Tensor[T], oH, oW int) error {
	v, i, err := AdaptiveMaxPool2dWithIndices(x, oH, oW)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}

// AdaptiveMaxPool3dWithIndicesOut writes the (values, indices) adaptive
// pool pair into dstV/dstI (aten::adaptive_max_pool3d.out +
// return_indices；内核 AdaptiveMaxPool3dWithIndices).
func AdaptiveMaxPool3dWithIndicesOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], x *Tensor[T], oD, oH, oW int) error {
	v, i, err := AdaptiveMaxPool3dWithIndices(x, oD, oH, oW)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}

// TopKOut writes the (values, indices) top-k pair into dstV/dstI
// (aten::topk.out).
func TopKOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], t *Tensor[T], k, dim int) error {
	v, i, err := TopK(t, k, dim)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}

// ModeOut writes the (values, indices) mode pair into dstV/dstI
// (aten::mode.out). 基础 Mode 沿仓库约定保留 dim（out 尺寸 1），torch
// mode.out 去 dim——薄壳 Squeeze(d) 后写回。
func ModeOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], t *Tensor[T], dim int) error {
	v, i, err := Mode(t, dim)
	if err != nil {
		return err
	}
	vs, err := v.Squeeze(normDim(dim, len(t.impl.sizes)))
	if err != nil {
		return err
	}
	is, err := i.Squeeze(normDim(dim, len(t.impl.sizes)))
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, vs); err != nil {
		return err
	}
	_, err = outInto(dstI, is)
	return err
}

// KthValueOut writes the (values, indices) k-th value pair into dstV/dstI
// (aten::kthvalue.out).
func KthValueOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], t *Tensor[T], k, dim int) error {
	v, i, err := KthValue(t, k, dim)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}

// MedianDimOut writes the (values, indices) median.dim pair into dstV/dstI
// (aten::median.dim.out).
func MedianDimOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], t *Tensor[T], dim int, keepDim bool) error {
	v, i, err := MedianDim(t, dim, keepDim)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}

// SortOut writes the (values, indices) sort pair into dstV/dstI
// (aten::sort.out；out_dual 批顺手收口的同族双输出).
func SortOut[T DType](dstV *Tensor[T], dstI *Tensor[int64], t *Tensor[T], dim int, descending bool) error {
	v, i, err := Sort(t, dim, descending)
	if err != nil {
		return err
	}
	if _, err := outInto(dstV, v); err != nil {
		return err
	}
	_, err = outInto(dstI, i)
	return err
}
