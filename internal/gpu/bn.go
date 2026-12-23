package gpu

import (
	"math"
	"unsafe"
)

// BatchNorm GPU 内核（gen_conv_pool_bn 快照，全标量参数无 struct）：
// NCHW/NCL 折叠为 (outerSize, C, innerStride)——c=(idx/innerStride)%C。
// train_stats 产出 biased var（torch normalize 约定）；running stats 的
// unbiased 换算与宿主更新由 nn 层负责（running buffers 留宿主）。

func bnGrid(total uint64) [3]uint32 {
	return [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}
}

// BatchNormTrainStatsF32 逐 channel biased mean/var（grid=C）。
func BatchNormTrainStatsF32(x, mean, varOut DevicePtr, outerSize, c, innerStride int) error {
	if err := ensureConvModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convMod, "batchnorm_train_stats_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&mean), unsafe.Pointer(&varOut),
		unsafe.Pointer(&outerSize), unsafe.Pointer(&c), unsafe.Pointer(&innerStride),
	}
	return Launch(fn, [3]uint32{uint32(c), 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// BatchNormInferF32 归一化：out = scale·(x−mean)/√(var+eps)+offset。
// scale/offset 传常量向量即纯 normalize。
func BatchNormInferF32(x, scale, offset, mean, varIn, out DevicePtr, total, c, innerStride int, eps float64) error {
	if err := ensureConvModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convMod, "batchnorm_infer_f32")
	if err != nil {
		return err
	}
	epsBits := math.Float32bits(float32(eps))
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&scale), unsafe.Pointer(&offset),
		unsafe.Pointer(&mean), unsafe.Pointer(&varIn), unsafe.Pointer(&out),
		unsafe.Pointer(&total), unsafe.Pointer(&c), unsafe.Pointer(&innerStride),
		unsafe.Pointer(&epsBits),
	}
	return Launch(fn, bnGrid(uint64(total)), [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// BatchNormGradStatsF32 dγ/dβ：dγ=Σ dy·x̂，dβ=Σ dy（grid=C）。
func BatchNormGradStatsF32(x, mean, varIn, dy, gradScale, gradOffset DevicePtr, outerSize, c, innerStride int, eps float64) error {
	if err := ensureConvModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convMod, "batchnorm_grad_stats_f32")
	if err != nil {
		return err
	}
	epsBits := math.Float32bits(float32(eps))
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&mean), unsafe.Pointer(&varIn),
		unsafe.Pointer(&dy), unsafe.Pointer(&gradScale), unsafe.Pointer(&gradOffset),
		unsafe.Pointer(&outerSize), unsafe.Pointer(&c), unsafe.Pointer(&innerStride),
		unsafe.Pointer(&epsBits),
	}
	return Launch(fn, [3]uint32{uint32(c), 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// BatchNormGradInputF32 dx（吃 grad_stats 的产出，grid=total/256）。
func BatchNormGradInputF32(x, scale, mean, varIn, dy, gradScale, gradOffset, dx DevicePtr, total, c, innerStride int, eps float64) error {
	if err := ensureConvModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convMod, "batchnorm_grad_input_f32")
	if err != nil {
		return err
	}
	epsBits := math.Float32bits(float32(eps))
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&scale), unsafe.Pointer(&mean),
		unsafe.Pointer(&varIn), unsafe.Pointer(&dy),
		unsafe.Pointer(&gradScale), unsafe.Pointer(&gradOffset), unsafe.Pointer(&dx),
		unsafe.Pointer(&total), unsafe.Pointer(&c), unsafe.Pointer(&innerStride),
		unsafe.Pointer(&epsBits),
	}
	return Launch(fn, bnGrid(uint64(total)), [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}
