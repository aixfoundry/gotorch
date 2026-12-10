package gotorch

import "fmt"

// fft_methods.go：fftshift 家族的 Tensor 方法形态（Go 规范：方法必须定义在
// 类型所属包，故随 Tensor 留在 root；包函数形态与 FFT 内核在 gotorch/fft）。

// FftShift rolls the zero-frequency bin to the center of each dim
// (aten::fft_fftshift; dims 空为全体). Backward = IfftShift（Roll 互逆免费）.
func (t *Tensor[T]) FftShift(dims []int) (*Tensor[T], error) {
	return fftShiftLike(t, dims, 1, "FftShift")
}

// IfftShift is the inverse of FftShift (aten::fft_ifftshift).
func (t *Tensor[T]) IfftShift(dims []int) (*Tensor[T], error) {
	return fftShiftLike(t, dims, -1, "IfftShift")
}

// fftShiftLike shifts each dim by +n/2 (or -n/2 when dir<0), 组合 Roll 的
// backward（shift 取反）免费获得梯度.
func fftShiftLike[T DType](t *Tensor[T], dims []int, dir int, name string) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	if len(dims) == 0 {
		for i := range n {
			dims = append(dims, i)
		}
	}
	shifts := make([]int, len(dims))
	for i, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: %s dim %d of rank %d", ErrDimInvalid, name, d, n)
		}
		shifts[i] = dir * (t.Impl.Sizes[j] / 2)
	}
	return t.Roll(shifts, dims)
}
