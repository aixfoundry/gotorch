package fft

import gotorch "github.com/aixfoundry/gotorch"

// --- FFT（双类型参数显式，沿基础算子约定） ---

// FftOut writes the DFT into dst (aten::fft_fft.out; dst complex).
func FftOut[T, C gotorch.DType](dst *gotorch.Tensor[C], t *gotorch.Tensor[T], dim int, norm string) error {
	return gotorch.OutWrite("fft_fft.out", dst, func() (*gotorch.Tensor[C], error) { return Fft[T, C](t, dim, norm) })
}

// Fft2Out writes the 2-D DFT into dst (aten::fft_fft2.out).
func Fft2Out[T, C gotorch.DType](dst *gotorch.Tensor[C], t *gotorch.Tensor[T], dims []int, norm string) error {
	return gotorch.OutWrite("fft_fft2.out", dst, func() (*gotorch.Tensor[C], error) { return Fft2[T, C](t, dims, norm) })
}

// FftFreqOut writes the DFT sample frequencies into dst
// (aten::fft_fftfreq.out).
func FftFreqOut[T gotorch.Float](dst *gotorch.Tensor[T], n int, d float64) error {
	return gotorch.OutWrite("fft_fftfreq.out", dst, func() (*gotorch.Tensor[T], error) { return FftFreq[T](n, d) })
}

// FftNOut writes the N-D DFT into dst (aten::fft_fftn.out).
func FftNOut[T, C gotorch.DType](dst *gotorch.Tensor[C], t *gotorch.Tensor[T], dims []int, norm string) error {
	return gotorch.OutWrite("fft_fftn.out", dst, func() (*gotorch.Tensor[C], error) { return FftN[T, C](t, dims, norm) })
}

// HfftOut writes the inverse one-sided real FFT into dst
// (aten::fft_hfft.out; dst real).
func HfftOut[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dim int, norm string) error {
	return gotorch.OutWrite("fft_hfft.out", dst, func() (*gotorch.Tensor[C], error) { return Hfft[T, C](x, dim, norm) })
}

// Hfft2Out writes the 2-D inverse one-sided real FFT into dst
// (aten::fft_hfft2.out).
func Hfft2Out[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dims []int, norm string) error {
	return gotorch.OutWrite("fft_hfft2.out", dst, func() (*gotorch.Tensor[C], error) { return Hfft2[T, C](x, dims, norm) })
}

// HfftnOut writes the N-D inverse one-sided real FFT into dst
// (aten::fft_hfftn.out; s 为输出截断长度).
func HfftnOut[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dims []int, norm string, s []int) error {
	return gotorch.OutWrite("fft_hfftn.out", dst, func() (*gotorch.Tensor[C], error) { return Hfftn[T, C](x, dims, norm, s) })
}

// IfftOut writes the inverse DFT into dst (aten::fft_ifft.out).
func IfftOut[T, C gotorch.DType](dst *gotorch.Tensor[C], t *gotorch.Tensor[T], dim int, norm string) error {
	return gotorch.OutWrite("fft_ifft.out", dst, func() (*gotorch.Tensor[C], error) { return Ifft[T, C](t, dim, norm) })
}

// Ifft2Out writes the 2-D inverse DFT into dst (aten::fft_ifft2.out).
func Ifft2Out[T, C gotorch.DType](dst *gotorch.Tensor[C], t *gotorch.Tensor[T], dims []int, norm string) error {
	return gotorch.OutWrite("fft_ifft2.out", dst, func() (*gotorch.Tensor[C], error) { return Ifft2[T, C](t, dims, norm) })
}

// IfftNOut writes the N-D inverse DFT into dst (aten::fft_ifftn.out).
func IfftNOut[T, C gotorch.DType](dst *gotorch.Tensor[C], t *gotorch.Tensor[T], dims []int, norm string) error {
	return gotorch.OutWrite("fft_ifftn.out", dst, func() (*gotorch.Tensor[C], error) { return IfftN[T, C](t, dims, norm) })
}

// IHfftOut writes the one-sided forward real FFT into dst
// (aten::fft_ihfft.out; dst complex).
func IHfftOut[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dim int, norm string) error {
	return gotorch.OutWrite("fft_ihfft.out", dst, func() (*gotorch.Tensor[C], error) { return IHfft[T, C](x, dim, norm) })
}

// IHfft2Out writes the 2-D one-sided forward real FFT into dst
// (aten::fft_ihfft2.out).
func IHfft2Out[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dims []int, norm string) error {
	return gotorch.OutWrite("fft_ihfft2.out", dst, func() (*gotorch.Tensor[C], error) { return IHfft2[T, C](x, dims, norm) })
}

// IHfftnOut writes the N-D one-sided forward real FFT into dst
// (aten::fft_ihfftn.out).
func IHfftnOut[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dims []int, norm string) error {
	return gotorch.OutWrite("fft_ihfftn.out", dst, func() (*gotorch.Tensor[C], error) { return IHfftn[T, C](x, dims, norm) })
}

// IrfftOut writes the one-sided inverse real FFT into dst
// (aten::fft_irfft.out; dst real).
func IrfftOut[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dim int, norm string) error {
	return gotorch.OutWrite("fft_irfft.out", dst, func() (*gotorch.Tensor[C], error) { return Irfft[T, C](x, dim, norm) })
}

// Irfft2Out writes the 2-D one-sided inverse real FFT into dst
// (aten::fft_irfft2.out; s 为输出截断长度).
func Irfft2Out[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dims []int, norm string, s []int) error {
	return gotorch.OutWrite("fft_irfft2.out", dst, func() (*gotorch.Tensor[C], error) { return Irfft2[T, C](x, dims, norm, s) })
}

// IrfftnOut writes the N-D one-sided inverse real FFT into dst
// (aten::fft_irfftn.out).
func IrfftnOut[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dims []int, norm string, s []int) error {
	return gotorch.OutWrite("fft_irfftn.out", dst, func() (*gotorch.Tensor[C], error) { return Irfftn[T, C](x, dims, norm, s) })
}

// RfftOut writes the one-sided forward real FFT into dst
// (aten::fft_rfft.out; dst complex).
func RfftOut[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dim int, norm string) error {
	return gotorch.OutWrite("fft_rfft.out", dst, func() (*gotorch.Tensor[C], error) { return Rfft[T, C](x, dim, norm) })
}

// Rfft2Out writes the 2-D one-sided forward real FFT into dst
// (aten::fft_rfft2.out).
func Rfft2Out[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dims []int, norm string) error {
	return gotorch.OutWrite("fft_rfft2.out", dst, func() (*gotorch.Tensor[C], error) { return Rfft2[T, C](x, dims, norm) })
}

// RfftFreqOut writes the one-sided sample frequencies into dst
// (aten::fft_rfftfreq.out).
func RfftFreqOut[T gotorch.Float](dst *gotorch.Tensor[T], n int, d float64) error {
	return gotorch.OutWrite("fft_rfftfreq.out", dst, func() (*gotorch.Tensor[T], error) { return RfftFreq[T](n, d) })
}

// RfftnOut writes the N-D one-sided forward real FFT into dst
// (aten::fft_rfftn.out).
func RfftnOut[T, C gotorch.DType](dst *gotorch.Tensor[C], x *gotorch.Tensor[T], dims []int, norm string) error {
	return gotorch.OutWrite("fft_rfftn.out", dst, func() (*gotorch.Tensor[C], error) { return Rfftn[T, C](x, dims, norm) })
}
