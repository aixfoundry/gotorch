package gotorch

// dtype_cplx.go：复数/dtype 桥（原 fft.go 的 dtype helper 段）。root 的
// dtype_ops/alias_thins/linalg/unary_math/tensor_meta 在用，故留 root；
// fft 扩展包经导出形态（CmplxVal 等）调用。

// cmplxVal converts a scalar to complex128 (complex pass-through, real
// promote; half flavors decode via f32).
func CmplxVal[T DType](v T) complex128 {
	switch x := any(v).(type) {
	case complex128:
		return x
	case complex64:
		return complex128(x)
	case float64:
		return complex(x, 0)
	case float32:
		return complex(float64(x), 0)
	case Float16:
		return complex(float64(x.Float32()), 0)
	case BFloat16:
		return complex(float64(x.Float32()), 0)
	default:
		return 0
	}
}

// fromCmplx converts complex128 back to T (real types drop the imag part;
// half destinations encode via f32 RNE like torch's complex→half cast).
func FromCmplx[T DType](c complex128) T {
	switch any(zeroTyped[T]()).(type) {
	case complex128:
		return any(c).(T)
	case complex64:
		return any(complex64(c)).(T)
	case float64:
		return any(real(c)).(T)
	case float32:
		return any(float32(real(c))).(T)
	case Float16:
		return any(f64ToF16(real(c))).(T)
	case BFloat16:
		return any(f64ToBF16(real(c))).(T)
	default:
		return zeroTyped[T]()
	}
}

// isRealType reports whether T is a real (non-complex) dtype.
func IsRealType[T DType]() bool {
	switch any(zeroTyped[T]()).(type) {
	case complex128, complex64:
		return false
	default:
		return true
	}
}

// convertOut maps any input dtype to the requested output dtype C via the
// complex128 kernel value（real→real 直拷、complex→real 落实部，torch 同）.
// C == complex128（any 相等判定）时返回原张量保图；跨 dtype 是数据变换，
// 图上梯度由各算子自身的图节点（fftND/promote/内核）回传.
func ConvertOut[In, C DType](x *Tensor[In]) (*Tensor[C], error) {
	var zeroIn In
	var zeroC C
	if any(zeroIn) == any(zeroC) {
		return any(x).(*Tensor[C]), nil
	}
	out := &Tensor[C]{Impl: &TensorImpl[C]{Data: make([]C, x.Impl.Numel)}}
	_ = out.Impl.SetSizesAndStrides(x.Impl.Sizes, nil)
	for i := range x.Impl.Numel {
		out.Impl.Data[i] = fromCmplx[C](cmplxVal(flatValue(x, i)))
	}
	return out, nil
}

// cmplxVal is the package-internal spelling of CmplxVal (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func cmplxVal[T DType](v T) complex128 {
	return CmplxVal[T](v)
}

// fromCmplx is the package-internal spelling of FromCmplx (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func fromCmplx[T DType](c complex128) T {
	return FromCmplx[T](c)
}

// isRealType is the package-internal spelling of IsRealType (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func isRealType[T DType]() bool {
	return IsRealType[T]()
}

// convertOut is the package-internal spelling of ConvertOut (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func convertOut[In, C DType](x *Tensor[In]) (*Tensor[C], error) {
	return ConvertOut[In, C](x)
}
