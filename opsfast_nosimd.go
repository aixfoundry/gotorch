//go:build !goexperiment.simd

package gotorch

// binaryOpFast is the no-SIMD fallback: it never handles the call, so the
// scalar broadcast loop in binaryOp always runs.
func binaryOpFast[T DType](dst, a, b *Tensor[T], op binOpCode) (*Tensor[T], bool) {
	return nil, false
}

// mmFast is the no-SIMD fallback: mmLoop always runs.
func mmFast[F float32 | float64](out, ad, bd []F, d mmDims) bool { return false }

// mmFastRange is the no-SIMD fallback for the parallel wrapper: the caller
// falls back to the scalar range loop.
func mmFastRange[F float32 | float64](out, ad, bd []F, d mmDims, lo, hi int) bool { return false }
