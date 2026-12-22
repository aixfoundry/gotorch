//go:build !goexperiment.simd

package gotorch

// binaryOpFast is the no-SIMD fallback: it never handles the call, so the
// scalar broadcast loop in binaryOp always runs.
func binaryOpFast[T DType](dst, a, b *Tensor[T], op binOpCode) (*Tensor[T], bool) {
	return nil, false
}

// mmFast is the no-SIMD fallback: mmLoop always runs.
func mmFast[F float32 | float64](out, ad, bd []F, d mmDims) bool { return false }

// unaryFast is the no-SIMD fallback: the scalar unary lambda always runs.
func unaryFast[T DType](t *Tensor[T], op unOpCode, lo, hi T) (*Tensor[T], bool) {
	return nil, false
}

// mmFastRange is the no-SIMD fallback for the parallel wrapper: the caller
// falls back to the scalar range loop.
func mmFastRange[F float32 | float64](out, ad, bd []F, d mmDims, lo, hi int) bool { return false }

// mmFastBlockRange is the no-SIMD fallback for the 2D-tile parallel split:
// the caller runs the scalar block kernel when this returns false.
func mmFastBlockRange[F float32 | float64](out, ad, bd []F, d mmDims, lo, hi, clo, chi int) bool {
	return false
}

// binFastRange is the no-SIMD fallback for the elementwise parallel wrapper:
// the caller falls back to the scalar range loop.
func binFastRange[F float32 | float64](dst, a, b []F, op binOpCode, lo, hi int) bool { return false }

// addReluF32Range/addReluF64Range are the no-SIMD fallbacks of the fused
// AddRelu tier: this build has no fused kernel, so the negotiation declines
// untouched (fastpath.go 契约条文 2) and AddRelu runs the recorded
// Add+Relu composite.
func addReluF32Range(dst, a, b []float32, lo, hi int) bool { return false }
func addReluF64Range(dst, a, b []float64, lo, hi int) bool { return false }
