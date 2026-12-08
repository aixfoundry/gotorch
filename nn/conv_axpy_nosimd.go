//go:build !goexperiment.simd

package nn

// colAxpyF32 is the no-SIMD fallback of conv_axpy_simd.go: the plain
// accumulation loop (the default-build compiler auto-FMAs it; routing the
// contraction through root MatMul regressed this build ~1.8×, see
// conv_fast.go).
func colAxpyF32(crow, srow []float32, wv float32) {
	for p := range crow {
		crow[p] += wv * srow[p]
	}
}
