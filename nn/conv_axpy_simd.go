//go:build goexperiment.simd

package nn

import "simd"

// colAxpyF32 is the float32 specialization of the convGradInput contraction
// row-axpy (crow[p] += wv·srow[p]) on the simd build: the plain loop
// compiles to scalar FMA here and was the ConvTranspose2d forward regression
// (~1.35× vs default; the root MatMul fast path is not usable because mmLoop
// strides over the Wᵀ view on default builds, ~1.8× there). fma.MulAdd keeps
// crow in registers. Generic callers reach this through axpyT's float32
// branch, keeping the benchmarked f32 GEMM path unchanged.
func colAxpyF32(crow, srow []float32, wv float32) {
	var z simd.Float32s
	vl := z.Len()
	w := simd.BroadcastFloat32s(wv)
	p := 0
	for ; p+vl <= len(crow); p += vl {
		c := simd.LoadFloat32s(crow[p:])
		w.MulAdd(simd.LoadFloat32s(srow[p:]), c).Store(crow[p:])
	}
	if p < len(crow) {
		cv, _ := simd.LoadFloat32sPart(crow[p:len(crow)])
		sv, _ := simd.LoadFloat32sPart(srow[p:len(srow)])
		w.MulAdd(sv, cv).StorePart(crow[p:len(crow)])
	}
}
