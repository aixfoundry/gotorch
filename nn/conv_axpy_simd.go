//go:build goexperiment.simd

package nn

import "simd"

// colAxpyF32 is the float32 specialization of the convGradInput contraction
// row-axpy (crow[p] += wv·srow[p]) on the simd build: the plain loop
// compiles to scalar FMA-free MULSS/ADDSS here (default builds do not
// auto-FMA this loop) and was the ConvTranspose2d forward regression
// (~1.35× vs default; the root MatMul fast path is not usable because mmLoop
// strides over the Wᵀ view on default builds, ~1.8× there). The vector form
// is Mul+Add two-rounding (VMULPS/VADDPS, per-lane RNE == scalar
// MULSS/ADDSS 序); MulAdd/VFMADD213 is forbidden — fused rounding differs
// bitwise from the scalar two-round sequence (fastpath.go 条文 4, pinned in
// conv_axpy_simd_test.go). Generic callers reach this through axpyT's
// float32 branch, keeping the benchmarked f32 GEMM path unchanged.
func colAxpyF32(crow, srow []float32, wv float32) {
	var z simd.Float32s
	vl := z.Len()
	w := simd.BroadcastFloat32s(wv)
	p := 0
	for ; p+vl <= len(crow); p += vl {
		c := simd.LoadFloat32s(crow[p:])
		c.Add(w.Mul(simd.LoadFloat32s(srow[p:]))).Store(crow[p : p+vl])
	}
	if p < len(crow) {
		cv, _ := simd.LoadFloat32sPart(crow[p:len(crow)])
		sv, _ := simd.LoadFloat32sPart(srow[p:len(srow)])
		cv.Add(w.Mul(sv)).StorePart(crow[p:len(crow)])
	}
}
