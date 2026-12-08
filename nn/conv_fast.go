package nn

import "github.com/aixfoundry/gotorch"

// Shared GEMM kernels for the conv2d backward and the ConvTranspose2d
// forward. Both contract the k² tap loop into matrix work:
//
//	col[ci,tap,p] = Σ_r wd[(r·C+ci)·kk+tap]·src[r,p]        (row-axpy GEMM)
//	dst[ci, y·sH−pH+kh·dH, x·sW−pW+kw·dW] += col[ci,tap,(y,x)]  (col2im)
//
// src [n,R,oh,ow], dst [n,C,inH,inW]. The (r·C+ci) weight index covers both
// callers without reordering: conv2d's weight [oc,ic,kH·kW] supplies the
// transposed copy (r=oc, C=ic), the ConvTranspose2d torch-order weight
// [ic,oc,kH·kW] is read directly (r=ic, C=oc). The contraction row-axpy
// goes through colAxpyF32 (simd builds: MulAdd vector loop; see
// conv_axpy_simd.go — routing through root MatMul instead regresses the
// default build ~1.8× because mmLoop strides over the Wᵀ view).
// Benchmarks: BenchmarkConv2dBackward / BenchmarkConvTranspose2d.

// convGradInput runs the shared GEMM+col2im above.
func convGradInput(wd, src []float32, n, C, R, inH, inW, oh, ow, kH, kW, sH, sW, pH, pW, dH, dW int) []float32 {
	kk := kH * kW
	cols := oh * ow
	dst := make([]float32, n*C*inH*inW)
	col := make([]float32, C*kk*cols)
	for nI := range n {
		srcRows := src[nI*R*cols : (nI+1)*R*cols]
		for r := range R {
			srow := srcRows[r*cols : (r+1)*cols]
			for ci := range C {
				wBase := (r*C + ci) * kk
				for tap := range kk {
					wv := wd[wBase+tap]
					if wv == 0 {
						continue
					}
					colAxpyF32(col[(ci*kk+tap)*cols:(ci*kk+tap+1)*cols], srow, wv)
				}
			}
		}
		// col2im: contiguous col rows scattered-add into dst (no FMA —
		// the k² contraction already happened in the GEMM).
		for ci := range C {
			dbase := dst[(nI*C+ci)*inH*inW : (nI*C+ci+1)*inH*inW]
			for tap := range kk {
				kh, kw := tap/kW, tap%kW
				crow := col[(ci*kk+tap)*cols : (ci*kk+tap+1)*cols]
				for y := range oh {
					iy := y*sH - pH + kh*dH
					if iy < 0 || iy >= inH {
						continue
					}
					for x := range ow {
						ix := x*sW - pW + kw*dW
						if ix < 0 || ix >= inW {
							continue
						}
						dbase[iy*inW+ix] += crow[y*ow+x]
					}
				}
			}
		}
	}
	return dst
}

// convWeightGrad computes gw [oc, ic, kH, kW] = Σ_batch g @ xcolᵀ:
// gw[ocI,icI,tap] = Σ_p g[nI,ocI,p]·xcol[(icI,tap),p] with xcol in the im2col
// layout [ic·kH·kW, oh·ow]. The oh·ow contraction runs as contiguous dot
// products instead of the old O(N·oH·oW·oc·ic·k²) 4-strided scatter.
func convWeightGrad(gd []float32, x *gotorch.Tensor[float32], c *Conv2d) []float32 {
	s := x.Shape()
	n, ic, inH, inW := s[0], s[1], s[2], s[3]
	kH, kW := c.KernelSize[0], c.KernelSize[1]
	sH, sW := c.Stride[0], c.Stride[1]
	pH, pW := c.Padding[0], c.Padding[1]
	dH, dW := c.Dilation[0], c.Dilation[1]
	oh, ow := c.outDim(inH, kH, sH, pH, dH), c.outDim(inW, kW, sW, pW, dW)
	oc := c.OutChannels
	kk := kH * kW
	cols := oh * ow
	xd := x.Data()
	xcol := make([]float32, ic*kk*cols)
	gw := make([]float32, oc*ic*kk)
	for nI := range n {
		// im2col for this sample: xcol [(ic,tap), p]
		for i := range oh {
			for j := range ow {
				outCol := i*ow + j
				for icI := range ic {
					for khI := range kH {
						yIn := i*sH - pH + khI*dH
						if yIn < 0 || yIn >= inH {
							continue
						}
						for kwI := range kW {
							xIn := j*sW - pW + kwI*dW
							if xIn < 0 || xIn >= inW {
								continue
							}
							xcol[((icI*kH+khI)*kW+kwI)*cols+outCol] =
								xd[(nI*ic+icI)*inH*inW+yIn*inW+xIn]
						}
					}
				}
			}
		}
		// gw[ocI,icI,tap] += dot(g[nI,ocI], xcol[icI,tap])
		for ocI := range oc {
			grow := gd[(nI*oc+ocI)*cols : (nI*oc+ocI+1)*cols]
			for icI := range ic {
				for tap := range kk {
					xr := xcol[(icI*kk+tap)*cols : (icI*kk+tap+1)*cols]
					var d float32
					for p := range cols {
						d += grow[p] * xr[p]
					}
					gw[(ocI*ic+icI)*kk+tap] += d
				}
			}
		}
	}
	return gw
}
