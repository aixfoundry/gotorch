package nn

import "github.com/aixfoundry/gotorch"

// Shared GEMM kernels for the conv2d backward, the ConvTranspose2d forward
// and the ConvTranspose3d forward. All contract the k^d tap loop into matrix
// work:
//
//	col[ci,tap,p] = Σ_r wd[(r·C+ci)·kk+tap]·src[r,p]        (row-axpy GEMM)
//	dst[ci, y·sH−pH+kh·dH, x·sW−pW+kw·dW] += col[ci,tap,(y,x)]  (col2im)
//
// src [n,R,oh,ow], dst [n,C,inH,inW]. The (r·C+ci) weight index covers both
// callers without reordering: conv2d's weight [oc,ic,kH·kW] supplies the
// transposed copy (r=oc, C=ic), the ConvTranspose2d/3d torch-order weight
// [ic,oc,k…] is read directly (r=ic, C=oc). The contraction row-axpy
// goes through colAxpyF32 (simd builds: Mul+Add vector loop; see
// conv_axpy_simd.go — routing through root MatMul instead regresses the
// default build ~1.8× because mmLoop strides over the Wᵀ view).
// Benchmarks: BenchmarkConv2dBackward / BenchmarkConvTranspose2d /
// BenchmarkConvTranspose3d (conv3d_groups_test.go).

// convGradInput runs the shared GEMM+col2im above.
func convGradInput[T gotorch.DType](wd, src []T, n, C, R, inH, inW, oh, ow, kH, kW, sH, sW, pH, pW, dH, dW int) []T {
	kk := kH * kW
	cols := oh * ow
	dst := make([]T, n*C*inH*inW)
	col := make([]T, C*kk*cols)
	for nI := range n {
		clear(col)
		srcRows := src[nI*R*cols : (nI+1)*R*cols]
		for r := range R {
			srow := srcRows[r*cols : (r+1)*cols]
			for ci := range C {
				wBase := (r*C + ci) * kk
				for tap := range kk {
					wv := wd[wBase+tap]
					if wv == zeroT[T]() {
						continue
					}
					axpyT(col[(ci*kk+tap)*cols:(ci*kk+tap+1)*cols], srow, wv)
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
						dbase[iy*inW+ix] = tAdd(dbase[iy*inW+ix], crow[y*ow+x])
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
func convWeightGrad[T gotorch.DType](gd []T, x *gotorch.Tensor[T], c *Conv2d[T]) []T {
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
	xcol := make([]T, ic*kk*cols)
	gw := make([]T, oc*ic*kk)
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
					gw[(ocI*ic+icI)*kk+tap] = tAdd(gw[(ocI*ic+icI)*kk+tap], dotT(grow, xr))
				}
			}
		}
	}
	return gw
}

// convGradInput3d is convGradInput generalized to 3 dims: the kD·kH·kW tap
// loop contracts into the same row-axpy GEMM
//
//	col[ci,tap,p] = Σ_r wd[(r·C+ci)·kk+tap]·src[r,p]     (p = src positions)
//
// and col2im scatters each col row from src position p=(z,y,x) to the dst
// cell p·s−p+tap·d. Same callers' weight-order trick: ConvTranspose3d's
// torch-order weight [inC, outC/g, kD·kH·kW] is read directly with
// C=outC/g, R=inC/g. src [n,R,inD,inH,inW], dst [n,C,oD,oH,oW].
func convGradInput3d[T gotorch.DType](wd, src []T, n, C, R, oD, oH, oW, inD, inH, inW, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW int) []T {
	kk := kD * kH * kW
	cols := inD * inH * inW // GEMM columns = src spatial positions
	opp := oD * oH * oW
	dst := make([]T, n*C*opp)
	col := make([]T, C*kk*cols)
	for nI := range n {
		clear(col)
		srcRows := src[nI*R*cols : (nI+1)*R*cols]
		for r := range R {
			srow := srcRows[r*cols : (r+1)*cols]
			for ci := range C {
				wBase := (r*C + ci) * kk
				for tap := range kk {
					wv := wd[wBase+tap]
					if wv == zeroT[T]() {
						continue
					}
					axpyT(col[(ci*kk+tap)*cols:(ci*kk+tap+1)*cols], srow, wv)
				}
			}
		}
		// col2im: contiguous col rows scattered-add into dst (no FMA —
		// the k³ contraction already happened in the GEMM).
		for ci := range C {
			dbase := dst[(nI*C+ci)*opp : (nI*C+ci+1)*opp]
			for tap := range kk {
				kd, kh, kw := tap/(kH*kW), (tap/kW)%kH, tap%kW
				crow := col[(ci*kk+tap)*cols : (ci*kk+tap+1)*cols]
				for z := range inD {
					oz := z*sD - pD + kd*dD
					if oz < 0 || oz >= oD {
						continue
					}
					for y := range inH {
						oy := y*sH - pH + kh*dH
						if oy < 0 || oy >= oH {
							continue
						}
						outRow := oz*oH*oW + oy*oW
						for x := range inW {
							ox := x*sW - pW + kw*dW
							if ox < 0 || ox >= oW {
								continue
							}
							p := z*inH*inW + y*inW + x
							dbase[outRow+ox] = tAdd(dbase[outRow+ox], crow[p])
						}
					}
				}
			}
		}
	}
	return dst
}
