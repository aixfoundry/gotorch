package nn

import (
	"sync"

	"github.com/aixfoundry/gotorch"
)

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

// convGradInput runs the shared GEMM+col2im above. Samples write disjoint
// dst ranges, so the sample loop parallelizes over chunks with one reusable
// col buffer per chunk — results are bitwise identical to the serial loop.
func convGradInput[T gotorch.DType](wd, src []T, n, C, R, inH, inW, oh, ow, kH, kW, sH, sW, pH, pW, dH, dW int) []T {
	kk := kH * kW
	cols := oh * ow
	dst := make([]T, n*C*inH*inW)
	perSample := func(nLo, nHi int, col []T) {
		for nI := nLo; nI < nHi; nI++ {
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
	}
	if n > 1 || C*R*kk*cols >= 1<<23 {
		// chunk samples across workers; each chunk owns one col buffer
		// (C·kk·cols elements — chunking keeps the per-worker footprint at
		// one buffer regardless of n). Workload gate: the k² contraction
		// (C·R·kk per sample) pays for the synchronization; the buffer
		// budget caps workers so deep narrow layers don't blow memory.
		workers := min(gotorch.ParallelWorkers(), n)
		colElems := C * kk * cols
		workers = min(workers, max(2<<30/(colElems*4), 1)) // ≤2 GB col buffers
		if n == 1 && (C*R*kk*cols*n < 1<<21 || workers < 2) {
			// single sample: partition the col-row (ci,tap) space instead —
			// each worker owns one reusable col-row slice and folds r in
			// ascending order for its own rows (row-disjoint ⇒ bitwise
			// identical to the serial per-row fold). n==1 only: the row
			// partition folds src[0..cols] (batch 0) — multi-batch must
			// keep the per-sample chunk path.
			workers = min(gotorch.ParallelWorkers(), C*kk/4)
			if workers >= 2 {
				rows := make([]T, C*kk*cols)
				gotorch.ParallelFor(C*kk, func(lo, hi int) {
					col := rows[lo*cols : hi*cols]
					for j := range hi - lo {
						row := col[j*cols : (j+1)*cols]
						ci, tap := (lo+j)/kk, (lo+j)%kk
						for r := range R {
							if wv := wd[(r*C+ci)*kk+tap]; wv != zeroT[T]() {
								axpyT(row, src[r*cols:(r+1)*cols], wv)
							}
						}
					}
				})
				col2im(rows, dst, C, kk, cols, kW, oh, ow, inH, inW, sH, sW, pH, pW, dH, dW)
				return dst
			}
			perSample(0, n, make([]T, colElems))
			return dst
		}
		chunk := (n + workers - 1) / workers
		var wg sync.WaitGroup
		for lo := 0; lo < n; lo += chunk {
			hi := min(lo+chunk, n)
			wg.Go(func() {
				col := make([]T, C*kk*cols)
				perSample(lo, hi, col)
			})
		}
		wg.Wait()
		return dst
	}
	perSample(0, n, make([]T, C*kk*cols))
	return dst
}

// col2im scatters pre-contracted col rows [(ci,tap), oh·ow] into dst
// [n,C,inH,inW] — extracted from perSample so the col-row-partitioned path
// reuses it unchanged.
func col2im[T gotorch.DType](col, dst []T, C, kk, cols, kW, oh, ow, inH, inW, sH, sW, pH, pW, dH, dW int) {
	for nI := range len(dst) / (C * inH * inW) {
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
	gw := make([]T, oc*ic*kk)
	// per-sample im2col in [ic·tap, p] layout (same as the serial loop's
	// per-sample xcol, materialized for all samples so the oc accumulation
	// can parallelize without re-deriving xcol per worker)
	im2One := func(nI int, xcol []T) {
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
	}
	// im2col dominates when ic·k²·cols is large; parallelize its sample
	// loop when there is meaningful work per sample. The materialized
	// xcols keeps the total write traffic identical (each sample written
	// once), unlike re-deriving per oc worker.
	// workload ≥32M MAC and the materialized xcols stay ≤4 GB
	if n*oc*ic*kk*cols >= 1<<25 && n*ic*kk*cols*4 <= 4<<30 {
		xcols := make([][]T, n)
		for nI := range xcols {
			xcols[nI] = make([]T, ic*kk*cols)
		}
		var wg sync.WaitGroup
		for nI := range n {
			wg.Go(func() { im2One(nI, xcols[nI]) })
		}
		wg.Wait()
		// gw accumulation: parallelize over disjoint 4-oc blocks — the
		// cross-lane SIMD kernel (dotCross4) folds 4 oc lanes against each
		// xcol row with the g rows packed [cols][4] per (nI, block); every
		// gw element folds (nI, p) in ascending order, bitwise identical to
		// the serial loop. g packing is amortized: O(4·cols) per block per
		// sample vs ic·kk·cols·4 MAC. Blocked microbench: 3.66× over the
		// scalar dotT wall (BenchmarkConvWeightGradPacking).
		if oc >= 8 {
			rows := ic * kk
			gf, gOK := any(gd).([]float32)
			gwf, wOK := any(gw).([]float32)
			if gOK && wOK {
				ocFull := oc - oc%4 // cross4 needs a full 4-lane block
				gotorch.ParallelFor((ocFull+3)/4, func(lo, thi int) {
					gpt := make([]float32, cols*4)
					var acc [4]float32
					for t := lo; t < thi; t++ {
						oc0 := t * 4
						for nI := range n {
							gbase := (nI*oc + oc0) * cols
							for p := range cols {
								gpt[p*4] = gf[gbase+p]
								gpt[p*4+1] = gf[gbase+cols+p]
								gpt[p*4+2] = gf[gbase+2*cols+p]
								gpt[p*4+3] = gf[gbase+3*cols+p]
							}
							xc := any(xcols[nI]).([]float32)
							// 每样本独立段和（acc 从 0 起）后段间相加——
							// 舍入点与旧 per-sample dotT 逐段累加同构
							for j := range rows {
								acc[0], acc[1], acc[2], acc[3] = 0, 0, 0, 0
								dotCrossTol(acc[:], gpt, xc[j*cols:(j+1)*cols])
								gwf[oc0*rows+j] += acc[0]
								gwf[(oc0+1)*rows+j] += acc[1]
								gwf[(oc0+2)*rows+j] += acc[2]
								gwf[(oc0+3)*rows+j] += acc[3]
							}
						}
					}
				})
				// oc 余量（非 4 倍数的尾部）：标量 dotT 逐样本左折，序与
				// cross4 块一致
				for ocI := ocFull; ocI < oc; ocI++ {
					for nI := range n {
						grow := gd[(nI*oc+ocI)*cols : (nI*oc+ocI+1)*cols]
						for j := range rows {
							xr := xcols[nI][j*cols : (j+1)*cols]
							gw[ocI*rows+j] = tAdd(gw[ocI*rows+j], dotT(grow, xr))
						}
					}
				}
				return gw
			}
		}
		// few output channels: serial accumulation over the materialized cols
		for ocI := range oc {
			for icI := range ic {
				for tap := range kk {
					xrBase := (icI*kk + tap) * cols
					var acc T
					for nI := range n {
						grow := gd[(nI*oc+ocI)*cols : (nI*oc+ocI+1)*cols]
						acc = tAdd(acc, dotT(grow, xcols[nI][xrBase:xrBase+cols]))
					}
					gw[(ocI*ic+icI)*kk+tap] = acc
				}
			}
		}
		return gw
	}
	xcol := make([]T, ic*kk*cols)
	for nI := range n {
		// im2col for this sample: xcol [(ic,tap), p]
		im2One(nI, xcol)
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
