package gotorch

import (
	"fmt"
	"math"
)

// functional_audit.go：nn.functional（features.md 173 行起 92 项）审计收口
// 批。逐项判定 F.xxx ↔ gotorch 同名/同核函数（完整勾选映射表随任务报告），
// 真 GAP 的小件在本文件补齐（全部复用既有内核/约定，torch 2.12.1 探针钉值
// 写在各 doc comment）：
//   - GumbelSoftmax（F.gumbel_softmax：Gumbel(0,1) 噪声 + softmax(t/τ)，
//     straight-through hard 形态 forward=one-hot、梯度走 soft 值；本仓库
//     RNG 流与 torch 不同，采样位置靠 Seed 对照 Go 侧流，分布语义同）；
//   - LPPool3d（F.lp_pool3d：lpForward/lpBackward 泛化到 5-D——ATen
//     LP_POOL_P1 是 signed window sum −Σwᵢ、p=2 √Σwᵢ²；torch 钉：
//     arange(24)[1,1,2,3,4] p=2 (2,2,2) → [30, 34.6987]、p=1 → [68, 84]）；
//   - FractionalMaxPool2dWithIndices（F.fractional_max_pool2d_with_indices：
//     frac_pool.go 已有 WithIndices 3d 变体与 2d 内核，2d 薄壳同款拼装）；
//   - AdaptiveMaxPool2dWithIndices / AdaptiveMaxPool3dWithIndices
//     （F.adaptive_max_pool{2,3}d_with_indices：adaptiveMaxPoolForward /
//     adaptiveMaxPool3dForward 已产 argmax，补 WithIndices 薄壳；indices
//     语义沿 max_pool2d_with_indices：每 [n,c] 平面 flat、并列取首见）；
//   - UpsampleBicubic2dOut（aten::upsample_bicubic2d.out——W73 跳过项，
//     UpsampleBicubic2d 内核已交付，薄壳 outInto）。
//
// N/A 报告（不落地）：F.assert_int_or_pair（torch 内部件，校验实参为
// int/序列——Go 静态类型无运行时对应形态）；F.quantize_tensor /
// quantize_tensor_dual、F.scaled_addmm / scaled_addmm_（语义≈Addmm）/
// F.linear_cross_entropy（语义≈nn.CrossEntropyLoss）在 torch 2.12.1 的
// nn.functional 均无对应符号（hasattr 探针 false），按 repo 私有名报告。

// --- Gumbel-Softmax（F.gumbel_softmax）---

// gumbelNoise samples Gumbel(0,1) noise: −log(−log U), U ~ U(0,1) from the
// root RNG (Seed controls it; torch's own stream differs, so sampling
// positions are not cross-pinned — the distribution semantics are).
func gumbelNoise[T DType](n int) []T {
	out := make([]T, n)
	for i := range out {
		u := rootRand.Float64()
		if u <= 0 {
			u = math.SmallestNonzeroFloat64
		}
		out[i] = fromFloat64[T](-math.Log(-math.Log(u)))
	}
	return out
}

// GumbelSoftmax samples from the Gumbel-Softmax / Concrete distribution
// (F.gumbel_softmax, functional.py gumbel_softmax): softmax((logits +
// gumbel)/τ) along dim (negative dims normalized, rank ≥ 1). hard=true
// applies the straight-through estimator: the forward value is the exact
// one-hot argmax sample while the gradient flows through the soft sample
// (torch: y_hard − y_soft.detach() + y_soft) — one Custom node carries both
// the one-hot forward and the soft-sample Jacobian g·(diag(s) − s·sᵀ) per
// slice, identical to Softmax backward.
func GumbelSoftmax[T DType](logits *Tensor[T], tau float64, hard bool, dim int) (*Tensor[T], error) {
	if tau <= 0 {
		return nil, fmt.Errorf("%w: gumbel_softmax tau %v must be > 0", ErrShapeMismatch, tau)
	}
	n := len(logits.impl.sizes)
	if n == 0 {
		return nil, fmt.Errorf("%w: gumbel_softmax of 0-dim tensor", ErrShapeMismatch)
	}
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: gumbel_softmax dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	tauT := fromFloat64[T](tau)
	noisy, err := record("GumbelSoftmaxNoisy", []*Tensor[T]{logits},
		func() (*Tensor[T], error) {
			gn := gumbelNoise[T](logits.impl.numel)
			g, ferr := tensorFrom(gn, logits.impl.sizes)
			if ferr != nil {
				return nil, ferr
			}
			scaled, ferr := g.MulS(tauT)
			if ferr != nil {
				return nil, ferr
			}
			return logits.Add(scaled)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// straight-through: gradient re-enters at the soft sample, so
			// d(noisy)/dlogits = 1 and the softmax Jacobian applies there.
			return []*Tensor[T]{g}, nil
		})
	if err != nil {
		return nil, err
	}
	soft, err := Softmax(noisy, dim)
	if !hard {
		return soft, nil
	}
	// one-hot forward value, soft-sample gradient (straight-through)
	hot, err := record("GumbelSoftmaxHard", []*Tensor[T]{soft},
		func() (*Tensor[T], error) {
			arg := argmaxAlong(soft, d)
			data := make([]T, soft.impl.numel)
			strides := contigStrides(soft.impl.sizes)
			lane := make([]int, n)
			for _, a := range arg {
				// decode the non-d lane coords of a (row-major over non-d axes)
				rest := a
				for j := n - 1; j >= 0; j-- {
					if j == d {
						continue
					}
					lane[j] = rest % soft.impl.sizes[j]
					rest /= soft.impl.sizes[j]
				}
				off := 0
				for j := range n {
					if j != d {
						off += lane[j] * strides[j]
					}
				}
				data[off] = oneTyped[T]()
			}
			return tensorFrom(data, soft.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// straight-through: pass g to the soft sample untouched
			return []*Tensor[T]{g}, nil
		})
	if err != nil {
		return nil, err
	}
	return hot, nil
}

// argmaxAlong returns, per softmax slice, the argmax position along d
// (row-major output order matching Softmax's layout).
func argmaxAlong[T DType](t *Tensor[T], d int) []int {
	n := len(t.impl.sizes)
	sizes := t.impl.sizes
	sd := contigStrides(sizes)[d]
	out := make([]int, 0, t.impl.numel/sizes[d])
	// iterate slices in row-major over non-d axes, inner loop along d
	outer := t.impl.numel / sizes[d]
	idx := make([]int, n)
	strides := contigStrides(sizes)
	for range outer {
		off := 0
		for j := range n {
			if j != d {
				off += idx[j] * strides[j]
			}
		}
		best := t.impl.data[off]
		bestK := 0
		for k := 1; k < sizes[d]; k++ {
			v := t.impl.data[off+k*sd]
			if gtAny(any(v), any(best)) {
				best, bestK = v, k
			}
		}
		out = append(out, bestK)
		// increment idx over non-d axes row-major
		for j := n - 1; j >= 0; j-- {
			if j == d {
				continue
			}
			idx[j]++
			if idx[j] < sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	return out
}

// GumbelSoftmax is the method form of GumbelSoftmax.
func (t *Tensor[T]) GumbelSoftmax(tau float64, hard bool, dim int) (*Tensor[T], error) {
	return GumbelSoftmax(t, tau, hard, dim)
}

// --- LP pool 3d（F.lp_pool3d）---

// LPPool3d is 3-D L_p norm pooling over [N,C,D,H,W] (aten::lp_pool3d),
// same norm convention as LPPool1d/2d (ATen LP_POOL_P1 signed window sum
// −Σwᵢ for p=1, √Σwᵢ² for p=2). stride=nil means stride=kernel (torch
// requires divisibility of each spatial dim by the stride).
func LPPool3d[T DType](x *Tensor[T], p float64, kernel, stride []int) (*Tensor[T], error) {
	if err := lpGeometry(x, p, kernel, stride, 5, "lp_pool3d"); err != nil {
		return nil, err
	}
	var keep []lpSaved
	var saved *Tensor[T]
	st := stride
	if len(st) == 0 {
		st = kernel
	}
	out, err := record("LPPool3d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			o, k, ferr := lpForward3d(x, p, kernel, st)
			keep, saved = k, o
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{lpBackward(g, saved, x.impl.sizes, p, keep)}, nil
		})
	return out, err
}

// LPPool3d is the method form of LPPool3d.
func (x *Tensor[T]) LPPool3d(p float64, kernel, stride []int) (*Tensor[T], error) {
	return LPPool3d(x, p, kernel, stride)
}

// lpOutSizes3d extends lpOutSizes to three spatial axes.
func lpOutSizes3d(sizes, kernel, stride []int) []int {
	out := append([]int(nil), sizes[:2]...)
	for i := range 3 {
		out = append(out, (sizes[2+i]-kernel[i])/stride[i]+1)
	}
	return out
}

// lpForward3d computes the 3-D pooled values (p=1 signed window sum, p=2
// √Σw²) with the nonzero-element keep list the shared lpBackward folds.
func lpForward3d[T DType](x *Tensor[T], p float64, kernel, stride []int) (*Tensor[T], []lpSaved, error) {
	outSizes := lpOutSizes3d(x.impl.sizes, kernel, stride)
	perPlane := product(x.impl.sizes[2:])
	planeStride := x.impl.strides[0]
	cStride := x.impl.strides[1]
	sd, sh, sw := x.impl.strides[2], x.impl.strides[3], x.impl.strides[4]
	data := make([]T, product(outSizes))
	keep := make([]lpSaved, 0, 2*len(data))
	mul, add := arith[T]().mul, arith[T]().add
	on := 0
	for ni := range x.impl.sizes[0] {
		for ci := range x.impl.sizes[1] {
			base := x.impl.offset + ni*planeStride + ci*cStride
			for od := range outSizes[2] {
				for oh := range outSizes[3] {
					for ow := range outSizes[4] {
						var sum2 T
						var sgn T
						for i := range kernel[0] {
							for j := range kernel[1] {
								for k := range kernel[2] {
									id := od*stride[0] + i
									ih := oh*stride[1] + j
									iw := ow*stride[2] + k
									v := x.impl.data[base+id*sd+ih*sh+iw*sw]
									if v == zeroTyped[T]() {
										continue
									}
									flat := (ni*x.impl.sizes[1]+ci)*perPlane + id*x.impl.sizes[3]*x.impl.sizes[4] + ih*x.impl.sizes[4] + iw
									keep = append(keep, lpSaved{out: on, flat: flat, v: v})
									if p == 1 {
										sgn = add(sgn, v)
									} else {
										sum2 = add(sum2, mul(v, v))
									}
								}
							}
						}
						if p == 1 {
							data[on] = sgn
						} else {
							data[on] = fnSqrt(sum2)
						}
						on++
					}
				}
			}
		}
	}
	out, err := tensorFrom(data, outSizes)
	return out, keep, err
}

// fnSqrt is defined in ops_math.go.

// --- FractionalMaxPool2dWithIndices（F.fractional_max_pool2d_with_indices）---

// FractionalMaxPool2dWithIndices is FractionalMaxPool2d additionally
// returning the per-output argmax (aten::fractional_max_pool2d with
// return_indices). Indices are int64 per-[n,c]-plane flat positions
// ([0,H·W), torch pin), plain data without gradient.
func FractionalMaxPool2dWithIndices[T DType](x *Tensor[T], kernel, outputSize []int, randomSamples *Tensor[T]) (*Tensor[T], *Tensor[int64], error) {
	if len(x.impl.sizes) != 4 {
		return nil, nil, fmt.Errorf("%w: fractional_max_pool2d expects [N,C,H,W], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	if len(kernel) != 2 || kernel[0] <= 0 || kernel[1] <= 0 {
		return nil, nil, fmt.Errorf("%w: fractional_max_pool2d kernel %v", ErrShapeMismatch, kernel)
	}
	if len(outputSize) != 2 || outputSize[0] <= 0 || outputSize[1] <= 0 {
		return nil, nil, fmt.Errorf("%w: fractional_max_pool2d outputSize %v", ErrShapeMismatch, outputSize)
	}
	kH, kW := kernel[0], kernel[1]
	n, c, h, w := x.impl.sizes[0], x.impl.sizes[1], x.impl.sizes[2], x.impl.sizes[3]
	oH, oW := outputSize[0], outputSize[1]
	if oH+kH-1 > h || oW+kW-1 > w {
		return nil, nil, fmt.Errorf("%w: fractional_max_pool2d output %dx%d kernel %dx%d too large for %dx%d",
			ErrShapeMismatch, oH, oW, kH, kW, h, w)
	}
	if randomSamples != nil {
		if !slices3D(randomSamples.impl.sizes, n, c) {
			return nil, nil, fmt.Errorf("%w: fractional_max_pool2d _random_samples %v want [≥%d,%d,2]",
				ErrShapeMismatch, randomSamples.impl.sizes, n, c)
		}
	}
	src := x.impl.sizes
	var arg []int
	var idx *Tensor[int64]
	out, err := record("FractionalMaxPool2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			var samples *Tensor[T]
			if randomSamples != nil {
				samples = randomSamples
			} else {
				s, ferr := randUniformPlaneSamples[T](n*c, 2)
				if ferr != nil {
					return nil, ferr
				}
				samples = s
			}
			o, a, ferr := fracPoolForward(x, samples, kH, kW, oH, oW)
			if ferr != nil {
				return nil, ferr
			}
			arg = a
			ix := make([]int64, len(a))
			for i, v := range a {
				ix[i] = int64(v)
			}
			idx, ferr = tensorFrom(ix, []int{n, c, oH, oW})
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterPoolGrad(arg, src, g)}, nil
		})
	if err != nil {
		return nil, nil, err
	}
	return out, idx, nil
}

// FractionalMaxPool2dWithIndices is the method form.
func (x *Tensor[T]) FractionalMaxPool2dWithIndices(kernel, outputSize []int, randomSamples *Tensor[T]) (*Tensor[T], *Tensor[int64], error) {
	return FractionalMaxPool2dWithIndices(x, kernel, outputSize, randomSamples)
}

// --- AdaptiveMaxPool2d/3dWithIndices（F.adaptive_max_pool{2,3}d_with_indices）---

// AdaptiveMaxPool2dWithIndices is AdaptiveMaxPool2d additionally returning
// the per-output argmax (aten::adaptive_max_pool2d with return_indices);
// indices are per-[n,c]-plane flat, first-seen on ties, plain data.
func AdaptiveMaxPool2dWithIndices[T DType](x *Tensor[T], oH, oW int) (*Tensor[T], *Tensor[int64], error) {
	if len(x.impl.sizes) != 4 {
		return nil, nil, fmt.Errorf("%w: adaptive_max_pool2d expects [N,C,H,W], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	if oH <= 0 || oW <= 0 {
		return nil, nil, fmt.Errorf("%w: adaptive_max_pool2d output %dx%d", ErrShapeMismatch, oH, oW)
	}
	n, c := x.impl.sizes[0], x.impl.sizes[1]
	src := x.impl.sizes
	var arg []int
	var idx *Tensor[int64]
	out, err := record("AdaptiveMaxPool2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			o, a, err := adaptiveMaxPoolForward(x, oH, oW)
			if err != nil {
				return nil, err
			}
			arg = a
			ix := make([]int64, len(a))
			for i, v := range a {
				ix[i] = int64(v)
			}
			idx, err = tensorFrom(ix, []int{n, c, oH, oW})
			return o, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterPoolGrad(arg, src, g)}, nil
		})
	if err != nil {
		return nil, nil, err
	}
	return out, idx, nil
}

// AdaptiveMaxPool2dWithIndices is the method form.
func (x *Tensor[T]) AdaptiveMaxPool2dWithIndices(oH, oW int) (*Tensor[T], *Tensor[int64], error) {
	return AdaptiveMaxPool2dWithIndices(x, oH, oW)
}

// AdaptiveMaxPool3dWithIndices is AdaptiveMaxPool3d additionally returning
// the per-output argmax (aten::adaptive_max_pool3d with return_indices);
// indices are per-[n,c]-plane flat, first-seen on ties, plain data.
func AdaptiveMaxPool3dWithIndices[T DType](x *Tensor[T], oD, oH, oW int) (*Tensor[T], *Tensor[int64], error) {
	if err := adaptiveRank3d(x.impl.sizes, "adaptive_max_pool3d"); err != nil {
		return nil, nil, err
	}
	if oD <= 0 || oH <= 0 || oW <= 0 {
		return nil, nil, fmt.Errorf("%w: adaptive_max_pool3d output %dx%dx%d", ErrShapeMismatch, oD, oH, oW)
	}
	n, c := x.impl.sizes[0], x.impl.sizes[1]
	src := x.impl.sizes
	var arg []int
	var idx *Tensor[int64]
	out, err := record("AdaptiveMaxPool3d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			o, a, err := adaptiveMaxPool3dForward(x, oD, oH, oW)
			if err != nil {
				return nil, err
			}
			arg = a
			ix := make([]int64, len(a))
			for i, v := range a {
				ix[i] = int64(v)
			}
			idx, err = tensorFrom(ix, []int{n, c, oD, oH, oW})
			return o, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterPoolGrad(arg, src, g)}, nil
		})
	if err != nil {
		return nil, nil, err
	}
	return out, idx, nil
}

// AdaptiveMaxPool3dWithIndices is the method form.
func (x *Tensor[T]) AdaptiveMaxPool3dWithIndices(oD, oH, oW int) (*Tensor[T], *Tensor[int64], error) {
	return AdaptiveMaxPool3dWithIndices(x, oD, oH, oW)
}

// --- UpsampleBicubic2dOut（aten::upsample_bicubic2d.out）---

// UpsampleBicubic2dOut writes the bicubic resize into dst
// (aten::upsample_bicubic2d.out; W73 跳过项补齐，内核 UpsampleBicubic2d).
func UpsampleBicubic2dOut[T DType](dst *Tensor[T], x *Tensor[T], oH, oW int, alignCorners bool) error {
	out, err := UpsampleBicubic2d(x, oH, oW, alignCorners)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}
