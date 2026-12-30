package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// LayerNorm normalizes the last len(normalizedShape) dims of x over all
// leading (batch) dims, then applies the optional affine transform
// (aten::layer_norm). Variance is biased (divide by N); the standard deviation
// is sqrt(var+eps). weight/bias, when non-nil, must match normalizedShape.
//
// Backward uses the closed form
//
//	dx = (dxhat - mean(dxhat) - xhat*mean(dxhat*xhat)) / sqrt(var+eps)
//
// with dxhat = g*weight; weight and bias gradients are summed over the batch
// dims.
func LayerNorm[T DType](x *Tensor[T], normalizedShape []int, weight, bias *Tensor[T], eps float64) (*Tensor[T], error) {
	sizes := x.Impl.Sizes
	r := len(sizes)
	k := len(normalizedShape)
	if k == 0 || k > r {
		return nil, fmt.Errorf("%w: layer_norm normalizedShape %v for rank %d", ErrShapeMismatch, normalizedShape, r)
	}
	if !slices.Equal(sizes[r-k:], normalizedShape) {
		return nil, fmt.Errorf("%w: layer_norm normalizedShape %v vs %v", ErrShapeMismatch, normalizedShape, sizes[r-k:])
	}
	if weight != nil && !slices.Equal(weight.Impl.Sizes, normalizedShape) {
		return nil, fmt.Errorf("%w: layer_norm weight %v vs %v", ErrShapeMismatch, weight.Impl.Sizes, normalizedShape)
	}
	if bias != nil && !slices.Equal(bias.Impl.Sizes, normalizedShape) {
		return nil, fmt.Errorf("%w: layer_norm bias %v vs %v", ErrShapeMismatch, bias.Impl.Sizes, normalizedShape)
	}
	M := product(sizes[:r-k])
	N := product(normalizedShape)
	inputs := []*Tensor[T]{x}
	if weight != nil {
		inputs = append(inputs, weight)
	}
	if bias != nil {
		inputs = append(inputs, bias)
	}

	if GPUHook != nil && GPUHook.LayerNorm != nil {
		if xf, ok := any(x).(*Tensor[float32]); ok && xf.Impl.Dev != nil {
			var wf, bf *Tensor[float32]
			if weight != nil {
				wf = any(weight).(*Tensor[float32])
			}
			if bias != nil {
				bf = any(bias).(*Tensor[float32])
			}
			if out, handled, err := GPUHook.LayerNorm(xf, wf, bf, eps, M, N); handled {
				return any(out).(*Tensor[T]), err
			}
		}
	}
	TraceAttrs("axis", int64(r-k), "eps", eps)
	var xhat, stdv []float64
	return record("LayerNorm", inputs,
		func() (*Tensor[T], error) {
			out, xh, st, err := layerNormForward(x, M, N, weight, bias, eps)
			xhat, stdv = xh, st
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return layerNormBackward(g, xhat, stdv, M, N, sizes, normalizedShape, weight, bias), nil
		})
}

// LayerNorm is the method form of LayerNorm.
func (x *Tensor[T]) LayerNorm(normalizedShape []int, weight, bias *Tensor[T], eps float64) (*Tensor[T], error) {
	return LayerNorm(x, normalizedShape, weight, bias, eps)
}

// layerNormForward computes the normalized affine output plus the saved xhat
// and per-row std used by backward.
func layerNormForward[T DType](x *Tensor[T], M, N int, weight, bias *Tensor[T], eps float64) (*Tensor[T], []float64, []float64, error) {
	xf := logicalFloats(x)
	var wf, bf []float64
	if weight != nil {
		wf = logicalFloats(weight)
	}
	if bias != nil {
		bf = logicalFloats(bias)
	}
	xhat := make([]float64, len(xf))
	stdv := make([]float64, M)
	data := make([]T, len(xf))
	for m := range M {
		base := m * N
		var sum float64
		for n := range N {
			sum += xf[base+n]
		}
		mean := sum / float64(N)
		var vsum float64
		for n := range N {
			d := xf[base+n] - mean
			vsum += d * d
		}
		std := math.Sqrt(vsum/float64(N) + eps)
		stdv[m] = std
		for n := range N {
			xh := (xf[base+n] - mean) / std
			xhat[base+n] = xh
			v := xh
			if wf != nil {
				v *= wf[n]
			}
			if bf != nil {
				v += bf[n]
			}
			data[base+n] = fromFloat64[T](v)
		}
	}
	out, err := tensorFrom(data, x.Impl.Sizes)
	return out, xhat, stdv, err
}

// layerNormBackward computes dx and the (optional) weight/bias gradients.
func layerNormBackward[T DType](g *Tensor[T], xhat, stdv []float64, M, N int, xSizes, normalizedShape []int, weight, bias *Tensor[T]) []*Tensor[T] {
	gf := logicalFloats(g)
	var wf []float64
	if weight != nil {
		wf = logicalFloats(weight)
	}
	dx := make([]T, len(gf))
	var gwAcc, gbAcc []float64
	if weight != nil {
		gwAcc = make([]float64, N)
	}
	if bias != nil {
		gbAcc = make([]float64, N)
	}
	dxhat := make([]float64, N)
	for m := range M {
		base := m * N
		var s1, s2 float64
		for n := range N {
			dh := gf[base+n]
			if wf != nil {
				dh *= wf[n]
			}
			dxhat[n] = dh
			s1 += dh
			s2 += dh * xhat[base+n]
			if gwAcc != nil {
				gwAcc[n] += gf[base+n] * xhat[base+n]
			}
			if gbAcc != nil {
				gbAcc[n] += gf[base+n]
			}
		}
		mdx := s1 / float64(N)
		mdxx := s2 / float64(N)
		for n := range N {
			dx[base+n] = fromFloat64[T]((dxhat[n] - mdx - xhat[base+n]*mdxx) / stdv[m])
		}
	}
	gx, _ := tensorFrom(dx, xSizes)
	grads := []*Tensor[T]{gx}
	if weight != nil {
		gw, _ := tensorFrom(floatsAsT[T](gwAcc), normalizedShape)
		grads = append(grads, gw)
	}
	if bias != nil {
		gb, _ := tensorFrom(floatsAsT[T](gbAcc), normalizedShape)
		grads = append(grads, gb)
	}
	return grads
}

// groupNormForward computes group-normalized output over [N,C,*spatial]:
// each sample/channel-group (groups chunks of C) is normalized with biased
// variance, then the optional per-channel affine is applied. Returns the
// saved per-(n,group) mean and rstd used by backward.
func groupNormForward[T DType](x *Tensor[T], groups int, weight, bias *Tensor[T], eps float64) (*Tensor[T], []float64, []float64, error) {
	sizes := x.Impl.Sizes
	n, c := sizes[0], sizes[1]
	rest := product(sizes[2:])
	ng := n * groups
	gs := c / groups * rest // elements per group
	xf := logicalFloats(x)
	mean := make([]float64, ng)
	m2 := make([]float64, ng)
	for i, v := range xf {
		g := i / gs
		mean[g] += v
	}
	for g := range ng {
		mean[g] /= float64(gs)
	}
	for i, v := range xf {
		d := v - mean[i/gs]
		m2[i/gs] += d * d
	}
	rstd := make([]float64, ng)
	for g := range ng {
		rstd[g] = 1 / math.Sqrt(m2[g]/float64(gs)+eps)
	}
	var wf, bf []float64
	if weight != nil {
		wf = logicalFloats(weight)
	}
	if bias != nil {
		bf = logicalFloats(bias)
	}
	data := make([]T, len(xf))
	for i, v := range xf {
		ch := i / rest % c
		g := gIdx(i, gs)
		u := (v - mean[g]) * rstd[g]
		if wf != nil {
			u *= wf[ch]
		}
		if bf != nil {
			u += bf[ch]
		}
		data[i] = fromFloat64[T](u)
	}
	out, err := tensorFrom(data, sizes)
	return out, mean, rstd, err
}

// gIdx maps a flat element index to its (n, group) slot given group size.
func gIdx(i, gs int) int { return i / gs }

// groupNormBackward: analytic group_norm gradients
//
//	dx = rstd/gs · (gs·g − Σg − x̂·Σ(g·x̂)) per (n,group)
//	dweight/ dbias sum g·x̂ / g over (N, *spatial) per channel.
func groupNormBackward[T DType](g, x *Tensor[T], mean, rstd []float64, groups int, weight, bias *Tensor[T]) ([]*Tensor[T], error) {
	sizes := x.Impl.Sizes
	n, c := sizes[0], sizes[1]
	rest := product(sizes[2:])
	gs := c / groups * rest
	ng := n * groups
	gf0 := logicalFloats(g) // raw seed gradient (for γ/β grads)
	gf := gf0
	var wf []float64
	if weight != nil {
		// ĝ = g·γ: the affine scale belongs to the seed gradient
		wf = logicalFloats(weight)
		gf = make([]float64, len(gf0))
		for i := range gf {
			gf[i] = gf0[i] * wf[i/rest%c]
		}
	}
	xf := logicalFloats(x)
	dx := make([]T, len(gf))
	sumG := make([]float64, ng)
	sumGXh := make([]float64, ng)
	var gwAcc, gbAcc []float64
	if weight != nil {
		gwAcc = make([]float64, c)
	}
	if bias != nil {
		gbAcc = make([]float64, c)
	}
	for i := range gf {
		gi := gIdx(i, gs)
		xh := (xf[i] - mean[gi]) * rstd[gi]
		sumG[gi] += gf[i]
		sumGXh[gi] += gf[i] * xh
		if gwAcc != nil {
			gwAcc[i/rest%c] += gf0[i] * xh
		}
		if gbAcc != nil {
			gbAcc[i/rest%c] += gf0[i]
		}
	}
	for i := range gf {
		gi := gIdx(i, gs)
		xh := (xf[i] - mean[gi]) * rstd[gi]
		u := (float64(gs)*gf[i] - sumG[gi] - xh*sumGXh[gi]) * (rstd[gi] / float64(gs))
		dx[i] = fromFloat64[T](u)
	}
	gxt, err := tensorFrom(dx, sizes)
	if err != nil {
		return nil, err
	}
	grads := []*Tensor[T]{gxt}
	if weight != nil {
		gwt, err := tensorFrom(floatsAsT[T](gwAcc), []int{c})
		if err != nil {
			return nil, err
		}
		grads = append(grads, gwt)
	}
	if bias != nil {
		gbt, err := tensorFrom(floatsAsT[T](gbAcc), []int{c})
		if err != nil {
			return nil, err
		}
		grads = append(grads, gbt)
	}
	return grads, nil
}

// GroupNorm normalizes [N,C,*spatial] over each sample's channel group
// (aten::group_norm): groups must divide C and rank must be ≥ 2. Variance is
// biased; std uses sqrt(var+eps). weight/bias, when non-nil, have shape [C].
// Backward is the analytic form.
func GroupNorm[T DType](x *Tensor[T], groups int, weight, bias *Tensor[T], eps float64) (*Tensor[T], error) {
	if err := groupNormCheck(x, groups, weight, bias); err != nil {
		return nil, err
	}
	inner := x.Impl.Numel / (x.Impl.Sizes[0] * x.Impl.Sizes[1])
	if GPUHook != nil && GPUHook.GroupNorm != nil {
		if xf, ok := any(x).(*Tensor[float32]); ok && xf.Impl.Dev != nil {
			var wf, bf *Tensor[float32]
			if weight != nil {
				wf = any(weight).(*Tensor[float32])
			}
			if bias != nil {
				bf = any(bias).(*Tensor[float32])
			}
			if out, handled, err := GPUHook.GroupNorm(xf, wf, bf, groups, eps, inner); handled {
				return any(out).(*Tensor[T]), err
			}
		}
	}
	inputs := []*Tensor[T]{x}
	if weight != nil {
		inputs = append(inputs, weight)
	}
	if bias != nil {
		inputs = append(inputs, bias)
	}
	var mean, rstd []float64
	return record("GroupNorm", inputs,
		func() (*Tensor[T], error) {
			out, m, r, err := groupNormForward(x, groups, weight, bias, eps)
			mean, rstd = m, r
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return groupNormBackward(g, x, mean, rstd, groups, weight, bias)
		})
}

// groupNormCheck validates GroupNorm/InstanceNorm inputs.
func groupNormCheck[T DType](x *Tensor[T], groups int, weight, bias *Tensor[T]) error {
	sizes := x.Impl.Sizes
	if len(sizes) < 2 {
		return fmt.Errorf("%w: group_norm needs rank ≥ 2, got %v", ErrShapeMismatch, sizes)
	}
	if groups <= 0 || sizes[1]%groups != 0 {
		return fmt.Errorf("%w: group_norm groups=%d does not divide C=%d", ErrShapeMismatch, groups, sizes[1])
	}
	if weight != nil && !slices.Equal(weight.Impl.Sizes, []int{sizes[1]}) {
		return fmt.Errorf("%w: group_norm weight %v vs [C=%d]", ErrShapeMismatch, weight.Impl.Sizes, sizes[1])
	}
	if bias != nil && !slices.Equal(bias.Impl.Sizes, []int{sizes[1]}) {
		return fmt.Errorf("%w: group_norm bias %v vs [C=%d]", ErrShapeMismatch, bias.Impl.Sizes, sizes[1])
	}
	return nil
}

// GroupNorm is the method form of GroupNorm.
func (x *Tensor[T]) GroupNorm(groups int, weight, bias *Tensor[T], eps float64) (*Tensor[T], error) {
	return GroupNorm(x, groups, weight, bias, eps)
}

// InstanceNorm normalizes [N,C,*spatial] per sample per channel over the
// spatial dims (aten::instance_norm): groups = C of group_norm. When the
// running buffers are non-nil they are updated in place with
// running = (1−momentum)·running + momentum·(batch mean, biased batch var)
// averaged over the batch; the returned output still uses batch statistics
// (train semantics, matching torch's default).
func InstanceNorm[T DType](x *Tensor[T], weight, bias, runningMean, runningVar *Tensor[T], momentum, eps float64) (*Tensor[T], error) {
	if err := groupNormCheck(x, x.Impl.Sizes[1], weight, bias); err != nil {
		return nil, err
	}
	if (weight == nil) != (bias == nil) {
		return nil, fmt.Errorf("%w: instance_norm weight/bias must be both nil or both set", ErrShapeMismatch)
	}
	c := x.Impl.Sizes[1]
	if runningMean != nil && !slices.Equal(runningMean.Impl.Sizes, []int{c}) {
		return nil, fmt.Errorf("%w: instance_norm running_mean %v vs [C=%d]", ErrShapeMismatch, runningMean.Impl.Sizes, c)
	}
	if runningVar != nil && !slices.Equal(runningVar.Impl.Sizes, []int{c}) {
		return nil, fmt.Errorf("%w: instance_norm running_var %v vs [C=%d]", ErrShapeMismatch, runningVar.Impl.Sizes, c)
	}
	// instance_norm = group_norm with one group per channel.
	out, err := GroupNorm(x, c, weight, bias, eps)
	if err != nil {
		return nil, err
	}
	if runningMean != nil && runningVar != nil {
		updateRunningStats(x, runningMean, runningVar, momentum)
	}
	return out, nil
}

// updateRunningStats folds the batch statistics into the running buffers
// (ATen instance_norm rule, pinned against torch 2.12.1): per channel, the
// per-sample mean and per-sample UNBIASED variance (divide by rest−1) are
// averaged over N, then mixed with momentum.
func updateRunningStats[T DType](x *Tensor[T], runningMean, runningVar *Tensor[T], momentum float64) {
	sizes := x.Impl.Sizes
	n, c := sizes[0], sizes[1]
	rest := product(sizes[2:])
	xf := logicalFloats(x)
	mean := make([]float64, c)
	m2 := make([]float64, c)
	// Per-sample means first, then averaged over the batch.
	sMean := make([]float64, n*c)
	for i, v := range xf {
		sMean[i/rest%(c*n)] += v
	}
	for nc := range sMean {
		sMean[nc] /= float64(rest)
	}
	for nc, v := range sMean {
		mean[nc%c] += v / float64(n)
	}
	for i, v := range xf {
		nc := i / rest % (c * n)
		d := v - sMean[nc]
		m2[nc%c] += d * d
	}
	rm, rv := runningMean.Impl.Data, runningVar.Impl.Data
	den := float64(n * (rest - 1)) // unbiased per-sample var averaged over N
	if rest == 1 {
		den = 1 // torch: single spatial element leaves var update degenerate
	}
	for ch := range c {
		bVar := m2[ch] / den
		rm[runningMean.Impl.Offset+ch] = fromFloat64[T]((1-momentum)*asFloat64(rm[runningMean.Impl.Offset+ch]) + momentum*mean[ch])
		rv[runningVar.Impl.Offset+ch] = fromFloat64[T]((1-momentum)*asFloat64(rv[runningVar.Impl.Offset+ch]) + momentum*bVar)
	}
}

// InstanceNorm is the method form of InstanceNorm.
func (x *Tensor[T]) InstanceNorm(weight, bias, runningMean, runningVar *Tensor[T], momentum, eps float64) (*Tensor[T], error) {
	return InstanceNorm(x, weight, bias, runningMean, runningVar, momentum, eps)
}

// Normalize rescales x along dim so that its p-norm is 1, with the norm
// clamped to ≥ eps (aten::normalize / F.normalize): x / max(‖x‖_p, eps).
// p must be a positive finite value.
func Normalize[T DType](x *Tensor[T], p float64, dim int, eps float64) (*Tensor[T], error) {
	if p <= 0 || math.IsInf(p, 0) || math.IsNaN(p) {
		return nil, fmt.Errorf("%w: normalize p=%v must be positive and finite", ErrShapeMismatch, p)
	}
	sizes := x.Impl.Sizes
	r := len(sizes)
	if dim < 0 {
		dim += r
	}
	if dim < 0 || dim >= r {
		return nil, fmt.Errorf("%w: normalize dim=%d for rank %d", ErrShapeMismatch, dim, r)
	}
	outer := product(sizes[:dim])
	inner := product(sizes[dim+1:])
	d := sizes[dim]
	xf := logicalFloats(x)
	// slice slot s = (i/inner)%outer·inner + i%inner holds d elements:
	// flats s·d .. s·d+d−1 of the logical order.
	norms := make([]float64, outer*inner)
	for i, v := range xf {
		s := i / d
		norms[s] += math.Pow(math.Abs(v), p)
	}
	for i := range norms {
		norms[i] = math.Max(math.Pow(norms[i], 1/p), eps)
	}
	data := make([]T, len(xf))
	for i, v := range xf {
		data[i] = fromFloat64[T](v / norms[i/d])
	}
	// No autograd yet: normalization is a leaf-only re-derivation; callers
	// needing gradients compose it from Div/Pow ops.
	return tensorFrom(data, sizes)
}

// Normalize is the method form of Normalize.
func (x *Tensor[T]) Normalize(p float64, dim int, eps float64) (*Tensor[T], error) {
	return Normalize(x, p, dim, eps)
}

// ---------------------------------------------------------------------------
// 真实现
// ---------------------------------------------------------------------------

// dtypeEps is torch.finfo(T).eps（rms_norm eps=None 默认；f64 2⁻⁵²、f32 2⁻²³，
// 探针 [1e-7] f64 → 0.9890793030567286 反推 rms²=e+1e-14）.
func dtypeEps[T DType]() float64 {
	if _, ok := any(zeroTyped[T]()).(float32); ok {
		return 1.1920928955078125e-07
	}
	return 2.220446049250313e-16
}

// RmsNorm scales each normalized-dim slice by x/rms(x) then the optional
// weight (aten::rms_norm; torch.rms_norm(input, normalized_shape, weight,
// eps) — 探针钉 weight 在 eps 之前). normalizedShape must match x's trailing
// dims; eps nil = dtype eps (torch None). Backward:
//
//	gx_j = inv·(ĝ_j − x_j·inv²·Σ(ĝ·x)/N),  ĝ = g·w,  inv = 1/sqrt(Σx²/N+eps)
//	gw_k = Σ_batch g·x·inv
//
// 可微 FD 双叶钉值（misc_final_test.go）。
func RmsNorm[T DType](x *Tensor[T], normalizedShape []int, weight *Tensor[T], eps *float64) (*Tensor[T], error) {
	sizes := x.Impl.Sizes
	r := len(sizes)
	k := len(normalizedShape)
	if k == 0 || k > r {
		return nil, fmt.Errorf("%w: rms_norm normalizedShape %v for rank %d", ErrShapeMismatch, normalizedShape, r)
	}
	if !slices.Equal(sizes[r-k:], normalizedShape) {
		return nil, fmt.Errorf("%w: Given normalized_shape=%v, expected input with shape [*%v], but got input of size%v", ErrShapeMismatch, normalizedShape, normalizedShape, sizes)
	}
	if weight != nil && !slices.Equal(weight.Impl.Sizes, normalizedShape) {
		return nil, fmt.Errorf("%w: Expected weight to be of same shape as normalized_shape, but got weight of shape %v and normalized_shape=%v", ErrShapeMismatch, weight.Impl.Sizes, normalizedShape)
	}
	e := dtypeEps[T]()
	if eps != nil {
		e = *eps
	}
	M, N := product(sizes[:r-k]), product(normalizedShape)
	inputs := []*Tensor[T]{x}
	if weight != nil {
		inputs = append(inputs, weight)
	}
	inv := make([]float64, M)
	return record("RmsNorm", inputs,
		func() (*Tensor[T], error) {
			xf := logicalFloats(x)
			var wf []float64
			if weight != nil {
				wf = logicalFloats(weight)
			}
			data := make([]T, len(xf))
			for m := range M {
				base := m * N
				ss := 0.0
				for j := range N {
					ss += xf[base+j] * xf[base+j]
				}
				in := 1 / math.Sqrt(ss/float64(N)+e)
				inv[m] = in
				for j := range N {
					v := xf[base+j] * in
					if wf != nil {
						v *= wf[j]
					}
					data[base+j] = fromFloat64[T](v)
				}
			}
			return tensorFrom(data, sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gf := logicalFloats(g)
			xf := logicalFloats(x)
			var wf []float64
			if weight != nil {
				wf = logicalFloats(weight)
			}
			dx := make([]T, len(gf))
			var gwAcc []float64
			if weight != nil {
				gwAcc = make([]float64, N)
			}
			for m := range M {
				base := m * N
				in := inv[m]
				s := 0.0
				for j := range N {
					dh := gf[base+j]
					if wf != nil {
						dh *= wf[j]
					}
					s += dh * xf[base+j]
				}
				for j := range N {
					dh := gf[base+j]
					if wf != nil {
						dh *= wf[j]
					}
					dx[base+j] = fromFloat64[T](in * (dh - xf[base+j]*in*in*s/float64(N)))
					if gwAcc != nil {
						gwAcc[j] += gf[base+j] * xf[base+j] * in
					}
				}
			}
			gx, err := tensorFrom(dx, sizes)
			if err != nil {
				return nil, err
			}
			grads := []*Tensor[T]{gx}
			if weight != nil {
				gw, err := tensorFrom(floatsAsT[T](gwAcc), normalizedShape)
				if err != nil {
					return nil, err
				}
				grads = append(grads, gw)
			}
			return grads, nil
		})
}

// RmsNorm is the method form of RmsNorm.
func (x *Tensor[T]) RmsNorm(normalizedShape []int, weight *Tensor[T], eps *float64) (*Tensor[T], error) {
	return RmsNorm(x, normalizedShape, weight, eps)
}

// BatchNorm is F.batch_norm (aten::native_batch_norm, torch.nn.functional
// .batch_norm)：input [N,C,*]、running 统计 [C] 可 nil（training 时不落盘）、
// weight/bias 仿射可 nil。training 用真 batch 统计（归一化用有偏方差）并把
// 无偏方差按 momentum 混入 running 缓冲（ATen 探针：rv' = (1−m)·rv +
// m·biased·n/(n−1)，n=1 时不更新）；eval 用 running 统计。前向节点携带
// x/γ/β 梯度（train 闭式公式，eval gx = g·γ·invstd），saveMean/saveInvstd
// 与 NativeBatchNormBackward 同口径。
func BatchNorm[T DType](input, runningMean, runningVar, weight, bias *Tensor[T], training bool, momentum, eps float64) (*Tensor[T], error) {
	// 驻留输入守卫（unary/binary 同款）：函数形 BN 内核读宿主 Data——
	// 驻留链走 nn.BatchNorm2d 模块形（gpu BNForward hook 接线）。
	if input.Impl.Dev != nil {
		return nil, fmt.Errorf("gotorch: resident tensor in CPU batch_norm kernel (no GPU hook; use nn.BatchNorm2d or materialize first)")
	}
	is := input.Impl.Sizes
	if len(is) < 2 {
		return nil, fmt.Errorf("%w: batch_norm expects rank ≥ 2 [N,C,*], got %v", ErrShapeMismatch, is)
	}
	c := is[1]
	if weight != nil && weight.Impl.Numel != c {
		return nil, fmt.Errorf("%w: batch_norm weight %d vs channels %d", ErrShapeMismatch, weight.Impl.Numel, c)
	}
	if bias != nil && bias.Impl.Numel != c {
		return nil, fmt.Errorf("%w: batch_norm bias %d vs channels %d", ErrShapeMismatch, bias.Impl.Numel, c)
	}
	if runningMean != nil && !shapeEq(runningMean.Impl.Sizes, []int{c}) {
		return nil, fmt.Errorf("%w: batch_norm running_mean %v vs [C=%d]", ErrShapeMismatch, runningMean.Impl.Sizes, c)
	}
	if runningVar != nil && !shapeEq(runningVar.Impl.Sizes, []int{c}) {
		return nil, fmt.Errorf("%w: batch_norm running_var %v vs [C=%d]", ErrShapeMismatch, runningVar.Impl.Sizes, c)
	}
	if !training && (runningMean == nil || runningVar == nil) {
		return nil, fmt.Errorf("%w: eval batch_norm needs running_mean/running_var", ErrShapeMismatch)
	}
	per := product(is[2:]) // spatial per (n,c) cell
	saved := struct{ mean, invstd []float64 }{}
	inputs := []*Tensor[T]{input}
	if weight != nil {
		inputs = append(inputs, weight)
	}
	if bias != nil {
		inputs = append(inputs, bias)
	}
	TraceAttrs("eps", eps, "training", boolToInt64(training))
	return record("BatchNorm", inputs,
		func() (*Tensor[T], error) {
			xf := logicalFloats(input)
			half := isHalfT[T]()
			var mean, invstd []float64
			if training {
				mCount := input.Impl.Numel / c // N·spatial per channel
				mean = make([]float64, c)
				m2 := make([]float64, c)
				// 两遍：先求真 batch mean（与 torch 一致），再累积中心二阶矩。
				for i, v := range xf {
					mean[(i/per)%c] += v
				}
				for ch := range c {
					mean[ch] /= float64(mCount)
				}
				for i, v := range xf {
					d := v - mean[(i/per)%c]
					m2[(i/per)%c] += d * d
				}
				invstd = make([]float64, c)
				for ch := range c {
					if half {
						// torch half BN：save_mean/save_invstd 落盘即 f16，
						// invstd 在 f32 域 1/√(var+eps)（探针钉 normalize/
						// backward 全用 f16 落盘值解码）。f64 全链 14/32 位差。
						m32 := float32(m2[ch] / float64(mCount))
						iv32 := 1 / float32(math.Sqrt(float64(m32)+eps))
						mean[ch] = asFloat64(fromFloat64[T](mean[ch]))
						invstd[ch] = asFloat64(fromFloat64[T](float64(iv32)))
						continue
					}
					varr := m2[ch] / float64(mCount)
					invstd[ch] = 1 / math.Sqrt(varr+eps)
				}
				// running = (1−m)·running + m·batch；方差用无偏估计
				// （ATen 探针 rv' = (1−m)·rv + m·biased·n/(n−1)，n=1 不更新）。
				if runningMean != nil && runningVar != nil {
					bn := 1 - momentum
					rm, rv := runningMean.Impl.Data, runningVar.Impl.Data
					for ch := range c {
						bVar := m2[ch] / float64(mCount)
						if mCount > 1 {
							bVar *= float64(mCount) / float64(mCount-1)
						}
						if half {
							// half：running 更新 f32 域（探针 unbiased 变体
							// 残差 1/3 位差——torch 内部 Welford var 源差异）。
							b32, mo32 := float32(bn), float32(momentum)
							rm[runningMean.Impl.Offset+ch] = fromFloat64[T](float64(b32*float32(asFloat64(rm[runningMean.Impl.Offset+ch])) + mo32*float32(mean[ch])))
							rv[runningVar.Impl.Offset+ch] = fromFloat64[T](float64(b32*float32(asFloat64(rv[runningVar.Impl.Offset+ch])) + mo32*float32(bVar)))
							continue
						}
						rm[runningMean.Impl.Offset+ch] = fromFloat64[T](bn*asFloat64(rm[runningMean.Impl.Offset+ch]) + momentum*mean[ch])
						rv[runningVar.Impl.Offset+ch] = fromFloat64[T](bn*asFloat64(rv[runningVar.Impl.Offset+ch]) + momentum*bVar)
					}
				}
			} else {
				mean = make([]float64, c)
				invstd = make([]float64, c)
				rm, rv := logicalFloats(runningMean), logicalFloats(runningVar)
				for ch := range c {
					mean[ch] = rm[ch]
					if half {
						v32 := float32(rv[ch])
						invstd[ch] = float64(1 / float32(math.Sqrt(float64(v32)+eps)))
						continue
					}
					invstd[ch] = 1 / math.Sqrt(rv[ch]+eps)
				}
			}
			out := make([]float64, len(xf))
			w := onesFloat[T](c)
			if weight != nil {
				w = logicalFloats(weight)
			}
			b := make([]float64, c)
			if bias != nil {
				b = logicalFloats(bias)
			}
			for i, v := range xf {
				ch := (i / per) % c
				if half {
					// half normalize：f32 步进表达式单次编码（探针 0/32；
					// f64 全链 14/32）。
					x32, m32 := float32(v), float32(mean[ch])
					out[i] = float64((x32-m32)*float32(invstd[ch])*float32(w[ch]) + float32(b[ch]))
					continue
				}
				out[i] = (v-mean[ch])*invstd[ch]*w[ch] + b[ch]
			}
			// save batch statistics for backward
			saved.mean, saved.invstd = mean, invstd
			return tensorFrom(floatsAsT[T](out), is)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gf := logicalFloats(g)
			xf := logicalFloats(input)
			w := onesFloat[T](c)
			hasW := weight != nil
			if hasW {
				w = logicalFloats(weight)
			}
			gx := make([]float64, len(gf))
			var gw, gb []float64
			var gwt, gbt *Tensor[T]
			if hasW {
				gw = make([]float64, c)
			}
			if bias != nil {
				gb = make([]float64, c)
			}
			mean, invstd := saved.mean, saved.invstd
			// per-channel sums (needed for the batch terms in train mode)
			sumG := make([]float64, c)
			sumGXh := make([]float64, c)
			for i, v := range gf {
				ch := (i / per) % c
				xh := (xf[i] - mean[ch]) * invstd[ch]
				if gb != nil {
					gb[ch] += v
				}
				if gw != nil {
					gw[ch] += v * xh
				}
				sumG[ch] += v
				sumGXh[ch] += v * xh
				gx[i] = invstd[ch] * w[ch] * v
			}
			if training {
				// dL/dx = γ·invstd/m · (m·g − Σg − x̂·Σ(g·x̂)), m = N·spatial
				// (torch native_batch_norm: verified against torch autograd)
				for i := range gx {
					ch := (i / per) % c
					xh := (xf[i] - mean[ch]) * invstd[ch]
					m := float64(per * is[0]) // N·spatial per channel
					gx[i] = w[ch] * invstd[ch] / m * (m*gf[i] - sumG[ch] - xh*sumGXh[ch])
				}
			}
			gxt, err := tensorFrom(floatsAsT[T](gx), is)
			if err != nil {
				return nil, err
			}
			if gw != nil {
				if gwt, err = tensorFrom(floatsAsT[T](gw), []int{c}); err != nil {
					return nil, err
				}
			}
			if gb != nil {
				if gbt, err = tensorFrom(floatsAsT[T](gb), []int{c}); err != nil {
					return nil, err
				}
			}
			// 槽序与 inputs 一致：x、可选 γ、可选 β；nil 丢弃对应梯度。
			out := []*Tensor[T]{gxt, nil, nil}
			idx := 1
			if hasW {
				out[idx] = gwt
				idx++
			}
			if bias != nil {
				out[idx] = gbt
			}
			return out, nil
		})
}

// onesFloat returns a []float64 of ones (batch_norm's implicit γ=1).
func onesFloat[T DType](n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = 1
	}
	return out
}

// BatchNorm is the method form of BatchNorm.
func (x *Tensor[T]) BatchNorm(runningMean, runningVar, weight, bias *Tensor[T], training bool, momentum, eps float64) (*Tensor[T], error) {
	return BatchNorm(x, runningMean, runningVar, weight, bias, training, momentum, eps)
}

// RMSNorm normalizes the last len(normalizedShape) dims of x to unit
// root-mean-square (aten::rms_norm, torch 2.4+):
//
//	y = x / sqrt(mean(x²)+eps)
//
// followed by the optional affine weight (RMSNorm has no bias). weight,
// when non-nil, must match normalizedShape. Unlike LayerNorm no mean is
// subtracted and the variance is mean(x²).
//
// Backward uses the closed form
//
//	dx = gw*r - x*r³*mean(gw*x), dw = Σ_batch g*x*r
//
// with gw = g*weight and r = 1/sqrt(mean(x²)+eps) saved per row.
func RMSNorm[T DType](x *Tensor[T], normalizedShape []int, weight *Tensor[T], eps float64) (*Tensor[T], error) {
	sizes := x.Impl.Sizes
	r := len(sizes)
	k := len(normalizedShape)
	if k == 0 || k > r {
		return nil, fmt.Errorf("%w: rms_norm normalizedShape %v for rank %d", ErrShapeMismatch, normalizedShape, r)
	}
	if !slices.Equal(sizes[r-k:], normalizedShape) {
		return nil, fmt.Errorf("%w: rms_norm normalizedShape %v vs %v", ErrShapeMismatch, normalizedShape, sizes[r-k:])
	}
	if weight != nil && !slices.Equal(weight.Impl.Sizes, normalizedShape) {
		return nil, fmt.Errorf("%w: rms_norm weight %v vs %v", ErrShapeMismatch, weight.Impl.Sizes, normalizedShape)
	}
	M := product(sizes[:r-k])
	N := product(normalizedShape)
	inputs := []*Tensor[T]{x}
	if weight != nil {
		inputs = append(inputs, weight)
	}
	TraceAttrs("axis", int64(r-k), "eps", eps)
	if GPUHook != nil && GPUHook.RMSNorm != nil {
		if xf, ok := any(x).(*Tensor[float32]); ok && xf.Impl.Dev != nil {
			var wf *Tensor[float32]
			if weight != nil {
				wf = any(weight).(*Tensor[float32])
			}
			if out, handled, err := GPUHook.RMSNorm(xf, wf, eps, M, N); handled {
				return any(out).(*Tensor[T]), err
			}
		}
	}

	var rr []float64
	return record("RMSNorm", inputs,
		func() (*Tensor[T], error) {
			out, rs, err := rmsNormForward(x, M, N, weight, eps)
			rr = rs
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return rmsNormBackward(g, x, rr, M, N, weight), nil
		})
}

// RMSNorm is the method form of RMSNorm.
func (x *Tensor[T]) RMSNorm(normalizedShape []int, weight *Tensor[T], eps float64) (*Tensor[T], error) {
	return RMSNorm(x, normalizedShape, weight, eps)
}

func rmsNormForward[T DType](x *Tensor[T], M, N int, weight *Tensor[T], eps float64) (*Tensor[T], []float64, error) {
	xf := logicalFloats(x)
	var wf []float64
	if weight != nil {
		wf = logicalFloats(weight)
	}
	rr := make([]float64, M)
	data := make([]T, len(xf))
	for m := range M {
		base := m * N
		var ms float64
		for n := range N {
			ms += xf[base+n] * xf[base+n]
		}
		r := 1 / math.Sqrt(ms/float64(N)+eps)
		rr[m] = r
		for n := range N {
			v := xf[base+n] * r
			if wf != nil {
				v *= wf[n]
			}
			data[base+n] = fromFloat64[T](v)
		}
	}
	out, err := tensorFrom(data, x.Impl.Sizes)
	return out, rr, err
}

func rmsNormBackward[T DType](g, x *Tensor[T], rr []float64, M, N int, weight *Tensor[T]) []*Tensor[T] {
	gf := logicalFloats(g)
	xf := logicalFloats(x)
	var wf []float64
	if weight != nil {
		wf = logicalFloats(weight)
	}
	dx := make([]T, len(gf))
	var dwAcc []float64
	if weight != nil {
		dwAcc = make([]float64, N)
	}
	for m := range M {
		base := m * N
		r := rr[m]
		r3 := r * r * r
		var gwx float64
		for n := range N {
			gi := gf[base+n]
			if wf != nil {
				gi *= wf[n]
			}
			gwx += gi * xf[base+n]
		}
		gwx /= float64(N)
		for n := range N {
			gi := gf[base+n]
			if wf != nil {
				gi *= wf[n]
			}
			dx[base+n] = fromFloat64[T](gi*r - xf[base+n]*r3*gwx)
			if wf != nil {
				dwAcc[n] += gf[base+n] * xf[base+n] * r
			}
		}
	}
	gx, _ := tensorFrom(dx, x.Impl.Sizes)
	grads := []*Tensor[T]{gx}
	if weight != nil {
		gw, _ := tensorFrom(floatsAsT[T](dwAcc), weight.Impl.Sizes)
		grads = append(grads, gw)
	}
	return grads
}
