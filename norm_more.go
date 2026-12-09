package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// groupNormForward computes group-normalized output over [N,C,*spatial]:
// each sample/channel-group (groups chunks of C) is normalized with biased
// variance, then the optional per-channel affine is applied. Returns the
// saved per-(n,group) mean and rstd used by backward.
func groupNormForward[T DType](x *Tensor[T], groups int, weight, bias *Tensor[T], eps float64) (*Tensor[T], []float64, []float64, error) {
	sizes := x.impl.sizes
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
	sizes := x.impl.sizes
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
	sizes := x.impl.sizes
	if len(sizes) < 2 {
		return fmt.Errorf("%w: group_norm needs rank ≥ 2, got %v", ErrShapeMismatch, sizes)
	}
	if groups <= 0 || sizes[1]%groups != 0 {
		return fmt.Errorf("%w: group_norm groups=%d does not divide C=%d", ErrShapeMismatch, groups, sizes[1])
	}
	if weight != nil && !slices.Equal(weight.impl.sizes, []int{sizes[1]}) {
		return fmt.Errorf("%w: group_norm weight %v vs [C=%d]", ErrShapeMismatch, weight.impl.sizes, sizes[1])
	}
	if bias != nil && !slices.Equal(bias.impl.sizes, []int{sizes[1]}) {
		return fmt.Errorf("%w: group_norm bias %v vs [C=%d]", ErrShapeMismatch, bias.impl.sizes, sizes[1])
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
	if err := groupNormCheck(x, x.impl.sizes[1], weight, bias); err != nil {
		return nil, err
	}
	if (weight == nil) != (bias == nil) {
		return nil, fmt.Errorf("%w: instance_norm weight/bias must be both nil or both set", ErrShapeMismatch)
	}
	c := x.impl.sizes[1]
	if runningMean != nil && !slices.Equal(runningMean.impl.sizes, []int{c}) {
		return nil, fmt.Errorf("%w: instance_norm running_mean %v vs [C=%d]", ErrShapeMismatch, runningMean.impl.sizes, c)
	}
	if runningVar != nil && !slices.Equal(runningVar.impl.sizes, []int{c}) {
		return nil, fmt.Errorf("%w: instance_norm running_var %v vs [C=%d]", ErrShapeMismatch, runningVar.impl.sizes, c)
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
	sizes := x.impl.sizes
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
	rm, rv := runningMean.impl.data, runningVar.impl.data
	den := float64(n * (rest - 1)) // unbiased per-sample var averaged over N
	if rest == 1 {
		den = 1 // torch: single spatial element leaves var update degenerate
	}
	for ch := range c {
		bVar := m2[ch] / den
		rm[runningMean.impl.offset+ch] = fromFloat64[T]((1-momentum)*asFloat64(rm[runningMean.impl.offset+ch]) + momentum*mean[ch])
		rv[runningVar.impl.offset+ch] = fromFloat64[T]((1-momentum)*asFloat64(rv[runningVar.impl.offset+ch]) + momentum*bVar)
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
	sizes := x.impl.sizes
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
