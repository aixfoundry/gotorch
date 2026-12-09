package gotorch

import (
	"fmt"
	"math"
)

// Batch-11 creation-family ops (random, sequence, numerical-diff utilities).
// Existing helpers are called, never modified; RNG flows through the
// root-package rootRand seeded via Seed, matching Multinomial/Bernoulli.

// ---------------------------------------------------------------------------
// Random creation
// ---------------------------------------------------------------------------

// Binomial draws one Bernoulli trial per (count, prob) element pair with
// broadcasting (aten::binomial), using the root package RNG (seed with
// Seed). counts is the trial multiplicity, probs the success probability.
// Non-differentiable: discrete samples, never recorded. torch restricts
// binomial to floating dtypes and returns the input dtype; this impl reads
// values as float64 and returns T.
func Binomial[T DType](counts, probs *Tensor[T]) (*Tensor[T], error) {
	shape, err := broadcastShapes(counts.impl.sizes, probs.impl.sizes)
	if err != nil {
		return nil, fmt.Errorf("binomial: %w", err)
	}
	ic := broadcastImpls(shape, counts)
	ip := broadcastImpls(shape, probs)
	data := make([]T, product(shape))
	for i := range data {
		c := asFloat64(ic.data[broadcastIndex(ic, shape, i)])
		if c < 0 || math.IsNaN(c) {
			return nil, fmt.Errorf("%w: binomial count %v must be >= 0", ErrShapeMismatch, c)
		}
		p := asFloat64(ip.data[broadcastIndex(ip, shape, i)])
		if p < 0 || p > 1 || math.IsNaN(p) {
			return nil, fmt.Errorf("%w: binomial probability %v outside [0,1]", ErrShapeMismatch, p)
		}
		data[i] = fromFloat64[T](binomialSample(c, p))
	}
	return contig(nil, data, shape)
}

// Binomial is the method form of Binomial; the receiver is counts.
func (t *Tensor[T]) Binomial(probs *Tensor[T]) (*Tensor[T], error) { return Binomial(t, probs) }

// binomialSample draws once from B(n, p) as n Bernoulli(p) trials — exact
// for the small counts this op sees; the TJW inversion torch uses only pays
// off at large n (a reported shortcut: upgrade if large-n sampling matters).
func binomialSample(n, p float64) float64 {
	if p <= 0 {
		return 0
	}
	if p >= 1 {
		return math.Round(n)
	}
	var k int64
	for i := int64(0); i < int64(n); i++ {
		if rootRand.Float64() < p {
			k++
		}
	}
	return float64(k)
}

// contig builds a tensor from data with shape (dst kept for out= forms).
func contig[T DType](dst *Tensor[T], data []T, shape []int) (*Tensor[T], error) {
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	if err := res.impl.setSizesAndStrides(shape, nil); err != nil {
		return nil, err
	}
	if dst == nil {
		return res, nil
	}
	if len(dst.impl.data) < len(data) {
		return nil, fmt.Errorf("%w: dst storage %d < %d", ErrShapeMismatch, len(dst.impl.data), len(data))
	}
	copy(dst.impl.data, data)
	if err := dst.impl.setSizesAndStrides(shape, nil); err != nil {
		return nil, err
	}
	return dst, nil
}

// Normal returns a tensor of the given sizes filled with N(mean, std) from
// the root package RNG (aten::normal). mean/std may each be nil (scalar
// default 0/1), a 0-dim tensor, or a tensor broadcast against the other and
// the output size; std entries must be >= 0. Non-differentiable sampling,
// never recorded.
func Normal[T DType](mean, std *Tensor[T], sizes ...int) (*Tensor[T], error) {
	md, err := normalParam(mean, "mean")
	if err != nil {
		return nil, err
	}
	sd, err := normalParam(std, "std")
	if err != nil {
		return nil, err
	}
	shape := sizes
	if len(shape) == 0 {
		if md == nil {
			md = []float64{0}
		}
		if sd == nil {
			sd = []float64{1}
		}
		mt, _ := tensorFrom(md, append([]int(nil), sizesOf(mean)...))
		st, _ := tensorFrom(sd, append([]int(nil), sizesOf(std)...))
		shape, err = broadcastShapes(mt.impl.sizes, st.impl.sizes)
		if err != nil {
			return nil, fmt.Errorf("normal: %w", err)
		}
		if len(shape) == 0 {
			return nil, fmt.Errorf("%w: normal needs sizes or tensor params", ErrShapeMismatch)
		}
	}
	// Missing dims fill with the scalar default (NaN sentinel below).
	me, err := normalExpand(md, sizesOf(mean), shape)
	if err != nil {
		return nil, err
	}
	se, err := normalExpand(sd, sizesOf(std), shape)
	if err != nil {
		return nil, err
	}
	data := make([]float64, product(shape))
	for i := range data {
		m, s := me[i], se[i]
		if math.IsNaN(m) {
			m = 0
		}
		if math.IsNaN(s) {
			s = 1
		}
		if s < 0 {
			return nil, fmt.Errorf("%w: normal expects std >= 0.0, but found std %v", ErrShapeMismatch, s)
		}
		data[i] = m + s*rootRand.NormFloat64()
	}
	out := make([]T, len(data))
	for i, v := range data {
		out[i] = fromFloat64[T](v)
	}
	return contig(nil, out, shape)
}

// Normal is the method form of Normal; the receiver is mean.
func (t *Tensor[T]) Normal(std *Tensor[T], sizes ...int) (*Tensor[T], error) {
	return Normal(t, std, sizes...)
}

// normalParam validates one Normal parameter: nil (absent scalar) or a
// non-empty numeric tensor; returns its logical values.
func normalParam[T DType](t *Tensor[T], name string) ([]float64, error) {
	if t == nil || len(t.impl.sizes) == 0 {
		return nil, nil
	}
	if t.impl.numel == 0 {
		return nil, fmt.Errorf("%w: normal %s tensor is empty", ErrShapeMismatch, name)
	}
	return logicalFloats(t), nil
}

// sizesOf is nil-safe shape access.
func sizesOf[T DType](t *Tensor[T]) []int {
	if t == nil {
		return nil
	}
	return t.impl.sizes
}

// normalExpand broadcasts a parameter (values + source sizes) to shape;
// missing positions get NaN and are replaced by the scalar default in the
// fill loop (m=0, s=1 — torch's absent-parameter semantics).
func normalExpand(vals []float64, srcSizes, shape []int) ([]float64, error) {
	out := make([]float64, product(shape))
	for i := range out {
		out[i] = math.NaN()
	}
	if vals == nil {
		return out, nil
	}
	src, err := tensorFrom(append([]float64(nil), vals...), append([]int(nil), srcSizes...))
	if err != nil {
		return nil, err
	}
	view := broadcastImpls(shape, src)
	for i := range out {
		out[i] = view.data[broadcastIndex(view, shape, i)]
	}
	return out, nil
}

// RandintLike returns a tensor like like with values in [low, high) from the
// root package RNG (aten::randint_like). The result keeps like's shape; the
// dtype is int64 matching Randint (torch preserves the input dtype — a
// documented Go-side divergence since Randint here is int64-typed). The
// empty-interval error matches Randint/torch's `from >= to` failure.
func RandintLike[T DType](like *Tensor[T], low, high int64) (*Tensor[int64], error) {
	return Randint(low, high, like.Shape()...)
}

// ---------------------------------------------------------------------------
// Sequence creation
// ---------------------------------------------------------------------------

// LinspaceOut writes steps evenly spaced values from start to stop inclusive
// into dst (allocated when nil) — the out variant of the existing Linspace
// (aten::linspace.out). dst storage must hold steps elements.
func LinspaceOut[T Float](dst *Tensor[T], start, stop float64, steps int) (*Tensor[T], error) {
	lin, err := Linspace[T](start, stop, steps)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, lin)
}

// copyInto copies src's data and shape into dst (out= semantics; dst storage
// must hold src's numel, like binaryOp's dst rule).
func copyInto[T DType](dst, src *Tensor[T]) (*Tensor[T], error) {
	if dst == nil {
		return src, nil
	}
	if len(dst.impl.data) < src.impl.numel {
		return nil, fmt.Errorf("%w: dst storage %d < %d", ErrShapeMismatch, len(dst.impl.data), src.impl.numel)
	}
	copy(dst.impl.data[:src.impl.numel], src.impl.data)
	if err := dst.impl.setSizesAndStrides(src.impl.sizes, nil); err != nil {
		return nil, err
	}
	return dst, nil
}

// LogspaceBase writes base**Linspace(start, stop, steps) into dst when
// non-nil (aten::logspace.out). base must be positive; torch's default is
// 10. steps==1 yields exactly [base**start]; steps<=0 errors (torch allows
// steps=0 => empty, but the existing Linspace lane chose steps>0; kept for
// consistency — a reported divergence).
func LogspaceBase[T Float](dst *Tensor[T], start, stop float64, steps int, base float64) (*Tensor[T], error) {
	if base <= 0 {
		return nil, fmt.Errorf("%w: logspace base %v", ErrShapeMismatch, base)
	}
	lin, err := Linspace[T](start, stop, steps)
	if err != nil {
		return nil, err
	}
	data := make([]T, steps)
	for i, v := range lin.Data() {
		data[i] = fromFloat64[T](math.Pow(base, asFloat64(v)))
	}
	return contig(dst, data, []int{steps})
}

// ---------------------------------------------------------------------------
// Numerical-differentiation utilities (numpy-style, not autograd graphs)
// ---------------------------------------------------------------------------

// Gradient returns the numerical derivative of t along each requested dim
// (torch.gradient, edge_order=1). Interior points use central differences
// ((y[i+1]-y[i-1])/(x[i+1]-x[i-1]) for coordinates, /2h for uniform
// spacing); edges are one-sided. Overloads mirror torch: spacing as a scalar
// tensor (uniform, all dims), spacingList as per-dim uniform scalars
// (torch's tuple of Numbers), or coords as one 1-D coordinate tensor per
// dim (torch's tuple of Tensors). dim=nil gradients every dim; one output
// per dim. Non-differentiable (torch.gradient does not build a graph).
func Gradient[T DType](t *Tensor[T], spacing *Tensor[T], spacingList []float64, coords []*Tensor[T], dim []int) ([]*Tensor[T], error) {
	n := len(t.impl.sizes)
	if n == 0 {
		return nil, fmt.Errorf("%w: gradient on 0-dim tensor", ErrShapeMismatch)
	}
	dims := make([]int, n)
	if len(dim) > 0 {
		dims = append([]int(nil), dim...)
	} else {
		for i := range dims {
			dims[i] = i
		}
	}
	for i, d := range dims {
		dims[i] = normDim(d, n)
		if dims[i] < 0 {
			return nil, fmt.Errorf("%w: gradient dim %d of rank %d", ErrDimInvalid, dim[i], n)
		}
	}
	// Uniform spacing (scalar tensor or per-dim list) or coordinates.
	sp := make([]float64, n) // NaN = use coords
	for i := range sp {
		sp[i] = math.NaN()
	}
	coord := make(map[int][]float64, len(dims))
	switch {
	case len(coords) > 0:
		if len(coords) != len(dims) {
			return nil, fmt.Errorf("%w: gradient %d coordinate tensors for %d dims", ErrShapeMismatch, len(coords), len(dims))
		}
		for i, c := range coords {
			if c.impl.numel != t.impl.sizes[dims[i]] {
				return nil, fmt.Errorf("%w: gradient coords numel %d != dim %d size %d", ErrShapeMismatch, c.impl.numel, dims[i], t.impl.sizes[dims[i]])
			}
			vals := logicalFloats(c)
			for _, v := range vals {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					return nil, fmt.Errorf("%w: gradient coords must be finite", ErrShapeMismatch)
				}
			}
			coord[dims[i]] = vals
		}
	case len(spacingList) > 0:
		if len(spacingList) != len(dims) {
			return nil, fmt.Errorf("%w: gradient %d spacings for %d dims", ErrShapeMismatch, len(spacingList), len(dims))
		}
		for i, s := range spacingList {
			if s <= 0 {
				return nil, fmt.Errorf("%w: gradient spacing %v must be > 0", ErrShapeMismatch, s)
			}
			sp[dims[i]] = s
		}
	case spacing != nil:
		if spacing.impl.numel != 1 {
			return nil, fmt.Errorf("%w: gradient scalar spacing numel %d != 1", ErrShapeMismatch, spacing.impl.numel)
		}
		s := asFloat64(flatValue(spacing, 0))
		if s <= 0 {
			return nil, fmt.Errorf("%w: gradient spacing %v must be > 0", ErrShapeMismatch, s)
		}
		for _, d := range dims {
			sp[d] = s
		}
	default:
		for _, d := range dims {
			sp[d] = 1
		}
	}
	outs := make([]*Tensor[T], 0, len(dims))
	for _, d := range dims {
		out, err := gradientDim(t, d, sp[d], coord[d])
		if err != nil {
			return nil, err
		}
		outs = append(outs, out)
	}
	return outs, nil
}

// Gradient is the method form of Gradient (receiver is t).
func (t *Tensor[T]) Gradient(spacing *Tensor[T], spacingList []float64, coords []*Tensor[T], dim []int) ([]*Tensor[T], error) {
	return Gradient(t, spacing, spacingList, coords, dim)
}

// gradientDim computes the derivative along dim d: uniform spacing (or 1 when
// NaN with coords) or per-sample coordinates. Interior central differences,
// one-sided edges (edge_order=1). Non-differentiable like torch.
func gradientDim[T DType](t *Tensor[T], d int, uniform float64, coords []float64) (*Tensor[T], error) {
	sizes := t.impl.sizes
	if sizes[d] < 2 {
		return nil, fmt.Errorf("%w: gradient dimension size %d must be >= 2", ErrShapeMismatch, sizes[d])
	}
	gap := func(i, j int) float64 {
		if len(coords) > 0 {
			return coords[j] - coords[i]
		}
		return uniform * float64(j-i)
	}
	lanes := laneBases(t.impl.offset, t.impl.sizes, t.impl.strides, d)
	data := make([]T, t.impl.numel)
	m := sizes[d]
	for laneI, base := range lanes {
		for i := range m {
			var v float64
			switch {
			case i == 0:
				v = (asFloat64(flatAt(t, base, d, 1)) - asFloat64(flatAt(t, base, d, 0))) / gap(0, 1)
			case i == m-1:
				v = (asFloat64(flatAt(t, base, d, m-1)) - asFloat64(flatAt(t, base, d, m-2))) / gap(m-2, m-1)
			default:
				// torch interior (probe-pinned): dx-weighted mean of the two
				// adjacent segment slopes — equals the central difference for
				// uniform spacing, e.g. y=[1,4,9,16], x=[0,1,3,6] gives
				// [3, 2.8333, 2.4333, 2.3333], not the plain 2.6667 central.
				d0, d1 := gap(i-1, i), gap(i, i+1)
				sl := (asFloat64(flatAt(t, base, d, i)) - asFloat64(flatAt(t, base, d, i-1))) / d0
				sr := (asFloat64(flatAt(t, base, d, i+1)) - asFloat64(flatAt(t, base, d, i))) / d1
				v = (sl*d1 + sr*d0) / (d0 + d1)
			}
			off := outFlat(laneI, i, t.impl.sizes, d)
			data[off] = fromFloat64[T](v)
		}
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	if err := res.impl.setSizesAndStrides(append([]int(nil), sizes...), nil); err != nil {
		return nil, err
	}
	return res, nil
}

// outFlat maps (laneI, i) to the output's row-major flat position: the lane
// index enumerates the free dims row-major (laneBases order), the d slot
// carries i; the row-major flat of (free coords, i-at-d) folds back from the
// sizes with the d slot at i.
func outFlat(laneI, i int, sizes []int, d int) int {
	// Decode laneI into the free-dim coordinates (row-major, matching the
	// laneBases enumeration order over the non-d dims).
	idx := make([]int, len(sizes))
	rest := laneI
	for k := len(sizes) - 1; k >= 0; k-- {
		if k == d {
			continue
		}
		idx[k] = rest % sizes[k]
		rest /= sizes[k]
	}
	flat := 0
	mul := 1
	for k := len(sizes) - 1; k >= 0; k-- {
		if k == d {
			flat += i * mul
		} else {
			flat += idx[k] * mul
		}
		mul *= sizes[k]
	}
	return flat
}

// flatAt reads the value at lane base + i steps along dim d.
func flatAt[T DType](t *Tensor[T], base, d, i int) T {
	return t.impl.data[base+i*t.impl.strides[d]]
}

// Trapezoid integrates y along dim with the trapezoid rule
// (aten::trapezoid.dim). Either x (coordinates, 1-D matching y's dim size or
// the full shape of y) or dx (uniform) must be given; dim defaults to 0
// (torch's dim=-1 default only matches on 1-D y, so it is explicit here).
// Differentiable in y (weights 0.5 on segment ends, 1 interior); x is
// constant.
func Trapezoid[T DType](y *Tensor[T], x *Tensor[T], dx float64, dim int) (*Tensor[T], error) {
	return trapzImpl(y, x, dx, dim, false)
}

// Trapezoid is the method form of Trapezoid.
func (t *Tensor[T]) Trapezoid(x *Tensor[T], dx float64, dim int) (*Tensor[T], error) {
	return trapzImpl(t, x, dx, dim, false)
}

// CumulativeTrapezoid returns the running trapezoid integral along dim with
// the leading sample dropped (dim size shrinks to m-1)
// (aten::cumulative_trapezoid). Same x/dx rules as Trapezoid.
func CumulativeTrapezoid[T DType](y *Tensor[T], x *Tensor[T], dx float64, dim int) (*Tensor[T], error) {
	return trapzImpl(y, x, dx, dim, true)
}

// CumulativeTrapezoid is the method form of CumulativeTrapezoid.
func (t *Tensor[T]) CumulativeTrapezoid(x *Tensor[T], dx float64, dim int) (*Tensor[T], error) {
	return trapzImpl(t, x, dx, dim, true)
}

// trapzImpl integrates along dim: cumulative keeps running sums (dim size
// m-1); the full integral reduces dim away. Differentiable in y.
func trapzImpl[T DType](y *Tensor[T], x *Tensor[T], dx float64, dim int, cumulative bool) (*Tensor[T], error) {
	n := len(y.impl.sizes)
	if n == 0 {
		return nil, fmt.Errorf("%w: trapezoid on 0-dim tensor", ErrShapeMismatch)
	}
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: trapezoid dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	m := y.impl.sizes[d]
	if m < 2 {
		return nil, fmt.Errorf("%w: trapezoid dimension size %d must be >= 2", ErrShapeMismatch, m)
	}
	// x forms: 1-D coords shared by all lanes, or full-shape per-lane coords.
	perLane := x != nil && !sameShape(x.impl.sizes, []int{m}) && !sameShape(x.impl.sizes, y.impl.sizes)
	if x != nil {
		if sameShape(x.impl.sizes, y.impl.sizes) {
			perLane = y.impl.numel != m // full-shape (also covers 1-D y == x)
			if y.impl.numel == m {
				perLane = false // 1-D y with matching x: shared coords
			}
		} else if !sameShape(x.impl.sizes, []int{m}) {
			return nil, fmt.Errorf("%w: trapezoid x shape %v must be dim size %d or y shape %v", ErrShapeMismatch, x.impl.sizes, m, y.impl.sizes)
		}
	}
	if dx < 0 {
		return nil, fmt.Errorf("%w: trapezoid dx %v must be > 0", ErrShapeMismatch, dx)
	}
	shared := !perLane
	width := func(laneBase int, i int) float64 {
		switch {
		case shared && x != nil:
			return asFloat64(flatAt(x, 0, 0, i+1)) - asFloat64(flatAt(x, 0, 0, i))
		case perLane:
			return asFloat64(flatAt(x, laneBase, d, i+1)) - asFloat64(flatAt(x, laneBase, d, i))
		default:
			if dx > 0 {
				return dx
			}
			return 1
		}
	}
	lanes := laneBases(y.impl.offset, y.impl.sizes, y.impl.strides, d)
	seg := m - 1
	return record("Trapezoid", []*Tensor[T]{y},
		func() (*Tensor[T], error) {
			data := make([]T, 0, len(lanes)*seg)
			for _, base := range lanes {
				var laneOut []float64
				for i := 1; i < m; i++ {
					v := 0.5 * (asFloat64(flatAt(y, base, d, i-1)) + asFloat64(flatAt(y, base, d, i))) * width(base, i-1)
					laneOut = append(laneOut, v)
				}
				if cumulative {
					for i := 1; i < seg; i++ {
						laneOut[i] += laneOut[i-1]
					}
					for _, v := range laneOut {
						data = append(data, fromFloat64[T](v))
					}
				} else {
					var acc float64
					for _, v := range laneOut {
						acc += v
					}
					data = append(data, fromFloat64[T](acc))
				}
			}
			sizes := y.impl.sizes
			if cumulative {
				sizes = append([]int(nil), sizes...)
				sizes[d] = seg
			} else {
				sizes = dropDim(sizes, d)
			}
			res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
			if err := res.impl.setSizesAndStrides(sizes, nil); err != nil {
				return nil, err
			}
			return res, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// Full integral: dy_i = gOf*(0.5*w_{i-1} + 0.5*w_i). Cumulative:
			// y[i] enters segments i-1 (right end) and i (left end) and each
			// segment j feeds outputs j..seg-1, so each end weight folds the
			// suffix sums of the incoming grads.
			ga := make([]T, y.impl.numel)
			for lane, base := range lanes {
				gOf := 1.0
				var suf []float64
				if cumulative {
					suf = make([]float64, seg)
					var acc float64
					for i := seg - 1; i >= 0; i-- {
						acc += asFloat64(flatAt(g, base, d, i))
						suf[i] = acc
					}
				} else {
					gOf = asFloat64(flatValue(g, lane))
				}
				for i := range m {
					acc := 0.0
					if i > 0 {
						acc += 0.5 * width(base, i-1) * gOf
					}
					if i < m-1 {
						acc += 0.5 * width(base, i) * gOf
					}
					if cumulative {
						acc = 0.0
						if i > 0 {
							acc += 0.5 * width(base, i-1) * suf[i-1]
						}
						if i < seg {
							acc += 0.5 * width(base, i) * suf[i]
						}
					}
					ga[base+i*y.impl.strides[d]] = fromFloat64[T](acc)
				}
			}
			return []*Tensor[T]{contigLike(y, ga)}, nil
		})
}

// dropDim returns sizes with element d removed.
func dropDim(sizes []int, d int) []int {
	out := make([]int, 0, len(sizes)-1)
	for i, s := range sizes {
		if i != d {
			out = append(out, s)
		}
	}
	return out
}

// sameShape reports exact shape equality.
func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// ---------------------------------------------------------------------------
// Membership test
// ---------------------------------------------------------------------------

// Isin reports for each element of elements whether it equals any value of
// testElements (aten::isin.Tensor_Tensor). Probe-pinned against torch 2.12:
// the output shape equals elements' shape (never test-shaped — ([3],[2]),
// (3x1) vs (1x2), (2x3) vs (2x2) all keep elements' shape) and membership
// runs against the union of all test values, so incompatible shapes never
// error here ([4] vs [3] is legal for torch.isin while add would fail).
// Output is bool and never graphed (Compare-family convention). assumeUnique
// is an advisory hint (torch's searchsorted fast path; results are
// identical either way in this linear-scan implementation). invert flips
// the test (torch's invert=True).
func Isin[T DType](elements, testElements *Tensor[T], assumeUnique, invert bool) (*Tensor[bool], error) {
	_ = assumeUnique // hint only: linear scan is duplicate-safe
	tests := make([]any, 0, testElements.impl.numel)
	for v := range testElements.iterSeq() {
		tests = append(tests, any(v))
	}
	data := make([]bool, elements.impl.numel)
	i := 0
	for ev := range elements.iterSeq() {
		hit := false
		for _, tv := range tests {
			if eqAny(any(ev), tv) {
				hit = true
				break
			}
		}
		data[i] = hit != invert
		i++
	}
	out := &Tensor[bool]{impl: &tensorImpl[bool]{data: data}}
	_ = out.impl.setSizesAndStrides(append([]int(nil), elements.impl.sizes...), nil)
	return out, nil
}

// Isin is the method form of Isin; the receiver is elements.
func (t *Tensor[T]) Isin(testElements *Tensor[T], assumeUnique, invert bool) (*Tensor[bool], error) {
	return Isin(t, testElements, assumeUnique, invert)
}

// ---------------------------------------------------------------------------
// float_power
// ---------------------------------------------------------------------------

// FloatPowerS raises t to a scalar exponent with torch's float_power f64
// promotion (aten::float_power.Scalar: the result dtype is always float64,
// int inputs included). This repo's DType is compile-time fixed, so the f64
// kernel runs in float64 and writes back into T — a documented divergence:
// float32 T rounds torch's f64 result to f32; int64 T truncates fractional
// results on write-back (torch would keep 4^0.5=2 as f64 2.0; here int64 2).
// Differentiable in t (d/dt = e·t^(e-1), Pow.Scalar's rule) via Custom.
func FloatPowerS[T DType](t *Tensor[T], exponent float64) (*Tensor[T], error) {
	return record("FloatPowerS", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			i := 0
			for v := range t.iterSeq() {
				data[i] = fromFloat64[T](math.Pow(asFloat64(v), exponent))
				i++
			}
			return contigLike(t, data), nil
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga := make([]T, t.impl.numel)
			i := 0
			for v := range t.iterSeq() {
				// d/dt t^e = e * t^(e-1) = e * out / t (t≠0)
				tf := asFloat64(v)
				var d float64
				if tf != 0 {
					d = exponent * asFloat64(out.impl.data[i]) / tf
				} else if exponent == 1 {
					d = 1
				}
				ga[i] = fromFloat64[T](asFloat64(g.impl.data[g.impl.offset+i]) * d)
				i++
			}
			return []*Tensor[T]{contigLike(t, ga)}, nil
		})
}

// FloatPowerS is the method form of FloatPowerS.
func (t *Tensor[T]) FloatPowerS(exponent float64) (*Tensor[T], error) {
	return FloatPowerS(t, exponent)
}

// FloatPower raises t to e elementwise with broadcasting and float_power
// semantics (aten::float_power.Tensor_Tensor). Same promotion note as
// FloatPowerS: torch returns f64; here the f64 kernel (math.Pow, not the
// int64 integer ipow Pow uses) writes back into T. Differentiable with the
// Pow.Tensor_Tensor rules: dt = g·e·t^(e-1), de = g·out·ln(t).
func FloatPower[T DType](t, e *Tensor[T]) (*Tensor[T], error) {
	return record("FloatPower", []*Tensor[T]{t, e},
		func() (*Tensor[T], error) {
			shape, err := broadcastShapes(t.impl.sizes, e.impl.sizes)
			if err != nil {
				return nil, fmt.Errorf("float_power: %w", err)
			}
			it := broadcastImpls(shape, t)
			ie := broadcastImpls(shape, e)
			data := make([]T, product(shape))
			for i := range data {
				data[i] = fromFloat64[T](math.Pow(
					asFloat64(it.data[broadcastIndex(it, shape, i)]),
					asFloat64(ie.data[broadcastIndex(ie, shape, i)])))
			}
			res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
			if err := res.impl.setSizesAndStrides(shape, nil); err != nil {
				return nil, err
			}
			return res, nil
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			shape, _ := broadcastShapes(t.impl.sizes, e.impl.sizes)
			gt := make([]T, t.impl.numel)
			ge := make([]T, e.impl.numel)
			it := broadcastImpls(shape, t)
			ie := broadcastImpls(shape, e)
			for i := range product(shape) {
				f := broadcastIndex(it, shape, i)
				fi := broadcastIndex(ie, shape, i)
				gOf := asFloat64(g.impl.data[g.impl.offset+i])
				tf := asFloat64(it.data[f])
				ef := asFloat64(ie.data[fi])
				// sum-to-shape: accumulate by flat position of each input.
				gt[f%len(gt)] = fromFloat64[T](asFloat64(gt[f%len(gt)]) + gOf*ef*math.Pow(tf, ef-1))
				ge[fi%len(ge)] = fromFloat64[T](asFloat64(ge[fi%len(ge)]) + gOf*asFloat64(out.impl.data[out.impl.offset+i])*math.Log(tf))
			}
			return []*Tensor[T]{contigLike(t, gt), contigLike(e, ge)}, nil
		})
}

// FloatPower is the method form of FloatPower.
func (t *Tensor[T]) FloatPower(e *Tensor[T]) (*Tensor[T], error) { return FloatPower(t, e) }

// ---------------------------------------------------------------------------
// Aminmax
// ---------------------------------------------------------------------------

// Aminmax returns the (min, max) pair of t (aten::aminmax). With dim (a
// single int — torch's aminmax rejects tuples) both results reduce that dim
// away or keep it at size 1 with keepDim; dim must be explicitly marked
// absent with aminmaxNoDim to request the global reduction (0-dim outputs),
// since Go cannot overload by omitted argument.
func Aminmax[T DType](t *Tensor[T], dim int, keepDim bool) (mn, mx *Tensor[T], err error) {
	if dim == aminmaxNoDim {
		mn, err = Amin(t, nil, keepDim)
		if err != nil {
			return nil, nil, err
		}
		mx, err = Amax(t, nil, keepDim)
		return mn, mx, err
	}
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: aminmax dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if mn, err = Amin(t, []int{d}, keepDim); err != nil {
		return nil, nil, err
	}
	if mx, err = Amax(t, []int{d}, keepDim); err != nil {
		return nil, nil, err
	}
	return mn, mx, nil
}

// aminmaxNoDim requests the global (all-dims) Aminmax reduction.
const aminmaxNoDim = math.MinInt

// AminmaxGlobal reduces every dim: two 0-dim tensors (torch's aminmax()
// without dim).
func AminmaxGlobal[T DType](t *Tensor[T]) (mn, mx *Tensor[T], err error) {
	return Aminmax(t, aminmaxNoDim, false)
}

// Aminmax is the method form of Aminmax.
func (t *Tensor[T]) Aminmax(dim int, keepDim bool) (mn, mx *Tensor[T], err error) {
	return Aminmax(t, dim, keepDim)
}

// ---------------------------------------------------------------------------
// Cdist / Pdist
// ---------------------------------------------------------------------------

// Cdist computes pairwise p-norm distances between two batches of point
// sets (aten::cdist): x1 (…,M,P), x2 (…,N,P) with the batch dims broadcast
// to an output of (B,M,N). Supported p: any p >= 1 plus +Inf; p < 1 (torch
// counts them as "not a norm"; p=0/0.5 semantics differ per kernel) is
// rejected — a lane-spec-reported restriction.
func Cdist[T DType](x1, x2 *Tensor[T], p float64) (*Tensor[T], error) {
	if p < 1 && !math.IsInf(p, 1) || math.IsNaN(p) {
		return nil, fmt.Errorf("%w: cdist p %v: only p >= 1 or +Inf supported", ErrShapeMismatch, p)
	}
	if len(x1.impl.sizes) < 2 || len(x2.impl.sizes) < 2 {
		return nil, fmt.Errorf("%w: cdist expects >= 2-D inputs, got %v / %v", ErrShapeMismatch, x1.impl.sizes, x2.impl.sizes)
	}
	M, P := x1.impl.sizes[len(x1.impl.sizes)-2], x1.impl.sizes[len(x1.impl.sizes)-1]
	N, P2 := x2.impl.sizes[len(x2.impl.sizes)-2], x2.impl.sizes[len(x2.impl.sizes)-1]
	if P != P2 {
		return nil, fmt.Errorf("%w: cdist x1 P %d != x2 P %d", ErrShapeMismatch, P, P2)
	}
	bShape, err := broadcastShapes(x1.impl.sizes[:len(x1.impl.sizes)-2], x2.impl.sizes[:len(x2.impl.sizes)-2])
	if err != nil {
		return nil, fmt.Errorf("cdist: %w", err)
	}
	full := append(append([]int{}, bShape...), M, N)
	pInf := math.IsInf(p, 1)
	return record("Cdist", []*Tensor[T]{x1, x2},
		func() (*Tensor[T], error) {
			out := make([]T, 0, product(full))
			// Direct reads: batch flat over the broadcast shape, then the operand's
			// own (M|N, P) strides (no broadcast views — the free dims live on the
			// operand, so flat3-style views would mis-map P).
			r1, r2 := x1.impl, x2.impl
			m1s, m2s := r1.sizes[len(r1.sizes)-2], r2.sizes[len(r2.sizes)-2]
			k1s, k2s := r1.strides[len(r1.strides)-2], r2.strides[len(r2.strides)-2]
			p1s, p2s := r1.strides[len(r1.strides)-1], r2.strides[len(r2.strides)-1]
			at := func(r *tensorImpl[T], rows, ks, ps, batch int, row, k int) T {
				return r.data[r.offset+batch*rows*ks+row*ks+k*ps]
			}
			idx := make([]int, len(bShape))
			for range product(bShape) {
				// Batch flat with right-aligned broadcast of each operand's batch.
				batch1 := cdistBatchFlat(x1.impl.sizes[:len(x1.impl.sizes)-2], bShape, idx)
				batch2 := cdistBatchFlat(x2.impl.sizes[:len(x2.impl.sizes)-2], bShape, idx)
				for m := range M {
					for n := range N {
						var acc float64
						for k := range P {
							d := math.Abs(asFloat64(at(r1, m1s, k1s, p1s, batch1, m, k)) -
								asFloat64(at(r2, m2s, k2s, p2s, batch2, n, k)))
							if pInf {
								acc = max(acc, d)
							} else {
								acc += math.Pow(d, p)
							}
						}
						if !pInf {
							acc = math.Pow(acc, 1/p)
						}
						out = append(out, fromFloat64[T](acc))
					}
				}
				odometer(idx, bShape)
			}
			res := &Tensor[T]{impl: &tensorImpl[T]{data: out}}
			if err := res.impl.setSizesAndStrides(full, nil); err != nil {
				return nil, err
			}
			return res, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// Chain rule per pair (m,n): d/dx1[m,k] = g * d^(p-1)/D^(p-1) *
			// sign(x1-x2); the Inf norm scatters sign to all tied max diffs.
			g1 := make([]T, x1.impl.numel)
			g2 := make([]T, x2.impl.numel)
			r1, r2 := x1.impl, x2.impl
			m1s, m2s := r1.sizes[len(r1.sizes)-2], r2.sizes[len(r2.sizes)-2]
			k1s, k2s := r1.strides[len(r1.strides)-2], r2.strides[len(r2.strides)-2]
			p1s, p2s := r1.strides[len(r1.strides)-1], r2.strides[len(r2.strides)-1]
			b1, b2 := x1.impl.sizes[:len(x1.impl.sizes)-2], x2.impl.sizes[:len(x2.impl.sizes)-2]
			idx := make([]int, len(bShape))
			og := 0
			for range product(bShape) {
				batch1 := cdistBatchFlat(b1, bShape, idx)
				batch2 := cdistBatchFlat(b2, bShape, idx)
				for m := range M {
					for n := range N {
						gOf := asFloat64(g.impl.data[g.impl.offset+og])
						og++
						// Recompute the pair distance for the chain rule.
						diffs := make([]float64, P)
						var dnorm float64
						for k := range P {
							diffs[k] = asFloat64(r1.data[r1.offset+batch1*m1s*k1s+m*k1s+k*p1s]) -
								asFloat64(r2.data[r2.offset+batch2*m2s*k2s+n*k2s+k*p2s])
							ad := math.Abs(diffs[k])
							if pInf {
								dnorm = max(dnorm, ad)
							} else {
								dnorm += math.Pow(ad, p)
							}
						}
						if !pInf {
							dnorm = math.Pow(dnorm, 1/p)
						}
						for k := range P {
							d := diffs[k]
							ad := math.Abs(d)
							var di float64
							switch {
							case pInf:
								if ad == dnorm && ad > 0 {
									di = gOf * math.Copysign(1, d)
								}
							case dnorm == 0 || ad == 0:
								// zero pair: no gradient
							default:
								di = gOf * math.Pow(dnorm, 1-p) * math.Pow(ad, p-1) * math.Copysign(1, d)
							}
							i1 := r1.offset + batch1*m1s*k1s + m*k1s + k*p1s
							i2 := r2.offset + batch2*m2s*k2s + n*k2s + k*p2s
							g1[i1-r1.offset] = fromFloat64[T](asFloat64(g1[i1-r1.offset]) + di)
							g2[i2-r2.offset] = fromFloat64[T](asFloat64(g2[i2-r2.offset]) - di)
						}
					}
				}
				odometer(idx, bShape)
			}
			return []*Tensor[T]{contigLike(x1, g1), contigLike(x2, g2)}, nil
		})
}

// Cdist is the method form of Cdist.
func (t *Tensor[T]) Cdist(x2 *Tensor[T], p float64) (*Tensor[T], error) { return Cdist(t, x2, p) }

// cdistBatchFlat maps a broadcast batch position to the operand's batch flat
// slot (operand dims of size 1 stay at 0 per the broadcast rule).
func cdistBatchFlat(srcSizes, bShape, idx []int) int {
	flat := 0
	mul := 1
	for i := len(bShape) - 1; i >= 0; i-- {
		j := i + len(srcSizes) - len(bShape)
		if j >= 0 && srcSizes[j] != 1 {
			flat += idx[i] * mul
		}
		mul *= bShape[i]
	}
	return flat
}

// odometer advances idx over sizes.
func odometer(idx, sizes []int) {
	for i := len(idx) - 1; i >= 0; i-- {
		idx[i]++
		if idx[i] < sizes[i] {
			break
		}
		idx[i] = 0
	}
}

// Pdist computes pairwise distances among the rows of 2-D x (M, P), returned
// as a 1-D tensor of M*(M-1)/2 values in pair order (0,1),(0,2),…,(1,2),…
// (aten::pdist). Supported p: any p >= 1 plus +Inf (p < 1 rejected like
// Cdist). Differentiable: the p-norm chain rule, Inf-norm sign-scattered to
// all tied max elements.
func Pdist[T DType](x *Tensor[T], p float64) (*Tensor[T], error) {
	if p < 1 && !math.IsInf(p, 1) || math.IsNaN(p) {
		return nil, fmt.Errorf("%w: pdist p %v: only p >= 1 or +Inf supported", ErrShapeMismatch, p)
	}
	if len(x.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: pdist expects 2-D input, got %v", ErrShapeMismatch, x.impl.sizes)
	}
	rows, cols := x.impl.sizes[0], x.impl.sizes[1]
	pairs := rows * (rows - 1) / 2
	pInf := math.IsInf(p, 1)
	at := func(i, k int) float64 {
		return asFloat64(x.impl.data[x.impl.offset+i*x.impl.strides[0]+k*x.impl.strides[1]])
	}
	return record("Pdist", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			out := make([]T, 0, pairs)
			for i := range rows {
				for j := i + 1; j < rows; j++ {
					var acc float64
					for k := range cols {
						d := math.Abs(at(i, k) - at(j, k))
						if pInf {
							acc = max(acc, d)
						} else {
							acc += math.Pow(d, p)
						}
					}
					if !pInf {
						acc = math.Pow(acc, 1/p)
					}
					out = append(out, fromFloat64[T](acc))
				}
			}
			pt, err := tensorFrom(out, []int{pairs})
			if err != nil {
				return nil, err
			}
			return pt, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga := make([]T, x.impl.numel)
			pi := 0
			for i := range rows {
				for j := i + 1; j < rows; j++ {
					gOf := asFloat64(g.impl.data[g.impl.offset+pi])
					var sum float64
					for k := range cols {
						sum += math.Pow(math.Abs(at(i, k)-at(j, k)), p)
					}
					norm := math.Pow(sum, 1/p)
					for k := range cols {
						d := at(i, k) - at(j, k)
						ad := math.Abs(d)
						var di float64
						switch {
						case pInf:
							if ad == norm {
								di = gOf * math.Copysign(1, d)
							}
						case norm == 0 || ad == 0:
							// zero pair: no gradient (torch leaves 0)
						default:
							di = gOf * math.Pow(sum, 1/p-1) * math.Pow(ad, p-1) * math.Copysign(1, d)
						}
						ga[i*cols+k] = fromFloat64[T](asFloat64(ga[i*cols+k]) + di)
						ga[j*cols+k] = fromFloat64[T](asFloat64(ga[j*cols+k]) - di)
					}
					pi++
				}
			}
			return []*Tensor[T]{contigLike(x, ga)}, nil
		})
}

// Pdist is the method form of Pdist.
func (t *Tensor[T]) Pdist(p float64) (*Tensor[T], error) { return Pdist(t, p) }
