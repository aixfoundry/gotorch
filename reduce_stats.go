package gotorch

import (
	"fmt"
	"math"
	"slices"
	slices0 "slices"
	"sort"
)

// reduce_stats.go：归约/统计族第二批（torch 对齐 2.12.1）。
// 结构沿用 reduce.go / reduce_more.go 的惯例：record 包装可微算子、
// 非 record 直算不可微算子、双形态（方法 + 包级函数）同步提供。
//
// NaN 族走「掩码+掩码归约」模式：forward 逐槽跳过 NaN，backward 把梯度
// 散射到参与归约的非 NaN 位置（torch derivatives.yaml nanmean/nansum 语义，
// 已对 torch autograd 钉值）。全 NaN 槽位按 torch 返回 NaN/0 的约定处理。

// isNaNT reports whether v is NaN (float dtypes only; int/bool never NaN;
// half flavors decode to f32, payload preserved so NaN survives).
func isNaNT[T DType](v T) bool {
	switch x := any(v).(type) {
	case Float16:
		return x.Float32() != x.Float32()
	case BFloat16:
		return x.Float32() != x.Float32()
	case float32:
		return x != x
	case float64:
		return x != x
	default:
		return false
	}
}

// nanLaneStats 逐槽统计 NaN 掩码归约的累加量和参与计数。drop 标记被归约维，
// keep 输出尺寸为 1 的槽位形状。f 累加一个非 NaN 值到槽位。
// 返回 (每槽累加结果, 每槽非 NaN 计数)。全 NaN 槽位 count=0。
func nanLaneStats[T DType](t *Tensor[T], drop []bool, keepShape []int, init func() T, f func(acc T, v T) T) ([]T, []int, error) {
	if t.Impl.Numel == 0 {
		return nil, nil, fmt.Errorf("%w: NaN reduction of empty tensor", ErrShapeMismatch)
	}
	sizes := t.Impl.Sizes
	outNum := product(keepShape)
	acc := make([]T, outNum)
	count := make([]int, outNum)
	seen := make([]bool, outNum)
	idx := make([]int, len(sizes))
	for v := range t.IterSeq() {
		if !isNaNT(v) {
			of := outIndex(idx, sizes, drop)
			if seen[of] {
				acc[of] = f(acc[of], v)
			} else {
				acc[of] = v
				seen[of] = true
			}
			count[of]++
		}
		increment(idx, sizes)
	}
	for i := range acc {
		if !seen[i] {
			acc[i] = init() // 全 NaN 槽位：torch 约定值（sum→0、mean/max/min→NaN）
		}
	}
	return acc, count, nil
}

// nanScatter 把 backward 梯度散射回参与归约的位置：gExp 展开后的梯度值
// （可乘每槽系数 scale，如 1/count；nil 表示全 1）落在每个非 NaN 元素上，
// NaN 位置得 0。
func nanScatter[T DType](t *Tensor[T], gExp *Tensor[T], drop []bool, counts []int, scale func(of int) float64) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	data := make([]T, t.Impl.Numel)
	idx := make([]int, len(sizes))
	i := 0
	for v := range t.IterSeq() {
		if !isNaNT(v) {
			of := outIndex(idx, sizes, drop)
			s := 1.0
			if scale != nil {
				s = scale(of)
			}
			data[i] = fromFloat64[T](asFloat64(flatValue(gExp, i)) * s)
		}
		increment(idx, sizes)
		i++
	}
	_ = counts
	return contigLike(t, data), nil
}

// NanSum returns the sum ignoring NaN over dims (aten::nansum). NaN elements
// contribute nothing; an all-NaN slot sums to 0 (torch semantics). Gradients
// land on non-NaN elements only.
func (t *Tensor[T]) NanSum(dims []int) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	keepShape, outShape := keepOutShapes(sizes, drop)
	return record("NanSum", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			acc, _, err := nanLaneStats(t, drop, keepShape, func() T { return zeroTyped[T]() }, addRed[T])
			if err != nil {
				return nil, err
			}
			return tensorFrom(acc, outShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			_, counts, err := nanLaneStats(t, drop, keepShape, func() T { return zeroTyped[T]() }, addRed[T])
			if err != nil {
				return nil, err
			}
			gExp, err := expandReduced(g, sizes, drop)
			if err != nil {
				return nil, err
			}
			ga, err := nanScatter(t, gExp, drop, counts, nil)
			return []*Tensor[T]{ga}, err
		})
}

// NanSum is the function form of (*Tensor[T]).NanSum.
func NanSum[T DType](t *Tensor[T], dims []int) (*Tensor[T], error) { return t.NanSum(dims) }

// keepOutShapes returns the size-1 kept shape and the dims-dropped shape.
func keepOutShapes(sizes []int, drop []bool) ([]int, []int) {
	keepShape := make([]int, len(sizes))
	outShape := make([]int, 0, len(sizes))
	for i := range sizes {
		if drop[i] {
			keepShape[i] = 1
		} else {
			keepShape[i] = sizes[i]
			outShape = append(outShape, sizes[i])
		}
	}
	if len(outShape) == 0 {
		outShape = []int{}
	}
	return keepShape, outShape
}

// NanMean returns the mean ignoring NaN over dims (aten::nanmean). An
// all-NaN slot is NaN (torch semantics, zero-division avoided by pinning).
// Backward spreads g/count over the non-NaN elements of each slot.
func (t *Tensor[T]) NanMean(dims []int) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	keepShape, outShape := keepOutShapes(sizes, drop)
	return record("NanMean", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			acc, counts, err := nanLaneStats(t, drop, keepShape, func() T { return fromFloat64[T](math.NaN()) }, addRed[T])
			if err != nil {
				return nil, err
			}
			for i := range acc {
				if counts[i] > 0 {
					acc[i] = divScalar[T](counts[i])(acc[i])
				}
			}
			return tensorFrom(acc, outShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			_, counts, err := nanLaneStats(t, drop, keepShape, func() T { return zeroTyped[T]() }, addRed[T])
			if err != nil {
				return nil, err
			}
			gExp, err := expandReduced(g, sizes, drop)
			if err != nil {
				return nil, err
			}
			ga, err := nanScatter(t, gExp, drop, counts, func(of int) float64 {
				if counts[of] == 0 {
					return 0
				}
				return 1 / float64(counts[of])
			})
			return []*Tensor[T]{ga}, err
		})
}

// NanMean is the function form of (*Tensor[T]).NanMean.
func NanMean[T DType](t *Tensor[T], dims []int) (*Tensor[T], error) { return t.NanMean(dims) }

// NanMax returns the maximum ignoring NaN over dims (aten::nanmax via the
// numpy nanmax convention: all-NaN slot → NaN). Gradient lands on the
// first-seen maximum, matching maxRed folding.
func (t *Tensor[T]) NanMax(dims []int) (*Tensor[T], error) {
	return t.nanExtreme(dims, true)
}

// NanMax is the function form of (*Tensor[T]).NanMax.
func NanMax[T DType](t *Tensor[T], dims []int) (*Tensor[T], error) { return t.NanMax(dims) }

// NanMin returns the minimum ignoring NaN over dims (numpy nanmin convention).
func (t *Tensor[T]) NanMin(dims []int) (*Tensor[T], error) {
	return t.nanExtreme(dims, false)
}

// NanMin is the function form of (*Tensor[T]).NanMin.
func NanMin[T DType](t *Tensor[T], dims []int) (*Tensor[T], error) { return t.NanMin(dims) }

// nanExtreme shares the NanMax/NanMin forward+backward. The fold picks one
// input value unchanged so the extremum comparison in backward is exact.
func (t *Tensor[T]) nanExtreme(dims []int, wantMax bool) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	keepShape, outShape := keepOutShapes(sizes, drop)
	cmp := maxRed[T]
	if !wantMax {
		cmp = minRed[T]
	}
	var extKeep *Tensor[T]
	return record("NanMax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			acc, _, err := nanLaneStats(t, drop, keepShape, func() T { return fromFloat64[T](math.NaN()) }, cmp)
			if err != nil {
				return nil, err
			}
			extKeep, err = tensorFrom(acc, keepShape)
			if err != nil {
				return nil, err
			}
			return tensorFrom(acc, outShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gExp, err := expandReduced(g, sizes, drop)
			if err != nil {
				return nil, err
			}
			data := make([]T, t.Impl.Numel)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				if !isNaNT(v) && eqAny(any(v), any(flatValue(extKeep, outIndex(idx, sizes, drop)))) {
					data[i] = flatValue(gExp, i)
				}
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
}

// NanArgmax returns the flat index of the maximum ignoring NaN as a 0-dim
// int64 tensor (numpy nanargmax convention: NaN skipped, first-seen wins).
// All-NaN input errors. Non-differentiable (like ArgMax).
func (t *Tensor[T]) NanArgmax() (*Tensor[int64], error) {
	t = hostIfResident(t) // 驻留输入 D2H 兜底
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: nanargmax of empty tensor", ErrShapeMismatch)
	}
	bestIdx := -1
	var best T
	i := 0
	for v := range t.IterSeq() {
		if !isNaNT(v) && (bestIdx < 0 || gtAny(any(v), any(best))) {
			best, bestIdx = v, i
		}
		i++
	}
	if bestIdx < 0 {
		return nil, fmt.Errorf("%w: nanargmax of all-NaN tensor", ErrDimInvalid)
	}
	return scalarTensor(int64(bestIdx)), nil
}

// NanArgmax is the function form of (*Tensor[T]).NanArgmax.
func NanArgmax[T DType](t *Tensor[T]) (*Tensor[int64], error) { return t.NanArgmax() }

// NanArgmin returns the flat index of the minimum ignoring NaN. All-NaN
// input errors. Non-differentiable.
func (t *Tensor[T]) NanArgmin() (*Tensor[int64], error) {
	t = hostIfResident(t) // 驻留输入 D2H 兜底
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: nanargmin of empty tensor", ErrShapeMismatch)
	}
	bestIdx := -1
	var best T
	i := 0
	for v := range t.IterSeq() {
		if !isNaNT(v) && (bestIdx < 0 || ltAny(any(v), any(best))) {
			best, bestIdx = v, i
		}
		i++
	}
	if bestIdx < 0 {
		return nil, fmt.Errorf("%w: nanargmin of all-NaN tensor", ErrDimInvalid)
	}
	return scalarTensor(int64(bestIdx)), nil
}

// NanArgmin is the function form of (*Tensor[T]).NanArgmin.
func NanArgmin[T DType](t *Tensor[T]) (*Tensor[int64], error) { return t.NanArgmin() }

// NanMedian returns the lower median ignoring NaN as a 0-dim tensor (numpy
// nanmedian convention; torch nanmedian without dim). All-NaN input yields
// NaN (torch pins NaN, no error). Backward scatters onto the first position
// holding the median value among non-NaN elements (torch nanmedian marks one
// position differentiable).
func (t *Tensor[T]) NanMedian() (*Tensor[T], error) {
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: nanmedian of empty tensor", ErrShapeMismatch)
	}
	vals := logicalT(t)
	sorted := make([]T, 0, len(vals))
	for _, v := range vals {
		if !isNaNT(v) {
			sorted = append(sorted, v)
		}
	}
	var med T
	if len(sorted) == 0 {
		med = fromFloat64[T](math.NaN())
	} else {
		sort.SliceStable(sorted, func(a, b int) bool { return ltAny(any(sorted[a]), any(sorted[b])) })
		med = sorted[(len(sorted)-1)/2]
	}
	return record("NanMedian", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return scalarTensor(med), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			out, err := Zeros[T](t.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			gv := g.Impl.Data[g.Impl.Offset]
			for i, v := range vals {
				if !isNaNT(v) && eqAny(any(v), any(med)) {
					out.Impl.Data[i] = gv
					break
				}
			}
			return []*Tensor[T]{out}, nil
		})
}

// NanMedian is the function form of (*Tensor[T]).NanMedian.
func NanMedian[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.NanMedian() }

// NanVar returns the variance ignoring NaN over dims (numpy nanvar
// convention; torch exposes nanvar only through torch.nanmean composition —
// values pinned against numpy nanvar). unbiased divides by count−1.
// Backward: 2(x−mean)/denom on non-NaN elements.
func (t *Tensor[T]) NanVar(dims []int, unbiased bool) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	keepShape, outShape := keepOutShapes(sizes, drop)
	corr := 0
	if unbiased {
		corr = 1
	}
	var meanKeep *Tensor[T]
	return record("NanVar", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			acc, counts, err := nanLaneStats(t, drop, keepShape, func() T { return fromFloat64[T](math.NaN()) }, addRed[T])
			if err != nil {
				return nil, err
			}
			means := make([]T, len(acc))
			for i := range acc {
				if counts[i] > 0 {
					means[i] = divScalar[T](counts[i])(acc[i])
				} else {
					means[i] = fromFloat64[T](math.NaN())
				}
			}
			meanKeep, err = tensorFrom(means, keepShape)
			if err != nil {
				return nil, err
			}
			out := make([]T, len(acc))
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				if !isNaNT(v) {
					of := outIndex(idx, sizes, drop)
					if counts[of] > 0 {
						d := asFloat64(v) - asFloat64(means[of])
						out[of] = addRed(out[of], fromFloat64[T](d*d))
					}
				}
				increment(idx, sizes)
				i++
			}
			for i := range out {
				den := counts[i] - corr
				if den > 0 {
					out[i] = divScalar[T](den)(out[i])
				} else {
					out[i] = fromFloat64[T](math.NaN())
				}
			}
			return tensorFrom(out, outShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			_, counts, err := nanLaneStats(t, drop, keepShape, func() T { return zeroTyped[T]() }, addRed[T])
			if err != nil {
				return nil, err
			}
			gExp, err := expandReduced(g, sizes, drop)
			if err != nil {
				return nil, err
			}
			data := make([]T, t.Impl.Numel)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				if !isNaNT(v) {
					of := outIndex(idx, sizes, drop)
					n := counts[of]
					den := float64(n - corr)
					if n > 0 && den > 0 {
						gv := asFloat64(flatValue(gExp, i))
						data[i] = fromFloat64[T](gv * 2 * (asFloat64(v) - asFloat64(flatValue(meanKeep, of))) / den)
					}
				}
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
}

// NanVar is the function form of (*Tensor[T]).NanVar.
func NanVar[T DType](t *Tensor[T], dims []int, unbiased bool) (*Tensor[T], error) {
	return t.NanVar(dims, unbiased)
}

// NanStd returns the standard deviation ignoring NaN (sqrt of NanVar;
// numpy nanstd convention). Backward chains through 1/(2·std), 0 where the
// slot is degenerate.
func (t *Tensor[T]) NanStd(dims []int, unbiased bool) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	keepShape, outShape := keepOutShapes(sizes, drop)
	corr := 0
	if unbiased {
		corr = 1
	}
	var stdVals []float64
	var meanKeep *Tensor[T]
	return record("NanStd", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			v, _, err := t.nanVarSlots(drop, keepShape, outShape, corr)
			if err != nil {
				return nil, err
			}
			if meanKeep, _, err = t.nanMeanSlots(drop, keepShape); err != nil {
				return nil, err
			}
			stdVals = make([]float64, len(v))
			data := make([]T, len(v))
			for i := range v {
				stdVals[i] = math.Sqrt(asFloat64(v[i]))
				data[i] = fromFloat64[T](stdVals[i])
			}
			return tensorFrom(data, outShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			_, counts, err := nanLaneStats(t, drop, keepShape, func() T { return zeroTyped[T]() }, addRed[T])
			if err != nil {
				return nil, err
			}
			gExp, err := expandReduced(g, sizes, drop)
			if err != nil {
				return nil, err
			}
			data := make([]T, t.Impl.Numel)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				if !isNaNT(v) {
					of := outIndex(idx, sizes, drop)
					n := counts[of]
					den := float64(n - corr)
					if n > 0 && den > 0 && stdVals[of] != 0 {
						gv := asFloat64(flatValue(gExp, i))
						data[i] = fromFloat64[T](gv * (asFloat64(v) - asFloat64(flatValue(meanKeep, of))) / (stdVals[of] * den))
					}
				}
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
}

// NanStd is the function form of (*Tensor[T]).NanStd.
func NanStd[T DType](t *Tensor[T], dims []int, unbiased bool) (*Tensor[T], error) {
	return t.NanStd(dims, unbiased)
}

// nanMeanSlots computes NaN-ignored means into keepShape (helper for NanStd).
func (t *Tensor[T]) nanMeanSlots(drop []bool, keepShape []int) (*Tensor[T], []int, error) {
	acc, counts, err := nanLaneStats(t, drop, keepShape, func() T { return fromFloat64[T](math.NaN()) }, addRed[T])
	if err != nil {
		return nil, nil, err
	}
	for i := range acc {
		if counts[i] > 0 {
			acc[i] = divScalar[T](counts[i])(acc[i])
		}
	}
	mt, err := tensorFrom(acc, keepShape)
	return mt, counts, err
}

// nanVarSlots computes NaN-ignored variances over outShape (helper for NanStd).
func (t *Tensor[T]) nanVarSlots(drop []bool, keepShape, outShape []int, corr int) ([]T, []int, error) {
	meanT, counts, err := t.nanMeanSlots(drop, keepShape)
	if err != nil {
		return nil, nil, err
	}
	out := make([]T, product(keepShape))
	idx := make([]int, len(t.Impl.Sizes))
	i := 0
	for v := range t.IterSeq() {
		if !isNaNT(v) {
			of := outIndex(idx, t.Impl.Sizes, drop)
			if counts[of] > 0 {
				d := asFloat64(v) - asFloat64(flatValue(meanT, of))
				out[of] = addRed(out[of], fromFloat64[T](d*d))
			}
		}
		increment(idx, t.Impl.Sizes)
		i++
	}
	for j := range out {
		den := counts[j] - corr
		if den > 0 {
			out[j] = divScalar[T](den)(out[j])
		} else {
			out[j] = fromFloat64[T](math.NaN())
		}
	}
	return out, counts, nil
}

// reduce_stats.go（下半）：Mode / Quantile / NanQuantile / Cov / Corrcoef /
// Slogdet / Histc / Histogram / ArgWhere / Multinomial / Bernoulli。
// torch 2.12.1 语义，双形态同步。

// Mode returns the mode (most frequent value) along dim and the index of the
// winning value's LAST occurrence in the lane (torch pins: tie → smallest
// value; index → last position of the winning value). Values are
// differentiable — torch puts the full gradient on the last occurrence.
func (t *Tensor[T]) Mode(dim int) (*Tensor[T], *Tensor[int64], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: mode dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	sizes := t.Impl.Sizes
	laneLen := sizes[d]
	if laneLen == 0 {
		return nil, nil, fmt.Errorf("%w: mode of empty lane", ErrShapeMismatch)
	}
	outSizes := append([]int(nil), sizes...)
	outSizes[d] = 1
	outStrides := contigStrides(outSizes)
	sd := t.Impl.Strides[d]
	lanes := product(sizes) / laneLen
	// 每条 lane 的胜者：计数最大者；平局取值最小者；同值记最晚位置（torch 钉值）。
	type winner struct {
		val   T
		count int
		last  int
	}
	wins := make([]winner, lanes)
	for lane := range lanes {
		off := laneOffset(lane, sizes, d)
		base := t.Impl.Offset
		for i, c := range off {
			base += c * t.Impl.Strides[i]
		}
		// 先扫描计数（值可能乱序出现，最晚位置也要全量扫出）。
		counts := map[any]int{}
		vals := make([]T, 0, laneLen)
		for j := range laneLen {
			v := t.Impl.Data[base+j*sd]
			if counts[any(v)] == 0 {
				vals = append(vals, v)
			}
			counts[any(v)]++
		}
		best := vals[0]
		for _, v := range vals[1:] {
			if counts[any(v)] > counts[any(best)] ||
				(counts[any(v)] == counts[any(best)] && ltAny(any(v), any(best))) {
				best = v
			}
		}
		last := 0
		for j := laneLen - 1; j >= 0; j-- {
			if eqAny(any(t.Impl.Data[base+j*sd]), any(best)) {
				last = j
				break
			}
		}
		wins[lane] = winner{val: best, count: counts[any(best)], last: last}
	}
	var indices *Tensor[int64]
	values, err := record("Mode", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, lanes)
			ix := make([]int64, lanes)
			for lane := range lanes {
				off := laneOffset(lane, sizes, d)
				of := 0
				for i, c := range off {
					of += c * outStrides[i]
				}
				data[of] = wins[lane].val
				ix[of] = int64(wins[lane].last)
			}
			indices = &Tensor[int64]{Impl: &TensorImpl[int64]{Data: ix}}
			// setSizesAndStrides 不会失败：outSizes 来自合法源。
			_ = indices.Impl.SetSizesAndStrides(outSizes, nil)
			vout := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = vout.Impl.SetSizesAndStrides(outSizes, nil)
			return vout, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto()
			data := make([]T, t.Impl.Numel)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				lane := laneOrdinal(idx, sizes, d)
				if w := wins[lane]; eqAny(any(v), any(w.val)) && idx[d] == w.last {
					// 输出 flat：d 处为 0。
					of := 0
					for k, c := range idx {
						if k != d {
							of += c * outStrides[k]
						}
					}
					data[i] = flatValue(gg, of)
				}
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		},
		// jvp：值位切线直通（J·v = 最晚胜出位置 gather，indices 槽零）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			data := make([]T, lanes)
			sd := tans[0].Impl.Strides[d]
			for lane := range lanes {
				off := laneOffset(lane, sizes, d)
				base := tans[0].Impl.Offset
				for i, c := range off {
					base += c * tans[0].Impl.Strides[i]
				}
				of := 0
				for i, c := range off {
					of += c * outStrides[i]
				}
				data[of] = tans[0].Impl.Data[base+wins[lane].last*sd]
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(outSizes, nil)
			return out, nil
		})
	if err != nil {
		return nil, nil, err
	}
	return values, indices, nil
}

// Mode is the function form of (*Tensor[T]).Mode.
func Mode[T DType](t *Tensor[T], dim int) (*Tensor[T], *Tensor[int64], error) {
	return t.Mode(dim)
}

// laneOffset returns the d-axis-free coordinates of lane ordinal lane
// (row-major over non-d axes).
func laneOffset(lane int, sizes []int, d int) []int {
	off := make([]int, len(sizes))
	for i := len(sizes) - 1; i >= 0; i-- {
		if i == d {
			continue
		}
		off[i] = lane % sizes[i]
		lane /= sizes[i]
	}
	return off
}

// laneOrdinal is the inverse of laneOffset for a full coordinate idx.
func laneOrdinal(idx []int, sizes []int, d int) int {
	lane := 0
	for i, size := range slices.Backward(sizes) {
		if i == d {
			continue
		}
		lane = lane*size + idx[i]
	}
	return lane
}

// Quantile returns the q-th quantile(s) with linear interpolation
// (aten::quantile). q holds values in [0,1]. dim < 0 flattens first: a
// single-element q yields a 0-dim tensor, otherwise [len(q)]. dim ≥ 0
// reduces that dim: single q → dims dropped, otherwise [len(q), rest…].
// Differentiable: torch marks the gradient at the sorted-position neighbors
// (stable original order among ties; subgradient semantics, autograd-pinned).
func (t *Tensor[T]) Quantile(q []float64, dim int) (*Tensor[T], error) {
	return quantileImpl(t, q, dim, false)
}

// Quantile is the function form of (*Tensor[T]).Quantile.
func Quantile[T DType](t *Tensor[T], q []float64, dim int) (*Tensor[T], error) {
	return t.Quantile(q, dim)
}

// NanQuantile is Quantile ignoring NaN (numpy nanquantile convention;
// torch.nanquantile). All-NaN lanes yield NaN (torch pins NaN, no error).
func (t *Tensor[T]) NanQuantile(q []float64, dim int) (*Tensor[T], error) {
	return quantileImpl(t, q, dim, true)
}

// NanQuantile is the function form of (*Tensor[T]).NanQuantile.
func NanQuantile[T DType](t *Tensor[T], q []float64, dim int) (*Tensor[T], error) {
	return t.NanQuantile(q, dim)
}

// quantileImpl is the shared forward/backward for Quantile/NanQuantile.
func quantileImpl[T DType](t *Tensor[T], qs []float64, dim int, nan bool) (*Tensor[T], error) {
	for _, v := range qs {
		if v < 0 || v > 1 {
			return nil, fmt.Errorf("gotorch: quantile() q must be in the range [0, 1] but got %v", v)
		}
	}
	if len(qs) == 0 {
		return nil, fmt.Errorf("%w: quantile() q must be non-empty", ErrShapeMismatch)
	}
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: quantile() input tensor must be non-empty", ErrShapeMismatch)
	}
	n := len(t.Impl.Sizes)
	var d int
	if dim < 0 {
		d = -1 // flatten
	} else {
		if d = normDim(dim, n); d < 0 {
			return nil, fmt.Errorf("%w: quantile dim %d of rank %d", ErrDimInvalid, dim, n)
		}
	}
	// lane 集合：flatten 时一条 lane；否则沿非 d 轴枚举。
	laneLen := t.Impl.Numel
	var sizes []int
	if d >= 0 {
		sizes = t.Impl.Sizes
		laneLen = sizes[d]
	}
	if laneLen == 0 {
		return nil, fmt.Errorf("%w: quantile of empty lane", ErrShapeMismatch)
	}
	lanes := t.Impl.Numel / laneLen
	sd := 1
	if d >= 0 {
		sd = t.Impl.Strides[d]
	}
	// 输出形状与 flat：single q flatten → 0-dim；multi flatten → [len(qs)]；
	// single q + dim → sizes 折 d；multi + dim → d 处 len(qs)。
	var outSizes []int
	single := len(qs) == 1
	switch {
	case d < 0 && single:
		outSizes = []int{}
	case d < 0:
		outSizes = []int{len(qs)}
	case single:
		outSizes = make([]int, 0, len(sizes)-1)
		for i := range sizes {
			if i != d {
				outSizes = append(outSizes, sizes[i])
			}
		}
	default:
		// torch 多 q 输出把 q 轴放最前：[len(qs), rest…]（dim 轴被消去）。
		outSizes = append([]int{len(qs)}, sizes[:d]...)
		outSizes = append(outSizes, sizes[d+1:]...)
	}
	data := make([]T, product(outSizes))
	// 输出 slot：flatten 时 lane 只有一个（single→0，multi→k）；dim 情况下
	// multi 输出 [len(qs), rest…]，single 输出折掉 d 轴。
	slot := func(k, lane int) int {
		if d < 0 {
			if single {
				return 0
			}
			return k
		}
		rest := 1
		if !single {
			rest = product(outSizes) / len(qs)
		}
		of := 0
		if !single {
			of = k * rest
		}
		off := laneOffset(lane, sizes, d)
		if single {
			// 折掉 d 后，d 之后的轴位前移。
			mul := 1
			for i, size := range slices.Backward(sizes) {
				if i == d {
					continue
				}
				of += off[i] * mul
				mul *= size
			}
			return of
		}
		mul := 1
		for i, size := range slices.Backward(sizes) {
			if i == d {
				continue
			}
			of += off[i] * mul
			mul *= size
		}
		return of
	}
	// 每条 lane 的（压缩后）排序序列与 lo 位。
	type laneInfo struct {
		vals      []float64 // 压缩后非 NaN 序列（原 lane 顺序）
		pos       []int     // 压缩序列第 p 位对应的原 lane j
		sorted    []float64
		sortToPos []int // 排序位 s → 原顺序索引（stable）
	}
	info := make([]laneInfo, lanes)
	for lane := range lanes {
		off := laneOffset(lane, sizes, d)
		base := t.Impl.Offset
		for i, c := range off {
			base += c * t.Impl.Strides[i]
		}
		li := laneInfo{}
		for j := range laneLen {
			v := asFloat64(t.Impl.Data[base+j*sd])
			if !nan || !math.IsNaN(v) {
				li.vals = append(li.vals, v)
				li.pos = append(li.pos, j)
			}
		}
		order := make([]int, len(li.vals))
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(a, b int) bool { return li.vals[order[a]] < li.vals[order[b]] })
		li.sorted = make([]float64, len(order))
		for i, oi := range order {
			li.sorted[i] = li.vals[oi]
		}
		li.sortToPos = order
		info[lane] = li
	}
	for lane := range lanes {
		for k, v := range qs {
			val, _ := interpLinear(info[lane].sorted, v)
			data[slot(k, lane)] = fromFloat64[T](val)
		}
	}
	return record("Quantile", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return tensorFrom(data, outSizes) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto()
			flat := make([]T, t.Impl.Numel)
			for lane := range lanes {
				li := info[lane]
				if len(li.vals) == 0 {
					continue // 全 NaN lane：无梯度
				}
				for k := range qs {
					gv := asFloat64(flatValue(gg, slot(k, lane)))
					weights := quantileWeights(li.sorted, qs[k:k+1], []float64{gv})
					for s, w := range weights {
						if w == 0 {
							continue
						}
						// 排序位 s → 原顺序索引 → 原 lane 位置 j（stable 并列序）。
						j := li.pos[li.sortToPos[s]]
						f := laneFlat(t, lane, j, sizes, d)
						prev := asFloat64(flat[f])
						flat[f] = fromFloat64[T](prev + w)
					}
				}
			}
			ga, err := tensorFrom(flat, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
}

// laneFlat maps (lane ordinal, j along the d walk) to the row-major logical
// flat index in a tensorFrom-built input of the same sizes. Flatten (d<0)
// has a single lane walking j directly.
func laneFlat[T DType](t *Tensor[T], lane, j int, sizes []int, d int) int {
	if d < 0 {
		return j
	}
	off := laneOffset(lane, sizes, d)
	off[d] = j
	f := 0
	mul := 1
	for i, size := range slices.Backward(sizes) {
		f += off[i] * mul
		mul *= size
	}
	return f
}

// quantileWeights builds per-sorted-slot gradient weights for one q row.
func quantileWeights(sorted []float64, qs []float64, gs []float64) []float64 {
	weights := make([]float64, len(sorted))
	for k, v := range qs {
		pos := v * float64(len(sorted)-1)
		lo := int(pos)
		if lo >= len(sorted)-1 {
			weights[len(sorted)-1] += gs[k]
			continue
		}
		frac := pos - float64(lo)
		weights[lo] += gs[k] * (1 - frac)
		weights[lo+1] += gs[k] * frac
	}
	return weights
}

// interpLinear computes sorted[pos] + frac·(sorted[pos+1]−sorted[pos]) with
// pos = q·(n−1); returns the value and the lower sorted slot.
func interpLinear(sorted []float64, q float64) (float64, int) {
	pos := q * float64(len(sorted)-1)
	lo := int(pos)
	if lo >= len(sorted)-1 {
		return sorted[len(sorted)-1], len(sorted) - 1
	}
	frac := pos - float64(lo)
	return sorted[lo] + frac*(sorted[lo+1]-sorted[lo]), lo
}

// Cov returns the covariance matrix treating rows as variables and columns
// as observations (aten::cov, rowvar semantics): C = D·Dᵀ/(m−corr) with D
// the row-centered input. 1-D input is its own single observation series →
// scalar variance. correction subtracts from the observation count.
// Backward (autograd-pinned against torch): dx = 2·(Gs·D)/(m−corr) where
// Gs = (g+gᵀ)/2.
func (t *Tensor[T]) Cov(correction int) (*Tensor[T], error) {
	nv, obs, err := covShape(t)
	if err != nil {
		return nil, err
	}
	if obs-correction <= 0 {
		return nil, fmt.Errorf("%w: cov correction %d ≥ %d observations", ErrShapeMismatch, correction, obs)
	}
	den := float64(obs - correction)
	var centered []float64
	return record("Cov", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			rows := logicalFloats(t)
			centered = rowCenter(rows, nv, obs)
			out := make([]float64, nv*nv)
			for a := range nv {
				for b := range nv {
					s := 0.0
					for c := range obs {
						s += centered[a*obs+c] * centered[b*obs+c]
					}
					out[a*nv+b] = s / den
				}
			}
			if nv == 1 {
				return tensorFrom(fromFloat64s[T](out[:1]), []int{})
			}
			return tensorFrom(fromFloat64s[T](out), []int{nv, nv})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := logicalFloats(g)
			var gs [2][]float64
			if nv == 1 {
				gs[0] = []float64{gg[0]}
				gs[1] = []float64{gg[0]}
			} else {
				gs[0] = append([]float64(nil), gg...)
				gs[1] = append([]float64(nil), gg...)
			}
			data := make([]T, t.Impl.Numel)
			for a := range nv {
				for c := range obs {
					s := 0.0
					for b := range nv {
						s += (gs[0][a*nv+b] + gs[1][b*nv+a]) / 2 * centered[b*obs+c]
					}
					data[a*obs+c] = fromFloat64[T](2 * s / den)
				}
			}
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
}

// Cov is the function form of (*Tensor[T]).Cov.
func Cov[T DType](t *Tensor[T], correction int) (*Tensor[T], error) { return t.Cov(correction) }

// fromFloat64s converts a float64 slice to a []T.
func fromFloat64s[T DType](f []float64) []T {
	out := make([]T, len(f))
	for i := range f {
		out[i] = fromFloat64[T](f[i])
	}
	return out
}

// covShape validates Cov/Corrcoef input: 1-D (nv=1) or 2-D [vars, obs].
func covShape[T DType](t *Tensor[T]) (nv, obs int, err error) {
	switch len(t.Impl.Sizes) {
	case 1:
		return 1, t.Impl.Sizes[0], nil
	case 2:
		return t.Impl.Sizes[0], t.Impl.Sizes[1], nil
	default:
		return 0, 0, fmt.Errorf("%w: cov expects 1-D or 2-D input, got %v", ErrShapeMismatch, t.Impl.Sizes)
	}
}

// rowCenter subtracts each row's mean (rowvar: rows are variables).
func rowCenter(rows []float64, nv, obs int) []float64 {
	out := append([]float64(nil), rows...)
	for a := range nv {
		s := 0.0
		for c := range obs {
			s += out[a*obs+c]
		}
		s /= float64(obs)
		for c := range obs {
			out[a*obs+c] -= s
		}
	}
	return out
}

// Corrcoef returns the Pearson correlation matrix (aten::corrcoef): the
// centered rows normalized by their L2 norms, clamped to [-1,1] by torch.
// 1-D input yields the 0-dim tensor 1. Backward follows the autograd-pinned
// closed form: main = 2((Gs/(s·sᵀ))·D)/s + s-chain −2(Gs∘C)·D/s³, with the
// clamp mask applied (gradient zero where |C| ≥ 1).
func (t *Tensor[T]) Corrcoef() (*Tensor[T], error) {
	nv, obs, err := covShape(t)
	if err != nil {
		return nil, err
	}
	if obs == 0 {
		return nil, fmt.Errorf("%w: corrcoef of empty tensor", ErrShapeMismatch)
	}
	var centered []float64
	var norms []float64
	var corr []float64
	return record("Corrcoef", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			rows := logicalFloats(t)
			centered = rowCenter(rows, nv, obs)
			norms = make([]float64, nv)
			for a := range nv {
				s := 0.0
				for c := range obs {
					s += centered[a*obs+c] * centered[a*obs+c]
				}
				norms[a] = math.Sqrt(s)
			}
			corr = make([]float64, nv*nv)
			for a := range nv {
				for b := range nv {
					if norms[a] == 0 || norms[b] == 0 {
						corr[a*nv+b] = math.NaN()
					} else {
						corr[a*nv+b] = math.Min(1, math.Max(-1,
							dotObs(centered, norms, nv, obs, a, b)))
					}
				}
			}
			if nv == 1 {
				return tensorFrom(fromFloat64s[T](corr[:1]), []int{})
			}
			return tensorFrom(fromFloat64s[T](corr), []int{nv, nv})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			gg := logicalFloats(g)
			var gs [2][]float64
			if nv == 1 {
				gs[0] = []float64{gg[0]}
				gs[1] = []float64{gg[0]}
			} else {
				gs[0] = append([]float64(nil), gg...)
				gs[1] = append([]float64(nil), gg...)
			}
			for a := range nv {
				if norms[a] == 0 {
					continue
				}
				// W_ab = Gs_ab/(s_a s_b)（clamp mask：|C|<1 才有梯度）。
				// main: 2·Σ_b (Gs_ab/(s_a s_b))·D_bc / s_a
				// s-chain: −2·Σ_b W_ab·C_ab/s_a · D_ac/s_a
				// main[c] = 2/s_a · Σ_b W_ab·D_bc；q = Σ_b W_ab·C_ab（clamp mask 内）。
				q := 0.0
				main := make([]float64, obs)
				for b := range nv {
					if norms[b] == 0 || corr[a*nv+b] >= 1 || corr[a*nv+b] <= -1 {
						continue // clamp 边界外梯度为 0
					}
					gab := (gs[0][a*nv+b] + gs[1][b*nv+a]) / 2
					for c := range obs {
						main[c] += gab / norms[b] * centered[b*obs+c]
					}
					q += gab * corr[a*nv+b]
				}
				sc := -2 * q / (norms[a] * norms[a])
				for c := range obs {
					v := 2*main[c]/norms[a] + sc*centered[a*obs+c]
					data[a*obs+c] = fromFloat64[T](v)
				}
				// mean-chain：D = X − rowmean(X) 扣除行均值。
				s := 0.0
				for c := range obs {
					s += asFloat64(data[a*obs+c])
				}
				s /= float64(obs)
				for c := range obs {
					data[a*obs+c] = fromFloat64[T](asFloat64(data[a*obs+c]) - s)
				}
			}
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
}

// dotObs computes the raw inner product of centered rows a,b (obs terms).
func dotObs(centered []float64, norms []float64, nv, obs, a, b int) float64 {
	s := 0.0
	for c := range obs {
		s += centered[a*obs+c] * centered[b*obs+c]
	}
	return s / (norms[a] * norms[b])
}

// Corrcoef is the function form of (*Tensor[T]).Corrcoef.
func Corrcoef[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Corrcoef() }

// Slogdet returns the sign and log absolute determinant of square matrices
// (aten::linalg_slogdet), batched over leading dims. Computed by
// fraction-free-free partial-pivot Gaussian elimination in float64
// (shortcut: no LU factor cache in this repo; pure f64 elimination is
// exact enough for the pinned f64 test cases). Singular matrices yield
// sign 0 and logabs −Inf (torch semantics). Backward: d log|det| = tr(A⁻¹·dA),
// d sign = sign·(d log|det| − d det/det)... implemented via the adjugate:
// grad = adj(A)ᵀ·g_sign + adj(A)ᵀ·A⁻¹ᵀ·g_logabs, zero when singular.
func (t *Tensor[T]) Slogdet() (*Tensor[T], *Tensor[T], error) {
	sizes := t.Impl.Sizes
	n := len(sizes)
	if n < 2 || sizes[n-1] != sizes[n-2] {
		return nil, nil, fmt.Errorf("%w: slogdet expects square matrices, got %v", ErrShapeMismatch, sizes)
	}
	dim := sizes[n-1]
	batch := product(sizes[:n-2])
	// 批量基址：只走前导维（2-D 时就是 [t.Impl.Offset]）。
	inBases := make([]int, 1, max(batch, 1))
	inBases[0] = t.Impl.Offset
	if n > 2 {
		inBases = inBases[:0]
		idx := make([]int, n-2)
		lead := sizes[:n-2]
		for range batch {
			off := t.Impl.Offset
			for i := range idx {
				off += idx[i] * t.Impl.Strides[i]
			}
			inBases = append(inBases, off)
			increment(idx, lead)
		}
	}
	// 行主序展平批量矩阵。
	mats := make([][]float64, batch)
	for b, base := range inBases {
		m := make([]float64, dim*dim)
		for r := range dim {
			for c := range dim {
				m[r*dim+c] = asFloat64(t.Impl.Data[base+r*t.Impl.Strides[n-1]+c*t.Impl.Strides[n-2]])
			}
		}
		mats[b] = m
	}
	slog := make([]slogdetRes, batch)
	for b := range batch {
		slog[b] = slogdetOne(mats[b], dim)
	}
	signShape := append([]int(nil), sizes[:n-2]...)
	logShape := append([]int(nil), sizes[:n-2]...)
	if len(signShape) == 0 {
		signShape = []int{}
		logShape = []int{}
	}
	var signs, logs *Tensor[T]
	logs, err := record("Slogdet", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			sd := make([]T, batch)
			ld := make([]T, batch)
			for b := range batch {
				sd[b] = fromFloat64[T](slog[b].sign)
				ld[b] = fromFloat64[T](slog[b].logabs)
			}
			var err error
			signs, err = tensorFrom(sd, signShape)
			if err != nil {
				return nil, err
			}
			logs, err = tensorFrom(ld, logShape)
			return logs, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto()
			data := make([]T, t.Impl.Numel)
			for b, base := range inBases {
				if slog[b].singular {
					continue // 奇异：梯度 0（torch 该点不可微）
				}
				gl := asFloat64(flatValue(gg, b))
				adj := adjugate(mats[b], dim, slog[b].det)
				for r := range dim {
					for c := range dim {
						// d log|det|/dA_rc = (A⁻¹)ᵀ_rc；torch 把 sign 视为常数。
						g := gl * adj[r*dim+c] / slog[b].det
						data[base+r*t.Impl.Strides[n-1]+c*t.Impl.Strides[n-2]] = fromFloat64[T](g)
					}
				}
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, err
	}
	return signs, logs, nil
}

// batchFlat maps (batch, r, c) to the storage position of element (r,c).
func batchFlat[T DType](b, r, dim, c int, inBases []int, t *Tensor[T], n int) int {
	_ = b
	_ = r
	_ = c
	_ = dim
	_ = inBases
	_ = t
	_ = n
	return 0
}

// slogdetRes carries one matrix's elimination outcome.
type slogdetRes struct {
	sign      float64
	logabs    float64
	det       float64
	singular  bool
	adjugates []float64
}

// slogdetOne runs partial-pivot Gaussian elimination; det = sign·∏pivot.
// Non-singular matrices also get det for the adjugate-based backward.
func slogdetOne(m []float64, dim int) slogdetRes {
	a := append([]float64(nil), m...)
	sign := 1.0
	logabs := 0.0
	det := 1.0
	for k := range dim {
		// 列主元。
		piv, p := math.Abs(a[k*dim+k]), k
		for r := k + 1; r < dim; r++ {
			if v := math.Abs(a[r*dim+k]); v > piv {
				piv, p = v, r
			}
		}
		if piv == 0 {
			return slogdetRes{sign: math.Copysign(0, sign), logabs: math.Inf(-1), singular: true}
		}
		if p != k {
			for c := range dim {
				a[k*dim+c], a[p*dim+c] = a[p*dim+c], a[k*dim+c]
			}
			sign = -sign
		}
		pv := a[k*dim+k]
		logabs += math.Log(math.Abs(pv))
		det *= pv
		for r := k + 1; r < dim; r++ {
			f := a[r*dim+k] / pv
			for c := k; c < dim; c++ {
				a[r*dim+c] -= f * a[k*dim+c]
			}
		}
	}
	return slogdetRes{sign: sign * copysign1(det), logabs: logabs, det: det}
}

// copysign1 returns ±1 from the sign of d (0 → +1).
func copysign1(d float64) float64 {
	if d < 0 {
		return -1
	}
	return 1
}

// adjugate computes adj(A) = det(A)·A⁻¹ by cofactor expansion over the
// first row of Gaussian-eliminated minors — shortcut: O(n⁴) direct minors,
// fine for the small pinned matrices; upgrade to cached LU when larger.
func adjugate(m []float64, dim int, det float64) []float64 {
	adj := make([]float64, dim*dim)
	a := append([]float64(nil), m...)
	inv := make([]float64, dim*dim)
	for i := range dim {
		inv[i*dim+i] = 1
	}
	for k := range dim {
		piv, p := math.Abs(a[k*dim+k]), k
		for r := k + 1; r < dim; r++ {
			if v := math.Abs(a[r*dim+k]); v > piv {
				piv, p = v, r
			}
		}
		if p != k {
			for c := range dim {
				a[k*dim+c], a[p*dim+c] = a[p*dim+c], a[k*dim+c]
				inv[k*dim+c], inv[p*dim+c] = inv[p*dim+c], inv[k*dim+c]
			}
		}
		pv := a[k*dim+k]
		for c := range dim {
			a[k*dim+c] /= pv
			inv[k*dim+c] /= pv
		}
		for r := range dim {
			if r == k {
				continue
			}
			f := a[r*dim+k]
			for c := range dim {
				a[r*dim+c] -= f * a[k*dim+c]
				inv[r*dim+c] -= f * inv[k*dim+c]
			}
		}
	}
	for i := range dim {
		for j := range dim {
			adj[i*dim+j] = inv[j*dim+i] * det // adj = det·A⁻¹（转置存放 cofactor）
		}
	}
	return adj
}

// Slogdet is the function form of (*Tensor[T]).Slogdet.
func Slogdet[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[T], error) { return t.Slogdet() }

// Histc returns the bin counts of a 1-D float tensor over [min, max] with
// the given number of bins (aten::histc; legacy op, no gradient). Values
// outside [min, max) fall in the last bin when equal to max; out-of-range
// and NaN values are skipped. min == max puts all matching values in the
// middle bin (torch-pinned).
func (t *Tensor[T]) Histc(bins int, min, max float64) (*Tensor[int64], error) {
	if len(t.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: histc expects 1-D input, got %v", ErrShapeMismatch, t.Impl.Sizes)
	}
	if bins <= 0 {
		return nil, fmt.Errorf("%w: histc bins must be > 0, got %d", ErrShapeMismatch, bins)
	}
	if max < min {
		return nil, fmt.Errorf("%w: histc max %v must be ≥ min %v", ErrShapeMismatch, max, min)
	}
	hist := make([]int64, bins)
	for v := range t.IterSeq() {
		x := asFloat64(v)
		if math.IsNaN(x) || x < min || x > max {
			continue
		}
		b := histBin(x, bins, min, max)
		hist[b]++
	}
	return tensorFrom(hist, []int{bins})
}

// histBin maps x in [min,max] to a bin index with the max-equal-to-max →
// last-bin and min==max → middle-bin conventions.
func histBin(x float64, bins int, min, max float64) int {
	if min == max {
		return bins / 2
	}
	b := int((x - min) / (max - min) * float64(bins))
	if b >= bins {
		return bins - 1
	}
	return b
}

// Histc is the function form of (*Tensor[T]).Histc.
func Histc[T DType](t *Tensor[T], bins int, min, max float64) (*Tensor[int64], error) {
	return t.Histc(bins, min, max)
}

// Histogram counts values between consecutive bin edges (aten::histogram,
// edge-array variant; no gradient). Edges must be 1-D with ≥ 2 entries in
// non-decreasing order; counts are returned as a float64 tensor of len-1
// bins with the edges echoed (torch return convention). A value on a shared
// edge counts toward the higher bin except the last edge, which is
// right-closed. Values outside the edge range are skipped.
func Histogram[T DType](t *Tensor[T], edges *Tensor[float64]) (*Tensor[float64], *Tensor[float64], error) {
	if len(edges.Impl.Sizes) != 1 || edges.Impl.Numel < 2 {
		return nil, nil, fmt.Errorf("%w: histogram edges must be 1-D with ≥ 2 entries, got %v", ErrShapeMismatch, edges.Impl.Sizes)
	}
	e := logicalFloats(edges)
	for i := 1; i < len(e); i++ {
		if e[i] < e[i-1] {
			return nil, nil, fmt.Errorf("%w: histogram edges must be non-decreasing", ErrShapeMismatch)
		}
	}
	hist := make([]float64, len(e)-1)
	for v := range t.IterSeq() {
		x := asFloat64(v)
		if math.IsNaN(x) || x < e[0] || x > e[len(e)-1] {
			continue
		}
		// torch 约定：值 == 内部边归上一段（右开变右闭），末边右闭。
		// bin = (≤x 的边数) − 1，钳到 [0, bins-1]。
		i := max(
			// 第一个 >x 的边之前的段
			sort.SearchFloat64s(e, math.Nextafter(x, math.Inf(1)))-1, 0)
		if i >= len(hist) {
			i = len(hist) - 1
		}
		hist[i]++
	}
	h, err := tensorFrom(hist, []int{len(hist)})
	if err != nil {
		return nil, nil, err
	}
	return h, edges, nil
}

// Histogram is the method form of Histogram (values only; edges returned by
// the function form). Kept as a single function because the method form
// would shadow the tensor's own data with an unused edges argument.
func (t *Tensor[T]) Histogram(edges *Tensor[float64]) (*Tensor[float64], *Tensor[float64], error) {
	return Histogram(t, edges)
}

// Multinomial draws numSamples indices from the categorical distribution
// given by the 1-D non-negative weights (aten::multinomial) using the root
// package RNG; replacement controls with/without replacement. Without
// replacement numSamples must not exceed the number of positive weights'
// support length (torch: ≤ numel). Non-differentiable: discrete samples.
func Multinomial[T DType](probs *Tensor[T], numSamples int, replacement bool) (*Tensor[int64], error) {
	if len(probs.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: multinomial expects 1-D input, got %v", ErrShapeMismatch, probs.Impl.Sizes)
	}
	if numSamples < 0 {
		return nil, fmt.Errorf("%w: multinomial num_samples %d", ErrShapeMismatch, numSamples)
	}
	w := logicalFloats(probs)
	total := 0.0
	for _, v := range w {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return nil, fmt.Errorf("%w: multinomial probabilities must be non-negative and finite", ErrShapeMismatch)
		}
		total += v
	}
	if total <= 0 {
		return nil, fmt.Errorf("%w: multinomial probabilities must sum > 0", ErrShapeMismatch)
	}
	if !replacement && numSamples > len(w) {
		return nil, fmt.Errorf("%w: multinomial without replacement cannot draw %d of %d", ErrShapeMismatch, numSamples, len(w))
	}
	live := append([]float64(nil), w...)
	out := make([]int64, numSamples)
	for s := range numSamples {
		var acc float64
		sum := 0.0
		for _, v := range live {
			sum += v
		}
		r := rootRand.Float64() * sum
		pick := len(live) - 1
		for i, v := range live {
			acc += v
			if r < acc {
				pick = i
				break
			}
		}
		out[s] = int64(pick)
		if !replacement {
			live[pick] = 0
		}
	}
	return tensorFrom(out, []int{numSamples})
}

// Bernoulli samples each element of a probability tensor p to 1 with
// probability p and 0 otherwise (aten::bernoulli) using the root package
// RNG. p must lie in [0,1] (torch errors otherwise). torch's bernoulli is
// non-differentiable in p (its backward is zero), so this op is never
// recorded.
func Bernoulli[T DType](p *Tensor[T]) (*Tensor[T], error) {
	data := make([]T, p.Impl.Numel)
	i := 0
	for v := range p.IterSeq() {
		f := asFloat64(v)
		if f < 0 || f > 1 {
			return nil, fmt.Errorf("%w: bernoulli probability %v outside [0,1]", ErrShapeMismatch, f)
		}
		if rootRand.Float64() < f {
			data[i] = oneTyped[T]()
		} else {
			data[i] = zeroTyped[T]()
		}
		i++
	}
	return contigLike(p, data), nil
}

// Bernoulli is the method form of Bernoulli.
func (t *Tensor[T]) Bernoulli() (*Tensor[T], error) { return Bernoulli(t) }

// ---------- 对偶返回族 + logdet ----------

// VarMean returns the variance and mean over dims in one call
// (aten::var_mean / aten::var_mean.dim; keepdim 补齐降维). 一条 record 双
// 输出：mean 节点复用 varForward 的均值（探针：torch CPU f64 var_mean 与
// var/mean 独立调用逐位一致）；backward 用 expandReduced（Var 同款）——
// 不能组合 t.Var + t.Mean 薄壳：Mean 的 backward 走 sumToShape，对
// [out]→[in] 非退化形状无法广播展开（仓库既有约束），VarMean 需要把两支
// 梯度都散回输入。梯度公式照 derivatives.yaml var_mean：var 支
// 2(x−mean)/(N−corr)，mean 支 g/N（FD/钉值验证）。VarMeanInplace 不存在
// 于 aten → 跳过。
func (t *Tensor[T]) VarMean(dims []int, unbiased, keepDim bool) (*Tensor[T], *Tensor[T], error) {
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, nil, err
	}
	keepShape, outShape := keepOutShapes(sizes, drop)
	n := 1
	for i := range sizes {
		if drop[i] {
			n *= sizes[i]
		}
	}
	if n == 0 {
		return nil, nil, fmt.Errorf("%w: var_mean of empty reduction", ErrShapeMismatch)
	}
	corr := 0
	if unbiased {
		corr = 1
	}
	denom := float64(n - corr)
	var meanKeep *Tensor[T]
	outShapes := outShape
	if keepDim {
		outShapes = keepShape
	}
	v, err := record("VarMean", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mk, out, err := varForward(t, drop, n, denom, keepShape, outShapes)
			meanKeep = mk
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// keepdim 输出是 keepShape（size-1 维），先广播回输入形状再散；
			// 非 keepdim 走 expandReduced（Var 同款）。sumToShape 对
			// [out]→[in] 非退化形状无法展开，此处均直散。
			gg := g.ContiguousInto()
			gB := gg
			if keepDim {
				gB = &Tensor[T]{Impl: broadcastImpls(sizes, gg)}
			} else if !slices.Equal(gg.Impl.Sizes, sizes) {
				gB = &Tensor[T]{Impl: broadcastImpls(sizes, gg)}
			}
			dev, err := binaryOp(nil, t, meanKeep, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, gB, dev, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = unary(ga, func(v T) T { return scaleFloat(v, 2.0/denom) })
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, err
	}
	m, err := record("VarMeanMean", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mk, _, err := varForward(t, drop, n, denom, keepShape, outShapes)
			return mk, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// mean 支梯度 g/N 散回输入（keepShape g 先广播回输入形状）。
			gg := g.ContiguousInto()
			gB := &Tensor[T]{Impl: broadcastImpls(sizes, gg)}
			data := make([]T, t.Impl.Numel)
			i := 0
			for v := range gB.IterSeq() {
				data[i] = scaleFloat(v, 1.0/float64(n))
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, err
	}
	return v, m, nil
}

// VarMean is the function form of (*Tensor[T]).VarMean.
func VarMean[T DType](t *Tensor[T], dims []int, unbiased, keepDim bool) (*Tensor[T], *Tensor[T], error) {
	return t.VarMean(dims, unbiased, keepDim)
}

// StdMean returns the standard deviation and mean over dims
// (aten::std_mean / aten::std_mean.dim)——同 VarMean 的单 record 结构（Std
// 反向经 1/(2·std)，mean 反向 g/N，两者均 expandReduced/sumToShape 散回
// 输入；torch std_mean 与 std/mean 独立调用逐位一致探针钉）。
func (t *Tensor[T]) StdMean(dims []int, unbiased, keepDim bool) (*Tensor[T], *Tensor[T], error) {
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, nil, err
	}
	keepShape, outShape := keepOutShapes(sizes, drop)
	n := 1
	for i := range sizes {
		if drop[i] {
			n *= sizes[i]
		}
	}
	if n == 0 {
		return nil, nil, fmt.Errorf("%w: std_mean of empty reduction", ErrShapeMismatch)
	}
	corr := 0
	if unbiased {
		corr = 1
	}
	denom := float64(n - corr)
	outShapes := outShape
	if keepDim {
		outShapes = keepShape
	}
	var stdVals, meanVals []float64
	s, err := record("StdMean", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mk, out, err := varForward(t, drop, n, denom, keepShape, outShapes)
			if err != nil {
				return nil, err
			}
			meanVals = logicalFloats(mk)
			vs := logicalFloats(out)
			stdVals = make([]float64, len(vs))
			data := make([]T, len(vs))
			for i := range vs {
				stdVals[i] = math.Sqrt(vs[i])
				data[i] = fromFloat64[T](stdVals[i])
			}
			return tensorFrom(data, outShapes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto()
			gB := &Tensor[T]{Impl: broadcastImpls(sizes, gg)}
			data := make([]T, t.Impl.Numel)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				of := outIndex(idx, sizes, drop)
				var dx float64
				if stdVals[of] != 0 {
					dx = asFloat64(flatValue(gB, i)) * (asFloat64(v) - meanVals[of]) / (stdVals[of] * denom)
				}
				data[i] = fromFloat64[T](dx)
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, err
	}
	m, err := record("StdMeanMean", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mk, _, err := varForward(t, drop, n, denom, keepShape, outShapes)
			return mk, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// mean 支梯度 g/N 散回输入（keepShape g 先广播回输入形状）。
			gg := g.ContiguousInto()
			gB := &Tensor[T]{Impl: broadcastImpls(sizes, gg)}
			data := make([]T, t.Impl.Numel)
			i := 0
			for v := range gB.IterSeq() {
				data[i] = scaleFloat(v, 1.0/float64(n))
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, err
	}
	return s, m, nil
}

// StdMean is the function form of (*Tensor[T]).StdMean.
func StdMean[T DType](t *Tensor[T], dims []int, unbiased, keepDim bool) (*Tensor[T], *Tensor[T], error) {
	return t.StdMean(dims, unbiased, keepDim)
}

// nanMedianPick is one lane's selected (value, position-along-dim) pair.
type nanMedianPick[T DType] struct {
	val T
	pos int
}

// NanMedianDim returns the NaN-ignored lower median along dim and the index
// of the selected element within the lane (aten::nanmedian.dim). 选取规则
// （torch CPU 钉值）：非 NaN 值稳定升序排序后取第 (count−1)/2 位，index 为
// 该排序位的原 lane 位置（并列取稳定序）；全 NaN lane 值 NaN、index 0，
// 且梯度落在位置 0（torch 钉值）。可微：梯度散射到选中位置。
func (t *Tensor[T]) NanMedianDim(dim int, keepDim bool) (*Tensor[T], *Tensor[int64], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: nanmedian dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	sizes := t.Impl.Sizes
	laneLen := sizes[d]
	if laneLen == 0 {
		return nil, nil, fmt.Errorf("%w: nanmedian of empty lane", ErrShapeMismatch)
	}
	outShape := append([]int(nil), sizes...)
	outShape = append(outShape[:d], outShape[d+1:]...)
	outSizes := outShape
	if keepDim {
		outSizes = append([]int(nil), sizes...)
		outSizes[d] = 1
	}
	lanes := product(sizes) / laneLen
	sd := t.Impl.Strides[d]
	picks := make([]nanMedianPick[T], lanes)
	for lane := range lanes {
		off := laneOffset(lane, sizes, d)
		base := t.Impl.Offset
		for i, c := range off {
			base += c * t.Impl.Strides[i]
		}
		var vals []T
		var poss []int
		for j := range laneLen {
			v := t.Impl.Data[base+j*sd]
			if !isNaNT(v) {
				vals = append(vals, v)
				poss = append(poss, j)
			}
		}
		if len(vals) == 0 {
			// 全 NaN lane：值 NaN、index 0，梯度照 torch 钉在位置 0。
			picks[lane] = nanMedianPick[T]{fromFloat64[T](math.NaN()), 0}
			continue
		}
		order := make([]int, len(vals))
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(a, b int) bool { return ltAny(any(vals[order[a]]), any(vals[order[b]])) })
		m := order[(len(vals)-1)/2]
		picks[lane] = nanMedianPick[T]{vals[m], poss[m]}
	}
	var indices *Tensor[int64]
	values, err := record("NanMedianDim", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			// lane 序（非 d 轴行主序）与 outSizes 展平序一致（Mode 先例）。
			vd := make([]T, lanes)
			ix := make([]int64, lanes)
			for lane := range lanes {
				vd[lane] = picks[lane].val
				ix[lane] = int64(picks[lane].pos)
			}
			indices = &Tensor[int64]{Impl: &TensorImpl[int64]{Data: ix}}
			// setSizesAndStrides 不会失败：outSizes 来自合法源。
			_ = indices.Impl.SetSizesAndStrides(outSizes, nil)
			vout := &Tensor[T]{Impl: &TensorImpl[T]{Data: vd}}
			_ = vout.Impl.SetSizesAndStrides(outSizes, nil)
			return vout, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto()
			data := make([]T, t.Impl.Numel)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				_ = v
				lane := laneOrdinal(idx, sizes, d)
				if idx[d] == picks[lane].pos {
					data[i] = flatValue(gg, lane)
				}
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, err
	}
	return values, indices, nil
}

// NanMedianDim is the function form of (*Tensor[T]).NanMedianDim.
func NanMedianDim[T DType](t *Tensor[T], dim int, keepDim bool) (*Tensor[T], *Tensor[int64], error) {
	return t.NanMedianDim(dim, keepDim)
}

// LogDet returns log(det(t)) for square matrices, batched over leading dims
// (aten::logdet)——Slogdet 薄壳：sign>0 → logabs；sign<0 → NaN（torch 对负
// 行列式实测返 NaN，非 −Inf）；sign==0（奇异）→ −Inf。可微（det>0）：
// backward = A⁻ᵀ（Slogdet logabs 节点，钉值 [[.3,−.2],[−.1,.4]]）；奇异
// 梯度 0（torch 同）。det<0 的 NaN 点 torch 钉零梯度，gotorch 传播 Slogdet
// 梯度（输出已 NaN，梯度无意义）——记录的 divergence。
func (t *Tensor[T]) LogDet() (*Tensor[T], error) {
	s, l, err := t.Slogdet()
	if err != nil {
		return nil, err
	}
	// sign>0 → logabs，否则 NaN（负行列式）。
	pos, err := s.Gt(scalarTensor(zeroTyped[T]()))
	if err != nil {
		return nil, err
	}
	nan := scalarTensor(fromFloat64[T](math.NaN()))
	inner, err := Where(pos, l, nan)
	if err != nil {
		return nil, err
	}
	// sign==0（奇异）→ −Inf。
	isZero, err := s.Eq(scalarTensor(zeroTyped[T]()))
	if err != nil {
		return nil, err
	}
	negInf := scalarTensor(fromFloat64[T](math.Inf(-1)))
	return Where(isZero, negInf, inner)
}

// LogDet is the function form of (*Tensor[T]).LogDet.
func LogDet[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.LogDet() }

// ---------- MedianDim / UniqueDim / UniqueDimConsecutive ----------

// ---------- 统计 dim 变体 ----------

// MedianDim returns the lower median along dim with the winning index
// (aten::median.dim). 偶数个取更小的中位（lower median，torch 钉值）；并列
// 取稳定排序后靠前的原位置。torch CPU 钉值：lane 含 NaN 时值 NaN、index
// 为第一个 NaN 的位置、梯度落在该位置。可微：梯度散射到 index 位置。
func (t *Tensor[T]) MedianDim(dim int, keepDim bool) (*Tensor[T], *Tensor[int64], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: median dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	sizes := t.Impl.Sizes
	laneLen := sizes[d]
	if laneLen == 0 {
		return nil, nil, fmt.Errorf("%w: median of empty lane", ErrShapeMismatch)
	}
	outSizes := append([]int(nil), sizes...)
	outSizes[d] = 1
	outShape := outSizes
	if !keepDim {
		outShape = append([]int(nil), sizes[:d]...)
		outShape = append(outShape, sizes[d+1:]...)
	}
	lanes := product(sizes) / laneLen
	sd := t.Impl.Strides[d]
	picks := make([]nanMedianPick[T], lanes)
	for lane := range lanes {
		off := laneOffset(lane, sizes, d)
		base := t.Impl.Offset
		for i, c := range off {
			base += c * t.Impl.Strides[i]
		}
		vals := make([]T, 0, laneLen)
		poss := make([]int, 0, laneLen)
		firstNaN := -1
		for j := range laneLen {
			v := t.Impl.Data[base+j*sd]
			if isNaNT(v) {
				if firstNaN < 0 {
					firstNaN = j
				}
				continue
			}
			vals = append(vals, v)
			poss = append(poss, j)
		}
		switch {
		case firstNaN >= 0:
			// torch 钉值：NaN 值 + 第一个 NaN 位置，梯度落在该位置。
			picks[lane] = nanMedianPick[T]{fromFloat64[T](math.NaN()), firstNaN}
		default:
			order := make([]int, len(vals))
			for i := range order {
				order[i] = i
			}
			sort.SliceStable(order, func(a, b int) bool { return ltAny(any(vals[order[a]]), any(vals[order[b]])) })
			m := order[(len(vals)-1)/2]
			picks[lane] = nanMedianPick[T]{vals[m], poss[m]}
		}
	}
	var indices *Tensor[int64]
	values, err := record("MedianDim", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			vd := make([]T, lanes)
			ix := make([]int64, lanes)
			for lane := range lanes {
				vd[lane] = picks[lane].val
				ix[lane] = int64(picks[lane].pos)
			}
			indices = &Tensor[int64]{Impl: &TensorImpl[int64]{Data: ix}}
			// setSizesAndStrides 不会失败：outShape 来自合法源。
			_ = indices.Impl.SetSizesAndStrides(outShape, nil)
			vout := &Tensor[T]{Impl: &TensorImpl[T]{Data: vd}}
			_ = vout.Impl.SetSizesAndStrides(outShape, nil)
			return vout, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto()
			data := make([]T, t.Impl.Numel)
			idx := make([]int, len(sizes))
			i := 0
			for range t.IterSeq() {
				lane := laneOrdinal(idx, sizes, d)
				if idx[d] == picks[lane].pos {
					data[i] = flatValue(gg, lane)
				}
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
	if err != nil {
		return nil, nil, err
	}
	return values, indices, nil
}

// MedianDim is the function form of (*Tensor[T]).MedianDim.
func MedianDim[T DType](t *Tensor[T], dim int, keepDim bool) (*Tensor[T], *Tensor[int64], error) {
	return t.MedianDim(dim, keepDim)
}

// MedianDimValues returns only the median values along dim (torch
// median.dim 的 values-only 形态薄壳).
func MedianDimValues[T DType](t *Tensor[T], dim int, keepDim bool) (*Tensor[T], error) {
	v, _, err := t.MedianDim(dim, keepDim)
	return v, err
}

// MedianDimValues is the method form of MedianDimValues.
func (t *Tensor[T]) MedianDimValues(dim int, keepDim bool) (*Tensor[T], error) {
	return MedianDimValues(t, dim, keepDim)
}

// UniqueDim returns the deduplicated slices of t along dim
// (aten::unique.dim). 切片 = 固定 dim 坐标 k、其余维行主序展开的子张量；
// 输出在 dim 上的尺寸 = 去重后片数，其余维保持；inverse 把每个输入片
// 位置 k 映射到输出片序号（1-D，长度 = 输入 dim 长度），counts 为每个
// 输出片的重数（1-D，长度 = 去重数）。torch CPU 钉值：dim 变体恒按
// 升序排序输出（sorted 标志被 CPU 内核忽略）；片相等比较沿 uniqEq
// 语义（NaN 不与任何值相等，含自身）。非可微（离散输出）。
func (t *Tensor[T]) UniqueDim(dim int, sorted bool, returnInverse, returnCounts bool) (out *Tensor[T], inverse *Tensor[int64], counts *Tensor[int64], err error) {
	slices, ok := uniqueDimSlices(t, dim)
	if !ok {
		return nil, nil, nil, fmt.Errorf("%w: unique dim %d of rank %d", ErrDimInvalid, dim, len(t.Impl.Sizes))
	}
	lanes := len(slices)
	// 字典序升序稳定排序（并列保持首见序）：逐位 uniqEq 相等则继续，
	// 否则 uniqLess（NaN 末位）。
	less := func(a, b []T) bool {
		for i := range a {
			if !uniqEq(any(a[i]), any(b[i])) {
				return uniqLess(any(a[i]), any(b[i]))
			}
		}
		return false
	}
	order := make([]int, lanes)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(x, y int) bool { return less(slices[order[x]], slices[order[y]]) })
	first := make([]int, 0, lanes)
	for i, src := range order {
		if i > 0 && lanesEq(slices[src], slices[order[i-1]]) {
			continue
		}
		first = append(first, i)
	}
	sizes := t.Impl.Sizes
	dd := normDim(dim, len(sizes))
	outSizes := append([]int(nil), sizes...)
	outSizes[dd] = len(first)
	// 片散射回输出布局：片 k 的元素 e（非 d 轴行主序 flat）落在把 k
	// 插回第 d 轴后的行主序 flat 上（torch 保持其余维布局，探针钉值
	// [[1,2],[3,4]] 的列片数据序 [1,2,3,4]）。
	strides := contigStrides(outSizes)
	other := product(outSizes) / outSizes[dd]
	scatter := make([]T, product(outSizes))
	slot := 0
	for _, i := range first {
		src := order[i]
		for e := range other {
			// 非 d 轴行主序 flat e → 坐标（跳过 d 轴）。
			rem := e
			flat := 0
			for j, outSize := range slices0.Backward(outSizes) {
				if j == dd {
					continue
				}
				flat += (rem % outSize) * strides[j]
				rem /= outSize
			}
			scatter[flat+slot*strides[dd]] = slices[src][e]
		}
		slot++
	}
	out = &Tensor[T]{Impl: contigImpl(scatter, outSizes)}
	if returnInverse {
		inv := make([]int64, lanes)
		g := 0
		for i := range order {
			for g+1 < len(first) && first[g+1] <= i {
				g++
			}
			inv[order[i]] = int64(g)
		}
		inverse = &Tensor[int64]{Impl: contigImpl(inv, []int{lanes})}
	}
	if returnCounts {
		cnt := make([]int64, len(first))
		for gi, start := range first {
			end := lanes
			if gi+1 < len(first) {
				end = first[gi+1]
			}
			cnt[gi] = int64(end - start)
		}
		counts = &Tensor[int64]{Impl: contigImpl(cnt, []int{len(cnt)})}
	}
	_ = sorted // torch CPU dim 变体恒排序（探针钉值）；标志仅保持 API 兼容。
	return out, inverse, counts, nil
}

// uniqueDimSlices reads the dim-d slices of t: slice k fixes the d
// coordinate; elements enumerate the other axes row-major. Returns nil
// when dim is invalid or a slice is empty.
func uniqueDimSlices[T DType](t *Tensor[T], dim int) ([][]T, bool) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, false
	}
	sizes := t.Impl.Sizes
	lanes := sizes[d]
	if lanes == 0 {
		return nil, false
	}
	other := product(sizes) / lanes
	sd := t.Impl.Strides[d]
	out := make([][]T, lanes)
	for k := range lanes {
		s := make([]T, other)
		idx := make([]int, n)
		for e := range other {
			addr := t.Impl.Offset + k*sd
			for i := range n {
				if i != d {
					addr += idx[i] * t.Impl.Strides[i]
				}
			}
			s[e] = t.Impl.Data[addr]
			// 非 d 轴行主序自增。
			for i := n - 1; i >= 0; i-- {
				if i == d {
					continue
				}
				idx[i]++
				if idx[i] < sizes[i] {
					break
				}
				idx[i] = 0
			}
		}
		out[k] = s
	}
	return out, true
}

// lanesEq compares two lanes elementwise under the uniqEq rule.
func lanesEq[T DType](a, b []T) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !uniqEq(any(a[i]), any(b[i])) {
			return false
		}
	}
	return true
}

// UniqueDim is the function form of (*Tensor[T]).UniqueDim.
func UniqueDim[T DType](t *Tensor[T], dim int, sorted bool, returnInverse, returnCounts bool) (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	return t.UniqueDim(dim, sorted, returnInverse, returnCounts)
}

// UniqueDimConsecutive removes adjacent duplicate slices along dim
// (aten::unique_consecutive.dim). run 语义：切片按 dim 坐标顺序走，与前一
// 输出片逐元素 uniqEq 不等才开新 run；inverse 映射每个输入片位置到
// run 号（1-D），counts 为各 run 长度（1-D）。非可微。
func (t *Tensor[T]) UniqueDimConsecutive(dim int, returnInverse, returnCounts bool) (out *Tensor[T], inverse *Tensor[int64], counts *Tensor[int64], err error) {
	slices, ok := uniqueDimSlices(t, dim)
	if !ok {
		return nil, nil, nil, fmt.Errorf("%w: unique_consecutive dim %d of rank %d", ErrDimInvalid, dim, len(t.Impl.Sizes))
	}
	var runs [][]T
	var inv []int64
	var cnt []int64
	for _, s := range slices {
		if k := len(runs); k == 0 || !lanesEq(s, runs[k-1]) {
			runs = append(runs, append([]T(nil), s...))
			cnt = append(cnt, 1)
		} else {
			cnt[len(cnt)-1]++
		}
		if returnInverse {
			inv = append(inv, int64(len(runs)-1))
		}
	}
	sizes := t.Impl.Sizes
	dd := normDim(dim, len(sizes))
	outSizes := append([]int(nil), sizes...)
	outSizes[dd] = len(runs)
	// 片散射回输出布局（同 UniqueDim：保持其余维行主序）。
	strides := contigStrides(outSizes)
	other := product(outSizes) / outSizes[dd]
	scatter := make([]T, product(outSizes))
	for k, r := range runs {
		for e := range other {
			rem := e
			flat := 0
			for j, outSize := range slices0.Backward(outSizes) {
				if j == dd {
					continue
				}
				flat += (rem % outSize) * strides[j]
				rem /= outSize
			}
			scatter[flat+k*strides[dd]] = r[e]
		}
	}
	out = &Tensor[T]{Impl: contigImpl(scatter, outSizes)}
	if returnInverse {
		inverse = &Tensor[int64]{Impl: contigImpl(inv, []int{len(inv)})}
	}
	if returnCounts {
		counts = &Tensor[int64]{Impl: contigImpl(cnt, []int{len(cnt)})}
	}
	return out, inverse, counts, nil
}

// UniqueDimConsecutive is the function form of (*Tensor[T]).UniqueDimConsecutive.
func UniqueDimConsecutive[T DType](t *Tensor[T], dim int, returnInverse, returnCounts bool) (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	return t.UniqueDimConsecutive(dim, returnInverse, returnCounts)
}

// Std returns the standard deviation over dims (aten::std.correction):
// sqrt(Var). unbiased divides by N-1, otherwise N. Backward chains the
// variance gradient through 1/(2·std), taking 0 where std is 0.
func (t *Tensor[T]) Std(dims []int, unbiased bool) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	n := 1
	keepShape := make([]int, len(sizes))
	outShape := make([]int, 0, len(sizes))
	for i := range sizes {
		if drop[i] {
			keepShape[i] = 1
			n *= sizes[i]
		} else {
			keepShape[i] = sizes[i]
			outShape = append(outShape, sizes[i])
		}
	}
	if n == 0 {
		return nil, fmt.Errorf("%w: std of empty reduction", ErrShapeMismatch)
	}
	corr := 0
	if unbiased {
		corr = 1
	}
	denom := float64(n - corr)
	var stdVals, meanVals []float64
	return record("Std", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mk, out, err := varForward(t, drop, n, denom, keepShape, outShape)
			if err != nil {
				return nil, err
			}
			meanVals = logicalFloats(mk)
			vs := logicalFloats(out)
			stdVals = make([]float64, len(vs))
			data := make([]T, len(vs))
			for i := range vs {
				stdVals[i] = math.Sqrt(vs[i])
				data[i] = fromFloat64[T](stdVals[i])
			}
			return tensorFrom(data, outShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				of := outIndex(idx, sizes, drop)
				var dx float64
				if stdVals[of] != 0 {
					dx = asFloat64(flatValue(g, of)) * (asFloat64(v) - meanVals[of]) / (stdVals[of] * denom)
				}
				data[i] = fromFloat64[T](dx)
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
}

// Std is the function form of (*Tensor[T]).Std.
func Std[T DType](t *Tensor[T], dims []int, unbiased bool) (*Tensor[T], error) {
	return t.Std(dims, unbiased)
}
