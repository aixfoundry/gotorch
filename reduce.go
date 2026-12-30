package gotorch

import (
	"fmt"
	"math"
	"slices"
	"sort"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
	"github.com/aixfoundry/gotorch/internal/kernel"
	"unsafe"
)

// Sum returns the sum of all elements as a 0-dim tensor, or along dims
// (variadic, negative allowed) with reduced dims dropped (PyTorch
// keepdims=False default).
// derivatives.yaml sum: self: expand_as(grad) — expansion is exactly
// sumToShape over the pre-reduction shape.
func (t *Tensor[T]) Sum(dims ...int) (*Tensor[T], error) {
	src := t.Impl.Sizes
	// GPU：全量（dim=-1）或任意单维（驻留 f32 连续）；多维组合走 CPU
	// （驻留报错）
	if t.Impl.Dev != nil && len(dims) <= 1 {
		dim := -1
		if len(dims) == 1 {
			dim = normDim(dims[0], len(src))
		}
		if out, handled, err := gpuReduce(t, "sum", dim); handled {
			return out, err
		}
	}
	return record("Sum", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return reduceKeepAdd(t, dims, false) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if !slices.Equal(g.Impl.Sizes, src) {
				// 归约形状（或其广播）：recorded 维度回展（torch
				// sum.dim_IntList backward）；其余形状走原 sumToShape。
				if slices.Equal(g.Impl.Sizes, reducedSizes(src, dims)) {
					ga, err := expandDimsBack(g, src, normDims(dims, len(src)))
					return []*Tensor[T]{ga}, err
				}
			}
			ga, err := sumShapeG(g, src)
			return []*Tensor[T]{ga}, err
		},
		// jvp：切线过同一线性映射（Σ t），输出形；linear map → same map。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Sum(dims...)
		})
}

// Sum is the function form of (*Tensor[T]).Sum.
func Sum[T DType](t *Tensor[T], dims ...int) (*Tensor[T], error) { return t.Sum(dims...) }

// Mean returns the mean over all elements or along dims.
// derivatives.yaml mean: self: sum_backward(grad)/N — expand then scale.
func (t *Tensor[T]) Mean(dims ...int) (*Tensor[T], error) {
	// nil dims 全量归约：count = numel。
	count := t.Impl.Numel
	src := t.Impl.Sizes
	// GPU：全量（dim=-1）或任意单维（同 Sum 条件）
	if t.Impl.Dev != nil && len(dims) <= 1 {
		dim := -1
		if len(dims) == 1 {
			dim = normDim(dims[0], len(src))
		}
		if out, handled, err := gpuReduce(t, "mean", dim); handled {
			return out, err
		}
	}
	if len(dims) > 0 {
		var err error
		if count, err = t.reduceCount(dims); err != nil {
			return nil, err
		}
	}
	if count == 0 {
		return nil, fmt.Errorf("%w: mean of empty reduction", ErrShapeMismatch)
	}
	return record("Mean", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return meanInto(t, dims, count) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 归约形状：recorded 维度回展（同 Sum 闭包）；其余形状原路径。
			var ge *Tensor[T]
			var err error
			if !slices.Equal(g.Impl.Sizes, src) && slices.Equal(g.Impl.Sizes, reducedSizes(src, dims)) {
				ge, err = expandDimsBack(g, src, normDims(dims, len(src)))
			} else {
				ge, err = sumShapeG(g, src)
			}
			if err != nil {
				return nil, err
			}
			if graphingBackward() {
				ga, err := ge.DivS(fromFloat64[T](float64(count)))
				return []*Tensor[T]{ga}, err
			}
			ga, err := unary(ge, divScalar[T](count))
			return []*Tensor[T]{ga}, err
		},
		// jvp：切线过同一线性映射（mean t），输出形。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Mean(dims...)
		})
}

// Mean is the function form of (*Tensor[T]).Mean.
func Mean[T DType](t *Tensor[T], dims ...int) (*Tensor[T], error) { return t.Mean(dims...) }

// meanInto is the P1 mean computation (sum then divide), extracted so the
// record closure stays allocation-free of autograd concerns.
func meanInto[T DType](t *Tensor[T], dims []int, count int) (*Tensor[T], error) {
	res, err := reduceKeepAdd(t, dims, false)
	if err != nil {
		return nil, err
	}
	inv := divScalar[T](count)
	for i := range res.Impl.Data {
		res.Impl.Data[i] = inv(res.Impl.Data[i])
	}
	return res, nil
}

// Max returns the maximum over all elements as a 0-dim tensor.
// torch 探针钉值（2026-12）：NaN 恒胜（结果=最后一个 NaN）、平局保留后值
// （±0 取后者）。Backward scatters the gradient onto the extremum position
// (first occurrence of the winning value — the NaN position when NaN wins).
func (t *Tensor[T]) Max() (*Tensor[T], error) {
	if t.Impl.Dev != nil {
		// 宿主 round-trip（无 argmax 内核）：保 torch NaN 恒胜/平局取后
		// 语义（extremeMask 宿主折叠逐位一致），gx 回传设备
		if out, err := minMaxRoundTrip(t, true); out != nil || err != nil {
			return out, err
		}
	}
	src := t
	return record("Max", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return reduceKeepMinMax(t, true) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// ga = g·onehot(first-seen max)：onehot 为常数掩码，值与
				// scatter 写入逐位一致（g 标量 ×1/×0）。
				mask, err := extremeMask(src, true)
				if err != nil {
					return nil, err
				}
				ga, err := g.Mul(mask)
				return []*Tensor[T]{ga}, err
			}
			ga, err := scatterExtreme(src, g, true)
			return []*Tensor[T]{ga}, err
		})
}

// Max is the function form of (*Tensor[T]).Max.
func Max[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Max() }

// Min returns the minimum over all elements as a 0-dim tensor.
// 探针钉值同 Max（NaN 恒胜、平局取后值）。Backward scatters the gradient
// onto the extremum position.
func (t *Tensor[T]) Min() (*Tensor[T], error) {
	if t.Impl.Dev != nil {
		if out, err := minMaxRoundTrip(t, false); out != nil || err != nil {
			return out, err
		}
	}
	src := t
	return record("Min", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return reduceKeepMinMax(t, false) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				mask, err := extremeMask(src, false)
				if err != nil {
					return nil, err
				}
				ga, err := g.Mul(mask)
				return []*Tensor[T]{ga}, err
			}
			ga, err := scatterExtreme(src, g, false)
			return []*Tensor[T]{ga}, err
		})
}

// extremeMask builds the constant extremum one-hot mask shared by the
// create_graph Max/Min backward (same probed tie/NaN rule as the forward
// fold: first occurrence of the winning value, NaN position when NaN wins).
func extremeMask[T DType](t *Tensor[T], wantMax bool) (*Tensor[T], error) {
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: scatter grad needs non-empty input", ErrShapeMismatch)
	}
	best := t.Impl.Data[t.Impl.Offset]
	flat := 0
	i := 0
	for v := range t.IterSeq() {
		if (wantMax && argMaxBeats(v, best)) || (!wantMax && argMinBeats(v, best)) {
			best, flat = v, i
		}
		i++
	}
	out, err := Zeros[T](t.Impl.Sizes...)
	if err != nil {
		return nil, err
	}
	out.Impl.Data[flat] = oneTyped[T]()
	return out, nil
}

// Min is the function form of (*Tensor[T]).Min.
func Min[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Min() }

// minMaxRoundTrip Max/Min 驻留宿主回环（fwd+bwd 对称，同 upsample 约定）：
// 返回 (nil, nil) 表示 hook 不可用走原 CPU 路径（驻留报错）。
func minMaxRoundTrip[T DType](t *Tensor[T], wantMax bool) (*Tensor[T], error) {
	xf, ok := any(t).(*Tensor[float32])
	if !ok || GPUHook == nil || GPUHook.FetchToHost == nil || GPUHook.ResidentFromHost == nil {
		return nil, nil
	}
	hf, err := GPUHook.FetchToHost(xf)
	if err != nil {
		return nil, err
	}
	return record("MinMaxRT", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			var hm *Tensor[float32]
			if wantMax {
				hm, err = hf.Max()
			} else {
				hm, err = hf.Min()
			}
			if err != nil {
				return nil, err
			}
			rf, err := GPUHook.ResidentFromHost(hm)
			if err != nil {
				return nil, err
			}
			ro, ok2 := any(rf).(*Tensor[T])
			if !ok2 {
				return nil, fmt.Errorf("gotorch: min/max round trip is f32-only")
			}
			return ro, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gh, err := gradToHost(g)
			if err != nil {
				return nil, err
			}
			mask, err := extremeMask(hf, wantMax)
			if err != nil {
				return nil, err
			}
			ga, err := gh.Mul(mask)
			if err != nil {
				return nil, err
			}
			rf, err := GPUHook.ResidentFromHost(ga)
			if err != nil {
				return nil, err
			}
			ro, ok2 := any(rf).(*Tensor[T])
			if !ok2 {
				return nil, fmt.Errorf("gotorch: min/max round trip is f32-only")
			}
			return []*Tensor[T]{ro}, nil
		})
}

// gradToHost 梯度的宿主副本（驻留 D2H；宿主原样）。
func gradToHost[T DType](g *Tensor[T]) (*Tensor[float32], error) {
	gf, ok := any(g).(*Tensor[float32])
	if !ok {
		return nil, fmt.Errorf("gotorch: min/max round trip is f32-only")
	}
	if g.Impl.Dev == nil {
		return gf, nil
	}
	return GPUHook.FetchToHost(gf)
}

// residentFromHostT 宿主张量驻留化（H2D 中转的泛型壳）。
func residentFromHostT[T DType](h *Tensor[T]) (*Tensor[T], error) {
	hf, ok := any(h).(*Tensor[float32])
	if !ok {
		return nil, fmt.Errorf("gotorch: round trip is f32-only")
	}
	rf, err := GPUHook.ResidentFromHost(hf)
	if err != nil {
		return nil, err
	}
	ro, ok2 := any(rf).(*Tensor[T])
	if !ok2 {
		return nil, fmt.Errorf("gotorch: round trip is f32-only")
	}
	return ro, nil
}

// amaxDevice 驻留 amax/amin 设备前向（捕获窗/准备期专用）：约简维置末
// gather 物化 [outer, inner]（通用 strides 网格，内核合法替代 D2H）→
// RowReduce 逐行极值。输出 = 非约简维原序形状（keepDims 由调用方以
// 同线性重定形状消化）。形态不支持返回 nil,false。
func amaxDevice(tf *Tensor[float32], dims []int, wantMax bool) (*Tensor[float32], bool) {
	impl := tf.Impl
	n := len(impl.Sizes)
	if impl.Dev == nil || impl.Numel == 0 || n > 8 || impl.Numel > 1<<31 || n == 0 {
		return nil, false
	}
	drop, err := reduceMask(impl.Sizes, dims)
	if err != nil {
		return nil, false
	}
	pSizes, pStrides := make([]int64, 0, n), make([]int64, 0, n)
	outer, inner := 1, 1
	for i := range n {
		if drop[i] {
			pSizes = append(pSizes, int64(impl.Sizes[i]))
			pStrides = append(pStrides, int64(impl.Strides[i]))
			inner *= impl.Sizes[i]
		}
	}
	for i := range n {
		if !drop[i] {
			pSizes = append([]int64{int64(impl.Sizes[i])}, pSizes...)
			pStrides = append([]int64{int64(impl.Strides[i])}, pStrides...)
			outer *= impl.Sizes[i]
		}
	}
	ib, err := igpu.NewBuffer(uint64(outer*inner) * 4)
	if err != nil {
		return nil, false
	}
	defer ib.Free()
	if err := igpu.StridedGatherF32(impl.Dev.Ptr()+igpu.DevicePtr(impl.Offset*4), ib.Ptr(), 0, pSizes, pStrides, int64(outer*inner)); err != nil {
		return nil, false
	}
	ob, err := igpu.NewBuffer(uint64(outer) * 4)
	if err != nil {
		return nil, false
	}
	op := uint32(igpu.ReduceMin)
	if wantMax {
		op = igpu.ReduceMax
	}
	if err := igpu.RowReduceF32(ib.Ptr(), ob.Ptr(), uint64(outer), uint64(inner), op); err != nil {
		ob.Free()
		return nil, false
	}
	outSizes := make([]int, 0, n)
	for i := range n {
		if !drop[i] {
			outSizes = append(outSizes, impl.Sizes[i])
		}
	}
	return residentWrapReduce(outSizes, ob), true
}

// residentWrapReduce 以连续行主呈现归约结果缓冲。
func residentWrapReduce(sizes []int, b *igpu.Buffer) *Tensor[float32] {
	impl := &TensorImpl[float32]{Dev: b}
	// 尺寸复制自合法张量，不会失败。
	_ = impl.SetSizesAndStrides(sizes, nil)
	return &Tensor[float32]{Impl: impl}
}

// amaxRoundTrip 驻留 Amax/Amin 宿主 round-trip：fwd 走 amaxForward（CPU
// 精确代码），bwd 同一散布比较——位级与宿主路径一致（MinMax round-trip
// 同模式；极值张量小，宿主开销可接受），边界驻留化保训练链驻留。
// f32-only（内核资产 v1 域约束）；泛型调用侧 any 收敛。
func amaxRoundTrip(t *Tensor[float32], dims []int, keepDims, wantMax bool) (*Tensor[float32], bool, error) {
	xf := t
	if GPUHook == nil || GPUHook.FetchToHost == nil || GPUHook.ResidentFromHost == nil {
		return nil, false, nil
	}
	// 捕获窗/准备期：设备侧 amax（D2H 守卫会拒绝宿主 round-trip）。
	// 推理 only——grad 追踪张量缺反向节点，显式拒绝（宁慢不错）。
	if igpu.Capturing() || igpu.AllocSession() {
		if t.Impl.RequiresGrad || t.Impl.GradFn != nil {
			return nil, true, fmt.Errorf("gotorch: amax capture path is inference-only (grad-tracked tensor)")
		}
		if out, ok := amaxDevice(t, dims, wantMax); ok {
			if keepDims {
				sizes := append([]int(nil), t.Impl.Sizes...)
				drop, err := reduceMask(t.Impl.Sizes, dims)
				if err != nil {
					return nil, true, err
				}
				for i := range sizes {
					if drop[i] {
						sizes[i] = 1
					}
				}
				if err := out.Impl.SetSizesAndStrides(sizes, nil); err != nil {
					return nil, true, err
				}
			}
			return out, true, nil
		}
	}
	hf, err := GPUHook.FetchToHost(xf)
	if err != nil {
		return nil, true, err
	}
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, true, err
	}
	var extKeep *Tensor[float32]
	out, err := record("AmaxRT", []*Tensor[float32]{t},
		func() (*Tensor[float32], error) {
			ek, out, err := amaxForward(hf, drop, keepDims, wantMax)
			if err != nil {
				return nil, err
			}
			extKeep = ek
			return residentFromHostT(out)
		},
		func(g, _ *Tensor[float32]) ([]*Tensor[float32], error) {
			gh, err := gradToHost(g)
			if err != nil {
				return nil, err
			}
			gExp := gh
			if !keepDims {
				if gExp, err = expandReduced(gh, sizes, drop); err != nil {
					return nil, err
				}
			}
			// 平局均分（torch 2.11 实测；amaxBackwardHost 与 CPU record
			// 共享一套语义）。
			ga, err := amaxBackwardHost(gExp, hf, extKeep, sizes, drop)
			if err != nil {
				return nil, err
			}
			ro, err := residentFromHostT(ga)
			if err != nil {
				return nil, err
			}
			return []*Tensor[float32]{ro}, nil
		},
		// jvp：切线过同一宿主计算（平局 (Σt)/tie_count），边界驻留化。
		func(_, tans []*Tensor[float32], o *Tensor[float32]) (*Tensor[float32], error) {
			th, err := gradToHost(tans[0])
			if err != nil {
				return nil, err
			}
			outNum := product(o.Impl.Sizes)
			sums := make([]float64, outNum)
			counts := make([]int, outNum)
			idx := make([]int, len(sizes))
			i := 0
			for v := range hf.IterSeq() {
				of := outIndex(idx, sizes, drop)
				if eqAny(any(v), any(flatValue(extKeep, of))) {
					sums[of] += asFloat64(flatValue(th, i))
					counts[of]++
				}
				increment(idx, sizes)
				i++
			}
			data := make([]float32, outNum)
			for j := range data {
				if counts[j] > 0 {
					data[j] = float32(sums[j] / float64(counts[j]))
				}
			}
			tan, err := tensorFrom(data, o.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			ro, err := residentFromHostT(tan)
			if err != nil {
				return nil, err
			}
			return ro, nil
		})
	return out, true, nil
}

// ArgMax returns the first-index-of-maximum as a 0-dim int64 tensor.
// torch 探针钉值（2026-12）：值大者胜，tie 与 NaN 取更小索引（NaN 算最大：
// [1,NaN,3] → 1、[NaN,NaN,3] → 0）。
// Non-differentiable: never recorded (no float input gradient exists;
// PyTorch marks argmax nondifferentiable).
func (t *Tensor[T]) ArgMax() (*Tensor[int64], error) {
	return reduceKeepArg(t, true)
}

// ArgMax is the function form of (*Tensor[T]).ArgMax.
func ArgMax[T DType](t *Tensor[T]) (*Tensor[int64], error) { return t.ArgMax() }

// reduceCount returns numel of the reduced subspace for the given dims.
func (t *Tensor[T]) reduceCount(dims []int) (int, error) {
	n := len(t.Impl.Sizes)
	count := 1
	seen := map[int]bool{}
	for _, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return 0, fmt.Errorf("%w: reduce dim %d of %d-dim tensor", ErrDimInvalid, d, n)
		}
		if !seen[j] {
			seen[j] = true
			count *= t.Impl.Sizes[j]
		}
	}
	return count, nil
}

// reduceKeep folds elements along dims (nil dims = all). When keep is true
// reduced dims stay as size 1; otherwise dims drop (all-reduce → 0-dim).
// f is a two-arg fold; folding is seeded with the first element per output
// slot so max/min work for any dtype.
func reduceKeep[T DType](t *Tensor[T], dims []int, keep bool, f func(T, T) T) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	drop := make([]bool, n)
	if len(dims) == 0 {
		for i := range n {
			drop[i] = true
		}
	} else {
		for _, d := range dims {
			j := normDim(d, n)
			if j < 0 {
				return nil, fmt.Errorf("%w: reduce dim %d of %d-dim tensor", ErrDimInvalid, d, n)
			}
			drop[j] = true
		}
	}
	var sizes []int
	for i := range n {
		switch {
		case !drop[i]:
			sizes = append(sizes, t.Impl.Sizes[i])
		case keep:
			sizes = append(sizes, 1)
		}
	}
	outNumel := product(sizes)
	data := make([]T, outNumel)
	if !reduceParallelInto(data, t.Impl, drop, f) {
		first := make([]bool, outNumel)
		for i := range first {
			first[i] = true
		}
		idx := make([]int, n)
		for v := range t.IterSeq() {
			// 输入索引 → 输出 flat：仅累计未被 reduce 的维。
			of := 0
			mul := 1
			for i := n - 1; i >= 0; i-- {
				if !drop[i] {
					of += idx[i] * mul
					mul *= t.Impl.Sizes[i]
				}
			}
			if first[of] {
				data[of] = v
				first[of] = false
			} else {
				data[of] = f(data[of], v)
			}
			// odometer increment
			for i := n - 1; i >= 0; i-- {
				idx[i]++
				if idx[i] < t.Impl.Sizes[i] {
					break
				}
				idx[i] = 0
			}
		}
	}
	if sizes == nil {
		sizes = []int{}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	// setSizesAndStrides 不会失败：sizes 来自合法源。
	_ = out.Impl.SetSizesAndStrides(sizes, nil)
	return out, nil
}

// blockFoldable reports whether the reduced dims form a contiguous block
// (all-reduce, prefix or suffix): only then does a flat row-major walk visit
// output slots in block-aligned runs, so the direct-access fast fold's
// block↔slot mapping matches the odometer visitation order.
func blockFoldable(n int, drop []bool) bool {
	leading := 0
	for leading < n && drop[leading] {
		leading++
	}
	trailing := 0
	for trailing < n && drop[n-1-trailing] {
		trailing++
	}
	return leading+trailing >= n
}

// reduceKeepAdd is the addition twin of reduceKeep with the same fold order
// and seeding: it folds elements along dims (nil dims = all) into a
// dims-dropped (or keepdim) result using a direct-access plane walk on
// contiguous tensors whose reduced dims form a prefix/suffix block (same
// block↔slot argument as the contig branch of reduceKeep — bitwise equal to
// the generic path); everything else defers to reduceKeep. The direct walk
// avoids the per-element closure + odometer overhead of the generic loop
// (all-reduce over 4M f64: 278ms → 8.5ms, D3 baseline).
func reduceKeepAdd[T DType](t *Tensor[T], dims []int, keep bool) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	drop := make([]bool, n)
	if len(dims) == 0 {
		for i := range n {
			drop[i] = true
		}
	} else {
		for _, d := range dims {
			j := normDim(d, n)
			if j < 0 {
				return nil, fmt.Errorf("%w: reduce dim %d of %d-dim tensor", ErrDimInvalid, d, n)
			}
			drop[j] = true
		}
	}
	var sizes []int
	for i := range n {
		switch {
		case !drop[i]:
			sizes = append(sizes, t.Impl.Sizes[i])
		case keep:
			sizes = append(sizes, 1)
		}
	}
	if t.Impl.Contig && blockFoldable(n, drop) {
		outNumel := product(sizes)
		data := make([]T, outNumel)
		src := t.Impl.Data[t.Impl.Offset : t.Impl.Offset+t.Impl.Numel]
		// f32 块归约 f64 累加末端编码：槽内元素可达 1e5+，f32 顺序累加
		// 与 torch 成对求和在大抵消场景差超 reduce 容差（parity sweep
		// 钉 sum 131k 全量）。f64 分支原生精度不动；half 不走此路。
		switch aa := any(src).(type) {
		case []float32:
			foldAddContigF64(any(data).([]float32), aa, outNumel)
		case []float64:
			foldAddContig(any(data).([]float64), aa, outNumel)
		default:
			if outNumel == 1 {
				acc := src[0]
				for _, v := range src[1:] {
					acc = arith[T]().add(acc, v)
				}
				data[0] = acc
			} else {
				copy(data, src[:outNumel])
				for i := outNumel; i < t.Impl.Numel; i += outNumel {
					blk := src[i : i+outNumel]
					for of := range outNumel {
						data[of] = arith[T]().add(data[of], blk[of])
					}
				}
			}
		}
		if sizes == nil {
			sizes = []int{}
		}
		out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
		// setSizesAndStrides 不会失败：sizes 来自合法源。
		_ = out.Impl.SetSizesAndStrides(sizes, nil)
		return out, nil
	}
	return reduceKeep(t, dims, keep, addRed[T])
}

// foldAddContig runs the contiguous block-folded add-reduction on native
// float slices (outNumel ≥ 1; same seeding/order as the generic fold).
// foldAddContigF64 是 foldAddContig 的 f32 归约分支：f64 累加、末端单次
// 编码（归约累加精度 ≥ 元素精度；torch 2.11 成对求和对拍钉——131k 元素
// 大抵消场景 f32 顺序累加差超 reduce 容差，parity sweep 拦下）。输出仍
// f32（张量元素类型不变，只改累加域）。
func foldAddContigF64(data, src []float32, outNumel int) {
	if outNumel == 1 {
		acc := float64(src[0])
		for _, v := range src[1:] {
			acc += float64(v)
		}
		data[0] = float32(acc)
		return
	}
	accs := make([]float64, outNumel)
	copy(data, src[:outNumel])
	for i := range outNumel {
		accs[i] = float64(src[i])
	}
	for i := outNumel; i < len(src); i += outNumel {
		blk := src[i : i+outNumel]
		for of := range outNumel {
			accs[of] += float64(blk[of])
		}
	}
	for of := range outNumel {
		data[of] = float32(accs[of])
	}
}

func foldAddContig[F float32 | float64](data, src []F, outNumel int) {
	if outNumel == 1 {
		acc := src[0]
		for _, v := range src[1:] {
			acc += v
		}
		data[0] = acc
		return
	}
	copy(data, src[:outNumel])
	for i := outNumel; i < len(src); i += outNumel {
		blk := src[i : i+outNumel]
		for of := range outNumel {
			data[of] += blk[of]
		}
	}
}

// addRed returns the numeric add fold via arith.
// addRed 归约加法：内置类型直加（arith[T]().add 的 any 往返逐元素堆
// 分配，大归约慢两个量级）；结果与 wrapOps 路径逐位一致（half/命名
// 类型回落原路径）。
func addRed[T DType](a, b T) T {
	switch x := any(a).(type) {
	case float32:
		return any(x + any(b).(float32)).(T)
	case float64:
		return any(x + any(b).(float64)).(T)
	case int64:
		return any(x + any(b).(int64)).(T)
	case complex64:
		return any(x + any(b).(complex64)).(T)
	case complex128:
		return any(x + any(b).(complex128)).(T)
	}
	return arith[T]().add(a, b)
}

// maxRed folds with greater-than, first-seen wins ties (NaN 恒败：IEEE 语义，
// fmax/fmin/Maximum/nanExtreme 依赖). Reduce-extremum forward kernels use
// maxFoldTorch instead — torch 探针钉值（2026-12，2.4.0+cu121）。
func maxRed[T DType](a, b T) T {
	if gtAny(any(b), any(a)) {
		return b
	}
	return a
}

// minRed folds with less-than, first-seen wins ties.
func minRed[T DType](a, b T) T {
	if gtAny(any(a), any(b)) {
		return b
	}
	return a
}

// --- 归约极值直访内核（torch 探针钉值 2.4.0+cu121，2026-12 实测） ---
//
// 钉值：max/min 平局保留后值（±0：max([-0,+0])=+0、max([+0,-0])=-0，标量
// 与向量化尺寸一致）；NaN 恒胜 → 结果为最后一个 NaN（min 同理）。
// argmax/argmin 首现规则：值大者胜，tie 与 NaN 取更小索引（argmax([NaN,
// NaN])=0；[1,NaN,3] → 1）。旧 maxRed/minRed（严格比较，NaN 恒败）保留给
// fmax/fmin（IEEE NaN 恒败语义）与 Maximum/Minimum。
//
// 并行：max/min 在钉值规则下合并律成立（tie→后块、NaN→最后出现的 NaN），
// 输入分块各串行折叠、按块序串行合并 → 逐位同串行；argmax 部分按块序
// 合并、严格更优才替换 → 全局首现一致。乘积有舍入不可结合 → prod 只做
// 跨输出槽分区并行（槽内保持串行乘序）。

// maxFoldTorch folds max with the probed torch rule (tie→later, NaN wins).
func maxFoldTorch[T DType](a, b T) T {
	if gtAny(any(b), any(a)) || eqAny(any(b), any(a)) || isNaNT(b) {
		return b
	}
	return a
}

// minFoldTorch is the mirrored min fold.
func minFoldTorch[T DType](a, b T) T {
	if ltAny(any(b), any(a)) || eqAny(any(b), any(a)) || isNaNT(b) {
		return b
	}
	return a
}

// argMaxBeats reports whether candidate v beats the current best (值大者胜；
// NaN 胜有限值，NaN 不换 NaN → 首现 NaN 保持).
func argMaxBeats[T DType](v, best T) bool {
	return gtAny(any(v), any(best)) || (isNaNT(v) && !isNaNT(best))
}

// argMinBeats is the mirrored argmin comparison.
func argMinBeats[T DType](v, best T) bool {
	return ltAny(any(v), any(best)) || (isNaNT(v) && !isNaNT(best))
}

// extremeRangeF is the native max/min range fold, bitwise equal to
// maxFoldTorch/minFoldTorch (tie→later, NaN wins).
func extremeRangeF[F float32 | float64](src []F, wantMax bool) F {
	acc := src[0]
	if wantMax {
		for _, v := range src[1:] {
			if v > acc || v == acc || v != v {
				acc = v
			}
		}
		return acc
	}
	for _, v := range src[1:] {
		if v < acc || v == acc || v != v {
			acc = v
		}
	}
	return acc
}

// extremeParallelF partitions the input into worker chunks, folds each
// serially, and merges the partials in chunk order — bitwise identical to
// the serial fold under the pinned rules (below the gate it just runs the
// serial fold).
func extremeParallelF[F float32 | float64](src []F, wantMax bool) F {
	n := len(src)
	w := min(parallelWorkerCount(), n)
	if w < 2 || n < parallelThreshold {
		return extremeRangeF(src, wantMax)
	}
	chunk := (n + w - 1) / w
	partials := make([]F, w)
	parallelFor(w, func(lo, hi int) {
		for id := lo; id < hi; id++ {
			partials[id] = extremeRangeF(src[id*chunk:min((id+1)*chunk, n)], wantMax)
		}
	})
	return extremeRangeF(partials, wantMax)
}

// argRangeF is the native argmax/argmin range fold returning the flat index
// of the winner (tie/NaN → smaller index).
func argRangeF[F float32 | float64](src []F, wantMax bool) int {
	best, at := src[0], 0
	if wantMax {
		for i := 1; i < len(src); i++ {
			if v := src[i]; (v != v && best == best) || v > best {
				best, at = v, i
			}
		}
		return at
	}
	for i := 1; i < len(src); i++ {
		if v := src[i]; (v != v && best == best) || v < best {
			best, at = v, i
		}
	}
	return at
}

// argParallelF is argRangeF with input partitioning: worker partials carry
// (chunk value, global first index) and merge in chunk order, strictly
// improving only — ties keep the earlier chunk, so the global first
// occurrence survives, bitwise identical to the serial walk.
func argParallelF[F float32 | float64](src []F, wantMax bool) int {
	n := len(src)
	w := min(parallelWorkerCount(), n)
	if w < 2 || n < parallelThreshold {
		return argRangeF(src, wantMax)
	}
	chunk := (n + w - 1) / w
	type part struct {
		v F
		i int
	}
	partials := make([]part, w)
	parallelFor(w, func(lo, hi int) {
		for id := lo; id < hi; id++ {
			s := src[id*chunk : min((id+1)*chunk, n)]
			i := argRangeF(s, wantMax)
			partials[id] = part{s[i], id*chunk + i}
		}
	})
	best := partials[0]
	for _, p := range partials[1:] {
		if (wantMax && p.v > best.v) || (!wantMax && p.v < best.v) || (p.v != p.v && best.v == best.v) {
			best = p
		}
	}
	return best.i
}

// argRangeT is the generic (int64/half/bool) argmax/argmin walk, same rule
// as argRangeF via the boxed comparisons.
func argRangeT[T DType](src []T, wantMax bool) int {
	best, at := src[0], 0
	for i := 1; i < len(src); i++ {
		v := src[i]
		if (wantMax && argMaxBeats(v, best)) || (!wantMax && argMinBeats(v, best)) {
			best, at = v, i
		}
	}
	return at
}

// reduceKeepMinMax computes the 0-dim max/min (Max/Min are all-reduce only —
// the dims form is Amax/Amin) on the direct walk: native f32/f64 fold with
// parallel input partitioning, generic fold for int64/half; non-contiguous
// or empty input defers to reduceKeep with the pinned fold.
func reduceKeepMinMax[T DType](t *Tensor[T], wantMax bool) (*Tensor[T], error) {
	f := maxFoldTorch[T]
	if !wantMax {
		f = minFoldTorch[T]
	}
	if !t.Impl.Contig || t.Impl.Numel == 0 {
		return reduceKeep(t, nil, true, f)
	}
	src := t.Impl.Data[t.Impl.Offset : t.Impl.Offset+t.Impl.Numel]
	var acc T
	switch aa := any(src).(type) {
	case []float32:
		acc = any(extremeParallelF(aa, wantMax)).(T)
	case []float64:
		acc = any(extremeParallelF(aa, wantMax)).(T)
	default:
		acc = src[0]
		for _, v := range src[1:] {
			acc = f(acc, v)
		}
	}
	// 旧契约：keepdim 全归约形状（全 1，秩不变）——reduceKeep keep=true 同款。
	sizes := make([]int, len(t.Impl.Sizes))
	for i := range sizes {
		sizes[i] = 1
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: []T{acc}}}
	// setSizesAndStrides 不会失败：全 1 sizes 来自合法源。
	_ = out.Impl.SetSizesAndStrides(sizes, nil)
	return out, nil
}

// hostIfResident 驻留张量的 CPU 兜底视图：D2H 拷贝（非可导小归约
// 如 argmax/argmin 走 CPU 内核即可，输出落宿主）。
func hostIfResident[T DType](t *Tensor[T]) *Tensor[T] {
	if t.Impl.Dev == nil {
		return t
	}
	data := make([]T, t.Impl.Numel)
	b := unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), unsafe.Sizeof(*new(T))*uintptr(len(data)))
	if err := t.Impl.Dev.Read(b); err != nil {
		panic("gotorch: fetch resident tensor for cpu fallback: " + err.Error())
	}
	out := &TensorImpl[T]{Data: data}
	// 尺寸复制自合法张量，不会失败。
	_ = out.SetSizesAndStrides(t.Impl.Sizes, nil)
	return &Tensor[T]{Impl: out}
}

// reduceKeepArg returns the 0-dim argmax/argmin int64 scalar with the probed
// torch rules: contiguous input takes the native (parallel) or generic
// direct walk in flat order; strided input walks the logical order — same
// rules, identical results.
func reduceKeepArg[T DType](t *Tensor[T], wantMax bool) (*Tensor[int64], error) {
	t = hostIfResident(t) // 驻留输入 D2H 兜底（argmax/argmin 无设备内核）
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: argmax of empty tensor", ErrShapeMismatch)
	}
	if !t.Impl.Contig {
		best, bestIdx := t.Impl.Data[t.Impl.Offset], 0
		i := 0
		for v := range t.IterSeq() {
			if (wantMax && argMaxBeats(v, best)) || (!wantMax && argMinBeats(v, best)) {
				best, bestIdx = v, i
			}
			i++
		}
		return scalarTensor(int64(bestIdx)), nil
	}
	src := t.Impl.Data[t.Impl.Offset : t.Impl.Offset+t.Impl.Numel]
	var idx int
	switch aa := any(src).(type) {
	case []float32:
		idx = argParallelF(aa, wantMax)
	case []float64:
		idx = argParallelF(aa, wantMax)
	default:
		idx = argRangeT(src, wantMax)
	}
	return scalarTensor(int64(idx)), nil
}

// foldProdContig runs the contiguous block-folded product on native float
// slices (outNumel ≥ 1; per slot the serial visitation order of reduceKeep).
func foldProdContig[F float32 | float64](data, src []F, outNumel int) {
	if outNumel == 1 {
		acc := src[0]
		for _, v := range src[1:] {
			acc *= v
		}
		data[0] = acc
		return
	}
	copy(data, src[:outNumel])
	for i := outNumel; i < len(src); i += outNumel {
		blk := src[i : i+outNumel]
		for of := range outNumel {
			data[of] *= blk[of]
		}
	}
}

// prodParallelF folds the contiguous block product: serial column walk below
// the parallel gate; above it the output slots partition across workers —
// each slot folds its own slice in the same serial order (bitwise
// identical); the single-slot all-reduce product never parallelizes (乘法
// 舍入不可结合，拆块即变序).
func prodParallelF[F float32 | float64](data, src []F, outNumel int) {
	if outNumel > 1 && parallelWorkerCount() >= 2 && len(src) >= parallelThreshold {
		parallelFor(outNumel, func(lo, hi int) {
			for of := lo; of < hi; of++ {
				acc := src[of]
				for i := outNumel + of; i < len(src); i += outNumel {
					acc *= src[i]
				}
				data[of] = acc
			}
		})
		return
	}
	foldProdContig(data, src, outNumel)
}

// reduceKeepProd is the prod twin of reduceKeepAdd: on contiguous tensors
// whose reduced dims form a prefix/suffix block, each output slot folds its
// contributing elements in the serial visitation order (乘法有舍入 — 槽内
// 串行序保位级，跨槽输出分区并行)；everything else defers to reduceKeep.
func reduceKeepProd[T DType](t *Tensor[T], dims []int, keep bool) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	drop := make([]bool, n)
	if len(dims) == 0 {
		for i := range n {
			drop[i] = true
		}
	} else {
		for _, d := range dims {
			j := normDim(d, n)
			if j < 0 {
				return nil, fmt.Errorf("%w: reduce dim %d of %d-dim tensor", ErrDimInvalid, d, n)
			}
			drop[j] = true
		}
	}
	var sizes []int
	for i := range n {
		switch {
		case !drop[i]:
			sizes = append(sizes, t.Impl.Sizes[i])
		case keep:
			sizes = append(sizes, 1)
		}
	}
	if t.Impl.Contig && blockFoldable(n, drop) {
		outNumel := product(sizes)
		data := make([]T, outNumel)
		src := t.Impl.Data[t.Impl.Offset : t.Impl.Offset+t.Impl.Numel]
		switch aa := any(src).(type) {
		case []float32:
			prodParallelF(any(data).([]float32), aa, outNumel)
		case []float64:
			prodParallelF(any(data).([]float64), aa, outNumel)
		default:
			mul := arith[T]().mul
			if outNumel == 1 {
				acc := src[0]
				for _, v := range src[1:] {
					acc = mul(acc, v)
				}
				data[0] = acc
			} else {
				copy(data, src[:outNumel])
				for i := outNumel; i < t.Impl.Numel; i += outNumel {
					blk := src[i : i+outNumel]
					for of := range outNumel {
						data[of] = mul(data[of], blk[of])
					}
				}
			}
		}
		if sizes == nil {
			sizes = []int{}
		}
		out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
		// setSizesAndStrides 不会失败：sizes 来自合法源。
		_ = out.Impl.SetSizesAndStrides(sizes, nil)
		return out, nil
	}
	return reduceKeep(t, dims, keep, arith[T]().mul)
}

// reduceMask returns a per-dim drop mask: empty dims drops all, otherwise
// each (normalized) dim is marked. Duplicates are harmless.
func reduceMask(sizes, dims []int) ([]bool, error) {
	n := len(sizes)
	drop := make([]bool, n)
	if len(dims) == 0 {
		for i := range drop {
			drop[i] = true
		}
		return drop, nil
	}
	for _, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: reduce dim %d of rank %d", ErrDimInvalid, d, n)
		}
		drop[j] = true
	}
	return drop, nil
}

// outIndex maps a logical input index to the flat index of the reduced output
// (non-drop dims in order).
func outIndex(idx, sizes []int, drop []bool) int {
	of := 0
	mul := 1
	for i, size := range slices.Backward(sizes) {
		if drop[i] {
			continue
		}
		of += idx[i] * mul
		mul *= size
	}
	return of
}

// increment 是 internal/kernel.Increment 的薄别名（正本与 linalg 共享，
// 保本包既有调用点不变）。
var increment = kernel.Increment

// expandReduced replicates a grad (with reduced dims dropped) back to sizes.
func expandReduced[T DType](g *Tensor[T], sizes []int, drop []bool) (*Tensor[T], error) {
	out, err := Zeros[T](sizes...)
	if err != nil {
		return nil, err
	}
	idx := make([]int, len(sizes))
	for p := range out.Impl.Numel {
		goff := g.Impl.Offset
		k := 0
		for i := range sizes {
			if drop[i] {
				continue
			}
			goff += idx[i] * g.Impl.Strides[k]
			k++
		}
		if k != len(g.Impl.Sizes) {
			return nil, fmt.Errorf("%w: grad rank %d for %d kept dims", ErrShapeMismatch, len(g.Impl.Sizes), k)
		}
		out.Impl.Data[p] = g.Impl.Data[goff]
		increment(idx, sizes)
	}
	return out, nil
}

// ArgMin returns the first-index-of-minimum as a 0-dim int64 tensor
// (探针钉值同 ArgMax 镜像).
// Non-differentiable (aten::argmin with dim=None).
func (t *Tensor[T]) ArgMin() (*Tensor[int64], error) {
	return reduceKeepArg(t, false)
}

// ArgMin is the function form of (*Tensor[T]).ArgMin.
func ArgMin[T DType](t *Tensor[T]) (*Tensor[int64], error) { return t.ArgMin() }

// CumSum returns the inclusive cumulative sum along dim (aten::cumsum).
// Backward is a reverse cumulative sum along the same dim.
func (t *Tensor[T]) CumSum(dim int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cumsum dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return record("CumSum", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return cumsumInto(t, d), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{reverseCumSumInto(g, d)}, nil
		},
		// jvp：切线同 cumsum（线性，反向为 reverse cumsum）。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return cumsumInto(tans[0], d), nil
		})
}

// CumSum is the function form of (*Tensor[T]).CumSum.
func CumSum[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.CumSum(dim) }

// cumsumInto computes an inclusive prefix sum along dim on a contiguous copy.
func cumsumInto[T DType](t *Tensor[T], d int) *Tensor[T] {
	res := &Tensor[T]{Impl: t.CloneImpl()}
	data := res.Impl.Data
	stride := res.Impl.Strides[d]
	add := arith[T]().add
	idx := make([]int, len(res.Impl.Sizes))
	for flat := range len(data) {
		if idx[d] > 0 {
			data[flat] = add(data[flat], data[flat-stride])
		}
		increment(idx, res.Impl.Sizes)
	}
	return res
}

// reverseCumSumInto computes the suffix sum along dim (cumsum backward).
func reverseCumSumInto[T DType](g *Tensor[T], d int) *Tensor[T] {
	res := &Tensor[T]{Impl: g.CloneImpl()}
	data := res.Impl.Data
	stride := res.Impl.Strides[d]
	size := res.Impl.Sizes[d]
	add := arith[T]().add
	for flat := len(data) - 1; flat >= 0; flat-- {
		if (flat/stride)%size < size-1 {
			data[flat] = add(data[flat], data[flat+stride])
		}
	}
	return res
}

// LogSumExp returns log(sum(exp(t))) over dims, numerically stable
// (aten::logsumexp). keepDims keeps the reduced dims as size 1. Backward is
// the softmax weights times the expanded gradient.
func (t *Tensor[T]) LogSumExp(dims []int, keepDims bool) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: logsumexp of empty tensor", ErrShapeMismatch)
	}
	var outKeep *Tensor[T]
	return record("LogSumExp", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			ok, out, err := logsumexpForward(t, drop, keepDims)
			outKeep = ok
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gExp := g
			if !keepDims {
				var err error
				gExp, err = expandReduced(g, sizes, drop)
				if err != nil {
					return nil, err
				}
			}
			diff, err := binaryOp(nil, t, outKeep, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			weights, err := unary(diff, fnExp[T])
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, gExp, weights, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		},
		// jvp：slot 内 Σ exp(x−out)⊙t（softmax 权重即 backward 公式取
		// cot=1，出域形状沿 out）。
		func(_, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			outNum := product(o.Impl.Sizes)
			sums := make([]float64, outNum)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				of := outIndex(idx, sizes, drop)
				w := math.Exp(asFloat64(v) - asFloat64(flatValue(o, of)))
				sums[of] += w * asFloat64(flatValue(tans[0], i))
				increment(idx, sizes)
				i++
			}
			data := make([]T, outNum)
			for j := range data {
				data[j] = fromFloat64[T](sums[j])
			}
			tan := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = tan.Impl.SetSizesAndStrides(o.Impl.Sizes, nil)
			return tan, nil
		})
}

// LogSumExp is the function form of (*Tensor[T]).LogSumExp.
func LogSumExp[T DType](t *Tensor[T], dims []int, keepDims bool) (*Tensor[T], error) {
	return t.LogSumExp(dims, keepDims)
}

// logsumexpForward returns (keepdims output, requested output).
func logsumexpForward[T DType](t *Tensor[T], drop []bool, keepDims bool) (*Tensor[T], *Tensor[T], error) {
	sizes := t.Impl.Sizes
	outNum := 1
	keepShape := make([]int, len(sizes))
	dropped := make([]int, 0, len(sizes))
	for i := range sizes {
		if drop[i] {
			keepShape[i] = 1
		} else {
			keepShape[i] = sizes[i]
			dropped = append(dropped, sizes[i])
			outNum *= sizes[i]
		}
	}
	maxv := make([]float64, outNum)
	seen := make([]bool, outNum)
	idx := make([]int, len(sizes))
	for v := range t.IterSeq() {
		of := outIndex(idx, sizes, drop)
		f := asFloat64(v)
		if !seen[of] || f > maxv[of] {
			maxv[of] = f
			seen[of] = true
		}
		increment(idx, sizes)
	}
	sumv := make([]float64, outNum)
	for i := range idx {
		idx[i] = 0
	}
	for v := range t.IterSeq() {
		of := outIndex(idx, sizes, drop)
		sumv[of] += math.Exp(asFloat64(v) - maxv[of])
		increment(idx, sizes)
	}
	data := make([]T, outNum)
	for i := range data {
		data[i] = fromFloat64[T](maxv[i] + math.Log(sumv[i]))
	}
	outKeep, err := tensorFrom(data, keepShape)
	if err != nil {
		return nil, nil, err
	}
	if keepDims {
		return outKeep, outKeep, nil
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(dropped, nil)
	return outKeep, out, nil
}

// Var returns the variance over dims (aten::var / aten::var.dim). Empty dims
// reduces over all elements. unbiased divides by N-1, otherwise by N.
// Backward: 2*(x-mean)/(N-corr) scaled by the expanded gradient.
func (t *Tensor[T]) Var(dims []int, unbiased bool) (*Tensor[T], error) {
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
		return nil, fmt.Errorf("%w: var of empty reduction", ErrShapeMismatch)
	}
	corr := 0
	if unbiased {
		corr = 1
	}
	denom := float64(n - corr)
	var meanKeep *Tensor[T]
	return record("Var", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mk, out, err := varForward(t, drop, n, denom, keepShape, outShape)
			meanKeep = mk
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gExp, err := expandReduced(g, sizes, drop)
			if err != nil {
				return nil, err
			}
			dev, err := binaryOp(nil, t, meanKeep, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, gExp, dev, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = unary(ga, func(v T) T { return scaleFloat(v, 2.0/denom) })
			return []*Tensor[T]{ga}, err
		})
}

// Var is the function form of (*Tensor[T]).Var.
func Var[T DType](t *Tensor[T], dims []int, unbiased bool) (*Tensor[T], error) {
	return t.Var(dims, unbiased)
}

// varForward is the two-pass (mean, then squared deviations) forward.
func varForward[T DType](t *Tensor[T], drop []bool, n int, denom float64, keepShape, outShape []int) (*Tensor[T], *Tensor[T], error) {
	sizes := t.Impl.Sizes
	outNum := product(keepShape)
	mean := make([]float64, outNum)
	idx := make([]int, len(sizes))
	for v := range t.IterSeq() {
		mean[outIndex(idx, sizes, drop)] += asFloat64(v)
		increment(idx, sizes)
	}
	for i := range mean {
		mean[i] /= float64(n)
	}
	variance := make([]float64, outNum)
	for i := range idx {
		idx[i] = 0
	}
	for v := range t.IterSeq() {
		of := outIndex(idx, sizes, drop)
		d := asFloat64(v) - mean[of]
		variance[of] += d * d
		increment(idx, sizes)
	}
	for i := range variance {
		variance[i] /= denom
	}
	meanData := make([]T, outNum)
	varData := make([]T, outNum)
	for i := range meanData {
		meanData[i] = fromFloat64[T](mean[i])
		varData[i] = fromFloat64[T](variance[i])
	}
	mk, err := tensorFrom(meanData, keepShape)
	if err != nil {
		return nil, nil, err
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: varData}}
	_ = out.Impl.SetSizesAndStrides(outShape, nil)
	return mk, out, nil
}

// Batch-10 special-value comparisons. Like the rest of compare.go these
// return *Tensor[bool] and never build a graph. int64/bool inputs are never
// NaN or ±Inf, which the float64 classification yields for free.

// boolUnaryT maps every element to a bool, producing a bool tensor.
func boolUnaryT[T DType](t *Tensor[T], f func(float64) bool) (*Tensor[bool], error) {
	data := make([]bool, t.Impl.Numel)
	i := 0
	for v := range t.IterSeq() {
		data[i] = f(asFloat64(v))
		i++
	}
	out := &Tensor[bool]{Impl: &TensorImpl[bool]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(t.Impl.Sizes, nil)
	return out, nil
}

// IsNaN returns true where the element is NaN (aten::isnan).
func (t *Tensor[T]) IsNaN() (*Tensor[bool], error) {
	return boolUnaryT(t, math.IsNaN)
}

// IsNaN is the function form of (*Tensor[T]).IsNaN.
func IsNaN[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.IsNaN() }

// IsInf returns true where the element is ±Inf (aten::isinf).
func (t *Tensor[T]) IsInf() (*Tensor[bool], error) {
	return boolUnaryT(t, func(f float64) bool { return math.IsInf(f, 0) })
}

// IsInf is the function form of (*Tensor[T]).IsInf.
func IsInf[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.IsInf() }

// IsFinite returns true where the element is neither NaN nor ±Inf
// (aten::isfinite).
func (t *Tensor[T]) IsFinite() (*Tensor[bool], error) {
	return boolUnaryT(t, func(f float64) bool { return !math.IsNaN(f) && !math.IsInf(f, 0) })
}

// IsFinite is the function form of (*Tensor[T]).IsFinite.
func IsFinite[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.IsFinite() }

// IsClose returns |a−b| ≤ atol + rtol·|b| elementwise with broadcasting
// (aten::isclose). NaN ≠ anything (including NaN) unless equalNaN, in which
// case NaN==NaN is close; ±Inf equals ±Inf of the same sign only.
func (t *Tensor[T]) IsClose(other *Tensor[T], rtol, atol float64, equalNaN bool) (*Tensor[bool], error) {
	shape, err := broadcastShapes(t.Impl.Sizes, other.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	ia := broadcastImpls(shape, t)
	ib := broadcastImpls(shape, other)
	data := make([]bool, product(shape))
	for i := range data {
		a := asFloat64(ia.Data[broadcastIndex(ia, shape, i)])
		b := asFloat64(ib.Data[broadcastIndex(ib, shape, i)])
		data[i] = isCloseF(a, b, rtol, atol, equalNaN)
	}
	out := &Tensor[bool]{Impl: &TensorImpl[bool]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(shape, nil)
	return out, nil
}

// IsClose is the function form of (*Tensor[T]).IsClose.
func IsClose[T DType](t, other *Tensor[T], rtol, atol float64, equalNaN bool) (*Tensor[bool], error) {
	return t.IsClose(other, rtol, atol, equalNaN)
}

// isCloseF is the scalar torch.isclose kernel. equalNaN makes NaN==NaN
// close; NaN vs a non-NaN value is never close.
func isCloseF(a, b, rtol, atol float64, equalNaN bool) bool {
	if math.IsNaN(a) || math.IsNaN(b) {
		return equalNaN && math.IsNaN(a) && math.IsNaN(b)
	}
	if a == b {
		return true // exact equality, incl. ±Inf of equal sign
	}
	if math.IsInf(a, 0) || math.IsInf(b, 0) {
		return false
	}
	return math.Abs(a-b) <= atol+rtol*math.Abs(b)
}

// Batch-10 reductions: amax/amin over dims (gradient scattered to every
// position equal to the extremum, the torch amax semantics) and median
// (lower median for even counts, gradient to the first median position).

// amaxForward folds each output slot to the max/min over the drop dims.
func amaxForward[T DType](t *Tensor[T], drop []bool, keep, wantMax bool) (*Tensor[T], *Tensor[T], error) {
	if t.Impl.Numel == 0 {
		return nil, nil, fmt.Errorf("%w: amax of empty tensor", ErrShapeMismatch)
	}
	sizes := t.Impl.Sizes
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
	outNum := product(keepShape)
	ext := make([]T, outNum)
	seen := make([]bool, outNum)
	idx := make([]int, len(sizes))
	cmp := maxRed[T]
	if !wantMax {
		cmp = minRed[T]
	}
	for v := range t.IterSeq() {
		of := outIndex(idx, sizes, drop)
		if seen[of] {
			ext[of] = cmp(ext[of], v)
		} else {
			ext[of] = v
			seen[of] = true
		}
		increment(idx, sizes)
	}
	extKeep, err := tensorFrom(ext, keepShape)
	if err != nil {
		return nil, nil, err
	}
	if keep {
		return extKeep, extKeep, nil
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: ext}}
	_ = out.Impl.SetSizesAndStrides(outShape, nil)
	return extKeep, out, nil
}

// Amax returns the maximum over dims with dims dropped (or kept as size 1
// with keepDims) (aten::amax). Backward splits the gradient evenly across
// ties (torch 2.11 probe: 2 ties → 0.5 each).
func (t *Tensor[T]) Amax(dims []int, keepDims bool) (*Tensor[T], error) {
	return amaxRecord(t, dims, keepDims, true)
}

// Amax is the function form of (*Tensor[T]).Amax.
func Amax[T DType](t *Tensor[T], dims []int, keepDims bool) (*Tensor[T], error) {
	return t.Amax(dims, keepDims)
}

// Amin returns the minimum over dims (aten::amin); ties scatter like Amax.
func (t *Tensor[T]) Amin(dims []int, keepDims bool) (*Tensor[T], error) {
	return amaxRecord(t, dims, keepDims, false)
}

// Amin is the function form of (*Tensor[T]).Amin.
func Amin[T DType](t *Tensor[T], dims []int, keepDims bool) (*Tensor[T], error) {
	return t.Amin(dims, keepDims)
}

// amaxRecord wires the shared forward/backward for Amax/Amin. The fold
// returns one of the input values unchanged, so extremum equality is exact.
// amaxBackwardHost computes the tie-split backward on host tensors
// (torch 2.11 probe: 2 ties → 0.5 each). Shared by the CPU record and the
// GPU round-trip so both paths keep one semantics.
func amaxBackwardHost[T DType](gExp, hf, extKeep *Tensor[T], sizes []int, drop []bool) (*Tensor[T], error) {
	ties := make([]int, gExp.Impl.Numel)
	idx := make([]int, len(sizes))
	i := 0
	for v := range hf.IterSeq() {
		of := outIndex(idx, sizes, drop)
		if eqAny(any(v), any(flatValue(extKeep, of))) {
			ties[of]++
		}
		increment(idx, sizes)
		i++
	}
	data := make([]T, hf.Impl.Numel)
	i = 0
	idx = make([]int, len(sizes))
	for v := range hf.IterSeq() {
		of := outIndex(idx, sizes, drop)
		if eqAny(any(v), any(flatValue(extKeep, of))) {
			data[i] = fromFloat64[T](asFloat64(flatValue(gExp, i)) / float64(ties[of]))
		}
		increment(idx, sizes)
		i++
	}
	return tensorFrom(data, sizes)
}

func amaxRecord[T DType](t *Tensor[T], dims []int, keepDims, wantMax bool) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	if t.Impl.Dev != nil {
		if xf, ok := any(t).(*Tensor[float32]); ok {
			if out, handled, err := amaxRoundTrip(xf, dims, keepDims, wantMax); handled {
				return any(out).(*Tensor[T]), err
			}
		}
	}
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	var extKeep *Tensor[T]
	return record("Amax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			ek, out, err := amaxForward(t, drop, keepDims, wantMax)
			extKeep = ek
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gExp := g
			if !keepDims {
				if gExp, err = expandReduced(g, sizes, drop); err != nil {
					return nil, err
				}
			}
			// torch 2.11 实测（探针钉 2/3 平局 → 各 1/N）：平局均分梯度
			// （旧钉「平局各收全量」不符 2.11；jvp 分支同款均分）。
			ga, err := amaxBackwardHost(gExp, t, extKeep, sizes, drop)
			return []*Tensor[T]{ga}, err
		},
		// jvp：slot 内极值位置的切线均值（torch amax 探针钉：平局
		// (Σt)/tie_count，双钉 amax_tie/amax）。
		func(_, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			outNum := product(o.Impl.Sizes)
			sums := make([]float64, outNum)
			counts := make([]int, outNum)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				of := outIndex(idx, sizes, drop)
				if eqAny(any(v), any(flatValue(extKeep, of))) {
					sums[of] += asFloat64(flatValue(tans[0], i))
					counts[of]++
				}
				increment(idx, sizes)
				i++
			}
			data := make([]T, outNum)
			for j := range data {
				if counts[j] > 0 {
					data[j] = fromFloat64[T](sums[j] / float64(counts[j]))
				}
			}
			tan := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = tan.Impl.SetSizesAndStrides(o.Impl.Sizes, nil)
			return tan, nil
		})
}

// Median returns the lower median of all elements as a 0-dim tensor
// (aten::median with dim=None): for even counts the smaller of the two middle
// values. Backward scatters the gradient onto the first position holding the
// median value (torch median dim=None marks only one position differentiable).
func (t *Tensor[T]) Median() (*Tensor[T], error) {
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: median of empty tensor", ErrShapeMismatch)
	}
	vals := logicalT(t)
	sorted := append([]T(nil), vals...)
	sort.SliceStable(sorted, func(a, b int) bool { return ltAny(any(sorted[a]), any(sorted[b])) })
	med := sorted[(len(sorted)-1)/2]
	return record("Median", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return scalarTensor(med), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			out, err := Zeros[T](t.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			for i, v := range vals {
				if eqAny(any(v), any(med)) {
					out.Impl.Data[i] = g.Impl.Data[g.Impl.Offset]
					break
				}
			}
			return []*Tensor[T]{out}, nil
		},
		// jvp：首个中位位置的切线（探针 median/median tie 同款单点）。
		func(_, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			for i, v := range vals {
				if eqAny(any(v), any(med)) {
					return scalarTensor(flatValue(tans[0], i)), nil
				}
			}
			return scalarTensor(zeroTyped[T]()), nil // vals 非空，不可达兜底
		})
}

// Median is the function form of (*Tensor[T]).Median.
func Median[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Median() }

// LogCumSumExp returns log(cumsum(exp(t))) along dim (aten::logcumsumexp),
// the numerically stable shift form (cf. ATen logcumsumexp_forward_kernel):
// with m the running max of the lane prefix and acc the previous log-domain
// result, each step takes
//
//	acc' = m' + log(exp(acc − m') + Σ_new exp(v − m'))
//
// where m' = max(m, v); summing exp(acc−m') in linear space instead of the
// naive log-add keeps both the running-max update and the addition stable.
// Backward is the suffix softmax over each lane: ∂out_k/∂t_j =
// exp(t_j − out_k) for j ≤ k and 0 otherwise, so dx_i sums g_k·exp(t_i−out_k)
// over k ≥ i (triangular; FD-verified).
func (t *Tensor[T]) LogCumSumExp(dim int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: logcumsumexp dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return record("LogCumSumExp", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return logCumSumExpForward(t, d), nil },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			sizes := t.Impl.Sizes
			inBases := laneBases(t.Impl.Offset, sizes, t.Impl.Strides, d)
			outBases := laneBases(out.Impl.Offset, sizes, out.Impl.Strides, d)
			gBases := laneBases(g.Impl.Offset, sizes, g.Impl.Strides, d)
			sd, osd, gsd := t.Impl.Strides[d], out.Impl.Strides[d], g.Impl.Strides[d]
			laneLen := sizes[d]
			add, mul, exp := arith[T]().add, arith[T]().mul, fnExp[T]
			gd := make([]T, t.Impl.Numel)
			for lane := range inBases {
				for i := range laneLen {
					ti := asFloat64(t.Impl.Data[inBases[lane]+i*sd])
					acc := zeroTyped[T]()
					for k := i; k < laneLen; k++ {
						w := exp(fromFloat64[T](ti - asFloat64(out.Impl.Data[outBases[lane]+k*osd])))
						acc = add(acc, mul(g.Impl.Data[gBases[lane]+k*gsd], w))
					}
					gd[inBases[lane]+i*sd] = acc
				}
			}
			return []*Tensor[T]{contigLike(t, gd)}, nil
		})
}

// LogCumSumExp is the function form of (*Tensor[T]).LogCumSumExp.
func LogCumSumExp[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.LogCumSumExp(dim) }

// logCumSumExpForward walks each lane in the stable log-domain recurrence
// described on LogCumSumExp.

func logCumSumExpForward[T DType](t *Tensor[T], d int) *Tensor[T] {
	sizes := t.Impl.Sizes
	inBases := laneBases(t.Impl.Offset, sizes, t.Impl.Strides, d)
	oStrides := contigStrides(sizes)
	outBases := laneBases(0, sizes, oStrides, d)
	sd, osd := t.Impl.Strides[d], oStrides[d]
	laneLen := sizes[d]
	add, sub := arith[T]().add, arith[T]().sub
	ln, exp := fnLog[T], fnExp[T]
	data := make([]T, product(sizes))
	for lane, base := range inBases {
		var acc, m T
		for j := range laneLen {
			v := t.Impl.Data[base+j*sd]
			switch {
			case j == 0:
				acc, m = v, v
			case gtAny(any(v), any(m)):
				// 新 max：acc' = v + log(exp(acc−v) + 1)，acc−v = 旧前缀和
				// 相对新 max 的对数余量，恒 ≤ log(laneLen)，无溢出。
				acc = add(v, ln(add(oneTyped[T](), exp(sub(acc, fromFloat64[T](asFloat64(v)))))))
				m = v
			default:
				// m 不变：acc' = m + log(exp(acc−m) + exp(v−m))；acc−m =
				// 旧前缀和相对 m 的对数余量 ≤ log(已见元素数)，稳定。
				mF := fromFloat64[T](asFloat64(m))
				acc = add(mF, ln(add(exp(sub(acc, mF)), exp(sub(v, mF)))))
			}
			data[outBases[lane]+j*osd] = acc
		}
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	// setSizesAndStrides 不会失败：sizes 复制自合法源。
	_ = res.Impl.SetSizesAndStrides(sizes, nil)
	return res
}

// CountNonzero counts non-zero elements per unreduced dim (torch.count_nonzero;
// all dims when dims is empty). Non-differentiable (int64 output).
func CountNonzero[T DType](t *Tensor[T], dims ...int) (*Tensor[int64], error) {
	n := len(t.Impl.Sizes)
	drop, err := reduceMask(t.Impl.Sizes, dims)
	if err != nil {
		return nil, err
	}
	outSizes := make([]int, 0, n)
	for i := range n {
		if !drop[i] {
			outSizes = append(outSizes, t.Impl.Sizes[i])
		}
	}
	// product(outSizes) ≥ 1：空 outSizes 时 make 仍给 1 个标量槽位，
	// idx[outIndex] 只落在 data[0]。
	data := make([]int64, max(product(outSizes), 1))
	idx := make([]int, n)
	var zero T
	for v := range t.IterSeq() {
		if gtAny(any(v), any(zero)) || gtAny(any(zero), any(v)) {
			data[outIndex(idx, t.Impl.Sizes, drop)]++
		}
		increment(idx, t.Impl.Sizes)
	}
	res := &Tensor[int64]{Impl: &TensorImpl[int64]{Data: data}}
	_ = res.Impl.SetSizesAndStrides(outSizes, nil)
	return res, nil
}

// CountNonzero is the method form of CountNonzero.
func (t *Tensor[T]) CountNonzero(dims ...int) (*Tensor[int64], error) {
	return CountNonzero(t, dims...)
}

// Gradient returns the numerical derivative of t along each requested dim
// (torch.gradient, edge_order=1). Interior points use central differences
// ((y[i+1]-y[i-1])/(x[i+1]-x[i-1]) for coordinates, /2h for uniform
// spacing); edges are one-sided. Overloads mirror torch: spacing as a scalar
// tensor (uniform, all dims), spacingList as per-dim uniform scalars
// (torch's tuple of Numbers), or coords as one 1-D coordinate tensor per
// dim (torch's tuple of Tensors). dim=nil gradients every dim; one output
// per dim. Non-differentiable (torch.gradient does not build a graph).
func Gradient[T DType](t *Tensor[T], spacing *Tensor[T], spacingList []float64, coords []*Tensor[T], dim []int) ([]*Tensor[T], error) {
	n := len(t.Impl.Sizes)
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
			if c.Impl.Numel != t.Impl.Sizes[dims[i]] {
				return nil, fmt.Errorf("%w: gradient coords numel %d != dim %d size %d", ErrShapeMismatch, c.Impl.Numel, dims[i], t.Impl.Sizes[dims[i]])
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
		if spacing.Impl.Numel != 1 {
			return nil, fmt.Errorf("%w: gradient scalar spacing numel %d != 1", ErrShapeMismatch, spacing.Impl.Numel)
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
	sizes := t.Impl.Sizes
	if sizes[d] < 2 {
		return nil, fmt.Errorf("%w: gradient dimension size %d must be >= 2", ErrShapeMismatch, sizes[d])
	}
	gap := func(i, j int) float64 {
		if len(coords) > 0 {
			return coords[j] - coords[i]
		}
		return uniform * float64(j-i)
	}
	lanes := laneBases(t.Impl.Offset, t.Impl.Sizes, t.Impl.Strides, d)
	data := make([]T, t.Impl.Numel)
	m := sizes[d]
	for laneI, base := range lanes {
		for i := range m {
			var v float64
			switch i {
			case 0:
				v = (asFloat64(flatAt(t, base, d, 1)) - asFloat64(flatAt(t, base, d, 0))) / gap(0, 1)
			case m - 1:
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
			off := outFlat(laneI, i, t.Impl.Sizes, d)
			data[off] = fromFloat64[T](v)
		}
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	if err := res.Impl.SetSizesAndStrides(append([]int(nil), sizes...), nil); err != nil {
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
	for k, size := range slices.Backward(sizes) {
		if k == d {
			flat += i * mul
		} else {
			flat += idx[k] * mul
		}
		mul *= size
	}
	return flat
}

// flatAt reads the value at lane base + i steps along dim d.
func flatAt[T DType](t *Tensor[T], base, d, i int) T {
	return t.Impl.Data[base+i*t.Impl.Strides[d]]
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
	n := len(y.Impl.Sizes)
	if n == 0 {
		return nil, fmt.Errorf("%w: trapezoid on 0-dim tensor", ErrShapeMismatch)
	}
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: trapezoid dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	m := y.Impl.Sizes[d]
	if m < 2 {
		return nil, fmt.Errorf("%w: trapezoid dimension size %d must be >= 2", ErrShapeMismatch, m)
	}
	// x forms: 1-D coords shared by all lanes, or full-shape per-lane coords.
	perLane := x != nil && !shapeEq(x.Impl.Sizes, []int{m}) && !shapeEq(x.Impl.Sizes, y.Impl.Sizes)
	if x != nil {
		if shapeEq(x.Impl.Sizes, y.Impl.Sizes) {
			perLane = y.Impl.Numel != m // full-shape (also covers 1-D y == x)
			if y.Impl.Numel == m {
				perLane = false // 1-D y with matching x: shared coords
			}
		} else if !shapeEq(x.Impl.Sizes, []int{m}) {
			return nil, fmt.Errorf("%w: trapezoid x shape %v must be dim size %d or y shape %v", ErrShapeMismatch, x.Impl.Sizes, m, y.Impl.Sizes)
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
	lanes := laneBases(y.Impl.Offset, y.Impl.Sizes, y.Impl.Strides, d)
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
			sizes := y.Impl.Sizes
			if cumulative {
				sizes = append([]int(nil), sizes...)
				sizes[d] = seg
			} else {
				sizes = dropDim(sizes, d)
			}
			res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			if err := res.Impl.SetSizesAndStrides(sizes, nil); err != nil {
				return nil, err
			}
			return res, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// Full integral: dy_i = gOf*(0.5*w_{i-1} + 0.5*w_i). Cumulative:
			// y[i] enters segments i-1 (right end) and i (left end) and each
			// segment j feeds outputs j..seg-1, so each end weight folds the
			// suffix sums of the incoming grads.
			ga := make([]T, y.Impl.Numel)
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
					ga[base+i*y.Impl.Strides[d]] = fromFloat64[T](acc)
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
	n := len(t.Impl.Sizes)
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

// logicalFloats collects a tensor's elements in row-major logical order as
// float64 (stride/offset aware).
func logicalFloats[T DType](t *Tensor[T]) []float64 {
	out := make([]float64, 0, t.Impl.Numel)
	for v := range t.IterSeq() {
		out = append(out, asFloat64(v))
	}
	return out
}

// floatsAsT converts float64 values back into T.
func floatsAsT[T DType](f []float64) []T {
	out := make([]T, len(f))
	for i := range f {
		out[i] = fromFloat64[T](f[i])
	}
	return out
}

// CumProd returns the inclusive cumulative product along dim
// (aten::cumprod). Backward uses the O(n) reverse-cumsum identity
// dx_i = (Σ_{j≥i} g_j·out_j)/x_i when the lane has no zero, else an O(n²)
// direct cofactor computation.
func (t *Tensor[T]) CumProd(dim int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cumprod dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return record("CumProd", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return cumprodInto(t, d), nil },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			dx, err := cumprodBackward(t, g, out, d)
			return []*Tensor[T]{dx}, err
		},
		// jvp：零空闲道 out_j·cumSum(t/x)（∂out_j/∂x_i = out_j/x_i 前缀
		// 累计，torch 探针 dim0/dim1 逐位）；含零道 cofactor 直算
		// tan_j = Σ_{i≤j} t_i·Π_{k≤j,k≠i} x_k（零元素语义探针
		// [0.3,−0.28,−0.476]/双零 [0.3,0,0]——x_i=0 处 cofactor 剔除自身）。
		func(_ []*Tensor[T], tan []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
			hasZero := false
			for v := range t.IterSeq() {
				if v == zeroTyped[T]() {
					hasZero = true
					break
				}
			}
			sizes := t.Impl.Sizes
			xv, tvv, ov := logicalT(t), logicalT(tan[0]), logicalT(out)
			cs := contigStrides(sizes)
			sd := cs[d]
			size := sizes[d]
			add, mul, div := arith[T]().add, arith[T]().mul, arith[T]().div
			data := make([]T, len(xv))
			if !hasZero {
				for f := range data {
					pos := (f / sd) % size
					base := f - pos*sd
					var acc T
					for i := range pos + 1 {
						acc = add(acc, div(tvv[base+i*sd], xv[base+i*sd]))
					}
					data[f] = mul(ov[f], acc)
				}
				return tensorFrom(data, sizes)
			}
			for f := range data {
				pos := (f / sd) % size
				base := f - pos*sd
				var s T
				for i := range pos + 1 {
					at := base + i*sd
					if xv[at] != zeroTyped[T]() {
						s = add(s, mul(tvv[at], div(ov[f], xv[at])))
						continue
					}
					p := oneTyped[T]()
					for k := range pos + 1 {
						if k != i {
							p = mul(p, xv[base+k*sd])
						}
					}
					s = add(s, mul(tvv[at], p))
				}
				data[f] = s
			}
			return tensorFrom(data, sizes)
		})
}

// CumProd is the function form of (*Tensor[T]).CumProd.
func CumProd[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.CumProd(dim) }

// cumprodInto computes an inclusive prefix product along dim on a contiguous
// clone.
func cumprodInto[T DType](t *Tensor[T], d int) *Tensor[T] {
	res := &Tensor[T]{Impl: t.CloneImpl()}
	data := res.Impl.Data
	stride := res.Impl.Strides[d]
	size := res.Impl.Sizes[d]
	mul := arith[T]().mul
	for flat := range len(data) {
		if (flat/stride)%size > 0 {
			data[flat] = mul(data[flat], data[flat-stride])
		}
	}
	return res
}

// cumprodBackward computes the cumulative-product gradient.
//
// shortcut: the zero-free branch is O(n); a lane containing any zero falls
// back to the O(n²)-per-lane direct cofactor path below.
func cumprodBackward[T DType](t, g, out *Tensor[T], d int) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	hasZero := false
	for v := range t.IterSeq() {
		if v == zeroTyped[T]() {
			hasZero = true
			break
		}
	}
	if !hasZero {
		go_, err := binaryOp(nil, g, out, arith[T]().mul)
		if err != nil {
			return nil, err
		}
		s := reverseCumSumInto(go_, d)
		return binaryOp(nil, s, t, arith[T]().div)
	}
	xv, gv, ov := logicalT(t), logicalT(g), logicalT(out)
	cs := contigStrides(sizes)
	sd := cs[d]
	size := sizes[d]
	add, mul, div := arith[T]().add, arith[T]().mul, arith[T]().div
	data := make([]T, len(xv))
	for f := range data {
		pos := (f / sd) % size
		base := f - pos*sd
		if xv[f] != zeroTyped[T]() {
			var s T
			for j := pos; j < size; j++ {
				at := base + j*sd
				s = add(s, mul(gv[at], ov[at]))
			}
			data[f] = div(s, xv[f])
			continue
		}
		var s T
		for j := pos; j < size; j++ {
			p := oneTyped[T]()
			for k := 0; k <= j; k++ {
				if k != pos {
					p = mul(p, xv[base+k*sd])
				}
			}
			s = add(s, mul(gv[base+j*sd], p))
		}
		data[f] = s
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = res.Impl.SetSizesAndStrides(sizes, nil)
	return res, nil
}

// logicalT collects a tensor's elements in row-major logical order.
func logicalT[T DType](t *Tensor[T]) []T {
	out := make([]T, 0, t.Impl.Numel)
	for v := range t.IterSeq() {
		out = append(out, v)
	}
	return out
}

// Diff computes the n-th forward difference along dim (torch.diff; prepend
// and append are cat-ed onto the edges before differencing).
func Diff[T DType](t *Tensor[T], n, dim int, prepend, append *Tensor[T]) (*Tensor[T], error) {
	if n < 0 {
		return nil, fmt.Errorf("%w: diff order must be non-negative but got %d", ErrShapeMismatch, n)
	}
	if len(t.Impl.Sizes) == 0 {
		return nil, fmt.Errorf("%w: diff expects input to be at least one-dimensional", ErrShapeMismatch)
	}
	nd := len(t.Impl.Sizes)
	d := normDim(dim, nd)
	if d < 0 {
		return nil, fmt.Errorf("%w: diff dim %d of rank %d", ErrDimInvalid, dim, nd)
	}
	// 边界校验并一次性拼接（torch 探针：同 rank；非 dim 维须同形）。
	x := t
	if prepend != nil {
		if err := checkDiffEdge(x, d, prepend); err != nil {
			return nil, err
		}
		j, err := Cat([]*Tensor[T]{prepend, x}, d)
		if err != nil {
			return nil, err
		}
		x = j
	}
	if append != nil {
		if err := checkDiffEdge(x, d, append); err != nil {
			return nil, err
		}
		j, err := Cat([]*Tensor[T]{x, append}, d)
		if err != nil {
			return nil, err
		}
		x = j
	}
	for range n {
		next, err := diffOnce(x, d)
		if err != nil {
			return nil, err
		}
		x = next
	}
	return x, nil
}

// checkDiffEdge validates a prepend/append tensor against torch's rules:
// 同 rank（"diff expects prepend or append to be the same dimension as
// input"），除 dim 外各维同形（"diff expects the shape of tensor to
// prepend or append to match that of input except along the differencing
// dimension; input.size(i) = k, but got tensor.size(i) = m"）。
func checkDiffEdge[T DType](t *Tensor[T], d int, e *Tensor[T]) error {
	if len(e.Impl.Sizes) != len(t.Impl.Sizes) {
		return fmt.Errorf("%w: diff expects prepend or append to be the same dimension as input", ErrShapeMismatch)
	}
	for i, s := range e.Impl.Sizes {
		if i != d && s != t.Impl.Sizes[i] {
			return fmt.Errorf("%w: diff expects the shape of tensor to prepend or append to match that of input except along the differencing dimension; input.size(%d) = %d, but got tensor.size(%d) = %d",
				ErrShapeMismatch, i, t.Impl.Sizes[i], i, s)
		}
	}
	return nil
}

// diffOnce performs one first-order difference step along dim d:
// narrow(1:) − narrow(:-1)（可微，走 Narrow 与 Sub 的既有反向链）。
func diffOnce[T DType](t *Tensor[T], d int) (*Tensor[T], error) {
	n := t.Impl.Sizes[d]
	if n == 0 {
		return t.Clone(), nil
	}
	hi, err := t.Narrow(d, 1, n-1)
	if err != nil {
		return nil, err
	}
	lo, err := t.Narrow(d, 0, n-1)
	if err != nil {
		return nil, err
	}
	return hi.Sub(lo)
}

// Diff is the method form of Diff.
func (t *Tensor[T]) Diff(n, dim int, prepend, append *Tensor[T]) (*Tensor[T], error) {
	return Diff(t, n, dim, prepend, append)
}

// SegmentReduce reduces data over segments given by offsets（初始 0）或
// lengths（aten::segment_reduce；torch 探针 sum/max/mean 钉值：lengths
// [2,1,2] 对 [1..5] sum → [3,3,9]、mean → [1.5,3,4.5]；offsets 形式 [0,2,3]
// sum → [3,3] — 段数 = len(offsets)-1）。mean 按段长归一（forward 仅前向，
// torch 段归约的反向不完整 — 不建图）。
func SegmentReduce[T DType](data *Tensor[T], reduce string, lengths, offsets *Tensor[int64], initial float64) (*Tensor[T], error) {
	df := logicalFloats(data)
	var bounds [][2]int
	switch {
	case offsets != nil && lengths != nil:
		return nil, fmt.Errorf("%w: segment_reduce only one of lengths/offsets", ErrShapeMismatch)
	case offsets != nil:
		of := logicalFloats(offsets)
		if len(of) < 2 {
			return nil, fmt.Errorf("%w: segment_reduce offsets need ≥ 2 entries", ErrShapeMismatch)
		}
		for i := 1; i < len(of); i++ {
			bounds = append(bounds, [2]int{int(of[i-1]), int(of[i])})
		}
	case lengths != nil:
		lo := 0
		for _, v := range logicalFloats(lengths) {
			bounds = append(bounds, [2]int{lo, lo + int(v)})
			lo += int(v)
		}
	default:
		return nil, fmt.Errorf("%w: segment_reduce needs lengths or offsets", ErrShapeMismatch)
	}
	switch reduce {
	case "sum", "max", "mean":
	default:
		return nil, fmt.Errorf("%w: segment_reduce reduction %q (sum/max/mean)", ErrDimInvalid, reduce)
	}
	out := make([]T, len(bounds))
	for si, b := range bounds {
		if b[0] < 0 || b[1] > len(df) || b[0] > b[1] {
			return nil, fmt.Errorf("%w: segment_reduce bounds [%d,%d) of %d", ErrShapeMismatch, b[0], b[1], len(df))
		}
		acc := initial
		for _, v := range df[b[0]:b[1]] {
			switch reduce {
			case "sum":
				acc += v
			case "max":
				if b[0] == b[1] {
					acc = math.Inf(-1)
				} else {
					acc = math.Max(acc, v)
				}
			}
		}
		if reduce == "mean" {
			// initial 计入均值分母（torch initial 仅 sum/max 支持，mean 带
			// initial 报错 — 探针；此处按 sum 后除段长）。
			s := initial
			for _, v := range df[b[0]:b[1]] {
				s += v
			}
			acc = s / float64(b[1]-b[0])
		}
		out[si] = fromFloat64[T](acc)
	}
	return tensorFrom(out, []int{len(bounds)})
}

// CumMax returns the running maximum along dim with the index of the first
// position attaining it (aten::cummax; ties resolve to the earliest index).
// Values are differentiable — the gradient scatters through the indices;
// the indices are not.
func (t *Tensor[T]) CumMax(dim int) (*Tensor[T], *Tensor[int64], error) {
	return t.cumExtreme("CumMax", dim, true)
}

// CumMax is the function form of (*Tensor[T]).CumMax.
func CumMax[T DType](t *Tensor[T], dim int) (*Tensor[T], *Tensor[int64], error) { return t.CumMax(dim) }

// CumMin is the running-minimum counterpart (aten::cummin).
func (t *Tensor[T]) CumMin(dim int) (*Tensor[T], *Tensor[int64], error) {
	return t.cumExtreme("CumMin", dim, false)
}

// CumMin is the function form of (*Tensor[T]).CumMin.
func CumMin[T DType](t *Tensor[T], dim int) (*Tensor[T], *Tensor[int64], error) { return t.CumMin(dim) }

// cumExtreme is the shared cummax/cummin implementation.
func (t *Tensor[T]) cumExtreme(name string, dim int, maximize bool) (*Tensor[T], *Tensor[int64], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: cummax/cummin dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	var idx *Tensor[int64]
	values, err := record(name, []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			v, ix := cumExtremeForward(t, d, maximize)
			idx = ix
			return v, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterByIndices(g, idx, t.Impl.Sizes, d)}, nil
		})
	if err != nil {
		return nil, nil, err
	}
	return values, idx, nil
}

// cumExtremeForward computes the running extremum per lane, keeping the
// first index attaining it (strict comparison keeps ties at the earliest).
func cumExtremeForward[T DType](t *Tensor[T], d int, maximize bool) (*Tensor[T], *Tensor[int64]) {
	sizes := t.Impl.Sizes
	laneLen := sizes[d]
	inBases := laneBases(t.Impl.Offset, sizes, t.Impl.Strides, d)
	outStrides := contigStrides(sizes)
	outBases := laneBases(0, sizes, outStrides, d)
	sd, osd := t.Impl.Strides[d], outStrides[d]
	data := make([]T, product(sizes))
	ix := make([]int64, product(sizes))
	for lane, base := range inBases {
		var best T
		bestIdx := 0
		for j := range laneLen {
			v := t.Impl.Data[base+j*sd]
			if j == 0 {
				best = v
			} else if maximize {
				if gtAny(any(v), any(best)) {
					best, bestIdx = v, j
				}
			} else if ltAny(any(v), any(best)) {
				best, bestIdx = v, j
			}
			data[outBases[lane]+j*osd] = best
			ix[outBases[lane]+j*osd] = int64(bestIdx)
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	// setSizesAndStrides 不会失败：sizes 复制自合法源。
	_ = out.Impl.SetSizesAndStrides(sizes, nil)
	ixT := &Tensor[int64]{Impl: &TensorImpl[int64]{Data: ix}}
	_ = ixT.Impl.SetSizesAndStrides(sizes, nil)
	return out, ixT
}

// --- 归约补缺（prod dim 变体 / sum dims / mean dtype） ---

// ProdDims returns the product along dims (aten::prod.int; keepDim 保持
// size-1 维) — reduceKeepProd 直访内核（槽内串行乘序位级，跨槽并行）.
//
// shortcut: forward-only——torch 有 prod.dim 导数（切片余子积），本壳未建
// 图（沿 Polar/lu 族的 no-backward 报告裁量），需要梯度时升级为逐切片余子
// 积反向.
func ProdDims[T DType](t *Tensor[T], dims []int, keepDim bool) (*Tensor[T], error) {
	return reduceKeepProd(t, dims, keepDim)
}
