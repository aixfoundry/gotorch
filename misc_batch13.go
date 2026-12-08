package gotorch

import (
	"fmt"
)

// misc_batch13：杂项算子第 13 批 —— LogCumSumExp、TakeAlongDim、
// CountNonzero。Erfinv/IndexFill（含 MaskedFill 广播升级）见 special_extra.go。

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
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: logcumsumexp dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return record("LogCumSumExp", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return logCumSumExpForward(t, d), nil },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			sizes := t.impl.sizes
			inBases := laneBases(t.impl.offset, sizes, t.impl.strides, d)
			outBases := laneBases(out.impl.offset, sizes, out.impl.strides, d)
			gBases := laneBases(g.impl.offset, sizes, g.impl.strides, d)
			sd, osd, gsd := t.impl.strides[d], out.impl.strides[d], g.impl.strides[d]
			laneLen := sizes[d]
			add, mul, exp := arith[T]().add, arith[T]().mul, fnExp[T]
			gd := make([]T, t.impl.numel)
			for lane := range inBases {
				for i := range laneLen {
					ti := asFloat64(t.impl.data[inBases[lane]+i*sd])
					acc := zeroTyped[T]()
					for k := i; k < laneLen; k++ {
						w := exp(fromFloat64[T](ti - asFloat64(out.impl.data[outBases[lane]+k*osd])))
						acc = add(acc, mul(g.impl.data[gBases[lane]+k*gsd], w))
					}
					gd[inBases[lane]+i*sd] = acc
				}
			}
			return []*Tensor[T]{contigLike(t, gd)}, nil
		})
}

// logCumSumExpForward walks each lane in the stable log-domain recurrence
// described on LogCumSumExp.
func logCumSumExpForward[T DType](t *Tensor[T], d int) *Tensor[T] {
	sizes := t.impl.sizes
	inBases := laneBases(t.impl.offset, sizes, t.impl.strides, d)
	oStrides := contigStrides(sizes)
	outBases := laneBases(0, sizes, oStrides, d)
	sd, osd := t.impl.strides[d], oStrides[d]
	laneLen := sizes[d]
	add, sub := arith[T]().add, arith[T]().sub
	ln, exp := fnLog[T], fnExp[T]
	data := make([]T, product(sizes))
	for lane, base := range inBases {
		var acc, m T
		for j := range laneLen {
			v := t.impl.data[base+j*sd]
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
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	// setSizesAndStrides 不会失败：sizes 复制自合法源。
	_ = res.impl.setSizesAndStrides(sizes, nil)
	return res
}

// TakeAlongDim gathers x along dim at index (aten::take_along_dim). index
// is int64 with x's rank; the d-th dim sizes freely, every other dim is x's
// size or 1 (broadcast, torch semantics). Backward scatter-adds g at the indexed
// positions along d (duplicates accumulate, matching the aten gather
// convention; index is non-differentiable).
func TakeAlongDim[T DType](x *Tensor[T], index *Tensor[int64], dim int) (*Tensor[T], error) {
	n := len(x.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: take_along_dim dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.impl.sizes) != n {
		return nil, fmt.Errorf("%w: take_along_dim index rank %d for x rank %d", ErrShapeMismatch, len(index.impl.sizes), n)
	}
	for i := range n {
		if i != d && index.impl.sizes[i] != x.impl.sizes[i] && index.impl.sizes[i] != 1 {
			return nil, fmt.Errorf("%w: take_along_dim index dim %d size %d (want %d or 1)", ErrShapeMismatch, i, index.impl.sizes[i], x.impl.sizes[i])
		}
	}
	size := x.impl.sizes[d]
	iv := indexInts(index)
	for _, v := range iv {
		if v < 0 || int(v) >= size {
			return nil, fmt.Errorf("%w: take_along_dim index %d out of range %d", ErrDimInvalid, v, size)
		}
	}
	// 输出形状 = 广播(index, x)：非 d 维扩到 x 的大小，d 维取 index 的
	// 大小（torch take_along_dim 的 expand_as 语义）。
	idxSizes := append([]int(nil), x.impl.sizes...)
	idxSizes[d] = index.impl.sizes[d]
	return record("TakeAlongDim", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			// x 的非 d 维 size-1 时按 stride-0 读取（广播）；d 维恢复 x 的
			// 步长。index 先广播到输出形状（expand_as 语义）再按坐标读取：
			// 输出坐标 ix 处的 index 值 = index 存储在 iStrides 寻址下的
			// 值（size-1 广播维 stride 0，自然重复）。
			xImpl := broadcastImpls(idxSizes, x)
			xImpl.strides[d] = x.impl.strides[d]
			iStrides := mapStrides(idxSizes, index.impl.sizes, index.impl.strides)
			data := make([]T, product(idxSizes))
			ix := make([]int, n)
			for flat := range data {
				ioff := 0
				for i := range n {
					ioff += ix[i] * iStrides[i]
				}
				di := int(index.impl.data[index.impl.offset+ioff])
				off := 0
				for i := range n {
					if i == d {
						off += di * xImpl.strides[i]
					} else {
						off += ix[i] * xImpl.strides[i]
					}
				}
				data[flat] = xImpl.data[off]
				increment(ix, idxSizes)
			}
			res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
			_ = res.impl.setSizesAndStrides(idxSizes, nil)
			return res, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{gatherAtDim(g, d, iv, x.impl.sizes, n)}, nil
		})
}

// CountNonzero counts non-zero elements over dims (aten::count_nonzero and
// .dim_IntList); empty/omitted dims reduce everything to a 0-dim tensor.
// The int64 result carries no gradient (aten marks count_nonzero
// non-differentiable; there is no float backward to record).
func CountNonzero[T DType](t *Tensor[T], dims ...int) (*Tensor[int64], error) {
	n := len(t.impl.sizes)
	drop, err := reduceMask(t.impl.sizes, dims)
	if err != nil {
		return nil, err
	}
	outSizes := make([]int, 0, n)
	for i := range n {
		if !drop[i] {
			outSizes = append(outSizes, t.impl.sizes[i])
		}
	}
	// product(outSizes) ≥ 1：空 outSizes 时 make 仍给 1 个标量槽位，
	// idx[outIndex] 只落在 data[0]。
	data := make([]int64, max(product(outSizes), 1))
	idx := make([]int, n)
	var zero T
	for v := range t.iterSeq() {
		if gtAny(any(v), any(zero)) || gtAny(any(zero), any(v)) {
			data[outIndex(idx, t.impl.sizes, drop)]++
		}
		increment(idx, t.impl.sizes)
	}
	res := &Tensor[int64]{impl: &tensorImpl[int64]{data: data}}
	_ = res.impl.setSizesAndStrides(outSizes, nil)
	return res, nil
}
