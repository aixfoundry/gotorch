package gotorch

import (
	"fmt"
	"math"
	"slices"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// Cat concatenates tensors along dim (aten::cat). All inputs must share rank
// and every size except dim. Backward slices the gradient back per input.
func Cat[T DType](tensors []*Tensor[T], dim int) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: cat of empty tensor list", ErrShapeMismatch)
	}
	rank := len(tensors[0].Impl.Sizes)
	d := normDim(dim, rank)
	if d < 0 {
		return nil, fmt.Errorf("%w: cat dim %d of rank %d", ErrDimInvalid, dim, rank)
	}
	outSizes := append([]int(nil), tensors[0].Impl.Sizes...)
	outSizes[d] = 0
	for _, t := range tensors {
		if len(t.Impl.Sizes) != rank {
			return nil, fmt.Errorf("%w: cat rank %d vs %d", ErrShapeMismatch, len(t.Impl.Sizes), rank)
		}
		for i := range rank {
			if i != d && t.Impl.Sizes[i] != outSizes[i] {
				return nil, fmt.Errorf("%w: cat sizes %v vs %v on dim %d", ErrShapeMismatch, t.Impl.Sizes, outSizes, i)
			}
		}
		outSizes[d] += t.Impl.Sizes[d]
	}
	return record("Cat", tensors,
		func() (*Tensor[T], error) {
			var out *Tensor[T]
			if slices.ContainsFunc(tensors, func(t *Tensor[T]) bool { return t.Impl.Dev != nil }) {
				// 驻留输入保持输出驻留（层间序列拼接等）；分段经
				// copyRegion 宿主中转回写。驻留仅 f32（gpu 包提供）
				if GPUHook == nil || GPUHook.ZerosResident == nil {
					return nil, fmt.Errorf("gotorch: resident Cat requires the gotorch/gpu package")
				}
				outF, err := GPUHook.ZerosResident(outSizes)
				if err != nil {
					return nil, err
				}
				o, ok := any(outF).(*Tensor[T])
				if !ok {
					return nil, fmt.Errorf("gotorch: resident Cat only supported for float32")
				}
				out = o
			} else {
				o, err := Zeros[T](outSizes...)
				if err != nil {
					return nil, err
				}
				out = o
			}
			off := 0
			for _, t := range tensors {
				copyRegion(out, t, d, off)
				off += t.Impl.Sizes[d]
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			grads := make([]*Tensor[T], len(tensors))
			off := 0
			for i, t := range tensors {
				grads[i] = sliceCopy(g, d, off, t.Impl.Sizes[d])
				off += t.Impl.Sizes[d]
			}
			return grads, nil
		},
		// jvp：切线逐段 Cat（常数段零；探针 cat/cat_const）。
		func(_, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			tan, err := Zeros[T](o.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			off := 0
			for i, tt := range tans {
				if tt != nil {
					copyRegion(tan, tt, d, off)
				}
				off += tensors[i].Impl.Sizes[d]
			}
			return tan, nil
		})
}

// Stack concatenates tensors along a new dim (aten::stack); implemented as
// Unsqueeze followed by Cat so backward is the existing squeeze-and-slice.
func Stack[T DType](tensors []*Tensor[T], dim int) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: stack of empty tensor list", ErrShapeMismatch)
	}
	rank := len(tensors[0].Impl.Sizes)
	d := dim
	if d < 0 {
		d += rank + 1
	}
	if d < 0 || d > rank {
		return nil, fmt.Errorf("%w: stack dim %d of rank %d", ErrDimInvalid, dim, rank)
	}
	uns := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		if len(t.Impl.Sizes) != rank {
			return nil, fmt.Errorf("%w: stack rank %d vs %d", ErrShapeMismatch, len(t.Impl.Sizes), rank)
		}
		u, err := t.Unsqueeze(d)
		if err != nil {
			return nil, err
		}
		uns[i] = u
	}
	return Cat(uns, d)
}

// Flatten merges dims startDim..endDim into one (aten::flatten.using_ints).
// Backward is handled by the underlying Reshape.
func (t *Tensor[T]) Flatten(startDim, endDim int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	s, e := normDim(startDim, n), normDim(endDim, n)
	if s < 0 || e < 0 || s > e {
		return nil, fmt.Errorf("%w: flatten dims %d..%d of rank %d", ErrDimInvalid, startDim, endDim, n)
	}
	sizes := append([]int(nil), t.Impl.Sizes[:s]...)
	sizes = append(sizes, product(t.Impl.Sizes[s:e+1]))
	sizes = append(sizes, t.Impl.Sizes[e+1:]...)
	return t.Reshape(sizes...)
}

// Flatten is the function form of (*Tensor[T]).Flatten.
func Flatten[T DType](t *Tensor[T], startDim, endDim int) (*Tensor[T], error) {
	return t.Flatten(startDim, endDim)
}

// Permute reorders dims as a zero-copy view (aten::permute). Backward applies
// the inverse permutation to the gradient.
func (t *Tensor[T]) Permute(dims ...int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	if len(dims) != n {
		return nil, fmt.Errorf("%w: permute %d dims for rank %d", ErrDimInvalid, len(dims), n)
	}
	perm := make([]int, n)
	seen := make([]bool, n)
	for i, d := range dims {
		j := normDim(d, n)
		if j < 0 || seen[j] {
			return nil, fmt.Errorf("%w: permute dims %v", ErrDimInvalid, dims)
		}
		seen[j] = true
		perm[i] = j
	}
	if tracingMode {
		TraceAttrs("perm", append([]int{}, perm...))
	}
	return record("Permute", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return permuteView(t, perm), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			inv := make([]int, n)
			for i, p := range perm {
				inv[p] = i
			}
			return []*Tensor[T]{permuteView(g, inv)}, nil
		},
		// jvp：切线同 permute（Transpose 闭包先例）。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Permute(dims...)
		})
}

// Permute is the function form of (*Tensor[T]).Permute.
func Permute[T DType](t *Tensor[T], dims ...int) (*Tensor[T], error) { return t.Permute(dims...) }

// permuteView builds the view with sizes/strides reordered by perm.
func permuteView[T DType](t *Tensor[T], perm []int) *Tensor[T] {
	n := len(perm)
	sizes := make([]int, n)
	strides := make([]int, n)
	for i, p := range perm {
		sizes[i] = t.Impl.Sizes[p]
		strides[i] = t.Impl.Strides[p]
	}
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
	_ = res.SetSizesAndStrides(sizes, strides)
	return &Tensor[T]{Impl: res}
}

// Narrow returns a view of length elements starting at start along dim
// (aten::narrow). A negative start counts from the end. Backward scatters the
// gradient into a zero tensor at the same range.
func (t *Tensor[T]) Narrow(dim, start, length int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: narrow dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	st := start
	if st < 0 {
		st += t.Impl.Sizes[d]
	}
	if st < 0 || length < 0 || st+length > t.Impl.Sizes[d] {
		return nil, fmt.Errorf("%w: narrow [%d:%d] of size %d", ErrShapeMismatch, start, start+length, t.Impl.Sizes[d])
	}
	src := t.Impl.Sizes
	TraceAttrs("dim", int64(d), "start", int64(st), "len", int64(length))
	return record("Narrow", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return narrowView(t, d, st, length), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 驻留 g/源保持梯度驻留（Cat 正向同款：驻留 Zeros +
			// copyRegion D2D 段拷）；宿主路径逐位不变。
			var out *Tensor[T]
			if g.Impl.Dev != nil || t.Impl.Dev != nil {
				if GPUHook == nil || GPUHook.ZerosResident == nil {
					return nil, fmt.Errorf("gotorch: resident Narrow backward requires the gotorch/gpu package")
				}
				zf, err := GPUHook.ZerosResident(src)
				if err != nil {
					return nil, err
				}
				o, ok := any(zf).(*Tensor[T])
				if !ok {
					return nil, fmt.Errorf("gotorch: resident Narrow backward only supported for float32")
				}
				out = o
			} else {
				var err error
				if out, err = Zeros[T](src...); err != nil {
					return nil, err
				}
			}
			copyRegion(out, g, d, st)
			return []*Tensor[T]{out}, nil
		},
		// jvp：切线同 narrow 视图（Split/Chunk 经此组合免费）。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Narrow(d, st, length)
		})
}

// Narrow is the function form of (*Tensor[T]).Narrow.
func Narrow[T DType](t *Tensor[T], dim, start, length int) (*Tensor[T], error) {
	return t.Narrow(dim, start, length)
}

// narrowView builds a strided view of a dim range sharing storage.
func narrowView[T DType](t *Tensor[T], dim, start, length int) *Tensor[T] {
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset + start*t.Impl.Strides[dim]}
	sizes := append([]int(nil), t.Impl.Sizes...)
	sizes[dim] = length
	_ = res.SetSizesAndStrides(sizes, append([]int(nil), t.Impl.Strides...))
	return &Tensor[T]{Impl: res}
}

// sliceCopy returns a contiguous copy of a dim range of t (used by backward,
// so it must not record a graph node).
func sliceCopy[T DType](t *Tensor[T], dim, start, length int) *Tensor[T] {
	return &Tensor[T]{Impl: narrowView(t, dim, start, length).CloneImpl()}
}

// copyRegion writes src into the given dim range of contiguous dst; every
// other dim must already align.
func copyRegion[T DType](dst, src *Tensor[T], dim, start int) {
	if src.Impl.Dev != nil || dst.Impl.Dev != nil {
		// 驻留参与：双驻留连续时按段直拷（D2D，捕获窗内为图 memcpy
		// 节点；逐算子路径同样免宿主中转往返）；否则宿主中转后整缓冲
		// 写回（Cat/narrow 反向组合的旧驻留路径）
		if !dst.Impl.Contig || dst.Impl.Offset != 0 {
			panic("copyRegion: resident dst must be full contiguous")
		}
		if src.Impl.Dev != nil && dst.Impl.Dev != nil && src.Impl.Contig {
			if err := copyRegionD2D(dst, src, dim, start); err != nil {
				panic(err)
			}
			return
		}
		sh, dh := src, dst
		if src.Impl.Dev != nil {
			sh = &Tensor[T]{Impl: fetchHostImpl[T](src.Impl)}
		}
		if dst.Impl.Dev != nil {
			dh = &Tensor[T]{Impl: fetchHostImpl[T](dst.Impl)}
		}
		copyRegion(dh, sh, dim, start) // 签名 (dst, src)：宿主镜像按原序传递
		if dst.Impl.Dev != nil {
			if err := dst.Impl.Dev.Write(igpu.F32Bytes(any(dh.Impl.Data).([]float32))); err != nil {
				panic(err)
			}
		}
		return
	}
	n := len(src.Impl.Sizes)
	idx := make([]int, n)
	for v := range src.IterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			d := idx[i]
			if i == dim {
				d += start
			}
			off += d * mul
			mul *= dst.Impl.Sizes[i]
		}
		dst.Impl.Data[off] = v
		for i := n - 1; i >= 0; i-- {
			idx[i]++
			if idx[i] < src.Impl.Sizes[i] {
				break
			}
			idx[i] = 0
		}
	}
}

// copyRegionD2D 双驻留连续拷贝的设备路径：dim 前各维是相互独立的外层
// 索引 q∈[0,preD)，每段映射为 dst 上一段连续区间（长度 len·inner，
// dst 段基 = q·dstD·inner + start·inner）——preD 次 D2D，无宿主中转。
func copyRegionD2D[T DType](dst, src *Tensor[T], dim, start int) error {
	st := src.Impl.Sizes
	r := len(st)
	inner := 1
	for k := dim + 1; k < r; k++ {
		inner *= st[k]
	}
	preD := 1
	for k := range dim {
		preD *= st[k]
	}
	runLen := uint64(src.Impl.Numel) / uint64(preD) // = len·inner
	dstD := dst.Impl.Sizes[dim]
	dstBase := dst.Impl.Dev.Ptr() + igpu.DevicePtr(dst.Impl.Offset*4)
	srcBase := src.Impl.Dev.Ptr() + igpu.DevicePtr(src.Impl.Offset*4)
	for q := range preD {
		dstOff := igpu.DevicePtr(uint64(q*dstD+start) * uint64(inner) * 4)
		srcOff := igpu.DevicePtr(uint64(q) * runLen * 4)
		if err := igpu.D2D(dstBase+dstOff, srcBase+srcOff, runLen*4); err != nil {
			return fmt.Errorf("copyRegionD2D dim=%d start=%d preD=%d dstD=%d inner=%d runLen=%d dst=%v src=%v: %w",
				dim, start, preD, dstD, inner, runLen, dst.Impl.Sizes, src.Impl.Sizes, err)
		}
	}
	return nil
}

// Split splits t along dim into contiguous chunks with the given sizes
// (aten::split.sizes). The sizes must sum to the selected dim's size.
func (t *Tensor[T]) Split(sizes []int, dim int) ([]*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: split dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	sum := 0
	for _, s := range sizes {
		if s < 0 {
			return nil, fmt.Errorf("%w: split negative size %d", ErrShapeMismatch, s)
		}
		sum += s
	}
	if sum != t.Impl.Sizes[d] {
		return nil, fmt.Errorf("%w: split sizes %v sum %d != %d", ErrShapeMismatch, sizes, sum, t.Impl.Sizes[d])
	}
	out := make([]*Tensor[T], len(sizes))
	off := 0
	for i, s := range sizes {
		part, err := t.Narrow(d, off, s)
		if err != nil {
			return nil, err
		}
		out[i] = part
		off += s
	}
	return out, nil
}

// Split is the function form of (*Tensor[T]).Split.
func Split[T DType](t *Tensor[T], sizes []int, dim int) ([]*Tensor[T], error) {
	return t.Split(sizes, dim)
}

// Repeat tiles t by the per-dim repeat counts (aten::repeat). Fewer repeats
// than dims is an error; extra leading repeats treat those dims as size 1.
// Backward sums the repeated blocks back onto the source shape.
func (t *Tensor[T]) Repeat(repeats ...int) (*Tensor[T], error) {
	rank := len(t.Impl.Sizes)
	r := len(repeats)
	if r < rank {
		return nil, fmt.Errorf("%w: repeat %d dims for rank %d", ErrShapeMismatch, r, rank)
	}
	inSizes := make([]int, r)
	for i := range r {
		if j := i - (r - rank); j >= 0 {
			inSizes[i] = t.Impl.Sizes[j]
		} else {
			inSizes[i] = 1
		}
	}
	outSizes := make([]int, r)
	for i := range r {
		if repeats[i] < 0 {
			return nil, fmt.Errorf("%w: repeat negative %d", ErrShapeMismatch, repeats[i])
		}
		outSizes[i] = inSizes[i] * repeats[i]
	}
	return record("Repeat", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return repeatCopy(t, outSizes), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gb, err := repeatBackward(g, t.Impl.Sizes, repeats, r-rank)
			return []*Tensor[T]{gb}, err
		},
		// jvp：切线同 Repeat。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Repeat(repeats...)
		})
}

// Repeat is the function form of (*Tensor[T]).Repeat.
func Repeat[T DType](t *Tensor[T], repeats ...int) (*Tensor[T], error) { return t.Repeat(repeats...) }

// repeatCopy builds the tiled contiguous output.
func repeatCopy[T DType](t *Tensor[T], outSizes []int) *Tensor[T] {
	r := len(outSizes)
	rank := len(t.Impl.Sizes)
	data := make([]T, product(outSizes))
	idx := make([]int, r)
	for flat := range data {
		off := t.Impl.Offset
		for i := r - 1; i >= 0; i-- {
			if j := i - (r - rank); j >= 0 {
				off += (idx[i] % t.Impl.Sizes[j]) * t.Impl.Strides[j]
			}
		}
		data[flat] = t.Impl.Data[off]
		for i := r - 1; i >= 0; i-- {
			idx[i]++
			if idx[i] < outSizes[i] {
				break
			}
			idx[i] = 0
		}
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = res.Impl.SetSizesAndStrides(outSizes, nil)
	return res
}

// repeatBackward sums g's repeated blocks back to the source (last rank
// dims), ignoring the virtual leading repeat dims.
func repeatBackward[T DType](g *Tensor[T], sizes, repeats []int, lead int) (*Tensor[T], error) {
	r := len(repeats)
	out, err := Zeros[T](sizes...)
	if err != nil {
		return nil, err
	}
	idx := make([]int, r)
	for v := range g.IterSeq() {
		off := 0
		mul := 1
		for i := r - 1; i >= lead; i-- {
			j := i - lead
			off += (idx[i] % sizes[j]) * mul
			mul *= sizes[j]
		}
		out.Impl.Data[off] = arith[T]().add(out.Impl.Data[off], v)
		for i := r - 1; i >= 0; i-- {
			idx[i]++
			if idx[i] < g.Impl.Sizes[i] {
				break
			}
			idx[i] = 0
		}
	}
	return out, nil
}

// Flip reverses the order along each dim (aten::flip). Backward is the same
// flip applied to the gradient.
func (t *Tensor[T]) Flip(dims ...int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	flip := make([]bool, n)
	for _, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: flip dim %d of rank %d", ErrDimInvalid, d, n)
		}
		flip[j] = true
	}
	return record("Flip", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return flipCopy(t, flip), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{flipCopy(g, flip)}, nil
		},
		// jvp：切线同 Flip（自逆）。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Flip(dims...)
		})
}

// Flip is the function form of (*Tensor[T]).Flip.
func Flip[T DType](t *Tensor[T], dims ...int) (*Tensor[T], error) { return t.Flip(dims...) }

// flipCopy builds a contiguous flipped copy.
func flipCopy[T DType](t *Tensor[T], flip []bool) *Tensor[T] {
	n := len(t.Impl.Sizes)
	data := make([]T, t.Impl.Numel)
	idx := make([]int, n)
	for v := range t.IterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			d := idx[i]
			if flip[i] {
				d = t.Impl.Sizes[i] - 1 - d
			}
			off += d * mul
			mul *= t.Impl.Sizes[i]
		}
		data[off] = v
		for i := n - 1; i >= 0; i-- {
			idx[i]++
			if idx[i] < t.Impl.Sizes[i] {
				break
			}
			idx[i] = 0
		}
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = res.Impl.SetSizesAndStrides(t.Impl.Sizes, nil)
	return res
}

// Roll shifts elements along dims cyclically (aten::roll). With no dims it
// rolls the flattened tensor by shifts[0]. Backward rolls by -shifts.
func (t *Tensor[T]) Roll(shifts, dims []int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	if len(dims) == 0 {
		if len(shifts) > 1 {
			return nil, fmt.Errorf("%w: roll flat needs one shift", ErrShapeMismatch)
		}
		shift := 0
		if len(shifts) == 1 {
			shift = shifts[0]
		}
		return record("Roll", []*Tensor[T]{t},
			func() (*Tensor[T], error) { return rollFlatCopy(t, shift), nil },
			func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
				return []*Tensor[T]{rollFlatCopy(g, -shift)}, nil
			},
			// jvp：切线同 Roll（反向 shift，自逆）。
			func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
				return tans[0].Roll(shifts, nil)
			})
	}
	if len(shifts) != len(dims) {
		return nil, fmt.Errorf("%w: roll %d shifts for %d dims", ErrShapeMismatch, len(shifts), len(dims))
	}
	per := make([]int, n)
	for i, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: roll dim %d of rank %d", ErrDimInvalid, d, n)
		}
		if t.Impl.Sizes[j] > 0 {
			per[j] += shifts[i] % t.Impl.Sizes[j]
		}
	}
	return record("Roll", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return rollDimsCopy(t, per), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			neg := make([]int, n)
			for i := range per {
				neg[i] = -per[i]
			}
			return []*Tensor[T]{rollDimsCopy(g, neg)}, nil
		},
		// jvp：切线同 Roll（反向 shift，自逆）。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Roll(shifts, dims)
		})
}

// Roll is the function form of (*Tensor[T]).Roll.
func Roll[T DType](t *Tensor[T], shifts, dims []int) (*Tensor[T], error) { return t.Roll(shifts, dims) }

// rollFlatCopy rolls the logical flattened order by shift.
func rollFlatCopy[T DType](t *Tensor[T], shift int) *Tensor[T] {
	n := t.Impl.Numel
	data := make([]T, n)
	if n == 0 {
		return contigLike(t, data)
	}
	shift = ((shift % n) + n) % n
	i := 0
	for v := range t.IterSeq() {
		data[(i+shift)%n] = v
		i++
	}
	return contigLike(t, data)
}

// rollDimsCopy rolls each dim by its (already reduced) shift.
func rollDimsCopy[T DType](t *Tensor[T], per []int) *Tensor[T] {
	n := len(t.Impl.Sizes)
	data := make([]T, t.Impl.Numel)
	idx := make([]int, n)
	for v := range t.IterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			s := t.Impl.Sizes[i]
			d := idx[i]
			if s > 0 {
				d = ((d+per[i])%s + s) % s
			}
			off += d * mul
			mul *= s
		}
		data[off] = v
		for i := n - 1; i >= 0; i-- {
			idx[i]++
			if idx[i] < t.Impl.Sizes[i] {
				break
			}
			idx[i] = 0
		}
	}
	return contigLike(t, data)
}

// contigLike wraps data with t's sizes.
func ContigLike[T DType](t *Tensor[T], data []T) *Tensor[T] {
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = res.Impl.SetSizesAndStrides(t.Impl.Sizes, nil)
	return res
}

// Batch-10 splitting ops: both are Narrow views along dim, so the gradient
// comes free from the existing Narrow backward.

// Chunk splits t along dim into n chunks of (near-)equal size, with the
// remainder distributed to the first chunks (torch.chunk: size = ceil(D/n),
// last chunk may be smaller; empty chunks are dropped).
func (t *Tensor[T]) Chunk(n, dim int) ([]*Tensor[T], error) {
	if n <= 0 {
		return nil, fmt.Errorf("%w: chunk n %d", ErrDimInvalid, n)
	}
	d := normDim(dim, len(t.Impl.Sizes))
	if d < 0 {
		return nil, fmt.Errorf("%w: chunk dim %d of rank %d", ErrDimInvalid, dim, len(t.Impl.Sizes))
	}
	size := t.Impl.Sizes[d]
	chunkLen := (size + n - 1) / n
	if chunkLen == 0 {
		return nil, fmt.Errorf("%w: chunk n %d exceeds dim size %d", ErrShapeMismatch, n, size)
	}
	var out []*Tensor[T]
	for start := 0; start < size; start += chunkLen {
		c, err := t.Narrow(d, start, min(chunkLen, size-start))
		if err != nil {
			return nil, err
		}
		out = append(out, c)
	}
	return out, nil
}

// Chunk is the function form of (*Tensor[T]).Chunk.
func Chunk[T DType](t *Tensor[T], n, dim int) ([]*Tensor[T], error) { return t.Chunk(n, dim) }

// TensorSplit splits t along dim into sections, the first size%n sections
// getting one extra element (torch.tensor_split, unlike chunk there are
// always exactly `sections` parts).
func (t *Tensor[T]) TensorSplit(sections, dim int) ([]*Tensor[T], error) {
	if sections <= 0 {
		return nil, fmt.Errorf("%w: tensor_split sections %d", ErrDimInvalid, sections)
	}
	d := normDim(dim, len(t.Impl.Sizes))
	if d < 0 {
		return nil, fmt.Errorf("%w: tensor_split dim %d of rank %d", ErrDimInvalid, dim, len(t.Impl.Sizes))
	}
	size := t.Impl.Sizes[d]
	if sections > size {
		return nil, fmt.Errorf("%w: tensor_split sections %d exceeds dim size %d", ErrShapeMismatch, sections, size)
	}
	out := make([]*Tensor[T], 0, sections)
	start := 0
	for s := range sections {
		l := size / sections
		if s < size%sections {
			l++
		}
		part, err := t.Narrow(d, start, l)
		if err != nil {
			return nil, err
		}
		out = append(out, part)
		start += l
	}
	return out, nil
}

// TensorSplit is the function form of (*Tensor[T]).TensorSplit.
func TensorSplit[T DType](t *Tensor[T], sections, dim int) ([]*Tensor[T], error) {
	return t.TensorSplit(sections, dim)
}

// Batch-10 creation ops: no gradient (leaf constructors like Arange).

// Linspace returns steps evenly spaced values from start to stop inclusive
// (aten::linspace); steps==1 yields exactly [start]. steps 0 or negative is
// an error (torch requires steps > 0).
func Linspace[T Float](start, stop float64, steps int) (*Tensor[T], error) {
	if steps <= 0 {
		return nil, fmt.Errorf("%w: linspace steps %d", ErrShapeMismatch, steps)
	}
	data := make([]T, steps)
	for i := range data {
		var v float64
		if steps == 1 {
			v = start
		} else {
			v = start + (stop-start)*float64(i)/float64(steps-1)
		}
		data[i] = fromFloat64[T](v)
	}
	return tensorFrom(data, []int{steps})
}

// Logspace returns base raised to Linspace(start, stop, steps) elementwise
// (aten::logspace); torch defaults base=10, so it is explicit here. base must
// be positive.
func Logspace[T Float](start, stop float64, steps int, base float64) (*Tensor[T], error) {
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
	return tensorFrom(data, []int{steps})
}

// FlattenDenseTensors concatenates tensors' flattened contents in order
// (aten::_flatten_dense_tensors；DDP bucket 语义 — cat+view 薄壳)。
func FlattenDenseTensors[T DType](tensors []*Tensor[T]) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: flatten_dense_tensors needs non-empty list", ErrShapeMismatch)
	}
	flats := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		f, err := t.Reshape(t.Impl.Numel)
		if err != nil {
			return nil, err
		}
		flats[i] = f
	}
	return Cat(flats, 0)
}

// UnflattenDenseTensors splits a flat tensor back into the given shapes
// (aten::_unflatten_dense_tensors；数值按 numel 顺序切块)。
func UnflattenDenseTensors[T DType](flat *Tensor[T], tensors []*Tensor[T]) ([]*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: unflatten_dense_tensors needs non-empty list", ErrShapeMismatch)
	}
	out := make([]*Tensor[T], len(tensors))
	off := 0
	for i, t := range tensors {
		n := t.Impl.Numel
		if off+n > flat.Impl.Numel {
			return nil, fmt.Errorf("%w: unflatten_dense_tensors flat numel %d < needed %d", ErrShapeMismatch, flat.Impl.Numel, off+n)
		}
		chunk, err := flat.Narrow(0, off, n)
		if err != nil {
			return nil, err
		}
		out[i], err = chunk.Reshape(t.Impl.Sizes...)
		if err != nil {
			return nil, err
		}
		off += n
	}
	return out, nil
}

// contigLike is the package-internal spelling of ContigLike (extension
// packages call the exported form); thin shell keeps in-package call sites
// unchanged.
func contigLike[T DType](t *Tensor[T], data []T) *Tensor[T] { return ContigLike(t, data) }
