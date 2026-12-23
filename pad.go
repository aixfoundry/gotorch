package gotorch

import "fmt"

// ConstantPadNd pads (or crops, negative amounts) x with value on every
// dimension (aten::constant_pad_nd). pad holds 2·dims amounts applied
// right-to-left starting at the last dim (pad[0],pad[1] pad the last dim
// before/after, pad[2],pad[3] the next-to-last, …); missing leading pairs
// mean no padding, matching the aten contract. Backward crops the gradient
// back to the input region (the crop is a gather, so dropped bands
// contribute nothing).
func ConstantPadNd[T DType](x *Tensor[T], pad []int, value T) (*Tensor[T], error) {
	rank := len(x.Impl.Sizes)
	if rank == 0 || len(pad) == 0 || len(pad) > 2*rank || len(pad)%2 != 0 {
		return nil, fmt.Errorf("%w: constant_pad_nd pad %v for rank %d", ErrShapeMismatch, pad, rank)
	}
	before := make([]int, rank)
	outSizes := append([]int(nil), x.Impl.Sizes...)
	// pad pairs index the last len(pad)/2 dims
	for k := range len(pad) / 2 {
		d := rank - 1 - k
		b, a := pad[2*k], pad[2*k+1]
		size := x.Impl.Sizes[d]
		if size+b+a <= 0 {
			return nil, fmt.Errorf("%w: constant_pad_nd pad %v empties dim %d (size %d)", ErrShapeMismatch, pad, d, size)
		}
		before[d] = b
		outSizes[d] = size + b + a
	}
	src := append([]int(nil), x.Impl.Sizes...)
	return record("ConstantPadNd", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			if x.Impl.Dev != nil {
				// no GPU kernel yet: host round trip（同 upsample 约定，见
				// gpu/dispatch.go 头注释）；输出保持驻留
				if xf, ok := any(x).(*Tensor[float32]); ok && GPUHook != nil &&
					GPUHook.FetchToHost != nil && GPUHook.ResidentFromHost != nil {
					hf, err := GPUHook.FetchToHost(xf)
					if err != nil {
						return nil, err
					}
					up, err := ConstantPadNd[float32](hf, pad, fromFloat64[float32](asFloat64(value)))
					if err != nil {
						return nil, err
					}
					rf, err := GPUHook.ResidentFromHost(up)
					if err != nil {
						return nil, err
					}
					ro, ok2 := any(rf).(*Tensor[T])
					if !ok2 {
						return nil, fmt.Errorf("gotorch: pad round trip is f32-only")
					}
					return ro, nil
				}
			}
			return padForward(x, before, outSizes, value)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 驻留 g：Fetch 回宿主计算，x 驻留时 gx 回传设备
			if g.Impl.Dev != nil {
				gf, ok := any(g).(*Tensor[float32])
				if !ok || GPUHook == nil || GPUHook.FetchToHost == nil {
					return nil, fmt.Errorf("gotorch: pad backward on resident grad needs f32 + FetchToHost hook")
				}
				hg, err := GPUHook.FetchToHost(gf)
				if err != nil {
					return nil, err
				}
				dx32 := padBackward(hg, src, before, outSizes)
				if x.Impl.Dev == nil {
					return []*Tensor[T]{any(dx32).(*Tensor[T])}, nil
				}
				if GPUHook.ResidentFromHost == nil {
					return nil, fmt.Errorf("gotorch: pad backward on resident input needs ResidentFromHost hook")
				}
				rf, err := GPUHook.ResidentFromHost(dx32)
				if err != nil {
					return nil, err
				}
				ro, ok2 := any(rf).(*Tensor[T])
				if !ok2 {
					return nil, fmt.Errorf("gotorch: pad round trip is f32-only")
				}
				return []*Tensor[T]{ro}, nil
			}
			return []*Tensor[T]{padBackward(g, src, before, outSizes)}, nil
		},
		// jvp：线性 gather——切线 = 同 pad（填充带切线为零，值参数无切线）。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return padForward(tans[0], before, outSizes, zeroTyped[T]())
		})
}

// ConstantPadNd is the method form of ConstantPadNd.
func (x *Tensor[T]) ConstantPadNd(pad []int, value T) (*Tensor[T], error) {
	return ConstantPadNd(x, pad, value)
}

// bumpIndex advances idx to the next row-major position of sizes; it returns
// false when the last position was just left.
func bumpIndex(idx, sizes []int) bool {
	for i := len(idx) - 1; i >= 0; i-- {
		idx[i]++
		if idx[i] < sizes[i] {
			return true
		}
		idx[i] = 0
	}
	return false
}

// padForward writes value outside the input region and copies x inside.
func padForward[T DType](x *Tensor[T], before, outSizes []int, value T) (*Tensor[T], error) {
	rank := len(outSizes)
	data := make([]T, product(outSizes))
	idx := make([]int, rank)
	for p := range data {
		off := x.Impl.Offset
		inBounds := true
		for d := range rank {
			i := idx[d] - before[d]
			if i < 0 || i >= x.Impl.Sizes[d] {
				inBounds = false
				break
			}
			off += i * x.Impl.Strides[d]
		}
		if inBounds {
			data[p] = x.Impl.Data[off]
		} else {
			data[p] = value
		}
		bumpIndex(idx, outSizes)
	}
	return tensorFrom(data, outSizes)
}

// padBackward gathers the gradient on the input region; when a negative pad
// dropped input cells, positions outside the padded output read zero
// (aten behavior: those gradients are discarded).
func padBackward[T DType](g *Tensor[T], src, before, outSizes []int) *Tensor[T] {
	rank := len(src)
	gd := g.ContiguousInto().Impl.Data
	// contiguous strides of the padded output
	outStrides := make([]int, rank)
	acc := 1
	for i := rank - 1; i >= 0; i-- {
		outStrides[i] = acc
		acc *= outSizes[i]
	}
	data := make([]T, product(src))
	var zero T
	idx := make([]int, rank)
	for p := range data {
		data[p] = zero
		inOut := true
		off := 0
		for d := range rank {
			o := idx[d] + before[d]
			if o < 0 || o >= outSizes[d] {
				inOut = false
				break
			}
			off += o * outStrides[d]
		}
		if inOut {
			data[p] = gd[off]
		}
		bumpIndex(idx, src)
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	// setSizesAndStrides 不会失败：sizes 复制自合法张量。
	_ = out.Impl.SetSizesAndStrides(src, nil)
	return out
}

// pad mode enumeration matching aten::_pad_enum as observed on torch
// 2.12.1: 0 reflect, 1 replicate, 2 circular, 3 constant (probed: mode 0
// mirrors about the edge, mode 1 clamps, mode 2 wraps, mode 3 fills with
// value and rejects value on the others).
type padMode int

const (
	padReflect padMode = iota
	padReplicate
	padCircular
	padConstant
)

// _PadEnum pads x by the aten pad-mode enum (aten::_pad_enum): mode 0
// constant (value fills the bands), 1 reflect (mirror about the edge pixel,
// band < dim size required), 2 replicate (edge clamp), 3 circular (modulo
// wrap). pad holds 2·dims amounts right-to-left; negative amounts crop the
// input first (crop from the front for before<0, from the back for
// after<0), matching the aten kernels. Backward scatter-adds each output
// gradient onto the source cell(s) it was gathered from.
func _PadEnum[T DType](x *Tensor[T], pad []int, mode padMode, value T) (*Tensor[T], error) {
	switch mode {
	case padConstant:
		return ConstantPadNd(x, pad, value)
	case padReflect, padReplicate:
		if _, isF16 := any(*new(T)).(Float16); isF16 {
			// torch CPU reflection/replication pad 未实现 Half（2.4.0 探针）；
			// reflection_pad3d half 内核存在（探针钉值）——rank 5 反射放行。
			// bf16 与 f32/f64 全系零变化。
			if mode == padReplicate || len(x.Impl.Sizes) < 5 {
				kind := "replication"
				if mode == padReflect {
					kind = "reflection"
				}
				return nil, fmt.Errorf("gotorch: %s_pad not implemented for Half (torch CPU parity)", kind)
			}
		}
	case padCircular:
	default:
		return nil, fmt.Errorf("gotorch: invalid padding mode %d", int(mode))
	}
	rank := len(x.Impl.Sizes)
	if rank == 0 || len(pad) == 0 || len(pad) > 2*rank || len(pad)%2 != 0 {
		return nil, fmt.Errorf("%w: pad %v for rank %d", ErrShapeMismatch, pad, rank)
	}
	nd := len(pad) / 2
	before := make([]int, rank)
	after := make([]int, rank)
	outSizes := append([]int(nil), x.Impl.Sizes...)
	// pairs run right-to-left: the first pair pads the LAST dim
	for k := range nd {
		d := rank - 1 - k
		b, a := pad[2*k], pad[2*k+1]
		size := x.Impl.Sizes[d]
		if b >= size || a >= size {
			if mode == padReflect {
				return nil, fmt.Errorf("pad %v: reflection pad size must be less than the corresponding input dimension %d (dim %d)", pad, size, d)
			}
			if mode == padCircular && b > size || mode == padCircular && a > size {
				return nil, fmt.Errorf("gotorch: padding value causes wrapping around more than once (pad %v, dim size %d)", pad, size)
			}
		}
		if size+b+a <= 0 {
			return nil, fmt.Errorf("%w: pad %v empties dim %d (size %d)", ErrShapeMismatch, pad, d, size)
		}
		before[d] = b
		after[d] = a
		outSizes[d] = size + b + a
	}
	src := append([]int(nil), x.Impl.Sizes...)
	return record("_PadEnum", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return enumPadForward(x, before, after, outSizes, mode) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{enumPadBackward(g, src, before, after, outSizes, mode)}, nil
		},
		// jvp：线性 gather（reflect/replicate/circular 同映射）——切线 = 同 pad
		//（torch 探针 conv_jvp*.py pad_reflect/circular/replicate_tx）。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return enumPadForward(tans[0], before, after, outSizes, mode)
		})
}

// _PadEnum is the method form of _PadEnum.
func (x *Tensor[T]) _PadEnum(pad []int, mode padMode, value T) (*Tensor[T], error) {
	return _PadEnum(x, pad, mode, value)
}

// enumSource maps one output position to its source position on a dim of
// the given size. Negative pads crop first — c0 cells off the front (for
// before<0), c1 off the back (for after<0) — and the mode then applies to
// the cropped window [c0, size−c1) with effective before-pad
// max(before,0): reflect mirrors about the window edges (torch requires
// band < size), replicate clamps, circular wraps modulo the window size.
// Mapped from torch 2.12.1 probes of aten::_pad_enum/_pad_circular.
func enumSource(i, before, after, size int, mode padMode) int {
	c0 := max(0, -before)
	c1 := max(0, -after)
	p := size - c0 - c1
	if p <= 0 {
		return c0
	}
	eff := max(before, 0)
	s := i - eff
	switch mode {
	case padReflect:
		if p == 1 {
			return c0
		}
		period := 2 * (p - 1)
		t := ((s % period) + period) % period
		if t >= p {
			t = period - t
		}
		return c0 + t
	case padReplicate:
		return c0 + min(max(s, 0), p-1)
	default: // padCircular
		return c0 + ((s%p)+p)%p
	}
}

// enumPadForward gathers x at the mapped source of every output cell.
func enumPadForward[T DType](x *Tensor[T], before, after []int, outSizes []int, mode padMode) (*Tensor[T], error) {
	rank := len(outSizes)
	data := make([]T, product(outSizes))
	xi := x.Impl
	idx := make([]int, rank)
	srcIdx := make([]int, rank)
	for p := range data {
		for d := range rank {
			srcIdx[d] = enumSource(idx[d], before[d], after[d], xi.Sizes[d], mode)
		}
		off := xi.Offset
		for d := range rank {
			off += srcIdx[d] * xi.Strides[d]
		}
		data[p] = xi.Data[off]
		bumpIndex(idx, outSizes)
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(outSizes, nil)
	return out, nil
}

// enumPadBackward scatter-adds each output cell's gradient onto the input
// cell it was gathered from (transpose of the forward gather).
func enumPadBackward[T DType](g *Tensor[T], src, before, after, outSizes []int, mode padMode) *Tensor[T] {
	rank := len(src)
	gg := g.ContiguousInto()
	gd := gg.Impl.Data
	data := make([]T, product(src))
	add := arith[T]().add
	idx := make([]int, rank)
	srcIdx := make([]int, rank)
	for p := range gd {
		for d := range rank {
			srcIdx[d] = enumSource(idx[d], before[d], after[d], src[d], mode)
		}
		flat := 0
		mul := 1
		for d := rank - 1; d >= 0; d-- {
			flat += srcIdx[d] * mul
			mul *= src[d]
		}
		data[flat] = add(data[flat], gd[p])
		bumpIndex(idx, outSizes)
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(src, nil)
	return out
}

// _PadCircular pads x by modulo wrap (aten::_pad_circular): a thin shell
// over _PadEnum with the circular mode; negative pads crop.
func _PadCircular[T DType](x *Tensor[T], pad []int) (*Tensor[T], error) {
	var zero T
	return _PadEnum(x, pad, padCircular, zero)
}

// _PadCircular is the method form of _PadCircular.
func (x *Tensor[T]) _PadCircular(pad []int) (*Tensor[T], error) {
	return _PadCircular(x, pad)
}

// FPad is torch.nn.functional.pad for every mode and rank: pad holds
// 2·dims amounts applied right-to-left from the last dim (1..3 trailing
// dims padded, like torch). mode is "constant" (uses value), "reflect",
// "replicate" or "circular".
func FPad[T DType](x *Tensor[T], pad []int, mode string, value T) (*Tensor[T], error) {
	switch mode {
	case "constant":
		return ConstantPadNd(x, pad, value)
	case "reflect":
		return _PadEnum(x, pad, padReflect, value)
	case "replicate":
		return _PadEnum(x, pad, padReplicate, value)
	case "circular":
		return _PadCircular(x, pad)
	default:
		return nil, fmt.Errorf("gotorch: F.pad mode %q not supported (want constant|reflect|replicate|circular)", mode)
	}
}

// FPad is the method form of FPad.
func (x *Tensor[T]) FPad(pad []int, mode string, value T) (*Tensor[T], error) {
	return FPad(x, pad, mode, value)
}

// PadSequence pads a list of rank-r tensors (r≥1) to the max trailing size
// along dim 0 with paddingValue and stacks them as [B, T, *]
// (torch.nn.utils.rnn.pad_sequence): batchFirst=false returns [T, B, *]
// (time-major), batchFirst=true returns [B, T, *].
func PadSequence[T DType](tensors []*Tensor[T], batchFirst bool, paddingValue T) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: pad_sequence of empty tensor list", ErrShapeMismatch)
	}
	rank := len(tensors[0].Impl.Sizes)
	if rank == 0 {
		return nil, fmt.Errorf("%w: pad_sequence of rank-0 tensors", ErrShapeMismatch)
	}
	maxLen := 0
	for _, t := range tensors {
		if len(t.Impl.Sizes) != rank {
			return nil, fmt.Errorf("%w: pad_sequence rank %d vs %d", ErrShapeMismatch, len(t.Impl.Sizes), rank)
		}
		for d := 1; d < rank; d++ {
			if t.Impl.Sizes[d] != tensors[0].Impl.Sizes[d] {
				return nil, fmt.Errorf("%w: pad_sequence trailing dims must match: %v vs %v", ErrShapeMismatch, t.Impl.Sizes, tensors[0].Impl.Sizes)
			}
		}
		maxLen = max(maxLen, t.Impl.Sizes[0])
	}
	b := len(tensors)
	// pad pairs run right-to-left from the last dim; dim 0 (the sequence
	// dim) takes the RIGHTmost pair of the 2·rank amounts, values pad after
	pad := make([]int, 2*rank)
	padded := make([]*Tensor[T], b)
	for i, t := range tensors {
		pad[len(pad)-1] = maxLen - t.Impl.Sizes[0]
		p, err := ConstantPadNd(t, pad, paddingValue)
		if err != nil {
			return nil, err
		}
		if batchFirst {
			// [T, *] → [1, T, *] so Cat joins along the batch dim
			p, err = p.Unsqueeze(0)
			if err != nil {
				return nil, err
			}
		}
		padded[i] = p
	}
	if batchFirst {
		return Cat(padded, 0)
	}
	// time-major: [T, *] tensors already share trailing dims; stack along a
	// new dim 1 → [T, B, *]
	return Stack(padded, 1)
}
