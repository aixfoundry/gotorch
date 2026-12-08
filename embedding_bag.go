package gotorch

import "fmt"

// EmbeddingBagMode selects the bag reduction (functional.py embedding_bag:
// sum=0, mean=1, max=2, functional.py:2744-2748).
type EmbeddingBagMode int

// Embedding bag reduction modes.
const (
	EmbeddingBagSum  EmbeddingBagMode = iota // mode_enum 0 (functional.py:2744-2745)
	EmbeddingBagMean                         // mode_enum 1 (functional.py:2746-2747)
	EmbeddingBagMax                          // mode_enum 2 (functional.py:2748)
)

// EmbeddingBag computes sums/means/maxes of bags of embeddings
// (aten::embedding_bag; functional.py:2570-2775). input is int64: 2-D
// [B, N] means B fixed-length bags (offsets must be nil,
// functional.py:2714-2733); 1-D input requires offsets giving each bag's
// start position, with bags extending to the next offset / the end.
// perSampleWeights (same shape as input) reweights entries in sum mode only
// (functional.py:2768-2773). paddingIdx entries are excluded from the
// reduction and receive no gradient (functional.py:2620-2623). Empty bags
// return zeros in every mode (verified on torch 2.12.1, including max).
// include_last_offset is not implemented (comment-only limitation, per
// spec).
func EmbeddingBag[T DType](weight *Tensor[T], input *Tensor[int64], offsets *Tensor[int64], mode EmbeddingBagMode, perSampleWeights *Tensor[T], paddingIdx int) (*Tensor[T], error) {
	if len(weight.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: embedding_bag weight must be 2-D, got %v", ErrShapeMismatch, weight.impl.sizes)
	}
	if perSampleWeights != nil {
		if mode != EmbeddingBagSum {
			return nil, fmt.Errorf("embedding_bag: per_sample_weights is only supported for mode='sum' (got mode %d)", mode)
		}
		if !equalInts(perSampleWeights.impl.sizes, input.impl.sizes) {
			return nil, fmt.Errorf("%w: embedding_bag per_sample_weights %v must match input %v", ErrShapeMismatch, perSampleWeights.impl.sizes, input.impl.sizes)
		}
	}
	var offs []int64
	bags := 0
	switch len(input.impl.sizes) {
	case 2:
		if offsets != nil {
			return nil, fmt.Errorf("embedding_bag: if input is 2D, then offsets has to be None (functional.py:2720-2726)")
		}
		bags = input.impl.sizes[0]
		n := int64(input.impl.sizes[1])
		offs = make([]int64, bags)
		for b := range int64(bags) { // offsets = arange(0, numel, N) (functional.py:2726-2728)
			offs[b] = b * n
		}
	case 1:
		if offsets == nil {
			return nil, fmt.Errorf("embedding_bag: offsets has to be a 1D Tensor but got None (functional.py:2734-2735)")
		}
		offs = offsets.Data()
		bags = len(offs)
	default:
		return nil, fmt.Errorf("embedding_bag: input has to be 1D or 2D Tensor, but got dimension %d (functional.py:2739-2741)", len(input.impl.sizes))
	}
	ws := weight.impl.sizes
	// psw joins the graph so its gradient (g · embedding row, torch's
	// _embedding_bag_per_sample_weights_backward) flows too.
	inputs := []*Tensor[T]{weight}
	if perSampleWeights != nil {
		inputs = append(inputs, perSampleWeights)
	}
	return record("EmbeddingBag", inputs,
		func() (*Tensor[T], error) {
			return embeddingBagForward(weight, input, offs, bags, mode, perSampleWeights, paddingIdx)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return embeddingBagBackward(weight, ws, input, offs, bags, mode, perSampleWeights, paddingIdx, g)
		})
}

// EmbeddingBag is the method form of EmbeddingBag (the receiver is the weight).
func (weight *Tensor[T]) EmbeddingBag(input *Tensor[int64], offsets *Tensor[int64], mode EmbeddingBagMode, perSampleWeights *Tensor[T], paddingIdx int) (*Tensor[T], error) {
	return EmbeddingBag(weight, input, offsets, mode, perSampleWeights, paddingIdx)
}

// equalInts compares two shape slices.
func equalInts(a, b []int) bool {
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

// bagRange clamps bag [b]'s index range to the input length (the last bag
// runs to the end; a trailing offset past the end is tolerated, torch-style).
func bagRange(offs []int64, b, n int) (int64, int64) {
	start := offs[b]
	if start < 0 {
		start = 0
	}
	if start > int64(n) {
		start = int64(n)
	}
	end := int64(n)
	if b+1 < len(offs) && offs[b+1] < end {
		end = offs[b+1]
	}
	if end < start {
		end = start
	}
	return start, end
}

// embeddingBagForward aggregates each bag; empty bags produce zeros in every
// mode (verified on torch 2.12.1, including max).
func embeddingBagForward[T DType](w *Tensor[T], input *Tensor[int64], offs []int64, bags int, mode EmbeddingBagMode, psw *Tensor[T], padIdx int) (*Tensor[T], error) {
	rows, dim := w.impl.sizes[0], w.impl.sizes[1]
	wd := w.impl.data
	wOff, wStride := w.impl.offset, w.impl.strides
	in := input.Data()
	var pw []T
	if psw != nil {
		pw = psw.Data()
	}
	mul := arith[T]().mul
	one := oneTyped[T]()
	data := make([]T, bags*dim)
	for b := range bags {
		start, end := bagRange(offs, b, len(in))
		var count int
		for r := start; r < end; r++ {
			v := in[r]
			if v < 0 || v >= int64(rows) {
				return nil, fmt.Errorf("%w: embedding_bag index %d out of range [0,%d)", ErrDimInvalid, v, rows)
			}
			if padIdx >= 0 && int(v) == padIdx {
				continue // padding_idx excluded from the reduction (functional.py:2620-2623)
			}
			weight := one
			if pw != nil {
				weight = pw[r]
			}
			base := wOff + int(v)*wStride[0]
			for j := range dim {
				x := wd[base+j*wStride[1]]
				if mode == EmbeddingBagMax {
					// gtAny: DType admits bool, so > cannot be used directly
					if count == 0 || gtAny(any(x), any(data[b*dim+j])) {
						data[b*dim+j] = x
					}
				} else {
					data[b*dim+j] = arith[T]().add(data[b*dim+j], mul(weight, x))
				}
			}
			count++
		}
		if mode == EmbeddingBagMean && count > 0 {
			inv := divScalar[T](count)
			for j := range dim {
				data[b*dim+j] = mul(data[b*dim+j], inv(one))
			}
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides([]int{bags, dim}, nil)
	return out, nil
}

// embeddingBagBackward scatters bag gradients onto the weight rows: sum
// scales by the per-sample weight, mean writes each contributing row its
// share g/count (count = the bag's non-pad entries, matching the forward's
// divisor), max routes the whole bag gradient to the argmax row — first
// occurrence wins ties, matching torch's EmbeddingBagBackward (verified on
// 2.12.1); padding rows get zero gradient.
func embeddingBagBackward[T DType](w *Tensor[T], ws []int, input *Tensor[int64], offs []int64, bags int, mode EmbeddingBagMode, psw *Tensor[T], padIdx int, g *Tensor[T]) ([]*Tensor[T], error) {
	rows, dim := ws[0], ws[1]
	wd := w.impl.data
	wOff, wStride := w.impl.offset, w.impl.strides
	gg := g.contiguousInto().impl.data
	in := input.Data()
	var pw []T
	if psw != nil {
		pw = psw.Data()
	}
	mul, add := arith[T]().mul, arith[T]().add
	one := oneTyped[T]()
	data := make([]T, product(ws))
	for b := range bags {
		start, end := bagRange(offs, b, len(in))
		// mean scaling needs the bag's non-pad count before the scatter
		meanCount := 0
		if mode == EmbeddingBagMean {
			for r := start; r < end; r++ {
				v := in[r]
				if v >= 0 && v < int64(rows) && !(padIdx >= 0 && int(v) == padIdx) {
					meanCount++
				}
			}
		}
		for r := start; r < end; r++ {
			v := in[r]
			if v < 0 || v >= int64(rows) || (padIdx >= 0 && int(v) == padIdx) {
				continue // forward already validated; pad rows are excluded
			}
			for j := range dim {
				switch mode {
				case EmbeddingBagSum:
					weight := one
					if pw != nil {
						weight = pw[r]
					}
					data[int(v)*dim+j] = add(data[int(v)*dim+j], mul(weight, gg[b*dim+j]))
				case EmbeddingBagMean:
					inv := divScalar[T](meanCount)
					data[int(v)*dim+j] = add(data[int(v)*dim+j], mul(gg[b*dim+j], inv(one)))
				case EmbeddingBagMax:
					// argmax pass below
				}
			}
		}
		if mode == EmbeddingBagMax {
			// argmax per feature over the weight values: the first row holding
			// the strict max wins ties (earliest index survives `>` compare;
			// verified torch behavior).
			for j := range dim {
				bestRow := -1
				var bestV T
				for r := start; r < end; r++ {
					v := in[r]
					if v < 0 || v >= int64(rows) || (padIdx >= 0 && int(v) == padIdx) {
						continue
					}
					x := wd[wOff+int(v)*wStride[0]+j*wStride[1]]
					if bestRow == -1 || gtAny(any(x), any(bestV)) {
						bestV = x
						bestRow = int(v)
					}
				}
				if bestRow >= 0 {
					data[bestRow*dim+j] = add(data[bestRow*dim+j], gg[b*dim+j])
				}
			}
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(ws, nil)
	gs := []*Tensor[T]{out}
	if psw != nil {
		// d loss/d psw[r] = g[bag(r)] · w[idx[r]] (sum mode; torch's
		// _embedding_bag_per_sample_weights_backward). Padding positions
		// contribute zero.
		gp := make([]T, len(in))
		for r := range gp {
			v := in[r]
			if v < 0 || v >= int64(rows) || (padIdx >= 0 && int(v) == padIdx) {
				continue
			}
			var acc T
			for j := range dim {
				acc = add(acc, mul(gg[bagOf(offs, r, bags)*dim+j], wd[wOff+int(v)*wStride[0]+j*wStride[1]]))
			}
			gp[r] = acc
		}
		gt, err := New(gp, psw.impl.sizes...)
		if err != nil {
			return nil, err
		}
		gs = append(gs, gt)
	}
	return gs, nil
}

// bagOf finds the bag index containing flat position r (linear over offsets;
// bags are few). Positions before the first offset map to bag 0.
func bagOf(offs []int64, r int, bags int) int {
	b := 0
	for i := 1; i < bags; i++ {
		if int64(r) >= offs[i] {
			b = i
		}
	}
	return b
}
