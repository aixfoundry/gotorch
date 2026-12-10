package gotorch

import (
	"fmt"
	"math"
)

// Embedding looks up rows of the [numEmb, dim] weight by int64 indices and
// returns a tensor of shape indices.shape + [dim] (aten::embedding).
// Backward scatter-adds the output gradient into the selected weight rows.
func Embedding[T DType](weight *Tensor[T], indices *Tensor[int64]) (*Tensor[T], error) {
	if len(weight.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: embedding weight must be 2-D, got %v", ErrShapeMismatch, weight.impl.sizes)
	}
	ws := weight.impl.sizes
	return record("Embedding", []*Tensor[T]{weight},
		func() (*Tensor[T], error) { return embeddingForward(weight, indices) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{embeddingBackward(ws, indices, g)}, nil
		})
}

// Embedding is the method form of Embedding (the receiver is the weight).
func (weight *Tensor[T]) Embedding(indices *Tensor[int64]) (*Tensor[T], error) {
	return Embedding(weight, indices)
}

// embeddingForward gathers weight rows, validating every index.
func embeddingForward[T DType](w *Tensor[T], idx *Tensor[int64]) (*Tensor[T], error) {
	rows, dim := w.impl.sizes[0], w.impl.sizes[1]
	data := make([]T, idx.impl.numel*dim)
	r := 0
	for v := range idx.iterSeq() {
		if v < 0 || v >= int64(rows) {
			return nil, fmt.Errorf("%w: embedding index %d out of range [0,%d)", ErrDimInvalid, v, rows)
		}
		ro := w.impl.offset + int(v)*w.impl.strides[0]
		for j := range dim {
			data[r*dim+j] = w.impl.data[ro+j*w.impl.strides[1]]
		}
		r++
	}
	sizes := append(append([]int(nil), idx.impl.sizes...), dim)
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(sizes, nil)
	return out, nil
}

// embeddingBackward scatter-adds each output row gradient onto its weight row.
func embeddingBackward[T DType](ws []int, idx *Tensor[int64], g *Tensor[T]) *Tensor[T] {
	dim := ws[1]
	gg := g.contiguousInto()
	data := make([]T, product(ws))
	add := arith[T]().add
	r := 0
	for v := range idx.iterSeq() {
		ro := int(v) * dim
		for j := range dim {
			data[ro+j] = add(data[ro+j], gg.impl.data[gg.impl.offset+r*dim+j])
		}
		r++
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(ws, nil)
	return out
}

// EmbeddingRenorm_ rescales every selected embedding row whose p-norm
// exceeds maxNorm down to exactly maxNorm (aten::embedding_renorm_; torch
// F.embedding max_norm 探针：行 2-范数 > maxNorm 缩到恰 maxNorm，其余行不动
// — p 范数 p ∈ {1, 2, +Inf}）。图外写回（torch max_norm 路径是前向就地副
// 作用）；indices 是 int64 class map（沿 embedding.go 形态）。
func EmbeddingRenorm_[T DType](weight *Tensor[T], indices *Tensor[int64], maxNorm, normType float64) (*Tensor[T], error) {
	if maxNorm <= 0 {
		return nil, fmt.Errorf("%w: embedding_renorm max_norm %v (want > 0)", ErrShapeMismatch, maxNorm)
	}
	if normType != 1 && normType != 2 && !math.IsInf(normType, 1) {
		return nil, fmt.Errorf("%w: embedding_renorm norm_type %v (supported 1, 2, +Inf)", ErrShapeMismatch, normType)
	}
	if len(weight.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: embedding_renorm weight must be 2-D, got %v", ErrShapeMismatch, weight.impl.sizes)
	}
	rows, dim := weight.impl.sizes[0], weight.impl.sizes[1]
	for v := range indices.iterSeq() {
		if v < 0 || v >= int64(rows) {
			return nil, fmt.Errorf("%w: embedding_renorm index %d out of range [0,%d)", ErrDimInvalid, v, rows)
		}
		ro := weight.impl.offset + int(v)*weight.impl.strides[0]
		norm := 0.0
		for j := range dim {
			x := math.Abs(asFloat64(weight.impl.data[ro+j*weight.impl.strides[1]]))
			if math.IsInf(normType, 1) {
				norm = math.Max(norm, x)
			} else {
				norm += math.Pow(x, normType)
			}
		}
		if !math.IsInf(normType, 1) {
			norm = math.Pow(norm, 1/normType)
		}
		if norm > maxNorm {
			s := maxNorm / norm
			for j := range dim {
				po := ro + j*weight.impl.strides[1]
				weight.impl.data[po] = scaleFloat(weight.impl.data[po], s)
			}
		}
	}
	return weight, nil
}
