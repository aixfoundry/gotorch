package gotorch

import "fmt"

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
