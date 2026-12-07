package gotorch

import (
	"fmt"
	"math"
)

// Batch-10 splitting ops: both are Narrow views along dim, so the gradient
// comes free from the existing Narrow backward.

// Chunk splits t along dim into n chunks of (near-)equal size, with the
// remainder distributed to the first chunks (torch.chunk: size = ceil(D/n),
// last chunk may be smaller; empty chunks are dropped).
func (t *Tensor[T]) Chunk(n, dim int) ([]*Tensor[T], error) {
	if n <= 0 {
		return nil, fmt.Errorf("%w: chunk n %d", ErrDimInvalid, n)
	}
	d := normDim(dim, len(t.impl.sizes))
	if d < 0 {
		return nil, fmt.Errorf("%w: chunk dim %d of rank %d", ErrDimInvalid, dim, len(t.impl.sizes))
	}
	size := t.impl.sizes[d]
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

// TensorSplit splits t along dim into sections, the first size%n sections
// getting one extra element (torch.tensor_split, unlike chunk there are
// always exactly `sections` parts).
func (t *Tensor[T]) TensorSplit(sections, dim int) ([]*Tensor[T], error) {
	if sections <= 0 {
		return nil, fmt.Errorf("%w: tensor_split sections %d", ErrDimInvalid, sections)
	}
	d := normDim(dim, len(t.impl.sizes))
	if d < 0 {
		return nil, fmt.Errorf("%w: tensor_split dim %d of rank %d", ErrDimInvalid, dim, len(t.impl.sizes))
	}
	size := t.impl.sizes[d]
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
