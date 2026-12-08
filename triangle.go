package gotorch

import "fmt"

// Tril keeps the elements on and below the given diagonal of the last two
// dims, zeroing the rest (aten::tril). diagonal<0 is below the main diag.
// Backward applies the same mask to the gradient.
func (t *Tensor[T]) Tril(diagonal int) (*Tensor[T], error) {
	return t.triangle("Tril", true, diagonal)
}

// Tril is the function form of (*Tensor[T]).Tril.
func Tril[T DType](t *Tensor[T], diagonal int) (*Tensor[T], error) { return t.Tril(diagonal) }

// Triu keeps the elements on and above the given diagonal of the last two
// dims, zeroing the rest (aten::triu). Backward applies the same mask.
func (t *Tensor[T]) Triu(diagonal int) (*Tensor[T], error) {
	return t.triangle("Triu", false, diagonal)
}

// Triu is the function form of (*Tensor[T]).Triu.
func Triu[T DType](t *Tensor[T], diagonal int) (*Tensor[T], error) { return t.Triu(diagonal) }

// triangle is the shared tril/triu implementation over the last two dims.
func (t *Tensor[T]) triangle(name string, lower bool, diagonal int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	if n < 2 {
		return nil, fmt.Errorf("%w: tril/triu expects rank>=2, got %d", ErrDimInvalid, n)
	}
	return record(name, []*Tensor[T]{t},
		func() (*Tensor[T], error) { return triangleCopy(t, lower, diagonal), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{triangleCopy(g, lower, diagonal)}, nil
		})
}

// triangleCopy returns a contiguous masked copy of t.
func triangleCopy[T DType](t *Tensor[T], lower bool, diagonal int) *Tensor[T] {
	n := len(t.impl.sizes)
	data := make([]T, t.impl.numel)
	idx := make([]int, n)
	i := 0
	for v := range t.iterSeq() {
		r, c := idx[n-2], idx[n-1]
		keep := c <= r+diagonal
		if !lower {
			keep = c >= r+diagonal
		}
		if keep {
			data[i] = v
		}
		i++
		increment(idx, t.impl.sizes)
	}
	return contigLike(t, data)
}

// Diag maps between a 1-D vector and a 2-D matrix (aten::diag). A 1-D input
// becomes a square diagonal matrix with the vector on the given diagonal; a
// 2-D input yields that diagonal. Backward is the inverse mapping.
func (t *Tensor[T]) Diag(diagonal int) (*Tensor[T], error) {
	src := t.impl.sizes
	switch len(src) {
	case 1:
		return record("Diag", []*Tensor[T]{t},
			func() (*Tensor[T], error) { return diagEmbed(t, diagonal), nil },
			func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
				d, err := diagExtract(g, diagonal)
				return []*Tensor[T]{d}, err
			})
	case 2:
		return record("Diag", []*Tensor[T]{t},
			func() (*Tensor[T], error) { return diagExtract(t, diagonal) },
			func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
				d, err := diagScatter(g, src[0], src[1], diagonal)
				return []*Tensor[T]{d}, err
			})
	default:
		return nil, fmt.Errorf("%w: diag expects 1-D or 2-D, got %d dims", ErrDimInvalid, len(src))
	}
}

// Diag is the function form of (*Tensor[T]).Diag.
func Diag[T DType](t *Tensor[T], diagonal int) (*Tensor[T], error) { return t.Diag(diagonal) }

// diagEmbed builds the square matrix holding v on the given diagonal.
func diagEmbed[T DType](v *Tensor[T], k int) *Tensor[T] {
	n := v.impl.sizes[0]
	size := n + max(k, -k)
	data := make([]T, size*size)
	rowOff, colOff := 0, 0
	if k >= 0 {
		colOff = k
	} else {
		rowOff = -k
	}
	i := 0
	for x := range v.iterSeq() {
		data[(i+rowOff)*size+(i+colOff)] = x
		i++
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides([]int{size, size}, nil)
	return res
}

// diagExtract pulls the given diagonal out of a 2-D matrix.
func diagExtract[T DType](t *Tensor[T], k int) (*Tensor[T], error) {
	rows, cols := t.impl.sizes[0], t.impl.sizes[1]
	rowOff, colOff := 0, 0
	if k >= 0 {
		colOff = k
	} else {
		rowOff = -k
	}
	n := min(rows-rowOff, cols-colOff)
	if n < 0 {
		n = 0
	}
	data := make([]T, n)
	for i := range n {
		off := t.impl.offset + (i+rowOff)*t.impl.strides[0] + (i+colOff)*t.impl.strides[1]
		data[i] = t.impl.data[off]
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides([]int{n}, nil)
	return res, nil
}

// diagScatter places v on the given diagonal of a zero rows×cols matrix
// (2-D diag backward).
func diagScatter[T DType](v *Tensor[T], rows, cols, k int) (*Tensor[T], error) {
	rowOff, colOff := 0, 0
	if k >= 0 {
		colOff = k
	} else {
		rowOff = -k
	}
	n := min(rows-rowOff, cols-colOff)
	if n < 0 {
		n = 0
	}
	if n != v.impl.numel {
		return nil, fmt.Errorf("%w: diag grad has %d elements, want %d", ErrShapeMismatch, v.impl.numel, n)
	}
	data := make([]T, rows*cols)
	i := 0
	for x := range v.iterSeq() {
		data[(i+rowOff)*cols+(i+colOff)] = x
		i++
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides([]int{rows, cols}, nil)
	return res, nil
}
