package gotorch

import "fmt"

// Sum returns the sum of all elements as a 0-dim tensor, or along dims
// (variadic, negative allowed) with reduced dims dropped (PyTorch
// keepdims=False default).
// derivatives.yaml sum: self: expand_as(grad) — expansion is exactly
// sumToShape over the pre-reduction shape.
func (t *Tensor[T]) Sum(dims ...int) (*Tensor[T], error) {
	src := t.impl.sizes
	return record[T]("Sum", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return reduceKeep[T](t, dims, false, addRed[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(g, src)
			return []*Tensor[T]{ga}, err
		})
}

// Mean returns the mean over all elements or along dims.
// derivatives.yaml mean: self: sum_backward(grad)/N — expand then scale.
func (t *Tensor[T]) Mean(dims ...int) (*Tensor[T], error) {
	// nil dims 全量归约：count = numel。
	count := t.impl.numel
	if len(dims) > 0 {
		var err error
		if count, err = t.reduceCount(dims); err != nil {
			return nil, err
		}
	}
	if count == 0 {
		return nil, fmt.Errorf("%w: mean of empty reduction", ErrShapeMismatch)
	}
	src := t.impl.sizes
	return record[T]("Mean", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return meanInto[T](t, dims, count) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ge, err := sumToShape(g, src)
			if err != nil {
				return nil, err
			}
			ga, err := unary(ge, divScalar[T](count))
			return []*Tensor[T]{ga}, err
		})
}

// meanInto is the P1 mean computation (sum then divide), extracted so the
// record closure stays allocation-free of autograd concerns.
func meanInto[T DType](t *Tensor[T], dims []int, count int) (*Tensor[T], error) {
	res, err := reduceKeep[T](t, dims, false, addRed[T])
	if err != nil {
		return nil, err
	}
	inv := divScalar[T](count)
	for i := range res.impl.data {
		res.impl.data[i] = inv(res.impl.data[i])
	}
	return res, nil
}

// Max returns the maximum over all elements as a 0-dim tensor.
// Backward scatters the gradient onto the first-seen maximum.
func (t *Tensor[T]) Max() (*Tensor[T], error) {
	src := t
	return record[T]("Max", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return reduceKeep[T](t, nil, true, maxRed[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := scatterExtreme(src, g, true)
			return []*Tensor[T]{ga}, err
		})
}

// Min returns the minimum over all elements as a 0-dim tensor.
// Backward scatters the gradient onto the first-seen minimum.
func (t *Tensor[T]) Min() (*Tensor[T], error) {
	src := t
	return record[T]("Min", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return reduceKeep[T](t, nil, true, minRed[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := scatterExtreme(src, g, false)
			return []*Tensor[T]{ga}, err
		})
}

// ArgMax returns the first-index-of-maximum as a 0-dim int64 tensor.
// Non-differentiable: never recorded (no float input gradient exists;
// PyTorch marks argmax nondifferentiable).
func (t *Tensor[T]) ArgMax() (*Tensor[int64], error) {
	if t.impl.numel == 0 {
		return nil, fmt.Errorf("%w: argmax of empty tensor", ErrShapeMismatch)
	}
	best, bestIdx := t.impl.data[t.impl.offset], 0
	i := 0
	for v := range t.iterSeq() {
		if gtAny(any(v), any(best)) {
			best, bestIdx = v, i
		}
		i++
	}
	return scalarTensor(int64(bestIdx)), nil
}

// reduceCount returns numel of the reduced subspace for the given dims.
func (t *Tensor[T]) reduceCount(dims []int) (int, error) {
	n := len(t.impl.sizes)
	count := 1
	seen := map[int]bool{}
	for _, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return 0, fmt.Errorf("%w: reduce dim %d of %d-dim tensor", ErrDimInvalid, d, n)
		}
		if !seen[j] {
			seen[j] = true
			count *= t.impl.sizes[j]
		}
	}
	return count, nil
}

// reduceKeep folds elements along dims (nil dims = all). When keep is true
// reduced dims stay as size 1; otherwise dims drop (all-reduce → 0-dim).
// f is a two-arg fold; folding is seeded with the first element per output
// slot so max/min work for any dtype.
func reduceKeep[T DType](t *Tensor[T], dims []int, keep bool, f func(T, T) T) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	drop := map[int]bool{}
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
			sizes = append(sizes, t.impl.sizes[i])
		case keep:
			sizes = append(sizes, 1)
		}
	}
	outNumel := product(sizes)
	data := make([]T, outNumel)
	first := make([]bool, outNumel)
	idx := make([]int, n)
	flat := 0
	for v := range t.iterSeq() {
		// 输入索引 → 输出 flat：仅累计未被 reduce 的维。
		of := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			if !drop[i] {
				of += idx[i] * mul
				mul *= t.impl.sizes[i]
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
			if idx[i] < t.impl.sizes[i] {
				break
			}
			idx[i] = 0
		}
		flat++
	}
	if sizes == nil {
		sizes = []int{}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	// setSizesAndStrides 不会失败：sizes 来自合法源。
	_ = out.impl.setSizesAndStrides(sizes, nil)
	return out, nil
}

// addRed returns the numeric add fold via arith.
func addRed[T DType](a, b T) T { return arith[T]().add(a, b) }

// maxRed folds with greater-than, first-seen wins ties.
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
