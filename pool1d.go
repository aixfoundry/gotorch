package gotorch

import "fmt"

// MaxPool1d is 1-D max pooling over [N,C,L] (aten::max_pool1d). stride=nil
// means stride=kernel.
//
// shortcut: not routed through the 2D kernel by squeeze, because the 2D
// params force uniform padding on both spatial dims and its kernel-1 guard
// rejects torch-legal 1D padding — a dedicated one-dim walk is smaller than
// the wrapper gymnastics. Index convention stays 2D-identical (flat within
// each [n,c] plane, first-seen ties).
func MaxPool1d[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int) (*Tensor[T], error) {
	out, _, err := MaxPool1dWithIndices(x, kernel, stride, padding, dilation)
	return out, err
}

// MaxPool1d is the method form of MaxPool1d.
func (x *Tensor[T]) MaxPool1d(kernel, stride []int, padding, dilation int) (*Tensor[T], error) {
	return MaxPool1d(x, kernel, stride, padding, dilation)
}

// maxPool1dPlan validates the [N,C,L] input and pooling args (dilation<=0 →
// 1), then computes the output length with the PyTorch formula.
func maxPool1dPlan(sizes, kernel, stride []int, padding, dilation int) (n, c, l, k, s, dil, outL int, err error) {
	if len(sizes) != 3 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d expects [N,C,L], got %v", ErrShapeMismatch, sizes)
	}
	n, c, l = sizes[0], sizes[1], sizes[2]
	if len(kernel) != 1 || kernel[0] <= 0 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d kernel %v", ErrShapeMismatch, kernel)
	}
	k = kernel[0]
	if padding < 0 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d negative padding %d", ErrShapeMismatch, padding)
	}
	if dilation <= 0 {
		dilation = 1
	}
	dil = dilation
	s = k // stride defaults to kernel
	if len(stride) == 1 {
		if stride[0] <= 0 {
			return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d stride %v", ErrShapeMismatch, stride)
		}
		s = stride[0]
	} else if len(stride) > 1 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d stride %v", ErrShapeMismatch, stride)
	}
	// torch rejects padding beyond half the effective kernel
	if 2*padding > dilation*(k-1)+1 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d padding %d too large for kernel %d dilation %d", ErrShapeMismatch, padding, k, dilation)
	}
	if outL, err = poolOutDim(l, k, s, padding, dilation); err != nil {
		return 0, 0, 0, 0, 0, 0, 0, err
	}
	return n, c, l, k, s, dil, outL, nil
}

// MaxPool1dWithIndices is MaxPool1d additionally returning the per-output
// argmax (aten::max_pool1d_with_indices, like F.max_pool1d_with_indices).
// Indices are int64 positions within each [n,c] plane (in [0,L)),
// first-seen on ties, and are plain data — no gradient. Backward scatters
// the gradient to the recorded argmax positions.
func MaxPool1dWithIndices[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int) (*Tensor[T], *Tensor[int64], error) {
	n, c, l, k, s, dil, outL, err := maxPool1dPlan(x.impl.sizes, kernel, stride, padding, dilation)
	if err != nil {
		return nil, nil, err
	}
	src := append([]int(nil), x.impl.sizes...)
	var arg []int
	var idx *Tensor[int64]
	out, err := record("MaxPool1dWithIndices", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			sl := x.impl.strides[2]
			data := make([]T, n*c*outL)
			arg = make([]int, n*c*outL)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.impl.offset + ni*x.impl.strides[0] + ci*x.impl.strides[1]
					for ol := range outL {
						var best T
						bestFlat := -1
						seen := false
						for j := range k {
							il := ol*s - padding + j*dil
							if il < 0 || il >= l {
								continue
							}
							v := x.impl.data[base+il*sl]
							if !seen || gtAny(any(v), any(best)) {
								best, bestFlat, seen = v, il, true
							}
						}
						if !seen {
							return nil, fmt.Errorf("%w: empty max-pool window", ErrShapeMismatch)
						}
						data[on], arg[on] = best, bestFlat
						on++
					}
				}
			}
			o, ferr := tensorFrom(data, []int{n, c, outL})
			if ferr != nil {
				return nil, ferr
			}
			ix := make([]int64, len(arg))
			for i, v := range arg {
				ix[i] = int64(v)
			}
			idx, ferr = tensorFrom(ix, []int{n, c, outL})
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterPoolGrad(arg, src, g)}, nil
		})
	if err != nil {
		return nil, nil, err
	}
	return out, idx, nil
}

// MaxPool1dWithIndices is the method form of MaxPool1dWithIndices.
func (x *Tensor[T]) MaxPool1dWithIndices(kernel, stride []int, padding, dilation int) (*Tensor[T], *Tensor[int64], error) {
	return MaxPool1dWithIndices(x, kernel, stride, padding, dilation)
}
