package gotorch

import "fmt"

// AddMV computes beta*input + alpha*(mat@vec) (aten::addmv). mat is 2-D,
// vec is 1-D and input is broadcast against the [n] result (so a scalar or an
// [n] tensor works). Backward: input: beta*grad, mat: alpha*grad⊗vec,
// vec: alpha*matᵀ@grad.
func AddMV[T DType](input, mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if len(mat.impl.sizes) != 2 || len(vec.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: addmv expects 2-D mat and 1-D vec, got %v and %v", ErrShapeMismatch, mat.impl.sizes, vec.impl.sizes)
	}
	if mat.impl.sizes[1] != vec.impl.sizes[0] {
		return nil, fmt.Errorf("%w: addmv mat %v @ vec %v", ErrShapeMismatch, mat.impl.sizes, vec.impl.sizes)
	}
	var mmSizes []int
	return record("AddMV", []*Tensor[T]{input, mat, vec},
		func() (*Tensor[T], error) {
			mm, err := matmulInto(mat, vec)
			if err != nil {
				return nil, err
			}
			mmSizes = mm.impl.sizes
			scaled, err := binaryOp(nil, scalarScaleCopy(mm, alpha), scalarScaleCopy(input, beta), arith[T]().add)
			return scaled, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gmm, err := sumToShape(g, mmSizes)
			if err != nil {
				return nil, err
			}
			gAlpha, err := unary(gmm, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			grads, err := matmulGrad(gAlpha, mat, vec)
			if err != nil {
				return nil, err
			}
			gi, err := unary(g, func(v T) T { return arith[T]().mul(beta, v) })
			if err != nil {
				return nil, err
			}
			gi, err = sumToShape(gi, input.impl.sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gi, grads[0], grads[1]}, nil
		})
}

// Outer returns the 1-D×1-D outer product as a 2-D [n,m] tensor
// (aten::outer). Backward: d/da = grad @ b, d/db = gradᵀ @ a.
func Outer[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.impl.sizes) != 1 || len(b.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: outer expects 1-D operands, got %v and %v", ErrShapeMismatch, a.impl.sizes, b.impl.sizes)
	}
	n, m := a.impl.sizes[0], b.impl.sizes[0]
	return record("Outer", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			av := make([]T, n)
			bv := make([]T, m)
			i := 0
			for v := range a.iterSeq() {
				av[i] = v
				i++
			}
			i = 0
			for v := range b.iterSeq() {
				bv[i] = v
				i++
			}
			mul := arith[T]().mul
			data := make([]T, n*m)
			for i := range n {
				for j := range m {
					data[i*m+j] = mul(av[i], bv[j])
				}
			}
			return tensorFrom(data, []int{n, m})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			av := make([]T, n)
			bv := make([]T, m)
			i := 0
			for v := range a.iterSeq() {
				av[i] = v
				i++
			}
			i = 0
			for v := range b.iterSeq() {
				bv[i] = v
				i++
			}
			mul, add := arith[T]().mul, arith[T]().add
			gaData := make([]T, n)
			gbData := make([]T, m)
			for i := range n {
				for j := range m {
					gv := flatValue(g, i*m+j)
					gaData[i] = add(gaData[i], mul(gv, bv[j]))
					gbData[j] = add(gbData[j], mul(gv, av[i]))
				}
			}
			ga, err := tensorFrom(gaData, []int{n})
			if err != nil {
				return nil, err
			}
			gb, err := tensorFrom(gbData, []int{m})
			return []*Tensor[T]{ga, gb}, err
		})
}
