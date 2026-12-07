package gotorch

import "fmt"

// Dot is the 1-D inner product of a and b, returning a 0-dim tensor
// (aten::dot). Backward: d/da = g*b, d/db = g*a.
func Dot[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.impl.sizes) != 1 || len(b.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: dot expects 1-D operands, got %v and %v", ErrShapeMismatch, a.impl.sizes, b.impl.sizes)
	}
	if a.impl.sizes[0] != b.impl.sizes[0] {
		return nil, fmt.Errorf("%w: dot %v · %v", ErrShapeMismatch, a.impl.sizes, b.impl.sizes)
	}
	return record("Dot", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			v, err := dotFull(a.impl, b.impl)
			if err != nil {
				return nil, err
			}
			return scalarTensor(v), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad(g, a, b) })
}

// AddMM computes beta*input + alpha*(m1@m2) (aten::addmm). Backward matches
// torch: input: beta*grad, mat1/mat2: matmul backward of alpha*grad.
func AddMM[T DType](beta, alpha T, m1, m2, input *Tensor[T]) (*Tensor[T], error) {
	var mmSizes []int
	return record("AddMM", []*Tensor[T]{m1, m2, input},
		func() (*Tensor[T], error) {
			mm, err := matmulInto(m1, m2)
			if err != nil {
				return nil, err
			}
			mmSizes = mm.impl.sizes
			scaled := scalarScaleCopy(mm, alpha)
			in := scalarScaleCopy(input, beta)
			return binaryOp(nil, scaled, in, arith[T]().add)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 输出可能因 input 广播而多出前导维，先压回 mm 形状再走 matmul 梯度。
			gmm, err := sumToShape(g, mmSizes)
			if err != nil {
				return nil, err
			}
			gAlpha, err := unary(gmm, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			grads, err := matmulGrad(gAlpha, m1, m2)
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
			return []*Tensor[T]{grads[0], grads[1], gi}, nil
		})
}

// scalarScaleCopy returns a contiguous copy of t with every element times s.
func scalarScaleCopy[T DType](t *Tensor[T], s T) *Tensor[T] {
	res := &Tensor[T]{impl: t.cloneImpl()}
	for i := range res.impl.data {
		res.impl.data[i] = arith[T]().mul(res.impl.data[i], s)
	}
	return res
}
