package gotorch

import "fmt"

// MatMul computes matrix multiplication with PyTorch semantics:
// 2D×2D, 2D×1D, 1D×2D (batch broadcast), 1D×1D (dot product), ND batched.
// 1D operands follow aten::matmul: a virtual batch dim is added/removed.
// Naive triple loop, stride-aware (transposed inputs need no contiguous copy).
// Backward follows derivatives.yaml matmul: self: mm(grad, mat2.T); other:
// mm(mat1.T, grad), with 1D operands unsqueezed/squeezed to match the virtual
// batch-dim convention and batch-broadcast gradients run through sumToShape.
func MatMul[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return record("MatMul", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) { return matmulInto(a, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad(g, a, b) })
}

// MatMul is the method form of MatMul.
func (a *Tensor[T]) MatMul(b *Tensor[T]) (*Tensor[T], error) { return MatMul(a, b) }

// MM is the 2D×2D shortcut of MatMul.
func MM[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.impl.sizes) != 2 || len(b.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: mm expects 2D operands, got %v and %v", ErrShapeMismatch, a.impl.sizes, b.impl.sizes)
	}
	return record("MM", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) { return matmulInto(a, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad(g, a, b) })
}

// MM is the method form of MM.
func (a *Tensor[T]) MM(b *Tensor[T]) (*Tensor[T], error) { return MM(a, b) }

// matmulGrad computes (gradA, gradB) per matmul semantics, mirroring the
// virtual 1D handling of matmulInto.
func matmulGrad[T DType](g, a, b *Tensor[T]) ([]*Tensor[T], error) {
	as, bs := a.impl.sizes, b.impl.sizes
	switch {
	case len(as) == 1 && len(bs) == 1:
		// dot: d/da = grad * b, d/db = grad * a
		ga, err := mulByScalar(b, g)
		if err != nil {
			return nil, err
		}
		gb, err := mulByScalar(a, g)
		if err != nil {
			return nil, err
		}
		return []*Tensor[T]{ga, gb}, nil
	case len(bs) == 1:
		// ND @ 1D: out = (a @ b2) 挤掉末维，b2 = b[::,k,1]。
		// d/da = g2 @ bᵀ（恢复末维）；d/db = g2ᵀ @ a 沿批与前导挤维求和。
		g2, err := g.Unsqueeze(-1)
		if err != nil {
			return nil, err
		}
		b2, err := b.Unsqueeze(1)
		if err != nil {
			return nil, err
		}
		ga, err := matmulND(g2, transposed(b2))
		if err != nil {
			return nil, err
		}
		ga, err = sumToShape(ga, as)
		if err != nil {
			return nil, err
		}
		gbND, err := matmulND(transposed(g2), a)
		if err != nil {
			return nil, err
		}
		gb, err := sumToShape(gbND, bs)
		if err != nil {
			return nil, err
		}
		return []*Tensor[T]{ga, gb}, nil
	case len(as) == 1:
		// 1D @ ND: out = (a2 @ b) 挤掉倒数第二维，a2 = [1,k]。
		// d/da = (b @ g2) 挤末维再沿批求和；d/db = a2ᵀ @ g2。
		a2, err := a.Unsqueeze(0)
		if err != nil {
			return nil, err
		}
		g2, err := g.Unsqueeze(-1)
		if err != nil {
			return nil, err
		}
		gaND, err := matmulND(b, g2)
		if err != nil {
			return nil, err
		}
		gaSq, err := gaND.Squeeze(-1)
		if err != nil {
			return nil, err
		}
		ga, err := sumToShape(gaSq, as)
		if err != nil {
			return nil, err
		}
		gu, err := g.Unsqueeze(-2)
		if err != nil {
			return nil, err
		}
		gbND, err := matmulND(transposed(a2), gu)
		if err != nil {
			return nil, err
		}
		gb, err := sumToShape(gbND, bs)
		if err != nil {
			return nil, err
		}
		return []*Tensor[T]{ga, gb}, nil
	default:
		ga, err := matmulND(g, transposed(b))
		if err != nil {
			return nil, err
		}
		gb, err := matmulND(transposed(a), g)
		if err != nil {
			return nil, err
		}
		// 批维广播：梯度 sum 回各输入批形状。
		ga, err = sumToShape(ga, as)
		if err != nil {
			return nil, err
		}
		gb, err = sumToShape(gb, bs)
		if err != nil {
			return nil, err
		}
		return []*Tensor[T]{ga, gb}, nil
	}
}

// mulByScalar multiplies x by the 0-dim scalar g.
func mulByScalar[T DType](x, g *Tensor[T]) (*Tensor[T], error) {
	gv, err := g.Item()
	if err != nil {
		return nil, err
	}
	return unary(x, func(v T) T { return arith[T]().mul(v, gv) })
}

// transposed swaps the last two dims of a rank≥2 tensor (a view).
func transposed[T DType](t *Tensor[T]) *Tensor[T] {
	n := len(t.impl.sizes)
	return t.withDimsSwapped(n-2, n-1)
}

// matmulInto normalizes 1D operands per aten::matmul then runs the ND kernel.
func matmulInto[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.impl.sizes, b.impl.sizes
	if len(as) == 1 && len(bs) == 1 {
		if as[0] != bs[0] {
			return nil, fmt.Errorf("%w: dot %v · %v", ErrShapeMismatch, as, bs)
		}
		v, err := dotFull(a.impl, b.impl)
		if err != nil {
			return nil, err
		}
		return scalarTensor(v), nil
	}
	if len(bs) == 1 {
		// ND @ 1D: b 视作 [k,1]，结果挤掉末维。
		b2, err := b.Unsqueeze(1)
		if err != nil {
			return nil, err
		}
		res, err := matmulND(a, b2)
		if err != nil {
			return nil, err
		}
		return res.Squeeze(-1)
	}
	if len(as) == 1 {
		// 1D @ ND: a 视作 [1,k]，结果挤掉倒数第二维。
		a2, err := a.Unsqueeze(0)
		if err != nil {
			return nil, err
		}
		res, err := matmulND(a2, b)
		if err != nil {
			return nil, err
		}
		return res.Squeeze(-2)
	}
	return matmulND(a, b)
}

// matmulND handles rank≥2 × rank≥2 with broadcast batch dims:
// out[b,i,j] = Σ_k a[b,i,k]·b[b,k,j]; broadcast batch dims stride 0.
// Transposed inputs use their swapped strides directly.
func matmulND[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.impl.sizes, b.impl.sizes
	am, ak := as[len(as)-2], as[len(as)-1]
	bk, bn := bs[len(bs)-2], bs[len(bs)-1]
	if ak != bk {
		return nil, fmt.Errorf("%w: matmul %v @ %v", ErrShapeMismatch, as, bs)
	}
	batch, err := broadcastShapes(as[:len(as)-2], bs[:len(bs)-2])
	if err != nil {
		return nil, err
	}
	outShape := append(append([]int{}, batch...), am, bn)
	aB := mapStrides(batch, as[:len(as)-2], a.impl.strides[:len(as)-2])
	bB := mapStrides(batch, bs[:len(bs)-2], b.impl.strides[:len(bs)-2])

	data := make([]T, product(outShape))
	d := mmDims{m: am, n: bn, k: ak, batch: batch, aBatch: aB, bBatch: bB,
		ao: a.impl.offset, bo: b.impl.offset,
		aM: a.impl.strides[len(as)-2], aK: a.impl.strides[len(as)-1],
		bN: b.impl.strides[len(bs)-1], bK: b.impl.strides[len(bs)-2]}
	switch ad := any(a.impl.data).(type) {
	case []float32:
		out, bd := any(data).([]float32), any(b.impl.data).([]float32)
		if !mmFast(out, ad, bd, d) {
			mmLoop(out, ad, bd, d)
		}
	case []float64:
		out, bd := any(data).([]float64), any(b.impl.data).([]float64)
		if !mmFast(out, ad, bd, d) {
			mmLoop(out, ad, bd, d)
		}
	case []int64:
		mmLoop(any(data).([]int64), ad, any(b.impl.data).([]int64), d)
	default:
		return nil, fmt.Errorf("%w: matmul not supported for bool", ErrShapeMismatch)
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	// setSizesAndStrides 不会失败：outShape 由合法 shape 拼接。
	_ = out.impl.setSizesAndStrides(outShape, nil)
	return out, nil
}

// mmDims carries the matmul loop geometry (element strides; 0 = broadcast).
type mmDims struct {
	m, n, k        int
	batch          []int
	aBatch, bBatch []int
	ao, bo         int
	aM, aK, bN, bK int
}

// mmLoop is the naive stride-aware triple loop over a numeric subset.
func mmLoop[F float32 | float64 | int64](out, ad, bd []F, d mmDims) {
	batchNumel := product(d.batch)
	idx := 0
	for flat := range batchNumel {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		for i := range d.m {
			for j := range d.n {
				var s F
				for k := range d.k {
					s += ad[ao+i*d.aM+k*d.aK] * bd[bo+j*d.bN+k*d.bK]
				}
				out[idx] = s
				idx++
			}
		}
	}
}

// dotFull computes the 1D·1D dot product.
func dotFull[T DType](a, b *tensorImpl[T]) (T, error) {
	switch ad := any(a.data).(type) {
	case []float32:
		return any(dotLoop(any(b.data).([]float32), ad, a.offset, b.offset, a.sizes[0], a.strides[0], b.strides[0])).(T), nil
	case []float64:
		return any(dotLoop(any(b.data).([]float64), ad, a.offset, b.offset, a.sizes[0], a.strides[0], b.strides[0])).(T), nil
	case []int64:
		return any(dotLoop(any(b.data).([]int64), ad, a.offset, b.offset, a.sizes[0], a.strides[0], b.strides[0])).(T), nil
	default:
		var zero T
		return zero, fmt.Errorf("%w: dot not supported for bool", ErrShapeMismatch)
	}
}

// dotLoop accumulates x[i·sa]·y[i·sb] over k elements.
func dotLoop[F float32 | float64 | int64](xs, ys []F, xo, yo, k, sx, sy int) F {
	var s F
	for i := range k {
		s += xs[xo+i*sx] * ys[yo+i*sy]
	}
	return s
}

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

// Dot is the method form of Dot.
func (a *Tensor[T]) Dot(b *Tensor[T]) (*Tensor[T], error) { return Dot(a, b) }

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

// AddMM is the method form of AddMM (torch Tensor.addmm(m1, m2, beta, alpha); the receiver is input).
func (input *Tensor[T]) AddMM(m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddMM(beta, alpha, m1, m2, input)
}

// scalarScaleCopy returns a contiguous copy of t with every element times s.
func scalarScaleCopy[T DType](t *Tensor[T], s T) *Tensor[T] {
	res := &Tensor[T]{impl: t.cloneImpl()}
	for i := range res.impl.data {
		res.impl.data[i] = arith[T]().mul(res.impl.data[i], s)
	}
	return res
}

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

// AddMV is the method form of AddMV (torch Tensor.addmv(mat, vec, beta, alpha); the receiver is input).
func (input *Tensor[T]) AddMV(mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddMV(input, mat, vec, beta, alpha)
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

// Outer is the method form of Outer.
func (a *Tensor[T]) Outer(b *Tensor[T]) (*Tensor[T], error) { return Outer(a, b) }
