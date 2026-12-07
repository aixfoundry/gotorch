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
	return record[T]("MatMul", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) { return matmulInto[T](a, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad[T](g, a, b) })
}

// MM is the 2D×2D shortcut of MatMul.
func MM[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.impl.sizes) != 2 || len(b.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: mm expects 2D operands, got %v and %v", ErrShapeMismatch, a.impl.sizes, b.impl.sizes)
	}
	return record[T]("MM", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) { return matmulInto[T](a, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad[T](g, a, b) })
}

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
		ga, err := matmulND[T](g2, transposed[T](b2))
		if err != nil {
			return nil, err
		}
		ga, err = sumToShape(ga, as)
		if err != nil {
			return nil, err
		}
		gbND, err := matmulND[T](transposed[T](g2), a)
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
		gaND, err := matmulND[T](b, g2)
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
		gbND, err := matmulND[T](transposed[T](a2), gu)
		if err != nil {
			return nil, err
		}
		gb, err := sumToShape(gbND, bs)
		if err != nil {
			return nil, err
		}
		return []*Tensor[T]{ga, gb}, nil
	default:
		ga, err := matmulND[T](g, transposed[T](b))
		if err != nil {
			return nil, err
		}
		gb, err := matmulND[T](transposed[T](a), g)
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
		res, err := matmulND[T](a, b2)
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
		res, err := matmulND[T](a2, b)
		if err != nil {
			return nil, err
		}
		return res.Squeeze(-2)
	}
	return matmulND[T](a, b)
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
	switch ad := any(a.impl.data).(type) {
	case []float32:
		mmLoop(any(data).([]float32), ad, any(b.impl.data).([]float32),
			mmDims{m: am, n: bn, k: ak, batch: batch, aBatch: aB, bBatch: bB,
				ao: a.impl.offset, bo: b.impl.offset,
				aM: a.impl.strides[len(as)-2], aK: a.impl.strides[len(as)-1],
				bN: b.impl.strides[len(bs)-1], bK: b.impl.strides[len(bs)-2]})
	case []float64:
		mmLoop(any(data).([]float64), ad, any(b.impl.data).([]float64),
			mmDims{m: am, n: bn, k: ak, batch: batch, aBatch: aB, bBatch: bB,
				ao: a.impl.offset, bo: b.impl.offset,
				aM: a.impl.strides[len(as)-2], aK: a.impl.strides[len(as)-1],
				bN: b.impl.strides[len(bs)-1], bK: b.impl.strides[len(bs)-2]})
	case []int64:
		mmLoop(any(data).([]int64), ad, any(b.impl.data).([]int64),
			mmDims{m: am, n: bn, k: ak, batch: batch, aBatch: aB, bBatch: bB,
				ao: a.impl.offset, bo: b.impl.offset,
				aM: a.impl.strides[len(as)-2], aK: a.impl.strides[len(as)-1],
				bN: b.impl.strides[len(bs)-1], bK: b.impl.strides[len(bs)-2]})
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
