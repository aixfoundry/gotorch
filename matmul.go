package gotorch

import "fmt"

// MatMul computes matrix multiplication with PyTorch semantics:
// 2D×2D, 2D×1D, 1D×2D (batch broadcast), 1D×1D (dot product), ND batched.
// 1D operands follow aten::matmul: a virtual batch dim is added/removed.
// Naive triple loop, stride-aware (transposed inputs need no contiguous copy).
func MatMul[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return matmulInto[T](a, b)
}

// MM is the 2D×2D shortcut of MatMul.
func MM[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.impl.sizes) != 2 || len(b.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: mm expects 2D operands, got %v and %v", ErrShapeMismatch, a.impl.sizes, b.impl.sizes)
	}
	return matmulInto[T](a, b)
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
	for flat := 0; flat < batchNumel; flat++ {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		for i := 0; i < d.m; i++ {
			for j := 0; j < d.n; j++ {
				var s F
				for k := 0; k < d.k; k++ {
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
	for i := 0; i < k; i++ {
		s += xs[xo+i*sx] * ys[yo+i*sy]
	}
	return s
}
