package gotorch

import (
	"fmt"
	"slices"
)

// MatMul computes matrix multiplication with PyTorch semantics:
// 2D×2D, 2D×1D, 1D×2D (batch broadcast), 1D×1D (dot product), ND batched.
// 1D operands follow aten::matmul: a virtual batch dim is added/removed.
// Naive triple loop, stride-aware (transposed inputs need no contiguous copy).
// Backward follows derivatives.yaml matmul: self: mm(grad, mat2.T); other:
// mm(mat1.T, grad), with 1D operands unsqueezed/squeezed to match the virtual
// batch-dim convention and batch-broadcast gradients run through sumToShape.
func MatMul[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.MatMul != nil {
		if out, handled, err := gpuDispatch2(a, b, GPUHook.MatMul); handled {
			return out, err
		}
	}
	return record("MatMul", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) { return matmulInto(a, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad(g, a, b) })
}

// MatMul is the method form of MatMul.
func (a *Tensor[T]) MatMul(b *Tensor[T]) (*Tensor[T], error) { return MatMul(a, b) }

// MM is the 2D×2D shortcut of MatMul.
func MM[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.Impl.Sizes) != 2 || len(b.Impl.Sizes) != 2 {
		return nil, fmt.Errorf("%w: mm expects 2D operands, got %v and %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	return record("MM", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) { return matmulInto(a, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad(g, a, b) })
}

// MM is the method form of MM.
func (a *Tensor[T]) MM(b *Tensor[T]) (*Tensor[T], error) { return MM(a, b) }

// matmulGrad computes (gradA, gradB) per matmul semantics, mirroring the
// virtual 1D handling of matmulInto. create_graph 分支把每个 matmulND 内核
// 调用换成 recorded MatMul（matmulInto 同内核同形状 → 值逐位一致），sumToShape
// 换 recorded 变体。
func matmulGrad[T DType](g, a, b *Tensor[T]) ([]*Tensor[T], error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	switch {
	case len(as) == 1 && len(bs) == 1:
		// dot: d/da = grad * b, d/db = grad * a
		if graphingBackward() {
			ga, err := b.Mul(g)
			if err != nil {
				return nil, err
			}
			gb, err := a.Mul(g)
			return []*Tensor[T]{ga, gb}, err
		}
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
		ga, err := recordedMatmul(g2, transposed(b2))
		if err != nil {
			return nil, err
		}
		ga, err = sumShapeG(ga, as)
		if err != nil {
			return nil, err
		}
		gbND, err := recordedMatmul(transposed(g2), a)
		if err != nil {
			return nil, err
		}
		gb, err := sumShapeG(gbND, bs)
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
		gaND, err := recordedMatmul(b, g2)
		if err != nil {
			return nil, err
		}
		gaSq, err := gaND.Squeeze(-1)
		if err != nil {
			return nil, err
		}
		ga, err := sumShapeG(gaSq, as)
		if err != nil {
			return nil, err
		}
		gu, err := g.Unsqueeze(-2)
		if err != nil {
			return nil, err
		}
		gbND, err := recordedMatmul(transposed(a2), gu)
		if err != nil {
			return nil, err
		}
		gb, err := sumShapeG(gbND, bs)
		if err != nil {
			return nil, err
		}
		return []*Tensor[T]{ga, gb}, nil
	default:
		ga, err := recordedMatmul(g, transposed(b))
		if err != nil {
			return nil, err
		}
		gb, err := recordedMatmul(transposed(a), g)
		if err != nil {
			return nil, err
		}
		// 批维广播：梯度 sum 回各输入批形状。
		ga, err = sumShapeG(ga, as)
		if err != nil {
			return nil, err
		}
		gb, err = sumShapeG(gb, bs)
		if err != nil {
			return nil, err
		}
		return []*Tensor[T]{ga, gb}, nil
	}
}

// recordedMatmul runs the matmul kernel, recording a MatMul node in
// create_graph mode (matmulInto routes same-shape/2D calls to the identical
// matmulND kernel, so values are bitwise equal to the direct kernel call).
func recordedMatmul[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if !graphingBackward() {
		return matmulND(a, b)
	}
	return MatMul(a, b)
}

// sumShapeG dispatches gradient shape reduction: raw sumToShape on the
// zero-overhead path, recorded variant in create_graph mode.
func sumShapeG[T DType](g *Tensor[T], sizes []int) (*Tensor[T], error) {
	if graphingBackward() {
		return sumToShapeG(g, sizes)
	}
	return sumToShape(g, sizes)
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
	n := len(t.Impl.Sizes)
	if graphingBackward() && requiresGradOf(t) {
		// create_graph：内部视图的 impl 不带 GradFn，直接切片会让二阶链
		// 断在 record 的 anyRequiresGrad 上——经 recorded Transpose 建节点
		//（同一视图、值逐位一致；普通前向/反向不受影响）。
		if r, err := t.Transpose(n-2, n-1); err == nil {
			return r
		}
	}
	return t.withDimsSwapped(n-2, n-1)
}

// halfDecodeTo widens half-flavor data into dst element-by-element (exact
// f16/bf16→f32; logical index order is preserved so strides stay valid).
func halfDecodeTo[T DType](src []T, dst []float32) {
	switch x := any(src).(type) {
	case []Float16:
		for i, v := range x {
			dst[i] = v.Float32()
		}
	case []BFloat16:
		for i, v := range x {
			dst[i] = v.Float32()
		}
	default:
		for i, v := range src {
			dst[i] = float32(asFloat64(v))
		}
	}
}

// halfEncodeFrom RNE-encodes f32 values into the half-flavor dst.
func halfEncodeFrom[T DType](dst []T, src []float32) {
	switch x := any(dst).(type) {
	case []Float16:
		for i, v := range src {
			x[i] = F16(v)
		}
	case []BFloat16:
		for i, v := range src {
			x[i] = BF16(v)
		}
	default:
		for i, v := range src {
			dst[i] = any(v).(T)
		}
	}
}

// decodeF32Tensor widens a half-flavor tensor into an f32 tensor with the
// same shape/strides (decode is exact; f32 kernels consume it directly).
func decodeF32Tensor[T DType](t *Tensor[T]) *Tensor[float32] {
	dst := make([]float32, len(t.Impl.Data))
	halfDecodeTo(t.Impl.Data, dst)
	out := &Tensor[float32]{Impl: &TensorImpl[float32]{Data: dst}}
	// setSizesAndStrides 不会失败：sizes/strides 复制自合法源。
	_ = out.Impl.SetSizesAndStrides(t.Impl.Sizes, t.Impl.Strides)
	out.Impl.Offset = t.Impl.Offset
	return out
}

// encodeFromF32Tensor RNE-encodes an f32 tensor into the half flavor T
// （单次编码——torch half 内核的收口惯例）。
func encodeFromF32Tensor[T DType](t *Tensor[float32]) (*Tensor[T], error) {
	dst := make([]T, len(t.Impl.Data))
	halfEncodeFrom(dst, t.Impl.Data)
	return tensorFrom(dst, t.Impl.Sizes)
}

// matmulInto normalizes 1D operands per aten::matmul then runs the ND kernel.
func matmulInto[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	if len(as) == 1 && len(bs) == 1 {
		if as[0] != bs[0] {
			return nil, fmt.Errorf("%w: dot %v · %v", ErrShapeMismatch, as, bs)
		}
		v, err := dotFull(a.Impl, b.Impl)
		if err != nil {
			return nil, err
		}
		return scalarTensor(v), nil
	}
	if len(bs) == 1 {
		// ND @ 1D: b 视作 [k,1]，结果挤掉末维。
		if isHalfT[T]() {
			// torch half mv/matemul ND×1D 内核：逐元素 T 域乘（每积 RNE）
			// 后按行 f32 顺序累计、单次编码（2.4.0 探针 mul+sum 模型逐位
			// 一致；f32 GEMV 模型 128 值 39 位差）。f32/f64 维持挤维 GEMM。
			return matvecHalf(a, b)
		}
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

// matvecHalf is the half-flavor ND@1D product (torch mv kernel: per-element
// T-domain multiply, then an f32-sequential row accumulation encoded once).
func matvecHalf[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	mul := arith[T]().mul
	n := len(a.Impl.Sizes)
	k := a.Impl.Sizes[n-1]
	outer := a.Impl.Numel / k
	out := make([]T, outer)
	ad, bd := a.Impl.Data, b.Impl.Data
	sa := a.Impl.Strides
	bo, sb := b.Impl.Offset, b.Impl.Strides[0]
	idx := make([]int, n-1)
	for o := range outer {
		base := a.Impl.Offset
		for j := range n - 1 {
			base += idx[j] * sa[j]
		}
		var acc float32
		for i := range k {
			acc += float32(asFloat64(mul(ad[base+i*sa[n-1]], bd[bo+i*sb])))
		}
		out[o] = fromFloat64[T](float64(acc))
		for j := n - 2; j >= 0; j-- {
			idx[j]++
			if idx[j] < a.Impl.Sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	return tensorFrom(out, a.Impl.Sizes[:n-1])
}

// matmulND handles rank≥2 × rank≥2 with broadcast batch dims:
// out[b,i,j] = Σ_k a[b,i,k]·b[b,k,j]; broadcast batch dims stride 0.
// Transposed inputs use their swapped strides directly.
func matmulND[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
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
	aB := mapStrides(batch, as[:len(as)-2], a.Impl.Strides[:len(as)-2])
	bB := mapStrides(batch, bs[:len(bs)-2], b.Impl.Strides[:len(bs)-2])

	data := make([]T, product(outShape))
	d := mmDims{m: am, n: bn, k: ak, batch: batch, aBatch: aB, bBatch: bB,
		ao: a.Impl.Offset, bo: b.Impl.Offset,
		aM: a.Impl.Strides[len(as)-2], aK: a.Impl.Strides[len(as)-1],
		bN: b.Impl.Strides[len(bs)-1], bK: b.Impl.Strides[len(bs)-2]}
	switch ad := any(a.Impl.Data).(type) {
	case []float32:
		out, bd := any(data).([]float32), any(b.Impl.Data).([]float32)
		if !mmParallel(out, ad, bd, d) && !mmFast(out, ad, bd, d) {
			mmLoop(out, ad, bd, d)
		}
	case []float64:
		out, bd := any(data).([]float64), any(b.Impl.Data).([]float64)
		if !mmParallel(out, ad, bd, d) && !mmFast(out, ad, bd, d) {
			mmLoop(out, ad, bd, d)
		}
	case []int64:
		out, bd := any(data).([]int64), any(b.Impl.Data).([]int64)
		if !mmParallel(out, ad, bd, d) {
			mmLoop(out, ad, bd, d)
		}
	case []Float16, []BFloat16:
		// torch CPU half matmul = decode→f32 GEMM→RNE encode（2.4.0 探针：
		// 2D/batched/broadcast 连续操作数逐位一致；转置/大 k 时 torch 内部
		// 分块累加有 ≤1 ulp 差异，见交付报告）。f32 GEMM 复用 mmFast/mmLoop。
		a32 := make([]float32, len(a.Impl.Data))
		halfDecodeTo(a.Impl.Data, a32)
		b32 := make([]float32, len(b.Impl.Data))
		halfDecodeTo(b.Impl.Data, b32)
		out32 := make([]float32, len(data))
		if !mmParallel(out32, a32, b32, d) && !mmFast(out32, a32, b32, d) {
			mmLoop(out32, a32, b32, d)
		}
		halfEncodeFrom(data, out32)
	default:
		return nil, fmt.Errorf("%w: matmul not supported for bool", ErrShapeMismatch)
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	// setSizesAndStrides 不会失败：outShape 由合法 shape 拼接。
	_ = out.Impl.SetSizesAndStrides(outShape, nil)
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
	mmLoopRange(out, ad, bd, d, 0, product(d.batch)*d.m)
}

// dotFull computes the 1D·1D dot product.
func dotFull[T DType](a, b *TensorImpl[T]) (T, error) {
	switch ad := any(a.Data).(type) {
	case []float32:
		return any(dotLoop(any(b.Data).([]float32), ad, a.Offset, b.Offset, a.Sizes[0], a.Strides[0], b.Strides[0])).(T), nil
	case []float64:
		return any(dotLoop(any(b.Data).([]float64), ad, a.Offset, b.Offset, a.Sizes[0], a.Strides[0], b.Strides[0])).(T), nil
	case []int64:
		return any(dotLoop(any(b.Data).([]int64), ad, a.Offset, b.Offset, a.Sizes[0], a.Strides[0], b.Strides[0])).(T), nil
	case []Float16, []BFloat16:
		// half：decode→f32 累计→RNE 编码（探针：torch.half dot 200 值逐位一致）。
		a32 := make([]float32, len(a.Data))
		halfDecodeTo(a.Data, a32)
		b32 := make([]float32, len(b.Data))
		halfDecodeTo(b.Data, b32)
		return fromFloat64[T](float64(dotLoop(b32, a32, a.Offset, b.Offset, a.Sizes[0], a.Strides[0], b.Strides[0]))), nil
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
	if len(a.Impl.Sizes) != 1 || len(b.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: dot expects 1-D operands, got %v and %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	if a.Impl.Sizes[0] != b.Impl.Sizes[0] {
		return nil, fmt.Errorf("%w: dot %v · %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	return record("Dot", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			v, err := dotFull(a.Impl, b.Impl)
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
			mmSizes = mm.Impl.Sizes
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
			gi, err = sumToShape(gi, input.Impl.Sizes)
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
	res := &Tensor[T]{Impl: t.CloneImpl()}
	for i := range res.Impl.Data {
		res.Impl.Data[i] = arith[T]().mul(res.Impl.Data[i], s)
	}
	return res
}

// AddMV computes beta*input + alpha*(mat@vec) (aten::addmv). mat is 2-D,
// vec is 1-D and input is broadcast against the [n] result (so a scalar or an
// [n] tensor works). Backward: input: beta*grad, mat: alpha*grad⊗vec,
// vec: alpha*matᵀ@grad.
func AddMV[T DType](input, mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if len(mat.Impl.Sizes) != 2 || len(vec.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: addmv expects 2-D mat and 1-D vec, got %v and %v", ErrShapeMismatch, mat.Impl.Sizes, vec.Impl.Sizes)
	}
	if mat.Impl.Sizes[1] != vec.Impl.Sizes[0] {
		return nil, fmt.Errorf("%w: addmv mat %v @ vec %v", ErrShapeMismatch, mat.Impl.Sizes, vec.Impl.Sizes)
	}
	var mmSizes []int
	return record("AddMV", []*Tensor[T]{input, mat, vec},
		func() (*Tensor[T], error) {
			mm, err := matmulInto(mat, vec)
			if err != nil {
				return nil, err
			}
			mmSizes = mm.Impl.Sizes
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
			gi, err = sumToShape(gi, input.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gi, grads[0], grads[1]}, nil
		},
		// jvp：α·(tM@v + M@tv) + β·t_input（input 广播侧 expand 到输出
		// 形状；β=0 沿 forward 不读 input——jvpAffineMM 同款）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			mmTan, err := jvpMMTangent(tans[1], ins[1], tans[2], ins[2])
			if err != nil {
				return nil, err
			}
			ti := tans[0]
			if ti != nil && !slices.Equal(ti.Impl.Sizes, o.Impl.Sizes) {
				ti = broadcastTensor(o.Impl.Sizes, ti)
			}
			return jvpAffineMM(mmTan, ti, beta, alpha, o)
		})
}

// AddMV is the method form of AddMV (torch Tensor.addmv(mat, vec, beta, alpha); the receiver is input).
func (input *Tensor[T]) AddMV(mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddMV(input, mat, vec, beta, alpha)
}

// Outer returns the 1-D×1-D outer product as a 2-D [n,m] tensor
// (aten::outer). Backward: d/da = grad @ b, d/db = gradᵀ @ a.
func Outer[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.Impl.Sizes) != 1 || len(b.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: outer expects 1-D operands, got %v and %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	n, m := a.Impl.Sizes[0], b.Impl.Sizes[0]
	return record("Outer", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			av := make([]T, n)
			bv := make([]T, m)
			i := 0
			for v := range a.IterSeq() {
				av[i] = v
				i++
			}
			i = 0
			for v := range b.IterSeq() {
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
			for v := range a.IterSeq() {
				av[i] = v
				i++
			}
			i = 0
			for v := range b.IterSeq() {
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

// Mv computes matrix-vector product mat[n,m] @ vec[m] -> [n]
// (aten::mv). 与 MatMul 的 2D×1D 路径同核（探针钉：torch.mv 就是 matmul
// 的 2D×1D 特化，可微性沿 Matmul：mat: g⊗vec, vec: matᵀ@g）。非 2D/1D
// 形状直接报错（torch: "size mismatch, got input (n), mat (n×m), vec (k)"）。
func Mv[T DType](mat, vec *Tensor[T]) (*Tensor[T], error) {
	if len(mat.Impl.Sizes) != 2 || len(vec.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: mv expects 2-D mat and 1-D vec, got %v and %v", ErrShapeMismatch, mat.Impl.Sizes, vec.Impl.Sizes)
	}
	if mat.Impl.Sizes[1] != vec.Impl.Sizes[0] {
		return nil, fmt.Errorf("%w: size mismatch, got input (%d), mat %v, vec (%d)", ErrShapeMismatch, vec.Impl.Sizes[0], mat.Impl.Sizes, mat.Impl.Sizes[1])
	}
	return record("Mv", []*Tensor[T]{mat, vec},
		func() (*Tensor[T], error) { return matmulInto(mat, vec) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad(g, mat, vec) })
}

// Mv is the method form of Mv.
func (mat *Tensor[T]) Mv(vec *Tensor[T]) (*Tensor[T], error) { return Mv(mat, vec) }

// ConjPhysical returns the physically materialized complex conjugate
// (aten::conj_physical). 与 Conj（torch conj 视图语义）不同：物理版总是
// 物化新张量（real 输入也返回拷贝，torch 探针 data_ptr 不同），backward
// 同为 grad.conj_physical()（derivatives.yaml: _conj_physical self:
// grad.conj_physical()——对 real 恒等）。
func ConjPhysical[T DType](z *Tensor[T]) (*Tensor[T], error) {
	return record("ConjPhysical", []*Tensor[T]{z},
		func() (*Tensor[T], error) {
			out, err := unary(z, conjVal[T])
			if err != nil {
				return nil, err
			}
			// unary 对 real conjVal 恒等但已物化新存储；确保非视图：再拷贝一次防御 z 非连续。
			return out.Contiguous(), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc, err := unary(g.Contiguous(), conjVal[T])
			return []*Tensor[T]{gc}, err
		})
}

// ConjPhysical is the method form of ConjPhysical.
func (z *Tensor[T]) ConjPhysical() (*Tensor[T], error) { return ConjPhysical(z) }

// ConjPhysicalInplace writes conj(z) back into z (aten::conj_physical_,
// variants: function, method). in-place 写数据不挂图（版本计数由调用方
// foreach 家族同款规则处理；本 lane 无 bump 钩子，与 ForeachAddInplace 一致）。
func ConjPhysicalInplace[T DType](z *Tensor[T]) error {
	out, err := unary(z, conjVal[T])
	if err != nil {
		return err
	}
	forEachWrite(z, out)
	return nil
}

// ConjPhysicalInplace is the method form of ConjPhysicalInplace.
func (z *Tensor[T]) ConjPhysicalInplace() error { return ConjPhysicalInplace(z) }

// Bmm multiplies batched 3-D matrices [b,n,m]@[b,m,p] → [b,n,p]
// (aten::bmm). Batch dims must match exactly（torch bmm 无广播）。Backward
// 沿 matmulGrad ND 路径（grad[i] = g@bᵀ / aᵀ@g，批广播 sumToShape 退化为直通）。
func Bmm[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.Impl.Sizes) != 3 || len(b.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: batch1 must be a 3D tensor, batch2 must be a 3D tensor, got %v and %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	if a.Impl.Sizes[0] != b.Impl.Sizes[0] || a.Impl.Sizes[2] != b.Impl.Sizes[1] {
		return nil, fmt.Errorf("%w: expected size for first two dimensions of batch2 tensor to be: [%d, %d] but got: [%d, %d]", ErrShapeMismatch, a.Impl.Sizes[0], a.Impl.Sizes[2], b.Impl.Sizes[0], b.Impl.Sizes[1])
	}
	// GPU 驻留分发（MatMul 同款钩子；批量路径在 dispatchMMBatched）——
	// 无分发时 CPU 内核裸读 Data，驻留输入 panic（parity sweep bmm 钉）。
	if GPUHook != nil && GPUHook.MatMul != nil {
		if out, handled, err := gpuDispatch2(a, b, GPUHook.MatMul); handled {
			return out, err
		}
	}
	return record("Bmm", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) { return matmulND(a, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad(g, a, b) })
}

// Bmm is the method form of Bmm.
func (a *Tensor[T]) Bmm(b *Tensor[T]) (*Tensor[T], error) { return Bmm(a, b) }

// addmmScaled computes alpha·(mat1@mat2) + beta·input with the Addr probe
// semantics: beta=0 skips the input read entirely (NaN input does not
// propagate; input never joins the recorded graph). input broadcasts against
// the matmul result shape.
func addmmScaled[T DType](input, m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if isHalfT[T]() {
		// torch half addmm：beta·input + alpha·(gemm) 全程 f32 单次编码
		//（2.4.0 探针 f32 域模型逐位一致；T 域逐步缩放+加的双舍入 8/56 位差）。
		mmf, err := matmulND(decodeF32Tensor(m1), decodeF32Tensor(m2))
		if err != nil {
			return nil, err
		}
		return addmmScaledF32Half(mmf, input, beta, alpha)
	}
	mm, err := matmulInto(m1, m2)
	if err != nil {
		return nil, err
	}
	acc, err := unary(mm, func(v T) T { return arith[T]().mul(alpha, v) })
	if err != nil {
		return nil, err
	}
	if beta == zeroTyped[T]() {
		return acc, nil
	}
	scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
	if err != nil {
		return nil, err
	}
	return acc.Add(scaled)
}

// addmmScaledF32Half applies alpha·acc + beta·input in the f32 domain (input
// broadcasts against acc) and RNE-encodes once — the shared tail of the
// fused half addmm/addmv forwards.
func addmmScaledF32Half[T DType](acc *Tensor[float32], input *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	af := float32(asFloat64(alpha))
	scaled, err := unary(acc, func(v float32) float32 { return af * v })
	if err != nil {
		return nil, err
	}
	if beta == zeroTyped[T]() {
		return encodeFromF32Tensor[T](scaled)
	}
	bf := float32(asFloat64(beta))
	ins, err := unary(decodeF32Tensor(input), func(v float32) float32 { return bf * v })
	if err != nil {
		return nil, err
	}
	sum, err := scaled.Add(ins)
	if err != nil {
		return nil, err
	}
	return encodeFromF32Tensor[T](sum)
}

// Addmm computes beta·input + alpha·(mat1@mat2) (aten::addmm, torch
// functional order: input first). beta=0 不读 input；input 对 mm 结果广播。
// Backward 三向：mat1/mat2 走 alpha 缩放后的 matmul 梯度，input 拿 beta·grad
// （beta=0 时 input 完全不进图，梯度恒零——探针钉）。
func Addmm[T DType](input, m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	var mmSizes []int
	return record("Addmm", []*Tensor[T]{m1, m2, input},
		func() (*Tensor[T], error) {
			mm, err := matmulInto(m1, m2)
			if err != nil {
				return nil, err
			}
			mmSizes = mm.Impl.Sizes
			return addmmScaled(input, m1, m2, beta, alpha)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gmm, err := sumShapeG(g, mmSizes)
			if err != nil {
				return nil, err
			}
			gAlpha, err := gmm.MulS(alpha)
			if err != nil {
				return nil, err
			}
			grads, err := matmulGrad(gAlpha, m1, m2)
			if err != nil {
				return nil, err
			}
			gib, err := g.MulS(beta)
			if err != nil {
				return nil, err
			}
			gi, err := sumShapeG(gib, input.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{grads[0], grads[1], gi}, nil
		},
		// jvp：α·(t1@m2 + m1@t2) + β·t_input；β=0 沿 forward 不读 input
		//（探针钉：input 切线不传播，NaN 不入）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			mmTan, err := jvpMMTangent(tans[0], ins[0], tans[1], ins[1])
			if err != nil {
				return nil, err
			}
			return jvpAffineMM(mmTan, tans[2], beta, alpha, o)
		})
}

// Addmm is the method form of Addmm (torch Tensor.addmm(mat1, mat2, ·)).
func (input *Tensor[T]) Addmm(m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return Addmm(input, m1, m2, beta, alpha)
}

// AddmmInplace writes beta·input + alpha·(mat1@mat2) back into input
// (aten::addmm_). 输出 shape 必须等于 input（torch in-place 契约），图安全
// 沿 inplaceGuard 判据。
func AddmmInplace[T DType](input, m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return inplaceWrite("addmm_", input, func() (*Tensor[T], error) {
		return addmmScaled(input, m1, m2, beta, alpha)
	})
}

// AddmmInplace is the method form of AddmmInplace.
func (input *Tensor[T]) AddmmInplace(m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddmmInplace(input, m1, m2, beta, alpha)
}

// batchedMatmulStack reduces [b,n,m] batch products by summation to [n,m]
// (aten::addbmm core): out = Σ_b a[b]@b[b].
func batchedMatmulStack[T DType](b1, b2 *Tensor[T]) (*Tensor[T], error) {
	mm, err := matmulND(b1, b2)
	if err != nil {
		return nil, err
	}
	return mm.Sum(0)
}

// Addbmm computes beta·input + alpha·Σ_b (b1[b]@b2[b]) (aten::addbmm):
// 批乘逐批求和降维，input [n,m]（或可广播的更小 rank）对 [n,m] 广播。
// beta=0 不读 input。Backward：b1[b] += α·g@b2ᵀ[b]、b2[b] += α·b1ᵀ[b]@g
// （沿批展开的 matmul 梯度再求和），input 拿 beta·grad。
func Addbmm[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if len(b1.Impl.Sizes) != 3 || len(b2.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: batch1 must be a 3D tensor, batch2 must be a 3D tensor, got %v and %v", ErrShapeMismatch, b1.Impl.Sizes, b2.Impl.Sizes)
	}
	if b1.Impl.Sizes[0] != b2.Impl.Sizes[0] || b1.Impl.Sizes[2] != b2.Impl.Sizes[1] {
		return nil, fmt.Errorf("%w: expected size for first two dimensions of batch2 tensor to be: [%d, %d] but got: [%d, %d]", ErrShapeMismatch, b1.Impl.Sizes[0], b1.Impl.Sizes[2], b2.Impl.Sizes[0], b2.Impl.Sizes[1])
	}
	// torch addbmm 要求 input expand 到 [n,m]：rank > 2 直接报 expand 错误（探针钉）。
	if len(input.Impl.Sizes) > 2 {
		return nil, fmt.Errorf("%w: expand %v with size [%d, %d]: the number of sizes provided (%d) must be greater or equal to the number of dimensions in the tensor (%d)", ErrShapeMismatch, input.Impl.Sizes, b1.Impl.Sizes[1], b2.Impl.Sizes[2], 2, len(input.Impl.Sizes))
	}
	return record("Addbmm", []*Tensor[T]{b1, b2, input},
		func() (*Tensor[T], error) {
			stack, err := batchedMatmulStack(b1, b2)
			if err != nil {
				return nil, err
			}
			acc, err := unary(stack, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			if beta == zeroTyped[T]() {
				return acc, nil
			}
			scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
			if err != nil {
				return nil, err
			}
			return acc.Add(scaled)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gAlpha, err := g.MulS(alpha)
			if err != nil {
				return nil, err
			}
			// g [n,m] 对每批展开为 gᵀ 批视图，matmulGrad 逐批算完再 sum 回。
			batch := b1.Impl.Sizes[0]
			ge, err := gAlpha.Unsqueeze(0)
			if err != nil {
				return nil, err
			}
			ge, err = ge.Expand(batch, ge.Impl.Sizes[len(ge.Impl.Sizes)-2], ge.Impl.Sizes[len(ge.Impl.Sizes)-1])
			if err != nil {
				return nil, err
			}
			g1, err := matmulGrad(ge, b1, b2)
			if err != nil {
				return nil, err
			}
			gb1, err := sumShapeG(g1[0], b1.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			gb2, err := sumShapeG(g1[1], b2.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			gib, err := g.MulS(beta)
			if err != nil {
				return nil, err
			}
			gi, err := sumShapeG(gib, input.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gb1, gb2, gi}, nil
		},
		// jvp：α·Σ_b(t1@b2 + b1@t2) + β·t_input（批乘求和沿 forward 的
		// Bmm→Sum(0) 复合；β=0 不读 input）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			if isHalfT[T]() {
				// torch half addbmm：切线走 forward 同款 f32 域 gemm+缩放
				// 单次编码（避免复合逐 RNE 的 ulp 漂移，探针 1 ulp @ |17|）。
				var acc32 *Tensor[float32]
				for _, e := range [2]struct{ t, m *Tensor[T] }{{tans[0], ins[1]}, {ins[0], tans[1]}} {
					if e.t == nil {
						continue
					}
					s, err := matmulND(decodeF32Tensor(e.t), decodeF32Tensor(e.m))
					if err != nil {
						return nil, err
					}
					s, err = s.Sum(0)
					if err != nil {
						return nil, err
					}
					if acc32 == nil {
						acc32 = s
					} else {
						acc32, err = AddTo(acc32, acc32, s)
						if err != nil {
							return nil, err
						}
					}
				}
				if acc32 == nil {
					return jvpAffineMM(nil, tans[2], beta, alpha, o)
				}
				if tans[2] == nil {
					af := float32(asFloat64(alpha))
					scaled, err := unary(acc32, func(v float32) float32 { return af * v })
					if err != nil {
						return nil, err
					}
					return encodeFromF32Tensor[T](scaled)
				}
				return addmmScaledF32Half(acc32, tans[2], beta, alpha)
			}
			var mmTan *Tensor[T]
			acc := func(s *Tensor[T]) error {
				if s == nil {
					return nil
				}
				if mmTan == nil {
					mmTan = s
					return nil
				}
				var err error
				mmTan, err = mmTan.Add(s)
				return err
			}
			if tans[0] != nil {
				s, err := Bmm(tans[0], ins[1])
				if err != nil {
					return nil, err
				}
				s, err = s.Sum(0)
				if err != nil {
					return nil, err
				}
				if err := acc(s); err != nil {
					return nil, err
				}
			}
			if tans[1] != nil {
				s, err := Bmm(ins[0], tans[1])
				if err != nil {
					return nil, err
				}
				s, err = s.Sum(0)
				if err != nil {
					return nil, err
				}
				if err := acc(s); err != nil {
					return nil, err
				}
			}
			return jvpAffineMM(mmTan, tans[2], beta, alpha, o)
		})
}

// Addbmm is the method form of Addbmm (torch Tensor.addbmm(batch1, batch2, ·)).
func (input *Tensor[T]) Addbmm(b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return Addbmm(input, b1, b2, beta, alpha)
}

// AddbmmInplace writes beta·input + alpha·Σ_b (b1[b]@b2[b]) back into input
// (aten::addbmm_). 结果 shape 必须等于 input。
func AddbmmInplace[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return inplaceWrite("addbmm_", input, func() (*Tensor[T], error) {
		return Addbmm(input, b1, b2, beta, alpha)
	})
}

// AddbmmInplace is the method form of AddbmmInplace.
func (input *Tensor[T]) AddbmmInplace(b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddbmmInplace(input, b1, b2, beta, alpha)
}

// baddbmmScaled computes beta·input + alpha·(b1@b2) batchwise ([b,n,p]).
func baddbmmScaled[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if isHalfT[T]() {
		// torch half baddbmm：f32 批 GEMM + f32 域缩放组合，单次编码
		//（2.4.0 探针 f32 域模型逐位一致；T 域复合双舍入 ≤11 ulp）。
		mmf, err := matmulND(decodeF32Tensor(b1), decodeF32Tensor(b2))
		if err != nil {
			return nil, err
		}
		return addmmScaledF32Half(mmf, input, beta, alpha)
	}
	mm, err := matmulND(b1, b2)
	if err != nil {
		return nil, err
	}
	acc, err := unary(mm, func(v T) T { return arith[T]().mul(alpha, v) })
	if err != nil {
		return nil, err
	}
	if beta == zeroTyped[T]() {
		return acc, nil
	}
	scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
	if err != nil {
		return nil, err
	}
	return acc.Add(scaled)
}

// Baddbmm computes beta·input + alpha·(b1@b2) batchwise (aten::baddbmm):
// input [b,n,p]（或可广播 [1,n,p]/[n,p]）对批结果广播。beta=0 不读 input。
// Backward 三向沿批 matmul 梯度（b1: α·g@b2ᵀ、b2: α·b1ᵀ@g、input: β·grad）。
func Baddbmm[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if len(b1.Impl.Sizes) != 3 || len(b2.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: batch1 must be a 3D tensor, batch2 must be a 3D tensor, got %v and %v", ErrShapeMismatch, b1.Impl.Sizes, b2.Impl.Sizes)
	}
	if b1.Impl.Sizes[0] != b2.Impl.Sizes[0] || b1.Impl.Sizes[2] != b2.Impl.Sizes[1] {
		return nil, fmt.Errorf("%w: expected size for first two dimensions of batch2 tensor to be: [%d, %d] but got: [%d, %d]", ErrShapeMismatch, b1.Impl.Sizes[0], b1.Impl.Sizes[2], b2.Impl.Sizes[0], b2.Impl.Sizes[1])
	}
	return record("Baddbmm", []*Tensor[T]{b1, b2, input},
		func() (*Tensor[T], error) { return baddbmmScaled(input, b1, b2, beta, alpha) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gAlpha, err := g.MulS(alpha)
			if err != nil {
				return nil, err
			}
			grads, err := matmulGrad(gAlpha, b1, b2)
			if err != nil {
				return nil, err
			}
			gib, err := g.MulS(beta)
			if err != nil {
				return nil, err
			}
			gi, err := sumShapeG(gib, input.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{grads[0], grads[1], gi}, nil
		},
		// jvp：α·(t1@b2 + b1@t2) + β·t_input（β=0 不读 input）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			mmTan, err := jvpMMTangent(tans[0], ins[0], tans[1], ins[1])
			if err != nil {
				return nil, err
			}
			return jvpAffineMM(mmTan, tans[2], beta, alpha, o)
		})
}

// Baddbmm is the method form of Baddbmm (torch Tensor.baddbmm(batch1, batch2, ·)).
func (input *Tensor[T]) Baddbmm(b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return Baddbmm(input, b1, b2, beta, alpha)
}

// BaddbmmInplace writes beta·input + alpha·(b1@b2) back into input
// (aten::baddbmm_). 结果 shape 必须等于 input。
func BaddbmmInplace[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return inplaceWrite("baddbmm_", input, func() (*Tensor[T], error) {
		return baddbmmScaled(input, b1, b2, beta, alpha)
	})
}

// BaddbmmInplace is the method form of BaddbmmInplace.
func (input *Tensor[T]) BaddbmmInplace(b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return BaddbmmInplace(input, b1, b2, beta, alpha)
}

// Addmv computes beta·input + alpha·(mat@vec) (aten::addmv, torch
// functional order: input first). beta=0 不读 input。Backward：mat:
// α·g⊗vec、vec: α·matᵀ@g、input: β·grad。
func Addmv[T DType](input, mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if len(mat.Impl.Sizes) != 2 || len(vec.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: addmv expects 2-D mat and 1-D vec, got %v and %v", ErrShapeMismatch, mat.Impl.Sizes, vec.Impl.Sizes)
	}
	if mat.Impl.Sizes[1] != vec.Impl.Sizes[0] {
		return nil, fmt.Errorf("%w: size mismatch, got input (%d), mat %v, vec (%d)", ErrShapeMismatch, vec.Impl.Sizes[0], mat.Impl.Sizes, mat.Impl.Sizes[1])
	}
	return record("Addmv", []*Tensor[T]{mat, vec, input},
		func() (*Tensor[T], error) {
			if isHalfT[T]() {
				// torch half addmv：f32 gemv（非 mv 的 mul+sum 内核）+ f32 域
				// 缩放组合，单次编码（探针 ≤1 ulp）。显式顺序循环——mmFast 的
				// FMA 快路径随 GOEXPERIMENT 漂移，钉值需确定性。
				m32 := decodeF32Tensor(mat)
				v32 := decodeF32Tensor(vec)
				n, k := mat.Impl.Sizes[0], mat.Impl.Sizes[1]
				mv := make([]float32, n)
				for i := range n {
					var s float32
					for j := range k {
						s += m32.Impl.Data[m32.Impl.Offset+i*m32.Impl.Strides[0]+j*m32.Impl.Strides[1]] * v32.Impl.Data[v32.Impl.Offset+j*v32.Impl.Strides[0]]
					}
					mv[i] = s
				}
				mvs, err := tensorFrom(mv, []int{n})
				if err != nil {
					return nil, err
				}
				return addmmScaledF32Half(mvs, input, beta, alpha)
			}
			mv, err := matmulInto(mat, vec)
			if err != nil {
				return nil, err
			}
			acc, err := unary(mv, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			if beta == zeroTyped[T]() {
				return acc, nil
			}
			scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
			if err != nil {
				return nil, err
			}
			return acc.Add(scaled)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gAlpha, err := unary(g, func(v T) T { return arith[T]().mul(alpha, v) })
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
			gi, err = sumToShape(gi, input.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{grads[0], grads[1], gi}, nil
		})
}

// Addmv is the method form of Addmv (torch Tensor.addmv(mat, vec, ·)).
func (input *Tensor[T]) Addmv(mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return Addmv(input, mat, vec, beta, alpha)
}

// AddmvInplace writes beta·input + alpha·(mat@vec) back into input
// (aten::addmv_). 结果 shape 必须等于 input。
func AddmvInplace[T DType](input, mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return inplaceWrite("addmv_", input, func() (*Tensor[T], error) {
		if isHalfT[T]() {
			m32 := decodeF32Tensor(mat)
			v32 := decodeF32Tensor(vec)
			n, k := mat.Impl.Sizes[0], mat.Impl.Sizes[1]
			mv := make([]float32, n)
			for i := range n {
				var s float32
				for j := range k {
					s += m32.Impl.Data[m32.Impl.Offset+i*m32.Impl.Strides[0]+j*m32.Impl.Strides[1]] * v32.Impl.Data[v32.Impl.Offset+j*v32.Impl.Strides[0]]
				}
				mv[i] = s
			}
			mvs, err := tensorFrom(mv, []int{n})
			if err != nil {
				return nil, err
			}
			return addmmScaledF32Half(mvs, input, beta, alpha)
		}
		mv, err := matmulInto(mat, vec)
		if err != nil {
			return nil, err
		}
		acc, err := unary(mv, func(v T) T { return arith[T]().mul(alpha, v) })
		if err != nil {
			return nil, err
		}
		if beta == zeroTyped[T]() {
			return acc, nil
		}
		scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
		if err != nil {
			return nil, err
		}
		return acc.Add(scaled)
	})
}

// AddmvInplace is the method form of AddmvInplace.
func (input *Tensor[T]) AddmvInplace(mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddmvInplace(input, mat, vec, beta, alpha)
}

// ChainMatmul multiplies 2-D matrices in DP-optimal association
// (aten::chain_matmul; torch deprecated in favor of linalg.multi_dot —
// 该先例在 linalg.go MultiDot，本函数是 torch 钉值等价薄壳；错误文案钉
// torch: "multi_dot(): tensors %d and %d with shapes ... cannot be
// multiplied"; 空表报 "expected at least 2 matrices")。
func ChainMatmul[T DType](mats []*Tensor[T]) (*Tensor[T], error) {
	if len(mats) < 2 {
		return nil, fmt.Errorf("%w: expected at least 2 matrices, got %d", ErrShapeMismatch, len(mats))
	}
	for i, m := range mats {
		if len(m.Impl.Sizes) != 2 {
			return nil, fmt.Errorf("%w: Tensor dimension is %d, expected 2 instead (matrix %d)", ErrShapeMismatch, len(m.Impl.Sizes), i)
		}
		if i > 0 && mats[i-1].Impl.Sizes[1] != m.Impl.Sizes[0] {
			return nil, fmt.Errorf("%w: multi_dot(): tensors %d and %d with shapes [%d, %d] and [%d, %d] cannot be multiplied", ErrShapeMismatch, i-1, i, mats[i-1].Impl.Sizes[0], mats[i-1].Impl.Sizes[1], m.Impl.Sizes[0], m.Impl.Sizes[1])
		}
	}
	return MultiDot(mats)
}

// ChainMatmul is the method form of ChainMatmul.
func (first *Tensor[T]) ChainMatmul(rest ...*Tensor[T]) (*Tensor[T], error) {
	return ChainMatmul(append([]*Tensor[T]{first}, rest...))
}

// Kron returns the Kronecker product of a and b (aten::kron). torch 探针钉
// 语义：rank 左对齐（短侧前导补 1），输出逐维两两相乘（无独立 batch 维——
// [2,3]⊗[3]→[2,9] 探针；0-dim 侧 = 值缩放）。实现为可微组合：a→view 插
// size-1 → expand(逐维积 shape)；b 同理错位 → mul → reshape（torch 探针
// kron grad = 梯度按块配对折回，等于 sumToShape 链语义）。
func Kron[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	if len(as) == 0 && len(bs) == 0 {
		// 0-dim ⊗ 0-dim = 标量乘积（探针 shape []，值 a₀·b₀）。
		return Mul(a, b)
	}
	rank := max(len(as), len(bs))
	// a 视图 (a0,1,a1,1,…)、b 视图 (1,b0,1,b1,…)：pair 交错布局，各维
	// expand 到 ai·bi 后逐位相乘即为克罗内克积的行主序展开。
	aV := make([]int, 0, 2*rank)
	bV := make([]int, 0, 2*rank)
	out := make([]int, 0, 2*rank)
	for i := range rank {
		ai := dimOr1(as, i, rank)
		bi := dimOr1(bs, i, rank)
		aV = append(aV, ai, 1)
		bV = append(bV, 1, bi)
		out = append(out, ai, bi)
	}
	av, err := a.leftPadReshape(aV)
	if err != nil {
		return nil, err
	}
	av, err = av.Expand(aV...)
	if err != nil {
		return nil, err
	}
	bv, err := b.leftPadReshape(bV)
	if err != nil {
		return nil, err
	}
	bv, err = bv.Expand(bV...)
	if err != nil {
		return nil, err
	}
	prod, err := av.Mul(bv)
	if err != nil {
		return nil, err
	}
	return prod.Reshape(flattenPairs(out)...)
}

// dimOr1 returns t's dim i counting from the left with size-1 padding for
// the short side (kron rank 对齐）。
func dimOr1(sizes []int, i, rank int) int {
	pad := rank - len(sizes)
	if i < pad {
		return 1
	}
	return sizes[i-pad]
}

// leftPadReshape reshapes t to sizes (前导补 1 后 numel 不变，纯重排).
func (t *Tensor[T]) leftPadReshape(sizes []int) (*Tensor[T], error) {
	return t.Reshape(sizes...)
}

// flattenPairs folds an interleaved pair layout [a0,b0,a1,b1,…] into
// [a0·b0, a1·b1, …]（克罗内克积的最终逐维 shape）。
func flattenPairs(pairs []int) []int {
	out := make([]int, len(pairs)/2)
	for i := range out {
		out[i] = pairs[2*i] * pairs[2*i+1]
	}
	return out
}

// Inner contracts the last dimension of a and b (aten::inner): out =
// a @ bᵀ over the trailing axis with independent batch dims on both sides
// （torch 探针：[2,3,4]·[5,4]→[2,3,5] 批维各自广播；1D·1D→标量；[4]·[5,6,4]
// →[5,6]，1D 侧视作 [1,n]；0-dim 侧 = 值缩放）。实现复用 matmul 内核：
// b 侧先虚化成 bT（1D → [n,1] 视图、ND → 末两维转置视图），走 matmulInto
// 与 matmulGrad（可微链同 MatMul），b 是 1D 时输出挤掉末维 1。
func Inner[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.Impl.Sizes) == 0 || len(b.Impl.Sizes) == 0 {
		// 0-dim 侧 = 值缩放（探针 inner(0d,[2,3]) shape [2,3]）。
		return Mul(a, b)
	}
	na, nb := a.Impl.Sizes[len(a.Impl.Sizes)-1], b.Impl.Sizes[len(b.Impl.Sizes)-1]
	if na != nb {
		return nil, fmt.Errorf("%w: inner() the last dimension must match on both input tensors but got shapes %v and %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	oneD := len(b.Impl.Sizes) == 1
	bt := b
	if oneD {
		// 1D b → [1,n] 视图 → 转置 [n,1]。
		bt = transposed(mustUnsqueeze(b, 0))
	} else {
		bt = transposed(b)
	}
	out, err := matmulInto(a, bt)
	if err != nil {
		return nil, err
	}
	return record("Inner", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			if oneD {
				return out.Squeeze(-1)
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// out = a@bt：梯度沿 matmulGrad（bt 恒 rank≥2，1D a 走其
			// "1D @ ND" 分支），b 侧梯度从 bt 布局转置/挤维折回。
			g2 := g
			var err error
			if oneD {
				g2, err = g.Unsqueeze(-1)
				if err != nil {
					return nil, err
				}
			}
			grads, err := matmulGrad(g2, a, bt)
			if err != nil {
				return nil, err
			}
			gbT := grads[1]
			gbT, err = gbT.Transpose(-1, -2)
			if err != nil {
				return nil, err
			}
			if oneD {
				gbT, err = gbT.Squeeze(0)
				if err != nil {
					return nil, err
				}
			}
			gb, err := sumToShape(gbT, b.Impl.Sizes)
			return []*Tensor[T]{grads[0], gb}, err
		},
		// jvp：切线沿同一 matmul 分解 tA@bt + A@tBt（bt 变换经闭包复用；
		// 1D b 侧切线同折回 unsqueeze+transpose，末维挤回）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			tbT := tans[1]
			if tbT != nil {
				if oneD {
					tbT = transposed(mustUnsqueeze(tbT, 0))
				} else {
					tbT = transposed(tbT)
				}
			}
			tan, err := jvpMMTangent(tans[0], ins[0], tbT, bt)
			if err != nil {
				return nil, err
			}
			if oneD {
				return tan.Squeeze(-1)
			}
			return tan, nil
		})
}

// mustUnsqueeze unsqueezes dim 0; [n]→[1,n] 在合法输入上不会失败。
func mustUnsqueeze[T DType](t *Tensor[T], dim int) *Tensor[T] {
	out, err := t.Unsqueeze(dim)
	if err != nil {
		panic(err)
	}
	return out
}

// Inner is the method form of Inner.
func (a *Tensor[T]) Inner(b *Tensor[T]) (*Tensor[T], error) { return Inner(a, b) }

// Ger returns the outer product of two 1-D tensors (aten::ger, deprecated
// alias of outer). torch 探针：ger(u,v) 与 outer(u,v) 逐位一致（同值同
// shape）；2-D 报错沿 outer（"Expected 1-D argument self"）。薄别名复用
// Outer 内核与反向。
func Ger[T DType](a, b *Tensor[T]) (*Tensor[T], error) { return Outer(a, b) }

// checkOutDtype mirrors torch 2.12.1 的 out_dtype 校验（meta 探针：
// common_meta_baddbmm_bmm + mm.dtype 注册检查——"out_dtype only supported
// for torch.float32 output with float16/bfloat16 inputs or same as input
// dtypes"；CPU kernel 未实现，仅 CUDA）。本仓库无 f16/bf16 DType，因此唯一
// 允许的目标 dtype 是与输入相同——语义上等价于「在目标 dtype（即输入精度）
// 下计算」，不存在算完再 cast 的路径（torch 钉结论：f16→f32 才有高精度累加，
// f32→f64 直接报不支持）。
func checkOutDtype[T, C DType]() error {
	var cin C
	if _, ok := any(cin).(T); ok {
		return nil
	}
	return fmt.Errorf("%w: out_dtype only supported for torch.float32 output with float16/bfloat16 inputs or same as input dtypes (no f16/bf16 in gotorch), got %v", ErrDTypeMismatch, cin)
}

// MmDtype computes the 2-D product with an explicit output dtype
// (aten::mm.dtype, torch.mm(input, mat2, out_dtype=...)). C==T 时与 MM 同核
// （native 计算）；跨 dtype（含 f32→f64）钉 torch 报不支持。backward 沿 MM。
func MmDtype[T, C DType](a, b *Tensor[T]) (*Tensor[C], error) {
	if err := checkOutDtype[T, C](); err != nil {
		return nil, err
	}
	out, err := MM(a, b)
	if err != nil {
		return nil, err
	}
	return any(out).(*Tensor[C]), nil
}

// MmDtype is the method form of MmDtype.
func (a *Tensor[T]) MmDtype[C DType](b *Tensor[T]) (*Tensor[C], error) {
	return MmDtype[T, C](a, b)
}

// BmmDtype computes the batched product with an explicit output dtype
// (aten::bmm.dtype). C==T 时与 Bmm 同核；dtype 校验/错误钉 torch。
func BmmDtype[T, C DType](a, b *Tensor[T]) (*Tensor[C], error) {
	if err := checkOutDtype[T, C](); err != nil {
		return nil, err
	}
	out, err := Bmm(a, b)
	if err != nil {
		return nil, err
	}
	return any(out).(*Tensor[C]), nil
}

// BmmDtype is the method form of BmmDtype.
func (a *Tensor[T]) BmmDtype[C DType](b *Tensor[T]) (*Tensor[C], error) {
	return BmmDtype[T, C](a, b)
}

// AddmmDtype computes beta·input + alpha·(mat1@mat2) with an explicit output
// dtype (aten::addmm.dtype, torch.addmm(input, mat1, mat2, out_dtype=...);
// schema: (Tensor self, Tensor mat1, Tensor mat2, ScalarType out_dtype, *,
// Scalar beta, Scalar alpha)). C==T 时与 Addmm 同核（beta=0 不读 input）。
func AddmmDtype[T, C DType](input, m1, m2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	if err := checkOutDtype[T, C](); err != nil {
		return nil, err
	}
	out, err := Addmm(input, m1, m2, beta, alpha)
	if err != nil {
		return nil, err
	}
	return any(out).(*Tensor[C]), nil
}

// AddmmDtype is the method form of AddmmDtype.
func (input *Tensor[T]) AddmmDtype[C DType](m1, m2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	return AddmmDtype[T, C](input, m1, m2, beta, alpha)
}

// BaddbmmDtype computes beta·input + alpha·(b1@b2) batchwise with an explicit
// output dtype (aten::baddbmm.dtype). C==T 时与 Baddbmm 同核。
func BaddbmmDtype[T, C DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	if err := checkOutDtype[T, C](); err != nil {
		return nil, err
	}
	out, err := Baddbmm(input, b1, b2, beta, alpha)
	if err != nil {
		return nil, err
	}
	return any(out).(*Tensor[C]), nil
}

// BaddbmmDtype is the method form of BaddbmmDtype.
func (input *Tensor[T]) BaddbmmDtype[C DType](b1, b2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	return BaddbmmDtype[T, C](input, b1, b2, beta, alpha)
}

// Bilinear computes y = x1ᵀW x2 + b per batch slot (aten::bilinear):
// x1 [N,*,P1], x2 [N,*,P2], W [out,P1,P2], b [out] → y [N,*,out]. The
// leading batch dims must be equal (torch errors on broadcastable-but-
// unequal shapes); the trailing P dims may differ. Composed from
// Reshape → Einsum → Add, so the graph (and batch broadcasts of b) come
// free. torch pin (2.12.1): F.bilinear matches einsum("bi,oij,bj->bo")
// bit-for-bit on the reshaped batch.
func Bilinear[T DType](x1, x2, w, b *Tensor[T]) (*Tensor[T], error) {
	s1, s2 := x1.Impl.Sizes, x2.Impl.Sizes
	if len(s1) < 2 || len(s2) < 2 {
		return nil, fmt.Errorf("%w: bilinear needs rank ≥2 inputs, got %v and %v", ErrShapeMismatch, s1, s2)
	}
	b1, b2 := s1[:len(s1)-1], s2[:len(s2)-1]
	if !slices.Equal(b1, b2) {
		return nil, fmt.Errorf("%w: bilinear batch dims %v vs %v", ErrShapeMismatch, b1, b2)
	}
	p1, p2 := s1[len(s1)-1], s2[len(s2)-1]
	ws := w.Impl.Sizes
	if len(ws) != 3 || ws[1] != p1 || ws[2] != p2 {
		return nil, fmt.Errorf("%w: bilinear weight %v, want [out,%d,%d] (input1 size does not match weight size)", ErrShapeMismatch, ws, p1, p2)
	}
	if b != nil && (len(b.Impl.Sizes) != 1 || b.Impl.Sizes[0] != ws[0]) {
		return nil, fmt.Errorf("%w: bilinear bias %v, want [%d]", ErrShapeMismatch, b.Impl.Sizes, ws[0])
	}
	B := product(b1)
	r1, err := x1.Reshape(B, p1)
	if err != nil {
		return nil, err
	}
	r2, err := x2.Reshape(B, p2)
	if err != nil {
		return nil, err
	}
	y, err := Einsum("bi,oij,bj->bo", []*Tensor[T]{r1, w, r2})
	if err != nil {
		return nil, err
	}
	out, err := y.Reshape(append(slices.Clone(b1), ws[0])...)
	if err != nil {
		return nil, err
	}
	if b != nil {
		return out.Add(b)
	}
	return out, nil
}

// Bilinear is the method form of Bilinear (receiver x1).
func (x1 *Tensor[T]) Bilinear(x2, w, b *Tensor[T]) (*Tensor[T], error) {
	return Bilinear(x1, x2, w, b)
}

// Addr computes beta*input + alpha*(x1⊗x2) (aten::addr): an outer-product
// accumulation [b]⊗[n] → [b,n] with input broadcast in. beta=0 skips the
// input read entirely (torch pin: NaN input does not propagate; its grad
// is absent too — input never joins the graph).
func Addr[T DType](input, x1, x2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if len(x1.Impl.Sizes) != 1 || len(x2.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: addr expects 1-D vec1/vec2, got %v and %v", ErrShapeMismatch, x1.Impl.Sizes, x2.Impl.Sizes)
	}
	outer, err := Outer(x1, x2)
	if err != nil {
		return nil, err
	}
	acc, err := outer.MulS(alpha)
	if err != nil {
		return nil, err
	}
	if beta == zeroTyped[T]() {
		return acc, nil
	}
	scaled, err := input.MulS(beta)
	if err != nil {
		return nil, err
	}
	return acc.Add(scaled)
}

// Addr is the method form of Addr (receiver input).
func (input *Tensor[T]) Addr(x1, x2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return Addr(input, x1, x2, beta, alpha)
}

// AddMMActivation computes relu(beta*input + alpha*(m1@m2)) — or GELU with
// useGELU — as a thin fused shell over AddMM (aten::_addmm_activation).
func AddMMActivation[T DType](beta, alpha T, m1, m2, input *Tensor[T], useGELU bool) (*Tensor[T], error) {
	y, err := AddMM(beta, alpha, m1, m2, input)
	if err != nil {
		return nil, err
	}
	if useGELU {
		return y.GELU()
	}
	return y.Relu()
}

// AddMMActivation is the method form of AddMMActivation (receiver input).
func (input *Tensor[T]) AddMMActivation(m1, m2 *Tensor[T], beta, alpha T, useGELU bool) (*Tensor[T], error) {
	return AddMMActivation(beta, alpha, m1, m2, input, useGELU)
}

// AddRelu 与 AddReluS 的实现迁至 fastpath.go（fused 协商试点）；此处仅保
// 留跨文件引用的说明。

// AddRelu is the method form of AddRelu (实现见 fastpath.go).
func (t *Tensor[T]) AddRelu(b *Tensor[T]) (*Tensor[T], error) {
	return AddRelu(t, b)
}

// LinearCombination computes y[n,i,j] = Σ_c tensors[n,c,j]·coeffs[n,i,c]
// (aten::_compute_linear_combination). Unbatched 2-D forms ([c,j] × [i,c]
// → [i,j]) mirror torch. Built on Einsum so both gradients arrive
// (torch 2.12.1 ships no derivative for this op).
func LinearCombination[T DType](tensors, coeffs *Tensor[T]) (*Tensor[T], error) {
	ts, cs := tensors.Impl.Sizes, coeffs.Impl.Sizes
	switch {
	case len(ts) == 3 && len(cs) == 3:
		if ts[0] != cs[0] || ts[1] != cs[2] {
			return nil, fmt.Errorf("%w: linear_combination tensors %v vs coeffs %v", ErrShapeMismatch, ts, cs)
		}
		return Einsum("nic,ncj->nij", []*Tensor[T]{coeffs, tensors})
	case len(ts) == 2 && len(cs) == 2:
		if ts[0] != cs[1] {
			return nil, fmt.Errorf("%w: linear_combination tensors %v vs coeffs %v", ErrShapeMismatch, ts, cs)
		}
		return Einsum("ic,cj->ij", []*Tensor[T]{coeffs, tensors})
	default:
		return nil, fmt.Errorf("%w: linear_combination expects [n,c,j]/[c,j] and [n,i,c]/[i,c], got %v and %v", ErrShapeMismatch, ts, cs)
	}
}

// LinearCombination is the method form of LinearCombination (receiver tensors).
func (t *Tensor[T]) LinearCombination(coeffs *Tensor[T]) (*Tensor[T], error) {
	return LinearCombination(t, coeffs)
}

// Tensordot contracts a's dimsA with b's dimsB then reorders the remaining
// dims (aten::tensordot；F.tensordot)。dimsA/dimsB 等长列表语义（torch
// 探针 tensordot([2,3,4],[3,4,5],([1,2],[0,1])) → [2,5]）；batch 维不广播
// （torch 探针尺寸不匹配即报错）；整数 dims 形式（前 n 维收缩）是列表薄壳。
// 实现：收缩维 permute 到末尾 → reshape → MatMul → reshape 回剩余维拼接。
// 可微走 MatMul 链（FD 验证）。
func Tensordot[T DType](a, b *Tensor[T], dimsA, dimsB []int) (*Tensor[T], error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	if len(dimsA) != len(dimsB) {
		return nil, fmt.Errorf("%w: tensordot %d vs %d contraction dims", ErrShapeMismatch, len(dimsA), len(dimsB))
	}
	ra, rb := len(as), len(bs)
	normA := make([]int, len(dimsA))
	for i, d := range dimsA {
		dd := normDim(d, ra)
		if dd < 0 {
			return nil, fmt.Errorf("%w: tensordot dim %d of rank %d", ErrDimInvalid, d, ra)
		}
		normA[i] = dd
	}
	normB := make([]int, len(dimsB))
	for i, d := range dimsB {
		dd := normDim(d, rb)
		if dd < 0 {
			return nil, fmt.Errorf("%w: tensordot dim %d of rank %d", ErrDimInvalid, d, rb)
		}
		normB[i] = dd
	}
	for i := range normA {
		if as[normA[i]] != bs[normB[i]] {
			return nil, fmt.Errorf("%w: tensordot contracted dimensions need to match, but first has size %d in dim %d and second has size %d in dim %d", ErrShapeMismatch, as[normA[i]], dimsA[i], bs[normB[i]], dimsB[i])
		}
	}
	// 剩余维：torch 语义 = a 未收缩维接 b 未收缩维（a 的在前）。
	permA := append(append([]int(nil), remainingDims(ra, normA)...), normA...)
	permB := append(append([]int(nil), normB...), remainingDims(rb, normB)...)
	aa, err := a.Permute(permA...)
	if err != nil {
		return nil, err
	}
	bb, err := b.Permute(permB...)
	if err != nil {
		return nil, err
	}
	k := 1
	for _, d := range normA {
		k *= as[d]
	}
	// restA = Π a 的未收缩维；restB 同理。
	restA := 1
	for _, d := range remainingDims(ra, normA) {
		restA *= as[d]
	}
	restB := 1
	for _, d := range remainingDims(rb, normB) {
		restB *= bs[d]
	}
	a2, err := aa.Reshape(restA, k)
	if err != nil {
		return nil, err
	}
	b2, err := bb.Reshape(k, restB)
	if err != nil {
		return nil, err
	}
	prod, err := a2.MatMul(b2)
	if err != nil {
		return nil, err
	}
	out := append(append([]int(nil), remainingSizes(as, normA)...), remainingSizes(bs, normB)...)
	return prod.Reshape(out...)
}

// remainingDims lists the dims of rank r not in dims (ascending).
func remainingDims(r int, dims []int) []int {
	kept := make([]bool, r)
	for _, d := range dims {
		kept[d] = true
	}
	out := make([]int, 0, r-len(dims))
	for i := range r {
		if !kept[i] {
			out = append(out, i)
		}
	}
	return out
}

// remainingSizes lists the sizes of sizes not at dims positions.
func remainingSizes(sizes []int, dims []int) []int {
	out := make([]int, 0, len(sizes)-len(dims))
	for _, d := range remainingDims(len(sizes), dims) {
		out = append(out, sizes[d])
	}
	return out
}

// Tensordot is the method form of Tensordot (the receiver is a).
func (a *Tensor[T]) Tensordot(b *Tensor[T], dimsA, dimsB []int) (*Tensor[T], error) {
	return Tensordot(a, b, dimsA, dimsB)
}
