package gotorch

// alias_thins.go：全量别名审计 + creation/属性薄壳集中文件
// （薄壳全部落此文件，勿散落既有领域文件）。探针全部来自 torch
// 2.12.1 CPU wrapper。

import (
	"fmt"
	"math"
	"strings"
)

// ---------------------------------------------------------------------------
// creation 补缺（arange.start / torch.range / *_like / new_* 家族 /
// scalar_tensor）。new_* 家族 torch 语义=继承 receiver 的 dtype/device——Go
// dtype 即类型参数，receiver 仅作签名对应（探针钉 zeros(2,3).new_full((2,),
// 7.0) → shape (2,) float32）.
// ---------------------------------------------------------------------------

// ArangeStart returns 1-D values start, start+1, ... less than stop with the
// implicit unit step (aten::arange.start; torch probe arange(2, 5) →
// [2, 3, 4]). Thin shell over Arange.
func ArangeStart[T DType](start, stop T) (*Tensor[T], error) {
	return Arange(start, stop, oneTyped[T]())
}

// Range returns 1-D start, start+step, ..., end inclusive (torch.range,
// deprecated — emits UserWarning in torch; probe pins: range(1,5,2) →
// [1,3,5]、range(4,1,-1) → [4,3,2,1]、range(1,4,2.5) → [1,3.5]、
// range(0,1,0.1) → 11 elements). Count = floor((end-start)/step)+1, mirrored
// exactly (no fp epsilon). Divergence report: torch always returns float32
// for default dtype, the Go form uses T. Direction-inconsistent bounds error
// like torch ("upper bound and lower bound inconsistent with step sign").
func Range[T DType](start, end, step T) (*Tensor[T], error) {
	s, e, sp := asFloat64(start), asFloat64(end), asFloat64(step)
	if sp == 0 {
		return nil, fmt.Errorf("%w: range step 0", ErrShapeMismatch)
	}
	count := int(math.Floor((e-s)/sp)) + 1
	if count < 1 {
		return nil, fmt.Errorf("%w: range: upper bound and lower bound inconsistent with step sign", ErrShapeMismatch)
	}
	data := make([]T, count)
	for i := range data {
		data[i] = fromFloat64[T](s + float64(i)*sp)
	}
	return tensorFrom(data, []int{count})
}

// OnesLike returns a tensor with t's sizes filled with ones (aten::ones_like).
func OnesLike[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return FullLike(t, oneTyped[T]())
}

// OnesLike is the method form of OnesLike.
func (t *Tensor[T]) OnesLike() (*Tensor[T], error) { return OnesLike(t) }

// ZerosLike returns a tensor with t's sizes filled with zeros (aten::zeros_like).
func ZerosLike[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return FullLike(t, zeroTyped[T]())
}

// ZerosLike is the method form of ZerosLike.
func (t *Tensor[T]) ZerosLike() (*Tensor[T], error) { return ZerosLike(t) }

// NewEmpty returns an uninitialized tensor of the given sizes with t's dtype
// (torch.Tensor.new_empty; receiver contributes dtype/device only — the Go
// dtype is the type parameter).
func NewEmpty[T DType](t *Tensor[T], sizes ...int) (*Tensor[T], error) {
	return Zeros[T](sizes...)
}

// NewEmpty is the method form of NewEmpty.
func (t *Tensor[T]) NewEmpty(sizes ...int) (*Tensor[T], error) { return NewEmpty(t, sizes...) }

// NewFull returns a tensor of the given sizes filled with value with t's
// dtype (torch.Tensor.new_full; probe pin shape rule: receiver shape is
// discarded, sizes are the explicit argument).
func NewFull[T DType](t *Tensor[T], value T, sizes ...int) (*Tensor[T], error) {
	return Full(value, sizes...)
}

// NewFull is the method form of NewFull.
func (t *Tensor[T]) NewFull(value T, sizes ...int) (*Tensor[T], error) {
	return NewFull(t, value, sizes...)
}

// NewOnes returns a ones tensor of the given sizes with t's dtype
// (torch.Tensor.new_ones).
func NewOnes[T DType](t *Tensor[T], sizes ...int) (*Tensor[T], error) {
	return Ones[T](sizes...)
}

// NewOnes is the method form of NewOnes.
func (t *Tensor[T]) NewOnes(sizes ...int) (*Tensor[T], error) { return NewOnes(t, sizes...) }

// NewZeros returns a zeros tensor of the given sizes with t's dtype
// (torch.Tensor.new_zeros).
func NewZeros[T DType](t *Tensor[T], sizes ...int) (*Tensor[T], error) {
	return Zeros[T](sizes...)
}

// NewZeros is the method form of NewZeros.
func (t *Tensor[T]) NewZeros(sizes ...int) (*Tensor[T], error) { return NewZeros(t, sizes...) }

// NewEmptyStrided returns an uninitialized tensor with explicit sizes and
// strides with t's dtype (torch.Tensor.new_empty_strided; probe: strides
// (4,1) accepted on a float32 receiver).
func NewEmptyStrided[T DType](t *Tensor[T], sizes, strides []int) (*Tensor[T], error) {
	return EmptyStrided[T](sizes, strides)
}

// NewEmptyStrided is the method form of NewEmptyStrided.
func (t *Tensor[T]) NewEmptyStrided(sizes, strides []int) (*Tensor[T], error) {
	return NewEmptyStrided(t, sizes, strides)
}

// ScalarTensor wraps v as a 0-dim tensor (torch.scalar_tensor; probe:
// scalar_tensor(3.5) → shape [], dtype float32). The Python layer has no
// size parameter (probe TypeError) — size overloads are N/A.
func ScalarTensor[T DType](v T) (*Tensor[T], error) {
	return scalarTensor(v), nil
}

// ---------------------------------------------------------------------------
// 属性薄壳（SizeInt/StrideInt/StorageOffset/IsLeaf/IsInference/Version）。
// 全部为 torch 探针钉的属性访问器，零计算、无图。
// ---------------------------------------------------------------------------

// SizeInt returns the size along dim with negative indexing
// (torch.Tensor.size(int); probe: size(0) of [2,3] → 2). Thin wrapper over
// Dim — same semantics, torch-named.
func (t *Tensor[T]) SizeInt(dim int) (int, error) { return t.Dim(dim) }

// SizeInt is the function form of (*Tensor[T]).SizeInt.
func SizeInt[T DType](t *Tensor[T], dim int) (int, error) { return t.SizeInt(dim) }

// StrideInt returns the stride along dim with negative indexing
// (torch.Tensor.stride(int); probe: t[1:,:] of [2,3] → stride(0)=3).
func (t *Tensor[T]) StrideInt(dim int) (int, error) {
	n := len(t.Impl.Sizes)
	j := normDim(dim, n)
	if j < 0 {
		return 0, fmt.Errorf("%w: stride %d of %d-dim tensor", ErrDimInvalid, dim, n)
	}
	return t.Impl.Strides[j], nil
}

// StrideInt is the function form of (*Tensor[T]).StrideInt.
func StrideInt[T DType](t *Tensor[T], dim int) (int, error) { return t.StrideInt(dim) }

// StorageOffset returns the element offset of t into its storage
// (torch.Tensor.storage_offset; probe: t[1:,:] of [2,3] → 2).
func (t *Tensor[T]) StorageOffset() int { return t.Impl.Offset }

// StorageOffset is the function form of (*Tensor[T]).StorageOffset.
func StorageOffset[T DType](t *Tensor[T]) int { return t.StorageOffset() }

// IsLeaf reports the autograd leaf criterion (torch.Tensor.is_leaf; probes:
// fresh tensor true, requires_grad_() leaf still true, op output false).
func (t *Tensor[T]) IsLeaf() bool { return t.Impl.GradFn == nil }

// IsLeaf is the function form of (*Tensor[T]).IsLeaf.
func IsLeaf[T DType](t *Tensor[T]) bool { return t.IsLeaf() }

// IsInference reports the inference-mode flag; this package has no
// inference-mode support, so always false like torch outside the context
// (torch probe: default tensor is_inference() == False).
func (t *Tensor[T]) IsInference() bool { return false }

// IsInference is the function form of (*Tensor[T]).IsInference.
func IsInference[T DType](t *Tensor[T]) bool { return t.IsInference() }

// ---------------------------------------------------------------------------
// 公开面薄壳（thin aliases / N-A 重载;全为探针钉语义）。
// ---------------------------------------------------------------------------

// Ravel flattens t over all dims (torch.ravel == t.flatten(0, -1); probe:
// ravel of [2,2] → shape [4]). Thin alias over Flatten.
func (t *Tensor[T]) Ravel() (*Tensor[T], error) { return t.Flatten(0, -1) }

// Ravel is the function form of (*Tensor[T]).Ravel.
func Ravel[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Ravel() }

// Positive returns t unchanged (aten::positive; torch probe: value identity,
// gradient ones — passthrough is exact).
func (t *Tensor[T]) Positive() (*Tensor[T], error) { return t, nil }

// Positive is the function form of (*Tensor[T]).Positive.
func Positive[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Positive() }

// Vdot computes conj(a)·b for 1-D vectors returning 0-dim (aten::vdot).
// Complex: conjugates a first (probes: [1+2j,3]·[1j,1] → 5+1j; backward
// ga = conj(g·b), gb = g·a). Real dtypes degenerate to Dot (probe: vdot real
// == dot). Only complex dtypes conjugate — real passthrough by conjVal.
func Vdot[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.Impl.Sizes) != 1 || len(b.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: vdot expects 1-D operands, got %v and %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	if a.Impl.Sizes[0] != b.Impl.Sizes[0] {
		return nil, fmt.Errorf("%w: vdot %v · %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	ac := a.Impl
	if !isRealType[T]() {
		acj, err := unary(a, conjVal[T])
		if err != nil {
			return nil, err
		}
		ac = acj.Impl
		// dotFull 仅覆盖 float/int 内核：复数路径手写点积。
		var sum T
		mul := arith[T]().mul
		add := arith[T]().add
		for i := range a.Impl.Sizes[0] {
			x := ac.Data[ac.Offset+i*ac.Strides[0]]
			y := b.Impl.Data[b.Impl.Offset+i*b.Impl.Strides[0]]
			sum = add(sum, mul(x, y))
		}
		return record("Vdot", []*Tensor[T]{a, b},
			func() (*Tensor[T], error) { return scalarTensor(sum), nil },
			func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
				gs, err := g.Item()
				if err != nil {
					return nil, err
				}
				gb, err := scalarMul(a, gs, false)
				if err != nil {
					return nil, err
				}
				gaT, err := scalarMul(b, gs, true)
				if err != nil {
					return nil, err
				}
				ga, err := unary(gaT, conjVal[T])
				if err != nil {
					return nil, err
				}
				return []*Tensor[T]{ga, gb}, nil
			})
	}
	v, err := dotFull(ac, b.Impl)
	if err != nil {
		return nil, err
	}
	return record("Vdot", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) { return scalarTensor(v), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// d/da = conj(g·b)（g 标量）、d/db = g·a。
			gs, err := g.Item()
			if err != nil {
				return nil, err
			}
			gb, err := scalarMul(a, gs, false)
			if err != nil {
				return nil, err
			}
			gaT, err := scalarMul(b, gs, true)
			if err != nil {
				return nil, err
			}
			ga, err := unary(gaT, conjVal[T])
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}

// scalarMul scales t by a 0-dim scalar tensor; conjScalar conjugates the
// scalar first (complex path of Vdot's backward).
func scalarMul[T DType](t *Tensor[T], s T, conjScalar bool) (*Tensor[T], error) {
	if conjScalar {
		s = conjVal(s)
	}
	st := scalarTensor(s)
	out, err := binaryOp(nil, t, st, arith[T]().mul)
	if err != nil {
		return nil, err
	}
	return out, nil
}

// Vdot is the method form of Vdot.
func (a *Tensor[T]) Vdot(b *Tensor[T]) (*Tensor[T], error) { return Vdot(a, b) }

// Smm is the 2-D×2-D sparse-matrix-multiply shell (aten::smm). torch 2.12.1
// CPU probes reject dense operands ("sspaddmm can only be called on sparse
// tensors"), so this equals MM for dense 2-D inputs — documented divergence:
// torch's dense-CPU path errors, the Go form maps to MatMul 2-D semantics.
func Smm[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.Impl.Sizes) != 2 || len(b.Impl.Sizes) != 2 {
		return nil, fmt.Errorf("%w: smm expects 2D operands, got %v and %v", ErrShapeMismatch, a.Impl.Sizes, b.Impl.Sizes)
	}
	return MM(a, b)
}

// Smm is the method form of Smm.
func (a *Tensor[T]) Smm(b *Tensor[T]) (*Tensor[T], error) { return Smm(a, b) }

// Pinverse is torch.pinverse — the legacy alias of linalg.pinv with default
// tolerances (rcond=1e-15·max_singular_value). Thin shell over Pinv.
func Pinverse[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return t.Pinv(1e-15, 0, 0, true, false, false)
}

// Pinverse is the method form of Pinverse.
func (t *Tensor[T]) Pinverse() (*Tensor[T], error) { return Pinverse(t) }

// MatrixH returns the conjugate transpose of the last two dims
// (torch.Tensor.mH / aten matrix_h; probe: real → plain transpose view
// [[1,3],[2,4]], complex → conj∘transpose). Thin shell over Adjoint.
func (t *Tensor[T]) MatrixH() (*Tensor[T], error) { return t.Adjoint() }

// MatrixH is the function form of (*Tensor[T]).MatrixH.
func MatrixH[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.MatrixH() }

// TypeAs casts t to other's dtype (torch.Tensor.type_as). The Go dtype is
// the type parameter, so the source tensor must already match — the shell
// exists for API parity and returns a copy through CastTo semantics
// (torch probe: type_as between float32 tensors returns same values).
func TypeAs[In, C DType](t *Tensor[In], _ *Tensor[C]) (*Tensor[C], error) {
	return CastTo[In, C](t)
}

// TypeAs is the method form of TypeAs (target supplies the destination dtype).
func (t *Tensor[In]) TypeAs[C DType](_ *Tensor[C]) (*Tensor[C], error) {
	return CastTo[In, C](t)
}

// SumToSize sums/expands t to the requested size (torch.sum_to_size; probes:
// ones(2,3).sum_to_size(2,1) → [[3],[3]], (1,3) → [[2,2,2]], (1,1) → [[6]],
// unchanged size passthrough, target must be expandable from t (1,2) errors).
// Backward expands the gradient back to t's shape (probe: ones).
func SumToSize[T DType](t *Tensor[T], size ...int) (*Tensor[T], error) {
	if len(size) != len(t.Impl.Sizes) {
		return nil, fmt.Errorf("%w: sum_to_size %d target dims for %v", ErrShapeMismatch, len(size), t.Impl.Sizes)
	}
	src := t.Impl.Sizes
	var dims []int
	for i := range size {
		switch {
		case size[i] == src[i]:
			// keep
		case size[i] == 1:
			dims = append(dims, i)
		case src[i] == 1:
			// expand — no sum along this dim
		default:
			return nil, fmt.Errorf("%w: sum_to_size size {%s} is not expandable to size {%s}", ErrShapeMismatch, joinInts(size), joinInts(src))
		}
	}
	return record("SumToSize", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if len(dims) == 0 {
				return t.Clone(), nil
			}
			return reduceKeepAdd(t, dims, false)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// sum_to_size backward（torch 钉值）：g 形状=输出形状。torch 用
			// unsqueeze(drop 的 dims) 恢复 rank 再 expand_as(src)。drop 的
			// 维位置在 forward 已知，闭包捕获 dims 后按位插 1。
			gg := g
			if len(g.Impl.Sizes) < len(src) {
				var err error
				gg, err = expandRankDims(g, src, dims)
				if err != nil {
					return nil, err
				}
			}
			ga, err := sumToShape(gg, src)
			return []*Tensor[T]{ga}, err
		})
}

// expandRankDims re-inserts exactly the dims dropped by forward's reduce
// (kept as size 1, matching torch's unsqueeze(drop_dims)) and expands to src.
func expandRankDims[T DType](g *Tensor[T], src, dropped []int) (*Tensor[T], error) {
	if len(g.Impl.Sizes)+len(dropped) != len(src) {
		return nil, fmt.Errorf("%w: expandRankDims %v + %v dropped vs %v", ErrShapeMismatch, g.Impl.Sizes, dropped, src)
	}
	drop := map[int]bool{}
	for _, d := range dropped {
		drop[d] = true
	}
	// g 按位插 1（unsqueeze 视图，stride 语义与源一致），再 expand 到 src
	// ——两步都不能合一步：expandInto 的 rank 映射是右对齐的，直接 [2]→
	// [2,3] 会把 g 的维对到末位（torch 探针同样拒绝），unsqueeze 后才行。
	gSizes := make([]int, len(src))
	gStrides := make([]int, len(src))
	j := 0
	for i := range src {
		if drop[i] {
			gSizes[i], gStrides[i] = 1, 0
			continue
		}
		gSizes[i], gStrides[i] = g.Impl.Sizes[j], g.Impl.Strides[j]
		j++
	}
	gg := &TensorImpl[T]{Data: g.Impl.Data, Offset: g.Impl.Offset}
	if err := gg.SetSizesAndStrides(gSizes, gStrides); err != nil {
		return nil, err
	}
	return (&Tensor[T]{Impl: gg}).expandInto(src)
}

// joinInts renders sizes like torch's brace notation for error parity.
func joinInts(xs []int) string {
	var out strings.Builder
	for i, x := range xs {
		if i > 0 {
			out.WriteString(", ")
		}
		out.WriteString(fmt.Sprint(x))
	}
	return out.String()
}

// SumToSize is the method form of SumToSize.
func (t *Tensor[T]) SumToSize(size ...int) (*Tensor[T], error) { return SumToSize(t, size...) }

// LuUnpack splits a packed LU factorization into P, L, U (torch.lu_unpack;
// probes pin: P = identity with ipiv swaps applied in order, L unit-lower
// from the strict-lower triangle of the packed matrix, U the upper triangle
// including the diagonal; lu_factor([[4,3],[6,3]]) → P=[[0,1],[1,0]],
// L=[[1,0],[2/3,1]], U=[[6,3],[0,1]]). Receiver is the packed LU, piv the
// same-dtype 1-based pivot tensor (torch lu_factor returns int32 pivots, a
// dtype the Go DType set lacks — the shell takes piv in T like the repo's
// LuSolve convention). No backward (LU family derivative deferred — same
// lane as LuP/LuSolve).
func LuUnpack[T DType](lu, piv *Tensor[T]) (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	const op = "lu_unpack"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, nil, err
	}
	n, _, batch, err := lastMatDims(lu, op, true)
	if err != nil {
		return nil, nil, nil, err
	}
	wantPiv := append(append([]int(nil), batchShapeOf(lu)...), n)
	if !shapeEq(piv.Impl.Sizes, wantPiv) {
		return nil, nil, nil, fmt.Errorf("%w: lu_unpack pivots %v, want %v", ErrShapeMismatch, piv.Impl.Sizes, wantPiv)
	}
	bases := matBases(lu, batch)
	shape := batchShapeOf(lu)
	outShape := append(append([]int(nil), shape...), n, n)
	pP := make([]T, batch*n*n)
	pL := make([]T, batch*n*n)
	pU := make([]T, batch*n*n)
	for b := range batch {
		m := matToF64(lu, bases[b], n, n)
		// P：单位阵按 ipiv 做**逆序**行交换（torch 钉值：lu_unpack([[2,1,1],
		// [4,3,3],[8,7,9]])，piv [3,3,3] → P=[[0,1,0],[0,0,1],[1,0,0]]——
		// 构造 P 用逆序、应用 P 用正序，LAPACK dlaswp 两个方向）。与 LuP
		// 的正序构造不同判据——LuP 的 P·L·U ≠ A 是既有 lane 已知问题，
		// 此处按 torch 钉值实现。
		id := make([]float64, n*n)
		for i := range n {
			id[i*n+i] = 1
		}
		for k := n - 1; k >= 0; k-- {
			if p := int(asFloat64(flatValue(piv, b*n+k))) - 1; p != k {
				for c := range n {
					id[k*n+c], id[p*n+c] = id[p*n+c], id[k*n+c]
				}
			}
		}
		for i := range n * n {
			pP[b*n*n+i] = fromFloat64[T](id[i])
			pL[b*n*n+i] = zeroTyped[T]()
			pU[b*n*n+i] = zeroTyped[T]()
		}
		for i := range n {
			pL[b*n*n+i*n+i] = oneTyped[T]()
			for j := range i {
				pL[b*n*n+i*n+j] = fromFloat64[T](m[i*n+j])
			}
			for j := i; j < n; j++ {
				pU[b*n*n+i*n+j] = fromFloat64[T](m[i*n+j])
			}
		}
	}
	pT, err := tensorFrom(pP, outShape)
	if err != nil {
		return nil, nil, nil, err
	}
	lT, err := tensorFrom(pL, outShape)
	if err != nil {
		return nil, nil, nil, err
	}
	uT, err := tensorFrom(pU, outShape)
	return pT, lT, uT, err
}

// LuUnpack is the method form of LuUnpack (receiver = packed LU).
func (lu *Tensor[T]) LuUnpack(piv *Tensor[T]) (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	return LuUnpack(lu, piv)
}

// ---------------------------------------------------------------------------
// `_` 内部部件薄壳（torch 2.12.1 探针确认语义后实现）。
// ---------------------------------------------------------------------------

// ConjCopy materializes the conjugate of z into fresh storage
// (aten::_conj_copy; probe: _conj_copy([1+2j, 3+1j]) → [1-2j, 3-1j]). Real
// dtypes copy identically (conj is identity). Thin shell over Conj's kernel
// with unconditional materialization.
func ConjCopy[T DType](z *Tensor[T]) (*Tensor[T], error) {
	return record("ConjCopy", []*Tensor[T]{z},
		func() (*Tensor[T], error) { return unary(z, conjVal[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc, err := unary(g.Contiguous(), conjVal[T])
			return []*Tensor[T]{gc}, err
		})
}

// ConjCopy is the method form of ConjCopy.
func (z *Tensor[T]) ConjCopy() (*Tensor[T], error) { return ConjCopy(z) }

// AddReluS computes relu(t + s) elementwise (aten::_add_relu.Scalar; probe:
// ones._add_relu(2.0) → [3,3,3]). Thin shell over AddS+Relu.
func AddReluS[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	y, err := t.AddS(s)
	if err != nil {
		return nil, err
	}
	return y.Relu()
}

// AddReluS is the method form of AddReluS.
func (t *Tensor[T]) AddReluS(s T) (*Tensor[T], error) { return AddReluS(t, s) }

// AddReluTInplace writes relu(t + b) back into t in place
// (aten::_add_relu_.Tensor; probe: ones._add_relu_(full(3, 2)) → [3,3,3]).
func AddReluTInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("_add_relu_", t, func() (*Tensor[T], error) { return AddRelu(t, b) })
}

// AddReluTInplace is the method form of AddReluTInplace.
func (t *Tensor[T]) AddReluTInplace(b *Tensor[T]) (*Tensor[T], error) {
	return AddReluTInplace(t, b)
}

// AddReluSInplace writes relu(t + s) back into t in place
// (aten::_add_relu_.Scalar; probe: ones._add_relu_(2.0) → [3,3,3]).
func AddReluSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("_add_relu_", t, func() (*Tensor[T], error) { return AddReluS(t, s) })
}

// AddReluSInplace is the method form of AddReluSInplace.
func (t *Tensor[T]) AddReluSInplace(s T) (*Tensor[T], error) { return AddReluSInplace(t, s) }

// IsZeroTensor reports whether every element is zero (aten::_is_zerotensor;
// probe: zeros → False at the torch Python layer! — the torch op only
// recognizes the zero-memory wrapper subclass, so value semantics is a Go
// divergence documented here: we test all-zero values).
func IsZeroTensor[T DType](t *Tensor[T]) bool {
	for v := range t.IterSeq() {
		if !eqAny(any(v), any(zeroTyped[T]())) {
			return false
		}
	}
	return true
}

// IsZeroTensorF is the function form of (*Tensor[T]).IsZeroTensor.
func IsZeroTensorF[T DType](t *Tensor[T]) bool { return t.IsZeroTensor() }

// IsZeroTensor is the method form of IsZeroTensor.
func (t *Tensor[T]) IsZeroTensor() bool { return IsZeroTensor(t) }

// IsAllTrue reports whether every element of a bool tensor is true, as a
// 0-dim bool tensor (aten::_is_all_true; probes: [true] → True,
// [true,false] → False, empty → True).
func IsAllTrue(t *Tensor[bool]) *Tensor[bool] { return All(t) }

// IsAnyTrue reports whether any element of a bool tensor is true, as a 0-dim
// bool tensor (aten::_is_any_true; probes: [true] → True,
// [false,false] → False, empty → False).
func IsAnyTrue(t *Tensor[bool]) *Tensor[bool] { return Any(t) }

// SafeSoftmax computes softmax with an all-(-Inf) lane yielding all zeros
// (aten::_safe_softmax; probes: full(-Inf) → [0,0,0], partial -Inf lane
// normalizes over finite entries, g=ones backward zero like softmax).
func SafeSoftmax[T DType](t *Tensor[T], dim int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: safe_softmax dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: safe_softmax of empty tensor", ErrShapeMismatch)
	}
	sizes := t.Impl.Sizes
	dn := sizes[d]
	outer := product(sizes[:d])
	inner := product(sizes[d+1:])
	var outData []T
	return record("SafeSoftmax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			xf := logicalFloats(t)
			outData := make([]T, len(xf))
			for o := range outer {
				for i := range inner {
					base := o*dn*inner + i
					mx := xf[base]
					for j := 1; j < dn; j++ {
						mx = max(mx, xf[base+j*inner])
					}
					// 全 -Inf lane：torch 探针输出全零，跳过归一化（0/0）。
					if math.IsInf(mx, -1) {
						for j := range dn {
							outData[base+j*inner] = zeroTyped[T]()
						}
						continue
					}
					var sum float64
					for j := range dn {
						// 与 Softmax 同核（polyExp64）：两函数位级一致由
						// alias_thins_test 的对拍钉住。
						v := polyExp64(xf[base+j*inner] - mx)
						outData[base+j*inner] = fromFloat64[T](v)
						sum += v
					}
					for j := range dn {
						p := base + j*inner
						outData[p] = fromFloat64[T](asFloat64(outData[p]) / sum)
					}
				}
			}
			return tensorFrom(outData, sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// softmax 标准雅可比：dx = p·(g − Σ p·g)。
			gf := logicalFloats(g)
			gx := make([]T, len(gf))
			for o := range outer {
				for i := range inner {
					base := o*dn*inner + i
					var dot float64
					for j := range dn {
						dot += asFloat64(outData[base+j*inner]) * gf[base+j*inner]
					}
					for j := range dn {
						p := base + j*inner
						gx[p] = fromFloat64[T](asFloat64(outData[p]) * (gf[p] - dot))
					}
				}
			}
			gxt, err := tensorFrom(gx, sizes)
			return []*Tensor[T]{gxt}, err
		})
}

// SafeSoftmax is the method form of SafeSoftmax.
func (t *Tensor[T]) SafeSoftmax(dim int) (*Tensor[T], error) { return SafeSoftmax(t, dim) }

// ShapeAsTensor returns t's sizes as an int64 1-D tensor
// (aten::_shape_as_tensor; probe: ones(2,3) → tensor([2, 3])).
func (t *Tensor[T]) ShapeAsTensor() (*Tensor[int64], error) {
	data := make([]int64, len(t.Impl.Sizes))
	for i, s := range t.Impl.Sizes {
		data[i] = int64(s)
	}
	return tensorFrom(data, []int{len(data)})
}

// ShapeAsTensor is the function form of (*Tensor[T]).ShapeAsTensor.
func ShapeAsTensor[T DType](t *Tensor[T]) (*Tensor[int64], error) { return t.ShapeAsTensor() }

// DimArange returns 0..t.size(dim)-1 as an int64 tensor
// (aten::_dim_arange; torch internal: _dim_arange(like, dim) ==
// arange(like.size(dim)); probe: ones(2,3) dim 1 → [0,1,2]). Thin shell
// over ArangeStart — the internal op builds directly, semantics equal.
func DimArange[T DType](like *Tensor[T], dim int) (*Tensor[int64], error) {
	n, err := like.SizeInt(dim)
	if err != nil {
		return nil, err
	}
	return ArangeStart[int64](0, int64(n))
}
