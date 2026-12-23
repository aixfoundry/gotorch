package gotorch

import (
	"fmt"
	"slices"
)

// tensor_meta.go：tensor 元信息/predicate（返回 bool，非张量——torch 属性探针钉）
// + bookkeeping 族（detach/alias/copy_ 家族）+ functional 薄壳（gru_cell/linear/
// eq_ 等 in-place 比较）。Detach 等不进 autograd.go：直接用 autograd 的
// requiresGradOf/impl.gradFn 判据构造无图句柄。全部双形态按 AGENTS。

// ---------------------------------------------------------------------------
// predicate 族（aten::is_*；torch 函数态 torch.is_* 存在，故提供双形态）
// ---------------------------------------------------------------------------

// IsComplex reports whether the dtype is complex (aten::is_complex; probe:
// float32 → false, complex128 → true).
func (t *Tensor[T]) IsComplex() bool { return !isRealType[T]() }

// IsComplex is the function form of (*Tensor[T]).IsComplex.
func IsComplex[T DType](t *Tensor[T]) bool { return t.IsComplex() }

// IsConj reports the conj-view flag. 本仓库 Conj 物化共轭值、不携带 view 标志，
// 恒 false（torch 探针：默认张量 is_conj() == False，仅 conj 视图置位——
// 报告项：INTERNAL 近似）。
func (t *Tensor[T]) IsConj() bool { return false }

// IsConj is the function form of (*Tensor[T]).IsConj.
func IsConj[T DType](t *Tensor[T]) bool { return t.IsConj() }

// IsNeg reports the neg-view flag. torch 2.12.1 探针：neg()/neg_() 后
// is_neg() 仍 False（值语义探针否定）→ 恒 false（报告项：INTERNAL 近似）。
func (t *Tensor[T]) IsNeg() bool { return false }

// IsNeg is the function form of (*Tensor[T]).IsNeg.
func IsNeg[T DType](t *Tensor[T]) bool { return t.IsNeg() }

// IsFloatingPoint reports a real floating dtype（complex/half 语境同 torch
// 探针：float16/bfloat16 → true、complex → false）.
func (t *Tensor[T]) IsFloatingPoint() bool {
	switch any(zeroTyped[T]()).(type) {
	case float32, float64, Float16, BFloat16:
		return true
	default:
		return false
	}
}

// IsFloatingPoint is the function form of (*Tensor[T]).IsFloatingPoint.
func IsFloatingPoint[T DType](t *Tensor[T]) bool { return t.IsFloatingPoint() }

// IsSigned reports a signed dtype（bool → false，torch 探针）.
func (t *Tensor[T]) IsSigned() bool {
	_, isBool := any(zeroTyped[T]()).(bool)
	return !isBool
}

// IsSigned is the function form of (*Tensor[T]).IsSigned.
func IsSigned[T DType](t *Tensor[T]) bool { return t.IsSigned() }

// IsReal reports a non-complex dtype（aten::is_real；torch 无同名 Python
// 属性，探针确认，仅 aten 层存在）.
func (t *Tensor[T]) IsReal() bool { return isRealType[T]() }

// IsReal is the function form of (*Tensor[T]).IsReal.
func IsReal[T DType](t *Tensor[T]) bool { return t.IsReal() }

// IsNonzero reports the truthiness of a 0-dim tensor (aten::is_nonzero;
// NaN 为非零——torch 探针；>1 元素报错 "Boolean value of Tensor with more
// than one value is ambiguous").
func (t *Tensor[T]) IsNonzero() (bool, error) {
	if t.Impl.Numel != 1 {
		return false, fmt.Errorf("%w: IsNonzero on tensor with %d elements (0-dim only)", ErrShapeMismatch, t.Impl.Numel)
	}
	return !eqAny(any(flatValue(t, 0)), any(zeroTyped[T]())), nil
}

// IsNonzero is the function form of (*Tensor[T]).IsNonzero.
func IsNonzero[T DType](t *Tensor[T]) (bool, error) { return t.IsNonzero() }

// IsSameSize reports identical shapes (aten::is_same_size; probe: 0-dim
// vs 0-dim true, 0-dim vs [1] false).
func (t *Tensor[T]) IsSameSize(other *Tensor[T]) bool {
	return slices.Equal(t.Impl.Sizes, other.Impl.Sizes)
}

// IsSameSize is the function form of (*Tensor[T]).IsSameSize.
func IsSameSize[T DType](a, b *Tensor[T]) bool { return a.IsSameSize(b) }

// IsSetTo reports whether other shares t's storage at the same offset with
// the same sizes and strides (aten::is_set_to; probes: t vs t true,
// narrow[1:4] vs narrow[1:4] true, narrow vs base false, different backing
// arrays with identical shapes false, transposed shape false).
func (t *Tensor[T]) IsSetTo(other *Tensor[T]) bool {
	if len(t.Impl.Data) > 0 && len(other.Impl.Data) > 0 && &t.Impl.Data[0] != &other.Impl.Data[0] {
		return false
	}
	// 空 storage 无法取地址，退化为形状/offset 判据（numel==0 边界，torch 未钉）。
	return t.Impl.Offset == other.Impl.Offset &&
		slices.Equal(t.Impl.Sizes, other.Impl.Sizes) &&
		slices.Equal(t.Impl.Strides, other.Impl.Strides)
}

// IsSetTo is the function form of (*Tensor[T]).IsSetTo.
func IsSetTo[T DType](a, b *Tensor[T]) bool { return a.IsSetTo(b) }

// Ndim returns the rank（aten::dim 的 Go 语义；方法名避开既有 Dim(i) 取维长）.
func (t *Tensor[T]) Ndim() int { return len(t.Impl.Sizes) }

// GetDevice returns the device ordinal: -1 on CPU（torch 探针：CPU 张量
// get_device() == -1，不是 0——任务描述与探针不一致，按探针钉）.
func (t *Tensor[T]) GetDevice() int { return -1 }

// ---------------------------------------------------------------------------
// bookkeeping（detach/alias/copy_ 家族）
// ---------------------------------------------------------------------------

// Detach returns a handle sharing t's storage with the graph cut
// (aten::detach; probes: same storage, requires_grad false, grad_fn nil;
// 写穿会影响原张量).
func (t *Tensor[T]) Detach() *Tensor[T] {
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
	// setSizesAndStrides 不会失败：复制自合法张量。
	_ = res.SetSizesAndStrides(t.Impl.Sizes, t.Impl.Strides)
	return &Tensor[T]{Impl: res}
}

// Detach is the function form of (*Tensor[T]).Detach.
func Detach[T DType](t *Tensor[T]) *Tensor[T] { return t.Detach() }

// DetachInplace clears the graph flags on t itself and returns self
// (aten::detach_; probe: 非 leaf 也合法、返回 self、图被切断).
func (t *Tensor[T]) DetachInplace() *Tensor[T] {
	t.Impl.GradFn = nil
	t.Impl.RequiresGrad = false
	return t
}

// DetachInplace is the function form of (*Tensor[T]).DetachInplace.
func DetachInplace[T DType](t *Tensor[T]) *Tensor[T] { return t.DetachInplace() }

// DetachCopy returns an untracked value copy（torch detach().clone() 语义，
// 独立 storage）.
func (t *Tensor[T]) DetachCopy() *Tensor[T] { return &Tensor[T]{Impl: t.CloneImpl()} }

// DetachCopy is the function form of (*Tensor[T]).DetachCopy.
func DetachCopy[T DType](t *Tensor[T]) *Tensor[T] { return t.DetachCopy() }

// Alias returns t itself (aten::alias; probe `a is t` → True 恒等).
func (t *Tensor[T]) Alias() *Tensor[T] { return t }

// Alias is the function form of (*Tensor[T]).Alias.
func Alias[T DType](t *Tensor[T]) *Tensor[T] { return t }

// AliasCopy returns an independent copy (aten::alias_copy == clone).
func (t *Tensor[T]) AliasCopy() *Tensor[T] { return t.Clone() }

// AliasCopy is the function form of (*Tensor[T]).AliasCopy.
func AliasCopy[T DType](t *Tensor[T]) *Tensor[T] { return t.AliasCopy() }

// CopyInplace copies src into t with broadcasting (aten::copy_; probes:
// [1]→[3]、[3]→[2,3]、(2,1)→(2,3) 广播；缩形报错；自拷贝安全。跨 dtype
// 版本未支持——泛型参数已钉死同 dtype，报告项).
func CopyInplace[T DType](t, src *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("copy_", t); err != nil {
		return nil, err
	}
	shape, err := broadcastShapes(t.Impl.Sizes, src.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	if !shapeEq(shape, t.Impl.Sizes) {
		return nil, fmt.Errorf("%w: copy_: output with shape %v doesn't match the broadcast shape %v", ErrShapeMismatch, t.Impl.Sizes, shape)
	}
	inplaceCopy(t, &Tensor[T]{Impl: broadcastImpls(shape, src)})
	return t, nil
}

// CopyInplace is the method form of CopyInplace.
func (t *Tensor[T]) CopyInplace(src *Tensor[T]) (*Tensor[T], error) { return CopyInplace(t, src) }

// CopyFrom writes src's values into t in place（aten 内部件 _copy_from 的
// 薄壳：同形状、无广播、无图处理——doc 注明内部部件）.
func CopyFrom[T DType](t, src *Tensor[T]) (*Tensor[T], error) {
	if !shapeEq(t.Impl.Sizes, src.Impl.Sizes) {
		return nil, fmt.Errorf("%w: copy_from: %v vs %v", ErrShapeMismatch, t.Impl.Sizes, src.Impl.Sizes)
	}
	inplaceCopy(t, src)
	return t, nil
}

// CopyFrom is the method form of CopyFrom.
func (t *Tensor[T]) CopyFrom(src *Tensor[T]) (*Tensor[T], error) { return CopyFrom(t, src) }

// CopyFromAndResize copies src's values and resizes t to src's shape
// （aten 内部件 _copy_from_and_resize 薄壳。差异注明：本仓库共享 impl 的视图
// 会跟着换存储，torch 视图保旧存储；图标志清除）.
func CopyFromAndResize[T DType](t, src *Tensor[T]) (*Tensor[T], error) {
	data := make([]T, 0, src.Impl.Numel)
	for v := range src.IterSeq() {
		data = append(data, v)
	}
	t.Impl.Data = data
	if err := t.Impl.SetSizesAndStrides(src.Impl.Sizes, nil); err != nil {
		return nil, err
	}
	t.Impl.Offset = 0
	t.Impl.GradFn = nil
	t.Impl.RequiresGrad = false
	return t, nil
}

// CopyFromAndResize is the method form of CopyFromAndResize.
func (t *Tensor[T]) CopyFromAndResize(src *Tensor[T]) (*Tensor[T], error) {
	return CopyFromAndResize(t, src)
}

// AsStridedInplace re-strides t in place (aten::as_strided_; probe: 数据
// 指针不变、返回 self、越界报 setStorage 错). 复用 as_strided 校验判据。
func AsStridedInplace[T DType](t *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	if err := asStridedCheck(t, sizes, strides, offset); err != nil {
		return nil, err
	}
	if err := t.Impl.SetSizesAndStrides(sizes, strides); err != nil {
		return nil, err
	}
	t.Impl.Offset += offset
	return t, nil
}

// AsStridedInplace is the method form of AsStridedInplace.
func (t *Tensor[T]) AsStridedInplace(sizes, strides []int, offset int) (*Tensor[T], error) {
	return AsStridedInplace(t, sizes, strides, offset)
}

// ExpandCopy returns a materialized contiguous copy of the expand view
// (aten::expand_copy; probe FD: 每个源元素梯度为展开倍数——sumToShape).
func (t *Tensor[T]) ExpandCopy(sizes ...int) (*Tensor[T], error) {
	src := t.Impl.Sizes
	return record("ExpandCopy", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			e, err := t.expandInto(sizes)
			if err != nil {
				return nil, err
			}
			return &Tensor[T]{Impl: e.CloneImpl()}, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(g, src)
			return []*Tensor[T]{ga}, err
		})
}

// ExpandCopy is the function form of (*Tensor[T]).ExpandCopy.
func ExpandCopy[T DType](t *Tensor[T], sizes ...int) (*Tensor[T], error) {
	return t.ExpandCopy(sizes...)
}

// DiagonalCopy returns a copy of the diagonal (aten::diagonal_copy; 与
// Diagonal 同核物化，torch Python 层未暴露、仅 aten 存在——探针确认).
func (t *Tensor[T]) DiagonalCopy(offset, dim1, dim2 int) (*Tensor[T], error) {
	return t.Diagonal(offset, dim1, dim2)
}

// DiagonalCopy is the function form of (*Tensor[T]).DiagonalCopy.
func DiagonalCopy[T DType](t *Tensor[T], offset, dim1, dim2 int) (*Tensor[T], error) {
	return t.DiagonalCopy(offset, dim1, dim2)
}

// DiagonalScatter writes src onto the diagonal of a copy of t and returns
// the new tensor (aten::diagonal_scatter; probes: src 须等于 diagonal 切片
// 形状 keptSizes+[diagLen]；可微——g 对角位清零直传、src 梯度为对角收集).
func (t *Tensor[T]) DiagonalScatter(src *Tensor[T], offset, dim1, dim2 int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d1, d2 := normDim(dim1, n), normDim(dim2, n)
	if d1 < 0 || d2 < 0 {
		return nil, fmt.Errorf("%w: diagonal_scatter dims %d,%d of rank %d", ErrDimInvalid, dim1, dim2, n)
	}
	if d1 == d2 {
		return nil, fmt.Errorf("%w: diagonal_scatter dims %d and %d identical", ErrDimInvalid, dim1, dim2)
	}
	rowOff, colOff := 0, 0
	if offset >= 0 {
		colOff = offset
	} else {
		rowOff = -offset
	}
	diagLen := max(min(t.Impl.Sizes[d1]-rowOff, t.Impl.Sizes[d2]-colOff), 0)
	kept := make([]int, 0, n-2)
	for i := range n {
		if i != d1 && i != d2 {
			kept = append(kept, i)
		}
	}
	keptSizes := make([]int, len(kept))
	for j, k := range kept {
		keptSizes[j] = t.Impl.Sizes[k]
	}
	want := append(append([]int(nil), keptSizes...), diagLen)
	if !shapeEq(src.Impl.Sizes, want) {
		return nil, fmt.Errorf("%w: diagonal_scatter expected src to have a size equal to the slice of self %v, got %v", ErrShapeMismatch, want, src.Impl.Sizes)
	}
	keptStrides := make([]int, len(kept))
	for j, k := range kept {
		keptStrides[j] = t.Impl.Strides[k]
	}
	_ = keptStrides
	return record("DiagonalScatter", []*Tensor[T]{t, src},
		func() (*Tensor[T], error) {
			out := t.Clone()
			cs := contigStrides(t.Impl.Sizes)
			cKept := make([]int, len(kept))
			for j, k := range kept {
				cKept[j] = cs[k]
			}
			sc := src.ContiguousInto()
			flat := 0
			diagEnumerate(keptSizes, cKept, diagLen, func(base, i, f int) {
				out.Impl.Data[out.Impl.Offset+base+(i+rowOff)*cs[d1]+(i+colOff)*cs[d2]] = sc.Impl.Data[flat]
				flat++
			})
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			gx := gc.Clone()
			gsrc := make([]T, product(want))
			cs := contigStrides(t.Impl.Sizes)
			cKept := make([]int, len(kept))
			for j, k := range kept {
				cKept[j] = cs[k]
			}
			var zero T
			flat := 0
			diagEnumerate(keptSizes, cKept, diagLen, func(base, i, f int) {
				p := base + (i+rowOff)*cs[d1] + (i+colOff)*cs[d2]
				gsrc[flat] = gc.Impl.Data[gc.Impl.Offset+p]
				gx.Impl.Data[gx.Impl.Offset+p] = zero
				flat++
			})
			gsrcT, err := tensorFrom(gsrc, want)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gx, gsrcT}, nil
		})
}

// DiagonalScatter is the function form of (*Tensor[T]).DiagonalScatter.
func DiagonalScatter[T DType](t, src *Tensor[T], offset, dim1, dim2 int) (*Tensor[T], error) {
	return t.DiagonalScatter(src, offset, dim1, dim2)
}

// FillScalar returns a new tensor of t's sizes filled with v（aten::fill 的
// 函数态薄壳；fill 无导数，不建图）.
func FillScalar[T DType](t *Tensor[T], v T) (*Tensor[T], error) {
	return Full(v, t.Impl.Sizes...)
}

// FillScalar is the method form of FillScalar.
func (t *Tensor[T]) FillScalar(v T) (*Tensor[T], error) { return FillScalar(t, v) }

// FillDiagonal fills the diagonal in place and returns self (aten::
// fill_diagonal_; probes: ≥3 维要求各维等长并写 t[p,p,…,p]；1-D 报错；
// 2D 允许矩形，dseg=min(m,n)，wrap=true 时对角段起点行 0, dseg+1, 2(dseg+1)…
// 列每段回到 0；nD 忽略 wrap——torch 探针 3,3,3 wrap 与 nowrap 同值).
func FillDiagonal[T DType](t *Tensor[T], v T, wrap bool) (*Tensor[T], error) {
	if err := inplaceGuard("fill_diagonal_", t); err != nil {
		return nil, err
	}
	n := len(t.Impl.Sizes)
	if n < 2 {
		return nil, fmt.Errorf("%w: fill_diagonal requires at least 2 dimensions", ErrDimInvalid)
	}
	if n > 2 {
		// nD（≥3）要求各维等长（torch 探针 [2,3,4] 报错）；2D 允许矩形。
		for i := 1; i < n; i++ {
			if t.Impl.Sizes[i] != t.Impl.Sizes[0] {
				return nil, fmt.Errorf("%w: fill_diagonal: all dimensions of input must be of equal length, got %v", ErrShapeMismatch, t.Impl.Sizes)
			}
		}
	}
	if n == 2 {
		m, cols := t.Impl.Sizes[0], t.Impl.Sizes[1]
		d := min(m, cols)
		if wrap {
			for start := 0; start < m; start += d + 1 {
				for i := range d {
					if r := start + i; r < m {
						t.WriteFlat(r*cols+i, v)
					}
				}
			}
			return t, nil
		}
		for i := range d {
			t.WriteFlat(i*cols+i, v)
		}
		return t, nil
	}
	idx := make([]int, n)
	for p := range t.Impl.Sizes[0] {
		off := t.Impl.Offset
		for j := range idx {
			idx[j] = p
			off += p * t.Impl.Strides[j]
		}
		t.Impl.Data[off] = v
	}
	return t, nil
}

// FillDiagonal is the method form of FillDiagonal.
func (t *Tensor[T]) FillDiagonal(v T, wrap bool) (*Tensor[T], error) {
	return FillDiagonal(t, v, wrap)
}

// ---------------------------------------------------------------------------
// functional 薄壳（gru_cell / linear / eq_ 族 in-place 比较）
// ---------------------------------------------------------------------------

// GruCell runs one GRU step (torch._VF.gru_cell; rnn.py:1777 pins):
// r=σ(gi_r+gh_r), z=σ(gi_z+gh_z), n=tanh(gi_n+r⊙gh_n), h'=(h−n)⊙z+n.
// input [*, in]、h0 [*, H]（batched——torch 1-D 报错，探针钉）；bIh/bHh 可为
// nil（torch 默认 None）。可微：Add/Mul/Sub/Sigmoid/Tanh 组合建图。
func GruCell[T DType](input, h0, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	if len(input.Impl.Sizes) < 2 || len(h0.Impl.Sizes) < 2 {
		return nil, fmt.Errorf("%w: gru_cell expects batched 2-D input and hidden", ErrDimInvalid)
	}
	h := h0.Impl.Sizes[len(h0.Impl.Sizes)-1]
	wit, err := wIh.T()
	if err != nil {
		return nil, err
	}
	gi, err := MatMul(input, wit)
	if err != nil {
		return nil, err
	}
	if bIh != nil {
		gi, err = gi.Add(bIh)
		if err != nil {
			return nil, err
		}
	}
	wht, err := wHh.T()
	if err != nil {
		return nil, err
	}
	hh, err := MatMul(h0, wht)
	if err != nil {
		return nil, err
	}
	if bHh != nil {
		hh, err = hh.Add(bHh)
		if err != nil {
			return nil, err
		}
	}
	gi3, err := gi.Split([]int{h, h, h}, -1)
	if err != nil {
		return nil, err
	}
	gh3, err := hh.Split([]int{h, h, h}, -1)
	if err != nil {
		return nil, err
	}
	r, err := gi3[0].Add(gh3[0])
	if err != nil {
		return nil, err
	}
	r, err = Sigmoid(r)
	if err != nil {
		return nil, err
	}
	z, err := gi3[1].Add(gh3[1])
	if err != nil {
		return nil, err
	}
	z, err = Sigmoid(z)
	if err != nil {
		return nil, err
	}
	rn, err := r.Mul(gh3[2])
	if err != nil {
		return nil, err
	}
	n, err := gi3[2].Add(rn)
	if err != nil {
		return nil, err
	}
	n, err = Tanh(n)
	if err != nil {
		return nil, err
	}
	hn, err := h0.Sub(n)
	if err != nil {
		return nil, err
	}
	hz, err := hn.Mul(z)
	if err != nil {
		return nil, err
	}
	return hz.Add(n)
}

// Linear is the functional affine map y = x @ Wᵀ + b (aten::linear;
// F.linear 探针钉: weight [out,in] 转置视图直接进 matmul)。bias 可为 nil。
// 可微：MatMul/Add 组合建图。
func Linear[T DType](input, weight, bias *Tensor[T]) (*Tensor[T], error) {
	wt, err := weight.T()
	if err != nil {
		return nil, err
	}
	out, err := MatMul(input, wt)
	if err != nil {
		return nil, err
	}
	if bias != nil {
		out, err = out.Add(bias)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// boolToT maps a bool tensor to T's 0/1 values（eq_ 写回探针钉：int 写 0/1、
// float 写 0.0/1.0、bool 写 true/false——torch 2.12.1 in-place 比较全部合法）.
func boolToT[T DType](b *Tensor[bool]) *Tensor[T] {
	data := make([]T, b.Impl.Numel)
	for i, v := range b.Impl.Data {
		if v {
			data[i] = oneTyped[T]()
		} else {
			data[i] = zeroTyped[T]()
		}
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	// setSizesAndStrides 不会失败：shape 复制自合法张量。
	_ = res.Impl.SetSizesAndStrides(b.Impl.Sizes, nil)
	return res
}

// EqInplace computes t==other elementwise and writes 0/1 back in place
// (aten::eq_; probes: 广播须保持 self 形状，缩形报错；int/float/bool 目标均合法).
func EqInplace[T DType](t, other *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("eq_", t, func() (*Tensor[T], error) {
		b, err := t.Eq(other)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// EqInplace is the method form of EqInplace.
func (t *Tensor[T]) EqInplace(other *Tensor[T]) (*Tensor[T], error) { return EqInplace(t, other) }

// GeInplace is the in-place >= counterpart (aten::ge_).
func GeInplace[T DType](t, other *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("ge_", t, func() (*Tensor[T], error) {
		b, err := t.Ge(other)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// GeInplace is the method form of GeInplace.
func (t *Tensor[T]) GeInplace(other *Tensor[T]) (*Tensor[T], error) { return GeInplace(t, other) }

// GtInplace is the in-place > counterpart (aten::gt_; probe: float 写 0.0/1.0).
func GtInplace[T DType](t, other *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("gt_", t, func() (*Tensor[T], error) {
		b, err := t.Gt(other)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// GtInplace is the method form of GtInplace.
func (t *Tensor[T]) GtInplace(other *Tensor[T]) (*Tensor[T], error) { return GtInplace(t, other) }

// LeInplace is the in-place <= counterpart (aten::le_; probe: 跨 int other
// 合法，float self 写 0.0/1.0).
func LeInplace[T DType](t, other *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("le_", t, func() (*Tensor[T], error) {
		b, err := t.Le(other)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// LeInplace is the method form of LeInplace.
func (t *Tensor[T]) LeInplace(other *Tensor[T]) (*Tensor[T], error) { return LeInplace(t, other) }

// ---------------------------------------------------------------------------
// in-place 比较族补全（aten::ne_/lt_/gt_.Scalar/greater_equal_…——此前已
// 提供 eq_/ge_/gt_.Tensor/le_.Tensor，本组补齐剩余重载）。写回 self dtype 的
// 0/1（bool self 合法，torch 2.12.1 探针钉），广播缩形报错与图守卫在
// inplaceWrite。
// ---------------------------------------------------------------------------

// NeInplace writes t!=other as 0/1 in place (aten::ne_.Tensor).
func NeInplace[T DType](t, other *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("ne_", t, func() (*Tensor[T], error) {
		b, err := t.Ne(other)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// NeInplace is the method form of NeInplace.
func (t *Tensor[T]) NeInplace(other *Tensor[T]) (*Tensor[T], error) { return NeInplace(t, other) }

// LtInplace writes t<other as 0/1 in place (aten::lt_.Tensor).
func LtInplace[T DType](t, other *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("lt_", t, func() (*Tensor[T], error) {
		b, err := t.Lt(other)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// LtInplace is the method form of LtInplace.
func (t *Tensor[T]) LtInplace(other *Tensor[T]) (*Tensor[T], error) { return LtInplace(t, other) }

// GtSInplace writes t>s as 0/1 in place (aten::greater_.Scalar，torch 别名 gt_.
// Scalar——greater_ 家族是 gt_ 的别名，见 native_functions.yaml `greater, alias
// for torch.gt`).
func GtSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("gt_", t, func() (*Tensor[T], error) {
		b, err := t.GtS(s)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// GtSInplace is the method form of GtSInplace.
func (t *Tensor[T]) GtSInplace(s T) (*Tensor[T], error) { return GtSInplace(t, s) }

// GeSInplace writes t>=s as 0/1 in place (aten::greater_equal_.Scalar，
// torch 别名 ge_.Scalar).
func GeSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("ge_", t, func() (*Tensor[T], error) {
		b, err := t.GeS(s)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// GeSInplace is the method form of GeSInplace.
func (t *Tensor[T]) GeSInplace(s T) (*Tensor[T], error) { return GeSInplace(t, s) }

// EqSInplace writes t==s as 0/1 in place (aten::eq_.Scalar).
func EqSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("eq_", t, func() (*Tensor[T], error) {
		b, err := t.EqS(s)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// EqSInplace is the method form of EqSInplace.
func (t *Tensor[T]) EqSInplace(s T) (*Tensor[T], error) { return EqSInplace(t, s) }

// NeSInplace writes t!=s as 0/1 in place (aten::ne_.Scalar).
func NeSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("ne_", t, func() (*Tensor[T], error) {
		b, err := t.NeS(s)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// NeSInplace is the method form of NeSInplace.
func (t *Tensor[T]) NeSInplace(s T) (*Tensor[T], error) { return NeSInplace(t, s) }

// LtSInplace writes t<s as 0/1 in place (aten::lt_.Scalar).
func LtSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("lt_", t, func() (*Tensor[T], error) {
		b, err := t.LtS(s)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// LtSInplace is the method form of LtSInplace.
func (t *Tensor[T]) LtSInplace(s T) (*Tensor[T], error) { return LtSInplace(t, s) }

// LeSInplace writes t<=s as 0/1 in place (aten::le_.Scalar).
func LeSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("le_", t, func() (*Tensor[T], error) {
		b, err := t.LeS(s)
		if err != nil {
			return nil, err
		}
		return boolToT[T](b), nil
	})
}

// LeSInplace is the method form of LeSInplace.
func (t *Tensor[T]) LeSInplace(s T) (*Tensor[T], error) { return LeSInplace(t, s) }

// ---------------------------------------------------------------------------
// in-place 数学薄壳（heaviside_/deg2rad_/i0_/nan_to_num_）。arccos_ 不另设：
// aten arccos_ 即 acos_ 的别名（native_functions.yaml `arccos, alias of acos`），
// 已有 AcosInplace 覆盖。
// ---------------------------------------------------------------------------

// HeavisideInplace applies the step function in place (aten::heaviside_).
// 非可微（Heaviside 不建图），仅写回.
func HeavisideInplace[T DType](t, values *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("heaviside_", t, func() (*Tensor[T], error) { return t.Heaviside(values) })
}

// HeavisideInplace is the method form of HeavisideInplace.
func (t *Tensor[T]) HeavisideInplace(values *Tensor[T]) (*Tensor[T], error) {
	return HeavisideInplace(t, values)
}

// Deg2RadInplace converts degrees to radians in place (aten::deg2rad_).
// torch 拒绝 int self（`result type Float can't be cast to the desired output
// type Long` 探针钉）；本仓库 int64 T 沿 Deg2Rad 的截断写回 divergence.
func Deg2RadInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("deg2rad_", t, t.Deg2Rad)
}

// Deg2RadInplace is the method form of Deg2RadInplace.
func (t *Tensor[T]) Deg2RadInplace() (*Tensor[T], error) { return Deg2RadInplace(t) }

// I0Inplace applies the Bessel I0 in place (aten::i0_)；I0 前向专用（零梯度），
// in-place 只写值.
func I0Inplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("i0_", t, t.I0)
}

// I0Inplace is the method form of I0Inplace.
func (t *Tensor[T]) I0Inplace() (*Tensor[T], error) { return I0Inplace(t) }

// NanToNumInplace replaces NaN/±Inf in place (aten::nan_to_num_)；参数语义与
// NanToNum 相同（nil 用各 dtype 的默认替换值）.
func NanToNumInplace[T DType](t *Tensor[T], nan, posinf, neginf *float64) (*Tensor[T], error) {
	return inplaceWrite("nan_to_num_", t, func() (*Tensor[T], error) { return t.NanToNum(nan, posinf, neginf) })
}

// NanToNumInplace is the method form of NanToNumInplace.
func (t *Tensor[T]) NanToNumInplace(nan, posinf, neginf *float64) (*Tensor[T], error) {
	return NanToNumInplace(t, nan, posinf, neginf)
}
