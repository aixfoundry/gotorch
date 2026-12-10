package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// misc_final.go：杂项最终清扫批次（W69）。薄别名/映射与小型真实现集中于此，
// 勿动既有领域文件；内核全部只调用复用。探针全部来自 torch 2.12.1 CPU
// wrapper（/home/pana/.local/share/gotorch-pylibs/gotorch-py3），钉值写在
// 各 doc comment 与 misc_final_test.go。

// ---------------------------------------------------------------------------
// 薄别名/映射总表（Go 签名 → aten）
//
//	FillScalar(t, v)                      → aten::fill.Scalar      （tensor_meta.go 既有，本文件仅报告映射）
//	VSplitInt/VSplitArray                 → aten::vsplit.int/.array（dim 0、rank ≥ 2，探针钉）
//	LogicalAnd/Not/Or/XorInplace          → aten::logical_{and,not,or,xor}_
//	MaskedFillT                           → aten::masked_fill.Tensor（value 仅 0-D）
//	MaskedFillInplace/MaskedFillSInplace  → aten::masked_fill_.Scalar
//	MaskedFillTInplace                    → aten::masked_fill_.Tensor
//	IndexFillSDim                         → aten::index_fill_.int_Scalar（既有 IndexFill 的显式命名薄壳）
//	IndexFillTDim                         → aten::index_fill_.int_Tensor（value 仅 0-D）
//	ScatterReduce（既有=scatter_reduce.two，报告映射）
//	ScatterReduceInplace                  → aten::scatter_reduce_.two
//	RequiresGradSet                       → aten::requires_grad_（SetRequiresGrad 薄壳）
//	RetainGrad                            → aten::retain_grad（no-op，doc 差异）
//	RetainsGrad                           → aten::retains_grad（探针 bool）
//	SetData                               → aten::set_data（Set_ 薄壳，storage 语义差异 doc）
//	RemainderST                           → aten::remainder.Scalar_Tensor
//	ResultTypeSS/ST/TS                    → aten::result_type.Scalar_Scalar/Scalar_Tensor/Tensor_Scalar
//	LinspaceST/STOut/TS/TSOut             → aten::linspace.{Scalar_Tensor,Scalar_Tensor_out,Tensor_Scalar,Tensor_Scalar_out}
//	RandLike/RandnLike                    → aten::rand_like/randn_like
//	XlogyOut/XlogyOutSelf/XlogyOutOther   → aten::xlogy.OutTensor/OutScalar_Self/OutScalar_Other
// ---------------------------------------------------------------------------

// --- vsplit（aten::vsplit.int/.array）：沿 dim 0 拆分，rank ≥ 2（探针：
// 1-D 报 "requires a tensor with at least 2 dimension"；HSplit 是 dim 1）---

// VSplitInt splits t along dim 0 into `sections` equal parts (aten::
// vsplit.int): rank ≥ 2 required, dim 0 divisible by sections.
func VSplitInt[T DType](t *Tensor[T], sections int) ([]*Tensor[T], error) {
	dim, err := splitRankCheck(t, "torch.vsplit", 2, 0)
	if err != nil {
		return nil, err
	}
	if err := splitIntCheck(t.impl.sizes[dim], sections, dim); err != nil {
		return nil, err
	}
	return t.TensorSplit(sections, dim)
}

// VSplitInt is the method form of VSplitInt.
func (t *Tensor[T]) VSplitInt(sections int) ([]*Tensor[T], error) { return VSplitInt(t, sections) }

// VSplitArray splits t along dim 0 at the given boundaries (aten::vsplit
// .array)；负数折叠、可留空段，语义同 HSplitArray（探针 [3,-3] →
// [(3,3),(0,3),(3,3)]）.
func VSplitArray[T DType](t *Tensor[T], sections []int) ([]*Tensor[T], error) {
	dim, err := splitRankCheck(t, "torch.vsplit", 2, 0)
	if err != nil {
		return nil, err
	}
	return splitAtBounds(t, dim, t.impl.sizes[dim], sections)
}

// VSplitArray is the method form of VSplitArray.
func (t *Tensor[T]) VSplitArray(sections []int) ([]*Tensor[T], error) {
	return VSplitArray(t, sections)
}

// --- logical_*_ in-place（bool 语义按 truthy 写回；float/int self 写 1/0，
// 探针 [1.0,0.0,2.0] & [1,0,0] → [1.0,0.0,0.0]、返回 self）---

// boolAsT converts a bool tensor to T values in logical order（复用
// tensor_meta.go 的 boolToT）.

// LogicalAndInplace writes a&&b into a in place (aten::logical_and_).
func LogicalAndInplace[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("logical_and_", a, func() (*Tensor[T], error) {
		out, err := LogicalAnd(a, b)
		if err != nil {
			return nil, err
		}
		return boolToT[T](out), nil
	})
}

// LogicalAndInplace is the method form of LogicalAndInplace.
func (a *Tensor[T]) LogicalAndInplace(b *Tensor[T]) (*Tensor[T], error) {
	return LogicalAndInplace(a, b)
}

// LogicalNotInplace writes ¬a into a in place (aten::logical_not_).
func LogicalNotInplace[T DType](a *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("logical_not_", a, func() (*Tensor[T], error) {
		out, err := a.LogicalNot()
		if err != nil {
			return nil, err
		}
		return boolToT[T](out), nil
	})
}

// LogicalNotInplace is the method form of LogicalNotInplace.
func (a *Tensor[T]) LogicalNotInplace() (*Tensor[T], error) { return LogicalNotInplace(a) }

// LogicalOrInplace writes a||b into a in place (aten::logical_or_).
func LogicalOrInplace[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("logical_or_", a, func() (*Tensor[T], error) {
		out, err := LogicalOr(a, b)
		if err != nil {
			return nil, err
		}
		return boolToT[T](out), nil
	})
}

// LogicalOrInplace is the method form of LogicalOrInplace.
func (a *Tensor[T]) LogicalOrInplace(b *Tensor[T]) (*Tensor[T], error) {
	return LogicalOrInplace(a, b)
}

// LogicalXorInplace writes a!=b into a in place (aten::logical_xor_).
func LogicalXorInplace[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("logical_xor_", a, func() (*Tensor[T], error) {
		out, err := LogicalXor(a, b)
		if err != nil {
			return nil, err
		}
		return boolToT[T](out), nil
	})
}

// LogicalXorInplace is the method form of LogicalXorInplace.
func (a *Tensor[T]) LogicalXorInplace(b *Tensor[T]) (*Tensor[T], error) {
	return LogicalXorInplace(a, b)
}

// --- masked_fill.Tensor / masked_fill_（value 仅 0-D，探针 rank-1 numel-1
// 也报 "only supports a 0-dimensional value tensor"）---

// maskedFillValueOf pins a masked_fill value tensor to 0-D and returns its
// scalar（torch 拒绝 rank-1 单元素 value）.
func maskedFillValueOf[T DType](value *Tensor[T]) (T, error) {
	if len(value.impl.sizes) != 0 {
		return zeroTyped[T](), fmt.Errorf("%w: masked_fill_ only supports a 0-dimensional value tensor, but got tensor with %d dimension(s)", ErrShapeMismatch, len(value.impl.sizes))
	}
	return flatValue(value, 0), nil
}

// MaskedFillT replaces mask-true elements with the 0-D tensor value
// (aten::masked_fill.Tensor).
func MaskedFillT[T DType](t *Tensor[T], mask *Tensor[bool], value *Tensor[T]) (*Tensor[T], error) {
	v, err := maskedFillValueOf(value)
	if err != nil {
		return nil, err
	}
	return t.MaskedFill(mask, v)
}

// MaskedFillT is the method form of MaskedFillT.
func (t *Tensor[T]) MaskedFillT(mask *Tensor[bool], value *Tensor[T]) (*Tensor[T], error) {
	return MaskedFillT(t, mask, value)
}

// MaskedFillSInplace writes masked_fill(mask, value) into t in place
// (aten::masked_fill_.Scalar；返回 self).
func MaskedFillSInplace[T DType](t *Tensor[T], mask *Tensor[bool], value T) (*Tensor[T], error) {
	return inplaceWrite("masked_fill_", t, func() (*Tensor[T], error) { return t.MaskedFill(mask, value) })
}

// MaskedFillSInplace is the method form of MaskedFillSInplace.
func (t *Tensor[T]) MaskedFillSInplace(mask *Tensor[bool], value T) (*Tensor[T], error) {
	return MaskedFillSInplace(t, mask, value)
}

// MaskedFillInplace is the .Scalar overload's primary in-place name（与
// MaskedFillSInplace 同核的薄别名）.
func MaskedFillInplace[T DType](t *Tensor[T], mask *Tensor[bool], value T) (*Tensor[T], error) {
	return MaskedFillSInplace(t, mask, value)
}

// MaskedFillInplace is the method form of MaskedFillInplace.
func (t *Tensor[T]) MaskedFillInplace(mask *Tensor[bool], value T) (*Tensor[T], error) {
	return MaskedFillInplace(t, mask, value)
}

// MaskedFillTInplace writes masked_fill(mask, 0-D tensor value) into t in
// place (aten::masked_fill_.Tensor；返回 self).
func MaskedFillTInplace[T DType](t *Tensor[T], mask *Tensor[bool], value *Tensor[T]) (*Tensor[T], error) {
	v, err := maskedFillValueOf(value)
	if err != nil {
		return nil, err
	}
	return MaskedFillSInplace(t, mask, v)
}

// MaskedFillTInplace is the method form of MaskedFillTInplace.
func (t *Tensor[T]) MaskedFillTInplace(mask *Tensor[bool], value *Tensor[T]) (*Tensor[T], error) {
	return MaskedFillTInplace(t, mask, value)
}

// --- index_fill_.int_Scalar / .int_Tensor（既有 IndexFill=.Scalar 的显式
// 命名薄壳；Tensor 版 value 仅 0-D，探针拒绝 per-index 张量）---

// IndexFillSDim fills positions along dim with a scalar (aten::index_fill_
// .int_Scalar) — explicit-name shell over IndexFill.
func IndexFillSDim[T DType](t *Tensor[T], dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return t.IndexFill(dim, index, value)
}

// IndexFillSDim is the method form of IndexFillSDim.
func (t *Tensor[T]) IndexFillSDim(dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return t.IndexFill(dim, index, value)
}

// IndexFillTDim fills positions along dim with a 0-D tensor value
// (aten::index_fill_.int_Tensor).
func IndexFillTDim[T DType](t *Tensor[T], dim int, index *Tensor[int64], value *Tensor[T]) (*Tensor[T], error) {
	if len(value.impl.sizes) != 0 {
		return nil, fmt.Errorf("%w: index_fill_ only supports a 0-dimensional value tensor, but got tensor with %d dimension(s)", ErrShapeMismatch, len(value.impl.sizes))
	}
	return t.IndexFill(dim, index, flatValue(value, 0))
}

// IndexFillTDim is the method form of IndexFillTDim.
func (t *Tensor[T]) IndexFillTDim(dim int, index *Tensor[int64], value *Tensor[T]) (*Tensor[T], error) {
	return IndexFillTDim(t, dim, index, value)
}

// --- scatter_reduce_.two（base ScatterReduce=scatter_reduce.two 已实现，
// 本壳补 in-place；返回 self）---

// ScatterReduceInplace folds src into t at index positions along dim in
// place (aten::scatter_reduce_.two).
func ScatterReduceInplace[T DType](t *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	if err := inplaceGuard("scatter_reduce_", t); err != nil {
		return nil, err
	}
	out, err := t.ScatterReduce(dim, index, src, reduce, includeSelf)
	if err != nil {
		return nil, err
	}
	inplaceCopy(t, out)
	return t, nil
}

// ScatterReduceInplace is the method form of ScatterReduceInplace.
func (t *Tensor[T]) ScatterReduceInplace(dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	return ScatterReduceInplace(t, dim, index, src, reduce, includeSelf)
}

// ---------------------------------------------------------------------------
// 真实现
// ---------------------------------------------------------------------------

// dtypeEps is torch.finfo(T).eps（rms_norm eps=None 默认；f64 2⁻⁵²、f32 2⁻²³，
// 探针 [1e-7] f64 → 0.9890793030567286 反推 rms²=e+1e-14）.
func dtypeEps[T DType]() float64 {
	if _, ok := any(zeroTyped[T]()).(float32); ok {
		return 1.1920928955078125e-07
	}
	return 2.220446049250313e-16
}

// RmsNorm scales each normalized-dim slice by x/rms(x) then the optional
// weight (aten::rms_norm; torch.rms_norm(input, normalized_shape, weight,
// eps) — 探针钉 weight 在 eps 之前). normalizedShape must match x's trailing
// dims; eps nil = dtype eps (torch None). Backward:
//
//	gx_j = inv·(ĝ_j − x_j·inv²·Σ(ĝ·x)/N),  ĝ = g·w,  inv = 1/sqrt(Σx²/N+eps)
//	gw_k = Σ_batch g·x·inv
//
// 可微 FD 双叶钉值（misc_final_test.go）。
func RmsNorm[T DType](x *Tensor[T], normalizedShape []int, weight *Tensor[T], eps *float64) (*Tensor[T], error) {
	sizes := x.impl.sizes
	r := len(sizes)
	k := len(normalizedShape)
	if k == 0 || k > r {
		return nil, fmt.Errorf("%w: rms_norm normalizedShape %v for rank %d", ErrShapeMismatch, normalizedShape, r)
	}
	if !slices.Equal(sizes[r-k:], normalizedShape) {
		return nil, fmt.Errorf("%w: Given normalized_shape=%v, expected input with shape [*%v], but got input of size%v", ErrShapeMismatch, normalizedShape, normalizedShape, sizes)
	}
	if weight != nil && !slices.Equal(weight.impl.sizes, normalizedShape) {
		return nil, fmt.Errorf("%w: Expected weight to be of same shape as normalized_shape, but got weight of shape %v and normalized_shape=%v", ErrShapeMismatch, weight.impl.sizes, normalizedShape)
	}
	e := dtypeEps[T]()
	if eps != nil {
		e = *eps
	}
	M, N := product(sizes[:r-k]), product(normalizedShape)
	inputs := []*Tensor[T]{x}
	if weight != nil {
		inputs = append(inputs, weight)
	}
	inv := make([]float64, M)
	return record("RmsNorm", inputs,
		func() (*Tensor[T], error) {
			xf := logicalFloats(x)
			var wf []float64
			if weight != nil {
				wf = logicalFloats(weight)
			}
			data := make([]T, len(xf))
			for m := range M {
				base := m * N
				ss := 0.0
				for j := range N {
					ss += xf[base+j] * xf[base+j]
				}
				in := 1 / math.Sqrt(ss/float64(N)+e)
				inv[m] = in
				for j := range N {
					v := xf[base+j] * in
					if wf != nil {
						v *= wf[j]
					}
					data[base+j] = fromFloat64[T](v)
				}
			}
			return tensorFrom(data, sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gf := logicalFloats(g)
			xf := logicalFloats(x)
			var wf []float64
			if weight != nil {
				wf = logicalFloats(weight)
			}
			dx := make([]T, len(gf))
			var gwAcc []float64
			if weight != nil {
				gwAcc = make([]float64, N)
			}
			for m := range M {
				base := m * N
				in := inv[m]
				s := 0.0
				for j := range N {
					dh := gf[base+j]
					if wf != nil {
						dh *= wf[j]
					}
					s += dh * xf[base+j]
				}
				for j := range N {
					dh := gf[base+j]
					if wf != nil {
						dh *= wf[j]
					}
					dx[base+j] = fromFloat64[T](in * (dh - xf[base+j]*in*in*s/float64(N)))
					if gwAcc != nil {
						gwAcc[j] += gf[base+j] * xf[base+j] * in
					}
				}
			}
			gx, err := tensorFrom(dx, sizes)
			if err != nil {
				return nil, err
			}
			grads := []*Tensor[T]{gx}
			if weight != nil {
				gw, err := tensorFrom(floatsAsT[T](gwAcc), normalizedShape)
				if err != nil {
					return nil, err
				}
				grads = append(grads, gw)
			}
			return grads, nil
		})
}

// RmsNorm is the method form of RmsNorm.
func (x *Tensor[T]) RmsNorm(normalizedShape []int, weight *Tensor[T], eps *float64) (*Tensor[T], error) {
	return RmsNorm(x, normalizedShape, weight, eps)
}

// NormExceptDim computes the L2 norm over all dims except dim (aten::
// norm_except_dim, weight_norm 的分母；p=2 — aten 的 pow 形参本壳固定 2).
// 探针钉 dim 语义：dim == -1 → 全维归约成标量（torch weight_norm.cpp 特例）；
// 其余 keepdim=true 输出除 dim 外全 1（rank3 dim1 → (1,3,1)）；rank1 dim0
// 无维可归约 → 逐元 |x|。keepdim=false 压掉被归约维。Backward: g·x/vals.
func NormExceptDim[T DType](t *Tensor[T], dim int, keepdim bool) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	if dim == -1 {
		// 全维归约 → 标量（探针 r3 dim-1 → ()）。
		ss := 0.0
		for v := range t.iterSeq() {
			f := asFloat64(v)
			ss += f * f
		}
		val := math.Sqrt(ss)
		return record("NormExceptDim", []*Tensor[T]{t},
			func() (*Tensor[T], error) { return Full(fromFloat64[T](val)) },
			func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
				gf := asFloat64(flatValue(g, 0))
				data := make([]T, t.impl.numel)
				i := 0
				for v := range t.iterSeq() {
					x := asFloat64(v)
					if val != 0 {
						data[i] = fromFloat64[T](gf * x / val)
					}
					i++
				}
				return []*Tensor[T]{contigLike(t, data)}, nil
			})
	}
	if dim < -n || dim >= n {
		return nil, fmt.Errorf("%w: Dimension out of range (expected to be in range of [%d, %d], but got %d)", ErrDimInvalid, -n, n-1, dim)
	}
	d := normDim(dim, n)
	drop := make([]bool, n)
	for i := range n {
		drop[i] = i != d
	}
	sizes := t.impl.sizes
	keepShape := make([]int, n)
	outShape := []int{sizes[d]}
	for i := range n {
		if drop[i] {
			keepShape[i] = 1
		} else {
			keepShape[i] = sizes[i]
		}
	}
	noReduce := n == 1 // rank1 dim0：无归约维 → 逐元 |x|（探针 [0,1,2,3]）
	var vals []float64
	return record("NormExceptDim", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			out, vs, _, err := normForward(t, drop, keepShape, outShape, 2, true)
			vals = vs
			if noReduce || keepdim {
				return out, err
			}
			return (&Tensor[T]{impl: out.impl}).Reshape(outShape...)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			idx := make([]int, n)
			i := 0
			for v := range t.iterSeq() {
				x := asFloat64(v)
				of := outIndex(idx, sizes, drop)
				if !noReduce && vals[of] != 0 {
					data[i] = fromFloat64[T](asFloat64(flatValue(g, of)) * x / vals[of])
				} else if noReduce {
					// |x| 逐元导数 = sign(x)
					data[i] = fromFloat64[T](asFloat64(flatValue(g, of)) * signFloat(x))
				}
				i++
				increment(idx, sizes)
			}
			return []*Tensor[T]{contigLike(t, data)}, nil
		})
}

// NormExceptDim is the method form of NormExceptDim.
func (t *Tensor[T]) NormExceptDim(dim int, keepdim bool) (*Tensor[T], error) {
	return NormExceptDim(t, dim, keepdim)
}

// --- in-place 薄壳族（base 已有，inplaceWrite 写回 self）---

// ThresholdInplace replaces t with threshold(t) in place (aten::threshold_;
// 探针 [-2,0.5,3] th=-0.5 val=-1 → [-1,0.5,3]、int [-2,5] th=0 val=-1 →
// [-1,5]).
func ThresholdInplace[T DType](t *Tensor[T], threshold, value T) (*Tensor[T], error) {
	return inplaceWrite("threshold_", t, func() (*Tensor[T], error) { return t.Threshold(threshold, value) })
}

// ThresholdInplace is the method form of ThresholdInplace.
func (t *Tensor[T]) ThresholdInplace(threshold, value T) (*Tensor[T], error) {
	return ThresholdInplace(t, threshold, value)
}

// MishInplace replaces t with mish(t) in place (aten::mish_; 探针
// [-1,0,1] → [-0.30340146137410895, 0, 0.8650983882673103]).
func MishInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("mish_", t, func() (*Tensor[T], error) { return t.Mish() })
}

// MishInplace is the method form of MishInplace.
func (t *Tensor[T]) MishInplace() (*Tensor[T], error) { return MishInplace(t) }

// RenormInplace rescales sub-tensors along dim to maxnorm in place
// (aten::renorm_; base Renorm 既有并已 FD).
func RenormInplace[T DType](t *Tensor[T], p float64, dim int, maxnorm float64) (*Tensor[T], error) {
	return inplaceWrite("renorm_", t, func() (*Tensor[T], error) { return t.Renorm(p, dim, maxnorm) })
}

// RenormInplace is the method form of RenormInplace.
func (t *Tensor[T]) RenormInplace(p float64, dim int, maxnorm float64) (*Tensor[T], error) {
	return RenormInplace(t, p, dim, maxnorm)
}

// Rad2DegInplace converts radians to degrees in place (aten::rad2deg_;
// 探针 [0.5,1] → [28.64788975654116, 57.29577951308232]).
func Rad2DegInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("rad2deg_", t, func() (*Tensor[T], error) { return t.Rad2Deg() })
}

// Rad2DegInplace is the method form of Rad2DegInplace.
func (t *Tensor[T]) Rad2DegInplace() (*Tensor[T], error) { return Rad2DegInplace(t) }

// NextAfterInplace writes nextafter(t, b) into t in place (aten::
// nextafter_; 探针 f32 1→2 = 1.0000001192092896，f64 = 1+2⁻⁵²).
func NextAfterInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("nextafter_", t, func() (*Tensor[T], error) { return t.NextAfter(b) })
}

// NextAfterInplace is the method form of NextAfterInplace.
func (t *Tensor[T]) NextAfterInplace(b *Tensor[T]) (*Tensor[T], error) {
	return NextAfterInplace(t, b)
}

// --- 梯度旗标/句柄族 ---

// RequiresGradSet toggles the leaf grad flag (aten::requires_grad_;
// SetRequiresGrad 的薄壳映射，非 leaf 报错同 torch).
func RequiresGradSet[T DType](t *Tensor[T], v bool) error { return t.SetRequiresGrad(v) }

// RequiresGradSet is the method form of RequiresGradSet.
func (t *Tensor[T]) RequiresGradSet(v bool) error { return t.SetRequiresGrad(v) }

// RetainGrad is a no-op (aten::retain_grad): 本仓库 backward 后梯度恒保留在
// 各节点上，无需 retain 旗标。torch 差异：requires_grad=False 的张量调用
// retain_grad 会报错，本壳不设防（doc-only divergence）。
func (t *Tensor[T]) RetainGrad() {}

// RetainGrad is the function form of (*Tensor[T]).RetainGrad.
func RetainGrad[T DType](t *Tensor[T]) {}

// RetainsGrad reports the torch retains_grad flag (aten::retains_grad;
// 探针：leaf 恒 False、retain 过的非 leaf True). 本仓库非 leaf 梯度总保留，
// 故非 leaf → True（torch 未 retain 的非 leaf 为 False——doc 差异）。
func (t *Tensor[T]) RetainsGrad() bool { return !t.IsLeaf() }

// RetainsGrad is the function form of (*Tensor[T]).RetainsGrad.
func RetainsGrad[T DType](t *Tensor[T]) bool { return t.RetainsGrad() }

// SetData points t's logical tensor at src's content (aten::set_data; Set_
// 薄壳). torch set_data/set_ 交换底层 Storage（self.data_ptr == src.data_ptr
// 而 self 的旧视图保留旧 storage）——本仓库无 storage 对象，语义=内容拷贝+
// 形状替换（W54 Set_ 先例，doc 差异）；图内张量沿 Set_ 的守卫拒绝。
func SetData[T DType](t, src *Tensor[T]) (*Tensor[T], error) { return t.Set_(src) }

// SetData is the method form of SetData.
func (t *Tensor[T]) SetData(src *Tensor[T]) (*Tensor[T], error) { return t.Set_(src) }

// --- Tensor.put / put_（flat 1-D 索引变体；探针钉：返回拷贝、put_ 返回
// self、负索引折叠、越界报 "out of range: tried to access index %d on a
// tensor of %d elements."、values.numel 须等于 index.numel、0-D index 视作
// [1]、accumulate=true 重复位累加 [1,1]+[10,20] → 31）---

// Put writes values at flat positions of x, returning a copy (aten::put).
// index is 0-D or 1-D int64 (0-D treated as [1]); values may be any shape
// with numel == index numel (flattened); negative indices fold. Backward
// (torch pin): x's gradient passes everywhere except written positions
// ([1,0,1,…]); values' gradient gathers g at the positions — duplicates with
// accumulate=false are last-write-wins in forward and gradient-UNDEFINED
// (documented limitation, same as IndexPut).
func Put[T DType](x *Tensor[T], index *Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	if len(index.impl.sizes) > 1 {
		return nil, fmt.Errorf("%w: put index must be 0-D or 1-D, got %v", ErrShapeMismatch, index.impl.sizes)
	}
	ints := indexInts(index)
	n := x.impl.numel
	if values.impl.numel != len(ints) {
		return nil, fmt.Errorf("%w: put_(): Expected source and index to have the same number of elements, but got source.numel() = %d, index.numel() = %d", ErrShapeMismatch, values.impl.numel, len(ints))
	}
	for i, iv := range ints {
		if iv < 0 {
			ints[i] = iv + int64(n)
		}
		if ints[i] < 0 || int(ints[i]) >= n {
			return nil, fmt.Errorf("%w: out of range: tried to access index %d on a tensor of %d elements.", ErrDimInvalid, iv, n)
		}
	}
	return record("Put", []*Tensor[T]{x, values},
		func() (*Tensor[T], error) {
			out := x.Clone()
			oc := out.contiguousInto()
			add := arith[T]().add
			vs := values.contiguousInto()
			for i, p := range ints {
				v := flatValue(vs, i)
				if accumulate {
					oc.impl.data[int(p)] = add(oc.impl.data[int(p)], v)
				} else {
					oc.impl.data[int(p)] = v
				}
			}
			return oc, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.contiguousInto()
			gx := gc.Clone()
			var zero T
			if !accumulate {
				for _, p := range ints {
					gx.impl.data[int(p)] = zero
				}
			}
			gd := make([]T, len(ints))
			for i, p := range ints {
				gd[i] = flatValue(gc, int(p))
			}
			gv, err := tensorFrom(gd, values.impl.sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gx, gv}, nil
		})
}

// Put is the method form of Put.
func (x *Tensor[T]) Put(index *Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	return Put(x, index, values, accumulate)
}

// PutInplace writes values at flat positions of x in place (aten::put_;
// 返回 self).
func PutInplace[T DType](x *Tensor[T], index *Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	if err := inplaceGuard("put_", x); err != nil {
		return nil, err
	}
	out, err := x.Put(index, values, accumulate)
	if err != nil {
		return nil, err
	}
	inplaceCopy(x, out)
	return x, nil
}

// PutInplace is the method form of PutInplace (torch 的 Tensor.put_).
func (x *Tensor[T]) PutInplace(index *Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	return PutInplace(x, index, values, accumulate)
}

// --- rrelu_with_noise（探针钉 noise 语义：train 态 noise 是输出缓冲——
// x<0 位写入采样 slope、x≥0 位写 1；eval 态 noise 不动、slope=(l+u)/2；
// backward grad = g·slope（x<0）、g（x≥0）；functional 形式 torch backward
// 读 noise 内容作 slope，本实现用保存的 slopes（in-place 形式语义，一致））---

// RReluWithNoise draws a uniform slope in [lower, upper] per negative
// element and applies x·slope / x, recording the slopes into the noise
// buffer (aten::rrelu_with_noise). noise must match t's shape; train mode
// overwrites it (x<0 → slope, x≥0 → 1), eval leaves it untouched. Backward:
// g·slope below zero, g elsewhere.
func RReluWithNoise[T DType](t *Tensor[T], lower, upper float64, train bool, noise *Tensor[T]) (*Tensor[T], error) {
	if lower < 0 || upper > 1 || lower > upper {
		return nil, fmt.Errorf("%w: rrelu expects lower <= upper and in [0,1], got [%v,%v]", ErrDimInvalid, lower, upper)
	}
	if noise == nil || !slices.Equal(noise.impl.sizes, t.impl.sizes) {
		return nil, fmt.Errorf("%w: rrelu_with_noise noise %v vs input %v", ErrShapeMismatch, noiseImplSizes(noise), t.impl.sizes)
	}
	n := t.impl.numel
	var slopes []float64
	return record("RReluWithNoise", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			slopes = make([]float64, n)
			out := make([]T, n)
			mid := (lower + upper) / 2
			for i := range out {
				v := asFloat64(flatValue(t, i))
				s := mid
				if train {
					if v < 0 {
						s = lower + rootRand.Float64()*(upper-lower)
						slopes[i] = s
						noise.writeFlat(i, fromFloat64[T](s))
					} else {
						noise.writeFlat(i, oneTyped[T]())
					}
				} else {
					slopes[i] = s
				}
				if v < 0 {
					out[i] = fromFloat64[T](v * s)
				} else {
					out[i] = flatValue(t, i)
				}
			}
			return tensorFrom(out, t.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gx := make([]T, n)
			for i := range gx {
				v := asFloat64(flatValue(t, i))
				if v < 0 {
					gx[i] = fromFloat64[T](asFloat64(flatValue(g, i)) * slopes[i])
				} else {
					gx[i] = flatValue(g, i)
				}
			}
			o, ferr := tensorFrom(gx, t.impl.sizes)
			return []*Tensor[T]{o}, ferr
		})
}

// noiseImplSizes reports a possibly-nil noise tensor's sizes for error text.
func noiseImplSizes[T DType](t *Tensor[T]) []int {
	if t == nil {
		return nil
	}
	return t.impl.sizes
}

// RReluWithNoise is the method form of RReluWithNoise.
func (t *Tensor[T]) RReluWithNoise(lower, upper float64, train bool, noise *Tensor[T]) (*Tensor[T], error) {
	return RReluWithNoise(t, lower, upper, train, noise)
}

// --- nonzero_static（探针钉：输出 [size, rank]，非零坐标行主序；溢出截断；
// 尾行填 fill（默认 −1）；size<0 报 "'size' must be an non-negative
// integer"；无梯度，同 nonzero）---

// NonzeroStatic returns the first `size` nonzero coordinates as [size, rank]
// int64, padding trailing rows with −1 (aten::nonzero_static; fill 默认 −1，
// 显式 fill 用 NonzeroStaticFill).
func NonzeroStatic[T DType](t *Tensor[T], size int) (*Tensor[int64], error) {
	return nonzeroStatic(t, size, -1)
}

// NonzeroStaticFill is NonzeroStatic with an explicit pad value.
func NonzeroStaticFill[T DType](t *Tensor[T], size int, fill int64) (*Tensor[int64], error) {
	return nonzeroStatic(t, size, fill)
}

// nonzeroStatic is the shared kernel.
func nonzeroStatic[T DType](t *Tensor[T], size int, fill int64) (*Tensor[int64], error) {
	if size < 0 {
		return nil, fmt.Errorf("%w: nonzero_static: 'size' must be an non-negative integer", ErrDimInvalid)
	}
	rank := len(t.impl.sizes)
	out := make([]int64, size*rank)
	for i := range out {
		out[i] = fill
	}
	idx := make([]int, rank)
	k := 0
	for v := range t.iterSeq() {
		if v != zeroTyped[T]() && k < size {
			for j := range rank {
				out[k*rank+j] = int64(idx[j])
			}
			k++
		}
		increment(idx, t.impl.sizes)
	}
	return tensorFrom(out, []int{size, rank})
}

// NonzeroStatic is the method form of NonzeroStatic.
func (t *Tensor[T]) NonzeroStatic(size int) (*Tensor[int64], error) { return NonzeroStatic(t, size) }

// --- remainder.Scalar_Tensor（标量 self；方向 s % t，探针 7%[3,-3] →
// [1,-2]、-7%[3,-3] → [2,-1]；梯度沿 Remainder 完整公式，标量侧丢弃）---

// RemainderST computes the floor remainder s % t elementwise (aten::
// remainder.Scalar_Tensor); 标量位非 leaf（沿 XlogySSelf 先例仅函数形态）.
func RemainderST[T DType](s T, t *Tensor[T]) (*Tensor[T], error) {
	return scalarTensor(s).Remainder(t)
}

// --- result_type.Scalar_Scalar/Scalar_Tensor/Tensor_Scalar（dtype 名字符串
// 组合提升；探针钉标量按其 dtype 名的 rank 参与提升：bool×int64→int64、
// float×f32→f64（f64 标量默认）/f32（f32 默认）——即 max-rank 规则）---

// dtypeRankOfName maps a torch dtype name to its promotion rank.
func dtypeRankOfName(name string) (int, error) {
	switch name {
	case "bool":
		return 0, nil
	case "int64":
		return 1, nil
	case "float32":
		return 2, nil
	case "float64":
		return 3, nil
	case "complex64":
		return 4, nil
	case "complex128":
		return 5, nil
	}
	return 0, fmt.Errorf("%w: unknown dtype name %q", ErrDTypeMismatch, name)
}

// rankOfT is T's promotion rank.
func rankOfT[T DType]() int {
	var v T
	return dtypeRank[any(v)]
}

// resultTypeNames combines two ranks into the promoted dtype name.
func resultTypeNames(ra, rb int) (string, error) {
	if ra < 0 || rb < 0 {
		return "", fmt.Errorf("%w: unknown dtype rank", ErrDTypeMismatch)
	}
	return rankName[combinePromotion(ra, rb)], nil
}

// ResultTypeSS returns result_type(s, t) for two scalars given by dtype name
// (aten::result_type.Scalar_Scalar; 探针 bool×bool→bool、bool×int→int64、
// int×float→float64、float×float→标量默认 dtype 的 rank).
func ResultTypeSS(a, b string) (string, error) {
	ra, err := dtypeRankOfName(a)
	if err != nil {
		return "", err
	}
	rb, err := dtypeRankOfName(b)
	if err != nil {
		return "", err
	}
	return resultTypeNames(ra, rb)
}

// ResultTypeST returns result_type(scalar, tensor) with the scalar's dtype
// given by name (aten::result_type.Scalar_Tensor).
func ResultTypeST[T DType](s string, t *Tensor[T]) (string, error) {
	ra, err := dtypeRankOfName(s)
	if err != nil {
		return "", err
	}
	return resultTypeNames(ra, rankOfT[T]())
}

// ResultTypeTS returns result_type(tensor, scalar) (aten::result_type
// .Tensor_Scalar).
func ResultTypeTS[T DType](t *Tensor[T], s string) (string, error) {
	return ResultTypeST[T](s, t)
}

// --- linspace 混合标量/张量界 4 变体（探针钉：numel-1 的 rank-1 界也拒绝
// ——"linspace only supports 0-dimensional start and end tensors"；steps=1
// 返回 [start]）---

// scalar0Of pins a bound tensor to 0-D（比既有 scalar1Of 严：rank-1 numel-1
// 亦拒绝，torch 2.12.1 探针钉）.
func scalar0Of[T DType](t *Tensor[T], name, which string) (float64, error) {
	if len(t.impl.sizes) != 0 {
		return 0, fmt.Errorf("%w: %s only supports 0-dimensional %s tensors, but got %s with %d dimension(s)", ErrShapeMismatch, name, which, which, len(t.impl.sizes))
	}
	return asFloat64(flatValue(t, 0)), nil
}

// LinspaceST writes steps evenly spaced values from the scalar start to the
// 0-D tensor end inclusive (aten::linspace.Scalar_Tensor).
func LinspaceST[T Float](start float64, end *Tensor[T], steps int) (*Tensor[T], error) {
	e, err := scalar0Of(end, "linspace", "end")
	if err != nil {
		return nil, err
	}
	return linspaceTensor[T](start, e, steps)
}

// LinspaceSTOut is the out= form of LinspaceST (aten::linspace
// .Scalar_Tensor_out).
func LinspaceSTOut[T Float](dst *Tensor[T], start float64, end *Tensor[T], steps int) (*Tensor[T], error) {
	out, err := LinspaceST(start, end, steps)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}

// LinspaceTS writes steps evenly spaced values from the 0-D tensor start to
// the scalar end inclusive (aten::linspace.Tensor_Scalar).
func LinspaceTS[T Float](start *Tensor[T], end float64, steps int) (*Tensor[T], error) {
	s, err := scalar0Of(start, "linspace", "start")
	if err != nil {
		return nil, err
	}
	return linspaceTensor[T](s, end, steps)
}

// LinspaceTS is the method form of LinspaceTS：receiver 的 T（DType）无法
// 作 Float 约束的类型实参直接传给函数形态，故用 0-D 界标量内核直调（同一
// scalar0Of 校验，语义逐位一致）.
func (t *Tensor[T]) LinspaceTS(end float64, steps int) (*Tensor[T], error) {
	s, err := scalar0Of(t, "linspace", "start")
	if err != nil {
		return nil, err
	}
	return linspaceTensor[T](s, end, steps)
}

// LinspaceTSOut is the out= form of LinspaceTS (aten::linspace
// .Tensor_Scalar_out).
func LinspaceTSOut[T Float](dst *Tensor[T], start *Tensor[T], end float64, steps int) (*Tensor[T], error) {
	out, err := LinspaceTS(start, end, steps)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}

// --- rand_like / randn_like（grep 确认缺；[0,1) 与标准正态，同形同 dtype；
// torch 仅浮点，沿 Rand/Randn 的 Float 约束）---

// RandLike draws U[0,1) samples in like's shape (aten::rand_like).
func RandLike[T Float](like *Tensor[T]) (*Tensor[T], error) { return Rand[T](like.Shape()...) }

// RandLike is the method form of RandLike（randLike 直调：Rand 是 Float 约
// 束，receiver 的 T 是 DType，类型实参传不过——同 LinspaceTS 方法注释）.
func (t *Tensor[T]) RandLike() (*Tensor[T], error) { return randLike(t) }

// RandnLike draws N(0,1) samples in like's shape (aten::randn_like).
func RandnLike[T Float](like *Tensor[T]) (*Tensor[T], error) { return Randn[T](like.Shape()...) }

// RandnLike is the method form of RandnLike（randnLike 直调）.
func (t *Tensor[T]) RandnLike() (*Tensor[T], error) { return randnLike(t) }

// randLike/randnLike draw into T via the any() switch (Rand/Randn bodies,
// callable from DType-generic methods).
func randLike[T DType](like *Tensor[T]) (*Tensor[T], error) {
	data := make([]T, like.impl.numel)
	switch d := any(data).(type) {
	case []float32:
		for i := range d {
			d[i] = float32(rootRand.Float64())
		}
	case []float64:
		for i := range d {
			d[i] = rootRand.Float64()
		}
	}
	return tensorFrom(data, like.impl.sizes)
}

func randnLike[T DType](like *Tensor[T]) (*Tensor[T], error) {
	data := make([]T, like.impl.numel)
	switch d := any(data).(type) {
	case []float32:
		for i := range d {
			d[i] = float32(rootRand.NormFloat64())
		}
	case []float64:
		for i := range d {
			d[i] = rootRand.NormFloat64()
		}
	}
	return tensorFrom(data, like.impl.sizes)
}

// --- conv1d.padding / conv2d.padding（padding="same"/"valid" 字符串重载；
// 探针钉 same：stride 必须 1（"padding='same' is not supported for strided
// convolutions"）、每维 pad 总量 d·(k−1) 对半拆 floor/ceil（k4 d1 → (1,2)、
// k3 d2 → (2,2)、k3 d3 → (3,3)）、stride=1 时输出=输入空间尺寸）---

// convSamePads splits d·(k−1) total padding into (before, after).
func convSamePads(k, d int) (int, int) {
	total := d * (k - 1)
	return total / 2, total - total/2
}

// Conv1dPaddingMode computes the 1-D cross-correlation with a string padding
// mode (aten::conv1d.padding). "valid" pads nothing; "same" keeps the input
// length (stride must be 1).
func Conv1dPaddingMode[T DType](x, w, b *Tensor[T], stride int, padding string, dilation, groups int) (*Tensor[T], error) {
	if len(x.impl.sizes) != 3 || len(w.impl.sizes) != 3 {
		return nil, fmt.Errorf("%w: conv1d expects [N,C,L] input and rank-3 weight, got %v and %v", ErrShapeMismatch, x.impl.sizes, w.impl.sizes)
	}
	switch padding {
	case "valid":
		return Conv1d(x, w, b, stride, 0, dilation, groups)
	case "same":
		if stride != 1 {
			return nil, fmt.Errorf("%w: padding='same' is not supported for strided convolutions", ErrShapeMismatch)
		}
		kw := w.impl.sizes[2]
		p0, p1 := convSamePads(kw, dilation)
		w4, err := w.Reshape(w.impl.sizes[0], w.impl.sizes[1], 1, kw)
		if err != nil {
			return nil, err
		}
		x4, err := x.Unsqueeze(2)
		if err != nil {
			return nil, err
		}
		xp, err := x4.ConstantPadNd([]int{p0, p1}, zeroTyped[T]())
		if err != nil {
			return nil, err
		}
		out, err := convND("conv1d", xp, w4, b, groups, []int{1, kw}, []int{1, 1}, []int{0, 0}, []int{1, dilation})
		if err != nil {
			return nil, err
		}
		return out.Squeeze(2)
	}
	return nil, fmt.Errorf("%w: conv1d padding must be \"same\" or \"valid\", got %q", ErrDimInvalid, padding)
}

// Conv1dPaddingMode is the method form of Conv1dPaddingMode.
func (x *Tensor[T]) Conv1dPaddingMode(w, b *Tensor[T], stride int, padding string, dilation, groups int) (*Tensor[T], error) {
	return Conv1dPaddingMode(x, w, b, stride, padding, dilation, groups)
}

// Conv2dPaddingMode computes the 2-D cross-correlation with a string padding
// mode (aten::conv2d.padding). All strides must be 1 for "same".
func Conv2dPaddingMode[T DType](x, w, b *Tensor[T], strides []int, padding string, dilations []int, groups int) (*Tensor[T], error) {
	if len(x.impl.sizes) != 4 || len(w.impl.sizes) != 4 {
		return nil, fmt.Errorf("%w: conv2d expects 4-D input and weight, got %v and %v", ErrShapeMismatch, x.impl.sizes, w.impl.sizes)
	}
	switch padding {
	case "valid":
		return Conv2d(x, w, b, strides, []int{0, 0}, dilations, groups)
	case "same":
		for _, s := range strides {
			if s != 1 {
				return nil, fmt.Errorf("%w: padding='same' is not supported for strided convolutions", ErrShapeMismatch)
			}
		}
		d, err := convNormalize("conv2d", "dilation", dilations, 2)
		if err != nil {
			return nil, err
		}
		k := w.impl.sizes[2:]
		// pad 对最后一维（W）先行：ConstantPadNd 右到左。
		pW0, pW1 := convSamePads(k[1], d[1])
		pH0, pH1 := convSamePads(k[0], d[0])
		xp, err := x.ConstantPadNd([]int{pW0, pW1, pH0, pH1}, zeroTyped[T]())
		if err != nil {
			return nil, err
		}
		return convND("conv2d", xp, w, b, groups, append([]int{}, k...), []int{1, 1}, []int{0, 0}, d)
	}
	return nil, fmt.Errorf("%w: conv2d padding must be \"same\" or \"valid\", got %q", ErrDimInvalid, padding)
}

// Conv2dPaddingMode is the method form of Conv2dPaddingMode.
func (x *Tensor[T]) Conv2dPaddingMode(w, b *Tensor[T], strides []int, padding string, dilations []int, groups int) (*Tensor[T], error) {
	return Conv2dPaddingMode(x, w, b, strides, padding, dilations, groups)
}

// --- xlogy out= 族（XlogyOut(dst, x, y) 等写入 dst；探针 torch.xlogy(x, y,
// out=dst) 写入并返回 dst）---

// XlogyOut writes x·ln(y) into dst (aten::xlogy.OutTensor; out= 约定：
// copyInto 语义，dst 存储须容得下广播结果).
func XlogyOut[T DType](dst, x, y *Tensor[T]) (*Tensor[T], error) {
	out, err := x.Xlogy(y)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}

// XlogyOut is the method form of XlogyOut (dst 收报者).
func (t *Tensor[T]) XlogyOut(x, y *Tensor[T]) (*Tensor[T], error) { return XlogyOut(t, x, y) }

// XlogyOutSelf writes s·ln(y) into dst (aten::xlogy.OutScalar_Self).
func XlogyOutSelf[T DType](dst *Tensor[T], s T, y *Tensor[T]) (*Tensor[T], error) {
	out, err := XlogySSelf(s, y)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}

// XlogyOutOther writes x·ln(s) into dst (aten::xlogy.OutScalar_Other).
func XlogyOutOther[T DType](dst, x *Tensor[T], s T) (*Tensor[T], error) {
	out, err := XlogySOther(x, s)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}
