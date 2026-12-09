package gotorch

import "fmt"

// torch._foreach_* 批量算子族（ATen foreach 后端，优化器参数批量更新场景）。
// 语义钉：torch 2.12.1（wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3）。
//   - ForEachXxx 返回新列表（torch._foreach_add 不带下划线）；
//   - ForEachXxxInplace 直接写 self 列表元素的数据（torch._foreach_add_），
//     列表外张量不动；算子分两趟：先算后写，长度/形状校验失败则整批不写。
//   - 批量=循环单算子（复用既有内核 Add/Sub/…，含 SIMD 快路径），无独立融合内核；
//   - 单标量 vs 标量列表用不同签名区分（torch 的 overload 在 Go 里拆成函数）；
//   - Go 差异：逐对形状必须严格一致（torch 允许对内广播，Go 侧统一取严格同形，
//     ErrShapeMismatch 报错路径见测试）。

// forEachError 是 foreach 家族统一错误前缀；长度与形状校验失败都包 ErrShapeMismatch。
var forEachError = fmt.Errorf("gotorch: foreach: %w", ErrShapeMismatch)

// checkTensorList validates a non-empty tensor list.
func checkTensorList[T DType](name string, ts []*Tensor[T]) error {
	if len(ts) == 0 {
		return fmt.Errorf("%w: %s: tensor list must have at least one tensor", forEachError, name)
	}
	return nil
}

// checkSameLen requires every counted list to match len(ts).
func checkSameLen[T DType](name string, ts []*Tensor[T], ns []int, labels ...string) error {
	if err := checkTensorList(name, ts); err != nil {
		return err
	}
	for i, n := range ns {
		if n != len(ts) {
			label := "list"
			if i < len(labels) {
				label = labels[i]
			}
			return fmt.Errorf("%w: %s: tensor list and %s must have same length: %d vs %d",
				forEachError, name, label, len(ts), n)
		}
	}
	return nil
}

// shapeEq compares sizes elementwise (nil == 0-dim == empty).
func shapeEq(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// mapEach applies f to each tensor into a fresh list (unary / scalar family).
func mapEach[T DType](name string, ts []*Tensor[T], f func(t *Tensor[T]) (*Tensor[T], error)) ([]*Tensor[T], error) {
	if err := checkTensorList(name, ts); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(ts))
	for i, t := range ts {
		r, err := f(t)
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// zipEach applies f pairwise (tensor-list family), requiring equal list
// lengths and per-pair shape equality (strict, no broadcast).
func zipEach[T DType](name string, as, bs []*Tensor[T], label string, f func(a, b *Tensor[T]) (*Tensor[T], error)) ([]*Tensor[T], error) {
	if err := checkSameLen(name, as, []int{len(bs)}, label); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(as))
	for i, a := range as {
		if !shapeEq(a.impl.sizes, bs[i].impl.sizes) {
			return nil, fmt.Errorf("%w: %s: pair %d shape %v vs %v", forEachError, name, i, a.impl.sizes, bs[i].impl.sizes)
		}
		r, err := f(a, bs[i])
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// forEachWrite copies src logical elements into dst storage in logical order
// (in-place write entry, stride+offset aware).
func forEachWrite[T DType](dst, src *Tensor[T]) {
	i := 0
	for v := range src.iterSeq() {
		dst.writeFlat(i, v)
		i++
	}
}

// writeFlat writes the logically row-major flat-indexed element of t
// (mirror of strides.go flatValue).
func (t *Tensor[T]) writeFlat(flat int, v T) {
	t.impl.data[t.impl.offset+revMapOffset(t.impl.sizes, t.impl.strides, flat)] = v
}

// forEachInplace computes fresh results per tensor then writes them back
// (shared in-place body for the unary/scalar in-place family).
func forEachInplace[T DType](name string, ts []*Tensor[T], f func(t *Tensor[T]) (*Tensor[T], error)) error {
	if err := checkTensorList(name, ts); err != nil {
		return err
	}
	out := make([]*Tensor[T], len(ts))
	for i, t := range ts {
		r, err := f(t)
		if err != nil {
			return err
		}
		out[i] = r
	}
	for i, t := range ts {
		forEachWrite(t, out[i])
	}
	return nil
}

// forEachZipInplace computes pairwise fresh results then writes them into as
// (shared in-place body for the tensor-list in-place family).
func forEachZipInplace[T DType](name string, as, bs []*Tensor[T], label string, f func(a, b *Tensor[T]) (*Tensor[T], error)) error {
	if err := checkSameLen(name, as, []int{len(bs)}, label); err != nil {
		return err
	}
	for i, a := range as {
		if !shapeEq(a.impl.sizes, bs[i].impl.sizes) {
			return fmt.Errorf("%w: %s: pair %d shape %v vs %v", forEachError, name, i, a.impl.sizes, bs[i].impl.sizes)
		}
	}
	out := make([]*Tensor[T], len(as))
	for i, a := range as {
		r, err := f(a, bs[i])
		if err != nil {
			return err
		}
		out[i] = r
	}
	for i := range as {
		forEachWrite(as[i], out[i])
	}
	return nil
}

// ForEachAdd returns tensors[i] + s per element (torch._foreach_add.Scalar).
func ForEachAdd[T DType](ts []*Tensor[T], s T) ([]*Tensor[T], error) {
	return mapEach("foreach_add", ts, func(t *Tensor[T]) (*Tensor[T], error) { return AddS(t, s) })
}

// ForEachAddInplace is the in-place form of ForEachAdd (torch._foreach_add_).
func ForEachAddInplace[T DType](ts []*Tensor[T], s T) error {
	return forEachInplace("foreach_add", ts, func(t *Tensor[T]) (*Tensor[T], error) { return AddS(t, s) })
}

// ForEachAddList returns tensors[i] + scalars[i] (torch._foreach_add.ScalarList).
func ForEachAddList[T DType](ts []*Tensor[T], scalars []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_add", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return nil, err
	}
	return mapEach("foreach_add", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return AddS(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachAddListInplace is the in-place form of ForEachAddList.
func ForEachAddListInplace[T DType](ts []*Tensor[T], scalars []T) error {
	if err := checkSameLen("foreach_add", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return err
	}
	return forEachInplace("foreach_add", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return AddS(t, scalars[indexOfTensor(ts, t)])
	})
}

// indexOfTensor returns the position of t in ts by identity.
func indexOfTensor[T DType](ts []*Tensor[T], t *Tensor[T]) int {
	for i, u := range ts {
		if u == t {
			return i
		}
	}
	return -1
}

// ForEachAddTensors returns tensors[i] + others[i] (torch._foreach_add.List).
func ForEachAddTensors[T DType](ts, others []*Tensor[T]) ([]*Tensor[T], error) {
	return zipEach("foreach_add", ts, others, "tensor list", Add[T])
}

// ForEachAddTensorsInplace is the in-place form of ForEachAddTensors
// (torch._foreach_add_.List), writing into ts.
func ForEachAddTensorsInplace[T DType](ts, others []*Tensor[T]) error {
	return forEachZipInplace("foreach_add", ts, others, "tensor list", Add[T])
}

// ForEachSub returns tensors[i] - s (torch._foreach_sub.Scalar).
func ForEachSub[T DType](ts []*Tensor[T], s T) ([]*Tensor[T], error) {
	return mapEach("foreach_sub", ts, func(t *Tensor[T]) (*Tensor[T], error) { return SubS(t, s) })
}

// ForEachSubInplace is the in-place form of ForEachSub (torch._foreach_sub_).
func ForEachSubInplace[T DType](ts []*Tensor[T], s T) error {
	return forEachInplace("foreach_sub", ts, func(t *Tensor[T]) (*Tensor[T], error) { return SubS(t, s) })
}

// ForEachSubList returns tensors[i] - scalars[i] (torch._foreach_sub.ScalarList).
func ForEachSubList[T DType](ts []*Tensor[T], scalars []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_sub", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return nil, err
	}
	return mapEach("foreach_sub", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return SubS(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachSubListInplace is the in-place form of ForEachSubList.
func ForEachSubListInplace[T DType](ts []*Tensor[T], scalars []T) error {
	if err := checkSameLen("foreach_sub", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return err
	}
	return forEachInplace("foreach_sub", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return SubS(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachSubTensors returns tensors[i] - others[i] (torch._foreach_sub.List).
func ForEachSubTensors[T DType](ts, others []*Tensor[T]) ([]*Tensor[T], error) {
	return zipEach("foreach_sub", ts, others, "tensor list", Sub[T])
}

// ForEachSubTensorsInplace is the in-place form of ForEachSubTensors.
func ForEachSubTensorsInplace[T DType](ts, others []*Tensor[T]) error {
	return forEachZipInplace("foreach_sub", ts, others, "tensor list", Sub[T])
}

// ForEachMul returns tensors[i] * s (torch._foreach_mul.Scalar).
func ForEachMul[T DType](ts []*Tensor[T], s T) ([]*Tensor[T], error) {
	return mapEach("foreach_mul", ts, func(t *Tensor[T]) (*Tensor[T], error) { return MulS(t, s) })
}

// ForEachMulInplace is the in-place form of ForEachMul (torch._foreach_mul_).
func ForEachMulInplace[T DType](ts []*Tensor[T], s T) error {
	return forEachInplace("foreach_mul", ts, func(t *Tensor[T]) (*Tensor[T], error) { return MulS(t, s) })
}

// ForEachMulList returns tensors[i] * scalars[i] (torch._foreach_mul.ScalarList).
func ForEachMulList[T DType](ts []*Tensor[T], scalars []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_mul", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return nil, err
	}
	return mapEach("foreach_mul", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return MulS(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachMulListInplace is the in-place form of ForEachMulList.
func ForEachMulListInplace[T DType](ts []*Tensor[T], scalars []T) error {
	if err := checkSameLen("foreach_mul", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return err
	}
	return forEachInplace("foreach_mul", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return MulS(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachMulTensors returns tensors[i] * others[i] (torch._foreach_mul.List).
func ForEachMulTensors[T DType](ts, others []*Tensor[T]) ([]*Tensor[T], error) {
	return zipEach("foreach_mul", ts, others, "tensor list", Mul[T])
}

// ForEachMulTensorsInplace is the in-place form of ForEachMulTensors.
func ForEachMulTensorsInplace[T DType](ts, others []*Tensor[T]) error {
	return forEachZipInplace("foreach_mul", ts, others, "tensor list", Mul[T])
}

// ForEachDiv returns tensors[i] / s (torch._foreach_div.Scalar).
func ForEachDiv[T DType](ts []*Tensor[T], s T) ([]*Tensor[T], error) {
	return mapEach("foreach_div", ts, func(t *Tensor[T]) (*Tensor[T], error) { return DivS(t, s) })
}

// ForEachDivInplace is the in-place form of ForEachDiv (torch._foreach_div_).
func ForEachDivInplace[T DType](ts []*Tensor[T], s T) error {
	return forEachInplace("foreach_div", ts, func(t *Tensor[T]) (*Tensor[T], error) { return DivS(t, s) })
}

// ForEachDivList returns tensors[i] / scalars[i] (torch._foreach_div.ScalarList).
func ForEachDivList[T DType](ts []*Tensor[T], scalars []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_div", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return nil, err
	}
	return mapEach("foreach_div", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return DivS(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachDivListInplace is the in-place form of ForEachDivList.
func ForEachDivListInplace[T DType](ts []*Tensor[T], scalars []T) error {
	if err := checkSameLen("foreach_div", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return err
	}
	return forEachInplace("foreach_div", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return DivS(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachDivTensors returns tensors[i] / others[i] (torch._foreach_div.List).
func ForEachDivTensors[T DType](ts, others []*Tensor[T]) ([]*Tensor[T], error) {
	return zipEach("foreach_div", ts, others, "tensor list", Div[T])
}

// ForEachDivTensorsInplace is the in-place form of ForEachDivTensors.
func ForEachDivTensorsInplace[T DType](ts, others []*Tensor[T]) error {
	return forEachZipInplace("foreach_div", ts, others, "tensor list", Div[T])
}

// ForEachAddCMul returns inputs[i] + value*t1[i]*t2[i]
// (torch._foreach_addcmul.Scalar).
func ForEachAddCMul[T DType](inputs, t1, t2 []*Tensor[T], value T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_addcmul", inputs, []int{len(t1), len(t2)}, "tensor1 list", "tensor2 list"); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(inputs))
	for i := range inputs {
		r, err := AddCMul(inputs[i], t1[i], t2[i], value)
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// ForEachAddCMulList is the torch._foreach_addcmul.ScalarList overload.
func ForEachAddCMulList[T DType](inputs, t1, t2 []*Tensor[T], values []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_addcmul", inputs, []int{len(t1), len(t2), len(values)},
		"tensor1 list", "tensor2 list", "scalar list"); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(inputs))
	for i := range inputs {
		r, err := AddCMul(inputs[i], t1[i], t2[i], values[i])
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// ForEachAddCMulTensors is the torch._foreach_addcmul.Tensor overload: the
// i-th value is a 0-dim (or numel-1) tensor, per torch's packed scalar tensor.
func ForEachAddCMulTensors[T DType](inputs, t1, t2, values []*Tensor[T]) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_addcmul", inputs, []int{len(t1), len(t2), len(values)},
		"tensor1 list", "tensor2 list", "value list"); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(inputs))
	for i := range inputs {
		v, err := values[i].Item()
		if err != nil {
			return nil, err
		}
		r, err := AddCMul(inputs[i], t1[i], t2[i], v)
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// ForEachAddCDiv returns inputs[i] + value*t1[i]/t2[i]
// (torch._foreach_addcdiv.Scalar).
func ForEachAddCDiv[T DType](inputs, t1, t2 []*Tensor[T], value T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_addcdiv", inputs, []int{len(t1), len(t2)}, "tensor1 list", "tensor2 list"); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(inputs))
	for i := range inputs {
		r, err := AddCDiv(inputs[i], t1[i], t2[i], value)
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// ForEachAddCDivList is the torch._foreach_addcdiv.ScalarList overload.
func ForEachAddCDivList[T DType](inputs, t1, t2 []*Tensor[T], values []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_addcdiv", inputs, []int{len(t1), len(t2), len(values)},
		"tensor1 list", "tensor2 list", "scalar list"); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(inputs))
	for i := range inputs {
		r, err := AddCDiv(inputs[i], t1[i], t2[i], values[i])
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// ForEachAddCDivTensors is the torch._foreach_addcdiv.Tensor overload.
func ForEachAddCDivTensors[T DType](inputs, t1, t2, values []*Tensor[T]) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_addcdiv", inputs, []int{len(t1), len(t2), len(values)},
		"tensor1 list", "tensor2 list", "value list"); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(inputs))
	for i := range inputs {
		v, err := values[i].Item()
		if err != nil {
			return nil, err
		}
		r, err := AddCDiv(inputs[i], t1[i], t2[i], v)
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// ForEachClampMinMax clamps each tensor to [min, max] (torch._foreach_clamp
// has no combined C binding; Go composes clamp_min+clamp_max like the
// hand-written loop reference).
func ForEachClampMinMax[T DType](ts []*Tensor[T], min, max T) ([]*Tensor[T], error) {
	return mapEach("foreach_clamp", ts, func(t *Tensor[T]) (*Tensor[T], error) { return Clamp(t, min, max) })
}

// ForEachClampMinMaxInplace is the in-place form of ForEachClampMinMax.
func ForEachClampMinMaxInplace[T DType](ts []*Tensor[T], min, max T) error {
	return forEachInplace("foreach_clamp", ts, func(t *Tensor[T]) (*Tensor[T], error) { return Clamp(t, min, max) })
}

// ForEachClampMin clamps each tensor below min (torch._foreach_clamp_min).
func ForEachClampMin[T DType](ts []*Tensor[T], min T) ([]*Tensor[T], error) {
	return mapEach("foreach_clamp_min", ts, func(t *Tensor[T]) (*Tensor[T], error) { return ClampMin(t, min) })
}

// ForEachClampMinInplace is the in-place form of ForEachClampMin.
func ForEachClampMinInplace[T DType](ts []*Tensor[T], min T) error {
	return forEachInplace("foreach_clamp_min", ts, func(t *Tensor[T]) (*Tensor[T], error) { return ClampMin(t, min) })
}

// ForEachClampMax clamps each tensor above max (torch._foreach_clamp_max).
func ForEachClampMax[T DType](ts []*Tensor[T], max T) ([]*Tensor[T], error) {
	return mapEach("foreach_clamp_max", ts, func(t *Tensor[T]) (*Tensor[T], error) { return ClampMax(t, max) })
}

// ForEachClampMaxInplace is the in-place form of ForEachClampMax.
func ForEachClampMaxInplace[T DType](ts []*Tensor[T], max T) error {
	return forEachInplace("foreach_clamp_max", ts, func(t *Tensor[T]) (*Tensor[T], error) { return ClampMax(t, max) })
}

// ForEachLerp returns start[i] + weight*(end[i]-start[i])
// (torch._foreach_lerp.Scalar weight).
func ForEachLerp[T DType](starts, ends []*Tensor[T], weight T) ([]*Tensor[T], error) {
	w := scalarTensor(weight)
	return zipEach("foreach_lerp", starts, ends, "end list", func(s, e *Tensor[T]) (*Tensor[T], error) {
		return s.Lerp(e, w)
	})
}

// ForEachLerpList is the torch._foreach_lerp.ScalarList overload.
func ForEachLerpList[T DType](starts, ends []*Tensor[T], weights []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_lerp", starts, []int{len(ends), len(weights)}, "end list", "weight list"); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(starts))
	for i := range starts {
		r, err := starts[i].Lerp(ends[i], scalarTensor(weights[i]))
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// ForEachLerpTensors is the torch._foreach_lerp.Tensor overload: weights[i]
// is a per-pair tensor broadcast against the pair.
func ForEachLerpTensors[T DType](starts, ends, weights []*Tensor[T]) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_lerp", starts, []int{len(ends), len(weights)}, "end list", "weight list"); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(starts))
	for i := range starts {
		r, err := starts[i].Lerp(ends[i], weights[i])
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// ForEachCopy copies each src[i] into dst[i] and returns dst
// (torch._foreach_copy_), strict per-pair shapes; two-pass, so a shape
// mismatch leaves every dst untouched.
func ForEachCopy[T DType](dst, src []*Tensor[T]) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_copy", dst, []int{len(src)}, "source list"); err != nil {
		return nil, err
	}
	for i := range dst {
		if !shapeEq(dst[i].impl.sizes, src[i].impl.sizes) {
			return nil, fmt.Errorf("%w: foreach_copy: pair %d shape %v vs %v", forEachError, i, dst[i].impl.sizes, src[i].impl.sizes)
		}
	}
	for i := range dst {
		forEachWrite(dst[i], src[i])
	}
	return dst, nil
}

// ForEachZero fills each tensor with zeros in place (torch._foreach_zero_).
func ForEachZero[T DType](ts []*Tensor[T]) error {
	if err := checkTensorList("foreach_zero", ts); err != nil {
		return err
	}
	var zero T
	for _, t := range ts {
		i := 0
		for range t.iterSeq() {
			t.writeFlat(i, zero)
			i++
		}
	}
	return nil
}

// ForEachExp returns exp(t) per tensor (torch._foreach_exp).
func ForEachExp[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_exp", ts, Exp[T])
}

// ForEachExpInplace is the in-place form of ForEachExp (torch._foreach_exp_).
func ForEachExpInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_exp", ts, Exp[T])
}

// ForEachSqrt returns sqrt(t) per tensor (torch._foreach_sqrt).
func ForEachSqrt[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_sqrt", ts, Sqrt[T])
}

// ForEachSqrtInplace is the in-place form of ForEachSqrt (torch._foreach_sqrt_).
func ForEachSqrtInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_sqrt", ts, Sqrt[T])
}

// ForEachReciprocal returns 1/t per tensor (torch._foreach_reciprocal).
func ForEachReciprocal[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_reciprocal", ts, Reciprocal[T])
}

// ForEachReciprocalInplace is the in-place form (torch._foreach_reciprocal_).
func ForEachReciprocalInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_reciprocal", ts, Reciprocal[T])
}

// ForEachSign returns -1/0/1 per tensor (torch._foreach_sign).
func ForEachSign[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_sign", ts, Sign[T])
}

// ForEachSignInplace is the in-place form of ForEachSign (torch._foreach_sign_).
func ForEachSignInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_sign", ts, Sign[T])
}

// ForEachAbs returns |t| per tensor (torch._foreach_abs).
func ForEachAbs[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_abs", ts, Abs[T])
}

// ForEachAbsInplace is the in-place form of ForEachAbs (torch._foreach_abs_).
func ForEachAbsInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_abs", ts, Abs[T])
}

// ForEachMaximum returns max(t[i], b[i]) pairwise (torch._foreach_maximum).
func ForEachMaximum[T DType](ts, others []*Tensor[T]) ([]*Tensor[T], error) {
	return zipEach("foreach_maximum", ts, others, "other list", Maximum[T])
}

// ForEachMaximumInplace is the in-place form (torch._foreach_maximum_).
func ForEachMaximumInplace[T DType](ts, others []*Tensor[T]) error {
	return forEachZipInplace("foreach_maximum", ts, others, "other list", Maximum[T])
}

// ForEachMinimum returns min(t[i], b[i]) pairwise (torch._foreach_minimum).
func ForEachMinimum[T DType](ts, others []*Tensor[T]) ([]*Tensor[T], error) {
	return zipEach("foreach_minimum", ts, others, "other list", Minimum[T])
}

// ForEachMinimumInplace is the in-place form (torch._foreach_minimum_).
func ForEachMinimumInplace[T DType](ts, others []*Tensor[T]) error {
	return forEachZipInplace("foreach_minimum", ts, others, "other list", Minimum[T])
}

// ForEachNorm returns the p-norm of each tensor as a list of scalar tensors
// (torch._foreach_norm; the C binding has (tensors) and (tensors, ord)
// overloads — Go fixes p as a parameter, p=2 being the default overload).
func ForEachNorm[T DType](ts []*Tensor[T], p float64) ([]*Tensor[T], error) {
	return mapEach("foreach_norm", ts, func(t *Tensor[T]) (*Tensor[T], error) { return Norm(t, p, nil, false) })
}

// ForEachNormScalar is the torch._foreach_norm default overload (ord=2).
func ForEachNormScalar[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return ForEachNorm(ts, 2)
}
