package gotorch

import (
	"fmt"
	"math"
)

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
func ShapeEq(a, b []int) bool {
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
		if !shapeEq(a.Impl.Sizes, bs[i].Impl.Sizes) {
			return nil, fmt.Errorf("%w: %s: pair %d shape %v vs %v", forEachError, name, i, a.Impl.Sizes, bs[i].Impl.Sizes)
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
	for v := range src.IterSeq() {
		dst.WriteFlat(i, v)
		i++
	}
}

// writeFlat writes the logically row-major flat-indexed element of t
// (mirror of strides.go flatValue).
func (t *Tensor[T]) WriteFlat(flat int, v T) {
	t.Impl.Data[t.Impl.Offset+revMapOffset(t.Impl.Sizes, t.Impl.Strides, flat)] = v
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
		if !shapeEq(a.Impl.Sizes, bs[i].Impl.Sizes) {
			return fmt.Errorf("%w: %s: pair %d shape %v vs %v", forEachError, name, i, a.Impl.Sizes, bs[i].Impl.Sizes)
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

// ForEachAddCMulInplace is the in-place form of ForEachAddCMul
// (torch._foreach_addcmul_.Scalar), writing into inputs.
func ForEachAddCMulInplace[T DType](inputs, t1, t2 []*Tensor[T], value T) error {
	out, err := ForEachAddCMul(inputs, t1, t2, value)
	if err != nil {
		return err
	}
	for i := range inputs {
		forEachWrite(inputs[i], out[i])
	}
	return nil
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

// ForEachAddCMulListInplace is the in-place form of ForEachAddCMulList
// (torch._foreach_addcmul_.ScalarList).
func ForEachAddCMulListInplace[T DType](inputs, t1, t2 []*Tensor[T], values []T) error {
	out, err := ForEachAddCMulList(inputs, t1, t2, values)
	if err != nil {
		return err
	}
	for i := range inputs {
		forEachWrite(inputs[i], out[i])
	}
	return nil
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

// ForEachAddCDivInplace is the in-place form of ForEachAddCDiv
// (torch._foreach_addcdiv_.Scalar).
func ForEachAddCDivInplace[T DType](inputs, t1, t2 []*Tensor[T], value T) error {
	out, err := ForEachAddCDiv(inputs, t1, t2, value)
	if err != nil {
		return err
	}
	for i := range inputs {
		forEachWrite(inputs[i], out[i])
	}
	return nil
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

// ForEachAddCDivListInplace is the in-place form of ForEachAddCDivList
// (torch._foreach_addcdiv_.ScalarList).
func ForEachAddCDivListInplace[T DType](inputs, t1, t2 []*Tensor[T], values []T) error {
	out, err := ForEachAddCDivList(inputs, t1, t2, values)
	if err != nil {
		return err
	}
	for i := range inputs {
		forEachWrite(inputs[i], out[i])
	}
	return nil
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
		if !shapeEq(dst[i].Impl.Sizes, src[i].Impl.Sizes) {
			return nil, fmt.Errorf("%w: foreach_copy: pair %d shape %v vs %v", forEachError, i, dst[i].Impl.Sizes, src[i].Impl.Sizes)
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
		for range t.IterSeq() {
			t.WriteFlat(i, zero)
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

// ForEachLerpInplace is the in-place form of ForEachLerp (torch._foreach_lerp_.Scalar).
func ForEachLerpInplace[T DType](starts, ends []*Tensor[T], weight T) error {
	return forEachZipInplace("foreach_lerp", starts, ends, "end list", func(s, e *Tensor[T]) (*Tensor[T], error) {
		return s.Lerp(e, scalarTensor(weight))
	})
}

// ForEachLerpListInplace is the in-place form of ForEachLerpList
// (torch._foreach_lerp_.ScalarList).
func ForEachLerpListInplace[T DType](starts, ends []*Tensor[T], weights []T) error {
	if err := checkSameLen("foreach_lerp", starts, []int{len(ends), len(weights)}, "end list", "weight list"); err != nil {
		return err
	}
	return forEachZipInplace("foreach_lerp", starts, ends, "end list", func(s, e *Tensor[T]) (*Tensor[T], error) {
		return s.Lerp(e, scalarTensor(weights[indexOfTensor(starts, s)]))
	})
}

// ForEachLerpTensorsInplace is the in-place form of ForEachLerpTensors
// (torch._foreach_lerp_.List, per-pair tensor weights).
func ForEachLerpTensorsInplace[T DType](starts, ends, weights []*Tensor[T]) error {
	if err := checkSameLen("foreach_lerp", starts, []int{len(ends), len(weights)}, "end list", "weight list"); err != nil {
		return err
	}
	return forEachZipInplace("foreach_lerp", starts, ends, "end list", func(s, e *Tensor[T]) (*Tensor[T], error) {
		return s.Lerp(e, weights[indexOfTensor(starts, s)])
	})
}

// ForEachClone returns a fresh copy of each tensor (torch._foreach_clone).
// Clone never fails, so the error is only the empty-list check.
func ForEachClone[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	out, err := mapEach("foreach_clone", ts, func(t *Tensor[T]) (*Tensor[T], error) { return t.Clone(), nil })
	if err != nil {
		return nil, err
	}
	return out, nil
}

// ForEachMax reduces each tensor to its 0-dim maximum (torch._foreach_max).
func ForEachMax[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_max", ts, Max[T])
}

// ForEachMM returns the 2D×2D product of each (m1[i], m2[i]) pair
// (aten::_foreach_mm; no torch._foreach_mm binding — pinned against the
// torch.mm loop reference). Strict list-length check, shapes per MM.
func ForEachMM[T DType](m1, m2 []*Tensor[T]) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_mm", m1, []int{len(m2)}, "mat2 list"); err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(m1))
	for i := range m1 {
		r, err := MM(m1[i], m2[i])
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// ForEachPowSum reduces each tensor to sum(|t|^p) as a 0-dim tensor
// (torch._foreach_powsum.Scalar; p<0 uses reciprocal |t|^p per torch).
func ForEachPowSum[T DType](ts []*Tensor[T], p float64) ([]*Tensor[T], error) {
	inv := 1 / p
	return mapEach("foreach_powsum", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return record("foreach_powsum", []*Tensor[T]{t},
			func() (*Tensor[T], error) {
				var sum float64
				for v := range t.IterSeq() {
					sum += math.Pow(math.Abs(asFloat64(v)), p)
				}
				return scalarTensor(fromFloat64[T](sum)), nil
			},
			func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
				ab, err := Abs(t)
				if err != nil {
					return nil, err
				}
				w := scalarTensor(fromFloat64[T](inv))
				ga, err := Pow(ab, w)
				if err != nil {
					return nil, err
				}
				gs, err := binaryOp(nil, ga, g, arith[T]().mul)
				if err != nil {
					return nil, err
				}
				return []*Tensor[T]{gs}, nil
			})
	})
}

// scalarTensorValue unwraps a 0-dim (or numel-1) scalar carrier tensor.
// torch's .Tensor overloads pass per-pair packed scalars as 0-dim tensors;
// non-scalar carriers are rejected (torch: "scalar tensor expected to be 0 dim").
func scalarTensorValue[T DType](name string, i int, t *Tensor[T]) (T, error) {
	if t.Impl.Numel != 1 {
		var zero T
		return zero, fmt.Errorf("%w: %s: value %d must be a scalar tensor, numel %d", forEachError, name, i, t.Impl.Numel)
	}
	return t.Impl.Data[t.Impl.Offset], nil
}

// ForEachAddTensor returns tensors[i] + alpha*other per element: the single
// 0-dim carrier other broadcasts against every tensor (torch._foreach_add.Tensor).
func ForEachAddTensor[T DType](ts []*Tensor[T], other *Tensor[T], alpha T) ([]*Tensor[T], error) {
	v, err := scalarTensorValue("foreach_add", 0, other)
	if err != nil {
		return nil, err
	}
	a, err := MulS(scalarTensor(alpha), v)
	if err != nil {
		return nil, err
	}
	s, err := a.Item()
	if err != nil {
		return nil, err
	}
	return ForEachAdd(ts, s)
}

// ForEachAddTensorInplace is the in-place form of ForEachAddTensor
// (torch._foreach_add_.Tensor).
func ForEachAddTensorInplace[T DType](ts []*Tensor[T], other *Tensor[T], alpha T) error {
	v, err := scalarTensorValue("foreach_add", 0, other)
	if err != nil {
		return err
	}
	a, err := MulS(scalarTensor(alpha), v)
	if err != nil {
		return err
	}
	s, err := a.Item()
	if err != nil {
		return err
	}
	return ForEachAddInplace(ts, s)
}

// ForEachSubTensor returns tensors[i] - alpha*other (torch._foreach_sub.Tensor).
func ForEachSubTensor[T DType](ts []*Tensor[T], other *Tensor[T], alpha T) ([]*Tensor[T], error) {
	v, err := scalarTensorValue("foreach_sub", 0, other)
	if err != nil {
		return nil, err
	}
	a, err := MulS(scalarTensor(alpha), v)
	if err != nil {
		return nil, err
	}
	s, err := a.Item()
	if err != nil {
		return nil, err
	}
	return ForEachSub(ts, s)
}

// ForEachSubTensorInplace is the in-place form of ForEachSubTensor
// (torch._foreach_sub_.Tensor).
func ForEachSubTensorInplace[T DType](ts []*Tensor[T], other *Tensor[T], alpha T) error {
	v, err := scalarTensorValue("foreach_sub", 0, other)
	if err != nil {
		return err
	}
	a, err := MulS(scalarTensor(alpha), v)
	if err != nil {
		return err
	}
	s, err := a.Item()
	if err != nil {
		return err
	}
	return ForEachSubInplace(ts, s)
}

// ForEachMulTensor returns tensors[i] * other (torch._foreach_mul.Tensor).
func ForEachMulTensor[T DType](ts []*Tensor[T], other *Tensor[T]) ([]*Tensor[T], error) {
	v, err := scalarTensorValue("foreach_mul", 0, other)
	if err != nil {
		return nil, err
	}
	return ForEachMul(ts, v)
}

// ForEachMulTensorInplace is the in-place form of ForEachMulTensor
// (torch._foreach_mul_.Tensor).
func ForEachMulTensorInplace[T DType](ts []*Tensor[T], other *Tensor[T]) error {
	v, err := scalarTensorValue("foreach_mul", 0, other)
	if err != nil {
		return err
	}
	return ForEachMulInplace(ts, v)
}

// ForEachDivTensor returns tensors[i] / other (torch._foreach_div.Tensor).
func ForEachDivTensor[T DType](ts []*Tensor[T], other *Tensor[T]) ([]*Tensor[T], error) {
	v, err := scalarTensorValue("foreach_div", 0, other)
	if err != nil {
		return nil, err
	}
	return ForEachDiv(ts, v)
}

// ForEachDivTensorInplace is the in-place form of ForEachDivTensor
// (torch._foreach_div_.Tensor).
func ForEachDivTensorInplace[T DType](ts []*Tensor[T], other *Tensor[T]) error {
	v, err := scalarTensorValue("foreach_div", 0, other)
	if err != nil {
		return err
	}
	return ForEachDivInplace(ts, v)
}

// ForEachClampMinList clamps each tensor below mins[i] pairwise
// (torch._foreach_clamp_min.List), strict per-pair shapes.
func ForEachClampMinList[T DType](ts, mins []*Tensor[T]) ([]*Tensor[T], error) {
	return zipEach("foreach_clamp_min", ts, mins, "min list", Maximum[T])
}

// ForEachClampMinListInplace is the in-place form of ForEachClampMinList
// (torch._foreach_clamp_min_.List).
func ForEachClampMinListInplace[T DType](ts, mins []*Tensor[T]) error {
	return forEachZipInplace("foreach_clamp_min", ts, mins, "min list", Maximum[T])
}

// ForEachClampMinScalarList clamps each tensor below scalars[i]
// (torch._foreach_clamp_min.ScalarList).
func ForEachClampMinScalarList[T DType](ts []*Tensor[T], scalars []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_clamp_min", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return nil, err
	}
	return mapEach("foreach_clamp_min", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return ClampMin(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachClampMinScalarListInplace is the in-place form of
// ForEachClampMinScalarList (torch._foreach_clamp_min_.ScalarList).
func ForEachClampMinScalarListInplace[T DType](ts []*Tensor[T], scalars []T) error {
	if err := checkSameLen("foreach_clamp_min", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return err
	}
	return forEachInplace("foreach_clamp_min", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return ClampMin(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachClampMaxList clamps each tensor above maxs[i] pairwise
// (torch._foreach_clamp_max.List), strict per-pair shapes.
func ForEachClampMaxList[T DType](ts, maxs []*Tensor[T]) ([]*Tensor[T], error) {
	return zipEach("foreach_clamp_max", ts, maxs, "max list", Minimum[T])
}

// ForEachClampMaxListInplace is the in-place form of ForEachClampMaxList
// (torch._foreach_clamp_max_.List; kept for symmetry with the scalar in-place form).
func ForEachClampMaxListInplace[T DType](ts, maxs []*Tensor[T]) error {
	return forEachZipInplace("foreach_clamp_max", ts, maxs, "max list", Minimum[T])
}

// ForEachClampMaxScalarList clamps each tensor above scalars[i]
// (torch._foreach_clamp_max.ScalarList).
func ForEachClampMaxScalarList[T DType](ts []*Tensor[T], scalars []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_clamp_max", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return nil, err
	}
	return mapEach("foreach_clamp_max", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return ClampMax(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachClampMaxScalarListInplace is the in-place form of
// ForEachClampMaxScalarList (torch._foreach_clamp_max_.ScalarList).
func ForEachClampMaxScalarListInplace[T DType](ts []*Tensor[T], scalars []T) error {
	if err := checkSameLen("foreach_clamp_max", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return err
	}
	return forEachInplace("foreach_clamp_max", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return ClampMax(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachMaximumScalar returns max(t[i], s) per tensor
// (torch._foreach_maximum.Scalar).
func ForEachMaximumScalar[T DType](ts []*Tensor[T], s T) ([]*Tensor[T], error) {
	return mapEach("foreach_maximum", ts, func(t *Tensor[T]) (*Tensor[T], error) { return Maximum(t, scalarTensor(s)) })
}

// ForEachMaximumScalarInplace is the in-place form of ForEachMaximumScalar
// (torch._foreach_maximum_.Scalar).
func ForEachMaximumScalarInplace[T DType](ts []*Tensor[T], s T) error {
	return forEachInplace("foreach_maximum", ts, func(t *Tensor[T]) (*Tensor[T], error) { return Maximum(t, scalarTensor(s)) })
}

// ForEachMaximumScalarList returns max(t[i], scalars[i]) per tensor
// (torch._foreach_maximum.ScalarList).
func ForEachMaximumScalarList[T DType](ts []*Tensor[T], scalars []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_maximum", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return nil, err
	}
	return mapEach("foreach_maximum", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return Maximum(t, scalarTensor(scalars[indexOfTensor(ts, t)]))
	})
}

// ForEachMaximumScalarListInplace is the in-place form of
// ForEachMaximumScalarList (torch._foreach_maximum_.ScalarList).
func ForEachMaximumScalarListInplace[T DType](ts []*Tensor[T], scalars []T) error {
	if err := checkSameLen("foreach_maximum", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return err
	}
	return forEachInplace("foreach_maximum", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return Maximum(t, scalarTensor(scalars[indexOfTensor(ts, t)]))
	})
}

// ForEachMinimumScalar returns min(t[i], s) per tensor
// (torch._foreach_minimum.Scalar).
func ForEachMinimumScalar[T DType](ts []*Tensor[T], s T) ([]*Tensor[T], error) {
	return mapEach("foreach_minimum", ts, func(t *Tensor[T]) (*Tensor[T], error) { return Minimum(t, scalarTensor(s)) })
}

// ForEachMinimumScalarInplace is the in-place form of ForEachMinimumScalar
// (torch._foreach_minimum_.Scalar).
func ForEachMinimumScalarInplace[T DType](ts []*Tensor[T], s T) error {
	return forEachInplace("foreach_minimum", ts, func(t *Tensor[T]) (*Tensor[T], error) { return Minimum(t, scalarTensor(s)) })
}

// ForEachMinimumScalarList returns min(t[i], scalars[i]) per tensor
// (torch._foreach_minimum.ScalarList).
func ForEachMinimumScalarList[T DType](ts []*Tensor[T], scalars []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_minimum", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return nil, err
	}
	return mapEach("foreach_minimum", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return Minimum(t, scalarTensor(scalars[indexOfTensor(ts, t)]))
	})
}

// ForEachMinimumScalarListInplace is the in-place form of
// ForEachMinimumScalarList (torch._foreach_minimum_.ScalarList).
func ForEachMinimumScalarListInplace[T DType](ts []*Tensor[T], scalars []T) error {
	if err := checkSameLen("foreach_minimum", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return err
	}
	return forEachInplace("foreach_minimum", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return Minimum(t, scalarTensor(scalars[indexOfTensor(ts, t)]))
	})
}

// ForEachPowScalar returns t[i]^s (torch._foreach_pow.Scalar).
func ForEachPowScalar[T DType](ts []*Tensor[T], s T) ([]*Tensor[T], error) {
	return mapEach("foreach_pow", ts, func(t *Tensor[T]) (*Tensor[T], error) { return PowS(t, s) })
}

// ForEachPowScalarInplace is the in-place form of ForEachPowScalar
// (torch._foreach_pow_.Scalar).
func ForEachPowScalarInplace[T DType](ts []*Tensor[T], s T) error {
	return forEachInplace("foreach_pow", ts, func(t *Tensor[T]) (*Tensor[T], error) { return PowS(t, s) })
}

// ForEachPowScalarList returns t[i]^scalars[i] (torch._foreach_pow.ScalarList).
func ForEachPowScalarList[T DType](ts []*Tensor[T], scalars []T) ([]*Tensor[T], error) {
	if err := checkSameLen("foreach_pow", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return nil, err
	}
	return mapEach("foreach_pow", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return PowS(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachPowScalarListInplace is the in-place form of ForEachPowScalarList
// (torch._foreach_pow_.ScalarList).
func ForEachPowScalarListInplace[T DType](ts []*Tensor[T], scalars []T) error {
	if err := checkSameLen("foreach_pow", ts, []int{len(scalars)}, "scalar list"); err != nil {
		return err
	}
	return forEachInplace("foreach_pow", ts, func(t *Tensor[T]) (*Tensor[T], error) {
		return PowS(t, scalars[indexOfTensor(ts, t)])
	})
}

// ForEachPowTensors returns t[i]^o[i] pairwise (torch._foreach_pow.List),
// strict per-pair shapes.
func ForEachPowTensors[T DType](ts, others []*Tensor[T]) ([]*Tensor[T], error) {
	return zipEach("foreach_pow", ts, others, "exponent list", Pow[T])
}

// ForEachPowTensorsInplace is the in-place form of ForEachPowTensors
// (torch._foreach_pow_.List).
func ForEachPowTensorsInplace[T DType](ts, others []*Tensor[T]) error {
	return forEachZipInplace("foreach_pow", ts, others, "exponent list", Pow[T])
}

// ForEachPowScalarAndTensor returns s^t[i] — the scalar is the BASE
// (torch._foreach_pow.ScalarAndTensor, rpow direction; torch-pinned).
func ForEachPowScalarAndTensor[T DType](s T, ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_pow", ts, func(t *Tensor[T]) (*Tensor[T], error) { return RpowS(t, s) })
}

// ForEachAddCDivTensor is the torch._foreach_addcdiv.Tensor overload: values
// is ONE packed 1-D tensor, values[i] scales pair i (torch-pinned semantics;
// value semantics equal the Scalar/ScalarList overload).
func ForEachAddCDivTensor[T DType](inputs, t1, t2, values []*Tensor[T]) ([]*Tensor[T], error) {
	vs, err := packedScalars("foreach_addcdiv", inputs, values)
	if err != nil {
		return nil, err
	}
	return ForEachAddCDivList(inputs, t1, t2, vs)
}

// ForEachAddCMulTensor is the torch._foreach_addcmul.Tensor overload: values
// is ONE packed 1-D tensor, values[i] scales pair i (torch-pinned).
func ForEachAddCMulTensor[T DType](inputs, t1, t2, values []*Tensor[T]) ([]*Tensor[T], error) {
	vs, err := packedScalars("foreach_addcmul", inputs, values)
	if err != nil {
		return nil, err
	}
	return ForEachAddCMulList(inputs, t1, t2, vs)
}

// ForEachAddCDivTensorInplace is the in-place form of ForEachAddCDivTensor
// (torch._foreach_addcdiv_.Tensor).
func ForEachAddCDivTensorInplace[T DType](inputs, t1, t2, values []*Tensor[T]) error {
	vs, err := packedScalars("foreach_addcdiv", inputs, values)
	if err != nil {
		return err
	}
	return ForEachAddCDivListInplace(inputs, t1, t2, vs)
}

// ForEachAddCMulTensorInplace is the in-place form of ForEachAddCMulTensor
// (torch._foreach_addcmul_.Tensor).
func ForEachAddCMulTensorInplace[T DType](inputs, t1, t2, values []*Tensor[T]) error {
	vs, err := packedScalars("foreach_addcmul", inputs, values)
	if err != nil {
		return err
	}
	return ForEachAddCMulListInplace(inputs, t1, t2, vs)
}

// packedScalars validates the ONE packed 1-D scalar-carrier tensor of the
// addcdiv/addcmul .Tensor overload and unwraps it to []T (values[i] scales
// pair i; torch pins: stacked Tensor, numel == len(self)).
func packedScalars[T DType](name string, inputs, values []*Tensor[T]) ([]T, error) {
	if err := checkTensorList(name, inputs); err != nil {
		return nil, err
	}
	if len(values) != 1 || values[0].Impl.Numel != len(inputs) {
		return nil, fmt.Errorf("%w: %s: value tensor must pack %d scalars, got numel %d",
			forEachError, name, len(inputs), values[0].Impl.Numel)
	}
	return values[0].Impl.Data[values[0].Impl.Offset : values[0].Impl.Offset+values[0].Impl.Numel], nil
}

// ForEachAcos returns acos(t) per tensor (torch._foreach_acos).
func ForEachAcos[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_acos", ts, Acos[T])
}

// ForEachAcosInplace is the in-place form of ForEachAcos (torch._foreach_acos_).
func ForEachAcosInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_acos", ts, Acos[T])
}

// ForEachAsin returns asin(t) per tensor (torch._foreach_asin).
func ForEachAsin[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_asin", ts, Asin[T])
}

// ForEachAsinInplace is the in-place form of ForEachAsin (torch._foreach_asin_).
func ForEachAsinInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_asin", ts, Asin[T])
}

// ForEachAtan returns atan(t) per tensor (torch._foreach_atan).
func ForEachAtan[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_atan", ts, Atan[T])
}

// ForEachAtanInplace is the in-place form of ForEachAtan (torch._foreach_atan_).
func ForEachAtanInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_atan", ts, Atan[T])
}

// ForEachCeil returns ceil(t) per tensor (torch._foreach_ceil).
func ForEachCeil[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_ceil", ts, Ceil[T])
}

// ForEachCeilInplace is the in-place form of ForEachCeil (torch._foreach_ceil_).
func ForEachCeilInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_ceil", ts, Ceil[T])
}

// ForEachCos returns cos(t) per tensor (torch._foreach_cos).
func ForEachCos[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_cos", ts, Cos[T])
}

// ForEachCosInplace is the in-place form of ForEachCos (torch._foreach_cos_).
func ForEachCosInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_cos", ts, Cos[T])
}

// ForEachCosh returns cosh(t) per tensor (torch._foreach_cosh).
func ForEachCosh[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_cosh", ts, Cosh[T])
}

// ForEachCoshInplace is the in-place form of ForEachCosh (torch._foreach_cosh_).
func ForEachCoshInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_cosh", ts, Cosh[T])
}

// ForEachErf returns erf(t) per tensor (torch._foreach_erf).
func ForEachErf[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_erf", ts, Erf[T])
}

// ForEachErfInplace is the in-place form of ForEachErf (torch._foreach_erf_).
func ForEachErfInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_erf", ts, Erf[T])
}

// ForEachErfc returns erfc(t) per tensor (torch._foreach_erfc).
func ForEachErfc[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_erfc", ts, Erfc[T])
}

// ForEachErfcInplace is the in-place form of ForEachErfc (torch._foreach_erfc_).
func ForEachErfcInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_erfc", ts, Erfc[T])
}

// ForEachExpm1 returns exp(t)-1 per tensor (torch._foreach_expm1).
func ForEachExpm1[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_expm1", ts, Expm1[T])
}

// ForEachExpm1Inplace is the in-place form of ForEachExpm1
// (torch._foreach_expm1_).
func ForEachExpm1Inplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_expm1", ts, Expm1[T])
}

// ForEachFloor returns floor(t) per tensor (torch._foreach_floor).
func ForEachFloor[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_floor", ts, Floor[T])
}

// ForEachFloorInplace is the in-place form of ForEachFloor
// (torch._foreach_floor_).
func ForEachFloorInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_floor", ts, Floor[T])
}

// ForEachFrac returns frac(t) per tensor (torch._foreach_frac).
func ForEachFrac[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_frac", ts, Frac[T])
}

// ForEachFracInplace is the in-place form of ForEachFrac (torch._foreach_frac_).
func ForEachFracInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_frac", ts, Frac[T])
}

// ForEachLgamma returns lgamma(t) per tensor (torch._foreach_lgamma).
func ForEachLgamma[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_lgamma", ts, Lgamma[T])
}

// ForEachLgammaInplace is the in-place form of ForEachLgamma
// (torch._foreach_lgamma_).
func ForEachLgammaInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_lgamma", ts, Lgamma[T])
}

// ForEachLog returns log(t) per tensor (torch._foreach_log).
func ForEachLog[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_log", ts, Log[T])
}

// ForEachLogInplace is the in-place form of ForEachLog (torch._foreach_log_).
func ForEachLogInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_log", ts, Log[T])
}

// ForEachLog10 returns log10(t) per tensor (torch._foreach_log10).
func ForEachLog10[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_log10", ts, Log10[T])
}

// ForEachLog10Inplace is the in-place form of ForEachLog10
// (torch._foreach_log10_).
func ForEachLog10Inplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_log10", ts, Log10[T])
}

// ForEachLog1p returns log(1+t) per tensor (torch._foreach_log1p).
func ForEachLog1p[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_log1p", ts, Log1p[T])
}

// ForEachLog1pInplace is the in-place form of ForEachLog1p
// (torch._foreach_log1p_).
func ForEachLog1pInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_log1p", ts, Log1p[T])
}

// ForEachLog2 returns log2(t) per tensor (torch._foreach_log2).
func ForEachLog2[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_log2", ts, Log2[T])
}

// ForEachLog2Inplace is the in-place form of ForEachLog2 (torch._foreach_log2_).
func ForEachLog2Inplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_log2", ts, Log2[T])
}

// ForEachNeg returns -t per tensor (torch._foreach_neg).
func ForEachNeg[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_neg", ts, Neg[T])
}

// ForEachNegInplace is the in-place form of ForEachNeg (torch._foreach_neg_).
func ForEachNegInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_neg", ts, Neg[T])
}

// ForEachRsqrt returns 1/sqrt(t) per tensor (torch._foreach_rsqrt).
func ForEachRsqrt[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_rsqrt", ts, Rsqrt[T])
}

// ForEachRsqrtInplace is the in-place form of ForEachRsqrt
// (torch._foreach_rsqrt_).
func ForEachRsqrtInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_rsqrt", ts, Rsqrt[T])
}

// ForEachSigmoid returns 1/(1+e^-t) per tensor (torch._foreach_sigmoid).
func ForEachSigmoid[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_sigmoid", ts, Sigmoid[T])
}

// ForEachSigmoidInplace is the in-place form of ForEachSigmoid
// (torch._foreach_sigmoid_).
func ForEachSigmoidInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_sigmoid", ts, Sigmoid[T])
}

// ForEachSin returns sin(t) per tensor (torch._foreach_sin).
func ForEachSin[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_sin", ts, Sin[T])
}

// ForEachSinInplace is the in-place form of ForEachSin (torch._foreach_sin_).
func ForEachSinInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_sin", ts, Sin[T])
}

// ForEachSinh returns sinh(t) per tensor (torch._foreach_sinh).
func ForEachSinh[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_sinh", ts, Sinh[T])
}

// ForEachSinhInplace is the in-place form of ForEachSinh
// (torch._foreach_sinh_).
func ForEachSinhInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_sinh", ts, Sinh[T])
}

// ForEachTan returns tan(t) per tensor (torch._foreach_tan).
func ForEachTan[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_tan", ts, Tan[T])
}

// ForEachTanInplace is the in-place form of ForEachTan (torch._foreach_tan_).
func ForEachTanInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_tan", ts, Tan[T])
}

// ForEachTanh returns tanh(t) per tensor (torch._foreach_tanh).
func ForEachTanh[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_tanh", ts, Tanh[T])
}

// ForEachTanhInplace is the in-place form of ForEachTanh
// (torch._foreach_tanh_).
func ForEachTanhInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_tanh", ts, Tanh[T])
}

// ForEachTrunc returns trunc(t) per tensor (torch._foreach_trunc).
func ForEachTrunc[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_trunc", ts, Trunc[T])
}

// ForEachTruncInplace is the in-place form of ForEachTrunc
// (torch._foreach_trunc_).
func ForEachTruncInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_trunc", ts, Trunc[T])
}

// ForEachRound returns round(t) per tensor (torch._foreach_round).
func ForEachRound[T DType](ts []*Tensor[T]) ([]*Tensor[T], error) {
	return mapEach("foreach_round", ts, Round[T])
}

// ForEachRoundInplace is the in-place form of ForEachRound
// (torch._foreach_round_).
func ForEachRoundInplace[T DType](ts []*Tensor[T]) error {
	return forEachInplace("foreach_round", ts, Round[T])
}

// shapeEq is the package-internal spelling of ShapeEq (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func shapeEq(a, b []int) bool { return ShapeEq(a, b) }
