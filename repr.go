package gotorch

import (
	"fmt"
	"strings"
)

// repr.go：Tensor 的 String/GoString 文本形态。驻留张量自动 D2H 取宿主
// 副本（诊断面，代价可接受）；数据按每维头尾 3 元素截断，`...` 省略中
// 段；尾行标注 dtype/shape/CPU|GPU。print/%v 走 String，%#v 走 GoString。
//
// 截断规则：仅截断最内两维的打印（高维外层全打索引）——torch 风格的
// printoptions 截断（threshold 上下文，同款取舍），嵌套内层超 6 元素
// （头 3 + 尾 3）即省略。

// reprMaxEdge is the head/tail element count per printed dimension before
// `...` kicks in (head 3 + tail 3 = 6 printed, 7+ truncates).
const reprMaxEdge = 3

// String renders the debug representation (fmt.Stringer).
func (t *Tensor[T]) String() string { return reprTensor(t) }

// GoString renders the debug representation (fmt.GoStringer, %#v).
func (t *Tensor[T]) GoString() string { return reprTensor(t) }

// reprTensor builds "tensor([[...]], dtype=f32, shape=[2,3], GPU)" style
// text: host data view with head/tail truncation, then the meta line.
func reprTensor[T DType](t *Tensor[T]) string {
	h := t
	if h.Impl.Dev != nil && GPUHook != nil && GPUHook.FetchToHost != nil {
		if hf, ok := any(t).(*Tensor[float32]); ok {
			if fetched, err := GPUHook.FetchToHost(hf.Contiguous()); err == nil {
				h = any(fetched).(*Tensor[T])
			}
		}
	}
	data := h.Data()
	var sb strings.Builder
	sb.WriteString("tensor(")
	sb.WriteString(reprNested(data, h.Impl.Sizes, h.Impl.Strides, 0, 0))
	sb.WriteString(")")
	fmt.Fprintf(&sb, ", dtype=%s, shape=%v, %s", dtypeNameOf(t), t.Impl.Sizes, devName(t))
	return sb.String()
}

// devName is the CPU|GPU suffix.
func devName[T DType](t *Tensor[T]) string {
	if t.Impl.Dev != nil {
		return "GPU"
	}
	return "CPU"
}

// reprNested renders one dimension level: outer dims print fully (their
// element counts are small by construction), the two innermost dims apply
// the head/tail-3 truncation.
func reprNested[T DType](data []T, sizes, strides []int, dim, off int) string {
	if dim == len(sizes) {
		v, _ := at[T](data, off)
		return fmt.Sprintf("%v", v)
	}
	n := sizes[dim]
	items := make([]string, 0, n)
	idx := func(i int) int { return off + i*strides[dim] }
	printFull := dim < len(sizes)-reprMaxEdge+1 || n <= reprMaxEdge*2
	if !printFull {
		// truncated level: head 3, `...`, tail 3 (indices still stepped via
		// strides so views render correctly)
		for i := range reprMaxEdge {
			items = append(items, reprNested(data, sizes, strides, dim+1, idx(i)))
		}
		items = append(items, "...")
		for i := n - reprMaxEdge; i < n; i++ {
			items = append(items, reprNested(data, sizes, strides, dim+1, idx(i)))
		}
	} else {
		for i := range n {
			items = append(items, reprNested(data, sizes, strides, dim+1, idx(i)))
		}
	}
	return "[" + strings.Join(items, ", ") + "]"
}

// at reads one element at linear offset (bounds-guarded).
func at[T DType](data []T, off int) (T, bool) {
	var zero T
	if off < 0 || off >= len(data) {
		return zero, false
	}
	return data[off], true
}
