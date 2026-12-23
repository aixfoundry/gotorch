package gotorch

import (
	"fmt"
	"slices"
)

// Batch-33 shape/combine/index family. 形状类算子直接组合既有可微基元
//（Expand/Reshape/Permute/Narrow/Cat），梯度经其 backward 免费获得；
// Take/MaskedScatter 按 aten 语义自带 record backward。索引生成器
//（TriuIndices/TrilIndices）与无 record 构造器（Vander）按 torch 标注可微性。

// BroadcastTo broadcasts t to sizes, right-aligned; -1 keeps the dim
// (aten::broadcast_to, expand 的显式形). 梯度经既有 Expand backward
// sum-to-shape 免费获得。
func (t *Tensor[T]) BroadcastTo(sizes ...int) (*Tensor[T], error) {
	return t.Expand(sizes...)
}

// BroadcastTo is the function form of (*Tensor[T]).BroadcastTo.
func BroadcastTo[T DType](t *Tensor[T], sizes ...int) (*Tensor[T], error) {
	return t.BroadcastTo(sizes...)
}

// ExpandAs broadcasts t to other's shape (aten::expand_as = Expand(other)).
func (t *Tensor[T]) ExpandAs(other *Tensor[T]) (*Tensor[T], error) {
	return t.Expand(other.Impl.Sizes...)
}

// ExpandAs is the function form of (*Tensor[T]).ExpandAs.
func ExpandAs[T DType](t, other *Tensor[T]) (*Tensor[T], error) { return t.ExpandAs(other) }

// ViewAs views t with other's shape (aten::view_as; t 必须连续).
func (t *Tensor[T]) ViewAs(other *Tensor[T]) (*Tensor[T], error) {
	return t.View(other.Impl.Sizes...)
}

// ViewAs is the function form of (*Tensor[T]).ViewAs.
func ViewAs[T DType](t, other *Tensor[T]) (*Tensor[T], error) { return t.ViewAs(other) }

// ReshapeAs reshapes t to other's shape (aten::reshape_as).
func (t *Tensor[T]) ReshapeAs(other *Tensor[T]) (*Tensor[T], error) {
	return t.Reshape(other.Impl.Sizes...)
}

// ReshapeAs is the function form of (*Tensor[T]).ReshapeAs.
func ReshapeAs[T DType](t, other *Tensor[T]) (*Tensor[T], error) { return t.ReshapeAs(other) }

// Movedim moves the dim at source to destination, other dims keep order
// (aten::movedim). Backward 是逆 move（Permute 的逆变换）。
func (t *Tensor[T]) Movedim(source, destination int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	s, d := normDim(source, n), normDim(destination, n)
	if s < 0 || d < 0 {
		return nil, fmt.Errorf("%w: movedim source %d dest %d of rank %d", ErrDimInvalid, source, destination, n)
	}
	perm := make([]int, 0, n)
	for i := range n {
		if i != s {
			perm = append(perm, i)
		}
	}
	perm = append(perm[:d], append([]int{s}, perm[d:]...)...)
	return t.Permute(perm...)
}

// Movedim is the function form of (*Tensor[T]).Movedim.
func Movedim[T DType](t *Tensor[T], source, destination int) (*Tensor[T], error) {
	return t.Movedim(source, destination)
}

// MoveAxis is the torch.moveaxis alias of Movedim.
func (t *Tensor[T]) MoveAxis(source, destination int) (*Tensor[T], error) {
	return t.Movedim(source, destination)
}

// MoveAxis is the function form of (*Tensor[T]).MoveAxis.
func MoveAxis[T DType](t *Tensor[T], source, destination int) (*Tensor[T], error) {
	return t.MoveAxis(source, destination)
}

// Swapdims swaps two dims (aten::swapdims), alias of Transpose.
func (t *Tensor[T]) Swapdims(dim0, dim1 int) (*Tensor[T], error) {
	return t.Transpose(dim0, dim1)
}

// Swapdims is the function form of (*Tensor[T]).Swapdims.
func Swapdims[T DType](t *Tensor[T], dim0, dim1 int) (*Tensor[T], error) {
	return t.Swapdims(dim0, dim1)
}

// Swapaxes swaps two dims (aten::swapaxes), alias of Transpose.
func (t *Tensor[T]) Swapaxes(dim0, dim1 int) (*Tensor[T], error) {
	return t.Transpose(dim0, dim1)
}

// Swapaxes is the function form of (*Tensor[T]).Swapaxes.
func Swapaxes[T DType](t *Tensor[T], dim0, dim1 int) (*Tensor[T], error) {
	return t.Swapaxes(dim0, dim1)
}

// Unbind removes dim, returning a slice of views (aten::unbind): 分片后去掉
// size-1 维（torch 输出 rank-1），backward 经 Squeeze/Narrow 链免费。
func (t *Tensor[T]) Unbind(dim int) ([]*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: unbind dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	parts, err := t.TensorSplit(t.Impl.Sizes[d], d)
	if err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(parts))
	for i, p := range parts {
		sq, err := p.Squeeze(d)
		if err != nil {
			return nil, err
		}
		out[i] = sq
	}
	return out, nil
}

// Unbind is the function form of (*Tensor[T]).Unbind.
func Unbind[T DType](t *Tensor[T], dim int) ([]*Tensor[T], error) { return t.Unbind(dim) }

// DStack stacks depth-wise (aten::dstack)：各输入尾部补 1 维（0-D→[1,1,1]、
// 1-D→[1,N,1]、2-D→[R,C,1]）后沿 dim 2 cat（torch 2.12.1 探针确认）。梯度经
// Reshape/Cat backward 免费。
func DStack[T DType](tensors []*Tensor[T]) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: dstack of empty tensor list", ErrShapeMismatch)
	}
	prom := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		sizes := append(append([]int(nil), t.Impl.Sizes...), 1)
		if len(sizes) < 3 {
			sizes = append([]int{1}, sizes...)
		}
		r, err := t.Reshape(sizes...)
		if err != nil {
			return nil, err
		}
		prom[i] = r
	}
	return Cat(prom, 2)
}

// DStack is the method form of DStack.
func (t *Tensor[T]) DStack(tensors []*Tensor[T]) (*Tensor[T], error) { return DStack(tensors) }

// HStack stacks horizontally (aten::hstack): 全 1-D 沿 dim 0 cat；否则 1-D 提升
// 为 [1,N] 后沿 dim 1 cat。
func HStack[T DType](tensors []*Tensor[T]) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: hstack of empty tensor list", ErrShapeMismatch)
	}
	all1D := true
	for _, t := range tensors {
		if len(t.Impl.Sizes) != 1 {
			all1D = false
		}
	}
	if all1D {
		return Cat(tensors, 0)
	}
	prom := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		if len(t.Impl.Sizes) == 1 {
			r, err := t.Reshape(1, t.Impl.Numel)
			if err != nil {
				return nil, err
			}
			prom[i] = r
		} else {
			prom[i] = t
		}
	}
	return Cat(prom, 1)
}

// HStack is the method form of HStack.
func (t *Tensor[T]) HStack(tensors []*Tensor[T]) (*Tensor[T], error) { return HStack(tensors) }

// VStack stacks vertically (aten::vstack): 0-D→[1]、1-D→[1,N] 后沿 dim 0 cat。
func VStack[T DType](tensors []*Tensor[T]) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: vstack of empty tensor list", ErrShapeMismatch)
	}
	prom := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		switch len(t.Impl.Sizes) {
		case 0:
			r, err := t.Reshape(1, 1)
			if err != nil {
				return nil, err
			}
			prom[i] = r
		case 1:
			r, err := t.Reshape(1, t.Impl.Numel)
			if err != nil {
				return nil, err
			}
			prom[i] = r
		default:
			prom[i] = t
		}
	}
	return Cat(prom, 0)
}

// VStack is the method form of VStack.
func (t *Tensor[T]) VStack(tensors []*Tensor[T]) (*Tensor[T], error) { return VStack(tensors) }

// RowStack is the torch.row_stack alias of VStack (aten::row_stack).
func RowStack[T DType](tensors []*Tensor[T]) (*Tensor[T], error) { return VStack(tensors) }

// RowStack is the method form of RowStack.
func (t *Tensor[T]) RowStack(tensors []*Tensor[T]) (*Tensor[T], error) { return RowStack(tensors) }

// ColumnStack stacks 1-D tensors as columns (aten::column_stack): 1-D→[N,1]，
// 其余原样，沿 dim 1 cat。
func ColumnStack[T DType](tensors []*Tensor[T]) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: column_stack of empty tensor list", ErrShapeMismatch)
	}
	prom := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		if len(t.Impl.Sizes) == 1 {
			r, err := t.Reshape(t.Impl.Numel, 1)
			if err != nil {
				return nil, err
			}
			prom[i] = r
		} else if len(t.Impl.Sizes) == 0 {
			r, err := t.Reshape(1, 1)
			if err != nil {
				return nil, err
			}
			prom[i] = r
		} else {
			prom[i] = t
		}
	}
	return Cat(prom, 1)
}

// ColumnStack is the method form of ColumnStack.
func (t *Tensor[T]) ColumnStack(tensors []*Tensor[T]) (*Tensor[T], error) {
	return ColumnStack(tensors)
}

// Diagflat flattens t and places it on the diagonal of a square matrix at the
// given offset (aten::diagflat). 可微：经 1-D Diag 的 backward 免费获得。
func (t *Tensor[T]) Diagflat(diagonal int) (*Tensor[T], error) {
	flat, err := t.Reshape(t.Impl.Numel)
	if err != nil {
		return nil, err
	}
	return flat.Diag(diagonal)
}

// Diagflat is the function form of (*Tensor[T]).Diagflat.
func Diagflat[T DType](t *Tensor[T], diagonal int) (*Tensor[T], error) { return t.Diagflat(diagonal) }

// TriuIndices returns the upper-triangle indices of a rows×cols matrix at
// offset in a [2, N] int64 tensor, rows before cols (aten::triu_indices).
// Index bookkeeping: no gradient.
func TriuIndices(rows, cols, offset int) (*Tensor[int64], error) {
	if rows < 0 || cols < 0 {
		return nil, fmt.Errorf("%w: triu_indices rows %d cols %d", ErrShapeMismatch, rows, cols)
	}
	rowOff, colOff := 0, 0
	if offset >= 0 {
		colOff = offset
	} else {
		rowOff = -offset
	}
	var ri, ci []int64
	for i := range rows {
		lo := max(i-(rowOff-colOff), 0)
		for j := lo; j < cols; j++ {
			ri = append(ri, int64(i))
			ci = append(ci, int64(j))
		}
	}
	return indexPairTensor(ri, ci)
}

// TrilIndices returns the lower-triangle indices in a [2, N] int64 tensor,
// same layout as TriuIndices (aten::tril_indices). No gradient.
func TrilIndices(rows, cols, offset int) (*Tensor[int64], error) {
	if rows < 0 || cols < 0 {
		return nil, fmt.Errorf("%w: tril_indices rows %d cols %d", ErrShapeMismatch, rows, cols)
	}
	var ri, ci []int64
	for i := range rows {
		hi := min(i+1+offset, cols)
		for j := range hi {
			ri = append(ri, int64(i))
			ci = append(ci, int64(j))
		}
	}
	return indexPairTensor(ri, ci)
}

// indexPairTensor wraps (rowIdx, colIdx) lists as a [2, N] int64 tensor.
func indexPairTensor(ri, ci []int64) (*Tensor[int64], error) {
	data := make([]int64, 0, 2*len(ri))
	data = append(data, ri...)
	data = append(data, ci...)
	return tensorFrom(data, []int{2, len(ri)})
}

// Vander builds the Vandermonde matrix (aten::vander): column j holds
// x^(N-1-j), N<0 defaults N to len(x) (torch 常用默认). N=0 → [n,0]。
// 幂用连乘避免 pow 精度损失；torch 2.12.1 vander autograd 自身断链
// （inplace buffer），故无 record backward（torch 同不可微）。
func Vander[T Float](x *Tensor[T], N int) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: vander expects 1-D input, rank %d", ErrShapeMismatch, len(x.Impl.Sizes))
	}
	n := x.Impl.Numel
	if N < 0 {
		N = n
	}
	if N == 0 {
		return tensorFrom([]T(nil), []int{n, 0})
	}
	data := make([]T, n*N)
	for i := range n {
		p := oneTyped[T]()
		// torch 列序：第 j 列 = x^(N-1-j)（幂从高到低），连乘方向反着走。
		for j := N - 1; j >= 0; j-- {
			data[i*N+j] = p
			p = arith[T]().mul(p, flatValue(x, i))
		}
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	// setSizesAndStrides 不会失败：sizes 合法。
	_ = res.Impl.SetSizesAndStrides([]int{n, N}, nil)
	return res, nil
}

// Take gathers elements of x at flat (row-major logical) positions named by
// index, output shaped like index (aten::take). 重复索引 backward scatter-add
// 累加（derivatives.yaml take: self: scatter_add 摊平语义）。
func (x *Tensor[T]) Take(index *Tensor[int64]) (*Tensor[T], error) {
	n := x.Impl.Numel
	iv := indexInts(index)
	for _, v := range iv {
		if v < 0 || int(v) >= n {
			return nil, fmt.Errorf("%w: take index %d out of range %d", ErrDimInvalid, v, n)
		}
	}
	idxSizes := append([]int(nil), index.Impl.Sizes...)
	return record("Take", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, len(iv))
			for k, v := range iv {
				data[k] = flatValue(x, int(v))
			}
			return tensorFrom(data, idxSizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			out := &Tensor[T]{Impl: contigImpl(make([]T, x.Impl.Numel), x.Impl.Sizes)}
			add := arith[T]().add
			for k, v := range iv {
				out.Impl.Data[v] = add(out.Impl.Data[v], gc.Impl.Data[k])
			}
			return []*Tensor[T]{out}, nil
		})
}

// Take is the function form of (*Tensor[T]).Take.
func Take[T DType](x *Tensor[T], index *Tensor[int64]) (*Tensor[T], error) { return x.Take(index) }

// MaskedScatter fills mask-true positions of t with source values in
// row-major order (aten::masked_scatter). mask broadcasts to t's shape;
// source 须有至少与 true 位等数的元素（多余忽略，不足错误，torch 同）。
// Backward：t 的梯度恒等（填充位归零）；source 的梯度按填充顺序 gather。
func (t *Tensor[T]) MaskedScatter(mask *Tensor[bool], source *Tensor[T]) (*Tensor[T], error) {
	shape, err := broadcastShapes(mask.Impl.Sizes, t.Impl.Sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_scatter mask %v for %v", ErrShapeMismatch, mask.Impl.Sizes, t.Impl.Sizes)
	}
	mc := broadcastImpls(shape, mask)
	// t 的 row-major 逻辑步幅（t 可能是 strided 视图；填充按逻辑序）。
	ts := make([]int, len(t.Impl.Sizes))
	mul := 1
	for j := len(ts) - 1; j >= 0; j-- {
		ts[j] = mul
		mul *= t.Impl.Sizes[j]
	}
	rankT := len(t.Impl.Sizes)
	var fillFlat []int // 每个 true 位在 t 逻辑坐标下的扁平位
	idx := make([]int, len(shape))
	for i := range product(shape) {
		if mc.Data[broadcastIndex(mc, shape, i)] {
			// 广播维（jw<0 或 t 对应维 size 1）折 0；size-1 折 0 与
			// MaskedSelect 的映射一致（多个 true 命中同一逻辑位时 torch
			// 仍按输出序逐个填 source，backward 只散一次到该位）。
			f := 0
			for j, d := range idx {
				jw := j - (len(shape) - rankT)
				if jw < 0 || t.Impl.Sizes[jw] == 1 {
					continue
				}
				f += d * ts[jw]
			}
			fillFlat = append(fillFlat, f)
		}
		increment(idx, shape)
	}
	if len(fillFlat) > source.Impl.Numel {
		return nil, fmt.Errorf("%w: masked_scatter needs %d source elements for %d true mask entries, have %d", ErrShapeMismatch, len(fillFlat), len(fillFlat), source.Impl.Numel)
	}
	fillVals := make([]T, len(fillFlat))
	for k := range fillVals {
		fillVals[k] = flatValue(source, k)
	}
	return record("MaskedScatter", []*Tensor[T]{t, source},
		func() (*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			for i := range t.Impl.Numel {
				data[i] = flatValue(t, i)
			}
			for k, f := range fillFlat {
				data[f] = fillVals[k]
			}
			return contigLike(t, data), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			gs := make([]T, source.Impl.Numel)
			for k, f := range fillFlat {
				gs[k] = gc.Impl.Data[f]
			}
			gt := make([]T, t.Impl.Numel)
			for i := range gt {
				gt[i] = gc.Impl.Data[i]
			}
			for _, f := range fillFlat {
				gt[f] = zeroTyped[T]()
			}
			gst, err := tensorFrom(gs, source.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{contigLike(t, gt), gst}, nil
		})
}

// MaskedScatter is the function form of (*Tensor[T]).MaskedScatter.
func MaskedScatter[T DType](t *Tensor[T], mask *Tensor[bool], source *Tensor[T]) (*Tensor[T], error) {
	return t.MaskedScatter(mask, source)
}

// DiagEmbed embeds t on the diagonal of a square matrix (aten::diag_embed):
// 输出 rank = 输入 rank+1，输入的 matPos=min(dim1,dim2) 维被 (size,size) 矩阵
// 维替换，size = 该维长度 + |offset|（torch 2.12.1 实测同）。默认坐标
// dim1=-2, dim2=-1 即输出末两维。Backward：梯度散射回对角位置。
func (t *Tensor[T]) DiagEmbed(offset, dim1, dim2 int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	outRank := n + 1
	d1, d2 := normDim(dim1, outRank), normDim(dim2, outRank)
	if d1 < 0 || d2 < 0 || d1 == d2 {
		return nil, fmt.Errorf("%w: diag_embed dims %d,%d of out rank %d", ErrDimInvalid, dim1, dim2, outRank)
	}
	matPos := min(d1, d2)
	diagLen := t.Impl.Sizes[matPos]
	size := diagLen + max(offset, -offset)
	outSizes := make([]int, 0, outRank)
	for i, s := range t.Impl.Sizes {
		if i == matPos {
			outSizes = append(outSizes, size, size)
		} else {
			outSizes = append(outSizes, s)
		}
	}
	rowOff, colOff := 0, 0
	if offset >= 0 {
		colOff = offset
	} else {
		rowOff = -offset
	}
	inCoords := func(outIdx []int) (int, bool) {
		r, c := outIdx[matPos], outIdx[matPos+1]
		i := r - rowOff
		if c-colOff != i {
			return 0, false
		}
		if i < 0 || i >= diagLen {
			return 0, false
		}
		f := i
		mul := diagLen
		for j := n - 1; j >= 0; j-- {
			// 输入维 j < matPos → 输出维 j；j >= matPos → 输出维 j+1。
			od := j
			if j >= matPos {
				od = j + 1
			}
			if j == matPos {
				continue // 已计入 i
			}
			f += outIdx[od] * mul
			mul *= t.Impl.Sizes[j]
		}
		return f, true
	}
	return record("DiagEmbed", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, product(outSizes))
			idx := make([]int, outRank)
			for flat := range data {
				if f, on := inCoords(idx); on {
					data[flat] = flatValue(t, f)
				}
				increment(idx, outSizes)
			}
			return tensorFrom(data, outSizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			idx := make([]int, outRank)
			for v := range g.IterSeq() {
				if f, on := inCoords(idx); on {
					data[f] = v
				}
				increment(idx, outSizes)
			}
			return []*Tensor[T]{contigLike(t, data)}, nil
		})
}

// DiagEmbed is the function form of (*Tensor[T]).DiagEmbed.
func DiagEmbed[T DType](t *Tensor[T], offset, dim1, dim2 int) (*Tensor[T], error) {
	return t.DiagEmbed(offset, dim1, dim2)
}

// splitAtBounds slices t along dim at the given boundaries, folding
// negatives against the dim size and clamping to it (torch indices-form
// probes: sum != size is legal — the tail part absorbs/clamps, possibly
// producing empty sections).
func splitAtBounds[T DType](t *Tensor[T], dim, dimSize int, bounds []int) ([]*Tensor[T], error) {
	out := make([]*Tensor[T], 0, len(bounds)+1)
	start := 0
	for _, b := range bounds {
		if b < 0 {
			b += dimSize
		}
		e := min(b, dimSize)
		// torch.tensor_split 负边界折叠后若越过 start，产出空段且 start 不回退。
		length := max(e-start, 0)
		part, err := t.Narrow(dim, min(start, dimSize), length)
		if err != nil {
			return nil, err
		}
		start = max(start, e)
		out = append(out, part)
	}
	part, err := t.Narrow(dim, start, dimSize-start)
	if err != nil {
		return nil, err
	}
	return append(out, part), nil
}

// splitRankCheck enforces the minimum rank of the h/d split family and
// returns the split dim (2 for dsplit, 1 for hsplit).
func splitRankCheck[T DType](t *Tensor[T], name string, minRank, dim int) (int, error) {
	n := len(t.Impl.Sizes)
	if n < minRank {
		return 0, fmt.Errorf("%w: %s requires a tensor with at least %d dimension, but got a tensor with %d dimensions!", ErrShapeMismatch, name, minRank, n)
	}
	return dim, nil
}

// splitIntCheck enforces divisibility for the int form (torch error text).
func splitIntCheck(size, sections, dim int) error {
	if size%sections != 0 {
		return fmt.Errorf("%w: attempted to split along dimension %d, but the size of the dimension %d is not divisible by the split_size %d!", ErrShapeMismatch, dim, size, sections)
	}
	return nil
}

// HSplitInt splits t along dim 1 into `sections` equal parts
// (aten::hsplit int form): rank ≥2 required, dim 1 divisible by sections.
func HSplitInt[T DType](t *Tensor[T], sections int) ([]*Tensor[T], error) {
	dim, err := splitRankCheck(t, "torch.hsplit", 2, 1)
	if err != nil {
		return nil, err
	}
	if err := splitIntCheck(t.Impl.Sizes[dim], sections, dim); err != nil {
		return nil, err
	}
	return t.TensorSplit(sections, dim)
}

// HSplitInt is the method form of HSplitInt.
func (t *Tensor[T]) HSplitInt(sections int) ([]*Tensor[T], error) { return HSplitInt(t, sections) }

// HSplitArray splits t along dim 1 at the given boundaries
// (aten::hsplit indices form). Negative entries fold against the dim size
// (torch semantics); boundaries are clamped to the dim size and may leave
// empty sections (torch 2.12.1 probes: sum ≠ size is legal — trailing
// empty part absorbs the remainder).
func HSplitArray[T DType](t *Tensor[T], sections []int) ([]*Tensor[T], error) {
	dim, err := splitRankCheck(t, "torch.hsplit", 2, 1)
	if err != nil {
		return nil, err
	}
	return splitAtBounds(t, dim, t.Impl.Sizes[dim], sections)
}

// HSplitArray is the method form of HSplitArray.
func (t *Tensor[T]) HSplitArray(sections []int) ([]*Tensor[T], error) {
	return HSplitArray(t, sections)
}

// DSplitInt splits t along dim 2 into `sections` equal parts
// (aten::dsplit int form): rank ≥3 required, dim 2 divisible by sections.
func DSplitInt[T DType](t *Tensor[T], sections int) ([]*Tensor[T], error) {
	dim, err := splitRankCheck(t, "torch.dsplit", 3, 2)
	if err != nil {
		return nil, err
	}
	if err := splitIntCheck(t.Impl.Sizes[dim], sections, dim); err != nil {
		return nil, err
	}
	return t.TensorSplit(sections, dim)
}

// DSplitInt is the method form of DSplitInt.
func (t *Tensor[T]) DSplitInt(sections int) ([]*Tensor[T], error) { return DSplitInt(t, sections) }

// DSplitArray splits t along dim 2 at the given boundaries
// (aten::dsplit indices form), same boundary semantics as HSplitArray.
func DSplitArray[T DType](t *Tensor[T], sections []int) ([]*Tensor[T], error) {
	dim, err := splitRankCheck(t, "torch.dsplit", 3, 2)
	if err != nil {
		return nil, err
	}
	return splitAtBounds(t, dim, t.Impl.Sizes[dim], sections)
}

// DSplitArray is the method form of DSplitArray.
func (t *Tensor[T]) DSplitArray(sections []int) ([]*Tensor[T], error) {
	return DSplitArray(t, sections)
}

// SqueezeCopy squeezes size-1 dims (all of them, or the one given dim) and
// materializes the result (aten::squeeze with a copy semantic — the aten
// name exists as a historical alias; torch's squeeze is a view, this shell
// returns a fresh contiguous tensor). Gradient unsqueezes back.
func SqueezeCopy[T DType](t *Tensor[T], dim ...int) (*Tensor[T], error) {
	return t.Squeeze(dim...)
}

// SqueezeCopy is the method form of SqueezeCopy.
func (t *Tensor[T]) SqueezeCopy(dim ...int) (*Tensor[T], error) { return t.Squeeze(dim...) }

// MovedimIntlist is the list-overload of movedim (aten::movedim.intlist):
// moves each source dim to the matching destination slot. torch requires
// equal lengths and rejects repeated sources (pinned error texts).
// Remaining sources fill the unfilled destination slots in input order.
func MovedimIntlist[T DType](t *Tensor[T], source, destination []int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	if len(source) != len(destination) {
		return nil, fmt.Errorf("%w: movedim: Invalid source or destination dims: source (%v dims) should contain the same number of dims as destination (%v dims)", ErrDimInvalid, source, destination)
	}
	srcs := make([]int, len(source))
	seen := make([]bool, n)
	for i, s := range source {
		sd := normDim(s, n)
		if sd < 0 {
			return nil, fmt.Errorf("%w: movedim source %v of rank %d", ErrDimInvalid, source, n)
		}
		if seen[sd] {
			return nil, fmt.Errorf("%w: movedim: repeated dim in `source` (%v)", ErrDimInvalid, source)
		}
		seen[sd] = true
		srcs[i] = sd
	}
	dests := make([]int, len(destination))
	for i, d := range destination {
		dd := normDim(d, n)
		if dd < 0 {
			return nil, fmt.Errorf("%w: movedim destination %v of rank %d", ErrDimInvalid, destination, n)
		}
		dests[i] = dd
	}
	// scatter: out[dests[i]] = srcs[i]; then walk unfilled output slots in
	// order, handing them the unplaced sources in input order (torch pin:
	// movedim(t,[1,2],[2,0]) == permute(t,2,0,1)).
	out := make([]int, n)
	for i := range out {
		out[i] = -1
	}
	for i, d := range dests {
		out[d] = srcs[i]
	}
	next := 0
	for i := range out {
		if out[i] != -1 {
			continue
		}
		for next < n && seen[next] && placedAt(out, next) {
			next++
		}
		out[i] = next
		next++
	}
	return t.Permute(out...)
}

// placedAt reports whether dim v already sits somewhere in perm.
func placedAt(perm []int, v int) bool { return slices.Contains(perm, v) }

// MovedimIntlist is the method form of MovedimIntlist.
func (t *Tensor[T]) MovedimIntlist(source, destination []int) (*Tensor[T], error) {
	return MovedimIntlist(t, source, destination)
}

// MeshgridIndexing builds coordinate grids with an explicit indexing mode
// (aten::meshgrid's indexing keyword as a named variant of Meshgrid).
func MeshgridIndexing[T DType](tensors []*Tensor[T], indexing string) ([]*Tensor[T], error) {
	return Meshgrid(tensors, indexing)
}

// AtLeast family (aten::atleast_1d/2d/3d).
// Pinned: 0-D -> [n-D with leading 1s and trailing 1 for 3d]; 1-D stays
// under 1d, becomes [1,n] under 2d and [1,n,1] under 3d; 2-D stays under
// 2d, becomes [a,b,1] under 3d. Sequence variants map each tensor.

// atLeastView re-shapes t without copying (all size products match).
func atLeastView[T DType](t *Tensor[T], sizes []int) (*Tensor[T], error) {
	if product(sizes) != t.Impl.Numel {
		return nil, fmt.Errorf("%w: atleast shape %v vs numel %d", ErrShapeMismatch, sizes, t.Impl.Numel)
	}
	if t.Impl.Contig {
		res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
		_ = res.SetSizesAndStrides(sizes, nil)
		return &Tensor[T]{Impl: res}, nil
	}
	// 非连续视图按逻辑序物化（torch 返回连续张量）。
	out, err := New(append([]T{}, t.Data()...), sizes...)
	if err != nil {
		return nil, err
	}
	return out, nil
}

// AtLeast1d promotes t to at least 1 dimension (aten::atleast_1d): a 0-D
// tensor becomes [1], anything else is returned as a (contiguous) view.
func (t *Tensor[T]) AtLeast1d() (*Tensor[T], error) {
	if len(t.Impl.Sizes) == 0 {
		return atLeastView(t, []int{1})
	}
	return atLeastView(t, t.Impl.Sizes)
}

// AtLeast1d is the function form of (*Tensor[T]).AtLeast1d.
func AtLeast1d[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.AtLeast1d() }

// AtLeast2d promotes t to at least 2 dimensions (aten::atleast_2d).
func (t *Tensor[T]) AtLeast2d() (*Tensor[T], error) {
	switch n := len(t.Impl.Sizes); {
	case n == 0:
		return atLeastView(t, []int{1, 1})
	case n == 1:
		return atLeastView(t, []int{1, t.Impl.Sizes[0]})
	default:
		return atLeastView(t, t.Impl.Sizes)
	}
}

// AtLeast2d is the function form of (*Tensor[T]).AtLeast2d.
func AtLeast2d[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.AtLeast2d() }

// AtLeast3d promotes t to at least 3 dimensions (aten::atleast_3d): 0-D ->
// [1,1,1], 1-D [n] -> [1,n,1], 2-D [a,b] -> [a,b,1].
func (t *Tensor[T]) AtLeast3d() (*Tensor[T], error) {
	switch n := len(t.Impl.Sizes); {
	case n == 0:
		return atLeastView(t, []int{1, 1, 1})
	case n == 1:
		return atLeastView(t, []int{1, t.Impl.Sizes[0], 1})
	case n == 2:
		return atLeastView(t, []int{t.Impl.Sizes[0], t.Impl.Sizes[1], 1})
	default:
		return atLeastView(t, t.Impl.Sizes)
	}
}

// AtLeast3d is the function form of (*Tensor[T]).AtLeast3d.
func AtLeast3d[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.AtLeast3d() }

// AtLeast1dSeq maps the sequence variant of atleast_1d over tensors.
func AtLeast1dSeq[T DType](tensors []*Tensor[T]) ([]*Tensor[T], error) {
	out := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		var err error
		if out[i], err = t.AtLeast1d(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// AtLeast2dSeq maps the sequence variant of atleast_2d over tensors.
func AtLeast2dSeq[T DType](tensors []*Tensor[T]) ([]*Tensor[T], error) {
	out := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		var err error
		if out[i], err = t.AtLeast2d(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// AtLeast3dSeq maps the sequence variant of atleast_3d over tensors.
func AtLeast3dSeq[T DType](tensors []*Tensor[T]) ([]*Tensor[T], error) {
	out := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		var err error
		if out[i], err = t.AtLeast3d(); err != nil {
			return nil, err
		}
	}
	return out, nil
}
