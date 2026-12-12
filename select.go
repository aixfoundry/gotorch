package gotorch

// Where selects x where cond is true and y otherwise, broadcasting all three
// inputs (aten::where.self). cond is non-differentiable; backward routes the
// gradient to x or y by the broadcast mask, then sums back to each input.
func Where[T DType](cond *Tensor[bool], x, y *Tensor[T]) (*Tensor[T], error) {
	shape, err := broadcastShapes(cond.Impl.Sizes, x.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	shape, err = broadcastShapes(shape, y.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	xs, ys := x.Impl.Sizes, y.Impl.Sizes
	condSrc := cond
	return record("Where", []*Tensor[T]{x, y},
		func() (*Tensor[T], error) {
			ic := broadcastImpls(shape, condSrc)
			ix := broadcastImpls(shape, x)
			iy := broadcastImpls(shape, y)
			data := make([]T, product(shape))
			for i := range data {
				if ic.Data[broadcastIndex(ic, shape, i)] {
					data[i] = ix.Data[broadcastIndex(ix, shape, i)]
				} else {
					data[i] = iy.Data[broadcastIndex(iy, shape, i)]
				}
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(shape, nil)
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// 二阶（探针 where(c,x²,y²)：g1=[2x·mask, 2y·(1−mask)]，
				// d²/dx=[2,0,2]、d²/dy=[0,2,0] 逐位）：两分支各自 WhereGradM
				// 掩码链——g 槽同掩码核（torch where 的掩码因子常数、g 的图
				// 保留），x/y 槽零梯度（掩码不依赖分支值），cond 闭包捕获
				// （bool 非可导，torch 同：cond 槽零贡献）。分支形状回缩经
				// recorded sumToShapeG（Sum/Unsqueeze/ones-Mul 全白名单）。
				gx, err := whereGradBranch(g, condSrc, shape, x, y, true)
				if err != nil {
					return nil, err
				}
				gy, err := whereGradBranch(g, condSrc, shape, x, y, false)
				return []*Tensor[T]{gx, gy}, err
			}
			gx, err := sumToShape(maskedGrad(g, condSrc, shape, true), xs)
			if err != nil {
				return nil, err
			}
			gy, err := sumToShape(maskedGrad(g, condSrc, shape, false), ys)
			return []*Tensor[T]{gx, gy}, err
		})
}

// whereGradBranch routes the gradient through one Where branch as a
// WhereGradM Custom node (single-input grad slot keeps the upstream graph;
// x/y zero slots mark the branch inputs non-differentiable in the mask, like
// torch's where whose second derivatives flow only through the grad chain),
// then sums back to the branch shape with the recorded sumToShapeG.
func whereGradBranch[T DType](g *Tensor[T], cond *Tensor[bool], shape []int, x, y *Tensor[T], want bool) (*Tensor[T], error) {
	sizes := x.Impl.Sizes
	if !want {
		sizes = y.Impl.Sizes
	}
	routed, err := Custom[T]("WhereGradM", []*Tensor[T]{g, x, y},
		func() (*Tensor[T], error) { return maskedGrad(g, cond, shape, want), nil },
		func(h, _ *Tensor[T]) ([]*Tensor[T], error) {
			hg := maskedGrad(h, cond, shape, want)
			hx, err := Zeros[T](x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			hy, err := Zeros[T](y.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{hg, hx, hy}, nil
		})
	if err != nil {
		return nil, err
	}
	return sumToShapeG(routed, sizes)
}

// Where is the method form of Where (torch Tensor.where(cond, other); the receiver is x).
func (x *Tensor[T]) Where(cond *Tensor[bool], y *Tensor[T]) (*Tensor[T], error) {
	return Where(cond, x, y)
}

// maskedGrad keeps g where cond broadcasts to want, zeroing elsewhere.
func maskedGrad[T DType](g *Tensor[T], cond *Tensor[bool], shape []int, want bool) *Tensor[T] {
	ic := broadcastImpls(shape, cond)
	data := make([]T, product(shape))
	for i := range data {
		if ic.Data[broadcastIndex(ic, shape, i)] == want {
			data[i] = flatValue(g, i)
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(shape, nil)
	return out
}

// MaskedFill 现已在 special_extra.go 中实现，支持 mask 广播
// （aten::masked_fill.Scalar 的完整语义），此处旧的同形实现删除。

// --- where 标量变体（aten::where.ScalarSelf / .ScalarOther / .Scalar） ---
// torch 探针钉：标量沿用张量 dtype 不提升（where(cond, 5, f32t) → f32）；
// Go 泛型把标量绑定为 T，天然满足。标量位非 leaf，梯度只到张量侧。

// WhereScalarSelf selects s where cond else y (aten::where.ScalarSelf；x 为
// 标量，torch 仅函数形态，方法挂在张量操作数 y 上)。
func WhereScalarSelf[T DType](cond *Tensor[bool], s T, y *Tensor[T]) (*Tensor[T], error) {
	return Where(cond, scalarTensor(s), y)
}

// WhereScalarSelf is the method form of WhereScalarSelf (receiver = y).
func (y *Tensor[T]) WhereScalarSelf(cond *Tensor[bool], s T) (*Tensor[T], error) {
	return WhereScalarSelf(cond, s, y)
}

// WhereScalarOther selects x where cond else s (aten::where.ScalarOther；
// torch.Tensor.where(cond, scalar) 的方法形态).
func WhereScalarOther[T DType](cond *Tensor[bool], x *Tensor[T], s T) (*Tensor[T], error) {
	return Where(cond, x, scalarTensor(s))
}

// WhereScalarOther is the method form of WhereScalarOther.
func (x *Tensor[T]) WhereScalarOther(cond *Tensor[bool], s T) (*Tensor[T], error) {
	return WhereScalarOther(cond, x, s)
}

// WhereSS selects s1 where cond else s2 (aten::where.Scalar)。两侧皆标量、
// 无张量操作数，仅函数形态（同 Full/Zeros 的无接收者特例）。
func WhereSS[T DType](cond *Tensor[bool], s1, s2 T) (*Tensor[T], error) {
	return Where(cond, scalarTensor(s1), scalarTensor(s2))
}
