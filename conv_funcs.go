package gotorch

// conv_funcs.go：conv 具名函数（aten::conv1d/conv2d/convolution/
// _conv_depthwise3d/conv_tbc）。nn 的前向+backward 内核（conv2dForward 等）
// 未导出且本 lane 勿动 nn/*，故在根包内组合 MatMul 内核 + im2col/col2im：
// 单一 Custom 节点，前向逐组 im2col+matmulND，backward 三向（gw = gg@colsᵀ、
// gx = col2im 散射、gb = 沿批求和），结构沿 nn/conv2d.go 先例（逐组通道分组，
// groups>1 逐组复用 groups=1 内核）。Convolution 的 benchmark/deterministic/
// cudnnEnabled 接受并忽略（torch 卷积分发器的 CUDA 专属开关，纯 Go 无意义）；
// transposed=true 本壳不支持（明确报错）。

import "fmt"

// convGeom carries per-spatial-dim kernel/stride/pad/dilation and validated
// input/output spatial sizes (R = spatial rank).
type convGeom struct {
	k, s, p, d []int
	in, out    []int
}

// convOutDim computes one output spatial dim (torch conv.py formula).
func convOutDim(in, k, s, p, d int) int { return (in+2*p-d*(k-1)-1)/s + 1 }

// convNormalize accepts torch's int-or-tuple convention: one value replicates
// across the rank, otherwise the slice must match the rank.
func convNormalize(name, what string, v []int, rank int) ([]int, error) {
	switch len(v) {
	case 1:
		out := make([]int, rank)
		for i := range rank {
			out[i] = v[0]
		}
		return out, nil
	case rank:
		return append([]int{}, v...), nil
	default:
		return nil, fmt.Errorf("%w: %s %s expects 1 or %d values, got %v", ErrShapeMismatch, name, what, rank, v)
	}
}

// convIdx decomposes a row-major flat spatial position into per-dim indices.
func convIdx(flat int, sizes []int) []int {
	idx := make([]int, len(sizes))
	for i := len(sizes) - 1; i >= 0 && flat > 0; i-- {
		idx[i] = flat % sizes[i]
		flat /= sizes[i]
	}
	return idx
}

// convFlatIdx folds per-dim spatial indices back to a row-major flat offset.
func convFlatIdx(idx, sizes []int) int {
	off := 0
	for i, v := range idx {
		off = off*sizes[i] + v
	}
	return off
}

// convAddT sums two DType values in the element domain (tAdd twin in the
// root package, where nn's generic.go is not reachable): half flavors decode
// to f32, add, RNE-encode back (torch half 内核惯例；f32/f64 逐位不变).
func convAddT[T DType](a, b T) T {
	switch x := any(a).(type) {
	case float32:
		return any(x + any(b).(float32)).(T)
	case float64:
		return any(x + any(b).(float64)).(T)
	case int64:
		return any(x + any(b).(int64)).(T)
	case Float16:
		return any(F16(x.Float32() + any(b).(Float16).Float32())).(T)
	case BFloat16:
		return any(BF16(x.Float32() + any(b).(BFloat16).Float32())).(T)
	default:
		var zero T
		return zero
	}
}

// convIm2colGroup builds columns [icg·kprod, n·pp] from the group-contiguous
// slice xg [n, icg, inSp...] (row-major). Zero padding contributes zeros;
// the column layout matches nn's im2col (one row per (ic,k) tap):
// cols[(ic·kprod+ki)·n·pp + n·p] = xg[(n·icg+ic)·inNumel + tap(ki,p)].
// The k tap index ki runs row-major over the kernel dims.
func convIm2colGroup[T DType](xg []T, n, icg int, gm *convGeom) []T {
	rank := len(gm.in)
	kprod := product(gm.k)
	pp := product(gm.out)
	inNumel := product(gm.in)
	cols := make([]T, icg*kprod*n*pp)
	for nI := range n {
		for p := range pp {
			oi := convIdx(p, gm.out)
			for icI := range icg {
				base := ((icI*kprod)*n+nI)*pp + p
				ks := make([]int, rank)
				for ki := range kprod {
					inB := true
					off := 0
					mul := 1
					for i := rank - 1; i >= 0; i-- {
						src := oi[i]*gm.s[i] - gm.p[i] + ks[i]*gm.d[i]
						if src < 0 || src >= gm.in[i] {
							inB = false
							break
						}
						off += src * mul
						mul *= gm.in[i]
					}
					if inB {
						cols[base+ki*n*pp] = xg[(nI*icg+icI)*inNumel+off]
					}
					// ks 已走满：递增下一 tap 的行主序核索引。
					for i := rank - 1; i >= 0; i-- {
						ks[i]++
						if ks[i] < gm.k[i] {
							break
						}
						ks[i] = 0
					}
				}
			}
		}
	}
	return cols
}

// convCol2imGroup scatters columns [icg·kprod, n·pp] back to the group input
// layout [n, icg, inSp...] (row-major), summing overlapping taps.
func convCol2imGroup[T DType](gcols []T, n, icg int, gm *convGeom) []T {
	rank := len(gm.in)
	kprod := product(gm.k)
	pp := product(gm.out)
	inNumel := product(gm.in)
	gx := make([]T, n*icg*inNumel)
	for nI := range n {
		for p := range pp {
			oi := convIdx(p, gm.out)
			for icI := range icg {
				base := ((icI*kprod)*n+nI)*pp + p
				ks := make([]int, rank)
				for ki := range kprod {
					inB := true
					off := 0
					mul := 1
					for i := rank - 1; i >= 0; i-- {
						src := oi[i]*gm.s[i] - gm.p[i] + ks[i]*gm.d[i]
						if src < 0 || src >= gm.in[i] {
							inB = false
							break
						}
						off += src * mul
						mul *= gm.in[i]
					}
					if inB {
						gx[(nI*icg+icI)*inNumel+off] = convAddT(gx[(nI*icg+icI)*inNumel+off], gcols[base+ki*n*pp])
					}
					for i := rank - 1; i >= 0; i-- {
						ks[i]++
						if ks[i] < gm.k[i] {
							break
						}
						ks[i] = 0
					}
				}
			}
		}
	}
	return gx
}

// convGroupX extracts the contiguous group slice xg [n, icg, inSp...] from x
// (stride-aware logical reads): every input position of the group's channels.
func convGroupX[T DType](x *Tensor[T], n, icg, inNumel int, gi int, gm *convGeom) []T {
	rank := len(gm.in)
	xg := make([]T, n*icg*inNumel)
	idx := make([]int, rank)
	for nI := range n {
		for icI := range icg {
			ch := gi*icg + icI
			clear(idx)
			for f := range inNumel {
				for i := rank - 1; i >= 0; i-- {
					idx[i] = f % gm.in[i]
					f /= gm.in[i]
				}
				off := x.Impl.Offset + nI*x.Impl.Strides[0] + ch*x.Impl.Strides[1]
				flat := 0
				mul := 1
				for i := rank - 1; i >= 0; i-- {
					off += idx[i] * x.Impl.Strides[2+i]
					flat += idx[i] * mul
					mul *= gm.in[i]
				}
				xg[(nI*icg+icI)*inNumel+flat] = x.Impl.Data[off]
			}
		}
	}
	return xg
}

// ppOf returns the output spatial numel for the geometry.
func ppOf(gm *convGeom) int { return product(gm.out) }

// convND is the shared N-D conv kernel: x [N,inC,sp...], w [outC,inC/groups,k...],
// bias [outC] or nil; single Custom node, forward im2col+matmulND per group,
// backward gw/gx/gb per group. Error texts mirror torch's conv shape checks.
func convND[T DType](name string, x, w, b *Tensor[T], groups int, k, s, p, d []int) (*Tensor[T], error) {
	// 驻留输入守卫（unary/binary/batch_norm 同款）：函数形 conv 内核读
	// 宿主 Data——驻留链走 nn.Conv2d/ConvTranspose2d 模块形（gpu conv
	// hook 接线），红线拒绝静默错值。
	if x.Impl.Dev != nil || w.Impl.Dev != nil {
		return nil, fmt.Errorf("gotorch: resident tensor in CPU %s kernel (no GPU hook; use nn module or materialize first)", name)
	}
	xs := x.Impl.Sizes
	ws := w.Impl.Sizes
	rank := len(k)
	if len(xs) != rank+2 {
		return nil, fmt.Errorf("%w: %s expects input rank %d, got %v", ErrShapeMismatch, name, rank+2, xs)
	}
	if len(ws) != rank+2 {
		return nil, fmt.Errorf("%w: %s expects weight rank %d, got %v", ErrShapeMismatch, name, rank+2, ws)
	}
	if groups <= 0 || ws[0]%groups != 0 {
		return nil, fmt.Errorf("%w: Given groups=%d, expected weight to be divisible by %d at dimension 0, but got weight of size %v instead", ErrShapeMismatch, groups, groups, ws)
	}
	ocg, icg := ws[0]/groups, ws[1]
	inC := icg * groups
	if xs[1] != inC {
		return nil, fmt.Errorf("%w: Given groups=%d, weight of size %v, expected input%v to have %d channels, but got %d channels instead", ErrShapeMismatch, groups, ws, xs, inC, xs[1])
	}
	if b != nil && !shapeEq(b.Impl.Sizes, []int{ws[0]}) {
		return nil, fmt.Errorf("%w: %s bias expects [%d], got %v", ErrShapeMismatch, name, ws[0], b.Impl.Sizes)
	}
	gm := &convGeom{k: k, s: s, p: p, d: d, in: make([]int, rank), out: make([]int, rank)}
	for i := range rank {
		gm.in[i] = xs[2+i]
		gm.out[i] = convOutDim(gm.in[i], k[i], s[i], p[i], d[i])
		if gm.out[i] <= 0 {
			return nil, fmt.Errorf("%w: %s calculated shape %v is too small for input %v", ErrShapeMismatch, name, gm.out, gm.in)
		}
	}
	n, oc := xs[0], ws[0]
	kprod := product(k)
	pp := product(gm.out)
	inNumel := product(gm.in)
	outShape := append([]int{n, oc}, gm.out...)
	inputs := []*Tensor[T]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	// ONNX 导出：几何参数是 Go 值非张量，trace 捕获不到——侧信道随 record
	// 附带（tracing 关闭时 TraceAttrs 只多一次布尔判断，零分配）。
	if tracingMode {
		TraceAttrs("k", append([]int{}, k...), "s", append([]int{}, s...),
			"p", append([]int{}, p...), "d", append([]int{}, d...), "group", int64(groups))
	}
	// jvp：conv 对 x/w 双线性、bias 常数——切线 = conv(tx, w, nil-b) +
	// conv(x, tw, nil-b) + bias 切线广播（torch.func.jvp 探针：
	// x/w/bias 三向、groups 变体一致；同几何重放，规则层经 jvpRuleFloor 抑制）。
	jvp := func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
		return jvpConvTangent(tans, o,
			func(tx *Tensor[T]) (*Tensor[T], error) { return convND(name, tx, w, nil, groups, k, s, p, d) },
			func(tw *Tensor[T]) (*Tensor[T], error) { return convND(name, x, tw, nil, groups, k, s, p, d) })
	}
	return record(name, inputs,
		func() (*Tensor[T], error) {
			wd := w.Contiguous().Data()
			half := isHalfT[T]()
			var bd []T
			if b != nil {
				bd = b.Contiguous().Data()
			}
			full := make([]T, n*oc*pp)
			for gi := range groups {
				xg := convGroupX(x, n, icg, inNumel, gi, gm)
				wm, err := tensorFrom(wd[(ocg*gi)*icg*kprod:(ocg*gi+ocg)*icg*kprod], []int{ocg, icg * kprod})
				if err != nil {
					return nil, err
				}
				colsT, err := tensorFrom(convIm2colGroup(xg, n, icg, gm), []int{icg * kprod, n * pp})
				if err != nil {
					return nil, err
				}
				if half {
					// torch conv half 前向：f32 GEMM + f32 bias 后单次编码
					//（2.4.0 探针 0/72；先编码再 half 加 bias 39/72）。
					mmf, err := matmulND(decodeF32Tensor(wm), decodeF32Tensor(colsT))
					if err != nil {
						return nil, err
					}
					md := mmf.Impl.Data
					for o := range ocg {
						src := md[o*n*pp : (o+1)*n*pp]
						var bv float32
						if bd != nil {
							bv = float32(asFloat64(bd[ocg*gi+o]))
						}
						for nI := range n {
							dst := full[(nI*oc+ocg*gi+o)*pp : (nI*oc+ocg*gi+o+1)*pp]
							for i, v := range src[nI*pp : (nI+1)*pp] {
								if bd != nil {
									v += bv
								}
								dst[i] = fromFloat64[T](float64(v))
							}
						}
					}
					continue
				}
				mm, err := matmulND(wm, colsT)
				if err != nil {
					return nil, err
				}
				md := mm.Data()
				for o := range ocg {
					src := md[o*n*pp : (o+1)*n*pp]
					for nI := range n {
						copy(full[(nI*oc+ocg*gi+o)*pp:(nI*oc+ocg*gi+o+1)*pp], src[nI*pp:(nI+1)*pp])
					}
				}
			}
			if b != nil && !half {
				for nI := range n {
					for ocI := range oc {
						dst := full[(nI*oc+ocI)*pp : (nI*oc+ocI+1)*pp]
						for i := range dst {
							dst[i] = convAddT(dst[i], bd[ocI])
						}
					}
				}
			}
			return tensorFrom(full, outShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gd := g.ContiguousInto().Impl.Data
			wd := w.Contiguous().Data()
			gw := make([]T, w.Impl.Numel)
			gx := make([]T, x.Impl.Numel)
			for gi := range groups {
				xg := convGroupX(x, n, icg, inNumel, gi, gm)
				gg := make([]T, n*ocg*pp)
				for nI := range n {
					for o := range ocg {
						src := gd[(nI*oc+ocg*gi+o)*pp : (nI*oc+ocg*gi+o+1)*pp]
						copy(gg[(nI*ocg+o)*pp:(nI*ocg+o+1)*pp], src)
					}
				}
				ggT, err := tensorFrom(gg, []int{ocg, n * pp})
				if err != nil {
					return nil, err
				}
				colsT, err := tensorFrom(convIm2colGroup(xg, n, icg, gm), []int{icg * kprod, n * pp})
				if err != nil {
					return nil, err
				}
				// gw group = gg [ocg, n·pp] @ colsᵀ [n·pp, icg·kprod]
				gwg, err := matmulND(ggT, transposed(colsT))
				if err != nil {
					return nil, err
				}
				copy(gw[(ocg*gi)*icg*kprod:(ocg*gi+ocg)*icg*kprod], gwg.Data())
				// gx group = col2im(wmᵀ @ gg)
				wg := make([]T, ocg*icg*kprod)
				copy(wg, wd[(ocg*gi)*icg*kprod:(ocg*gi+ocg)*icg*kprod])
				wm, err := tensorFrom(wg, []int{ocg, icg * kprod})
				if err != nil {
					return nil, err
				}
				gcols, err := matmulND(transposed(wm), ggT)
				if err != nil {
					return nil, err
				}
				gxg := convCol2imGroup(gcols.Data(), n, icg, gm)
				for nI := range n {
					for icI := range icg {
						ch := gi*icg + icI
						dst := gx[(nI*inC+ch)*inNumel : (nI*inC+ch+1)*inNumel]
						src := gxg[(nI*icg+icI)*inNumel : (nI*icg+icI+1)*inNumel]
						for i := range src {
							dst[i] = convAddT(dst[i], src[i])
						}
					}
				}
			}
			gwt, err := tensorFrom(gw, ws)
			if err != nil {
				return nil, err
			}
			gxt, err := tensorFrom(gx, xs)
			if err != nil {
				return nil, err
			}
			if b == nil {
				return []*Tensor[T]{gxt, gwt, nil}, nil
			}
			if isHalfT[T]() {
				// half：gb 沿 torch 半精度 sum 语义 f32 顺序累计后单次编码
				//（探针 f32 累计 0/4 位差，T 域链 2/4）。
				gb32 := make([]float32, oc)
				for nI := range n {
					for ocI := range oc {
						base := (nI*oc + ocI) * pp
						for i := range pp {
							gb32[ocI] += float32(asFloat64(gd[base+i]))
						}
					}
				}
				gb := make([]T, oc)
				halfEncodeFrom(gb, gb32)
				gbt, err := tensorFrom(gb, []int{oc})
				return []*Tensor[T]{gxt, gwt, gbt}, err
			}
			gb := make([]T, oc)
			for nI := range n {
				for ocI := range oc {
					base := (nI*oc + ocI) * pp
					for i := range pp {
						gb[ocI] = convAddT(gb[ocI], gd[base+i])
					}
				}
			}
			gbt, err := tensorFrom(gb, []int{oc})
			return []*Tensor[T]{gxt, gwt, gbt}, err
		}, jvp)
}

// Conv1d computes the 1-D cross-correlation on x [N,C,L] with weight
// [outC,inC/groups,k] and optional bias [outC] (aten::conv1d). 布局与数值
// 沿 nn.Conv1d 内核（[1,k] 权重视图复用 2-D 通路），图共享：x/w/b 各自进图。
func Conv1d[T DType](x, w, b *Tensor[T], stride, padding, dilation, groups int) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: conv1d expects [N,C,L], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if len(w.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: conv1d expects weight rank 3, got %v", ErrShapeMismatch, w.Impl.Sizes)
	}
	// torch conv1d 把 stride/pad/dilation 只作用于长度维（高度维 1/0/1），
	// 沿 nn.Conv1d 的 [1,k] 权重视图约定。
	geom := [][]int{{1, stride}, {0, padding}, {1, dilation}}
	s, p, d := geom[0], geom[1], geom[2]
	oc, icg, kw := w.Impl.Sizes[0], w.Impl.Sizes[1], w.Impl.Sizes[2]
	// 权重视图 [oc,icg,1,k] 作为 Reshape 图节点，梯度 reshape 回 [oc,icg,k]。
	w4, err := w.Reshape(oc, icg, 1, kw)
	if err != nil {
		return nil, err
	}
	x4, err := x.Unsqueeze(2)
	if err != nil {
		return nil, err
	}
	out, err := convND("conv1d", x4, w4, b, groups, []int{1, kw}, s, p, d)
	if err != nil {
		return nil, err
	}
	return out.Squeeze(2)
}

// Conv1d is the method form of Conv1d.
func (x *Tensor[T]) Conv1d(w, b *Tensor[T], stride, padding, dilation, groups int) (*Tensor[T], error) {
	return Conv1d(x, w, b, stride, padding, dilation, groups)
}

// Conv2d computes the 2-D cross-correlation on x [N,C,H,W] with weight
// [outC,inC/groups,kH,kW] (aten::conv2d). strides/paddings/dilations 接受
// torch int-or-tuple：长度 1 复制，长度 2 逐维。
func Conv2d[T DType](x, w, b *Tensor[T], strides, paddings, dilations []int, groups int) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 4 || len(w.Impl.Sizes) != 4 {
		return nil, fmt.Errorf("%w: conv2d expects 4-D input and weight, got %v and %v", ErrShapeMismatch, x.Impl.Sizes, w.Impl.Sizes)
	}
	s, err := convNormalize("conv2d", "stride", strides, 2)
	if err != nil {
		return nil, err
	}
	p, err := convNormalize("conv2d", "padding", paddings, 2)
	if err != nil {
		return nil, err
	}
	d, err := convNormalize("conv2d", "dilation", dilations, 2)
	if err != nil {
		return nil, err
	}
	k := w.Impl.Sizes[2:]
	return convND("conv2d", x, w, b, groups, append([]int{}, k...), s, p, d)
}

// Conv2d is the method form of Conv2d.
func (x *Tensor[T]) Conv2d(w, b *Tensor[T], strides, paddings, dilations []int, groups int) (*Tensor[T], error) {
	return Conv2d(x, w, b, strides, paddings, dilations, groups)
}

// Conv3d computes the 3-D cross-correlation on x [N,C,D,H,W] with weight
// [outC,inC/groups,kD,kH,kW] (aten::conv3d).
func Conv3d[T DType](x, w, b *Tensor[T], strides, paddings, dilations []int, groups int) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 5 || len(w.Impl.Sizes) != 5 {
		return nil, fmt.Errorf("%w: conv3d expects 5-D input and weight, got %v and %v", ErrShapeMismatch, x.Impl.Sizes, w.Impl.Sizes)
	}
	s, err := convNormalize("conv3d", "stride", strides, 3)
	if err != nil {
		return nil, err
	}
	p, err := convNormalize("conv3d", "padding", paddings, 3)
	if err != nil {
		return nil, err
	}
	d, err := convNormalize("conv3d", "dilation", dilations, 3)
	if err != nil {
		return nil, err
	}
	k := w.Impl.Sizes[2:]
	return convND("conv3d", x, w, b, groups, append([]int{}, k...), s, p, d)
}

// Conv3d is the method form of Conv3d.
func (x *Tensor[T]) Conv3d(w, b *Tensor[T], strides, paddings, dilations []int, groups int) (*Tensor[T], error) {
	return Conv3d(x, w, b, strides, paddings, dilations, groups)
}

// ConvTranspose1d computes the transposed 1-D convolution (aten::
// conv_transpose1d, F.conv_transpose1d): out[n,oc,y] = Σ_{ic,tap}
// x[n,ic,i]·W[ic,oc,tap] where i·s−p+tap·d = y, groups>1 slices channels per
// group, and the output length is (L−1)·s − 2p + d·(k−1) + outputPadding + 1.
// One record node carries all three gradients (analytic col2im-style
// scatter / gather, pinned against torch 2.12.1). Weight follows the torch
// transposed-conv layout [inC, outC/groups, k].
func ConvTranspose1d[T DType](x, w, b *Tensor[T], stride, padding, dilation, outputPadding, groups int) (*Tensor[T], error) {
	xs, ws := x.Impl.Sizes, w.Impl.Sizes
	if len(xs) != 3 || len(ws) != 3 {
		return nil, fmt.Errorf("%w: conv_transpose1d expects 3-D input and weight, got %v and %v", ErrShapeMismatch, xs, ws)
	}
	if groups <= 0 || ws[0]%groups != 0 {
		return nil, fmt.Errorf("%w: Given groups=%d, expected weight to be divisible by %d at dimension 0, but got weight of size %v instead", ErrShapeMismatch, groups, groups, ws)
	}
	icg, ocg := ws[0]/groups, ws[1]
	inC := icg * groups
	if xs[1] != inC {
		return nil, fmt.Errorf("%w: Given groups=%d, weight of size %v, expected input%v to have %d channels, but got %d channels instead", ErrShapeMismatch, groups, ws, xs, inC, xs[1])
	}
	if stride < 1 || dilation < 1 || padding < 0 || outputPadding < 0 {
		return nil, fmt.Errorf("%w: conv_transpose1d stride %d padding %d dilation %d outputPadding %d", ErrShapeMismatch, stride, padding, dilation, outputPadding)
	}
	if b != nil && !shapeEq(b.Impl.Sizes, []int{ws[1] * groups}) {
		return nil, fmt.Errorf("%w: conv_transpose1d bias expects [%d], got %v", ErrShapeMismatch, ws[1]*groups, b.Impl.Sizes)
	}
	n, l := xs[0], xs[2]
	k := ws[2]
	oL := (l-1)*stride - 2*padding + dilation*(k-1) + outputPadding + 1
	if oL <= 0 {
		return nil, fmt.Errorf("%w: conv_transpose1d output size %d too small (input %v weight %v)", ErrShapeMismatch, oL, xs, ws)
	}
	xc := x.ContiguousInto().Impl.Data
	wc := w.ContiguousInto().Impl.Data
	var bc []T
	if b != nil {
		bc = b.ContiguousInto().Impl.Data
	}
	inL := l
	outL := oL
	g := groups
	inputs := []*Tensor[T]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	TraceAttrs("k", []int{k}, "s", []int{stride}, "p", []int{padding},
		"d", []int{dilation}, "group", int64(groups), "op", []int{outputPadding})
	// jvp：转置卷积对 x/w 双线性、bias 常数——切线 = 同几何重放 + bias 广播
	// （探针 conv_jvp*.py convt1d_*）。
	jvp := func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
		return jvpConvTangent(tans, o,
			func(tx *Tensor[T]) (*Tensor[T], error) {
				return ConvTranspose1d(tx, w, nil, stride, padding, dilation, outputPadding, groups)
			},
			func(tw *Tensor[T]) (*Tensor[T], error) {
				return ConvTranspose1d(x, tw, nil, stride, padding, dilation, outputPadding, groups)
			})
	}
	return record("ConvTranspose1d", inputs,
		func() (*Tensor[T], error) {
			data := make([]T, n*g*ocg*outL)
			add := arith[T]().add
			for ni := range n {
				for gi := range g {
					for i := range inL {
						for ic := range icg {
							xv := xc[(ni*inC+gi*icg+ic)*inL+i]
							for tap := range k {
								y := i*stride - padding + tap*dilation
								if y < 0 || y >= outL {
									continue
								}
								for oc := range ocg {
									off := (ni*g*ocg+gi*ocg+oc)*outL + y
									data[off] = add(data[off], scaleFloat(xv, asFloat64(wc[((gi*icg+ic)*ocg+oc)*k+tap])))
								}
							}
						}
					}
				}
			}
			if bc != nil {
				for ni := range n {
					for oc := range g * ocg {
						for y := range outL {
							off := (ni*g*ocg+oc)*outL + y
							data[off] = add(data[off], bc[oc])
						}
					}
				}
			}
			return tensorFrom(data, []int{n, g * ocg, outL})
		},
		func(gd, _ *Tensor[T]) ([]*Tensor[T], error) {
			gdC := gd.ContiguousInto().Impl.Data
			gx := make([]T, len(xc))
			gw := make([]T, len(wc))
			var gb []T
			if bc != nil {
				gb = make([]T, len(bc))
			}
			add := arith[T]().add
			for ni := range n {
				for gi := range g {
					for i := range inL {
						for tap := range k {
							y := i*stride - padding + tap*dilation
							if y < 0 || y >= outL {
								continue
							}
							for oc := range ocg {
								gv := gdC[(ni*g*ocg+gi*ocg+oc)*outL+y]
								for ic := range icg {
									gx[(ni*inC+gi*icg+ic)*inL+i] = add(gx[(ni*inC+gi*icg+ic)*inL+i],
										scaleFloat(gv, asFloat64(wc[((gi*icg+ic)*ocg+oc)*k+tap])))
									gw[((gi*icg+ic)*ocg+oc)*k+tap] = add(gw[((gi*icg+ic)*ocg+oc)*k+tap],
										scaleFloat(gv, asFloat64(xc[(ni*inC+gi*icg+ic)*inL+i])))
								}
							}
						}
					}
				}
				if gb != nil {
					for oc := range g * ocg {
						for y := range outL {
							gb[oc] = add(gb[oc], gdC[(ni*g*ocg+oc)*outL+y])
						}
					}
				}
			}
			gxt, err := tensorFrom(gx, xs)
			if err != nil {
				return nil, err
			}
			gwt, err := tensorFrom(gw, ws)
			if err != nil {
				return nil, err
			}
			gouts := []*Tensor[T]{gxt, gwt}
			if gb != nil {
				gbt, err := tensorFrom(gb, []int{g * ocg})
				if err != nil {
					return nil, err
				}
				gouts = append(gouts, gbt)
			}
			return gouts, nil
		}, jvp)
}

// ConvTranspose1d is the method form of ConvTranspose1d (receiver input x).
func (x *Tensor[T]) ConvTranspose1d(w, b *Tensor[T], stride, padding, dilation, outputPadding, groups int) (*Tensor[T], error) {
	return ConvTranspose1d(x, w, b, stride, padding, dilation, outputPadding, groups)
}

// Convolution dispatches torch's conv integrator by dim: 1 → Conv1d,
// 2 → Conv2d, 3 → Conv3d (aten::convolution). transposed=true 本壳不支持
// （明确报错——transposed conv 走 nn.ConvTranspose*）；outputPadding 仅
// transposed 语义有效，此处接受并校验为空/全 0；benchmark/deterministic/
// cudnnEnabled 接受并忽略（CUDA 后端开关，纯 Go 实现无意义）。
func Convolution[T DType](dim int, x, w, b *Tensor[T], strides, paddings, dilations []int, transposed bool, outputPadding []int, groups int, benchmark, deterministic, cudnnEnabled bool) (*Tensor[T], error) {
	_ = benchmark
	_ = deterministic
	_ = cudnnEnabled
	if transposed {
		return nil, fmt.Errorf("%w: convolution with transposed=true is not supported by this shell; use nn.ConvTranspose*", ErrShapeMismatch)
	}
	for _, op := range outputPadding {
		if op != 0 {
			return nil, fmt.Errorf("%w: convolution outputPadding %v only applies to transposed convolutions", ErrShapeMismatch, outputPadding)
		}
	}
	switch dim {
	case 1:
		if len(strides) == 1 && len(paddings) == 1 && len(dilations) == 1 {
			return Conv1d(x, w, b, strides[0], paddings[0], dilations[0], groups)
		}
		return nil, fmt.Errorf("%w: convolution dim=1 expects scalar stride/padding/dilation, got %v/%v/%v", ErrShapeMismatch, strides, paddings, dilations)
	case 2:
		return Conv2d(x, w, b, strides, paddings, dilations, groups)
	case 3:
		return Conv3d(x, w, b, strides, paddings, dilations, groups)
	default:
		return nil, fmt.Errorf("%w: convolution dim must be 1/2/3, got %d", ErrShapeMismatch, dim)
	}
}

// ConvTBC computes the time-major convolution over x [T,B,C] with weight
// [k,inC,outC] and optional bias [outC] (aten::conv_tbc, fairseq 布局)。
// 探针钉：== Conv1d 于 x.permute(1,2,0)、w.permute(2,1,0)（padding 直传）后
// permute(2,0,1) 转回 time-major。groups=1。
func ConvTBC[T DType](x, w, b *Tensor[T], padding int) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: conv_tbc expects input [T,B,C], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if len(w.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: conv_tbc expects weight [k,inC,outC], got %v", ErrShapeMismatch, w.Impl.Sizes)
	}
	xc, err := x.Permute(1, 2, 0) // [B,C,T]
	if err != nil {
		return nil, err
	}
	wc, err := w.Permute(2, 1, 0) // [outC,inC,k]
	if err != nil {
		return nil, err
	}
	out, err := Conv1d(xc, wc, b, 1, padding, 1, 1)
	if err != nil {
		return nil, err
	}
	// 最终 [T',B,outC] 布局用融合 Custom 节点物化（Contiguous 物化 + backward
	// 返回连续梯度）：裸 permute 视图会让上游 Squeeze backward 在非连续梯度上
	// 走 g.View 报 ErrViewIncompatible（view.go 既有约束，本 lane 不改）。
	perm := []int{2, 0, 1}
	inv := []int{1, 2, 0}
	// jvp：节点对 out 线性（permute+contiguous 物化），切线 = 同物化作用于
	// 切线（探针钉：conv_tbc jvp 与 torch 对拍）。ConvDepthwise3d 是 Conv3d
	// 薄壳，切线经 Conv3d 规则免费。
	return record("conv_tbc", []*Tensor[T]{out},
		func() (*Tensor[T], error) {
			return permuteView(out, perm).Contiguous(), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{permuteView(g, inv).Contiguous()}, nil
		},
		func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return permuteView(tans[0], perm).Contiguous(), nil
		})
}

// ConvTBC is the method form of ConvTBC.
func (x *Tensor[T]) ConvTBC(w, b *Tensor[T], padding int) (*Tensor[T], error) {
	return ConvTBC(x, w, b, padding)
}

// ConvDepthwise3d computes the depthwise 3-D convolution (aten::
// _conv_depthwise3d): groups=inC 语义，weight [C,1,kD,kH,kW]。薄壳校验
// groups==inC 后转发 Conv3d 内核（内核已支持 groups>1）。
func ConvDepthwise3d[T DType](x, w, b *Tensor[T], strides, paddings, dilations []int) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 5 {
		return nil, fmt.Errorf("%w: _conv_depthwise3d expects input rank 5, got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	inC := x.Impl.Sizes[1]
	if len(w.Impl.Sizes) != 5 || w.Impl.Sizes[0] != inC || w.Impl.Sizes[1] != 1 {
		return nil, fmt.Errorf("%w: _conv_depthwise3d weight must be [%d,1,kD,kH,kW], got %v", ErrShapeMismatch, inC, w.Impl.Sizes)
	}
	return Conv3d(x, w, b, strides, paddings, dilations, inC)
}

// ConvDepthwise3d is the method form of ConvDepthwise3d.
func (x *Tensor[T]) ConvDepthwise3d(w, b *Tensor[T], strides, paddings, dilations []int) (*Tensor[T], error) {
	return ConvDepthwise3d(x, w, b, strides, paddings, dilations)
}

// ConvTranspose2d computes the strided transposed 2-D convolution
// (aten::conv_transpose2d / slow_conv_transpose2d, F.conv_transpose2d):
// out[n,oc,y,x] = Σ_{ic,kh,kw} x[n,ic,i,j]·W[ic,oc,kh,kw] where
// i·sH−pH+kh·dH=y, j·sW−pW+kw·dW=x; 尺寸公式 (H−1)·s − 2p + d·(k−1) +
// outputPadding + 1；groups>1 沿通道分组建组产出。函数态内核（ConvTranspose1d
// 先例：显式 gather 循环，nn 模块态持随机初始化权重、out= 语义需要
// 显式权重入参）。Backward 三向（gather 转置，output_padding 边带不进 tap）。
func ConvTranspose2d[T DType](x, w, b *Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*Tensor[T], error) {
	// 驻留输入守卫（convND 同款）：函数形转置 conv 内核读宿主 Data。
	if x.Impl.Dev != nil || w.Impl.Dev != nil {
		return nil, fmt.Errorf("gotorch: resident tensor in CPU conv_transpose2d kernel (no GPU hook; use nn module or materialize first)")
	}
	xs, ws := x.Impl.Sizes, w.Impl.Sizes
	if len(xs) != 4 || len(ws) != 4 {
		return nil, fmt.Errorf("%w: conv_transpose2d expects 4-D input and weight, got %v and %v", ErrShapeMismatch, xs, ws)
	}
	if groups <= 0 || ws[0]%groups != 0 {
		return nil, fmt.Errorf("%w: Given groups=%d, expected weight to be divisible by %d at dimension 0, but got weight of size %v instead", ErrShapeMismatch, groups, groups, ws)
	}
	icg, ocg := ws[0]/groups, ws[1]
	inC := icg * groups
	if xs[1] != inC {
		return nil, fmt.Errorf("%w: Given groups=%d, weight of size %v, expected input%v to have %d channels, but got %d channels instead", ErrShapeMismatch, groups, ws, xs, inC, xs[1])
	}
	if len(strides) != 2 || len(paddings) != 2 || len(outputPaddings) != 2 || len(dilations) != 2 {
		return nil, fmt.Errorf("%w: conv_transpose2d stride/padding/output_padding/dilation must each have 2 entries", ErrShapeMismatch)
	}
	sH, sW := strides[0], strides[1]
	pH, pW := paddings[0], paddings[1]
	opH, opW := outputPaddings[0], outputPaddings[1]
	dH, dW := dilations[0], dilations[1]
	if sH < 1 || sW < 1 || dH < 1 || dW < 1 || pH < 0 || pW < 0 || opH < 0 || opW < 0 {
		return nil, fmt.Errorf("%w: conv_transpose2d stride %v padding %v output_padding %v dilation %v", ErrShapeMismatch, strides, paddings, outputPaddings, dilations)
	}
	if b != nil && !shapeEq(b.Impl.Sizes, []int{ws[1] * groups}) {
		return nil, fmt.Errorf("%w: conv_transpose2d bias expects [%d], got %v", ErrShapeMismatch, ws[1]*groups, b.Impl.Sizes)
	}
	kH, kW := ws[2], ws[3]
	n, inH, inW := xs[0], xs[2], xs[3]
	oH := (inH-1)*sH - 2*pH + dH*(kH-1) + opH + 1
	oW := (inW-1)*sW - 2*pW + dW*(kW-1) + opW + 1
	if oH <= 0 || oW <= 0 {
		return nil, fmt.Errorf("%w: conv_transpose2d output size %dx%d too small (input %v weight %v)", ErrShapeMismatch, oH, oW, xs, ws)
	}
	xc := x.ContiguousInto().Impl.Data
	wc := w.ContiguousInto().Impl.Data
	var bc []T
	if b != nil {
		bc = b.ContiguousInto().Impl.Data
	}
	inputs := []*Tensor[T]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	TraceAttrs("k", append([]int{}, ws[2:]...), "s", append([]int{}, strides...),
		"p", append([]int{}, paddings...), "d", append([]int{}, dilations...),
		"group", int64(groups), "op", append([]int{}, outputPaddings...))
	// jvp：同几何重放 + bias 广播（探针 conv_jvp*.py convt2d_*）。
	jvp := func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
		return jvpConvTangent(tans, o,
			func(tx *Tensor[T]) (*Tensor[T], error) {
				return ConvTranspose2d(tx, w, nil, strides, paddings, outputPaddings, dilations, groups)
			},
			func(tw *Tensor[T]) (*Tensor[T], error) {
				return ConvTranspose2d(x, tw, nil, strides, paddings, outputPaddings, dilations, groups)
			})
	}
	return record("ConvTranspose2d", inputs,
		func() (*Tensor[T], error) {
			data := make([]T, n*groups*ocg*oH*oW)
			add, mul := arith[T]().add, arith[T]().mul
			for ni := range n {
				for gi := range groups {
					for i := range inH {
						for j := range inW {
							for ic := range icg {
								xv := xc[(ni*inC+gi*icg+ic)*inH*inW+i*inW+j]
								wBase := ((gi*icg + ic) * ocg) * kH * kW
								for kh := range kH {
									y := i*sH - pH + kh*dH
									if y < 0 || y >= oH {
										continue
									}
									for kw := range kW {
										xo := j*sW - pW + kw*dW
										if xo < 0 || xo >= oW {
											continue
										}
										wRow := wBase + kh*kW + kw
										dBase := (ni*groups*ocg+gi*ocg)*oH*oW + y*oW + xo
										for oc := range ocg {
											data[dBase+oc*oH*oW] = add(data[dBase+oc*oH*oW], mul(xv, wc[wRow+oc*kH*kW]))
										}
									}
								}
							}
						}
					}
				}
			}
			if bc != nil {
				for ni := range n {
					for oc := range groups * ocg {
						base := (ni*groups*ocg + oc) * oH * oW
						for k := range oH * oW {
							data[base+k] = add(data[base+k], bc[oc])
						}
					}
				}
			}
			return tensorFrom(data, []int{n, groups * ocg, oH, oW})
		},
		func(gd, _ *Tensor[T]) ([]*Tensor[T], error) {
			gdC := gd.ContiguousInto().Impl.Data
			gx := make([]T, len(xc))
			gw := make([]T, len(wc))
			var gb []T
			if bc != nil {
				gb = make([]T, len(bc))
			}
			add, mul := arith[T]().add, arith[T]().mul
			for ni := range n {
				for gi := range groups {
					for i := range inH {
						for j := range inW {
							for ic := range icg {
								xIdx := (ni*inC+gi*icg+ic)*inH*inW + i*inW + j
								wBase := ((gi*icg + ic) * ocg) * kH * kW
								for kh := range kH {
									y := i*sH - pH + kh*dH
									if y < 0 || y >= oH {
										continue
									}
									for kw := range kW {
										xo := j*sW - pW + kw*dW
										if xo < 0 || xo >= oW {
											continue
										}
										wRow := wBase + kh*kW + kw
										gBase := (ni*groups*ocg+gi*ocg)*oH*oW + y*oW + xo
										for oc := range ocg {
											gv := gdC[gBase+oc*oH*oW]
											wv := wc[wRow+oc*kH*kW]
											gx[xIdx] = add(gx[xIdx], mul(gv, wv))
											gw[wRow+oc*kH*kW] = add(gw[wRow+oc*kH*kW], mul(gv, xc[xIdx]))
										}
									}
								}
							}
						}
					}
					if gb != nil {
						for oc := range ocg {
							off := (ni*groups*ocg + gi*ocg + oc) * oH * oW
							for k := range oH * oW {
								gb[gi*ocg+oc] = add(gb[gi*ocg+oc], gdC[off+k])
							}
						}
					}
				}
			}
			gxt, err := tensorFrom(gx, xs)
			if err != nil {
				return nil, err
			}
			gwt, err := tensorFrom(gw, ws)
			if err != nil {
				return nil, err
			}
			gouts := []*Tensor[T]{gxt, gwt}
			if gb != nil {
				gbt, err := tensorFrom(gb, []int{groups * ocg})
				if err != nil {
					return nil, err
				}
				gouts = append(gouts, gbt)
			}
			return gouts, nil
		}, jvp)
}

// ConvTranspose2d is the method form of ConvTranspose2d.
func (x *Tensor[T]) ConvTranspose2d(w, b *Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*Tensor[T], error) {
	return ConvTranspose2d(x, w, b, strides, paddings, outputPaddings, dilations, groups)
}

// ConvTranspose3d computes the strided transposed 3-D convolution
// (aten::conv_transpose3d / slow_conv_transpose3d, F.conv_transpose3d):
// ConvTranspose2d generalized to (D,H,W) with groups support（ConvTranspose1d
// 先例 + ConvTranspose3d 模块态尺寸公式）.
func ConvTranspose3d[T DType](x, w, b *Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*Tensor[T], error) {
	xs, ws := x.Impl.Sizes, w.Impl.Sizes
	if len(xs) != 5 || len(ws) != 5 {
		return nil, fmt.Errorf("%w: conv_transpose3d expects 5-D input and weight, got %v and %v", ErrShapeMismatch, xs, ws)
	}
	if groups <= 0 || ws[0]%groups != 0 {
		return nil, fmt.Errorf("%w: Given groups=%d, expected weight to be divisible by %d at dimension 0, but got weight of size %v instead", ErrShapeMismatch, groups, groups, ws)
	}
	icg, ocg := ws[0]/groups, ws[1]
	inC := icg * groups
	if xs[1] != inC {
		return nil, fmt.Errorf("%w: Given groups=%d, weight of size %v, expected input%v to have %d channels, but got %d channels instead", ErrShapeMismatch, groups, ws, xs, inC, xs[1])
	}
	if len(strides) != 3 || len(paddings) != 3 || len(outputPaddings) != 3 || len(dilations) != 3 {
		return nil, fmt.Errorf("%w: conv_transpose3d stride/padding/output_padding/dilation must each have 3 entries", ErrShapeMismatch)
	}
	for i := range 3 {
		if strides[i] < 1 || dilations[i] < 1 || paddings[i] < 0 || outputPaddings[i] < 0 {
			return nil, fmt.Errorf("%w: conv_transpose3d stride %v padding %v output_padding %v dilation %v", ErrShapeMismatch, strides, paddings, outputPaddings, dilations)
		}
	}
	if b != nil && !shapeEq(b.Impl.Sizes, []int{ws[1] * groups}) {
		return nil, fmt.Errorf("%w: conv_transpose3d bias expects [%d], got %v", ErrShapeMismatch, ws[1]*groups, b.Impl.Sizes)
	}
	kD, kH, kW := ws[2], ws[3], ws[4]
	n, inD, inH, inW := xs[0], xs[2], xs[3], xs[4]
	sD, sH, sW := strides[0], strides[1], strides[2]
	pD, pH, pW := paddings[0], paddings[1], paddings[2]
	opD, opH, opW := outputPaddings[0], outputPaddings[1], outputPaddings[2]
	dD, dH, dW := dilations[0], dilations[1], dilations[2]
	oD := (inD-1)*sD - 2*pD + dD*(kD-1) + opD + 1
	oH := (inH-1)*sH - 2*pH + dH*(kH-1) + opH + 1
	oW := (inW-1)*sW - 2*pW + dW*(kW-1) + opW + 1
	if oD <= 0 || oH <= 0 || oW <= 0 {
		return nil, fmt.Errorf("%w: conv_transpose3d output size %dx%dx%d too small (input %v weight %v)", ErrShapeMismatch, oD, oH, oW, xs, ws)
	}
	xc := x.ContiguousInto().Impl.Data
	wc := w.ContiguousInto().Impl.Data
	var bc []T
	if b != nil {
		bc = b.ContiguousInto().Impl.Data
	}
	inputs := []*Tensor[T]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	TraceAttrs("k", append([]int{}, ws[2:]...), "s", append([]int{}, strides...),
		"p", append([]int{}, paddings...), "d", append([]int{}, dilations...),
		"group", int64(groups), "op", append([]int{}, outputPaddings...))
	half := isHalfT[T]()
	// jvp：同几何重放 + bias 广播（探针 conv_jvp*.py convt3d_*）。
	jvp := func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
		return jvpConvTangent(tans, o,
			func(tx *Tensor[T]) (*Tensor[T], error) {
				return ConvTranspose3d(tx, w, nil, strides, paddings, outputPaddings, dilations, groups)
			},
			func(tw *Tensor[T]) (*Tensor[T], error) {
				return ConvTranspose3d(x, tw, nil, strides, paddings, outputPaddings, dilations, groups)
			})
	}
	return record("ConvTranspose3d", inputs,
		func() (*Tensor[T], error) {
			opp := oD * oH * oW
			data := make([]T, n*groups*ocg*opp)
			var acc []float32
			if half {
				acc = make([]float32, len(data))
			}
			add, mul := arith[T]().add, arith[T]().mul
			for ni := range n {
				for gi := range groups {
					for i := range inD {
						for j := range inH {
							for k := range inW {
								for ic := range icg {
									xv := xc[(ni*inC+gi*icg+ic)*inD*inH*inW+i*inH*inW+j*inW+k]
									wBase := ((gi*icg + ic) * ocg) * kD * kH * kW
									for kd := range kD {
										z := i*sD - pD + kd*dD
										if z < 0 || z >= oD {
											continue
										}
										for kh := range kH {
											y := j*sH - pH + kh*dH
											if y < 0 || y >= oH {
												continue
											}
											for kw := range kW {
												xo := k*sW - pW + kw*dW
												if xo < 0 || xo >= oW {
													continue
												}
												wTap := kd*kH*kW + kh*kW + kw
												dBase := (ni*groups*ocg+gi*ocg)*opp + z*oH*oW + y*oW + xo
												for oc := range ocg {
													if acc != nil {
														acc[dBase+oc*opp] += float32(asFloat64(xv)) * float32(asFloat64(wc[wBase+oc*kD*kH*kW+wTap]))
														continue
													}
													data[dBase+oc*opp] = add(data[dBase+oc*opp], mul(xv, wc[wBase+oc*kD*kH*kW+wTap]))
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
			// bc 可为 nil（无 bias 合法输入）：acc 路径同样要先判空，
			// 否则 nil bias 在 half/bf16 快路径 panic（autocast 冒烟钉出）。
			// 编码不依赖 bias——无 bias 的 half/bf16 前向同样走 halfEncodeFrom
			//（修复：此前无 bias 时 acc 累计被丢弃、输出恒 0，torch 探针
			// convt3d f16 无 bias 非零；有 bias 路径逐位不变）。
			if acc != nil {
				if bc != nil {
					for ni := range n {
						for oc := range groups * ocg {
							bv := float32(asFloat64(bc[oc]))
							base := (ni*groups*ocg + oc) * opp
							for k := range opp {
								acc[base+k] += bv
							}
						}
					}
				}
				halfEncodeFrom(data, acc)
			} else if bc != nil {
				for ni := range n {
					for oc := range groups * ocg {
						base := (ni*groups*ocg + oc) * opp
						for k := range opp {
							data[base+k] = add(data[base+k], bc[oc])
						}
					}
				}
			}
			return tensorFrom(data, []int{n, groups * ocg, oD, oH, oW})
		},
		func(gd, _ *Tensor[T]) ([]*Tensor[T], error) {
			gdC := gd.ContiguousInto().Impl.Data
			gx := make([]T, len(xc))
			gw := make([]T, len(wc))
			var gb []T
			if bc != nil {
				gb = make([]T, len(bc))
			}
			var gw32, gb32, gx32 []float32
			if half {
				gw32 = make([]float32, len(wc))
				gx32 = make([]float32, len(xc))
				if bc != nil {
					gb32 = make([]float32, len(bc))
				}
			}
			add, mul := arith[T]().add, arith[T]().mul
			opp := oD * oH * oW
			for ni := range n {
				for gi := range groups {
					for i := range inD {
						for j := range inH {
							for k := range inW {
								for ic := range icg {
									xIdx := (ni*inC+gi*icg+ic)*inD*inH*inW + i*inH*inW + j*inW + k
									wBase := ((gi*icg + ic) * ocg) * kD * kH * kW
									for kd := range kD {
										z := i*sD - pD + kd*dD
										if z < 0 || z >= oD {
											continue
										}
										for kh := range kH {
											y := j*sH - pH + kh*dH
											if y < 0 || y >= oH {
												continue
											}
											for kw := range kW {
												xo := k*sW - pW + kw*dW
												if xo < 0 || xo >= oW {
													continue
												}
												wTap := kd*kH*kW + kh*kW + kw
												gBase := (ni*groups*ocg+gi*ocg)*opp + z*oH*oW + y*oW + xo
												for oc := range ocg {
													gv := gdC[gBase+oc*opp]
													wv := wc[wBase+oc*kD*kH*kW+wTap]
													if gw32 != nil {
														gx32[xIdx] += float32(asFloat64(gv)) * float32(asFloat64(wv))
														gw32[wBase+oc*kD*kH*kW+wTap] += float32(asFloat64(gv)) * float32(asFloat64(xc[xIdx]))
														continue
													}
													gx[xIdx] = add(gx[xIdx], mul(gv, wv))
													gw[wBase+oc*kD*kH*kW+wTap] = add(gw[wBase+oc*kD*kH*kW+wTap], mul(gv, xc[xIdx]))
												}
											}
										}
									}
								}
							}
						}
					}
					if gb != nil {
						for oc := range ocg {
							off := (ni*groups*ocg + gi*ocg + oc) * opp
							for k := range opp {
								if gb32 != nil {
									gb32[gi*ocg+oc] += float32(asFloat64(gdC[off+k]))
									continue
								}
								gb[gi*ocg+oc] = add(gb[gi*ocg+oc], gdC[off+k])
							}
						}
					}
				}
			}
			if gw32 != nil {
				halfEncodeFrom(gx, gx32)
				halfEncodeFrom(gw, gw32)
				if gb32 != nil {
					halfEncodeFrom(gb, gb32)
				}
			}
			gxt, err := tensorFrom(gx, xs)
			if err != nil {
				return nil, err
			}
			gwt, err := tensorFrom(gw, ws)
			if err != nil {
				return nil, err
			}
			gouts := []*Tensor[T]{gxt, gwt}
			if gb != nil {
				gbt, err := tensorFrom(gb, []int{groups * ocg})
				if err != nil {
					return nil, err
				}
				gouts = append(gouts, gbt)
			}
			return gouts, nil
		}, jvp)
}

// ConvTranspose3d is the method form of ConvTranspose3d.
func (x *Tensor[T]) ConvTranspose3d(w, b *Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*Tensor[T], error) {
	return ConvTranspose3d(x, w, b, strides, paddings, outputPaddings, dilations, groups)
}

// foldGeometry validates the Fold input and returns (block count per
// channel C, kernel product, L, H, W) (torch col2im preconditions: dim 1
// divisible by the kernel product, dim 2 equal to the block count).
func foldGeometry[T DType](input *Tensor[T], outputSize, kernelSize, stride, padding, dilation []int) (cb, kk, l, h, w int, err error) {
	s := input.Impl.Sizes
	if len(s) != 3 {
		return 0, 0, 0, 0, 0, fmt.Errorf("%w: fold expects [N, C×∏k, L], got %v", ErrShapeMismatch, s)
	}
	kh, kw := kernelSize[0], kernelSize[1]
	sh, sw := stride[0], stride[1]
	ph, pw := padding[0], padding[1]
	dh, dw := dilation[0], dilation[1]
	oH := (outputSize[0]+2*ph-dh*(kh-1)-1)/sh + 1
	oW := (outputSize[1]+2*pw-dw*(kw-1)-1)/sw + 1
	if oH <= 0 || oW <= 0 {
		return 0, 0, 0, 0, 0, fmt.Errorf("%w: fold output_size %v too small for kernel %v dilation %v padding %v", ErrShapeMismatch, outputSize, kernelSize, dilation, padding)
	}
	kk = kh * kw
	l = oH * oW
	if s[1]%kk != 0 {
		return 0, 0, 0, 0, 0, fmt.Errorf("%w: fold size of input's dimension 1 (%d) not divisible by kernel product %d", ErrShapeMismatch, s[1], kk)
	}
	if s[2] != l {
		return 0, 0, 0, 0, 0, fmt.Errorf("%w: fold expected size of input's dimension 2 to match sliding blocks %d*%d=%d, got %d", ErrShapeMismatch, oH, oW, l, s[2])
	}
	return s[1] / kk, kk, l, outputSize[0], outputSize[1], nil
}

// Fold scatters [N, C×∏k, L] blocks back to [N,C,H,W] (aten::col2im):
// column (c·kk+t, l) lands at (i·s−p+tap·d) of window l — overlapping
// windows sum, matching torch Fold. Backward collects the same taps (the
// im2col gather), so Fold ↔ Unfold(im2col) round-trips.
func Fold[T DType](input *Tensor[T], outputSize, kernelSize, stride, padding, dilation []int) (*Tensor[T], error) {
	kh, kw := kernelSize[0], kernelSize[1]
	sh, sw := stride[0], stride[1]
	ph, pw := padding[0], padding[1]
	dh, dw := dilation[0], dilation[1]
	_, kk, l, h, w, err := foldGeometry(input, outputSize, kernelSize, stride, padding, dilation)
	if err != nil {
		return nil, err
	}
	s := input.Impl.Sizes
	n, cb := s[0], s[1]/kk
	oh := (h+2*ph-dh*(kh-1)-1)/sh + 1
	ow := (w+2*pw-dw*(kw-1)-1)/sw + 1
	foldFwd := func(x *Tensor[T]) (*Tensor[T], error) {
		id := x.ContiguousInto().Impl.Data
		data := make([]T, n*cb*h*w)
		add := arith[T]().add
		for ni := range n {
			for c := range cb {
				dbase := data[(ni*cb+c)*h*w : (ni*cb+c+1)*h*w]
				for i := range oh {
					for j := range ow {
						li := i*ow + j
						for t := range kk {
							y := i*sh - ph + (t/kw)*dh
							if y < 0 || y >= h {
								continue
							}
							x := j*sw - pw + (t%kw)*dw
							if x < 0 || x >= w {
								continue
							}
							v := id[(ni*cb+c)*kk*l+t*l+li]
							dbase[y*w+x] = add(dbase[y*w+x], v)
						}
					}
				}
			}
		}
		return tensorFrom(data, []int{n, cb, h, w})
	}
	return record("Fold", []*Tensor[T]{input},
		func() (*Tensor[T], error) { return foldFwd(input) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gd := g.ContiguousInto().Impl.Data
			data := make([]T, n*cb*kk*l)
			add := arith[T]().add
			for ni := range n {
				for c := range cb {
					gbase := gd[(ni*cb+c)*h*w : (ni*cb+c+1)*h*w]
					for i := range oh {
						for j := range ow {
							li := i*ow + j
							for t := range kk {
								y := i*sh - ph + (t/kw)*dh
								if y < 0 || y >= h {
									continue
								}
								x := j*sw - pw + (t%kw)*dw
								if x < 0 || x >= w {
									continue
								}
								data[(ni*cb+c)*kk*l+t*l+li] = add(data[(ni*cb+c)*kk*l+t*l+li], gbase[y*w+x])
							}
						}
					}
				}
			}
			gt, terr := tensorFrom(data, []int{n, cb * kk, l})
			return []*Tensor[T]{gt}, terr
		},
		// jvp：同 fold 散射作用于切线（线性索引重排，切线=切线上的同算子）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return foldFwd(tans[0])
		})
}

// Fold is the method form of Fold.
func (input *Tensor[T]) Fold(outputSize, kernelSize, stride, padding, dilation []int) (*Tensor[T], error) {
	return Fold(input, outputSize, kernelSize, stride, padding, dilation)
}

// Col2im is the functional alias of Fold under its aten name (col2im),
// the named counterpart of Im2col.
func Col2im[T DType](input *Tensor[T], outputSize, kernelSize, stride, padding, dilation []int) (*Tensor[T], error) {
	return Fold(input, outputSize, kernelSize, stride, padding, dilation)
}

// Col2im is the method form of Col2im.
func (input *Tensor[T]) Col2im(outputSize, kernelSize, stride, padding, dilation []int) (*Tensor[T], error) {
	return Fold(input, outputSize, kernelSize, stride, padding, dilation)
}

// Im2col is the named 4-D image-to-column gather (aten::im2col layout
// [N, C×∏k, L]): Unfold provides the generic dim-window form; this gives
// the conv-convention layout torch's F.unfold returns.
func Im2col[T DType](input *Tensor[T], kernelSize, stride, padding, dilation []int) (*Tensor[T], error) {
	s := input.Impl.Sizes
	if len(s) != 4 {
		return nil, fmt.Errorf("%w: im2col expects [N,C,H,W], got %v", ErrShapeMismatch, s)
	}
	kh, kw := kernelSize[0], kernelSize[1]
	sh, sw := stride[0], stride[1]
	ph, pw := padding[0], padding[1]
	dh, dw := dilation[0], dilation[1]
	n, c, h, w := s[0], s[1], s[2], s[3]
	oh := (h+2*ph-dh*(kh-1)-1)/sh + 1
	ow := (w+2*pw-dw*(kw-1)-1)/sw + 1
	if oh <= 0 || ow <= 0 {
		return nil, fmt.Errorf("%w: im2col kernel %v dilation %v padding %v too large for %v", ErrShapeMismatch, kernelSize, dilation, padding, s)
	}
	kk := kh * kw
	l := oh * ow
	return record("Im2col", []*Tensor[T]{input},
		func() (*Tensor[T], error) {
			id := input.ContiguousInto().Impl.Data
			data := make([]T, n*c*kk*l)
			for ni := range n {
				for i := range oh {
					for j := range ow {
						li := i*ow + j
						for cI := range c {
							for t := range kk {
								y := i*sh - ph + (t/kw)*dh
								if y < 0 || y >= h {
									continue
								}
								x := j*sw - pw + (t%kw)*dw
								if x < 0 || x >= w {
									continue
								}
								data[(ni*c+cI)*kk*l+t*l+li] = id[(ni*c+cI)*h*w+y*w+x]
							}
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c * kk, l})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gd := g.ContiguousInto().Impl.Data
			data := make([]T, n*c*h*w)
			add := arith[T]().add
			for ni := range n {
				for i := range oh {
					for j := range ow {
						li := i*ow + j
						for cI := range c {
							for t := range kk {
								y := i*sh - ph + (t/kw)*dh
								if y < 0 || y >= h {
									continue
								}
								x := j*sw - pw + (t%kw)*dw
								if x < 0 || x >= w {
									continue
								}
								data[(ni*c+cI)*h*w+y*w+x] = add(data[(ni*c+cI)*h*w+y*w+x], gd[(ni*c+cI)*kk*l+t*l+li])
							}
						}
					}
				}
			}
			gt, terr := tensorFrom(data, []int{n, c, h, w})
			return []*Tensor[T]{gt}, terr
		})
}

// Im2col is the method form of Im2col.
func (input *Tensor[T]) Im2col(kernelSize, stride, padding, dilation []int) (*Tensor[T], error) {
	return Im2col(input, kernelSize, stride, padding, dilation)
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
	if len(x.Impl.Sizes) != 3 || len(w.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: conv1d expects [N,C,L] input and rank-3 weight, got %v and %v", ErrShapeMismatch, x.Impl.Sizes, w.Impl.Sizes)
	}
	switch padding {
	case "valid":
		return Conv1d(x, w, b, stride, 0, dilation, groups)
	case "same":
		if stride != 1 {
			return nil, fmt.Errorf("%w: padding='same' is not supported for strided convolutions", ErrShapeMismatch)
		}
		kw := w.Impl.Sizes[2]
		p0, p1 := convSamePads(kw, dilation)
		w4, err := w.Reshape(w.Impl.Sizes[0], w.Impl.Sizes[1], 1, kw)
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
	if len(x.Impl.Sizes) != 4 || len(w.Impl.Sizes) != 4 {
		return nil, fmt.Errorf("%w: conv2d expects 4-D input and weight, got %v and %v", ErrShapeMismatch, x.Impl.Sizes, w.Impl.Sizes)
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
		k := w.Impl.Sizes[2:]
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
