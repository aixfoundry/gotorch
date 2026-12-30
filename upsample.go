package gotorch

import (
	"fmt"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// UpsampleNearest2d resizes the last two dims of [N,C,H,W] to (oH,oW) by
// nearest-neighbor replication (aten::upsample_nearest2d). The source index
// is floor(dst·in/out); backward scatter-adds each output gradient onto its
// source position.
func UpsampleNearest2d[T DType](x *Tensor[T], oH, oW int) (*Tensor[T], error) {
	if err := checkUpsampleShape(x, oH, oW); err != nil {
		return nil, err
	}
	// 驻留输入守卫（convND/unary 同款）：无设备内核路径的驻留形态拒绝
	//（f32 连续驻留走下方设备内核；其余形态属裸读空 Data，红线：拒绝
	// 静默错值/panic）。
	if x.Impl.Dev != nil {
		if _, ok := any(x).(*Tensor[float32]); !ok || !x.Impl.Contig {
			return nil, fmt.Errorf("gotorch: resident tensor in CPU upsample kernel (no GPU hook)")
		}
	}
	n, c, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3]
	src := append([]int(nil), x.Impl.Sizes...)
	yMap, xMap := nearestMaps(h, oH), nearestMaps(w, oW)
	return record("UpsampleNearest2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			if x.Impl.Dev != nil {
				// 驻留 f32：设备侧 nearest 内核（floor(dst·in/out) 与宿主
				// nearestMaps 逐位一致）——替代 D2H→宿主→H2D round-trip
				//（消 PCIe 往返；捕获窗内 D2H 非法，内核路径可图）。
				if xf, ok := any(x).(*Tensor[float32]); ok && xf.Impl.Contig {
					b, err := igpu.NewBuffer(uint64(n*c*oH*oW) * 4)
					if err != nil {
						return nil, err
					}
					err = igpu.UpsampleNearest2DF32(
						xf.Impl.Dev.Ptr()+igpu.DevicePtr(xf.Impl.Offset*4), b.Ptr(),
						int32(n), int32(c), int32(h), int32(w), int32(oH), int32(oW))
					if err != nil {
						b.Free()
						return nil, err
					}
					ni := &TensorImpl[float32]{Dev: b}
					if err := ni.SetSizesAndStrides([]int{n, c, oH, oW}, nil); err != nil {
						b.Free()
						return nil, err
					}
					return any(&Tensor[float32]{Impl: ni}).(*Tensor[T]), nil
				}
			}
			data := make([]T, n*c*oH*oW)
			sh, sw := x.Impl.Strides[2], x.Impl.Strides[3]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for oh := range oH {
						for ow := range oW {
							data[on] = x.Impl.Data[base+yMap[oh]*sh+xMap[ow]*sw]
							on++
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 驻留 f32：设备侧确定性 gather 内核（每源元素升序累加映射到
			// 它的输出梯度，与宿主 scatter-add 同序可位级一致）——替代
			// D2H→宿主 scatter→H2D round-trip（大特征图上 PCIe+宿主循环
			// 是驻留训练链的吞吐瓶颈）。
			if gf, ok := any(g).(*Tensor[float32]); ok && gf.Impl.Dev != nil && x.Impl.Dev != nil {
				if x32, ok2 := any(x).(*Tensor[float32]); ok2 && len(x32.Impl.Sizes) == 4 && x32.Impl.Contig && gf.Impl.Contig {
					b, err := igpu.NewBuffer(uint64(n*c*h*w) * 4)
					if err != nil {
						return nil, err
					}
					if err := igpu.UpsampleNearest2DBackwardF32(
						gf.Impl.Dev.Ptr()+igpu.DevicePtr(gf.Impl.Offset*4), b.Ptr(),
						int32(n), int32(c), int32(h), int32(w), int32(oH), int32(oW)); err != nil {
						b.Free()
						return nil, err
					}
					ni := &TensorImpl[float32]{Dev: b}
					if err := ni.SetSizesAndStrides([]int{n, c, h, w}, nil); err != nil {
						b.Free()
						return nil, err
					}
					return []*Tensor[T]{any(&Tensor[float32]{Impl: ni}).(*Tensor[T])}, nil
				}
			}
			// 驻留 g：Fetch 回宿主计算（round-trip 反向对称），x 驻留时
			// gx 回传设备——训练链上游 loss 产驻留梯度，不能读宿主数据
			if g.Impl.Dev != nil {
				gf, ok := any(g).(*Tensor[float32])
				if !ok || GPUHook == nil || GPUHook.FetchToHost == nil {
					return nil, fmt.Errorf("gotorch: upsample backward on resident grad needs f32 + FetchToHost hook")
				}
				hg, err := GPUHook.FetchToHost(gf)
				if err != nil {
					return nil, err
				}
				dx32, err := nearestBackwardHost(hg, src, yMap, xMap, oH, oW)
				if err != nil {
					return nil, err
				}
				if x.Impl.Dev == nil {
					return []*Tensor[T]{any(dx32).(*Tensor[T])}, nil
				}
				if GPUHook.ResidentFromHost == nil {
					return nil, fmt.Errorf("gotorch: upsample backward on resident input needs ResidentFromHost hook")
				}
				rf, err := GPUHook.ResidentFromHost(dx32)
				if err != nil {
					return nil, err
				}
				ro, ok2 := any(rf).(*Tensor[T])
				if !ok2 {
					return nil, fmt.Errorf("gotorch: upsample backward round trip is f32-only")
				}
				return []*Tensor[T]{ro}, nil
			}
			dx, err := nearestBackwardHost(g, src, yMap, xMap, oH, oW)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{dx}, nil
		},
		// jvp：线性算子——切线 = 同算子作用于切线（探针钉）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return UpsampleNearest2d(tans[0], oH, oW)
		})
}

// UpsampleNearest2d is the method form of UpsampleNearest2d.
func (x *Tensor[T]) UpsampleNearest2d(oH, oW int) (*Tensor[T], error) {
	return UpsampleNearest2d(x, oH, oW)
}

// nearestBackwardHost 在宿主域 scatter-add 输出梯度到源位置（nearest 映射）；
// 宿主路径与驻留 round-trip 反向共用。
func nearestBackwardHost[T DType](g *Tensor[T], src, yMap, xMap []int, oH, oW int) (*Tensor[T], error) {
	gg := g.ContiguousInto().Impl.Data
	sc := newHalfScatter[T](product(src)) // half: f32 累计单次编码（torch accscalar 域）
	sN, sC, sH, sW := src[0], src[1], src[2], src[3]
	for ni := range sN {
		for ci := range sC {
			for oh := range oH {
				for ow := range oW {
					flat := ((ni*sC+ci)*oH+oh)*oW + ow
					dst := ((ni*sC+ci)*sH+yMap[oh])*sW + xMap[ow]
					sc.add(dst, gg[flat])
				}
			}
		}
	}
	sc.flush()
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: sc.data}}
	_ = out.Impl.SetSizesAndStrides(src, nil)
	return out, nil
}

// bilinearBackwardHost 在宿主域四点权重 scatter-add（转置复用前向权重表）；
// 宿主路径与驻留 round-trip 反向共用。
func bilinearBackwardHost[T DType](g *Tensor[T], src []int, h0, h1 []int, hw0, hw1 []float64, w0, w1 []int, ww0, ww1 []float64, oH, oW int) (*Tensor[T], error) {
	gg := g.ContiguousInto().Impl.Data
	add := arith[T]().add
	data := make([]T, product(src))
	sN, sC, sH, sW := src[0], src[1], src[2], src[3]
	for ni := range sN {
		for ci := range sC {
			for oh := range oH {
				for ow := range oW {
					// four taps with the forward weights (the transpose
					// of a weighted sum reuses the same weight table)
					r0 := gg[((ni*sC+ci)*oH+oh)*oW+ow]
					addTap(data, (ni*sC+ci)*sH*sW+h0[oh]*sW+w0[ow], scaleFloat(r0, hw0[oh]*ww0[ow]), add)
					addTap(data, (ni*sC+ci)*sH*sW+h0[oh]*sW+w1[ow], scaleFloat(r0, hw0[oh]*ww1[ow]), add)
					addTap(data, (ni*sC+ci)*sH*sW+h1[oh]*sW+w0[ow], scaleFloat(r0, hw1[oh]*ww0[ow]), add)
					addTap(data, (ni*sC+ci)*sH*sW+h1[oh]*sW+w1[ow], scaleFloat(r0, hw1[oh]*ww1[ow]), add)
				}
			}
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(src, nil)
	return out, nil
}

// nearestMaps returns src = floor(dst·in/out) for each output position.
func nearestMaps(in, out int) []int {
	m := make([]int, out)
	for d := range out {
		m[d] = d * in / out
	}
	return m
}

// checkUpsampleShape validates [N,C,H,W] and positive output sizes.
func checkUpsampleShape[T DType](x *Tensor[T], oH, oW int) error {
	if len(x.Impl.Sizes) != 4 {
		return fmt.Errorf("%w: upsample expects [N,C,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if oH <= 0 || oW <= 0 {
		return fmt.Errorf("%w: upsample output %dx%d", ErrShapeMismatch, oH, oW)
	}
	return nil
}

// bilinearTable precomputes the upsampling weight tables for one dim with
// alignCorners=false: src=(dst+0.5)·in/out−0.5 clamped to [0, in−1], weights
// on floor(src) and floor(src)+1. Backward reuses the same tables (scaled by
// 1/scale since the forward weights don't sum exactly to 1 under clamping —
// the weights themselves sum to 1, so the adjoint scatter is identical).
func bilinearTable(in, out int) (i0, i1 []int, w0, w1 []float64) {
	scale := float64(in) / float64(out)
	i0 = make([]int, out)
	i1 = make([]int, out)
	w0 = make([]float64, out)
	w1 = make([]float64, out)
	for d := range out {
		s := (float64(d)+0.5)*scale - 0.5
		s = min(max(s, 0), float64(in-1))
		f := int(s)
		i0[d] = f
		i1[d] = min(f+1, in-1)
		w0[d] = 1 - (s - float64(f))
		w1[d] = s - float64(f)
	}
	return i0, i1, w0, w1
}

// cornerTable precomputes the upsampling weight tables for one dim with
// alignCorners=true: src = dst·(in−1)/(out−1) (exact corner identity: the
// first and last output positions read the first and last input positions;
// out=1 maps to src 0). Weights on floor(src) and floor(src)+1.
func cornerTable(in, out int) (i0, i1 []int, w0, w1 []float64) {
	scale := 0.0
	if out > 1 {
		scale = float64(in-1) / float64(out-1)
	}
	i0 = make([]int, out)
	i1 = make([]int, out)
	w0 = make([]float64, out)
	w1 = make([]float64, out)
	for d := range out {
		s := float64(d) * scale
		f := int(s)
		i0[d] = f
		i1[d] = min(f+1, in-1)
		w0[d] = 1 - (s - float64(f))
		w1[d] = s - float64(f)
	}
	return i0, i1, w0, w1
}

// UpsampleBilinear2d resizes the last two dims of [N,C,H,W] to (oH,oW) by
// bilinear interpolation (aten::upsample_bilinear2d). alignCorners=false
// uses the half-pixel mapping src=(dst+0.5)·in/out−0.5 clamped to [0,in−1];
// alignCorners=true uses src=dst·(in−1)/(out−1) so the input corners appear
// exactly at the output corners. The per-dim weight tables are computed once
// and shared by forward and backward; backward scatter-adds with the same
// four-point weights.
func UpsampleBilinear2d[T DType](x *Tensor[T], oH, oW int, alignCorners bool) (*Tensor[T], error) {
	if err := checkUpsampleShape(x, oH, oW); err != nil {
		return nil, err
	}
	table := bilinearTable
	if alignCorners {
		table = cornerTable
	}
	n, c, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3]
	src := append([]int(nil), x.Impl.Sizes...)
	if isHalfT[T]() {
		return upsampleBilinear2dHalf(x, oH, oW, alignCorners)
	}
	h0, h1, hw0, hw1 := table(h, oH)
	w0, w1, ww0, ww1 := table(w, oW)
	return record("UpsampleBilinear2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			if x.Impl.Dev != nil && !isHalfT[T]() {
				// no GPU kernel yet: host round trip（同 nearest2d；小张量，
				// PCIe 代价可忽略）。输出保持驻留。
				if xf, ok := any(x).(*Tensor[float32]); ok && GPUHook != nil &&
					GPUHook.FetchToHost != nil && GPUHook.ResidentFromHost != nil {
					hf, err := GPUHook.FetchToHost(xf)
					if err != nil {
						return nil, err
					}
					up, err := UpsampleBilinear2d(hf, oH, oW, alignCorners)
					if err != nil {
						return nil, err
					}
					rf, err := GPUHook.ResidentFromHost(up)
					if err != nil {
						return nil, err
					}
					ro, ok2 := any(rf).(*Tensor[T])
					if !ok2 {
						return nil, fmt.Errorf("gotorch: upsample round trip is f32-only")
					}
					return ro, nil
				}
			}
			data := make([]T, n*c*oH*oW)
			sh, sw := x.Impl.Strides[2], x.Impl.Strides[3]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for oh := range oH {
						for ow := range oW {
							v := asFloat64(x.Impl.Data[base+h0[oh]*sh+w0[ow]*sw])*hw0[oh]*ww0[ow] +
								asFloat64(x.Impl.Data[base+h0[oh]*sh+w1[ow]*sw])*hw0[oh]*ww1[ow] +
								asFloat64(x.Impl.Data[base+h1[oh]*sh+w0[ow]*sw])*hw1[oh]*ww0[ow] +
								asFloat64(x.Impl.Data[base+h1[oh]*sh+w1[ow]*sw])*hw1[oh]*ww1[ow]
							data[on] = fromFloat64[T](v)
							on++
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 驻留 g：Fetch 回宿主计算（round-trip 反向对称），x 驻留时
			// gx 回传设备（同 nearest2d 约定，见 gpu/dispatch.go 头注释）
			if g.Impl.Dev != nil && !isHalfT[T]() {
				gf, ok := any(g).(*Tensor[float32])
				if !ok || GPUHook == nil || GPUHook.FetchToHost == nil {
					return nil, fmt.Errorf("gotorch: bilinear backward on resident grad needs f32 + FetchToHost hook")
				}
				hg, err := GPUHook.FetchToHost(gf)
				if err != nil {
					return nil, err
				}
				dx32, err := bilinearBackwardHost(hg, src, h0, h1, hw0, hw1, w0, w1, ww0, ww1, oH, oW)
				if err != nil {
					return nil, err
				}
				if x.Impl.Dev == nil {
					return []*Tensor[T]{any(dx32).(*Tensor[T])}, nil
				}
				if GPUHook.ResidentFromHost == nil {
					return nil, fmt.Errorf("gotorch: bilinear backward on resident input needs ResidentFromHost hook")
				}
				rf, err := GPUHook.ResidentFromHost(dx32)
				if err != nil {
					return nil, err
				}
				ro, ok2 := any(rf).(*Tensor[T])
				if !ok2 {
					return nil, fmt.Errorf("gotorch: bilinear round trip is f32-only")
				}
				return []*Tensor[T]{ro}, nil
			}
			dx, err := bilinearBackwardHost(g, src, h0, h1, hw0, hw1, w0, w1, ww0, ww1, oH, oW)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{dx}, nil
		},
		// jvp：线性算子——切线 = 同算子作用于切线（探针钉）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return UpsampleBilinear2d(tans[0], oH, oW, alignCorners)
		})
}

// UpsampleBilinear2d is the method form of UpsampleBilinear2d.
func (x *Tensor[T]) UpsampleBilinear2d(oH, oW int, alignCorners bool) (*Tensor[T], error) {
	return UpsampleBilinear2d(x, oH, oW, alignCorners)
}

// addTap accumulates v at one flat position.
func addTap[T DType](data []T, i int, v T, add func(T, T) T) {
	data[i] = add(data[i], v)
}

// half 上采样公共件（torch CPU half 上采样内核为 f32 域，探针：
// nearest/linear/bilinear/trilinear 的 fwd/gx 与 f32 链逐位一致）。

// upTablesF32 half 分支的 f32 域权重表：src=(dst+0.5)·in/out−0.5（false）或
// dst·(in−1)/(out−1)（true）全程 f32（ATen area_pixel_compute_source_index
// 的 accscalar 形态；f64 表在跨 half 编码边界会差位）。
func upTablesF32(in, out int, alignCorners bool) (i0, i1 []int, w0, w1 []float32) {
	i0 = make([]int, out)
	i1 = make([]int, out)
	w0 = make([]float32, out)
	w1 = make([]float32, out)
	var scale float32
	if alignCorners {
		if out > 1 {
			scale = float32(in-1) / float32(out-1)
		}
		for d := range out {
			s := float32(d) * scale
			f := int(s)
			i0[d] = f
			i1[d] = min(f+1, in-1)
			w0[d] = 1 - (s - float32(f))
			w1[d] = s - float32(f)
		}
		return i0, i1, w0, w1
	}
	scale = float32(in) / float32(out)
	for d := range out {
		s := (float32(d)+0.5)*scale - 0.5
		s = min(max(s, 0), float32(in-1))
		f := int(s)
		i0[d] = f
		i1[d] = min(f+1, in-1)
		w0[d] = 1 - (s - float32(f))
		w1[d] = s - float32(f)
	}
	return i0, i1, w0, w1
}

// halfScatter backward 的 half 分支缓冲：f32 累计单次编码（torch upsample
// backward accscalar_t 域，探针 gx 逐位）；f32/f64 域零变化（T 域逐加）。
type halfScatter[T DType] struct {
	data []T
	acc  []float32
}

func newHalfScatter[T DType](n int) halfScatter[T] {
	s := halfScatter[T]{data: make([]T, n)}
	if isHalfT[T]() {
		s.acc = make([]float32, n)
	}
	return s
}

// add 累计一个 T 贡献：half 域 f32 累计（单次编码收口），f32/f64 域原值逐加。
func (s *halfScatter[T]) add(i int, v T) {
	if s.acc != nil {
		s.acc[i] += float32(AsFloat64(v))
		return
	}
	s.data[i] = arith[T]().add(s.data[i], v)
}

// addF32 累计一个已折叠的 f32 贡献（仅 half 分支调用）。
func (s *halfScatter[T]) addF32(i int, v float32) {
	if s.acc != nil {
		s.acc[i] += v
		return
	}
	s.data[i] = arith[T]().add(s.data[i], fromFloat64[T](float64(v)))
}

// flush 收口：half 域单次 RNE 编码。
func (s *halfScatter[T]) flush() {
	if s.acc != nil {
		halfEncodeFrom(s.data, s.acc)
	}
}

// RepeatInterleave repeats each element of dim repeats times in order
// (aten::repeat_interleave.self_int). Backward scatter-adds the segments back
// onto the source positions.
func RepeatInterleave[T DType](x *Tensor[T], repeats, dim int) (*Tensor[T], error) {
	rank := len(x.Impl.Sizes)
	d := normDim(dim, rank)
	if d < 0 {
		return nil, fmt.Errorf("%w: repeat_interleave dim %d of rank %d", ErrDimInvalid, dim, rank)
	}
	if repeats <= 0 {
		return nil, fmt.Errorf("%w: repeat_interleave repeats %d", ErrShapeMismatch, repeats)
	}
	src := append([]int(nil), x.Impl.Sizes...)
	outSizes := append([]int(nil), x.Impl.Sizes...)
	outSizes[d] = src[d] * repeats
	seg := product(src[d+1:]) // elements after dim d
	inOuter := product(src[:d])
	return record("RepeatInterleave", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			if x.Impl.Dev != nil {
				// host round trip（同 upsample/pad 约定）；输出保持驻留
				if xf, ok := any(x).(*Tensor[float32]); ok && GPUHook != nil &&
					GPUHook.FetchToHost != nil && GPUHook.ResidentFromHost != nil {
					hf, err := GPUHook.FetchToHost(xf)
					if err != nil {
						return nil, err
					}
					up, err := RepeatInterleave[float32](hf, repeats, d)
					if err != nil {
						return nil, err
					}
					rf, err := GPUHook.ResidentFromHost(up)
					if err != nil {
						return nil, err
					}
					ro, ok2 := any(rf).(*Tensor[T])
					if !ok2 {
						return nil, fmt.Errorf("gotorch: repeat_interleave round trip is f32-only")
					}
					return ro, nil
				}
			}
			// walk every source position in row-major order and copy its
			// value repeats times consecutively along dim d
			data := make([]T, product(outSizes))
			for o := range inOuter {
				inBase := o * src[d] * seg
				outBase := o * outSizes[d] * seg
				for i := range src[d] {
					v := flatValue(x, inBase+i*seg)
					for r := range repeats {
						for j := range seg {
							data[outBase+(i*repeats+r)*seg+j] = v
						}
					}
				}
			}
			return tensorFrom(data, outSizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 驻留 g：Fetch 回宿主计算，x 驻留时 gx 回传设备（round-trip
			// 反向对称，见 gpu/dispatch.go 头注释约定）
			if g.Impl.Dev != nil {
				gf, ok := any(g).(*Tensor[float32])
				if !ok || GPUHook == nil || GPUHook.FetchToHost == nil {
					return nil, fmt.Errorf("gotorch: repeat_interleave backward on resident grad needs f32 + FetchToHost hook")
				}
				hg, err := GPUHook.FetchToHost(gf)
				if err != nil {
					return nil, err
				}
				dx32 := repeatInterleaveBackward(hg, src, outSizes, d, seg, inOuter, repeats)
				if x.Impl.Dev == nil {
					return []*Tensor[T]{any(dx32).(*Tensor[T])}, nil
				}
				if GPUHook.ResidentFromHost == nil {
					return nil, fmt.Errorf("gotorch: repeat_interleave backward needs ResidentFromHost hook")
				}
				rf, err := GPUHook.ResidentFromHost(dx32)
				if err != nil {
					return nil, err
				}
				ro, ok2 := any(rf).(*Tensor[T])
				if !ok2 {
					return nil, fmt.Errorf("gotorch: repeat_interleave round trip is f32-only")
				}
				return []*Tensor[T]{ro}, nil
			}
			return []*Tensor[T]{repeatInterleaveBackward(g, src, outSizes, d, seg, inOuter, repeats)}, nil
		})
}

// RepeatInterleave is the method form of RepeatInterleave.
func (x *Tensor[T]) RepeatInterleave(repeats, dim int) (*Tensor[T], error) {
	return RepeatInterleave(x, repeats, dim)
}

// repeatInterleaveBackward 宿主域段和归约（dim d 上 repeats 相邻段求和）；
// 宿主路径与驻留 round-trip 反向共用。
func repeatInterleaveBackward[T DType](g *Tensor[T], src, outSizes []int, d, seg, inOuter, repeats int) *Tensor[T] {
	gg := g.ContiguousInto().Impl.Data
	add := arith[T]().add
	data := make([]T, product(src))
	for o := range inOuter {
		outBase := o * outSizes[d] * seg
		for i := range src[d] {
			acc := gg[outBase+i*repeats*seg]
			for r := 1; r < repeats; r++ {
				acc = add(acc, gg[outBase+(i*repeats+r)*seg])
			}
			for j := range seg {
				data[(o*src[d]+i)*seg+j] = acc
			}
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(src, nil)
	return out
}

// upsampleBilinear2dHalf is the half-flavor UpsampleBilinear2d: f32 域权重表
// 与 ATen 嵌套求值（val = h0·(w0·x00+w1·x01)+h1·(w0·x10+w1·x11)），backward
// 权重折叠 (hw·ww)·g 后 f32 累计单次编码（2.4.0 探针 fwd/gx 逐位）。
func upsampleBilinear2dHalf[T DType](x *Tensor[T], oH, oW int, alignCorners bool) (*Tensor[T], error) {
	n, c, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3]
	src := append([]int(nil), x.Impl.Sizes...)
	hi0, hi1, hw0, hw1 := upTablesF32(h, oH, alignCorners)
	wi0, wi1, ww0, ww1 := upTablesF32(w, oW, alignCorners)
	return record("UpsampleBilinear2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*oH*oW)
			sh, sw := x.Impl.Strides[2], x.Impl.Strides[3]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for oh := range oH {
						for ow := range oW {
							x00 := float32(AsFloat64(x.Impl.Data[base+hi0[oh]*sh+wi0[ow]*sw]))
							x01 := float32(AsFloat64(x.Impl.Data[base+hi0[oh]*sh+wi1[ow]*sw]))
							x10 := float32(AsFloat64(x.Impl.Data[base+hi1[oh]*sh+wi0[ow]*sw]))
							x11 := float32(AsFloat64(x.Impl.Data[base+hi1[oh]*sh+wi1[ow]*sw]))
							v := hw0[oh]*(ww0[ow]*x00+ww1[ow]*x01) + hw1[oh]*(ww0[ow]*x10+ww1[ow]*x11)
							data[on] = fromFloat64[T](float64(v))
							on++
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			sc := newHalfScatter[T](product(src))
			sN, sC, sH, sW := src[0], src[1], src[2], src[3]
			for ni := range sN {
				for ci := range sC {
					for oh := range oH {
						for ow := range oW {
							gv := float32(AsFloat64(gg[((ni*sC+ci)*oH+oh)*oW+ow]))
							sc.addF32((ni*sC+ci)*sH*sW+hi0[oh]*sW+wi0[ow], hw0[oh]*ww0[ow]*gv)
							sc.addF32((ni*sC+ci)*sH*sW+hi0[oh]*sW+wi1[ow], hw0[oh]*ww1[ow]*gv)
							sc.addF32((ni*sC+ci)*sH*sW+hi1[oh]*sW+wi0[ow], hw1[oh]*ww0[ow]*gv)
							sc.addF32((ni*sC+ci)*sH*sW+hi1[oh]*sW+wi1[ow], hw1[oh]*ww1[ow]*gv)
						}
					}
				}
			}
			sc.flush()
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: sc.data}}
			_ = out.Impl.SetSizesAndStrides(src, nil)
			return []*Tensor[T]{out}, nil
		},
		// jvp：线性算子——切线 = 同算子作用于切线（half 走同款 f32 表内核）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return UpsampleBilinear2d(tans[0], oH, oW, alignCorners)
		})
}
