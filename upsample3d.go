package gotorch

import "fmt"

// high-dimensional upsampling (aten::upsample_nearest3d, upsample_trilinear3d,
// upsample_linear1d, upsample_nearest_exact1d/2d/3d), following the weight
// table + scatter backward pattern of upsample.go.

// checkUpsampleShape3d validates [N,C,D,H,W] and positive output sizes.
func checkUpsampleShape3d[T DType](x *Tensor[T], oD, oH, oW int) error {
	if len(x.Impl.Sizes) != 5 {
		return fmt.Errorf("%w: upsample expects [N,C,D,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if oD <= 0 || oH <= 0 || oW <= 0 {
		return fmt.Errorf("%w: upsample output %dx%dx%d", ErrShapeMismatch, oD, oH, oW)
	}
	return nil
}

// nearestExactMaps returns the nearest-exact source index: src =
// floor((dst+0.5)·in/out), no half-pixel shift, matching ATen's
// upsample_nearest_exact output-index computation.
func nearestExactMaps(in, out int) []int {
	m := make([]int, out)
	scale := float64(in) / float64(out)
	for d := range out {
		s := (float64(d) + 0.5) * scale
		m[d] = min(int(s), in-1)
	}
	return m
}

// nearestGather3d replicates [N,C,D,H,W] → (oD,oH,oW) with per-dim maps.
func nearestGather3d[T DType](x *Tensor[T], dm, hm, wm []int, oD, oH, oW int) []T {
	outNum := x.Impl.Sizes[0] * x.Impl.Sizes[1] * oD * oH * oW
	data := make([]T, outNum)
	sd, sh, sw := x.Impl.Strides[2], x.Impl.Strides[3], x.Impl.Strides[4]
	on := 0
	for ni := range x.Impl.Sizes[0] {
		for ci := range x.Impl.Sizes[1] {
			base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
			for od := range oD {
				for oh := range oH {
					row := base + dm[od]*sd
					for ow := range oW {
						data[on] = x.Impl.Data[row+hm[oh]*sh+wm[ow]*sw]
						on++
					}
				}
			}
		}
	}
	return data
}

// scatterNearest3d adds each output gradient onto its nearest source
// position (nearest backward shares the forward index maps).
func scatterNearest3d[T DType](g *Tensor[T], dm, hm, wm []int, src []int, oD, oH, oW int) *Tensor[T] {
	gg := g.ContiguousInto().Impl.Data
	sc := newHalfScatter[T](product(src)) // half: f32 累计单次编码（torch accscalar 域）
	n, c := src[0], src[1]
	on := 0
	for ni := range n {
		for ci := range c {
			for od := range oD {
				for oh := range oH {
					dst := ((ni*c+ci)*src[2]+dm[od])*src[3]*src[4] + hm[oh]*src[4]
					for ow := range oW {
						sc.add(dst+wm[ow], gg[on])
						on++
					}
				}
			}
		}
	}
	sc.flush()
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: sc.data}}
	_ = out.Impl.SetSizesAndStrides(src, nil)
	return out
}

// UpsampleNearest3d resizes the last three dims of [N,C,D,H,W] to
// (oD,oH,oW) by nearest-neighbor replication (aten::upsample_nearest3d).
// The source index is floor(dst·in/out); backward scatter-adds each output
// gradient onto its source position.
func UpsampleNearest3d[T DType](x *Tensor[T], oD, oH, oW int) (*Tensor[T], error) {
	if err := checkUpsampleShape3d(x, oD, oH, oW); err != nil {
		return nil, err
	}
	src := append([]int(nil), x.Impl.Sizes...)
	dm, hm, wm := nearestMaps(x.Impl.Sizes[2], oD), nearestMaps(x.Impl.Sizes[3], oH), nearestMaps(x.Impl.Sizes[4], oW)
	return record("UpsampleNearest3d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			return tensorFrom(nearestGather3d(x, dm, hm, wm, oD, oH, oW), []int{src[0], src[1], oD, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterNearest3d(g, dm, hm, wm, src, oD, oH, oW)}, nil
		},
		// jvp：线性算子——切线 = 同 gather 作用于切线（探针钉）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return tensorFrom(nearestGather3d(tans[0], dm, hm, wm, oD, oH, oW), []int{src[0], src[1], oD, oH, oW})
		})
}

// UpsampleNearest3d is the method form of UpsampleNearest3d.
func (x *Tensor[T]) UpsampleNearest3d(oD, oH, oW int) (*Tensor[T], error) {
	return UpsampleNearest3d(x, oD, oH, oW)
}

// UpsampleNearestExact3d resizes the last three dims of [N,C,D,H,W] by the
// nearest-exact rule src=floor((dst+0.5)·in/out)
// (aten::upsample_nearest_exact3d, torch's mode="nearest-exact").
func UpsampleNearestExact3d[T DType](x *Tensor[T], oD, oH, oW int) (*Tensor[T], error) {
	if err := checkUpsampleShape3d(x, oD, oH, oW); err != nil {
		return nil, err
	}
	src := append([]int(nil), x.Impl.Sizes...)
	dm, hm, wm := nearestExactMaps(src[2], oD), nearestExactMaps(src[3], oH), nearestExactMaps(src[4], oW)
	return record("UpsampleNearestExact3d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			return tensorFrom(nearestGather3d(x, dm, hm, wm, oD, oH, oW), []int{src[0], src[1], oD, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterNearest3d(g, dm, hm, wm, src, oD, oH, oW)}, nil
		},
		// jvp：线性算子——切线 = 同算子作用于切线。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return UpsampleNearestExact3d(tans[0], oD, oH, oW)
		})
}

// UpsampleNearestExact3d is the method form of UpsampleNearestExact3d.
func (x *Tensor[T]) UpsampleNearestExact3d(oD, oH, oW int) (*Tensor[T], error) {
	return UpsampleNearestExact3d(x, oD, oH, oW)
}

// UpsampleLinear1d resizes the last dim of [N,C,L] to oL by linear
// interpolation (aten::upsample_linear1d). alignCorners semantics match the
// 2D bilinear op: false uses the half-pixel mapping, true uses exact corner
// identity. Weight tables shared by forward and scatter-add backward.
func UpsampleLinear1d[T DType](x *Tensor[T], oL int, alignCorners bool) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,L], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if oL <= 0 {
		return nil, fmt.Errorf("%w: upsample output %d", ErrShapeMismatch, oL)
	}
	src := append([]int(nil), x.Impl.Sizes...)
	if isHalfT[T]() {
		return upsampleLinear1dHalf(x, oL, alignCorners)
	}
	i0, i1, w0, w1 := linearTable(src[2], oL, alignCorners)
	return record("UpsampleLinear1d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			n, c := src[0], src[1]
			sl := x.Impl.Strides[2]
			data := make([]T, n*c*oL)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for ol := range oL {
						v := asFloat64(x.Impl.Data[base+i0[ol]*sl])*w0[ol] +
							asFloat64(x.Impl.Data[base+i1[ol]*sl])*w1[ol]
						data[on] = fromFloat64[T](v)
						on++
					}
				}
			}
			return tensorFrom(data, []int{n, c, oL})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			add := arith[T]().add
			data := make([]T, product(src))
			n, c := src[0], src[1]
			on := 0
			for ni := range n {
				for ci := range c {
					dstBase := (ni*c + ci) * src[2]
					for ol := range oL {
						r := gg[on]
						data[dstBase+i0[ol]] = add(data[dstBase+i0[ol]], scaleFloat(r, w0[ol]))
						data[dstBase+i1[ol]] = add(data[dstBase+i1[ol]], scaleFloat(r, w1[ol]))
						on++
					}
				}
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(src, nil)
			return []*Tensor[T]{out}, nil
		},
		// jvp：线性算子——切线 = 同算子作用于切线（探针钉）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return UpsampleLinear1d(tans[0], oL, alignCorners)
		})
}

// UpsampleLinear1d is the method form of UpsampleLinear1d.
func (x *Tensor[T]) UpsampleLinear1d(oL int, alignCorners bool) (*Tensor[T], error) {
	return UpsampleLinear1d(x, oL, alignCorners)
}

// linearTable picks the half-pixel or corner mapping table for one dim.
func linearTable(in, out int, alignCorners bool) (i0, i1 []int, w0, w1 []float64) {
	if alignCorners {
		return cornerTable(in, out)
	}
	return bilinearTable(in, out)
}

// UpsampleTrilinear resizes the last three dims of [N,C,D,H,W] to
// (oD,oH,oW) by trilinear interpolation (aten::upsample_trilinear3d): an
// eight-point weighted sum, one tap per input corner of the interpolated
// cell. alignCorners semantics match UpsampleBilinear2d. Per-dim tables are
// computed once and shared by forward and scatter-add backward.
func UpsampleTrilinear[T DType](x *Tensor[T], oD, oH, oW int, alignCorners bool) (*Tensor[T], error) {
	if err := checkUpsampleShape3d(x, oD, oH, oW); err != nil {
		return nil, err
	}
	src := append([]int(nil), x.Impl.Sizes...)
	if isHalfT[T]() {
		return upsampleTrilinearHalf(x, oD, oH, oW, alignCorners)
	}
	d0, d1, dw0, dw1 := linearTable(src[2], oD, alignCorners)
	h0, h1, hw0, hw1 := linearTable(src[3], oH, alignCorners)
	w0, w1, ww0, ww1 := linearTable(src[4], oW, alignCorners)
	return record("UpsampleTrilinear", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			n, c := src[0], src[1]
			sd, sh, sw := x.Impl.Strides[2], x.Impl.Strides[3], x.Impl.Strides[4]
			data := make([]T, n*c*oD*oH*oW)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for od := range oD {
						for oh := range oH {
							for ow := range oW {
								// eight taps: one per corner of the cell
								v := 0.0
								for k := range 8 {
									dd, hd, wd := d0[od], h0[oh], w0[ow]
									wgt := 1.0
									if k&1 != 0 {
										wd = w1[ow]
										wgt *= ww1[ow]
									} else {
										wgt *= ww0[ow]
									}
									if k&2 != 0 {
										hd = h1[oh]
										wgt *= hw1[oh]
									} else {
										wgt *= hw0[oh]
									}
									if k&4 != 0 {
										dd = d1[od]
										wgt *= dw1[od]
									} else {
										wgt *= dw0[od]
									}
									v += asFloat64(x.Impl.Data[base+dd*sd+hd*sh+wd*sw]) * wgt
								}
								data[on] = fromFloat64[T](v)
								on++
							}
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c, oD, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			add := arith[T]().add
			data := make([]T, product(src))
			n, c := src[0], src[1]
			on := 0
			for ni := range n {
				for ci := range c {
					dstBase := (ni*c + ci) * src[2] * src[3] * src[4]
					for od := range oD {
						for oh := range oH {
							for ow := range oW {
								// eight scatter taps with the forward weights
								// (transpose of the weighted sum)
								r := gg[on]
								addTap(data, dstBase+d0[od]*src[3]*src[4]+h0[oh]*src[4]+w0[ow], scaleFloat(r, dw0[od]*hw0[oh]*ww0[ow]), add)
								addTap(data, dstBase+d0[od]*src[3]*src[4]+h0[oh]*src[4]+w1[ow], scaleFloat(r, dw0[od]*hw0[oh]*ww1[ow]), add)
								addTap(data, dstBase+d0[od]*src[3]*src[4]+h1[oh]*src[4]+w0[ow], scaleFloat(r, dw0[od]*hw1[oh]*ww0[ow]), add)
								addTap(data, dstBase+d0[od]*src[3]*src[4]+h1[oh]*src[4]+w1[ow], scaleFloat(r, dw0[od]*hw1[oh]*ww1[ow]), add)
								addTap(data, dstBase+d1[od]*src[3]*src[4]+h0[oh]*src[4]+w0[ow], scaleFloat(r, dw1[od]*hw0[oh]*ww0[ow]), add)
								addTap(data, dstBase+d1[od]*src[3]*src[4]+h0[oh]*src[4]+w1[ow], scaleFloat(r, dw1[od]*hw0[oh]*ww1[ow]), add)
								addTap(data, dstBase+d1[od]*src[3]*src[4]+h1[oh]*src[4]+w0[ow], scaleFloat(r, dw1[od]*hw1[oh]*ww0[ow]), add)
								addTap(data, dstBase+d1[od]*src[3]*src[4]+h1[oh]*src[4]+w1[ow], scaleFloat(r, dw1[od]*hw1[oh]*ww1[ow]), add)
								on++
							}
						}
					}
				}
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(src, nil)
			return []*Tensor[T]{out}, nil
		},
		// jvp：线性算子——切线 = 同算子作用于切线（探针钉）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return UpsampleTrilinear(tans[0], oD, oH, oW, alignCorners)
		})
}

// UpsampleTrilinear is the method form of UpsampleTrilinear.
func (x *Tensor[T]) UpsampleTrilinear(oD, oH, oW int, alignCorners bool) (*Tensor[T], error) {
	return UpsampleTrilinear(x, oD, oH, oW, alignCorners)
}

// checkUpsampleShape1d validates [N,C,L] and a positive output length.
func checkUpsampleShape1d[T DType](x *Tensor[T], oL int) error {
	if len(x.Impl.Sizes) != 3 {
		return fmt.Errorf("%w: upsample expects [N,C,L], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if oL <= 0 {
		return fmt.Errorf("%w: upsample output %d", ErrShapeMismatch, oL)
	}
	return nil
}

// checkUpsampleShape2d validates [N,C,H,W] and positive output sizes.
func checkUpsampleShape2d[T DType](x *Tensor[T], oH, oW int) error {
	return checkUpsampleShape(x, oH, oW)
}

// nearestGatherN gathers the nearest-replicate forward for one spatial dim
// (shared by the forward and the jvp tangent — linear op, tangent = same
// gather on the tangent). Output flat is [n, c, out...].
func nearestGatherN[T DType](x *Tensor[T], maps [][]int, out []int) []T {
	src := x.Impl.Sizes
	d := len(maps)
	outPlane := product(out)
	data := make([]T, src[0]*src[1]*outPlane)
	on := 0
	for ni := range src[0] {
		for ci := range src[1] {
			base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
			idx := make([]int, d)
			for range outPlane {
				flat := base
				for k := range d {
					flat += maps[k][idx[k]] * x.Impl.Strides[2+k]
				}
				data[on] = x.Impl.Data[flat]
				on++
				for k := d - 1; k >= 0; k-- {
					idx[k]++
					if idx[k] < out[k] {
						break
					}
					idx[k] = 0
				}
			}
		}
	}
	return data
}

// nearestGatherScatter implements a nearest-family resize for one spatial
// dim: forward replicates per the index maps, backward scatter-adds with the
// same maps (upsample_nearest1d / upsample_nearest_exact1d /
// upsample_nearest2d / upsample_nearest_exact2d share this body).
func nearestGatherScatter[T DType](x *Tensor[T], maps [][]int, out []int, opName string) (*Tensor[T], error) {
	src := append([]int(nil), x.Impl.Sizes...)
	d := len(maps)
	plane := product(src[2 : 2+d])
	outPlane := product(out)
	return record(opName, []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			return tensorFrom(nearestGatherN(x, maps, out), append(append([]int(nil), src[:2]...), out...))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			sc := newHalfScatter[T](product(src)) // half: f32 累计单次编码
			on := 0
			for ni := range src[0] {
				for ci := range src[1] {
					dstBase := (ni*src[1] + ci) * plane
					idx := make([]int, d)
					for range outPlane {
						flat := dstBase
						// 尾维 stride=1 递降（原实现首维 mul=1 使 H/W 步长互换
						// ——f32/f64 同样错的公共缺陷，根因修复）。
						mul := 1
						for k := d - 1; k >= 0; k-- {
							flat += maps[k][idx[k]] * mul
							mul *= src[2+k]
						}
						sc.add(flat, gg[on])
						on++
						for k := d - 1; k >= 0; k-- {
							idx[k]++
							if idx[k] < out[k] {
								break
							}
							idx[k] = 0
						}
					}
				}
			}
			sc.flush()
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: sc.data}}
			_ = out.Impl.SetSizesAndStrides(src, nil)
			return []*Tensor[T]{out}, nil
		},
		// jvp：线性算子——切线 = 同 nearest gather 作用于切线（探针钉）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return tensorFrom(nearestGatherN(tans[0], maps, out), append(append([]int(nil), src[:2]...), out...))
		})
}

// UpsampleNearest1d resizes the last dim of [N,C,L] to oL by nearest-neighbor
// replication (aten::upsample_nearest1d).
func UpsampleNearest1d[T DType](x *Tensor[T], oL int) (*Tensor[T], error) {
	if err := checkUpsampleShape1d(x, oL); err != nil {
		return nil, err
	}
	return nearestGatherScatter(x, [][]int{nearestMaps(x.Impl.Sizes[2], oL)}, []int{oL}, "UpsampleNearest1d")
}

// UpsampleNearest1d is the method form of UpsampleNearest1d.
func (x *Tensor[T]) UpsampleNearest1d(oL int) (*Tensor[T], error) {
	return UpsampleNearest1d(x, oL)
}

// UpsampleNearestExact1d resizes the last dim of [N,C,L] by the
// nearest-exact rule src=floor((dst+0.5)·in/out)
// (aten::upsample_nearest_exact1d, mode="nearest-exact").
func UpsampleNearestExact1d[T DType](x *Tensor[T], oL int) (*Tensor[T], error) {
	if err := checkUpsampleShape1d(x, oL); err != nil {
		return nil, err
	}
	return nearestGatherScatter(x, [][]int{nearestExactMaps(x.Impl.Sizes[2], oL)}, []int{oL}, "UpsampleNearestExact1d")
}

// UpsampleNearestExact1d is the method form of UpsampleNearestExact1d.
func (x *Tensor[T]) UpsampleNearestExact1d(oL int) (*Tensor[T], error) {
	return UpsampleNearestExact1d(x, oL)
}

// UpsampleNearestExact2d resizes the last two dims of [N,C,H,W] by the
// nearest-exact rule src=floor((dst+0.5)·in/out)
// (aten::upsample_nearest_exact2d, mode="nearest-exact").
func UpsampleNearestExact2d[T DType](x *Tensor[T], oH, oW int) (*Tensor[T], error) {
	if err := checkUpsampleShape2d(x, oH, oW); err != nil {
		return nil, err
	}
	return nearestGatherScatter(x,
		[][]int{nearestExactMaps(x.Impl.Sizes[2], oH), nearestExactMaps(x.Impl.Sizes[3], oW)},
		[]int{oH, oW}, "UpsampleNearestExact2d")
}

// UpsampleNearestExact2d is the method form of UpsampleNearestExact2d.
func (x *Tensor[T]) UpsampleNearestExact2d(oH, oW int) (*Tensor[T], error) {
	return UpsampleNearestExact2d(x, oH, oW)
}

// upsampleLinear1dHalf is the half-flavor UpsampleLinear1d: f32 域表与
// ATen 求值（val = w0·x0 + w1·x1），backward 权重·g f32 累计单次编码
// （2.4.0 探针 gx 逐位；fwd torch 内核非任意 f32 链可及，≤1 ulp 容差钉）。
func upsampleLinear1dHalf[T DType](x *Tensor[T], oL int, alignCorners bool) (*Tensor[T], error) {
	n, c, l := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2]
	src := append([]int(nil), x.Impl.Sizes...)
	i0, i1, w0, w1 := upTablesF32(l, oL, alignCorners)
	sl := x.Impl.Strides[2]
	return record("UpsampleLinear1d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*oL)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for ol := range oL {
						v := w0[ol]*float32(AsFloat64(x.Impl.Data[base+i0[ol]*sl])) +
							w1[ol]*float32(AsFloat64(x.Impl.Data[base+i1[ol]*sl]))
						data[on] = fromFloat64[T](float64(v))
						on++
					}
				}
			}
			return tensorFrom(data, []int{n, c, oL})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			sc := newHalfScatter[T](product(src))
			on := 0
			for ni := range n {
				for ci := range c {
					dstBase := (ni*c + ci) * src[2]
					for ol := range oL {
						gv := gg[on]
						sc.addF32(dstBase+i0[ol], w0[ol]*float32(AsFloat64(gv)))
						sc.addF32(dstBase+i1[ol], w1[ol]*float32(AsFloat64(gv)))
						on++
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
			return UpsampleLinear1d(tans[0], oL, alignCorners)
		})
}

// upsampleTrilinearHalf is the half-flavor UpsampleTrilinear: ATen 嵌套
// val = d0·(h0·(w0·x000+w1·x001)+h1·(w0·x010+w1·x011)) + d1·(...)，backward
// 权重折叠 (dh·hh)·hw·g 后 f32 累计（2.4.0 探针 fwd/gx 逐位）。
func upsampleTrilinearHalf[T DType](x *Tensor[T], oD, oH, oW int, alignCorners bool) (*Tensor[T], error) {
	n, c := x.Impl.Sizes[0], x.Impl.Sizes[1]
	src := append([]int(nil), x.Impl.Sizes...)
	di0, di1, dw0, dw1 := upTablesF32(src[2], oD, alignCorners)
	hi0, hi1, hw0, hw1 := upTablesF32(src[3], oH, alignCorners)
	wi0, wi1, ww0, ww1 := upTablesF32(src[4], oW, alignCorners)
	sd, sh, sw := x.Impl.Strides[2], x.Impl.Strides[3], x.Impl.Strides[4]
	return record("UpsampleTrilinear", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*oD*oH*oW)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for od := range oD {
						for oh := range oH {
							for ow := range oW {
								tap := func(dd, hd, wd int) float32 {
									return float32(AsFloat64(x.Impl.Data[base+dd*sd+hd*sh+wd*sw]))
								}
								r0 := hw0[oh] * (ww0[ow]*tap(di0[od], hi0[oh], wi0[ow]) + ww1[ow]*tap(di0[od], hi0[oh], wi1[ow]))
								r1 := hw1[oh] * (ww0[ow]*tap(di0[od], hi1[oh], wi0[ow]) + ww1[ow]*tap(di0[od], hi1[oh], wi1[ow]))
								r2 := hw0[oh] * (ww0[ow]*tap(di1[od], hi0[oh], wi0[ow]) + ww1[ow]*tap(di1[od], hi0[oh], wi1[ow]))
								r3 := hw1[oh] * (ww0[ow]*tap(di1[od], hi1[oh], wi0[ow]) + ww1[ow]*tap(di1[od], hi1[oh], wi1[ow]))
								v := dw0[od]*(r0+r1) + dw1[od]*(r2+r3)
								data[on] = fromFloat64[T](float64(v))
								on++
							}
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c, oD, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			sc := newHalfScatter[T](product(src))
			on := 0
			for ni := range n {
				for ci := range c {
					dstBase := (ni*c + ci) * src[2] * src[3] * src[4]
					for od := range oD {
						for oh := range oH {
							for ow := range oW {
								gv := float32(AsFloat64(gg[on]))
								on++
								sc.addF32(dstBase+di0[od]*src[3]*src[4]+hi0[oh]*src[4]+wi0[ow], dw0[od]*hw0[oh]*ww0[ow]*gv)
								sc.addF32(dstBase+di0[od]*src[3]*src[4]+hi0[oh]*src[4]+wi1[ow], dw0[od]*hw0[oh]*ww1[ow]*gv)
								sc.addF32(dstBase+di0[od]*src[3]*src[4]+hi1[oh]*src[4]+wi0[ow], dw0[od]*hw1[oh]*ww0[ow]*gv)
								sc.addF32(dstBase+di0[od]*src[3]*src[4]+hi1[oh]*src[4]+wi1[ow], dw0[od]*hw1[oh]*ww1[ow]*gv)
								sc.addF32(dstBase+di1[od]*src[3]*src[4]+hi0[oh]*src[4]+wi0[ow], dw1[od]*hw0[oh]*ww0[ow]*gv)
								sc.addF32(dstBase+di1[od]*src[3]*src[4]+hi0[oh]*src[4]+wi1[ow], dw1[od]*hw0[oh]*ww1[ow]*gv)
								sc.addF32(dstBase+di1[od]*src[3]*src[4]+hi1[oh]*src[4]+wi0[ow], dw1[od]*hw1[oh]*ww0[ow]*gv)
								sc.addF32(dstBase+di1[od]*src[3]*src[4]+hi1[oh]*src[4]+wi1[ow], dw1[od]*hw1[oh]*ww1[ow]*gv)
							}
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
			return UpsampleTrilinear(tans[0], oD, oH, oW, alignCorners)
		})
}
