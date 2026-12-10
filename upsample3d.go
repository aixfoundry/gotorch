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
	add := arith[T]().add
	data := make([]T, product(src))
	n, c := src[0], src[1]
	on := 0
	for ni := range n {
		for ci := range c {
			for od := range oD {
				for oh := range oH {
					dst := ((ni*c+ci)*src[2]+dm[od])*src[3]*src[4] + hm[oh]*src[4]
					for ow := range oW {
						data[dst+wm[ow]] = add(data[dst+wm[ow]], gg[on])
						on++
					}
				}
			}
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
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
			return tensorFrom(data, append(append([]int(nil), src[:2]...), out...))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			add := arith[T]().add
			data := make([]T, product(src))
			on := 0
			for ni := range src[0] {
				for ci := range src[1] {
					dstBase := (ni*src[1] + ci) * plane
					idx := make([]int, d)
					for range outPlane {
						flat := dstBase
						mul := 1
						for k := range d {
							flat += maps[k][idx[k]] * mul
							mul *= src[2+k]
						}
						data[flat] = add(data[flat], gg[on])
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
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(src, nil)
			return []*Tensor[T]{out}, nil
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
