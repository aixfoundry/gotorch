package gotorch

import (
	"fmt"
	"math"
)

// AffineGrid maps θ [N,2,3] to a 2-D sampling grid [N,H,W,2]
// (aten::affine_grid): gx = θ00·xn + θ01·yn + θ02, gy = θ10·xn + θ11·yn +
// θ12 with normalized coords −1…1 (alignCorners) or half-pixel
// (−1+1/W)…(1−1/W) otherwise. Backward is analytic: gθ[p,q] gathers the
// upstream grid grad against the coordinate tables (torch pin verified).
func AffineGrid[T DType](theta *Tensor[T], size []int, alignCorners bool) (*Tensor[T], error) {
	ts := theta.Impl.Sizes
	if len(ts) != 3 || ts[1] != 2 || ts[2] != 3 {
		return nil, fmt.Errorf("%w: affine_grid expects theta [N,2,3], got %v", ErrShapeMismatch, ts)
	}
	if len(size) != 2 || size[0] < 1 || size[1] < 1 {
		return nil, fmt.Errorf("%w: affine_grid expects size [H,W], got %v", ErrShapeMismatch, size)
	}
	n, h, w := ts[0], size[0], size[1]
	return record("AffineGrid", []*Tensor[T]{theta},
		func() (*Tensor[T], error) {
			xn, yn := affineGridAxes[T](w, h, alignCorners)
			th := theta.ContiguousInto().Impl.Data
			data := make([]T, n*h*w*2)
			for ni := range n {
				t := th[ni*6:]
				for i := range h {
					for j := range w {
						o := ((ni*h+i)*w + j) * 2
						x, y := asFloat64(xn[j]), asFloat64(yn[i])
						data[o] = fromFloat64[T](asFloat64(t[0])*x + asFloat64(t[1])*y + asFloat64(t[2]))
						data[o+1] = fromFloat64[T](asFloat64(t[3])*x + asFloat64(t[4])*y + asFloat64(t[5]))
					}
				}
			}
			return tensorFrom(data, []int{n, h, w, 2})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gd := g.ContiguousInto().Impl.Data
			xn, yn := affineGridAxes[T](w, h, alignCorners)
			gt := make([]T, n*6)
			for ni := range n {
				for i := range h {
					for j := range w {
						o := ((ni*h+i)*w + j) * 2
						gx, gy := asFloat64(gd[o]), asFloat64(gd[o+1])
						x, y := asFloat64(xn[j]), asFloat64(yn[i])
						gt[ni*6] = fromFloat64[T](asFloat64(gt[ni*6]) + gx*x)
						gt[ni*6+1] = fromFloat64[T](asFloat64(gt[ni*6+1]) + gx*y)
						gt[ni*6+2] = fromFloat64[T](asFloat64(gt[ni*6+2]) + gx)
						gt[ni*6+3] = fromFloat64[T](asFloat64(gt[ni*6+3]) + gy*x)
						gt[ni*6+4] = fromFloat64[T](asFloat64(gt[ni*6+4]) + gy*y)
						gt[ni*6+5] = fromFloat64[T](asFloat64(gt[ni*6+5]) + gy)
					}
				}
			}
			gtT, terr := tensorFrom(gt, []int{n, 2, 3})
			return []*Tensor[T]{gtT}, terr
		})
}

// AffineGrid is the method form of AffineGrid (receiver theta).
func (theta *Tensor[T]) AffineGrid(size []int, alignCorners bool) (*Tensor[T], error) {
	return AffineGrid(theta, size, alignCorners)
}

// affineGridAxes builds the normalized coordinate tables (x over w, y over
// h): alignCorners maps the corners to ±1; otherwise the half-pixel grid.
func affineGridAxes[T DType](w, h int, alignCorners bool) (xn, yn []T) {
	xn = make([]T, w)
	for j := range w {
		xn[j] = fromFloat64[T](gridNormCoord(j, w, alignCorners))
	}
	yn = make([]T, h)
	for i := range h {
		yn[i] = fromFloat64[T](gridNormCoord(i, h, alignCorners))
	}
	return xn, yn
}

func gridNormCoord(k, sz int, alignCorners bool) float64 {
	if alignCorners {
		if sz == 1 {
			return 0
		}
		return -1 + 2*float64(k)/float64(sz-1)
	}
	return (2*float64(k) + 1 - float64(sz)) / float64(sz)
}

// gridSampleCoord maps one normalized grid coordinate to a source pixel
// coordinate under the padding mode. Returns (coord, foldSign, masked):
// masked axes contribute zero grid gradient (border clamp / reflection
// fold have no derivative outside). Reflection folds about the pixel-edge
// boundary with period 2·span (torch pins: ac=True span=W−1 shifted by
// span/2; ac=False span=W shifted by 0.5, coordinate re-centered by −0.5).
func gridSampleCoord[T DType](g T, sz int, mode string, ac bool) (c, sign float64, masked bool) {
	half := float64(sz-1) / 2
	span := float64(sz - 1)
	if !ac {
		half = float64(sz) / 2
		span = float64(sz)
	}
	switch mode {
	case "zeros":
		s := (asFloat64(g)+1)*half - 0.5
		if ac {
			s = (asFloat64(g) + 1) * half
		}
		return s, 1, false
	case "border":
		s := (asFloat64(g)+1)*half - 0.5
		if ac {
			s = (asFloat64(g) + 1) * half
		}
		return min(max(s, 0), float64(sz-1)), 1, false
	default: // reflection
		// 反射在中心化坐标折叠：t = g·half + half，周期 2·span（torch 钉值模型）。
		t := asFloat64(g)*half + half
		p := 2 * span
		f := math.Mod(t, p)
		if f < 0 {
			f += p
		}
		sgn := 1.0
		if f > span {
			f = p - f
			sgn = -1
		}
		if !ac {
			f -= 0.5
		}
		return f, sgn, false
	}
}

// gridAxisMasked reports whether a border-clamp / reflection-fold axis has
// no grid gradient: torch pins the axis grad to zero when the transformed
// coordinate sits on (or beyond) the image boundary c≤0‖c≥sz−1.
func gridAxisMasked[T DType](c float64, sz int, ac bool) bool {
	return c <= 0 || c >= float64(sz-1)
}

// gridSampleCorners fetches the four interpolated taps of one output cell:
// returns the (clipped) corner indices and the x/y corner weights. In
// zeros mode corners outside the raw index range carry zero weight (value
// fetch stays clipped — torch pin: weights drop, values clamp).
func gridSampleCorners[T DType](cx, cy float64, w, h int, mode string) (x0, x1, y0, y1 int, wx0, wx1, wy0, wy1 float64) {
	ix, iy := int(math.Floor(cx)), int(math.Floor(cy))
	fx, fy := cx-math.Floor(cx), cy-math.Floor(cy)
	x0, x1 = ix, ix+1
	y0, y1 = iy, iy+1
	wx0, wx1, wy0, wy1 = 1-fx, fx, 1-fy, fy
	if mode == "zeros" {
		if x0 < 0 || x0 > w-1 {
			wx0 = 0
		}
		if x1 < 0 || x1 > w-1 {
			wx1 = 0
		}
		if y0 < 0 || y0 > h-1 {
			wy0 = 0
		}
		if y1 < 0 || y1 > h-1 {
			wy1 = 0
		}
	}
	return
}

// gridClipIdx clamps a corner index into the valid range for value fetch.
func gridClipIdx(i, sz int) int { return min(max(i, 0), sz-1) }

// gridSampleImpl samples x [N,C,H,W] at grid [N,OH,OW,2] with bilinear
// interpolation (aten::grid_sampler, 4-D). Grid values are normalized
// −1…1 (outside maps per paddingMode: "zeros" pads 0, "border" clamps,
// "reflection" folds about the pixel boundary). alignCorners selects the
// corner-exact or half-pixel unnormalization (same convention as
// UpsampleBilinear2d). Backward is analytic per the torch-pinned corner
// semantics: input grad scatter-adds the corner weights; grid grad uses
// the interpolation weights with the mode's masked/clamped derivative.
func gridSampleImpl[T DType](x, grid *Tensor[T], paddingMode string, alignCorners bool) (*Tensor[T], error) {
	if isHalfT[T]() {
		// torch CPU grid_sampler 未实现 half/bf16（2.4.0 探针
		// "grid_sampler_2d_cpu not implemented for 'Half'/'BFloat16'"）——
		// parity 回绝；f32/f64 零变化。
		return nil, fmt.Errorf("gotorch: grid_sampler_2d_cpu not implemented for %s (torch CPU parity)", halfName[T]())
	}
	if paddingMode != "zeros" && paddingMode != "border" && paddingMode != "reflection" {
		return nil, fmt.Errorf("%w: grid_sample padding_mode %q (want zeros, border or reflection)", ErrDimInvalid, paddingMode)
	}
	xs, gs := x.Impl.Sizes, grid.Impl.Sizes
	if len(xs) != 4 || len(gs) != 4 {
		return nil, fmt.Errorf("%w: grid_sample expects 4-D input and grid, got %v and %v", ErrShapeMismatch, xs, gs)
	}
	if gs[0] != xs[0] || gs[3] != 2 {
		return nil, fmt.Errorf("%w: grid_sample input %v vs grid %v (batch must match, last grid dim is 2)", ErrShapeMismatch, xs, gs)
	}
	n, c, h, w := xs[0], xs[1], xs[2], xs[3]
	oh, ow := gs[1], gs[2]
	xd := x.ContiguousInto().Impl.Data
	gd := grid.ContiguousInto().Impl.Data
	dsxD, dsyD := gridScale(w, alignCorners), gridScale(h, alignCorners)
	out := make([]T, n*c*oh*ow)
	for ni := range n {
		for i := range oh {
			for j := range ow {
				cx, _, _ := gridSampleCoord(gd[(ni*oh+i)*ow*2+j*2], w, paddingMode, alignCorners)
				cy, _, _ := gridSampleCoord(gd[(ni*oh+i)*ow*2+j*2+1], h, paddingMode, alignCorners)
				x0, x1, y0, y1, wx0, wx1, wy0, wy1 := gridSampleCorners[T](cx, cy, w, h, paddingMode)
				fx0, fx1 := gridClipIdx(x0, w), gridClipIdx(x1, w)
				fy0, fy1 := gridClipIdx(y0, h), gridClipIdx(y1, h)
				for ci := range c {
					xbase := xd[(ni*c+ci)*h*w:]
					v := asFloat64(xbase[fy0*w+fx0])*wx0*wy0 +
						asFloat64(xbase[fy0*w+fx1])*wx1*wy0 +
						asFloat64(xbase[fy1*w+fx0])*wx0*wy1 +
						asFloat64(xbase[fy1*w+fx1])*wx1*wy1
					out[(ni*c+ci)*oh*ow+i*ow+j] = fromFloat64[T](v)
				}
			}
		}
	}
	res, err := tensorFrom(out, []int{n, c, oh, ow})
	if err != nil {
		return nil, err
	}
	return record("GridSample", []*Tensor[T]{x, grid},
		func() (*Tensor[T], error) { return res, nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ggIn := g.ContiguousInto().Impl.Data
			gx := make([]T, len(xd))
			gg2 := make([]T, len(gd))
			for ni := range n {
				for i := range oh {
					for j := range ow {
						gxc, gyc := gd[(ni*oh+i)*ow*2+j*2], gd[(ni*oh+i)*ow*2+j*2+1]
						cx, sgnx, mx := gridSampleCoord(gxc, w, paddingMode, alignCorners)
						cy, sgny, my := gridSampleCoord(gyc, h, paddingMode, alignCorners)
						// border/reflection: 轴需要截断或折叠时该轴无导数。
						if paddingMode != "zeros" {
							mx, my = gridAxisMasked[float64](cx, w, alignCorners), gridAxisMasked[float64](cy, h, alignCorners)
						}
						x0, x1, y0, y1, wx0, wx1, wy0, wy1 := gridSampleCorners[T](cx, cy, w, h, paddingMode)
						fx0, fx1 := gridClipIdx(x0, w), gridClipIdx(x1, w)
						fy0, fy1 := gridClipIdx(y0, h), gridClipIdx(y1, h)
						for ci := range c {
							xbase := xd[(ni*c+ci)*h*w:]
							og := asFloat64(ggIn[(ni*c+ci)*oh*ow+i*ow+j])
							// 输入梯度：四角权重散加（torch 2.12.1 钉值逐位一致）。
							gx[(ni*c+ci)*h*w+fy0*w+fx0] = fromFloat64[T](asFloat64(gx[(ni*c+ci)*h*w+fy0*w+fx0]) + og*wx0*wy0)
							gx[(ni*c+ci)*h*w+fy0*w+fx1] = fromFloat64[T](asFloat64(gx[(ni*c+ci)*h*w+fy0*w+fx1]) + og*wx1*wy0)
							gx[(ni*c+ci)*h*w+fy1*w+fx0] = fromFloat64[T](asFloat64(gx[(ni*c+ci)*h*w+fy1*w+fx0]) + og*wx0*wy1)
							gx[(ni*c+ci)*h*w+fy1*w+fx1] = fromFloat64[T](asFloat64(gx[(ni*c+ci)*h*w+fy1*w+fx1]) + og*wx1*wy1)
							// 网格梯度：∂val/∂sx = Σ wy·(g(x1,row)−g(x0,row))，fx 约掉
							// （torch 钉值）；掩码轴整体置 0；zeros 用原始角索引取值，
							// 越界角点值按 0（不取裁剪后的邻居）。
							gv := func(row, col int) float64 {
								if paddingMode == "zeros" {
									if row < 0 || row > h-1 || col < 0 || col > w-1 {
										return 0
									}
								} else if row < 0 || row > h-1 || col < 0 || col > w-1 {
									row = min(max(row, 0), h-1)
									col = min(max(col, 0), w-1)
								}
								return asFloat64(xbase[row*w+col])
							}
							dx := wy0*(gv(y0, x1)-gv(y0, x0)) + wy1*(gv(y1, x1)-gv(y1, x0))
							dy := wx0*(gv(y1, x0)-gv(y0, x0)) + wx1*(gv(y1, x1)-gv(y0, x1))
							if paddingMode != "zeros" && mx {
								dx = 0
							}
							if paddingMode != "zeros" && my {
								dy = 0
							}
							o2 := (ni*oh+i)*ow*2 + j*2
							gg2[o2] = fromFloat64[T](asFloat64(gg2[o2]) + og*dx*sgnx*dsxD)
							gg2[o2+1] = fromFloat64[T](asFloat64(gg2[o2+1]) + og*dy*sgny*dsyD)
						}
					}
				}
			}
			gxT, err := tensorFrom(gx, xs)
			if err != nil {
				return nil, err
			}
			ggT, err := tensorFrom(gg2, gs)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gxT, ggT}, nil
		})
}

// gridScale returns d(srcCoord)/d(normalizedCoord) for one axis.
func gridScale(sz int, ac bool) float64 {
	if ac {
		if sz > 1 {
			return float64(sz-1) / 2
		}
		return 1
	}
	return float64(sz) / 2
}

// GridSampleFn is the function form of (*Tensor[T]).GridSample.
func GridSampleFn[T DType](x, grid *Tensor[T], paddingMode string, alignCorners bool) (*Tensor[T], error) {
	return x.GridSample(grid, paddingMode, alignCorners)
}

// GridSample is the method form of GridSample (receiver input x).
func (x *Tensor[T]) GridSample(grid *Tensor[T], paddingMode string, alignCorners bool) (*Tensor[T], error) {
	return gridSampleImpl(x, grid, paddingMode, alignCorners)
}

// GridSample is the package-level form of GridSample (aten::grid_sampler).
func GridSample[T DType](x, grid *Tensor[T], paddingMode string, alignCorners bool) (*Tensor[T], error) {
	return gridSampleImpl(x, grid, paddingMode, alignCorners)
}

// gridSampler3dImpl samples x [N,C,D,H,W] at grid [N,OD,OH,OW,3] with
// trilinear interpolation (aten::grid_sampler, 5-D). The grid's last dim
// holds normalized coordinates ordered (x, y, z) driving the (W, H, D)
// axes respectively (ATen get_value_bounded: x↔W, y↔H, z↔D — torch
// 2.12.1 axis probes). Padding modes, alignCorners, and both gradients
// follow the pinned GridSample (4-D) semantics generalized to three axes:
// input grad scatter-adds the 8 corner weights; the grid grad per axis
// uses the difference of the interpolated edge pairs with the mode's
// masked/clamped derivative.
func gridSampler3dImpl[T DType](x, grid *Tensor[T], paddingMode string, alignCorners bool) (*Tensor[T], error) {
	if paddingMode != "zeros" && paddingMode != "border" && paddingMode != "reflection" {
		return nil, fmt.Errorf("%w: grid_sampler padding_mode %q (want zeros, border or reflection)", ErrDimInvalid, paddingMode)
	}
	xs, gs := x.Impl.Sizes, grid.Impl.Sizes
	if len(xs) != 5 || len(gs) != 5 {
		return nil, fmt.Errorf("%w: grid_sampler expects 5-D input and grid, got %v and %v", ErrShapeMismatch, xs, gs)
	}
	if gs[0] != xs[0] || gs[4] != 3 {
		return nil, fmt.Errorf("%w: grid_sampler input %v vs grid %v (batch must match, last grid dim is 3)", ErrShapeMismatch, xs, gs)
	}
	n, c, d, h, w := xs[0], xs[1], xs[2], xs[3], xs[4]
	od, oh, ow := gs[1], gs[2], gs[3]
	xd := x.ContiguousInto().Impl.Data
	gd := grid.ContiguousInto().Impl.Data
	dsD, dsH, dsW := gridScale(d, alignCorners), gridScale(h, alignCorners), gridScale(w, alignCorners)
	out := make([]T, n*c*od*oh*ow)
	for ni := range n {
		for i := range od {
			for j := range oh {
				for k := range ow {
					gbase := gd[(ni*od*oh+i*oh+j)*ow*3+k*3:]
					cx, _, _ := gridSampleCoord(gbase[0], w, paddingMode, alignCorners)
					cy, _, _ := gridSampleCoord(gbase[1], h, paddingMode, alignCorners)
					cd, _, _ := gridSampleCoord(gbase[2], d, paddingMode, alignCorners)
					z0, z1, y0, y1, x0, x1, wz0, wz1, wy0, wy1, wx0, wx1 := gridSampleCorners3d[T](cd, cy, cx, d, h, w, paddingMode)
					fz0, fz1 := gridClipIdx(z0, d), gridClipIdx(z1, d)
					fy0, fy1 := gridClipIdx(y0, h), gridClipIdx(y1, h)
					fx0, fx1 := gridClipIdx(x0, w), gridClipIdx(x1, w)
					for ci := range c {
						xbase := xd[(ni*c+ci)*d*h*w:]
						v := asFloat64(xbase[(fz0*h+fy0)*w+fx0])*wx0*wy0*wz0 +
							asFloat64(xbase[(fz0*h+fy0)*w+fx1])*wx1*wy0*wz0 +
							asFloat64(xbase[(fz0*h+fy1)*w+fx0])*wx0*wy1*wz0 +
							asFloat64(xbase[(fz0*h+fy1)*w+fx1])*wx1*wy1*wz0 +
							asFloat64(xbase[(fz1*h+fy0)*w+fx0])*wx0*wy0*wz1 +
							asFloat64(xbase[(fz1*h+fy0)*w+fx1])*wx1*wy0*wz1 +
							asFloat64(xbase[(fz1*h+fy1)*w+fx0])*wx0*wy1*wz1 +
							asFloat64(xbase[(fz1*h+fy1)*w+fx1])*wx1*wy1*wz1
						out[((ni*c+ci)*od+i)*oh*ow+j*ow+k] = fromFloat64[T](v)
					}
				}
			}
		}
	}
	res, err := tensorFrom(out, []int{n, c, od, oh, ow})
	if err != nil {
		return nil, err
	}
	return record("GridSampler3d", []*Tensor[T]{x, grid},
		func() (*Tensor[T], error) { return res, nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ggIn := g.ContiguousInto().Impl.Data
			gx := make([]T, len(xd))
			gg := make([]T, len(gd))
			for ni := range n {
				for i := range od {
					for j := range oh {
						for k := range ow {
							o3 := (ni*od*oh+i*oh+j)*ow*3 + k*3
							gxc, gyc, gzc := gd[o3], gd[o3+1], gd[o3+2]
							cx, sgnx, mx := gridSampleCoord(gxc, w, paddingMode, alignCorners)
							cy, sgny, my := gridSampleCoord(gyc, h, paddingMode, alignCorners)
							cd, sgnd, md := gridSampleCoord(gzc, d, paddingMode, alignCorners)
							// border/reflection: 轴需要截断或折叠时该轴无导数。
							if paddingMode != "zeros" {
								mx = gridAxisMasked[float64](cx, w, alignCorners)
								my = gridAxisMasked[float64](cy, h, alignCorners)
								md = gridAxisMasked[float64](cd, d, alignCorners)
							}
							z0, z1, y0, y1, x0, x1, wz0, wz1, wy0, wy1, wx0, wx1 := gridSampleCorners3d[T](cd, cy, cx, d, h, w, paddingMode)
							fz0, fz1 := gridClipIdx(z0, d), gridClipIdx(z1, d)
							fy0, fy1 := gridClipIdx(y0, h), gridClipIdx(y1, h)
							fx0, fx1 := gridClipIdx(x0, w), gridClipIdx(x1, w)
							for ci := range c {
								xbase := xd[(ni*c+ci)*d*h*w:]
								gv := func(z, y, xx int) float64 {
									if paddingMode == "zeros" {
										if z < 0 || z > d-1 || y < 0 || y > h-1 || xx < 0 || xx > w-1 {
											return 0
										}
									} else {
										z = min(max(z, 0), d-1)
										y = min(max(y, 0), h-1)
										xx = min(max(xx, 0), w-1)
									}
									return asFloat64(xbase[(z*h+y)*w+xx])
								}
								og := asFloat64(ggIn[((ni*c+ci)*od+i)*oh*ow+j*ow+k])
								// 输入梯度：八角权重散加（对齐 torch 2.12.1）。
								xo := (ni*c + ci) * d * h * w
								for _, tap := range [...]struct {
									off int
									wgt float64
								}{
									{xo + (fz0*h+fy0)*w + fx0, wx0 * wy0 * wz0},
									{xo + (fz0*h+fy0)*w + fx1, wx1 * wy0 * wz0},
									{xo + (fz0*h+fy1)*w + fx0, wx0 * wy1 * wz0},
									{xo + (fz0*h+fy1)*w + fx1, wx1 * wy1 * wz0},
									{xo + (fz1*h+fy0)*w + fx0, wx0 * wy0 * wz1},
									{xo + (fz1*h+fy0)*w + fx1, wx1 * wy0 * wz1},
									{xo + (fz1*h+fy1)*w + fx0, wx0 * wy1 * wz1},
									{xo + (fz1*h+fy1)*w + fx1, wx1 * wy1 * wz1},
								} {
									gx[tap.off] = fromFloat64[T](asFloat64(gx[tap.off]) + og*tap.wgt)
								}
								// 网格梯度（逐轴）：∂val/∂c_axis = 另两轴插值下
								// 相邻两层之差；掩码轴整体置 0（torch 钉值）。
								dd := wy0*(wx0*(gv(z1, y0, x0)-gv(z0, y0, x0))+wx1*(gv(z1, y0, x1)-gv(z0, y0, x1))) +
									wy1*(wx0*(gv(z1, y1, x0)-gv(z0, y1, x0))+wx1*(gv(z1, y1, x1)-gv(z0, y1, x1)))
								dy := wx0*(wz0*(gv(z0, y1, x0)-gv(z0, y0, x0))+wz1*(gv(z1, y1, x0)-gv(z1, y0, x0))) +
									wx1*(wz0*(gv(z0, y1, x1)-gv(z0, y0, x1))+wz1*(gv(z1, y1, x1)-gv(z1, y0, x1)))
								dx := wz0*(wy0*(gv(z0, y0, x1)-gv(z0, y0, x0))+wy1*(gv(z0, y1, x1)-gv(z0, y1, x0))) +
									wz1*(wy0*(gv(z1, y0, x1)-gv(z1, y0, x0))+wy1*(gv(z1, y1, x1)-gv(z1, y1, x0)))
								if paddingMode != "zeros" && md {
									dd = 0
								}
								if paddingMode != "zeros" && my {
									dy = 0
								}
								if paddingMode != "zeros" && mx {
									dx = 0
								}
								gg[o3] = fromFloat64[T](asFloat64(gg[o3]) + og*dx*sgnx*dsW)
								gg[o3+1] = fromFloat64[T](asFloat64(gg[o3+1]) + og*dy*sgny*dsH)
								gg[o3+2] = fromFloat64[T](asFloat64(gg[o3+2]) + og*dd*sgnd*dsD)
							}
						}
					}
				}
			}
			gxT, err := tensorFrom(gx, xs)
			if err != nil {
				return nil, err
			}
			ggT, err := tensorFrom(gg, gs)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gxT, ggT}, nil
		})
}

// gridSampleCorners3d fetches the eight interpolated taps of one output
// cell: clipped corner indices plus the per-axis corner weights (same
// zeros-mode weight dropping as the 4-D form).
func gridSampleCorners3d[T DType](cz, cy, cx float64, d, h, w int, mode string) (z0, z1, y0, y1, x0, x1 int, wz0, wz1, wy0, wy1, wx0, wx1 float64) {
	iz, iy, ix := int(math.Floor(cz)), int(math.Floor(cy)), int(math.Floor(cx))
	fz, fy, fx := cz-math.Floor(cz), cy-math.Floor(cy), cx-math.Floor(cx)
	z0, z1, y0, y1, x0, x1 = iz, iz+1, iy, iy+1, ix, ix+1
	wz0, wz1, wy0, wy1, wx0, wx1 = 1-fz, fz, 1-fy, fy, 1-fx, fx
	if mode == "zeros" {
		if z0 < 0 || z0 > d-1 {
			wz0 = 0
		}
		if z1 < 0 || z1 > d-1 {
			wz1 = 0
		}
		if y0 < 0 || y0 > h-1 {
			wy0 = 0
		}
		if y1 < 0 || y1 > h-1 {
			wy1 = 0
		}
		if x0 < 0 || x0 > w-1 {
			wx0 = 0
		}
		if x1 < 0 || x1 > w-1 {
			wx1 = 0
		}
	}
	return
}

// GridSampler3d is the function form of (*Tensor[T]).GridSampler3d.
func GridSampler3d[T DType](x, grid *Tensor[T], paddingMode string, alignCorners bool) (*Tensor[T], error) {
	return x.GridSampler3d(grid, paddingMode, alignCorners)
}

// GridSampler3d is the method form of GridSampler3d (receiver input x).
func (x *Tensor[T]) GridSampler3d(grid *Tensor[T], paddingMode string, alignCorners bool) (*Tensor[T], error) {
	return gridSampler3dImpl(x, grid, paddingMode, alignCorners)
}
