package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Conv2d is the im2col+matmul transcription of torch/nn/modules/conv.py:
// weight [outC, inC/groups, kH, kW], stride/dilation/zero-padding. One Custom
// node computes gx/gw for x and weight; bias joins the graph through the plain
// broadcast Add afterwards, so its gradient uses the root AccumulateGrad.
// groups>1 splits channels into groups: per-group im2col+MatMul on the
// inC/groups-channel slice, outputs concatenated along the channel dim.
type Conv2d[T gotorch.DType] struct {
	Module[T]
	InChannels, OutChannels int
	Groups                  int
	KernelSize              [2]int // [kH, kW]
	Stride                  [2]int
	Padding                 [2]int
	Dilation                [2]int

	weight *gotorch.Tensor[T]
	bias   *gotorch.Tensor[T]
}

// validateGroups enforces torch's groups constraint: 0 < groups, and groups
// must divide both in and out channels.
func validateGroups(kind string, groups, inC, outC int) error {
	if groups <= 0 || inC%groups != 0 || outC%groups != 0 {
		return fmt.Errorf("nn: %s groups %d must divide in=%d and out=%d", kind, groups, inC, outC)
	}
	return nil
}

// NewConv2d builds a C_in→C_out conv (square or per-dim kernel/stride/
// padding/dilation; padding is zero-padded). Init matches PyTorch
// reset_parameters: kaiming_uniform_(weight, a=√5), bias U(±1/√fan_in),
// fan_in counted on inC/groups.
func NewConv2d[T gotorch.DType](inChannels, outChannels int, kernel, stride, padding, dilation [2]int, bias bool, groups int) (*Conv2d[T], error) {
	if err := validateGroups("conv2d", groups, inChannels, outChannels); err != nil {
		return nil, err
	}
	icg := inChannels / groups
	c := &Conv2d[T]{
		InChannels: inChannels, OutChannels: outChannels, Groups: groups,
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation,
	}
	wd := make([]T, outChannels*icg*kernel[0]*kernel[1])
	w, err := gotorch.New(wd, outChannels, icg, kernel[0], kernel[1])
	if err != nil {
		return nil, fmt.Errorf("nn: conv2d weight: %w", err)
	}
	if err := initx.KaimingUniform_(w, math.Sqrt(5)); err != nil { // conv.py: a=math.sqrt(5)
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	c.weight = w
	c.Module.syncSelf = any(c).(paramSyncer[T])
	if err := c.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		fanIn := icg * kernel[0] * kernel[1]
		bd := make([]T, outChannels)
		b, err := gotorch.New(bd, outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv2d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		initx.Uniform_(b, -bound, bound)
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		c.bias = b
		if err := c.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// Weight exposes the parameters.
func (c *Conv2d[T]) Weight() *gotorch.Tensor[T] { return c.weight }

// setWeightTensor re-points the plain weight field (nn utils Remove* hook).
func (c *Conv2d[T]) setWeightTensor(w *gotorch.Tensor[T]) { c.weight = w }

func (c *Conv2d[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	switch name {
	case "weight":
		c.weight = t
	case "bias":
		c.bias = t
	}
}

// Bias exposes the parameters.
func (c *Conv2d[T]) Bias() *gotorch.Tensor[T] { return c.bias }

// outDim computes one output spatial dim.
func (c *Conv2d[T]) outDim(in, k, s, p, d int) int {
	return (in+2*p-d*(k-1)-1)/s + 1
}

// convGeometry validates the input and computes the output shape.
func (c *Conv2d[T]) convGeometry(x *gotorch.Tensor[T]) ([]int, error) {
	s := x.Shape()
	if len(s) != 4 || s[1] != c.InChannels {
		return nil, fmt.Errorf("nn: conv2d expects [N,%d,H,W], got %v", c.InChannels, s)
	}
	outShape := []int{s[0], c.OutChannels,
		c.outDim(s[2], c.KernelSize[0], c.Stride[0], c.Padding[0], c.Dilation[0]),
		c.outDim(s[3], c.KernelSize[1], c.Stride[1], c.Padding[1], c.Dilation[1])}
	for _, d := range outShape[2:] {
		if d <= 0 {
			return nil, fmt.Errorf("nn: conv2d output %v too small for input %v", outShape, s)
		}
	}
	return outShape, nil
}

// Forward computes the 2D cross-correlation:
// out[n,oc,i,j] = Σ_{ic,kh,kw} x[n,ic,i·sH−pH+dH·kh, j·sW−pW+dW·kw]·W[oc,ic,kh,kw] + b[oc].
// Bias rides the same Custom node (inputs [x, w, b]) so one backward pass
// yields all three gradients; the matmul body runs under NoGrad because the
// Custom node replaces whatever the body records.
func (c *Conv2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	w, err := c.Module.effWeight(c.weight)
	if err != nil {
		return nil, err
	}
	outShape, err := c.convGeometry(x)
	if err != nil {
		return nil, err
	}
	return conv2dForward(x, w, c.bias, outShape, c)
}

// conv2dForward is the Conv2d kernel shared with Conv1d (weight/bias are the
// caller's registered parameters, so gradients land on them directly).
// groups>1 is a channel-grouped loop (torch conv2d_call: conv(inC/groups →
// outC/groups) per group, concatenated along channels). Both directions
// reuse the groups=1 kernels — im2col/convWeightGrad/convGradInput from
// conv_fast.go — on per-group channel slices.
func conv2dForward[T gotorch.DType](x, w, b *gotorch.Tensor[T], outShape []int, c *Conv2d[T]) (*gotorch.Tensor[T], error) {
	// the forward/backward bodies read x storage with flat NCHW indexing,
	// which only matches non-contiguous views after materialization (grads
	// then flow through the passthrough Contiguous node to the real input)
	if !x.Impl.Contig {
		x = x.Contiguous()
	}
	inputs := []*gotorch.Tensor[T]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	// ONNX 导出：Custom 节点本体内部组合的根 record（MatMul 等）是实现细节
	// 非调用者表达的计算图——trace 暂停/恢复包住本体；几何经 TraceAttrs 侧
	// 信道随 Custom 节点出图（tracing 关闭时两者都是一次布尔判断，零回归）。
	// 记录的 inputs 槽序与映射表约定一致：Conv [x, w, b?]。
	gotorch.TraceAttrs("k", append([]int{}, c.KernelSize[:]...),
		"s", append([]int{}, c.Stride[:]...), "p", append([]int{}, c.Padding[:]...),
		"d", append([]int{}, c.Dilation[:]...), "group", int64(c.Groups))
	gotorch.TracePause()
	body, err := gotorch.CustomJVP("nn.Conv2d", inputs,
		func() (*gotorch.Tensor[T], error) {
			defer gotorch.TraceResume() // capture of THIS Custom node happens after the body returns
			var out *gotorch.Tensor[T]
			if err := gotorch.NoGrad(func() error {
				xs := x.Shape()
				n, inH, inW := xs[0], xs[2], xs[3]
				// 设备驻留权重走 GPU 分发（数据侧宿主输入自动 H2D）。
				if x.Impl.Dev != nil || w.Impl.Dev != nil {
					xf, ok := any(x).(*gotorch.Tensor[float32])
					wf, okW := any(w).(*gotorch.Tensor[float32])
					if !ok || !okW {
						return fmt.Errorf("nn: conv2d: device residency only supported for float32")
					}
					if gotorch.GPUHook == nil || gotorch.GPUHook.Conv2DForward == nil {
						return fmt.Errorf("nn: conv2d: resident input requires the gotorch/gpu package")
					}
					var bf *gotorch.Tensor[float32]
					if b != nil {
						bf, ok = any(b).(*gotorch.Tensor[float32])
						if !ok {
							return fmt.Errorf("nn: conv2d: device residency only supported for float32")
						}
					}
					o, handled, err := gotorch.GPUHook.Conv2DForward(xf, wf, bf,
						xs[0], c.InChannels, inH, inW, c.OutChannels,
						c.KernelSize[0], c.KernelSize[1], c.Stride[0], c.Stride[1],
						c.Padding[0], c.Padding[1], c.Dilation[0], c.Dilation[1], c.Groups)
					if err != nil {
						return err
					}
					if !handled {
						return fmt.Errorf("nn: conv2d: gpu hook did not handle resident input")
					}
					out = any(o).(*gotorch.Tensor[T])
					return nil
				}
				g := c.Groups
				icg, ocg := c.InChannels/g, c.OutChannels/g
				oc := c.OutChannels
				oh, ow := outShape[2], outShape[3]
				pp := oh * ow
				kk := c.KernelSize[0] * c.KernelSize[1]
				wd := w.Data()
				// 推理快路径（n==1 且 groups==1）：x 组拷贝、权重拷贝与
				// mm→full 交错拷贝在 n=1/g=1 下都是恒等搬运，直接用零拷贝
				// 视图与 mm 自身存储（mm 为 NoGrad 内新分配的中间量，原地
				// 加 bias 安全）；数值路径与慢路径逐位一致。
				if n == 1 && g == 1 && w.Impl.Contig {
					wm, err := gotorch.New(wd, ocg, icg*kk)
					if err != nil {
						return err
					}
					var colB *gotorch.Tensor[T]
					if c.KernelSize == [2]int{1, 1} && c.Stride == [2]int{1, 1} &&
						c.Padding == [2]int{0, 0} && c.Dilation == [2]int{1, 1} {
						// 1×1 s1 p0 的 im2col 是 x 的 [icg, H·W] 恒等视图
						colB, err = gotorch.New(x.Data(), icg, pp)
						if err != nil {
							return err
						}
					} else {
						colB = im2col(x, c)
					}
					mm, err := gotorch.MatMul(wm, colB)
					if err != nil {
						return err
					}
					md := mm.Data()
					if b != nil {
						bd := b.Data()
						for ocI := range oc {
							dst := md[ocI*pp : (ocI+1)*pp]
							for p := range dst {
								dst[p] = tAdd(dst[p], bd[ocI])
							}
						}
					}
					o, nerr := gotorch.New(md, outShape...)
					out = o
					return nerr
				}
				// out flat [n, oc, oh·ow] (the graph contract; interleave
				// MatMul's [ocg, n·pp] blocks back to n-major below).
				full := make([]T, n*oc*pp)
				for gi := range g {
					// x group slice [n, icg, inH, inW] contiguous
					xg := make([]T, n*icg*inH*inW)
					for nI := range n {
						for icI := range icg {
							src := x.Data()[(nI*c.InChannels+gi*icg+icI)*inH*inW : (nI*c.InChannels+gi*icg+icI+1)*inH*inW]
							copy(xg[(nI*icg+icI)*inH*inW:(nI*icg+icI+1)*inH*inW], src)
						}
					}
					xc, err := gotorch.New(xg, n, icg, inH, inW)
					if err != nil {
						return err
					}
					wg := make([]T, ocg*icg*kk)
					copy(wg, wd[(ocg*gi)*icg*kk:(ocg*gi+ocg)*icg*kk])
					wm, err := gotorch.New(wg, ocg, icg*kk)
					if err != nil {
						return err
					}
					mm, err := gotorch.MatMul(wm, im2col(xc, c))
					if err != nil {
						return err
					}
					// mm rows [ocg, n·pp] → full [n, oc, pp]
					md := mm.Data()
					for o := range ocg {
						src := md[o*n*pp : (o+1)*n*pp]
						for nI := range n {
							copy(full[(nI*oc+ocg*gi+o)*pp:(nI*oc+ocg*gi+o+1)*pp], src[nI*pp:(nI+1)*pp])
						}
					}
				}
				if b != nil {
					bd := b.Data()
					for nI := range n {
						for ocI := range oc {
							dst := full[(nI*oc+ocI)*pp : (nI*oc+ocI+1)*pp]
							for p := range dst {
								dst[p] = tAdd(dst[p], bd[ocI])
							}
						}
					}
				}
				o, nerr := gotorch.New(full, outShape...)
				out = o
				return nerr
			}); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gs := g.Shape()
			n, oh, ow := gs[0], gs[2], gs[3]
			xs := x.Shape()
			// 设备驻留梯度走 GPU 分发（gTF 断言限定 float32）；
			// 驻留而钩子缺失 → 显式报错（无 CPU 回落路径）。
			if g.Impl.Dev != nil {
				gf, ok := any(g).(*gotorch.Tensor[float32])
				wf, okW := any(w).(*gotorch.Tensor[float32])
				xf, okX := any(x).(*gotorch.Tensor[float32])
				if !ok || !okW || !okX {
					return nil, fmt.Errorf("nn: conv2d: device residency only supported for float32")
				}
				if gotorch.GPUHook == nil || gotorch.GPUHook.Conv2DBackward == nil {
					return nil, fmt.Errorf("nn: conv2d: resident grad requires the gotorch/gpu package")
				}
				dx, dw, db, handled, err := gotorch.GPUHook.Conv2DBackward(xf, wf, gf,
					n, c.InChannels, xs[2], xs[3], c.OutChannels, oh, ow,
					c.KernelSize[0], c.KernelSize[1], c.Stride[0], c.Stride[1],
					c.Padding[0], c.Padding[1], c.Dilation[0], c.Dilation[1], c.Groups, b != nil)
				if err != nil {
					return nil, err
				}
				if !handled {
					return nil, fmt.Errorf("nn: conv2d: gpu hook did not handle resident grad")
				}
				var gdb *gotorch.Tensor[T]
				if db != nil {
					gdb = any(db).(*gotorch.Tensor[T])
				}
				return []*gotorch.Tensor[T]{any(dx).(*gotorch.Tensor[T]), any(dw).(*gotorch.Tensor[T]), gdb}, nil
			}
			if !g.Impl.Contig {
				g = g.Contiguous()
			}
			gd := g.Data()
			inH, inW := xs[2], xs[3]
			grps := c.Groups
			icg, ocg := c.InChannels/grps, c.OutChannels/grps
			oc := c.OutChannels
			pp := oh * ow
			kk := c.KernelSize[0] * c.KernelSize[1]
			// per-group geometry (icg→ocg) for the shared kernels
			geo := &Conv2d[T]{InChannels: icg, OutChannels: ocg, Groups: 1,
				KernelSize: c.KernelSize, Stride: c.Stride,
				Padding: c.Padding, Dilation: c.Dilation}
			gw := make([]T, w.Numel())
			gx := make([]T, x.Numel())
			wd := w.Data()
			for gi := range grps {
				xg := make([]T, n*icg*inH*inW)
				for nI := range n {
					for icI := range icg {
						src := x.Data()[(nI*c.InChannels+gi*icg+icI)*inH*inW : (nI*c.InChannels+gi*icg+icI+1)*inH*inW]
						copy(xg[(nI*icg+icI)*inH*inW:(nI*icg+icI+1)*inH*inW], src)
					}
				}
				wg := make([]T, ocg*icg*kk)
				copy(wg, wd[(ocg*gi)*icg*kk:(ocg*gi+ocg)*icg*kk])
				gg := make([]T, n*ocg*pp)
				for nI := range n {
					for o := range ocg {
						src := gd[(nI*oc+ocg*gi+o)*pp : (nI*oc+ocg*gi+o+1)*pp]
						copy(gg[(nI*ocg+o)*pp:(nI*ocg+o+1)*pp], src)
					}
				}
				xc, err := gotorch.New(xg, n, icg, inH, inW)
				if err != nil {
					return nil, err
				}
				// gw group slice [ocg, icg, kk] → w layout [oc, icg', kk]
				copy(gw[(ocg*gi)*icg*kk:(ocg*gi+ocg)*icg*kk], convWeightGrad(gg, xc, geo))
				// gx group slice [n, icg, inH, inW] → scatter to channels
				gxg := convGradInput(wg, gg, n, icg, ocg, inH, inW, oh, ow,
					c.KernelSize[0], c.KernelSize[1], c.Stride[0], c.Stride[1],
					c.Padding[0], c.Padding[1], c.Dilation[0], c.Dilation[1])
				for nI := range n {
					for icI := range icg {
						dst := gx[(nI*c.InChannels+gi*icg+icI)*inH*inW : (nI*c.InChannels+gi*icg+icI+1)*inH*inW]
						copy(dst, gxg[(nI*icg+icI)*inH*inW:(nI*icg+icI+1)*inH*inW])
					}
				}
			}
			gwt, err := gotorch.New(gw, w.Shape()...)
			if err != nil {
				return nil, err
			}
			gxt, err := gotorch.New(gx, xs...)
			if err != nil {
				return nil, err
			}
			var gb []T
			if b != nil {
				gb = make([]T, oc)
				for nI := range n {
					for ocI := range oc {
						base := (nI*oc + ocI) * oh * ow
						for k := range oh * ow {
							gb[ocI] = tAdd(gb[ocI], gd[base+k])
						}
					}
				}
			}
			if gb == nil {
				return []*gotorch.Tensor[T]{gxt, gwt, nil}, nil
			}
			gbt, err := gotorch.New(gb, oc)
			return []*gotorch.Tensor[T]{gxt, gwt, gbt}, err
		},
		func(ins, tans []*gotorch.Tensor[T], o *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
			var acc *gotorch.Tensor[T]
			if tx := tans[0]; tx != nil {
				h, err := conv2dForward(tx, w, nil, outShape, c)
				if err != nil {
					return nil, err
				}
				acc = h
			}
			if tw := tans[1]; tw != nil {
				h, err := conv2dForward(x, tw, nil, outShape, c)
				if err != nil {
					return nil, err
				}
				if acc != nil {
					h, err = acc.Add(h)
					if err != nil {
						return nil, err
					}
				}
				acc = h
			}
			if len(tans) > 2 && tans[2] != nil {
				h, err := biasTanN(tans[2], o.Shape())
				if err != nil {
					return nil, err
				}
				if acc != nil {
					h, err = acc.Add(h)
					if err != nil {
						return nil, err
					}
				}
				acc = h
			}
			if acc == nil {
				return gotorch.Zeros[T](o.Shape()...)
			}
			return acc, nil
		})
	return body, err
}

// biasTanN broadcasts the bias tangent [oc] over the output shape (recorded
// Reshape→Mul(ones)；functional jvpBiasTan 先例，nn.Conv* jvp 共用)。
func biasTanN[T gotorch.DType](tb *gotorch.Tensor[T], outShape []int) (*gotorch.Tensor[T], error) {
	shape := append([]int{1}, outShape[1:]...)
	v, err := tb.Reshape(shape...)
	if err != nil {
		return nil, err
	}
	ones, err := gotorch.Ones[T](outShape...)
	if err != nil {
		return nil, err
	}
	return v.Mul(ones)
}

// im2col unfolds x [N,C,H,W] into columns [C·kH·kW, N·oH·oW]: one column per
// receptive field (all samples concatenated along dim 1); zero padding
// contributes explicit zeros.
func im2col[T gotorch.DType](x *gotorch.Tensor[T], c *Conv2d[T]) *gotorch.Tensor[T] {
	s := x.Shape()
	n, ic, inH, inW := s[0], s[1], s[2], s[3]
	kh, kw := c.KernelSize[0], c.KernelSize[1]
	sH, sW := c.Stride[0], c.Stride[1]
	pH, pW := c.Padding[0], c.Padding[1]
	dH, dW := c.Dilation[0], c.Dilation[1]
	oh, ow := c.outDim(inH, kh, sH, pH, dH), c.outDim(inW, kw, sW, pW, dW)
	xd := x.Data()
	rows := ic * kh * kw
	colsPerSample := oh * ow
	cols := make([]T, rows*n*colsPerSample)
	// tap 外层、位置内层：每个 tap 行的读（x 沿 j 连续）与写（cols 行沿
	// outCol 连续）都是顺序流；原 j 外层序每元素写跨越 rows·n·colsPerSample
	// 步长，cache line 写放大 rows 倍。i 行在 worker 间不相交，逐元素赋值
	// 与串行一致（结果逐位一致）。
	iTask := func(lo, hi int) {
		for nI := range n {
			for icI := range ic {
				for khI := range kh {
					yIn := lo*sH - pH + khI*dH
					for i := lo; i < hi; i, yIn = i+1, yIn+sH {
						if yIn < 0 || yIn >= inH {
							continue
						}
						xsrc := xd[(nI*ic+icI)*inH*inW+yIn*inW:]
						rowBase := ((icI*kh+khI)*kw)*n*colsPerSample + nI*colsPerSample + i*ow
						for kwI := range kw {
							xIn := -pW + kwI*dW
							// 有效 j：0 ≤ xIn + j·sW < inW（上取整边界），
							// 零填充区保持 make 的零值
							if rem := inW - xIn; rem <= 0 {
								continue
							} else {
								jLo, jHi := 0, ow
								if xIn < 0 {
									jLo = (-xIn + sW - 1) / sW
								}
								if lim := (rem + sW - 1) / sW; lim < jHi {
									jHi = lim
								}
								if jLo >= jHi {
									// k > in：该 tap 整窗落在零填充区（如 7×7
									// pad3 conv 遇 2×2 图），无有效采样
									continue
								}
								dst := cols[rowBase+kwI*n*colsPerSample:]
								if sW == 1 {
									// xIn+j 单调连续：整段 memmove（零填充段
									// 由 make 零值承担，语义与逐元素赋值一致）
									copy(dst[jLo:jHi], xsrc[xIn+jLo:xIn+jHi])
								} else {
									for j := jLo; j < jHi; j++ {
										dst[j] = xsrc[xIn+j*sW]
									}
								}
							}
						}
					}
				}
			}
		}
	}
	if oh >= 16 {
		// ParallelFor 内部按 GOMAXPROCS 分块（不足则单块串行）
		gotorch.ParallelFor(oh, iTask)
	} else {
		iTask(0, oh)
	}
	t, _ := gotorch.New(cols, rows, n*colsPerSample)
	return t
}

// Conv3d is the 5-D im2col+MatMul transcription of torch/nn/modules/conv.py
// Conv3d (conv.py:568 class Conv3d; forward conv.py:734):
// weight [outC, inC/groups, kD, kH, kW], stride/padding/dilation per dim,
// zero padding. groups>1 splits channels into groups: per-group im2col+MatMul
// on the inC/groups-channel slice, outputs concatenated along the channel dim
// (same pattern as conv2dForward). One Custom node computes gx/gw/gb
// (inputs [x, w, b]); bias otherwise joins through the plain broadcast Add
// path like Conv2d.
type Conv3d[T gotorch.DType] struct {
	Module[T]
	InChannels, OutChannels int
	Groups                  int
	KernelSize              [3]int // [kD, kH, kW]
	Stride                  [3]int
	Padding                 [3]int
	Dilation                [3]int

	weight *gotorch.Tensor[T]
	bias   *gotorch.Tensor[T]
}

// NewConv3d builds a C_in→C_out 3-D conv (per-dim kernel/stride/padding/
// dilation; padding is zero-padded). Init matches PyTorch reset_parameters:
// kaiming_uniform_(weight, a=√5), bias U(±1/√fan_in), fan_in on the
// (inC/groups)·kD·kH·kW receptive field (torch conv.py uses inC/groups).
func NewConv3d[T gotorch.DType](inChannels, outChannels int, kernel, stride, padding, dilation [3]int, bias bool, groups int) (*Conv3d[T], error) {
	if err := validateGroups("conv3d", groups, inChannels, outChannels); err != nil {
		return nil, err
	}
	icg := inChannels / groups
	c := &Conv3d[T]{
		InChannels: inChannels, OutChannels: outChannels, Groups: groups,
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation,
	}
	for d, k := range kernel {
		if k <= 0 {
			return nil, fmt.Errorf("nn: conv3d kernel[%d] must be ≥1, got %v", d, kernel)
		}
	}
	wd := make([]T, outChannels*icg*kernel[0]*kernel[1]*kernel[2])
	w, err := gotorch.New(wd, outChannels, icg, kernel[0], kernel[1], kernel[2])
	if err != nil {
		return nil, fmt.Errorf("nn: conv3d weight: %w", err)
	}
	if err := initx.KaimingUniform_(w, math.Sqrt(5)); err != nil { // conv.py: a=math.sqrt(5)
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	c.weight = w
	c.Module.syncSelf = any(c).(paramSyncer[T])
	if err := c.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		fanIn := icg * kernel[0] * kernel[1] * kernel[2]
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv3d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		initx.Uniform_(b, -bound, bound)
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		c.bias = b
		if err := c.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// Weight exposes the parameters.
func (c *Conv3d[T]) Weight() *gotorch.Tensor[T] { return c.weight }

// setWeightTensor re-points the plain weight field (nn utils Remove* hook).
func (c *Conv3d[T]) setWeightTensor(w *gotorch.Tensor[T]) { c.weight = w }

func (c *Conv3d[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	switch name {
	case "weight":
		c.weight = t
	case "bias":
		c.bias = t
	}
}

// Bias exposes the parameters.
func (c *Conv3d[T]) Bias() *gotorch.Tensor[T] { return c.bias }

// outDim3 computes one 5-D conv output dim (torch conv.py:1155-1157 formula).
func outDim3(in, k, s, p, d int) int { return (in+2*p-d*(k-1)-1)/s + 1 }

// convGeometry3 validates the input and computes the output shape.
func (c *Conv3d[T]) convGeometry3(x *gotorch.Tensor[T]) ([]int, error) {
	s := x.Shape()
	if len(s) != 5 || s[1] != c.InChannels {
		return nil, fmt.Errorf("nn: conv3d expects [N,%d,D,H,W], got %v", c.InChannels, s)
	}
	outShape := []int{s[0], c.OutChannels,
		outDim3(s[2], c.KernelSize[0], c.Stride[0], c.Padding[0], c.Dilation[0]),
		outDim3(s[3], c.KernelSize[1], c.Stride[1], c.Padding[1], c.Dilation[1]),
		outDim3(s[4], c.KernelSize[2], c.Stride[2], c.Padding[2], c.Dilation[2])}
	for _, d := range outShape[2:] {
		if d <= 0 {
			return nil, fmt.Errorf("nn: conv3d output %v too small for input %v", outShape, s)
		}
	}
	return outShape, nil
}

// Forward computes the 3-D cross-correlation:
// out[n,oc,z,y,x] = Σ_{ic,kd,kh,kw} x[n,ic,z·sD−pD+dD·kd, y·sH−pH+dH·kh, x·sW−pW+dW·kw]·W[oc,ic,kd,kh,kw] + b[oc].
// Bias rides the same Custom node (inputs [x, w, b]) so one backward yields
// all three gradients; the matmul body runs under NoGrad.
func (c *Conv3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	w, err := c.Module.effWeight(c.weight)
	if err != nil {
		return nil, err
	}
	outShape, err := c.convGeometry3(x)
	if err != nil {
		return nil, err
	}
	return conv3dForward(x, w, c.bias, outShape, c)
}

// conv3dForward is the Conv3d kernel. im2col builds [icg·kD·kH·kW,
// n·oD·oH·oW] columns (task spec layout [N, oD·oH·oW, ic·kD·kH·kW] transposed
// to reuse the root MatMul on [ocg, icg·k] @ [icg·k, n·pp]); backward scatters
// through col2im-style taps. groups>1 is a channel-grouped loop (torch conv3d
// semantics: group g convs inC[g·icg:(g+1)·icg] → outC[g·ocg:(g+1)·ocg])
// reusing the groups=1 kernels on per-group channel slices, mirroring
// conv2dForward.
func conv3dForward[T gotorch.DType](x, w, b *gotorch.Tensor[T], outShape []int, c *Conv3d[T]) (*gotorch.Tensor[T], error) {
	// same flat-storage reads as conv2dForward: materialize views first
	if !x.Impl.Contig {
		x = x.Contiguous()
	}
	inputs := []*gotorch.Tensor[T]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	gotorch.TraceAttrs("k", append([]int{}, c.KernelSize[:]...),
		"s", append([]int{}, c.Stride[:]...), "p", append([]int{}, c.Padding[:]...),
		"d", append([]int{}, c.Dilation[:]...), "group", int64(c.Groups))
	gotorch.TracePause()
	body, err := gotorch.CustomJVP("nn.Conv3d", inputs,
		func() (*gotorch.Tensor[T], error) {
			defer gotorch.TraceResume() // capture of THIS Custom node happens after the body returns
			var out *gotorch.Tensor[T]
			if err := gotorch.NoGrad(func() error {
				g := c.Groups
				icg, ocg := c.InChannels/g, c.OutChannels/g
				oc := c.OutChannels
				xs := x.Shape()
				n, inD, inH, inW := xs[0], xs[2], xs[3], xs[4]
				oD, oH, oW := outShape[2], outShape[3], outShape[4]
				pp := oD * oH * oW
				kk := c.KernelSize[0] * c.KernelSize[1] * c.KernelSize[2]
				wd := w.Data()
				// out flat [n, oc, pp] (the graph contract; interleave
				// MatMul's [ocg, n·pp] blocks back to n-major below).
				full := make([]T, n*oc*pp)
				for gi := range g {
					// x group slice [n, icg, inD, inH, inW] contiguous
					xg := make([]T, n*icg*inD*inH*inW)
					for nI := range n {
						for icI := range icg {
							src := x.Data()[(nI*c.InChannels+gi*icg+icI)*inD*inH*inW : (nI*c.InChannels+gi*icg+icI+1)*inD*inH*inW]
							copy(xg[(nI*icg+icI)*inD*inH*inW:(nI*icg+icI+1)*inD*inH*inW], src)
						}
					}
					wg := make([]T, ocg*icg*kk)
					copy(wg, wd[(ocg*gi)*icg*kk:(ocg*gi+ocg)*icg*kk])
					cols, err := im2col3d(xg, n, icg, inD, inH, inW,
						c.KernelSize[0], c.KernelSize[1], c.KernelSize[2],
						c.Stride[0], c.Stride[1], c.Stride[2],
						c.Padding[0], c.Padding[1], c.Padding[2],
						c.Dilation[0], c.Dilation[1], c.Dilation[2], oD, oH, oW)
					if err != nil {
						return err
					}
					wm, err := gotorch.New(wg, ocg, icg*kk)
					if err != nil {
						return err
					}
					cm, err := gotorch.New(cols, icg*kk, n*pp)
					if err != nil {
						return err
					}
					mm, err := gotorch.MatMul(wm, cm)
					if err != nil {
						return err
					}
					// mm rows [ocg, n·pp] → full [n, oc, pp]
					md := mm.Data()
					for o := range ocg {
						src := md[o*n*pp : (o+1)*n*pp]
						for nI := range n {
							copy(full[(nI*oc+ocg*gi+o)*pp:(nI*oc+ocg*gi+o+1)*pp], src[nI*pp:(nI+1)*pp])
						}
					}
				}
				if b != nil {
					bd := b.Data()
					for nI := range n {
						for ocI := range oc {
							dst := full[(nI*oc+ocI)*pp : (nI*oc+ocI+1)*pp]
							for p := range dst {
								dst[p] = tAdd(dst[p], bd[ocI])
							}
						}
					}
				}
				o, nerr := gotorch.New(full, outShape...)
				out = o
				return nerr
			}); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gs := g.Shape()
			n, oD, oH, oW := gs[0], gs[2], gs[3], gs[4]
			if !g.Impl.Contig {
				g = g.Contiguous()
			}
			gd := g.Data()
			xs := x.Shape()
			inD, inH, inW := xs[2], xs[3], xs[4]
			grps := c.Groups
			icg, ocg := c.InChannels/grps, c.OutChannels/grps
			oc := c.OutChannels
			pp := oD * oH * oW
			kk := c.KernelSize[0] * c.KernelSize[1] * c.KernelSize[2]
			// per-group geometry (icg→ocg) for the shared kernels
			geo := &Conv3d[T]{InChannels: icg, OutChannels: ocg, Groups: 1,
				KernelSize: c.KernelSize, Stride: c.Stride,
				Padding: c.Padding, Dilation: c.Dilation}
			gw := make([]T, w.Numel())
			gx := make([]T, x.Numel())
			wd := w.Data()
			for gi := range grps {
				xg := make([]T, n*icg*inD*inH*inW)
				for nI := range n {
					for icI := range icg {
						src := x.Data()[(nI*c.InChannels+gi*icg+icI)*inD*inH*inW : (nI*c.InChannels+gi*icg+icI+1)*inD*inH*inW]
						copy(xg[(nI*icg+icI)*inD*inH*inW:(nI*icg+icI+1)*inD*inH*inW], src)
					}
				}
				wg := make([]T, ocg*icg*kk)
				copy(wg, wd[(ocg*gi)*icg*kk:(ocg*gi+ocg)*icg*kk])
				gg := make([]T, n*ocg*pp)
				for nI := range n {
					for o := range ocg {
						src := gd[(nI*oc+ocg*gi+o)*pp : (nI*oc+ocg*gi+o+1)*pp]
						copy(gg[(nI*ocg+o)*pp:(nI*ocg+o+1)*pp], src)
					}
				}
				xc, err := gotorch.New(xg, n, icg, inD, inH, inW)
				if err != nil {
					return nil, err
				}
				// gw group slice [ocg, icg, kk] → w layout [oc, icg, kk]
				copy(gw[(ocg*gi)*icg*kk:(ocg*gi+ocg)*icg*kk],
					conv3dWeightGrad(gg, xc, geo))
				// gx group slice [n, icg, inD, inH, inW] → scatter to channels
				gxg := conv3dGradInput(wg, gg, n, icg, ocg, inD, inH, inW, oD, oH, oW, geo)
				for nI := range n {
					for icI := range icg {
						dst := gx[(nI*c.InChannels+gi*icg+icI)*inD*inH*inW : (nI*c.InChannels+gi*icg+icI+1)*inD*inH*inW]
						copy(dst, gxg[(nI*icg+icI)*inD*inH*inW:(nI*icg+icI+1)*inD*inH*inW])
					}
				}
			}
			gwt, err := gotorch.New(gw, w.Shape()...)
			if err != nil {
				return nil, err
			}
			gxt, err := gotorch.New(gx, xs...)
			if err != nil {
				return nil, err
			}
			var gb []T
			if b != nil {
				gb = make([]T, oc)
				for nI := range n {
					for ocI := range oc {
						base := (nI*oc + ocI) * pp
						for k := range pp {
							gb[ocI] = tAdd(gb[ocI], gd[base+k])
						}
					}
				}
			}
			if gb == nil {
				return []*gotorch.Tensor[T]{gxt, gwt, nil}, nil
			}
			gbt, err := gotorch.New(gb, oc)
			return []*gotorch.Tensor[T]{gxt, gwt, gbt}, err
		},
		func(ins, tans []*gotorch.Tensor[T], o *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
			var acc *gotorch.Tensor[T]
			if tx := tans[0]; tx != nil {
				h, err := conv3dForward(tx, w, nil, outShape, c)
				if err != nil {
					return nil, err
				}
				acc = h
			}
			if tw := tans[1]; tw != nil {
				h, err := conv3dForward(x, tw, nil, outShape, c)
				if err != nil {
					return nil, err
				}
				if acc != nil {
					h, err = acc.Add(h)
					if err != nil {
						return nil, err
					}
				}
				acc = h
			}
			if len(tans) > 2 && tans[2] != nil {
				h, err := biasTanN(tans[2], o.Shape())
				if err != nil {
					return nil, err
				}
				if acc != nil {
					h, err = acc.Add(h)
					if err != nil {
						return nil, err
					}
				}
				acc = h
			}
			if acc == nil {
				return gotorch.Zeros[T](o.Shape()...)
			}
			return acc, nil
		})
	return body, err
}

// conv3dWeightGrad computes gw [ocg, icg, kD, kH, kW] = Σ_batch g @ xcolᵀ:
// gw[ocI,icI,tap] = Σ_p g[nI,ocI,p]·xcol[(icI,tap),p] with xcol in the
// im2col3d layout [icg·kD·kH·kW, oD·oH·oW] (3-D extension of convWeightGrad).
func conv3dWeightGrad[T gotorch.DType](gd []T, x *gotorch.Tensor[T], c *Conv3d[T]) []T {
	s := x.Shape()
	n, ic, inD, inH, inW := s[0], s[1], s[2], s[3], s[4]
	kD, kH, kW := c.KernelSize[0], c.KernelSize[1], c.KernelSize[2]
	oD := outDim3(inD, kD, c.Stride[0], c.Padding[0], c.Dilation[0])
	oH := outDim3(inH, kH, c.Stride[1], c.Padding[1], c.Dilation[1])
	oW := outDim3(inW, kW, c.Stride[2], c.Padding[2], c.Dilation[2])
	oc := c.OutChannels
	pp := oD * oH * oW
	xd := x.Data()
	xcol, err := im2col3d(xd, n, ic, inD, inH, inW,
		kD, kH, kW, c.Stride[0], c.Stride[1], c.Stride[2],
		c.Padding[0], c.Padding[1], c.Padding[2],
		c.Dilation[0], c.Dilation[1], c.Dilation[2], oD, oH, oW)
	if err != nil {
		return nil
	}
	gw := make([]T, oc*ic*kD*kH*kW)
	// im2col3d interleaves samples into the column dim ([ic·kk, n·pp]), so
	// each tap dot straddles the full column set with per-sample sub-slices.
	for nI := range n {
		for ocI := range oc {
			grow := gd[(nI*oc+ocI)*pp : (nI*oc+ocI+1)*pp]
			for icI := range ic {
				for tap := range kD * kH * kW {
					row := xcol[(icI*kD*kH*kW+tap)*n*pp : (icI*kD*kH*kW+tap+1)*n*pp]
					xr := row[nI*pp : (nI+1)*pp]
					gw[(ocI*ic+icI)*kD*kH*kW+tap] = tAdd(gw[(ocI*ic+icI)*kD*kH*kW+tap], dotT(grow, xr))
				}
			}
		}
	}
	return gw
}

// conv3dGradInput computes the x-gradient of a groups=1 3-D conv: gx[n,ic,
// inD,inH,inW] via the 5-D col2im scatter (each output grad cell fans back to
// its kD·kH·kW input taps weighted by W[oc,ic,tap], summed over oc).
func conv3dGradInput[T gotorch.DType](wg, gg []T, n, ic, oc, inD, inH, inW, oD, oH, oW int, c *Conv3d[T]) []T {
	pp := oD * oH * oW
	kD, kH, kW := c.KernelSize[0], c.KernelSize[1], c.KernelSize[2]
	wd := wg
	gd := gg
	gx := make([]T, n*ic*inD*inH*inW)
	for nI := range n {
		for icI := range ic {
			for z := range oD {
				iz := z*c.Stride[0] - c.Padding[0]
				for y := range oH {
					iy := y*c.Stride[1] - c.Padding[1]
					for xx := range oW {
						ix := xx*c.Stride[2] - c.Padding[2]
						for ocI := range oc {
							gv := gd[(nI*oc+ocI)*pp+z*oH*oW+y*oW+xx]
							for kd := range kD {
								zIn := iz + kd*c.Dilation[0]
								if zIn < 0 || zIn >= inD {
									continue
								}
								for kh := range kH {
									yIn := iy + kh*c.Dilation[1]
									if yIn < 0 || yIn >= inH {
										continue
									}
									for kw := range kW {
										xIn := ix + kw*c.Dilation[2]
										if xIn < 0 || xIn >= inW {
											continue
										}
										gx[((nI*ic+icI)*inD+zIn)*inH*inW+yIn*inW+xIn] = tAdd(gx[((nI*ic+icI)*inD+zIn)*inH*inW+yIn*inW+xIn],
											tMul(gv, wd[(ocI*ic+icI)*kD*kH*kW+kd*kH*kW+kh*kW+kw]))
									}
								}
							}
						}
					}
				}
			}
		}
	}
	return gx
}

// im2col3d unfolds x [n,ic,inD,inH,inW] (nd may be 1 for per-sample calls)
// into columns [(ic,tap), n·oD·oH·oW]; zero padding contributes zeros.
func im2col3d[T gotorch.DType](xd []T, n, ic, inD, inH, inW, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, oD, oH, oW int) ([]T, error) {
	pp := oD * oH * oW
	cols := make([]T, ic*kD*kH*kW*n*pp)
	for nI := range n {
		base := nI * ic * inD * inH * inW
		for z := range oD {
			for y := range oH {
				for xx := range oW {
					outCol := nI*pp + z*oH*oW + y*oW + xx
					for icI := range ic {
						for kd := range kD {
							zIn := z*sD - pD + kd*dD
							if zIn < 0 || zIn >= inD {
								continue
							}
							for kh := range kH {
								yIn := y*sH - pH + kh*dH
								if yIn < 0 || yIn >= inH {
									continue
								}
								for kw := range kW {
									xIn := xx*sW - pW + kw*dW
									if xIn < 0 || xIn >= inW {
										continue // zero pad stays 0
									}
									cols[(((icI*kD+kd)*kH+kh)*kW+kw)*n*pp+outCol] =
										xd[base+(icI*inD+zIn)*inH*inW+yIn*inW+xIn]
								}
							}
						}
					}
				}
			}
		}
	}
	return cols, nil
}

// ConvTranspose3d is the strided transposed 3-D convolution
// (torch/nn/modules/conv.py ConvTranspose3d, conv.py:1210; forward
// conv.py:1361). 尺寸公式（conv.py docstring 1277-1286）：
// D_out = (D_in−1)·s − 2p + d·(k−1) + outputPadding + 1 per dim.
// weight [inC, outC/groups, kD, kH, kW]（torch order）。
// forward is the conv2d x-gradient path: the k³ tap loop contracts into a
// row-axpy GEMM (convGradInput3d, the conv_fast.go col2im mechanism
// generalized to 3 dims — inherits the colAxpyF32 SIMD hook), so dilation
// rides the tap offsets for free. outputPadding widens one output edge;
// those cells receive no taps (torch semantics).
type ConvTranspose3d[T gotorch.DType] struct {
	Module[T]
	InChannels, OutChannels int
	Groups                  int
	KernelSize              [3]int
	Stride                  [3]int
	Padding                 [3]int
	Dilation                [3]int
	OutputPadding           [3]int

	weight *gotorch.Tensor[T]
	bias   *gotorch.Tensor[T]
}

// NewConvTranspose3d builds the transposed conv. outputPadding[d] must be
// smaller than stride[d] or dilation[d] (torch _output_padding 约束).
func NewConvTranspose3d[T gotorch.DType](inChannels, outChannels int, kernel, stride, padding, dilation, outputPadding [3]int, bias bool, groups int) (*ConvTranspose3d[T], error) {
	for _, d := range dilation {
		if d < 1 {
			return nil, fmt.Errorf("nn: conv_transpose3d dilation must be ≥1, got %v", dilation)
		}
	}
	if err := validateGroups("conv_transpose3d", groups, inChannels, outChannels); err != nil {
		return nil, err
	}
	for d, op := range outputPadding {
		if op < 0 {
			return nil, fmt.Errorf("nn: conv_transpose3d output_padding must be ≥0, got %v", outputPadding)
		}
		if op >= stride[d] && op >= dilation[d] {
			return nil, fmt.Errorf("nn: conv_transpose3d output padding must be smaller than either stride or dilation, got output_padding[%d]=%d stride=%d dilation=%d", d, op, stride[d], dilation[d])
		}
	}
	c := &ConvTranspose3d[T]{
		InChannels: inChannels, OutChannels: outChannels, Groups: groups,
		KernelSize: kernel, Stride: stride, Padding: padding,
		Dilation: dilation, OutputPadding: outputPadding,
	}
	ocg := outChannels / groups
	w, err := gotorch.New(make([]T, inChannels*ocg*kernel[0]*kernel[1]*kernel[2]),
		inChannels, ocg, kernel[0], kernel[1], kernel[2])
	if err != nil {
		return nil, fmt.Errorf("nn: conv_transpose3d weight: %w", err)
	}
	if err := initx.KaimingUniform_(w, math.Sqrt(5)); err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	c.weight = w
	c.Module.syncSelf = any(c).(paramSyncer[T])
	if err := c.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		fanIn := inChannels * kernel[0] * kernel[1] * kernel[2]
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv_transpose3d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		initx.Uniform_(b, -bound, bound)
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		c.bias = b
		if err := c.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// Weight exposes the parameters.
func (c *ConvTranspose3d[T]) Weight() *gotorch.Tensor[T] { return c.weight }

// Bias exposes the parameters.
func (c *ConvTranspose3d[T]) Bias() *gotorch.Tensor[T] { return c.bias }

// outTDim3 computes one transposed output dim (torch conv.py:1277-1280):
// (in−1)·s − 2p + d·(k−1) + outputPadding + 1.
func (c *ConvTranspose3d[T]) outTDim3(in, k, s, p, d, op int) int {
	return (in-1)*s - 2*p + d*(k-1) + op + 1
}

// Forward computes the transposed 3-D convolution on x [N,inC,D,H,W]:
// out[n,oc,z,y,x] += x[n,ic,i,j,k]·W[ic,oc,kd,kh,kw] where
// i·sD−pD+kd·dD=z, j·sH−pH+kh·dH=y, k·sW−pW+kw·dW=x. One Custom node
// carries all three gradients. groups>1: group g's input channels
// [g·icg:(g+1)·icg] produce output channels [g·ocg:(g+1)·ocg] (torch
// semantics), per-group GEMM slices concatenated along out channels.
func (c *ConvTranspose3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	if len(s) != 5 || s[1] != c.InChannels {
		return nil, fmt.Errorf("nn: conv_transpose3d expects [N,%d,D,H,W], got %v", c.InChannels, s)
	}
	n, inC, inD, inH, inW := s[0], s[1], s[2], s[3], s[4]
	oD := c.outTDim3(inD, c.KernelSize[0], c.Stride[0], c.Padding[0], c.Dilation[0], c.OutputPadding[0])
	oH := c.outTDim3(inH, c.KernelSize[1], c.Stride[1], c.Padding[1], c.Dilation[1], c.OutputPadding[1])
	oW := c.outTDim3(inW, c.KernelSize[2], c.Stride[2], c.Padding[2], c.Dilation[2], c.OutputPadding[2])
	if oD <= 0 || oH <= 0 || oW <= 0 {
		return nil, fmt.Errorf("nn: conv_transpose3d output %v for input %v", []int{oD, oH, oW}, s)
	}
	outShape := []int{n, c.OutChannels, oD, oH, oW}
	w, b := c.weight, c.bias
	inputs := []*gotorch.Tensor[T]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	// kern is the shared (x, w, b)-kernel: the forward runs it on the
	// primals, the jvp rule on the tangents (线性算子切线 = 同核作用于切线).
	kern := func(xx, ww, bb *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
		// transposed forward ≡ conv3d x-gradient via convGradInput3d
		// (GEMM + col2im; see the kernel comment in conv_fast.go). The
		// torch weight order [ic, oc/groups, kD·kH·kW] is exactly
		// convGradInput3d's (ci·R+r)·kk+tap with C=ocg, R=icg, so wd is
		// used without reordering; src=x, dst=out.
		g := c.Groups
		icg, ocg := c.InChannels/g, c.OutChannels/g
		kk := c.KernelSize[0] * c.KernelSize[1] * c.KernelSize[2]
		dhw := inD * inH * inW
		opp := oD * oH * oW
		wd := ww.Data()
		xd := xx.Data()
		var out []T
		for gi := range g {
			// per-group slices: x channels [gi·icg…], out channels [gi·ocg…]
			xg := make([]T, n*icg*dhw)
			for nI := range n {
				for icI := range icg {
					copy(xg[(nI*icg+icI)*dhw:(nI*icg+icI+1)*dhw],
						xd[(nI*inC+gi*icg+icI)*dhw:(nI*inC+gi*icg+icI+1)*dhw])
				}
			}
			wg := make([]T, icg*ocg*kk)
			for icI := range icg {
				copy(wg[icI*ocg*kk:(icI+1)*ocg*kk],
					wd[(gi*icg+icI)*ocg*kk:(gi*icg+icI+1)*ocg*kk])
			}
			og := convGradInput3d(wg, xg, n, ocg, icg,
				oD, oH, oW, inD, inH, inW,
				c.KernelSize[0], c.KernelSize[1], c.KernelSize[2],
				c.Stride[0], c.Stride[1], c.Stride[2],
				c.Padding[0], c.Padding[1], c.Padding[2],
				c.Dilation[0], c.Dilation[1], c.Dilation[2])
			if out == nil {
				out = make([]T, n*c.OutChannels*opp)
			}
			for nI := range n {
				for o := range ocg {
					copy(out[(nI*c.OutChannels+gi*ocg+o)*opp:(nI*c.OutChannels+gi*ocg+o+1)*opp],
						og[(nI*ocg+o)*opp:(nI*ocg+o+1)*opp])
				}
			}
		}
		if bb != nil {
			bd := bb.Data()
			for ni := range n {
				for oc := range c.OutChannels {
					base := (ni*c.OutChannels + oc) * opp
					for k := range opp {
						out[base+k] = tAdd(out[base+k], bd[oc])
					}
				}
			}
		}
		return gotorch.New(out, outShape...)
	}
	return gotorch.CustomJVP("nn.ConvTranspose3d", inputs,
		func() (*gotorch.Tensor[T], error) { return kern(x, w, b) },
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd := g.Data()
			wd := w.Data()
			xd := x.Data()
			kD, kH, kW := c.KernelSize[0], c.KernelSize[1], c.KernelSize[2]
			sD, sH, sW := c.Stride[0], c.Stride[1], c.Stride[2]
			pD, pH, pW := c.Padding[0], c.Padding[1], c.Padding[2]
			dD, dH, dW := c.Dilation[0], c.Dilation[1], c.Dilation[2]
			hw := inD * inH * inW
			opp := oD * oH * oW
			ocg := c.OutChannels / c.Groups
			gx := make([]T, x.Numel())
			gw := make([]T, w.Numel())
			var gb []T
			if b != nil {
				gb = make([]T, c.OutChannels)
			}
			// transpose of the forward GEMM: per (input, tap) gather from the
			// output cells each tap reaches, restricted to the group-local
			// out channels (output_padding 边带不进 tap，梯度按 torch 语义丢弃)
			for ni := range n {
				for ic := range inC {
					gi := ic / (c.InChannels / c.Groups)
					for i := range inD {
						for j := range inH {
							for k := range inW {
								wBase := (ic * ocg) * kD * kH * kW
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
											gIdx := (ni*c.OutChannels + gi*ocg) * opp
											xIdx := (ni*inC+ic)*hw + i*inH*inW + j*inW + k
											for ocL := range ocg {
												gv := gd[gIdx+ocL*opp+z*oH*oW+y*oW+xo]
												wv := wd[wBase+ocL*kD*kH*kW+kd*kH*kW+kh*kW+kw]
												gx[xIdx] = tAdd(gx[xIdx], tMul(gv, wv))
												gw[wBase+ocL*kD*kH*kW+kd*kH*kW+kh*kW+kw] = tAdd(gw[wBase+ocL*kD*kH*kW+kd*kH*kW+kh*kW+kw], tMul(gv, xd[xIdx]))
											}
										}
									}
								}
							}
						}
					}
				}
			}
			if b != nil {
				for ni := range n {
					for oc := range c.OutChannels {
						base := (ni*c.OutChannels + oc) * opp
						for k := range opp {
							gb[oc] = tAdd(gb[oc], gd[base+k])
						}
					}
				}
			}
			gxt, err := gotorch.New(gx, s...)
			if err != nil {
				return nil, err
			}
			gwt, err := gotorch.New(gw, w.Shape()...)
			if err != nil {
				return nil, err
			}
			if gb == nil {
				return []*gotorch.Tensor[T]{gxt, gwt, nil}, nil
			}
			gbt, err := gotorch.New(gb, c.OutChannels)
			return []*gotorch.Tensor[T]{gxt, gwt, gbt}, err
		},
		func(ins, tans []*gotorch.Tensor[T], o *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
			var acc *gotorch.Tensor[T]
			if tx := tans[0]; tx != nil {
				h, err := kern(tx, w, nil)
				if err != nil {
					return nil, err
				}
				acc = h
			}
			if tw := tans[1]; tw != nil {
				h, err := kern(x, tw, nil)
				if err != nil {
					return nil, err
				}
				if acc != nil {
					h, err = acc.Add(h)
					if err != nil {
						return nil, err
					}
				}
				acc = h
			}
			if len(tans) > 2 && tans[2] != nil {
				h, err := biasTanN(tans[2], o.Shape())
				if err != nil {
					return nil, err
				}
				if acc != nil {
					h, err = acc.Add(h)
					if err != nil {
						return nil, err
					}
				}
				acc = h
			}
			if acc == nil {
				return gotorch.Zeros[T](o.Shape()...)
			}
			return acc, nil
		})
}

// Conv1d reuses the Conv2d im2col pipeline with H=1: unsqueeze the [N,C,L]
// input to [N,C,1,L], run the 2-D kernel [1,kW], squeeze back
// (torch/nn/modules/conv.py Conv1d). Weight [outC, inC/groups, kW]; init
// matches Conv2d (kaiming_uniform_ a=√5, bias U(±1/√fan_in)).
type Conv1d[T gotorch.DType] struct {
	Module[T]
	InChannels, OutChannels int
	Groups                  int
	KernelSize              int
	Stride                  int
	Padding                 int
	Dilation                int

	weight *gotorch.Tensor[T]
	bias   *gotorch.Tensor[T]
}

// NewConv1d builds a C_in→C_out temporal conv.
func NewConv1d[T gotorch.DType](inChannels, outChannels, kernel, stride, padding, dilation int, bias bool, groups int) (*Conv1d[T], error) {
	if err := validateGroups("conv1d", groups, inChannels, outChannels); err != nil {
		return nil, err
	}
	c := &Conv1d[T]{
		InChannels: inChannels, OutChannels: outChannels, Groups: groups,
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation,
	}
	w, err := gotorch.New(make([]T, outChannels*(inChannels/groups)*kernel), outChannels, inChannels/groups, kernel)
	if err != nil {
		return nil, fmt.Errorf("nn: conv1d weight: %w", err)
	}
	if err := initx.KaimingUniform_(w, math.Sqrt(5)); err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	c.weight = w
	c.Module.syncSelf = any(c).(paramSyncer[T])
	if err := c.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		fanIn := (inChannels / groups) * kernel
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv1d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		initx.Uniform_(b, -bound, bound)
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		c.bias = b
		if err := c.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// Weight exposes the parameters.
func (c *Conv1d[T]) Weight() *gotorch.Tensor[T] { return c.weight }

// setWeightTensor re-points the plain weight field (nn utils Remove* hook).
func (c *Conv1d[T]) setWeightTensor(w *gotorch.Tensor[T]) { c.weight = w }

func (c *Conv1d[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	switch name {
	case "weight":
		c.weight = t
	case "bias":
		c.bias = t
	}
}

// Bias exposes the parameters.
func (c *Conv1d[T]) Bias() *gotorch.Tensor[T] { return c.bias }

// Forward runs the 1-D cross-correlation on x [N,C,L] (or [N,C,1,L]):
// unsqueeze to [N,C,1,L], reuse the Conv2d im2col kernel with [1,kW] weights,
// squeeze back. c.weight/c.bias are passed directly, so their gradients land
// on the registered parameters.
func (c *Conv1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	w, err := c.Module.effWeight(c.weight)
	if err != nil {
		return nil, err
	}
	s := x.Shape()
	var x4 *gotorch.Tensor[T]
	switch {
	case len(s) == 3:
		x4, err = x.Unsqueeze(2)
	case len(s) == 4 && s[2] == 1:
		x4 = x
	default:
		return nil, fmt.Errorf("nn: conv1d expects [N,C,L], got %v", s)
	}
	if err != nil {
		return nil, err
	}
	geometry := &Conv2d[T]{
		InChannels: c.InChannels, OutChannels: c.OutChannels, Groups: c.Groups,
		KernelSize: [2]int{1, c.KernelSize}, Stride: [2]int{1, c.Stride},
		Padding: [2]int{0, c.Padding}, Dilation: [2]int{1, c.Dilation},
	}
	outShape, err := geometry.convGeometry(x4)
	if err != nil {
		return nil, err
	}
	out, err := conv2dForward(x4, w, c.bias, outShape, geometry)
	if err != nil {
		return nil, err
	}
	return out.Squeeze(2)
}

// ConvTranspose2d is the strided transposed 2-D convolution
// (torch/nn/modules/conv.py ConvTranspose2d). The forward is the conv2d
// x-gradient path (W_col @ gcol through convGradInput, k² folded into the
// GEMM, col2im scatter retained); 尺寸公式（torch ConvTranspose2d forward）
// H_out = (H−1)·s − 2p + d·(k−1) + outputPadding + 1；groups=1 only.
type ConvTranspose2d[T gotorch.DType] struct {
	Module[T]
	InChannels, OutChannels int
	KernelSize              [2]int
	Stride                  [2]int
	Padding                 [2]int
	Dilation                [2]int
	OutputPadding           [2]int

	weight *gotorch.Tensor[T] // [inC, outC, kH, kW] (torch order)
	bias   *gotorch.Tensor[T]
}

// NewConvTranspose2d builds the transposed conv. outputPadding[h] must be
// smaller than stride[h] or dilation[h]（torch _output_padding 约束，构造
// 时校验；torch 在 forward 报错，语义一致）。
func NewConvTranspose2d[T gotorch.DType](inChannels, outChannels int, kernel, stride, padding, dilation, outputPadding [2]int, bias bool) (*ConvTranspose2d[T], error) {
	for _, d := range dilation {
		if d < 1 {
			return nil, fmt.Errorf("nn: conv_transpose2d dilation must be ≥1, got %v", dilation)
		}
	}
	for h, op := range outputPadding {
		if op < 0 {
			return nil, fmt.Errorf("nn: conv_transpose2d output_padding must be ≥0, got %v", outputPadding)
		}
		if op >= stride[h] && op >= dilation[h] {
			return nil, fmt.Errorf("nn: conv_transpose2d output padding must be smaller than either stride or dilation, got output_padding[%d]=%d stride=%d dilation=%d", h, op, stride[h], dilation[h])
		}
	}
	c := &ConvTranspose2d[T]{
		InChannels: inChannels, OutChannels: outChannels,
		KernelSize: kernel, Stride: stride, Padding: padding,
		Dilation: dilation, OutputPadding: outputPadding,
	}
	// torch stores transposed weights as [inC, outC/groups, kH, kW]
	w, err := gotorch.New(make([]T, inChannels*outChannels*kernel[0]*kernel[1]), inChannels, outChannels, kernel[0], kernel[1])
	if err != nil {
		return nil, fmt.Errorf("nn: conv_transpose2d weight: %w", err)
	}
	if err := initx.KaimingUniform_(w, math.Sqrt(5)); err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	c.weight = w
	c.Module.syncSelf = any(c).(paramSyncer[T])
	if err := c.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		fanIn := inChannels * kernel[0] * kernel[1]
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv_transpose2d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		initx.Uniform_(b, -bound, bound)
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		c.bias = b
		if err := c.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// Weight exposes the parameters.
func (c *ConvTranspose2d[T]) Weight() *gotorch.Tensor[T] { return c.weight }

// Bias exposes the parameters.
func (c *ConvTranspose2d[T]) Bias() *gotorch.Tensor[T] { return c.bias }

// outTDim computes one transposed output dim (torch conv.py formula):
// (in−1)·s − 2p + d·(k−1) + outputPadding + 1.
func (c *ConvTranspose2d[T]) outTDim(in, k, s, p, d, op int) int {
	return (in-1)*s - 2*p + d*(k-1) + op + 1
}

// Forward computes the transposed convolution on x [N,inC,H,W]:
// out[n,oc,y,x] = Σ_{ic,kh,kw} x[n,ic,i,j]·W[ic,oc,kh,kw] where
// i·s−p+kh=y, j·s−p+kw=x. One Custom node carries all three gradients.
func (c *ConvTranspose2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	if len(s) != 4 || s[1] != c.InChannels {
		return nil, fmt.Errorf("nn: conv_transpose2d expects [N,%d,H,W], got %v", c.InChannels, s)
	}
	n, inC, inH, inW := s[0], s[1], s[2], s[3]
	oH := c.outTDim(inH, c.KernelSize[0], c.Stride[0], c.Padding[0], c.Dilation[0], c.OutputPadding[0])
	oW := c.outTDim(inW, c.KernelSize[1], c.Stride[1], c.Padding[1], c.Dilation[1], c.OutputPadding[1])
	if oH <= 0 || oW <= 0 {
		return nil, fmt.Errorf("nn: conv_transpose2d output %dx%d for input %v", oH, oW, s)
	}
	outShape := []int{n, c.OutChannels, oH, oW}
	w, b := c.weight, c.bias
	inputs := []*gotorch.Tensor[T]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	gotorch.TraceAttrs("k", append([]int{}, c.KernelSize[:]...),
		"s", append([]int{}, c.Stride[:]...), "p", append([]int{}, c.Padding[:]...),
		"d", append([]int{}, c.Dilation[:]...), "group", int64(1),
		"op", append([]int{}, c.OutputPadding[:]...))
	gotorch.TracePause()
	// transposed forward ≡ conv2d x-gradient via convGradInput (GEMM +
	// col2im; see the kernel comment in conv_fast.go). kern is the shared
	// (x, w, b)-kernel: the forward runs it on the primals, the jvp rule on
	// the tangents (线性算子切线 = 同核作用于切线，jvpConvTangent 先例).
	kern := func(xx, ww, bb *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
		// 设备驻留输入走 GPU 分发（数据侧宿主输入自动 H2D；JVP 切线
		// 同核路由）。CPU 路径位级不动。
		if xx.Impl.Dev != nil || ww.Impl.Dev != nil {
			out, err := convTransposeGPU(xx, ww, bb, n, inC, inH, inW,
				c.OutChannels, oH, oW, c.KernelSize, c.Stride, c.Padding,
				c.Dilation, c.OutputPadding, outShape)
			if err != nil {
				return nil, err
			}
			return out, nil
		}
		// The torch weight order [ic, oc, kH, kW] is exactly
		// convGradInput's (ci·R+r)·kk+tap with C=oc, R=ic, so wd is used
		// without reordering. src=x [inH,inW], dst=out [oH,oW].
		out := convGradInput(ww.Data(), xx.Data(), n, c.OutChannels, c.InChannels,
			oH, oW, inH, inW, c.KernelSize[0], c.KernelSize[1],
			c.Stride[0], c.Stride[1], c.Padding[0], c.Padding[1], c.Dilation[0], c.Dilation[1])
		if bb != nil {
			bd := bb.Data()
			for ni := range n {
				for oc := range c.OutChannels {
					base := (ni*c.OutChannels + oc) * oH * oW
					for k := range oH * oW {
						out[base+k] = tAdd(out[base+k], bd[oc])
					}
				}
			}
		}
		return gotorch.New(out, outShape...)
	}
	body, err := gotorch.CustomJVP("nn.ConvTranspose2d", inputs,
		func() (*gotorch.Tensor[T], error) {
			defer gotorch.TraceResume() // capture of THIS Custom node happens after the body returns
			return kern(x, w, b)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			kH, kW := c.KernelSize[0], c.KernelSize[1]
			sH, sW := c.Stride[0], c.Stride[1]
			pH, pW := c.Padding[0], c.Padding[1]
			dH, dW := c.Dilation[0], c.Dilation[1]
			hw := inH * inW
			// 设备驻留梯度走 GPU 分发（gTF 断言限定 float32）；驻留而
			// 钩子缺失 → 显式报错（无 CPU 回落路径）。output_padding 加
			// 宽的边带不进任何 tap，梯度按 torch 语义丢弃（内核无需 op）。
			// Data() 在驻留张量上 panic，CPU 路径变量须在其后取。
			if g.Impl.Dev != nil {
				gx, gw2, gb2, err := convTransposeGPUBackward(g, x, w,
					n, inC, inH, inW, c.OutChannels, oH, oW,
					kH, kW, sH, sW, pH, pW, dH, dW, b != nil)
				if err != nil {
					return nil, err
				}
				var gbt *gotorch.Tensor[T]
				if gb2 != nil {
					gbt = any(gb2).(*gotorch.Tensor[T])
				}
				return []*gotorch.Tensor[T]{any(gx).(*gotorch.Tensor[T]), any(gw2).(*gotorch.Tensor[T]), gbt}, nil
			}
			gd := g.Data()
			wd := w.Data()
			xd := x.Data()
			gx := make([]T, x.Numel())
			gw := make([]T, w.Numel())
			var gb []T
			if b != nil {
				gb = make([]T, c.OutChannels)
			}
			// transpose of the forward scatter: gather from the output cells
			// each input tap reaches（dilation 进 tap 偏移；output_padding 加
			// 宽的输出边带不进任何 tap，其梯度按 torch 语义丢弃）
			for ni := range n {
				for ic := range inC {
					for i := range inH {
						for j := range inW {
							wBase := (ic * c.OutChannels) * kH * kW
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
									gIdx := (ni*c.OutChannels)*oH*oW + y*oW + xo
									xIdx := (ni*inC+ic)*hw + i*inW + j
									for oc := range c.OutChannels {
										gv := gd[gIdx+oc*oH*oW]
										acc := tMul(gv, wd[wBase+oc*kH*kW+kh*kW+kw])
										gx[xIdx] = tAdd(gx[xIdx], acc)
										gw[wBase+oc*kH*kW+kh*kW+kw] = tAdd(gw[wBase+oc*kH*kW+kh*kW+kw], tMul(gv, xd[xIdx]))
									}
								}
							}
						}
					}
				}
			}
			if b != nil {
				for ni := range n {
					for oc := range c.OutChannels {
						base := (ni*c.OutChannels + oc) * oH * oW
						for k := range oH * oW {
							gb[oc] = tAdd(gb[oc], gd[base+k])
						}
					}
				}
			}
			gxt, err := gotorch.New(gx, s...)
			if err != nil {
				return nil, err
			}
			gwt, err := gotorch.New(gw, w.Shape()...)
			if err != nil {
				return nil, err
			}
			if gb == nil {
				return []*gotorch.Tensor[T]{gxt, gwt, nil}, nil
			}
			gbt, err := gotorch.New(gb, c.OutChannels)
			return []*gotorch.Tensor[T]{gxt, gwt, gbt}, err
		},
		func(ins, tans []*gotorch.Tensor[T], o *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
			var acc *gotorch.Tensor[T]
			if tx := tans[0]; tx != nil {
				h, err := kern(tx, w, nil)
				if err != nil {
					return nil, err
				}
				acc = h
			}
			if tw := tans[1]; tw != nil {
				h, err := kern(x, tw, nil)
				if err != nil {
					return nil, err
				}
				if acc != nil {
					h, err = acc.Add(h)
					if err != nil {
						return nil, err
					}
				}
				acc = h
			}
			if len(tans) > 2 && tans[2] != nil {
				h, err := biasTanN(tans[2], o.Shape())
				if err != nil {
					return nil, err
				}
				if acc != nil {
					h, err = acc.Add(h)
					if err != nil {
						return nil, err
					}
				}
				acc = h
			}
			if acc == nil {
				return gotorch.Zeros[T](o.Shape()...)
			}
			return acc, nil
		})
	return body, err
}

// convTransposeGPU 驻留输入的 ConvTranspose2d 前向分发（nn.Conv2d
// gpuDispatch 先例）：经 GPUHook 走 gather 内核；仅 f32。
func convTransposeGPU[T gotorch.DType](x, w, b *gotorch.Tensor[T],
	n, inC, inH, inW, outC, oH, oW int,
	k, s, p, d, op [2]int, outShape []int) (*gotorch.Tensor[T], error) {
	xf, ok := any(x).(*gotorch.Tensor[float32])
	wf, okW := any(w).(*gotorch.Tensor[float32])
	if !ok || !okW {
		return nil, fmt.Errorf("nn: conv_transpose2d: device residency only supported for float32")
	}
	var bf *gotorch.Tensor[float32]
	if b != nil {
		bf, ok = any(b).(*gotorch.Tensor[float32])
		if !ok {
			return nil, fmt.Errorf("nn: conv_transpose2d: device residency only supported for float32")
		}
	}
	if gotorch.GPUHook == nil || gotorch.GPUHook.ConvTranspose2DForward == nil {
		return nil, fmt.Errorf("nn: conv_transpose2d: resident input requires the gotorch/gpu package")
	}
	o, handled, err := gotorch.GPUHook.ConvTranspose2DForward(xf, wf, bf,
		n, inC, inH, inW, outC, oH, oW,
		k[0], k[1], s[0], s[1], p[0], p[1], d[0], d[1], op[0], op[1])
	if err != nil {
		return nil, err
	}
	if !handled {
		return nil, fmt.Errorf("nn: conv_transpose2d: gpu hook did not handle resident input")
	}
	return any(o).(*gotorch.Tensor[T]), nil
}

// convTransposeGPUBackward 驻留梯度的 ConvTranspose2d 反向分发；返回
// (dx, dw, db)——db 为 nil 当 withBias=false（驻留约定：上游 loss 产
// 驻留梯度，训练链真实形态）。
func convTransposeGPUBackward[T gotorch.DType](g, x, w *gotorch.Tensor[T],
	n, inC, inH, inW, outC, oH, oW, kH, kW, sH, sW, pH, pW, dH, dW int, withBias bool) (*gotorch.Tensor[T], *gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	gf, ok := any(g).(*gotorch.Tensor[float32])
	wf, okW := any(w).(*gotorch.Tensor[float32])
	xf, okX := any(x).(*gotorch.Tensor[float32])
	if !ok || !okW || !okX {
		return nil, nil, nil, fmt.Errorf("nn: conv_transpose2d: device residency only supported for float32")
	}
	if gotorch.GPUHook == nil || gotorch.GPUHook.ConvTranspose2DBackward == nil {
		return nil, nil, nil, fmt.Errorf("nn: conv_transpose2d: resident grad requires the gotorch/gpu package")
	}
	dx, dw, db, handled, err := gotorch.GPUHook.ConvTranspose2DBackward(xf, wf, gf,
		n, inC, inH, inW, outC, oH, oW, kH, kW, sH, sW, pH, pW, dH, dW, withBias)
	if err != nil {
		return nil, nil, nil, err
	}
	if !handled {
		return nil, nil, nil, fmt.Errorf("nn: conv_transpose2d: gpu hook did not handle resident grad")
	}
	var gdb *gotorch.Tensor[T]
	if db != nil {
		gdb = any(db).(*gotorch.Tensor[T])
	}
	return any(dx).(*gotorch.Tensor[T]), any(dw).(*gotorch.Tensor[T]), gdb, nil
}

// ConvTranspose1d is the strided transposed 1-D convolution module
// (torch/nn/modules/conv.py ConvTranspose1d): a parameter-carrying shell
// over the root ConvTranspose1d kernel (analytic col2im-style scatter,
// pinned against torch 2.12.1). Weight follows the torch transposed-conv
// layout [inC, outC/groups, k]; groups>1 supported; output length
// (L−1)·s − 2p + d·(k−1) + outputPadding + 1.
type ConvTranspose1d[T gotorch.DType] struct {
	Module[T]
	InChannels, OutChannels int
	KernelSize              int
	Stride                  int
	Padding                 int
	Dilation                int
	OutputPadding           int
	Groups                  int

	weight *gotorch.Tensor[T] // [inC, outC/groups, k] (torch order)
	bias   *gotorch.Tensor[T]
}

// NewConvTranspose1d builds the transposed 1-D conv. outputPadding must be
// smaller than stride or dilation（torch _output_padding 约束）.
func NewConvTranspose1d[T gotorch.DType](inChannels, outChannels, kernel, stride, padding, dilation, outputPadding, groups int, bias bool) (*ConvTranspose1d[T], error) {
	if err := validateGroups("conv_transpose1d", groups, inChannels, outChannels); err != nil {
		return nil, err
	}
	if dilation < 1 {
		return nil, fmt.Errorf("nn: conv_transpose1d dilation must be ≥1, got %d", dilation)
	}
	if outputPadding < 0 {
		return nil, fmt.Errorf("nn: conv_transpose1d output_padding must be ≥0, got %d", outputPadding)
	}
	if outputPadding >= stride && outputPadding >= dilation {
		return nil, fmt.Errorf("nn: conv_transpose1d output padding must be smaller than either stride or dilation, got output_padding=%d stride=%d dilation=%d", outputPadding, stride, dilation)
	}
	c := &ConvTranspose1d[T]{
		InChannels: inChannels, OutChannels: outChannels, Groups: groups,
		KernelSize: kernel, Stride: stride, Padding: padding,
		Dilation: dilation, OutputPadding: outputPadding,
	}
	// torch stores transposed weights as [inC, outC/groups, k]
	w, err := gotorch.New(make([]T, inChannels*(outChannels/groups)*kernel), inChannels, outChannels/groups, kernel)
	if err != nil {
		return nil, fmt.Errorf("nn: conv_transpose1d weight: %w", err)
	}
	if err := initx.KaimingUniform_(w, math.Sqrt(5)); err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	c.weight = w
	c.Module.syncSelf = any(c).(paramSyncer[T])
	if err := c.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		fanIn := (inChannels / groups) * kernel
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv_transpose1d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		initx.Uniform_(b, -bound, bound)
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		c.bias = b
		if err := c.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// Weight exposes the parameters.
func (c *ConvTranspose1d[T]) Weight() *gotorch.Tensor[T] { return c.weight }

// Bias exposes the parameters.
func (c *ConvTranspose1d[T]) Bias() *gotorch.Tensor[T] { return c.bias }

// Forward runs the transposed 1-D convolution on x [N,inC,L] through the
// root kernel (gradients land on the registered parameters).
func (c *ConvTranspose1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	if len(s) != 3 || s[1] != c.InChannels {
		return nil, fmt.Errorf("nn: conv_transpose1d expects [N,%d,L], got %v", c.InChannels, s)
	}
	return gotorch.ConvTranspose1d(x, c.weight, c.bias, c.Stride, c.Padding, c.Dilation, c.OutputPadding, c.Groups)
}

func (c *ConvTranspose2d[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	switch name {
	case "weight":
		c.weight = t
	case "bias":
		c.bias = t
	}
}

func (c *ConvTranspose1d[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	switch name {
	case "weight":
		c.weight = t
	case "bias":
		c.bias = t
	}
}

func (c *ConvTranspose3d[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	switch name {
	case "weight":
		c.weight = t
	case "bias":
		c.bias = t
	}
}
