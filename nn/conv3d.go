package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Conv3d is the 5-D im2col+MatMul transcription of torch/nn/modules/conv.py
// Conv3d (conv.py:568 class Conv3d; forward conv.py:734):
// weight [outC, inC/groups, kD, kH, kW], stride/padding/dilation per dim,
// zero padding. groups=1 only (torch supports groups; deferred). One Custom
// node computes gx/gw/gb (inputs [x, w, b]); bias otherwise joins through
// the plain broadcast Add path like Conv2d.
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
// kaiming_uniform_(weight, a=√5), bias U(±1/√fan_in), fan_in on the full
// inC·kD·kH·kW (groups=1).
func NewConv3d[T gotorch.DType](inChannels, outChannels int, kernel, stride, padding, dilation [3]int, bias bool) (*Conv3d[T], error) {
	if err := validateGroups("conv3d", 1, inChannels, outChannels); err != nil {
		return nil, err
	}
	c := &Conv3d[T]{
		InChannels: inChannels, OutChannels: outChannels, Groups: 1,
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation,
	}
	for d, k := range kernel {
		if k <= 0 {
			return nil, fmt.Errorf("nn: conv3d kernel[%d] must be ≥1, got %v", d, kernel)
		}
	}
	wd := make([]T, outChannels*inChannels*kernel[0]*kernel[1]*kernel[2])
	w, err := gotorch.New(wd, outChannels, inChannels, kernel[0], kernel[1], kernel[2])
	if err != nil {
		return nil, fmt.Errorf("nn: conv3d weight: %w", err)
	}
	if err := KaimingUniform_(w, math.Sqrt(5)); err != nil { // conv.py: a=math.sqrt(5)
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	c.weight = w
	if err := c.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	if bias {
		fanIn := inChannels * kernel[0] * kernel[1] * kernel[2]
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv3d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		fillUniform_(b, fromF64[T](-bound), fromF64[T](bound))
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

// Weight/Bias expose the parameters.
func (c *Conv3d[T]) Weight() *gotorch.Tensor[T] { return c.weight }
func (c *Conv3d[T]) Bias() *gotorch.Tensor[T]   { return c.bias }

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
	outShape, err := c.convGeometry3(x)
	if err != nil {
		return nil, err
	}
	return conv3dForward(x, c.weight, c.bias, outShape, c)
}

// conv3dForward is the Conv3d kernel. im2col builds [icg·kD·kH·kW,
// n·oD·oH·oW] columns (task spec layout [N, oD·oH·oW, ic·kD·kH·kW] transposed
// to reuse the root MatMul on [oc, ic·k] @ [ic·k, n·pp]); backward scatters
// through col2im-style taps. groups=1 only.
func conv3dForward[T gotorch.DType](x, w, b *gotorch.Tensor[T], outShape []int, c *Conv3d[T]) (*gotorch.Tensor[T], error) {
	inputs := []*gotorch.Tensor[T]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	return gotorch.Custom("nn.Conv3d", inputs,
		func() (*gotorch.Tensor[T], error) {
			var out *gotorch.Tensor[T]
			if err := gotorch.NoGrad(func() error {
				xs := x.Shape()
				n, inD, inH, inW := xs[0], xs[2], xs[3], xs[4]
				ic, oc := c.InChannels, c.OutChannels
				oD, oH, oW := outShape[2], outShape[3], outShape[4]
				pp := oD * oH * oW
				kD, kH, kW := c.KernelSize[0], c.KernelSize[1], c.KernelSize[2]
				sD, sH, sW := c.Stride[0], c.Stride[1], c.Stride[2]
				pD, pH, pW := c.Padding[0], c.Padding[1], c.Padding[2]
				dD, dH, dW := c.Dilation[0], c.Dilation[1], c.Dilation[2]
				// im2col: rows [ic, kD, kH, kW] × cols n·pp (zeros where the
				// tap lands in padding), then W[oc, ic·k] @ cols.
				cols, err := im2col3d(x.Data(), n, ic, inD, inH, inW,
					kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, oD, oH, oW)
				if err != nil {
					return err
				}
				wm, err := gotorch.New(w.Data(), oc, ic*kD*kH*kW)
				if err != nil {
					return err
				}
				cm, err := gotorch.New(cols, ic*kD*kH*kW, n*pp)
				if err != nil {
					return err
				}
				mm, err := gotorch.MatMul(wm, cm)
				if err != nil {
					return err
				}
				// mm [oc, n·pp] → full [n, oc, pp] (n-major interleave).
				full := make([]T, n*oc*pp)
				md := mm.Data()
				for o := range oc {
					src := md[o*n*pp : (o+1)*n*pp]
					for nI := range n {
						copy(full[(nI*oc+o)*pp:(nI*oc+o+1)*pp], src[nI*pp:(nI+1)*pp])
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
			gd := g.Data()
			xs := x.Shape()
			inD, inH, inW := xs[2], xs[3], xs[4]
			ic, oc := c.InChannels, c.OutChannels
			pp := oD * oH * oW
			kD, kH, kW := c.KernelSize[0], c.KernelSize[1], c.KernelSize[2]
			// gw[ocI,ic,tap] = Σ_{n,p} g[n,ocI,p]·xcol[(ic,tap),p]; reuses the
			// 2-D convWeightGrad tap-dot structure extended to 3 dims.
			gw := make([]T, w.Numel())
			gx := make([]T, x.Numel())
			wd := w.Data()
			for nI := range n {
				xcol, err := im2col3d(x.Data()[nI*ic*inD*inH*inW:(nI+1)*ic*inD*inH*inW], 1, ic, inD, inH, inW,
					kD, kH, kW, c.Stride[0], c.Stride[1], c.Stride[2],
					c.Padding[0], c.Padding[1], c.Padding[2],
					c.Dilation[0], c.Dilation[1], c.Dilation[2], oD, oH, oW)
				if err != nil {
					return nil, err
				}
				for ocI := range oc {
					grow := gd[(nI*oc+ocI)*pp : (nI*oc+ocI+1)*pp]
					for icI := range ic {
						for tap := range kD * kH * kW {
							xr := xcol[(icI*kD*kH*kW+tap)*pp : (icI*kD*kH*kW+tap+1)*pp]
							d := dotT(grow, xr)
							gw[(ocI*ic+icI)*kD*kH*kW+tap] = tAdd(gw[(ocI*ic+icI)*kD*kH*kW+tap], d)
						}
					}
				}
			}
			// gx: col2im 5-D scatter — each output grad cell fans back to its
			// kD·kH·kW input taps with weight W[oc,ic,tap] summed over oc.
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
		})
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
// dilation=1、groups=1 only。weight [inC, outC, kD, kH, kW]（torch order）。
// shortcut: forward is the direct scalar scatter (each input tap stamps
// W into the output volume) instead of the 2-D convGradInput GEMM path —
// the 3-D GEMM would need a third kernel; the scatter is the simplest
// correct form for k³ taps. outputPadding widens one output edge; those
// cells receive no taps (torch semantics).
type ConvTranspose3d[T gotorch.DType] struct {
	Module[T]
	InChannels, OutChannels int
	KernelSize              [3]int
	Stride                  [3]int
	Padding                 [3]int
	Dilation                [3]int // must be 1
	OutputPadding           [3]int

	weight *gotorch.Tensor[T]
	bias   *gotorch.Tensor[T]
}

// NewConvTranspose3d builds the transposed conv. outputPadding[d] must be
// smaller than stride[d] or dilation[d] (torch _output_padding 约束).
func NewConvTranspose3d[T gotorch.DType](inChannels, outChannels int, kernel, stride, padding, dilation, outputPadding [3]int, bias bool) (*ConvTranspose3d[T], error) {
	for _, d := range dilation {
		if d != 1 {
			return nil, fmt.Errorf("nn: conv_transpose3d dilation must be 1, got %v", dilation)
		}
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
		InChannels: inChannels, OutChannels: outChannels,
		KernelSize: kernel, Stride: stride, Padding: padding,
		Dilation: dilation, OutputPadding: outputPadding,
	}
	w, err := gotorch.New(make([]T, inChannels*outChannels*kernel[0]*kernel[1]*kernel[2]),
		inChannels, outChannels, kernel[0], kernel[1], kernel[2])
	if err != nil {
		return nil, fmt.Errorf("nn: conv_transpose3d weight: %w", err)
	}
	if err := KaimingUniform_(w, math.Sqrt(5)); err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	c.weight = w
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
		fillUniform_(b, fromF64[T](-bound), fromF64[T](bound))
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

// Weight/Bias expose the parameters.
func (c *ConvTranspose3d[T]) Weight() *gotorch.Tensor[T] { return c.weight }
func (c *ConvTranspose3d[T]) Bias() *gotorch.Tensor[T]   { return c.bias }

// outTDim3 computes one transposed output dim (torch conv.py:1277-1280):
// (in−1)·s − 2p + d·(k−1) + outputPadding + 1.
func (c *ConvTranspose3d[T]) outTDim3(in, k, s, p, d, op int) int {
	return (in-1)*s - 2*p + d*(k-1) + op + 1
}

// Forward computes the transposed 3-D convolution on x [N,inC,D,H,W]:
// out[n,oc,z,y,x] += x[n,ic,i,j,k]·W[ic,oc,kd,kh,kw] where
// i·sD−pD+kd=z, j·sH−pH+kh=y, k·sW−pW+kw=x. One Custom node carries all
// three gradients.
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
	return gotorch.Custom("nn.ConvTranspose3d", inputs,
		func() (*gotorch.Tensor[T], error) {
			out := convT3dForward(w.Data(), x.Data(), n, c.OutChannels, inC,
				oD, oH, oW, inD, inH, inW, c.KernelSize[0], c.KernelSize[1], c.KernelSize[2],
				c.Stride[0], c.Stride[1], c.Stride[2], c.Padding[0], c.Padding[1], c.Padding[2])
			if b != nil {
				bd := b.Data()
				opp := oD * oH * oW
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
		},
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
			gx := make([]T, x.Numel())
			gw := make([]T, w.Numel())
			var gb []T
			if b != nil {
				gb = make([]T, c.OutChannels)
			}
			// transpose of the forward scatter: gather from the output cells
			// each input tap reaches (output_padding 边带不进 tap，梯度按 torch
			// 语义丢弃)
			for ni := range n {
				for ic := range inC {
					for i := range inD {
						for j := range inH {
							for k := range inW {
								wBase := ic * c.OutChannels * kD * kH * kW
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
											gIdx := ni * c.OutChannels * opp
											xIdx := (ni*inC+ic)*hw + i*inH*inW + j*inW + k
											for oc := range c.OutChannels {
												gv := gd[gIdx+oc*opp+z*oH*oW+y*oW+xo]
												wv := wd[wBase+oc*kD*kH*kW+kd*kH*kW+kh*kW+kw]
												gx[xIdx] = tAdd(gx[xIdx], tMul(gv, wv))
												gw[wBase+oc*kD*kH*kW+kd*kH*kW+kh*kW+kw] = tAdd(gw[wBase+oc*kD*kH*kW+kd*kH*kW+kh*kW+kw], tMul(gv, xd[xIdx]))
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
		})
}

// convT3dForward is the transposed forward kernel: for every input tap,
// stamp x[n,ic,i,j,k]·W[ic,oc,tap] into the output volume (scatter, no
// overlap hazards since each (input,tap) pair writes distinct cells).
func convT3dForward[T gotorch.DType](wd, xd []T, n, oc, ic, oD, oH, oW, inD, inH, inW, kD, kH, kW, sD, sH, sW, pD, pH, pW int) []T {
	out := make([]T, n*oc*oD*oH*oW)
	hw := inD * inH * inW
	opp := oD * oH * oW
	for ni := range n {
		for icI := range ic {
			for i := range inD {
				for j := range inH {
					for k := range inW {
						xv := xd[(ni*ic+icI)*hw+i*inH*inW+j*inW+k]
						if xv == zeroT[T]() {
							continue
						}
						wBase := (icI * oc) * kD * kH * kW
						for kd := range kD {
							z := i*sD - pD + kd
							if z < 0 || z >= oD {
								continue
							}
							for kh := range kH {
								y := j*sH - pH + kh
								if y < 0 || y >= oH {
									continue
								}
								for kw := range kW {
									xo := k*sW - pW + kw
									if xo < 0 || xo >= oW {
										continue
									}
									for ocI := range oc {
										out[ni*oc*opp+ocI*opp+z*oH*oW+y*oW+xo] = tAdd(out[ni*oc*opp+ocI*opp+z*oH*oW+y*oW+xo], tMul(xv, wd[wBase+ocI*kD*kH*kW+kd*kH*kW+kh*kW+kw]))
									}
								}
							}
						}
					}
				}
			}
		}
	}
	return out
}
