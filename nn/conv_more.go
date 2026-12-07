package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Conv1d reuses the Conv2d im2col pipeline with H=1: unsqueeze the [N,C,L]
// input to [N,C,1,L], run the 2-D kernel [1,kW], squeeze back
// (torch/nn/modules/conv.py Conv1d). Weight [outC, inC, kW]; init matches
// Conv2d (kaiming_uniform_ a=√5, bias U(±1/√fan_in)).
type Conv1d struct {
	Module
	InChannels, OutChannels int
	KernelSize              int
	Stride                  int
	Padding                 int
	Dilation                int

	weight *gotorch.Tensor[float32]
	bias   *gotorch.Tensor[float32]
}

// NewConv1d builds a C_in→C_out temporal conv.
func NewConv1d(inChannels, outChannels, kernel, stride, padding, dilation int, bias bool) (*Conv1d, error) {
	c := &Conv1d{
		InChannels: inChannels, OutChannels: outChannels,
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation,
	}
	w, err := gotorch.New(make([]float32, outChannels*inChannels*kernel), outChannels, inChannels, kernel)
	if err != nil {
		return nil, fmt.Errorf("nn: conv1d weight: %w", err)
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
		fanIn := inChannels * kernel
		b, err := gotorch.New(make([]float32, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv1d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		fillUniform_(b, float32(-bound), float32(bound))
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
func (c *Conv1d) Weight() *gotorch.Tensor[float32] { return c.weight }
func (c *Conv1d) Bias() *gotorch.Tensor[float32]   { return c.bias }

// Forward runs the 1-D cross-correlation on x [N,C,L] (or [N,C,1,L]):
// unsqueeze to [N,C,1,L], reuse the Conv2d im2col kernel with [1,kW] weights,
// squeeze back. c.weight/c.bias are passed directly, so their gradients land
// on the registered parameters.
func (c *Conv1d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	s := x.Shape()
	var x4 *gotorch.Tensor[float32]
	var err error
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
	geometry := &Conv2d{
		InChannels: c.InChannels, OutChannels: c.OutChannels,
		KernelSize: [2]int{1, c.KernelSize}, Stride: [2]int{1, c.Stride},
		Padding: [2]int{0, c.Padding}, Dilation: [2]int{1, c.Dilation},
	}
	outShape, err := geometry.convGeometry(x4)
	if err != nil {
		return nil, err
	}
	out, err := conv2dForward(x4, c.weight, c.bias, outShape, geometry)
	if err != nil {
		return nil, err
	}
	return out.Squeeze(2)
}

// ConvTranspose2d is the strided transposed 2-D convolution
// (torch/nn/modules/conv.py ConvTranspose2d): forward scatters each input
// element over its output receptive field (col2im thinking). stride/padding
// as in conv2d; dilation=1, groups=1 only.
//
// shortcut: per-output-cell scalar scatter loop, O(N·H·W·C·k²) with poor
// cache reuse — upgrade to the col-matrix-transpose matmul layout when
// transposed convs show up in benchmarks.
type ConvTranspose2d struct {
	Module
	InChannels, OutChannels int
	KernelSize              [2]int
	Stride                  [2]int
	Padding                 [2]int

	weight *gotorch.Tensor[float32] // [inC, outC, kH, kW] (torch order)
	bias   *gotorch.Tensor[float32]
}

// NewConvTranspose2d builds the transposed conv.
func NewConvTranspose2d(inChannels, outChannels int, kernel, stride, padding [2]int, bias bool) (*ConvTranspose2d, error) {
	c := &ConvTranspose2d{
		InChannels: inChannels, OutChannels: outChannels,
		KernelSize: kernel, Stride: stride, Padding: padding,
	}
	// torch stores transposed weights as [inC, outC/groups, kH, kW]
	w, err := gotorch.New(make([]float32, inChannels*outChannels*kernel[0]*kernel[1]), inChannels, outChannels, kernel[0], kernel[1])
	if err != nil {
		return nil, fmt.Errorf("nn: conv_transpose2d weight: %w", err)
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
		fanIn := inChannels * kernel[0] * kernel[1]
		b, err := gotorch.New(make([]float32, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv_transpose2d bias: %w", err)
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		fillUniform_(b, float32(-bound), float32(bound))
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
func (c *ConvTranspose2d) Weight() *gotorch.Tensor[float32] { return c.weight }
func (c *ConvTranspose2d) Bias() *gotorch.Tensor[float32]   { return c.bias }

// outTDim computes one transposed output dim: (in−1)·s − 2p + k
// (torch/nn/modules/conv.py ConvTranspose2d output_size formula, no
// output_padding).
func (c *ConvTranspose2d) outTDim(in, k, s, p int) int {
	return (in-1)*s - 2*p + k
}

// Forward computes the transposed convolution on x [N,inC,H,W]:
// out[n,oc,y,x] = Σ_{ic,kh,kw} x[n,ic,i,j]·W[ic,oc,kh,kw] where
// i·s−p+kh=y, j·s−p+kw=x. One Custom node carries all three gradients.
func (c *ConvTranspose2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	s := x.Shape()
	if len(s) != 4 || s[1] != c.InChannels {
		return nil, fmt.Errorf("nn: conv_transpose2d expects [N,%d,H,W], got %v", c.InChannels, s)
	}
	n, inC, inH, inW := s[0], s[1], s[2], s[3]
	oH := c.outTDim(inH, c.KernelSize[0], c.Stride[0], c.Padding[0])
	oW := c.outTDim(inW, c.KernelSize[1], c.Stride[1], c.Padding[1])
	if oH <= 0 || oW <= 0 {
		return nil, fmt.Errorf("nn: conv_transpose2d output %dx%d for input %v", oH, oW, s)
	}
	outShape := []int{n, c.OutChannels, oH, oW}
	w, b := c.weight, c.bias
	inputs := []*gotorch.Tensor[float32]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	return gotorch.Custom("nn.ConvTranspose2d", inputs,
		func() (*gotorch.Tensor[float32], error) {
			// scalar scatter: each input element sprays over the output
			// cells its kernel footprint reaches; overlapping footprints sum
			xd, wd := x.Data(), w.Data()
			out := make([]float32, n*c.OutChannels*oH*oW)
			kH, kW := c.KernelSize[0], c.KernelSize[1]
			sH, sW := c.Stride[0], c.Stride[1]
			pH, pW := c.Padding[0], c.Padding[1]
			hw := inH * inW
			for ni := range n {
				for ic := range inC {
					for i := range inH {
						for j := range inW {
							v := xd[(ni*inC+ic)*hw+i*inW+j]
							wBase := (ic * c.OutChannels) * kH * kW
							for oc := range c.OutChannels {
								for kh := range kH {
									y := i*sH - pH + kh
									if y < 0 || y >= oH {
										continue
									}
									for kw := range kW {
										xo := j*sW - pW + kw
										if xo < 0 || xo >= oW {
											continue
										}
										out[(ni*c.OutChannels+oc)*oH*oW+y*oW+xo] += v * wd[wBase+oc*kH*kW+kh*kW+kw]
									}
								}
							}
						}
					}
				}
			}
			if b != nil {
				bd := b.Data()
				for ni := range n {
					for oc := range c.OutChannels {
						base := (ni*c.OutChannels + oc) * oH * oW
						for k := range oH * oW {
							out[base+k] += bd[oc]
						}
					}
				}
			}
			return gotorch.New(out, outShape...)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gd := g.Data()
			wd := w.Data()
			xd := x.Data()
			kH, kW := c.KernelSize[0], c.KernelSize[1]
			sH, sW := c.Stride[0], c.Stride[1]
			pH, pW := c.Padding[0], c.Padding[1]
			hw := inH * inW
			gx := make([]float32, x.Numel())
			gw := make([]float32, w.Numel())
			var gb []float32
			if b != nil {
				gb = make([]float32, c.OutChannels)
			}
			// transpose of the forward scatter: gather from the output cells
			// each input tap reaches
			for ni := range n {
				for ic := range inC {
					for i := range inH {
						for j := range inW {
							wBase := (ic * c.OutChannels) * kH * kW
							for kh := range kH {
								y := i*sH - pH + kh
								if y < 0 || y >= oH {
									continue
								}
								for kw := range kW {
									xo := j*sW - pW + kw
									if xo < 0 || xo >= oW {
										continue
									}
									gIdx := (ni*c.OutChannels)*oH*oW + y*oW + xo
									xIdx := (ni*inC+ic)*hw + i*inW + j
									for oc := range c.OutChannels {
										gv := gd[gIdx+oc*oH*oW]
										acc := gv * wd[wBase+oc*kH*kW+kh*kW+kw]
										gx[xIdx] += acc
										gw[wBase+oc*kH*kW+kh*kW+kw] += gv * xd[xIdx]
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
							gb[oc] += gd[base+k]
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
				return []*gotorch.Tensor[float32]{gxt, gwt, nil}, nil
			}
			gbt, err := gotorch.New(gb, c.OutChannels)
			return []*gotorch.Tensor[float32]{gxt, gwt, gbt}, err
		})
}
