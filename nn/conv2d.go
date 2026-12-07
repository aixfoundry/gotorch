package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Conv2d is the P3 im2col+matmul transcription of torch/nn/modules/conv.py:
// weight [outC, inC/groups, kH, kW], stride/dilation/zero-padding. One Custom
// node computes gx/gw for x and weight; bias joins the graph through the plain
// broadcast Add afterwards, so its gradient uses the root AccumulateGrad.
// groups>1 splits channels into groups: per-group im2col+MatMul on the
// inC/groups-channel slice, outputs concatenated along the channel dim.
type Conv2d struct {
	Module
	InChannels, OutChannels int
	Groups                  int
	KernelSize              [2]int // [kH, kW]
	Stride                  [2]int
	Padding                 [2]int
	Dilation                [2]int

	weight *gotorch.Tensor[float32]
	bias   *gotorch.Tensor[float32]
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
func NewConv2d(inChannels, outChannels int, kernel, stride, padding, dilation [2]int, bias bool, groups int) (*Conv2d, error) {
	if err := validateGroups("conv2d", groups, inChannels, outChannels); err != nil {
		return nil, err
	}
	icg := inChannels / groups
	c := &Conv2d{
		InChannels: inChannels, OutChannels: outChannels, Groups: groups,
		KernelSize: kernel, Stride: stride, Padding: padding, Dilation: dilation,
	}
	wd := make([]float32, outChannels*icg*kernel[0]*kernel[1])
	w, err := gotorch.New(wd, outChannels, icg, kernel[0], kernel[1])
	if err != nil {
		return nil, fmt.Errorf("nn: conv2d weight: %w", err)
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
		fanIn := icg * kernel[0] * kernel[1]
		bd := make([]float32, outChannels)
		b, err := gotorch.New(bd, outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv2d bias: %w", err)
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
func (c *Conv2d) Weight() *gotorch.Tensor[float32] { return c.weight }
func (c *Conv2d) Bias() *gotorch.Tensor[float32]   { return c.bias }

// outDim computes one output spatial dim.
func (c *Conv2d) outDim(in, k, s, p, d int) int {
	return (in+2*p-d*(k-1)-1)/s + 1
}

// convGeometry validates the input and computes the output shape.
func (c *Conv2d) convGeometry(x *gotorch.Tensor[float32]) ([]int, error) {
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
func (c *Conv2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	outShape, err := c.convGeometry(x)
	if err != nil {
		return nil, err
	}
	return conv2dForward(x, c.weight, c.bias, outShape, c)
}

// conv2dForward is the Conv2d kernel shared with Conv1d (weight/bias are the
// caller's registered parameters, so gradients land on them directly).
// groups>1 is a channel-grouped loop (torch conv2d_call: conv(inC/groups →
// outC/groups) per group, concatenated along channels). Both directions
// reuse the groups=1 kernels — im2col/convWeightGrad/convGradInput from
// conv_fast.go — on per-group channel slices.
func conv2dForward(x, w, b *gotorch.Tensor[float32], outShape []int, c *Conv2d) (*gotorch.Tensor[float32], error) {
	inputs := []*gotorch.Tensor[float32]{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	return gotorch.Custom("nn.Conv2d", inputs,
		func() (*gotorch.Tensor[float32], error) {
			var out *gotorch.Tensor[float32]
			if err := gotorch.NoGrad(func() error {
				g := c.Groups
				icg, ocg := c.InChannels/g, c.OutChannels/g
				oc := c.OutChannels
				xs := x.Shape()
				n, inH, inW := xs[0], xs[2], xs[3]
				oh, ow := outShape[2], outShape[3]
				pp := oh * ow
				kk := c.KernelSize[0] * c.KernelSize[1]
				wd := w.Data()
				// out flat [n, oc, oh·ow] (the graph contract; interleave
				// MatMul's [ocg, n·pp] blocks back to n-major below).
				full := make([]float32, n*oc*pp)
				for gi := range g {
					// x group slice [n, icg, inH, inW] contiguous
					xg := make([]float32, n*icg*inH*inW)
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
					wg := make([]float32, ocg*icg*kk)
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
								dst[p] += bd[ocI]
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
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gs := g.Shape()
			n, oh, ow := gs[0], gs[2], gs[3]
			gd := g.Data()
			xs := x.Shape()
			inH, inW := xs[2], xs[3]
			grps := c.Groups
			icg, ocg := c.InChannels/grps, c.OutChannels/grps
			oc := c.OutChannels
			pp := oh * ow
			kk := c.KernelSize[0] * c.KernelSize[1]
			// per-group geometry (icg→ocg) for the shared kernels
			geo := &Conv2d{InChannels: icg, OutChannels: ocg, Groups: 1,
				KernelSize: c.KernelSize, Stride: c.Stride,
				Padding: c.Padding, Dilation: c.Dilation}
			gw := make([]float32, w.Numel())
			gx := make([]float32, x.Numel())
			wd := w.Data()
			for gi := range grps {
				xg := make([]float32, n*icg*inH*inW)
				for nI := range n {
					for icI := range icg {
						src := x.Data()[(nI*c.InChannels+gi*icg+icI)*inH*inW : (nI*c.InChannels+gi*icg+icI+1)*inH*inW]
						copy(xg[(nI*icg+icI)*inH*inW:(nI*icg+icI+1)*inH*inW], src)
					}
				}
				wg := make([]float32, ocg*icg*kk)
				copy(wg, wd[(ocg*gi)*icg*kk:(ocg*gi+ocg)*icg*kk])
				gg := make([]float32, n*ocg*pp)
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
			var gb []float32
			if b != nil {
				gb = make([]float32, oc)
				for nI := range n {
					for ocI := range oc {
						base := (nI*oc + ocI) * oh * ow
						for k := range oh * ow {
							gb[ocI] += gd[base+k]
						}
					}
				}
			}
			if gb == nil {
				return []*gotorch.Tensor[float32]{gxt, gwt, nil}, nil
			}
			gbt, err := gotorch.New(gb, oc)
			return []*gotorch.Tensor[float32]{gxt, gwt, gbt}, err
		})
}

// im2col unfolds x [N,C,H,W] into columns [C·kH·kW, N·oH·oW]: one column per
// receptive field (all samples concatenated along dim 1); zero padding
// contributes explicit zeros.
func im2col(x *gotorch.Tensor[float32], c *Conv2d) *gotorch.Tensor[float32] {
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
	cols := make([]float32, rows*n*colsPerSample)
	for nI := range n {
		for i := range oh {
			for j := range ow {
				outCol := nI*colsPerSample + i*ow + j
				for icI := range ic {
					for khI := range kh {
						yIn := i*sH - pH + khI*dH
						if yIn < 0 || yIn >= inH {
							continue
						}
						for kwI := range kw {
							xIn := j*sW - pW + kwI*dW
							if xIn < 0 || xIn >= inW {
								continue // zero pad stays 0
							}
							cols[((icI*kh+khI)*kw+kwI)*n*colsPerSample+outCol] = xd[(nI*ic+icI)*inH*inW+yIn*inW+xIn]
						}
					}
				}
			}
		}
	}
	t, _ := gotorch.New(cols, rows, n*colsPerSample)
	return t
}
