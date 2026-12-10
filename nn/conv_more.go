package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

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
		fanIn := (inChannels / groups) * kernel
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv1d bias: %w", err)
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
func (c *Conv1d[T]) Weight() *gotorch.Tensor[T] { return c.weight }
func (c *Conv1d[T]) Bias() *gotorch.Tensor[T]   { return c.bias }

// Forward runs the 1-D cross-correlation on x [N,C,L] (or [N,C,1,L]):
// unsqueeze to [N,C,1,L], reuse the Conv2d im2col kernel with [1,kW] weights,
// squeeze back. c.weight/c.bias are passed directly, so their gradients land
// on the registered parameters.
func (c *Conv1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	var x4 *gotorch.Tensor[T]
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
	geometry := &Conv2d[T]{
		InChannels: c.InChannels, OutChannels: c.OutChannels, Groups: c.Groups,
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
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv_transpose2d bias: %w", err)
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
func (c *ConvTranspose2d[T]) Weight() *gotorch.Tensor[T] { return c.weight }
func (c *ConvTranspose2d[T]) Bias() *gotorch.Tensor[T]   { return c.bias }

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
	// transposed forward ≡ conv2d x-gradient via convGradInput (GEMM +
	// col2im; see the kernel comment in conv_fast.go).
	return gotorch.Custom("nn.ConvTranspose2d", inputs,
		func() (*gotorch.Tensor[T], error) {
			// The torch weight order [ic, oc, kH, kW] is exactly
			// convGradInput's (ci·R+r)·kk+tap with C=oc, R=ic, so wd is used
			// without reordering. src=x [inH,inW], dst=out [oH,oW].
			out := convGradInput(w.Data(), x.Data(), n, c.OutChannels, c.InChannels,
				oH, oW, inH, inW, c.KernelSize[0], c.KernelSize[1],
				c.Stride[0], c.Stride[1], c.Padding[0], c.Padding[1], c.Dilation[0], c.Dilation[1])
			if b != nil {
				bd := b.Data()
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
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd := g.Data()
			wd := w.Data()
			xd := x.Data()
			kH, kW := c.KernelSize[0], c.KernelSize[1]
			sH, sW := c.Stride[0], c.Stride[1]
			pH, pW := c.Padding[0], c.Padding[1]
			dH, dW := c.Dilation[0], c.Dilation[1]
			hw := inH * inW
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
		})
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
		fanIn := (inChannels / groups) * kernel
		b, err := gotorch.New(make([]T, outChannels), outChannels)
		if err != nil {
			return nil, fmt.Errorf("nn: conv_transpose1d bias: %w", err)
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
func (c *ConvTranspose1d[T]) Weight() *gotorch.Tensor[T] { return c.weight }
func (c *ConvTranspose1d[T]) Bias() *gotorch.Tensor[T]   { return c.bias }

// Forward runs the transposed 1-D convolution on x [N,inC,L] through the
// root kernel (gradients land on the registered parameters).
func (c *ConvTranspose1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	if len(s) != 3 || s[1] != c.InChannels {
		return nil, fmt.Errorf("nn: conv_transpose1d expects [N,%d,L], got %v", c.InChannels, s)
	}
	return gotorch.ConvTranspose1d(x, c.weight, c.bias, c.Stride, c.Padding, c.Dilation, c.OutputPadding, c.Groups)
}
