package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// BatchNorm2d normalizes [N,C,H,W] over (N,H,W) per channel
// (torch/nn/modules/batchnorm.py). Train uses batch statistics and updates
// the running buffers; eval normalizes with the running statistics.
type BatchNorm2d[T gotorch.DType] struct {
	Module[T]
	numFeatures int
	momentum    float64
	eps         float64

	weight, bias      *gotorch.Tensor[T] // γ, β
	runningMean       *gotorch.Tensor[T] // buffer
	runningVar        *gotorch.Tensor[T] // buffer
	numBatchesTracked *gotorch.Tensor[T] // buffer (int64 in torch, kept numeric per the module dtype rule)
}

// NewBatchNorm2d builds a C-channel batch norm (momentum default 0.1, eps
// default 1e-5). Affine parameters and running buffers are registered.
func NewBatchNorm2d[T gotorch.DType](numFeatures int, momentum, eps float64) (*BatchNorm2d[T], error) {
	if momentum == 0 {
		momentum = 0.1
	}
	if eps == 0 {
		eps = 1e-5
	}
	b := &BatchNorm2d[T]{numFeatures: numFeatures, momentum: momentum, eps: eps}
	var err2 error
	b.weight, b.bias, err2 = newAffinePair[T](numFeatures)
	if err2 != nil {
		return nil, err2
	}
	if err := b.Module.RegisterParameter("weight", b.weight); err != nil {
		return nil, err
	}
	if err := b.Module.RegisterParameter("bias", b.bias); err != nil {
		return nil, err
	}
	b.runningMean, _ = gotorch.Zeros[T](numFeatures)
	b.runningVar, _ = gotorch.Ones[T](numFeatures)
	b.numBatchesTracked, _ = gotorch.Zeros[T]()
	if err := b.Module.RegisterBuffer("running_mean", b.runningMean); err != nil {
		return nil, err
	}
	if err := b.Module.RegisterBuffer("running_var", b.runningVar); err != nil {
		return nil, err
	}
	if err := b.Module.RegisterBuffer("num_batches_tracked", b.numBatchesTracked); err != nil {
		return nil, err
	}
	return b, nil
}

// newAffinePair creates γ=1 and β=0 parameters.
func newAffinePair[T gotorch.DType](c int) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	weight, _ := gotorch.Ones[T](c)
	bias, _ := gotorch.Zeros[T](c)
	if err := weight.SetRequiresGrad(true); err != nil {
		return nil, nil, err
	}
	if err := bias.SetRequiresGrad(true); err != nil {
		return nil, nil, err
	}
	return weight, bias, nil
}

// Weight/Bias expose γ/β.
func (b *BatchNorm2d[T]) Weight() *gotorch.Tensor[T] { return b.weight }
func (b *BatchNorm2d[T]) Bias() *gotorch.Tensor[T]   { return b.bias }

// RunningMean/RunningVar expose the buffers for tests and checkpoints.
func (b *BatchNorm2d[T]) RunningMean() *gotorch.Tensor[T] { return b.runningMean }
func (b *BatchNorm2d[T]) RunningVar() *gotorch.Tensor[T]  { return b.runningVar }

// Forward: train → normalize with batch (N,H,W) stats and update running via
// exponential average; eval → normalize with running stats. One Custom node
// carries γ/β gradients (PyTorch native_batch_norm).
func (b *BatchNorm2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	shape := x.Shape()
	if len(shape) != 4 || shape[1] != b.numFeatures {
		return nil, fmt.Errorf("nn: batchnorm expects [N,C,H,W] with C=%d, got %v", b.numFeatures, shape)
	}
	return b.forwardBody(x, shape)
}

// batchNormFold2d passes 4-D input through unchanged (forward and the
// gradient's inverse both identity).
func batchNormFold2d[T gotorch.DType](x *gotorch.Tensor[T]) (*gotorch.Tensor[T], func(*gotorch.Tensor[T]) (*gotorch.Tensor[T], error), error) {
	return x, func(o *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return o, nil }, nil
}

// batchNormFoldND reshapes [N,C,*spatial] to [N,C,1,rest] and returns the
// inverse reshape for the output/gradient round trip.
func batchNormFoldND[T gotorch.DType](x *gotorch.Tensor[T]) (*gotorch.Tensor[T], func(*gotorch.Tensor[T]) (*gotorch.Tensor[T], error), error) {
	s := x.Shape()
	if len(s) == 4 {
		return batchNormFold2d(x)
	}
	rest := 1
	for _, d := range s[2:] {
		rest *= d
	}
	x4, err := x.Reshape(s[0], s[1], 1, rest)
	if err != nil {
		return nil, nil, err
	}
	return x4, func(o *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return o.Reshape(s...) }, nil
}

func (b *BatchNorm2d[T]) forwardBody(x *gotorch.Tensor[T], shape []int) (*gotorch.Tensor[T], error) {
	saved := struct {
		mean, invstd []float64
	}{}
	return gotorch.Custom("nn.BatchNorm2d", []*gotorch.Tensor[T]{x, b.weight, b.bias},
		func() (*gotorch.Tensor[T], error) {
			n, c, hw := shape[0], shape[1], shape[2]*shape[3]
			in := x.Data()
			var mean, invstd []float64
			if b.Training {
				mean = make([]float64, c)
				m2 := make([]float64, c)
				// 两遍：先求真 batch mean（与 torch 一致），再累积中心二阶矩。
				for i, v := range in {
					mean[(i/hw)%c] += toF64(v)
				}
				for ch := range c {
					mean[ch] /= float64(n * hw)
				}
				for i, v := range in {
					d := toF64(v) - mean[(i/hw)%c]
					m2[(i/hw)%c] += d * d
				}
				invstd = make([]float64, c)
				for ch := range c {
					varr := m2[ch] / float64(n*hw)
					invstd[ch] = 1 / math.Sqrt(varr+b.eps)
				}
				// running = (1-momentum)*running + momentum*batch
				bn := float64(1 - b.momentum)
				rm, rv := b.runningMean.Data(), b.runningVar.Data()
				for ch := range c {
					varr := m2[ch] / float64(n*hw)
					rm[ch] = fromF64[T](bn*toF64(rm[ch]) + b.momentum*mean[ch])
					rv[ch] = fromF64[T](bn*toF64(rv[ch]) + b.momentum*varr)
				}
				tr := b.numBatchesTracked.Data()
				tr[0] = tAdd(tr[0], fromF64[T](1))
			} else {
				mean = make([]float64, c)
				invstd = make([]float64, c)
				rm, rv := b.runningMean.Data(), b.runningVar.Data()
				for ch := range c {
					mean[ch] = toF64(rm[ch])
					invstd[ch] = 1 / math.Sqrt(toF64(rv[ch])+b.eps)
				}
			}
			out := make([]T, len(in))
			w, bi := b.weight.Data(), b.bias.Data()
			for i, v := range in {
				ch := (i / hw) % c
				out[i] = fromF64[T]((toF64(v)-mean[ch])*invstd[ch]*toF64(w[ch]) + toF64(bi[ch]))
			}
			// save batch statistics for backward
			saved.mean, saved.invstd = mean, invstd
			return gotorch.New(out, shape...)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			shape := g.Shape()
			n, c, hw := shape[0], shape[1], shape[2]*shape[3]
			gd, xd := g.Data(), x.Data()
			gx := make([]T, len(gd))
			gw := make([]T, c)
			gb := make([]T, c)
			w := b.weight.Data()
			mean, invstd := saved.mean, saved.invstd
			// per-channel sums (needed for the batch terms in train mode)
			sumG := make([]float64, c)
			sumGXh := make([]float64, c)
			for i, v := range gd {
				ch := (i / hw) % c
				xh := (toF64(xd[i]) - mean[ch]) * invstd[ch]
				gb[ch] = tAdd(gb[ch], v)
				gw[ch] = tAdd(gw[ch], scaleT(v, xh))
				sumG[ch] += toF64(v)
				sumGXh[ch] += toF64(v) * xh
				gx[i] = scaleT(scaleT(v, invstd[ch]), toF64(w[ch]))
			}
			if b.Training {
				// dL/dx = invstd/m · (m·g − Σg − x̂·Σ(g·x̂)), m = N·H·W
				for i := range gx {
					ch := (i / hw) % c
					xh := (toF64(xd[i]) - mean[ch]) * invstd[ch]
					gx[i] = scaleT(fromF64[T](invstd[ch]/float64(n*hw)),
						float64(n*hw)*toF64(gd[i])-sumG[ch]-xh*sumGXh[ch])
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			if err != nil {
				return nil, err
			}
			gwt, err := gotorch.New(gw, c)
			if err != nil {
				return nil, err
			}
			gbt, err := gotorch.New(gb, c)
			return []*gotorch.Tensor[T]{gxt, gwt, gbt}, err
		})
}

// BatchNorm1d normalizes [N,C] or [N,C,L] over (N, *rest) per channel
// (torch/nn/modules/batchnorm.py BatchNorm1d). Same math as BatchNorm2d with
// the input folded to the 4-D kernel (bit-identical fold, torch probe).
type BatchNorm1d[T gotorch.DType] struct {
	BatchNorm2d[T]
}

// NewBatchNorm1d builds a C-channel 1-D batch norm (defaults momentum 0.1,
// eps 1e-5).
func NewBatchNorm1d[T gotorch.DType](numFeatures int, momentum, eps float64) (*BatchNorm1d[T], error) {
	b2, err := NewBatchNorm2d[T](numFeatures, momentum, eps)
	if err != nil {
		return nil, err
	}
	return &BatchNorm1d[T]{BatchNorm2d: *b2}, nil
}

// Forward folds [N,C,L] (or passes [N,C] via Reshape through the 4-D kernel).
func (b *BatchNorm1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	if len(s) == 2 {
		xr, err := x.Reshape(s[0], s[1], 1, 1)
		if err != nil {
			return nil, err
		}
		out, err := b.forwardBody(xr, xr.Shape())
		if err != nil {
			return nil, err
		}
		return out.Reshape(s...)
	}
	if len(s) != 3 {
		return nil, fmt.Errorf("nn: batchnorm1d expects [N,C] or [N,C,L], got %v", s)
	}
	x4, back, err := batchNormFoldND[T](x)
	if err != nil {
		return nil, err
	}
	out, err := b.forwardBody(x4, x4.Shape())
	if err != nil {
		return nil, err
	}
	return back(out)
}

// BatchNorm3d normalizes [N,C,D,H,W] over (N,D,H,W) per channel
// (torch/nn/modules/batchnorm.py BatchNorm3d). Same math as BatchNorm2d with
// the input folded to the 4-D kernel (bit-identical fold, torch probe:
// BatchNorm3d(x5d) == BatchNorm2d(x5d.reshape(N,C,1,D·H·W)) exact).
type BatchNorm3d[T gotorch.DType] struct {
	BatchNorm2d[T]
}

// NewBatchNorm3d builds a C-channel 3-D batch norm (defaults momentum 0.1,
// eps 1e-5).
func NewBatchNorm3d[T gotorch.DType](numFeatures int, momentum, eps float64) (*BatchNorm3d[T], error) {
	b2, err := NewBatchNorm2d[T](numFeatures, momentum, eps)
	if err != nil {
		return nil, err
	}
	return &BatchNorm3d[T]{BatchNorm2d: *b2}, nil
}

// Forward folds [N,C,D,H,W] to the 4-D kernel and reshapes back.
func (b *BatchNorm3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(x.Shape()) != 5 {
		return nil, fmt.Errorf("nn: batchnorm3d expects [N,C,D,H,W], got %v", x.Shape())
	}
	x4, back, err := batchNormFoldND[T](x)
	if err != nil {
		return nil, err
	}
	out, err := b.forwardBody(x4, x4.Shape())
	if err != nil {
		return nil, err
	}
	return back(out)
}
