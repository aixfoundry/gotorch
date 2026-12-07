package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// BatchNorm2d normalizes [N,C,H,W] over (N,H,W) per channel
// (torch/nn/modules/batchnorm.py). Train uses batch statistics and updates
// the running buffers; eval normalizes with the running statistics.
type BatchNorm2d struct {
	Module
	numFeatures int
	momentum    float64
	eps         float64

	weight, bias      *gotorch.Tensor[float32] // γ, β
	runningMean       *gotorch.Tensor[float32] // buffer
	runningVar        *gotorch.Tensor[float32] // buffer
	numBatchesTracked *gotorch.Tensor[float32] // buffer (int64 in torch, kept float32 per the float32 module rule)
}

// NewBatchNorm2d builds a C-channel batch norm (momentum default 0.1, eps
// default 1e-5). Affine parameters and running buffers are registered.
func NewBatchNorm2d(numFeatures int, momentum, eps float64) (*BatchNorm2d, error) {
	if momentum == 0 {
		momentum = 0.1
	}
	if eps == 0 {
		eps = 1e-5
	}
	b := &BatchNorm2d{numFeatures: numFeatures, momentum: momentum, eps: eps}
	var err2 error
	b.weight, b.bias, err2 = newAffinePair(numFeatures)
	if err2 != nil {
		return nil, err2
	}
	if err := b.Module.RegisterParameter("weight", b.weight); err != nil {
		return nil, err
	}
	if err := b.Module.RegisterParameter("bias", b.bias); err != nil {
		return nil, err
	}
	b.runningMean, _ = gotorch.Zeros[float32](numFeatures)
	b.runningVar, _ = gotorch.Ones[float32](numFeatures)
	b.numBatchesTracked, _ = gotorch.Zeros[float32]()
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
func newAffinePair(c int) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	weight, _ := gotorch.Ones[float32](c)
	bias, _ := gotorch.Zeros[float32](c)
	if err := weight.SetRequiresGrad(true); err != nil {
		return nil, nil, err
	}
	if err := bias.SetRequiresGrad(true); err != nil {
		return nil, nil, err
	}
	return weight, bias, nil
}

// Weight/Bias expose γ/β.
func (b *BatchNorm2d) Weight() *gotorch.Tensor[float32] { return b.weight }
func (b *BatchNorm2d) Bias() *gotorch.Tensor[float32]   { return b.bias }

// RunningMean/RunningVar expose the buffers for tests and checkpoints.
func (b *BatchNorm2d) RunningMean() *gotorch.Tensor[float32] { return b.runningMean }
func (b *BatchNorm2d) RunningVar() *gotorch.Tensor[float32]  { return b.runningVar }

// Forward: train → normalize with batch (N,H,W) stats and update running via
// exponential average; eval → normalize with running stats. One Custom node
// carries γ/β gradients (PyTorch native_batch_norm).
func (b *BatchNorm2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	shape := x.Shape()
	if len(shape) != 4 || shape[1] != b.numFeatures {
		return nil, fmt.Errorf("nn: batchnorm expects [N,C,H,W] with C=%d, got %v", b.numFeatures, shape)
	}
	saved := struct {
		mean, invstd []float64
	}{}
	return gotorch.Custom("nn.BatchNorm2d", []*gotorch.Tensor[float32]{x, b.weight, b.bias},
		func() (*gotorch.Tensor[float32], error) {
			n, c, hw := shape[0], shape[1], shape[2]*shape[3]
			in := x.Data()
			var mean, invstd []float64
			if b.Training {
				mean = make([]float64, c)
				m2 := make([]float64, c)
				// 两遍：先求真 batch mean（与 torch 一致），再累积中心二阶矩。
				for i, v := range in {
					mean[(i/hw)%c] += float64(v)
				}
				for ch := range c {
					mean[ch] /= float64(n * hw)
				}
				for i, v := range in {
					d := float64(v) - mean[(i/hw)%c]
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
					rm[ch] = float32(bn*float64(rm[ch]) + b.momentum*mean[ch])
					rv[ch] = float32(bn*float64(rv[ch]) + b.momentum*varr)
				}
				tr := b.numBatchesTracked.Data()
				tr[0]++
			} else {
				mean = make([]float64, c)
				invstd = make([]float64, c)
				rm, rv := b.runningMean.Data(), b.runningVar.Data()
				for ch := range c {
					mean[ch] = float64(rm[ch])
					invstd[ch] = 1 / math.Sqrt(float64(rv[ch])+b.eps)
				}
			}
			out := make([]float32, len(in))
			w, bi := b.weight.Data(), b.bias.Data()
			for i, v := range in {
				ch := (i / hw) % c
				out[i] = float32((float64(v)-mean[ch])*invstd[ch]*float64(w[ch]) + float64(bi[ch]))
			}
			// save batch statistics for backward
			saved.mean, saved.invstd = mean, invstd
			return gotorch.New(out, shape...)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			shape := g.Shape()
			n, c, hw := shape[0], shape[1], shape[2]*shape[3]
			gd, xd := g.Data(), x.Data()
			gx := make([]float32, len(gd))
			gw := make([]float32, c)
			gb := make([]float32, c)
			w := b.weight.Data()
			mean, invstd := saved.mean, saved.invstd
			// per-channel sums (needed for the batch terms in train mode)
			sumG := make([]float64, c)
			sumGXh := make([]float64, c)
			for i, v := range gd {
				ch := (i / hw) % c
				xh := (float64(xd[i]) - mean[ch]) * invstd[ch]
				gb[ch] += v
				gw[ch] += v * float32(xh)
				sumG[ch] += float64(v)
				sumGXh[ch] += float64(v) * xh
				gx[i] = v * w[ch] * float32(invstd[ch])
			}
			if b.Training {
				// dL/dx = invstd/m · (m·g − Σg − x̂·Σ(g·x̂)), m = N·H·W
				for i := range gx {
					ch := (i / hw) % c
					xh := (float64(xd[i]) - mean[ch]) * invstd[ch]
					gx[i] = float32(float64(invstd[ch]) / float64(n*hw) *
						(float64(n*hw)*float64(gd[i]) - sumG[ch] - xh*sumGXh[ch]))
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
			return []*gotorch.Tensor[float32]{gxt, gwt, gbt}, err
		})
}

// toF32 converts a float64 slice.
func toF32(xs []float64) []float32 {
	out := make([]float32, len(xs))
	for i, v := range xs {
		out[i] = float32(v)
	}
	return out
}
