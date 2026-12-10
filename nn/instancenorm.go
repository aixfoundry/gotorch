package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// InstanceNorm2d normalizes [N,C,H,W] per sample per channel over (H,W)
// (torch/nn/modules/instancenorm.py). Train uses per-(N,C) batch statistics
// and, with trackRunningStats, updates the running buffers; eval normalizes
// with the running statistics.
type InstanceNorm2d[T gotorch.DType] struct {
	Module[T]
	numFeatures       int
	momentum          float64
	eps               float64
	affine            bool
	trackRunningStats bool

	weight, bias      *gotorch.Tensor[T] // γ, β (nil when affine=false)
	runningMean       *gotorch.Tensor[T] // buffer (nil when trackRunningStats=false)
	runningVar        *gotorch.Tensor[T] // buffer
	numBatchesTracked *gotorch.Tensor[T] // buffer
}

// NewInstanceNorm2d builds a C-channel instance norm. momentum/eps 0 select
// the torch defaults 0.1/1e-5.
func NewInstanceNorm2d[T gotorch.DType](numFeatures int, momentum, eps float64, affine, trackRunningStats bool) (*InstanceNorm2d[T], error) {
	if momentum == 0 {
		momentum = 0.1
	}
	if eps == 0 {
		eps = 1e-5
	}
	m := &InstanceNorm2d[T]{numFeatures: numFeatures, momentum: momentum, eps: eps,
		affine: affine, trackRunningStats: trackRunningStats}
	if affine {
		w, b, err := newAffinePair[T](numFeatures)
		if err != nil {
			return nil, err
		}
		m.weight, m.bias = w, b
		if err := m.Module.RegisterParameter("weight", w); err != nil {
			return nil, err
		}
		if err := m.Module.RegisterParameter("bias", b); err != nil {
			return nil, err
		}
	}
	if trackRunningStats {
		m.runningMean, _ = gotorch.Zeros[T](numFeatures)
		m.runningVar, _ = gotorch.Ones[T](numFeatures)
		m.numBatchesTracked, _ = gotorch.Zeros[T]()
		if err := m.Module.RegisterBuffer("running_mean", m.runningMean); err != nil {
			return nil, err
		}
		if err := m.Module.RegisterBuffer("running_var", m.runningVar); err != nil {
			return nil, err
		}
		if err := m.Module.RegisterBuffer("num_batches_tracked", m.numBatchesTracked); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Weight/Bias expose γ/β (nil when affine=false).
func (m *InstanceNorm2d[T]) Weight() *gotorch.Tensor[T] { return m.weight }
func (m *InstanceNorm2d[T]) Bias() *gotorch.Tensor[T]   { return m.bias }

// RunningMean/RunningVar expose the buffers (nil when trackRunningStats=false).
func (m *InstanceNorm2d[T]) RunningMean() *gotorch.Tensor[T] { return m.runningMean }
func (m *InstanceNorm2d[T]) RunningVar() *gotorch.Tensor[T]  { return m.runningVar }

// Forward: train → per-(N,C) statistics (+ running update when tracking);
// eval → running statistics. One Custom node carries γ/β gradients.
func (m *InstanceNorm2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	shape := x.Shape()
	if len(shape) != 4 || shape[1] != m.numFeatures {
		return nil, fmt.Errorf("nn: instancenorm expects [N,C,H,W] with C=%d, got %v", m.numFeatures, shape)
	}
	return m.forwardBody(x, shape)
}

func (m *InstanceNorm2d[T]) forwardBody(x *gotorch.Tensor[T], shape []int) (*gotorch.Tensor[T], error) {
	if !m.Training {
		if m.runningMean == nil {
			// torch errors on eval without tracked stats.
			return nil, fmt.Errorf("nn: instancenorm eval requires track_running_stats")
		}
		saved := struct{ invstd []float64 }{}
		return gotorch.Custom("nn.InstanceNorm2d.eval", []*gotorch.Tensor[T]{x, m.weight, m.bias},
			func() (*gotorch.Tensor[T], error) {
				c, hw := shape[1], shape[2]*shape[3]
				in := x.Data()
				out := make([]T, len(in))
				rm, rv := m.runningMean.Data(), m.runningVar.Data()
				mean := make([]float64, c)
				invstd := make([]float64, c)
				for ch := range c {
					mean[ch] = toF64(rm[ch])
					invstd[ch] = 1 / math.Sqrt(toF64(rv[ch])+m.eps)
				}
				var wd, bd []T
				if m.weight != nil {
					wd, bd = m.weight.Data(), m.bias.Data()
				}
				for i, v := range in {
					ch := (i / hw) % c
					u := (toF64(v) - mean[ch]) * invstd[ch]
					if wd != nil {
						u *= toF64(wd[ch])
					}
					if bd != nil {
						u += toF64(bd[ch])
					}
					out[i] = fromF64[T](u)
				}
				saved.invstd = invstd
				return gotorch.New(out, shape...)
			},
			func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
				// dx = g·invstd·γ; γ/β grads like affine norms.
				invstd := saved.invstd
				c, hw := shape[1], shape[2]*shape[3]
				gd := g.Data()
				gx := make([]T, len(gd))
				gw := make([]T, c)
				gb := make([]T, c)
				var wd []T
				if m.weight != nil {
					wd = m.weight.Data()
				}
				for i, v := range gd {
					ch := (i / hw) % c
					gx[i] = scaleT(v, invstd[ch])
					if wd != nil {
						gx[i] = scaleT(gx[i], toF64(wd[ch]))
						gw[ch] = tAdd(gw[ch], scaleT(v, invstd[ch]))
					}
					gb[ch] = tAdd(gb[ch], v)
				}
				gxt, err := gotorch.New(gx, shape...)
				if err != nil {
					return nil, err
				}
				grads := []*gotorch.Tensor[T]{gxt}
				if m.weight != nil {
					gwt, _ := gotorch.New(gw, c)
					gbt, _ := gotorch.New(gb, c)
					grads = append(grads, gwt, gbt)
				}
				return grads, nil
			})
	}
	return gotorch.InstanceNorm(x, m.weight, m.bias, m.runningMean, m.runningVar, m.momentum, m.eps)
}

// InstanceNorm1d normalizes [N,C,L] per sample per channel over L
// (torch/nn/modules/instancenorm.py InstanceNorm1d). Same math as
// InstanceNorm2d with the input folded to the 4-D kernel (bit-identical
// reshape, torch probe).
type InstanceNorm1d[T gotorch.DType] struct {
	InstanceNorm2d[T]
}

// NewInstanceNorm1d builds a C-channel 1-D instance norm (defaults momentum
// 0.1, eps 1e-5).
func NewInstanceNorm1d[T gotorch.DType](numFeatures int, momentum, eps float64, affine, trackRunningStats bool) (*InstanceNorm1d[T], error) {
	m2, err := NewInstanceNorm2d[T](numFeatures, momentum, eps, affine, trackRunningStats)
	if err != nil {
		return nil, err
	}
	return &InstanceNorm1d[T]{InstanceNorm2d: *m2}, nil
}

// Forward folds [N,C,L] to the 4-D kernel and reshapes back.
func (m *InstanceNorm1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(x.Shape()) != 3 {
		return nil, fmt.Errorf("nn: instancenorm1d expects [N,C,L], got %v", x.Shape())
	}
	x4, back, err := batchNormFoldND[T](x)
	if err != nil {
		return nil, err
	}
	out, err := m.forwardBody(x4, x4.Shape())
	if err != nil {
		return nil, err
	}
	return back(out)
}

// InstanceNorm3d normalizes [N,C,D,H,W] per sample per channel over (D,H,W)
// (torch/nn/modules/instancenorm.py InstanceNorm3d). Same math as
// InstanceNorm2d with the input folded to the 4-D kernel (bit-identical
// reshape, torch probe: InstanceNorm3d(x5d) ==
// InstanceNorm2d(x5d.reshape(N,C,1,D·H·W)) exact).
type InstanceNorm3d[T gotorch.DType] struct {
	InstanceNorm2d[T]
}

// NewInstanceNorm3d builds a C-channel 3-D instance norm (defaults momentum
// 0.1, eps 1e-5).
func NewInstanceNorm3d[T gotorch.DType](numFeatures int, momentum, eps float64, affine, trackRunningStats bool) (*InstanceNorm3d[T], error) {
	m2, err := NewInstanceNorm2d[T](numFeatures, momentum, eps, affine, trackRunningStats)
	if err != nil {
		return nil, err
	}
	return &InstanceNorm3d[T]{InstanceNorm2d: *m2}, nil
}

// Forward folds [N,C,D,H,W] to the 4-D kernel and reshapes back.
func (m *InstanceNorm3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(x.Shape()) != 5 {
		return nil, fmt.Errorf("nn: instancenorm3d expects [N,C,D,H,W], got %v", x.Shape())
	}
	x4, back, err := batchNormFoldND[T](x)
	if err != nil {
		return nil, err
	}
	out, err := m.forwardBody(x4, x4.Shape())
	if err != nil {
		return nil, err
	}
	return back(out)
}
