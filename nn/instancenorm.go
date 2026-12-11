package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// InstanceNorm2d normalizes [N,C,H,W] per sample per channel over (H,W)
// — rank-generic: 1d=[N,C,L] over L, 3d=[N,C,D,H,W] over D·H·W share the
// same constructor, buffers and Forward path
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

// Weight exposes γ (nil when affine=false).
func (m *InstanceNorm2d[T]) Weight() *gotorch.Tensor[T] { return m.weight }

// Bias exposes β (nil when affine=false).
func (m *InstanceNorm2d[T]) Bias() *gotorch.Tensor[T] { return m.bias }

// RunningMean exposes the buffers (nil when trackRunningStats=false).
func (m *InstanceNorm2d[T]) RunningMean() *gotorch.Tensor[T] { return m.runningMean }

// RunningVar exposes the buffers (nil when trackRunningStats=false).
func (m *InstanceNorm2d[T]) RunningVar() *gotorch.Tensor[T] { return m.runningVar }

// Forward: train → per-(N,C) statistics (+ running update when tracking);
// eval → running statistics. One Custom node carries γ/β gradients. Rank
// generic: [N,C,L] / [N,C,H,W] / [N,C,D,H,W] share the per-channel plane
// length product(shape[2:]).
func (m *InstanceNorm2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	shape := x.Shape()
	if len(shape) < 3 || len(shape) > 5 || shape[1] != m.numFeatures {
		return nil, fmt.Errorf("nn: instancenorm expects [N,C,L]/[N,C,H,W]/[N,C,D,H,W] with C=%d, got %v", m.numFeatures, shape)
	}
	hw := prodTail(shape)
	if !m.Training {
		if m.runningMean == nil {
			// torch errors on eval without tracked stats.
			return nil, fmt.Errorf("nn: instancenorm eval requires track_running_stats")
		}
		saved := struct{ invstd []float64 }{}
		return gotorch.Custom("nn.InstanceNorm.eval", []*gotorch.Tensor[T]{x, m.weight, m.bias},
			func() (*gotorch.Tensor[T], error) {
				c := shape[1]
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
				c := shape[1]
				in := x.Data()
				gd := g.Data()
				gx := make([]T, len(gd))
				gw := make([]T, c)
				gb := make([]T, c)
				var wd []T
				if m.weight != nil {
					wd = m.weight.Data()
				}
				rm := m.runningMean.Data()
				half := isHalfGeneric[T]()
				var gw32, gb32 []float64
				if half {
					gw32 = make([]float64, c)
					gb32 = make([]float64, c)
				}
				for i, v := range gd {
					ch := (i / hw) % c
					xh := (toF64(in[i]) - toF64(rm[ch])) * invstd[ch] // torch gw = Σ g·x̂（原实现漏 (x−rm) 因子——公共缺陷，根因修复）
					if wd != nil {
						if half {
							// torch half eval backward：gx 单链单次编码；gw/gb f32
							// 累计单次编码（2.4.0 探针；T 域逐加在 bf16 漂移）。
							gx[i] = fromF64[T](toF64(v) * invstd[ch] * toF64(wd[ch]))
							gw32[ch] += toF64(v) * xh
							gb32[ch] += toF64(v)
						} else {
							gx[i] = scaleT(scaleT(v, invstd[ch]), toF64(wd[ch]))
							gw[ch] = tAdd(gw[ch], scaleT(v, xh))
						}
					} else {
						gx[i] = scaleT(v, invstd[ch])
						if half {
							gb32[ch] += toF64(v)
						}
					}
					if !half {
						gb[ch] = tAdd(gb[ch], v)
					}
				}
				if half {
					for ch := range c {
						if wd != nil {
							gw[ch] = fromF64[T](gw32[ch])
						}
						gb[ch] = fromF64[T](gb32[ch])
					}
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

// InstanceNorm1d is the 1-D form of InstanceNorm2d ([N,C,L] over L);
// the same constructor, buffers and Forward path
// (torch/nn/modules/instancenorm.py InstanceNorm1d).
type InstanceNorm1d[T gotorch.DType] = InstanceNorm2d[T]

// NewInstanceNorm1d builds a C-channel 1-D instance norm.
func NewInstanceNorm1d[T gotorch.DType](numFeatures int, momentum, eps float64, affine, trackRunningStats bool) (*InstanceNorm2d[T], error) {
	return NewInstanceNorm2d[T](numFeatures, momentum, eps, affine, trackRunningStats)
}

// InstanceNorm3d is the 3-D form of InstanceNorm2d ([N,C,D,H,W] over D·H·W);
// the same constructor, buffers and Forward path
// (torch/nn/modules/instancenorm.py InstanceNorm3d).
type InstanceNorm3d[T gotorch.DType] = InstanceNorm2d[T]

// NewInstanceNorm3d builds a C-channel 3-D instance norm.
func NewInstanceNorm3d[T gotorch.DType](numFeatures int, momentum, eps float64, affine, trackRunningStats bool) (*InstanceNorm2d[T], error) {
	return NewInstanceNorm2d[T](numFeatures, momentum, eps, affine, trackRunningStats)
}
