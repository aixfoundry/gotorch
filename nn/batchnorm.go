package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// BatchNorm2d normalizes [N,C,H,W] over (N,H,W) per channel — rank-generic:
// 1d=[N,C,L] over (N,L), 3d=[N,C,D,H,W] over (N,D,H,W) share the same
// constructor, buffers and Forward path (torch/nn/modules/batchnorm.py).
// Train uses batch statistics and updates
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
	b.Module.syncSelf = any(b).(paramSyncer[T])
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

// Weight exposes γ.
func (b *BatchNorm2d[T]) Weight() *gotorch.Tensor[T] { return b.weight }

// Bias exposes β.
func (b *BatchNorm2d[T]) Bias() *gotorch.Tensor[T] { return b.bias }

// RunningMean exposes the buffers for tests and checkpoints.
func (b *BatchNorm2d[T]) RunningMean() *gotorch.Tensor[T] { return b.runningMean }

// RunningVar exposes the buffers for tests and checkpoints.
func (b *BatchNorm2d[T]) RunningVar() *gotorch.Tensor[T] { return b.runningVar }

// Forward: train → normalize with batch (N,·spatial) stats and update
// running via exponential average; eval → normalize with running stats. One
// Custom node carries γ/β gradients (PyTorch native_batch_norm). Rank
// generalization: 1d=[N,C,L], 2d=[N,C,H,W], 3d=[N,C,D,H,W] share the same
// per-channel statistics over N·(spatial product).
func (b *BatchNorm2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	shape := x.Shape()
	// torch BatchNorm1d 也接受 rank-2 非批输入 [C,L]：折叠为 [1,C,L] 计算后还原。
	unbatched := len(shape) == 2
	if unbatched {
		x, _ = x.Reshape(1, shape[0], shape[1])
		shape = x.Shape()
	}
	if len(shape) < 3 || len(shape) > 5 || shape[1] != b.numFeatures {
		return nil, fmt.Errorf("nn: batchnorm expects [C,L]/[N,C,L]/[N,C,H,W]/[N,C,D,H,W] with C=%d, got %v", b.numFeatures, shape)
	}
	per := prodTail(shape) // spatial elements per (n,c) cell
	c := shape[1]
	m := perChannelStats[T]{per: per, c: c, eps: b.eps, momentum: b.momentum,
		numFeatures: b.numFeatures, training: b.Training,
		runningMean: b.runningMean, runningVar: b.runningVar, tracked: b.numBatchesTracked,
		weight: b.weight, bias: b.bias}
	// ONNX 导出：eval BN 把 running_mean/var 注册为 trace 常量（initializer
	// 路径），ID 经侧信道随 Custom 节点交给映射表（5 输入
	// BatchNormalization）。本体是纯 Go 内核（无内部根 record），无需暂停。
	if rmID, ok := gotorch.TraceMarkConst(b.runningMean); ok {
		if rvID, ok2 := gotorch.TraceMarkConst(b.runningVar); ok2 {
			gotorch.TraceAttrs("eps", b.eps, "rm", rmID, "rv", rvID)
		}
	}
	out, err := (&m).forward(x, shape, "nn.BatchNorm2d")
	if err != nil {
		return nil, err
	}
	// GPU 训练态 running 更新回传了新驻留副本：同步模块字段（注册表条目
	// 由下次 SwapParams 刷新——仅影响再次换装，无正确性影响）
	if m.runningMean != b.runningMean && m.runningMean != nil {
		b.runningMean = m.runningMean
		b.runningVar = m.runningVar
		b.buffers["running_mean"] = m.runningMean
		b.buffers["running_var"] = m.runningVar
	}
	if unbatched {
		return out.Reshape(shape[1], shape[2])
	}
	return out, nil
}

// prodTail multiplies shape[2:] — the spatial length of the per-(n,c) plane.
func prodTail(shape []int) int {
	p := 1
	for _, d := range shape[2:] {
		p *= d
	}
	return p
}

// perChannelStats carries the shared batch-norm state for the rank-generic
// Forward (1d/2d/3d): per-(n,c) cell length, channel count, hyperparameters
// and the registered parameter/buffer tensors.
type perChannelStats[T gotorch.DType] struct {
	per         int
	c           int
	eps         float64
	momentum    float64
	numFeatures int
	training    bool
	runningMean *gotorch.Tensor[T]
	runningVar  *gotorch.Tensor[T]
	tracked     *gotorch.Tensor[T]
	weight      *gotorch.Tensor[T]
	bias        *gotorch.Tensor[T]
}

// forward runs the rank-generic batch norm over x [N,C,*]: train uses true
// batch mean and biased variance per channel (running buffers updated with
// the exponential mix), eval normalizes with the running statistics; one
// Custom node carries x/γ/β gradients.
func (s *perChannelStats[T]) forward(x *gotorch.Tensor[T], shape []int, name string) (*gotorch.Tensor[T], error) {
	per, c := s.per, s.c
	saved := struct {
		mean, invstd []float64
	}{}
	var gSaved *gotorch.Tensor[float32] // GPU 路径驻留 [mean|var]
	return gotorch.Custom(name, []*gotorch.Tensor[T]{x, s.weight, s.bias},
		func() (*gotorch.Tensor[T], error) {
			n := shape[0]
			// 设备驻留输入或参数走 GPU 分发（float32；running 留宿主，
			// batch stats D2H 供 running 更新；宿主输入自动 H2D）。
			if x.Impl.Dev != nil || s.weight.Impl.Dev != nil {
				xf, ok := any(x).(*gotorch.Tensor[float32])
				if !ok {
					return nil, fmt.Errorf("nn: batchnorm: device residency only supported for float32")
				}
				if gotorch.GPUHook == nil || gotorch.GPUHook.BNForward == nil {
					return nil, fmt.Errorf("nn: batchnorm: resident input requires the gotorch/gpu package")
				}
				af := func(t *gotorch.Tensor[T]) *gotorch.Tensor[float32] {
					if t == nil {
						return nil
					}
					f, _ := any(t).(*gotorch.Tensor[float32])
					return f
				}
				wf, bf := af(s.weight), af(s.bias)
				rmf, rvf := af(s.runningMean), af(s.runningVar)
				if s.training && (rmf == nil || rvf == nil) {
					return nil, fmt.Errorf("nn: batchnorm: training bn with resident input requires the gpu package (running stats uploaded automatically)")
				}
				outD, gSavedD, meanStat, varStat, handled, err := gotorch.GPUHook.BNForward(xf, wf, bf, rmf, rvf, s.training, s.eps, s.momentum, n, c, per)
				if err != nil {
					return nil, err
				}
				if !handled {
					return nil, fmt.Errorf("nn: batchnorm: gpu hook did not handle resident input")
				}
				gSaved = gSavedD
				if s.training && s.runningMean != nil && meanStat != nil {
					// 宿主 running 更新（与 CPU 路径同式：biased var）。
					// SwapParamsResident 会把 running 统计也换成驻留副本：
					// Fetch 回宿主更新后回传新驻留副本（s 字段同步，调用方
					// Forward 再同步回模块字段与注册表）。f32 专用（驻留
					// 本就 f32-only）。
					rmU, rvU := s.runningMean, s.runningVar
					if rmf2, ok2 := any(rmU).(*gotorch.Tensor[float32]); ok2 && rmU.Impl.Dev != nil {
						fh, ferr := gotorch.GPUHook.FetchToHost(rmf2)
						if ferr != nil {
							return nil, ferr
						}
						fv2, ok3 := any(rvU).(*gotorch.Tensor[float32])
						if !ok3 {
							return nil, fmt.Errorf("nn: batchnorm: resident running stats must be float32")
						}
						fv, ferr := gotorch.GPUHook.FetchToHost(fv2)
						if ferr != nil {
							return nil, ferr
						}
						rmU, rvU = any(fh).(*gotorch.Tensor[T]), any(fv).(*gotorch.Tensor[T])
					}
					rm, rv := rmU.Data(), rvU.Data()
					tr := s.tracked.Data()
					bn := float64(1 - s.momentum)
					for ch := range c {
						rm[ch] = fromF64[T](bn*toF64(rm[ch]) + s.momentum*toF64(meanStat[ch]))
						rv[ch] = fromF64[T](bn*toF64(rv[ch]) + s.momentum*toF64(varStat[ch]))
					}
					tr[0] = tAdd(tr[0], fromF64[T](1))
					if rmU != s.runningMean {
						nr, ferr := gotorch.GPUHook.ResidentFromHost(any(rmU).(*gotorch.Tensor[float32]))
						if ferr != nil {
							return nil, ferr
						}
						nv, ferr := gotorch.GPUHook.ResidentFromHost(any(rvU).(*gotorch.Tensor[float32]))
						if ferr != nil {
							return nil, ferr
						}
						s.runningMean = any(nr).(*gotorch.Tensor[T])
						s.runningVar = any(nv).(*gotorch.Tensor[T])
					}
				}
				return any(outD).(*gotorch.Tensor[T]), nil
			}
			in := x.Data()
			var mean, invstd []float64
			if s.training {
				mean = make([]float64, c)
				m2 := make([]float64, c)
				// 两遍：先求真 batch mean（与 torch 一致），再累积中心二阶矩。
				for i, v := range in {
					mean[(i/per)%c] += toF64(v)
				}
				for ch := range c {
					mean[ch] /= float64(n * per)
				}
				for i, v := range in {
					d := toF64(v) - mean[(i/per)%c]
					m2[(i/per)%c] += d * d
				}
				invstd = make([]float64, c)
				for ch := range c {
					varr := m2[ch] / float64(n*per)
					invstd[ch] = 1 / math.Sqrt(varr+s.eps)
				}
				// running = (1-momentum)*running + momentum*batch
				bn := float64(1 - s.momentum)
				rm, rv := s.runningMean.Data(), s.runningVar.Data()
				for ch := range c {
					varr := m2[ch] / float64(n*per)
					rm[ch] = fromF64[T](bn*toF64(rm[ch]) + s.momentum*mean[ch])
					rv[ch] = fromF64[T](bn*toF64(rv[ch]) + s.momentum*varr)
				}
				tr := s.tracked.Data()
				tr[0] = tAdd(tr[0], fromF64[T](1))
			} else {
				mean = make([]float64, c)
				invstd = make([]float64, c)
				rm, rv := s.runningMean.Data(), s.runningVar.Data()
				for ch := range c {
					mean[ch] = toF64(rm[ch])
					invstd[ch] = 1 / math.Sqrt(toF64(rv[ch])+s.eps)
				}
			}
			out := make([]T, len(in))
			w, bi := s.weight.Data(), s.bias.Data()
			if s.training {
				for i, v := range in {
					ch := (i / per) % c
					out[i] = fromF64[T]((toF64(v)-mean[ch])*invstd[ch]*toF64(w[ch]) + toF64(bi[ch]))
				}
			} else {
				// eval：Data() 线性序即 [n,c,per]，通道块连续——按块取
				// 标量系数（通道索引与除法移出内层，逐元素表达式不变，
				// 逐位一致），块间不相交可并行。
				block := func(lo, hi int) {
					for blk := lo; blk < hi; blk++ {
						ch := blk % c
						m, iv, wv, bv := mean[ch], invstd[ch], toF64(w[ch]), toF64(bi[ch])
						seg := in[blk*per : (blk+1)*per]
						dst := out[blk*per : (blk+1)*per]
						for i, v := range seg {
							dst[i] = fromF64[T]((toF64(v)-m)*iv*wv + bv)
						}
					}
				}
				blocks := len(in) / per
				if blocks >= 8 && len(in) >= 1<<20 {
					gotorch.ParallelFor(blocks, block)
				} else {
					block(0, blocks)
				}
			}
			// save batch statistics for backward
			saved.mean, saved.invstd = mean, invstd
			return gotorch.New(out, shape...)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			// 驻留感知：x/g 任一驻留即走 GPU 分发（宿主侧由内核 stage
			// H2D——gpu.Binary 标量反向 stage(g) 同约定）。混合驻留
			// （下游节点回传宿主 g 撞驻留 x）走 GPU 分发，避免落宿主路径
			// 触发 Data() panic。
			if g.Impl.Dev != nil || x.Impl.Dev != nil {
				gf, ok := any(g).(*gotorch.Tensor[float32])
				xf, okX := any(x).(*gotorch.Tensor[float32])
				if !ok || !okX {
					return nil, fmt.Errorf("nn: batchnorm: device residency only supported for float32")
				}
				if gotorch.GPUHook == nil || gotorch.GPUHook.BNBackward == nil {
					return nil, fmt.Errorf("nn: batchnorm: resident grad requires the gotorch/gpu package")
				}
				af := func(t *gotorch.Tensor[T]) *gotorch.Tensor[float32] {
					if t == nil {
						return nil
					}
					f, _ := any(t).(*gotorch.Tensor[float32])
					return f
				}
				dx, dgamma, dbeta, handled, err := gotorch.GPUHook.BNBackward(xf, af(s.weight), af(s.bias), gf, gSaved, s.eps, shape[0], c, per, s.training, s.weight != nil)
				if err != nil {
					return nil, err
				}
				if !handled {
					return nil, fmt.Errorf("nn: batchnorm: gpu hook did not handle resident grad")
				}
				res := []*gotorch.Tensor[T]{any(dx).(*gotorch.Tensor[T])}
				if s.weight != nil {
					res = append(res, any(dgamma).(*gotorch.Tensor[T]))
				}
				if s.bias != nil {
					res = append(res, any(dbeta).(*gotorch.Tensor[T]))
				}
				return res, nil
			}
			gshape := g.Shape()
			n := gshape[0]
			gd, xd := g.Data(), x.Data()
			gx := make([]T, len(gd))
			gw := make([]T, c)
			gb := make([]T, c)
			w := s.weight.Data()
			mean, invstd := saved.mean, saved.invstd
			// per-channel sums (needed for the batch terms in train mode)
			sumG := make([]float64, c)
			sumGXh := make([]float64, c)
			half := isHalfGeneric[T]()
			var gw32, gb32 []float64
			if half {
				gw32 = make([]float64, c)
				gb32 = make([]float64, c)
			}
			for i, v := range gd {
				ch := (i / per) % c
				xh := (toF64(xd[i]) - mean[ch]) * invstd[ch]
				if half && !s.training {
					// torch half eval backward：gw/gb f32 累计单次编码
					// （2.4.0 探针；T 域逐加漂移）。
					gb32[ch] += toF64(v)
					gw32[ch] += toF64(v) * xh
				} else {
					gb[ch] = tAdd(gb[ch], v)
					gw[ch] = tAdd(gw[ch], scaleT(v, xh))
				}
				sumG[ch] += toF64(v)
				sumGXh[ch] += toF64(v) * xh
				// 双重 scaleT（逐 op 编码）与 torch half eval gx 逐位一致
				// （2.4.0 探针；单链融合反而差位，保持原域）。
				gx[i] = scaleT(scaleT(v, invstd[ch]), toF64(w[ch]))
			}
			if half && !s.training {
				for ch := range c {
					if s.weight != nil {
						gw[ch] = fromF64[T](gw32[ch])
					}
					gb[ch] = fromF64[T](gb32[ch])
				}
			}
			if s.training {
				// dL/dx = γ·invstd/m · (m·g − Σg − x̂·Σ(g·x̂)), m = N·spatial
				// (torch native_batch_norm: dL/dx̂ = γ·g folds through the
				// γ-weighted sums; verified against torch 2.12.1 autograd)
				for i := range gx {
					ch := (i / per) % c
					xh := (toF64(xd[i]) - mean[ch]) * invstd[ch]
					gx[i] = scaleT(fromF64[T](toF64(w[ch])*invstd[ch]/float64(n*per)),
						float64(n*per)*toF64(gd[i])-sumG[ch]-xh*sumGXh[ch])
				}
			}
			gxt, err := gotorch.New(gx, gshape...)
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

// BatchNorm1d normalizes [N,C,L] over (N,L) per channel — the 1-D form of
// BatchNorm2d sharing its state and running-stats logic
// (torch/nn/modules/batchnorm.py BatchNorm1d).
type BatchNorm1d[T gotorch.DType] = BatchNorm2d[T]

// NewBatchNorm1d builds a C-channel 1-D batch norm ([N,C,L]).
func NewBatchNorm1d[T gotorch.DType](numFeatures int, momentum, eps float64) (*BatchNorm2d[T], error) {
	return NewBatchNorm2d[T](numFeatures, momentum, eps)
}

// BatchNorm3d normalizes [N,C,D,H,W] over (N,D,H,W) per channel — the 3-D
// form of BatchNorm2d sharing its state and running-stats logic
// (torch/nn/modules/batchnorm.py BatchNorm3d).
type BatchNorm3d[T gotorch.DType] = BatchNorm2d[T]

// NewBatchNorm3d builds a C-channel 3-D batch norm ([N,C,D,H,W]).
func NewBatchNorm3d[T gotorch.DType](numFeatures int, momentum, eps float64) (*BatchNorm2d[T], error) {
	return NewBatchNorm2d[T](numFeatures, momentum, eps)
}

func (b *BatchNorm2d[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	switch name {
	case "weight":
		b.weight = t
	case "bias":
		b.bias = t
	case "running_mean":
		b.runningMean = t
	case "running_var":
		b.runningVar = t
	}
}
