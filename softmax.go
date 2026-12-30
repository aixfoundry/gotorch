package gotorch

import (
	"fmt"
	"math"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// Softmax/LogSoftmax transcribed from torch/nn/functional.py softmax
// (functional.py:2223) and log_softmax (functional.py:2340): both reduce over
// one normalized dim, subtracting the per-slice max for stability (the
// _log_softmax / softmax CPU kernels).

// gpuMidDimSoftmax 驻留 f32 中间维 softmax 的设备侧路径：StridedGatherF32
// 把 dim d 排到尾维物化（无 PCIe 往返，捕获窗内合法）→ 末维内核直跑 →
// 逆排列 gather 回原 sizes 布局。不支持形态返回 nil,false（调用方回退
// 宿主 round-trip）。requires-grad 张量拒绝（此路径无反向；round-trip 对
// grad 张量本就显式报错，不得在此静默丢图）。
func gpuMidDimSoftmax(tf *Tensor[float32], d int, logMode bool) (*Tensor[float32], bool) {
	if GPUHook == nil || GPUHook.SoftmaxLastDim == nil {
		return nil, false
	}
	impl := tf.Impl
	sizes := impl.Sizes
	n := len(sizes)
	if impl.Dev == nil || impl.Numel == 0 || n > 8 || impl.Numel > 1<<31 {
		return nil, false
	}
	if impl.RequiresGrad || impl.GradFn != nil {
		return nil, false
	}
	dn := sizes[d]
	inner, outer := 1, 1
	for i := d + 1; i < n; i++ {
		inner *= sizes[i]
	}
	for i := range d {
		outer *= sizes[i]
	}
	numel := int64(impl.Numel)
	int64s := func(v []int) []int64 {
		out := make([]int64, len(v))
		for i, x := range v {
			out[i] = int64(x)
		}
		return out
	}
	// 正排列 [dims<d, dims>d, d]：输出缓冲线性布局 [outer, inner, dn]
	permS := make([]int64, 0, n)
	permSt := make([]int64, 0, n)
	for i := range n {
		if i != d {
			permS = append(permS, int64(sizes[i]))
			permSt = append(permSt, int64(impl.Strides[i]))
		}
	}
	permS = append(permS, int64(sizes[d]))
	permSt = append(permSt, int64(impl.Strides[d]))
	buf, err := igpu.NewBuffer(uint64(numel) * 4)
	if err != nil {
		return nil, false
	}
	if err := igpu.StridedGatherF32(impl.Dev.Ptr()+igpu.DevicePtr(impl.Offset*4), buf.Ptr(), 0, permS, permSt, numel); err != nil {
		buf.Free()
		return nil, false
	}
	av := &Tensor[float32]{Impl: &TensorImpl[float32]{Dev: buf}}
	if err := av.Impl.SetSizesAndStrides([]int{outer, inner, dn}, nil); err != nil {
		buf.Free()
		return nil, false
	}
	out, handled, err := GPUHook.SoftmaxLastDim(av, logMode)
	if !handled || err != nil || out == nil {
		buf.Free()
		return nil, false
	}
	// 逆排列：[outer,inner,dn] 缓冲 → 逻辑 [sizes]，d 维 stride=1
	back := make([]int64, n)
	prod := inner * dn
	for i := d - 1; i >= 0; i-- {
		back[i] = int64(prod)
		prod *= sizes[i]
	}
	back[d] = 1
	prod = dn
	for i := n - 1; i > d; i-- {
		back[i] = int64(prod)
		prod *= sizes[i]
	}
	outBuf, err := igpu.NewBuffer(uint64(numel) * 4)
	if err != nil {
		out.Impl.Dev.Free()
		return nil, false
	}
	if err := igpu.StridedGatherF32(out.Impl.Dev.Ptr(), outBuf.Ptr(), 0, int64s(sizes), back, numel); err != nil {
		buf.Free()
		out.Impl.Dev.Free()
		outBuf.Free()
		return nil, false
	}
	buf.Free()
	out.Impl.Dev.Free()
	res := &Tensor[float32]{Impl: &TensorImpl[float32]{Dev: outBuf}}
	if err := res.Impl.SetSizesAndStrides(append([]int(nil), sizes...), nil); err != nil {
		outBuf.Free()
		return nil, false
	}
	return res, true
}

// Softmax computes exp(x−max)/Σ exp(x−max) along dim (aten::softmax).
// Backward is the standard softmax Jacobian per slice: dx = out·(g − Σ(out·g))
// (derivatives.yaml softmax.dim_int with the sum folded to one dim).
func (t *Tensor[T]) Softmax(dim int) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	n := len(sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: softmax dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if GPUHook != nil && GPUHook.SoftmaxLastDim != nil {
		if d == n-1 {
			if out, handled, err := gpuDispatchSoftmax(t, false, GPUHook.SoftmaxLastDim); handled {
				return out, err
			}
		} else if tf, ok := any(t).(*Tensor[float32]); ok && tf.Impl.Dev != nil {
			// 设备侧路径：strided 物化（StridedGatherF32）+ 末维内核，
			// 无 PCIe 往返且捕获窗合法；不支持形态回退宿主 round-trip。
			if sm, ok2 := gpuMidDimSoftmax(tf, d, false); ok2 && !tf.Impl.RequiresGrad && tf.Impl.GradFn == nil {
				return any(sm).(*Tensor[T]), nil
			}
			// GPU kernel is last-dim only: round-trip through the host
			// for middle-dim softmax（小张量宿主路径开销可接受）。
			// grad 追踪张量走 Custom 节点：forward 宿主往返；backward 把
			// 驻留 g 取回宿主过同款宿主 softmax 反向再驻留（parity sweep
			// softmax mid-dim 断链钉——裸往返丢图，backward no grad_fn）。
			rt, err := softmaxRoundTrip(tf, d, false)
			if err != nil {
				return nil, err
			}
			return any(rt).(*Tensor[T]), nil
		}
	}
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: softmax of empty tensor", ErrShapeMismatch)
	}
	dn := sizes[d]
	outer := product(sizes[:d])
	inner := product(sizes[d+1:])
	var outData []T
	halfFwd := isHalfT[T]()
	TraceAttrs("axis", int64(d))
	return record("Softmax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			xf := logicalFloats(t)
			outData = make([]T, len(xf))
			// 切片 (o,i) 间零依赖、写区域互斥——行并行逐位等价（契约条文 4）
			runSlices := func(lo, hi int) {
				for s := lo; s < hi; s++ {
					o, i := s/inner, s%inner
					base := (o*dn)*inner + i
					mx := xf[base]
					for j := 1; j < dn; j++ {
						mx = max(mx, xf[base+j*inner])
					}
					if halfFwd {
						// torch half 内核：float 累计后一次 RNE 回写（两段
						// 编码模型 73/200 行差，单次编码 200/200——探针）。
						var sum float64
						for j := range dn {
							sum += expF64(xf[base+j*inner] - mx)
						}
						for j := range dn {
							outData[base+j*inner] = fromFloat64[T](expF64(xf[base+j*inner]-mx) / sum)
						}
						continue
					}
					var sum float64
					for j := range dn {
						v := expF64(xf[base+j*inner] - mx)
						outData[base+j*inner] = fromFloat64[T](v)
						sum += v
					}
					for j := range dn {
						p := base + j*inner
						outData[p] = fromFloat64[T](asFloat64(outData[p]) / sum)
					}
				}
			}
			if len(xf) >= elementwiseParallelThreshold {
				parallelFor(outer*inner, runSlices)
			} else {
				runSlices(0, outer*inner)
			}
			return tensorFrom(outData, sizes)
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			// dx_j = p_j·(g_j − Σ_k p_k·g_k) per slice along dim. half 味道
			// （torch half backward 内核，2.4.0 探针 8/8 逐位一致）：dot 在
			// T 域累加（f16 算术），dx = p·(g−dot) 在 f32 域单表达式后 RNE
			// 回写；f32/f64 维持 f64 累计原语义。
			if graphingBackward() {
				// create_graph：dx = p·(g − expand(Σ p·g))，recorded 复合
				//（f64/f32 与 fused 同序同内核；half 走 T 域算子，容差单列）。
				m, err := out.Mul(g)
				if err != nil {
					return nil, err
				}
				dot, err := m.Sum(d)
				if err != nil {
					return nil, err
				}
				dotE, err := expandDimsBack(dot, sizes, []int{d})
				if err != nil {
					return nil, err
				}
				diff, err := g.Sub(dotE)
				if err != nil {
					return nil, err
				}
				ga, err := out.Mul(diff)
				return []*Tensor[T]{ga}, err
			}
			gf := logicalFloats(g)
			gx := make([]T, len(gf))
			if isHalfT[T]() {
				gt := make([]T, len(gf))
				k := 0
				for v := range g.IterSeq() {
					gt[k] = v
					k++
				}
				ads, mls := arith[T]().add, arith[T]().mul
				for o := range outer {
					for ii := range inner {
						base := (o*dn)*inner + ii
						var dot T
						for j := range dn {
							dot = ads(dot, mls(outData[base+j*inner], gt[base+j*inner]))
						}
						for j := range dn {
							p := base + j*inner
							gx[p] = fromFloat64[T](asFloat64(outData[p]) * (gf[p] - asFloat64(dot)))
						}
					}
				}
				gxt, err := tensorFrom(gx, sizes)
				return []*Tensor[T]{gxt}, err
			}
			for o := range outer {
				for i := range inner {
					base := (o*dn)*inner + i
					var dot float64
					for j := range dn {
						dot += asFloat64(outData[base+j*inner]) * gf[base+j*inner]
					}
					for j := range dn {
						p := base + j*inner
						gx[p] = fromFloat64[T](asFloat64(outData[p]) * (gf[p] - dot))
					}
				}
			}
			gxt, err := tensorFrom(gx, sizes)
			return []*Tensor[T]{gxt}, err
		},
		// jvp：t−y·Σ(y·t) 行结构（= backward 复合取 cotangent=tangent，
		// 同序复用：p⊙(t−expand(Σ p⊙t))）。
		func(_, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			m, err := o.Mul(tans[0])
			if err != nil {
				return nil, err
			}
			dot, err := m.Sum(d)
			if err != nil {
				return nil, err
			}
			dotE, err := expandDimsBack(dot, sizes, []int{d})
			if err != nil {
				return nil, err
			}
			diff, err := tans[0].Sub(dotE)
			if err != nil {
				return nil, err
			}
			return o.Mul(diff)
		})
}

// Softmax is the function form of (*Tensor[T]).Softmax.
func Softmax[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.Softmax(dim) }

// softmaxRoundTrip 驻留 f32 中间维 softmax/log_softmax 的可微宿主往返
// （Custom 节点：forward 取回宿主过宿主核、结果驻留回传；backward 取回
// 驻留 g，按 torch 语义在宿主算 dx 再驻留——裸往返丢图，parity sweep
// softmax mid-dim 断链钉）。非 f32 调用方不可达（f32 分支守卫）。
func softmaxRoundTrip(t *Tensor[float32], d int, logMode bool) (*Tensor[float32], error) {
	var fwd func(*Tensor[float32]) (*Tensor[float32], error)
	if logMode {
		fwd = func(h *Tensor[float32]) (*Tensor[float32], error) { return h.LogSoftmax(d) }
	} else {
		fwd = func(h *Tensor[float32]) (*Tensor[float32], error) { return h.Softmax(d) }
	}
	softmaxBwd := func(g, out *Tensor[float32]) (*Tensor[float32], error) {
		gf := logicalFloats(g)
		of := logicalFloats(out)
		sizes := t.Impl.Sizes
		dn := sizes[d]
		outer := product(sizes[:d])
		inner := product(sizes[d+1:])
		gx := make([]float64, len(gf))
		if logMode {
			// dx = g − exp(out)·Σg per slice（torch
			// _log_softmax_backward_data）
			for o := range outer {
				for i := range inner {
					base := (o*dn)*inner + i
					var dot float64
					for j := range dn {
						p := base + j*inner
						dot += gf[p]
					}
					for j := range dn {
						p := base + j*inner
						gx[p] = gf[p] - math.Exp(of[p])*dot
					}
				}
			}
		} else {
			// dx = p·(g − Σ p·g per slice)
			for o := range outer {
				for i := range inner {
					base := (o*dn)*inner + i
					var dot float64
					for j := range dn {
						p := base + j*inner
						dot += of[p] * gf[p]
					}
					for j := range dn {
						p := base + j*inner
						gx[p] = of[p] * (gf[p] - dot)
					}
				}
			}
		}
		gxt, err := tensorFrom(floatsAsT[float32](gx), sizes)
		if err != nil {
			return nil, err
		}
		return gxt, nil
	}
	return Custom("softmaxRT", []*Tensor[float32]{t},
		func() (*Tensor[float32], error) {
			h, err := GPUHook.FetchToHost(t)
			if err != nil {
				return nil, err
			}
			sm, err := fwd(h)
			if err != nil {
				return nil, err
			}
			r, err := GPUHook.ResidentFromHost(sm)
			if err != nil {
				return nil, err
			}
			return r, nil
		},
		func(g, out *Tensor[float32]) ([]*Tensor[float32], error) {
			gh, err := GPUHook.FetchToHost(g)
			if err != nil {
				return nil, err
			}
			oh, err := GPUHook.FetchToHost(out)
			if err != nil {
				return nil, err
			}
			dx, err := softmaxBwd(gh, oh)
			if err != nil {
				return nil, err
			}
			r, err := GPUHook.ResidentFromHost(dx)
			if err != nil {
				return nil, err
			}
			return []*Tensor[float32]{r}, nil
		})
}

// LogSoftmax computes x − max − log Σ exp(x − max) along dim
// (aten::log_softmax, stable form). Backward per derivatives.yaml
// _log_softmax_backward_data: dx = g − softmax(x)·Σ g per slice.
func (t *Tensor[T]) LogSoftmax(dim int) (*Tensor[T], error) {
	sizes := t.Impl.Sizes
	n := len(sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: log_softmax dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if GPUHook != nil && GPUHook.SoftmaxLastDim != nil {
		if d == n-1 {
			if out, handled, err := gpuDispatchSoftmax(t, true, GPUHook.SoftmaxLastDim); handled {
				return out, err
			}
		} else if tf, ok := any(t).(*Tensor[float32]); ok && tf.Impl.Dev != nil {
			// 设备侧路径同 Softmax（logMode）。
			if sm, ok2 := gpuMidDimSoftmax(tf, d, true); ok2 && !tf.Impl.RequiresGrad && tf.Impl.GradFn == nil {
				return any(sm).(*Tensor[T]), nil
			}
			// GPU kernel is last-dim only: round-trip through the host
			// (log_softmax over a middle dim; tensors are small)——
			// grad 追踪走 softmaxRoundTrip 可微往返（同 Softmax）。
			rt, err := softmaxRoundTrip(tf, d, true)
			if err != nil {
				return nil, err
			}
			return any(rt).(*Tensor[T]), nil
		}
	}
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: log_softmax of empty tensor", ErrShapeMismatch)
	}
	dn := sizes[d]
	outer := product(sizes[:d])
	inner := product(sizes[d+1:])
	// probs saves softmax(x) so backward needs no recompute; for half flavors
	// backward 重算 exp(out)（torch _log_softmax_backward_data 语义）。
	var outData []T
	var probs []float64
	return record("LogSoftmax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			xf := logicalFloats(t)
			out := make([]T, len(xf))
			outData = out
			probs = make([]float64, len(xf))
			// 切片间零依赖（含 probs/out 写区域互斥）——行并行逐位等价
			runSlices := func(lo, hi int) {
				for s := lo; s < hi; s++ {
					o, i := s/inner, s%inner
					base := (o*dn)*inner + i
					mx := xf[base]
					for j := 1; j < dn; j++ {
						mx = max(mx, xf[base+j*inner])
					}
					var sum float64
					for j := range dn {
						sum += expF64(xf[base+j*inner] - mx)
					}
					logZ := mx + math.Log(sum)
					for j := range dn {
						p := base + j*inner
						probs[p] = expF64(xf[p] - logZ)
						out[p] = fromFloat64[T](xf[p] - logZ)
					}
				}
			}
			if len(xf) >= elementwiseParallelThreshold {
				parallelFor(outer*inner, runSlices)
			} else {
				runSlices(0, outer*inner)
			}
			return tensorFrom(out, sizes)
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// create_graph：dx = g − softmax(x)·Σg（torch
				// _log_softmax_backward_data），recorded 复合：p = exp(out)。
				p, err := out.Exp()
				if err != nil {
					return nil, err
				}
				sg, err := g.Sum(d)
				if err != nil {
					return nil, err
				}
				sgE, err := expandDimsBack(sg, sizes, []int{d})
				if err != nil {
					return nil, err
				}
				ps, err := p.Mul(sgE)
				if err != nil {
					return nil, err
				}
				ga, err := g.Sub(ps)
				return []*Tensor[T]{ga}, err
			}
			gf := logicalFloats(g)
			gx := make([]T, len(gf))
			if isHalfT[T]() {
				// torch half backward（2.4.0 探针 8/8 逐位）：p = exp(out)
				// 取 f32，Σg f32 累加，dx = g − p·Σg 为 f32 单表达式后 RNE
				// 回写；f32/f64 维持原 f64 语义。
				for o := range outer {
					for ii := range inner {
						base := (o*dn)*inner + ii
						var ss float32
						for j := range dn {
							ss += float32(gf[base+j*inner])
						}
						for j := range dn {
							p := base + j*inner
							pr := float32(expF64(asFloat64(outData[p])))
							gx[p] = fromFloat64[T](float64(float32(gf[p]) - pr*ss))
						}
					}
				}
				gxt, err := tensorFrom(gx, sizes)
				return []*Tensor[T]{gxt}, err
			}
			for o := range outer {
				for i := range inner {
					base := (o*dn)*inner + i
					var s float64
					for j := range dn {
						s += gf[base+j*inner]
					}
					for j := range dn {
						p := base + j*inner
						gx[p] = fromFloat64[T](gf[p] - probs[p]*s)
					}
				}
			}
			gxt, err := tensorFrom(gx, sizes)
			return []*Tensor[T]{gxt}, err
		},
		// jvp：t − ⟨p,t⟩·1 行结构（前向公式与 backward 不同形：d_j =
		// t_j − Σ_k p_k·t_k 对每行常数；p = exp(out)，recorded 复合）。
		func(_, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			p, err := o.Exp()
			if err != nil {
				return nil, err
			}
			m, err := p.Mul(tans[0])
			if err != nil {
				return nil, err
			}
			dot, err := m.Sum(d)
			if err != nil {
				return nil, err
			}
			dotE, err := expandDimsBack(dot, sizes, []int{d})
			if err != nil {
				return nil, err
			}
			return tans[0].Sub(dotE)
		})
}

// LogSoftmax is the function form of (*Tensor[T]).LogSoftmax.
func LogSoftmax[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.LogSoftmax(dim) }
