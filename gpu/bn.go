package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// BatchNorm GPU 路径（NCHW/NCL f32，featureAxis=1 折叠 (outer,C,inner)）。
// 训练：batch stats 内核（biased var，torch normalize 约定）+ infer；
// 评估：infer 用 running stats（宿主自动 H2D 临时上传）。
// running stats 的动量更新留在宿主 nn 层（mean/var 经 D2H，C-float 可忽略），
// torch 语义（unbiased var、numBatchesTracked）零改动。
// saved 为 2C 驻留 buffer [mean|var]，供反向内核复用（var 指针 = base+c·4）。

// constVec 常量驻留向量。
func constVec(n int, v float32) (*gotorch.Tensor[float32], error) {
	t, err := newResident(n, n)
	if err != nil {
		return nil, err
	}
	p := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	rc, _ := p.LoadConstF32(v)
	p.Store(0, rc)
	prog, err := p.Program()
	if err != nil {
		return nil, err
	}
	var ptrs igpu.Ptrs
	ptrs.OutPtrs[0] = uint64(t.Impl.Dev.Ptr())
	if err := igpu.LaunchElemVM(prog, &ptrs, uint64(n)); err != nil {
		return nil, err
	}
	return t, nil
}

// residentOrConst weight/bias 可为 nil（γ=1/β=0 常量向量）。
func residentOrConst(t *gotorch.Tensor[float32], n int, fill float32, what string) (*gotorch.Tensor[float32], error) {
	if t == nil {
		return constVec(n, fill)
	}
	if t.Impl.Dev == nil {
		return nil, fmt.Errorf("%w: %s must be device-resident", ErrUnsupported, what)
	}
	if !t.Impl.Contig || t.Impl.Numel != n {
		return nil, fmt.Errorf("%w: %s must be contiguous (C=%d)", ErrUnsupported, what, n)
	}
	return t, nil
}

// copyDev 设备内向量复制（恒等字节码，B=16）。
func copyDev(src, dst igpu.DevicePtr, n int) error {
	p := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	p.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	r0, _ := p.LoadInput(0)
	p.Store(0, r0)
	prog, err := p.Program()
	if err != nil {
		return err
	}
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(src)
	ptrs.OutPtrs[0] = uint64(dst)
	return igpu.LaunchElemVM(prog, &ptrs, uint64(n))
}

// dispatchBNForward 前向内核组合：meanStat/varStat 为宿主批量统计
// （D2H，供 nn 层更新 running）。
func dispatchBNForward(x, w, b, rm, rv *gotorch.Tensor[float32], training bool, eps, momentum float64, n, c, inner int) (out, saved *gotorch.Tensor[float32], meanStat, varStat []float32, handled bool, err error) {
	if x.Impl.Dev == nil && (w == nil || w.Impl.Dev == nil) {
		return nil, nil, nil, nil, false, nil
	}
	// Contiguous offset 视图先物化：统计/归一化内核从缓冲基址读全段（红线类）
	if x.Impl.Offset != 0 {
		x, err = stage(x, "bn x")
		if err != nil {
			return nil, nil, nil, nil, true, err
		}
	}
	if x.Impl.Dev == nil {
		xt, err2 := Resident(x)
		if err2 != nil {
			return nil, nil, nil, nil, true, fmt.Errorf("bn fwd stage x: %w", err2)
		}
		x = xt
	}
	if !x.Impl.Contig {
		return nil, nil, nil, nil, true, fmt.Errorf("%w: bn x must be contiguous", ErrUnsupported)
	}
	w2, err := residentOrConst(w, c, 1, "bn scale")
	if err != nil {
		return nil, nil, nil, nil, true, err
	}
	b2, err := residentOrConst(b, c, 0, "bn offset")
	if err != nil {
		return nil, nil, nil, nil, true, err
	}
	saved, err = newResident(2*c, 2*c)
	if err != nil {
		return nil, nil, nil, nil, true, err
	}
	meanPtr := saved.Impl.Dev.Ptr()
	varPtr := saved.Impl.Dev.Ptr() + igpu.DevicePtr(c*4)
	total := n * c * inner
	if training {
		if err := igpu.BatchNormTrainStatsF32(x.Impl.Dev.Ptr(), meanPtr, varPtr, n, c, inner); err != nil {
			return nil, nil, nil, nil, true, err
		}
	} else {
		if rm == nil || rv == nil {
			return nil, nil, nil, nil, true, fmt.Errorf("%w: eval bn needs running stats", ErrUnsupported)
		}
		rmd, err2 := stage(rm, "bn running_mean")
		if err2 != nil {
			return nil, nil, nil, nil, true, err2
		}
		rvd, err2 := stage(rv, "bn running_var")
		if err2 != nil {
			return nil, nil, nil, nil, true, err2
		}
		if err := copyDev(rmd.Impl.Dev.Ptr(), meanPtr, c); err != nil {
			return nil, nil, nil, nil, true, err
		}
		if err := copyDev(rvd.Impl.Dev.Ptr(), varPtr, c); err != nil {
			return nil, nil, nil, nil, true, err
		}
	}
	out, err = newResident(total, x.Impl.Sizes...)
	if err != nil {
		return nil, nil, nil, nil, true, err
	}
	if err := igpu.BatchNormInferF32(x.Impl.Dev.Ptr(), w2.Impl.Dev.Ptr(), b2.Impl.Dev.Ptr(),
		meanPtr, varPtr, out.Impl.Dev.Ptr(), total, c, inner, eps); err != nil {
		return nil, nil, nil, nil, true, err
	}
	if training {
		// running 统计驻留时设备侧指数混合（原地 lerp）——消灭逐层
		// D2H+Fetch+H2D 六连发，CUDA Graph 捕获窗内合法；meanStat/varStat
		// 返回 nil 告知 nn 层 running 已更新、跳过宿主路径。
		//
		// 仅捕获窗（含测量暖机）走设备 lerp：逐算子训练路径维持既有
		// D2H+宿主 f64 lerp——f32 设备 lerp 与宿主 f64 路径的数值差在
		// 80 步/ep × 10ep 的训练动力学下系统性放大（v8n 10ep mAP
		// 0.52→0.06 实测回归），门禁单步对拍不拦（容差内），窗内本就
		// 无法走宿主路径，二者不冲突。
		if igpu.Capturing() || igpu.AllocSession() { // 捕获会话（测量暖机+捕获窗）
			if rm != nil && rv != nil && rm.Impl.Dev != nil && rv.Impl.Dev != nil {
				if !rm.Impl.Contig || !rv.Impl.Contig {
					return nil, nil, nil, nil, true, fmt.Errorf("%w: bn running stats must be contiguous", ErrUnsupported)
				}
				if err := igpu.BatchNormRunningLerpF32(rm.Impl.Dev.Ptr(), meanPtr, momentum, c); err != nil {
					return nil, nil, nil, nil, true, err
				}
				if err := igpu.BatchNormRunningLerpF32(rv.Impl.Dev.Ptr(), varPtr, momentum, c); err != nil {
					return nil, nil, nil, nil, true, err
				}
				return out, saved, nil, nil, true, nil
			}
		}
		meanStat = make([]float32, c)
		varStat = make([]float32, c)
		if err := igpu.D2H(igpu.F32Bytes(meanStat), meanPtr); err != nil {
			return nil, nil, nil, nil, true, err
		}
		if err := igpu.D2H(igpu.F32Bytes(varStat), varPtr); err != nil {
			return nil, nil, nil, nil, true, err
		}
	}
	return out, saved, meanStat, varStat, true, nil
}

// dispatchBNBackward 反向内核组合：返回 (dx, dγ, dβ)，dγ/dβ 按有参裁剪。
// 混合驻留：g/x 任一驻留即分发，宿主侧自动 H2D（前向 stage x 同款；
// 仅梯度/数据张量，参数仍须先行驻留——residentOrConst 守卫）。
func dispatchBNBackward(x, w, b, g, saved *gotorch.Tensor[float32], eps float64, n, c, inner int, training, hasAffine bool) (dx, dgamma, dbeta *gotorch.Tensor[float32], handled bool, err error) {
	if g.Impl.Dev == nil && x.Impl.Dev == nil {
		return nil, nil, nil, false, nil
	}
	if g.Impl.Dev == nil {
		gt, err2 := Resident(g)
		if err2 != nil {
			return nil, nil, nil, true, fmt.Errorf("bn backward stage g: %w", err2)
		}
		g = gt
	}
	if x.Impl.Dev == nil {
		xt, err2 := Resident(x)
		if err2 != nil {
			return nil, nil, nil, true, fmt.Errorf("bn backward stage x: %w", err2)
		}
		x = xt
	}
	if saved == nil {
		return nil, nil, nil, true, fmt.Errorf("%w: bn backward: resident g/x but saved not", ErrUnsupported)
	}
	if !g.Impl.Contig {
		return nil, nil, nil, true, fmt.Errorf("%w: bn backward g must be contiguous", ErrUnsupported)
	}
	if !training {
		// eval：running stats 视为常量，dx = γ·rsqrt(var+eps)·g（无修正项）
		w2, err2 := residentOrConst(w, c, 1, "bn scale")
		if err2 != nil {
			return nil, nil, nil, true, err2
		}
		varPtr := saved.Impl.Dev.Ptr() + igpu.DevicePtr(c*4)
		dx, err2 = newResident(n*c*inner, x.Impl.Sizes...)
		if err2 != nil {
			return nil, nil, nil, true, err2
		}
		p := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
		p.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0) // g
		// γ/var 索引 = (i/inner)%C —— 必须用 DIV_MOD（DIV 会越界读 γ[C]）
		p.SetInput(1, igpu.DTF32, igpu.ModeDivMod, uint32(inner), uint32(c)) // γ
		p.SetInput(2, igpu.DTF32, igpu.ModeDivMod, uint32(inner), uint32(c)) // var
		r0, _ := p.LoadInput(0)
		r1, _ := p.LoadInput(1)
		r2, _ := p.LoadInput(2)
		rc, _ := p.LoadConstF32(float32(eps))
		re, _ := p.Emit(igpu.OpAdd, r2, rc)
		iv, _ := p.Emit(igpu.OpRsqrt, re)
		t1, _ := p.Emit(igpu.OpMul, r0, r1)
		rr, _ := p.Emit(igpu.OpMul, t1, iv)
		p.Store(0, rr)
		prog, err := p.Program()
		if err != nil {
			return nil, nil, nil, true, err
		}
		var ptrs igpu.Ptrs
		ptrs.InPtrs[0] = uint64(g.Impl.Dev.Ptr())
		ptrs.InPtrs[1] = uint64(w2.Impl.Dev.Ptr())
		ptrs.InPtrs[2] = uint64(varPtr)
		ptrs.OutPtrs[0] = uint64(dx.Impl.Dev.Ptr())
		return dx, nil, nil, true, igpu.LaunchElemVM(prog, &ptrs, uint64(n*c*inner))
	}
	w2, err := residentOrConst(w, c, 1, "bn scale")
	if err != nil {
		return nil, nil, nil, true, err
	}
	meanPtr := saved.Impl.Dev.Ptr()
	varPtr := saved.Impl.Dev.Ptr() + igpu.DevicePtr(c*4)
	gs, err := newResident(c, c)
	if err != nil {
		return nil, nil, nil, true, err
	}
	go2, err := newResident(c, c)
	if err != nil {
		return nil, nil, nil, true, err
	}
	total := n * c * inner
	if err := igpu.BatchNormGradStatsF32(x.Impl.Dev.Ptr(), meanPtr, varPtr,
		g.Impl.Dev.Ptr(), gs.Impl.Dev.Ptr(), go2.Impl.Dev.Ptr(), n, c, inner, eps); err != nil {
		return nil, nil, nil, true, err
	}
	dx, err = newResident(total, x.Impl.Sizes...)
	if err != nil {
		return nil, nil, nil, true, err
	}
	if err := igpu.BatchNormGradInputF32(x.Impl.Dev.Ptr(), w2.Impl.Dev.Ptr(), meanPtr,
		varPtr, g.Impl.Dev.Ptr(), gs.Impl.Dev.Ptr(), go2.Impl.Dev.Ptr(), dx.Impl.Dev.Ptr(),
		total, c, inner, eps); err != nil {
		return nil, nil, nil, true, err
	}
	if hasAffine {
		// dγ/dβ = 未除 M 的原始和（gotorch CPU 语义，与 grad_stats 输出一致）
		dgamma, dbeta = gs, go2
	} else {
		gs.Impl.Dev.Free()
		go2.Impl.Dev.Free()
	}
	return dx, dgamma, dbeta, true, nil
}

func readBufInternal(b *igpu.Buffer) []float32 {
	out := make([]float32, int(b.Bytes()/4))
	if err := b.Read(igpu.F32Bytes(out)); err != nil {
		return nil
	}
	return out
}
