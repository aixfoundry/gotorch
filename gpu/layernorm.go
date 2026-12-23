package gpu

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// LayerNorm GPU 路径：前向驻留内核链（RowReduce 均值/方差 + 行/列广播
// 归一化），反向宿主 f64 计算后 H2D 驻留返回（dx 驻留保住下游 GPU 节点
// 反向链；dγ/dβ 驻留以兼容设备优化器）。

// dispatchLayerNorm x 驻留、最后一维 N 归一化（rank≥1 连续，M=前面积）。
func dispatchLayerNorm(x, w, b *gotorch.Tensor[float32], eps float64, m, n int) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	if !x.Impl.Contig || x.Impl.Numel != m*n {
		return nil, true, fmt.Errorf("%w: gpu LayerNorm needs contiguous m×n, got %v", ErrUnsupported, x.Impl.Sizes)
	}
	var wR, bR *gotorch.Tensor[float32]
	if w != nil {
		var err error
		if wR, err = stage(w, "LN weight"); err != nil {
			return nil, true, err
		}
	}
	if b != nil {
		var err error
		if bR, err = stage(b, "LN bias"); err != nil {
			return nil, true, err
		}
	}
	inputs := []*gotorch.Tensor[float32]{x}
	nAff := 0
	if w != nil {
		inputs = append(inputs, w)
		nAff++
	}
	if b != nil {
		inputs = append(inputs, b)
		nAff++
	}
	out, err := gotorch.Record("gpu.LayerNorm", inputs,
		func() (*gotorch.Tensor[float32], error) {
			return layerNormForwardGPU(x.Impl.Dev, wR, bR, eps, m, n)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			dx, dg, db, err := layerNormBackward(x.Impl.Dev, wR, g, eps, m, n)
			if err != nil {
				return nil, err
			}
			grads := []*gotorch.Tensor[float32]{dx}
			if nAff > 0 {
				grads = append(grads, dg)
			}
			if nAff > 1 {
				grads = append(grads, db)
			}
			return grads, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// layerNormForwardGPU 计算 out = (x−μ)/√(σ²+eps)·γ+β。
func layerNormForwardGPU(x *igpu.Buffer, wR, bR *gotorch.Tensor[float32], eps float64, m, n int) (*gotorch.Tensor[float32], error) {
	// mean = RowSum(x)/n
	sum, err := newResident(m, m)
	if err != nil {
		return nil, err
	}
	defer sum.Impl.Dev.Free()
	if err := igpu.RowReduceF32(x.Ptr(), sum.Impl.Dev.Ptr(), uint64(m), uint64(n), igpu.ReduceSum); err != nil {
		return nil, err
	}
	mean, err := scaleBuf(sum.Impl.Dev, 1/float32(n), m)
	if err != nil {
		return nil, err
	}
	defer mean.Impl.Dev.Free()
	// centered = x − mean（行广播）
	centered, err := newResident(m*n, m, n)
	if err != nil {
		return nil, err
	}
	defer centered.Impl.Dev.Free()
	if err := broadcastRowOp(x, mean.Impl.Dev, centered.Impl.Dev, m, n, igpu.OpSub); err != nil {
		return nil, err
	}
	// var = RowSum(centered²)/n
	sq, err := newResident(m*n, m, n)
	if err != nil {
		return nil, err
	}
	defer sq.Impl.Dev.Free()
	if err := launchUnary(squareProgram(), centered.Impl.Dev, sq.Impl.Dev, m*n); err != nil {
		return nil, err
	}
	varBuf, err := newResident(m, m)
	if err != nil {
		return nil, err
	}
	defer varBuf.Impl.Dev.Free()
	if err := igpu.RowReduceF32(sq.Impl.Dev.Ptr(), varBuf.Impl.Dev.Ptr(), uint64(m), uint64(n), igpu.ReduceSum); err != nil {
		return nil, err
	}
	varN, err := scaleBuf(varBuf.Impl.Dev, 1/float32(n), m)
	if err != nil {
		return nil, err
	}
	defer varN.Impl.Dev.Free()
	// rstd = 1/√(var+eps)
	rstd, err := newResident(m, m)
	if err != nil {
		return nil, err
	}
	defer rstd.Impl.Dev.Free()
	if err := launchUnary(rstdProgram(float32(eps)), varN.Impl.Dev, rstd.Impl.Dev, m); err != nil {
		return nil, err
	}
	// out = centered·rstd（行广播）→ ·γ + β（列广播，融合单程序）
	normed, err := newResident(m*n, m, n)
	if err != nil {
		return nil, err
	}
	defer normed.Impl.Dev.Free()
	if err := broadcastRowOp(centered.Impl.Dev, rstd.Impl.Dev, normed.Impl.Dev, m, n, igpu.OpMul); err != nil {
		return nil, err
	}
	out, err := newResident(m*n, m, n)
	if err != nil {
		return nil, err
	}
	if wR != nil && bR != nil {
		prog := affineProgram(n)
		var ptrs igpu.Ptrs
		ptrs.InPtrs[0] = uint64(normed.Impl.Dev.Ptr())
		ptrs.InPtrs[1] = uint64(wR.Impl.Dev.Ptr())
		ptrs.InPtrs[2] = uint64(bR.Impl.Dev.Ptr())
		ptrs.OutPtrs[0] = uint64(out.Impl.Dev.Ptr())
		if err := igpu.LaunchElemVM(prog, &ptrs, uint64(m*n)); err != nil {
			return nil, err
		}
	} else if wR != nil {
		colBcast := func() *igpu.Program {
			bd := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
			bd.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
			bd.SetInput(1, igpu.DTF32, igpu.ModeMod, uint32(n), 0)
			ra, _ := bd.LoadInput(0)
			rb, _ := bd.LoadInput(1)
			rr, _ := bd.Emit(igpu.OpMul, ra, rb)
			bd.Store(0, rr)
			p, _ := bd.Program()
			return p
		}()
		var ptrs igpu.Ptrs
		ptrs.InPtrs[0] = uint64(normed.Impl.Dev.Ptr())
		ptrs.InPtrs[1] = uint64(wR.Impl.Dev.Ptr())
		ptrs.OutPtrs[0] = uint64(out.Impl.Dev.Ptr())
		if err := igpu.LaunchElemVM(colBcast, &ptrs, uint64(m*n)); err != nil {
			return nil, err
		}
	} else {
		// 无仿射：out = normed（拷贝）
		if err := copyBuf(normed.Impl.Dev, out.Impl.Dev, m*n); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// layerNormBackward 宿主 f64：dx = γ/(nσ)·(n·g − Σg − x̂·Σ(g·x̂))；
// dγ = Σ_rows g·x̂；dβ = Σ_rows g。全部 H2D 驻留返回。
func layerNormBackward(x *igpu.Buffer, wR, g *gotorch.Tensor[float32], eps float64, m, n int) (dxR, dgR, dbR *gotorch.Tensor[float32], err error) {
	xf, err := FetchHost(x, m*n)
	if err != nil {
		return nil, nil, nil, err
	}
	gf := g.Impl.Data
	if g.Impl.Dev != nil {
		f, ferr := Fetch(g)
		if ferr != nil {
			return nil, nil, nil, ferr
		}
		gf = f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
	}
	var wh []float32
	if wR != nil {
		wf, ferr := Fetch(wR)
		if ferr != nil {
			return nil, nil, nil, ferr
		}
		wh = wf.Impl.Data[wf.Impl.Offset : wf.Impl.Offset+wR.Impl.Numel]
	}
	dx := make([]float32, m*n)
	var dgamma, dbeta []float32
	if wR != nil {
		dgamma = make([]float32, n)
		dbeta = make([]float32, n)
	}
	for r := 0; r < m; r++ {
		base := r * n
		mean := 0.0
		for j := 0; j < n; j++ {
			mean += float64(xf[base+j])
		}
		mean /= float64(n)
		va := 0.0
		for j := 0; j < n; j++ {
			d := float64(xf[base+j]) - mean
			va += d * d
		}
		va /= float64(n)
		std := math.Sqrt(va + eps)
		// 行归约量
		sg, sgx := 0.0, 0.0
		for j := 0; j < n; j++ {
			xh := (float64(xf[base+j]) - mean) / std
			gv := float64(0)
			if wh != nil {
				gv = float64(gf[base+j]) * float64(wh[j])
			} else {
				gv = float64(gf[base+j])
			}
			sg += gv
			sgx += gv * xh
			if wh != nil {
				dgamma[j] += float32(float64(gf[base+j]) * xh)
				dbeta[j] += gf[base+j]
			}
		}
		for j := 0; j < n; j++ {
			xh := (float64(xf[base+j]) - mean) / std
			gv := float64(gf[base+j])
			if wh != nil {
				gv *= float64(wh[j])
			}
			dx[base+j] = float32((gv - sg/float64(n) - xh*sgx/float64(n)) / std)
		}
	}
	dxR, err = hostToResident(dx, m, n)
	if err != nil {
		return nil, nil, nil, err
	}
	if wR != nil {
		if dgR, err = hostToResident(dgamma, n); err != nil {
			return nil, nil, nil, err
		}
		if dbR, err = hostToResident(dbeta, n); err != nil {
			return nil, nil, nil, err
		}
	}
	return dxR, dgR, dbR, nil
}

// ---- 小工具 ----

// squareProgram r*r。
func squareProgram() *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	rx, _ := b.LoadInput(0)
	rr, _ := b.Emit(igpu.OpMul, rx, rx)
	b.Store(0, rr)
	p, _ := b.Program()
	return p
}

// rstdProgram 1/√(x+eps)。
func rstdProgram(eps float32) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	rx, _ := b.LoadInput(0)
	re, _ := b.LoadConstF32(eps)
	rs, _ := b.Emit(igpu.OpAdd, rx, re)
	rr, _ := b.Emit(igpu.OpRsqrt, rs)
	b.Store(0, rr)
	p, _ := b.Program()
	return p
}

// affineProgram normed·γ+β（γ/β 列广播 ModeMod n）。
func affineProgram(n int) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeMod, uint32(n), 0)
	b.SetInput(2, igpu.DTF32, igpu.ModeMod, uint32(n), 0)
	ra, _ := b.LoadInput(0)
	rw, _ := b.LoadInput(1)
	rb, _ := b.LoadInput(2)
	mul, _ := b.Emit(igpu.OpMul, ra, rw)
	rr, _ := b.Emit(igpu.OpAdd, mul, rb)
	b.Store(0, rr)
	p, _ := b.Program()
	return p
}

// scaleBuf buf·s（新驻留 (m)）。
func scaleBuf(src *igpu.Buffer, s float32, m int) (*gotorch.Tensor[float32], error) {
	prog := func() *igpu.Program {
		b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
		b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
		rx, _ := b.LoadInput(0)
		rc, _ := b.LoadConstF32(s)
		rr, _ := b.Emit(igpu.OpMul, rx, rc)
		b.Store(0, rr)
		p, _ := b.Program()
		return p
	}()
	out, err := newResident(m, m)
	if err != nil {
		return nil, err
	}
	if err := launchUnary(prog, src, out.Impl.Dev, m); err != nil {
		return nil, err
	}
	return out, nil
}

// copyBuf 设备间拷贝（ElemVM Copy 单输入）。
func copyBuf(src, dst *igpu.Buffer, n int) error {
	prog := unaryProgram(igpu.OpCopy)
	return launchUnary(prog, src, dst, n)
}

// FetchHost D2H 整缓冲。
func FetchHost(b *igpu.Buffer, n int) ([]float32, error) {
	out := make([]float32, n)
	if err := b.Read(igpu.F32Bytes(out)); err != nil {
		return nil, err
	}
	return out, nil
}

// hostToResident 宿主数据 → 驻留张量（H2D，不建图）。
func hostToResident(data []float32, shape ...int) (*gotorch.Tensor[float32], error) {
	t, err := newResident(len(data), shape...)
	if err != nil {
		return nil, err
	}
	if err := t.Impl.Dev.Write(igpu.F32Bytes(data)); err != nil {
		return nil, err
	}
	return t, nil
}
