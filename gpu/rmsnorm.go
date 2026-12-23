package gpu

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// RMSNorm GPU：前向驻留（RowReduce mean(x²) → rsqrt → 行广播乘 + γ 列
// 广播仿射），反向宿主 f64 后 H2D 驻留返回（同 LayerNorm 模式；无 β）。

func dispatchRMSNorm(x, w *gotorch.Tensor[float32], eps float64, m, n int) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	if !x.Impl.Contig || x.Impl.Numel != m*n {
		return nil, true, fmt.Errorf("%w: gpu RMSNorm needs contiguous m×n, got %v", ErrUnsupported, x.Impl.Sizes)
	}
	var wR *gotorch.Tensor[float32]
	if w != nil {
		var err error
		if wR, err = stage(w, "RMSNorm weight"); err != nil {
			return nil, true, err
		}
	}
	inputs := []*gotorch.Tensor[float32]{x}
	if w != nil {
		inputs = append(inputs, w)
	}
	out, err := gotorch.Record("gpu.RMSNorm", inputs,
		func() (*gotorch.Tensor[float32], error) {
			return rmsNormForwardGPU(x.Impl.Dev, wR, eps, m, n)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			dx, dg, err := rmsNormBackward(x.Impl.Dev, wR, g, eps, m, n)
			if err != nil {
				return nil, err
			}
			grads := []*gotorch.Tensor[float32]{dx}
			if w != nil {
				grads = append(grads, dg)
			}
			return grads, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

func rmsNormForwardGPU(x *igpu.Buffer, wR *gotorch.Tensor[float32], eps float64, m, n int) (*gotorch.Tensor[float32], error) {
	sq, err := newResident(m*n, m, n)
	if err != nil {
		return nil, err
	}
	defer sq.Impl.Dev.Free()
	if err := launchUnary(squareProgram(), x, sq.Impl.Dev, m*n); err != nil {
		return nil, err
	}
	ms, err := newResident(m, m)
	if err != nil {
		return nil, err
	}
	defer ms.Impl.Dev.Free()
	if err := igpu.RowReduceF32(sq.Impl.Dev.Ptr(), ms.Impl.Dev.Ptr(), uint64(m), uint64(n), igpu.ReduceSum); err != nil {
		return nil, err
	}
	msN, err := scaleBuf(ms.Impl.Dev, 1/float32(n), m)
	if err != nil {
		return nil, err
	}
	defer msN.Impl.Dev.Free()
	rstd, err := newResident(m, m)
	if err != nil {
		return nil, err
	}
	defer rstd.Impl.Dev.Free()
	if err := launchUnary(rstdProgram(float32(eps)), msN.Impl.Dev, rstd.Impl.Dev, m); err != nil {
		return nil, err
	}
	normed, err := newResident(m*n, m, n)
	if err != nil {
		return nil, err
	}
	defer normed.Impl.Dev.Free()
	if err := broadcastRowOp(x, rstd.Impl.Dev, normed.Impl.Dev, m, n, igpu.OpMul); err != nil {
		return nil, err
	}
	out, err := newResident(m*n, m, n)
	if err != nil {
		return nil, err
	}
	if wR != nil {
		prog := func() *igpu.Program {
			bd := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
			bd.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
			bd.SetInput(1, igpu.DTF32, igpu.ModeMod, uint32(n), 0)
			ra, _ := bd.LoadInput(0)
			rw, _ := bd.LoadInput(1)
			rr, _ := bd.Emit(igpu.OpMul, ra, rw)
			bd.Store(0, rr)
			p, _ := bd.Program()
			return p
		}()
		var ptrs igpu.Ptrs
		ptrs.InPtrs[0] = uint64(normed.Impl.Dev.Ptr())
		ptrs.InPtrs[1] = uint64(wR.Impl.Dev.Ptr())
		ptrs.OutPtrs[0] = uint64(out.Impl.Dev.Ptr())
		if err := igpu.LaunchElemVM(prog, &ptrs, uint64(m*n)); err != nil {
			return nil, err
		}
	} else {
		if err := copyBuf(normed.Impl.Dev, out.Impl.Dev, m*n); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func rmsNormBackward(x *igpu.Buffer, wR, g *gotorch.Tensor[float32], eps float64, m, n int) (dxR, dgR *gotorch.Tensor[float32], err error) {
	xf, err := FetchHost(x, m*n)
	if err != nil {
		return nil, nil, err
	}
	gf := g.Impl.Data
	if g.Impl.Dev != nil {
		f, ferr := Fetch(g)
		if ferr != nil {
			return nil, nil, ferr
		}
		gf = f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
	}
	var wh []float32
	if wR != nil {
		wf, ferr := Fetch(wR)
		if ferr != nil {
			return nil, nil, ferr
		}
		wh = wf.Impl.Data[wf.Impl.Offset : wf.Impl.Offset+wR.Impl.Numel]
	}
	dx := make([]float32, m*n)
	var dgamma []float32
	if wR != nil {
		dgamma = make([]float32, n)
	}
	for r := 0; r < m; r++ {
		base := r * n
		ms := 0.0
		for j := 0; j < n; j++ {
			ms += float64(xf[base+j]) * float64(xf[base+j])
		}
		ms /= float64(n)
		rms := math.Sqrt(ms + eps)
		sgx := 0.0
		for j := 0; j < n; j++ {
			gv := float64(gf[base+j])
			if wh != nil {
				gv *= float64(wh[j])
			}
			sgx += gv * float64(xf[base+j])
		}
		for j := 0; j < n; j++ {
			gv := float64(gf[base+j])
			if wh != nil {
				gv *= float64(wh[j])
				dgamma[j] += float32(float64(gf[base+j]) * float64(xf[base+j]) / rms)
			}
			// dx = γ·(g/rms − x·Σ(gx)/(n·rms³))
			dx[base+j] = float32(gv/rms - float64(xf[base+j])*sgx/(float64(n)*rms*rms*rms))
		}
	}
	dxR, err = hostToResident(dx, m, n)
	if err != nil {
		return nil, nil, err
	}
	if wR != nil {
		if dgR, err = hostToResident(dgamma, n); err != nil {
			return nil, nil, err
		}
	}
	return dxR, dgR, nil
}
