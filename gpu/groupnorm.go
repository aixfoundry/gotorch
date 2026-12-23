package gpu

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// GroupNorm GPU 路径：前向驻留（(N·G) 行视角 RowReduce 均值/方差 +
// 行广播归一化 + γ/β mod-C 仿射），反向宿主 f64 后 H2D 驻留返回
// （同 LayerNorm 模式）。InstanceNorm 为 G=C 特例，可复用。

// dispatchGroupNorm x (N,C,·…) 驻留连续。
func dispatchGroupNorm(x, w, b *gotorch.Tensor[float32], groups int, eps float64, inner int) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	xs := x.Impl.Sizes
	if len(xs) < 2 || !x.Impl.Contig || xs[1]%groups != 0 {
		return nil, true, fmt.Errorf("%w: gpu GroupNorm needs contiguous (N,C,…) with C%%G=0, got %v G=%d", ErrUnsupported, xs, groups)
	}
	n, c := xs[0], xs[1]
	cg := c / groups
	rows := n * groups
	cols := cg * inner
	var wR, bR *gotorch.Tensor[float32]
	if w != nil {
		var err error
		if wR, err = stage(w, "GN weight"); err != nil {
			return nil, true, err
		}
	}
	if b != nil {
		var err error
		if bR, err = stage(b, "GN bias"); err != nil {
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
	xShape := append([]int(nil), xs...)
	out, err := gotorch.Record("gpu.GroupNorm", inputs,
		func() (*gotorch.Tensor[float32], error) {
			o, err := groupNormForwardGPU(x.Impl.Dev, wR, bR, eps, rows, cols, c, inner)
			if err != nil {
				return nil, err
			}
			impl := &gotorch.TensorImpl[float32]{Dev: o.Impl.Dev}
			if err := impl.SetSizesAndStrides(xShape, nil); err != nil {
				return nil, err
			}
			return &gotorch.Tensor[float32]{Impl: impl}, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			dx, dg, db, err := groupNormBackward(x.Impl.Dev, wR, g, eps, rows, cols, c, inner, xShape)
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

// groupNormForwardGPU 行=(n,g) 段（连续 cg·inner 元素）归一化；
// γ/β 作用在 mod C 上。
func groupNormForwardGPU(x *igpu.Buffer, wR, bR *gotorch.Tensor[float32], eps float64, rows, cols, c, inner int) (*gotorch.Tensor[float32], error) {
	mean := newResidentP(rows)
	if err := igpu.RowReduceF32(x.Ptr(), mean.Impl.Dev.Ptr(), uint64(rows), uint64(cols), igpu.ReduceSum); err != nil {
		return nil, err
	}
	meanN, err := scaleBuf(mean.Impl.Dev, 1/float32(cols), rows)
	if err != nil {
		return nil, err
	}
	defer meanN.Impl.Dev.Free()
	centered, err := newResident(rows*cols, rows, cols)
	if err != nil {
		return nil, err
	}
	defer centered.Impl.Dev.Free()
	if err := broadcastRowOp(x, meanN.Impl.Dev, centered.Impl.Dev, rows, cols, igpu.OpSub); err != nil {
		return nil, err
	}
	sq, err := newResident(rows*cols, rows, cols)
	if err != nil {
		return nil, err
	}
	defer sq.Impl.Dev.Free()
	if err := launchUnary(squareProgram(), centered.Impl.Dev, sq.Impl.Dev, rows*cols); err != nil {
		return nil, err
	}
	varBuf := newResidentP(rows)
	if err := igpu.RowReduceF32(sq.Impl.Dev.Ptr(), varBuf.Impl.Dev.Ptr(), uint64(rows), uint64(cols), igpu.ReduceSum); err != nil {
		return nil, err
	}
	varN, err := scaleBuf(varBuf.Impl.Dev, 1/float32(cols), rows)
	if err != nil {
		return nil, err
	}
	defer varN.Impl.Dev.Free()
	rstd, err := newResident(rows, rows)
	if err != nil {
		return nil, err
	}
	defer rstd.Impl.Dev.Free()
	if err := launchUnary(rstdProgram(float32(eps)), varN.Impl.Dev, rstd.Impl.Dev, rows); err != nil {
		return nil, err
	}
	normed, err := newResident(rows*cols, rows, cols)
	if err != nil {
		return nil, err
	}
	defer normed.Impl.Dev.Free()
	if err := broadcastRowOp(centered.Impl.Dev, rstd.Impl.Dev, normed.Impl.Dev, rows, cols, igpu.OpMul); err != nil {
		return nil, err
	}
	total := rows * cols
	out, err := newResident(total, total)
	if err != nil {
		return nil, err
	}
	if wR != nil && bR != nil {
		// normed·γ+β，γ/β mod C 广播
		prog := func() *igpu.Program {
			bd := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
			bd.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
			// γ/β 按通道：idx = (i/inner)%c（ModeDivMod）
			bd.SetInput(1, igpu.DTF32, igpu.ModeDivMod, uint32(inner), uint32(c))
			bd.SetInput(2, igpu.DTF32, igpu.ModeDivMod, uint32(inner), uint32(c))
			ra, _ := bd.LoadInput(0)
			rw, _ := bd.LoadInput(1)
			rb, _ := bd.LoadInput(2)
			m, _ := bd.Emit(igpu.OpMul, ra, rw)
			rr, _ := bd.Emit(igpu.OpAdd, m, rb)
			bd.Store(0, rr)
			p, _ := bd.Program()
			return p
		}()
		var ptrs igpu.Ptrs
		ptrs.InPtrs[0] = uint64(normed.Impl.Dev.Ptr())
		ptrs.InPtrs[1] = uint64(wR.Impl.Dev.Ptr())
		ptrs.InPtrs[2] = uint64(bR.Impl.Dev.Ptr())
		ptrs.OutPtrs[0] = uint64(out.Impl.Dev.Ptr())
		if err := igpu.LaunchElemVM(prog, &ptrs, uint64(total)); err != nil {
			return nil, err
		}
	} else {
		if err := copyBuf(normed.Impl.Dev, out.Impl.Dev, total); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// groupNormBackward 宿主 f64。行=(n,g) 段：dx = γ/(cols·σ)·(cols·g − Σg −
// x̂·Σ(g·x̂))；dγ_c = Σ_{rows 含 c} g·x̂；dβ_c = Σ g。
func groupNormBackward(x *igpu.Buffer, wR, g *gotorch.Tensor[float32], eps float64, rows, cols, c, inner int, xShape []int) (dxR, dgR, dbR *gotorch.Tensor[float32], err error) {
	xf, err := FetchHost(x, rows*cols)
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
	dx := make([]float32, rows*cols)
	var dgamma, dbeta []float32
	if wR != nil {
		dgamma = make([]float32, c)
		dbeta = make([]float32, c)
	}
	for r := 0; r < rows; r++ {
		base := r * cols
		mean := 0.0
		for j := 0; j < cols; j++ {
			mean += float64(xf[base+j])
		}
		mean /= float64(cols)
		va := 0.0
		for j := 0; j < cols; j++ {
			d := float64(xf[base+j]) - mean
			va += d * d
		}
		va /= float64(cols)
		std := math.Sqrt(va + eps)
		sg, sgx := 0.0, 0.0
		for j := 0; j < cols; j++ {
			ch := chanOf(r, j, c, cols, inner)
			xh := (float64(xf[base+j]) - mean) / std
			gv := float64(gf[base+j])
			if wh != nil {
				gv *= float64(wh[ch])
			}
			sg += gv
			sgx += gv * xh
		}
		for j := 0; j < cols; j++ {
			ch := chanOf(r, j, c, cols, inner)
			xh := (float64(xf[base+j]) - mean) / std
			gv := float64(gf[base+j])
			if wh != nil {
				gv *= float64(wh[ch])
				dgamma[ch] += float32(float64(gf[base+j]) * xh)
				dbeta[ch] += gf[base+j]
			}
			dx[base+j] = float32((gv - sg/float64(cols) - xh*sgx/float64(cols)) / std)
		}
	}
	dxR, err = hostToResident(dx, xShape...)
	if err != nil {
		return nil, nil, nil, err
	}
	if wR != nil {
		if dgR, err = hostToResident(dgamma, c); err != nil {
			return nil, nil, nil, err
		}
		if dbR, err = hostToResident(dbeta, c); err != nil {
			return nil, nil, nil, err
		}
	}
	return dxR, dgR, dbR, nil
}

// chanOf 行 r=(n,g) 段内偏移 j 的全局通道 = g·cg + j/inner
// （G=c·inner/cols，cg=cols/inner）。
func chanOf(r, j, c, cols, inner int) int {
	g := c * inner / cols
	cg := cols / inner
	return (r%g)*cg + j/inner
}

// newResidentP 便捷 (n) 驻留。
func newResidentP(n int) *gotorch.Tensor[float32] {
	t, _ := newResident(n, n)
	return t
}
