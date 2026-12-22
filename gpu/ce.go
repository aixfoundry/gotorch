package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// CrossEntropyLoss GPU 路径：log_softmax 稳定形式（行 max + exp + 行和 +
// log）全部由已对拍内核组合；gather 用宿主 onehot H2D（int64 gather 无
// 设备内核，onehot 转换代价 B×C 可忽略）。经 GPUHook.CrossEntropy 挂进
// root CrossEntropyLoss（Mean reduction；Sum/None 回落 CPU）。

// ceF32 计算驻留 logits (B,C) 的 mean CE 与驻留 log_softmax，返回 (loss, lsm)。
func ceF32(logits *gotorch.Tensor[float32], target []int64, bN, c int) (loss, lsm *gotorch.Tensor[float32], onehot *gotorch.Tensor[float32], err error) {
	// onehot 宿主构造 → 驻留
	oh := make([]float32, bN*c)
	for i, y := range target {
		oh[i*c+int(y)] = 1
	}
	oht, err := gotorch.New(oh, bN, c)
	if err != nil {
		return nil, nil, nil, err
	}
	onehot, err = Resident(oht)
	if err != nil {
		return nil, nil, nil, err
	}
	// 行 max：RowReduceF32(x, maxbuf, B, C, Max)
	maxbuf, err := newResident(bN, bN)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := igpu.RowReduceF32(logits.Impl.Dev.Ptr(), maxbuf.Impl.Dev.Ptr(), uint64(bN), uint64(c), igpu.ReduceMax); err != nil {
		return nil, nil, nil, err
	}
	// xsub = x - max（DIV 广播 (i/C)）
	xsub, err := newResident(bN*c, bN, c)
	if err != nil {
		return nil, nil, nil, err
	}
	rowOp := func(op uint8, a, b *gotorch.Tensor[float32], out *gotorch.Tensor[float32]) error {
		p := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
		p.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
		p.SetInput(1, igpu.DTF32, igpu.ModeDiv, uint32(c), 0)
		r0, _ := p.LoadInput(0)
		r1, _ := p.LoadInput(1)
		rr, _ := p.Emit(op, r0, r1)
		p.Store(0, rr)
		prog, err := p.Program()
		if err != nil {
			return err
		}
		var ptrs igpu.Ptrs
		ptrs.InPtrs[0] = uint64(a.Impl.Dev.Ptr())
		ptrs.InPtrs[1] = uint64(b.Impl.Dev.Ptr())
		ptrs.OutPtrs[0] = uint64(out.Impl.Dev.Ptr())
		return igpu.LaunchElemVM(prog, &ptrs, uint64(bN*c))
	}
	if err := rowOp(igpu.OpSub, logits, maxbuf, xsub); err != nil {
		return nil, nil, nil, err
	}
	// e = exp(xsub)；行和
	e, err := newResident(bN*c, bN, c)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := launchUnary(unaryProgram(igpu.OpExp), xsub.Impl.Dev, e.Impl.Dev, bN*c); err != nil {
		return nil, nil, nil, err
	}
	sumbuf, err := newResident(bN, bN)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := igpu.RowReduceF32(e.Impl.Dev.Ptr(), sumbuf.Impl.Dev.Ptr(), uint64(bN), uint64(c), igpu.ReduceSum); err != nil {
		return nil, nil, nil, err
	}
	// logS = log(s)；lse = max + logS（同形加）
	logS, err := newResident(bN, bN)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := launchUnary(unaryProgram(igpu.OpLog), sumbuf.Impl.Dev, logS.Impl.Dev, bN); err != nil {
		return nil, nil, nil, err
	}
	lse, err := newResident(bN, bN)
	if err != nil {
		return nil, nil, nil, err
	}
	sameOp := func(op uint8, a, b, out *gotorch.Tensor[float32], n int) error {
		p := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
		p.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
		p.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
		r0, _ := p.LoadInput(0)
		r1, _ := p.LoadInput(1)
		rr, _ := p.Emit(op, r0, r1)
		p.Store(0, rr)
		prog, err := p.Program()
		if err != nil {
			return err
		}
		var ptrs igpu.Ptrs
		ptrs.InPtrs[0] = uint64(a.Impl.Dev.Ptr())
		ptrs.InPtrs[1] = uint64(b.Impl.Dev.Ptr())
		ptrs.OutPtrs[0] = uint64(out.Impl.Dev.Ptr())
		return igpu.LaunchElemVM(prog, &ptrs, uint64(n))
	}
	if err := sameOp(igpu.OpAdd, maxbuf, logS, lse, bN); err != nil {
		return nil, nil, nil, err
	}
	// lsm = xsub - logS（xsub 已减行 max，不能再减含 max 的 lse）
	lsm, err = newResident(bN*c, bN, c)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := rowOp(igpu.OpSub, xsub, logS, lsm); err != nil {
		return nil, nil, nil, err
	}
	// loss = -(1/N)·Σ lsm·onehot（mean over batch，不是 N·C）
	m, err := newResident(bN*c, bN, c)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := sameOp(igpu.OpMul, lsm, onehot, m, bN*c); err != nil {
		return nil, nil, nil, err
	}
	loss, err = newResident(1, 1)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := igpu.FullReduceF32(m.Impl.Dev.Ptr(), loss.Impl.Dev.Ptr(), uint64(bN*c), igpu.ReduceSum); err != nil {
		return nil, nil, nil, err
	}
	// 标量 × (-1/N)：tiny 程序
	ns := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	ns.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	r0, _ := ns.LoadInput(0)
	rc, _ := ns.LoadConstF32(-1 / float32(bN))
	rr, _ := ns.Emit(igpu.OpMul, r0, rc)
	ns.Store(0, rr)
	prog, err := ns.Program()
	if err != nil {
		return nil, nil, nil, err
	}
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(loss.Impl.Dev.Ptr())
	ptrs.OutPtrs[0] = uint64(loss.Impl.Dev.Ptr())
	if err := igpu.LaunchElemVM(prog, &ptrs, 1); err != nil {
		return nil, nil, nil, err
	}
	return loss, lsm, onehot, nil
}

// dispatchCE root CrossEntropyLoss 的 GPU 分发（Mean only）。
func dispatchCE(logits *gotorch.Tensor[float32], target []int64) (*gotorch.Tensor[float32], bool, error) {
	if logits.Impl.Dev == nil {
		return nil, false, nil
	}
	ls := logits.Impl.Sizes
	if len(ls) != 2 {
		return nil, true, fmt.Errorf("%w: gpu CE needs [N,C], got %v", ErrUnsupported, ls)
	}
	bN, c := ls[0], ls[1]
	loss, lsm, onehot, err := ceF32(logits, target, bN, c)
	if err != nil {
		return nil, true, err
	}
	out, err := gotorch.Record("gpu.CrossEntropyLoss", []*gotorch.Tensor[float32]{logits},
		func() (*gotorch.Tensor[float32], error) { return loss, nil },
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// dlogits = (exp(lsm) - onehot) / N；seed g 为宿主标量 s → 缩放 s/N
			seed := g.Impl.Data[g.Impl.Offset]
			inv := seed / float32(bN)
			p := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
			p.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
			p.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
			r0, _ := p.LoadInput(0)
			r1, _ := p.LoadInput(1)
			rd, _ := p.Emit(igpu.OpSub, r0, r1)
			rc, _ := p.LoadConstF32(inv)
			rr, _ := p.Emit(igpu.OpMul, rd, rc)
			p.Store(0, rr)
			prog, err := p.Program()
			if err != nil {
				return nil, err
			}
			dx, err := newResident(bN*c, bN, c)
			if err != nil {
				return nil, err
			}
			// exp(lsm) 先物化
			e2, err := newResident(bN*c, bN, c)
			if err != nil {
				return nil, err
			}
			defer e2.Impl.Dev.Free()
			if err := launchUnary(unaryProgram(igpu.OpExp), lsm.Impl.Dev, e2.Impl.Dev, bN*c); err != nil {
				return nil, err
			}
			var ptrs igpu.Ptrs
			ptrs.InPtrs[0] = uint64(e2.Impl.Dev.Ptr())
			ptrs.InPtrs[1] = uint64(onehot.Impl.Dev.Ptr())
			ptrs.OutPtrs[0] = uint64(dx.Impl.Dev.Ptr())
			if err := igpu.LaunchElemVM(prog, &ptrs, uint64(bN*c)); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}
