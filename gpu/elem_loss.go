package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 逐元素损失族 GPU 路径：bce_with_logits / l1 / smooth_l1 / huber 的 Mean
// 归约融合（前向逐元素内核×invN + FullReduceSum；反向标度 seed/n 融入程序
// 常量）。经 GPUHook.ElemLoss 挂进 root 各损失；Sum/None 回落 CPU（驻留
// 张量走 CPU 路径由 Data 守卫显式报错，绝不静默错值）。
//
// 注意：ElemVM 寄存器文件仅 16 个，程序构造必须逐调用检查错误并控制寄存器
// 压力（EmitInto 复用死寄存器）——静默溢出会读到错误寄存器值。

const (
	lossNameBCE      = "bce_with_logits"
	lossNameL1       = "l1"
	lossNameSmoothL1 = "smooth_l1"
	lossNameHuber    = "huber"
	lossNameKLDiv    = "kl_div"
)

// mustReg 程序构造期错误直接 panic（构造期即发现，不留静默错值内核）。
func mustReg[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

// elemLossFwdProgram 逐元素损失前向程序（2 输入 1 输出，输出=invN·每元素
// 损失，全量和即均值）。
func elemLossFwdProgram(name string, param float64, invN float32) (*igpu.Program, error) {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	x := mustReg(b.LoadInput(0))
	y := mustReg(b.LoadInput(1))
	var loss uint8
	switch name {
	case lossNameBCE:
		// log(1+e^x) − x·y 的溢出安全分支：max(x,0) − x·y + log1p(exp(−|x|))
		zero := mustReg(b.LoadConstF32(0))
		mx := mustReg(b.Emit(igpu.OpMax, x, zero))
		xy := mustReg(b.Emit(igpu.OpMul, x, y))
		ax := mustReg(b.Emit(igpu.OpAbs, x))
		ne := mustReg(b.Emit(igpu.OpNeg, ax))
		e := mustReg(b.Emit(igpu.OpExp, ne))
		l1p := mustReg(b.Emit(igpu.OpLog1p, e))
		t := mustReg(b.Emit(igpu.OpSub, mx, xy))
		loss = mustReg(b.Emit(igpu.OpAdd, t, l1p))
	case lossNameL1:
		d := mustReg(b.Emit(igpu.OpSub, x, y))
		loss = mustReg(b.Emit(igpu.OpAbs, d))
	case lossNameKLDiv:
		// t·log(t) − t·x，t=0 时项取 0（0·log0 → NaN 守卫）；param 为
		// 归约尺度（尾段统一 ×rc）
		zero := mustReg(b.LoadConstF32(0))
		cond := mustReg(b.Emit(igpu.OpNe, y, zero))
		tl := mustReg(b.Emit(igpu.OpLog, y))
		tyl := mustReg(b.Emit(igpu.OpMul, y, tl))
		sel := mustReg(b.EmitTernary(igpu.OpWhere, cond, tyl, zero))
		tx := mustReg(b.Emit(igpu.OpMul, y, x))
		loss = mustReg(b.Emit(igpu.OpSub, sel, tx))
	case lossNameSmoothL1, lossNameHuber:
		// |d|<β（或 δ）二次段，其余线性段（torch smooth_l1/huber 语义）
		d := mustReg(b.Emit(igpu.OpSub, x, y))
		a := mustReg(b.Emit(igpu.OpAbs, d))
		half := mustReg(b.LoadConstF32(0.5))
		th := mustReg(b.LoadConstF32(float32(param)))
		cond := mustReg(b.Emit(igpu.OpLt, a, th))
		// dd 复用为 hdd=½d²（EmitInto 控制寄存器压力，上限 16）
		dd := mustReg(b.Emit(igpu.OpMul, d, d))
		if err := b.EmitInto(dd, igpu.OpMul, half, dd); err != nil {
			panic(err)
		}
		hdd := dd
		var quad, lin uint8
		if name == lossNameSmoothL1 {
			quad = mustReg(b.Emit(igpu.OpDiv, hdd, th))
			hb := mustReg(b.Emit(igpu.OpMul, half, th))
			lin = mustReg(b.Emit(igpu.OpSub, a, hb))
		} else {
			quad = hdd
			ha := mustReg(b.Emit(igpu.OpMul, th, a))
			hth := mustReg(b.Emit(igpu.OpMul, half, th))
			hsq := mustReg(b.Emit(igpu.OpMul, th, hth))
			lin = mustReg(b.Emit(igpu.OpSub, ha, hsq))
		}
		loss = mustReg(b.EmitTernary(igpu.OpWhere, cond, quad, lin))
	default:
		return nil, fmt.Errorf("%w: elem loss %q", ErrUnsupported, name)
	}
	rc := mustReg(b.LoadConstF32(invN))
	rm := mustReg(b.Emit(igpu.OpMul, loss, rc))
	if err := b.Store(0, rm); err != nil {
		panic(err)
	}
	return b.Program()
}

// elemLossBwdProgram 反向程序（2 输入 1 输出，输出=scale·dL/dx；scale=
// seed/n 由调用方折入）。
func elemLossBwdProgram(name string, param float64, scale float32) (*igpu.Program, error) {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	x := mustReg(b.LoadInput(0))
	y := mustReg(b.LoadInput(1))
	sc := mustReg(b.LoadConstF32(scale))
	var dx uint8
	switch name {
	case lossNameBCE:
		s := mustReg(b.Emit(igpu.OpSigmoid, x))
		dxy := mustReg(b.Emit(igpu.OpSub, s, y))
		dx = mustReg(b.Emit(igpu.OpMul, dxy, sc))
	case lossNameKLDiv:
		// dx = −scale·y（scale 已含归约尺度）
		ne := mustReg(b.Emit(igpu.OpNeg, y))
		dx = mustReg(b.Emit(igpu.OpMul, ne, sc))
	case lossNameL1:
		d := mustReg(b.Emit(igpu.OpSub, x, y))
		sg := mustReg(b.Emit(igpu.OpSign, d))
		dx = mustReg(b.Emit(igpu.OpMul, sg, sc))
	case lossNameSmoothL1, lossNameHuber:
		// |d|<th：d/th（smooth_l1）或 d（huber）；否则 sign(d)（smooth_l1）
		// 或 δ·sign(d)（huber）
		d := mustReg(b.Emit(igpu.OpSub, x, y))
		a := mustReg(b.Emit(igpu.OpAbs, d))
		th := mustReg(b.LoadConstF32(float32(param)))
		cond := mustReg(b.Emit(igpu.OpLt, a, th))
		sg := mustReg(b.Emit(igpu.OpSign, d))
		quad, lin := uint8(0), uint8(0)
		if name == lossNameSmoothL1 {
			quad = mustReg(b.Emit(igpu.OpDiv, d, th))
			lin = sg
		} else {
			quad = d
			lin = mustReg(b.Emit(igpu.OpMul, th, sg))
		}
		seg := mustReg(b.EmitTernary(igpu.OpWhere, cond, quad, lin))
		dx = mustReg(b.Emit(igpu.OpMul, seg, sc))
	default:
		return nil, fmt.Errorf("%w: elem loss %q", ErrUnsupported, name)
	}
	if err := b.Store(0, dx); err != nil {
		panic(err)
	}
	return b.Program()
}

// dispatchElemLoss GPUHook.ElemLoss 实现：input/target 任一驻留即接管。
func dispatchElemLoss(name string, input, target *gotorch.Tensor[float32], param float64) (*gotorch.Tensor[float32], bool, error) {
	if input.Impl.Dev == nil && target.Impl.Dev == nil {
		return nil, false, nil
	}
	// beta==0 的 smooth_l1 语义 = l1
	if name == lossNameSmoothL1 && param == 0 {
		name = lossNameL1
	}
	out, err := elemLossF32(name, input, target, param)
	return out, true, err
}

// elemLossF32 融合损失：前向逐元素内核 + 全归约；反向单内核出驻留 dX
// （dY 为标签侧零梯度约定，与 CPU record 节点一致）。
func elemLossF32(name string, input, target *gotorch.Tensor[float32], param float64) (*gotorch.Tensor[float32], error) {
	if err := resident(input, "elem loss input"); err != nil {
		return nil, err
	}
	// target 侧允许宿主数据（train.Fit 每 step 的 y batch 自动 H2D）
	yR, err := stage(target, "elem loss target")
	if err != nil {
		return nil, err
	}
	if input.Impl.Numel != target.Impl.Numel {
		return nil, fmt.Errorf("%w: elem loss %q numel %d vs %d", ErrUnsupported, name, input.Impl.Numel, target.Impl.Numel)
	}
	n := input.Impl.Numel
	// invN：逐元素尺度（kl_div 的 param 即归约尺度，其余为 1/n）
	invN := 1 / float32(n)
	if name == lossNameKLDiv {
		invN = float32(param)
	}
	fwd, err := elemLossFwdProgram(name, param, invN)
	if err != nil {
		return nil, err
	}
	return gotorch.Record("gpu.ElemLoss."+name, []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			tmp, err := newResident(n, n)
			if err != nil {
				return nil, err
			}
			defer tmp.Impl.Dev.Free()
			loss, err := newResident(1, 1)
			if err != nil {
				return nil, err
			}
			// 逐元素损失（已折 invN）→ 全归约求和 = mean
			if err := launchBinary(fwd, input.Impl.Dev, yR.Impl.Dev, tmp.Impl.Dev, n); err != nil {
				return nil, err
			}
			if err := igpu.FullReduceF32(tmp.Impl.Dev.Ptr(), loss.Impl.Dev.Ptr(), uint64(n), igpu.ReduceSum); err != nil {
				return nil, err
			}
			return loss, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// Mean 归约：seed 标量在宿主（引擎 Backward(nil) 产 Ones）；
			// kl_div 的标度含归约尺度（param）
			seed := g.Impl.Data[g.Impl.Offset]
			scale := seed / float32(n)
			if name == lossNameKLDiv {
				scale = seed * float32(param)
			}
			bwd, err := elemLossBwdProgram(name, param, scale)
			if err != nil {
				return nil, err
			}
			dx, err := newResident(n, input.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(bwd, input.Impl.Dev, yR.Impl.Dev, dx.Impl.Dev, n); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx, nil}, nil
		})
}
