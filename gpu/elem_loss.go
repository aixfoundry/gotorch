package gpu

import (
	"fmt"
	"strings"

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
	lossNameBCEPlain = "bce"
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
	case lossNameBCEPlain:
		// −[y·log x + (1−y)·log(1−x)]，log 钳位 −100（torch BceLoss；
		// x∈(0,1) 概率侧。寄存器预算：x,y,2 常量 + 8 临时 ≤ 16）
		clamp := mustReg(b.LoadConstF32(-100))
		one := mustReg(b.LoadConstF32(1))
		lx := mustReg(b.Emit(igpu.OpLog, x))          // log x
		lxc := mustReg(b.Emit(igpu.OpMax, lx, clamp)) // ≥ −100
		ylx := mustReg(b.Emit(igpu.OpMul, y, lxc))
		om := mustReg(b.Emit(igpu.OpSub, one, y)) // 1−y
		nx := mustReg(b.Emit(igpu.OpSub, one, x)) // 1−x
		lnx := mustReg(b.Emit(igpu.OpLog, nx))
		lnxc := mustReg(b.Emit(igpu.OpMax, lnx, clamp))
		t2 := mustReg(b.Emit(igpu.OpMul, om, lnxc)) // (1−y)·log(1−x)
		neg := mustReg(b.Emit(igpu.OpAdd, ylx, t2))
		loss = mustReg(b.Emit(igpu.OpNeg, neg))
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
	case lossNameBCEPlain:
		// dx = scale·(x−y)/max(x(1−x),1e−12)（torch eps-sat 分母）
		// 寄存器预算：x,y,sc + 2 常量 + 5 临时 ≤ 16
		one := mustReg(b.LoadConstF32(1))
		eps := mustReg(b.LoadConstF32(1e-12))
		dxy := mustReg(b.Emit(igpu.OpSub, x, y))
		nx := mustReg(b.Emit(igpu.OpSub, one, x)) // 1−x
		num := mustReg(b.Emit(igpu.OpMul, x, nx)) // x(1−x)
		die := mustReg(b.Emit(igpu.OpMax, num, eps))
		q := mustReg(b.Emit(igpu.OpDiv, dxy, die))
		dx = mustReg(b.Emit(igpu.OpMul, q, sc))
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

// elemNoneBwdProgram ReduceNone 反向程序（g,x,y → dx=g·dL/dx，逐元素）。
func elemNoneBwdProgram(name string, param float64) (*igpu.Program, error) {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(2, igpu.DTF32, igpu.ModeFull, 0, 0)
	g := mustReg(b.LoadInput(0))
	x := mustReg(b.LoadInput(1))
	y := mustReg(b.LoadInput(2))
	var dx uint8
	switch name {
	case lossNameBCE:
		sig := mustReg(b.Emit(igpu.OpSigmoid, x))
		dxy := mustReg(b.Emit(igpu.OpSub, sig, y))
		dx = mustReg(b.Emit(igpu.OpMul, g, dxy))
	case lossNameBCEPlain:
		// dx = g·(x−y)/max(x(1−x),1e−12)
		one := mustReg(b.LoadConstF32(1))
		eps := mustReg(b.LoadConstF32(1e-12))
		dxy := mustReg(b.Emit(igpu.OpSub, x, y))
		nx := mustReg(b.Emit(igpu.OpSub, one, x))
		num := mustReg(b.Emit(igpu.OpMul, x, nx))
		die := mustReg(b.Emit(igpu.OpMax, num, eps))
		q := mustReg(b.Emit(igpu.OpDiv, dxy, die))
		dx = mustReg(b.Emit(igpu.OpMul, g, q))
	case lossNameL1:
		d := mustReg(b.Emit(igpu.OpSub, x, y))
		sg := mustReg(b.Emit(igpu.OpSign, d))
		dx = mustReg(b.Emit(igpu.OpMul, g, sg))
	case lossNameSmoothL1, lossNameHuber:
		d := mustReg(b.Emit(igpu.OpSub, x, y))
		a := mustReg(b.Emit(igpu.OpAbs, d))
		th := mustReg(b.LoadConstF32(float32(param)))
		cond := mustReg(b.Emit(igpu.OpLt, a, th))
		sg := mustReg(b.Emit(igpu.OpSign, d))
		var quad, lin uint8
		if name == lossNameSmoothL1 {
			quad = mustReg(b.Emit(igpu.OpDiv, d, th))
			lin = sg
		} else {
			quad = d
			lin = mustReg(b.Emit(igpu.OpMul, th, sg))
		}
		seg := mustReg(b.EmitTernary(igpu.OpWhere, cond, quad, lin))
		dx = mustReg(b.Emit(igpu.OpMul, g, seg))
	case lossNameKLDiv:
		ny := mustReg(b.Emit(igpu.OpNeg, y))
		dx = mustReg(b.Emit(igpu.OpMul, g, ny))
	default:
		return nil, fmt.Errorf("%w: elem loss none %q", ErrUnsupported, name)
	}
	if err := b.Store(0, dx); err != nil {
		panic(err)
	}
	return b.Program()
}

// dispatchElemLoss GPUHook.ElemLoss 实现：input/target 任一驻留即接管。
// name 可带归约后缀 "_sum"/"_none"（缺省 mean；对应 torch 的三归约模式）。
func dispatchElemLoss(name string, input, target *gotorch.Tensor[float32], param float64) (*gotorch.Tensor[float32], bool, error) {
	if input.Impl.Dev == nil && target.Impl.Dev == nil {
		return nil, false, nil
	}
	base, red := name, "mean"
	switch {
	case strings.HasSuffix(name, "_none"):
		base, red = strings.TrimSuffix(name, "_none"), "none"
	case strings.HasSuffix(name, "_sum"):
		base, red = strings.TrimSuffix(name, "_sum"), "sum"
	}
	// beta==0 的 smooth_l1 语义 = l1
	if base == lossNameSmoothL1 && param == 0 {
		base = lossNameL1
	}
	out, err := elemLossF32(base, red, input, target, param)
	return out, true, err
}

// elemLossF32 融合损失：前向逐元素内核 + 全归约；反向单内核出驻留 dX
// （dY 为标签侧零梯度约定，与 CPU record 节点一致）。
func elemLossF32(name, red string, input, target *gotorch.Tensor[float32], param float64) (*gotorch.Tensor[float32], error) {
	// stage 物化视图（Dev.Ptr() 缓冲基址，Offset 视图裸读错区）
	inputS, err := stage(input, "elem loss input")
	if err != nil {
		return nil, err
	}
	input = inputS
	// target 侧允许宿主数据（train.Fit 每 step 的 y batch 自动 H2D）
	yR, err := stage(target, "elem loss target")
	if err != nil {
		return nil, err
	}
	if input.Impl.Numel != target.Impl.Numel {
		return nil, fmt.Errorf("%w: elem loss %q numel %d vs %d", ErrUnsupported, name, input.Impl.Numel, target.Impl.Numel)
	}
	n := input.Impl.Numel
	// invN：逐元素尺度（kl_div 的 param 即归约尺度，其余为 1/n；sum/none 不折）
	invN := 1 / float32(n)
	if name == lossNameKLDiv {
		invN = float32(param)
	}
	if red != "mean" {
		invN = 1
	}
	fwd, err := elemLossFwdProgram(name, param, invN)
	if err != nil {
		return nil, err
	}
	return gotorch.Record("gpu.ElemLoss."+name, []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			if red == "none" {
				// ReduceNone：逐元素损失直出，不归约
				out, err := newResident(n, input.Impl.Sizes...)
				if err != nil {
					return nil, err
				}
				if err := launchBinary(fwd, input.Impl.Dev, yR.Impl.Dev, out.Impl.Dev, n); err != nil {
					return nil, err
				}
				return out, nil
			}
			tmp, err := newResident(n, n)
			if err != nil {
				return nil, err
			}
			defer tmp.Impl.Dev.Free()
			loss, err := newResident(1, 1)
			if err != nil {
				return nil, err
			}
			// 逐元素损失（mean 折 invN，sum 原值）→ 全归约求和
			if err := launchBinary(fwd, input.Impl.Dev, yR.Impl.Dev, tmp.Impl.Dev, n); err != nil {
				return nil, err
			}
			if err := igpu.FullReduceF32(tmp.Impl.Dev.Ptr(), loss.Impl.Dev.Ptr(), uint64(n), igpu.ReduceSum); err != nil {
				return nil, err
			}
			return loss, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			if red == "none" {
				// 逐元素 g：三输入融合内核（g,x,y）→ dx
				gR, err := stage(g, "grad")
				if err != nil {
					return nil, err
				}
				dx, err := newResident(n, input.Impl.Sizes...)
				if err != nil {
					return nil, err
				}
				prog, err := elemNoneBwdProgram(name, param)
				if err != nil {
					return nil, err
				}
				var ptrs igpu.Ptrs
				ptrs.InPtrs[0] = uint64(gR.Impl.Dev.Ptr())
				ptrs.InPtrs[1] = uint64(input.Impl.Dev.Ptr())
				ptrs.InPtrs[2] = uint64(yR.Impl.Dev.Ptr())
				ptrs.OutPtrs[0] = uint64(dx.Impl.Dev.Ptr())
				if err := igpu.LaunchElemVM(prog, &ptrs, uint64(n)); err != nil {
					return nil, err
				}
				return []*gotorch.Tensor[float32]{dx, nil}, nil
			}
			// Mean/Sum 归约：seed 标量（宿主引擎产 Ones；驻留链上游产
			// 驻留标量——D2H 单标量回读取 seed）
			seed := float32(1)
			if g.Impl.Dev != nil {
				sb := make([]byte, 4)
				if err := igpu.D2H(sb, g.Impl.Dev.Ptr()+igpu.DevicePtr(g.Impl.Offset*4)); err != nil {
					return nil, err
				}
				seed = igpu.BytesF32(sb)[0]
			} else {
				seed = g.Impl.Data[g.Impl.Offset]
			}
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
