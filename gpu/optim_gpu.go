package gpu

import (
	"fmt"
	"math"
	"os"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 优化器 GPU 扩展：Adam（vanilla）融合内核与设备状态初始化。
// 单程序 4 输入（p/g/m/v）3 输出（p'/m'/v'），动量状态驻留于优化器
// State map，单次 launch 完成全部更新——与 torch 单张量 Adam 语义一致
// （adam.py:457-547，偏差校正由宿主 step 计数烘焙为常量）。

func init() {
	if gotorch.GPUHook == nil {
		gotorch.RegisterGPUHook(&gotorch.GPUDispatch{})
	}
	gotorch.GPUHook.AdamStep = dispatchAdamW
	// capture 遍 Backward 的叶子梯度覆盖语义接线（TrainGraph 捕获遍在
	// Backward 前 leaf.Grad 置 nil，窗内 AccumulateGrad 必须走覆盖而非
	// Add 累积——否则 nil-deref；窗外 Add 累积语义不变）
	gotorch.SetCapturingGradWindow(igpu.Capturing)
	gotorch.GPUHook.ZerosResident = zerosResident
	// steal 流式累加停用：实测净收益为负（累加器保留到 Backward 尾，
	// b4/b16 win 区 OOM；消灭的合并临时不占优）。机制保留（gen 戳 +
	// AddInto 内核 + stealGate + 单测组），启用待【引擎累加缓冲复用】
	// 专项重新评估。
	_ = igpu.CurrentAllocGen
	_ = igpu.Capturing
	gotorch.GPUHook.AddInto = func(dst, src *gotorch.Tensor[float32]) error {
		return AddIntoF32(dst, src)
	}
	gotorch.GPUHook.IndexScatterAdd = func(g *gotorch.Tensor[float32], idx []int64, outShape []int) (*gotorch.Tensor[float32], bool, error) {
		o, err := IndexScatterAddResident(g, idx, outShape)
		return o, o != nil, err
	}
	gotorch.GPUHook.IndexGather = func(src *gotorch.Tensor[float32], idx []int64, outShape []int) (*gotorch.Tensor[float32], bool, error) {
		o, err := IndexGatherResident(src, idx, outShape)
		return o, o != nil, err
	}
	gotorch.GPUHook.Conv2DForward = dispatchConv2DForward
	gotorch.GPUHook.Conv2DBackward = dispatchConv2DBackward
	gotorch.GPUHook.Conv2DBNSiluForward = dispatchConv2DBNSiluForward
	gotorch.GPUHook.ConvTranspose2DForward = dispatchConvTranspose2DForward
	gotorch.GPUHook.ConvTranspose2DBackward = dispatchConvTranspose2DBackward
	gotorch.GPUHook.CrossEntropy = dispatchCE
	gotorch.GPUHook.Pool2D = dispatchPool2D
	gotorch.GPUHook.BNForward = dispatchBNForward
	gotorch.GPUHook.BNBackward = dispatchBNBackward
	gotorch.GPUHook.Capturing = func() bool { return igpu.Capturing() || igpu.AllocSession() }
}

// dispatchConv2DForward nn.Conv2d Custom 前向体的 GPU 分发入口。
func captureTrace(what string) {
	if gotorch.TraceOnPkg(gotorch.AreaCapture) {
		fmt.Fprintln(os.Stderr, "TRACE capture stage="+what)
	}
}

func dispatchConv2DForward(x, w, b *gotorch.Tensor[float32], bN, cIn, h, wDim, cOut, kH, kW, sH, sW, pH, pW, kdh, kdw, groups int) (*gotorch.Tensor[float32], bool, error) {
	captureTrace(fmt.Sprintf("conv fwd b%d c%d-%d %dx%d", bN, cIn, cOut, h, wDim))
	if x.Impl.Dev == nil && w.Impl.Dev == nil {
		return nil, false, nil
	}
	if w.Impl.Dev == nil {
		return nil, true, fmt.Errorf("%w: conv weight must be device-resident with resident input", ErrUnsupported)
	}
	if x.Impl.Dev == nil {
		// 数据侧宿主输入：H2D 暂存（不建图，参数驻留由 ToDevice 保证）
		xt, err := Resident(x)
		if err != nil {
			return nil, true, err
		}
		x = xt
	}
	if !x.Impl.Contig || !w.Impl.Contig {
		return nil, true, fmt.Errorf("%w: conv x/w must be contiguous", ErrUnsupported)
	}
	// Contiguous offset 视图（Narrow/Chunk 段）须先物化：内核从
	// Dev.Ptr()（缓冲基址）读全段，裸读无视 Offset 会静默读错段
	//（与 Reduce/unary 的 stage 同类红线）
	if x.Impl.Offset != 0 {
		var err error
		x, err = stage(x, "conv x")
		if err != nil {
			return nil, true, err
		}
	}
	if b != nil && b.Impl.Dev == nil {
		return nil, true, fmt.Errorf("%w: conv bias must be device-resident with resident input", ErrUnsupported)
	}
	geo := ConvGeometry{B: bN, CIn: cIn, H: h, W: wDim, COut: cOut, KH: kH, KW: kW, SH: sH, SW: sW, PH: pH, PW: pW, KDH: kdh, KDW: kdw, Groups: groups}
	geo.OH = (h+2*pH-kH)/sH + 1
	geo.OW = (wDim+2*pW-kW)/sW + 1
	// depthwise（groups==cIn==cOut）专用：直连前向内核替代
	// gather→per-group [1,k²]×[k²,1] 小 GEMM 链（DW 最差形态，
	// 7×7 k512 实靶）。conv+bias 语义；BN+SiLU 链由
	// Conv2DBNSiluForward 融合入口覆盖。
	if groups == cIn && groups == cOut && geo.KDH == 1 && geo.KDW == 1 {
		var bias igpu.DevicePtr
		if b != nil {
			if b.Impl.Dev == nil || !b.Impl.Contig || b.Impl.Numel != cOut {
				return nil, true, fmt.Errorf("%w: dw conv bias must be resident contiguous (C=%d)", ErrUnsupported, cOut)
			}
			bias = b.Impl.Dev.Ptr()
		}
		out, err := newResident(bN*cOut*geo.OH*geo.OW, bN, cOut, geo.OH, geo.OW)
		if err != nil {
			return nil, true, err
		}
		if err := igpu.Conv2DDWFwdF32(x.Impl.Dev.Ptr(), w.Impl.Dev.Ptr(), bias, out.Impl.Dev.Ptr(),
			bN, cIn, h, wDim, geo.OH, geo.OW, kH, kW, sH, sW, pH, pW, kdh, kdw, b != nil); err != nil {
			return nil, true, err
		}
		return out, true, nil
	}
	out, err := Conv2DForward(x, w, b, geo)
	return out, true, err
}

// dispatchConv2DBackward nn.Conv2d Custom 反向闭包的 GPU 分发入口。
func dispatchConv2DBackward(x, w, g *gotorch.Tensor[float32], bN, cIn, h, wDim, cOut, oH, oW, kH, kW, sH, sW, pH, pW, kdh, kdw, groups int, withBias bool) (dx, dw, db *gotorch.Tensor[float32], handled bool, err error) {
	if g.Impl.Dev == nil {
		return nil, nil, nil, false, nil
	}
	if w.Impl.Dev == nil {
		return nil, nil, nil, true, fmt.Errorf("%w: conv backward: weight must be resident", ErrUnsupported)
	}
	if x.Impl.Dev == nil {
		xt, err := Resident(x)
		if err != nil {
			return nil, nil, nil, true, err
		}
		x = xt
	}
	// 与 dispatchConv2DForward 同规：contiguous-offset（Chunk/Narrow 段）与
	// strided 视图先物化——im2col/depthwise 内核从缓冲基址读全段，裸用
	// Offset 视图会静默错区（dW 错值；879d246 只修了前向，反向同红线）。
	xR, err := stage(x, "conv backward x")
	if err != nil {
		return nil, nil, nil, true, err
	}
	x = xR
	if !g.Impl.Contig {
		return nil, nil, nil, true, fmt.Errorf("%w: conv backward g must be contiguous", ErrUnsupported)
	}
	geo := ConvGeometry{B: bN, CIn: cIn, H: h, W: wDim, COut: cOut, OH: oH, OW: oW, KH: kH, KW: kW, SH: sH, SW: sW, PH: pH, PW: pW, KDH: kdh, KDW: kdw, Groups: groups}
	// depthwise 专用反向：dx/dW 直连内核（gather / per-tap 归约），
	// 替代 per-(g,b) 小 GEMM 链；db 沿用双重归约。
	if groups == cIn && groups == cOut && geo.KDH == 1 && geo.KDW == 1 {
		if !x.Impl.Contig {
			return nil, nil, nil, true, fmt.Errorf("%w: dw conv backward x must be contiguous", ErrUnsupported)
		}
		dx, err := newResident(bN*cIn*h*wDim, bN, cIn, h, wDim)
		if err != nil {
			return nil, nil, nil, true, err
		}
		if err := igpu.Conv2DDWDxF32(g.Impl.Dev.Ptr(), w.Impl.Dev.Ptr(), dx.Impl.Dev.Ptr(),
			bN, cIn, h, wDim, oH, oW, kH, kW, sH, sW, pH, pW, kdh, kdw); err != nil {
			return nil, nil, nil, true, err
		}
		dw, err := newResident(cOut*kH*kW, cOut, 1, kH, kW)
		if err != nil {
			return nil, nil, nil, true, err
		}
		if err := igpu.Conv2DDWdWF32(x.Impl.Dev.Ptr(), g.Impl.Dev.Ptr(), dw.Impl.Dev.Ptr(),
			bN, cIn, h, wDim, oH, oW, kH, kW, sH, sW, pH, pW, kdh, kdw); err != nil {
			return nil, nil, nil, true, err
		}
		var db *gotorch.Tensor[float32]
		if withBias {
			ohw := oH * oW
			db, err = newResident(cOut, cOut)
			if err != nil {
				return nil, nil, nil, true, err
			}
			tmp, err := igpu.NewBuffer(uint64(bN*cOut) * 4)
			if err != nil {
				return nil, nil, nil, true, err
			}
			defer tmp.Free()
			if err := igpu.RowReduceF32(g.Impl.Dev.Ptr(), tmp.Ptr(), uint64(bN*cOut), uint64(ohw), igpu.ReduceSum); err != nil {
				return nil, nil, nil, true, err
			}
			if err := igpu.ColReduceF32(tmp.Ptr(), db.Impl.Dev.Ptr(), uint64(bN), uint64(cOut), igpu.ReduceSum); err != nil {
				return nil, nil, nil, true, err
			}
		}
		return dx, dw, db, true, nil
	}
	dx, dw, db, err2 := Conv2DBackward(x, w, g, geo, withBias)
	return dx, dw, db, true, err2
}

// dispatchConvTranspose2DForward nn.ConvTranspose2d Custom 前向体（含
// JVP 切线核）的 GPU 分发入口。
func dispatchConvTranspose2DForward(x, w, b *gotorch.Tensor[float32], bN, cIn, h, wDim, cOut, oH, oW, kH, kW, sH, sW, pH, pW, kdh, kdw, oPH, oPW int) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil && w.Impl.Dev == nil {
		return nil, false, nil
	}
	if w.Impl.Dev == nil {
		return nil, true, fmt.Errorf("%w: conv_transpose2d weight must be device-resident with resident input", ErrUnsupported)
	}
	if x.Impl.Dev == nil {
		xt, err := Resident(x)
		if err != nil {
			return nil, true, err
		}
		x = xt
	}
	if !x.Impl.Contig || !w.Impl.Contig {
		return nil, true, fmt.Errorf("%w: conv_transpose2d x/w must be contiguous", ErrUnsupported)
	}
	if b != nil && b.Impl.Dev == nil {
		return nil, true, fmt.Errorf("%w: conv_transpose2d bias must be device-resident with resident input", ErrUnsupported)
	}
	geo := ConvGeometry{B: bN, CIn: cIn, H: h, W: wDim, COut: cOut, OH: oH, OW: oW, KH: kH, KW: kW, SH: sH, SW: sW, PH: pH, PW: pW, KDH: kdh, KDW: kdw}
	xs := x.Impl.Sizes
	// dispatch 与 CPU 前向共享 iH/iW：宿主输入经 stage 物化不改逻辑形状；
	// 驻留输入直接核对（防调侧错序传参）
	if len(xs) != 4 || xs[0] != bN || xs[1] != cIn {
		return nil, true, fmt.Errorf("%w: conv_transpose2d dispatch x %v ≠ [%d,%d,·,·]", ErrUnsupported, xs, bN, cIn)
	}
	out, err := ConvTranspose2DForward(x, w, b, geo)
	return out, true, err
}

// dispatchConvTranspose2DBackward nn.ConvTranspose2d Custom 反向闭包的
// GPU 分发入口（驻留约定：上游 loss 产驻留梯度，g 必驻留）。
func dispatchConvTranspose2DBackward(x, w, g *gotorch.Tensor[float32], bN, cIn, h, wDim, cOut, oH, oW, kH, kW, sH, sW, pH, pW, kdh, kdw int, withBias bool) (dx, dw, db *gotorch.Tensor[float32], handled bool, err error) {
	if g.Impl.Dev == nil {
		return nil, nil, nil, false, nil
	}
	if w.Impl.Dev == nil {
		return nil, nil, nil, true, fmt.Errorf("%w: conv_transpose2d backward: weight must be resident", ErrUnsupported)
	}
	if x.Impl.Dev == nil {
		xt, err := Resident(x)
		if err != nil {
			return nil, nil, nil, true, err
		}
		x = xt
	}
	// 同 conv2d 反向：offset/strided x 视图先物化（dW 基址红线）
	xR, err := stage(x, "conv_transpose2d backward x")
	if err != nil {
		return nil, nil, nil, true, err
	}
	x = xR
	if !g.Impl.Contig {
		return nil, nil, nil, true, fmt.Errorf("%w: conv_transpose2d backward g must be contiguous", ErrUnsupported)
	}
	geo := ConvGeometry{B: bN, CIn: cIn, H: h, W: wDim, COut: cOut, OH: oH, OW: oW, KH: kH, KW: kW, SH: sH, SW: sW, PH: pH, PW: pW, KDH: kdh, KDW: kdw}
	dx, dw, db, err2 := ConvTranspose2DBackward(x, w, g, geo, withBias)
	return dx, dw, db, true, err2
}

// zerosResident 创建全零驻留张量（优化器设备状态）。显存分配不清零，
// 必须显式 memset——动量状态从垃圾值起步会静默毁掉更新方向。
func zerosResident(shape []int) (*gotorch.Tensor[float32], error) {
	numel := 1
	for _, d := range shape {
		numel *= d
	}
	t, err := newResident(numel, shape...)
	if err != nil {
		return nil, err
	}
	if err := igpu.Memset8(t.Impl.Dev.Ptr(), 0, uint64(numel)*4); err != nil {
		return nil, err
	}
	return t, nil
}

// adamProgram 构造单张量 Adam 融合程序：
//
//	m'  = β1·m + (1-β1)·g        → out1
//	v'  = β2·v + (1-β2)·g²       → out2
//	p'  = p - stepSize·m'/(√v'·inv√bc2 + eps) → out0（原地）
//
// 手写寄存器分配：4 输入 + 7 常量 = 11 个 load 寄存器，加临时共 15 ≤ 16
// 上限——Emit 自动分配需 23 个会静默耗尽（寄存器文件上限），必须 EmitInto。
func adamProgram(lr, beta1, beta2, eps, weightDecay float64, step int64) (*igpu.Program, error) {
	if beta1 <= 0 || beta1 >= 1 || beta2 <= 0 || beta2 >= 1 {
		return nil, fmt.Errorf("%w: adam betas out of (0,1): %v %v", ErrUnsupported, beta1, beta2)
	}
	bc1 := 1 - math.Pow(beta1, float64(step))
	bc2 := 1 - math.Pow(beta2, float64(step))
	if bc1 == 0 || bc2 == 0 {
		return nil, fmt.Errorf("%w: adam bias correction underflow at step %d", ErrUnsupported, step)
	}
	const (
		rp, rg, rm, rv     = 0, 1, 2, 3 // 输入
		cb1, om1, cb2, om2 = 4, 5, 6, 7 // β 常量
		ceps, css, cisb2   = 8, 9, 10   // 其余常量
		cwd                = 11         // 1-lr·wd（AdamW decoupled；wd=0 → 恒等乘）
		t1, t2, t3         = 12, 13, 14 // 临时
	)
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	for slot := uint8(0); slot < 4; slot++ {
		b.SetInput(slot, igpu.DTF32, igpu.ModeFull, 0, 0) // p g m v
	}
	b.SetOutputDType(1, igpu.DTF32)
	b.SetOutputDType(2, igpu.DTF32)
	for _, r := range []uint8{rp, rg, rm, rv} {
		if _, err := b.LoadInput(r); err != nil {
			return nil, err
		}
	}
	for _, c := range []struct {
		reg uint8
		v   float32
	}{{cb1, float32(beta1)}, {om1, float32(1 - beta1)}, {cb2, float32(beta2)},
		{om2, float32(1 - beta2)}, {ceps, float32(eps)}, {css, float32(lr / bc1)},
		{cisb2, float32(1 / math.Sqrt(bc2))}, {cwd, float32(1 - lr*weightDecay)}} {
		if err := b.LoadConstInto(c.reg, c.v); err != nil {
			return nil, err
		}
	}
	// m' = β1·m + (1-β1)·g
	for _, inst := range []struct {
		dst, op uint8
		srcs    []uint8
	}{
		{t1, igpu.OpMul, []uint8{rm, cb1}},
		{t2, igpu.OpMul, []uint8{rg, om1}},
		{t1, igpu.OpAdd, []uint8{t1, t2}},
	} {
		if err := b.EmitInto(inst.dst, inst.op, inst.srcs...); err != nil {
			return nil, err
		}
	}
	if err := b.Store(1, t1); err != nil {
		return nil, err
	}
	// v' = β2·v + (1-β2)·g²
	for _, inst := range []struct {
		dst, op uint8
		srcs    []uint8
	}{
		{t2, igpu.OpMul, []uint8{rg, rg}},
		{t3, igpu.OpMul, []uint8{rv, cb2}},
		{t2, igpu.OpMul, []uint8{t2, om2}},
		{t3, igpu.OpAdd, []uint8{t3, t2}},
	} {
		if err := b.EmitInto(inst.dst, inst.op, inst.srcs...); err != nil {
			return nil, err
		}
	}
	if err := b.Store(2, t3); err != nil {
		return nil, err
	}
	// denom = √v'·inv√bc2 + eps
	for _, inst := range []struct {
		dst, op uint8
		srcs    []uint8
	}{
		{t2, igpu.OpSqrt, []uint8{t3}},
		{t2, igpu.OpMul, []uint8{t2, cisb2}},
		{t2, igpu.OpAdd, []uint8{t2, ceps}},
		// p' = p·(1-lr·wd) - stepSize·(m'/denom)（wd=0 时 cwd=1 恒等）
		{t1, igpu.OpDiv, []uint8{t1, t2}},
		{t1, igpu.OpMul, []uint8{t1, css}},
		{t3, igpu.OpMul, []uint8{rp, cwd}},
		{rp, igpu.OpSub, []uint8{t3, t1}},
	} {
		if err := b.EmitInto(inst.dst, inst.op, inst.srcs...); err != nil {
			return nil, err
		}
	}
	if err := b.Store(0, rp); err != nil {
		return nil, err
	}
	return b.Program()
}

// dispatchAdamW 单参数融合更新（p 原地，m/v 状态原地）。weightDecay>0
// 为 AdamW decoupled 语义（adam.py:419-420：先 p·(1-lr·wd) 再无 wd 梯度更新）。
func dispatchAdamW(p, m, v *gotorch.Tensor[float32], lr, beta1, beta2, eps, weightDecay float64, step int64) (bool, error) {
	if p.Impl.Dev == nil {
		return false, nil
	}
	for _, t := range []*gotorch.Tensor[float32]{m, v, p.Impl.Grad} {
		if t == nil || t.Impl.Dev == nil {
			return true, fmt.Errorf("%w: adam state/grad must be device-resident", ErrUnsupported)
		}
	}
	if !p.Impl.Contig || p.Impl.Numel != m.Impl.Numel || p.Impl.Numel != v.Impl.Numel || p.Impl.Numel != p.Impl.Grad.Impl.Numel {
		return true, fmt.Errorf("%w: adam param/state shape mismatch", ErrUnsupported)
	}
	prog, err := adamProgram(lr, beta1, beta2, eps, weightDecay, step)
	if err != nil {
		return true, err
	}
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(p.Impl.Dev.Ptr())
	ptrs.InPtrs[1] = uint64(p.Impl.Grad.Impl.Dev.Ptr())
	ptrs.InPtrs[2] = uint64(m.Impl.Dev.Ptr())
	ptrs.InPtrs[3] = uint64(v.Impl.Dev.Ptr())
	ptrs.OutPtrs[0] = uint64(p.Impl.Dev.Ptr())
	ptrs.OutPtrs[1] = uint64(m.Impl.Dev.Ptr())
	ptrs.OutPtrs[2] = uint64(v.Impl.Dev.Ptr())
	return true, igpu.LaunchElemVM(prog, &ptrs, uint64(p.Impl.Numel))
}
