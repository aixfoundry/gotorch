package gpu

import (
	"fmt"
	"math"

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
	gotorch.GPUHook.AdamStep = dispatchAdam
	gotorch.GPUHook.ZerosResident = zerosResident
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
func adamProgram(lr, beta1, beta2, eps float64, step int64) (*igpu.Program, error) {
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
		t1, t2, t3         = 11, 12, 13 // 临时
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
		{cisb2, float32(1 / math.Sqrt(bc2))}} {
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
		// p' = p - stepSize·(m'/denom)
		{t1, igpu.OpDiv, []uint8{t1, t2}},
		{t1, igpu.OpMul, []uint8{t1, css}},
		{rp, igpu.OpSub, []uint8{rp, t1}},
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

// dispatchAdam vanilla Adam 单参数融合更新（p 原地，m/v 状态原地）。
func dispatchAdam(p, m, v *gotorch.Tensor[float32], lr, beta1, beta2, eps float64, step int64) (bool, error) {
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
	prog, err := adamProgram(lr, beta1, beta2, eps, step)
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
