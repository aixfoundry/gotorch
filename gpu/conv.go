package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// Conv2D GPU 路径（NCHW f32、groups=1、dilation=1、stride/pad 任意）：
// im2col → 每 batch GEMM → bias；反向 dW 累加 GEMM + Wᵀ·g + col2im +
// 双重列归约 bias 梯度。经 GPUHook.Conv2D* 挂进 nn.Conv2d 的 Custom
// 节点（前向/反向闭包内按驻留分发）。

// ConvGeometry conv2d 几何（nn 侧传入，避免反向再算）。
type ConvGeometry struct {
	B, CIn, H, W   int
	COut, OH, OW   int
	KH, KW, SH, SW int
	PH, PW         int
	KDH, KDW       int // kernel dilation
}

// Conv2DForward 前向内核组合，返回驻留 out。x/w 须驻留连续；
// b 可为 nil 或驻留 (COut)。
func Conv2DForward(x, w, b *gotorch.Tensor[float32], geo ConvGeometry) (*gotorch.Tensor[float32], error) {
	k := geo.CIn * geo.KH * geo.KW
	ohw := geo.OH * geo.OW
	col, err := igpu.NewBuffer(uint64(geo.B*k*ohw) * 4)
	if err != nil {
		return nil, err
	}
	defer col.Free()
	if err := igpu.Im2Col2DNCHWF32(x.Impl.Dev.Ptr(), col.Ptr(),
		geo.B, geo.CIn, geo.H, geo.W, geo.OH, geo.OW, geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW); err != nil {
		return nil, err
	}
	out, err := newResident(geo.B*geo.COut*ohw, geo.B, geo.COut, geo.OH, geo.OW)
	if err != nil {
		return nil, err
	}
	// out[b] = W(cOut,k) · col[b](k,ohw)
	for bi := range geo.B {
		o := out.Impl.Dev.Ptr() + igpu.DevicePtr(bi*geo.COut*ohw*4)
		c := col.Ptr() + igpu.DevicePtr(bi*k*ohw*4)
		if err := igemm(w.Impl.Dev.Ptr(), c, o, geo.COut, ohw, k, false, false); err != nil {
			return nil, err
		}
	}
	if b != nil {
		if err := convAddBias(out, b); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// convAddBias bias 加到 (B,cOut,OH,OW)：DIV_MOD 模式 (i/W)%C。
func convAddBias(out, b *gotorch.Tensor[float32]) error {
	nE := out.Impl.Numel
	bias := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	ow := out.Impl.Sizes[3]
	oh := out.Impl.Sizes[2]
	cOut := out.Impl.Sizes[1]
	ohw := oh * ow
	bias.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	// bias idx = (i/(OH·OW))%cOut（DIV_MOD 语义 (i/p1)%p2）
	bias.SetInput(1, igpu.DTF32, igpu.ModeDivMod, uint32(ohw), uint32(cOut))
	r0, _ := bias.LoadInput(0)
	r1, _ := bias.LoadInput(1)
	rr, _ := bias.Emit(igpu.OpAdd, r0, r1)
	bias.Store(0, rr)
	prog, err := bias.Program()
	if err != nil {
		return err
	}
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(out.Impl.Dev.Ptr())
	ptrs.InPtrs[1] = uint64(b.Impl.Dev.Ptr())
	ptrs.OutPtrs[0] = uint64(out.Impl.Dev.Ptr())
	return igpu.LaunchElemVM(prog, &ptrs, uint64(nE))
}

// Conv2DBackward 反向内核组合：返回 (dx, dw, db)。g 须驻留连续
// (B,cOut,OH,OW)。db 为 nil 当无 bias。
func Conv2DBackward(x, w, g *gotorch.Tensor[float32], geo ConvGeometry, withBias bool) (dx, dw, db *gotorch.Tensor[float32], err error) {
	k := geo.CIn * geo.KH * geo.KW
	ohw := geo.OH * geo.OW
	// col 重算（前向中间量不跨节点保存——朴素但省显存生命周期管理）
	col, err := igpu.NewBuffer(uint64(geo.B*k*ohw) * 4)
	if err != nil {
		return nil, nil, nil, err
	}
	defer col.Free()
	if err := igpu.Im2Col2DNCHWF32(x.Impl.Dev.Ptr(), col.Ptr(),
		geo.B, geo.CIn, geo.H, geo.W, geo.OH, geo.OW, geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW); err != nil {
		return nil, nil, nil, err
	}
	// dW(cOut,k) = Σ_b g_b·col_bᵀ（β 链累加）
	dw, err = newResident(geo.COut*k, geo.COut, geo.CIn, geo.KH, geo.KW)
	if err != nil {
		return nil, nil, nil, err
	}
	dx, err = newResident(geo.B*geo.CIn*geo.H*geo.W, geo.B, geo.CIn, geo.H, geo.W)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := igpu.Memset8(dx.Impl.Dev.Ptr(), 0, uint64(dx.Impl.Numel)*4); err != nil {
		return nil, nil, nil, err
	}
	for bi := range geo.B {
		gp := g.Impl.Dev.Ptr() + igpu.DevicePtr(bi*geo.COut*ohw*4)
		cp := col.Ptr() + igpu.DevicePtr(bi*k*ohw*4)
		beta := float32(0)
		if bi > 0 {
			beta = 1
		}
		if err := igpu.GemmF32(gp, cp, dw.Impl.Dev.Ptr(), int32(geo.COut), int32(k), int32(ohw), false, true, 1, beta); err != nil {
			return nil, nil, nil, err
		}
	}
	// dx scatter：dx(b,c,ih,iw) += g·W（col2im_2d_nchw 是 transposed-conv
	// 专用，stride 语义不符——compute-cuda conv_pool_bn.cu 源码核实）
	if err := igpu.ConvInputGradF32(g.Impl.Dev.Ptr(), w.Impl.Dev.Ptr(), dx.Impl.Dev.Ptr(),
		geo.B, geo.COut, geo.CIn, geo.OH, geo.OW, geo.H, geo.W, geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW); err != nil {
		return nil, nil, nil, err
	}
	// db(cOut) = Σ_{b,oh,ow} g：先行归约 (B·cOut,ohw)→(B·cOut)（Σ_ohw），
	// 再列归约 (B,cOut)→(cOut)（Σ_b）
	if withBias {
		db, err = newResident(geo.COut, geo.COut)
		if err != nil {
			return nil, nil, nil, err
		}
		tmp, err := igpu.NewBuffer(uint64(geo.B*geo.COut) * 4)
		if err != nil {
			return nil, nil, nil, err
		}
		defer tmp.Free()
		if err := igpu.RowReduceF32(g.Impl.Dev.Ptr(), tmp.Ptr(), uint64(geo.B*geo.COut), uint64(ohw), igpu.ReduceSum); err != nil {
			return nil, nil, nil, err
		}
		if err := igpu.ColReduceF32(tmp.Ptr(), db.Impl.Dev.Ptr(), uint64(geo.B), uint64(geo.COut), igpu.ReduceSum); err != nil {
			return nil, nil, nil, err
		}
	}
	return dx, dw, db, nil
}

// convGeometry 从张量形状推导几何（nn 侧校验过）。
func convGeometry(x *gotorch.Tensor[float32], kH, kW, sH, sW, pH, pW int) (ConvGeometry, error) {
	xs := x.Impl.Sizes
	if len(xs) != 4 {
		return ConvGeometry{}, fmt.Errorf("%w: conv needs 4D NCHW, got %v", ErrUnsupported, xs)
	}
	geo := ConvGeometry{B: xs[0], CIn: xs[1], H: xs[2], W: xs[3], KH: kH, KW: kW, SH: sH, SW: sW, PH: pH, PW: pW}
	geo.OH = (geo.H+2*geo.PH-geo.KH)/geo.SH + 1
	geo.OW = (geo.W+2*geo.PW-geo.KW)/geo.SW + 1
	return geo, nil
}
