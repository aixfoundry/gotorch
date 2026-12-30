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
	Groups         int // 通道分组（1 = 标准）
}

// Conv2DForward 前向内核组合，返回驻留 out。x/w 须驻留连续；
// b 可为 nil 或驻留 (COut)。
func Conv2DForward(x, w, b *gotorch.Tensor[float32], geo ConvGeometry) (*gotorch.Tensor[float32], error) {
	// Contiguous offset 视图（Narrow/Chunk 段）先物化：im2col 从缓冲基址
	// 读全段，裸读无视 Offset 会静默错区（红线类）
	if x.Impl.Offset != 0 {
		var err error
		x, err = stage(x, "conv x")
		if err != nil {
			return nil, err
		}
	}
	grp := geo.Groups
	if grp == 0 {
		grp = 1
	}
	icg, ocg := geo.CIn/grp, geo.COut/grp
	kg := icg * geo.KH * geo.KW
	ohw := geo.OH * geo.OW
	out, err := newResident(geo.B*geo.COut*ohw, geo.B, geo.COut, geo.OH, geo.OW)
	if err != nil {
		return nil, err
	}
	col, err := igpu.NewBuffer(uint64(geo.B*kg*ohw) * 4)
	if err != nil {
		return nil, err
	}
	defer col.Free()
	// 分组循环：x 通道段 gather 连续化 → 每 (g,b) GEMM 写 out 通道段
	for gi := range grp {
		xg, err := igpu.NewBuffer(uint64(geo.B*icg*geo.H*geo.W) * 4)
		if err != nil {
			return nil, err
		}
		if gi > 0 || grp > 1 { // groups=1 时 im2col 直接吃全量 x
			if err := igpu.ConvGroupGatherF32(x.Impl.Dev.Ptr(), xg.Ptr(), geo.B, geo.CIn, icg, geo.H, geo.W, gi*icg); err != nil {
				xg.Free()
				return nil, err
			}
		}
		in := x.Impl.Dev.Ptr()
		if grp > 1 {
			in = xg.Ptr()
		}
		wg := w.Impl.Dev.Ptr() + igpu.DevicePtr(gi*ocg*kg*4)
		if err := igpu.Im2Col2DNCHWF32(in, col.Ptr(),
			geo.B, icg, geo.H, geo.W, geo.OH, geo.OW, geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW); err != nil {
			xg.Free()
			return nil, err
		}
		for bi := range geo.B {
			o := out.Impl.Dev.Ptr() + igpu.DevicePtr((bi*geo.COut+gi*ocg)*ohw*4)
			c := col.Ptr() + igpu.DevicePtr(bi*kg*ohw*4)
			if err := igemm(wg, c, o, ocg, ohw, kg, false, false); err != nil {
				xg.Free()
				return nil, err
			}
		}
		xg.Free()
	}
	_ = kg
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
	grp := geo.Groups
	if grp == 0 {
		grp = 1
	}
	icg, ocg := geo.CIn/grp, geo.COut/grp
	kg := icg * geo.KH * geo.KW
	ohw := geo.OH * geo.OW
	dw, err = newResident(geo.COut*icg*geo.KH*geo.KW, geo.COut, icg, geo.KH, geo.KW)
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
	if grp == 1 {
		// groups=1：单 im2col + β 链 dW + W 融合 scatter（原路径）
		col, err := igpu.NewBuffer(uint64(geo.B*kg*ohw) * 4)
		if err != nil {
			return nil, nil, nil, err
		}
		defer col.Free()
		if err := igpu.Im2Col2DNCHWF32(x.Impl.Dev.Ptr(), col.Ptr(),
			geo.B, icg, geo.H, geo.W, geo.OH, geo.OW, geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW); err != nil {
			return nil, nil, nil, err
		}
		for bi := range geo.B {
			gp := g.Impl.Dev.Ptr() + igpu.DevicePtr(bi*geo.COut*ohw*4)
			cp := col.Ptr() + igpu.DevicePtr(bi*kg*ohw*4)
			beta := float32(0)
			if bi > 0 {
				beta = 1
			}
			// k 长分块（通用启发式：k > 4096 切 ≤4096 的 β 链段）——
			// 长归约维触发 cuBLAS splitK 内核族，其捕获窗首调在
			// CUDA Graph 流捕获下 cublas status 13（EXECUTION_FAILED，
			// 3090 实测：k=19200 失败、切 4096 段全绿）；测量遍同形状
			// 正常，仅窗内首调用失败。数值语义不变：分块按列段 β 累加，
			// 与单 GEMM 的求和顺序差异在 f32 容差内（训练链容差口径）。
			const kCap = 4096
			ks := (ohw + kCap - 1) / kCap
			for ki := range ks {
				kSeg := min(kCap, ohw-ki*kCap)
				gSeg := gp + igpu.DevicePtr(ki*kCap*4)
				cSeg := cp + igpu.DevicePtr(ki*kCap*4)
				segBeta := beta
				if ki > 0 {
					segBeta = 1
				}
				if err := igpu.GemmF32(gSeg, cSeg, dw.Impl.Dev.Ptr(), int32(geo.COut), int32(kg), int32(kSeg), false, true, 1, segBeta); err != nil {
					return nil, nil, nil, err
				}
			}
		}
		if err := igpu.ConvInputGradF32(g.Impl.Dev.Ptr(), w.Impl.Dev.Ptr(), dx.Impl.Dev.Ptr(),
			geo.B, geo.COut, geo.CIn, geo.OH, geo.OW, geo.H, geo.W, geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW, 0); err != nil {
			return nil, nil, nil, err
		}
	} else {
		// groups>1：per (g,b) 循环——dW_g β 链累加、dcol_g=W_gᵀ·g、
		// col_scatter 写 dx 通道段（COFF=g·icg）
		for gi := range grp {
			xg, err := igpu.NewBuffer(uint64(geo.B*icg*geo.H*geo.W) * 4)
			if err != nil {
				return nil, nil, nil, err
			}
			if err := igpu.ConvGroupGatherF32(x.Impl.Dev.Ptr(), xg.Ptr(), geo.B, geo.CIn, icg, geo.H, geo.W, gi*icg); err != nil {
				xg.Free()
				return nil, nil, nil, err
			}
			col, err := igpu.NewBuffer(uint64(geo.B*kg*ohw) * 4)
			if err != nil {
				xg.Free()
				return nil, nil, nil, err
			}
			if err := igpu.Im2Col2DNCHWF32(xg.Ptr(), col.Ptr(),
				geo.B, icg, geo.H, geo.W, geo.OH, geo.OW, geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW); err != nil {
				xg.Free()
				col.Free()
				return nil, nil, nil, err
			}
			wg := w.Impl.Dev.Ptr() + igpu.DevicePtr(gi*ocg*kg*4)
			dwg := dw.Impl.Dev.Ptr() + igpu.DevicePtr(gi*ocg*kg*4)
			for bi := range geo.B {
				gp := g.Impl.Dev.Ptr() + igpu.DevicePtr((bi*geo.COut+gi*ocg)*ohw*4)
				cp := col.Ptr() + igpu.DevicePtr(bi*kg*ohw*4)
				beta := float32(0)
				if bi > 0 {
					beta = 1
				}
				if err := igpu.GemmF32(gp, cp, dwg, int32(ocg), int32(kg), int32(ohw), false, true, 1, beta); err != nil {
					xg.Free()
					col.Free()
					return nil, nil, nil, err
				}
				dcp := col.Ptr() + igpu.DevicePtr(bi*kg*ohw*4)
				if err := igpu.GemmF32(wg, gp, dcp, int32(kg), int32(ohw), int32(ocg), true, false, 1, 0); err != nil {
					xg.Free()
					col.Free()
					return nil, nil, nil, err
				}
			}
			// dx 散布：col 已含全批段——整批一次（CFULL=全通道数，
			// 批次步长必须用 dx 的 CIn，组内 C 会串批次）
			if err := igpu.ConvColScatterF32(col.Ptr(), dx.Impl.Dev.Ptr(),
				geo.B, geo.CIn, icg, geo.OH, geo.OW, geo.H, geo.W, geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, gi*icg, 0); err != nil {
				xg.Free()
				col.Free()
				return nil, nil, nil, err
			}
			xg.Free()
			col.Free()
		}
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

// ConvTranspose2DForward 前向内核组合：gather 内核（conv_transpose.cu，
// torch slow_conv_transpose2d 同构、确定性无 atomic），bias 尾段融合。
// x/w 须驻留连续 NCHW；x [B,IC,IH,IW]，w 为 torch 转置布局 [IC,OC,KH,KW]；
// b 可为 nil 或驻留 (OC)。oH/oW 由调用方按 torch 公式给出。
func ConvTranspose2DForward(x, w, b *gotorch.Tensor[float32], geo ConvGeometry) (*gotorch.Tensor[float32], error) {
	out, err := newResident(geo.B*geo.COut*geo.OH*geo.OW, geo.B, geo.COut, geo.OH, geo.OW)
	if err != nil {
		return nil, err
	}
	if err := igpu.ConvTransposeFwdF32(x.Impl.Dev.Ptr(), w.Impl.Dev.Ptr(),
		devOrNull(b), out.Impl.Dev.Ptr(),
		geo.B, geo.CIn, geo.COut, geo.H, geo.W, geo.OH, geo.OW,
		geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW,
		b != nil); err != nil {
		return nil, err
	}
	return out, nil
}

// ConvTranspose2DBackward 反向内核组合：返回 (dx, dw, db)（db 为 nil 当
// withBias=false）。g 驻留连续 (B,COut,OH,OW)。
//   - dx：gather 内核（conv_transpose_dx_f32，W 直接吃 torch 布局）；
//   - dw：torch slow_conv_transpose2d acc_grad_parameters 同构——per-sample
//     im2col(g)ᵀ·x 的 β 链 GEMM 累加成 dWᵀ(OC·kk, IC)，再 Transpose2D 回
//     torch [IC,OC,KH,KW]；
//   - db：g 的行/列双重归约（Conv2DBackward 同式）。
//
// dilation=1（kernel dilation 进 im2col 的 k_dil 会产出宽布局 dW，需收缩
// 步，v1 不做——不支持时显式 ErrUnsupported）。
func ConvTranspose2DBackward(x, w, g *gotorch.Tensor[float32], geo ConvGeometry, withBias bool) (dx, dw, db *gotorch.Tensor[float32], err error) {
	if geo.KDH != 1 || geo.KDW != 1 {
		return nil, nil, nil, fmt.Errorf("%w: conv_transpose2d backward: kernel dilation must be 1 on GPU (got %d/%d)", ErrUnsupported, geo.KDH, geo.KDW)
	}
	ohw := geo.OH * geo.OW
	ihw := geo.H * geo.W
	kk := geo.KH * geo.KW
	// dx：确定性 gather
	dx, err = newResident(geo.B*geo.CIn*ihw, geo.B, geo.CIn, geo.H, geo.W)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := igpu.ConvTransposeDxF32(g.Impl.Dev.Ptr(), w.Impl.Dev.Ptr(), dx.Impl.Dev.Ptr(),
		geo.B, geo.CIn, geo.COut, geo.H, geo.W, geo.OH, geo.OW,
		geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW); err != nil {
		return nil, nil, nil, err
	}
	// dw：per-sample β 链 GEMM → dWᵀ [OC·kk, IC] → torch 布局转置
	dwt, err := igpu.NewBuffer(uint64(geo.COut*kk*geo.CIn) * 4)
	if err != nil {
		return nil, nil, nil, err
	}
	defer dwt.Free()
	gcol, err := igpu.NewBuffer(uint64(geo.B*geo.COut*kk*ihw) * 4)
	if err != nil {
		return nil, nil, nil, err
	}
	defer gcol.Free()
	// gcol[(oc·kk+tap), ihw]：im2col 以 g 为图像、列网格=输入空间
	// （stride=转置 stride、pad=转置 pad、k_dil=转置 dilation）
	if err := igpu.Im2Col2DNCHWF32(g.Impl.Dev.Ptr(), gcol.Ptr(),
		geo.B, geo.COut, geo.OH, geo.OW, geo.H, geo.W, geo.KH, geo.KW, geo.SH, geo.SW, geo.PH, geo.PW, geo.KDH, geo.KDW); err != nil {
		return nil, nil, nil, err
	}
	for bi := range geo.B {
		gp := gcol.Ptr() + igpu.DevicePtr(bi*geo.COut*kk*ihw*4)
		xp := x.Impl.Dev.Ptr() + igpu.DevicePtr(bi*geo.CIn*ihw*4)
		beta := float32(0)
		if bi > 0 {
			beta = 1
		}
		// dWᵀ(OC·kk, IC) = gcol(OC·kk, ihw)·x(iC, ihw)ᵀ
		if err := igpu.GemmF32(gp, xp, dwt.Ptr(), int32(geo.COut*kk), int32(geo.CIn), int32(ihw), false, true, 1, beta); err != nil {
			return nil, nil, nil, err
		}
	}
	dw, err = newResident(geo.CIn*geo.COut*kk, geo.CIn, geo.COut, geo.KH, geo.KW)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := igpu.Transpose2D(dw.Impl.Dev.Ptr(), dwt.Ptr(), 1, uint64(geo.COut*kk), uint64(geo.CIn), 4); err != nil {
		return nil, nil, nil, err
	}
	// db(cOut) = Σ_{b,oh,ow} g：行归约 (B·cOut,ohw)→(B·cOut) + 列归约 →(cOut)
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

// devOrNull 驻留 bias 指针（nil 张量 → 0 指针，内核按 HASBIAS 忽略）。
func devOrNull(t *gotorch.Tensor[float32]) igpu.DevicePtr {
	if t == nil {
		return 0
	}
	return t.Impl.Dev.Ptr()
}
