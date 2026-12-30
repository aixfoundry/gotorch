package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// Conv2D+BN+SiLU 推理融合路径：BN 参数由调用方（nn 层）折叠为逐通道
// (scale, shift)（= γ/√(σ²+eps)，β−γμ/√(σ²+eps)），单内核完成 conv 直连
// + 逐通道仿射 + SiLU——消 im2col/GEMM/BN/SiLU 四次 launch 与中间缓冲。
// 训练路径不涉及（融合内核无反向；BN 训练走原 BNForward 链）。

// dispatchConv2DBNSiluForward 融合前向分发入口。x/w/scale/shift 均须
// 驻留连续（nn 层保证）；几何由参数显式给出。
func dispatchConv2DBNSiluForward(x, w, scale, shift *gotorch.Tensor[float32], b, cIn, h, wDim, cOut, oh, ow, kH, kW, sH, sW, pH, pW, kdh, kdw, groups int) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil && w.Impl.Dev == nil {
		return nil, false, nil
	}
	for i, t := range []*gotorch.Tensor[float32]{w, scale, shift} {
		if t == nil || t.Impl.Dev == nil {
			return nil, true, fmt.Errorf("%w: conv fused arg %d must be device-resident", ErrUnsupported, i)
		}
	}
	// x 为 Narrow/Chunk 段视图时先物化：视图区间可能交错于基缓冲
	//（通道切片 batch>1 跨 n 交错），内核从段基址读会静默拿错——与
	// conv2dForward 的 Contiguous 前置同类红线；参数侧仍硬性要求连续。
	if !x.Impl.Contig {
		x = &gotorch.Tensor[float32]{Impl: x.CloneImpl()}
	}
	if !x.Impl.Contig || !w.Impl.Contig || !scale.Impl.Contig || !shift.Impl.Contig {
		return nil, true, fmt.Errorf("%w: conv fused x/w/scale/shift must be contiguous", ErrUnsupported)
	}
	// Contiguous offset 视图（Narrow/Chunk 段）先物化：内核从缓冲基址读
	// 全段，裸读无视 Offset 会静默读错区段（红线类）
	if x.Impl.Offset != 0 {
		var err error
		x, err = stage(x, "conv fused x")
		if err != nil {
			return nil, true, err
		}
	}
	out, err := newResident(b*cOut*oh*ow, b, cOut, oh, ow)
	if err != nil {
		return nil, true, err
	}
	if err := igpu.Conv2DBNSiluF32(x.Impl.Dev.Ptr(), w.Impl.Dev.Ptr(),
		scale.Impl.Dev.Ptr(), shift.Impl.Dev.Ptr(), out.Impl.Dev.Ptr(),
		b, cIn, h, wDim, cOut, oh, ow, kH, kW, sH, sW, pH, pW, kdh, kdw, groups); err != nil {
		return nil, true, err
	}
	return out, true, nil
}
