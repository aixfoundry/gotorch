package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// Pool2D GPU 路径：前向 reduce_window（max / sum·PostScale），
// 反向自有 scatter（max first-seen 匹配 torch tie 规则）。
// v1：NCHW f32、win dilation=1、avg 需常量 count（无 pad 或 countIncludePad）。

// dispatchPool2D root MaxPool2dWithIndices/AvgPool2d 的 GPU 分发。
func dispatchPool2D(x *gotorch.Tensor[float32], kh, kw, sh, sw, ph, pw int, ismax, countIncludePad bool) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	xs := x.Impl.Sizes
	if len(xs) != 4 || !x.Impl.Contig {
		return nil, true, fmt.Errorf("%w: pool needs contiguous 4D NCHW, got %v", ErrUnsupported, xs)
	}
	// Contiguous offset 视图先物化：reduce_window 从缓冲基址读全段（红线类）
	var xR *gotorch.Tensor[float32]
	if x.Impl.Offset != 0 {
		var err error
		xR, err = stage(x, "pool x")
		if err != nil {
			return nil, true, err
		}
	} else {
		xR = x
	}
	b, c, ih, iw := xs[0], xs[1], xs[2], xs[3]
	oh := (ih+2*ph-kh)/sh + 1
	ow := (iw+2*pw-kw)/sw + 1
	// avg 常量 count 校验（padding 且 exclude 时窗口计数可变，PostScale 表达不了）
	isAvg := !ismax
	if isAvg && ph == 0 && pw == 0 {
		countIncludePad = true // 无 pad 时 count 恒 kh·kw
	}
	if isAvg && !countIncludePad {
		return nil, true, fmt.Errorf("%w: gpu avg pool requires no padding or countIncludePad", ErrUnsupported)
	}
	op := igpu.PoolOpMax
	scale := 1.0
	if isAvg {
		op = igpu.PoolOpSum
		scale = 1.0 / float64(kh*kw)
	}
	out, err := newResident(b*c*oh*ow, b, c, oh, ow)
	if err != nil {
		return nil, true, err
	}
	if err := igpu.PoolReduceWindow2DNCHWF32(xR.Impl.Dev.Ptr(), out.Impl.Dev.Ptr(),
		b*c, ih, iw, oh, ow, kh, kw, sh, sw, ph, pw, op, scale); err != nil {
		return nil, true, err
	}
	outT, err := gotorch.Record("gpu.Pool2D", []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) { return out, nil },
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			dx, err := newResident(b*c*ih*iw, b, c, ih, iw)
			if err != nil {
				return nil, err
			}
			if err := igpu.Memset8(dx.Impl.Dev.Ptr(), 0, uint64(dx.Impl.Numel)*4); err != nil {
				return nil, err
			}
			if err := igpu.PoolInputGradF32(g.Impl.Dev.Ptr(), xR.Impl.Dev.Ptr(), dx.Impl.Dev.Ptr(),
				b, c, oh, ow, ih, iw, kh, kw, sh, sw, ph, pw, ismax, countIncludePad); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return outT, true, nil
}
