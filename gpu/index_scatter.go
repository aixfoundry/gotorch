package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 索引 gather/scatter-add（f32 连续驻留）：驻留 reorg/space-to-depth
// 前向与 unfold/reorg 反向（驻留梯度路径）——单内核 D2D，无宿主
// round-trip（CUDA Graph 捕获窗内合法）。索引由调用方在窗外构建上传。

// IndexGatherResident out[i] = src[idx[i]]：返回 [outShape] 连续驻留
// f32。src 须连续驻留；idx 为宿主线性索引（长度 = prod(outShape)）。
func IndexGatherResident(src *gotorch.Tensor[float32], idx []int64, outShape []int) (*gotorch.Tensor[float32], error) {
	if src.Impl.Dev == nil {
		return nil, fmt.Errorf("%w: index gather src must be device-resident", ErrUnsupported)
	}
	if !src.Impl.Contig {
		return nil, fmt.Errorf("%w: index gather src must be contiguous", ErrUnsupported)
	}
	total := 1
	for _, d := range outShape {
		total *= d
	}
	if len(idx) != total {
		return nil, fmt.Errorf("%w: index gather idx %d ≠ out %d", ErrUnsupported, len(idx), total)
	}
	it, err := ResidentI64(idx, []int{total})
	if err != nil {
		return nil, err
	}
	defer it.Impl.Dev.Free()
	out, err := newResident(total, outShape...)
	if err != nil {
		return nil, err
	}
	if err := igpu.IndexGatherF32(src.Impl.Dev.Ptr(), out.Impl.Dev.Ptr(), it.Impl.Dev.Ptr(), int64(total)); err != nil {
		out.Impl.Dev.Free()
		return nil, err
	}
	return out, nil
}

// IndexScatterAddResident dst[idx[i]] += g[i]：返回 [outShape] 连续驻留
// f32（预先清零——累加语义）。g 须连续驻留 f32。
func IndexScatterAddResident(g *gotorch.Tensor[float32], idx []int64, outShape []int) (*gotorch.Tensor[float32], error) {
	if g.Impl.Dev == nil {
		return nil, fmt.Errorf("%w: index scatter g must be device-resident", ErrUnsupported)
	}
	if !g.Impl.Contig {
		return nil, fmt.Errorf("%w: index scatter g must be contiguous", ErrUnsupported)
	}
	total := g.Impl.Numel
	if len(idx) != total {
		return nil, fmt.Errorf("%w: index scatter idx %d ≠ g %d", ErrUnsupported, len(idx), total)
	}
	it, err := ResidentI64(idx, []int{total})
	if err != nil {
		return nil, err
	}
	defer it.Impl.Dev.Free()
	outN := 1
	for _, d := range outShape {
		outN *= d
	}
	out, err := newResident(outN, outShape...)
	if err != nil {
		return nil, err
	}
	if err := igpu.Memset8(out.Impl.Dev.Ptr(), 0, uint64(outN)*4); err != nil {
		out.Impl.Dev.Free()
		return nil, err
	}
	if err := igpu.IndexScatterAddF32(g.Impl.Dev.Ptr(), out.Impl.Dev.Ptr(), it.Impl.Dev.Ptr(), int64(total)); err != nil {
		out.Impl.Dev.Free()
		return nil, err
	}
	return out, nil
}
