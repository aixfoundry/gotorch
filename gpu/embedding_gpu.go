package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// Embedding GPU：权重驻留，indices 宿主 H2D；前向 gather 内核，反向
// scatter-add 内核（dW 驻留返回，兼容设备优化器）。

func dispatchEmbedding(w *gotorch.Tensor[float32], idx *gotorch.Tensor[int64]) (*gotorch.Tensor[float32], bool, error) {
	if w.Impl.Dev == nil {
		return nil, false, nil
	}
	if len(w.Impl.Sizes) != 2 || !w.Impl.Contig || !idx.Impl.Contig {
		return nil, true, fmt.Errorf("%w: gpu Embedding needs 2D contiguous weight + contiguous indices", ErrUnsupported)
	}
	num, dim := idx.Impl.Numel, w.Impl.Sizes[1]
	vocab := w.Impl.Sizes[0]
	idxv := idx.Impl.Data[idx.Impl.Offset : idx.Impl.Offset+num]
	// 越界索引与 CPU 同拒绝（ErrDimInvalid）——设备侧静默丢行/越界写都
	// 是红线；idx 在宿主，分发期校验零内核成本。
	for _, v := range idxv {
		if v < 0 || v >= int64(vocab) {
			return nil, true, fmt.Errorf("%w: embedding index %d out of range [0,%d)", gotorch.ErrDimInvalid, v, vocab)
		}
	}
	idxShape := append([]int(nil), idx.Impl.Sizes...)
	// 反向确定性 scatter 的宿主 CSR 分组（行升序；bounds 校验已过）
	packedBytes, rowsDet := igpu.ScatterRowsDetPack(idxv)
	// indices H2D（int64，每元素 8B）
	idxBuf, err := igpu.NewBuffer(uint64(num) * 8)
	if err != nil {
		return nil, true, err
	}
	if err := idxBuf.Write(igpu.I64Bytes(idxv)); err != nil {
		idxBuf.Free()
		return nil, true, err
	}
	// idxShape+dim 的输出形状
	outShape := append(append([]int(nil), idxShape...), dim)
	out, err := gotorch.Record("gpu.Embedding", []*gotorch.Tensor[float32]{w},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(num*dim, outShape...)
			if err != nil {
				return nil, err
			}
			if err := igpu.EmbeddingGatherF32(w.Impl.Dev.Ptr(), idxBuf.Ptr(), out.Impl.Dev.Ptr(), num, dim); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "Embedding grad")
			if err != nil {
				return nil, err
			}
			dw, err := newResident(w.Impl.Numel, w.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			// 确定性 scatter-add（CSR 行分组，行内按源索引升序累加）：
			// atomicAdd 求和序随块调度漂移，重复索引下 dw 跨 run 不稳。
			if err := igpu.Memset8(dw.Impl.Dev.Ptr(), 0, uint64(w.Impl.Numel)*4); err != nil {
				return nil, err
			}
			packed, err := igpu.NewBuffer(uint64(len(packedBytes)))
			if err != nil {
				return nil, err
			}
			if err := packed.Write(packedBytes); err != nil {
				packed.Free()
				return nil, err
			}
			if err := igpu.EmbeddingScatterF32Det(gR.Impl.Dev.Ptr(), packed.Ptr(), dw.Impl.Dev.Ptr(), rowsDet, dim); err != nil {
				packed.Free()
				return nil, err
			}
			packed.Free()
			return []*gotorch.Tensor[float32]{dw}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}
