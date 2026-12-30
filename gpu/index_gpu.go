package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// IndexSelect GPU 路径：dim0 行聚集（连续张量视 [rows, inner]），前向
// gather 内核，反向确定性 scatter-add（重复索引按索引序累加，与宿主
// 逐 i 累加同序可位级一致）——替代宿主 round-trip（逐梯度整张量 PCIe
// 往返是驻留训练链的吞吐瓶颈）。

func dispatchIndexSelect(x *gotorch.Tensor[float32], dim int, idx *gotorch.Tensor[int64]) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	if dim != 0 || !x.Impl.Contig || len(idx.Impl.Sizes) != 1 || !idx.Impl.Contig || len(x.Impl.Sizes) == 0 {
		return nil, true, fmt.Errorf("%w: gpu IndexSelect needs dim=0 contiguous x + 1D contiguous indices", ErrUnsupported)
	}
	// Contiguous offset 视图先物化：gather 从缓冲基址读全段（红线类）。
	// 物化副本只进内核；Record 输入保持原 x（保图边——staged 克隆不携
	// GradFn，断链后 backward no grad_fn，parity sweep index_select
	// narrow_b 钉；dispatchReduce 同款修正）。
	xR := x
	if x.Impl.Offset != 0 {
		var err error
		xR, err = stage(x, "IndexSelect x")
		if err != nil {
			return nil, true, err
		}
	}
	rows := xR.Impl.Sizes[0]
	inner := xR.Impl.Numel / rows
	k := idx.Impl.Sizes[0]
	idxv := idx.Impl.Data[idx.Impl.Offset : idx.Impl.Offset+k]
	// 越界与 CPU 同拒绝（ErrDimInvalid）。
	for _, v := range idxv {
		if v < 0 || v >= int64(rows) {
			return nil, true, fmt.Errorf("%w: index_select index %d out of range %d", gotorch.ErrDimInvalid, v, rows)
		}
	}
	outShape := append([]int{k}, xR.Impl.Sizes[1:]...)
	// 反向确定性 scatter 的宿主 CSR 分组
	packedBytes, rowsDet := igpu.ScatterRowsDetPack(idxv)
	idxBuf, err := igpu.NewBuffer(uint64(k) * 8)
	if err != nil {
		return nil, true, err
	}
	if err := idxBuf.Write(igpu.I64Bytes(idxv)); err != nil {
		idxBuf.Free()
		return nil, true, err
	}
	packedBuf, err := igpu.NewBuffer(uint64(len(packedBytes)))
	if err != nil {
		idxBuf.Free()
		return nil, true, err
	}
	if err := packedBuf.Write(packedBytes); err != nil {
		packedBuf.Free()
		idxBuf.Free()
		return nil, true, err
	}
	// packedBuf 被反向闭包持有；idxBuf 由 finalizer 兜底回收。
	// Record 输入保持原 x（保图边）；内核闭包走 xR 物化副本
	out, err := gotorch.Record("gpu.IndexSelect", []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(k*inner, outShape...)
			if err != nil {
				return nil, err
			}
			if err := igpu.EmbeddingGatherF32(xR.Impl.Dev.Ptr(), idxBuf.Ptr(), out.Impl.Dev.Ptr(), k, inner); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "IndexSelect grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(xR.Impl.Numel, xR.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			// 确定性 scatter-add：CSR 行分组，行内按源索引升序累加（未
			// 出现行保持 memset 0）；atomicAdd 求和序漂移会使 dx 跨 run 不稳。
			if err := igpu.Memset8(dx.Impl.Dev.Ptr(), 0, uint64(xR.Impl.Numel)*4); err != nil {
				return nil, err
			}
			if err := igpu.EmbeddingScatterF32Det(gR.Impl.Dev.Ptr(), packedBuf.Ptr(), dx.Impl.Dev.Ptr(), rowsDet, inner); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}
