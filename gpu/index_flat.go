package gpu

// IndexSelectFlat 驻留索引行聚集（CUDA Graph 训练链专用）：x [rows,inner]
// f32 驻留 + 预打包索引两缓冲（linear idx 上传 + 反向确定性 CSR，均在
// 窗外由宿主 blob 构建上传）。语义同 gotorch.IndexSelect(dim=0)——前向
// gather、反向行内按源索引升序 scatter-add（跨 run 稳定）——但索引指针
// 由调用方持有（逐 iter 覆盖，捕获窗内零 H2D）。
//
// 与 index_gpu.go dispatchIndexSelect 的差别：后者每调用从宿主索引数据
// 现场打包上传（Data() 依赖），无法吃驻留索引张量；本路径把"打包+上传"
// 移到 UpdateTargets 宿主段，捕获窗内只剩纯内核。

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// IndexIdx 上传一组行索引的图稳定缓冲对（UpdateTargets 时重建覆盖；
// 调用方持有结构，捕获窗内只读指针）。
type IndexIdx struct {
	idx     *igpu.Buffer // [k] int64 线性索引（前向 gather）
	packed  *igpu.Buffer // 反向确定性 CSR（ScatterRowsDetPack 布局）
	rowsDet int
	k       int
}

// PackIndexIdx 构建上传线性索引与确定性反向 CSR。
func PackIndexIdx(idxv []int64) (*IndexIdx, error) {
	packedBytes, rowsDet := igpu.ScatterRowsDetPack(idxv)
	idxBuf, err := igpu.NewBuffer(uint64(len(idxv)) * 8)
	if err != nil {
		return nil, err
	}
	if err := idxBuf.Write(igpu.I64Bytes(idxv)); err != nil {
		idxBuf.Free()
		return nil, err
	}
	// CSR 字节数随索引内容浮动（出现行数不同）：容量上浮一倍对冲——
	// Update 时同 k 但行分布不同可增长，超界即拒绝（红线上移到容量）。
	packedBuf, err := igpu.NewBuffer(uint64(len(packedBytes)) * 2)
	if err != nil {
		idxBuf.Free()
		return nil, err
	}
	if err := packedBuf.Write(packedBytes); err != nil {
		packedBuf.Free()
		idxBuf.Free()
		return nil, err
	}
	return &IndexIdx{idx: idxBuf, packed: packedBuf, rowsDet: rowsDet, k: len(idxv)}, nil
}

// Update 用新索引覆盖缓冲（容量不变契约：k 与 Pack 时一致）。
func (ii *IndexIdx) Update(idxv []int64) error {
	if len(idxv) != ii.k {
		return fmt.Errorf("%w: IndexIdx update numel %d ≠ packed %d", ErrUnsupported, len(idxv), ii.k)
	}
	if err := ii.idx.Write(igpu.I64Bytes(idxv)); err != nil {
		return err
	}
	packedBytes, rowsDet := igpu.ScatterRowsDetPack(idxv)
	if uint64(len(packedBytes)) > ii.packed.Bytes() {
		return fmt.Errorf("%w: IndexIdx CSR %d bytes overflows %d", ErrUnsupported, len(packedBytes), ii.packed.Bytes())
	}
	if err := ii.packed.Write(packedBytes); err != nil {
		return err
	}
	ii.rowsDet = rowsDet
	return nil
}

// Free 释放两缓冲。
func (ii *IndexIdx) Free() {
	if ii == nil {
		return
	}
	if ii.idx != nil {
		ii.idx.Free()
		ii.idx = nil
	}
	if ii.packed != nil {
		ii.packed.Free()
		ii.packed = nil
	}
}

// IndexSelectFlat 见包注释。x [rows,inner] 连续驻留；out [k,inner] 驻留。
// autograd 边挂在 x 上（索引不可微）。
func IndexSelectFlat(x *gotorch.Tensor[float32], ii *IndexIdx) (*gotorch.Tensor[float32], error) {
	if x == nil || x.Impl.Dev == nil || !x.Impl.Contig || len(x.Impl.Sizes) == 0 {
		return nil, fmt.Errorf("%w: IndexSelectFlat x must be contiguous resident", ErrUnsupported)
	}
	if ii == nil || ii.idx == nil || ii.packed == nil {
		return nil, fmt.Errorf("%w: IndexSelectFlat idx not packed", ErrUnsupported)
	}
	rows := x.Impl.Sizes[0]
	inner := x.Impl.Numel / rows
	k := ii.k
	outShape := append([]int{k}, x.Impl.Sizes[1:]...)
	out, err := gotorch.Record("gpu.IndexSelectFlat", []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			o, err := newResident(k*inner, outShape...)
			if err != nil {
				return nil, err
			}
			if err := igpu.EmbeddingGatherF32(x.Impl.Dev.Ptr(), ii.idx.Ptr(), o.Impl.Dev.Ptr(), k, inner); err != nil {
				return nil, err
			}
			return o, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "IndexSelectFlat grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(x.Impl.Numel, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			// 确定性 scatter-add：行内按源索引升序累加（同 CPU 序）。
			if err := igpu.Memset8(dx.Impl.Dev.Ptr(), 0, uint64(x.Impl.Numel)*4); err != nil {
				return nil, err
			}
			if err := igpu.EmbeddingScatterF32Det(gR.Impl.Dev.Ptr(), ii.packed.Ptr(), dx.Impl.Dev.Ptr(), ii.rowsDet, inner); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// BinWeights 是 DFL 两桶驻留索引/权重（PCap 稳定缓冲，UpdateTargets
// 窗外覆盖；capture 窗内只读指针）。
type BinWeights struct {
	TL, TR *IndexIdx                // 线性索引缓冲（int64 [N]）
	WL, WR *gotorch.Tensor[float32] // [N] f32 权重
}

// DFLGather DFL 两桶 gather：logp [N,R] 连续驻留，out [N]（驻留）=
// wl[i]·logp[i·R+tl[i]] + wr[i]·logp[i·R+tr[i]]。autograd 边挂 logp；
// 反向 dlogp[j] = (b==tl)·wl·g + (b==tr)·wr·g（tr==tl+1 无地址冲突，
// 逐元素覆写；与 CPU 逐 i 累加同值）。
func DFLGather(logp *gotorch.Tensor[float32], bw *BinWeights, rBins int) (*gotorch.Tensor[float32], error) {
	if logp == nil || logp.Impl.Dev == nil || !logp.Impl.Contig {
		return nil, fmt.Errorf("%w: DFLGather logp must be contiguous resident", ErrUnsupported)
	}
	if bw == nil || bw.TL == nil || bw.TL.idx == nil || bw.WL == nil || bw.WL.Impl.Dev == nil {
		return nil, fmt.Errorf("%w: DFLGather bin weights must be resident", ErrUnsupported)
	}
	n := bw.TL.k
	tl, tr := bw.TL.idx.Ptr(), bw.TR.idx.Ptr()
	wl, wr := bw.WL.Impl.Dev.Ptr(), bw.WR.Impl.Dev.Ptr()
	return gotorch.Record("gpu.DFLGather", []*gotorch.Tensor[float32]{logp},
		func() (*gotorch.Tensor[float32], error) {
			o, err := newResident(n)
			if err != nil {
				return nil, err
			}
			if err := igpu.DFLGatherF32(logp.Impl.Dev.Ptr(), tl, tr, wl, wr, o.Impl.Dev.Ptr(), n, rBins); err != nil {
				return nil, err
			}
			return o, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "DFLGather grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(logp.Impl.Numel)
			if err != nil {
				return nil, err
			}
			if err := igpu.DFLGatherBwdF32(gR.Impl.Dev.Ptr(), tl, tr, wl, wr, dx.Impl.Dev.Ptr(), n, rBins); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
}
