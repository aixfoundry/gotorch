package gpu

import (
	"slices"
	"sync"
	"unsafe"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// Embedding 内核启动器：gather 前向与 scatter-add 反向（ModuleEmbedding）。

var (
	embedMod  uintptr
	embedErr  error
	embedOnce sync.Once
)

func ensureEmbeddingModule() error {
	embedOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleEmbedding)
		if err != nil {
			embedErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			embedErr = err
			return
		}
		embedMod = mod
	})
	return embedErr
}

// EmbeddingGatherF32 out(num,dim) ← w(V,dim)[idx[num]]。
func EmbeddingGatherF32(w, idx, out DevicePtr, num, dim int) error {
	if err := ensureEmbeddingModule(); err != nil {
		return err
	}
	fn, err := GetFunction(embedMod, "embedding_gather_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&w), unsafe.Pointer(&idx), unsafe.Pointer(&out),
		unsafe.Pointer(&num), unsafe.Pointer(&dim),
	}
	total := uint64(num * dim)
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// EmbeddingScatterF32 dw(V,dim) += g(num,dim)[idx]（atomicAdd，dw 预清零）。
func EmbeddingScatterF32(g, idx, dw DevicePtr, num, dim int) error {
	if err := ensureEmbeddingModule(); err != nil {
		return err
	}
	fn, err := GetFunction(embedMod, "embedding_scatter_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&g), unsafe.Pointer(&idx), unsafe.Pointer(&dw),
		unsafe.Pointer(&num), unsafe.Pointer(&dim),
	}
	total := uint64(num * dim)
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// ScatterRowsDetPack 宿主 CSR 分组：idx（遍历序即累加序）按目标行分组，
// 行升序输出 packed = [rows(R) | offs(R+1) | list(num)]（int32 字节），
// 返回 R（出现行数）。offs[r], offs[r+1] 为行 r 在 list 中的段界（源
// 索引升序），list[j] 为源索引。
func ScatterRowsDetPack(idx []int64) ([]byte, int) {
	occ := make(map[int32][]int32, len(idx))
	for i, v := range idx {
		occ[int32(v)] = append(occ[int32(v)], int32(i))
	}
	rows := make([]int32, 0, len(occ))
	for r := range occ {
		rows = append(rows, r)
	}
	slices.Sort(rows)
	offs := make([]int32, len(rows)+1)
	list := make([]int32, 0, len(idx))
	for j, r := range rows {
		offs[j+1] = offs[j] + int32(len(occ[r]))
		list = append(list, occ[r]...)
	}
	packed := make([]int32, 0, 2*len(rows)+1+len(idx))
	packed = append(packed, rows...)
	packed = append(packed, offs...)
	packed = append(packed, list...)
	return I32Bytes(packed), len(rows)
}

// EmbeddingScatterF32Det 确定性反向：dw[V][dim] 行内按源索引升序累加
// g(i,dim)（与 CPU 同序可位级一致；跨 run 稳定）。packed 由
// ScatterRowsDetPack 构建；dw 预清零（未出现行保 0）。
func EmbeddingScatterF32Det(g, packed, dw DevicePtr, rows, dim int) error {
	if err := ensureEmbeddingModule(); err != nil {
		return err
	}
	fn, err := GetFunction(embedMod, "scatter_rows_det_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&g), unsafe.Pointer(&packed), unsafe.Pointer(&dw),
		unsafe.Pointer(&rows), unsafe.Pointer(&dim),
	}
	return Launch(fn, [3]uint32{uint32(rows), 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}
