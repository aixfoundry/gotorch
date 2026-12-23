package gpu

import (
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
