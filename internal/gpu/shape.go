package gpu

import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// gen_shape.ptx 的批量 2D 转置内核（transpose_tiled_bN）：
// out[b, c, r] = in[b, r, c]，block (32,8,1)，grid (ceil(cols/32), ceil(rows/32), batch)。

var (
	shapeMod  uintptr
	shapeErr  error
	shapeOnce sync.Once
)

func ensureShapeModule() error {
	shapeOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleShape)
		if err != nil {
			shapeErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			shapeErr = err
			return
		}
		shapeMod = mod
	})
	return shapeErr
}

// Transpose2D 把 batch×rows×cols 的 row-major 缓冲转置为 batch×cols×rows。
// elemSize ∈ {1,2,4,8}（PTX 资产仅提供 b1/b2/b4/b8 变体）。
func Transpose2D(dst, src DevicePtr, batch, rows, cols uint64, elemSize int) error {
	if err := Init(); err != nil {
		return err
	}
	if err := ensureShapeModule(); err != nil {
		return err
	}
	fn, err := GetFunction(shapeMod, fmt.Sprintf("transpose_tiled_b%d", elemSize))
	if err != nil {
		return err
	}
	batchArg := batch
	if batchArg > 65535 {
		batchArg = 65535
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&src), unsafe.Pointer(&dst),
		unsafe.Pointer(&batchArg),
		unsafe.Pointer(&rows), unsafe.Pointer(&cols),
	}
	grid := [3]uint32{uint32((cols + 31) / 32), uint32((rows + 31) / 32), uint32(batchArg)}
	return Launch(fn, grid, [3]uint32{32, 8, 1}, 0, args)
}
