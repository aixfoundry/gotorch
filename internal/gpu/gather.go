package gpu

import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// strided gather 内核启动器（ModuleStridedGather）：驻留 strided 视图
// → 连续 f32 的设备侧物化。替代 gpuCloneResident 的宿主 round-trip
//（消 PCIe 往返；CUDA Graph 捕获窗内 D2H 非法，此内核使物化可图）。

var (
	sgMod  uintptr
	sgErr  error
	sgOnce sync.Once
)

func ensureStridedGatherModule() error {
	sgOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleStridedGather)
		if err != nil {
			sgErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			sgErr = err
			return
		}
		sgMod = mod
	})
	return sgErr
}

// StridedGatherF32 dst(total 连续) ← src[offset + Σ idx_d·strides[d]]。
// sizes/strides 长度 = rank ≤ 8（不足补 1/0，内核按 rank 截断）。
func StridedGatherF32(src, dst DevicePtr, offset uint64, sizes, strides []int64, total int64) error {
	if len(sizes) > 8 || len(strides) > 8 || len(sizes) != len(strides) {
		return fmt.Errorf("gpu: strided gather needs rank ≤ 8 (%d sizes, %d strides)", len(sizes), len(strides))
	}
	if err := ensureStridedGatherModule(); err != nil {
		return err
	}
	fn, err := GetFunction(sgMod, "strided_gather_f32")
	if err != nil {
		return err
	}
	var s, st [8]int64
	copy(s[:], sizes)
	copy(st[:], strides)
	rank := int32(len(sizes))
	args := []unsafe.Pointer{
		unsafe.Pointer(&src), unsafe.Pointer(&dst),
		unsafe.Pointer(&offset), unsafe.Pointer(&rank), unsafe.Pointer(&total),
		unsafe.Pointer(&s[0]), unsafe.Pointer(&s[1]), unsafe.Pointer(&s[2]), unsafe.Pointer(&s[3]),
		unsafe.Pointer(&s[4]), unsafe.Pointer(&s[5]), unsafe.Pointer(&s[6]), unsafe.Pointer(&s[7]),
		unsafe.Pointer(&st[0]), unsafe.Pointer(&st[1]), unsafe.Pointer(&st[2]), unsafe.Pointer(&st[3]),
		unsafe.Pointer(&st[4]), unsafe.Pointer(&st[5]), unsafe.Pointer(&st[6]), unsafe.Pointer(&st[7]),
	}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}
