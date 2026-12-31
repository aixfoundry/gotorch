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

// stridedCopyModule 按内核名取 module（gather/scatter 各自懒加载）。
func stridedCopyModule(fnName string) (uintptr, error) {
	if fnName == "strided_gather_f32" {
		if err := ensureStridedGatherModule(); err != nil {
			return 0, err
		}
		return sgMod, nil
	}
	if err := ensureStridedScatterModule(); err != nil {
		return 0, err
	}
	return ssMod, nil
}

var (
	ssMod  uintptr
	ssErr  error
	ssOnce sync.Once
)

func ensureStridedScatterModule() error {
	ssOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleStridedScatter)
		if err != nil {
			ssErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			ssErr = err
			return
		}
		ssMod = mod
	})
	return ssErr
}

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
	return stridedCopy("strided_gather_f32", src, dst, offset, sizes, strides, total)
}

// StridedScatterF32 dst[offset + Σ idx_d·strides[d]] ← src(total 连续)。
// StridedGatherF32 的写入镜像：驻留 Cat 段写入 strided 目标区间。
func StridedScatterF32(dst, src DevicePtr, offset uint64, sizes, strides []int64, total int64) error {
	return stridedCopy("strided_scatter_f32", src, dst, offset, sizes, strides, total)
}

// DFLGatherF32 out[n] = wl[i]·logp[i·R+tl[i]] + wr[i]·logp[i·R+tr[i]]
// （DFL 两桶 gather，索引数组驻留；CaptureGraph 训练链专用）。
func DFLGatherF32(logp, tl, tr, wl, wr, out DevicePtr, n, rBins int) error {
	mod, err := ensureStridedCopyModuleForDFL()
	if err != nil {
		return err
	}
	fn, err := GetFunction(mod, "dfl_gather_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&logp), unsafe.Pointer(&tl), unsafe.Pointer(&tr),
		unsafe.Pointer(&wl), unsafe.Pointer(&wr), unsafe.Pointer(&out),
		unsafe.Pointer(&n), unsafe.Pointer(&rBins),
	}
	return Launch(fn, gridOf(uint64(n)), [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// DFLGatherBwdF32 dlogp[j] = (b==tl)·wl·g + (b==tr)·wr·g（tr==tl+1 无冲突，
// 逐元素写，与 CPU 累加同值）。dlogp 全量覆写（非累加）。
func DFLGatherBwdF32(g, tl, tr, wl, wr, dlogp DevicePtr, n, rBins int) error {
	mod, err := ensureStridedCopyModuleForDFL()
	if err != nil {
		return err
	}
	fn, err := GetFunction(mod, "dfl_gather_bwd_f32")
	if err != nil {
		return err
	}
	total := int64(n) * int64(rBins)
	args := []unsafe.Pointer{
		unsafe.Pointer(&g), unsafe.Pointer(&tl), unsafe.Pointer(&tr),
		unsafe.Pointer(&wl), unsafe.Pointer(&wr), unsafe.Pointer(&dlogp),
		unsafe.Pointer(&total), unsafe.Pointer(&rBins),
	}
	return Launch(fn, gridOf(uint64(total)), [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

func ensureStridedCopyModuleForDFL() (uintptr, error) {
	if err := ensureDFLGatherModule(); err != nil {
		return 0, err
	}
	return dflMod, nil
}

func gridOf(total uint64) [3]uint32 {
	return [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}
}

// ---- 索引 gather/scatter_add（ModuleIndexScatter）----

var (
	idxMod  uintptr
	idxErr  error
	idxOnce sync.Once
)

func ensureIndexScatterModule() error {
	idxOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleIndexScatter)
		if err != nil {
			idxErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			idxErr = err
			return
		}
		idxMod = mod
	})
	return idxErr
}

// IndexGatherF32 out[i] = src[idx[i]]（索引数组驻留 int64；驻留 reorg/
// space-to-depth 前向——单内核 D2D 替代宿主 round-trip）。
func IndexGatherF32(src, out, idx DevicePtr, total int64) error {
	if err := ensureIndexScatterModule(); err != nil {
		return err
	}
	fn, err := GetFunction(idxMod, "index_gather_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&src), unsafe.Pointer(&out), unsafe.Pointer(&idx),
		unsafe.Pointer(&total),
	}
	return Launch(fn, gridOf(uint64(total)), [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// IndexScatterAddF32 dst[idx[i]] += src[i]（原子累加；重叠窗口 unfold
// 反向的重叠累加必需。dst 须预先 Memset 清零——累加语义）。
func IndexScatterAddF32(src, dst, idx DevicePtr, total int64) error {
	if err := ensureIndexScatterModule(); err != nil {
		return err
	}
	fn, err := GetFunction(idxMod, "index_scatter_add_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&idx),
		unsafe.Pointer(&total),
	}
	return Launch(fn, gridOf(uint64(total)), [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

var (
	dflMod  uintptr
	dflErr  error
	dflOnce sync.Once
)

func ensureDFLGatherModule() error {
	dflOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleDFLGather)
		if err != nil {
			dflErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			dflErr = err
			return
		}
		dflMod = mod
	})
	return dflErr
}

// stridedCopy gather/scatter 共用启动器（同一参数布局，内核名区分方向）。
func stridedCopy(fnName string, src, dst DevicePtr, offset uint64, sizes, strides []int64, total int64) error {
	if len(sizes) > 8 || len(strides) > 8 || len(sizes) != len(strides) {
		return fmt.Errorf("gpu: strided copy needs rank ≤ 8 (%d sizes, %d strides)", len(sizes), len(strides))
	}
	mod, err := stridedCopyModule(fnName)
	if err != nil {
		return err
	}
	fn, err := GetFunction(mod, fnName)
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
