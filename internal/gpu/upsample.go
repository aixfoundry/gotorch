package gpu

import (
	"sync"
	"unsafe"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// nearest 2D 上采样内核启动器（ModuleUpsampleNearest）：驻留前向的
// 设备侧路径，替代 D2H→宿主→H2D round-trip（消 PCIe 往返 + 可图）。

var (
	upMod  uintptr
	upErr  error
	upOnce sync.Once
)

func ensureUpsampleModule() error {
	upOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleUpsampleNearest)
		if err != nil {
			upErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			upErr = err
			return
		}
		upMod = mod
	})
	return upErr
}

// UpsampleNearest2DF32 x(N,C,ih,iw 连续) → out(N,C,oh,ow)。
// src = floor(dst·in/out)，整数运算与宿主 nearestMaps 逐位一致。
func UpsampleNearest2DF32(x, out DevicePtr, n, c, ih, iw, oh, ow int32) error {
	if err := ensureUpsampleModule(); err != nil {
		return err
	}
	fn, err := GetFunction(upMod, "upsample_nearest2d_f32")
	if err != nil {
		return err
	}
	total := int64(n) * int64(c) * int64(oh) * int64(ow)
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&out),
		unsafe.Pointer(&n), unsafe.Pointer(&c),
		unsafe.Pointer(&ih), unsafe.Pointer(&iw),
		unsafe.Pointer(&oh), unsafe.Pointer(&ow),
	}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// UpsampleNearest2DBackwardF32 确定性反向（gather 形）：dx(N,C,ih,iw) 全量
// 覆写，每源元素按升序累加映射到它的 g(N,C,oh,ow) 梯度——与宿主
// nearestBackwardHost 的 out 升序 scatter-add 同序（可位级一致）。
func UpsampleNearest2DBackwardF32(g, dx DevicePtr, n, c, ih, iw, oh, ow int32) error {
	if err := ensureUpsampleModule(); err != nil {
		return err
	}
	fn, err := GetFunction(upMod, "upsample_nearest2d_backward_f32")
	if err != nil {
		return err
	}
	total := int64(n) * int64(c) * int64(ih) * int64(iw)
	args := []unsafe.Pointer{
		unsafe.Pointer(&g), unsafe.Pointer(&dx),
		unsafe.Pointer(&n), unsafe.Pointer(&c),
		unsafe.Pointer(&ih), unsafe.Pointer(&iw),
		unsafe.Pointer(&oh), unsafe.Pointer(&ow),
	}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}
