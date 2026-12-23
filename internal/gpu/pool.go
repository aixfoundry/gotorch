package gpu

import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// pool 路径：前向 reduce_window_2d_nchw_f32（sum/max，PostScale 做 avg），
// 反向自有 scatter（pool_input_grad.cu，MIT，离线 nvcc 编译）。
// v1：NCHW f32、win dilation=1。

// PoolReduceWindow2DNCHWSpec 镜像 struct ReduceWindow2DNCHWSpec（64B，8 字节对齐）。
type PoolReduceWindow2DNCHWSpec struct {
	BatchC    uint32
	InH       uint32
	InW       uint32
	OutH      uint32
	OutW      uint32
	WinH      uint32
	WinW      uint32
	StrideH   uint32
	StrideW   uint32
	PadH      int32
	PadW      int32
	WinDilH   uint32
	WinDilW   uint32
	Op        uint32
	PostScale float64
}

// pool 算子编码（与 conv 减窗一致：sum0/prod1/max2/min3）。
const (
	PoolOpSum uint32 = 0
	PoolOpMax uint32 = 2
)

func init() {
	if unsafe.Sizeof(PoolReduceWindow2DNCHWSpec{}) != 64 {
		panic(fmt.Sprintf("gpu: PoolReduceWindow2DNCHWSpec layout mismatch: got %d, want 64", unsafe.Sizeof(PoolReduceWindow2DNCHWSpec{})))
	}
}

// PoolReduceWindow2DNCHWF32 前向减窗（in/out 均 (batchC, inH, inW) 平面集）。
func PoolReduceWindow2DNCHWF32(in, out DevicePtr, batchC, inH, inW, outH, outW, kh, kw, sh, sw, ph, pw int, op uint32, postScale float64) error {
	if err := ensureConvModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convMod, "reduce_window_2d_nchw_f32")
	if err != nil {
		return err
	}
	spec := PoolReduceWindow2DNCHWSpec{
		BatchC: uint32(batchC), InH: uint32(inH), InW: uint32(inW),
		OutH: uint32(outH), OutW: uint32(outW), WinH: uint32(kh), WinW: uint32(kw),
		StrideH: uint32(sh), StrideW: uint32(sw), PadH: int32(ph), PadW: int32(pw),
		WinDilH: 1, WinDilW: 1, Op: op, PostScale: postScale,
	}
	total := uint64(batchC * outH * outW)
	args := []unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&out), unsafe.Pointer(&total), unsafe.Pointer(&spec)}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

var (
	poolGradMod  uintptr
	poolGradErr  error
	poolGradOnce sync.Once
)

func ensurePoolGradModule() error {
	poolGradOnce.Do(func() {
		image, err := ptx.Get(ptx.ModulePoolGrad)
		if err != nil {
			poolGradErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			poolGradErr = err
			return
		}
		poolGradMod = mod
	})
	return poolGradErr
}

// PoolInputGradF32 反向 scatter（atomicAdd）：dx 须预清零。
// ismax 时 in 为前向输入（定位首个最大）；avg 时 in 忽略。
func PoolInputGradF32(g, in, dx DevicePtr, b, c, oh, ow, ih, iw, kh, kw, sh, sw, ph, pw int, ismax, countIncludePad bool) error {
	if err := ensurePoolGradModule(); err != nil {
		return err
	}
	fn, err := GetFunction(poolGradMod, "pool_input_grad_f32")
	if err != nil {
		return err
	}
	ismaxI, cipI := 0, 0
	if ismax {
		ismaxI = 1
	}
	if countIncludePad {
		cipI = 1
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&g), unsafe.Pointer(&in), unsafe.Pointer(&dx),
		unsafe.Pointer(&b), unsafe.Pointer(&c),
		unsafe.Pointer(&oh), unsafe.Pointer(&ow),
		unsafe.Pointer(&ih), unsafe.Pointer(&iw),
		unsafe.Pointer(&kh), unsafe.Pointer(&kw),
		unsafe.Pointer(&sh), unsafe.Pointer(&sw),
		unsafe.Pointer(&ph), unsafe.Pointer(&pw),
		unsafe.Pointer(&ismaxI), unsafe.Pointer(&cipI),
	}
	total := uint64(b * c * oh * ow)
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}
