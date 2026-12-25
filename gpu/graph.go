package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// CUDA Graph 推理图捕获（张量层）：把驻留前向子图录成执行图，逐 iter
// 单次 launch 回放，消除逐算子 launch 开销。范围 = 纯前向驻留子图
//（eval、输入驻留定形、输出驻留）；解码/宿主后处理在图外照旧。
//
// 用法：
//
//	exec, y, err := gpu.CaptureGraph(x, func(x) (…) { return m.ForwardRaw(x) })
//	…  // 失败：err 非 nil，调用方回退逐算子路径
//	y, err := exec.Replay(x2)   // y 复用捕获时缓冲（原地更新）
//	defer exec.Free()
//
// 失败安全：任何捕获失败（不支持的同步 op/arena 耗尽/cublas 故障）→
// 显式错误，不静默回退；回退决策由调用方钉住。

// arenaSlack 捕获 arena 余量（测量值 + 1 MiB，防对齐取整边缘误差）。
const arenaSlack = 1 << 20

// GraphExec 一张已捕获的驻留前向子图。
type GraphExec struct {
	g       *igpu.GraphExec
	in      *igpu.Buffer // 捕获时输入张量的显存缓冲（回放同指针更新）
	inBytes uint64
	inShape []int
	out     *gotorch.Tensor[float32] // 捕获时输出（arena 常驻，回放原地刷新）
}

// CaptureGraph 捕获 forward(x)。流程：暖机前向（MeasureAlloc 计容，
// 同时消化 cublas workspace/模块懒加载）→ 建 arena → 流捕获录制第二遍
// → 实例化。返回 exec 与捕获态输出 y——捕获窗只录制不执行（CUDA
// 语义），y 须在首次 Replay 后读取。forward 失败或输出非驻留 →
// 显式错误，调用方回退逐算子。
func CaptureGraph(x *gotorch.Tensor[float32], forward func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)) (*GraphExec, *gotorch.Tensor[float32], error) {
	if err := igpu.Init(); err != nil {
		return nil, nil, err
	}
	if x == nil || x.Impl.Dev == nil || !x.Impl.Contig || x.Impl.Offset != 0 {
		return nil, nil, fmt.Errorf("%w: graph input must be contiguous device-resident f32", ErrUnsupported)
	}
	// 暖机 + 测量：真实前向跑一遍并累计分配字节（arena 容量依据）。
	// 先清空宿主常量暂存缓存——测量遍重新上传，图间互不悬挂。
	stageCacheReset()
	var y *gotorch.Tensor[float32]
	measured, err := igpu.MeasureAlloc(func() error {
		var e error
		y, e = forward(x)
		return e
	})
	if err != nil {
		return nil, nil, fmt.Errorf("graph warmup: %w", err)
	}
	if y == nil || y.Impl.Dev == nil {
		return nil, nil, fmt.Errorf("%w: graph forward output must be device-resident", ErrUnsupported)
	}
	if err := igpu.Sync(); err != nil {
		return nil, nil, err
	}
	// 捕获：第二遍前向录成图（指针稳定靠 arena）。
	var out *gotorch.Tensor[float32]
	ge, err := igpu.Capture(measured+arenaSlack, func() error {
		var e error
		out, e = forward(x)
		return e
	})
	if err != nil {
		return nil, nil, err
	}
	if out == nil || out.Impl.Dev == nil {
		e := ge.Free()
		return nil, nil, fmt.Errorf("%w: graph capture output not resident (free: %v)", ErrUnsupported, e)
	}
	return &GraphExec{g: ge, in: x.Impl.Dev, inBytes: uint64(x.Impl.Numel) * 4, inShape: append([]int(nil), x.Shape()...), out: out}, out, nil
}

// Replay 更新输入缓冲（同指针）并回放一次图，返回输出张量。输出为
// 捕获时的 arena 常驻张量，每次回放原地刷新——跨 iter 持有旧输出会
// 被覆盖（CUDA Graph 语义）。input 允许驻留（D2D）或连续宿主（H2DAsync）。
func (e *GraphExec) Replay(input *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if input == nil {
		return nil, fmt.Errorf("%w: replay input nil", ErrUnsupported)
	}
	if uint64(input.Impl.Numel)*4 != e.inBytes {
		return nil, fmt.Errorf("%w: replay input numel %d ≠ captured %d", ErrUnsupported, input.Impl.Numel, e.inBytes/4)
	}
	if input.Impl.Dev != nil {
		if !input.Impl.Contig {
			return nil, fmt.Errorf("%w: replay resident input must be contiguous", ErrUnsupported)
		}
		src := input.Impl.Dev.Ptr() + igpu.DevicePtr(input.Impl.Offset*4)
		if err := e.g.D2DAsync(e.in.Ptr(), src, e.inBytes); err != nil {
			return nil, err
		}
	} else {
		if !input.Impl.Contig || input.Impl.Offset != 0 {
			return nil, fmt.Errorf("%w: replay host input must be contiguous", ErrUnsupported)
		}
		if err := e.g.H2DAsync(e.in.Ptr(), igpu.F32Bytes(input.Impl.Data[input.Impl.Offset:input.Impl.Offset+input.Impl.Numel])); err != nil {
			return nil, err
		}
	}
	if err := e.g.Launch(); err != nil {
		return nil, err
	}
	return e.out, nil
}

// Free 销毁图、捕获流与 arena；此后 Replay 与捕获态输出失效。
func (e *GraphExec) Free() error {
	if e == nil || e.g == nil {
		return nil
	}
	err := e.g.Free()
	e.g = nil
	return err
}
