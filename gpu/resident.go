package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
	"github.com/aixfoundry/gotorch/nn"
)

// 设备驻留边界：TensorImpl.Dev 持有显存 buffer，Data 为空。本文件是
// H2D/D2H 的唯一通道；GPU autograd 算子（autograd_ops.go）的输入输出
// 均须驻留。v1 仅 f32 连续张量。

// Resident 返回 x 的设备驻留副本（H2D）。x 须为连续 f32 且不参与梯度图
// （数据/常量入模用；参数走 NewLeafParam）。
func Resident(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if x.Impl.Dev != nil {
		return x, nil
	}
	if !x.Impl.Contig {
		// strided 张量显式物化为连续驻留（数值等价重排；拒绝会漏进
		// CPU 内核，物化不改变语义）
		c := x.CloneImpl()
		return Resident(&gotorch.Tensor[float32]{Impl: c})
	}
	if x.Impl.RequiresGrad || x.Impl.GradFn != nil {
		return nil, fmt.Errorf("%w: Resident of grad-tracked tensor (use NewLeafParam)", ErrUnsupported)
	}
	src := x.Impl.Data[x.Impl.Offset : x.Impl.Offset+x.Impl.Numel]
	out := &gotorch.TensorImpl[float32]{}
	// 尺寸复制自合法张量，不会失败。
	_ = out.SetSizesAndStrides(x.Impl.Sizes, nil)
	b, err := igpu.NewBuffer(uint64(len(src)) * 4)
	if err != nil {
		return nil, err
	}
	if err := b.Write(igpu.F32Bytes(src)); err != nil {
		b.Free()
		return nil, err
	}
	out.Dev = b
	if residentTraceOn() {
		fmt.Fprintf(gotorch.DebugSink(), "TRACE resident [%.0f MiB] H2D shape=%v\n",
			float64(len(src)*4)/(1<<20), x.Impl.Sizes)
	}
	return &gotorch.Tensor[float32]{Impl: out}, nil
}

// residentTraceOn AreaAlloc 守卫（驻留/回迁行走 AreaAlloc 域——同一
// 显存生命周期视角）。
func residentTraceOn() bool { return gotorch.TraceOnPkg(gotorch.AreaAlloc) }

// Fetch 把驻留张量拷回宿主（D2H），返回宿主张量；原张量不变。
func Fetch(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if x.Impl.Dev == nil {
		return x, nil
	}
	if !x.Impl.Contig {
		return fetchStrided(x)
	}
	out := make([]float32, x.Impl.Numel)
	if err := igpu.D2H(igpu.F32Bytes(out), igpu.DevicePtr(uint64(x.Impl.Dev.Ptr())+uint64(x.Impl.Offset*4))); err != nil {
		return nil, err
	}
	if residentTraceOn() {
		fmt.Fprintf(gotorch.DebugSink(), "TRACE resident [%.0f MiB] D2H shape=%v\n",
			float64(x.Impl.Numel*4)/(1<<20), x.Impl.Sizes)
	}
	return gotorch.New(out, x.Impl.Sizes...)
}

// ResidentI64 uploads int64 data (gather indices etc.) as a contiguous
// resident tensor. Device buffers carry no dtype — the logical int64 view
// rides on the same bytes the i64 consumers read.
func ResidentI64(data []int64, shape []int) (*gotorch.Tensor[int64], error) {
	b, err := igpu.NewBuffer(uint64(len(data)) * 8)
	if err != nil {
		return nil, err
	}
	if err := b.Write(igpu.I64Bytes(data)); err != nil {
		b.Free()
		return nil, err
	}
	impl := &gotorch.TensorImpl[int64]{Dev: b}
	// 尺寸复制自合法张量，不会失败。
	_ = impl.SetSizesAndStrides(shape, nil)
	return &gotorch.Tensor[int64]{Impl: impl}, nil
}

// WriteF32 overwrites a resident f32 buffer in place (same pointer —
// CUDA Graph target-buffer update, capture window 外调用).
func WriteF32(x *gotorch.Tensor[float32], data []float32) error {
	if x.Impl.Dev == nil {
		return fmt.Errorf("%w: WriteF32 target must be device-resident", ErrUnsupported)
	}
	if x.Impl.Offset != 0 || len(data) != x.Impl.Numel {
		return fmt.Errorf("%w: WriteF32 numel %d ≠ buffer %d (offset %d)", ErrUnsupported, len(data), x.Impl.Numel, x.Impl.Offset)
	}
	return x.Impl.Dev.Write(igpu.F32Bytes(data))
}

// WriteI64 overwrites a resident int64 buffer in place (same pointer —
// CUDA Graph target-buffer update, capture window 外调用).
func WriteI64(x *gotorch.Tensor[int64], data []int64) error {
	if x.Impl.Dev == nil {
		return fmt.Errorf("%w: WriteI64 target must be device-resident", ErrUnsupported)
	}
	if len(data) != x.Impl.Numel {
		return fmt.Errorf("%w: WriteI64 numel %d ≠ buffer %d", ErrUnsupported, len(data), x.Impl.Numel)
	}
	return x.Impl.Dev.Write(igpu.I64Bytes(data))
}

// NewLeafParam 创建驻留叶子参数（RequiresGrad）：设备训练循环的权重入口。
// 调用方持有返回张量；SGDStep 按 (Dev, Grad.Dev) 原地更新。
func NewLeafParam(data []float32, shape ...int) (*gotorch.Tensor[float32], error) {
	t, err := gotorch.New(data, shape...)
	if err != nil {
		return nil, err
	}
	r, err := Resident(t)
	if err != nil {
		return nil, err
	}
	if err := r.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	return r, nil
}

// resident 检查张量已驻留（GPU autograd 算子的前置守卫）。
func resident(x *gotorch.Tensor[float32], what string) error {
	if x == nil || x.Impl.Dev == nil {
		return fmt.Errorf("%w: %s must be device-resident", ErrUnsupported, what)
	}
	return nil
}

// ToDevice 把模块全部参数就地转为设备驻留（H2D，含子模块）。须在训练
// 循环前调用；此后经 root 算子钩子透明走 GPU。参数一旦驻留其宿主数据
// 即失效（Data 置空），权重读取走 Fetch。
func ToDevice(m *nn.Module[float32]) error {
	if err := igpu.Init(); err != nil {
		return err
	}
	for name, p := range m.Parameters() {
		if p.Impl.Dev != nil {
			continue
		}
		if !p.Impl.Contig {
			return fmt.Errorf("%w: ToDevice %s: not contiguous", ErrUnsupported, name)
		}
		src := p.Impl.Data[p.Impl.Offset : p.Impl.Offset+p.Impl.Numel]
		b, err := igpu.NewBuffer(uint64(p.Impl.Numel) * 4)
		if err != nil {
			return err
		}
		if err := b.Write(igpu.F32Bytes(src)); err != nil {
			b.Free()
			return err
		}
		p.Impl.Dev = b
		p.Impl.Data = nil
	}
	return nil
}

// SwapParamsResident replaces every parameter and buffer of m with a
// device-resident copy (inference residency: parameters carry no gradient
// on the device — gradients on host leaves are not supported by the
// dispatch anyway). Call before running a resident-input forward.
func SwapParamsResident(m *nn.Module[float32]) error {
	return m.SwapParams(func(name string, t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		if t == nil || t.Impl.Dev != nil {
			return t, nil
		}
		if t.Impl.RequiresGrad {
			if err := t.SetRequiresGrad(false); err != nil {
				return nil, err
			}
		}
		return Resident(t)
	})
}

// ToHost moves every resident parameter and buffer of m back to host
// (torch model.to('cpu') 的对称物：SwapParamsResident/ToDevice 之后恢复
// 宿主前向；返回的宿主张量不带 requires_grad——驻留装换时已摘除，原始
// grad 状态不保留，训练续跑请重新 SetRequiresGrad)。
func ToHost(m *nn.Module[float32]) error {
	return m.SwapParams(func(name string, t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		if t == nil || t.Impl.Dev == nil {
			return t, nil
		}
		return Fetch(t)
	})
}

// fetchStrided D2H's a strided device tensor into its logical host layout:
// one D2H per contiguous innermost run (stride 1), scalar D2H otherwise.
// Runs are rare — softpermute outputs keep stride 1 on the inner dim.
// debugFetch AreaFetch 开关（原 GOTORCH_FETCHDEBUG，走 SetTrace）。
func debugFetch() bool { return gotorch.TraceOnPkg(gotorch.AreaFetch) }

func fetchStrided(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	st, sz := x.Impl.Strides, x.Impl.Sizes
	r := len(st)
	out := make([]float32, x.Impl.Numel)
	run := 1
	last := r
	for k := r - 1; k >= 0 && st[k] == 1; k-- {
		run *= sz[k]
		last = k
	}
	// 最内维 stride≠1（如 transpose 视图）：逐 run 行走会退化为只取首
	// 元素（dd<last 恒真短路）——设备侧 gather 物化后整块 D2H。
	if last == r {
		return Fetch(&gotorch.Tensor[float32]{Impl: x.CloneImpl()})
	}
	// sibling host stride for dim dd: one index step in dim dd advances
	// lin by the compact stride of dim dd = run·product(sizes[dd+1..last-1])
	sib := func(dd int) int {
		p := run
		for k := dd + 1; k < last; k++ {
			p *= sz[k]
		}
		return p
	}
	var walk func(dd, off, lin int) error
	walk = func(dd, off, lin int) error {
		if dd < 0 {
			if debugFetch() {
				fmt.Fprintf(gotorch.DebugSink(), "TRACE fetch-run run=%d lin=%d off=%d ptr=%d\n",
					run, lin, off, uint64(x.Impl.Offset*4)+uint64(off)*4)
			}
			return igpu.D2H(igpu.F32Bytes(out[lin:lin+run]),
				igpu.DevicePtr(uint64(x.Impl.Dev.Ptr())+uint64(x.Impl.Offset*4)+uint64(off)*4))
		}
		for i := range sz[dd] {
			if err := walk(dd-1, off+i*st[dd], lin+i*sib(dd)); err != nil {
				return err
			}
		}
		return nil
	}
	if err := walk(last-1, 0, 0); err != nil {
		return nil, err
	}
	return gotorch.New(out, sz...)
}
