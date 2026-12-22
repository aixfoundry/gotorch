package gpu

import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// ElemVM→Reduce 融合内核（gen_elem_vm_reduce.ptx）的 ABI 镜像。
// 无 argmax/argmin（PTX 资产不支持），此类归约走 CPU 兜底。

// 归约 op 编码（elem_vm_reduce.cu enum ReduceOp）。
const (
	ReduceSum    uint32 = 0
	ReduceProd   uint32 = 1
	ReduceMax    uint32 = 2
	ReduceMin    uint32 = 3
	ReduceBitAnd uint32 = 4
	ReduceBitOr  uint32 = 5
	ReduceBitXor uint32 = 6
	ReduceLogAnd uint32 = 7
	ReduceLogOr  uint32 = 8
	ReduceLogXor uint32 = 9
)

const reduceMaxRank = 16 // MAX_BCAST_RANK

// ReduceSpec 镜像 struct ReduceSpec（528 字节，按值传参）。
// out_in_strides[r] = 输出元素 r 对应的输入偏移（按输入布局）；
// red_in_strides[r] = 归约轴内第 r 个元素的输入步长。
type ReduceSpec struct {
	OutDims      [reduceMaxRank]uint64
	OutInStrides [reduceMaxRank]uint64
	RedDims      [reduceMaxRank]uint64
	RedInStrides [reduceMaxRank]uint64
	RedSize      uint64
	OutRank      uint32
	RedRank      uint32
}

// reduce 变体的 block 配置（与 .cu 定义一致）。
const (
	reduceSmallMaxSize = 4  // small：每线程一输出，red_size <= 4
	reduceWarpMaxSize  = 32 // warp：每 warp 一输出，red_size <= 32 且 out_size >= 8
	reduceWarpOutPer   = 8  // 每 block 8 个 warp → 8 个输出
	reduceBlockDim     = 256
)

// LaunchElemVMReduce 对 prog 输出寄存器 retReg 做归约，写入 outPtr。
// outSize 为输出元素数；spec 描述输出/归约两层的维度与步长。
func LaunchElemVMReduce(prog *Program, ptrs *Ptrs, outPtr DevicePtr, outSize uint64,
	op uint32, retReg uint8, spec *ReduceSpec) error {
	if err := Init(); err != nil {
		return err
	}
	if err := ensureElemVMReduceModule(); err != nil {
		return err
	}
	variant := "block"
	blockDim := uint32(reduceBlockDim)
	grid := uint32((outSize + uint64(blockDim) - 1) / uint64(blockDim))
	switch {
	case spec.RedSize <= reduceSmallMaxSize:
		variant = "small"
	case spec.RedSize <= reduceWarpMaxSize && outSize >= 8:
		variant = "warp"
		blockDim = reduceBlockDim
		grid = uint32((outSize + reduceWarpOutPer - 1) / reduceWarpOutPer)
	}
	fn, err := GetFunction(elemVMReduceMod, "fused_elem_vm_reduce_"+variant+"_"+domainSuffix(prog.Domain))
	if err != nil {
		return err
	}
	redMeta := uint32(retReg) | uint32(prog.OutDTypes[0])<<8
	args := []unsafe.Pointer{
		unsafe.Pointer(prog), unsafe.Pointer(ptrs),
		unsafe.Pointer(&outPtr), unsafe.Pointer(&outSize),
		unsafe.Pointer(&op), unsafe.Pointer(&redMeta),
		unsafe.Pointer(spec),
	}
	return Launch(fn, [3]uint32{grid, 1, 1}, [3]uint32{blockDim, 1, 1}, 0, args)
}

var (
	elemVMReduceMod  uintptr
	elemVMReduceErr  error
	elemVMReduceOnce sync.Once
)

func ensureElemVMReduceModule() error {
	elemVMReduceOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleElemVMReduce)
		if err != nil {
			elemVMReduceErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			elemVMReduceErr = err
			return
		}
		elemVMReduceMod = mod
	})
	return elemVMReduceErr
}

// FullReduceF32 对 n 个 f32 元素做全量归约（sum/max/min/prod），结果单元素写 outPtr。
//
// n >= 2048 时走 gen_reduce 快路径（多块饱和所有 SM）：
//   - sum：reduce_sum_all_f32 单内核 atomicAdd（out 须先清零）；
//   - max/min/prod：reduce_all_stage1/stage2 两阶段（partials 暂存）。
//     旧路径（ElemVMReduce "block" 变体）单 block 串扫，16M 元素 ~38ms；
//     快路径实测 ~200µs（RTX 3090，见 gpu/kernel_bench_test.go）。
func FullReduceF32(in DevicePtr, out DevicePtr, n uint64, op uint32) error {
	if err := Init(); err != nil {
		return err
	}
	if n >= 2048 {
		if err := ensureReduceModule(); err != nil {
			return err
		}
		blocks := n/1024 + 1
		if blocks > 256 {
			blocks = 256
		}
		if op == ReduceSum {
			fn, err := GetFunction(reduceMod, "reduce_sum_all_f32")
			if err != nil {
				return err
			}
			if err := Memset8(out, 0, 4); err != nil {
				return err
			}
			args := []unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&out), unsafe.Pointer(&n)}
			return Launch(fn, [3]uint32{uint32(blocks), 1, 1}, [3]uint32{reduceBlockDim, 1, 1}, 0, args)
		}
		part, err := Alloc(blocks * 4)
		if err != nil {
			return err
		}
		defer Free(part)
		fn1, err := GetFunction(reduceMod, "reduce_all_stage1_f32")
		if err != nil {
			return err
		}
		fn2, err := GetFunction(reduceMod, "reduce_all_stage2_f32")
		if err != nil {
			return err
		}
		args1 := []unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&part), unsafe.Pointer(&n), unsafe.Pointer(&op)}
		if err := Launch(fn1, [3]uint32{uint32(blocks), 1, 1}, [3]uint32{reduceBlockDim, 1, 1}, 0, args1); err != nil {
			return err
		}
		nb := uint32(blocks)
		args2 := []unsafe.Pointer{unsafe.Pointer(&part), unsafe.Pointer(&out), unsafe.Pointer(&nb), unsafe.Pointer(&op)}
		return Launch(fn2, [3]uint32{1, 1, 1}, [3]uint32{reduceBlockDim, 1, 1}, 0, args2)
	}
	var prog Program
	prog.Domain = DomainF32
	prog.SetInputSlot(0, DTF32, ModeFull, 0, 0)
	prog.OutDTypes[0] = DTF32
	prog.Insts[0] = EncodeInst(OpLoadInput, 0, 0, 0)
	prog.NumInsts = 1
	var ptrs Ptrs
	ptrs.InPtrs[0] = uint64(in)
	spec := ReduceSpec{RedSize: n, RedRank: 1}
	spec.RedDims[0] = n
	spec.RedInStrides[0] = 1
	return LaunchElemVMReduce(&prog, &ptrs, out, 1, op, 0, &spec)
}

var (
	reduceMod  uintptr
	reduceErr  error
	reduceOnce sync.Once
)

func ensureReduceModule() error {
	reduceOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleReduce)
		if err != nil {
			reduceErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			reduceErr = err
			return
		}
		reduceMod = mod
	})
	return reduceErr
}

// RowReduceF32 对 [rows, cols] f32 的最后一轴归约，输出 rows 个元素到 outPtr。
func RowReduceF32(in DevicePtr, out DevicePtr, rows, cols uint64, op uint32) error {
	return reduce2DF32(in, out, rows, cols, op, true)
}

// ColReduceF32 对 [rows, cols] f32 跨行（axis 0）归约，输出 cols 个元素到 outPtr。
// 用于 bias 梯度（m×n → n）等列聚合。
func ColReduceF32(in DevicePtr, out DevicePtr, rows, cols uint64, op uint32) error {
	return reduce2DF32(in, out, rows, cols, op, false)
}

func reduce2DF32(in, out DevicePtr, rows, cols uint64, op uint32, lastAxis bool) error {
	if rows == 0 || cols == 0 {
		return fmt.Errorf("gpu: reduce2D empty shape %dx%d", rows, cols)
	}
	var prog Program
	prog.Domain = DomainF32
	prog.SetInputSlot(0, DTF32, ModeFull, 0, 0)
	prog.OutDTypes[0] = DTF32
	prog.Insts[0] = EncodeInst(OpLoadInput, 0, 0, 0)
	prog.NumInsts = 1
	var ptrs Ptrs
	ptrs.InPtrs[0] = uint64(in)
	spec := ReduceSpec{RedSize: rows, OutRank: 1, RedRank: 1}
	if lastAxis {
		spec.RedSize = cols
		spec.OutDims[0] = rows
		spec.OutInStrides[0] = cols
		spec.RedDims[0] = cols
		spec.RedInStrides[0] = 1
		return LaunchElemVMReduce(&prog, &ptrs, out, rows, op, 0, &spec)
	}
	spec.OutDims[0] = cols
	spec.OutInStrides[0] = 1
	spec.RedDims[0] = rows
	spec.RedInStrides[0] = cols
	return LaunchElemVMReduce(&prog, &ptrs, out, cols, op, 0, &spec)
}
