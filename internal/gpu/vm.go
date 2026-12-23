package gpu

import (
	"fmt"
	"math/bits"
	"sync"
	"unsafe"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// ElemVM 字节码 ABI，逐字段镜像 compute-cuda v0.1.10 kernels/gomlx/
// elem_vm_core.cuh 与 internal/ptx/elem_vm_specs.go（Apache-2.0）。
// 任何字段增删/改序都必须同步 PTX 资产，否则静默数据损坏。

// 容量限制（与 ElemVMProgram/ElemVMPtrs/MultiBatch 布局强耦合，不可改）。
const (
	ElemVMMaxInputs     = 12
	ElemVMMaxOutputs    = 6
	ElemVMMaxRegs       = 16
	ElemVMMaxInsts      = 48
	ElemVMMaxConsts     = 12
	ElemVMMultiMaxItems = 24
	ElemVMMultiMaxIn    = 6
	ElemVMMultiMaxOut   = 4
	// ElemVMSharedSlotMark 标记 MultiBatch.VarSlotMap 槽位为跨 item 共享
	// （指针取 SharedInPtrs[slot]）；其余值是 per-item InPtrs 的变量槽索引。
	ElemVMSharedSlotMark = 0xFF
	elemVMBlockDim       = 256 // 非向量化内核每 block 线程数
)

// 寄存器计算域（决定 fused_elem_vm_<suffix> 内核后缀）。
const (
	DomainF32 uint8 = 0
	DomainF64 uint8 = 1
	DomainI8  uint8 = 2
	DomainI16 uint8 = 3
	DomainI32 uint8 = 4
	DomainI64 uint8 = 5
	DomainU8  uint8 = 6
	DomainU16 uint8 = 7
	DomainU32 uint8 = 8
	DomainU64 uint8 = 9
)

// 存储 dtype 编码（ElemVMDType）。
const (
	DTF32  uint8 = 0
	DTBool uint8 = 1
	DTF16  uint8 = 2
	DTBF16 uint8 = 3
	DTF64  uint8 = 4
	DTI8   uint8 = 5
	DTI16  uint8 = 6
	DTI32  uint8 = 7
	DTI64  uint8 = 8
	DTU8   uint8 = 9
	DTU16  uint8 = 10
	DTU32  uint8 = 11
	DTU64  uint8 = 12
)

// 输入索引（广播）模式。
const (
	ModeFull       uint8 = 0 // idx = i
	ModeScalar     uint8 = 1 // idx = 0
	ModeDiv        uint8 = 2 // idx = i / param1
	ModeMod        uint8 = 3 // idx = i % param1
	ModeDivMod     uint8 = 4 // idx = (i / param1) % param2
	ModeOuterInner uint8 = 5 // idx = (i / param2) * param1 + (i % param1)
)

// 字节码 opcode。
const (
	OpLoadInput   uint8 = 0
	OpLoadConst   uint8 = 1
	OpStoreOutput uint8 = 2
	OpCopy        uint8 = 3
	OpRoundF16    uint8 = 4
	OpRoundBF16   uint8 = 5

	OpNeg      uint8 = 10
	OpAbs      uint8 = 11
	OpSign     uint8 = 12
	OpSqrt     uint8 = 13
	OpRsqrt    uint8 = 14
	OpExp      uint8 = 15
	OpExpm1    uint8 = 16
	OpLog      uint8 = 17
	OpLog1p    uint8 = 18
	OpSin      uint8 = 19
	OpCos      uint8 = 20
	OpTanh     uint8 = 21
	OpSigmoid  uint8 = 22
	OpRelu     uint8 = 23
	OpSilu     uint8 = 24
	OpFloor    uint8 = 25
	OpCeil     uint8 = 26
	OpRound    uint8 = 27
	OpErf      uint8 = 28
	OpLogNot   uint8 = 29
	OpToBool   uint8 = 30
	OpIsFinite uint8 = 31
	OpIsNaN    uint8 = 32
	OpBitNot   uint8 = 33
	OpBitCount uint8 = 34
	OpClz      uint8 = 35
	OpSoftplus uint8 = 36

	OpAdd   uint8 = 40
	OpSub   uint8 = 41
	OpMul   uint8 = 42
	OpDiv   uint8 = 43
	OpMax   uint8 = 44
	OpMin   uint8 = 45
	OpPow   uint8 = 46
	OpRem   uint8 = 47
	OpAtan2 uint8 = 48

	OpEq     uint8 = 50
	OpNe     uint8 = 51
	OpGt     uint8 = 52
	OpGe     uint8 = 53
	OpLt     uint8 = 54
	OpLe     uint8 = 55
	OpLogAnd uint8 = 56
	OpLogOr  uint8 = 57
	OpLogXor uint8 = 58

	OpWhere uint8 = 60
	OpClamp uint8 = 61

	OpBitAnd   uint8 = 65
	OpBitOr    uint8 = 66
	OpBitXor   uint8 = 67
	OpShl      uint8 = 68
	OpShrArith uint8 = 69
	OpShrLog   uint8 = 70
)

// Program 镜像 struct ElemVMProgram（536 字节，按值经 kernelParams 传递）。
// Consts 存域相关的位编码常量：F32=Float32bits、F64=Float64bits、
// 有符号=符号扩展 uint64、无符号=零扩展。
type Program struct {
	Consts    [ElemVMMaxConsts]uint64
	Insts     [ElemVMMaxInsts]uint32
	InParam1  [ElemVMMaxInputs]uint32
	InParam2  [ElemVMMaxInputs]uint32
	InMul1    [ElemVMMaxInputs]uint32
	InMul2    [ElemVMMaxInputs]uint32
	InShift1  [ElemVMMaxInputs]uint8
	InShift2  [ElemVMMaxInputs]uint8
	InDTypes  [ElemVMMaxInputs]uint8
	InModes   [ElemVMMaxInputs]uint8
	OutDTypes [ElemVMMaxOutputs]uint8
	NumInsts  uint8
	Domain    uint8
}

// Ptrs 镜像 struct ElemVMPtrs（144 字节）：输入/输出设备指针槽。
type Ptrs struct {
	InPtrs  [ElemVMMaxInputs]uint64
	OutPtrs [ElemVMMaxOutputs]uint64
}

// MultiItem 镜像 struct ElemVMMultiItem（88 字节）：批量项描述。
type MultiItem struct {
	InPtrs   [ElemVMMultiMaxIn]uint64
	OutPtrs  [ElemVMMultiMaxOut]uint64
	N        uint32
	BlockEnd uint32
}

// MultiBatch 镜像 struct ElemVMMultiBatch（2224 字节）：水平批量批描述。
type MultiBatch struct {
	SharedInPtrs [ElemVMMaxInputs]uint64
	VarSlotMap   [ElemVMMaxInputs]uint8
	NumItems     uint32
	Items        [ElemVMMultiMaxItems]MultiItem
}

// 布局哨兵：进程启动即断言镜像与 PTX 契约一致（错位 = 静默数据损坏）。
func init() {
	if unsafe.Sizeof(Program{}) != 536 {
		panic(fmt.Sprintf("gpu: ElemVMProgram layout mismatch: got %d, want 536", unsafe.Sizeof(Program{})))
	}
	if unsafe.Sizeof(Ptrs{}) != 144 {
		panic(fmt.Sprintf("gpu: ElemVMPtrs layout mismatch: got %d, want 144", unsafe.Sizeof(Ptrs{})))
	}
	if unsafe.Sizeof(MultiItem{}) != 88 {
		panic(fmt.Sprintf("gpu: ElemVMMultiItem layout mismatch: got %d, want 88", unsafe.Sizeof(MultiItem{})))
	}
	if unsafe.Sizeof(MultiBatch{}) != 2224 {
		panic(fmt.Sprintf("gpu: ElemVMMultiBatch layout mismatch: got %d, want 2224", unsafe.Sizeof(MultiBatch{})))
	}
}

// EncodeInst 打包一条 32 位字节码指令。
// 三元 op（Where/Clamp）：src1 = (regB & 0xF) | ((regC & 0xF) << 4)。
func EncodeInst(op, dst, src0, src1 uint8) uint32 {
	return uint32(op) | uint32(dst)<<8 | uint32(src0)<<16 | uint32(src1)<<24
}

// MagicDivU32 计算 d 的精确快速除法倒数 (mul, shift)，供设备端
// fast_div_u32 在 ~4 周期内完成 32 位除法/取模；d<=1 返回 (0,0)。
func MagicDivU32(d uint32) (mul uint32, shift uint8) {
	if d <= 1 {
		return 0, 0
	}
	p := uint32(bits.Len32(d - 1))
	rem := uint64(1)<<p - uint64(d)
	m := (rem<<32)/uint64(d) + 1
	return uint32(m), uint8(p)
}

// SetInputSlot 填一个输入槽：dtype、索引模式与广播参数。
// param1/param2 语义随 mode 而定（如 ModeDivMod 的除数与模数）。
func (p *Program) SetInputSlot(slot uint8, dt, mode uint8, param1, param2 uint32) {
	p.InDTypes[slot] = dt
	p.InModes[slot] = mode
	p.InParam1[slot] = param1
	p.InParam2[slot] = param2
	if param1 > 1 {
		mul, sh := MagicDivU32(param1)
		p.InMul1[slot], p.InShift1[slot] = mul, sh
	}
	if param2 > 1 {
		mul, sh := MagicDivU32(param2)
		p.InMul2[slot], p.InShift2[slot] = mul, sh
	}
}

// domainSuffix 返回内核后缀（"f32"/"f64"/"i8".."u64"）。
func domainSuffix(domain uint8) string {
	switch domain {
	case DomainF32:
		return "f32"
	case DomainF64:
		return "f64"
	case DomainI8:
		return "i8"
	case DomainI16:
		return "i16"
	case DomainI32:
		return "i32"
	case DomainI64:
		return "i64"
	case DomainU8:
		return "u8"
	case DomainU16:
		return "u16"
	case DomainU32:
		return "u32"
	case DomainU64:
		return "u64"
	}
	return "f32"
}

// elemVM 模块句柄（进程级常驻，首次使用时加载；不 unload）。
var (
	elemVMMod  uintptr
	elemVMErr  error
	elemVMOnce sync.Once
)

func ensureElemVMModule() error {
	elemVMOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleElemVM)
		if err != nil {
			elemVMErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			elemVMErr = err
			return
		}
		elemVMMod = mod
	})
	return elemVMErr
}

// LaunchElemVM 执行一次字节码程序并阻塞至完成。
// in/out 为各输入/输出槽的设备指针；n 为输出元素数。
func LaunchElemVM(prog *Program, ptrs *Ptrs, n uint64) error {
	if err := Init(); err != nil {
		return err
	}
	if err := ensureElemVMModule(); err != nil {
		return err
	}
	fn, err := GetFunction(elemVMMod, "fused_elem_vm_"+domainSuffix(prog.Domain))
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{unsafe.Pointer(prog), unsafe.Pointer(ptrs), unsafe.Pointer(&n)}
	grid := uint32((n + elemVMBlockDim - 1) / elemVMBlockDim)
	return Launch(fn, [3]uint32{grid, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// LaunchElemVMMulti 水平批量执行：一个字节码程序在 ≤24 张独立张量上单次
// launch 完成（fused_multi_tensor_vm_<domain>）。batch.Items 的 BlockEnd
// 按 elemVMBlockDim 的块数累加填充；共享槽指针须已填入 SharedInPtrs 且
// VarSlotMap 标 ElemVMSharedSlotMark，变量槽索引指向 item.InPtrs。
func LaunchElemVMMulti(prog *Program, batch *MultiBatch) error {
	if err := Init(); err != nil {
		return err
	}
	if err := ensureElemVMModule(); err != nil {
		return err
	}
	var totalBlocks uint32
	for i := range int(batch.NumItems) {
		blocks := (batch.Items[i].N + elemVMBlockDim - 1) / elemVMBlockDim
		if blocks == 0 {
			blocks = 1
		}
		totalBlocks += blocks
		batch.Items[i].BlockEnd = totalBlocks
	}
	if totalBlocks == 0 {
		return nil
	}
	fn, err := GetFunction(elemVMMod, "fused_multi_tensor_vm_"+domainSuffix(prog.Domain))
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{unsafe.Pointer(prog), unsafe.Pointer(batch)}
	return Launch(fn, [3]uint32{totalBlocks, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}
