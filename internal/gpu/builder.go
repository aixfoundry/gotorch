package gpu

import (
	"fmt"
	"math"
)

// Builder 累积 ElemVM 字节码并自动分配寄存器与常量槽。
// 上限与 PTX 契约一致：48 指令 / 16 寄存器 / 12 常量。
type Builder struct {
	prog    Program
	nInsts  int
	nextReg int
	nConsts int
}

// NewBuilder 新建 f 域程序构建器，输出 dtype 为 outDt。
func NewBuilder(domain, outDt uint8) *Builder {
	b := &Builder{}
	b.prog.Domain = domain
	b.prog.OutDTypes[0] = outDt
	return b
}

// SetInput 设置输入槽的 dtype 与广播索引模式。
func (b *Builder) SetInput(slot, dt, mode uint8, p1, p2 uint32) *Builder {
	b.prog.SetInputSlot(slot, dt, mode, p1, p2)
	return b
}

// SetOutputDType 设置输出槽 dtype（多输出程序用）。
func (b *Builder) SetOutputDType(slot, dt uint8) *Builder {
	b.prog.OutDTypes[slot] = dt
	return b
}

func (b *Builder) alloc() (uint8, error) {
	if b.nextReg >= ElemVMMaxRegs {
		return 0, fmt.Errorf("gpu: ElemVM register file exhausted (%d)", ElemVMMaxRegs)
	}
	r := uint8(b.nextReg)
	b.nextReg++
	return r, nil
}

// LoadInput 发射 LOAD_INPUT：输入槽 slot 载入新寄存器。
func (b *Builder) LoadInput(slot uint8) (uint8, error) {
	r, err := b.alloc()
	if err != nil {
		return 0, err
	}
	if err := b.emit(EncodeInst(OpLoadInput, r, slot, 0)); err != nil {
		return 0, err
	}
	return r, nil
}

// LoadConstF32 发射 LOAD_CONST：内联 f32 常量（f32 域）。
func (b *Builder) LoadConstF32(v float32) (uint8, error) {
	r, err := b.alloc()
	if err != nil {
		return 0, err
	}
	if b.nConsts >= ElemVMMaxConsts {
		return 0, fmt.Errorf("gpu: ElemVM constant pool exhausted (%d)", ElemVMMaxConsts)
	}
	b.prog.Consts[b.nConsts] = uint64(math.Float32bits(v))
	b.nConsts++
	if err := b.emit(EncodeInst(OpLoadConst, r, uint8(b.nConsts-1), 0)); err != nil {
		return 0, err
	}
	return r, nil
}

// LoadConstF64 发射 LOAD_CONST：内联 f64 常量（f64 域，常量槽取完整 64 位）。
func (b *Builder) LoadConstF64(v float64) (uint8, error) {
	r, err := b.alloc()
	if err != nil {
		return 0, err
	}
	if b.nConsts >= ElemVMMaxConsts {
		return 0, fmt.Errorf("gpu: ElemVM constant pool exhausted (%d)", ElemVMMaxConsts)
	}
	b.prog.Consts[b.nConsts] = math.Float64bits(v)
	b.nConsts++
	if err := b.emit(EncodeInst(OpLoadConst, r, uint8(b.nConsts-1), 0)); err != nil {
		return 0, err
	}
	return r, nil
}

// Emit 发射一元/二元 op：dst=新寄存器，srcs 为已有寄存器（1-2 个）。
func (b *Builder) Emit(op uint8, srcs ...uint8) (uint8, error) {
	if len(srcs) == 0 || len(srcs) > 2 {
		return 0, fmt.Errorf("gpu: Emit op %d needs 1-2 srcs, got %d", op, len(srcs))
	}
	dst, err := b.alloc()
	if err != nil {
		return 0, err
	}
	var s0, s1 uint8
	s0 = srcs[0]
	if len(srcs) == 2 {
		s1 = srcs[1]
	}
	if err := b.emit(EncodeInst(op, dst, s0, s1)); err != nil {
		return 0, err
	}
	return dst, nil
}

// EmitInto 发射 op 到调用方指定的寄存器（寄存器紧张的多输入程序用，
// 如 Adam 融合；调用方自行保证 dst 不与活跃值冲突）。
func (b *Builder) EmitInto(dst, op uint8, srcs ...uint8) error {
	if len(srcs) == 0 || len(srcs) > 2 {
		return fmt.Errorf("gpu: EmitInto op %d needs 1-2 srcs, got %d", op, len(srcs))
	}
	var s0, s1 uint8
	s0 = srcs[0]
	if len(srcs) == 2 {
		s1 = srcs[1]
	}
	return b.emit(EncodeInst(op, dst, s0, s1))
}

// LoadConstInto 发射 LOAD_CONST 到调用方指定寄存器（Adam 等寄存器紧张
// 程序的手工分配路径）。
func (b *Builder) LoadConstInto(dst uint8, v float32) error {
	if b.nConsts >= ElemVMMaxConsts {
		return fmt.Errorf("gpu: ElemVM constant pool exhausted (%d)", ElemVMMaxConsts)
	}
	b.prog.Consts[b.nConsts] = uint64(math.Float32bits(v))
	b.nConsts++
	return b.emit(EncodeInst(OpLoadConst, dst, uint8(b.nConsts-1), 0))
}

// EmitTernary 发射三元 op（Where/Clamp）：src1 编码 (regB&0xF)|((regC&0xF)<<4)。
func (b *Builder) EmitTernary(op uint8, a, bb, cc uint8) (uint8, error) {
	dst, err := b.alloc()
	if err != nil {
		return 0, err
	}
	src1 := (bb & 0xF) | ((cc & 0xF) << 4)
	if err := b.emit(EncodeInst(op, dst, a, src1)); err != nil {
		return 0, err
	}
	return dst, nil
}

// Store 发射 STORE_OUTPUT：reg 写入输出槽 slot。
func (b *Builder) Store(slot, reg uint8) error {
	return b.emit(EncodeInst(OpStoreOutput, slot, reg, 0))
}

// Program 终结并返回程序（Builder 之后不可再用）。
func (b *Builder) Program() (*Program, error) {
	if b.nInsts == 0 {
		return nil, fmt.Errorf("gpu: empty ElemVM program")
	}
	b.prog.NumInsts = uint8(b.nInsts)
	return &b.prog, nil
}

func (b *Builder) emit(inst uint32) error {
	if b.nInsts >= ElemVMMaxInsts {
		return fmt.Errorf("gpu: ElemVM instruction limit exceeded (%d)", ElemVMMaxInsts)
	}
	b.prog.Insts[b.nInsts] = inst
	b.nInsts++
	return nil
}

// PickInputMode 推导输入在输出 out 形状下的广播索引模式。
// v1 支持：标量、全同形、尾部单轴 1（(m,1)→DIV）、行向量 (…,1,n)/(n,)→MOD。
// 其余广播关系返回 ok=false，调用方回落 CPU。
func PickInputMode(out, in []int) (mode uint8, p1 uint32, ok bool) {
	if len(in) > len(out) {
		return 0, 0, false
	}
	// 右对齐填充 1（广播补位约定）
	off := len(out) - len(in)
	inPadded := make([]int, len(out))
	for j := range inPadded {
		inPadded[j] = 1
	}
	copy(inPadded[off:], in)

	numelIn := 1
	for _, d := range in {
		numelIn *= d
	}
	numelOut := 1
	for _, d := range out {
		numelOut *= d
	}
	if numelOut == 0 {
		return ModeFull, 0, true
	}
	if numelIn == 1 {
		return ModeScalar, 0, true
	}

	eq := true
	for j := range out {
		if inPadded[j] != out[j] {
			eq = false
			break
		}
	}
	if eq {
		return ModeFull, 0, true
	}
	// 行向量：前缀全 1、尾轴相等 → MOD(尾维)
	isRow := inPadded[len(out)-1] == out[len(out)-1]
	for j := 0; j < len(out)-1 && isRow; j++ {
		if inPadded[j] != 1 {
			isRow = false
		}
	}
	if isRow {
		return ModeMod, uint32(out[len(out)-1]), true
	}
	// 尾部单轴 1：其余轴同形 → DIV(尾维)
	isCol := true
	for j := 0; j < len(out)-1; j++ {
		if inPadded[j] != out[j] {
			isCol = false
			break
		}
	}
	if isCol && inPadded[len(out)-1] == 1 {
		return ModeDiv, uint32(out[len(out)-1]), true
	}
	return 0, 0, false
}
