// Package gpu 提供 gotorch 张量的 GPU 加速算子（宿主暂存路径：
// H2D → PTX 字节码/cuBLAS → D2H）。
//
// v1 边界：仅 float32、连续张量、2D MatMul；设备驻留与 autograd 集成尚未
// 实现。GPU 不可用或形状/类型不在支持面内时返回错误，调用方回落 CPU 内核
// （路径与结果同 gotorch CPU 一致，容差见各内核测试）。
package gpu

import (
	"errors"
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// ErrUnsupported 表示该 op/dtype/形状不在 GPU 支持面内。
var ErrUnsupported = errors.New("gpu: op unsupported on GPU")

// Available 报告 GPU 是否可用（compute_75+ 且驱动可加载）。
func Available() bool { return igpu.Available() }

// ElemVM 字节码 opcode（镜像 internal/gpu 契约，供 Binary/Unary 选择算子）。
const (
	OpAdd      = igpu.OpAdd
	OpSub      = igpu.OpSub
	OpMul      = igpu.OpMul
	OpDiv      = igpu.OpDiv
	OpMax      = igpu.OpMax
	OpMin      = igpu.OpMin
	OpPow      = igpu.OpPow
	OpRem      = igpu.OpRem
	OpAtan2    = igpu.OpAtan2
	OpNeg      = igpu.OpNeg
	OpAbs      = igpu.OpAbs
	OpSign     = igpu.OpSign
	OpSqrt     = igpu.OpSqrt
	OpRsqrt    = igpu.OpRsqrt
	OpExp      = igpu.OpExp
	OpExpm1    = igpu.OpExpm1
	OpLog      = igpu.OpLog
	OpLog1p    = igpu.OpLog1p
	OpSin      = igpu.OpSin
	OpCos      = igpu.OpCos
	OpTanh     = igpu.OpTanh
	OpSigmoid  = igpu.OpSigmoid
	OpRelu     = igpu.OpRelu
	OpSilu     = igpu.OpSilu
	OpFloor    = igpu.OpFloor
	OpCeil     = igpu.OpCeil
	OpRound    = igpu.OpRound
	OpErf      = igpu.OpErf
	OpSoftplus = igpu.OpSoftplus
)

// contigView 返回连续张量的平坦元素视图。
func contigView[T gotorch.DType](t *gotorch.Tensor[T]) ([]T, error) {
	impl := t.Impl
	if !impl.Contig {
		return nil, ErrUnsupported
	}
	return impl.Data[impl.Offset : impl.Offset+impl.Numel], nil
}

// MatMulF32 计算 C(m,n) = A(m,k)·B(k,n)，2D 连续 f32。
func MatMulF32(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if err := igpu.Init(); err != nil {
		return nil, err
	}
	av, err := contigView(a)
	if err != nil {
		return nil, err
	}
	bv, err := contigView(b)
	if err != nil {
		return nil, err
	}
	sa, sb := a.Shape(), b.Shape()
	if len(sa) != 2 || len(sb) != 2 || sa[1] != sb[0] {
		return nil, fmt.Errorf("%w: MatMul needs 2D (m,k)·(k,n), got %v·%v", ErrUnsupported, sa, sb)
	}
	m, k, n := sa[0], sa[1], sb[1]
	ab, err := igpu.NewBuffer(uint64(len(av)) * 4)
	if err != nil {
		return nil, err
	}
	defer ab.Free()
	bb, err := igpu.NewBuffer(uint64(len(bv)) * 4)
	if err != nil {
		return nil, err
	}
	defer bb.Free()
	cb, err := igpu.NewBuffer(uint64(m*n) * 4)
	if err != nil {
		return nil, err
	}
	defer cb.Free()
	if err := ab.Write(igpu.F32Bytes(av)); err != nil {
		return nil, err
	}
	if err := bb.Write(igpu.F32Bytes(bv)); err != nil {
		return nil, err
	}
	if err := igpu.GemmF32(ab.Ptr(), bb.Ptr(), cb.Ptr(), int32(m), int32(n), int32(k), false, false, 1, 0); err != nil {
		return nil, err
	}
	out := make([]float32, m*n)
	if err := cb.Read(igpu.F32Bytes(out)); err != nil {
		return nil, err
	}
	return gotorch.New(out, m, n)
}

// BinaryF32 对广播后的 x/y 逐元素执行 op，返回新张量（f32 域）。
// op 取本包 Op* 常量；广播支持全同形、标量、行向量 (…,n)/(n)、列向量 (…,1)。
func BinaryF32(op uint8, x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if err := igpu.Init(); err != nil {
		return nil, err
	}
	xv, err := contigView(x)
	if err != nil {
		return nil, err
	}
	yv, err := contigView(y)
	if err != nil {
		return nil, err
	}
	outShape, err := gotorch.BroadcastShapesInt(x.Shape(), y.Shape())
	if err != nil {
		return nil, err
	}
	mA, p1A, okA := igpu.PickInputMode(outShape, x.Shape())
	mB, p1B, okB := igpu.PickInputMode(outShape, y.Shape())
	if !okA || !okB {
		return nil, fmt.Errorf("%w: broadcast %v·%v→%v", ErrUnsupported, x.Shape(), y.Shape(), outShape)
	}

	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, mA, p1A, 0)
	b.SetInput(1, igpu.DTF32, mB, p1B, 0)
	rx, err := b.LoadInput(0)
	if err != nil {
		return nil, err
	}
	ry, err := b.LoadInput(1)
	if err != nil {
		return nil, err
	}
	rr, err := b.Emit(op, rx, ry)
	if err != nil {
		return nil, err
	}
	prog, err := finalize(b, rr)
	if err != nil {
		return nil, err
	}
	numel := 1
	for _, d := range outShape {
		numel *= d
	}
	return launchElemF32(prog, [][]float32{xv, yv}, numel, outShape)
}

// UnaryF32 对 x 逐元素执行一元 op。
func UnaryF32(op uint8, x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if err := igpu.Init(); err != nil {
		return nil, err
	}
	xv, err := contigView(x)
	if err != nil {
		return nil, err
	}
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	rx, err := b.LoadInput(0)
	if err != nil {
		return nil, err
	}
	rr, err := b.Emit(op, rx)
	if err != nil {
		return nil, err
	}
	prog, err := finalize(b, rr)
	if err != nil {
		return nil, err
	}
	return launchElemF32(prog, [][]float32{xv}, x.Numel(), x.Shape())
}

// BinaryF64 对广播后的 x/y 逐元素执行 op（f64 域）。广播语义同 BinaryF32。
func BinaryF64(op uint8, x, y *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
	return elemF64(op, x, y)
}

// UnaryF64 对 x 逐元素执行一元 op（f64 域）。
func UnaryF64(op uint8, x *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
	return elemF64(op, x, nil)
}

func elemF64(op uint8, x, y *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
	if err := igpu.Init(); err != nil {
		return nil, err
	}
	xv, err := contigView(x)
	if err != nil {
		return nil, err
	}
	b := igpu.NewBuilder(igpu.DomainF64, igpu.DTF64)
	b.SetInput(0, igpu.DTF64, igpu.ModeFull, 0, 0)
	rx, err := b.LoadInput(0)
	if err != nil {
		return nil, err
	}
	numel := x.Numel()
	outShape := x.Shape()
	ins := [][]float64{xv}
	var ret uint8
	if y != nil {
		yv, err := contigView(y)
		if err != nil {
			return nil, err
		}
		outShape, err = gotorch.BroadcastShapesInt(x.Shape(), y.Shape())
		if err != nil {
			return nil, err
		}
		mA, p1A, okA := igpu.PickInputMode(outShape, x.Shape())
		mB, p1B, okB := igpu.PickInputMode(outShape, y.Shape())
		if !okA || !okB {
			return nil, fmt.Errorf("%w: broadcast %v·%v→%v", ErrUnsupported, x.Shape(), y.Shape(), outShape)
		}
		b.SetInput(0, igpu.DTF64, mA, p1A, 0)
		b.SetInput(1, igpu.DTF64, mB, p1B, 0)
		ry, err := b.LoadInput(1)
		if err != nil {
			return nil, err
		}
		if ret, err = b.Emit(op, rx, ry); err != nil {
			return nil, err
		}
		ins = append(ins, yv)
		numel = 1
		for _, d := range outShape {
			numel *= d
		}
	} else {
		if ret, err = b.Emit(op, rx); err != nil {
			return nil, err
		}
	}
	prog, err := finalize(b, ret)
	if err != nil {
		return nil, err
	}
	return launchElemF64(prog, ins, numel, outShape)
}

// launchElemF64 上传输入、执行程序、回读输出（8 字节元素）。

// Sum32 全量归约，返回标量张量。op 取 igpu 语义等价常量：用 Op 前缀不可表达，
// 见 Sum32/Max32/Min32 各自封装。
func Sum32(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return reduce32(x, igpu.ReduceSum)
}

// Max32 全量最大值归约。
func Max32(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return reduce32(x, igpu.ReduceMax)
}

// Min32 全量最小值归约。
func Min32(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return reduce32(x, igpu.ReduceMin)
}

func reduce32(x *gotorch.Tensor[float32], op uint32) (*gotorch.Tensor[float32], error) {
	if err := igpu.Init(); err != nil {
		return nil, err
	}
	xv, err := contigView(x)
	if err != nil {
		return nil, err
	}
	ib, err := igpu.NewBuffer(uint64(len(xv)) * 4)
	if err != nil {
		return nil, err
	}
	defer ib.Free()
	ob, err := igpu.NewBuffer(4)
	if err != nil {
		return nil, err
	}
	defer ob.Free()
	if err := ib.Write(igpu.F32Bytes(xv)); err != nil {
		return nil, err
	}
	if err := igpu.FullReduceF32(ib.Ptr(), ob.Ptr(), uint64(len(xv)), op); err != nil {
		return nil, err
	}
	out := make([]float32, 1)
	if err := ob.Read(igpu.F32Bytes(out)); err != nil {
		return nil, err
	}
	return gotorch.New(out, 1)
}

func finalize(b *igpu.Builder, retReg uint8) (*igpu.Program, error) {
	if err := b.Store(0, retReg); err != nil {
		return nil, err
	}
	return b.Program()
}

// launchElemF32 上传输入、执行程序、回读输出。
func launchElemF32(prog *igpu.Program, inputs [][]float32, numel int, outShape []int) (*gotorch.Tensor[float32], error) {
	var ptrs igpu.Ptrs
	inBs := make([]*igpu.Buffer, len(inputs))
	for i, v := range inputs {
		b, err := igpu.NewBuffer(uint64(len(v)) * 4)
		if err != nil {
			return nil, err
		}
		if err := b.Write(igpu.F32Bytes(v)); err != nil {
			return nil, err
		}
		inBs[i] = b
		ptrs.InPtrs[i] = uint64(b.Ptr())
	}
	ob, err := igpu.NewBuffer(uint64(numel) * 4)
	if err != nil {
		return nil, err
	}
	ptrs.OutPtrs[0] = uint64(ob.Ptr())
	if err := igpu.LaunchElemVM(prog, &ptrs, uint64(numel)); err != nil {
		return nil, err
	}
	out := make([]float32, numel)
	if err := ob.Read(igpu.F32Bytes(out)); err != nil {
		return nil, err
	}
	for _, b := range inBs {
		b.Free()
	}
	ob.Free()
	return gotorch.New(out, outShape...)
}

func launchElemF64(prog *igpu.Program, inputs [][]float64, numel int, outShape []int) (*gotorch.Tensor[float64], error) {
	var ptrs igpu.Ptrs
	inBs := make([]*igpu.Buffer, len(inputs))
	for i, v := range inputs {
		b, err := igpu.NewBuffer(uint64(len(v)) * 8)
		if err != nil {
			return nil, err
		}
		if err := b.Write(igpu.F64Bytes(v)); err != nil {
			return nil, err
		}
		inBs[i] = b
		ptrs.InPtrs[i] = uint64(b.Ptr())
	}
	ob, err := igpu.NewBuffer(uint64(numel) * 8)
	if err != nil {
		return nil, err
	}
	ptrs.OutPtrs[0] = uint64(ob.Ptr())
	if err := igpu.LaunchElemVM(prog, &ptrs, uint64(numel)); err != nil {
		return nil, err
	}
	out := make([]float64, numel)
	if err := ob.Read(igpu.F64Bytes(out)); err != nil {
		return nil, err
	}
	for _, b := range inBs {
		b.Free()
	}
	ob.Free()
	return gotorch.New(out, outShape...)
}
