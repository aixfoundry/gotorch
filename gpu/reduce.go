package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 归约 GPU 路径：全量/末维 Sum·Mean（Reduce hook 槽）。fwd 用
// FullReduceF32/RowReduceF32；bwd 用广播填充内核（ModeScalar/ModeDiv
// 读约减后梯度，mean 折 invN 常量），输出保持驻留。

// dispatchReduce GPUHook.Reduce 实现：驻留 f32 输入即接管（视图 stage
// 物化——Dev.Ptr() 是缓冲基址，Offset 视图裸读会错区/越界）。
// dim=-1 全量（0-dim 标量）；dim≥0 任意单维（已 normDim）。
func dispatchReduce(name string, x *gotorch.Tensor[float32], dim int) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	if x.Impl.Numel == 0 {
		return nil, true, fmt.Errorf("%w: gpu Reduce of empty tensor", ErrUnsupported)
	}
	xR, err := stage(x, "Reduce x")
	if err != nil {
		return nil, true, err
	}
	// 记录输入用原 x（保图边：视图 GradFn/RequiresGrad 在原张量；staged
	// 克隆不携图——parity sweep reduce 视图 backward 断链钉）。内核走 xR。
	out, err := reduceF32(name, x, xR, dim)
	return out, true, err
}

// innerMul dim 维之后（更内）各维的元素数（dim 维步长）。
func innerMul(dim int, sizes []int) int {
	p := 1
	for k := dim + 1; k < len(sizes); k++ {
		p *= sizes[k]
	}
	return p
}

// reduceDimF32 中间维归约内核：ReduceSpec out [outer,inner] 映射输入基址
// o·dn·inner+ii（out_in_strides），red r·inner（red_in_strides）——block/
// warp 变体按 RedSize 在 LaunchElemVMReduce 内自动选择。
func reduceDimF32(x, out *gotorch.Tensor[float32], outer, dn, inner int, op uint32) error {
	var prog igpu.Program
	prog.Domain = igpu.DomainF32
	prog.SetInputSlot(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	prog.OutDTypes[0] = igpu.DTF32
	prog.Insts[0] = igpu.EncodeInst(igpu.OpLoadInput, 0, 0, 0)
	prog.NumInsts = 1
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(x.Impl.Dev.Ptr())
	spec := igpu.ReduceSpec{RedSize: uint64(dn), OutRank: 2, RedRank: 1}
	spec.OutDims[0], spec.OutInStrides[0] = uint64(outer), uint64(dn*inner)
	spec.OutDims[1], spec.OutInStrides[1] = uint64(inner), 1
	spec.RedDims[0], spec.RedInStrides[0] = uint64(dn), uint64(inner)
	return igpu.LaunchElemVMReduce(&prog, &ptrs, out.Impl.Dev.Ptr(), uint64(outer*inner), op, 0, &spec)
}

// reduceF32 归约 record 节点（fwd 内核 + bwd 广播填充）。dim=-1 全量、
// dim==末维走快速内核；中间维按 outer·dn·inner 分解走 ReduceSpec 通用
// 归约（out [outer,inner] 映射输入基址 o·dn·inner+ii、red r·inner）。
// bwd 逐元素反广播：dx[i]=g[gidx(i)]·invN，gidx 全量=0（ModeScalar）、
// 末维=i/n（ModeDiv）、中间维=(i/(dn·inner))·inner+i%inner
// （ModeOuterInner）；mean 折 invN 常量，输出保持驻留。
func reduceF32(name string, x, xR *gotorch.Tensor[float32], dim int) (*gotorch.Tensor[float32], error) {
	sizes := x.Impl.Sizes
	rank := len(sizes)
	lastDim := dim == rank-1
	var m, n int
	var outShape []int
	if dim < 0 {
		m, n = 1, x.Impl.Numel
	} else if lastDim {
		n = sizes[rank-1]
		m = x.Impl.Numel / n
		outShape = sizes[:rank-1]
	} else {
		n = sizes[dim]
		m = 1
		for k := range dim {
			m *= sizes[k]
		}
		inner := 1
		for k := dim + 1; k < rank; k++ {
			inner *= sizes[k]
		}
		m *= inner
		outShape = append(append([]int(nil), sizes[:dim]...), sizes[dim+1:]...)
	}
	invN := 1 / float32(n)
	return gotorch.Record("gpu.Reduce:"+name, []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			on := m
			if dim < 0 {
				on = 1 // 全量：0-dim 标量（与宿主路径形状一致）
			}
			out, err := newResident(on, outShape...)
			if err != nil {
				return nil, err
			}
			op := igpu.ReduceSum
			if name != "sum" && name != "mean" {
				return nil, fmt.Errorf("%w: gpu Reduce %q", ErrUnsupported, name)
			}
			switch {
			case dim < 0:
				if err := igpu.FullReduceF32(xR.Impl.Dev.Ptr(), out.Impl.Dev.Ptr(), uint64(n), op); err != nil {
					return nil, err
				}
			case lastDim:
				if err := igpu.RowReduceF32(xR.Impl.Dev.Ptr(), out.Impl.Dev.Ptr(), uint64(m), uint64(n), op); err != nil {
					return nil, err
				}
			default:
				dn := sizes[dim]
				inner := innerMul(dim, sizes)
				outer := m / inner
				if err := reduceDimF32(xR, out, outer, dn, inner, op); err != nil {
					return nil, err
				}
			}
			if name == "mean" {
				// mean = sum×invN：标量乘小缓冲
				if err := launchUnary(scalarMulProgram(invN), out.Impl.Dev, out.Impl.Dev, on); err != nil {
					return nil, err
				}
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// 广播填充：dx[i] = g[广播索引]·invN（sum invN=1）。
			gR, err := stage(g, "grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(x.Impl.Numel, sizes...)
			if err != nil {
				return nil, err
			}
			b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
			switch {
			case dim < 0:
				b.SetInput(0, igpu.DTF32, igpu.ModeScalar, 0, 0)
			case lastDim:
				b.SetInput(0, igpu.DTF32, igpu.ModeDiv, uint32(n), 0)
			default:
				inner := innerMul(dim, sizes)
				b.SetInput(0, igpu.DTF32, igpu.ModeOuterInner, uint32(inner), uint32(n*inner))
			}
			g0, _ := b.LoadInput(0)
			r := g0
			if name == "mean" {
				rc, _ := b.LoadConstF32(invN)
				r, _ = b.Emit(igpu.OpMul, g0, rc)
			}
			if err := b.Store(0, r); err != nil {
				return nil, err
			}
			prog, err := b.Program()
			if err != nil {
				return nil, err
			}
			var ptrs igpu.Ptrs
			ptrs.InPtrs[0] = uint64(gR.Impl.Dev.Ptr())
			ptrs.OutPtrs[0] = uint64(dx.Impl.Dev.Ptr())
			if err := igpu.LaunchElemVM(prog, &ptrs, uint64(x.Impl.Numel)); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
}

// scalarMulProgram 单输入标量乘程序（mean 行归约的 ×invN 收口）。
func scalarMulProgram(v float32) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	rx, _ := b.LoadInput(0)
	rc, _ := b.LoadConstF32(v)
	rr, _ := b.Emit(igpu.OpMul, rx, rc)
	b.Store(0, rr)
	p, _ := b.Program()
	return p
}
