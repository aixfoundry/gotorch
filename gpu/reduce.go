package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 归约 GPU 路径：全量/末维 Sum·Mean（Reduce hook 槽）。fwd 用
// FullReduceF32/RowReduceF32；bwd 用广播填充内核（ModeScalar/ModeDiv
// 读约减后梯度，mean 折 invN 常量），输出保持驻留。

// dispatchReduce GPUHook.Reduce 实现：驻留 f32 连续输入即接管。
func dispatchReduce(name string, x *gotorch.Tensor[float32], lastDim bool) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	if !x.Impl.Contig {
		return nil, true, fmt.Errorf("%w: gpu Reduce needs contiguous, got strides %v", ErrUnsupported, x.Impl.Strides)
	}
	if x.Impl.Numel == 0 {
		return nil, true, fmt.Errorf("%w: gpu Reduce of empty tensor", ErrUnsupported)
	}
	out, err := reduceF32(name, x, lastDim)
	return out, true, err
}

// reduceF32 归约 record 节点（fwd 内核 + bwd 广播填充）。
func reduceF32(name string, x *gotorch.Tensor[float32], lastDim bool) (*gotorch.Tensor[float32], error) {
	sizes := x.Impl.Sizes
	rank := len(sizes)
	var m, n int
	var outShape []int
	if lastDim {
		n = sizes[rank-1]
		m = x.Impl.Numel / n
		outShape = sizes[:rank-1]
	} else {
		m, n = 1, x.Impl.Numel
	}
	invN := 1 / float32(n)
	return gotorch.Record("gpu.Reduce:"+name, []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			on := m
			if !lastDim {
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
			if lastDim {
				if err := igpu.RowReduceF32(x.Impl.Dev.Ptr(), out.Impl.Dev.Ptr(), uint64(m), uint64(n), op); err != nil {
					return nil, err
				}
			} else if err := igpu.FullReduceF32(x.Impl.Dev.Ptr(), out.Impl.Dev.Ptr(), uint64(n), op); err != nil {
				return nil, err
			}
			if name == "mean" {
				// mean = sum×invN：标量乘小缓冲（1/m 元素）
				if err := launchUnary(scalarMulProgram(invN), out.Impl.Dev, out.Impl.Dev, on); err != nil {
					return nil, err
				}
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// 广播填充：dx[i] = g[广播索引]·invN（sum invN=1）。
			// 全量 ModeScalar 读 g[0]；末维 ModeDiv n 读 g[i/n]。
			gR, err := stage(g, "grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(x.Impl.Numel, sizes...)
			if err != nil {
				return nil, err
			}
			b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
			if lastDim {
				b.SetInput(0, igpu.DTF32, igpu.ModeDiv, uint32(n), 0)
			} else {
				b.SetInput(0, igpu.DTF32, igpu.ModeScalar, 0, 0)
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
