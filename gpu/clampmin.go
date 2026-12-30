package gpu

import (
	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// dispatchClampMin GPUHook.ClampMin 实现：OpMax(x, min) 融合前向，
// 反向 x>=min 掩码（torch 2.11 闭区间——parity sweep clamp_min 边界钉，
// 与宿主 golden 对拍一致；Host 侧 ops.go ClampMin 同款）。
func dispatchClampMin(x *gotorch.Tensor[float32], min float64) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	xR, err := stage(x, "ClampMin x")
	if err != nil {
		return nil, true, err
	}
	n := x.Impl.Numel
	fwd := func() *igpu.Program {
		b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
		b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
		rx, _ := b.LoadInput(0)
		rc, _ := b.LoadConstF32(float32(min))
		rr, _ := b.Emit(igpu.OpMax, rx, rc)
		b.Store(0, rr)
		p, _ := b.Program()
		return p
	}()
	bwd := bwdProg(func(b *igpu.Builder) {
		g, _ := b.LoadInput(0)
		x, _ := b.LoadInput(1)
		rc, _ := b.LoadConstF32(float32(min))
		cond, _ := b.Emit(igpu.OpGe, x, rc)
		r, _ := b.EmitTernary(igpu.OpWhere, cond, g, must(b, 0))
		b.Store(0, r)
	})
	out, err := gotorch.Record("gpu.ClampMin", []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			o, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchUnary(fwd, xR.Impl.Dev, o.Impl.Dev, n); err != nil {
				return nil, err
			}
			return o, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(bwd, gR.Impl.Dev, xR.Impl.Dev, dx.Impl.Dev, n); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}
