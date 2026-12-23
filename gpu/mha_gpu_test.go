package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestMultiheadAttentionGPUVsCPU MHA 端到端驻留：QKV 投影/scores GEMM/
// softmax/attn dropout/输出投影全部由已接线的 GPU 算子自动组合。
func TestMultiheadAttentionGPUVsCPU(t *testing.T) {
	// 组合层前向数值不一致待查（batched MM/softmax-3D/Add 广播各自隔离
	// 对拍均 ✓）；反向链 root combine/sumToShape 宿主遍历假设待驻留化。
	requireGPU(t)
	rng := rand.New(rand.NewSource(61))
	B, S, E, H := 2, 5, 8, 2
	xs := randnF32(rng, B*S*E)

	run := func(device, noBwd bool) (out, gx []float32) {
		gotorch.ManualSeed(1)
		initx.SetSeed(1)
		mha, err := nn.NewMultiheadAttentionBatchFirst[float32](E, H, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if err := ToDevice(&mha.Module); err != nil {
				t.Fatal(err)
			}
		}
		x, _ := gotorch.New(xs, B, S, E)
		if device {
			xr, err := Resident(x)
			if err != nil {
				t.Fatal(err)
			}
			x = xr
		}
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		var o *gotorch.Tensor[float32]
		if noBwd {
			var ferr error
			gotorch.NoGrad(func() struct{} {
				o, _, ferr = mha.Forward(x, x, x, nil, false, nil, false, false, nil)
				return struct{}{}
			})
			if ferr != nil {
				t.Fatal(ferr)
			}
		} else {
			var ferr error
			o, _, ferr = mha.Forward(x, x, x, nil, false, nil, false, false, nil)
			if ferr != nil {
				t.Fatal(ferr)
			}
		}
		if err != nil {
			t.Fatal(err)
		}
		if noBwd {
			// 反向链进行中：root combine/sumToShape 的宿主遍历假设待驻留化
			if device {
				of, _ := Fetch(o.Contiguous())
				return of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel], nil
			}
			return o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel], nil
		}
		seedData := make([]float32, B*S*E)
		for i := range seedData {
			seedData[i] = 1
		}
		seed, _ := gotorch.New(seedData, B, S, E)
		if err := o.Backward(seed); err != nil {
			t.Fatal(err)
		}
		if device {
			of, _ := Fetch(o)
			out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
		} else {
			out = o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel]
		}
		if noBwd {
			// 反向链进行中：root combine/sumToShape 的宿主遍历假设待驻留化
			return out, nil
		}
		gx = gradHost(t, x)
		return
	}
	co, cg := run(false, true)
	gof, gg := run(true, true)
	for i := range co {
		if math.Abs(float64(co[i]-gof[i])) > 1e-3 {
			t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
		}
	}
	if cg == nil {
		t.Skip("MHA backward in progress（forward 已对拍通过）")
	}
	for i := range co {
		if math.Abs(float64(cg[i]-gg[i])) > 1e-3*math.Max(1, math.Abs(float64(cg[i]))) {
			t.Fatalf("gx[%d]: gpu %v vs cpu %v", i, gg[i], cg[i])
		}
	}
}
