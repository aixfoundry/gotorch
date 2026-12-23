package gpu

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestMultiheadAttentionGPUVsCPU MHA 端到端驻留对拍：QKV 投影/scores
// GEMM/softmax/输出投影全部由已接线的 GPU 算子自动组合，(B,S,E) 转置
// 视图返回路径经 Contiguous 逻辑序读取；反向链对比 x 的梯度。
func TestMultiheadAttentionGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(61))
	B, S, E, H := 2, 5, 8, 2
	xs := randnF32(rng, B*S*E)

	run := func(device bool) (out, gx []float32) {
		gotorch.ManualSeed(1)
		initx.SetSeed(1)
		mha, err := nn.NewMultiheadAttentionBatchFirst[float32](E, H, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New(xs, B, S, E)
		if device {
			if err := ToDevice(&mha.Module); err != nil {
				t.Fatal(err)
			}
			xr, err := Resident(x)
			if err != nil {
				t.Fatal(err)
			}
			x = xr
		}
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		o, _, err := mha.Forward(x, x, x, nil, false, nil, false, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		seedData := make([]float32, B*S*E)
		for i := range seedData {
			seedData[i] = 1
		}
		seed, _ := gotorch.New(seedData, B, S, E)
		if err := o.Backward(seed); err != nil {
			t.Fatal(err)
		}
		g := x.Grad()
		if g == nil {
			t.Fatal("x grad is nil")
		}
		// 转置视图须逻辑重排后再读（flat 读法错序）
		oc := o.Contiguous()
		gc := g.Contiguous()
		if device {
			of, ferr := Fetch(oc)
			if ferr != nil {
				t.Fatal(ferr)
			}
			gf, ferr := Fetch(gc)
			if ferr != nil {
				t.Fatal(ferr)
			}
			out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
			gx = gf.Impl.Data[gf.Impl.Offset : gf.Impl.Offset+gf.Impl.Numel]
			return out, gx
		}
		out = oc.Impl.Data[oc.Impl.Offset : oc.Impl.Offset+oc.Impl.Numel]
		gx = gc.Impl.Data[gc.Impl.Offset : gc.Impl.Offset+gc.Impl.Numel]
		fmt.Println("CPU-GX8", gx[:8])
		return out, gx
	}
	co, cg := run(false)
	gof, gg := run(true)
	for i := range co {
		if math.Abs(float64(co[i]-gof[i])) > 1e-3 {
			t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
		}
	}
	for i := range cg {
		if math.Abs(float64(cg[i]-gg[i])) > 1e-3 {
			t.Fatalf("gx[%d]: gpu %v vs cpu %v", i, gg[i], cg[i])
		}
	}
}
