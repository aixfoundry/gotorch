package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestMultiheadAttentionGPUVsCPU MHA 端到端驻留前向对拍：QKV 投影/scores
// GEMM/softmax/输出投影全部由已接线的 GPU 算子自动组合，(B,S,E) 转置
// 视图返回路径经 Contiguous 逻辑序读取。
// 反向链未测：root combine/sumToShape 宿主遍历驻留化待做（见计划文件）。
func TestMultiheadAttentionGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(61))
	B, S, E, H := 2, 5, 8, 2
	xs := randnF32(rng, B*S*E)

	run := func(device bool) []float32 {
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
		// 转置视图须逻辑重排后再读（flat 读法错序）
		oc := o.Contiguous()
		if device {
			of, ferr := Fetch(oc)
			if ferr != nil {
				t.Fatal(ferr)
			}
			return of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
		}
		return oc.Impl.Data[oc.Impl.Offset : oc.Impl.Offset+oc.Impl.Numel]
	}
	co := run(false)
	gof := run(true)
	for i := range co {
		if math.Abs(float64(co[i]-gof[i])) > 1e-3 {
			t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
		}
	}
}
