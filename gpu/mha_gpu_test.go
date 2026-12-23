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
// softmax/输出投影全部由已接线的 GPU 算子自动组合。
// 当前闭环：前向逐元素对拍 ✓。反向链待 root combine/sumToShape 驻留化；
// 转置视图 Contiguous/Fetch 的缓冲生命周期专项见计划文件。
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
		if device {
			of, ferr := Fetch(o.Contiguous())
			if ferr != nil {
				t.Fatal(ferr)
			}
			out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
		} else {
			oc := o.Contiguous() // 转置视图须逻辑重排后再读（flat 读法错序）
			out = oc.Impl.Data[oc.Impl.Offset : oc.Impl.Offset+oc.Impl.Numel]
		}
		// 反向链进行中：root combine/sumToShape 的宿主遍历假设待驻留化，
		// 转置视图 Contiguous/Fetch 缓冲生命周期专项未收口
		return out, nil
	}
	co, _ := run(false)
	gof, _ := run(true)
	for i := range co {
		if math.Abs(float64(co[i]-gof[i])) > 1e-3 {
			t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
		}
	}
	t.Skip("MHA backward in progress（forward 已逐元素对拍通过）")
}
