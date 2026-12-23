package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestEmbeddingGPUVsCPU 前向 gather + 反向 scatter-add vs CPU。
func TestEmbeddingGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(41))
	V, D, num := 10, 6, 16
	ws := randnF32(rng, V*D)
	idx := make([]int64, num)
	for i := range idx {
		idx[i] = int64(rng.Intn(V)) // 允许重复行（scatter-add 累加语义）
	}
	gs := randnF32(rng, num*D)
	run := func(device bool) (out, dw []float32) {
		w, _ := gotorch.New(ws, V, D)
		ii, _ := gotorch.New(idx, num)
		if device {
			wr, err := Resident(w)
			if err != nil {
				t.Fatal(err)
			}
			w = wr
		}
		if err := w.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		o, err := w.Embedding(ii)
		if err != nil {
			t.Fatal(err)
		}
		r, _ := gotorch.New(gs, num, D)
		if err := o.Backward(r); err != nil {
			t.Fatal(err)
		}
		if device {
			of, _ := Fetch(o)
			out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
		} else {
			out = o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel]
		}
		dw = gradHost(t, w)
		return
	}
	co, cdw := run(false)
	gof, gdw := run(true)
	for i := range co {
		if math.Abs(float64(co[i]-gof[i])) > 1e-5 {
			t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
		}
	}
	for i := range cdw {
		if math.Abs(float64(cdw[i]-gdw[i])) > 1e-4*math.Max(1, math.Abs(float64(cdw[i]))) {
			t.Fatalf("dw[%d]: gpu %v vs cpu %v", i, gdw[i], cdw[i])
		}
	}
	// 重复索引行累加校验：CPU dW 与 GPU dW 已逐元素对拍，重复行天然覆盖
}
