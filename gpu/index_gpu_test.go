package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestIndexSelectGPUVsCPU dim0 行聚集驻留路径：前向 gather + 反向确定性
// scatter-add（重复索引）vs CPU 对拍（2e-5）；重复索引下多次建图反向
// dx 逐位一致（此前走宿主 RT，数值对但每梯度整张量 PCIe 往返）。
func TestIndexSelectGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(47))
	rows, inner := 24, 5
	xs := randnF32(rng, rows*inner)
	num := 40
	idx := make([]int64, num)
	for i := range idx {
		idx[i] = int64(rng.Intn(rows)) // 重复行
	}
	sd := randnF32(rng, num*inner)
	run := func(device bool) (out, dx []float32) {
		x, err := gotorch.New(append([]float32(nil), xs...), rows, inner)
		if err != nil {
			t.Fatal(err)
		}
		ii, err := gotorch.New(append([]int64(nil), idx...), num)
		if err != nil {
			t.Fatal(err)
		}
		seed, err := gotorch.New(append([]float32(nil), sd...), num, inner)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if x, err = Resident(x); err != nil {
				t.Fatal(err)
			}
		}
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		o, err := x.IndexSelect(0, ii)
		if err != nil {
			t.Fatal(err)
		}
		if err := o.Backward(seed); err != nil {
			t.Fatal(err)
		}
		of, err := Fetch(o)
		if err != nil {
			t.Fatal(err)
		}
		out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
		dx = gradHost(t, x)
		return
	}
	cout, cdx := run(false)
	gout, gdx := run(true)
	almostEq2e5(t, "fwd", gout, cout)
	almostEq2e5(t, "dx", gdx, cdx)
	// bit-stability：重复索引 scatter 序不随调度漂移
	for range 3 {
		_, dx2 := run(true)
		for i := range gdx {
			if dx2[i] != gdx[i] {
				t.Fatalf("dx[%d]=%v vs prev %v（scatter 求和序跨 run 漂移）", i, dx2[i], gdx[i])
			}
		}
	}
}

// TestIndexSelectGPUResidentChain 驻留 loss 链：MSELoss 产驻留梯度 →
// IndexSelect 反向 → dx 驻留，数值 vs CPU 链对拍。
func TestIndexSelectGPUResidentChain(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(53))
	rows, inner := 16, 4
	xs := randnF32(rng, rows*inner)
	idx := []int64{3, 3, 0, 7, 3}
	td := randnF32(rng, len(idx)*inner)
	run := func(device bool) (dx []float32) {
		x, _ := gotorch.New(append([]float32(nil), xs...), rows, inner)
		ii, _ := gotorch.New(append([]int64(nil), idx...), len(idx))
		tg, _ := gotorch.New(append([]float32(nil), td...), len(idx), inner)
		if device {
			var err error
			if x, err = Resident(x); err != nil {
				t.Fatal(err)
			}
		}
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		o, err := x.IndexSelect(0, ii)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := gotorch.MseLoss(o, tg, gotorch.ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		return gradHost(t, x)
	}
	cdx := run(false)
	gdx := run(true)
	almostEq2e5(t, "chain dx", gdx, cdx)
}
