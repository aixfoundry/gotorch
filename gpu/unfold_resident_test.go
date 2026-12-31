package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestUnfoldBackwardResident 驻留链 Unfold 反向（v1 训练链缺口：backward
// 遍历 Data 读驻留梯度 panic/空读）。驻留 loss→Unfold→Backward 链式场景，
// 对拍宿主路径（fp32 容差 2e-5，AGENTS 容差契约）。
func TestUnfoldBackwardResident(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(21))
	xs := randnF32(rng, 2*3*8*8)
	run := func(device bool) []float32 {
		xt, err := gotorch.New(append([]float32(nil), xs...), 2, 3, 8, 8)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if xt, err = Resident(xt); err != nil {
				t.Fatal(err)
			}
		}
		if err := xt.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := xt.Unfold(2, 3, 1) // 重叠窗口（step<size 累加语义）
		if err != nil {
			t.Fatal(err)
		}
		if y, err = y.Unfold(3, 3, 1); err != nil {
			t.Fatal(err)
		}
		total, err := y.Mul(y)
		if err != nil {
			t.Fatal(err)
		}
		sum, err := total.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := sum.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := xt.Grad()
		if g == nil {
			t.Fatal("nil grad")
		}
		out, err := Fetch(g)
		if err != nil {
			t.Fatal(err)
		}
		return out.Impl.Data
	}
	host := run(false)
	dev := run(true)
	if len(host) != len(dev) {
		t.Fatalf("len %d vs %d", len(host), len(dev))
	}
	for i := range host {
		d := host[i] - dev[i]
		if d < -2e-5 || d > 2e-5 {
			t.Fatalf("[%d] host=%v dev=%v", i, host[i], dev[i])
		}
	}
}
