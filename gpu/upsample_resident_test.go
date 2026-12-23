package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestUpsampleNearest2dResidentRoundTrip 驻留 round-trip（e377a55 引入、
// 本测试驱动补全反向）：前向+反向与宿主路径逐位一致；链路
// loss(驻留)→upsample backward 必须接受驻留上游梯度（e377a55 初版在此
// panic——只修了前向）。
func TestUpsampleNearest2dResidentRoundTrip(t *testing.T) {
	requireGPU(t)
	const n, c, h, w, oH, oW = 2, 3, 4, 4, 8, 8
	rng := rand.New(rand.NewSource(3))
	xs := randnF32(rng, n*c*h*w)
	seed := make([]float32, n*c*oH*oW)
	for i := range seed {
		seed[i] = float32(rng.NormFloat64())
	}
	run := func(device bool) (out, dx []float32) {
		xt, err := gotorch.New(append([]float32(nil), xs...), n, c, h, w)
		if err != nil {
			t.Fatal(err)
		}
		st, err := gotorch.New(append([]float32(nil), seed...), n, c, oH, oW)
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
		up, err := xt.UpsampleNearest2d(oH, oW)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			f, err := Fetch(up)
			if err != nil {
				t.Fatal(err)
			}
			out = f.Impl.Data
		} else {
			out = up.Data()
		}
		if err := up.Backward(st); err != nil {
			t.Fatalf("backward: %v", err)
		}
		if device {
			g, err := Fetch(xt.Grad())
			if err != nil {
				t.Fatal(err)
			}
			dx = g.Impl.Data
		} else {
			dx = xt.Grad().Data()
		}
		return out, dx
	}
	gout, gdx := run(true)
	cout, cdx := run(false)
	for i := range gout {
		if gout[i] != cout[i] {
			t.Fatalf("out[%d]: %v vs %v", i, gout[i], cout[i])
		}
	}
	for i := range gdx {
		if gdx[i] != cdx[i] {
			t.Fatalf("dx[%d]: %v vs %v", i, gdx[i], cdx[i])
		}
	}

	// 训练链：驻留 MSE loss → upsample backward 收驻留 g（初版在此 panic）。
	// GPU 链与 CPU 链对拍（MSE GPU 融合内核累加序不同，容差 1e-5 相对）。
	chain := func(device bool) []float32 {
		x2, err := gotorch.New(append([]float32(nil), xs...), n, c, h, w)
		if err != nil {
			t.Fatal(err)
		}
		tz, err := gotorch.New(make([]float32, n*c*oH*oW), n, c, oH, oW)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if x2, err = Resident(x2); err != nil {
				t.Fatal(err)
			}
			if tz, err = Resident(tz); err != nil {
				t.Fatal(err)
			}
		}
		if err := x2.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		up2, err := x2.UpsampleNearest2d(oH, oW)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := gotorch.MseLoss[float32](up2, tz, gotorch.ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatalf("chained backward: %v", err)
		}
		if device {
			g, err := Fetch(x2.Grad())
			if err != nil {
				t.Fatal(err)
			}
			return g.Impl.Data
		}
		return x2.Grad().Data()
	}
	cg := chain(false)
	gg := chain(true)
	for i := range gg {
		d := float64(gg[i]) - float64(cg[i])
		if d < 0 {
			d = -d
		}
		if d > 1e-5*math.Max(1, math.Abs(float64(cg[i]))) {
			t.Fatalf("chained dx[%d]: gpu %v vs cpu %v", i, gg[i], cg[i])
		}
	}
}
