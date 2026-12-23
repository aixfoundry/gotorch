package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestUpsampleBilinear2dResidentRoundTrip 双线性驻留 round-trip（与 nearest
// 同款）：fwd+bwd 与宿主逐位一致；驻留 MSE loss 训练链不 panic。
func TestUpsampleBilinear2dResidentRoundTrip(t *testing.T) {
	requireGPU(t)
	const n, c, h, w, oH, oW = 2, 3, 4, 4, 8, 8
	rng := rand.New(rand.NewSource(4))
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
		up, err := xt.UpsampleBilinear2d(oH, oW, false)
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
	// 训练链：驻留 loss → bilinear backward 收驻留 g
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
		up2, err := x2.UpsampleBilinear2d(oH, oW, false)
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

// TestKLDivGPUVsCPU KLDiv GPU vs CPU：batchmean/mean/sum 三归约 loss+梯度
// 对拍（none 回落 CPU）；GPU f32 内核 vs CPU f64 域计算，容差 1e-4 相对。
func TestKLDivGPUVsCPU(t *testing.T) {
	requireGPU(t)
	const n = 256
	rng := rand.New(rand.NewSource(13))
	// input=log-probs（负值），target=概率分布（和为 1，含 0 元素）
	lx := randnF32(rng, n)
	xs := make([]float32, n)
	ys := make([]float32, n)
	for i := range n {
		xs[i] = lx[i] - 4 // 负偏置近似 log-prob
		if i%7 == 0 {
			ys[i] = 0
		} else {
			ys[i] = float32(rng.Float64())
		}
	}
	for _, red := range []string{"batchmean", "mean", "sum"} {
		t.Run(red, func(t *testing.T) {
			run := func(device bool) (loss float64, gx []float32) {
				xt, err := gotorch.New(append([]float32(nil), xs...), n)
				if err != nil {
					t.Fatal(err)
				}
				yt, err := gotorch.New(append([]float32(nil), ys...), n)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					if xt, err = Resident(xt); err != nil {
						t.Fatal(err)
					}
					if yt, err = Resident(yt); err != nil {
						t.Fatal(err)
					}
				}
				if err := xt.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				l, err := gotorch.KLDiv(xt, yt, red)
				if err != nil {
					t.Fatal(err)
				}
				lv, err := l.Item()
				if err != nil {
					t.Fatal(err)
				}
				if err := l.Backward(nil); err != nil {
					t.Fatal(err)
				}
				if device {
					g, err := Fetch(xt.Grad())
					if err != nil {
						t.Fatal(err)
					}
					gx = g.Impl.Data
				} else {
					gx = xt.Grad().Data()
				}
				return float64(lv), gx
			}
			gl, ggx := run(true)
			cl, cgx := run(false)
			if d := math.Abs(gl-cl) / math.Max(1, math.Abs(cl)); d > 1e-4 {
				t.Fatalf("loss gpu %v vs cpu %v (rel %v)", gl, cl, d)
			}
			for i := range ggx {
				d := math.Abs(float64(ggx[i] - cgx[i]))
				if d > 1e-4*math.Max(1, math.Abs(float64(cgx[i]))) {
					t.Fatalf("gx[%d]: gpu %v vs cpu %v", i, ggx[i], cgx[i])
				}
			}
		})
	}
}
