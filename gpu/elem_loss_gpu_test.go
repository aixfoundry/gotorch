package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// 逐元素损失族（bce_with_logits / l1 / smooth_l1 / huber）GPU 路径对拍：
// 驻留 vs 宿主各跑 loss+Backward(nil)，loss 与输入梯度一致性断言；
// 另有 torch 2.11.0+cu130 钉值测试（175 实测写死，来源见用例注释）。

func elemLossCases() []struct {
	name string
	run  func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
} {
	return []struct {
		name string
		run  func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	}{
		{"bce_with_logits", func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.BceWithLogitsLoss(x, y, gotorch.ReduceMean)
		}},
		{"bce", func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.BceLoss(x, y, nil, gotorch.ReduceMean)
		}},
		{"bce_none", func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.BceLoss(x, y, nil, gotorch.ReduceNone)
		}},
		{"l1", func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.L1Loss(x, y, gotorch.ReduceMean)
		}},
		{"smooth_l1", func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.SmoothL1Loss(x, y, 1.0, gotorch.ReduceMean)
		}},
		{"smooth_l1_beta0", func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.SmoothL1Loss(x, y, 0, gotorch.ReduceMean)
		}},
		{"huber", func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.HuberLoss(x, y, 1.0, gotorch.ReduceMean)
		}},
	}
}

func TestElemLossGPUVsCPU(t *testing.T) {
	requireGPU(t)
	const n = 1024
	rng := rand.New(rand.NewSource(7))
	// x 幅度放大以覆盖 BCE 的溢出保护分支（|x|>20）
	xs := randnF32(rng, n)
	for i := range n {
		xs[i] *= 2
	}
	ys := randnF32(rng, n)
	ys01 := make([]float32, n)
	for i := range n {
		if rng.Float64() < 0.5 {
			ys01[i] = 0
		} else {
			ys01[i] = 1
		}
	}
	pick := func(name string) []float32 {
		if name == "bce_with_logits" {
			return ys01
		}
		if name == "bce" || name == "bce_none" {
			// 概率侧：σ(xs)∈(0,1)，label 0/1
			p := make([]float32, len(xs))
			for i, v := range xs {
				p[i] = float32(1 / (1 + math.Exp(-float64(v))))
			}
			return p
		}
		return ys
	}
	for _, tc := range elemLossCases() {
		t.Run(tc.name, func(t *testing.T) {
			run := func(device bool) (loss float64, gx []float32) {
				// bce 概率侧：输入张量本身取 σ(xs)（CPU 路径校验 [0,1]）
				in := xs
				if tc.name == "bce" || tc.name == "bce_none" {
					p := make([]float32, len(xs))
					for i, v := range xs {
						p[i] = float32(1 / (1 + math.Exp(-float64(v))))
					}
					in = p
				}
				xt, err := gotorch.New(append([]float32(nil), in...), n)
				if err != nil {
					t.Fatal(err)
				}
				yv := pick(tc.name)
				yt, err := gotorch.New(append([]float32(nil), yv...), n)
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
				l, err := tc.run(xt, yt)
				if err != nil {
					t.Fatal(err)
				}
				// ReduceNone 输出为逐元素张量：以 sum 为对标量
				lsum := l
				if tc.name == "bce_none" {
					if lsum, err = l.Sum(); err != nil {
						t.Fatal(err)
					}
				}
				lv, err := lsum.Item()
				if err != nil {
					t.Fatal(err)
				}
				// ReduceNone 需显式 seed（ones）；对标 sum 一致
				if tc.name == "bce_none" {
					seed, err := gotorch.Ones[float32](l.Shape()...)
					if err != nil {
						t.Fatal(err)
					}
					if err := l.Backward(seed); err != nil {
						t.Fatal(err)
					}
				} else if err := l.Backward(nil); err != nil {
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
			if d := math.Abs(gl-cl) / math.Max(math.Abs(gl), math.Abs(cl)); d > 1e-4 {
				t.Fatalf("loss gpu %v vs cpu %v (rel %v)", gl, cl, d)
			}
			maxDiff("gx", t, ggx, cgx)
		})
	}
}

func TestLogSoftmaxBackwardGPUVsCPU(t *testing.T) {
	requireGPU(t)
	const m, n = 16, 64
	rng := rand.New(rand.NewSource(11))
	xs := randnF32(rng, m*n)
	seed := make([]float32, m*n)
	for i := range seed {
		seed[i] = float32(rng.NormFloat64())
	}
	run := func(device bool) (out []float32, dx []float32) {
		xt, err := gotorch.New(append([]float32(nil), xs...), m, n)
		if err != nil {
			t.Fatal(err)
		}
		st, err := gotorch.New(append([]float32(nil), seed...), m, n)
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
		lsm, err := xt.LogSoftmax(-1)
		if err != nil {
			t.Fatal(err)
		}
		var od []float32
		if device {
			f, err := Fetch(lsm)
			if err != nil {
				t.Fatal(err)
			}
			od = f.Impl.Data
		} else {
			od = lsm.Data()
		}
		out = append([]float32(nil), od...)
		if err := lsm.Backward(st); err != nil {
			t.Fatal(err)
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
	maxDiff("lsm out", t, gout, cout)
	maxDiff("lsm dx", t, gdx, cdx)
}

// TestElemLossTorchPin 钉值：数据 x[i]=tri(i)（±30 覆盖溢出分支），y 取
// {0,1}（bce）/ y2=tri(i-3)·0.5（其余）。期望值由 PyTorch 2.11.0+cu130
// 生成（175 实测 2026-12-23，mean reduction，backward seed=ones）。
func TestElemLossTorchPin(t *testing.T) {
	const n = 32
	tri := func(i int) float32 {
		i = ((i % 17) + 17) % 17
		return float32(i)/16*40 - 30
	}
	xs := make([]float32, n)
	ys01 := make([]float32, n)
	y2 := make([]float32, n)
	for i := range n {
		xs[i] = tri(i)
		ys01[i] = float32(i % 2)
		y2[i] = tri(i-3) * 0.5
	}
	type pin struct {
		name string
		y    []float32
		run  func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
		loss float64
		gsum float64
	}
	// 期望值占位：首次在 GPU 机上与 torch 对拍后写死（见提交说明）。
	pins := []pin{
		{"bce", ys01, func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.BceWithLogitsLoss(x, y, gotorch.ReduceMean)
		}, 6.694704, -0.281231},
		{"l1", y2, func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.L1Loss(x, y, gotorch.ReduceMean)
		}, 9.179688, -0.1875},
		{"smooth_l1", y2, func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.SmoothL1Loss(x, y, 1.0, gotorch.ReduceMean)
		}, 8.710938, -0.1875},
		{"huber", y2, func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.HuberLoss(x, y, 1.0, gotorch.ReduceMean)
		}, 8.710938, -0.1875},
	}
	for _, p := range pins {
		t.Run(p.name, func(t *testing.T) {
			xt, err := gotorch.New(xs, n)
			if err != nil {
				t.Fatal(err)
			}
			yt, err := gotorch.New(append([]float32(nil), p.y...), n)
			if err != nil {
				t.Fatal(err)
			}
			if err := xt.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			l, err := p.run(xt, yt)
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
			gd := xt.Grad().Data()
			var gs float64
			for _, v := range gd {
				gs += float64(v)
			}
			if math.Abs(float64(lv)-p.loss) > 1e-3*math.Max(1, math.Abs(p.loss)) {
				t.Fatalf("loss %v vs torch pin %v", lv, p.loss)
			}
			if math.Abs(gs-p.gsum) > 1e-3*math.Max(1, math.Abs(p.gsum)) {
				t.Fatalf("gsum %v vs torch pin %v", gs, p.gsum)
			}
		})
	}
}

// TestLogSoftmaxBackwardTorchPin 钉值：x[m,n] 数据 x[i][j]=tri(i*8+j)·0.05，
// seed[i][j]=float32((i*8+j)%5)−2；期望值 torch 2.11.0+cu130（175，2026-12-23）。
func TestLogSoftmaxBackwardTorchPin(t *testing.T) {
	const m, n = 4, 8
	tri := func(i int) float32 {
		i = ((i % 17) + 17) % 17
		return float32(i)/16*2 - 1
	}
	xs := make([]float32, m*n)
	sd := make([]float32, m*n)
	for i := range xs {
		xs[i] = tri(i) * 0.05
		sd[i] = float32(i%5) - 2
	}
	xt, err := gotorch.New(xs, m, n)
	if err != nil {
		t.Fatal(err)
	}
	st, err := gotorch.New(sd, m, n)
	if err != nil {
		t.Fatal(err)
	}
	if err := xt.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	lsm, err := xt.LogSoftmax(-1)
	if err != nil {
		t.Fatal(err)
	}
	if err := lsm.Backward(st); err != nil {
		t.Fatal(err)
	}
	dx := xt.Grad().Data()
	// 期望值：torch 2.11.0+cu130 钉值（175 实测 2026-12-23）
	var want [32]float32 = [32]float32{
		-1.633152, -0.6308517, 0.3714627, 1.373792, 2.376135, -1.621507, -0.6191337, 0.3832542,
		0.8777173, 1.876951, -2.123821, -1.124597, -0.1253784, 0.8738356, 1.873044, -2.127751,
		-1, 0, 1, 2, -2, -1, 0, 1,
		2.122283, -1.876951, -0.8761791, 0.1245972, 1.125378, 2.126164, -1.873044, -0.8722486,
	}
	for i := range want {
		if math.Abs(float64(dx[i]-want[i])) > 1e-4 {
			t.Fatalf("dx[%d]=%v vs torch pin %v", i, dx[i], want[i])
		}
	}
}
