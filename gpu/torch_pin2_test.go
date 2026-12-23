package gpu

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// triPin 钉值数据生成（与 torch oracle 脚本逐式一致）。
func triPin(i int) float32 {
	i = ((i % 17) + 17) % 17
	return float32(i)/16*40 - 30
}

// TestKLDivTorchPin KLDiv 三归约钉值：PyTorch 2.11.0+cu130 生成（175
// 实测 2026-12-24）。input=tri(i)·0.1，target=|tri(i−5)| 归一化分布。
func TestKLDivTorchPin(t *testing.T) {
	const n = 32
	xs := make([]float32, n)
	raw := make([]float32, n)
	ys := make([]float32, n)
	var sum float32
	for i := 0; i < n; i++ {
		xs[i] = triPin(i) * 0.1
		raw[i] = abs32(triPin(i - 5))
		sum += raw[i]
	}
	for i := range ys {
		ys[i] = raw[i] / sum
	}
	type pin struct {
		red   string
		scale float64 // 归约尺度（校验 GPU param 语义）
		loss  float64
		gsum  float64
	}
	pins := []pin{
		{"batchmean", 1.0 / 32, -0.06835152, -0.03125},
		{"mean", 1.0 / 32, -0.06835152, -0.03125},
		{"sum", 1.0, -2.187249, -1},
	}
	for _, p := range pins {
		t.Run(p.red, func(t *testing.T) {
			xt, err := gotorch.New(xs, n)
			if err != nil {
				t.Fatal(err)
			}
			yt, err := gotorch.New(ys, n)
			if err != nil {
				t.Fatal(err)
			}
			if err := xt.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			l, err := gotorch.KLDiv(xt, yt, p.red)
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
			if math.Abs(float64(lv)-p.loss) > 1e-4*math.Max(1, math.Abs(p.loss)) {
				t.Fatalf("loss %v vs torch %v", lv, p.loss)
			}
			if math.Abs(gs-p.gsum) > 1e-4*math.Max(1, math.Abs(p.gsum)) {
				t.Fatalf("gsum %v vs torch %v", gs, p.gsum)
			}
		})
	}
}

func abs32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

// TestUpsampleBilinear2dTorchPin 双线性上采样 fwd+bwd 钉值（torch 2.11.0
// interpolate bilinear align_corners=false，175 实测 2026-12-24）。
func TestUpsampleBilinear2dTorchPin(t *testing.T) {
	tri8 := func(i int) float32 {
		i = ((i % 17) + 17) % 17
		return float32(i)/16*2 - 1
	}
	xs := make([]float32, 16)
	for i := range xs {
		xs[i] = tri8(i) * 0.1
	}
	xt, err := gotorch.New(xs, 1, 1, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := xt.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	up, err := xt.UpsampleBilinear2d(8, 8, false)
	if err != nil {
		t.Fatal(err)
	}
	uf, err := Fetch(up)
	if err != nil {
		t.Fatal(err)
	}
	// 去掉 [1,1] 批/通道维对照 torch 的 (8,8)
	out := uf.Impl.Data
	want := []float32{
		-0.1, -0.096875, -0.090625, -0.084375, -0.078125, -0.07187501, -0.065625, -0.0625,
		-0.08750001, -0.084375, -0.07812499, -0.071875, -0.065625, -0.059375, -0.053125, -0.05,
		-0.0625, -0.059375, -0.053125, -0.046875, -0.040625, -0.034375, -0.028125, -0.025,
		-0.0375, -0.034375, -0.028125, -0.021875, -0.015625, -0.009375, -0.003124999, 0,
		-0.0125, -0.009375, -0.003125001, 0.003125, 0.009375, 0.015625, 0.021875, 0.025,
		0.0125, 0.015625, 0.021875, 0.028125, 0.034375, 0.040625, 0.046875, 0.05,
		0.0375, 0.040625, 0.046875, 0.053125, 0.059375, 0.065625, 0.071875, 0.075,
		0.05, 0.053125, 0.059375, 0.065625, 0.071875, 0.078125, 0.084375, 0.0875,
	}
	for i := range want {
		if math.Abs(float64(out[i]-want[i])) > 1e-5*math.Max(1, math.Abs(float64(want[i]))) {
			t.Fatalf("out[%d]=%v vs torch %v", i, out[i], want[i])
		}
	}
	sd := make([]float32, 64)
	for i := range sd {
		sd[i] = float32(i%5) - 2
	}
	st, err := gotorch.New(sd, 1, 1, 8, 8)
	if err != nil {
		t.Fatal(err)
	}
	if err := up.Backward(st); err != nil {
		t.Fatal(err)
	}
	gf, err := Fetch(xt.Grad())
	if err != nil {
		t.Fatal(err)
	}
	dxWant := []float32{
		-1.4375, 0.125, 0.3125, -1.25,
		0.4375, 0.125, 0, -0.3125,
		-0.5625, 0.0625, -0.0625, 0.5625,
		0.0625, 0.6875, -1, 0.25,
	}
	for i := range dxWant {
		if math.Abs(float64(gf.Impl.Data[i]-dxWant[i])) > 1e-4*math.Max(1, math.Abs(float64(dxWant[i]))) {
			t.Fatalf("dx[%d]=%v vs torch %v", i, gf.Impl.Data[i], dxWant[i])
		}
	}
}
