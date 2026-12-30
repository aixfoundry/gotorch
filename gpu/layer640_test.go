package gpu

// layer640_test.go：640² 逐层 parity 常驻门禁——典型检测主干前段真实几何
// 层链（stem conv k3s2 → conv k3s2 → depthwise+pointwise 段、
// C2f chunk-half 消费、SPPF maxpool 链、上采样 + 跨层 cat）在宿主与设备
// 驻留两条链上同权重同输入逐层对拍。背景：64² probe 几何曾全绿而 640²
// b4 驻留链三处真实内核缺陷叠加偏离（见 docs/benchmarks.md）；本测试把
// 「640² 逐层二分定位」固化为可重复命令：
//
//	CUDA_VISIBLE_DEVICES=<gpu> go test ./gpu -run TestLayerParity640 -v
//
// 容差：逐层 maxRel ≤ 2e-4（conv 重排噪声 + ex2.approx exp 链实测
// ≤1.1e-4）；c2f 段 5e-4（160² b4 conv1x1 链 FMA 重排噪声实测 3.05e-4，
// 与 golden parity matmul 噪声带 3.8e-3 同量级），bitexact 层（cat/
// upsample/pool）用 maxd==0。激活种子固定，
// 权重同源拷贝，双链逐层 Fetch 回宿主比较。

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// layerCase is one 640² stage: a builder producing (module, forward) for
// both chains, plus per-layer tolerance.
type layerStage struct {
	name string
	tol  float64 // relative tolerance (0 = bitexact)
	// build runs the stage on the given input chain; in/out tensors share
	// the weights between host/device runs via fn once per side.
	run func(t *testing.T, x *gotorch.Tensor[float32], w *stageWeights, resident bool) *gotorch.Tensor[float32]
}

// stageWeights carries the fixed random weights so both chains compute the
// same function (copied per side; resident side uploads via module ToDevice).
type stageWeights struct {
	seed int64
}

func randF32Seed(seed int64, n int) []float32 {
	rng := rand.New(rand.NewSource(seed))
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	return v
}

func randPosSeed(seed int64, n int) []float32 {
	rng := rand.New(rand.NewSource(seed))
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64())*0.1 + 1
	}
	return v
}

// setParam copies values into a module parameter/buffer by name.
func setParam640(t *testing.T, mod *nn.Module[float32], name string, v []float32, shape ...int) {
	t.Helper()
	src, err := gotorch.New(v, shape...)
	if err != nil {
		t.Fatal(err)
	}
	for n, p := range mod.Parameters() {
		if n == name {
			if _, err := p.CopyFrom(src); err != nil {
				t.Fatal(err)
			}
			return
		}
	}
	for n, p := range mod.Buffers() {
		if n == name {
			if _, err := p.CopyFrom(src); err != nil {
				t.Fatal(err)
			}
			return
		}
	}
	t.Fatalf("param %q not found", name)
}

// fetchT pulls a tensor to host (no-op for host tensors; Fetch for resident).
func fetchT640(t *testing.T, x *gotorch.Tensor[float32]) []float32 {
	t.Helper()
	h, err := Fetch(x)
	if err != nil {
		t.Fatal(err)
	}
	return h.Impl.Data
}

// convBNsiluStage builds the detection-style Conv block as a raw chain
// (conv→bn(eval)→SiLU) with k/s geometry.
func convBNsiluStage(name string, cin, cout, k, s int, tol float64) layerStage {
	return layerStage{name: name, tol: tol,
		run: func(t *testing.T, x *gotorch.Tensor[float32], w *stageWeights, resident bool) *gotorch.Tensor[float32] {
			cv, err := nn.NewConv2d[float32](cin, cout, [2]int{k, k}, [2]int{s, s}, [2]int{k / 2, k / 2}, [2]int{1, 1}, false, 1)
			if err != nil {
				t.Fatal(err)
			}
			bn, err := nn.NewBatchNorm2d[float32](cout, 0.03, 1e-3)
			if err != nil {
				t.Fatal(err)
			}
			setParam640(t, &cv.Module, "weight", randF32Seed(w.seed, cout*cin*k*k), cout, cin, k, k)
			setParam640(t, &bn.Module, "weight", randF32Seed(w.seed+1, cout), cout)
			setParam640(t, &bn.Module, "bias", randF32Seed(w.seed+2, cout), cout)
			setParam640(t, &bn.Module, "running_mean", randF32Seed(w.seed+3, cout), cout)
			setParam640(t, &bn.Module, "running_var", randPosSeed(w.seed+4, cout), cout)
			if resident {
				root := &nn.Module[float32]{}
				if err := root.RegisterModule("cv", &cv.Module); err != nil {
					t.Fatal(err)
				}
				if err := root.RegisterModule("bn", &bn.Module); err != nil {
					t.Fatal(err)
				}
				if err := SwapParamsResident(root); err != nil {
					t.Fatal(err)
				}
			}
			bn.Train(false)
			y, err := nn.Call(cv, x)
			if err != nil {
				t.Fatal(err)
			}
			y, err = nn.Call(bn, y)
			if err != nil {
				t.Fatal(err)
			}
			y, err = y.SiLU()
			if err != nil {
				t.Fatal(err)
			}
			return y
		}}
}

// TestLayerParity640 pins typical detection-backbone stem real geometry
// (640² b4) host-vs-device
// chain layer by layer: stem → downsample → chunk-half conv (C2f
// shape) → maxpool SPPF chain → upsample + cross cat. Each stage compares
// the resident chain against the host chain under the same weights/inputs.
func TestLayerParity640(t *testing.T) {
	requireGPU(t)
	const b = 4 // real batch
	rng := rand.New(rand.NewSource(640))
	x0 := make([]float32, b*3*640*640)
	for i := range x0 {
		x0[i] = float32(rng.NormFloat64())
	}
	xHost, err := gotorch.New(x0, b, 3, 640, 640)
	if err != nil {
		t.Fatal(err)
	}
	xDev, err := Resident(xHost)
	if err != nil {
		t.Fatal(err)
	}
	w := &stageWeights{seed: 100}

	// stage 1/2: stem conv(3→16, k3 s2) + conv(16→32, k3 s2)（stride 1/2、1/4）
	stages := []struct {
		name string
		st   layerStage
	}{
		{"stem_640_3to16_k3s2", convBNsiluStage("s1", 3, 16, 3, 2, 2e-4)},
		{"down_320_16to32_k3s2", convBNsiluStage("s2", 16, 32, 3, 2, 2e-4)},
	}
	h, d := xHost, xDev
	for _, st := range stages {
		h = st.st.run(t, h, w, false)
		d = st.st.run(t, d, w, true)
		hd, dd := fetchT640(t, h), fetchT640(t, d)
		maxd := sliceMaxDiff(hd, dd)
		if maxd > st.st.tol {
			t.Errorf("layer %s: maxd=%g (tol %g)", st.name, maxd, st.st.tol)
		} else {
			t.Logf("layer %s: ok maxd=%g", st.name, maxd)
		}
	}
	// stage 3: C2f 式 cv1 shape — chunk-half view consumption at 160² b4
	// (channel 32 split halves feeding two 1×1 convs = C2f-style cv1/ccf paths).
	hh, err := h.Chunk(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	dd2, err := d.Chunk(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	c2fStage := convBNsiluStage("c2f_half", 16, 32, 1, 1, 5e-4)
	hc := c2fStage.run(t, hh[1], w, false)
	dc := c2fStage.run(t, dd2[1], w, true)
	// hc 是宿主 Chunk 视图：Fetch 对宿主张量是 no-op，取到的是基存储
	// 数据（Offset 未应用）——先 Clone 物化视图为连续值再取数。
	hd, ddc := fetchT640(t, hc.Clone()), fetchT640(t, dc)
	if maxd := sliceMaxDiff(hd, ddc); maxd > 5e-4 {
		t.Errorf("layer c2f_chunk_half: maxd=%g", maxd)
	} else {
		t.Logf("layer c2f_chunk_half: ok maxd=%g", maxd)
	}
	// stage 4: SPPF 内核 — maxpool k5 s1 p2 链（SPPF 的 m1/m2/m3 同核）
	// + stage 5: nearest 上采样 ×2 + 跨层 cat（位级层）。
	const (
		ch  = 32
		hw5 = 160
	)
	ph, err := gotorch.New(randF32Seed(77, b*ch*hw5*hw5), b, ch, hw5, hw5)
	if err != nil {
		t.Fatal(err)
	}
	pd, err := Resident(ph)
	if err != nil {
		t.Fatal(err)
	}
	hp, err := ph.MaxPool2d([]int{5, 5}, []int{1, 1}, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	dp, err := pd.MaxPool2d([]int{5, 5}, []int{1, 1}, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	hpd, dpd := fetchT640(t, hp), fetchT640(t, dp)
	if maxd := sliceMaxDiff(hpd, dpd); maxd != 0 {
		t.Errorf("layer sppf_maxpool5: maxd=%g (want bitexact)", maxd)
	} else {
		t.Logf("layer sppf_maxpool5: ok bitexact")
	}
	hu, err := ph.UpsampleNearest2d(320, 320)
	if err != nil {
		t.Fatal(err)
	}
	du, err := pd.UpsampleNearest2d(320, 320)
	if err != nil {
		t.Fatal(err)
	}
	hud := fetchT640(t, hu)
	dud := fetchT640(t, du)
	if maxd := sliceMaxDiff(hud, dud); maxd != 0 {
		t.Errorf("layer upsample_x2: maxd=%g (want bitexact)", maxd)
	} else {
		t.Logf("layer upsample_x2: ok bitexact")
	}
	// 跨层 cat（lane A 的 cat 场景）：cat 的非拼接维须全等——上采样
	// 输出 320² 与池化 160² 的 H/W 不同不能直接拼（43cb518 初版误把
	// 两者拼到一起）；这里把池化段上采样到同 320² 再通道拼接（检测颈
	// skip 语义：up 与 skip 同分辨率）。
	hpu, err := hp.UpsampleNearest2d(320, 320)
	if err != nil {
		t.Fatal(err)
	}
	dpu, err := dp.UpsampleNearest2d(320, 320)
	if err != nil {
		t.Fatal(err)
	}
	hcat, err := hpu.Cat([]*gotorch.Tensor[float32]{hu}, 1)
	if err != nil {
		t.Fatal(err)
	}
	dcat, err := dpu.Cat([]*gotorch.Tensor[float32]{du}, 1)
	if err != nil {
		t.Fatal(err)
	}
	hcd := fetchT640(t, hcat)
	dcd := fetchT640(t, dcat)
	if maxd := sliceMaxDiff(hcd, dcd); maxd != 0 {
		t.Errorf("layer cat_pool_up: maxd=%g (want bitexact)", maxd)
	} else {
		t.Logf("layer cat_pool_up: ok bitexact")
	}
}

func sliceMaxDiff(a, c []float32) float64 {
	maxd := 0.0
	for i := range a {
		if d := math.Abs(float64(a[i]) - float64(c[i])); d > maxd {
			maxd = d
		}
	}
	return maxd
}
