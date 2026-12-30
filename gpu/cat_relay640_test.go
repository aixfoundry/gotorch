package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// TestCatChunkView640 驻留 Cat 的通道切片宿主中转钉：v8/v10 C2f 在真实
// 640² 几何（batch>1、stride 多级）下，chunk 半视图的区间按 n 交错于基
// 缓冲——fetchHostImpl 裸读基址曾整段拿错（64²/b=1 视图恰为连续前缀，
// 探针全绿漏放）。回归钉：b=1/2/4、[b,32,160,160]→chunk→Cat 与宿主逐位对拍。
func TestCatChunkView640(t *testing.T) {
	requireGPU(t)
	for _, b := range []int{1, 2, 4} {
		const c, hw = 32, 160 * 160
		rng := rand.New(rand.NewSource(int64(100 + b)))
		rand2 := func(n int) []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rng.NormFloat64())
			}
			return v
		}
		hh, err := gotorch.New(rand2(b*c*hw), b, c, 160, 160)
		if err != nil {
			t.Fatal(err)
		}
		yh, err := gotorch.New(rand2(b*16*hw), b, 16, 160, 160)
		if err != nil {
			t.Fatal(err)
		}
		// 宿主参照
		partsH, err := hh.Chunk(2, 1)
		if err != nil {
			t.Fatal(err)
		}
		want, err := partsH[0].Cat([]*gotorch.Tensor[float32]{partsH[1], yh}, 1)
		if err != nil {
			t.Fatal(err)
		}
		// 驻留路径
		hr, err := Resident(hh)
		if err != nil {
			t.Fatal(err)
		}
		yr, err := Resident(yh)
		if err != nil {
			t.Fatal(err)
		}
		partsD, err := hr.Chunk(2, 1)
		if err != nil {
			t.Fatal(err)
		}
		if b > 1 && partsD[1].Impl.Contig {
			t.Fatalf("b=%d: chunk half unexpectedly contiguous (pin ineffective)", b)
		}
		if b == 1 && !partsD[1].Impl.Contig {
			t.Fatal("b=1: chunk half unexpectedly strided (D2D short-circuit expected)")
		}
		gotT, err := partsD[0].Cat([]*gotorch.Tensor[float32]{partsD[1], yr}, 1)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Fetch(gotT)
		if err != nil {
			t.Fatal(err)
		}
		w, g := want.Impl.Data[want.Impl.Offset:want.Impl.Offset+want.Impl.Numel], got.Data()
		if len(w) != len(g) {
			t.Fatalf("b=%d: len %d vs %d", b, len(w), len(g))
		}
		maxd, at := 0.0, -1
		for i := range w {
			if d := math.Abs(float64(w[i]) - float64(g[i])); d > maxd {
				maxd, at = d, i
			}
		}
		if maxd != 0 {
			t.Errorf("b=%d resident cat of chunk views: maxd=%v at %d (got %v want %v)",
				b, maxd, at, g[at], w[at])
		}
	}
}

// TestConvBNSiluChunkInput 融合 conv+BN+SiLU 推理路径吃切片视图的钉：
// b>1 时 chunk 半为 strided 视图，融合分发曾硬报 "must be contiguous"
// （640² b4 前向在 chunk-cat 层曾断，回归）；修为设备侧物化，数值与逐层链一致。
func TestConvBNSiluChunkInput(t *testing.T) {
	requireGPU(t)
	const b, cin, cout, s = 4, 16, 32, 160 // C2f 式 chunk 半视图的真实几何（cv1 消费 16 通道半段）
	rng := rand.New(rand.NewSource(7))
	rand2 := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	xv, wv, gv, bv := rand2(b*2*cin*s*s), rand2(cout*cin), rand2(cout), rand2(cout)
	mv, rv := rand2(cout), rand2(cout)
	for i := range rv {
		rv[i] = float32(rng.NormFloat64())*0.1 + 1
	}
	mk := func() (*nn.Conv2d[float32], *nn.BatchNorm2d[float32]) {
		cv, err := nn.NewConv2d[float32](cin, cout, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 1)
		if err != nil {
			t.Fatal(err)
		}
		bn, err := nn.NewBatchNorm2d[float32](cout, 0.03, 1e-3)
		if err != nil {
			t.Fatal(err)
		}
		cp := func(mod *nn.Module[float32], name string, v []float32, shape ...int) {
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
		cp(&cv.Module, "weight", wv, cout, cin, 1, 1)
		cp(&bn.Module, "weight", gv, cout)
		cp(&bn.Module, "bias", bv, cout)
		cp(&bn.Module, "running_mean", mv, cout)
		cp(&bn.Module, "running_var", rv, cout)
		return cv, bn
	}
	cvH, bnH := mk()
	cvD, bnD := mk()
	root := &nn.Module[float32]{}
	if err := root.RegisterModule("cv", &cvD.Module); err != nil {
		t.Fatal(err)
	}
	if err := root.RegisterModule("bn", &bnD.Module); err != nil {
		t.Fatal(err)
	}
	if err := SwapParamsResident(root); err != nil {
		t.Fatal(err)
	}
	xh, err := gotorch.New(xv, b, 2*cin, s, s)
	if err != nil {
		t.Fatal(err)
	}
	// 宿主参照：conv→bn(eval)→SiLU 逐层（融合路径的数学等价物），吃宿主 chunk 视图
	partsH, err := xh.Chunk(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	hConv, err := nn.Call(cvH, partsH[1])
	if err != nil {
		t.Fatal(err)
	}
	bnH.Train(false)
	hBn, err := nn.Call(bnH, hConv)
	if err != nil {
		t.Fatal(err)
	}
	hOut, err := hBn.SiLU()
	if err != nil {
		t.Fatal(err)
	}
	hh, err := Fetch(hOut)
	if err != nil {
		t.Fatal(err)
	}
	// 驻留：chunk 视图（b 半段，offset≠0）→ 融合路径
	xr, err := Resident(xh)
	if err != nil {
		t.Fatal(err)
	}
	parts, err := xr.Chunk(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	bnD.Train(false)
	gOut, _, err := nn.ConvBNSiluForward(cvD, bnD, parts[1])
	if err != nil {
		t.Fatal(err)
	}
	if gOut == nil {
		t.Fatal("fused path not handled on resident input")
	}
	got, err := Fetch(gOut)
	if err != nil {
		t.Fatal(err)
	}
	w, g := hh.Data(), got.Data()
	maxd := 0.0
	for i := range w {
		if d := math.Abs(float64(w[i]) - float64(g[i])); d > maxd {
			maxd = d
		}
	}
	if maxd > 2e-5 {
		t.Errorf("fused conv+BN+SiLU on chunk view b=%d: maxd=%v", b, maxd)
	}
}

// TestFetchStridedView strided 驻留视图 Fetch 钉：fetchStrided 的逐 run
// 行走曾以 run 维当循环维（入口 dd=r-1 落在 run 区内、sib 用 run 后空积）
// ——r≥3 视图 D2H 整体错位（检测 head DFL transpose 视图复现）。
func TestFetchStridedView(t *testing.T) {
	requireGPU(t)
	for _, shape := range [][]int{{4, 4, 8400}, {3, 5, 7}, {2, 3, 4, 5}} {
		numel := 1
		for _, d := range shape {
			numel *= d
		}
		rng := rand.New(rand.NewSource(int64(numel)))
		v := make([]float32, numel)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		h, err := gotorch.New(v, shape...)
		if err != nil {
			t.Fatal(err)
		}
		// 宿主参照：通道前半视图（stride 非紧凑）
		parts, err := h.Chunk(2, 1)
		if err != nil {
			t.Fatal(err)
		}
		ref := parts[1].Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		hr, err := Resident(h)
		if err != nil {
			t.Fatal(err)
		}
		pd, err := hr.Chunk(2, 1)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Fetch(pd[1])
		if err != nil {
			t.Fatal(err)
		}
		w, g := ref.Data(), got.Data()
		if len(w) != len(g) {
			t.Fatalf("%v: len %d vs %d", shape, len(w), len(g))
		}
		for i := range w {
			if w[i] != g[i] {
				t.Fatalf("%v: element %d: %v vs %v", shape, i, g[i], w[i])
			}
		}
	}
}
