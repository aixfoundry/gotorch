package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 最小 probe：β 分段 GEMM 链 capture+replay vs eager 宿主参照。
// 形状取 stem dW 同构：m=16, n=144(kg), k=25600 分 7 段（kCap=4096）。
// 三段式：eager 跑一遍（x 同值）→ CaptureGraph 跑同链 → replay 对拍。
func TestBetaChainCaptureProbe(t *testing.T) {
	requireGPU(t)
	// stem dW 同形状：b=4, cIn=3, 640², s2 → ohw=320², k=25600 → 7 段 β 链
	geo := ConvGeometry{B: 4, CIn: 3, H: 640, W: 640, COut: 16, KH: 3, KW: 3, SH: 2, SW: 2, PH: 1, PW: 1}
	geo.OH = (geo.H-geo.KH+2*geo.PH)/geo.SH + 1
	geo.OW = (geo.W-geo.KW+2*geo.PW)/geo.SW + 1
	rng := rand.New(rand.NewSource(9))
	xh := randnF32(rng, geo.B*geo.CIn*geo.H*geo.W)
	gh := randnF32(rng, geo.B*geo.COut*geo.OH*geo.OW)
	wh := randnF32(rng, geo.COut*geo.CIn*geo.KH*geo.KW)
	// capture：独立缓冲重跑同函数
	xd2, _ := Resident(must1(gotorch.New(xh, geo.B, geo.CIn, geo.H, geo.W)))
	wd2, _ := Resident(must1(gotorch.New(wh, geo.COut, geo.CIn, geo.KH, geo.KW)))
	gd2, _ := Resident(must1(gotorch.New(gh, geo.B, geo.COut, geo.OH, geo.OW)))
	// capture 后读回 dw（capture 遍产出的 arena 常驻）——需要 hook：
	// CaptureShared 不返回 dw；改用【产出后即时 Fetch】不可行（窗内）。
	// 改：capture 遍 Backward 后的 dw 由 Conv2DBackward 返回（闭包捕获）。
	preArena, aerr := igpu.NewArenaForCapture(3 << 30)
	if aerr != nil {
		t.Fatal(aerr)
	}
	t.Cleanup(func() { _ = preArena.Release() })
	var dwCap *gotorch.Tensor[float32]
	ge2, err := igpu.CaptureShared(0, preArena, func() error {
		var err error
		_, dwCap, _, err = Conv2DBackward(xd2, wd2, gd2, geo, false)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ge2.Free() })
	if err := ge2.Launch(); err != nil {
		t.Fatal(err)
	}
	if err := igpu.Sync(); err != nil {
		t.Fatal(err)
	}
	dwf, err := Fetch(dwCap)
	if err != nil {
		t.Fatal(err)
	}
	dw2h := dwf.Impl.Data[dwf.Impl.Offset : dwf.Impl.Offset+dwf.Impl.Numel]

	// eager 参照（capture 后跑，隔离窗前分配）
	xd, _ := Resident(must1(gotorch.New(xh, geo.B, geo.CIn, geo.H, geo.W)))
	wd, _ := Resident(must1(gotorch.New(wh, geo.COut, geo.CIn, geo.KH, geo.KW)))
	gd, _ := Resident(must1(gotorch.New(gh, geo.B, geo.COut, geo.OH, geo.OW)))
	dx1, dw1, _, err := Conv2DBackward(xd, wd, gd, geo, false)
	if err != nil {
		t.Fatal(err)
	}
	_ = dx1
	dw1f, err := Fetch(dw1)
	if err != nil {
		t.Fatal(err)
	}
	dw1h := dw1f.Impl.Data[dw1f.Impl.Offset : dw1f.Impl.Offset+dw1f.Impl.Numel]
	bad2 := 0
	for i := range dw1h {
		d := float64(dw2h[i]) - float64(dw1h[i])
		if d < 0 {
			d = -d
		}
		if d > 1e-2 {
			bad2++
		}
	}
	t.Logf("dw capture-vs-eager bad=%d/%d", bad2, len(dw1h))
	if bad2 > 0 {
		t.Fail()
	}
}
