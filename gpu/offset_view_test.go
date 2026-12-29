package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// TestGPUOffsetViewConsumers 驻留 contiguous-offset 视图（Chunk/Narrow 段）
// 喂给内核基址寻址的 GPU 分发（conv / 融合 convBN / BN / pool /
// indexSelect）须先物化：裸读 Dev.Ptr() 会从缓冲基址读错区段。
// 回归：v8n C2f 首块 GPU 前向逐元素错 O(1)（chunk part 直入 3×3 conv）。
func TestGPUOffsetViewConsumers(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(3))
	xd := make([]float32, 1*64*8*8)
	for i := range xd {
		xd[i] = float32(rng.NormFloat64())
	}
	xh, err := gotorch.New(xd, 1, 64, 8, 8)
	if err != nil {
		t.Fatal(err)
	}
	hostParts, err := xh.Chunk(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	partHost := hostParts[1]
	if partHost.Impl.Offset == 0 {
		t.Fatalf("fixture broken: part offset %d", partHost.Impl.Offset)
	}
	partContig := partHost.Contiguous() // host reference values

	cv, err := nn.NewConv2d[float32](32, 32, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	fillParam(cv.Weight(), rng, 0.05)
	fillParam(cv.Bias(), rng, 0.05)

	// 全部宿主参照先算好（want 系列须走宿主路径：Data() 直读）
	want, err := nn.Call(cv, partContig)
	if err != nil {
		t.Fatal(err)
	}

	// offset 视图须在设备侧产生（Resident 对宿主视图按设计物化）：
	// 驻留全量 → Chunk —— 即 C2f/Split 的真实形态
	xDev, err := Resident(xh)
	if err != nil {
		t.Fatal(err)
	}
	devParts, err := xDev.Chunk(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	partDev := devParts[1]
	if partDev.Impl.Offset == 0 || !partDev.Impl.Contig {
		t.Fatalf("fixture broken: resident part offset %d contig %v", partDev.Impl.Offset, partDev.Impl.Contig)
	}
	if err := SwapParamsResident(&cv.Module); err != nil {
		t.Fatal(err)
	}
	got, err := nn.Call(cv, partDev)
	if err != nil {
		t.Fatal(err)
	}
	assertCloseHost(t, "conv3x3 on offset view", want, got)

	// dw conv（v10 RepVGGDW 形态）：offset 视图直入 3×3 depthwise
	dw, err := nn.NewConv2d[float32](32, 32, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 32)
	if err != nil {
		t.Fatal(err)
	}
	fillParam(dw.Weight(), rng, 0.05)
	fillParam(dw.Bias(), rng, 0.05)
	wantDW, err := nn.Call(dw, partContig)
	if err != nil {
		t.Fatal(err)
	}
	if err := SwapParamsResident(&dw.Module); err != nil {
		t.Fatal(err)
	}
	gotDW, err := nn.Call(dw, partDev)
	if err != nil {
		t.Fatal(err)
	}
	assertCloseHost(t, "dw conv on offset view", wantDW, gotDW)

	// maxpool（SPPF 形态）offset 视图
	wantP, err := gotorch.MaxPool2d(partContig, []int{3, 3}, []int{1, 1}, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	gotP, err := gotorch.MaxPool2d(partDev, []int{3, 3}, []int{1, 1}, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	assertCloseHost(t, "maxpool on offset view", wantP, gotP)

	// IndexSelect offset 视图
	idx, err := gotorch.New([]int64{3, 0, 5}, 3)
	if err != nil {
		t.Fatal(err)
	}
	partHostFlat, err := partContig.Reshape(partContig.Numel(), 1)
	if err != nil {
		t.Fatal(err)
	}
	partDevFlat, err := Fetch(partDev)
	if err != nil {
		t.Fatal(err)
	}
	partDevFlatR, err := partDevFlat.Reshape(partDevFlat.Numel(), 1)
	if err != nil {
		t.Fatal(err)
	}
	partDevFlatR2, err := Resident(partDevFlatR)
	if err != nil {
		t.Fatal(err)
	}
	wantI, err := partHostFlat.IndexSelect(0, idx)
	if err != nil {
		t.Fatal(err)
	}
	gotI, err := partDevFlatR2.IndexSelect(0, idx)
	if err != nil {
		t.Fatal(err)
	}
	assertCloseHost(t, "indexSelect on offset view", wantI, gotI)
}

func fillParam(t *gotorch.Tensor[float32], rng *rand.Rand, scale float64) {
	d := t.Data()
	for i := range d {
		d[i] = float32(rng.NormFloat64()) * float32(scale)
	}
}

// assertCloseHost fetches the resident actual and compares elementwise with want.
func assertCloseHost(t *testing.T, what string, want, got *gotorch.Tensor[float32]) {
	t.Helper()
	gh, err := Fetch(got)
	if err != nil {
		t.Fatal(err)
	}
	wd, gd := want.Data(), gh.Data()
	if len(wd) != len(gd) {
		t.Fatalf("%s: numel %d vs %d", what, len(wd), len(gd))
	}
	for i := range wd {
		d := float64(wd[i] - gd[i])
		if d < 0 {
			d = -d
		}
		if d > 1e-4 {
			t.Fatalf("%s: elem %d want %v got %v (maxd %g)", what, i, wd[i], gd[i], d)
		}
	}
}
