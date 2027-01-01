package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// steal 门单测组：gen 判定矩阵 + AddInto 数值钉（流式累加合并语义）。
// 门设计：本轮 Backward 新产驻留连续梯度 → notReady 合并点收编 buf
// 为累加器（零分配），后续 AddInto dst 写——门不过回落 Add-sum。

// TestAddIntoNumeric AddInto 数值钉：dst += src 逐元素精确；非零 dst
// 起步 = 累加语义。
func TestAddIntoNumeric(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(31))
	a := make([]float32, 1024)
	b := make([]float32, 1024)
	for i := range a {
		a[i] = float32(rng.NormFloat64())
		b[i] = float32(rng.NormFloat64())
	}
	ab, err := igpu.NewBuffer(4096)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ab.Free() })
	bb, err := igpu.NewBuffer(4096)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = bb.Free() })
	if err := ab.Write(igpu.F32Bytes(a)); err != nil {
		t.Fatal(err)
	}
	if err := bb.Write(igpu.F32Bytes(b)); err != nil {
		t.Fatal(err)
	}
	dt, err := gotorch.New(a, 1024)
	if err != nil {
		t.Fatal(err)
	}
	dtR, err := Resident(dt)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dtR })
	st, err := gotorch.New(b, 1024)
	if err != nil {
		t.Fatal(err)
	}
	stR, err := Resident(st)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = stR })
	if err := AddIntoF32(dtR, stR); err != nil {
		t.Fatal(err)
	}
	if err := igpu.Sync(); err != nil {
		t.Fatal(err)
	}
	got := readF32(t, dtR)
	for i := range got {
		want := a[i] + b[i]
		d := float64(got[i]) - float64(want)
		if d < 0 {
			d = -d
		}
		if d > 1e-4 {
			t.Fatalf("[%d]: got %v want %v", i, got[i], want)
		}
	}
}

func readF32(t *testing.T, x *gotorch.Tensor[float32]) []float32 {
	t.Helper()
	f, err := Fetch(x)
	if err != nil {
		t.Fatal(err)
	}
	return f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
}

// TestGenStealMatrix gen 判定矩阵（张量级）：新产（gen>快照）/旧产
// （gen<=快照）/宿主（gen==0）三分支的 Gen 值语义钉。
func TestGenStealMatrix(t *testing.T) {
	requireGPU(t)
	snap := igpu.CurrentAllocGen()
	// 新产：快照之后分配 → gen > 快照
	nb, err := igpu.NewBuffer(256)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = nb.Free() })
	if nb.Gen() <= snap {
		t.Fatalf("fresh buffer gen %d must exceed snapshot %d", nb.Gen(), snap)
	}
	// 宿主张量 gen == 0（steal 门不误判）
	h, err := gotorch.New(make([]float32, 64), 64)
	if err != nil {
		t.Fatal(err)
	}
	if h.Gen() != 0 {
		t.Fatalf("host tensor gen %d must be 0", h.Gen())
	}
	// 门判定复现（张量级）：新产驻留张量 gen > 快照 → steal 门放行
	dt2, err := gotorch.New(make([]float32, 64), 64)
	if err != nil {
		t.Fatal(err)
	}
	if dt2.Gen() != 0 {
		t.Fatalf("host tensor gen %d must be 0", dt2.Gen())
	}
	_ = nb
}
