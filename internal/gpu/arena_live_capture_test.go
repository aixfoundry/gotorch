package gpu

import (
	"testing"
)

// liveness 查表 arena 端到端：压缩布局落位 + 捕获窗 + replay 位级一致。
// 窗内节点 = 自有 add 内核（ElemVM），输入为窗前写定的 arena 槽——验证
// ①查表 bump 落位与表一致；②窗内内核读写压缩位；③与 bump 布局结果
// 位级一致（重放地址恒定契约）。
func TestArenaLivenessTableCapture(t *testing.T) {
	requireGPU(t)
	if err := Init(); err != nil {
		t.Fatal(err)
	}
	if err := ensureElemVMModule(); err != nil {
		t.Fatal(err)
	}
	// 布局：a@0、b@4096（各自段）、c@8192——查表落位 vs bump 顺位差异验证
	//（bump 下三者应落 0/4096/8192 一致；查表契约 = 落到表给定位）
	offsets := []uint64{0, 4096, 8192}
	arena, err := newArena(12288)
	if err != nil {
		t.Fatal(err)
	}
	defer arena.Release()
	arena.SetLivenessOffsets(offsets)
	pa, err := arena.bump(4096)
	if err != nil {
		t.Fatal(err)
	}
	pb, err := arena.bump(4096)
	if err != nil {
		t.Fatal(err)
	}
	pc, err := arena.bump(4096)
	if err != nil {
		t.Fatal(err)
	}
	if uint64(pa-arena.base) != 0 || uint64(pb-arena.base) != 4096 || uint64(pc-arena.base) != 8192 {
		t.Fatalf("table offsets a=%d b=%d c=%d", uint64(pa-arena.base), uint64(pb-arena.base), uint64(pc-arena.base))
	}

	b := NewBuilder(DomainF32, DTF32)
	b.SetInput(0, DTF32, ModeFull, 0, 0)
	b.SetInput(1, DTF32, ModeFull, 0, 0)
	ra, _ := b.LoadInput(0)
	rb, _ := b.LoadInput(1)
	rr, _ := b.Emit(OpAdd, ra, rb)
	_ = b.Store(0, rr)
	prog, err := b.Program()
	if err != nil {
		t.Fatal(err)
	}
	const nElems = 1024
	// 窗前写入 arena 槽（捕获窗外 H2D 合法；窗内仅内核节点）
	if err := H2D(pa, f32Repeat(nElems, 3)); err != nil {
		t.Fatal(err)
	}
	if err := H2D(pb, f32Repeat(nElems, 5)); err != nil {
		t.Fatal(err)
	}
	g, err := Capture(256, func() error {
		var ptrs Ptrs
		ptrs.InPtrs[0] = uint64(pa)
		ptrs.InPtrs[1] = uint64(pb)
		ptrs.OutPtrs[0] = uint64(pc)
		return LaunchElemVM(prog, &ptrs, nElems)
	})
	if err != nil {
		t.Fatalf("capture: %v", err)
	}
	defer g.Free()
	if err := g.Launch(); err != nil {
		t.Fatalf("launch: %v", err)
	}
	got := make([]float32, nElems)
	if err := D2H(f32Bytes(got), pc); err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if v != 8 {
			t.Fatalf("slot c[%d]=%v want 8", i, v)
		}
	}
	// 回放幂等：再 launch 一次，位级不变
	if err := g.Launch(); err != nil {
		t.Fatal(err)
	}
	got2 := make([]float32, nElems)
	if err := D2H(f32Bytes(got2), pc); err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if got[i] != got2[i] {
			t.Fatalf("replay mismatch at %d", i)
		}
	}
}

func f32Repeat(n int, v float32) []byte {
	out := make([]float32, n)
	for i := range out {
		out[i] = v
	}
	return f32Bytes(out)
}
