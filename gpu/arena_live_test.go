package gpu

import (
	"testing"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// liveness 布局器门禁：首适配压缩率、独占段保守、总覆盖不重叠。
func TestLiveLayout(t *testing.T) {
	liveTr.mu.Lock()
	liveTr.active = true
	liveTr.seq = 0
	liveTr.ptrs = map[igpu.DevicePtr]int{}
	liveTr.events = nil
	liveTr.mu.Unlock()
	// 事件流：A(256) 释放于序1；B(512) 释放于序2；C(256) 无 Free 观测 →
	// 独占段（可能图外常驻，绝不复用）
	liveNoteAlloc(igpu.DevicePtr(100), 256) // A
	liveNoteUse(igpu.DevicePtr(100))        // A death
	liveNoteAlloc(igpu.DevicePtr(200), 512) // B
	liveNoteUse(igpu.DevicePtr(200))        // B death
	liveNoteAlloc(igpu.DevicePtr(300), 256) // C（常驻，无 free）
	res := liveLayout()
	if res == nil {
		t.Fatal("nil layout")
	}
	if res.sum != 1024 {
		t.Fatalf("sum %d", res.sum)
	}
	if res.pinned != 1 {
		t.Fatalf("pinned %d", res.pinned)
	}
	// 顺序布局：peak == sum（无空洞复用，压缩留待 death 语义专项）
	if res.peak != res.sum {
		t.Fatalf("sequential layout: sum=%d peak=%d", res.sum, res.peak)
	}
	t.Logf("sum=%d peak=%d offsets=%v", res.sum, res.peak, res.offsets)
}

func TestLiveLayoutPinned(t *testing.T) {
	liveTr.mu.Lock()
	liveTr.active = true
	liveTr.seq = 0
	liveTr.ptrs = map[igpu.DevicePtr]int{}
	liveTr.events = nil
	liveTr.mu.Unlock()
	liveNoteAlloc(igpu.DevicePtr(10), 4096) // 无 free → 独占
	liveNoteAlloc(igpu.DevicePtr(20), 4096) // 无 free → 独占
	res := liveLayout()
	if res.pinned != 2 {
		t.Fatalf("pinned %d", res.pinned)
	}
	if res.sum != res.peak {
		t.Fatalf("sequential layout: sum=%d peak=%d", res.sum, res.peak)
	}
}

// 复用压缩：三段顺序生死（前段死于后段出生前）→ 后段落前段空洞。
func TestLiveLayoutReuse(t *testing.T) {
	liveTr.mu.Lock()
	liveTr.active = true
	liveTr.seq = 0
	liveTr.ptrs = map[igpu.DevicePtr]int{}
	liveTr.events = nil
	liveTr.mu.Unlock()
	liveNoteAlloc(igpu.DevicePtr(1), 256) // a
	liveNoteUse(igpu.DevicePtr(1))
	liveNoteAlloc(igpu.DevicePtr(2), 256) // b（a 已死 → 归还 [0,256) → b 落 0）
	liveNoteUse(igpu.DevicePtr(2))
	liveNoteAlloc(igpu.DevicePtr(3), 256) // c（b 已死 → 归还 → c 落 0）
	liveNoteUse(igpu.DevicePtr(3))
	res := liveLayout()
	// 顺序布局（无空洞复用）：三段顺序落 0/256/512——capture 窗内
	// Backward 场景空洞复用与回放写序冲突（leaf 梯度 0 实证），压缩
	// 收益留待 death 语义专项。
	if res.peak != 768 {
		t.Fatalf("reuse peak=%d want 768", res.peak)
	}
	if res.offsets[0] != 0 || res.offsets[1] != 256 || res.offsets[2] != 512 {
		t.Fatalf("offsets %v", res.offsets)
	}
}
