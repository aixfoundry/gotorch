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
	// C 独占 → sum == peak（无压缩空间）
	if res.peak != res.sum {
		t.Fatalf("pinned-only must not compress: sum=%d peak=%d", res.sum, res.peak)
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
		t.Fatalf("pinned-only layout must not compress: sum=%d peak=%d", res.sum, res.peak)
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
	if res.peak != 256 {
		t.Fatalf("reuse peak=%d want 256", res.peak)
	}
	// a/b 已被归还（^0 标记），c 终态落空洞 0——三段顺序复用同一位
	if res.offsets[2] != 0 || res.offsets[0] != ^uint64(0) || res.offsets[1] != ^uint64(0) {
		t.Fatalf("offsets %v", res.offsets)
	}
}
