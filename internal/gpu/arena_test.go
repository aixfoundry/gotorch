package gpu

import (
	"errors"
	"testing"
)

// arena 单元门禁：bump 对齐/耗尽显式报错/所有权短路/测量计数。
// 需要 GPU（newArena 走真实 cuMemAlloc），本地无卡跳过。

func TestArenaBumpExhaust(t *testing.T) {
	requireGPU(t)
	a, err := newArena(1024)
	if err != nil {
		t.Fatal(err)
	}
	defer a.release()
	p1, err := a.bump(600)
	if err != nil {
		t.Fatal(err)
	}
	if p1 != a.base { // 首次分配零偏移
		t.Fatalf("first bump offset nonzero: %d", uint64(p1)-uint64(a.base))
	}
	// 600 对齐 256 → 768；再要 600 越界 → 显式 ErrArenaExhausted
	if _, err := a.bump(600); !errors.Is(err, ErrArenaExhausted) {
		t.Fatalf("want ErrArenaExhausted, got %v", err)
	}
	// 余量内可继续（768+256=1024 恰好）
	if p2, err := a.bump(256); err != nil || p2 != a.base+DevicePtr(768) {
		t.Fatalf("bump 256: got (%d, %v)", uint64(p2)-uint64(a.base), err)
	}
	if !arenaOwned(a.base + DevicePtr(700)) {
		t.Fatal("arena range not owned")
	}
	// arena 指针 Free 短路（不真正释放）
	if err := Free(a.base); err != nil {
		t.Fatalf("arena Free must no-op, got %v", err)
	}
}

func TestMeasureAllocCounts(t *testing.T) {
	requireGPU(t)
	n, err := MeasureAlloc(func() error {
		b, err := NewBuffer(128)
		if err != nil {
			return err
		}
		b2, err := NewBuffer(64)
		if err != nil {
			return err
		}
		_ = b.Free()
		_ = b2.Free()
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	// 测量口径与 arena bump 一致：256B 对齐取整（128→256、64→256）。
	if n != 256+256 {
		t.Fatalf("measure got %d, want 512", n)
	}
	// 会话外恢复常规分配
	b, err := NewBuffer(16)
	if err != nil {
		t.Fatal(err)
	}
	b.Free()
}
