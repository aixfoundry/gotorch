package gotorch

import "testing"

// steal 门纯判定回归钉：VA/别名复用场景（前 iter 梯度槽地址被新分配
// 复用 / view 家族梯度与累加器区间相交）→ steal 必须拒绝。本轮发现
// 的静默污染形态（V8nGPUGradParity normRel 0.44 全线回归实证）。

func TestStealGateAliasReject(t *testing.T) {
	// buf [1000, 2000)；ig [1500, 2500)——区间相交 → 拒绝
	if stealGate(1000, 1000, 1500, 1000, 999, 0, true, true) {
		t.Fatal("overlapping storage must be rejected")
	}
	// ig 完全含于 buf → 拒绝
	if stealGate(1000, 1000, 1200, 100, 999, 0, true, true) {
		t.Fatal("contained storage must be rejected")
	}
	// buf 完全含于 ig → 拒绝
	if stealGate(1200, 100, 1000, 1000, 999, 0, true, true) {
		t.Fatal("accumulator inside ig must be rejected")
	}
}

func TestStealGateMatrix(t *testing.T) {
	// 不相交：放行（新产+连续+已接线）
	if !stealGate(1000, 1000, 3000, 500, 999, 0, true, true) {
		t.Fatal("disjoint fresh contiguous must pass")
	}
	// 旧产（gen <= 快照）：拒绝（可能为前 iter 复用 VA 或图外引用）
	if stealGate(3000, 500, 3000, 500, 100, 0, true, true) {
		t.Fatal("stale gen must be rejected")
	}
	// 非连续：拒绝
	if stealGate(3000, 500, 3000, 500, 999, 0, false, true) {
		t.Fatal("non-contiguous must be rejected")
	}
	// 未接线（genSnapshotFn nil）：拒绝
	if stealGate(3000, 500, 3000, 500, 999, 0, true, false) {
		t.Fatal("unwired must be rejected")
	}
	// 零字节边界：ig 空 → 区间 [3000,3000) 与 buf 不相交 → 放行（无害）
	if !stealGate(1000, 1000, 3000, 0, 999, 0, true, true) {
		t.Fatal("empty ig must pass (no-op)")
	}
}
