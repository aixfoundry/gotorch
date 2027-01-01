package gpu

import "testing"

// keep-alive 语义钉（专项Ⅱ终极根因回归钉）：窗内 NewBuffer 缓冲登记
// keep-alive → captureFreeQueue 排空跳过（图存活期间不被释放）→
// KeepAliveRelease 解除 → 图 Free 批量真实释放。
func TestCaptureKeepAlive(t *testing.T) {
	requireGPU(t)
	if err := Init(); err != nil {
		t.Fatal(err)
	}
	// 模拟窗内分配（Capturing 状态下 NewBuffer 登记 keep-alive）
	// Capturing 依赖 captureStream——直接走 API 登记等价验证排空豁免：
	b, err := NewBuffer(4096)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Free()
	CaptureKeepAlive(b.Ptr(), 4096)

	// 排空：keep-alive 块必须跳过（不被真实释放）
	DrainCaptureFrees()
	if _, ok := KeepAliveRelease(b.Ptr()); !ok {
		t.Fatal("keep-alive block was drained (freed) while graph holds it")
	}
	// 解除后再次排空：无残留
	DrainCaptureFrees()
	if _, ok := KeepAliveRelease(b.Ptr()); ok {
		t.Fatal("released keep-alive entry re-registered")
	}
	// 复用竞态对照：get 时已在主的块报警计数不增（审计逻辑已在位）
}
