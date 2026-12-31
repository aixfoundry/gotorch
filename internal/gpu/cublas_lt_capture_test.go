package gpu

import (
	"bytes"
	"testing"
)

// cublasLt 窗内直通三分量 probe：①窗外建计划+调用；②窗内捕获流调用
//（capture-safe 验证）；③replay 位级一致。3090 驱动 580.178 的流捕获
// 挂死定位实证（legacy Sgemm 窗内挂死/status 13 的替代路径验证）。

func TestCublasLtCapturePath(t *testing.T) {
	requireGPU(t)
	if err := Init(); err != nil {
		t.Fatalf("init: %v", err)
	}
	if err := ensureCublas(); err != nil {
		t.Skipf("cublas unavailable: %v", err)
	}
	if err := ensureCublasLt(); err != nil {
		t.Skipf("cublasLt unavailable: %v", err)
	}
	t.Logf("cublasLt handle ok, ws=%d bytes", ltWSBytes)
	_ = cublasUseFixedWorkspace()

	const m, n, k = 32, 25600, 48 // cv2 conv1x1 160² 形状（挂死实证形状族）
	ab, err := NewBuffer(uint64(m*k) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer ab.Free()
	bb, err := NewBuffer(uint64(k*n) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer bb.Free()
	cb, err := NewBuffer(uint64(m*n) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer cb.Free()

	// ①窗外：建计划（启发式只在此发生）+ 一次真实调用
	// gemm() 归一化：transA && m<k → 物理转置 opA=N lda=k（packed row-major
	// 不满足 op=T 的 ld≥k）。probe 直接用归一化后参数（同 conv1x1 实参路径）。
	key := ltPlanKey{m, n, k, cublasOpN, cublasOpN, int32(k), int32(n)}
	p, err := ltBuildPlan(key)
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	ltPlans.Store(key, p)
	if err := GemmF32(ab.Ptr(), bb.Ptr(), cb.Ptr(), m, n, k, true, false, 1, 0); err != nil {
		t.Fatalf("eager lt matmul: %v", err)
	}
	if err := Sync(); err != nil {
		t.Fatalf("eager sync: %v", err)
	}
	t.Log("eager lt matmul ok")

	// ②窗内：捕获流捕获一次同形状 Lt matmul（无 arena——缓冲窗外持有）
	g, err := Capture(1<<20, func() error {
		return GemmF32(ab.Ptr(), bb.Ptr(), cb.Ptr(), m, n, k, true, false, 1, 0)
	})
	if err != nil {
		t.Fatalf("capture lt: %v", err)
	}
	defer g.Free()
	t.Log("capture lt ok")

	// ③replay + 与 eager 结果对拍（位级）
	if err := g.Launch(); err != nil {
		t.Fatalf("launch: %v", err)
	}
	ref, err := NewBuffer(uint64(m*n) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Free()
	if err := D2D(ref.Ptr(), cb.Ptr(), uint64(m*n)*4); err != nil {
		t.Fatal(err)
	}
	if err := GemmF32(ab.Ptr(), bb.Ptr(), cb.Ptr(), m, n, k, true, false, 1, 0); err != nil {
		t.Fatal(err)
	}
	if err := Sync(); err != nil {
		t.Fatal(err)
	}
	got := make([]byte, m*n*4)
	ref2 := make([]byte, m*n*4)
	if err := cb.Read(got); err != nil {
		t.Fatal(err)
	}
	if err := ref.Read(ref2); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, ref2) {
		t.Fatal("replay != eager (bitwise)")
	}
	t.Log("replay bitwise == eager: PASS")
}
