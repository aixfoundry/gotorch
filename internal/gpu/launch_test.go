package gpu

import (
	"testing"
)

// TestZeroWorkLaunchNoOp 空任务（grid 0）launch 合法 no-op：各内核包装
// 按 total=(n+255)/256 计 grid，0 元素任务（Embedding num=0、ElemVM n=0）
// 直发 cuLaunchKernel 会 INVALID_VALUE。回归钉：一次 INVALID_VALUE 即 FAIL。
func TestZeroWorkLaunchNoOp(t *testing.T) {
	requireGPU(t)
	in, err := NewBuffer(4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = in.Free() })
	out, err := NewBuffer(4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = out.Free() })
	idx, err := NewBuffer(8)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = idx.Free() })
	if err := EmbeddingGatherF32(in.Ptr(), idx.Ptr(), out.Ptr(), 0, 1); err != nil {
		t.Fatalf("EmbeddingGather num=0: %v", err)
	}
	if err := EmbeddingScatterF32(in.Ptr(), idx.Ptr(), out.Ptr(), 0, 1); err != nil {
		t.Fatalf("EmbeddingScatter num=0: %v", err)
	}
	if err := EmbeddingScatterF32Det(in.Ptr(), in.Ptr(), out.Ptr(), 0, 1); err != nil {
		t.Fatalf("EmbeddingScatterDet num=0: %v", err)
	}
	prog := Program{}
	prog.Domain = DomainF32
	prog.SetInputSlot(0, DTF32, ModeFull, 0, 0)
	prog.OutDTypes[0] = DTF32
	prog.Insts[0] = EncodeInst(OpLoadInput, 0, 0, 0)
	prog.NumInsts = 1
	var ptrs Ptrs
	ptrs.InPtrs[0] = uint64(in.Ptr())
	ptrs.OutPtrs[0] = uint64(out.Ptr())
	if err := LaunchElemVM(&prog, &ptrs, 0); err != nil {
		t.Fatalf("ElemVM n=0: %v", err)
	}
	var spec ReduceSpec
	spec.RedSize = 4
	spec.RedDims[0], spec.RedInStrides[0] = 4, 1
	if err := LaunchElemVMReduce(&prog, &ptrs, out.Ptr(), 0, ReduceSum, 0, &spec); err != nil {
		t.Fatalf("ElemVMReduce outSize=0: %v", err)
	}
}
