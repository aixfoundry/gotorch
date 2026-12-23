package gpu

import (
	"bytes"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// requireGPU 跳过无 GPU 环境（AGENTS：无 GPU 机器 go test 默认全绿）。
func requireGPU(t *testing.T) {
	t.Helper()
	if err := Init(); err != nil {
		t.Skipf("GPU unavailable: %v", err)
	}
}

// f32Buffer 分配并上传 f32 切片。
func f32Buffer(t *testing.T, v []float32) *Buffer {
	t.Helper()
	b, err := NewBuffer(uint64(len(v)) * 4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { b.Free() })
	if err := b.Write(f32Bytes(v)); err != nil {
		t.Fatal(err)
	}
	return b
}

func f32Bytes(v []float32) []byte {
	return unsafeSlice[float32, byte](v)
}

func bytesF32(b []byte) []float32 {
	return unsafeSlice[byte, float32](b)
}

// testElemVM 执行单输入单输出 f32 程序（insts 由调用方给）。
func runF32(t *testing.T, insts []uint32, x []float32) []float32 {
	t.Helper()
	var prog Program
	prog.Domain = DomainF32
	prog.SetInputSlot(0, DTF32, ModeFull, 0, 0)
	prog.OutDTypes[0] = DTF32
	copy(prog.Insts[:], insts)
	prog.NumInsts = uint8(len(insts))

	in := f32Buffer(t, x)
	out := f32Buffer(t, make([]float32, len(x)))

	var ptrs Ptrs
	ptrs.InPtrs[0] = uint64(in.Ptr())
	ptrs.OutPtrs[0] = uint64(out.Ptr())
	if err := LaunchElemVM(&prog, &ptrs, uint64(len(x))); err != nil {
		t.Fatal(err)
	}
	got := make([]byte, len(x)*4)
	if err := out.Read(got); err != nil {
		t.Fatal(err)
	}
	return bytesF32(got)
}

func TestElemVMRelu(t *testing.T) {
	requireGPU(t)
	t.Logf("device: %s (%d), %.1f GiB", GetInfo().Name, GetInfo().Count, float64(GetInfo().TotalMem)/(1<<30))

	rng := rand.New(rand.NewSource(1))
	x := make([]float32, 4096)
	for i := range x {
		x[i] = rng.Float32()*10 - 5
	}
	got := runF32(t, []uint32{
		EncodeInst(OpLoadInput, 0, 0, 0),   // r0 = in[i]
		EncodeInst(OpRelu, 1, 0, 0),        // r1 = relu(r0)
		EncodeInst(OpStoreOutput, 0, 1, 0), // out[i] = r1
	}, x)
	for i, v := range got {
		want := max(x[i], 0)
		if v != want {
			t.Fatalf("relu[%d]: got %v, want %v", i, v, want)
		}
	}
}

func TestElemVMBroadcastAddScalar(t *testing.T) {
	requireGPU(t)
	// y = x * s：x 走 FULL，标量 s 走 SCALAR 槽。
	rng := rand.New(rand.NewSource(2))
	x := make([]float32, 1000)
	for i := range x {
		x[i] = rng.Float32()
	}
	const s float32 = 2.5

	var prog Program
	prog.Domain = DomainF32
	prog.SetInputSlot(0, DTF32, ModeFull, 0, 0)
	prog.SetInputSlot(1, DTF32, ModeScalar, 0, 0)
	prog.OutDTypes[0] = DTF32
	copy(prog.Insts[:], []uint32{
		EncodeInst(OpLoadInput, 0, 0, 0),   // r0 = x[i]
		EncodeInst(OpLoadInput, 1, 1, 0),   // r1 = s
		EncodeInst(OpMul, 2, 0, 1),         // r2 = r0 * r1
		EncodeInst(OpStoreOutput, 0, 2, 0), // out[i] = r2
	})
	prog.NumInsts = 4

	in := f32Buffer(t, x)
	sc := f32Buffer(t, []float32{s})
	out := f32Buffer(t, make([]float32, len(x)))
	var ptrs Ptrs
	ptrs.InPtrs[0] = uint64(in.Ptr())
	ptrs.InPtrs[1] = uint64(sc.Ptr())
	ptrs.OutPtrs[0] = uint64(out.Ptr())
	if err := LaunchElemVM(&prog, &ptrs, uint64(len(x))); err != nil {
		t.Fatal(err)
	}
	got := make([]byte, len(x)*4)
	if err := out.Read(got); err != nil {
		t.Fatal(err)
	}
	for i, v := range bytesF32(got) {
		if want := x[i] * s; v != want {
			t.Fatalf("mulscalar[%d]: got %v, want %v", i, v, want)
		}
	}
}

func TestPTXAssetsPresent(t *testing.T) {
	for _, m := range []string{ptx.ModuleElemVM, ptx.ModuleElemVMReduce, ptx.ModuleBootstrap} {
		b, err := ptx.Get(m)
		if err != nil || len(b) == 0 {
			t.Fatalf("ptx module %q: %v", m, err)
		}
		if !bytes.Contains(b, []byte(".target")) {
			t.Fatalf("ptx module %q: not a PTX image", m)
		}
	}
}
