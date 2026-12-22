package gpu

import (
	"testing"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

func readBuf(t *testing.T, b *igpu.Buffer, n int) []byte {
	t.Helper()
	out := make([]byte, n)
	if err := b.Read(out); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestMSEGradProgram(t *testing.T) {
	requireGPU(t)
	prog := mseGradProgram(1)
	yhat := []float32{1, 2}
	y := []float32{0, 1}
	yh, err := igpu.NewBuffer(8)
	if err != nil {
		t.Fatal(err)
	}
	yb, _ := igpu.NewBuffer(8)
	dyb, _ := igpu.NewBuffer(8)
	dsb, _ := igpu.NewBuffer(8)
	yh.Write(igpu.F32Bytes(yhat))
	yb.Write(igpu.F32Bytes(y))
	if err := launchMSE(prog, yh, yb, dyb, dsb, 2); err != nil {
		t.Fatal(err)
	}
	gotDY := igpu.BytesF32(readBuf(t, dyb, 8))
	gotDS := igpu.BytesF32(readBuf(t, dsb, 8))
	t.Logf("dY=%v (want [1 1]) diffSq=%v (want [1 1])", gotDY, gotDS)
	if gotDY[0] != 1 || gotDY[1] != 1 {
		t.Fatalf("dY wrong: %v", gotDY)
	}
}

func TestColReduce(t *testing.T) {
	requireGPU(t)
	x := []float32{1, 2, 3, 4, 5, 6} // 3x2
	ib, _ := igpu.NewBuffer(24)
	ob, _ := igpu.NewBuffer(8)
	ib.Write(igpu.F32Bytes(x))
	if err := igpu.ColReduceF32(ib.Ptr(), ob.Ptr(), 3, 2, igpu.ReduceSum); err != nil {
		t.Fatal(err)
	}
	got := igpu.BytesF32(readBuf(t, ob, 8))
	t.Logf("colsum=%v (want [9 12])", got)
	if got[0] != 9 || got[1] != 12 {
		t.Fatalf("colreduce wrong: %v", got)
	}
}

func TestReluBwdProgram(t *testing.T) {
	requireGPU(t)
	prog := reluBwdProgram()
	dh := []float32{2, 3}
	z1 := []float32{-1, 1}
	dhb, _ := igpu.NewBuffer(8)
	zb, _ := igpu.NewBuffer(8)
	ob, _ := igpu.NewBuffer(8)
	dhb.Write(igpu.F32Bytes(dh))
	zb.Write(igpu.F32Bytes(z1))
	if err := launchReluBwd(prog, dhb, zb, ob, 2); err != nil {
		t.Fatal(err)
	}
	got := igpu.BytesF32(readBuf(t, ob, 8))
	t.Logf("reluBwd=%v (want [0 3])", got)
	if got[0] != 0 || got[1] != 3 {
		t.Fatalf("relubwd wrong: %v", got)
	}
}

func TestSGDProgram(t *testing.T) {
	requireGPU(t)
	prog := sgdProgram(0.1)
	w := []float32{1, 2, 3}
	g := []float32{10, 20, 30}
	wb, _ := igpu.NewBuffer(12)
	gb, _ := igpu.NewBuffer(12)
	wb.Write(igpu.F32Bytes(w))
	gb.Write(igpu.F32Bytes(g))
	if err := launchSGD(prog, wb, gb); err != nil {
		t.Fatal(err)
	}
	got := igpu.BytesF32(readBuf(t, wb, 12))
	t.Logf("sgd=%v (want [0 0 0])", got)
	if got[0] != 0 || got[1] != 0 || got[2] != 0 {
		t.Fatalf("sgd wrong: %v", got)
	}
}

// TestDebugOneStepInternals2Yhat: 与 Internals2 同配置，打印设备 refYhat/dY 的
// 前几个值（fixture 数据与 OneStepReference 完全一致）。
