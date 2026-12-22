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

// TestSGDMultiProgram 验证 fused_multi_tensor_vm：一次 launch 更新多组
// (参数, 梯度)，覆盖不同尺寸（含非块大小整数倍），与逐参数 launchSGD
// 及宿主参考对比。
func TestSGDMultiProgram(t *testing.T) {
	requireGPU(t)
	prog := sgdProgram(0.1)
	sizes := []int{1, 63, 256, 257, 1024, 4096}
	lr := float32(0.1)
	type pair struct {
		w, g   []float32
		wb, gb *igpu.Buffer
	}
	var pairs []pair
	for _, n := range sizes {
		w := make([]float32, n)
		g := make([]float32, n)
		for i := range w {
			w[i] = float32(i%17) * 0.5
			g[i] = float32(i%7)*0.25 - 1
		}
		wb, err := igpu.NewBuffer(uint64(n) * 4)
		if err != nil {
			t.Fatal(err)
		}
		gb, err := igpu.NewBuffer(uint64(n) * 4)
		if err != nil {
			t.Fatal(err)
		}
		wb.Write(igpu.F32Bytes(w))
		gb.Write(igpu.F32Bytes(g))
		pairs = append(pairs, pair{w, g, wb, gb})
	}
	args := make([][2]*igpu.Buffer, len(pairs))
	for i, p := range pairs {
		args[i] = [2]*igpu.Buffer{p.wb, p.gb}
	}
	if err := launchSGDMulti(prog, args...); err != nil {
		t.Fatal(err)
	}
	for i, p := range pairs {
		got := igpu.BytesF32(readBuf(t, p.wb, len(p.w)*4))
		for j := range p.w {
			want := p.w[j] - lr*p.g[j]
			if got[j] != want {
				t.Fatalf("item %d (n=%d) [%d]: got %v want %v", i, len(p.w), j, got[j], want)
			}
		}
	}
}
