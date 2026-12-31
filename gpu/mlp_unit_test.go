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
	prog := sgdProgram(0.1, 0, 1)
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
	prog := sgdProgram(0.1, 0, 1)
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

// TestSGDProgramWd 验证 vanilla+wd：p' = p − lr·(g + wd·p)（torch
// _single_tensor_sgd sgd.py:350 decoupled decay 逐位序）。
func TestSGDProgramWd(t *testing.T) {
	requireGPU(t)
	const lr, wd = 0.1, 0.02
	prog := sgdProgram(lr, wd, 1)
	w := []float32{1, -2, 3.5}
	g := []float32{10, -0.25, 30}
	wb, _ := igpu.NewBuffer(12)
	gb, _ := igpu.NewBuffer(12)
	wb.Write(igpu.F32Bytes(w))
	gb.Write(igpu.F32Bytes(g))
	if err := launchSGD(prog, wb, gb); err != nil {
		t.Fatal(err)
	}
	got := igpu.BytesF32(readBuf(t, wb, 12))
	for i := range w {
		want := w[i] - lr*(g[i]+wd*w[i])
		if got[i] != want {
			t.Fatalf("[%d]: got %v want %v", i, got[i], want)
		}
	}
}

// TestSGDMomentumWdNesterov 验证 momentum+wd（含 nesterov 修正）：
// d=g+wd·p，buf'=μ·buf+d，nesterov 时 p'=p−lr·(buf'+μ·buf')；首步零 buf
// 退化为 torch buf=d_p 语义。p 与 buf 两个输出都验。
func TestSGDMomentumWdNesterov(t *testing.T) {
	requireGPU(t)
	const lr, mu, wd = 0.05, 0.9, 0.01
	run := func(nesterov bool, buf0 []float32) (pOut, bOut []float32) {
		prog, err := momentumSGDProgram(lr, mu, wd, 1, nesterov)
		if err != nil {
			t.Fatal(err)
		}
		w := []float32{1, -2, 3.5}
		g := []float32{10, -0.25, 30}
		wb, _ := igpu.NewBuffer(12)
		gb, _ := igpu.NewBuffer(12)
		bb, _ := igpu.NewBuffer(12)
		wb.Write(igpu.F32Bytes(w))
		gb.Write(igpu.F32Bytes(g))
		bb.Write(igpu.F32Bytes(buf0))
		var ptrs igpu.Ptrs
		ptrs.InPtrs[0] = uint64(wb.Ptr())
		ptrs.InPtrs[1] = uint64(gb.Ptr())
		ptrs.InPtrs[2] = uint64(bb.Ptr())
		ptrs.OutPtrs[0] = uint64(wb.Ptr())
		ptrs.OutPtrs[1] = uint64(bb.Ptr())
		if err := igpu.LaunchElemVM(prog, &ptrs, 3); err != nil {
			t.Fatal(err)
		}
		return igpu.BytesF32(readBuf(t, wb, 12)), igpu.BytesF32(readBuf(t, bb, 12))
	}
	for _, nesterov := range []bool{false, true} {
		for _, buf0 := range [][]float32{{0, 0, 0}, {0.5, -1, 2}} { // 首步 + 常规步
			gotP, gotB := run(nesterov, buf0)
			for i := range buf0 {
				d := g0(i) + wd*w0(i)
				bg := mu*buf0[i] + d
				// wd≠0 走扩展组合（折算常量 step = lr·(1+μ)·bg）
				step := lr * bg
				if nesterov {
					step = lr * (1 + mu) * bg
				}
				if want := w0(i) - step; gotP[i] != want {
					t.Fatalf("nesterov=%v buf0=%v p[%d]: got %v want %v", nesterov, buf0, i, gotP[i], want)
				}
				if gotB[i] != bg {
					t.Fatalf("nesterov=%v buf0=%v buf[%d]: got %v want %v", nesterov, buf0, i, gotB[i], bg)
				}
			}
		}
	}
}

// w0/g0 与 TestSGDMomentumWdNesterov 的参数保持单一来源。
func w0(i int) float32 { return [3]float32{1, -2, 3.5}[i] }
func g0(i int) float32 { return [3]float32{10, -0.25, 30}[i] }

// TestSGDMomentumGradScale 验证 gs 缩放项：d = gs·g + wd·p（clip_grad_norm_
// 的 .grad 预缩放等价于缩 SGD 的 g 项，wd 项不缩）。同时覆盖扩展组合的
// 寄存器预算路径（gs≠1+wd≠0+nesterov 超 16 寄存器须显式报错，
// 静默丢弃会产出错值）。
func TestSGDMomentumGradScale(t *testing.T) {
	requireGPU(t)
	const lr, mu, wd, gs = 0.05, 0.9, 0.01, 0.5
	prog, err := momentumSGDProgram(lr, mu, wd, gs, true)
	if err != nil {
		t.Fatal(err)
	}
	w := []float32{1, -2, 3.5}
	g := []float32{10, -0.25, 30}
	buf := []float32{0, 0, 0} // 首步
	wb, _ := igpu.NewBuffer(12)
	gb, _ := igpu.NewBuffer(12)
	bb, _ := igpu.NewBuffer(12)
	wb.Write(igpu.F32Bytes(w))
	gb.Write(igpu.F32Bytes(g))
	bb.Write(igpu.F32Bytes(buf))
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(wb.Ptr())
	ptrs.InPtrs[1] = uint64(gb.Ptr())
	ptrs.InPtrs[2] = uint64(bb.Ptr())
	ptrs.OutPtrs[0] = uint64(wb.Ptr())
	ptrs.OutPtrs[1] = uint64(bb.Ptr())
	if err := igpu.LaunchElemVM(prog, &ptrs, 3); err != nil {
		t.Fatal(err)
	}
	gotP := igpu.BytesF32(readBuf(t, wb, 12))
	gotB := igpu.BytesF32(readBuf(t, bb, 12))
	for i := range w {
		d := gs*g0(i) + wd*w0(i) // wd 项不参与 gs 缩放
		bg := mu*buf[i] + d
		// 扩展组合走折算常量：step = lr·(1+μ)·bg
		if step := lr * (1 + mu) * bg; gotP[i] != w[i]-step {
			t.Fatalf("p[%d]: got %v want %v", i, gotP[i], w[i]-step)
		}
		if gotB[i] != bg {
			t.Fatalf("buf[%d]: got %v want %v", i, gotB[i], bg)
		}
	}
}
