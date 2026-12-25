package gpu

import (
	"errors"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// CUDA Graph 捕获门禁测试（GPU-only，本地无卡跳过、远端 3090 出报告）：
// 捕获 vs 逐算子对拍（fp32 容差 2e-5 写死）、多次回放位级一致、
// 捕获窗内同步 op 显式拒绝（回退行为钉住）。

// graphChain conv→bn(eval)→silu→flatten→linear 驻留链：覆盖 im2col+GEMM
// （cublas 流/workspace 绑定）、BN 归一化、逐元素激活、matmul 四类内核。
func graphChain(t *testing.T) func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	t.Helper()
	gotorch.ManualSeed(3)
	initx.SetSeed(3)
	conv, err := nn.NewConv2d[float32](3, 8, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	bn, err := nn.NewBatchNorm2d[float32](8, 0, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	silu := nn.NewSiLU[float32]()
	flat, _ := nn.NewFlatten[float32](1, -1)
	fc, err := nn.NewLinear[float32](8*8*8, 6, true)
	if err != nil {
		t.Fatal(err)
	}
	seq, err := nn.NewSequential(conv, bn, silu, flat, fc)
	if err != nil {
		t.Fatal(err)
	}
	seq.Train(false)
	if err := SwapParamsResident(&seq.Module); err != nil {
		t.Fatal(err)
	}
	return seq.Forward
}

func fetchAll(t *testing.T, x *gotorch.Tensor[float32]) []float32 {
	t.Helper()
	f, err := Fetch(x)
	if err != nil {
		t.Fatal(err)
	}
	return f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
}

func maxAbsDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return 1e30
	}
	m := 0.0
	for i := range a {
		d := float64(a[i] - b[i])
		if d < 0 {
			d = -d
		}
		if d > m {
			m = d
		}
	}
	return m
}

func TestGraphCaptureParity(t *testing.T) {
	requireGPU(t)
	forward := graphChain(t)
	rng := rand.New(rand.NewSource(11))
	xh := make([]float32, 2*3*8*8)
	for i := range xh {
		xh[i] = rng.Float32()*2 - 1
	}
	xhT, err := gotorch.New(xh, 2, 3, 8, 8)
	if err != nil {
		t.Fatal(err)
	}
	x, err := Resident(xhT)
	if err != nil {
		t.Fatal(err)
	}
	// 逐算子参考
	ref := fetchAll(t, must1(forward(x)))
	// 捕获
	exec, y, err := CaptureGraph(x, forward)
	if err != nil {
		t.Fatalf("capture: %v", err)
	}
	defer exec.Free()
	// 捕获窗只录制不执行：输出必须先 Replay 一次才有效（CUDA 语义）。
	if _, err := exec.Replay(x); err != nil {
		t.Fatalf("replay: %v", err)
	}
	if got := fetchAll(t, y); maxAbsDiff(got, ref) > 2e-5 {
		t.Fatalf("capture vs eager mismatch: maxdiff %g", maxAbsDiff(got, ref))
	}
	// 换输入回放 vs 逐算子（容差 2e-5）
	x2h := make([]float32, len(xh))
	for i := range x2h {
		x2h[i] = rng.Float32()*2 - 1
	}
	x2hT, _ := gotorch.New(x2h, 2, 3, 8, 8)
	x2, err := Resident(x2hT)
	if err != nil {
		t.Fatal(err)
	}
	ref2 := fetchAll(t, must1(forward(x2)))
	y2, err := exec.Replay(x2)
	if err != nil {
		t.Fatalf("replay: %v", err)
	}
	if got := fetchAll(t, y2); maxAbsDiff(got, ref2) > 2e-5 {
		t.Fatalf("replay vs eager mismatch: maxdiff %g", maxAbsDiff(got, ref2))
	}
	// 多次回放位级一致（同图同输入，内核确定性）
	b1 := fetchAll(t, must1(exec.Replay(x2)))
	b2 := fetchAll(t, must1(exec.Replay(x2)))
	for i := range b1 {
		if b1[i] != b2[i] {
			t.Fatalf("replay %d not deterministic: %v vs %v", i, b1[i], b2[i])
		}
	}
	// 宿主输入回放（H2DAsync 路径）
	y3, err := exec.Replay(x2hT)
	if err != nil {
		t.Fatalf("host replay: %v", err)
	}
	if got := fetchAll(t, y3); maxAbsDiff(got, ref2) > 2e-5 {
		t.Fatalf("host replay vs eager mismatch: maxdiff %g", maxAbsDiff(got, ref2))
	}
}

func must1(y *gotorch.Tensor[float32], err error) *gotorch.Tensor[float32] {
	if err != nil {
		panic(err)
	}
	return y
}

// TestGraphCaptureSyncRejected 钉住回退行为：捕获窗内的 H2D（宿主上传）
// 显式 ErrCaptureActive，CaptureGraph 失败返回错误；随后逐算子路径照常
// 工作（宁可慢不可错）。
func TestGraphCaptureSyncRejected(t *testing.T) {
	requireGPU(t)
	xh := make([]float32, 4)
	xhT, _ := gotorch.New(xh, 4)
	x, err := Resident(xhT)
	if err != nil {
		t.Fatal(err)
	}
	hostSrc, _ := gotorch.New([]float32{1, 2, 3, 4}, 4)
	syncForward := func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		// 捕获窗内 Resident(宿主张量) → H2D → 拒绝
		return Resident(hostSrc)
	}
	if _, _, err := CaptureGraph(x, syncForward); !errors.Is(err, igpu.ErrCaptureActive) {
		t.Fatalf("want ErrCaptureActive, got %v", err)
	}
	// 回退逐算子照常
	if _, err := Resident(hostSrc); err != nil {
		t.Fatalf("eager path broken after failed capture: %v", err)
	}
}
