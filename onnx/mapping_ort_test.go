package onnx

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	torch "github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// logicalData extracts the logical-order values (strided views re-taken in
// row-major order; contiguous tensors shortcut through Data()).
func logicalData[T torch.DType](t *torch.Tensor[T]) []T {
	c := t.Clone()
	return c.Data()
}

// shapeJSON renders [a b c] as "[a,b,c]" (feeds JSON).
func shapeJSON(dims []int) string {
	out := "["
	for i, d := range dims {
		if i > 0 {
			out += ","
		}
		out += fmt.Sprint(d)
	}
	return out + "]"
}

// torchNewMust is the panic-free test constructor.
func torchNewMust[T torch.DType](data []T, sizes ...int) *torch.Tensor[T] {
	t, err := torch.New(data, sizes...)
	if err != nil {
		panic(err)
	}
	return t
}

// runORT is the acceptance chain runner: export the traced model, compute
// the eager reference, hand both to the python oracle (onnx.checker +
// onnxruntime, rel tol 1e-5), and fail on any mismatch. Skips (not fails)
// when the python oracle is unavailable.
func runORT(t *testing.T, name string, feeds string, in *torch.Tensor[float32],
	model Forwarder[float32]) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, name+".onnx")
	if err := Export[float32](model, path, in); err != nil {
		t.Fatalf("export %s: %v", name, err)
	}
	eager, err := model.Forward(in)
	if err != nil {
		t.Fatalf("eager %s: %v", name, err)
	}
	// the same input feeds both sides: eager here, onnxruntime via the
	// input_0.npy the oracle picks up next to the model
	if err := saveNPY(filepath.Join(dir, "input_0.npy"), in.Data(), in.Shape()); err != nil {
		t.Fatalf("in %s: %v", name, err)
	}
	ref := filepath.Join(dir, "ref.npy")
	if err := saveNPY(ref, logicalData(eager), eager.Shape()); err != nil {
		t.Fatalf("ref %s: %v", name, err)
	}
	py := "/home/pana/.local/share/gotorch-pylibs/gotorch-py3"
	if _, err := os.Stat(py); err != nil {
		t.Skip("python oracle unavailable")
	}
	script := filepath.Join("testdata", "ort_check.py")
	if msg, ok := ortWorkerCall(py, script, path, feeds, ref); ok {
		return msg
	}
	cmd := exec.Command(py, script, path, feeds)
	cmd.Env = append(os.Environ(), "GOTORCH_REF="+ref)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("oracle %s: %v\n%s", name, err, out)
	}
	return string(out)
}

// ortWorkerProc 常驻 python oracle 进程（--serve 模式）：import onnxruntime
// 是逐用例 spawn 的主要成本（~0.3s × 30+ 用例），serve 模式只 import
// 一次逐行处理。全部测试串行使用（tracing 全局单 goroutine 设计不允许
// 并发 Export），锁仅作租约保护。
type ortWorkerProc struct {
	mu   sync.Mutex
	cmd  *exec.Cmd
	in   io.WriteCloser
	out  *bufio.Reader
	dead bool
}

var (
	ortWorkerOnce sync.Once
	ortWorker     *ortWorkerProc
)

func ortWorkerCall(py, script, path, feeds, ref string) (string, bool) {
	ortWorkerOnce.Do(func() {
		cmd := exec.Command(py, script, "--serve")
		in, err := cmd.StdinPipe()
		if err != nil {
			return
		}
		out, err := cmd.StdoutPipe()
		if err != nil {
			return
		}
		if err := cmd.Start(); err != nil {
			return
		}
		ortWorker = &ortWorkerProc{cmd: cmd, in: in, out: bufio.NewReader(out)}
	})
	if ortWorker == nil {
		return "", false
	}
	w := ortWorker
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.dead {
		return "", false
	}
	if _, err := fmt.Fprintf(w.in, "%s\t%s\t%s\n", path, feeds, ref); err != nil {
		w.dead = true
		return "", false
	}
	line, err := w.out.ReadString('\n')
	if err != nil {
		w.dead = true
		return "", false
	}
	return strings.TrimRight(line, "\n"), true
}

// saveNPY writes a float32 .npy v1.0 file (the 128-byte header form numpy
// reads without any helper import).
func saveNPY(path string, data []float32, shape []int) error {
	var dims = make([]int, len(shape))
	copy(dims, shape)
	magic := []byte("\x93NUMPY\x01\x00") // v1.0
	var dict string
	if len(dims) == 0 {
		dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (), }"
	} else {
		var parts []byte
		for _, d := range dims {
			parts = append(parts, []byte(fmt.Sprintf("%d,", d))...)
		}
		dict = fmt.Sprintf("{'descr': '<f4', 'fortran_order': False, 'shape': (%s), }", parts)
	}
	// pad to 64-byte alignment of total header
	hdrLen := len(magic) + 2 + len(dict)
	pad := (64 - (hdrLen+1)%64) % 64
	for range pad {
		dict += " "
	}
	dict += "\n"
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := f.Write(magic); err != nil {
		return err
	}
	var hb [2]byte
	binary.LittleEndian.PutUint16(hb[:], uint16(len(dict)))
	if _, err := f.Write(hb[:]); err != nil {
		return err
	}
	if _, err := f.Write([]byte(dict)); err != nil {
		return err
	}
	return binary.Write(f, binary.LittleEndian, data)
}

// randF32 makes deterministic pseudo-random data (local rng, no package
// seed coupling).
func randF32(rng *rand.Rand, n int) []float32 {
	d := make([]float32, n)
	for i := range d {
		d[i] = float32(rng.NormFloat64())
	}
	return d
}

// ---- 验收 A：train_cnn 模型导出 → checker → onnxruntime ----

func buildCNN() (*nn.Sequential[float32], error) {
	conv, err := nn.NewConv2d[float32](1, 4, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	if err != nil {
		return nil, err
	}
	pool, err := nn.NewMaxPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 0)
	if err != nil {
		return nil, err
	}
	flat, err := nn.NewFlatten[float32](1, -1)
	if err != nil {
		return nil, err
	}
	fc, err := nn.NewLinear[float32](4*4*4, 2, true)
	if err != nil {
		return nil, err
	}
	return nn.NewSequential(conv, nn.NewReLU[float32](), pool, flat, fc)
}

func TestAcceptanceCNNORT(t *testing.T) {
	m, err := buildCNN()
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(7))
	x := torchNewMust(randF32(rng, 2*1*8*8), 2, 1, 8, 8)
	msg := runORT(t, "cnn", `{"input_0": [2,1,8,8]}`, x, m)
	if msg[:2] != "OK" {
		t.Fatalf("oracle parity failed: %s", msg)
	}
	t.Logf("acceptance A (train_cnn): %s", msg)
}

// ---- conv 族算子矩阵（stride/pad/dilation/groups）----

func TestConvFamilyMatrixORT(t *testing.T) {
	cases := []struct {
		name          string
		rank          int
		inShape       []int
		k, s, p, d, g int
	}{ // rank 1: [N,C,L]; 2: [N,C,H,W]; 3: [N,C,D,H,W]
		{"c2_plain", 2, []int{2, 3, 8, 8}, 3, 1, 1, 1, 1},
		{"c2_str2", 2, []int{2, 3, 8, 8}, 3, 2, 1, 1, 1},
		{"c2_pad0", 2, []int{2, 3, 8, 8}, 3, 1, 0, 1, 1},
		{"c2_dil2", 2, []int{2, 3, 9, 9}, 3, 1, 2, 2, 1},
		{"c2_grp3", 2, []int{2, 6, 8, 8}, 3, 1, 1, 1, 3},
		{"c1_k5s2", 1, []int{2, 4, 16}, 5, 2, 2, 1, 1},
		{"c1_grp2", 1, []int{2, 4, 16}, 3, 1, 1, 1, 2},
		{"c3_k2s2", 3, []int{1, 2, 6, 6, 6}, 2, 2, 1, 1, 1},
		{"c3_grp2", 3, []int{1, 4, 6, 6, 6}, 3, 1, 1, 1, 2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(11))
			inC := tc.inShape[1]
			outC := inC
			if tc.g > 1 {
				outC = inC // groups must divide; keep inC==outC==g*k
				if inC%tc.g != 0 {
					t.Fatalf("bad groups %d for %v", tc.g, tc.inShape)
				}
			}
			n := 1
			for _, v := range tc.inShape {
				n *= v
			}
			x := torchNewMust(randF32(rng, n), tc.inShape...)
			var wShape []int
			switch tc.rank {
			case 1:
				wShape = []int{outC, inC / tc.g, tc.k}
			case 2:
				wShape = []int{outC, inC / tc.g, tc.k, tc.k}
			default:
				wShape = []int{outC, inC / tc.g, tc.k, tc.k, tc.k}
			}
			wn := outC * (inC / tc.g) * tc.k
			for range tc.rank - 1 {
				wn *= tc.k
			}
			w := torchNewMust(randF32(rng, wn), wShape...)
			b := torchNewMust(randF32(rng, outC), outC)
			model := forwarderFunc[float32](func(in *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
				switch tc.rank {
				case 1:
					return torch.Conv1d(in, w, b, tc.s, tc.p, tc.d, tc.g)
				case 2:
					return torch.Conv2d(in, w, b, []int{tc.s, tc.s}, []int{tc.p, tc.p}, []int{tc.d, tc.d}, tc.g)
				default:
					return torch.Conv3d(in, w, b, []int{tc.s, tc.s, tc.s}, []int{tc.p, tc.p, tc.p}, []int{tc.d, tc.d, tc.d}, tc.g)
				}
			})
			msg := runORT(t, tc.name, `{"input_0": `+shapeJSON(tc.inShape)+`}`, x, model)
			if msg[:2] != "OK" {
				t.Fatalf("oracle parity failed: %s", msg)
			}
			t.Logf("%s: %s", tc.name, msg)
		})
	}
}

// ---- pool family matrix ----

func TestPoolFamilyORT(t *testing.T) {
	cases := []struct {
		name string
		f    func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error)
		out  []int
		in   []int
	}{
		{"mp1", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.MaxPool1d(x, []int{2}, []int{2}, 0, 1)
		}, []int{2, 3, 4}, []int{2, 3, 8}},
		{"mp2", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.MaxPool2d(x, []int{2, 2}, []int{2, 2}, 0, 1)
		}, []int{2, 3, 4, 4}, []int{2, 3, 8, 8}},
		{"mp2pad", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.MaxPool2d(x, []int{3, 3}, []int{2, 2}, 1, 1)
		}, []int{2, 3, 4, 4}, []int{2, 3, 8, 8}},
		{"mp3", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.MaxPool3d(x, []int{2, 2, 2}, []int{2, 2, 2}, 0, 1)
		}, []int{1, 2, 3, 3, 3}, []int{1, 2, 6, 6, 6}},
		{"ap1", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.AvgPool1d(x, []int{2}, []int{2}, 0, true, false)
		}, []int{2, 3, 4}, []int{2, 3, 8}},
		{"ap2", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.AvgPool2d(x, []int{2, 2}, []int{2, 2}, 0, 1, true)
		}, []int{2, 3, 4, 4}, []int{2, 3, 8, 8}},
		{"ap3", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.AvgPool3d(x, []int{2, 2, 2}, []int{2, 2, 2}, 0, 1, true)
		}, []int{1, 2, 3, 3, 3}, []int{1, 2, 6, 6, 6}},
		{"aap2g", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.AdaptiveAvgPool2d(x, 1, 1)
		}, []int{2, 3, 1, 1}, []int{2, 3, 5, 6}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(13))
			n := 1
			for _, v := range tc.in {
				n *= v
			}
			x := torchNewMust(randF32(rng, n), tc.in...)
			model := forwarderFunc[float32](tc.f)
			msg := runORT(t, tc.name, `{"input_0": `+shapeJSON(tc.in)+`}`, x, model)
			if msg[:2] != "OK" {
				t.Fatalf("oracle parity failed: %s", msg)
			}
			t.Logf("%s: %s", tc.name, msg)
		})
	}
}

// ---- activation family matrix (single-op graphs through Export) ----

func TestActivationFamilyORT(t *testing.T) {
	cases := []struct {
		name string
		f    func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error)
	}{
		{"leaky", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.LeakyRelu(0.1) }},
		{"leakyT", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.LeakyReLU(0.2) }},
		{"elu", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.ELU(1.0) }},
		{"celu", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.CELU(0.7) }},
		{"selu", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Selu() }},
		{"softplus", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Softplus() }},
		{"softsign", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Softsign() }},
		{"hardsigmoid", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Hardsigmoid() }},
		{"hardswish", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Hardswish() }},
		{"relu6", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Relu6() }},
		{"clamp", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Clamp(-1, 2) }},
		{"hardtanh", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Hardtanh(-0.5, 1.5) }},
		{"softshrink", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Softshrink(0.5) }},
		{"hardshrink", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Hardshrink(0.5) }},
		{"threshold", func(x *torch.Tensor[float32]) (*torch.Tensor[float32], error) { return x.Threshold(0.25, -3) }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(17))
			x := torchNewMust(randF32(rng, 30), 2, 3, 5)
			model := forwarderFunc[float32](tc.f)
			msg := runORT(t, tc.name, `{"input_0": [2,3,5]}`, x, model)
			if msg[:2] != "OK" {
				t.Fatalf("oracle parity failed: %s", msg)
			}
		})
	}
}

// ---- BN eval export ----

func TestBatchNormEvalORT(t *testing.T) {
	bn, err := nn.NewBatchNorm2d[float32](3, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	// fill running stats with distinct values so eval ≠ identity
	rm, rv := bn.RunningMean(), bn.RunningVar()
	for i := range 3 {
		rm.Data()[i] = float32(i) * 0.5
		rv.Data()[i] = float32(i) + 1.5
	}
	bn.Train(false)
	rng := rand.New(rand.NewSource(19))
	x := torchNewMust(randF32(rng, 2*3*4*4), 2, 3, 4, 4)
	model := forwarderFunc[float32](bn.Forward)
	msg := runORT(t, "bn", `{"input_0": [2,3,4,4]}`, x, model)
	if msg[:2] != "OK" {
		t.Fatalf("oracle parity failed: %s", msg)
	}
	t.Logf("bn eval: %s", msg)
}

// ---- LayerNorm + Softmax + view family ----

func TestNormViewFamilyORT(t *testing.T) {
	rng := rand.New(rand.NewSource(23))
	ln, err := nn.NewLayerNorm[float32]([]int{8}, 1e-5, true)
	if err != nil {
		t.Fatal(err)
	}
	x := torchNewMust(randF32(rng, 2*3*8), 2, 3, 8)
	msg := runORT(t, "ln", `{"input_0": [2,3,8]}`, x, forwarderFunc[float32](ln.Forward))
	if msg[:2] != "OK" {
		t.Fatalf("layerNorm oracle parity failed: %s", msg)
	}
	t.Logf("layerNorm: %s", msg)

	// view family: reshape/transpose/squeeze/unsqueeze/narrow chain
	vx := torchNewMust(randF32(rng, 2*12), 2, 12)
	vmodel := forwarderFunc[float32](func(in *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
		r, err := in.Reshape(2, 3, 4)
		if err != nil {
			return nil, err
		}
		tr, err := r.Transpose(0, 2) // [4,3,2]
		if err != nil {
			return nil, err
		}
		p, err := tr.Permute(2, 1, 0) // back to [2,3,4] through the generic permute
		if err != nil {
			return nil, err
		}
		u, err := p.Reshape(2, 12)
		if err != nil {
			return nil, err
		}
		nw, err := u.Narrow(1, 1, 6)
		if err != nil {
			return nil, err
		}
		return nw.Unsqueeze(2)
	})
	msg = runORT(t, "views", `{"input_0": [2,12]}`, vx, vmodel)
	if msg[:2] != "OK" {
		t.Fatalf("views oracle parity failed: %s", msg)
	}
}

// ---- ConvTranspose 矩阵（含 output_padding）----

func TestConvTransposeFamilyORT(t *testing.T) {
	cases := []struct {
		name string
		ins  func(x, w, b *torch.Tensor[float32]) (*torch.Tensor[float32], error)
	}{
		{"ct1", func(x, w, b *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.ConvTranspose1d(x, w, b, 2, 0, 1, 0, 1)
		}},
		{"ct2", func(x, w, b *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.ConvTranspose2d(x, w, b, []int{2, 2}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1)
		}},
		{"ct2op", func(x, w, b *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.ConvTranspose2d(x, w, b, []int{2, 2}, []int{0, 0}, []int{1, 1}, []int{1, 1}, 1)
		}},
		{"ct3", func(x, w, b *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
			return torch.ConvTranspose3d(x, w, b, []int{2, 2, 2}, []int{0, 0, 0}, []int{0, 0, 0}, []int{1, 1, 1}, 1)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(29))
			var x, w, b *torch.Tensor[float32]
			var inShape []int
			switch tc.name {
			case "ct1":
				x = torchNewMust(randF32(rng, 1*2*5), 1, 2, 5)
				w = torchNewMust(randF32(rng, 2*3*2), 2, 3, 2)
				b = torchNewMust(randF32(rng, 3), 3)
				inShape = []int{1, 2, 5}
			case "ct2", "ct2op":
				x = torchNewMust(randF32(rng, 1*2*4*4), 1, 2, 4, 4)
				w = torchNewMust(randF32(rng, 2*3*2*2), 2, 3, 2, 2)
				b = torchNewMust(randF32(rng, 3), 3)
				inShape = []int{1, 2, 4, 4}
			default:
				x = torchNewMust(randF32(rng, 1*1*3*3*3), 1, 1, 3, 3, 3)
				w = torchNewMust(randF32(rng, 1*2*2*2*2), 1, 2, 2, 2, 2)
				b = torchNewMust(randF32(rng, 2), 2)
				inShape = []int{1, 1, 3, 3, 3}
			}
			model := forwarderFunc[float32](func(in *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
				return tc.ins(in, w, b)
			})
			msg := runORT(t, tc.name, `{"input_0": `+shapeJSON(inShape)+`}`, x, model)
			if msg[:2] != "OK" {
				t.Fatalf("oracle parity failed: %s", msg)
			}
		})
	}
}

// Silence unused imports under some build tags.
var (
	_ = math.Abs
)
