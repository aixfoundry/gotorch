package onnx

import (
	"encoding/binary"
	"fmt"
	"math/rand"
	"os"
	"os/exec"
	"testing"

	torch "github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

func osStat(p string) (os.FileInfo, error) { return os.Stat(p) }

// pyRun runs the python oracle with GOTORCH_REF pointed at dir/ref.npy.
func pyRun(py string, args ...string) (string, error) {
	return pyRunIn(py, "", args...)
}

func pyRunIn(py, dir string, args ...string) (string, error) {
	cmd := exec.Command(py, args...)
	cmd.Env = append(os.Environ(), "GOTORCH_REF="+dir+"/ref.npy")
	out, err := cmd.CombinedOutput()
	return string(out), err
}

// logicalI64Data copies int64 tensor values in logical order.
func logicalI64Data(t *torch.Tensor[int64]) []int64 {
	return t.Clone().Data()
}

// buildTransformer mirrors examples/train_transformer's model: Embedding(16,32)
// → Transformer(32,4,1 enc+1 dec,FF 64,batch_first=false) → Linear(32,16).
type tfModel struct {
	emb  *nn.Embedding[float32]
	tf   *nn.Transformer[float32]
	head *nn.Linear[float32]
}

func buildTransformer() (*tfModel, error) {
	initx.SetSeed(0)
	m := &tfModel{}
	var err error
	if m.emb, err = nn.NewEmbedding[float32](16, 32, 0); err != nil {
		return nil, err
	}
	if m.tf, err = nn.NewTransformer[float32](32, 4, 1, 1, 64, false, false); err != nil {
		return nil, err
	}
	if m.head, err = nn.NewLinear[float32](32, 16, true); err != nil {
		return nil, err
	}
	return m, nil
}

// forwardTF is the teacher-forcing shape (seq-first [S,N]); the causal
// additive mask rides as a frozen [T,T] initializer (training gates dropout
// off at eval — the example never flips Training either).
func (m *tfModel) forwardTF(srcTok, tgtTok *torch.Tensor[int64], tgtMask *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
	srcEmb, err := m.emb.Forward(srcTok)
	if err != nil {
		return nil, err
	}
	tgtEmb, err := m.emb.Forward(tgtTok)
	if err != nil {
		return nil, err
	}
	out, err := m.tf.Forward(srcEmb, tgtEmb, nil, tgtMask, nil, nil, nil, nil)
	if err != nil {
		return nil, err
	}
	return m.head.Forward(out)
}

// TestAcceptanceTransformerORT is acceptance B: the train_transformer-shaped
// model (Embedding → Transformer → head) exports, passes onnx.checker and
// matches gotorch eager on onnxruntime (rel ≤ 1e-5).
func TestAcceptanceTransformerORT(t *testing.T) {
	m, err := buildTransformer()
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(31))
	tok := make([]int64, 8*2)
	for i := range tok {
		tok[i] = int64(1 + rng.Intn(15))
	}
	src, err := torch.New(tok, 8, 2)
	if err != nil {
		t.Fatal(err)
	}
	tgt, err := torch.New(tok, 8, 2)
	if err != nil {
		t.Fatal(err)
	}
	mz := make([]float32, 8*8)
	for i := range 8 {
		for j := range 8 {
			if j > i {
				mz[i*8+j] = -1e9
			}
		}
	}
	mask, err := torch.New(mz, 8, 8)
	if err != nil {
		t.Fatal(err)
	}

	// multi-input trace: int64 tokens + f32 mask, output [T,N,V]
	dir := t.TempDir()
	path := dir + "/tf.onnx"
	eager, err := traceForward(path, m, src, tgt, mask)
	if err != nil {
		t.Fatalf("export tf: %v", err)
	}
	if err := saveNPY64(dir+"/input_0.npy", logicalI64Data(src), src.Shape()); err != nil {
		t.Fatal(err)
	}
	if err := saveNPY64(dir+"/input_1.npy", logicalI64Data(tgt), tgt.Shape()); err != nil {
		t.Fatal(err)
	}
	if err := saveNPY(dir+"/input_2.npy", mask.Data(), mask.Shape()); err != nil {
		t.Fatal(err)
	}
	if err := saveNPY(dir+"/ref.npy", logicalData(eager), eager.Shape()); err != nil {
		t.Fatal(err)
	}
	py := "/home/pana/.local/share/gotorch-pylibs/gotorch-py3"
	if _, err := osStat(py); err != nil {
		t.Skip("python oracle unavailable")
	}
	out, err := pyRunIn(py, dir, "testdata/ort_check.py", path, `{"input_0": [8,2], "input_1": [8,2], "input_2": [8,8]}`)
	if err != nil {
		t.Fatalf("oracle tf: %v\n%s", err, out)
	}
	t.Logf("acceptance B (train_transformer): %s", out)
	if len(out) < 2 || out[:2] != "OK" {
		t.Fatalf("oracle parity failed: %s", out)
	}
}

// TestAcceptanceDynamicShapesORT is acceptance C: the train_cnn-shaped model
// (Conv → ReLU → MaxPool → Flatten → Linear) exported once with dim_param on
// the batch dim, then run on onnxruntime with two different batch sizes;
// each run compares against the gotorch eager output at that shape
// (rel ≤ 1e-5).
func TestAcceptanceDynamicShapesORT(t *testing.T) {
	m, err := buildCNN()
	if err != nil {
		t.Fatal(err)
	}
	py := "/home/pana/.local/share/gotorch-pylibs/gotorch-py3"
	if _, err := osStat(py); err != nil {
		t.Skip("python oracle unavailable")
	}
	dir := t.TempDir()
	path := dir + "/cnn_dyn.onnx"

	mk := func(n int) *torch.Tensor[float32] {
		rng := rand.New(rand.NewSource(int64(n) * 7))
		x := torchNewMust(randF32(rng, n*1*8*8), n, 1, 8, 8)
		return x
	}
	x4 := mk(4)
	torch.TraceGraphStart()
	defer torch.TraceGraphTake()
	torch.TraceMarkInput(x4)
	eager, err := m.Forward(x4)
	if err != nil {
		t.Fatal(err)
	}
	torch.TraceMarkOutput(eager)
	trace := torch.TraceGraphTake()
	bs, err := buildModelDyn(trace, []map[int]string{{0: "N"}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, bs, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{4, 6} { // same .onnx, two different shapes
		xn := mk(n)
		eagerN, err := m.Forward(xn)
		if err != nil {
			t.Fatal(err)
		}
		if err := saveNPY(dir+"/input_0.npy", logicalData(xn), xn.Shape()); err != nil {
			t.Fatal(err)
		}
		if err := saveNPY(dir+"/ref.npy", logicalData(eagerN), eagerN.Shape()); err != nil {
			t.Fatal(err)
		}
		feeds := fmt.Sprintf(`{"input_0": [%d,1,8,8]}`, n)
		out, err := pyRunIn(py, dir, "testdata/ort_check.py", path, feeds)
		if err != nil {
			t.Fatalf("oracle dyn n=%d: %v\n%s", n, err, out)
		}
		t.Logf("acceptance C dynamic batch=%d: %s", n, out)
		if len(out) < 2 || out[:2] != "OK" {
			t.Fatalf("oracle parity failed at n=%d: %s", n, out)
		}
	}
}

// saveNPY64 writes an int64 .npy file (token inputs for the transformer).
func saveNPY64(path string, data []int64, shape []int) error {
	var dims = make([]int, len(shape))
	copy(dims, shape)
	magic := []byte("\x93NUMPY\x01\x00")
	var parts []byte
	for _, d := range dims {
		parts = append(parts, []byte(fmt.Sprintf("%d,", d))...)
	}
	dict := fmt.Sprintf("{'descr': '<i8', 'fortran_order': False, 'shape': (%s), }", parts)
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

// traceForward marks the three typed inputs in order and writes the model.
func traceForward(path string, m *tfModel, src, tgt *torch.Tensor[int64], mask *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
	torch.TraceGraphStart()
	defer torch.TraceGraphTake()
	torch.TraceMarkInput(src)
	torch.TraceMarkInput(tgt)
	torch.TraceMarkInput(mask)
	out, err := m.forwardTF(src, tgt, mask)
	if err != nil {
		return nil, err
	}
	torch.TraceMarkOutput(out)
	trace := torch.TraceGraphTake()
	if len(trace.Ops) == 0 {
		return nil, fmt.Errorf("empty trace")
	}
	bs, err := buildModel(trace)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(path, bs, 0o644); err != nil {
		return nil, err
	}
	return out, nil
}
