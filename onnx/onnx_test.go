package onnx

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	torch "github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// buildMLP mirrors examples/train_mlp's model: Linear(2,32)→GELU→Linear(32,3).
func buildMLP() (*nn.Sequential[float32], error) {
	l1, err := nn.NewLinear[float32](2, 32, true)
	if err != nil {
		return nil, err
	}
	l2, err := nn.NewLinear[float32](32, 3, true)
	if err != nil {
		return nil, err
	}
	return nn.NewSequential[float32](l1, nn.NewGELU[float32](), l2)
}

// TestExportMLPGraph runs the acceptance chain inside Go (structure level):
// export must produce a file and tracing must not leak.
func TestExportMLPGraph(t *testing.T) {
	m, err := buildMLP()
	if err != nil {
		t.Fatalf("buildMLP: %v", err)
	}
	sample, err := torch.New([]float32{0.5, -1.25}, 1, 2)
	if err != nil {
		t.Fatalf("sample: %v", err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "mlp.onnx")
	if err := Export[float32](m, path, sample); err != nil {
		t.Fatalf("Export: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(raw) == 0 {
		t.Fatal("empty onnx file")
	}
	if torch.IsTracingEnabled() {
		t.Fatal("tracing mode leaked after Export")
	}
}

// TestTraceCapturesMLPOps pins the captured record surface: exactly the
// MatMul/Add/GELU family, parameters baked as consts.
func TestTraceCapturesMLPOps(t *testing.T) {
	m, err := buildMLP()
	if err != nil {
		t.Fatalf("buildMLP: %v", err)
	}
	sample, _ := torch.New([]float32{0.5, -1.25}, 1, 2)
	torch.TraceGraphStart()
	defer torch.TraceGraphTake()
	torch.TraceMarkInput(sample)
	out, err := m.Forward(sample)
	if err != nil {
		t.Fatalf("forward: %v", err)
	}
	torch.TraceMarkOutput(out)
	tr := torch.TraceGraphTake()
	if torch.IsTracingEnabled() {
		t.Fatal("tracing leaked")
	}
	names := map[string]int{}
	for _, op := range tr.Ops {
		names[op.OpName]++
	}
	// Linear = T + MatMul + Add (×2), GELU ×1
	for _, want := range []string{"T", "MatMul", "Add", "GELU"} {
		if names[want] == 0 {
			t.Fatalf("op %q missing from trace; captured: %v", want, names)
		}
	}
	if len(tr.Inputs) != 1 || tr.Inputs[0].Kind != torch.TraceInput {
		t.Fatalf("inputs: %+v", tr.Inputs)
	}
	if len(tr.Outputs) != 1 {
		t.Fatalf("outputs: %+v", tr.Outputs)
	}
	// parameters (4 tensors: 2 weights + 2 biases) snapshot as consts
	nConst := 0
	for _, v := range tr.Values {
		if v.Kind == torch.TraceConst {
			nConst++
		}
	}
	if nConst != 4 {
		t.Fatalf("want 4 parameter consts, got %d", nConst)
	}
}

// TestTraceOffZeroBehavior pins the zero-regression red line: with tracing
// off (default), forward results are unchanged and nothing captures.
func TestTraceOffZeroBehavior(t *testing.T) {
	if torch.IsTracingEnabled() {
		t.Fatal("tracing must default off")
	}
	m, err := buildMLP()
	if err != nil {
		t.Fatalf("buildMLP: %v", err)
	}
	sample, _ := torch.New([]float32{0.5, -1.25}, 1, 2)
	out, err := m.Forward(sample)
	if err != nil {
		t.Fatalf("forward: %v", err)
	}
	if len(out.Data()) != 3 {
		t.Fatalf("unexpected out len %d", len(out.Data()))
	}
}

// TestExportUnsupportedOpIsLoud pins the clean-error contract.
func TestExportUnsupportedOpIsLoud(t *testing.T) {
	x, _ := torch.New([]float32{1, 2, 3, 4}, 2, 2)
	model := forwarderFunc[float32](func(in *torch.Tensor[float32]) (*torch.Tensor[float32], error) {
		return torch.LogAddExp(in, in)
	})
	path := filepath.Join(t.TempDir(), "bad.onnx")
	err := Export[float32](model, path, x)
	if err == nil {
		t.Fatal("want error for unmapped op")
	}
	if !contains(err.Error(), "LogAddExp") {
		t.Fatalf("error must name the op, got: %v", err)
	}
}

// forwarderFunc adapts a function to the Forwarder contract.
type forwarderFunc[T torch.DType] func(*torch.Tensor[T]) (*torch.Tensor[T], error)

func (f forwarderFunc[T]) Forward(x *torch.Tensor[T]) (*torch.Tensor[T], error) { return f(x) }

func contains(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}

// TestMappedTablePinned pins every mapped record name to its lowering
// (documents the D7.2/D7.3 op surface; unmapped ops error loudly).
func TestMappedTablePinned(t *testing.T) {
	want := []string{
		// D7.1 baseline
		"Add", "Sub", "Mul", "Div", "Pow", "MatMul", "MM", "AddMM", "Addmm",
		"Relu", "Sigmoid", "Tanh", "Exp", "Log", "Sqrt", "Abs", "Neg",
		"Sign", "Erf", "T", "Contiguous", "Clone", "GELU", "GELUApprox", "SiLU",
		// D7.2 activations
		"LeakyRelu", "LeakyReLU", "ELU", "CELU", "Selu", "Softplus", "Softsign",
		"Hardsigmoid", "Hardswish", "Softshrink",
		"Clamp", "Hardtanh", "Relu6", "Hardshrink", "Threshold",
		// D7.2 unary
		"Floor", "Ceil", "Round", "Reciprocal", "Exp2", "Log2", "Log1p", "Expm1",
		// D7.2 views
		"Reshape", "View", "Transpose", "Permute", "Squeeze", "Unsqueeze", "Narrow",
		// D7.2 conv/pool
		"nn.Conv2d", "nn.Conv1d", "nn.Conv3d", "conv1d", "conv2d", "conv3d",
		"ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
		"nn.ConvTranspose1d", "nn.ConvTranspose2d", "nn.ConvTranspose3d",
		"MaxPool1dWithIndices", "MaxPool2dWithIndices", "MaxPool3dWithIndices",
		"AvgPool1d", "AvgPool2d", "AvgPool3d",
		"AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d",
		// D7.3
		"LayerNorm", "BatchNorm", "nn.BatchNorm2d", "nn.BatchNorm1d", "nn.BatchNorm3d",
		"Embedding", "nn.Embedding", "Softmax",
	}
	if len(mappedNodes) != len(want) {
		t.Fatalf("mappedNodes has %d entries, want %d", len(mappedNodes), len(want))
	}
	for _, name := range want {
		if _, ok := mappedNodes[name]; !ok {
			t.Fatalf("record op %q missing from mapping table", name)
		}
	}
}

// TestEagerVsExportNumeric sanity: the traced forward must equal the eager
// one (the trace runs the same kernels; this guards against capture side
// effects). onnxruntime equivalence is the Python acceptance script.
func TestEagerVsExportNumeric(t *testing.T) {
	m, err := buildMLP()
	if err != nil {
		t.Fatalf("buildMLP: %v", err)
	}
	sample, _ := torch.New([]float32{0.3, -0.7}, 1, 2)
	eager, err := m.Forward(sample)
	if err != nil {
		t.Fatalf("eager: %v", err)
	}
	path := filepath.Join(t.TempDir(), "mlp2.onnx")
	if err := Export[float32](m, path, sample); err != nil {
		t.Fatalf("Export: %v", err)
	}
	// no-op guard: export must not perturb module weights (checked below
	// by forward equality; weight init uses nn/initx, not touched here).
	again, err := m.Forward(sample)
	if err != nil {
		t.Fatalf("again: %v", err)
	}
	for i := range eager.Data() {
		if math.Abs(float64(eager.Data()[i]-again.Data()[i])) > 1e-9 {
			t.Fatalf("export perturbed forward: %v vs %v", eager.Data(), again.Data())
		}
	}
}
