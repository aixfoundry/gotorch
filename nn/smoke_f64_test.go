package nn

import (
	"bytes"
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// float64 smoke tests: the genericized nn package must train and pin
// identically at f64. All expected numbers below were generated with real
// PyTorch 2.12.1 via /home/pana/.local/share/gotorch-pylibs/gotorch-py3
// (torch.float64 tensors, wrapper printed with 9 decimals).

// f64Close compares within rel+abs tolerance.
func f64Close(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol*max(1, math.Max(math.Abs(a), math.Abs(b)))
}

// checkF64 asserts got ≈ want elementwise.
func checkF64(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range want {
		if !f64Close(got[i], want[i], tol) {
			t.Fatalf("%s[%d]: got %v want %v", name, i, got[i], want[i])
		}
	}
}

// TestF64LinearTrainLoop: Linear(4,8)→ReLU→Linear(8,2) trained by a manual
// full-gradient-descent step (w -= lr·g) for a few epochs on a fixed MSE
// target; asserts the loss drops. optim still assumes float32 parameters
// (its buffers and hyperparameter math are f32), so a float64 model needs a
// hand-rolled update like this one until the optim batch lands.
func TestF64LinearTrainLoop(t *testing.T) {
	SetSeed(5)
	l1, err := NewLinear[float64](4, 8, true)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := NewLinear[float64](8, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	seq, err := NewSequential[float64](l1, NewReLU[float64](), l2)
	if err != nil {
		t.Fatal(err)
	}
	x, err := gotorch.New([]float64{
		0.5, -1, 2, 0.25,
		-0.75, 0.5, -2, 1.5,
		1.25, -0.5, 0.75, -1.25,
	}, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	y, err := gotorch.New([]float64{1, -1, -1, 1, 0.5, 0.5}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	const lr = 0.3
	first := math.Inf(1)
	for epoch := range 30 {
		seq.ZeroGrad()
		out, err := seq.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := MSELoss(out, y, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		v, err := loss.Item()
		if err != nil {
			t.Fatal(err)
		}
		if epoch == 0 {
			first = v
		}
		// manual SGD: every parameter w ← w − lr·g (optim is f32-only for now)
		for _, p := range seq.Parameters() {
			pd, gd := p.Data(), p.Grad().Data()
			for i := range pd {
				pd[i] -= lr * gd[i]
			}
		}
	}
	last := math.Inf(1)
	out, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := MSELoss(out, y, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	last, err = loss.Item()
	if err != nil {
		t.Fatal(err)
	}
	if !(last < first) {
		t.Fatalf("f64 training did not converge: first %v last %v", first, last)
	}
	if math.IsNaN(last) || math.IsInf(last, 0) {
		t.Fatalf("f64 loss non-finite: %v", last)
	}
}

// TestF64Conv2dForwardPinned pins the Conv2d f64 forward against real torch
// 2.12.1 (wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3):
// F.conv2d(X, W, B, stride=1, padding=1, dilation=1) on float64 tensors.
func TestF64Conv2dForwardPinned(t *testing.T) {
	c, err := NewConv2d[float64](2, 3, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	copy(c.Weight().Data(), conv2dF64W)
	copy(c.Bias().Data(), conv2dF64B)
	x, err := gotorch.New(conv2dF64X, 1, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	checkF64(t, "conv2d_f64", out.Data(), conv2dF64Out, 1e-9) // pins printed at 9 decimals
}

// TestF64LSTMCellSingleStepPinned pins one LSTMCell step (in=3, H=2,
// gate order i,f,g,o) against real torch 2.12.1 nn.LSTMCell.float64().
func TestF64LSTMCellSingleStepPinned(t *testing.T) {
	c, err := NewLSTMCell[float64](3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(c.weightIH.Data(), lstmF64WIH)
	copy(c.weightHH.Data(), lstmF64WHH)
	copy(c.biasIH.Data(), lstmF64BIH)
	copy(c.biasHH.Data(), lstmF64BHH)
	x, _ := gotorch.New(lstmF64X, 1, 3)
	h, _ := gotorch.New(lstmF64H, 1, 2)
	cc, _ := gotorch.New(lstmF64C, 1, 2)
	hy, cy, err := c.Forward(x, h, cc)
	if err != nil {
		t.Fatal(err)
	}
	checkF64(t, "lstm_hy_f64", hy.Data(), lstmF64HY, 1e-9) // pins printed at 9 decimals
	checkF64(t, "lstm_cy_f64", cy.Data(), lstmF64CY, 1e-9)
}

// TestF64StateDictRoundTrip: Save/LoadModule on an f64 model round-trips
// bitwise and reproduces identical forwards (GTCH is dtype-aware).
func TestF64StateDictRoundTrip(t *testing.T) {
	SetSeed(9)
	m1, err := NewLinear[float64](3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := m1.Save(&buf); err != nil {
		t.Fatal(err)
	}
	m2, err := NewLinear[float64](3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := LoadModule(&m2.Module, bytes.NewReader(buf.Bytes())); err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	sd1, sd2 := m1.StateDict(), m2.StateDict()
	for k, v := range sd1 {
		if !slices.Equal(v.Data(), sd2[k].Data()) {
			t.Fatalf("state %q did not round-trip bitwise", k)
		}
	}
	x, _ := gotorch.New([]float64{0.5, -1, 2}, 1, 3)
	y1, err := m1.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	y2, err := m2.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y1.Data(), y2.Data()) {
		t.Fatalf("f64 forwards differ after round-trip: %v vs %v", y1.Data(), y2.Data())
	}
	// an f32 container must be rejected (dtype-aware strictness)
	if err := LoadModule(&Module[float32]{}, bytes.NewReader(buf.Bytes())); err == nil {
		t.Fatal("loading an f64 container into an f32 module must error")
	}
}

// torch 2.12.1 pins (float64, printed at 9 decimals).
var (
	conv2dF64W   = []float64{-0.24, -0.22, -0.2, -0.18, -0.16, -0.14, -0.12, -0.1, -0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22}
	conv2dF64B   = []float64{-0.1, 0.0, 0.1}
	conv2dF64X   = []float64{-0.6, -0.548913043, -0.497826087, -0.44673913, -0.395652174, -0.344565217, -0.293478261, -0.242391304, -0.191304348, -0.140217391, -0.089130435, -0.038043478, 0.013043478, 0.064130435, 0.115217391, 0.166304348, 0.217391304, 0.268478261, 0.319565217, 0.370652174, 0.42173913, 0.472826087, 0.523913043, 0.575}
	conv2dF64Out = []float64{0.006695652, 0.110826087, 0.080173913, 0.049521739, -0.030608696, 0.079652174, 0.241913043, 0.172434783, 0.102956522, -0.015391304, -0.051130435, -0.036, -0.105478261, -0.174956522, -0.162521739, -0.116956522, -0.156913043, -0.19573913, -0.234565217, -0.182869565, 0.012782609, 0.039347826, 0.041391304, 0.043434783, 0.024521739, 0.057217391, 0.12973913, 0.125652174, 0.121565217, 0.06026087, 0.057217391, 0.113391304, 0.109304348, 0.105217391, 0.043913043, 0.019913043, 0.033173913, 0.027043478, 0.020913043, 0.003043478, 0.018869565, -0.032130435, 0.002608696, 0.037347826, 0.079652174, 0.034782609, 0.017565217, 0.078869565, 0.140173913, 0.135913043, 0.165565217, 0.262782609, 0.324086957, 0.385391304, 0.250347826, 0.156782609, 0.22326087, 0.249826087, 0.276391304, 0.188956522}
	lstmF64WIH   = []float64{0.049387928, -0.425956607, 0.225159332, 0.221876353, -0.377932221, -0.105979174, -0.414242893, 0.183474928, -0.190471724, 0.496768445, 0.501965404, 0.072033264, -0.30145517, -0.415327102, -0.07765422, -0.198999718, 0.311664969, -0.603795767, 0.664566696, -0.554673612, 0.541470647, -0.122792311, 0.363727897, 0.275555998}
	lstmF64WHH   = []float64{0.029599562, 0.131848827, 0.536982775, 0.18185243, 0.375153631, -0.546988726, 0.503379285, 0.243364334, 0.179110959, 0.097683497, 0.344690144, 0.649430335, -0.157342613, -0.39393419, -0.177905127, -0.430970073}
	lstmF64BIH   = []float64{0.340152293, -0.349480569, -0.377382189, 0.610111177, 0.647056639, 0.081327319, -0.122444518, -0.091276757}
	lstmF64BHH   = []float64{0.334974051, -0.660281479, -0.577879071, 0.564842522, 0.698084235, -0.042019818, -0.558722198, 0.019320369}
	lstmF64X     = []float64{0.5, -1.0, 2.0}
	lstmF64H     = []float64{0.1, -0.2}
	lstmF64C     = []float64{0.3, 0.4}
	lstmF64HY    = []float64{0.523466376, -0.00450694}
	lstmF64CY    = []float64{0.790916719, -0.00849472}
)
