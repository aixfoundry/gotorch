package nn

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Module registry semantics: prefix naming and order, Train recursion,
// ZeroGrad, duplicate registration errors, train/eval branches of Dropout
// and BatchNorm running-stat updates (hand-checked, float32 tol 1e-5).
func TestModuleRegistry(t *testing.T) {
	fc1, _ := NewLinear[float32](4, 3, true)
	fc2, _ := NewLinear[float32](3, 2, false)
	relu := NewReLU[float32]()
	seq, err := NewSequential[float32](fc1, relu, fc2)
	if err != nil {
		t.Fatal(err)
	}

	t.Run("parameterNamesAndOrder", func(t *testing.T) {
		// stage 1 (ReLU) has no parameters
		want := []string{"0.weight", "0.bias", "2.weight"}
		var got []string
		for name := range seq.Parameters() {
			got = append(got, name)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("params %v want %v", got, want)
		}
	})

	t.Run("bufferNamesAndOrder", func(t *testing.T) {
		// Sequential(fc1, relu, fc2) has no buffers; a BatchNorm child's
		// buffers are checked in TestBatchNormRunning and nested naming in
		// TestModuleNesting below.
		var got []string
		for name := range seq.Buffers() {
			got = append(got, name)
		}
		if len(got) != 0 {
			t.Fatalf("expected no buffers, got %v", got)
		}
	})

	t.Run("modulesPrefixOrder", func(t *testing.T) {
		want := []string{"", "0", "1", "2"}
		var got []string
		for name := range seq.Modules() {
			got = append(got, name)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("modules %v want %v", got, want)
		}
	})

	t.Run("trainRecursion", func(t *testing.T) {
		seq.Train(false)
		if fc1.Training || fc2.Training || relu.Training {
			t.Fatal("eval must propagate to all children")
		}
		seq.Train(true)
		if !fc1.Training || !fc2.Training || !relu.Training {
			t.Fatal("train must propagate to all children")
		}
	})

	t.Run("zeroGrad", func(t *testing.T) {
		x, _ := gotorch.New([]float32{0.5, -1, 2, 0.25}, 1, 4)
		seq.Train(false)
		out, err := seq.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := out.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if fc1.Weight().Grad() == nil {
			t.Fatal("no grad before ZeroGrad")
		}
		seq.ZeroGrad()
		for name, p := range seq.Parameters() {
			if p.Grad() != nil {
				t.Fatalf("%s: grad not cleared", name)
			}
		}
	})

	t.Run("duplicateRegistration", func(t *testing.T) {
		var m Module[float32]
		p, _ := gotorch.Zeros[float32](1)
		if err := m.RegisterParameter("w", p); err != nil {
			t.Fatal(err)
		}
		if err := m.RegisterParameter("w", p); err == nil {
			t.Fatal("duplicate parameter must error")
		}
		if err := m.RegisterBuffer("w", p); err != nil {
			t.Fatal("buffer and parameter namespaces are separate maps: same name allowed")
		}
		var c Module[float32]
		if err := c.RegisterModule("sub", &Module[float32]{}); err != nil {
			t.Fatal(err)
		}
		if err := c.RegisterModule("sub", &Module[float32]{}); err == nil {
			t.Fatal("duplicate child must error")
		}
	})
}

// TestModuleNesting: BatchNorm buffers get dotted names through Sequential.
func TestModuleNesting(t *testing.T) {
	fc, _ := NewLinear[float32](4, 3, true)
	bn, _ := NewBatchNorm2d[float32](3, 0.1, 1e-5)
	seq, err := NewSequential[float32](fc, bn)
	if err != nil {
		t.Fatal(err)
	}
	wantP := []string{"0.weight", "0.bias", "1.weight", "1.bias"}
	var gotP []string
	for name := range seq.Parameters() {
		gotP = append(gotP, name)
	}
	if !slices.Equal(gotP, wantP) {
		t.Fatalf("params %v want %v", gotP, wantP)
	}
	wantB := []string{"1.running_mean", "1.running_var", "1.num_batches_tracked"}
	var gotB []string
	for name := range seq.Buffers() {
		gotB = append(gotB, name)
	}
	if !slices.Equal(gotB, wantB) {
		t.Fatalf("buffers %v want %v", gotB, wantB)
	}
}

func TestDropout(t *testing.T) {
	t.Run("evalIdentity", func(t *testing.T) {
		d, _ := NewDropout[float32](0.5)
		d.Train(false)
		x, _ := gotorch.New([]float32{1, -2, 3, -4}, 2, 2)
		out, err := d.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Data(), x.Data()) {
			t.Fatalf("eval dropout must be identity, got %v", out.Data())
		}
	})

	t.Run("trainScaledZero", func(t *testing.T) {
		initx.SetSeed(3)
		d, _ := NewDropout[float32](0.5)
		d.Train(true)
		x, _ := gotorch.Ones[float32](100)
		out, err := d.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		kept := 0
		for _, v := range out.Data() {
			switch v {
			case 0:
			case 2: // 1/(1-p) = 2
				kept++
			default:
				t.Fatalf("value %v neither 0 nor scaled 2", v)
			}
		}
		if kept < 35 || kept > 65 { // p=0.5 over 100 draws
			t.Fatalf("kept %d outside binomial band", kept)
		}
	})

	t.Run("pZeroIdentity", func(t *testing.T) {
		d, _ := NewDropout[float32](0)
		d.Train(true)
		x, _ := gotorch.New([]float32{1, 2}, 2)
		out, err := d.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Data(), x.Data()) {
			t.Fatal("p=0 train dropout is identity")
		}
	})
}

func TestBatchNormRunning(t *testing.T) {
	initx.SetSeed(11)
	bn, _ := NewBatchNorm2d[float32](2, 0.1, 1e-5)
	bn.Train(true)
	// batch [1,2,1,2]: ch0 = {1, 3}, ch1 = {5, 7} → means 2, 6; vars 1, 1.
	x, _ := gotorch.New([]float32{1, 3, 5, 7}, 1, 2, 1, 2)
	if _, err := bn.Forward(x); err != nil {
		t.Fatal(err)
	}
	rm, rv := bn.RunningMean().Data(), bn.RunningVar().Data()
	// running = 0.9·0 + 0.1·mean; var: 0.9·1 + 0.1·1 = 1 (batch var = 1)
	wantRM := []float32{0.2, 0.6}
	wantRV := []float32{1, 1}
	const tol = 1e-5
	for i := range 2 {
		if absF32(rm[i], wantRM[i]) > tol {
			t.Fatalf("running_mean[%d]=%v want %v", i, rm[i], wantRM[i])
		}
		if absF32(rv[i], wantRV[i]) > tol {
			t.Fatalf("running_var[%d]=%v want %v", i, rv[i], wantRV[i])
		}
	}
	// eval path normalizes with running stats: (x−rm)/sqrt(rv+eps)
	bn.Train(false)
	out, err := bn.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	invstd := float32(1 / math.Sqrt(1+1e-5))
	want := []float32{(1 - 0.2) * invstd, (3 - 0.2) * invstd, (5 - 0.6) * invstd, (7 - 0.6) * invstd}
	for i := range 4 {
		if absF32(out.Data()[i], want[i]) > 1e-4 { // float32 sqrt rounding
			t.Fatalf("eval out[%d]=%v want %v", i, out.Data()[i], want[i])
		}
	}
}

// absF32 is the test-only |a−b| for float32.
func absF32(a, b float32) float32 {
	v := a - b
	if v < 0 {
		return -v
	}
	return v
}
