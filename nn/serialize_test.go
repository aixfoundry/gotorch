package nn

import (
	"bytes"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
	"github.com/aixfoundry/gotorch/optim"
)

// sameF32Bits compares float32 slices bitwise.
func sameF32Bits(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

// TestStateDictKeys checks params+buffers keys and the prefix naming rule.
func TestStateDictKeys(t *testing.T) {
	fc, err := NewLinear[float32](4, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	bn, err := NewBatchNorm2d[float32](3, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	seq, err := NewSequential[float32](fc, bn)
	if err != nil {
		t.Fatal(err)
	}
	sd := seq.StateDict()
	want := []string{ // sorted: StateDict keys are a map
		"0.bias", "0.weight",
		"1.bias", "1.num_batches_tracked", "1.running_mean", "1.running_var", "1.weight",
	}
	if got := slices.Sorted(maps.Keys(sd)); !slices.Equal(got, want) {
		t.Fatalf("keys %v want %v", got, want)
	}
	if sd["0.weight"] != fc.Weight() {
		t.Error("state dict must expose the registered tensors themselves")
	}
	if sd["1.running_mean"] != bn.RunningMean() {
		t.Error("buffer key must map to the running-stat tensor")
	}
}

// TestLoadStateDictStrict covers strict=True failures and the non-contiguous
// source path.
func TestLoadStateDictStrict(t *testing.T) {
	m, err := NewLinear[float32](3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	before := slices.Clone(m.Weight().Data())

	cases := []struct {
		name   string
		mutate func(sd map[string]*gotorch.Tensor[float32])
	}{
		{"missing key", func(sd map[string]*gotorch.Tensor[float32]) { delete(sd, "bias") }},
		{"unexpected key", func(sd map[string]*gotorch.Tensor[float32]) { sd["extra"] = m.Weight() }},
		{"shape mismatch", func(sd map[string]*gotorch.Tensor[float32]) {
			bad, _ := gotorch.Zeros[float32](3, 2)
			sd["weight"] = bad
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sd := m.StateDict()
			tc.mutate(sd)
			if err := m.LoadStateDict(sd); err == nil {
				t.Fatal("LoadStateDict must error")
			}
			// Validation happens before any copy, so a failed load is a no-op.
			if !sameF32Bits(m.Weight().Data(), before) {
				t.Fatal("failed load mutated the module")
			}
		})
	}

	t.Run("non contiguous source", func(t *testing.T) {
		base, err := gotorch.New([]float32{1, 2, 3, 4, 5, 6}, 3, 2)
		if err != nil {
			t.Fatal(err)
		}
		tr, err := base.Transpose(0, 1) // [2,3]: [[1,3,5],[2,4,6]]
		if err != nil {
			t.Fatal(err)
		}
		sd := m.StateDict()
		sd["weight"] = tr
		if err := m.LoadStateDict(sd); err != nil {
			t.Fatalf("LoadStateDict: %v", err)
		}
		if !slices.Equal(m.Weight().Data(), []float32{1, 3, 5, 2, 4, 6}) {
			t.Fatalf("weight %v want row-major transposed source", m.Weight().Data())
		}
	})
}

// TestSaveLoadEndToEnd trains one step, saves, loads into a fresh model and
// requires identical parameters (buffers included) and bitwise identical
// forward outputs.
func TestSaveLoadEndToEnd(t *testing.T) {
	initx.SetSeed(7)
	m1, err := NewLinear[float32](2, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	x, err := gotorch.New([]float32{0.5, -1, 2, 0.25}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	tgt, err := gotorch.New([]float32{1, -1}, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	o := optim.NewSGD([]*gotorch.Tensor[float32]{m1.Weight(), m1.Bias()},
		optim.WithLR(0.5), optim.WithMomentum(0.9))
	o.ZeroGrad()
	out, err := m1.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := MSELoss(out, tgt, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	o.Step(nil)

	var buf bytes.Buffer
	if err := m1.Save(&buf); err != nil {
		t.Fatalf("Save: %v", err)
	}

	m2, err := NewLinear[float32](2, 1, true) // different random init, overwritten below
	if err != nil {
		t.Fatal(err)
	}
	if err := LoadModule(&m2.Module, bytes.NewReader(buf.Bytes())); err != nil {
		t.Fatalf("LoadModule: %v", err)
	}

	sd1, sd2 := m1.StateDict(), m2.StateDict()
	if len(sd1) != len(sd2) {
		t.Fatalf("state dict sizes %d and %d", len(sd1), len(sd2))
	}
	for k, v := range sd1 {
		w, ok := sd2[k]
		if !ok {
			t.Fatalf("loaded model missing key %q", k)
		}
		if !sameF32Bits(v.Data(), w.Data()) {
			t.Fatalf("state %q: %v want %v", k, w.Data(), v.Data())
		}
	}

	y1, err := m1.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	y2, err := m2.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !sameF32Bits(y1.Data(), y2.Data()) {
		t.Fatalf("outputs differ: %v vs %v", y1.Data(), y2.Data())
	}
}

// TestSaveLoadBuffers round-trips a BatchNorm's running statistics.
func TestSaveLoadBuffers(t *testing.T) {
	bn1, err := NewBatchNorm2d[float32](2, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	x, err := gotorch.New([]float32{1, 2, 3, 4}, 2, 2, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	bn1.Train(true)
	if _, err := bn1.Forward(x); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := bn1.Save(&buf); err != nil {
		t.Fatalf("Save: %v", err)
	}
	bn2, err := NewBatchNorm2d[float32](2, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := LoadModule(&bn2.Module, bytes.NewReader(buf.Bytes())); err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	if !sameF32Bits(bn1.RunningMean().Data(), bn2.RunningMean().Data()) ||
		!sameF32Bits(bn1.RunningVar().Data(), bn2.RunningVar().Data()) {
		t.Fatal("running buffers did not round-trip")
	}
	for k, v := range bn1.StateDict() {
		if !sameF32Bits(v.Data(), bn2.StateDict()[k].Data()) {
			t.Fatalf("state %q did not round-trip", k)
		}
	}
}

func TestModulePTInterop(t *testing.T) {
	lin, err := NewLinear[float64](4, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	m, _ := NewSequential(lin)
	var buf bytes.Buffer
	if err := m.SavePT(&buf); err != nil {
		t.Fatal(err)
	}
	// 往返：同一结构读回，权重逐位一致
	lin2, _ := NewLinear[float64](4, 2, true)
	m2, _ := NewSequential(lin2)
	if err := LoadModulePT(&m2.Module, &buf); err != nil {
		t.Fatal(err)
	}
	w1 := lin.Weight().Data()
	w2 := lin2.Weight().Data()
	if !slices.Equal(w1, w2) {
		t.Fatal("PT round-trip weights differ")
	}
	// 真 torch fixture：dtype 不符应报错且含键名
	f, err := os.Open("../testdata/pt_mixed.pt")
	if err != nil {
		t.Skip("testdata missing")
	}
	defer f.Close()
	m3, _ := NewSequential(lin)
	err = LoadModulePT(&m3.Module, f)
	if err == nil || !strings.Contains(err.Error(), "is *gotorch.Tensor[") {
		t.Fatalf("want dtype-mismatch error naming an entry, got %v", err)
	}
}
