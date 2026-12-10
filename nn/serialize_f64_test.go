package nn

import (
	"bytes"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestF64StateDictRoundTrip: Save/LoadModule on an f64 model round-trips
// bitwise and reproduces identical forwards (GTCH is dtype-aware).
func TestF64StateDictRoundTrip(t *testing.T) {
	initx.SetSeed(9)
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
