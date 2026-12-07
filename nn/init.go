package nn

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/aixfoundry/gotorch"
)

// Init functions transcribed from torch/nn/init.py. All operate on float32
// parameters in place. fan is computed from the weight's natural layout
// (receptive field convention): Linear keeps [out,in], so fan_out=dim0,
// fan_in=dim1 — the x@W.T contract of docs/architecture/04-nn.md.

// defaultRNG is the package-level source; SetSeed fixes it (testable init).
var defaultRNG = rand.New(rand.NewPCG(0x5EED, 0))

// SetSeed re-seeds the package RNG used by every *_ init function.
func SetSeed(seed int64) { defaultRNG = rand.New(rand.NewPCG(2, uint64(seed))) }

// initError wraps shape errors with the op name.
func initError(op string, err error) error {
	return fmt.Errorf("nn: %s: %w", op, err)
}

// calculateGain returns the recommended gain for nonlinearity (init.py
// calculate_gain): relu/leaky → sqrt(2), tanh → 5/3, sigmoid → 1, linear → 1.
func calculateGain(nonlinear string) float64 {
	switch nonlinear {
	case "relu", "leaky_relu":
		return math.Sqrt2
	case "tanh":
		return 5.0 / 3.0
	default: // linear, sigmoid, ""
		return 1
	}
}

// fanOutIn computes (fan_out, fan_in) for a weight of the gotorch layout.
// For Linear ([out,in]) dim0 is fan_out; for conv weights
// ([outC, inC/groups, *kernel]) dim0 is fan_out and dim1 scales with the
// receptive field. This matches kaiming_uniform_(w, a=sqrt(5)) in
// torch/nn/modules/linear.py reset_parameters.
func fanOutIn(w *gotorch.Tensor[float32]) (out, in int, err error) {
	sizes := w.Shape()
	if len(sizes) < 2 {
		return 0, 0, fmt.Errorf("%w: need >=2 dims, got %v", gotorch.ErrShapeMismatch, sizes)
	}
	numFeat := sizes[1]
	for _, s := range sizes[2:] {
		numFeat *= s
	}
	return sizes[0], numFeat, nil
}

// fillUniform_ fills w in place with U(from, to).
func fillUniform_(w *gotorch.Tensor[float32], from, to float32) {
	d := w.Data()
	width := to - from
	for i := range d {
		d[i] = from + float32(defaultRNG.Float64())*width
	}
}

// fillNormal_ fills w in place with N(0, std).
func fillNormal_(w *gotorch.Tensor[float32], std float64) {
	d := w.Data()
	for i := range d {
		d[i] = float32(defaultRNG.NormFloat64() * std)
	}
}

// Uniform_ fills t with U(from, to).
func Uniform_(t *gotorch.Tensor[float32], from, to float64) error {
	fillUniform_(t, float32(from), float32(to))
	return nil
}

// Normal_ fills t with N(mean, std).
func Normal_(t *gotorch.Tensor[float32], mean, std float64) error {
	d := t.Data()
	for i := range d {
		d[i] = float32(mean) + float32(defaultRNG.NormFloat64()*std)
	}
	return nil
}

// Constant_ fills t with value.
func Constant_(t *gotorch.Tensor[float32], value float64) error {
	d := t.Data()
	v := float32(value)
	for i := range d {
		d[i] = v
	}
	return nil
}

// Ones_ fills t with ones.
func Ones_(t *gotorch.Tensor[float32]) error { return Constant_(t, 1) }

// Zeros_ fills t with zeros.
func Zeros_(t *gotorch.Tensor[float32]) error { return Constant_(t, 0) }

// KaimingUniform_ fills w in place per init.py kaiming_uniform_: fan_mode =
// fan_in, gain = relu(a=√5 as in Linear) — Linear calls it with a=√5, giving
// bound = sqrt(6 / ((1+a²)·fan_in)).
func KaimingUniform_(w *gotorch.Tensor[float32], a float64) error {
	_, in, err := fanOutIn(w)
	if err != nil {
		return initError("kaiming_uniform_", err)
	}
	gain := calculateGain("relu") / math.Sqrt(1+a*a)
	bound := math.Sqrt(3.0 * gain * gain / float64(in))
	fillUniform_(w, -float32(bound), float32(bound))
	return nil
}

// KaimingNormal_ fills w in place with N(0, gain²/fan_in) (relu gain, a is
// the leak slope).
func KaimingNormal_(w *gotorch.Tensor[float32], a float64) error {
	_, in, err := fanOutIn(w)
	if err != nil {
		return initError("kaiming_normal_", err)
	}
	gain := calculateGain("relu") / math.Sqrt(1+a*a)
	fillNormal_(w, math.Sqrt(gain*gain/float64(in)))
	return nil
}

// XavierUniform_ fills w with U(±gain·sqrt(6/(fan_in+fan_out))).
func XavierUniform_(w *gotorch.Tensor[float32], gain float64) error {
	out, in, err := fanOutIn(w)
	if err != nil {
		return initError("xavier_uniform_", err)
	}
	bound := gain * math.Sqrt(6.0/float64(in+out))
	fillUniform_(w, -float32(bound), float32(bound))
	return nil
}

// XavierNormal_ fills w with N(0, gain²·2/(fan_in+fan_out)).
func XavierNormal_(w *gotorch.Tensor[float32], gain float64) error {
	out, in, err := fanOutIn(w)
	if err != nil {
		return initError("xavier_normal_", err)
	}
	std := gain * math.Sqrt(2.0/float64(in+out))
	fillNormal_(w, std)
	return nil
}
