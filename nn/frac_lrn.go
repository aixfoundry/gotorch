package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// FractionalMaxPool2d is 2-D fractional max pooling (root
// FractionalMaxPool2d): kernel [kH,kW] with outputSize (oH,oW) required, no
// stride; the per-output window starts follow the ATen generate_intervals
// formula driven by _random_samples ∈ [0,1) drawn from the root RNG
// (gotorch.Seed), or the explicitly provided RandomSamples tensor.
type FractionalMaxPool2d struct {
	Module
	KernelSize    [2]int
	OutputSize    [2]int
	RandomSamples *gotorch.Tensor[float32] // nil → root RNG
}

// NewFractionalMaxPool2d builds the module; kernel and outputSize must be
// positive.
func NewFractionalMaxPool2d(kernel, outputSize [2]int) (*FractionalMaxPool2d, error) {
	if kernel[0] <= 0 || kernel[1] <= 0 || outputSize[0] <= 0 || outputSize[1] <= 0 {
		return nil, fmt.Errorf("nn: fractionalmaxpool2d kernel %v output %v", kernel, outputSize)
	}
	return &FractionalMaxPool2d{KernelSize: kernel, OutputSize: outputSize}, nil
}

// SetRandomSamples wires explicit _random_samples [N,C,2] ∈ [0,1)
// (chainable helper, mirroring MaxUnpool2d.SetIndices).
func (f *FractionalMaxPool2d) SetRandomSamples(s *gotorch.Tensor[float32]) *FractionalMaxPool2d {
	f.RandomSamples = s
	return f
}

// Forward pools x [N,C,H,W] to OutputSize.
func (f *FractionalMaxPool2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.FractionalMaxPool2d(x, f.KernelSize[:], f.OutputSize[:], f.RandomSamples)
}

// LocalResponseNorm is cross-channel local response normalization (root
// LocalResponseNorm; torch/nn/modules/normalization.py LocalResponseNorm):
// b = a / (k + α/size·Σ a²)^β over a window of Size consecutive channels.
type LocalResponseNorm struct {
	Module
	Size  int
	Alpha float64
	Beta  float64
	K     float64
}

// NewLocalResponseNorm builds the module with torch's defaults
// (alpha=1e-4, beta=0.75, k=1) when the caller passes alpha<=0 etc.; an
// explicit non-positive size errors.
func NewLocalResponseNorm(size int, alpha, beta, k float64) (*LocalResponseNorm, error) {
	if size < 1 {
		return nil, fmt.Errorf("nn: localresponsenorm size %d", size)
	}
	return &LocalResponseNorm{Size: size, Alpha: alpha, Beta: beta, K: k}, nil
}

// Forward normalizes x across dim 1.
func (l *LocalResponseNorm) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.LocalResponseNorm(x, l.Size, l.Alpha, l.Beta, l.K)
}
