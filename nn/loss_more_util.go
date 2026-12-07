package nn

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// Shared scalar helpers for the extra losses in loss_more.go.

// firstErr returns the first non-nil error.
func firstErr(errs ...error) error {
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

// signOf is the float64 sign, zero at 0.
func signOf(v float64) float64 {
	switch {
	case v > 0:
		return 1
	case v < 0:
		return -1
	default:
		return 0
	}
}

// sigmoidF64 is the logistic function in float64.
func sigmoidF64(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// logsigmoid is log(σ(x)) in the overflow-safe form −log(1+e^−x).
func logsigmoid(x float64) float64 { return -math.Log1p(math.Exp(-x)) }

// contains64 reports membership in a small label list (linear scan; rows
// hold at most C labels).
func contains64(list []int64, v int64) bool {
	for _, x := range list {
		if x == v {
			return true
		}
	}
	return false
}

// lastDim returns the trailing dim size (losses reduce over it).
func lastDim(shape []int) int {
	if len(shape) == 0 {
		return 0
	}
	return shape[len(shape)-1]
}

// cosineRow is the cosine of two rows with the kernel's +1e-12 damper
// (Loss.cpp: mag_square + EPSILON).
func cosineRow(a, b []float32) (float64, error) {
	c, _, _ := cosineRowParts(a, b)
	return c, nil
}

// cosineRowParts returns (cos, ‖a‖, ‖b‖) using the same +1e-12 dampers as
// torch's kernel: denom = sqrt((a·a+eps)(b·b+eps)).
func cosineRowParts(a, b []float32) (cos, normA, normB float64) {
	var dot, sq1, sq2 float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		sq1 += x * x
		sq2 += y * y
	}
	m1 := sq1 + 1e-12
	m2 := sq2 + 1e-12
	denom := math.Sqrt(m1 * m2)
	return dot / denom, math.Sqrt(sq1), math.Sqrt(sq2)
}

// pnormRow is the pairwise p-norm of two rows, ‖a−b‖_p computed through
// norm(a − b + eps) like torch's pairwise_distance (Distance.cpp), with
// eps = 1e-6 riding inside the norm.
func pnormRow(a, b []float32, p float64) float64 {
	var sum float64
	for i := range a {
		d := math.Abs(float64(a[i]-b[i])) + 1e-6
		if p == 1 {
			sum += d
		} else {
			sum += math.Pow(d, p)
		}
	}
	return math.Pow(sum, 1/p)
}

// pnormGrad is d|x|_p-with-eps / dx for a signed difference, used by the
// triplet backward: sign(d)·(|d|+eps)^{p−1}/d^{p−1}.
func pnormGrad(d, p, dist float64) float64 {
	if d == 0 {
		return 0
	}
	// d(dist)/d(d_i) = (|d|+eps)^{p−1} / dist^{p−1}
	num := math.Pow(math.Abs(d)+1e-6, p-1)
	den := math.Pow(dist, p-1)
	if den == 0 {
		return 0
	}
	return signOf(d) * num / den
}

// pairwise2Norm is the default distance: ‖a−b‖₂ per row of two [N,D]
// tensors (torch pairwise_distance p=2, eps=1e-6). Returns an [N] tensor.
func pairwise2Norm(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	ad, bd := a.Data(), b.Data()
	dim := lastDim(a.Shape())
	n := a.Numel() / max(dim, 1)
	out := make([]float32, n)
	for i := range n {
		off := i * dim
		if off+dim > len(ad) || off+dim > len(bd) {
			// single-row call: treat the whole data as one pair
			out[i] = float32(pnormRow(ad, bd, 2))
			break
		}
		out[i] = float32(pnormRow(ad[off:off+dim], bd[off:off+dim], 2))
	}
	return gotorch.New(out, n)
}

// distRow runs distanceFn on the full [N,D] pair and reads row i's scalar.
func distRow(fn func(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error), a, b *gotorch.Tensor[float32], i int) (float64, error) {
	d, err := fn(a, b)
	if err != nil {
		return 0, err
	}
	v, err := d.Index(i)
	return float64(v), err
}

// distRowFast is distRow's in-place 2-norm on raw slices, matching
// distRowFast's forward value (sqrt(Σd² + eps·dim) vs the eps-per-element
// form in pnormRow; both keep the kink-free gradient, tolerance-level equal).
func distRowFast(a, b []float32, off, dim int) float64 {
	var sum float64
	for j := range dim {
		d := float64(a[off+j] - b[off+j])
		sum += d * d
	}
	return math.Sqrt(sum)
}
