package initx

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/aixfoundry/gotorch"
)

// Init functions transcribed from torch/nn/init.py. All operate on
// parameters in place, generic over the tensor dtype. fan is computed from
// the weight's natural layout (receptive field convention): Linear keeps
// [out,in], so fan_out=dim0, fan_in=dim1 — the x@W.T contract of
// docs/architecture/04-nn.md.

// defaultRNG is the package-level source; SetSeed fixes it (testable init).
var defaultRNG = rand.New(rand.NewPCG(0x5EED, 0))

// SetSeed re-seeds the package RNG used by every *_ init function.
func SetSeed(seed int64) { defaultRNG = rand.New(rand.NewPCG(2, uint64(seed))) }

// DefaultRNG exposes the package RNG (SetSeed's generator) so nn modules
// that drew from it before the initx split (Dropout masks) keep consuming
// the same stream.
func DefaultRNG() *rand.Rand { return defaultRNG }

// initError wraps shape errors with the op name.
func initError(op string, err error) error {
	return fmt.Errorf("nn: %s: %w", op, err)
}

// CalculateGain mirrors torch.nn.init.calculate_gain: the recommended gain
// for nonlinearity. param is only used by leaky_relu (negative_slope, torch
// default 0.01 when absent). Errors on unsupported names along torch's
// ValueError text.
func CalculateGain(nonlinearity string, param ...float64) (float64, error) {
	return calculateGain(nonlinearity, param...)
}

// calculateGain is CalculateGain's internal form (init.py calculate_gain):
// linear/conv*/sigmoid → 1, tanh → 5/3, relu → √2, leaky_relu →
// √(2/(1+slope²)) (slope from param, default 0.01), selu → 3/4.
func calculateGain(nonlinear string, param ...float64) (float64, error) {
	switch nonlinear {
	case "linear", "conv1d", "conv2d", "conv3d",
		"conv_transpose1d", "conv_transpose2d", "conv_transpose3d", "sigmoid":
		return 1, nil
	case "tanh":
		return 5.0 / 3.0, nil
	case "relu":
		return math.Sqrt2, nil
	case "leaky_relu":
		slope := 0.01
		if len(param) > 0 {
			slope = param[0]
		}
		return math.Sqrt(2.0 / (1 + slope*slope)), nil
	case "selu":
		return 3.0 / 4, nil
	default:
		return 0, fmt.Errorf("Unsupported nonlinearity %s", nonlinear)
	}
}

// fanOutIn computes (fan_out, fan_in) for a weight of the gotorch layout.
// For Linear ([out,in]) dim0 is fan_out; for conv weights
// ([outC, inC/groups, *kernel]) dim0 is fan_out and dim1 scales with the
// receptive field. Both fans scale by the receptive field exactly as torch's
// _calculate_fan_in_and_fan_out (probed: [8,4,3,3] kaiming fan_out → 72 = 8·9
// and xavier → 36/72). This matches kaiming_uniform_(w, a=sqrt(5)) in
// torch/nn/modules/linear.py reset_parameters.
func fanOutIn[T gotorch.DType](w *gotorch.Tensor[T]) (out, in int, err error) {
	sizes := w.Shape()
	if len(sizes) < 2 {
		return 0, 0, fmt.Errorf("%w: need >=2 dims, got %v", gotorch.ErrShapeMismatch, sizes)
	}
	// Both fans follow torch's _calculate_fan_in_and_fan_out: fan_in =
	// dim1·∏kernel (receptive field), fan_out = dim0·∏kernel for convs. The
	// receptive-field multiplier applies to BOTH (probed torch 2.12.1:
	// [8,4,3,3] fan_in=36, fan_out=72=8·9; xavier 6/(36+72)); for 2-D Linear
	// fans are (dim0, dim1).
	receptive := 1
	for _, s := range sizes[2:] {
		receptive *= s
	}
	return sizes[0] * receptive, sizes[1] * receptive, nil
}

// fillUniform_ fills w in place with U(from, to). float32 keeps the
// float32 arithmetic of the original implementation (bit-identical draws);
// other numeric dtypes accumulate in float64.
func fillUniform_[T gotorch.DType](w *gotorch.Tensor[T], from, to T) {
	d := w.Data()
	switch dd := any(d).(type) {
	case []float32:
		f, t := any(from).(float32), any(to).(float32)
		width := t - f
		for i := range dd {
			dd[i] = f + float32(defaultRNG.Float64())*width
		}
	default:
		width := toF64(to) - toF64(from)
		for i := range d {
			d[i] = fromF64[T](toF64(from) + defaultRNG.Float64()*width)
		}
	}
}

// fillNormal_ fills w in place with N(0, std). float32 keeps float32
// arithmetic; other numeric dtypes accumulate in float64.
func fillNormal_[T gotorch.DType](w *gotorch.Tensor[T], std float64) {
	d := w.Data()
	switch dd := any(d).(type) {
	case []float32:
		s := float32(std)
		for i := range dd {
			dd[i] = float32(defaultRNG.NormFloat64()) * s
		}
	default:
		for i := range d {
			d[i] = fromF64[T](defaultRNG.NormFloat64() * std)
		}
	}
}

// Uniform_ fills t with U(from, to).
func Uniform_[T gotorch.DType](t *gotorch.Tensor[T], from, to float64) error {
	fillUniform_(t, fromF64[T](from), fromF64[T](to))
	return nil
}

// Normal_ fills t with N(mean, std).
func Normal_[T gotorch.DType](t *gotorch.Tensor[T], mean, std float64) error {
	d := t.Data()
	switch dd := any(d).(type) {
	case []float32:
		m, s := float32(mean), float32(std)
		for i := range dd {
			dd[i] = m + float32(defaultRNG.NormFloat64())*s
		}
	default:
		for i := range d {
			d[i] = fromF64[T](mean + defaultRNG.NormFloat64()*std)
		}
	}
	return nil
}

// Constant_ fills t with value.
func Constant_[T gotorch.DType](t *gotorch.Tensor[T], value float64) error {
	d := t.Data()
	v := fromF64[T](value)
	for i := range d {
		d[i] = v
	}
	return nil
}

// Ones_ fills t with ones.
func Ones_[T gotorch.DType](t *gotorch.Tensor[T]) error { return Constant_(t, 1) }

// Zeros_ fills t with zeros.
func Zeros_[T gotorch.DType](t *gotorch.Tensor[T]) error { return Constant_(t, 0) }

// KaimingUniform_ fills w in place per the Linear reset_parameters contract
// (init.py kaiming_uniform_(w, a=√5)): bound = sqrt(6 / ((1+a²)·fan_in)),
// i.e. torch's leaky_relu-with-slope-a gain on fan_in.
func KaimingUniform_[T gotorch.DType](w *gotorch.Tensor[T], a float64) error {
	return KaimingUniformMode_(w, a, "fan_in", "leaky_relu")
}

// KaimingUniformMode_ is KaimingUniform_ with torch's full parameter set
// (init.py kaiming_uniform_): mode ∈ {"fan_in","fan_out"}, nonlinearity
// selects the gain; a is the leaky_relu negative_slope (torch passes it
// straight into calculate_gain).
func KaimingUniformMode_[T gotorch.DType](w *gotorch.Tensor[T], a float64, mode, nonlinearity string) error {
	out, in, err := fanOutIn(w)
	if err != nil {
		return initError("kaiming_uniform_", err)
	}
	gain, err := kaimingGain(a, nonlinearity)
	if err != nil {
		return initError("kaiming_uniform_", err)
	}
	fan := in
	if mode == "fan_out" {
		fan = out
	}
	bound := math.Sqrt(3.0 * gain * gain / float64(fan))
	fillUniform_(w, fromF64[T](-bound), fromF64[T](bound))
	return nil
}

// kaimingGain resolves kaiming's (a, nonlinearity) pair into a gain along
// torch: calculate_gain(nonlinearity, a) — a is leaky_relu's negative_slope
// (a=0 → torch default 0.01) and is ignored by every other name (torch
// calculate_gain only consults param for leaky_relu).
func kaimingGain(a float64, nonlinearity string) (float64, error) {
	if nonlinearity == "leaky_relu" {
		return math.Sqrt(2.0 / (1 + a*a)), nil
	}
	return calculateGain(nonlinearity)
}

// KaimingNormal_ fills w in place with N(0, gain²/fan_in) where
// gain = √(2/(1+a²)) — the Linear/conv default (a=√5 → 1/√3) and the legacy
// relu-scaled formula.
func KaimingNormal_[T gotorch.DType](w *gotorch.Tensor[T], a float64) error {
	return KaimingNormalMode_(w, a, "fan_in", "leaky_relu")
}

// KaimingNormalMode_ is KaimingNormal_ with torch's full parameter set
// (init.py kaiming_normal_): mode ∈ {"fan_in","fan_out"}, nonlinearity picks
// the gain; see KaimingUniformMode_.
func KaimingNormalMode_[T gotorch.DType](w *gotorch.Tensor[T], a float64, mode, nonlinearity string) error {
	out, in, err := fanOutIn(w)
	if err != nil {
		return initError("kaiming_normal_", err)
	}
	gain, err := kaimingGain(a, nonlinearity)
	if err != nil {
		return initError("kaiming_normal_", err)
	}
	fan := in
	if mode == "fan_out" {
		fan = out
	}
	fillNormal_(w, math.Sqrt(gain*gain/float64(fan)))
	return nil
}

// XavierUniform_ fills w with U(±gain·sqrt(6/(fan_in+fan_out))).
func XavierUniform_[T gotorch.DType](w *gotorch.Tensor[T], gain float64) error {
	out, in, err := fanOutIn(w)
	if err != nil {
		return initError("xavier_uniform_", err)
	}
	bound := gain * math.Sqrt(6.0/float64(in+out))
	fillUniform_(w, fromF64[T](-bound), fromF64[T](bound))
	return nil
}

// XavierNormal_ fills w with N(0, gain²·2/(fan_in+fan_out)).
func XavierNormal_[T gotorch.DType](w *gotorch.Tensor[T], gain float64) error {
	out, in, err := fanOutIn(w)
	if err != nil {
		return initError("xavier_normal_", err)
	}
	std := gain * math.Sqrt(2.0/float64(in+out))
	fillNormal_(w, std)
	return nil
}

// Dirac_ fills the {3,4,5}-dim conv weight with Dirac deltas (init.py
// dirac_): zeros everywhere, one 1 per (out, in) channel pair at the center
// of the temporal/spatial/volumetric kernel, so a grouped conv passes its
// input through. groups>1 offsets out channels per group (out dim 0 must be
// divisible by groups).
func Dirac_[T gotorch.DType](t *gotorch.Tensor[T], groups ...int) error {
	sizes := t.Shape()
	dims := len(sizes)
	if dims != 3 && dims != 4 && dims != 5 {
		return initError("dirac_", fmt.Errorf("Only tensors with 3, 4, or 5 dimensions are supported"))
	}
	g := 1
	if len(groups) > 0 {
		g = groups[0]
	}
	if sizes[0]%g != 0 {
		return initError("dirac_", fmt.Errorf("dim 0 must be divisible by groups"))
	}
	perGrp := sizes[0] / g
	minDim := min(perGrp, sizes[1])
	d := t.Data()
	tail := 1 // elements per (out,in) channel slice
	for _, s := range sizes[2:] {
		tail *= s
	}
	// center index of each kernel axis is size(k)//2 (torch size(2)//2 …);
	// kernel axes are the trailing dims-2 axes.
	center := make([]int, dims-2)
	for i := range center {
		center[i] = sizes[2+i] / 2
	}
	for gi := range g {
		for c := range minDim {
			lin := (gi*perGrp+c)*sizes[1]*tail + c*tail
			off := 0
			for i := range center {
				off = off*sizes[2+i] + center[i]
			}
			d[lin+off] = fromF64[T](1)
		}
	}
	return nil
}

// Eye_ fills the 2-dim tensor with the identity (init.py eye_); rectangular
// inputs keep min(m,n) ones on the diagonal.
func Eye_[T gotorch.DType](t *gotorch.Tensor[T]) error {
	sizes := t.Shape()
	if len(sizes) != 2 {
		return initError("eye_", fmt.Errorf("Only tensors with 2 dimensions are supported"))
	}
	d := t.Data()
	zero, one := zeroT[T](), fromF64[T](1)
	for i := range d {
		d[i] = zero
	}
	for i := range min(sizes[0], sizes[1]) {
		d[i*sizes[1]+i] = one
	}
	return nil
}

// Orthogonal_ fills t with a (semi)orthogonal matrix (init.py orthogonal_):
// dims beyond the first flatten into columns, a random Gaussian matrix is QR
// orthogonalized via the root package's Householder Qr, R-diagonal signs are
// folded into Q, and the result scaled by gain. rows<cols yields row
// orthogonality (Q from the transposed problem), rows>cols column
// orthogonality — exactly torch's orientation.
func Orthogonal_[T gotorch.DType](t *gotorch.Tensor[T], gain float64) error {
	sizes := t.Shape()
	if len(sizes) < 2 {
		return initError("orthogonal_", fmt.Errorf("Only tensors with 2 or more dimensions are supported"))
	}
	rows := sizes[0]
	cols := t.Numel() / rows
	transposed := rows < cols
	m, n := max(rows, cols), min(rows, cols)
	flat := make([]float64, m*n)
	for i := range flat {
		flat[i] = defaultRNG.NormFloat64()
	}
	q, r, err := qrF64(flat, m, n)
	if err != nil {
		return initError("orthogonal_", err)
	}
	// Q uniform per arxiv math-ph/0609050: multiply columns by sign(diag R).
	for c := range n {
		if r[c*n+c] < 0 {
			for rI := range m {
				q[rI*n+c] = -q[rI*n+c]
			}
		}
	}
	d := t.Data()
	if transposed {
		// q is cols x rows; the tensor is rows x cols → store Qᵀ (row-orthogonal).
		for rI := range rows {
			for c := range cols {
				d[rI*cols+c] = fromF64[T](q[c*rows+rI] * gain)
			}
		}
		return nil
	}
	for i := range d {
		d[i] = fromF64[T](q[i] * gain)
	}
	return nil
}

// qrF64 reduces a float64 (m x n) matrix through the root package's Qr
// (Householder, reduced mode) and unpacks the result tensors.
func qrF64(a []float64, m, n int) (q, r []float64, err error) {
	mat, err := gotorch.New(a, m, n)
	if err != nil {
		return nil, nil, err
	}
	qT, rT, err := gotorch.Qr(mat, false)
	if err != nil {
		return nil, nil, err
	}
	qAny, rAny := any(qT.Data()), any(rT.Data())
	switch qq := qAny.(type) {
	case []float64:
		q = qq
	case []float32:
		q = toF64Slice(qq)
	default:
		return nil, nil, fmt.Errorf("orthogonal_: unsupported dtype for QR %T", qAny)
	}
	switch rr := rAny.(type) {
	case []float64:
		r = rr
	case []float32:
		r = toF64Slice(rr)
	default:
		return nil, nil, fmt.Errorf("orthogonal_: unsupported dtype for QR %T", rAny)
	}
	return q, r, nil
}

// toF64Slice widens a float32 slice for float64 math.
func toF64Slice(s []float32) []float64 {
	out := make([]float64, len(s))
	for i, v := range s {
		out[i] = float64(v)
	}
	return out
}

// erfinvK bridges to the root package's erf⁻¹ kernel via a single-element
// tensor call (special.go erfinvKernel is unexported; TruncNormal_'s
// inverse-CDF path needs scalar quantiles).
func erfinvK(x float64) float64 {
	in, _ := gotorch.New([]float64{x})
	v, err := gotorch.Erfinv(in)
	if err != nil {
		return math.NaN()
	}
	return v.Data()[0]
}

// Sparse_ fills the 2-dim tensor as a sparse matrix (init.py sparse_): every
// element first drawn from N(0, std), then per column a ceil(sparsity·rows)
// random subset zeroed via a fresh permutation.
func Sparse_[T gotorch.DType](t *gotorch.Tensor[T], sparsity, std float64) error {
	sizes := t.Shape()
	if len(sizes) != 2 {
		return initError("sparse_", fmt.Errorf("Only tensors with 2 dimensions are supported"))
	}
	rows, cols := sizes[0], sizes[1]
	fillNormal_(t, std)
	numZeros := int(math.Ceil(sparsity * float64(rows)))
	idx := make([]int, rows)
	for i := range idx {
		idx[i] = i
	}
	for c := range cols {
		defaultRNG.Shuffle(len(idx), func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
		for _, r := range idx[:numZeros] {
			t.Data()[r*cols+c] = zeroT[T]()
		}
	}
	return nil
}

// TruncNormal_ fills t with values from N(mean, std) rejected outside [a, b]
// (init.py trunc_normal_ / _no_grad_trunc_normal_): rejection redraw above
// the 30%-mass threshold (p>0.3), otherwise the inverse-CDF loop below (the
// torch warning threshold for far-out means is 2 std outside [a,b]).
func TruncNormal_[T gotorch.DType](t *gotorch.Tensor[T], mean, std, a, b float64) error {
	normCdf := func(x float64) float64 { return (1 + math.Erf(x/math.Sqrt2)) / 2 }
	if mean < a-2*std || mean > b+2*std {
		gotorch.WarnInit("trunc_normal_", "mean is more than 2 std from [a, b]; distribution may be incorrect")
	}
	d := t.Data()
	p := normCdf((b-mean)/std) - normCdf((a-mean)/std)
	if p > 0.3 {
		for i := range d {
			for {
				v := mean + std*defaultRNG.NormFloat64()
				if v >= a && v <= b {
					d[i] = fromF64[T](v)
					break
				}
			}
		}
		return nil
	}
	// Inverse-CDF path: clamp U into (0,1), quantile = mean + std·erfinv(2u−1)·√2.
	l, u := normCdf((a-mean)/std), normCdf((b-mean)/std)
	for i := range d {
		unif := l + defaultRNG.Float64()*(u-l)
		if unif <= 0 {
			unif = math.SmallestNonzeroFloat64
		} else if unif >= 1 {
			unif = math.Nextafter(1, 0)
		}
		d[i] = fromF64[T](mean + std*math.Sqrt2*erfinvK(2*unif-1))
	}
	return nil
}

// zeroT returns the zero value of T.
func zeroT[T gotorch.DType]() T { var z T; return z }

// fromF64 narrows a float64 computed value into T.
func fromF64[T gotorch.DType](f float64) T {
	switch any(zeroT[T]()).(type) {
	case float32:
		return any(float32(f)).(T)
	case float64:
		return any(f).(T)
	case int64:
		return any(int64(f)).(T)
	case gotorch.Float16:
		return any(gotorch.F16(float32(f))).(T)
	case gotorch.BFloat16:
		return any(gotorch.BF16(float32(f))).(T)
	default:
		return zeroT[T]()
	}
}

// toF64 widens a T value into the float64 math domain.
func toF64[T gotorch.DType](v T) float64 {
	switch x := any(v).(type) {
	case float32:
		return float64(x)
	case float64:
		return x
	case int64:
		return float64(x)
	case gotorch.Float16:
		return float64(x.Float32())
	case gotorch.BFloat16:
		return float64(x.Float32())
	default:
		return 0
	}
}
