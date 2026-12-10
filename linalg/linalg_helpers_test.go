package linalg

import (
	"fmt"
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// linalg_helpers_test.go：跨包共享测试 helper 副本（root 的 linalg 测试拆分
// 迁 gotorch/linalg 后，linMat/pin 钉值/FD 套件/out 断言 helper 与 root 同名
// 各自维护，双份需同步——沿 fft_fd_test.go 先例）。

// linMat builds a f64 matrix test tensor from rows.
func linMat(t *testing.T, rows [][]float64, size ...int) *gotorch.Tensor[float64] {
	t.Helper()
	flat := make([]float64, 0)
	for _, r := range rows {
		flat = append(flat, r...)
	}
	sz := []int{len(rows), len(rows[0])}
	if len(size) > 0 {
		sz = size
	}
	tt, err := gotorch.New(flat, sz...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// linCheck compares got vs want elementwise.
func linCheck(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > tol {
			t.Fatalf("%s[%d] = %v, want %v (diff %v)", name, i, got[i], want[i], math.Abs(got[i]-want[i]))
		}
	}
}

// linF64List flattens a nested pin literal.
func linF64List(v [][]float64) []float64 {
	out := make([]float64, 0)
	for _, r := range v {
		out = append(out, r...)
	}
	return out
}

// fromFloat64s converts a float64 slice to a []T（root reduce_stats.go 同款副本）.
func fromFloat64s[T gotorch.DType](f []float64) []T {
	out := make([]T, len(f))
	for i := range f {
		out[i] = gotorch.FromFloat64[T](f[i])
	}
	return out
}

// cmplxAbs returns |z|（root linalg.go 同款副本，Eig 测试用）.
func cmplxAbs(z complex128) float64 {
	return math.Hypot(real(z), imag(z))
}

// pin matrices (torch 2.12.1, seed 20261209)。
var (
	pinM22    = [][]float64{{-0.7902437448501587, -0.21704161167144775}, {0.15886878967285156, -0.8751378059387207}}
	pinM33    = [][]float64{{0.7706084251403809, -0.2640354633331299, -0.26857078075408936}, {-0.8605380058288574, -0.5542452335357666, -0.18776798248291016}, {-0.6915913820266724, 0.29356563091278076, 0.11611807346343994}}
	pinM43    = [][]float64{{0.22377431392696379, 0.9409528970727356, -0.7328875064854888}, {0.3807495832436913, -0.054009675979949825, 0.7375967502590567}, {0.5428189039228019, -0.3650932312011271, -0.5717803239818475}, {-0.18358886241912842, -0.8616018295288086, -0.2878246307373047}}
	pinM44    = [][]float64{{-0.9509888887405396, -0.14390742778778076, -0.6291769742965698, -0.5647552013397217}, {0.2567269802093506, 0.164436936378479, -0.49760866165161133, -0.5116086006164551}, {-0.2273545265197754, 0.3675246238708496, -0.9582972526550293, 0.72676682472229}, {0.22641849517822266, -0.9390840530395508, 0.9643834829330444, -0.5333937406539917}}
	pinSPD    = [][]float64{{3.735682249069214, -0.4663684368133545, -0.6416438221931458}, {-0.4663684368133545, 4.082970142364502, 0.41063007712364197}, {-0.6416438221931458, 0.41063007712364197, 3.577962875366211}}
	pinSing   = [][]float64{{-0.6813918352130608, 0.8740560412416262, 0.4339385628698935}, {-0.41533398628227855, 0.028399407864028225, 0.3892850279812467}, {0.6383516192442593, -0.2709765732289195, -0.5420736670492747}}
	pinB33    = [][]float64{{0.9885950088500977, -0.40282106399536133, -0.8055542707443237}, {-0.19833314418792725, -0.32431554794311523, -0.21018993854522705}, {-0.42413580417633057, 0.058756470680236816, 0.14621460437774658}}
	pinR31    = [][]float64{{0.3497833013534546}, {-0.28525829315185547}, {-0.13101768493652344}}
	pinR41    = [][]float64{{-0.9674179553985596}, {-0.9850115776062012}, {0.905994176864624}, {-0.8968878984451294}}
	pinB33x   = [][]float64{{0.22377431392696379, 0.9409528970727356}, {0.3807495832436913, -0.054009675979949825}}
	pinGradIn = [][]float64{{-0.793380618095398, 0.9403117895126343, 0.8961402177810669}, {0.9574174880981445, -0.3464726209640503, 0.8400545120239258}, {-0.8994500637054443, -0.08336591720581055, 0.7215811014175415}}
)

// LAPACK blocked kernels (MKL) vs our naive elimination agree to ~1e-8 on
// well-conditioned 3x3/4x4; factor-family pins use 1e-6, closed-form
// formulas 1e-7, compositions 1e-5.
const (
	tolFact    = 1e-6
	tolForm    = 1e-7
	tolCompose = 1e-5
)

// ---- FD 套件（root autograd_fd_test.go 同款副本）----

const (
	fdEps = 1e-6 // perturbation for central differences
	fdTol = 1e-5 // max allowed relative error (spec, hardcoded)
)

// approxF compares elementwise（root tensor_test.go 同款副本）.
func approxF[T float32 | float64](a, b []T, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		d := float64(a[i]) - float64(b[i])
		if d < 0 {
			d = -d
		}
		if d > tol {
			return false
		}
	}
	return true
}

// checkGrad numerically verifies d(loss)/dx for one leaf.
func checkGrad(t *testing.T, name string, loss func() (float64, error), x *gotorch.Tensor[float64]) {
	t.Helper()
	ana := x.Grad()
	if ana == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	for i := range x.Impl.Numel {
		saved := x.Impl.Data[x.Impl.Offset+i]
		x.Impl.Data[x.Impl.Offset+i] = saved + fdEps
		lp, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(+eps) at %d: %v", name, i, err)
		}
		x.Impl.Data[x.Impl.Offset+i] = saved - fdEps
		lm, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(-eps) at %d: %v", name, i, err)
		}
		x.Impl.Data[x.Impl.Offset+i] = saved
		num := (lp - lm) / (2 * fdEps)
		want := ana.Impl.Data[ana.Impl.Offset+i]
		if denom := math.Max(math.Abs(num), math.Abs(want)); denom > 1e-8 {
			if rel := math.Abs(num-want) / denom; rel > fdTol {
				t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (rel %v)", name, i, want, num, rel)
			}
		} else if math.Abs(num-want) > fdTol {
			t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (abs)", name, i, want, num)
		}
	}
}

// runFDAll is runFD generalized to every leaf (multi-input ops such as AddMM
// and Dot need more than the first two checked).
func runFDAll(t *testing.T, name string, leaves []*gotorch.Tensor[float64], expr func([]*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error)) {
	t.Helper()
	loss, err := expr(leaves)
	if err != nil {
		t.Fatalf("%s: forward: %v", name, err)
	}
	loss, err = loss.Sum()
	if err != nil {
		t.Fatalf("%s: sum wrap: %v", name, err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatalf("%s: backward: %v", name, err)
	}
	for i := range leaves {
		checkGrad(t, fmt.Sprintf("%s[%d]", name, i), func() (float64, error) {
			l, err := expr(leaves)
			if err != nil {
				return 0, err
			}
			s, err := l.Sum()
			if err != nil {
				return 0, err
			}
			return s.Item()
		}, leaves[i])
	}
}

// realDot: Σₖ seedₖ·zₖ（实 z）。
func realDot(z, seed *gotorch.Tensor[float64]) float64 {
	zc, sc := z.Contiguous(), seed.Contiguous()
	total := 0.0
	for i := range zc.Impl.Numel {
		total += sc.Impl.Data[i] * zc.Impl.Data[i]
	}
	return total
}

// fdCheckRealLeaf: real 叶子的全元素 FD（解析梯度已写入 .grad）。
func fdCheckRealLeaf(t *testing.T, name string, x *gotorch.Tensor[float64], loss func() float64) {
	t.Helper()
	ana := x.Grad()
	if ana == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	for i := range x.Impl.Numel {
		saved := x.Impl.Data[x.Impl.Offset+i]
		x.Impl.Data[x.Impl.Offset+i] = saved + fdEps
		lp := loss()
		x.Impl.Data[x.Impl.Offset+i] = saved - fdEps
		lm := loss()
		x.Impl.Data[x.Impl.Offset+i] = saved
		num := (lp - lm) / (2 * fdEps)
		want := ana.Impl.Data[ana.Impl.Offset+i]
		if denom := maxAbs(num, want); denom > 1e-8 {
			if rel := absF64(num-want) / denom; rel > fdTol {
				t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (rel %v)", name, i, want, num, rel)
			}
		}
	}
}

// maxAbs returns the larger magnitude of a, b.
func maxAbs(a, b float64) float64 {
	if a < 0 {
		a = -a
	}
	if b < 0 {
		b = -b
	}
	if a > b {
		return a
	}
	return b
}

// absF64 is math.Abs for floats without the import.
func absF64(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

// ---- out= 断言 helper（root out_reduce_test.go / out_math_test.go 同款副本）----

// outR64 makes a float64 tensor (test helper, torch 钉值断言用).
func outR64(t *testing.T, data []float64, size ...int) *gotorch.Tensor[float64] {
	t.Helper()
	x, err := gotorch.New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// outRWant asserts dst data equals want.
func outRWant(t *testing.T, got []float64, want []float64, name string) {
	t.Helper()
	if !approxF(got, want, 1e-6) {
		t.Fatalf("%s = %v want %v", name, got, want)
	}
}

// outWant asserts dst data equals want.
func outWant(t *testing.T, got, want []float64, tol float64, ctx string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d != %d", ctx, len(got), len(want))
	}
	for i := range want {
		d := got[i] - want[i]
		if d < -tol || d > tol {
			t.Fatalf("%s: [%d] %v != %v (tol %v)", ctx, i, got[i], want[i], tol)
		}
	}
}

// checkOutErrors runs the three error classes against an out function.
func checkOutErrors(t *testing.T, name string, f func(dst *gotorch.Tensor[float64]) error, resultShape []int, numel int) {
	t.Helper()
	// 1) shape mismatch（同 numel 不同形状）
	var wrongShape []int
	switch {
	case resultShape == nil:
		wrongShape = []int{1}
	case len(resultShape) == 1:
		wrongShape = []int{1, resultShape[0]}
	default:
		wrongShape = append([]int{3}, resultShape[1:]...)
	}
	bad2, _ := gotorch.Zeros[float64](wrongShape...)
	if err := f(bad2); err == nil || !isShapeMismatch(err) {
		t.Fatalf("%s: dst of wrong shape must ErrShapeMismatch, got %v", name, err)
	}
	// 2) non-contiguous dst
	nc, _ := gotorch.Zeros[float64](2, 2)
	nc.Impl.Strides = []int{1, 2}
	nc.Impl.Contig = false
	if err := f(nc); err == nil || !isShapeMismatch(err) {
		t.Fatalf("%s: non-contiguous dst must ErrShapeMismatch, got %v", name, err)
	}
	// 3) storage too small (shape declares enough, storage short)
	short := &gotorch.Tensor[float64]{Impl: &gotorch.TensorImpl[float64]{Data: make([]float64, 1)}}
	if err := f(short); err == nil || !isShapeMismatch(err) {
		t.Fatalf("%s: short dst storage must ErrShapeMismatch, got %v", name, err)
	}
	_ = numel
}

// isShapeMismatch reports whether err wraps ErrShapeMismatch.
func isShapeMismatch(err error) bool {
	return err != nil && err == gotorch.ErrShapeMismatch || errorsIs(err, gotorch.ErrShapeMismatch)
}

// errorsIs is a tiny errors.Is (kept local to avoid importing errors twice
// in this test file's helpers).
func errorsIs(err, target error) bool {
	for err != nil {
		if err == target {
			return true
		}
		type unwrapper interface{ Unwrap() error }
		u, ok := err.(unwrapper)
		if !ok {
			return false
		}
		err = u.Unwrap()
	}
	return false
}
