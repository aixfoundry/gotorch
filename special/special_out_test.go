package special

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// special_out_test.go：迁入符号的 out= 形态测试，逐字迁自 root
// out_nn_test.go。outZeros/outWant/approxF 与 root 测试 helper 双份
// （root 版未导出，需同步）。

// outZeros builds an f64 zero fixture (two-value Zeros with t.Fatal).
func outZeros(t *testing.T, sizes ...int) *gotorch.Tensor[float64] {
	t.Helper()
	tt, err := gotorch.Zeros[float64](sizes...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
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

// approx reports |a-b| <= tol for float tensors.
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

// TestOutFinalSpecialXS：special x_scalar_out 12 条（探针 x=0.5、
// n=[0,1,2,3]；shifted 变体走 2x−1=0 中心）。
func TestOutFinalSpecialXS(t *testing.T) {
	ns, _ := gotorch.New([]int64{0, 1, 2, 3}, 4)
	cases := []struct {
		name string
		f    func(*gotorch.Tensor[float64], float64, *gotorch.Tensor[int64]) error
		want []float64
	}{
		{"chebT", SpecialChebyshevPolynomialTXSOut, []float64{1, 0.5, -0.5, -1}},
		{"chebU", SpecialChebyshevPolynomialUXSOut, []float64{1, 1, 0, -1}},
		{"chebV", SpecialChebyshevPolynomialVXSOut, []float64{1, 0, -1, -1}},
		{"chebW", SpecialChebyshevPolynomialWXSOut, []float64{1, 2, 1, -1}},
		{"hermH", SpecialHermitePolynomialHXSOut, []float64{1, 1, -1, -5}},
		{"hermHe", SpecialHermitePolynomialHeXSOut, []float64{1, 0.5, -0.75, -1.375}},
		{"lagL", SpecialLaguerrePolynomialLXSOut, []float64{1, 0.5, 0.125, -0.14583333333333334}},
		{"legP", SpecialLegendrePolynomialPXSOut, []float64{1, 0.5, -0.125, -0.4375}},
		{"shiftT", SpecialShiftedChebyshevPolynomialTXSOut, []float64{1, 0, -1, 0}},
		{"shiftU", SpecialShiftedChebyshevPolynomialUXSOut, []float64{1, 0, -1, 0}},
		{"shiftV", SpecialShiftedChebyshevPolynomialVXSOut, []float64{1, -1, -1, 1}},
		{"shiftW", SpecialShiftedChebyshevPolynomialWXSOut, []float64{1, 1, -1, -1}},
	}
	for _, c := range cases {
		d := outZeros(t, 4)
		if err := c.f(d, 0.5, ns); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		outWant(t, d.Data(), c.want, 1e-9, c.name)
	}
	// 负 n → 0（探针钉）
	neg, _ := gotorch.New([]int64{-1}, 1)
	d := outZeros(t, 1)
	if err := SpecialChebyshevPolynomialTXSOut(d, 0.5, neg); err != nil {
		t.Fatal(err)
	}
	outWant(t, d.Data(), []float64{0}, 0, "negative n -> 0")
	// n 形状决定输出形状（探针标量广播）
	n1, _ := gotorch.New([]int64{2}, 1)
	d1 := outZeros(t, 1)
	if err := SpecialChebyshevPolynomialTXSOut(d1, 0.5, n1); err != nil {
		t.Fatal(err)
	}
	if !gotorch.ShapeEq(d1.Impl.Sizes, []int{1}) {
		t.Fatalf("x_scalar shape %v", d1.Impl.Sizes)
	}
}

// TestOutMultigammaln：SpecialMultigammalnOut 钉值与 p 越域错误
// （原 root out_nn_test.go TestOutSpecialFamily 的 MulGamma 侧，随迁）。
func TestOutMultigammaln(t *testing.T) {
	// torch multigammaln(4, 1) = lgamma(4) = 1.791759469228055
	x4, _ := gotorch.New([]float64{4}, 1)
	dm, _ := gotorch.Zeros[float64](1)
	if err := SpecialMultigammalnOut(dm, x4, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(dm.Data(), []float64{1.791759469228055}, 1e-12) {
		t.Fatalf("multigammaln out %v", dm.Data())
	}
	// 错误：multigammaln p 越域（内核域错误）
	if err := SpecialMultigammalnOut(nil, x4, 6); err == nil {
		t.Fatal("multigammaln p=6 must error")
	}
}
