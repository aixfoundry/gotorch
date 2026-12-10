// fft_out_test.go：FFT Out= 变体测试（自 root out_math_test.go 的
// TestOutShapeCreate FFT 段与 TestOutFFTRest 迁入；root 无法 import 本包）。
package fft

import (
	"testing"

	gotorch "github.com/aixfoundry/gotorch"
)

// outF64 builds an f64 fixture.（root out_math_test.go helper 副本）
func outF64(t *testing.T, vals []float64, sizes ...int) *gotorch.Tensor[float64] {
	t.Helper()
	tt, err := gotorch.New(vals, sizes...)
	if err != nil {
		t.Fatalf("fixture %v: %v", vals, err)
	}
	return tt
}

// outWant asserts dst data equals want.（root out_math_test.go helper 副本）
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

// TestOutFFTShapeCreate：FftOut/FftFreqOut（torch fft([1,2,3,4]) real =
// [10,-2,-2,-2], imag = [0,2,0,-2]；fftfreq(4,0.5) = [0,0.5,-1,-0.5]）。
func TestOutFFTShapeCreate(t *testing.T) {
	// FftOut（torch fft([1,2,3,4]) real = [10,-2,-2,-2], imag = [0,2,0,-2]）
	fdst2, _ := gotorch.Zeros[complex128](4)
	if err := FftOut[float64](fdst2, outF64(t, []float64{1, 2, 3, 4}, 4), -1, ""); err != nil {
		t.Fatal(err)
	}
	for i, w := range []complex128{10, -2 + 2i, -2, -2 - 2i} {
		if d := real(fdst2.Data()[i]) - real(w); d < -1e-9 || d > 1e-9 {
			t.Fatalf("fft_fft.out real[%d] %v", i, fdst2.Data()[i])
		}
		if d := imag(fdst2.Data()[i]) - imag(w); d < -1e-9 || d > 1e-9 {
			t.Fatalf("fft_fft.out imag[%d] %v", i, fdst2.Data()[i])
		}
	}
	// FftFreqOut
	frdst, _ := gotorch.Zeros[float64](4)
	if err := FftFreqOut(frdst, 4, 0.5); err != nil {
		t.Fatal(err)
	}
	outWant(t, frdst.Data(), []float64{0, 0.5, -1, -0.5}, 1e-12, "fft_fftfreq.out")
}

func TestOutFFTRest(t *testing.T) {
	x := outF64(t, []float64{1, 1, 1, 1}, 2, 2)
	// Fft2Out
	d2, _ := gotorch.Zeros[complex128](2, 2)
	if err := Fft2Out[float64](d2, x, nil, ""); err != nil {
		t.Fatal(err)
	}
	if real(d2.Data()[0]) != 4 || real(d2.Data()[1]) != 0 {
		t.Fatalf("fft_fft2.out %v", d2.Data())
	}
	// FftNOut
	if err := FftNOut[float64](d2, x, []int{0, 1}, ""); err != nil {
		t.Fatal(err)
	}
	if real(d2.Data()[0]) != 4 {
		t.Fatalf("fft_fftn.out %v", d2.Data())
	}
	// IfftOut / Ifft2Out / IfftNOut（逆变换回来）
	cx := outF64(t, []float64{1, 2, 3, 4}, 4)
	f1, _ := Fft[float64, complex128](cx, -1, "")
	odst, _ := gotorch.Zeros[complex128](4)
	if err := IfftOut[complex128](odst, f1, -1, ""); err != nil {
		t.Fatal(err)
	}
	for i, w := range []float64{1, 2, 3, 4} {
		if d := real(odst.Data()[i]) - w; d < -1e-9 || d > 1e-9 {
			t.Fatalf("fft_ifft.out[%d] %v", i, odst.Data()[i])
		}
	}
	// Ifft2Out / IfftNOut（复输入 roundtrip）
	f2, _ := Fft2[float64, complex128](x, nil, "")
	if err := Ifft2Out[complex128](d2, f2, nil, ""); err != nil {
		t.Fatal(err)
	}
	if real(d2.Data()[0])-1 > 1e-9 || imag(d2.Data()[0]) > 1e-9 {
		t.Fatalf("fft_ifft2.out %v", d2.Data())
	}
	f3, _ := FftN[float64, complex128](x, []int{0, 1}, "")
	if err := IfftNOut[complex128](d2, f3, []int{0, 1}, ""); err != nil {
		t.Fatal(err)
	}
	if real(d2.Data()[0])-1 > 1e-9 {
		t.Fatalf("fft_ifftn.out %v", d2.Data())
	}
	// RfftOut / Rfft2Out / RfftnOut
	rdst, _ := gotorch.Zeros[complex128](3)
	if err := RfftOut[float64](rdst, cx, -1, ""); err != nil {
		t.Fatal(err)
	}
	outWant(t, []float64{real(rdst.Data()[0]), real(rdst.Data()[1]), real(rdst.Data()[2])}, []float64{10, -2, -2}, 1e-9, "fft_rfft.out")
	r2dst, _ := gotorch.Zeros[complex128](2, 2)
	if err := Rfft2Out[float64](r2dst, x, nil, ""); err != nil {
		t.Fatal(err)
	}
	if real(r2dst.Data()[0]) != 4 {
		t.Fatalf("fft_rfft2.out %v", r2dst.Data())
	}
	rndst, _ := gotorch.Zeros[complex128](2, 2)
	if err := RfftnOut[float64](rndst, x, []int{0, 1}, ""); err != nil {
		t.Fatal(err)
	}
	if real(rndst.Data()[0]) != 4 {
		t.Fatalf("fft_rfftn.out %v", rndst.Data())
	}
	// HfftOut（torch hfft([1,2]) = [3,-1]）
	hin, _ := gotorch.New([]complex128{complex(1, 0), complex(2, 0)}, 2)
	hdst, _ := gotorch.Zeros[float64](2)
	if err := HfftOut[complex128](hdst, hin, -1, ""); err != nil {
		t.Fatal(err)
	}
	outWant(t, hdst.Data(), []float64{3, -1}, 1e-9, "fft_hfft.out")
	// Hfft2Out / HfftnOut（复输入 → 实输出 roundtrip）
	h2in, _ := gotorch.New([]complex128{complex(1, 0), complex(2, 0), complex(3, 0), complex(4, 0)}, 2, 2)
	h2dst, _ := gotorch.Zeros[float64](2, 2)
	if err := Hfft2Out[complex128](h2dst, h2in, nil, ""); err != nil {
		t.Fatal(err)
	}
	hndst, _ := gotorch.Zeros[float64](2, 2)
	if err := HfftnOut[complex128](hndst, h2in, []int{0, 1}, "", nil); err != nil {
		t.Fatal(err)
	}
	if hndst.Data()[0] < 0 {
		t.Fatalf("fft_hfftn.out %v", hndst.Data())
	}
	// IHfftOut（torch ihfft([1,2,3,4]) = [2.5,-0.5-0.5j,-0.5]）
	ihdst, _ := gotorch.Zeros[complex128](3)
	if err := IHfftOut[float64](ihdst, cx, -1, ""); err != nil {
		t.Fatal(err)
	}
	if d := real(ihdst.Data()[0]) - 2.5; d < -1e-9 || d > 1e-9 {
		t.Fatalf("fft_ihfft.out %v", ihdst.Data())
	}
	if d := imag(ihdst.Data()[1]) + 0.5; d < -1e-9 || d > 1e-9 {
		t.Fatalf("fft_ihfft.out %v", ihdst.Data())
	}
	// IHfft2Out / IHfftnOut
	ih2dst, _ := gotorch.Zeros[complex128](2, 2)
	if err := IHfft2Out[float64](ih2dst, x, nil, ""); err != nil {
		t.Fatal(err)
	}
	ihndst, _ := gotorch.Zeros[complex128](2, 2)
	if err := IHfftnOut[float64](ihndst, x, []int{0, 1}, ""); err != nil {
		t.Fatal(err)
	}
	if real(ih2dst.Data()[0])-2.5 > 1e-9 {
		t.Fatalf("fft_ihfft2.out %v", ih2dst.Data())
	}
	if real(ihndst.Data()[0])-2.5 > 1e-9 {
		t.Fatalf("fft_ihfftn.out %v", ihndst.Data())
	}
	// IrfftOut（torch irfft([1,2,3], n=4) = [2,-0.5,0,-0.5]）
	irin, _ := gotorch.New([]complex128{complex(1, 0), complex(2, 0), complex(3, 0)}, 3)
	irdst, _ := gotorch.Zeros[float64](4)
	if err := IrfftOut[complex128](irdst, irin, -1, ""); err != nil {
		t.Fatal(err)
	}
	outWant(t, irdst.Data(), []float64{2, -0.5, 0, -0.5}, 1e-9, "fft_irfft.out")
	// Irfft2Out / IrfftnOut
	ir2dst, _ := gotorch.Zeros[float64](2, 2)
	if err := Irfft2Out[complex128](ir2dst, h2in, nil, "", nil); err != nil {
		t.Fatal(err)
	}
	irndst, _ := gotorch.Zeros[float64](2, 2)
	if err := IrfftnOut[complex128](irndst, h2in, []int{0, 1}, "", nil); err != nil {
		t.Fatal(err)
	}
	if ir2dst.Numel() != 4 || irndst.Numel() != 4 {
		t.Fatal("irfft2/irfftn shape mismatch")
	}
	// RfftFreqOut
	rfdst, _ := gotorch.Zeros[float64](3)
	if err := RfftFreqOut(rfdst, 4, 0.5); err != nil {
		t.Fatal(err)
	}
	outWant(t, rfdst.Data(), []float64{0, 0.5, 1}, 1e-12, "fft_rfftfreq.out")
}
