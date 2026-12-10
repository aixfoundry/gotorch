package fft

import gotorch "github.com/aixfoundry/gotorch"

import "testing"

func TestFftF32Smoke(t *testing.T) {
	x, _ := gotorch.New([]float32{1, 2, 3, 4}, 4)
	f, err := Fft[float32, complex64](x, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if f.Numel() != 4 {
		t.Fatal("numel")
	}
	v0, _ := f.Index(0)
	if real(complex128(v0)) != 10 {
		t.Fatalf("f32 fft[0] = %v", v0)
	}
	b, err := Ifft[complex64, complex64](f, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	g0, _ := b.Index(0)
	if real(complex128(g0)) != 1 || imag(complex128(g0)) > 1e-4 {
		t.Fatalf("f32 roundtrip[0] = %v", g0)
	}
	// complex64 leaf fft
	z, _ := gotorch.New([]complex64{1, 0, 0, 0}, 4)
	fz, err := Fft[complex64, complex64](z, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	c0, _ := fz.Index(0)
	if real(complex128(c0)) != 1 {
		t.Fatalf("c64 fft delta[0] = %v", c0)
	}
}
