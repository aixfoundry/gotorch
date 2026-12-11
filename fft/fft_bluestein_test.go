package fft

import (
	"math"
	"testing"

	gotorch "github.com/aixfoundry/gotorch"
)

// chirpInput builds an exact-arithmetic deterministic signal for long-length
// pins: integer values /7 → IEEE-exact，torch 探针与 Go 逐位同输入.
func chirpInput(n int) *gotorch.Tensor[float64] {
	data := make([]float64, n)
	for j := range n {
		data[j] = float64((j*j)%97-48) / 7.0
	}
	t, _ := gotorch.TensorFrom(data, []int{n})
	return t
}

// TestFftBluesteinPins: 非 2 幂（素数 7919/8191、混合 4097=17·241、12）长
// 度 Bluestein 路径 vs torch 2.4.0 钉值（torch.fft.fft，探针输入
// x[j]=((j²) mod 97 − 48)/7；bins 容差 1e-9 abs、L2 范数 1e-12 相对——
// 实测 bins ≤6e-11（幅值 O(1) 小虚部 bin）、范数相对差 ≤7e-13）。
func TestFftBluesteinPins(t *testing.T) {
	pins := map[int][]float64{
		// {re0, im0, re1, im1, re2, im2, reLast, imLast, L2}
		12:    {-37.71428571428571, 0.0, -16.419320683633927, 19.457599139695517, -6.857142857142857, -6.1858957413174185, -16.419320683633927, -19.457599139695517, 57.74115357634042},
		4097:  {-31.28571428571414, 0.0, -31.302991903039707, -1.0189521872589997, -31.354942371494698, -2.0404204413898483, -31.302991903039707, 1.0189521872589997, 17757.715917083384},
		7919:  {8.428571428571718, 0.0, 8.431836087234613, -0.7141853599918494, 8.4416363781663, -1.428952263153949, 8.431836087234613, 0.7141853599918494, 34315.16535478927},
		8191:  {-20.999999999999726, 0.0, -21.00143481269553, -0.7756235173911533, -21.005741745755593, -1.5518567388943458, -21.00143481269553, 0.7756235173911533, 35489.22045854348},
		12289: {19.00000000000032, 0.0, 19.001678828508535, -0.4150396140160556, 19.006716646033247, -0.8302113500582662, 19.001678828508535, 0.4150396140160556, 53249.65718027041},
	}
	for n, p := range pins {
		f, err := Fft[float64, complex128](chirpInput(n), -1, "")
		if err != nil {
			t.Fatal(err)
		}
		for ii, idx := range []int{0, 1, 2, n - 1} {
			g := f.Impl.Data[idx]
			if math.Abs(real(g)-p[2*ii]) > 1e-9 || math.Abs(imag(g)-p[2*ii+1]) > 1e-9 {
				t.Fatalf("fft n=%d bin %d = %v, want %v+%vi (torch 2.4.0)", n, idx, g, p[2*ii], p[2*ii+1])
			}
		}
		var norm float64
		for _, v := range f.Impl.Data {
			norm += real(v)*real(v) + imag(v)*imag(v)
		}
		norm = math.Sqrt(norm)
		if math.Abs(norm-p[8])/p[8] > 1e-12 {
			t.Fatalf("fft n=%d L2 = %v, want %v (torch 2.4.0)", n, norm, p[8])
		}
	}
}

// TestFftBluesteinRoundtrip: 任意长度 fft↔ifft 归还（素数走卷积路径双端）。
func TestFftBluesteinRoundtrip(t *testing.T) {
	x := chirpInput(7919)
	f, err := Fft[float64, complex128](x, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	back, err := Ifft[complex128, complex128](f, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Impl.Numel {
		g := gotorch.CmplxVal(gotorch.FlatValue(back, i))
		want := gotorch.AsFloat64(gotorch.FlatValue(x, i))
		if math.Abs(real(g)-want) > 1e-9 {
			t.Fatalf("roundtrip[%d] = %v, want %v", i, g, want)
		}
	}
}
