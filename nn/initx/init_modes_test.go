package initx

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// init_more tests: Dirac_/Eye_/Orthogonal_/Sparse_/TruncNormal_/CalculateGain
// plus the kaiming fan-mode audit. Deterministic families pin values
// elementwise (torch semantics probed against torch 2.12.1, see function
// comments); random families assert statistics on the fixed package seed.

func TestCalculateGain(t *testing.T) {
	// torch 2.12.1: calculate_gain table probes.
	cases := []struct {
		nonlin string
		param  float64
		want   float64
	}{
		{"linear", 0, 1},
		{"conv1d", 0, 1},
		{"conv_transpose3d", 0, 1},
		{"sigmoid", 0, 1},
		{"tanh", 0, 5.0 / 3},
		{"relu", 0, math.Sqrt2},
		{"leaky_relu", 0, 1.4141428569978354}, // default slope 0.01
		{"leaky_relu", 0.1, 1.4071950894605838},
		{"leaky_relu", 0.2, 1.3867504905630728},
		{"selu", 0, 0.75},
	}
	for _, c := range cases {
		var got float64
		var err error
		if c.param == 0 {
			got, err = CalculateGain(c.nonlin)
		} else {
			got, err = CalculateGain(c.nonlin, c.param)
		}
		if err != nil || math.Abs(got-c.want) > 1e-12 {
			t.Fatalf("CalculateGain(%s,%v) = %v,%v want %v", c.nonlin, c.param, got, err, c.want)
		}
	}
	if _, err := CalculateGain("foo"); err == nil || err.Error() != "Unsupported nonlinearity foo" {
		t.Fatalf("want torch ValueError text, got %v", err)
	}
	// old internal default must keep Linear's kaiming path working
	g, err := calculateGain("relu")
	if err != nil || g != math.Sqrt2 {
		t.Fatalf("calculateGain(relu) = %v,%v", g, err)
	}
}

func TestDirac(t *testing.T) {
	t.Run("pin3d", func(t *testing.T) {
		// torch: 3x4x5 temporal conv — one 1 per channel pair at size(2)//2=2.
		w, _ := gotorch.New(make([]float64, 3*4*5), 3, 4, 5)
		if err := Dirac_(w); err != nil {
			t.Fatal(err)
		}
		// explicit expected positions from torch probe: [c,c,2] for c<3.
		want := make([]float64, 60)
		for c := range 3 {
			want[c*20+c*5+2] = 1
		}
		if !slices.Equal(w.Data(), want) {
			t.Fatalf("dirac 3x4x5 mismatch:\n got %v\nwant %v", w.Data(), want)
		}
	})
	t.Run("pin4d", func(t *testing.T) {
		// torch: 4x2x3x3 spatial — ones at [c,c,1,1] for c<2 (min=2 pairs).
		w, _ := gotorch.New(make([]float32, 4*2*3*3), 4, 2, 3, 3)
		if err := Dirac_(w); err != nil {
			t.Fatal(err)
		}
		want := make([]float32, 4*2*3*3)
		for c := range 2 {
			want[c*18+c*9+4] = 1 // [c,c,(1,1)] center of 3x3
		}
		if !slices.Equal(w.Data(), want) {
			t.Fatalf("dirac 4x2x3x3 mismatch: got %v want %v", w.Data(), want)
		}
	})
	t.Run("pin5d", func(t *testing.T) {
		// torch probe: 2x3x2x3x3 ones at [[0,0,1,1,1],[1,1,1,1,1]].
		w, _ := gotorch.New(make([]float32, 2*3*2*3*3), 2, 3, 2, 3, 3)
		if err := Dirac_(w); err != nil {
			t.Fatal(err)
		}
		var ones []int
		for i, v := range w.Data() {
			if v == 1 {
				ones = append(ones, i)
			}
		}
		if len(ones) != 2 {
			t.Fatalf("want 2 ones, got %v", ones)
		}
		// flat index [o,i,k1,k2,k3] = o*54+i*18+k1*9+k2*3+k3; centers 1,1,1.
		if ones[0] != 0*54+0*18+9+3+1 || ones[1] != 1*54+1*18+9+3+1 {
			t.Fatalf("positions %v != torch pins", ones)
		}
	})
	t.Run("groups", func(t *testing.T) {
		// torch probe: 6x4x2x2 groups=3 → ones at out g*2+d pairs with in d,
		// kernel center (1,1) of 2x2 → flat o*16+i*4+3.
		w, _ := gotorch.New(make([]float64, 6*4*2*2), 6, 4, 2, 2)
		if err := Dirac_(w, 3); err != nil {
			t.Fatal(err)
		}
		var ones []int
		for i, v := range w.Data() {
			if v == 1 {
				ones = append(ones, i)
			}
		}
		want := []int{0*16 + 0*4 + 3, 1*16 + 1*4 + 3, 2*16 + 0*4 + 3, 3*16 + 1*4 + 3, 4*16 + 0*4 + 3, 5*16 + 1*4 + 3}
		if !slices.Equal(ones, want) {
			t.Fatalf("groups ones %v want %v", ones, want)
		}
	})
	t.Run("errors", func(t *testing.T) {
		w2, _ := gotorch.New(make([]float32, 6), 2, 3)
		if err := Dirac_(w2); err == nil || err.Error() != "nn: dirac_: Only tensors with 3, 4, or 5 dimensions are supported" {
			t.Fatalf("dirac 2d err: %v", err)
		}
		w, _ := gotorch.New(make([]float64, 6*4*2*2), 6, 4, 2, 2)
		if err := Dirac_(w, 4); err == nil || err.Error() != "nn: dirac_: dim 0 must be divisible by groups" {
			t.Fatalf("dirac groups err: %v", err)
		}
	})
}

func TestEye(t *testing.T) {
	t.Run("square", func(t *testing.T) {
		w, _ := gotorch.New(make([]float64, 9), 3, 3)
		if err := Eye_(w); err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}
		if !slices.Equal(w.Data(), want) {
			t.Fatalf("eye 3x3: %v", w.Data())
		}
	})
	t.Run("rect", func(t *testing.T) {
		// torch probe: 3x2 → diag ones, row 2 zero; 2x3 → diag ones, col 2 zero.
		w, _ := gotorch.New(make([]float64, 6), 3, 2)
		if err := Eye_(w); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(w.Data(), []float64{1, 0, 0, 1, 0, 0}) {
			t.Fatalf("eye 3x2: %v", w.Data())
		}
		w, _ = gotorch.New(make([]float64, 6), 2, 3)
		if err := Eye_(w); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(w.Data(), []float64{1, 0, 0, 0, 1, 0}) {
			t.Fatalf("eye 2x3: %v", w.Data())
		}
	})
	t.Run("error", func(t *testing.T) {
		w, _ := gotorch.New(make([]float32, 27), 3, 3, 3)
		if err := Eye_(w); err == nil || err.Error() != "nn: eye_: Only tensors with 2 dimensions are supported" {
			t.Fatalf("eye 3d err: %v", err)
		}
	})
}

func TestOrthogonal(t *testing.T) {
	check := func(t *testing.T, d []float64, rows, cols int, gain float64, tol float64) {
		t.Helper()
		if rows < cols {
			// row orthogonality: F·Fᵀ = gain²·I_rows
			for i := range rows {
				for j := range rows {
					s := 0.0
					for c := range cols {
						s += d[i*cols+c] * d[j*cols+c]
					}
					want := 0.0
					if i == j {
						want = gain * gain
					}
					if math.Abs(s-want) > tol {
						t.Fatalf("row orth (%d,%d): %v want %v", i, j, s, want)
					}
				}
			}
		} else {
			// column orthogonality: Fᵀ·F = gain²·I_cols
			for i := range cols {
				for j := range cols {
					s := 0.0
					for r := range rows {
						s += d[r*cols+i] * d[r*cols+j]
					}
					want := 0.0
					if i == j {
						want = gain * gain
					}
					if math.Abs(s-want) > tol {
						t.Fatalf("col orth (%d,%d): %v want %v", i, j, s, want)
					}
				}
			}
		}
	}
	t.Run("square", func(t *testing.T) {
		SetSeed(11)
		w, _ := gotorch.New(make([]float64, 9), 3, 3)
		if err := Orthogonal_(w, 1); err != nil {
			t.Fatal(err)
		}
		check(t, w.Data(), 3, 3, 1, 1e-9)
	})
	t.Run("rectTallCols", func(t *testing.T) {
		SetSeed(12)
		w, _ := gotorch.New(make([]float64, 15), 5, 3)
		if err := Orthogonal_(w, 1); err != nil {
			t.Fatal(err)
		}
		check(t, w.Data(), 5, 3, 1, 1e-9) // torch probed: 5x3 col-orthogonal
	})
	t.Run("rectWideRows", func(t *testing.T) {
		SetSeed(13)
		w, _ := gotorch.New(make([]float64, 15), 3, 5)
		if err := Orthogonal_(w, 1); err != nil {
			t.Fatal(err)
		}
		check(t, w.Data(), 3, 5, 1, 1e-9) // torch probed: 3x5 row-orthogonal
	})
	t.Run("gain", func(t *testing.T) {
		SetSeed(14)
		w, _ := gotorch.New(make([]float64, 25), 5, 5)
		if err := Orthogonal_(w, 2.0); err != nil {
			t.Fatal(err)
		}
		check(t, w.Data(), 5, 5, 2.0, 1e-9) // torch probed gain²=4 on diag
	})
	t.Run("conv4d", func(t *testing.T) {
		// >2-D: flatten trailing dims as columns (torch 2x3x4x4 → 2x48 row-orth).
		SetSeed(15)
		w, _ := gotorch.New(make([]float64, 2*3*4*4), 2, 3, 4, 4)
		if err := Orthogonal_(w, 1.5); err != nil {
			t.Fatal(err)
		}
		check(t, w.Data(), 2, 48, 1.5, 1e-9) // torch probed: f·fᵀ=2.25·I₂
	})
	t.Run("float32", func(t *testing.T) {
		SetSeed(16)
		w, _ := gotorch.New(make([]float32, 6*5), 6, 5)
		if err := Orthogonal_(w, 1); err != nil {
			t.Fatal(err)
		}
		check(t, toF64Slice(w.Data()), 6, 5, 1, 1e-5) // f32 QR tol (torch ~2.4e-7)
	})
	t.Run("error", func(t *testing.T) {
		w, _ := gotorch.New(make([]float32, 5), 5)
		if err := Orthogonal_(w, 1); err == nil || err.Error() != "nn: orthogonal_: Only tensors with 2 or more dimensions are supported" {
			t.Fatalf("orth 1d err: %v", err)
		}
	})
}

func TestSparse(t *testing.T) {
	SetSeed(21)
	// torch probe: per column exactly ceil(sparsity·rows) zeros (randperm).
	w, _ := gotorch.New(make([]float64, 100*50), 100, 50)
	if err := Sparse_(w, 0.25, 1.0); err != nil {
		t.Fatal(err)
	}
	nzCount, sum, sumSq := 0, 0.0, 0.0
	for c := range 50 {
		colNz := 0
		for r := range 100 {
			v := w.Data()[r*50+c]
			if v != 0 {
				colNz++
				sum += v
				sumSq += v * v
			}
		}
		if colNz != 75 { // ceil(100·0.25)=25 zeros → 75 nonzero, exact per col
			t.Fatalf("col %d nz %d want 75", c, colNz)
		}
		nzCount += colNz
	}
	if nzCount != 75*50 {
		t.Fatalf("total nz %d", nzCount)
	}
	n := float64(nzCount)
	mean := sum / n
	// nonzero values ~ N(0,1): mean≈0, var≈1 (25% zeros excluded from std calc).
	gotVar := sumSq/n - mean*mean
	if math.Abs(mean) > 0.05 || math.Abs(gotVar-1) > 0.1 {
		t.Fatalf("nz mean %v var %v want ~0/~1", mean, gotVar)
	}
	// default std path: torch sparse_ default std=0.01.
	w2, _ := gotorch.New(make([]float32, 10*4), 10, 4)
	if err := Sparse_(w2, 0.3, 0.01); err != nil {
		t.Fatal(err)
	}
	for c := range 4 {
		cnt := 0
		for r := range 10 {
			if w2.Data()[r*4+c] != 0 {
				cnt++
			}
		}
		if cnt != 7 { // torch probe: ceil(10·0.3)=3 zeros → 7 per col
			t.Fatalf("col %d nz %d want 7", c, cnt)
		}
	}
	if err := Sparse_(mustVec5(), 0.3, 0.01); err == nil || err.Error() != "nn: sparse_: Only tensors with 2 dimensions are supported" {
		t.Fatalf("sparse 1d err: %v", err)
	}
}

func mustVec5() *gotorch.Tensor[float64] {
	t, _ := gotorch.New(make([]float64, 5), 5)
	return t
}

func TestTruncNormal(t *testing.T) {
	SetSeed(31)
	// torch probe (200k samples, mean=3 std=1 a=-1 b=5): all values in [a,b],
	// sample std 0.94252 vs theory 0.94123; quantiles [0.1,0.25,0.5,0.75,0.9]
	// = [1.7069,2.3055,2.9704,3.6221,4.1672].
	const n = 200000
	w, _ := gotorch.New(make([]float64, n), n)
	if err := TruncNormal_(w, 3, 1, -1, 5); err != nil {
		t.Fatal(err)
	}
	d := w.Data()
	mean, varSum := 0.0, 0.0
	for _, v := range d {
		if v < -1 || v > 5 {
			t.Fatalf("value %v outside [-1,5]", v)
		}
		mean += v
	}
	mean /= n
	for _, v := range d {
		varSum += (v - mean) * (v - mean)
	}
	std := math.Sqrt(varSum / (n - 1))
	// truncated normal theory (scipy truncnorm): mean 2.94489, std 0.94123.
	if math.Abs(mean-2.9449) > 0.02 || math.Abs(std-0.94123) > 0.02 {
		t.Fatalf("trunc mean %v std %v want ~2.9449/~0.94123", mean, std)
	}
	// quantile alignment with torch's rejection sampler (2% band).
	sorted := slices.Clone(d)
	slices.Sort(sorted)
	for i, q := range []float64{0.1, 0.25, 0.5, 0.75, 0.9} {
		got := sorted[int(q*float64(n-1))]
		want := []float64{1.7069, 2.3055, 2.9704, 3.6221, 4.1672}[i]
		if math.Abs(got-want) > 0.02 {
			t.Fatalf("quantile %.2f got %.4f want %.4f", q, got, want)
		}
	}
	// inverse-CDF path (p<=0.3): narrow band [2,2.5], values in range, stats
	// vs theory. scipy truncnorm(0,1,a=2,b=2.5): mean 2.20445, std 0.13941;
	// torch probe (200k rejection path on same band): 2.20502 / 0.13928.
	SetSeed(32)
	w2, _ := gotorch.New(make([]float64, n), n)
	if err := TruncNormal_(w2, 0, 1, 2, 2.5); err != nil {
		t.Fatal(err)
	}
	mean, varSum = 0, 0
	for _, v := range w2.Data() {
		if v < 2 || v > 2.5 {
			t.Fatalf("value %v outside [2,2.5]", v)
		}
		mean += v
	}
	mean /= n
	for _, v := range w2.Data() {
		varSum += (v - mean) * (v - mean)
	}
	std = math.Sqrt(varSum / (n - 1))
	if math.Abs(mean-2.20445) > 0.02 || math.Abs(std-0.13941) > 0.02 {
		t.Fatalf("inv-CDF trunc mean %v std %v want ~2.20445/~0.13941", mean, std)
	}
}

// kaiming fan-mode audit pins (torch 2.12.1 probes, probe5.py):
// fan_out on conv multiplies the receptive field — [8,4,3,3] fan_out=72
// (out·rf), NOT bare dim0=8. Linear [64,128] fan_out=64.
func TestKaimingFanModes(t *testing.T) {
	SetSeed(41)
	t.Run("linearFanOut", func(t *testing.T) {
		w, _ := gotorch.New(make([]float32, 64*128), 64, 128)
		if err := KaimingUniformMode_(w, 0, "fan_out", "relu"); err != nil {
			t.Fatal(err)
		}
		want := math.Sqrt(6.0 / 64.0) // torch probe max 0.86603
		for _, v := range w.Data() {
			if float64(v) > want+1e-6 {
				t.Fatalf("fan_out bound %v exceeded by %v", want, v)
			}
		}
	})
	t.Run("convFanOut", func(t *testing.T) {
		// torch probe: [8,4,3,3] fan_out bound sqrt(6/72)=0.28868 (max 0.28795).
		w, _ := gotorch.New(make([]float32, 8*4*3*3), 8, 4, 3, 3)
		if err := KaimingUniformMode_(w, 0, "fan_out", "relu"); err != nil {
			t.Fatal(err)
		}
		want := math.Sqrt(6.0 / 72.0)
		for _, v := range w.Data() {
			if float64(v) > want+1e-6 {
				t.Fatalf("conv fan_out bound %v exceeded by %v", want, v)
			}
		}
	})
	t.Run("convFanIn", func(t *testing.T) {
		// torch probe: fan_in bound sqrt(6/36)=0.40825 — matches legacy path.
		w, _ := gotorch.New(make([]float32, 8*4*3*3), 8, 4, 3, 3)
		if err := KaimingUniformMode_(w, 0, "fan_in", "relu"); err != nil {
			t.Fatal(err)
		}
		want := math.Sqrt(6.0 / 36.0)
		for _, v := range w.Data() {
			if float64(v) > want+1e-6 {
				t.Fatalf("conv fan_in bound %v exceeded by %v", want, v)
			}
		}
	})
	t.Run("normalFanOut", func(t *testing.T) {
		// torch probe std 0.16331 ≈ sqrt(2/72) (12% band).
		w, _ := gotorch.New(make([]float32, 8*4*3*3), 8, 4, 3, 3)
		if err := KaimingNormalMode_(w, 0, "fan_out", "relu"); err != nil {
			t.Fatal(err)
		}
		var mean, varSum float64
		for _, v := range w.Data() {
			mean += float64(v)
		}
		mean /= float64(len(w.Data()))
		for _, v := range w.Data() {
			dv := float64(v) - mean
			varSum += dv * dv
		}
		std := math.Sqrt(varSum / float64(len(w.Data())-1))
		if math.Abs(std-math.Sqrt(2.0/72.0)) > 0.12*math.Sqrt(2.0/72.0) {
			t.Fatalf("kn fan_out std %v want ~%v", std, math.Sqrt(2.0/72.0))
		}
	})
	t.Run("tanhNonlinearity", func(t *testing.T) {
		// torch probe: kaiming_uniform_(w, nonlinearity='tanh') bound
		// √3·gain_tanh/√fan_in = √(3·(25/9)/128) = 0.12990 (probe max 0.25512
		// after fresh draws; bound itself is 0.12990).
		w, _ := gotorch.New(make([]float32, 64*128), 64, 128)
		if err := KaimingUniformMode_(w, 0, "fan_in", "tanh"); err != nil {
			t.Fatal(err)
		}
		want := math.Sqrt(3.0 * (25.0 / 9.0) / 128.0)
		for _, v := range w.Data() {
			if float64(v) > want+1e-6 {
				t.Fatalf("tanh bound %v exceeded by %v", want, v)
			}
		}
	})
	t.Run("leakySlope", func(t *testing.T) {
		// torch: nonlinearity='leaky_relu' with a=0.5 → slope 0.5.
		w, _ := gotorch.New(make([]float32, 64*128), 64, 128)
		if err := KaimingUniformMode_(w, 0.5, "fan_in", "leaky_relu"); err != nil {
			t.Fatal(err)
		}
		want := math.Sqrt(6.0 / ((1 + 0.25) * 128))
		for _, v := range w.Data() {
			if float64(v) > want+1e-6 {
				t.Fatalf("leaky 0.5 bound %v exceeded by %v", want, v)
			}
		}
	})
	t.Run("legacyLinearUnchanged", func(t *testing.T) {
		// KaimingUniform_ legacy path still a=√5 relu fan_in (Linear contract).
		w, _ := gotorch.New(make([]float32, 128*256), 128, 256)
		if err := KaimingUniform_(w, math.Sqrt(5)); err != nil {
			t.Fatal(err)
		}
		for _, v := range w.Data() {
			if float64(v) > 1.0/16.0+1e-6 {
				t.Fatalf("legacy bound 1/16 exceeded by %v", v)
			}
		}
	})
}

// TruncNormal_ far-mean warning path prints; ensure it does not error and
// still lands in [a,b] (torch probe: mean=0,std=1,a=4,b=5 → mean 4.2161,
// scipy 4.21683, std 0.19568).
func TestTruncNormalWarnPath(t *testing.T) {
	SetSeed(51)
	const n = 100000
	w, _ := gotorch.New(make([]float64, n), n)
	if err := TruncNormal_(w, 0, 1, 4, 5); err != nil {
		t.Fatal(err)
	}
	mean := 0.0
	for _, v := range w.Data() {
		if v < 4 || v > 5 {
			t.Fatalf("value %v outside [4,5]", v)
		}
		mean += v
	}
	mean /= n
	if math.Abs(mean-4.2168) > 0.02 {
		t.Fatalf("warn-path mean %v want ~4.2168", mean)
	}
}
