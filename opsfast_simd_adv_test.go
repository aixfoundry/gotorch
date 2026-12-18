//go:build goexperiment.simd

package gotorch

import (
	"math"
	"testing"
)

// mmAdversarial builds deterministic adversarial f64 data: sign alternation
// (catastrophic-cancellation sensitive), interleaved magnitudes over
// exponents [-18,+18] and subnormals; seed spreads the patterns.
func mmAdversarial(n int, seed uint64) []float64 {
	rnd := seed
	next := func() uint64 {
		rnd ^= rnd << 13
		rnd ^= rnd >> 7
		rnd ^= rnd << 17
		return rnd
	}
	v := make([]float64, n)
	for i := range v {
		e := uint64(int(next()%37) - 18)
		sign := (next() & 1) << 63
		switch i % 4 {
		case 0: // 符号交替的相近量级（灾难性抵消敏感）
			s := 1.0 - float64(i&1)*2
			v[i] = s * (1 + math.Abs(math.Sin(float64(i+int(seed)))))
		case 1: // 量级交错（极端指数）
			v[i] = math.Float64frombits((next() & ((1 << 52) - 1)) | (1023+e)<<52 | sign)
		case 2: // 次正规（subnormal）
			v[i] = math.Float64frombits((next() & ((1 << 52) - 1)) | sign)
		default: // ±0 / 大值穿插
			switch int(next()) % 4 {
			case 0:
				v[i] = 0
			case 1:
				v[i] = math.Copysign(0, -1)
			case 2:
				v[i] = math.Float64frombits(0x7FF0000000000000 | sign) // ±inf
			default:
				v[i] = math.Float64frombits((next() & ((1 << 52) - 1)) | (1086)<<52 | sign) // 大量级
			}
		}
	}
	return v
}

// mmAdvF32 downcasts the f64 adversarial patterns (keeps ±0/±inf/subnormal
// coverage on the f32 side).
func mmAdvF32(v []float64) []float32 {
	out := make([]float32, len(v))
	for i := range v {
		out[i] = float32(v[i])
	}
	return out
}

// TestMMFastAdversarialBitwise is the adversarial full matrix (task 3):
// random regular, sign-alternating, interleaved magnitudes, subnormal, ±0,
// ±inf and non-multiple-of-8 tail shapes — every output element must match
// the scalar mmLoop bitwise, f32 and f64.
func TestMMFastAdversarialBitwise(t *testing.T) {
	shapes := [][3]int{
		{16, 16, 16}, {17, 13, 9}, // 尾块（m 非 8 倍数; n 非 vl 倍数→拒绝路径）
		{24, 17, 64}, {9, 65, 64}, {8, 1, 64}, {1, 64, 64}, // m<8 尾行, k=1
		{64, 64, 64}, {23, 63, 64}, {25, 64, 64}, // n=64 vl 倍数 + 尾块
	}
	for _, s := range shapes {
		m, k, n := s[0], s[1], s[2]
		t.Run(itoa(m)+"x"+itoa(k)+"x"+itoa(n), func(t *testing.T) {
			a64 := mmAdversarial(m*k, 2)
			b64 := mmAdversarial(k*n, 7)
			d64 := mmDims{m: m, n: n, k: k, aM: k, aK: 1, bN: 1, bK: n}
			want64 := make([]float64, m*n)
			mmLoop(want64, a64, b64, d64)
			if n%simdVL(want64[:0]) == 0 {
				out64 := make([]float64, m*n)
				if !mmFast(out64, a64, b64, d64) {
					t.Fatalf("f64 %v declined", s)
				}
				bitsVec(t, out64, want64, "adv f64")
			}
			// f32: cast adversarial values (subnormal/±0/±inf preserved in f32
			// where representable — f64 inf → f32 inf, f64 subnormal-of-f64 may
			// flush to f32 zero, still a valid adversarial value).
			a32 := mmAdvF32(a64)
			b32 := mmAdvF32(b64)
			want32 := make([]float32, m*n)
			mmLoop(want32, a32, b32, d64)
			if n%simdVL(want32[:0]) != 0 {
				return
			}
			out32 := make([]float32, m*n)
			if !mmFast(out32, a32, b32, d64) {
				t.Fatalf("f32 %v declined", s)
			}
			bitsVec(t, out32, want32, "adv f32")
		})
	}
}

// TestMMFastSpecialValuesBitwise pins the pure-special matrix: all-zero,
// all-±0, all-±inf, ±inf mixed with finite, NaN in inputs (scalar k-order
// accumulation decides the NaN — same order in both kernels).
func TestMMFastSpecialValuesBitwise(t *testing.T) {
	const m, k, n = 10, 8, 64
	d := mmDims{m: m, n: n, k: k, aM: k, aK: 1, bN: 1, bK: n}
	var (
		pinf = math.Inf(1)
		ninf = math.Inf(-1)
		nan  = math.NaN()
	)
	mats := []struct {
		name string
		a, b []float64
	}{
		{"zeros", make([]float64, m*k), make([]float64, k*n)},
		{"pm0", zeros(m*k, math.Copysign(0, -1)), make([]float64, k*n)},
		{"infA", fill(m*k, pinf), fill(k*n, 1)},
		{"infB", fill(m*k, 1), fill(k*n, ninf)},
		{"infMix", fill(m*k, pinf), pattern(k*n, []float64{1, -1, pinf, ninf})},
		{"nanA", fill(m*k, nan), fill(k*n, 1)},
		{"nanMix", pattern(m*k, []float64{nan, 1}), fill(k*n, ninf)},
		{"sub", fill(m*k, math.Float64frombits(1)), fill(k*n, math.Float64frombits(1))}, // min subnormal
	}
	for _, tc := range mats {
		t.Run(tc.name, func(t *testing.T) {
			want := make([]float64, m*n)
			mmLoop(want, tc.a, tc.b, d)
			out := make([]float64, m*n)
			if !mmFast(out, tc.a, tc.b, d) {
				t.Fatalf("%s declined", tc.name)
			}
			bitsVec(t, out, want, tc.name)
		})
	}
}

func zeros(n int, v float64) []float64 { return fill(n, v) }

func fill(n int, v float64) []float64 {
	s := make([]float64, n)
	for i := range s {
		s[i] = v
	}
	return s
}

func pattern(n int, p []float64) []float64 {
	s := make([]float64, n)
	for i := range s {
		s[i] = p[i%len(p)]
	}
	return s
}
