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

// TestUnaryFastAdversarial pins the unary fast tier on the adversarial
// value matrix (NaN/±0/±Inf/subnormal/边界/退化 min>max) — bits vs scalar
// lambdas, simd 内核与标量回退同值（条文 4）.
func TestUnaryFastAdversarial(t *testing.T) {
	adv := []float64{
		math.NaN(), math.Inf(1), math.Inf(-1), 0, math.Copysign(0, -1),
		1.5, 4.5, 6, -6, 5, 1, math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		math.MaxFloat64, -math.MaxFloat64, 0.5, -0.5, 2, -2,
	}
	cases := []struct {
		name   string
		code   unOpCode
		lo, hi float64
		f      func(float64) float64
	}{
		{"relu", unRelu, 0, 0, func(v float64) float64 { return max(v, 0) }},
		{"clamp", unClamp, 1.5, 4.5, func(v float64) float64 {
			switch {
			case 1.5 > v:
				return 1.5
			case v > 4.5:
				return 4.5
			default:
				return v
			}
		}},
		{"clamp-degenerate", unClamp, 5, 1, func(v float64) float64 {
			switch {
			case 5 > v:
				return 5
			case v > 1:
				return 1
			default:
				return v
			}
		}},
		{"clampmin", unClampMin, 1.5, 0, func(v float64) float64 {
			if 1.5 > v {
				return 1.5
			}
			return v
		}},
		{"clampmax", unClampMax, 0, 1.5, func(v float64) float64 {
			if v > 1.5 {
				return 1.5
			}
			return v
		}},
		{"abs", unAbs, 0, 0, math.Abs},
	}
	for _, c := range cases {
		x, _ := New(adv, len(adv))
		got, ok := unaryFast(x, c.code, c.lo, c.hi)
		if !ok {
			t.Fatalf("%s declined", c.name)
		}
		want := make([]float64, len(adv))
		for i, v := range adv {
			want[i] = c.f(v)
		}
		bitsVec(t, got.Data(), want, c.name)
	}
}

// TestUnaryFastPublicOps runs the public API end-to-end (record/backward
// wiring intact) with adversarial data under the simd build.
func TestUnaryFastPublicOps(t *testing.T) {
	adv := []float64{math.NaN(), -3, 0, math.Copysign(0, -1), 2.2, 5.5, math.Inf(-1), 9}
	x, _ := New(adv, len(adv))
	for _, op := range []struct {
		name string
		run  func() (*Tensor[float64], error)
		f    func(float64) float64
	}{
		{"Relu", func() (*Tensor[float64], error) { return x.Relu() }, func(v float64) float64 { return max(v, 0) }},
		{"Abs", func() (*Tensor[float64], error) { return x.Abs() }, math.Abs},
		{"Relu6", func() (*Tensor[float64], error) { return x.Relu6() }, func(v float64) float64 {
			switch {
			case 0 > v:
				return 0
			case v > 6:
				return 6
			default:
				return v
			}
		}},
		{"Clamp", func() (*Tensor[float64], error) { return x.Clamp(1, 5) }, func(v float64) float64 {
			switch {
			case 1 > v:
				return 1
			case v > 5:
				return 5
			default:
				return v
			}
		}},
		{"Hardtanh", func() (*Tensor[float64], error) { return x.Hardtanh(-1, 5) }, func(v float64) float64 {
			switch {
			case -1 > v:
				return -1
			case v > 5:
				return 5
			default:
				return v
			}
		}},
	} {
		got, err := op.run()
		if err != nil {
			t.Fatal(err)
		}
		want := make([]float64, len(adv))
		for i, v := range adv {
			want[i] = op.f(v)
		}
		bitsVec(t, got.Data(), want, op.name)
	}
}
