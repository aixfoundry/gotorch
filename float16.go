package gotorch

import "math"

// float16.go：IEEE 754 binary16（Float16）与截断 f32 的 bfloat16（BFloat16）
// wrapper 类型。存储即位型（uint16），泛型内核统一 decode→f32 计算→RNE encode
// （torch CPU half/bfloat16 本形，2.4.0 探针逐位钉：add/sub/mul/div 与
// f32-compute+RNE 模型全 2000 随机值一致；比较/归约走 f32 路径）。
// wrapper 不实现 ordered 运算符：排序/比较内核经 AsFloat64/eqAny 等解码比较。

// Float16 is the IEEE 754 half-precision float (1 sign, 5 exponent, 10
// mantissa bits); bits is the raw binary16 encoding.
type Float16 struct{ bits uint16 }

// BFloat16 is the truncated float32 (1 sign, 8 exponent, 7 mantissa bits);
// bits is the top half of the IEEE f32 encoding.
type BFloat16 struct{ bits uint16 }

// Float32 widens h to float32 exactly (subnormals included; NaN keeps the
// payload in the top 10 mantissa bits, like c10 fp16_ieee_to_fp32_value).
func (h Float16) Float32() float32 {
	s := uint32(h.bits&0x8000) << 16
	e := uint32(h.bits>>10) & 0x1f
	m := uint32(h.bits & 0x3ff)
	switch e {
	case 0:
		if m == 0 {
			return math.Float32frombits(s)
		}
		// Subnormal: normalize by shifting; each shift lowers the exponent
		// so the widening stays exact (value = (1+f)·2^(e-14)).
		exp := uint32(113) // 127 - 14
		for m&0x400 == 0 {
			m <<= 1
			exp--
		}
		return math.Float32frombits(s | exp<<23 | (m&0x3ff)<<13)
	case 31: // Inf / NaN (payload shifted, NaN preserved)
		return math.Float32frombits(s | 0x7f800000 | m<<13)
	default:
		return math.Float32frombits(s | (e+112)<<23 | m<<13)
	}
}

// Float64 widens h through float32 (f16→f32→f64 is exact).
func (h Float16) Float64() float64 { return float64(h.Float32()) }

// F16 encodes a float32 to half with round-to-nearest-even; overflow rounds
// to ±Inf, the 65520 midpoint picks Inf (probe: 65520→0x7c00, 65519.9→0x7bff).
func F16(h float32) Float16 {
	b := math.Float32bits(h)
	sign := uint16(b>>16) & 0x8000
	abs := b & 0x7fffffff
	switch {
	case abs >= 0x7f800000: // Inf / NaN (NaN payload keeps the top 10 bits)
		if abs > 0x7f800000 {
			return Float16{sign | 0x7e00 | uint16(abs>>13)&0x3ff}
		}
		return Float16{sign | 0x7c00}
	case abs >= 0x477ff000: // |x| >= 65520: overflow (65520 tie → Inf)
		return Float16{sign | 0x7c00}
	}
	if abs < 0x38800000 {
		// Subnormal territory (biased exponent E ≤ 112): the f32 significand
		// (2^23|mant) aligns with 2^-24 subnormal units after a 126-E bit
		// right shift, RNE-rounded (probe: 2^-24→0x0001, 2^-25→0x0000,
		// 6.1e-05→0x03ff); tiny values round to zero.
		return Float16{sign | rshiftRNE(0x800000|abs&0x7fffff, 126-abs>>23)}
	}
	// Normal path: exponent re-bias, RNE on the dropped 13 mantissa bits;
	// a rounding carry propagates into the exponent (IEEE mantissa overflow).
	mant := abs & 0x7fffff
	exp := uint16(abs>>23) - 127 + 15
	return Float16{sign | exp<<10 + rshiftRNE(mant, 13)}
}

// BF16 encodes a float32 to bfloat16 with round-to-nearest-even (probe:
// 3.4e38→Inf, 3.39e38→max finite, 1e-40→0x0001 subnormal, ties to even).
func BF16(f float32) BFloat16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	abs := b & 0x7fffffff
	if abs > 0x7f800000 { // NaN keeps its payload bits (quiet bit included)
		return BFloat16{sign | 0x7f80 | uint16(abs>>16)&0x7f}
	}
	return BFloat16{sign | rshiftRNE(abs, 16)}
}

// Float32 widens b to float32 by re-attaching the zero low half (exact).
func (b BFloat16) Float32() float32 {
	return math.Float32frombits(uint32(b.bits) << 16)
}

// Float64 widens b through float32 (bf16→f32→f64 is exact).
func (b BFloat16) Float64() float64 { return float64(b.Float32()) }

// Bits exposes the raw half bit patterns (round-trip with HalfFromBits/
// BFloat16FromBits; NaN payload-preserving).
func (h Float16) Bits() uint16 { return h.bits }

func (b BFloat16) Bits() uint16 { return b.bits }

// HalfFromBits builds a Float16 from its raw bit pattern.
func HalfFromBits(b uint16) Float16 { return Float16{bits: b} }

// BFloat16FromBits builds a BFloat16 from its raw bit pattern.
func BFloat16FromBits(b uint16) BFloat16 { return BFloat16{bits: b} }

// rshiftRNE shifts v right by n bits with round-to-nearest-even on the
// dropped bits (v < 2^32; n in [0,31]); n > 31 rounds to 0 (v·2^-n < 0.5
// whenever the F16/BF16 encoders get there).
func rshiftRNE(v, n uint32) uint16 {
	if n == 0 {
		return uint16(v)
	}
	if n > 31 {
		return 0
	}
	res := v >> n
	rem := v & (1<<n - 1)
	half := uint32(1) << (n - 1)
	if rem > half || (rem == half && res&1 == 1) {
		res++
	}
	return uint16(res)
}

// f64ToF16 encodes a float64 half via float32 (torch's double→half cast goes
// through f32; probe: 65519.499 f64→0x7bff matches the f32 path bit-for-bit).
func f64ToF16(f float64) Float16 { return F16(float32(f)) }

// f64ToBF16 encodes a float64 bfloat16 via float32 (same through-f32 path).
func f64ToBF16(f float64) BFloat16 { return BF16(float32(f)) }
