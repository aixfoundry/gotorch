package nn

import "github.com/aixfoundry/gotorch"

// Generic DType helpers shared by the genericized modules. The DType
// constraint includes bool, so T arithmetic/comparison is not expressible
// directly in generic code — numeric leaves go through these (the same
// any-switch pattern as the root package's asFloat64/fromFloat64). float32
// cases keep the original float32 arithmetic so float32 results stay
// bit-identical to the pre-generic implementation; float64 runs the same
// formulas in double precision.

// zeroT returns the zero value of T.
func zeroT[T gotorch.DType]() T { var z T; return z }

// fromF64 narrows a float64 computed value into T.
func fromF64[T gotorch.DType](f float64) T {
	return gotorch.FromFloat64[T](f)
}

// toF64 widens a T value into the float64 math domain.
func toF64[T gotorch.DType](v T) float64 {
	return gotorch.AsFloat64[T](v)
}

// scaleT multiplies v by the float64 scalar s (float32 rounds like the
// original float32(scale) arithmetic).
func scaleT[T gotorch.DType](v T, s float64) T {
	switch x := any(v).(type) {
	case float32:
		return any(x * float32(s)).(T)
	case float64:
		return any(x * s).(T)
	case int64:
		return any(int64(float64(x) * s)).(T)
	default:
		// half flavors：decode→乘→RNE 编码（fromF64/toF64 已接 root 转换链）
		return fromF64[T](toF64(v) * s)
	}
}

// tAdd computes a+b (float32 stays a float32 add).
func tAdd[T gotorch.DType](a, b T) T {
	switch x := any(a).(type) {
	case float32:
		return any(x + any(b).(float32)).(T)
	case float64:
		return any(x + any(b).(float64)).(T)
	case int64:
		return any(x + any(b).(int64)).(T)
	case gotorch.Float16:
		return any(gotorch.F16(x.Float32() + any(b).(gotorch.Float16).Float32())).(T)
	case gotorch.BFloat16:
		return any(gotorch.BF16(x.Float32() + any(b).(gotorch.BFloat16).Float32())).(T)
	default:
		return zeroT[T]()
	}
}

// tMul computes a*b (float32 stays a float32 multiply).
func tMul[T gotorch.DType](a, b T) T {
	switch x := any(a).(type) {
	case float32:
		return any(x * any(b).(float32)).(T)
	case float64:
		return any(x * any(b).(float64)).(T)
	case int64:
		return any(x * any(b).(int64)).(T)
	case gotorch.Float16:
		return any(gotorch.F16(x.Float32() * any(b).(gotorch.Float16).Float32())).(T)
	case gotorch.BFloat16:
		return any(gotorch.BF16(x.Float32() * any(b).(gotorch.BFloat16).Float32())).(T)
	default:
		return zeroT[T]()
	}
}

// axpyT computes dst[i] += w·src[i]. The float32 branch routes through
// colAxpyF32 (the simd-aware loop guarded by conv_axpy_*.go), so the
// benchmarked f32 GEMM path is unchanged; other dtypes take the plain loop.
func axpyT[T gotorch.DType](dst, src []T, w T) {
	switch d := any(dst).(type) {
	case []float32:
		colAxpyF32(d, any(src).([]float32), any(w).(float32))
	default:
		wf := toF64(w)
		for p := range dst {
			dst[p] = fromF64[T](toF64(dst[p]) + wf*toF64(src[p]))
		}
	}
}

// dotT returns Σ a[i]·b[i]. f32 大段走 dotTol 多累加器向量内核（容差契
// 约，AGENTS.md 数值契约；不足门槛回退标量左折）。
func dotT[T gotorch.DType](a, b []T) T {
	switch aa := any(a).(type) {
	case []float32:
		bb := any(b).([]float32)
		if d, ok := dotTol(aa, bb); ok {
			return any(d).(T)
		}
		var d float32
		for p := range aa {
			d += aa[p] * bb[p]
		}
		return any(d).(T)
	default:
		var d float64
		for p := range a {
			d += toF64(a[p]) * toF64(b[p])
		}
		return fromF64[T](d)
	}
}

// gtT reports a > b for numeric T.
func gtT[T gotorch.DType](a, b T) bool {
	switch x := any(a).(type) {
	case float32:
		return x > any(b).(float32)
	case float64:
		return x > any(b).(float64)
	case int64:
		return x > any(b).(int64)
	default:
		// half flavors：解码后比较（gtAny 语义）
		return gotorch.AsFloat64[T](a) > gotorch.AsFloat64[T](b)
	}
}

// ltT reports a < b for numeric T.
func ltT[T gotorch.DType](a, b T) bool {
	switch x := any(a).(type) {
	case float32:
		return x < any(b).(float32)
	case float64:
		return x < any(b).(float64)
	case int64:
		return x < any(b).(int64)
	default:
		// half flavors：解码后比较（ltAny 语义）
		return gotorch.AsFloat64[T](a) < gotorch.AsFloat64[T](b)
	}
}

// isHalfGeneric reports whether T is a half flavor (Float16/BFloat16).
func isHalfGeneric[T gotorch.DType]() bool {
	switch any(zeroT[T]()).(type) {
	case gotorch.Float16, gotorch.BFloat16:
		return true
	}
	return false
}
