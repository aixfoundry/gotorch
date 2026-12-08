package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// special_extra：special/杂项补充 —— Erfinv（牛顿法）、IndexFill、
// MaskedFill 广播升级。

// erfinv 系数：Abramowitz & Stegun 26.2.23 的有理近似改写（|x| ≤ 0.7，
// w = x² 的六次多项式；系数即 A&S 26.2.23 保留 7 位小数形式）。
const (
	erfinvA1 = 0.0705230784
	erfinvA2 = 0.0422820123
	erfinvA3 = 0.0092705272
	erfinvA4 = 0.0001520143
	erfinvA5 = 0.0002765672
	erfinvA6 = 0.0000430638
)

// erfinvKernel computes erf⁻¹(x) for float64: A&S 26.2.23 polynomial seed
// for |x| ≤ 0.7, otherwise the central-tail seed
// √(u − ½(ln π + ln u)) with u = −ln(1−|x|) (cf. Cephes/Boost erfinv
// central branch), refined by Newton iterations on f(y) = erf(y) − |x|.
// Residual |erf(y)−x| ≲ 1e-16 on a dense (−1,1) grid (full f64 precision);
// x = ±1 → ±Inf, |x| > 1 → NaN, matching torch.special.erfinv.
func erfinvKernel(x float64) float64 {
	switch {
	case math.IsNaN(x):
		return math.NaN()
	case x == 0:
		return 0
	case x == 1:
		return math.Inf(1)
	case x == -1:
		return math.Inf(-1)
	}
	ax := math.Abs(x)
	if ax > 1 {
		return math.NaN()
	}
	// 初值
	var y float64
	if ax <= 0.7 {
		z := ax * ax
		y = ax * ((((((erfinvA6*z+erfinvA5)*z+erfinvA4)*z+erfinvA3)*z+erfinvA2)*z+erfinvA1)*z + 1)
	} else {
		u := -math.Log(1 - ax)
		y = math.Sqrt(u - 0.5*(math.Log(math.Pi)+math.Log(u)))
	}
	// 牛顿校正：f(y) = erf(y) − ax，f'(y) = 2/√π·exp(−y²)。
	sqrtPi2 := math.Sqrt(math.Pi) / 2
	for range 4 {
		y -= (math.Erf(y) - ax) * sqrtPi2 * math.Exp(y*y)
	}
	if x < 0 {
		y = -y
	}
	return y
}

// Erfinv returns erf⁻¹(t) elementwise (aten::erfinv). Defined over the full
// real line like torch: ±1 → ±Inf, |x| > 1 → NaN. Backward
// (derivatives.yaml erfinv): grad·(√π/2)·exp(erfinv(x)²); FD-verified.
func (t *Tensor[T]) Erfinv() (*Tensor[T], error) {
	sqrtPi2 := math.Sqrt(math.Pi) / 2
	return record("Erfinv", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, erfinvKernel) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			// out 里就是 erfinv(x)，直接平方省一次重算。
			ga, err := unary(out, func(v T) T {
				return floatKernel(v, func(y float64) float64 { return sqrtPi2 * math.Exp(y*y) })
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// IndexFill fills x's dim-d slices at index with a scalar value
// (aten::index_fill_.Scalar). index is 1-D with in-range entries; duplicate
// indices write the same value, so the result is unambiguous. Backward
// zeroes the gradient at index positions and passes g elsewhere
// (derivatives.yaml index_fill: self: grad.masked_fill(index, 0)).
func (t *Tensor[T]) IndexFill(dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_fill dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: index_fill index rank %d", ErrShapeMismatch, len(index.impl.sizes))
	}
	size := t.impl.sizes[d]
	for _, iv := range indexInts(index) {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: index_fill index %d out of range %d", ErrDimInvalid, iv, size)
		}
	}
	ind := indexInts(index)
	xs := t.impl.sizes
	strides := contigStrides(xs)
	inBases := laneBases(t.impl.offset, xs, t.impl.strides, d)
	outBases := laneBases(0, xs, strides, d)
	sd := t.impl.strides[d]
	return record("IndexFill", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			for lane, base := range inBases {
				for j := range xs[d] {
					data[outBases[lane]+j*strides[d]] = t.impl.data[base+j*sd]
				}
				for _, iv := range ind {
					data[outBases[lane]+int(iv)*strides[d]] = value
				}
			}
			return contigLike(t, data), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			masked := make([]bool, size)
			for _, iv := range ind {
				masked[iv] = true
			}
			gc := g.contiguousInto()
			for lane := range outBases {
				for j := range xs[d] {
					if !masked[j] {
						data[outBases[lane]+j*strides[d]] = gc.impl.data[outBases[lane]+j*strides[d]]
					}
				}
			}
			return []*Tensor[T]{contigLike(t, data)}, nil
		})
}

// MaskedFill replaces elements where mask is true with value
// (aten::masked_fill.Scalar), broadcasting mask against t's shape. Backward
// is zero at broadcast-masked positions and the incoming gradient elsewhere.
func (t *Tensor[T]) MaskedFill(mask *Tensor[bool], value T) (*Tensor[T], error) {
	shape, err := broadcastShapes(mask.impl.sizes, t.impl.sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_fill mask %v for %v", ErrShapeMismatch, mask.impl.sizes, t.impl.sizes)
	}
	if !slices.Equal(shape, t.impl.sizes) {
		return nil, fmt.Errorf("%w: masked_fill mask %v for %v", ErrShapeMismatch, mask.impl.sizes, t.impl.sizes)
	}
	return record("MaskedFill", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mc := broadcastImpls(shape, mask)
			tc := broadcastImpls(shape, t)
			data := make([]T, product(shape))
			for i := range data {
				if mc.data[broadcastIndex(mc, shape, i)] {
					data[i] = value
				} else {
					data[i] = tc.data[broadcastIndex(tc, shape, i)]
				}
			}
			return tensorFrom(data, shape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 广播掩码回传：mask 为 true 的位置梯度置零（复用 Where 的
			// maskedGrad，want=false 保留其余梯度）。
			ga, err := tensorFrom(maskedGrad(g, mask, t.impl.sizes, false).impl.data, t.impl.sizes)
			return []*Tensor[T]{ga}, err
		})
}
