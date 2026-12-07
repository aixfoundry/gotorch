package gotorch

import "math"

// Tanh returns the hyperbolic tangent elementwise (aten::tanh).
// Backward: grad*(1 - out²).
func (t *Tensor[T]) Tanh() (*Tensor[T], error) {
	return record("Tanh", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Tanh) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			sq, err := binaryOp(nil, out, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			oneMinus, err := unary(sq, func(v T) T { return arith[T]().sub(oneTyped[T](), v) })
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, oneMinus, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// GELU returns the exact (erf) Gaussian error linear unit elementwise:
// 0.5*x*(1+erf(x/√2)) (aten::gelu). Backward is the closed-form derivative.
func (t *Tensor[T]) GELU() (*Tensor[T], error) {
	return record("GELU", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, geluF[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gg, x T) T {
				return arith[T]().mul(gg, geluGrad(x))
			})
			return []*Tensor[T]{ga}, err
		})
}

// geluF is the exact GELU.
func geluF[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 {
		return 0.5 * x * (1 + math.Erf(x/math.Sqrt2))
	})
}

// geluGrad is d/dx of the exact GELU.
func geluGrad[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 {
		cdf := 0.5 * (1 + math.Erf(x/math.Sqrt2))
		pdf := math.Exp(-x*x/2) / math.Sqrt(2*math.Pi)
		return cdf + x*pdf
	})
}

// sigmoidStable computes 1/(1+e^-x) with the exp(-|x|) form: for x<0 the
// direct exp(-x) overflows (aten::sigmoid uses the same saturation trick).
func sigmoidStable(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1 + e)
}

// Sigmoid returns 1/(1+e^-x) elementwise (aten::sigmoid). Backward:
// grad·out·(1−out), evaluated on the saved output.
func (t *Tensor[T]) Sigmoid() (*Tensor[T], error) {
	return record("Sigmoid", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, sigmoidStable) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, out, func(gv, ov T) T {
				return floatKernel2(gv, ov, func(gf, of float64) float64 { return gf * of * (1 - of) })
			})
			return []*Tensor[T]{ga}, err
		})
}

// Rsqrt returns the reciprocal square root elementwise (aten::rsqrt).
// Backward: -0.5*grad/x^(3/2) = -0.5*grad*out³.
func (t *Tensor[T]) Rsqrt() (*Tensor[T], error) {
	return record("Rsqrt", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T { return floatKernel(v, func(f float64) float64 { return 1 / math.Sqrt(f) }) })
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = unary(ga, func(v T) T { return scaleFloat(v, -0.5) })
			return []*Tensor[T]{ga}, err
		})
}
