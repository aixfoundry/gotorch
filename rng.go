package gotorch

import (
	"fmt"
	"math"
)

// poissonSample draws one Poisson(λ) variate: λ < 30 Knuth 乘积反转（期望
// 循环 O(λ)，探针钉 λ≤30 精度/速度平衡），λ ≥ 30 PTRS（Reeds-Noller-Schroeder
// logistic 逼近接受-拒绝，期望迭代与 λ 无关）。λ=0 恒 0。
func poissonSample(lam float64) float64 {
	if lam <= 0 {
		return 0
	}
	if lam < 30 {
		L := math.Exp(-lam)
		k := 0
		p := 1.0
		for {
			k++
			p *= rootRand.Float64()
			if p <= L {
				return float64(k - 1)
			}
		}
	}
	// PTRS (method PA, Atkinson 1979 via John D. Cook's transcription)。
	c := 0.767 - 3.36/lam
	beta := math.Pi / math.Sqrt(3*lam)
	alpha := beta * lam
	k := math.Log(c) - lam - math.Log(beta)
	for {
		u := rootRand.Float64()
		x := (alpha - math.Log((1-u)/u)) / beta
		n := math.Floor(x + 0.5)
		if n < 0 {
			continue
		}
		v := rootRand.Float64()
		y := alpha - beta*x
		lhs := y + math.Log(v/((1+math.Exp(y))*(1+math.Exp(y))))
		rhs := k + n*math.Log(lam) - fnLgamma64(n+1)
		if lhs <= rhs {
			return n
		}
	}
}

// Poisson returns a tensor of the given sizes filled with Poisson(lam)
// draws from the root package RNG (aten::poisson: λ 标量)。非负 λ；非确定
// 采样不建图（torch PoissonBackward 零梯度）。
func Poisson[T DType](lam float64, sizes ...int) (*Tensor[T], error) {
	if lam < 0 || math.IsNaN(lam) {
		return nil, fmt.Errorf("%w: poisson lambda %v must be non-negative", ErrShapeMismatch, lam)
	}
	data := make([]T, product(sizes))
	for i := range data {
		data[i] = fromFloat64[T](poissonSample(lam))
	}
	return tensorFrom(data, sizes)
}

// PoissonT is the tensor-λ form (aten::poisson.Tensor: 逐元素 λ；torch
// python 只暴露 tensor 入参)。λ 张量逐元素采样。
func PoissonT[T DType](lam *Tensor[T]) (*Tensor[T], error) {
	if err := checkFloatT[T]("poisson"); err != nil {
		return nil, err
	}
	data := make([]T, lam.Impl.Numel)
	i := 0
	for v := range lam.IterSeq() {
		l := asFloat64(v)
		if l < 0 || math.IsNaN(l) {
			return nil, fmt.Errorf("%w: poisson lambda %v must be non-negative", ErrShapeMismatch, l)
		}
		data[i] = fromFloat64[T](poissonSample(l))
		i++
	}
	return contigLike(lam, data), nil
}

// PoissonT is the method form of PoissonT.
func (t *Tensor[T]) PoissonT() (*Tensor[T], error) { return PoissonT(t) }

// marsagliaTsang draws one Gamma(shape=k, θ=1) variate by Marsaglia-Tsang
// (2000)：k ≥ 1 走 boost rejection；k < 1 用 boost幂律 k·d³ + u)^(1/3) 组合。
func marsagliaTsang(k float64) float64 {
	if k <= 0 {
		return math.NaN()
	}
	if k < 1 {
		// boost: k<1 → Gamma(k) = Gamma(k+1)·U^{1/k}
		return marsagliaTsang(k+1) * math.Pow(rootRand.Float64(), 1/k)
	}
	d := k - 1.0/3.0
	cc := 1 / math.Sqrt(9*d)
	for {
		x, v := 0.0, 0.0
		for {
			x = rootRand.NormFloat64()
			v = 1 + cc*x
			if v > 0 {
				break
			}
		}
		v = v * v * v
		u := rootRand.Float64()
		if u < 1-0.0331*x*x*x*x {
			return d * v
		}
		if math.Log(u) < 0.5*x*x+d*(1-v+math.Log(v)) {
			return d * v
		}
	}
}

// StandardGamma samples Gamma(shape=α, θ=1) per element of the α tensor
// (aten::_standard_gamma; torch._standard_gamma)。α > 0 逐元素；非确定采样
// 不建图。形状 = α 形状（torch 探针 _standard_gamma([2]) → [2]）。
func StandardGamma[T DType](alpha *Tensor[T]) (*Tensor[T], error) {
	if err := checkFloatT[T]("standard_gamma"); err != nil {
		return nil, err
	}
	// torch half 拒绝 gamma/dirichlet 采样族（dirichlet 探针钉 "not
	// implemented for 'Half'"；gamma 同族回绝保持 torch parity）。
	if isHalfT[T]() {
		return nil, fmt.Errorf("%w: standard_gamma not implemented for Half", ErrShapeMismatch)
	}
	data := make([]T, alpha.Impl.Numel)
	i := 0
	for v := range alpha.IterSeq() {
		a := asFloat64(v)
		if a <= 0 || math.IsNaN(a) {
			return nil, fmt.Errorf("%w: standard_gamma alpha %v must be positive", ErrShapeMismatch, a)
		}
		data[i] = fromFloat64[T](marsagliaTsang(a))
		i++
	}
	return contigLike(alpha, data), nil
}

// StandardGamma is the method form of StandardGamma.
func (t *Tensor[T]) StandardGamma() (*Tensor[T], error) { return StandardGamma(t) }

// SampleDirichlet draws one Dirichlet(α) simplex sample per... aten
// ::dirichlet: α 张量整体作为最后一个 dim 的浓度向量（torch Dirichlet.sample
// 探针：sample() → [len(α)]；本函数返回长度 numel(α) 的归一化样本行）。
// 算法：逐坐标 Gamma(α_i) 采样后除以总和（torch CPU 同款组合）。
func SampleDirichlet[T DType](alpha *Tensor[T]) (*Tensor[T], error) {
	if err := checkFloatT[T]("dirichlet"); err != nil {
		return nil, err
	}
	if isHalfT[T]() {
		// torch 2.4.0 探针："dirichlet" not implemented for 'Half'。
		return nil, fmt.Errorf("%w: dirichlet not implemented for Half", ErrShapeMismatch)
	}
	data := make([]T, alpha.Impl.Numel)
	sum := 0.0
	i := 0
	for v := range alpha.IterSeq() {
		a := asFloat64(v)
		if a <= 0 || math.IsNaN(a) {
			return nil, fmt.Errorf("%w: dirichlet alpha %v must be positive", ErrShapeMismatch, a)
		}
		g := marsagliaTsang(a)
		data[i] = fromFloat64[T](g)
		sum += g
		i++
	}
	if sum <= 0 {
		return nil, fmt.Errorf("%w: dirichlet gamma sum %v", ErrShapeMismatch, sum)
	}
	for i := range data {
		data[i] = scaleFloat(data[i], 1/sum)
	}
	return contigLike(alpha, data), nil
}

// SampleDirichlet is the method form of SampleDirichlet.
func (t *Tensor[T]) SampleDirichlet() (*Tensor[T], error) { return SampleDirichlet(t) }

// BernoulliTensorInplace draws Bernoulli(p[i]) per element in place with a
// tensor p broadcast against t (aten::bernoulli_.Tensor；W50 只做了标量版)。
// p 超出 [0,1] 报 torch 文案。
func BernoulliTensorInplace[T DType](t, p *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("bernoulli_", t); err != nil {
		return nil, err
	}
	shape, err := broadcastShapes(t.Impl.Sizes, p.Impl.Sizes)
	if err != nil {
		return nil, fmt.Errorf("bernoulli_: %w", err)
	}
	if !shapeEq(shape, t.Impl.Sizes) {
		return nil, fmt.Errorf("%w: bernoulli_ p %v not broadcastable to self %v", ErrShapeMismatch, p.Impl.Sizes, t.Impl.Sizes)
	}
	pc := broadcastImpls(shape, p)
	for i := range t.Impl.Numel {
		f := asFloat64(pc.Data[broadcastIndex(pc, shape, i)])
		if f < 0 || f > 1 {
			return nil, fmt.Errorf("%w: bernoulli_ expects p to be in [0, 1], but got p=%v", ErrShapeMismatch, f)
		}
		if rootRand.Float64() < f {
			t.WriteFlat(i, oneTyped[T]())
		} else {
			t.WriteFlat(i, zeroTyped[T]())
		}
	}
	return t, nil
}

// BernoulliTensorInplace is the method form of BernoulliTensorInplace.
func (t *Tensor[T]) BernoulliTensorInplace(p *Tensor[T]) (*Tensor[T], error) {
	return BernoulliTensorInplace(t, p)
}

// RandomFrom draws integers uniform in [low, high) in place where high is
// the dtype default bound (aten::random_.from：torch random_(from) 只有
// from 参数，to 取 dtype 上界 — f32 2²⁴、f64 2⁵³、i64 2⁶³−1；Go 无默认参故
// 显式变体）。
func RandomFrom[T DType](t *Tensor[T], low, high int64) (*Tensor[T], error) {
	return RandomInplace(t, low, high)
}

// RandomFrom is the method form of RandomFrom.
func (t *Tensor[T]) RandomFrom(low, high int64) (*Tensor[T], error) { return RandomFrom(t, low, high) }

// RandomTo draws integers uniform in [0, high) in place (aten::random_.to：
// 单上界变体 — torch random_(to=N) 即 from=0)。
func RandomTo[T DType](t *Tensor[T], high int64) (*Tensor[T], error) {
	return RandomInplace(t, 0, high)
}

// RandomTo is the method form of RandomTo.
func (t *Tensor[T]) RandomTo(high int64) (*Tensor[T], error) { return RandomTo(t, high) }
