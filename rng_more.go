package gotorch

import (
	"fmt"
	"math"
)

// rng_more.go (W67): RNG 补全 — Poisson（Knuth 小 λ / PTRS 大 λ 分域）、
// StandardGamma（Marsaglia-Tsang）、SampleDirichlet（gamma 归一化组合）、
// BernoulliTensorInplace（bernoulli_.Tensor p 张量版）、RandomFrom/RandomTo
// （random_.from/to 单边界变体）、RRelu/RReluInplace（rrelu_with_noise：
// train 态均匀采样 slope 存进图、eval 用 (l+u)/2；backward 对采样值可微）。
// 全部走 rootRand（Seed）；非确定采样按统计断言测试。Randperm 已有
// （creation.go RandPerm，Fisher-Yates）— 不重写，报告映射。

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
	data := make([]T, lam.impl.numel)
	i := 0
	for v := range lam.iterSeq() {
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
	data := make([]T, alpha.impl.numel)
	i := 0
	for v := range alpha.iterSeq() {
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
	data := make([]T, alpha.impl.numel)
	sum := 0.0
	i := 0
	for v := range alpha.iterSeq() {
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
	shape, err := broadcastShapes(t.impl.sizes, p.impl.sizes)
	if err != nil {
		return nil, fmt.Errorf("bernoulli_: %w", err)
	}
	if !shapeEq(shape, t.impl.sizes) {
		return nil, fmt.Errorf("%w: bernoulli_ p %v not broadcastable to self %v", ErrShapeMismatch, p.impl.sizes, t.impl.sizes)
	}
	pc := broadcastImpls(shape, p)
	for i := range t.impl.numel {
		f := asFloat64(pc.data[broadcastIndex(pc, shape, i)])
		if f < 0 || f > 1 {
			return nil, fmt.Errorf("%w: bernoulli_ expects p to be in [0, 1], but got p=%v", ErrShapeMismatch, f)
		}
		if rootRand.Float64() < f {
			t.writeFlat(i, oneTyped[T]())
		} else {
			t.writeFlat(i, zeroTyped[T]())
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

// RRelu draws a uniform slope in [lower, upper] per element for the negative
// half and applies x·slope / x (aten::rrelu_with_noise；F.rrelu)。train 态
// slope 值保存进图 — backward 对采样 slope 可微（torch RreluWithNoiseBackward
// 探针 grad = slope）；eval 态 slope 恒 (lower+upper)/2（探针钉 0.22916666）。
func (t *Tensor[T]) RRelu(lower, upper float64, train bool) (*Tensor[T], error) {
	if lower < 0 || upper > 1 || lower > upper {
		return nil, fmt.Errorf("%w: rrelu expects lower <= upper and in [0,1], got [%v,%v]", ErrDimInvalid, lower, upper)
	}
	n := t.impl.numel
	var slopes []float64
	return record("RRelu", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			slopes = make([]float64, n)
			out := make([]T, n)
			for i := range out {
				v := asFloat64(flatValue(t, i))
				s := (lower + upper) / 2
				if train {
					s = lower + rootRand.Float64()*(upper-lower)
				}
				slopes[i] = s
				if v < 0 {
					out[i] = fromFloat64[T](v * s)
				} else {
					out[i] = flatValue(t, i)
				}
			}
			return tensorFrom(out, t.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gx := make([]T, n)
			for i := range gx {
				v := asFloat64(flatValue(t, i))
				if v < 0 {
					gx[i] = fromFloat64[T](asFloat64(flatValue(g, i)) * slopes[i])
				} else {
					gx[i] = flatValue(g, i)
				}
			}
			o, ferr := tensorFrom(gx, t.impl.sizes)
			return []*Tensor[T]{o}, ferr
		})
}

// RRelu is the function form of (*Tensor[T]).RRelu.
func RRelu[T DType](t *Tensor[T], lower, upper float64, train bool) (*Tensor[T], error) {
	return t.RRelu(lower, upper, train)
}

// RReluInplace replaces t with rrelu(t) in place (aten::rrelu_ — 采样即弃，
// torch in-place 同 rrelu_with_noise_ 语义：图上无反向价值，inplaceGuard 拒
// 图内张量)。train 态逐元素采样 slope，eval 用中点。
func RReluInplace[T DType](t *Tensor[T], lower, upper float64, train bool) (*Tensor[T], error) {
	return inplaceWrite("rrelu_", t, func() (*Tensor[T], error) {
		if lower < 0 || upper > 1 || lower > upper {
			return nil, fmt.Errorf("%w: rrelu_ expects lower <= upper and in [0,1], got [%v,%v]", ErrDimInvalid, lower, upper)
		}
		for i := range t.impl.numel {
			v := asFloat64(flatValue(t, i))
			if v >= 0 {
				continue
			}
			s := (lower + upper) / 2
			if train {
				s = lower + rootRand.Float64()*(upper-lower)
			}
			t.writeFlat(i, fromFloat64[T](v*s))
		}
		return t, nil
	})
}

// RReluInplace is the method form of RReluInplace.
func (t *Tensor[T]) RReluInplace(lower, upper float64, train bool) (*Tensor[T], error) {
	return RReluInplace(t, lower, upper, train)
}

// --- RNN 单步 cell（nn/rnn.go lstmStep/rnnStep 公式照抄 — 双形态根包函数）---

// rnnCellGates computes x@wIhᵀ+bIh + h@wHhᵀ+bHh ([*, chunks*H])，nn/rnn.go
// rnnCellBase.gates 的无状态版本。
func rnnCellGates[T DType](x, h, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	ih, err := AddMM(oneTyped[T](), oneTyped[T](), x, transposed(wIh), bIh)
	if err != nil {
		return nil, err
	}
	hh, err := AddMM(oneTyped[T](), oneTyped[T](), h, transposed(wHh), bHh)
	if err != nil {
		return nil, err
	}
	return ih.Add(hh)
}

// rnnCellCheck validates the cell weight shapes ([4H,in]/[H,in] LSTM、
// [H,in]/[H,H] Elman；bias 形状 [4H]/[H]）。
func rnnCellCheck[T DType](x, h, wIh, wHh, bIh, bHh *Tensor[T], chunks int) (int, error) {
	xs, hs := x.impl.sizes, h.impl.sizes
	if len(xs) != 2 || len(hs) != 2 {
		return 0, fmt.Errorf("%w: rnn cell expects 2-D [*,in]/[*,H], got %v/%v", ErrShapeMismatch, xs, hs)
	}
	if xs[0] != hs[0] {
		return 0, fmt.Errorf("%w: rnn cell batch %d vs %d", ErrShapeMismatch, xs[0], hs[0])
	}
	if len(wIh.impl.sizes) != 2 || len(wHh.impl.sizes) != 2 {
		return 0, fmt.Errorf("%w: rnn cell weights must be 2-D, got %v/%v", ErrShapeMismatch, wIh.impl.sizes, wHh.impl.sizes)
	}
	if wIh.impl.sizes[1] != xs[1] || wHh.impl.sizes[1] != hs[1] {
		return 0, fmt.Errorf("%w: rnn cell weight cols %v/%v vs inputs %v/%v", ErrShapeMismatch, wIh.impl.sizes, wHh.impl.sizes, xs, hs)
	}
	H := wIh.impl.sizes[0] / chunks
	if wIh.impl.sizes[0] != H*chunks || wHh.impl.sizes[0] != H*chunks {
		return 0, fmt.Errorf("%w: rnn cell weight rows %v/%v vs H=%d×%d", ErrShapeMismatch, wIh.impl.sizes, wHh.impl.sizes, H, chunks)
	}
	if bIh.impl.numel != H*chunks || bHh.impl.numel != H*chunks {
		return 0, fmt.Errorf("%w: rnn cell bias numel %d/%d vs %d", ErrShapeMismatch, bIh.impl.numel, bHh.impl.numel, H*chunks)
	}
	return H, nil
}

// LstmCell computes one LSTM cell step returning (h', c')（nn/rnn.go
// lstmStep 照抄：i,f,o = σ(chunk₀,₁,₃)、g = tanh(chunk₂)、c' = f⊙c + i⊙g、
// h' = o⊙tanh(c')；gate 顺序 i,f,g,o 沿 RNN.cpp:830-845）。无 proj 形态。
// 双形态：方法态 (t *Tensor[T]).LstmCell。
func LstmCell[T DType](x, hx, cx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], *Tensor[T], error) {
	H, err := rnnCellCheck(x, hx, wIh, wHh, bIh, bHh, 4)
	if err != nil {
		return nil, nil, err
	}
	g, err := rnnCellGates(x, hx, wIh, wHh, bIh, bHh)
	if err != nil {
		return nil, nil, err
	}
	parts, err := g.Split([]int{H, H, H, H}, -1)
	if err != nil {
		return nil, nil, err
	}
	i, err := parts[0].Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	f, err := parts[1].Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	gg, err := parts[2].Tanh()
	if err != nil {
		return nil, nil, err
	}
	o, err := parts[3].Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	fc, err := f.Mul(cx)
	if err != nil {
		return nil, nil, err
	}
	ig, err := i.Mul(gg)
	if err != nil {
		return nil, nil, err
	}
	cy, err := fc.Add(ig)
	if err != nil {
		return nil, nil, err
	}
	cyt, err := cy.Tanh()
	if err != nil {
		return nil, nil, err
	}
	hy, err := o.Mul(cyt)
	if err != nil {
		return nil, nil, err
	}
	return hy, cy, nil
}

// LstmCell is the method form of LstmCell (the receiver is x).
func (x *Tensor[T]) LstmCell(hx, cx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], *Tensor[T], error) {
	return LstmCell(x, hx, cx, wIh, wHh, bIh, bHh)
}

// RnnTanhCell computes one Elman cell step with tanh activation
// (nn/rnn.go rnnStep tanh 分支；h' = tanh(x@wIhᵀ+bIh + h@wHhᵀ+bHh)).
func RnnTanhCell[T DType](x, hx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	if _, err := rnnCellCheck(x, hx, wIh, wHh, bIh, bHh, 1); err != nil {
		return nil, err
	}
	g, err := rnnCellGates(x, hx, wIh, wHh, bIh, bHh)
	if err != nil {
		return nil, err
	}
	return g.Tanh()
}

// RnnTanhCell is the method form of RnnTanhCell (the receiver is x).
func (x *Tensor[T]) RnnTanhCell(hx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	return RnnTanhCell(x, hx, wIh, wHh, bIh, bHh)
}

// RnnReluCell computes one Elman cell step with relu activation (nn/rnn.go
// rnnStep relu 分支).
func RnnReluCell[T DType](x, hx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	if _, err := rnnCellCheck(x, hx, wIh, wHh, bIh, bHh, 1); err != nil {
		return nil, err
	}
	g, err := rnnCellGates(x, hx, wIh, wHh, bIh, bHh)
	if err != nil {
		return nil, err
	}
	return g.Relu()
}

// RnnReluCell is the method form of RnnReluCell (the receiver is x).
func (x *Tensor[T]) RnnReluCell(hx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	return RnnReluCell(x, hx, wIh, wHh, bIh, bHh)
}
