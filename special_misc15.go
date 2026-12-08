package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// special_misc15：Zeta（Hurwitz zeta 前向-only）、Entr（熵核）、
// MulGamma（multigammaln，可微 backward=Σ digamma）。

// fnLgamma64 is math.Lgamma lifted to a plain f64 kernel (drops the sign
// result like torch for the domains MulGamma reaches).
func fnLgamma64(x float64) float64 { lg, _ := math.Lgamma(x); return lg }

// zetaKernel computes ζ(x, q) for x > 1, q > 0 via the DLMF 25.12.1-type
// Euler–Maclaurin form:
//
//	ζ(x, q) = Σ_{k=0}^{N} 1/(k+q)^x + q^{1-x}/(x-1) + B₂/… 修正项
//
// N=12 后拉尾项 q^{1-x}/(x-1) 并加 Euler–Maclaurin 修正
// ½·N^{-x}（端点半权），x→1⁺ 发散与 q→0⁺ 由域检查挡在入口；f64
// 内核算完再按 T 舍入（floatKernel 惯例）。
func zetaKernel(x, q float64) float64 {
	const n = 12
	s := 0.0
	for k := range n {
		s += math.Pow(q+float64(k), -x)
	}
	// Euler–Maclaurin 尾（DLMF 25.12.1，对 (k+q)^{-x} 从 k=N 起积分）：
	// ½N^{1-x}·(-1)... 展开为半权末项 + 积分尾 + B₂/B₄ 导数修正。
	s += 0.5 * math.Pow(q+float64(n), -x)
	tail := q + float64(n)
	s += math.Pow(tail, 1-x) / (x - 1)
	s += x * math.Pow(tail, -(x+1)) / 12
	s += x * (x + 1) * (x + 2) * math.Pow(tail, -(x+3)) / 720
	return s
}

// Zeta returns the Hurwitz zeta ζ(t, q) elementwise (aten::special_zeta,
// torch.special.zeta), q shared as a tensor. Forward-only：torch 2.12.1
// 实测 backward 报 "the derivative for 'zeta' is not implemented"——解析式
// ∂/∂x = −x·ζ(x+1,q) 对 x 的收敛方向有定义但 torch 自己未实现，gotorch
// 保持前向-only（zeroGradOf），不臆造反向。x ∈ (1,∞)、q > 0，
// 出域报 torch 风格错误；x→1⁺ 本来发散。
func (t *Tensor[T]) Zeta(q *Tensor[T]) (*Tensor[T], error) {
	if !slices.Equal(t.impl.sizes, q.impl.sizes) {
		return nil, fmt.Errorf("%w: zeta shapes %v vs %v", ErrShapeMismatch, t.impl.sizes, q.impl.sizes)
	}
	if err := checkDomain(t, "zeta", func(x float64) bool { return x > 1 }); err != nil {
		return nil, err
	}
	if err := checkDomain(q, "zeta q", func(v float64) bool { return v > 0 }); err != nil {
		return nil, err
	}
	return record("Zeta", []*Tensor[T]{t, q},
		func() (*Tensor[T], error) {
			qc := broadcastImpls(t.impl.sizes, q)
			tc := broadcastImpls(t.impl.sizes, t)
			data := make([]T, t.impl.numel)
			for i := range data {
				data[i] = floatKernel2(tc.data[i], qc.data[i], zetaKernel)
			}
			return tensorFrom(data, t.impl.sizes)
		},
		zeroGradOf[T])
}

// Zeta is the function form of (*Tensor[T]).Zeta.
func Zeta[T DType](t, q *Tensor[T]) (*Tensor[T], error) { return t.Zeta(q) }

// Entr returns −x·ln(x) elementwise (aten::special_entr,
// torch.special.entr): x > 0 正常，x = 0 → 0，x < 0 → −Inf（torch 2.12.1
// 实测 entr(−0.5)=−inf；x=+Inf → −Inf 由 −x·ln x 自然得出），NaN → NaN。
// 可微：backward = −(ln x + 1)（derivatives.yaml entr），x ≤ 0 处梯度 0
// （torch 在非正处的 autograd 产出 NaN/Inf，无法参与训练；gotorch 选
// 确定的 0，FD 验证只覆盖 x > 0 区）。
func (t *Tensor[T]) Entr() (*Tensor[T], error) {
	return record("Entr", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					switch {
					case x == 0:
						return 0
					case x < 0:
						return math.Inf(-1) // torch entr 负域语义，−x·ln x 在此处为 NaN
					}
					return -x * math.Log(x)
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					if x <= 0 || math.IsNaN(x) {
						return 0
					}
					return -(math.Log(x) + 1)
				})
			})
			if err != nil {
				return nil, err
			}
			gm, err := binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{gm}, err
		})
}

// Entr is the function form of (*Tensor[T]).Entr.
func Entr[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Entr() }

// MulGamma returns multigammaln(t, p) elementwise (aten::special_multigammaln,
// torch.special.multigammaln)：torch 内核公式（aten/src/ATen/native/
// Math.h muligammaln）Σ_{i=1..p} lnΓ(x + (1−i)/2) + p(p−1)/4·ln π，
// 即 lnΓ(x)+lnΓ(x−½)+…+lnΓ(x−(p−1)/2) 加 π 修正项；p ∈ {1..5}（torch
// "p has to be greater than or equal to 1"），x > p/2−1 为实值域，出域
// lnΓ 极点自然传播 +Inf/NaN（torch 同）。可微：backward =
// Σ_{i} ψ(x − i/2)（π 项为常数），复用内部 digamma；FD 验证。
func (t *Tensor[T]) MulGamma(p int) (*Tensor[T], error) {
	if p < 1 || p > 5 {
		return nil, fmt.Errorf("gotorch: multigammaln: p has to be greater than or equal to 1 and at most 5, got %d", p)
	}
	return record("MulGamma", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					s := float64(p) * (float64(p) - 1) / 4 * math.Log(math.Pi)
					for i := range p {
						s += fnLgamma64(x - float64(i)/2)
					}
					return s
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					s := 0.0
					for i := range p {
						s += digamma(x - float64(i)/2)
					}
					return s
				})
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// MulGamma is the function form of (*Tensor[T]).MulGamma.
func MulGamma[T DType](p int, t *Tensor[T]) (*Tensor[T], error) { return t.MulGamma(p) }
