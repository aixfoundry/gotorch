// Package special 对齐 torch.special（aten::special_* 纯子域）。包级函数
// 与根包方法共享同一实现（算子双形态：实现即根包 Tensor 方法，这里逐字
// 委托）；root 留守符号（torch 顶层同名算子：lgamma/digamma/i0/sinc/
// xlogy 等）出 wrapper 薄壳。out= 形态见 out_special.go。
package special

import (
	"github.com/aixfoundry/gotorch"
)

// --- 多项式内核副本 ---
// 与 root special.go 同款（root 的 Tensor 方法经 polyForward 持有原版；
// Go 方法不能跨包，specialPolyXS 也需要这些内核，故双份，需同步）。

// chebyshevT evaluates T_n(x) = cos(n·arccos x) via the three-term
// recurrence T_{n+1} = 2x·T_n − T_{n−1}（f64 精确递推，torch 同）。
func chebyshevT(n int64, x float64) float64 {
	t0, t1 := 1.0, x
	if n == 0 {
		return t0
	}
	for range n - 1 {
		t0, t1 = t1, 2*x*t1-t0
	}
	return t1
}

// chebyshevU evaluates U_n(x)（第二类）via U_{n+1} = 2x·U_n − U_{n−1},
// U_0 = 1, U_1 = 2x.
func chebyshevU(n int64, x float64) float64 {
	u0, u1 := 1.0, 2*x
	if n == 0 {
		return u0
	}
	for range n - 1 {
		u0, u1 = u1, 2*x*u1-u0
	}
	return u1
}

// chebyshevV evaluates V_n(x)（第三类，V_0 = 1, V_1 = 2x−1）:
// V_{n+1} = 2x·V_n − V_{n−1}.
func chebyshevV(n int64, x float64) float64 {
	v0, v1 := 1.0, 2*x-1
	if n == 0 {
		return v0
	}
	for range n - 1 {
		v0, v1 = v1, 2*x*v1-v0
	}
	return v1
}

// chebyshevW evaluates W_n(x)（第四类，W_0 = 1, W_1 = 2x+1）:
// W_{n+1} = 2x·W_n − W_{n−1}.
func chebyshevW(n int64, x float64) float64 {
	w0, w1 := 1.0, 2*x+1
	if n == 0 {
		return w0
	}
	for range n - 1 {
		w0, w1 = w1, 2*x*w1-w0
	}
	return w1
}

// shiftedCheb maps x to 2x−1（shifted Chebyshev 定义域 [0,1]）。
func shiftedCheb(x float64) float64 { return 2*x - 1 }

// hermiteH evaluates the physicists' Hermite polynomial H_n(x) by forward
// recurrence H_{n+1} = 2x·H_n − 2n·H_{n−1}（与 torch 内核同款循环；大 n
// 自然溢出到 ±Inf，torch 同，见 hermite 200 阶探针）。
func hermiteH(n int64, x float64) float64 {
	h0, h1 := 1.0, 2*x
	if n == 0 {
		return h0
	}
	for i := int64(1); i < n; i++ {
		h0, h1 = h1, 2*x*h1-2*float64(i)*h0
	}
	return h1
}

// hermiteHe evaluates the probabilists' Hermite polynomial He_n(x):
// He_{n+1} = x·He_n − n·He_{n−1}, He_0 = 1, He_1 = x.
func hermiteHe(n int64, x float64) float64 {
	h0, h1 := 1.0, x
	if n == 0 {
		return h0
	}
	for i := int64(1); i < n; i++ {
		h0, h1 = h1, x*h1-float64(i)*h0
	}
	return h1
}

// laguerreL evaluates the Laguerre polynomial L_n(x):
// (n+1)L_{n+1} = (2n+1−x)L_n − n·L_{n−1}, L_0 = 1, L_1 = 1−x.
func laguerreL(n int64, x float64) float64 {
	l0, l1 := 1.0, 1-x
	if n == 0 {
		return l0
	}
	for i := int64(1); i < n; i++ {
		l0, l1 = l1, ((2*float64(i)+1-x)*l1-float64(i)*l0)/float64(i+1)
	}
	return l1
}

// legendreP evaluates the Legendre polynomial P_n(x):
// (n+1)P_{n+1} = (2n+1)x·P_n − n·P_{n−1}, P_0 = 1, P_1 = x.
func legendreP(n int64, x float64) float64 {
	p0, p1 := 1.0, x
	if n == 0 {
		return p0
	}
	for i := int64(1); i < n; i++ {
		p0, p1 = p1, ((2*float64(i)+1)*x*p1-float64(i)*p0)/float64(i+1)
	}
	return p1
}

// ---------------------------------------------------------------------------
// torch.special 纯件（torch 只在 torch.special 有的算子）：包级函数逐字
// 迁自 root special.go（实现即根包方法，这里一行委托，双形态共享实现）。
// ---------------------------------------------------------------------------

// I0e is the function form of (*gotorch.Tensor[T]).I0e.
func I0e[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.I0e() }

// I1e is the function form of (*gotorch.Tensor[T]).I1e.
func I1e[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.I1e() }

// ChebyshevPolynomialT is the function form of (*gotorch.Tensor[T]).ChebyshevPolynomialT.
func ChebyshevPolynomialT[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.ChebyshevPolynomialT(n)
}

// ChebyshevPolynomialU is the function form of (*gotorch.Tensor[T]).ChebyshevPolynomialU.
func ChebyshevPolynomialU[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.ChebyshevPolynomialU(n)
}

// ChebyshevPolynomialV is the function form of (*gotorch.Tensor[T]).ChebyshevPolynomialV.
func ChebyshevPolynomialV[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.ChebyshevPolynomialV(n)
}

// ChebyshevPolynomialW is the function form of (*gotorch.Tensor[T]).ChebyshevPolynomialW.
func ChebyshevPolynomialW[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.ChebyshevPolynomialW(n)
}

// ShiftedChebyshevPolynomialT is the function form of (*gotorch.Tensor[T]).ShiftedChebyshevPolynomialT.
func ShiftedChebyshevPolynomialT[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.ShiftedChebyshevPolynomialT(n)
}

// ShiftedChebyshevPolynomialU is the function form of (*gotorch.Tensor[T]).ShiftedChebyshevPolynomialU.
func ShiftedChebyshevPolynomialU[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.ShiftedChebyshevPolynomialU(n)
}

// ShiftedChebyshevPolynomialV is the function form of (*gotorch.Tensor[T]).ShiftedChebyshevPolynomialV.
func ShiftedChebyshevPolynomialV[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.ShiftedChebyshevPolynomialV(n)
}

// ShiftedChebyshevPolynomialW is the function form of (*gotorch.Tensor[T]).ShiftedChebyshevPolynomialW.
func ShiftedChebyshevPolynomialW[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.ShiftedChebyshevPolynomialW(n)
}

// HermitePolynomialH is the function form of (*gotorch.Tensor[T]).HermitePolynomialH.
func HermitePolynomialH[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.HermitePolynomialH(n)
}

// HermitePolynomialHe is the function form of (*gotorch.Tensor[T]).HermitePolynomialHe.
func HermitePolynomialHe[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.HermitePolynomialHe(n)
}

// LaguerrePolynomialL is the function form of (*gotorch.Tensor[T]).LaguerrePolynomialL.
func LaguerrePolynomialL[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.LaguerrePolynomialL(n)
}

// LegendrePolynomialP is the function form of (*gotorch.Tensor[T]).LegendrePolynomialP.
func LegendrePolynomialP[T gotorch.DType](t *gotorch.Tensor[T], n int64) (*gotorch.Tensor[T], error) {
	return t.LegendrePolynomialP(n)
}

// BesselJ0 is the function form of (*gotorch.Tensor[T]).BesselJ0.
func BesselJ0[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.BesselJ0() }

// BesselJ1 is the function form of (*gotorch.Tensor[T]).BesselJ1.
func BesselJ1[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.BesselJ1() }

// BesselY0 is the function form of (*gotorch.Tensor[T]).BesselY0.
func BesselY0[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.BesselY0() }

// BesselY1 is the function form of (*gotorch.Tensor[T]).BesselY1.
func BesselY1[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.BesselY1() }

// ModifiedBesselK0 is the function form of (*gotorch.Tensor[T]).ModifiedBesselK0.
func ModifiedBesselK0[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return t.ModifiedBesselK0()
}

// ModifiedBesselK1 is the function form of (*gotorch.Tensor[T]).ModifiedBesselK1.
func ModifiedBesselK1[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return t.ModifiedBesselK1()
}

// ScaledModifiedBesselK0e is the function form of (*gotorch.Tensor[T]).ScaledModifiedBesselK0e.
func ScaledModifiedBesselK0e[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return t.ScaledModifiedBesselK0e()
}

// ScaledModifiedBesselK1e is the function form of (*gotorch.Tensor[T]).ScaledModifiedBesselK1e.
func ScaledModifiedBesselK1e[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return t.ScaledModifiedBesselK1e()
}

// SphericalBesselJ0 is the function form of (*gotorch.Tensor[T]).SphericalBesselJ0.
func SphericalBesselJ0[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return t.SphericalBesselJ0()
}

// AiryAi is the function form of (*gotorch.Tensor[T]).AiryAi.
func AiryAi[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.AiryAi() }

// Erfcx is the function form of (*gotorch.Tensor[T]).Erfcx.
func Erfcx[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.Erfcx() }

// Ndtr is the function form of (*gotorch.Tensor[T]).Ndtr.
func Ndtr[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.Ndtr() }

// Ndtri is the function form of (*gotorch.Tensor[T]).Ndtri.
func Ndtri[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.Ndtri() }

// LogNdtr is the function form of (*gotorch.Tensor[T]).LogNdtr.
func LogNdtr[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.LogNdtr() }

// Gammainc is the function form of (*gotorch.Tensor[T]).Gammainc.
func Gammainc[T gotorch.DType](t, x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return t.Gammainc(x)
}

// Gammaincc is the function form of (*gotorch.Tensor[T]).Gammaincc.
func Gammaincc[T gotorch.DType](t, x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return t.Gammaincc(x)
}

// MulGamma is the function form of (*gotorch.Tensor[T]).MulGamma.
func MulGamma[T gotorch.DType](p int, t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return t.MulGamma(p)
}

// Zeta is the function form of (*gotorch.Tensor[T]).Zeta.
func Zeta[T gotorch.DType](t, q *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.Zeta(q) }

// Entr is the function form of (*gotorch.Tensor[T]).Entr.
func Entr[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.Entr() }

// Expit is the function form of (*gotorch.Tensor[T]).Expit.
func Expit[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return t.Expit() }

// PolygammaScalar is the function form of (*gotorch.Tensor[T]).PolygammaScalar.
func PolygammaScalar[T gotorch.DType](n int, t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return t.PolygammaScalar(n)
}

// ---------------------------------------------------------------------------
// root 留守符号 wrapper 薄壳（torch.special.xlogy/digamma/erfinv/lgamma/i0/
// sinc/logit 等：基核留 root——torch 顶层同名算子、root 核心在用——包不同
// 不冲突，这里逐条转发）。
// ---------------------------------------------------------------------------

// Lgamma 对齐 torch.special.lgamma（aten::special_lgammaln）；root 留守基核薄壳。
func Lgamma[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Lgamma(t)
}

// Digamma 对齐 torch.special.digamma（aten::special_digamma）；root 留守基核薄壳。
func Digamma[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Digamma(t)
}

// Trigamma 薄壳（root 留守；torch.special 无独立 trigamma，= polygamma(1)）。
func Trigamma[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Trigamma(t)
}

// Erfinv 对齐 torch.special.erfinv（aten::special_erfinv）；root 留守基核薄壳。
func Erfinv[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Erfinv(t)
}

// I0 对齐 torch.special.i0（aten::special_i0）；root 留守基核薄壳（windows/
// tensor_meta 等根包核心在用）。
func I0[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return gotorch.I0(t) }

// I1 薄壳（root 留守；torch.special.i1 的未缩放形）。
func I1[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return gotorch.I1(t) }

// Sinc 对齐 torch.special.sinc（aten::special_sinc；与 torch.sinc 同核）；root 留守薄壳。
func Sinc[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) { return gotorch.Sinc(t) }

// Logit 对齐 torch.special.logit（aten::special_logit）；root 留守基核薄壳。
func Logit[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Logit(t)
}

// LogSigmoid 薄壳（root 留守；nn.functional.logsigmoid 同核）。
func LogSigmoid[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.LogSigmoid(t)
}

// Gammaln 对齐 torch.special.gammaln（aten::special_gammaln）；root 留守薄壳。
func Gammaln[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Gammaln(t)
}

// MvLgamma 薄壳（root 留守；aten::mvlgamma，torch 顶层算子）。
func MvLgamma[T gotorch.DType](t *gotorch.Tensor[T], p int) (*gotorch.Tensor[T], error) {
	return gotorch.MvLgamma(t, p)
}

// Igamma 薄壳（root 留守；aten::igamma，torch 顶层算子）。
func Igamma[T gotorch.DType](t, x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Igamma(t, x)
}

// Igammac 薄壳（root 留守；aten::igammac，torch 顶层算子）。
func Igammac[T gotorch.DType](t, x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Igammac(t, x)
}

// Xlogy 对齐 torch.special.xlogy（aten::special_xlogy）；root 留守基核薄壳。
func Xlogy[T gotorch.DType](t, y *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Xlogy(t, y)
}

// Xlog1py 对齐 torch.special.xlog1py（aten::special_xlog1py）；root 留守基核薄壳。
func Xlog1py[T gotorch.DType](t, y *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Xlog1py(t, y)
}

// XlogySSelf 对齐 torch.special.xlogy 标量自位（aten::xlogy.Scalar_Self）；root 留守薄壳。
func XlogySSelf[T gotorch.DType](s T, y *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.XlogySSelf(s, y)
}

// XlogySOther 对齐 torch.special.xlogy 标量他位（aten::xlogy.Scalar_Other）；root 留守薄壳。
func XlogySOther[T gotorch.DType](x *gotorch.Tensor[T], s T) (*gotorch.Tensor[T], error) {
	return gotorch.XlogySOther(x, s)
}

// PolygammaN 对齐 torch.special.polygamma（张量 n）；root 留守薄壳（实现
// 依赖根包内部 broadcast 面）。
func PolygammaN[T gotorch.DType](n, t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.PolygammaN(n, t)
}

// PolygammaNFn 薄壳（PolygammaN 的显式函数别名，root 留守）。
func PolygammaNFn[T gotorch.DType](n, t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.PolygammaNFn(n, t)
}

// --- torch.special 命名薄壳（纯重导出；实现即 root 同名同核函数） ---
// 探针裁定（torch 2.12.1）：torch.special 有 psi/modified_bessel_i0/
// modified_bessel_i1，无 modified_bessel_i0e/i1e（后者报 N/A，不落非
// torch 符号）。

// Psi 对齐 torch.special.psi（=digamma 别名）；root Digamma 薄壳。
func Psi[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Digamma(t)
}

// ModifiedBesselI0 对齐 torch.special.modified_bessel_i0（=i0 别名）；
// root I0 薄壳。
func ModifiedBesselI0[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.I0(t)
}

// ModifiedBesselI1 对齐 torch.special.modified_bessel_i1（=i1 别名）；
// root I1 薄壳。
func ModifiedBesselI1[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.I1(t)
}

// Erf 对齐 torch.special.erf；root 留守基核薄壳。
func Erf[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Erf(t)
}

// Erfc 对齐 torch.special.erfc；root 留守基核薄壳。
func Erfc[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Erfc(t)
}

// Exp2 对齐 torch.special.exp2；root 留守基核薄壳。
func Exp2[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Exp2(t)
}

// Expm1 对齐 torch.special.expm1；root 留守基核薄壳。
func Expm1[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Expm1(t)
}

// Log1p 对齐 torch.special.log1p；root 留守基核薄壳。
func Log1p[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Log1p(t)
}

// Round 对齐 torch.special.round；root 留守基核薄壳。
func Round[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Round(t)
}

// Softmax 对齐 torch.special.softmax（dtype= 关键字无 Go 对应，T 即 dtype）。
func Softmax[T gotorch.DType](t *gotorch.Tensor[T], dim int) (*gotorch.Tensor[T], error) {
	return gotorch.Softmax(t, dim)
}

// LogSoftmax 对齐 torch.special.log_softmax（dtype= 同上）。
func LogSoftmax[T gotorch.DType](t *gotorch.Tensor[T], dim int) (*gotorch.Tensor[T], error) {
	return gotorch.LogSoftmax(t, dim)
}

// Logsumexp 对齐 torch.special.logsumexp（dim 取整序列，单元素即单 dim）。
func Logsumexp[T gotorch.DType](t *gotorch.Tensor[T], dims []int, keepdim bool) (*gotorch.Tensor[T], error) {
	return gotorch.LogSumExp(t, dims, keepdim)
}
