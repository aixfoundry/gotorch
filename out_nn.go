// out_nn.go：out= 写入变体系统批·第 3 段（清单 out_t3，138 条）。统一签名
// XxxOut(dst, <基础算子参数>) error：调根包既有内核 → dst==nil 直接返回结果、
// 非连续/形状不一致报 ErrShapeMismatch → 拷入 dst。全部为包级函数（豁免双形
// 态，任务约定）。多输出族（polar/slogdet/unbind_copy/split 系）与 nn 模块态
// 转置卷积、缺核的 upsample_bicubic2d/soft_margin_loss 逐条 N/A 跳过（报告）。
package gotorch

import "fmt"

// ---------------------------------------------------------------------------
// 数学/逐元素族
// ---------------------------------------------------------------------------

// PolygammaOut writes ψ⁽ⁿ⁾(t) into dst (aten::polygamma.out).
func PolygammaOut[T DType](dst *Tensor[T], n int, t *Tensor[T]) error {
	out, err := Polygamma(n, t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// PowSOut writes t**scalar into dst (aten::pow.Scalar_out).
func PowSOut[T DType](dst *Tensor[T], t *Tensor[T], exponent T) error {
	out, err := PowS(t, exponent)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// PowTSOut writes t**scalar into dst (aten::pow.Tensor_Scalar_out).
func PowTSOut[T DType](dst *Tensor[T], t *Tensor[T], exponent T) error {
	return PowSOut(dst, t, exponent)
}

// PowTTOut writes t**b into dst (aten::pow.Tensor_Tensor_out).
func PowTTOut[T DType](dst *Tensor[T], t, b *Tensor[T]) error {
	out, err := Pow(t, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// QuantileOut writes the q-th quantile(s) into dst (aten::quantile.out).
func QuantileOut[T DType](dst *Tensor[T], t *Tensor[T], q []float64, dim int) error {
	out, err := Quantile(t, q, dim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// QuantileScalarOut writes the single-q quantile into dst
// (aten::quantile.scalar_out; q as a scalar).
func QuantileScalarOut[T DType](dst *Tensor[T], t *Tensor[T], q float64, dim int) error {
	return QuantileOut(dst, t, []float64{q}, dim)
}

// Rad2DegOut writes radians→degrees into dst (aten::rad2deg.out).
func Rad2DegOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Rad2Deg(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ReciprocalOut writes 1/t into dst (aten::reciprocal.out).
func ReciprocalOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Reciprocal(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RemainderOut writes t mod b into dst (aten::remainder.Tensor_out).
func RemainderOut[T DType](dst *Tensor[T], t, b *Tensor[T]) error {
	out, err := Remainder(t, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RenormOut writes the p-norm rescaled t into dst (aten::renorm.out).
func RenormOut[T DType](dst *Tensor[T], t *Tensor[T], p float64, dim int, maxnorm float64) error {
	out, err := Renorm(t, p, dim, maxnorm)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RoundOut writes half-to-even rounded t into dst (aten::round.out).
func RoundOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Round(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RoundDecimalsOut writes t rounded to decimals places into dst
// (aten::round.decimals_out).
func RoundDecimalsOut[T DType](dst *Tensor[T], t *Tensor[T], decimals int) error {
	out, err := RoundDecimals(t, decimals)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RsqrtOut writes 1/√t into dst (aten::rsqrt.out).
func RsqrtOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Rsqrt(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SgnOut writes ±1/0 sign with NaN propagation into dst (aten::sgn.out).
func SgnOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Sgn(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SigmoidOut writes σ(t) into dst (aten::sigmoid.out).
func SigmoidOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Sigmoid(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SignOut writes the sign into dst (aten::sign.out).
func SignOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Sign(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SignbitOut writes the sign bit into dst (aten::signbit.out; bool dst).
func SignbitOut[T DType](dst *Tensor[bool], t *Tensor[T]) error {
	out, err := Signbit(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SiluOut writes SiLU(t) into dst (aten::silu.out).
func SiluOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := SiLU(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SinOut writes sin(t) into dst (aten::sin.out).
func SinOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Sin(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SincOut writes sin(πt)/(πt) into dst (aten::sinc.out).
func SincOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Sinc(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SinhOut writes sinh(t) into dst (aten::sinh.out).
func SinhOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Sinh(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SlowConv3dOut writes the 3-D convolution into dst (aten::slow_conv3d.out;
// same kernel as Conv3d — the aten slow name maps to it per the alias audit).
func SlowConv3dOut[T DType](dst *Tensor[T], x, w, b *Tensor[T], strides, paddings, dilations []int, groups int) error {
	out, err := Conv3d(x, w, b, strides, paddings, dilations, groups)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SmoothL1LossOut writes the Huber-L1 loss into dst (aten::smooth_l1_loss.out).
func SmoothL1LossOut[T DType](dst *Tensor[T], input, target *Tensor[T], beta float64, reduction Reduction) error {
	out, err := SmoothL1Loss(input, target, beta, reduction)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SoftplusOut writes log(1+eᵗ) into dst (aten::softplus.out).
func SoftplusOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Softplus(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SoftshrinkOut writes the soft-shrinkage into dst (aten::softshrink.out).
func SoftshrinkOut[T DType](dst *Tensor[T], t *Tensor[T], lambd T) error {
	out, err := Softshrink(t, lambd)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialRoundOut writes torch.special.round into dst (aten::special_round.
// out; thin alias of the Round kernel).
func SpecialRoundOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	return RoundOut(dst, t)
}

// ---------------------------------------------------------------------------
// special_* 族（根包无 Special 前缀的既有名逐条映射；psi/digamma 同核）
// ---------------------------------------------------------------------------

// SpecialAiryAiOut writes Ai(t) into dst (aten::special_airy_ai.out).
func SpecialAiryAiOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := AiryAi(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialBesselJ0Out writes J0(t) into dst (aten::special_bessel_j0.out).
func SpecialBesselJ0Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := BesselJ0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialBesselJ1Out writes J1(t) into dst (aten::special_bessel_j1.out).
func SpecialBesselJ1Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := BesselJ1(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialBesselY0Out writes Y0(t) into dst (aten::special_bessel_y0.out).
func SpecialBesselY0Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := BesselY0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialBesselY1Out writes Y1(t) into dst (aten::special_bessel_y1.out).
func SpecialBesselY1Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := BesselY1(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialChebyshevPolynomialTOut writes T_n(t) into dst
// (aten::special_chebyshev_polynomial_t.out).
func SpecialChebyshevPolynomialTOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := ChebyshevPolynomialT(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialChebyshevPolynomialUOut writes U_n(t) into dst
// (aten::special_chebyshev_polynomial_u.out).
func SpecialChebyshevPolynomialUOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := ChebyshevPolynomialU(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialChebyshevPolynomialVOut writes V_n(t) into dst
// (aten::special_chebyshev_polynomial_v.out).
func SpecialChebyshevPolynomialVOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := ChebyshevPolynomialV(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialChebyshevPolynomialWOut writes W_n(t) into dst
// (aten::special_chebyshev_polynomial_w.out).
func SpecialChebyshevPolynomialWOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := ChebyshevPolynomialW(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialDigammaOut writes ψ(t) into dst (aten::special_digamma.out).
func SpecialDigammaOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Digamma(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialEntrOut writes −x·ln(x) into dst (aten::special_entr.out).
func SpecialEntrOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Entr(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialErfOut writes erf(t) into dst (aten::special_erf.out).
func SpecialErfOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Erf(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialErfcOut writes erfc(t) into dst (aten::special_erfc.out).
func SpecialErfcOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Erfc(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialErfcxOut writes e^{t²}·erfc(t) into dst (aten::special_erfcx.out).
func SpecialErfcxOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Erfcx(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialErfinvOut writes erf⁻¹(t) into dst (aten::special_erfinv.out).
func SpecialErfinvOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Erfinv(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialExp2Out writes 2ᵗ into dst (aten::special_exp2.out).
func SpecialExp2Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Exp2(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialExpitOut writes σ(t) into dst (aten::special_expit.out).
func SpecialExpitOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Expit(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialExpm1Out writes eᵗ−1 into dst (aten::special_expm1.out).
func SpecialExpm1Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Expm1(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialGammaincOut writes the regularized lower incomplete gamma P(a,x)
// into dst (aten::special_gammainc.out).
func SpecialGammaincOut[T DType](dst *Tensor[T], a, x *Tensor[T]) error {
	out, err := Gammainc(a, x)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialGammainccOut writes Q(a,x) into dst (aten::special_gammaincc.out).
func SpecialGammainccOut[T DType](dst *Tensor[T], a, x *Tensor[T]) error {
	out, err := Gammaincc(a, x)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialGammalnOut writes lnΓ(t) into dst (aten::special_gammaln.out).
func SpecialGammalnOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Gammaln(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialHermitePolynomialHOut writes H_n(t) into dst
// (aten::special_hermite_polynomial_h.out).
func SpecialHermitePolynomialHOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := HermitePolynomialH(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialHermitePolynomialHeOut writes He_n(t) into dst
// (aten::special_hermite_polynomial_he.out).
func SpecialHermitePolynomialHeOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := HermitePolynomialHe(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialI0Out writes I0(t) into dst (aten::special_i0.out).
func SpecialI0Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := I0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialI0eOut writes e^{−|t|}·I0(t) into dst (aten::special_i0e.out).
func SpecialI0eOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := I0e(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialI1Out writes I1(t) into dst (aten::special_i1.out).
func SpecialI1Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := I1(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialI1eOut writes e^{−|t|}·I1(t) into dst (aten::special_i1e.out).
func SpecialI1eOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := I1e(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialLaguerrePolynomialLOut writes L_n(t) into dst
// (aten::special_laguerre_polynomial_l.out).
func SpecialLaguerrePolynomialLOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := LaguerrePolynomialL(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialLegendrePolynomialPOut writes P_n(t) into dst
// (aten::special_legendre_polynomial_p.out).
func SpecialLegendrePolynomialPOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := LegendrePolynomialP(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialLog1pOut writes ln(1+t) into dst (aten::special_log1p.out).
func SpecialLog1pOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Log1p(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialLogNdtrOut writes ln Φ(t) into dst (aten::special_log_ndtr.out).
func SpecialLogNdtrOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := LogNdtr(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialLogitOut writes logit(t) into dst (aten::special_logit.out).
func SpecialLogitOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Logit(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialLogsumexpOut writes log Σ e^t over dims into dst
// (aten::special_logsumexp.out).
func SpecialLogsumexpOut[T DType](dst *Tensor[T], t *Tensor[T], dims []int, keepDims bool) error {
	out, err := LogSumExp(t, dims, keepDims)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialModifiedBesselI0Out writes I0(t) into dst
// (aten::special_modified_bessel_i0.out; torch alias of special_i0).
func SpecialModifiedBesselI0Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	return SpecialI0Out(dst, t)
}

// SpecialModifiedBesselI1Out writes I1(t) into dst
// (aten::special_modified_bessel_i1.out; torch alias of special_i1).
func SpecialModifiedBesselI1Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	return SpecialI1Out(dst, t)
}

// SpecialModifiedBesselK0Out writes K0(t) into dst
// (aten::special_modified_bessel_k0.out).
func SpecialModifiedBesselK0Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := ModifiedBesselK0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialModifiedBesselK1Out writes K1(t) into dst
// (aten::special_modified_bessel_k1.out).
func SpecialModifiedBesselK1Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := ModifiedBesselK1(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialMultigammalnOut writes multigammaln(t, p) into dst
// (aten::special_multigammaln.out; p ∈ 1..5).
func SpecialMultigammalnOut[T DType](dst *Tensor[T], t *Tensor[T], p int) error {
	out, err := MulGamma(p, t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialNdtrOut writes Φ(t) into dst (aten::special_ndtr.out).
func SpecialNdtrOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Ndtr(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialNdtriOut writes Φ⁻¹(t) into dst (aten::special_ndtri.out).
func SpecialNdtriOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Ndtri(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialPolygammaOut writes ψ⁽ⁿ⁾(t) into dst (aten::special_polygamma.out;
// torch.special.polygamma allows n ≥ 0 — PolygammaScalar domain).
func SpecialPolygammaOut[T DType](dst *Tensor[T], n int, t *Tensor[T]) error {
	out, err := PolygammaScalar(n, t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialPsiOut writes ψ(t) into dst (aten::special_psi.out; torch alias of
// special_digamma — same kernel).
func SpecialPsiOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	return SpecialDigammaOut(dst, t)
}

// SpecialScaledModifiedBesselK0Out writes e^{−|t|}·K0(t) into dst
// (aten::special_scaled_modified_bessel_k0.out — the exponentially scaled
// form, kernel ScaledModifiedBesselK0e).
func SpecialScaledModifiedBesselK0Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := ScaledModifiedBesselK0e(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialScaledModifiedBesselK1Out writes e^{−|t|}·K1(t) into dst
// (aten::special_scaled_modified_bessel_k1.out).
func SpecialScaledModifiedBesselK1Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := ScaledModifiedBesselK1e(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialShiftedChebyshevPolynomialTOut writes T̃_n(t) into dst
// (aten::special_shifted_chebyshev_polynomial_t.out).
func SpecialShiftedChebyshevPolynomialTOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := ShiftedChebyshevPolynomialT(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialShiftedChebyshevPolynomialUOut writes Ũ_n(t) into dst
// (aten::special_shifted_chebyshev_polynomial_u.out).
func SpecialShiftedChebyshevPolynomialUOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := ShiftedChebyshevPolynomialU(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialShiftedChebyshevPolynomialVOut writes Ṽ_n(t) into dst
// (aten::special_shifted_chebyshev_polynomial_v.out).
func SpecialShiftedChebyshevPolynomialVOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := ShiftedChebyshevPolynomialV(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialShiftedChebyshevPolynomialWOut writes W̃_n(t) into dst
// (aten::special_shifted_chebyshev_polynomial_w.out).
func SpecialShiftedChebyshevPolynomialWOut[T DType](dst *Tensor[T], t *Tensor[T], n int64) error {
	out, err := ShiftedChebyshevPolynomialW(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialSincOut writes sin(πt)/(πt) into dst (aten::special_sinc.out; thin
// alias of the Sinc kernel — torch.special.sinc == torch.sinc).
func SpecialSincOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	return SincOut(dst, t)
}

// SpecialSphericalBesselJ0Out writes j0(t) into dst
// (aten::special_spherical_bessel_j0.out).
func SpecialSphericalBesselJ0Out[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := SphericalBesselJ0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// Xlog1pySSelfOut writes s·ln(1+y) into dst (aten::special_xlog1py.
// self_scalar_out; the scalar kernel is the Xlog1py core with a 0-dim
// wrapper — same-kernel alias rule).
func Xlog1pySSelfOut[T DType](dst *Tensor[T], s T, y *Tensor[T]) error {
	out, err := Xlog1py(scalarTensor(s), y)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// Xlog1pySOtherOut writes x·ln(1+s) into dst (aten::special_xlog1py.
// other_scalar_out).
func Xlog1pySOtherOut[T DType](dst *Tensor[T], x *Tensor[T], s T) error {
	out, err := Xlog1py(x, scalarTensor(s))
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// Xlog1pyOut writes x·ln(1+y) into dst (aten::special_xlog1py.out).
func Xlog1pyOut[T DType](dst *Tensor[T], x, y *Tensor[T]) error {
	out, err := Xlog1py(x, y)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// XlogySSelfOut writes s·ln(y) into dst (aten::special_xlogy.self_scalar_out).
func XlogySSelfOut[T DType](dst *Tensor[T], s T, y *Tensor[T]) error {
	out, err := XlogySSelf(s, y)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// XlogySOtherOut writes x·ln(s) into dst (aten::special_xlogy.other_scalar_out).
func XlogySOtherOut[T DType](dst *Tensor[T], x *Tensor[T], s T) error {
	out, err := XlogySOther(x, s)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialZetaOut writes ζ(x, q) into dst (aten::special_zeta.out).
func SpecialZetaOut[T DType](dst *Tensor[T], x, q *Tensor[T]) error {
	out, err := Zeta(x, q)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ---------------------------------------------------------------------------
// 随机/创建族
// ---------------------------------------------------------------------------

// RandOut writes U[0,1) samples into dst (aten::rand.out; shape from dst —
// dst must be non-nil here, unlike other Out forms, torch rand.out semantics).
func RandOut[T Float](dst *Tensor[T]) error {
	if dst == nil {
		return fmt.Errorf("%w: rand.out dst must be non-nil", ErrShapeMismatch)
	}
	out, err := Rand[T](dst.Shape()...)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RandintLowOut writes [0, high) samples into dst (aten::randint.low_out).
func RandintLowOut(dst *Tensor[int64], high int64) error {
	if dst == nil {
		return fmt.Errorf("%w: randint.low_out dst must be non-nil", ErrShapeMismatch)
	}
	out, err := RandintLow(high, dst.Shape()...)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RandintOut writes [low, high) samples into dst (aten::randint.out).
func RandintOut(dst *Tensor[int64], low, high int64) error {
	if dst == nil {
		return fmt.Errorf("%w: randint.out dst must be non-nil", ErrShapeMismatch)
	}
	out, err := Randint(low, high, dst.Shape()...)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RandnOut writes N(0,1) samples into dst (aten::randn.out).
func RandnOut[T Float](dst *Tensor[T]) error {
	if dst == nil {
		return fmt.Errorf("%w: randn.out dst must be non-nil", ErrShapeMismatch)
	}
	out, err := Randn[T](dst.Shape()...)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RandPermOut writes a permutation of 0..n-1 into dst (aten::randperm.out;
// dst must hold n elements, shape is forced to [n]).
func RandPermOut(dst *Tensor[int64], n int) error {
	out, err := RandPerm(n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RangeOut writes start..end inclusive by step into dst (aten::range.out).
func RangeOut[T DType](dst *Tensor[T], start, end, step T) error {
	out, err := Range(start, end, step)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RangeOutInplace is aten::range.out_ — the resize form of range.out. With
// an exactly-shaped dst it is the same write (resize is a no-op).
func RangeOutInplace[T DType](dst *Tensor[T], start, end, step T) error {
	return RangeOut(dst, start, end, step)
}

// ZerosOut writes zeros over dst (aten::zeros.out; shape from dst).
func ZerosOut[T DType](dst *Tensor[T]) error {
	if dst == nil {
		return fmt.Errorf("%w: zeros.out dst must be non-nil", ErrShapeMismatch)
	}
	out, err := Zeros[T](dst.Shape()...)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ---------------------------------------------------------------------------
// scatter/index/归约族
// ---------------------------------------------------------------------------

// ScatterSrcOut writes x with src scattered at index into dst
// (aten::scatter.src_out).
func ScatterSrcOut[T DType](dst, x *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) error {
	out, err := Scatter(x, dim, index, src)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ScatterValueOut writes x with a scalar scattered at index into dst
// (aten::scatter.value_out).
func ScatterValueOut[T DType](dst, x *Tensor[T], dim int, index *Tensor[int64], value T) error {
	out, err := ScatterValue(x, dim, index, value)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ScatterValueReduceOut writes x with a scalar scattered and folded into dst
// (aten::scatter.value_reduce_out).
func ScatterValueReduceOut[T DType](dst, x *Tensor[T], dim int, index *Tensor[int64], value T, reduce string) error {
	out, err := ScatterValueReduce(x, dim, index, value, reduce)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ScatterAddOut writes x with src added at index into dst (aten::scatter_add.out).
func ScatterAddOut[T DType](dst, x *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) error {
	out, err := ScatterAdd(x, dim, index, src)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SearchSortedOut writes insertion positions into dst
// (aten::searchsorted.Tensor_out; int64 dst).
func SearchSortedOut[T DType](dst *Tensor[int64], sortedSequence, values *Tensor[T], right bool, sorter *Tensor[int64]) error {
	out, err := SearchSorted(sortedSequence, values, right, sorter)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SqrtOut writes √t into dst (aten::sqrt.out).
func SqrtOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Sqrt(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SquareOut writes t² into dst (aten::square.out).
func SquareOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Square(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// StdOut writes the standard deviation over dims into dst (aten::std.out).
func StdOut[T DType](dst *Tensor[T], t *Tensor[T], dims []int, unbiased bool) error {
	out, err := Std(t, dims, unbiased)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TakeOut writes the selected elements into dst (aten::take.out).
func TakeOut[T DType](dst, x *Tensor[T], index *Tensor[int64]) error {
	out, err := Take(x, index)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TakeAlongDimOut writes the dim-gathered values into dst
// (aten::take_along_dim.out).
func TakeAlongDimOut[T DType](dst, x *Tensor[T], index *Tensor[int64], dim int) error {
	out, err := TakeAlongDim(x, index, dim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// VarOut writes the variance over dims into dst (aten::var.out).
func VarOut[T DType](dst *Tensor[T], t *Tensor[T], dims []int, unbiased bool) error {
	out, err := Var(t, dims, unbiased)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// VarCorrectionOut writes the correction-adjusted variance into dst
// (aten::var.correction_out; unbiased bool ⇔ correction 1/0 mapping of the
// shared Var kernel).
func VarCorrectionOut[T DType](dst *Tensor[T], t *Tensor[T], dims []int, unbiased bool) error {
	return VarOut(dst, t, dims, unbiased)
}

// VdotOut writes the conjugate dot product into dst (aten::vdot.out).
func VdotOut[T DType](dst *Tensor[T], a, b *Tensor[T]) error {
	out, err := Vdot(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// StackOut writes the stacked tensors into dst (aten::stack.out).
func StackOut[T DType](dst *Tensor[T], tensors []*Tensor[T], dim int) error {
	out, err := Stack(tensors, dim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// VStackOut writes the row-stacked tensors into dst (aten::vstack.out).
func VStackOut[T DType](dst *Tensor[T], tensors []*Tensor[T]) error {
	out, err := VStack(tensors)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// RowStackOut writes the row-stacked tensors into dst (aten::row_stack.out).
func RowStackOut[T DType](dst *Tensor[T], tensors []*Tensor[T]) error {
	out, err := RowStack(tensors)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TensordotOut writes the contracted product into dst (aten::tensordot.out).
func TensordotOut[T DType](dst *Tensor[T], a, b *Tensor[T], dimsA, dimsB []int) error {
	out, err := Tensordot(a, b, dimsA, dimsB)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ---------------------------------------------------------------------------
// nn 族（conv/pool/pad/upsample/激活）
// ---------------------------------------------------------------------------

// ThnnConv2dOut writes the 2-D convolution into dst (aten::thnn_conv2d.out;
// same kernel as Conv2d per the alias audit).
func ThnnConv2dOut[T DType](dst *Tensor[T], x, w, b *Tensor[T], strides, paddings, dilations []int, groups int) error {
	out, err := Conv2d(x, w, b, strides, paddings, dilations, groups)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ReflectionPad1dOut writes the reflected padding into dst
// (aten::reflection_pad1d.out).
func ReflectionPad1dOut[T DType](dst *Tensor[T], x *Tensor[T], left, right int) error {
	out, err := ReflectionPad1d(x, left, right)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ReflectionPad2dOut writes the reflected padding into dst
// (aten::reflection_pad2d.out).
func ReflectionPad2dOut[T DType](dst *Tensor[T], x *Tensor[T], padding []int) error {
	out, err := ReflectionPad2d(x, padding)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ReflectionPad3dOut writes the reflected 3-D padding into dst
// (aten::reflection_pad3d.out; the F.pad reflect kernel covers rank 5).
func ReflectionPad3dOut[T DType](dst *Tensor[T], x *Tensor[T], padding []int) error {
	if len(padding) != 6 {
		return fmt.Errorf("%w: reflection_pad3d padding %v must be 6 values", ErrShapeMismatch, padding)
	}
	out, err := FPad(x, padding, "reflect", fromFloat64[T](0))
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ReplicationPad1dOut writes the replicated padding into dst
// (aten::replication_pad1d.out).
func ReplicationPad1dOut[T DType](dst *Tensor[T], x *Tensor[T], left, right int) error {
	out, err := ReplicationPad1d(x, left, right)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ReplicationPad2dOut writes the replicated padding into dst
// (aten::replication_pad2d.out).
func ReplicationPad2dOut[T DType](dst *Tensor[T], x *Tensor[T], padding []int) error {
	out, err := ReplicationPad2d(x, padding)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ReplicationPad3dOut writes the replicated 3-D padding into dst
// (aten::replication_pad3d.out).
func ReplicationPad3dOut[T DType](dst *Tensor[T], x *Tensor[T], padding []int) error {
	out, err := ReplicationPad3d(x, padding)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TruncOut writes the integer part into dst (aten::trunc.out).
func TruncOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Trunc(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// UpsampleBilinear2dOut writes the bilinear resize into dst
// (aten::upsample_bilinear2d.out).
func UpsampleBilinear2dOut[T DType](dst *Tensor[T], x *Tensor[T], oH, oW int, alignCorners bool) error {
	out, err := UpsampleBilinear2d(x, oH, oW, alignCorners)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// UpsampleLinear1dOut writes the linear resize into dst
// (aten::upsample_linear1d.out).
func UpsampleLinear1dOut[T DType](dst *Tensor[T], x *Tensor[T], oL int, alignCorners bool) error {
	out, err := UpsampleLinear1d(x, oL, alignCorners)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// UpsampleNearest1dOut writes the nearest 1-D resize into dst
// (aten::upsample_nearest1d.out).
func UpsampleNearest1dOut[T DType](dst *Tensor[T], x *Tensor[T], oL int) error {
	out, err := UpsampleNearest1d(x, oL)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// UpsampleNearest2dOut writes the nearest 2-D resize into dst
// (aten::upsample_nearest2d.out).
func UpsampleNearest2dOut[T DType](dst *Tensor[T], x *Tensor[T], oH, oW int) error {
	out, err := UpsampleNearest2d(x, oH, oW)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// UpsampleNearest3dOut writes the nearest 3-D resize into dst
// (aten::upsample_nearest3d.out).
func UpsampleNearest3dOut[T DType](dst *Tensor[T], x *Tensor[T], oD, oH, oW int) error {
	out, err := UpsampleNearest3d(x, oD, oH, oW)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// UpsampleTrilinear3dOut writes the trilinear resize into dst
// (aten::upsample_trilinear3d.out).
func UpsampleTrilinear3dOut[T DType](dst *Tensor[T], x *Tensor[T], oD, oH, oW int, alignCorners bool) error {
	out, err := UpsampleTrilinear(x, oD, oH, oW, alignCorners)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TanOut writes tan(t) into dst (aten::tan.out).
func TanOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Tan(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TanhOut writes tanh(t) into dst (aten::tanh.out).
func TanhOut[T DType](dst *Tensor[T], t *Tensor[T]) error {
	out, err := Tanh(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ThresholdOut writes the threshold activation into dst (aten::threshold.out).
func ThresholdOut[T DType](dst *Tensor[T], t *Tensor[T], threshold, value T) error {
	out, err := Threshold(t, threshold, value)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TrilOut writes the lower-triangular mask into dst (aten::tril.out).
func TrilOut[T DType](dst *Tensor[T], t *Tensor[T], diagonal int) error {
	out, err := Tril(t, diagonal)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TriuOut writes the upper-triangular mask into dst (aten::triu.out).
func TriuOut[T DType](dst *Tensor[T], t *Tensor[T], diagonal int) error {
	out, err := Triu(t, diagonal)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// WhereOut writes the selected elements into dst (aten::where.self_out).
func WhereOut[T DType](dst *Tensor[T], cond *Tensor[bool], x, y *Tensor[T]) error {
	out, err := Where(cond, x, y)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- xlogy out= 族（XlogyOut(dst, x, y) 等写入 dst；探针 torch.xlogy(x, y,
// out=dst) 写入并返回 dst）---

// XlogyOut writes x·ln(y) into dst (aten::xlogy.OutTensor; out= 约定：
// copyInto 语义，dst 存储须容得下广播结果).
func XlogyOut[T DType](dst, x, y *Tensor[T]) (*Tensor[T], error) {
	out, err := x.Xlogy(y)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}

// XlogyOut is the method form of XlogyOut (dst 收报者).
func (t *Tensor[T]) XlogyOut(x, y *Tensor[T]) (*Tensor[T], error) { return XlogyOut(t, x, y) }

// XlogyOutSelf writes s·ln(y) into dst (aten::xlogy.OutScalar_Self).
func XlogyOutSelf[T DType](dst *Tensor[T], s T, y *Tensor[T]) (*Tensor[T], error) {
	out, err := XlogySSelf(s, y)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}

// XlogyOutOther writes x·ln(s) into dst (aten::xlogy.OutScalar_Other).
func XlogyOutOther[T DType](dst, x *Tensor[T], s T) (*Tensor[T], error) {
	out, err := XlogySOther(x, s)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}

func writeParts[T DType](name string, dsts, parts []*Tensor[T]) error {
	if len(dsts) != len(parts) {
		return fmt.Errorf("%w: %s expected %d out tensors, got %d", ErrShapeMismatch, name, len(parts), len(dsts))
	}
	for i := range parts {
		if _, err := outInto(dsts[i], parts[i].Clone()); err != nil {
			return err
		}
	}
	return nil
}

// --- 融合 / scatter / 结构件 ---

// AddReluOut writes relu(t+b) into dst (aten::_add_relu.out; alpha 默认 1).
func AddReluOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("_add_relu.out", dst, func() (*Tensor[T], error) { return AddRelu(t, b) })
}

// ScatterReduceOut folds src into t at index positions along dim into dst
// (aten::scatter_reduce.two_out; 探针 zeros(2,2)、idx [[0,0],[1,0]]、
// src [[1,2],[3,4]]、sum、include_self → [[1,6],[3,0]]).
func ScatterReduceOut[T DType](dst *Tensor[T], t *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) error {
	return outWrite("scatter_reduce.two_out", dst, func() (*Tensor[T], error) {
		return ScatterReduce(t, dim, index, src, reduce, includeSelf)
	})
}

// NonzeroStaticOut writes the first `size` nonzero coordinates ([size,rank]
// int64, 尾行 −1) into dst (aten::nonzero_static.out; fill 默认 −1，显式
// fill 走基核 NonzeroStaticFill).
func NonzeroStaticOut[T DType](dst *Tensor[int64], t *Tensor[T], size int) error {
	return outWrite("nonzero_static.out", dst, func() (*Tensor[int64], error) {
		return NonzeroStatic(t, size)
	})
}

// RReluWithNoiseOut writes the RReLU sample into dst (aten::
// rrelu_with_noise.out; noise 语义沿基核：train 态写入 slopes，eval 态不动).
func RReluWithNoiseOut[T DType](dst, t *Tensor[T], lower, upper float64, train bool, noise *Tensor[T]) error {
	return outWrite("rrelu_with_noise.out", dst, func() (*Tensor[T], error) {
		return RReluWithNoise(t, lower, upper, train, noise)
	})
}

// --- 直方图（双 dst：hist + bin_edges） ---

// HistogramBinsCtsOut writes the (hist, bin_edges) pair for evenly spaced
// bins over [lo,hi] into dstHist/dstEdges (aten::histogram.bin_ct_out;
// 探针 [0.5,0.7,1.2,5.5,3.3] bins=3 range=(0,6) → hist [3,1,1]、edges
// [0,2,4,6]).
func HistogramBinsCtsOut[T DType](dstHist, dstEdges *Tensor[float64], t *Tensor[T], bins int, lo, hi float64) error {
	h, e, err := HistogramBins(t, bins, lo, hi)
	if err != nil {
		return err
	}
	if _, err := outInto(dstHist, h); err != nil {
		return err
	}
	_, err = outInto(dstEdges, e)
	return err
}

// HistogramBinsTensorOut writes the (hist, bin_edges) pair for explicit
// tensor edges into dstHist/dstEdges (aten::histogram.bins_tensor_out;
// 探针 [0.5,1.5,2.5] edges [0,1,3] → hist [1,2]).
func HistogramBinsTensorOut[T DType](dstHist, dstEdges *Tensor[float64], t *Tensor[T], bins *Tensor[float64]) error {
	h, e, err := HistogramBinsTensor(t, bins)
	if err != nil {
		return err
	}
	if _, err := outInto(dstHist, h); err != nil {
		return err
	}
	_, err = outInto(dstEdges, e)
	return err
}

// --- linalg ---

// OrmqrOut writes the Householder product Q·other (or its transpose/side
// variants) into dst (aten::ormqr.out).
func OrmqrOut[T DType](dst, input, tau, other *Tensor[T], left, transpose bool) error {
	return outWrite("ormqr.out", dst, func() (*Tensor[T], error) {
		return Ormqr(input, tau, other, left, transpose)
	})
}

// ldlFactorExImpl computes the packed LDLᵀ factor with info semantics
// (aten::linalg_ldl_factor_ex, check_errors=False 姿态：零主元 → info=k+1
// 而非报错——torch 2.12.1 探针零矩阵 → info=1)。不定矩阵仍报错：本仓库内
// 核无 Bunch–Kaufman 2×2 块编码（torch 探针 piv=[-2,-2] 无法表示），沿
// LdlFactor 的显式错误约定（报告注明分歧）。
func ldlFactorExImpl[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	const op = "ldl_factor_ex"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, nil, err
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	all := make([]float64, 0, batch*n*n)
	pivs := make([]int64, 0, batch*n)
	infos := make([]int64, batch)
	for b := range batch {
		m := matToF64(t, bases[b], n, n)
		if ldlIsIndefinite(m, n) {
			return nil, nil, nil, fmt.Errorf("%w: ldl_factor_ex: indefinite matrix (Bunch–Kaufman 2x2 pivoting unsupported)", ErrShapeMismatch)
		}
		ld, info := ldlKernel(m, n)
		infos[b] = int64(info)
		all = append(all, ld...)
		for k := range n {
			pivs = append(pivs, int64(k+1))
		}
	}
	out, err := f64ToMat[T](all, shape, n, n)
	if err != nil {
		return nil, nil, nil, err
	}
	pivT, err := tensorFrom(pivs, []int{len(pivs)})
	if err != nil {
		return nil, nil, nil, err
	}
	infoT, err := tensorFrom(infos, shape)
	if err != nil {
		return nil, nil, nil, err
	}
	return out, pivT, infoT, nil
}

// LdlFactorExOut writes the (LD, pivots, info) triple into the three dsts
// (aten::linalg_ldl_factor_ex.out; piv/info int64，info 语义见
// ldlFactorExImpl；探针 [[4,1],[1,3]] → LD [[4,0],[0.25,2.75]]、piv [1,2]、
// info 0).
func LdlFactorExOut[T DType](dstLD *Tensor[T], dstPiv, dstInfo *Tensor[int64], t *Tensor[T]) error {
	ld, piv, info, err := ldlFactorExImpl(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dstLD, ld); err != nil {
		return err
	}
	if _, err := outInto(dstPiv, piv); err != nil {
		return err
	}
	_, err = outInto(dstInfo, info)
	return err
}

// --- logspace 混合边界（repo 无 Scalar_Tensor/Tensor_Scalar 基核，Out 直
// 调 logspaceTensor 内核 + scalar0Of 校验——linspace 同族先例） ---

// LogspaceSTOut writes base^[start..end(0-D tensor)] into dst
// (aten::logspace.Scalar_Tensor_out; 探针 logspace(0, tensor(2), 3) =
// [1,10,100]).
func LogspaceSTOut[T Float](dst *Tensor[T], start float64, end *Tensor[T], steps int, base float64) error {
	e, err := scalar0Of(end, "logspace", "end")
	if err != nil {
		return err
	}
	out, err := logspaceTensor[T](start, e, steps, base)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogspaceTSOut writes base^[start(0-D tensor)..end] into dst
// (aten::logspace.Tensor_Scalar_out).
func LogspaceTSOut[T Float](dst *Tensor[T], start *Tensor[T], end float64, steps int, base float64) error {
	s, err := scalar0Of(start, "logspace", "start")
	if err != nil {
		return err
	}
	out, err := logspaceTensor[T](s, end, steps, base)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- special 多项式 x_scalar_out 12 条（标量 x × 张量 n；n_scalar_out 12
// 条映射到既有 SpecialXxxOut，见文件头）。torch 探针：n 逐元素取值、负 n →
// 0（无递推分支）、输出形状 = n 形状、x 标量广播。 ---

// specialPolyXS is the shared x_scalar kernel: scalar x, tensor degree n
// (elementwise; n<0 → 0 per torch 2.12.1 probe).
func specialPolyXS[T DType](x T, n *Tensor[int64], k func(int64, float64) float64) (*Tensor[T], error) {
	xf := asFloat64(x)
	data := make([]T, n.impl.numel)
	for i, nv := range n.impl.data {
		if nv < 0 {
			data[i] = zeroTyped[T]()
			continue
		}
		data[i] = fromFloat64[T](k(nv, xf))
	}
	return tensorFrom(data, n.impl.sizes)
}

// SpecialChebyshevPolynomialTXSOut writes T_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_t.x_scalar_out; 探针 x=0.5,
// n=[0,1,2,3] → [1,0.5,-0.5,-1]).
func SpecialChebyshevPolynomialTXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_chebyshev_polynomial_t.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevT)
	})
}

// SpecialChebyshevPolynomialUXSOut writes U_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_u.x_scalar_out).
func SpecialChebyshevPolynomialUXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_chebyshev_polynomial_u.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevU)
	})
}

// SpecialChebyshevPolynomialVXSOut writes V_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_v.x_scalar_out).
func SpecialChebyshevPolynomialVXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_chebyshev_polynomial_v.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevV)
	})
}

// SpecialChebyshevPolynomialWXSOut writes W_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_w.x_scalar_out).
func SpecialChebyshevPolynomialWXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_chebyshev_polynomial_w.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevW)
	})
}

// SpecialHermitePolynomialHXSOut writes H_n(x) for scalar x into dst
// (aten::special_hermite_polynomial_h.x_scalar_out; 探针 x=0.5,
// n=[0,1,2,3] → [1,1,-1,-5]).
func SpecialHermitePolynomialHXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_hermite_polynomial_h.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, hermiteH)
	})
}

// SpecialHermitePolynomialHeXSOut writes He_n(x) for scalar x into dst
// (aten::special_hermite_polynomial_he.x_scalar_out).
func SpecialHermitePolynomialHeXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_hermite_polynomial_he.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, hermiteHe)
	})
}

// SpecialLaguerrePolynomialLXSOut writes L_n(x) for scalar x into dst
// (aten::special_laguerre_polynomial_l.x_scalar_out).
func SpecialLaguerrePolynomialLXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_laguerre_polynomial_l.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, laguerreL)
	})
}

// SpecialLegendrePolynomialPXSOut writes P_n(x) for scalar x into dst
// (aten::special_legendre_polynomial_p.x_scalar_out).
func SpecialLegendrePolynomialPXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_legendre_polynomial_p.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, legendreP)
	})
}

// SpecialShiftedChebyshevPolynomialTXSOut writes T_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_t.x_scalar_out; x=0.5 →
// 定义域中心 0，n=[0..3] → [1,0,-1,0]；shiftV/shiftW 同位 → [1,-1,-1,1]/
// [1,1,-1,-1]).
func SpecialShiftedChebyshevPolynomialTXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_shifted_chebyshev_polynomial_t.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevT(m, shiftedCheb(xv)) })
	})
}

// SpecialShiftedChebyshevPolynomialUXSOut writes U_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_u.x_scalar_out).
func SpecialShiftedChebyshevPolynomialUXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_shifted_chebyshev_polynomial_u.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevU(m, shiftedCheb(xv)) })
	})
}

// SpecialShiftedChebyshevPolynomialVXSOut writes V_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_v.x_scalar_out).
func SpecialShiftedChebyshevPolynomialVXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_shifted_chebyshev_polynomial_v.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevV(m, shiftedCheb(xv)) })
	})
}

// SpecialShiftedChebyshevPolynomialWXSOut writes W_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_w.x_scalar_out).
func SpecialShiftedChebyshevPolynomialWXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_shifted_chebyshev_polynomial_w.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevW(m, shiftedCheb(xv)) })
	})
}

// --- list 输出件（split/unbind 的 copy_out 形态；签名裁量：dst 列表首参，
// 长度须与分块数一致——torch 探针钉） ---

// SplitCopyTensorOut writes the split_size chunks of t along dim into the
// dst list (aten::split_copy.Tensor_out; 探针 arange6 split_size=2 dim=0 →
// 两段 [0,1,2]/[3,4,5]).
func SplitCopyTensorOut[T DType](dsts []*Tensor[T], t *Tensor[T], splitSize, dim int) error {
	parts, err := SplitTensor(t, splitSize, dim)
	if err != nil {
		return err
	}
	return writeParts("split_copy.Tensor_out", dsts, parts)
}

// SplitWithSizesCopyOut writes the per-size chunks of t along dim into the
// dst list (aten::split_with_sizes_copy.out).
func SplitWithSizesCopyOut[T DType](dsts []*Tensor[T], t *Tensor[T], sizes []int, dim int) error {
	parts, err := SplitWithSizes(t, sizes, dim)
	if err != nil {
		return err
	}
	return writeParts("split_with_sizes_copy.out", dsts, parts)
}

// UnbindCopyIntOut writes the dim-unbound slices of t into the dst list
// (aten::unbind_copy.int_out; 段数 = sizes[dim]).
func UnbindCopyIntOut[T DType](dsts []*Tensor[T], t *Tensor[T], dim int) error {
	parts, err := Unbind(t, dim)
	if err != nil {
		return err
	}
	return writeParts("unbind_copy.int_out", dsts, parts)
}

// --- upsample 残尾（基核已有的 AA/area/nearest-exact 补 Out 薄壳；bicubic
// AA 前向与 lanczos AA 基核缺 → N/A，见文件头） ---

// UpsampleBilinear2dAAOut writes the antialiased bilinear resize into dst
// (aten::_upsample_bilinear2d_aa.out).
func UpsampleBilinear2dAAOut[T DType](dst, x *Tensor[T], oH, oW int, alignCorners bool) error {
	return outWrite("_upsample_bilinear2d_aa.out", dst, func() (*Tensor[T], error) {
		return UpsampleBilinear2dAA(x, oH, oW, alignCorners)
	})
}

// UpsampleInterArea2dOut writes the area resize into dst
// (aten::_upsample_inter_area2d.out).
func UpsampleInterArea2dOut[T DType](dst, x *Tensor[T], oH, oW int) error {
	return outWrite("_upsample_inter_area2d.out", dst, func() (*Tensor[T], error) {
		return UpsampleInterArea2d(x, oH, oW)
	})
}

// UpsampleNearestExact1dOut writes the nearest-exact 1-D resize into dst
// (aten::_upsample_nearest_exact1d.out; 探针 arange4 → 6:
// [0,1,1,2,3,3]).
func UpsampleNearestExact1dOut[T DType](dst, x *Tensor[T], oL int) error {
	return outWrite("_upsample_nearest_exact1d.out", dst, func() (*Tensor[T], error) {
		return UpsampleNearestExact1d(x, oL)
	})
}

// UpsampleNearestExact2dOut writes the nearest-exact 2-D resize into dst
// (aten::_upsample_nearest_exact2d.out).
func UpsampleNearestExact2dOut[T DType](dst, x *Tensor[T], oH, oW int) error {
	return outWrite("_upsample_nearest_exact2d.out", dst, func() (*Tensor[T], error) {
		return UpsampleNearestExact2d(x, oH, oW)
	})
}

// UpsampleNearestExact3dOut writes the nearest-exact 3-D resize into dst
// (aten::_upsample_nearest_exact3d.out).
func UpsampleNearestExact3dOut[T DType](dst, x *Tensor[T], oD, oH, oW int) error {
	return outWrite("_upsample_nearest_exact3d.out", dst, func() (*Tensor[T], error) {
		return UpsampleNearestExact3d(x, oD, oH, oW)
	})
}
