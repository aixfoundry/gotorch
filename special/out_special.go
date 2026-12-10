package special

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// out_special.go：torch.special 纯件的 out= 写入形态，逐字迁自 root
// out_nn.go（迁入符号的 Out 段；outInto/gotorch.OutWrite 等前缀化）。
// root 留守符号（digamma/erfinv/gammaln/i0/i1/logit/sinc/psi/xlogy 族）
// 的 Special*Out 跟随基核留 root。

// outInto 是本包统一的 out= 写入（与 root out_reduce.go outInto 同款；
// root 版未导出无法跨包引用，双份需同步）：dst 非 nil 时校验形状一致与
// 连续，拷入数据后返回 dst；nil dst 原样返回 src（惰性分配）。
func outInto[T gotorch.DType](dst, src *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if dst == nil {
		return src, nil
	}
	if !gotorch.ShapeEq(dst.Impl.Sizes, src.Impl.Sizes) {
		return nil, fmt.Errorf("%w: out dst %v vs result %v", gotorch.ErrShapeMismatch, dst.Impl.Sizes, src.Impl.Sizes)
	}
	if !dst.Impl.Contig {
		return nil, fmt.Errorf("%w: out dst must be contiguous, got %v", gotorch.ErrShapeMismatch, dst.Impl.Sizes)
	}
	if len(dst.Impl.Data) < src.Impl.Numel {
		return nil, fmt.Errorf("%w: out dst storage %d < %d", gotorch.ErrShapeMismatch, len(dst.Impl.Data), src.Impl.Numel)
	}
	copy(dst.Impl.Data, src.Impl.Data)
	return dst, nil
}

// SpecialAiryAiOut writes Ai(t) into dst (aten::special_airy_ai.out).
func SpecialAiryAiOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := AiryAi(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialBesselJ0Out writes J0(t) into dst (aten::special_bessel_j0.out).
func SpecialBesselJ0Out[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := BesselJ0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialBesselJ1Out writes J1(t) into dst (aten::special_bessel_j1.out).
func SpecialBesselJ1Out[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := BesselJ1(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialBesselY0Out writes Y0(t) into dst (aten::special_bessel_y0.out).
func SpecialBesselY0Out[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := BesselY0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialBesselY1Out writes Y1(t) into dst (aten::special_bessel_y1.out).
func SpecialBesselY1Out[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := BesselY1(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialChebyshevPolynomialTOut writes T_n(t) into dst
// (aten::special_chebyshev_polynomial_t.out).
func SpecialChebyshevPolynomialTOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := ChebyshevPolynomialT(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialChebyshevPolynomialUOut writes U_n(t) into dst
// (aten::special_chebyshev_polynomial_u.out).
func SpecialChebyshevPolynomialUOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := ChebyshevPolynomialU(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialChebyshevPolynomialVOut writes V_n(t) into dst
// (aten::special_chebyshev_polynomial_v.out).
func SpecialChebyshevPolynomialVOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := ChebyshevPolynomialV(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialChebyshevPolynomialWOut writes W_n(t) into dst
// (aten::special_chebyshev_polynomial_w.out).
func SpecialChebyshevPolynomialWOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := ChebyshevPolynomialW(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialEntrOut writes −x·ln(x) into dst (aten::special_entr.out).
func SpecialEntrOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := Entr(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialErfcxOut writes e^{t²}·erfc(t) into dst (aten::special_erfcx.out).
func SpecialErfcxOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := Erfcx(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialExpitOut writes σ(t) into dst (aten::special_expit.out).
func SpecialExpitOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := Expit(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialGammaincOut writes the regularized lower incomplete gamma P(a,x)
// into dst (aten::special_gammainc.out).
func SpecialGammaincOut[T gotorch.DType](dst *gotorch.Tensor[T], a, x *gotorch.Tensor[T]) error {
	out, err := Gammainc(a, x)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialGammainccOut writes Q(a,x) into dst (aten::special_gammaincc.out).
func SpecialGammainccOut[T gotorch.DType](dst *gotorch.Tensor[T], a, x *gotorch.Tensor[T]) error {
	out, err := Gammaincc(a, x)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialHermitePolynomialHOut writes H_n(t) into dst
// (aten::special_hermite_polynomial_h.out).
func SpecialHermitePolynomialHOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := HermitePolynomialH(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialHermitePolynomialHeOut writes He_n(t) into dst
// (aten::special_hermite_polynomial_he.out).
func SpecialHermitePolynomialHeOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := HermitePolynomialHe(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialI0eOut writes e^{−|t|}·I0(t) into dst (aten::special_i0e.out).
func SpecialI0eOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := I0e(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialI1eOut writes e^{−|t|}·I1(t) into dst (aten::special_i1e.out).
func SpecialI1eOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := I1e(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialLaguerrePolynomialLOut writes L_n(t) into dst
// (aten::special_laguerre_polynomial_l.out).
func SpecialLaguerrePolynomialLOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := LaguerrePolynomialL(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialLegendrePolynomialPOut writes P_n(t) into dst
// (aten::special_legendre_polynomial_p.out).
func SpecialLegendrePolynomialPOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := LegendrePolynomialP(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialLogNdtrOut writes ln Φ(t) into dst (aten::special_log_ndtr.out).
func SpecialLogNdtrOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := LogNdtr(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialModifiedBesselK0Out writes K0(t) into dst
// (aten::special_modified_bessel_k0.out).
func SpecialModifiedBesselK0Out[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := ModifiedBesselK0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialModifiedBesselK1Out writes K1(t) into dst
// (aten::special_modified_bessel_k1.out).
func SpecialModifiedBesselK1Out[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := ModifiedBesselK1(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialMultigammalnOut writes multigammaln(t, p) into dst
// (aten::special_multigammaln.out; p ∈ 1..5).
func SpecialMultigammalnOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], p int) error {
	out, err := MulGamma(p, t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialNdtrOut writes Φ(t) into dst (aten::special_ndtr.out).
func SpecialNdtrOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := Ndtr(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialNdtriOut writes Φ⁻¹(t) into dst (aten::special_ndtri.out).
func SpecialNdtriOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := Ndtri(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialPolygammaOut writes ψ⁽ⁿ⁾(t) into dst (aten::special_polygamma.out;
// torch.special.polygamma allows n ≥ 0 — PolygammaScalar domain).
func SpecialPolygammaOut[T gotorch.DType](dst *gotorch.Tensor[T], n int, t *gotorch.Tensor[T]) error {
	out, err := PolygammaScalar(n, t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialScaledModifiedBesselK0Out writes e^{−|t|}·K0(t) into dst
// (aten::special_scaled_modified_bessel_k0.out — the exponentially scaled
// form, kernel ScaledModifiedBesselK0e).
func SpecialScaledModifiedBesselK0Out[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := ScaledModifiedBesselK0e(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialScaledModifiedBesselK1Out writes e^{−|t|}·K1(t) into dst
// (aten::special_scaled_modified_bessel_k1.out).
func SpecialScaledModifiedBesselK1Out[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := ScaledModifiedBesselK1e(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialShiftedChebyshevPolynomialTOut writes T̃_n(t) into dst
// (aten::special_shifted_chebyshev_polynomial_t.out).
func SpecialShiftedChebyshevPolynomialTOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := ShiftedChebyshevPolynomialT(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialShiftedChebyshevPolynomialUOut writes Ũ_n(t) into dst
// (aten::special_shifted_chebyshev_polynomial_u.out).
func SpecialShiftedChebyshevPolynomialUOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := ShiftedChebyshevPolynomialU(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialShiftedChebyshevPolynomialVOut writes Ṽ_n(t) into dst
// (aten::special_shifted_chebyshev_polynomial_v.out).
func SpecialShiftedChebyshevPolynomialVOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := ShiftedChebyshevPolynomialV(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialShiftedChebyshevPolynomialWOut writes W̃_n(t) into dst
// (aten::special_shifted_chebyshev_polynomial_w.out).
func SpecialShiftedChebyshevPolynomialWOut[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T], n int64) error {
	out, err := ShiftedChebyshevPolynomialW(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialSphericalBesselJ0Out writes j0(t) into dst
// (aten::special_spherical_bessel_j0.out).
func SpecialSphericalBesselJ0Out[T gotorch.DType](dst *gotorch.Tensor[T], t *gotorch.Tensor[T]) error {
	out, err := SphericalBesselJ0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SpecialZetaOut writes ζ(x, q) into dst (aten::special_zeta.out).
func SpecialZetaOut[T gotorch.DType](dst *gotorch.Tensor[T], x, q *gotorch.Tensor[T]) error {
	out, err := Zeta(x, q)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// ---------------------------------------------------------------------------
// special 多项式 x_scalar_out 12 条（标量 x × 张量 n；specialPolyXS 为
// 逐字迁入的共享内核，引用上方 root 同款多项式内核副本）。
// ---------------------------------------------------------------------------

// specialPolyXS is the shared x_scalar kernel: scalar x, tensor degree n
// (elementwise; n<0 → 0 per torch 2.12.1 probe).
func specialPolyXS[T gotorch.DType](x T, n *gotorch.Tensor[int64], k func(int64, float64) float64) (*gotorch.Tensor[T], error) {
	xf := gotorch.AsFloat64(x)
	data := make([]T, n.Impl.Numel)
	for i, nv := range n.Impl.Data {
		if nv < 0 {
			data[i] = gotorch.ZeroTyped[T]()
			continue
		}
		data[i] = gotorch.FromFloat64[T](k(nv, xf))
	}
	return gotorch.TensorFrom(data, n.Impl.Sizes)
}

// SpecialChebyshevPolynomialTXSOut writes T_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_t.x_scalar_out; 探针 x=0.5,
// n=[0,1,2,3] → [1,0.5,-0.5,-1]).
func SpecialChebyshevPolynomialTXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_chebyshev_polynomial_t.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevT)
	})
}

// SpecialChebyshevPolynomialUXSOut writes U_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_u.x_scalar_out).
func SpecialChebyshevPolynomialUXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_chebyshev_polynomial_u.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevU)
	})
}

// SpecialChebyshevPolynomialVXSOut writes V_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_v.x_scalar_out).
func SpecialChebyshevPolynomialVXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_chebyshev_polynomial_v.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevV)
	})
}

// SpecialChebyshevPolynomialWXSOut writes W_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_w.x_scalar_out).
func SpecialChebyshevPolynomialWXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_chebyshev_polynomial_w.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevW)
	})
}

// SpecialHermitePolynomialHXSOut writes H_n(x) for scalar x into dst
// (aten::special_hermite_polynomial_h.x_scalar_out; 探针 x=0.5,
// n=[0,1,2,3] → [1,1,-1,-5]).
func SpecialHermitePolynomialHXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_hermite_polynomial_h.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, hermiteH)
	})
}

// SpecialHermitePolynomialHeXSOut writes He_n(x) for scalar x into dst
// (aten::special_hermite_polynomial_he.x_scalar_out).
func SpecialHermitePolynomialHeXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_hermite_polynomial_he.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, hermiteHe)
	})
}

// SpecialLaguerrePolynomialLXSOut writes L_n(x) for scalar x into dst
// (aten::special_laguerre_polynomial_l.x_scalar_out).
func SpecialLaguerrePolynomialLXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_laguerre_polynomial_l.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, laguerreL)
	})
}

// SpecialLegendrePolynomialPXSOut writes P_n(x) for scalar x into dst
// (aten::special_legendre_polynomial_p.x_scalar_out).
func SpecialLegendrePolynomialPXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_legendre_polynomial_p.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, legendreP)
	})
}

// SpecialShiftedChebyshevPolynomialTXSOut writes T_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_t.x_scalar_out; x=0.5 →
// 定义域中心 0，n=[0..3] → [1,0,-1,0]；shiftV/shiftW 同位 → [1,-1,-1,1]/
// [1,1,-1,-1]).
func SpecialShiftedChebyshevPolynomialTXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_shifted_chebyshev_polynomial_t.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevT(m, shiftedCheb(xv)) })
	})
}

// SpecialShiftedChebyshevPolynomialUXSOut writes U_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_u.x_scalar_out).
func SpecialShiftedChebyshevPolynomialUXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_shifted_chebyshev_polynomial_u.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevU(m, shiftedCheb(xv)) })
	})
}

// SpecialShiftedChebyshevPolynomialVXSOut writes V_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_v.x_scalar_out).
func SpecialShiftedChebyshevPolynomialVXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_shifted_chebyshev_polynomial_v.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevV(m, shiftedCheb(xv)) })
	})
}

// SpecialShiftedChebyshevPolynomialWXSOut writes W_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_w.x_scalar_out).
func SpecialShiftedChebyshevPolynomialWXSOut[T gotorch.DType](dst *gotorch.Tensor[T], x T, n *gotorch.Tensor[int64]) error {
	return gotorch.OutWrite("special_shifted_chebyshev_polynomial_w.x_scalar_out", dst, func() (*gotorch.Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevW(m, shiftedCheb(xv)) })
	})
}
