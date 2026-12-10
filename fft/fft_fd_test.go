package fft

import (
	"fmt"
	gotorch "github.com/aixfoundry/gotorch"
	"math"
	"math/cmplx"
	"testing"
)

// fft_fd_test.go：FFT 族可微性 FD 验证（f64，中心差分）。
// real 叶 → complex 输出的梯度经 RealSink 直写叶子 .grad（一次 Backward）；
// 数值梯度用复收缩 loss（Σ seed·f(x) 的实部——复解析）中心差分直接计算，
// 与解析梯度逐元素比对。complex 叶（IFFT/Irfft 输入）同理（Wirtinger 伴随）。

// TestFftFD: 实叶 FFT + 复叶 IFFT 的全元素 FD。
func TestFftFD(t *testing.T) {
	seed8 := fftT(t, cpxPin{
		{0.7, -0.3}, {1.2, 0.5}, {-0.6, 1.1}, {0.2, -0.8},
		{1.4, 0.1}, {-0.9, 0.6}, {0.3, -0.4}, {0.8, 0.9},
	}, 8)
	x, err := gotorch.New([]float64{0.31, -0.77, 1.2, 0.05, -1.6, 0.9, 0.4, -0.2}, 8)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	f, err := Fft[float64, complex128](x, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Backward(seed8); err != nil {
		t.Fatal(err)
	}
	checkReal(t, "Fft FD analytic set", x.Grad(), x.Grad().Data(), 0) // 形状哨兵
	fdCheckRealLeaf(t, "Fft(real 8)", x, func() float64 {
		fp, _ := Fft[float64, complex128](x, -1, "")
		return cplxContraction(fp, seed8)
	})
}

// TestRfftFD: rfft（实叶 → one-sided 复谱）FD 全元素。
func TestRfftFD(t *testing.T) {
	seed5 := fftT(t, cpxPin{
		{0.5, -0.2}, {1.0, -0.4}, {1.5, -0.6}, {2.0, -0.8}, {2.5, -1.0},
	}, 5)
	x, err := gotorch.New([]float64{0.4, -1.1, 0.7, 2.3, -0.5, 0.15, -0.9, 1.3}, 8)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	r, err := Rfft[float64, complex128](x, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := r.Backward(seed5); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "Rfft(real 8)", x, func() float64 {
		rp, _ := Rfft[float64, complex128](x, -1, "")
		return cplxContraction(rp, seed5)
	})
}

// TestIrfftFD: irfft（复叶 → 实输出）FD 全元素（Wirtinger 实部）。
func TestIrfftFD(t *testing.T) {
	z, err := gotorch.New([]complex128{
		complex(1.1, -0.5), complex(0.4, 0.8), complex(-0.7, 0.3),
		complex(0.9, -1.2), complex(0.2, 0.6),
	}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := z.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	gir := realT(t, []float64{0.3, -0.7, 1.1, -0.4, 0.9, -1.3, 0.5, -0.2}, 8)
	ir, err := Irfft[complex128, float64](z, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := ir.Backward(gir); err != nil {
		t.Fatal(err)
	}
	fdCheckCpxLeaf(t, "Irfft(cplx 5)", z, func() float64 {
		irp, _ := Irfft[complex128, float64](z, -1, "")
		return realDot(irp, gir)
	})
}

// TestIfftFD: 复叶 IFFT 的全元素 FD。
func TestIfftFD(t *testing.T) {
	z, err := gotorch.New([]complex128{
		complex(-0.6, 0.8), complex(-0.3, 0.6), complex(0.0, 0.4),
		complex(0.3, 0.2), complex(0.6, 0.0),
	}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := z.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	seed5 := fftT(t, cpxPin{
		{0.4, -0.3}, {0.8, -0.6}, {1.2, -0.9}, {1.6, -1.2}, {2.0, -1.5},
	}, 5)
	f, err := Ifft[complex128, complex128](z, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Backward(seed5); err != nil {
		t.Fatal(err)
	}
	fdCheckCpxLeaf(t, "Ifft(cplx 5)", z, func() float64 {
		fp, _ := Ifft[complex128, complex128](z, -1, "")
		return cplxContraction(fp, seed5)
	})
}

// TestHfftFD: hfft（复叶 → 实输出）FD 全元素。
func TestHfftFD(t *testing.T) {
	z, err := gotorch.New([]complex128{
		complex(-0.5, -0.2), complex(0.4, -0.6), complex(-0.8, 0.9),
		complex(1.1, 0.5), complex(-0.3, -0.7),
	}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := z.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	gir := realT(t, []float64{0.3, -0.7, 1.1, -0.4, 0.9, -1.3, 0.5, -0.2}, 8)
	h, err := Hfft[complex128, float64](z, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Backward(gir); err != nil {
		t.Fatal(err)
	}
	fdCheckCpxLeaf(t, "Hfft(cplx 5)", z, func() float64 {
		hp, _ := Hfft[complex128, float64](z, -1, "")
		return realDot(hp, gir)
	})
}

// TestFftShiftFD: fftshift 梯度（Roll 互逆，走既有 runFDAll 图链）。
func TestFftShiftFD(t *testing.T) {
	leaves := []*gotorch.Tensor[float64]{fdLeafT([]float64{0.4, -1.1, 0.7, 2.3, -0.5}, 5)}
	runFDAll(t, "FftShift", leaves, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
		sh, err := FftShift[float64](ls[0], nil)
		if err != nil {
			return nil, err
		}
		return sh.Sum()
	})
}

// TestFft2FD: fft2 多维 FD 抽样（实叶，全元素）。
func TestFft2FD(t *testing.T) {
	seed15 := fftT(t, cpxPin{
		{0.6, 0.2}, {-0.4, 0.8}, {1.0, -0.5}, {0.1, 0.3}, {-0.7, 0.9},
		{0.5, -0.1}, {0.9, 0.4}, {-0.2, -0.6}, {0.8, 0.7}, {1.3, -0.9},
		{-0.5, 0.1}, {0.4, 0.6}, {-0.8, -0.3}, {0.2, 1.1}, {0.6, -0.7},
	}, 3, 5)
	x, err := gotorch.New([]float64{
		0.4, -1.1, 0.7, 2.3, -0.5,
		0.15, -0.9, 1.3, 0.6, -0.2,
		1.1, 0.35, -1.5, 0.8, 0.45,
	}, 3, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	f, err := Fft2[float64, complex128](x, nil, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Backward(seed15); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "Fft2(real 3x5)", x, func() float64 {
		fp, _ := Fft2[float64, complex128](x, nil, "")
		return cplxContraction(fp, seed15)
	})
}

// cplxContraction: Re(Σₖ conj(seed)ₖ·zₖ)。torch complex autograd 返回
// Wirtinger ∂L/∂z*（adjoint 核乘 seed），普通实微分 FD 须对 seed 取共轭
// 才与 analytic 逐元素一致（Re(Fᵀ s̄) = Re(conj(Fᴴ s)) = Re(Fᴴ s)）。
func cplxContraction(z, seed *gotorch.Tensor[complex128]) float64 {
	zc, sc := z.Contiguous(), seed.Contiguous()
	total := complex(0, 0)
	for i := range zc.Impl.Numel {
		total += cmplx.Conj(sc.Impl.Data[i]) * zc.Impl.Data[i]
	}
	return real(total)
}

// realDot: Σₖ seedₖ·zₖ（实 z）。
func realDot(z, seed *gotorch.Tensor[float64]) float64 {
	zc, sc := z.Contiguous(), seed.Contiguous()
	total := 0.0
	for i := range zc.Impl.Numel {
		total += sc.Impl.Data[i] * zc.Impl.Data[i]
	}
	return total
}

// fdCheckRealLeaf: real 叶子的全元素 FD（解析梯度已写入 .grad）。
func fdCheckRealLeaf(t *testing.T, name string, x *gotorch.Tensor[float64], loss func() float64) {
	t.Helper()
	ana := x.Grad()
	if ana == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	for i := range x.Impl.Numel {
		saved := x.Impl.Data[x.Impl.Offset+i]
		x.Impl.Data[x.Impl.Offset+i] = saved + fdEps
		lp := loss()
		x.Impl.Data[x.Impl.Offset+i] = saved - fdEps
		lm := loss()
		x.Impl.Data[x.Impl.Offset+i] = saved
		num := (lp - lm) / (2 * fdEps)
		want := ana.Impl.Data[ana.Impl.Offset+i]
		if denom := maxAbs(num, want); denom > 1e-8 {
			if rel := absF64(num-want) / denom; rel > fdTol {
				t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (rel %v)", name, i, want, num, rel)
			}
		}
	}
}

// fdCheckCpxLeaf: 复叶子的全元素 FD（实部 Wirtinger；解析梯度已写入 .grad）。
func fdCheckCpxLeaf(t *testing.T, name string, z *gotorch.Tensor[complex128], loss func() float64) {
	t.Helper()
	ana := z.Grad()
	if ana == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	for i := range z.Impl.Numel {
		saved := z.Impl.Data[z.Impl.Offset+i]
		z.Impl.Data[z.Impl.Offset+i] = saved + complex(fdEps, 0)
		lp := loss()
		z.Impl.Data[z.Impl.Offset+i] = saved - complex(fdEps, 0)
		lm := loss()
		z.Impl.Data[z.Impl.Offset+i] = saved
		num := (lp - lm) / (2 * fdEps)
		want := real(ana.Impl.Data[ana.Impl.Offset+i])
		if denom := maxAbs(num, want); denom > 1e-8 {
			if rel := absF64(num-want) / denom; rel > fdTol {
				t.Fatalf("%s: d/dz[%d] analytic %v vs numeric %v (rel %v)", name, i, want, num, rel)
			}
		}
	}
}

func maxAbs(a, b float64) float64 {
	if a < 0 {
		a = -a
	}
	if b < 0 {
		b = -b
	}
	if a > b {
		return a
	}
	return b
}

func absF64(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

// ---- 以下为 root autograd_fd_test.go 的测试 helper 副本：测试文件不能跨
// 包共享（root 无法 import 本包），迁移后按使用面在两侧各留一份 ----

const (
	fdEps = 1e-6 // perturbation for central differences
	fdTol = 1e-5 // max allowed relative error (spec, hardcoded)
)

// checkGrad numerically verifies d(loss)/dx for one leaf.
func checkGrad(t *testing.T, name string, loss func() (float64, error), x *gotorch.Tensor[float64]) {
	t.Helper()
	ana := x.Grad()
	if ana == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	for i := range x.Impl.Numel {
		saved := x.Impl.Data[x.Impl.Offset+i]
		x.Impl.Data[x.Impl.Offset+i] = saved + fdEps
		lp, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(+eps) at %d: %v", name, i, err)
		}
		x.Impl.Data[x.Impl.Offset+i] = saved - fdEps
		lm, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(-eps) at %d: %v", name, i, err)
		}
		x.Impl.Data[x.Impl.Offset+i] = saved
		num := (lp - lm) / (2 * fdEps)
		want := ana.Impl.Data[ana.Impl.Offset+i]
		if denom := math.Max(math.Abs(num), math.Abs(want)); denom > 1e-8 {
			if rel := math.Abs(num-want) / denom; rel > fdTol {
				t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (rel %v)", name, i, want, num, rel)
			}
		} else if math.Abs(num-want) > fdTol {
			t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (abs)", name, i, want, num)
		}
	}
}

// fdLeafT builds a requires-grad leaf.
func fdLeafT(data []float64, size ...int) *gotorch.Tensor[float64] {
	x, _ := gotorch.New(append([]float64{}, data...), size...)
	_ = x.SetRequiresGrad(true)
	return x
}

// runFDAll is runFD generalized to every leaf (multi-input ops such as AddMM
// and Dot need more than the first two checked).
func runFDAll(t *testing.T, name string, leaves []*gotorch.Tensor[float64], expr func([]*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error)) {
	t.Helper()
	loss, err := expr(leaves)
	if err != nil {
		t.Fatalf("%s: forward: %v", name, err)
	}
	loss, err = loss.Sum()
	if err != nil {
		t.Fatalf("%s: sum wrap: %v", name, err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatalf("%s: backward: %v", name, err)
	}
	for i := range leaves {
		checkGrad(t, fmt.Sprintf("%s[%d]", name, i), func() (float64, error) {
			l, err := expr(leaves)
			if err != nil {
				return 0, err
			}
			s, err := l.Sum()
			if err != nil {
				return 0, err
			}
			return s.Item()
		}, leaves[i])
	}
}
