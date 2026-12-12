package gotorch

import (
	"errors"
	"math"
	"strings"
	"testing"
)

// GradCheck 自身的元测试：已知解析梯度的复合函数上验证「正确梯度通过、
// 注入错梯度被抓住、非有限值跳过显式报告、MaxElements/dtype 拒绝、输入
// 状态复原」。算子级 FD 验收在 opscoverage_test.go。

// gcLeaf builds a requires-nothing leaf from float64 values (T 转换经
// fromFloat64，与 floatKernel 惯例一致).
func gcLeaf[T DType](t *testing.T, vals []float64, size ...int) *Tensor[T] {
	t.Helper()
	data := make([]T, len(vals))
	for i, v := range vals {
		data[i] = fromFloat64[T](v)
	}
	x, err := New(data, size...)
	if err != nil {
		t.Fatalf("New leaf: %v", err)
	}
	return x
}

// gcComposite: (a@b).exp().mean() 复合样本（f64/f32 共用形状）。
func gcComposite[T DType](t *testing.T) ([]*Tensor[T], func(xs []*Tensor[T]) (*Tensor[T], error)) {
	t.Helper()
	a := gcLeaf[T](t, []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	b := gcLeaf[T](t, []float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 3, 2)
	f := func(xs []*Tensor[T]) (*Tensor[T], error) {
		m, err := MatMul(xs[0], xs[1])
		if err != nil {
			return nil, err
		}
		e, err := m.Exp()
		if err != nil {
			return nil, err
		}
		return e.Mean()
	}
	return []*Tensor[T]{a, b}, f
}

// TestGradCheckAccepts: 正确解析梯度 → 通过；并验证输入状态零副作用。
func TestGradCheckAccepts(t *testing.T) {
	t.Run("f64", func(t *testing.T) {
		xs, f := gcComposite[float64](t)
		if err := GradCheck(f, xs, GradCheckOpts{}); err != nil {
			t.Fatalf("correct gradient rejected: %v", err)
		}
		// 状态复原：requires-grad 回到 false、.Grad 回到 nil。
		for i, x := range xs {
			if x.Impl.RequiresGrad {
				t.Errorf("input %d requires-grad not restored", i)
			}
			if x.Impl.Grad != nil {
				t.Errorf("input %d .Grad not restored", i)
			}
		}
	})
	t.Run("f32", func(t *testing.T) {
		xs, f := gcComposite[float32](t)
		if err := GradCheck(f, xs, GradCheckOpts{}); err != nil {
			t.Fatalf("f32 correct gradient rejected: %v", err)
		}
	})
}

// TestGradCheckDetectsWrongGrad: 叶子 hook 把解析梯度放大 1.5×（人为注入
// 错梯度）→ 每个坐标都超容差 → ErrGradCheckMismatch，逐坐标点名。
func TestGradCheckDetectsWrongGrad(t *testing.T) {
	xs, f := gcComposite[float64](t)
	h := xs[0].RegisterHook(func(g *Tensor[float64]) *Tensor[float64] {
		s, err := g.MulS(1.5)
		if err != nil {
			panic(err)
		}
		return s
	})
	defer h.Remove()
	err := GradCheck(f, xs, GradCheckOpts{})
	if !errors.Is(err, ErrGradCheckMismatch) {
		t.Fatalf("injected 1.5x gradient not detected as ErrGradCheckMismatch: %v", err)
	}
	if !strings.Contains(err.Error(), "in0[0]") {
		t.Fatalf("violation report missing coords: %v", err)
	}
	t.Logf("detected: %v", err)
}

// TestGradCheckSkipsNonFinite: 前向 NaN 的采样点被跳过并显式报告
// （ErrGradCheckNonFinite），其余坐标照常对拍。
func TestGradCheckSkipsNonFinite(t *testing.T) {
	t.Run("analytic NaN at in0[0] only", func(t *testing.T) {
		xs, f := gcComposite[float64](t)
		// hook 只把入流 cotangent 的 0 号槽改写 NaN（其余槽原样透传）：
		// 解析梯度仅在 in0[0] 不可用，其余坐标照常对拍。
		h := xs[0].RegisterHook(func(g *Tensor[float64]) *Tensor[float64] {
			c := g.Clone()
			c.Impl.Data[c.Impl.Offset] = math.NaN()
			return c
		})
		defer h.Remove()
		err := GradCheck(f, xs, GradCheckOpts{})
		if !errors.Is(err, ErrGradCheckNonFinite) {
			t.Fatalf("want ErrGradCheckNonFinite, got: %v", err)
		}
		if !strings.Contains(err.Error(), "in0[0]") || strings.Contains(err.Error(), "in0[1]") {
			t.Fatalf("skip report wrong coords: %v", err)
		}
	})
	t.Run("forward NaN poisons every coordinate", func(t *testing.T) {
		// sum 封口的固有性质：任一输出位 NaN → 全部坐标的数值侧不可用，
		// 全部跳过并显式报告（绝不让单个 NaN 悄悄污染通过判定）。
		x := gcLeaf[float64](t, []float64{-1.0, 2.0, 3.0}, 3)
		f := func(xs []*Tensor[float64]) (*Tensor[float64], error) { return xs[0].Log() }
		err := GradCheck(f, []*Tensor[float64]{x}, GradCheckOpts{})
		if !errors.Is(err, ErrGradCheckNonFinite) {
			t.Fatalf("want ErrGradCheckNonFinite, got: %v", err)
		}
		for _, c := range []string{"in0[0]", "in0[1]", "in0[2]"} {
			if !strings.Contains(err.Error(), c) {
				t.Fatalf("skip report missing %s: %v", c, err)
			}
		}
	})
}

// TestGradCheckRejects: dtype 拒绝与 MaxElements 拒绝。
func TestGradCheckRejects(t *testing.T) {
	t.Run("f16 dtype", func(t *testing.T) {
		x := gcLeaf[Float16](t, []float64{1, 2}, 2)
		f := func(xs []*Tensor[Float16]) (*Tensor[Float16], error) { return xs[0].Exp() }
		err := GradCheck(f, []*Tensor[Float16]{x}, GradCheckOpts{})
		if !errors.Is(err, ErrGradCheckDType) {
			t.Fatalf("want ErrGradCheckDType, got: %v", err)
		}
	})
	t.Run("int64 dtype", func(t *testing.T) {
		x, _ := New([]int64{1, 2}, 2)
		f := func(xs []*Tensor[int64]) (*Tensor[int64], error) { return xs[0], nil }
		err := GradCheck(f, []*Tensor[int64]{x}, GradCheckOpts{})
		if !errors.Is(err, ErrGradCheckDType) {
			t.Fatalf("want ErrGradCheckDType, got: %v", err)
		}
	})
	t.Run("MaxElements", func(t *testing.T) {
		x, _ := New(make([]float64, 100), 100)
		f := func(xs []*Tensor[float64]) (*Tensor[float64], error) { return xs[0].Sum() }
		err := GradCheck(f, []*Tensor[float64]{x}, GradCheckOpts{MaxElements: 10})
		if !errors.Is(err, ErrGradCheckTooLarge) {
			t.Fatalf("want ErrGradCheckTooLarge, got: %v", err)
		}
	})
	t.Run("nil input and empty inputs", func(t *testing.T) {
		f := func(xs []*Tensor[float64]) (*Tensor[float64], error) { return xs[0].Sum() }
		if err := GradCheck(f, nil, GradCheckOpts{}); err == nil {
			t.Fatal("nil inputs accepted")
		}
	})
}
