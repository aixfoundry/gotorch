package gotorch

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// Public FD-vs-analytic gradient checking primitive (torch.autograd.gradcheck
// 对齐的最小可用面). It central-difference-checks the analytic gradient that
// Backward produces for f against every input leaf, element by element.
//
// 与既有 FD 测试（autograd_fd_test.go 的 checkGrad/runFD 等）的关系：那些是
// 各域验收用的测试私有 helper（零改动、保持绿），本文件把同一套「中心差分
// vs 解析梯度」逻辑提炼为包级公共原语，供 opscoverage 矩阵的 FD harness 与
// 外部调用方复用。

// GradCheckOpts tunes GradCheck; the zero value asks for dtype-calibrated
// defaults and a 4096-element FD budget. 没有函数式 option：直接改字段。
type GradCheckOpts struct {
	// H is the central-difference step; 0 selects the dtype default
	// (f64 1e-5 / f32 1e-3, 标定见 gradCheckDefaults).
	H float64
	// RelTol is the max allowed relative deviation (absolute deviation for
	// near-zero gradient pairs, checkGrad 同款 1e-8 分界); 0 → dtype default.
	RelTol float64
	// MaxElements caps the total FD-checked elements across all inputs;
	// 0 → gradCheckDefaultMaxElements. Larger inputs are rejected（全量 FD
	// 成本 = 2×元素数次前向，大张量请缩小采样）.
	MaxElements int
}

// gradCheckDefaults records the calibrated (h, relTol) per FD-capable dtype.
// 标定依据：中心差分误差 = 截断 O(h²)·f”' + 舍入 O(eps)·|f|/h。f64 取
// h=1e-5 时两项都落在 ~1e-10 量级，relTol 1e-6 留四个数量级余量；f32 取
// h=1e-3 时舍入项 ~1e-4·|f| 主导，relTol 1e-3 覆盖（gradcheck_test 的
// f32 复合用例实测通过）。
func gradCheckDefaults[T DType]() (h, relTol float64, ok bool) {
	var z T
	switch any(z).(type) {
	case float64:
		return 1e-5, 1e-6, true
	case float32:
		return 1e-3, 1e-3, true
	default:
		return 0, 0, false
	}
}

// gradCheckDefaultMaxElements is the zero-value FD element budget.
const gradCheckDefaultMaxElements = 4096

// GradCheck sentinel errors（调用方按 errors.Is 区分拒绝原因）.
var (
	// ErrGradCheckDType: f16/bf16/整型/复数的 FD 噪声不可标定，仅支持
	// float64/float32（对拍后按标定公式移植）.
	ErrGradCheckDType = errors.New("gotorch: GradCheck supports float64/float32 only")
	// ErrGradCheckTooLarge: 输入元素总数超过 MaxElements，缩小输入或调大上限.
	ErrGradCheckTooLarge = errors.New("gotorch: GradCheck input exceeds MaxElements")
	// ErrGradCheckMismatch: 解析梯度与中心差分偏差超容差（逐坐标列出）.
	ErrGradCheckMismatch = errors.New("gotorch: GradCheck analytic gradient deviates from finite difference")
	// ErrGradCheckNonFinite: 输出或扰动后出现 NaN/Inf 的采样点被跳过（显式
	// 报告而非静默）；该错误出现时没有任何容差违规.
	ErrGradCheckNonFinite = errors.New("gotorch: GradCheck skipped non-finite sample points")
)

// GradCheck verifies the analytic gradient of f against a central-difference
// numerical gradient, element by element, and returns nil only when every
// sampled coordinate agrees within RelTol.
//
// f maps the input leaves to any-shape output; the output is sum-wrapped so
// each coordinate checks d(Σ out)/dx. xs must be contiguous leaves; their
// requires-grad and .Grad state is saved and restored (GradCheck leaves no
// autograd side effects). Behaviour notes:
//   - dtype: only float64/float32 run FD（其余 → ErrGradCheckDType）；
//   - non-finite: a sample point whose forward sum or analytic gradient is
//     NaN/Inf is skipped and REPORTED（skip-only 结果以 ErrGradCheckNonFinite
//     返回，绝不静默）；±h 扰动导致的前向报错按错误返回（域边界请改样本）；
//   - budget: total elements beyond MaxElements → ErrGradCheckTooLarge.
func GradCheck[T DType](f func(xs []*Tensor[T]) (*Tensor[T], error), xs []*Tensor[T], opts GradCheckOpts) error {
	if f == nil {
		return errors.New("gotorch: GradCheck: nil function")
	}
	if len(xs) == 0 {
		return errors.New("gotorch: GradCheck: no inputs")
	}
	h, tol, ok := gradCheckDefaults[T]()
	if !ok {
		var z T
		return fmt.Errorf("%w: got %T", ErrGradCheckDType, z)
	}
	if opts.H > 0 {
		h = opts.H
	}
	if opts.RelTol > 0 {
		tol = opts.RelTol
	}
	maxElems := opts.MaxElements
	if maxElems <= 0 {
		maxElems = gradCheckDefaultMaxElements
	}
	total := 0
	for i, x := range xs {
		if x == nil || x.Impl == nil {
			return fmt.Errorf("gotorch: GradCheck: nil input %d", i)
		}
		if !x.IsContiguous() {
			return fmt.Errorf("gotorch: GradCheck: input %d is not contiguous (FD 扰动按扁平下标进行)", i)
		}
		total += x.Impl.Numel
	}
	if total > maxElems {
		return fmt.Errorf("%w: %d elements > %d; 缩小输入或调大 MaxElements", ErrGradCheckTooLarge, total, maxElems)
	}

	// 实际生效步长：f32 下 h 舍入到 T 再做扰动，除法须用同一步长。
	hh := asFloat64(fromFloat64[T](h))

	// 解析梯度：save/nil/restore 惯例（autograd_create.go Grad 同款），
	// 结束后输入的 requires-grad/.Grad 状态复原。
	type gsave struct {
		rg bool
		g  *Tensor[T]
	}
	saved := make([]gsave, len(xs))
	for i, x := range xs {
		saved[i] = gsave{x.Impl.RequiresGrad, x.Impl.Grad}
		if err := x.SetRequiresGrad(true); err != nil {
			return err
		}
		x.ZeroGrad()
	}
	defer func() {
		for i, x := range xs {
			x.Impl.RequiresGrad = saved[i].rg
			x.Impl.Grad = saved[i].g
		}
	}()

	out, err := f(xs)
	if err != nil {
		return fmt.Errorf("gotorch: GradCheck forward: %w", err)
	}
	if out == nil {
		return errors.New("gotorch: GradCheck forward: nil output")
	}
	loss, err := out.Sum()
	if err != nil {
		return fmt.Errorf("gotorch: GradCheck sum wrap: %w", err)
	}
	if err := loss.Backward(nil); err != nil {
		return fmt.Errorf("gotorch: GradCheck backward: %w", err)
	}
	ana := make([]*Tensor[T], len(xs))
	for i, x := range xs {
		ana[i] = x.Impl.Grad
		if ana[i] == nil {
			return fmt.Errorf("gotorch: GradCheck: input %d has no analytic gradient (unused in graph?)", i)
		}
	}

	// 数值梯度：逐元素中心差分；前向封口为 Σ out。
	fwd := func() (float64, error) {
		o, ferr := f(xs)
		if ferr != nil {
			return 0, ferr
		}
		s, ferr := o.Sum()
		if ferr != nil {
			return 0, ferr
		}
		v, ferr := s.Item()
		return asFloat64(v), ferr
	}
	type coord struct {
		in, j          int
		analytic, numv float64
		rel            float64
	}
	var viols []coord
	var skips []string
	for i, x := range xs {
		d, off := x.Impl.Data, x.Impl.Offset
		ag, aoff := ana[i].Impl.Data, ana[i].Impl.Offset
		for j := range x.Impl.Numel {
			centre := d[off+j]
			want := asFloat64(ag[aoff+j])
			// T 无泛型算术：扰动在 float64 域计算后转回 T（floatKernel 惯例）。
			d[off+j] = fromFloat64[T](asFloat64(centre) + hh)
			lp, e1 := fwd()
			d[off+j] = fromFloat64[T](asFloat64(centre) - hh)
			lm, e2 := fwd()
			d[off+j] = centre
			if e1 != nil || e2 != nil {
				return fmt.Errorf("gotorch: GradCheck: forward failed at in%d[%d] under ±h: %v / %v", i, j, e1, e2)
			}
			if !gradCheckFinite(lp) || !gradCheckFinite(lm) || !gradCheckFinite(want) {
				skips = append(skips, fmt.Sprintf("in%d[%d]", i, j))
				continue
			}
			numv := (lp - lm) / (2 * hh)
			rel := math.Abs(numv - want)
			if den := math.Max(math.Abs(numv), math.Abs(want)); den > 1e-8 {
				rel /= den
			}
			if rel > tol {
				viols = append(viols, coord{i, j, want, numv, rel})
			}
		}
	}
	if len(viols) > 0 {
		var b strings.Builder
		fmt.Fprintf(&b, "%d coordinate(s) beyond relTol %g:", len(viols), tol)
		for _, v := range viols {
			fmt.Fprintf(&b, " in%d[%d] analytic=%g numeric=%g rel=%g;", v.in, v.j, v.analytic, v.numv, v.rel)
		}
		if len(skips) > 0 {
			fmt.Fprintf(&b, " (additionally skipped %d non-finite point(s): %v)", len(skips), skips)
		}
		return fmt.Errorf("%w: %s", ErrGradCheckMismatch, b.String())
	}
	if len(skips) > 0 {
		return fmt.Errorf("%w: %d point(s) %v (输出或解析梯度 NaN/Inf，未对拍)", ErrGradCheckNonFinite, len(skips), skips)
	}
	return nil
}

// gradCheckFinite reports whether v is usable for FD comparison.
func gradCheckFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
