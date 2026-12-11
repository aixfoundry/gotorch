package nn

import (
	"fmt"
	"math"
	"slices"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// --- nn.utils 散件（torch.nn.utils / F.one_hot 高频件，torch 2.4.0 探针
// 钉值见 utils_test.go；root 已有 ClipGradNorm，不在此重复）---

// normedModule is the receiver type of the in-place transforms (WeightNorm /
// SpectralNorm): any module embedding Module[T] satisfies it through the
// promoted normBase method, so call sites read nn.WeightNorm(l, "weight", 0).
// setWeightTensor lets Remove* fix the computed weight back into the module's
// plain weight field (torch remove re-assigns module.weight).
type normedModule[T gotorch.DType] interface {
	normBase() *Module[T]
	setWeightTensor(w *gotorch.Tensor[T])
}

// normBase exposes the embedded base module (parameter registry + transform
// slot). Declared here so the utils transforms stay self-contained.
func (m *Module[T]) normBase() *Module[T] { return m }

// repKind distinguishes the two weight reparametrizations for the Remove*
// guards (torch checks the hook type on removal).
type repKind int

const (
	repWeightNorm repKind = iota + 1
	repSpectral
)

// weightReparam is the state WeightNorm/SpectralNorm install on a module:
// the module's Forward consults apply instead of the plain weight parameter.
// This is the module-side half of the dual form; torch's legacy hook classes
// (nn.utils.weight_norm / SpectralNorm) map onto it one to one.
type weightReparam[T gotorch.DType] struct {
	kind  repKind
	name  string
	dim   int
	apply func(training bool) (*gotorch.Tensor[T], error)
}

// effWeight returns the weight a module's Forward consumes: the transform's
// reparametrized weight when installed, else the plain registered parameter.
func (m *Module[T]) effWeight(plain *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if m.wnRep == nil {
		return plain, nil
	}
	return m.wnRep.apply(m.Training)
}

// takeParam removes and returns the registered parameter name (torch del
// module._parameters[name]); nil when absent.
func takeParam[T gotorch.DType](m *Module[T], name string) *gotorch.Tensor[T] {
	w, ok := m.params[name]
	if !ok {
		return nil
	}
	delete(m.params, name)
	if i := slices.Index(m.paramKeys, name); i >= 0 {
		m.paramKeys = slices.Delete(m.paramKeys, i, i+1)
	}
	return w
}

// takeBuffer mirrors takeParam over the buffer registry.
func takeBuffer[T gotorch.DType](m *Module[T], name string) *gotorch.Tensor[T] {
	b, ok := m.buffers[name]
	if !ok {
		return nil
	}
	delete(m.buffers, name)
	if i := slices.Index(m.bufKeys, name); i >= 0 {
		m.bufKeys = slices.Delete(m.bufKeys, i, i+1)
	}
	return b
}

// WeightNorm applies torch.nn.utils.weight_norm in place (torch 2.4.0 legacy
// 形态：参数 name 换成 name_g/name_v，module.weight 变重参数化计算值)。此后
// Forward 消费 g·v/‖v‖（‖·‖ 走 NormExceptDim：除 dim 外全维归约，dim=-1 →
// 标量，rank1 dim0 → 逐元 |x|，root 探针已钉），计算链留在 autograd 图上，
// 梯度自动落到 g/v（torch 探针 g.grad/v.grad 钉值）。g 初始化为 ‖v‖（apply
// 后 forward 数值不变），v 承接原 weight 值；train/eval 同式无缓存。
func WeightNorm[T gotorch.DType](m normedModule[T], name string, dim int) error {
	base := m.normBase()
	if base.wnRep != nil {
		return fmt.Errorf("nn: a weight reparametrization is already applied on %q", name)
	}
	w, ok := base.params[name]
	if !ok {
		return fmt.Errorf("nn: weight_norm: parameter %q not found", name)
	}
	r := len(w.Shape())
	if dim < -r || dim >= r {
		return fmt.Errorf("%w: weight_norm dim %d out of range [%d, %d)", gotorch.ErrDimInvalid, dim, -r, r)
	}
	var normV *gotorch.Tensor[T]
	if err := gotorch.NoGrad(func() error {
		var err error
		normV, err = w.NormExceptDim(dim, true)
		return err
	}); err != nil {
		return err
	}
	g := normV.DetachCopy() // torch: Parameter(norm_except_dim(weight, 2, dim).data)
	if err := g.SetRequiresGrad(true); err != nil {
		return err
	}
	v := w.DetachCopy() // torch: Parameter(weight.detach())
	if err := v.SetRequiresGrad(true); err != nil {
		return err
	}
	takeParam(base, name)
	if err := base.RegisterParameter(name+"_g", g); err != nil {
		return err
	}
	if err := base.RegisterParameter(name+"_v", v); err != nil {
		return err
	}
	base.wnRep = &weightReparam[T]{
		kind: repWeightNorm, name: name, dim: dim,
		apply: func(bool) (*gotorch.Tensor[T], error) {
			vn, err := v.NormExceptDim(dim, true)
			if err != nil {
				return nil, err
			}
			gv, err := gotorch.Mul(g, v)
			if err != nil {
				return nil, err
			}
			return gotorch.Div(gv, vn)
		},
	}
	return nil
}

// RemoveWeightNorm undoes WeightNorm (torch.nn.utils.remove_weight_norm,
// 探针：state_dict 回到 ['weight']，forward 数值不变): the reparametrized
// weight is computed once from the current g/v and re-registered as the
// plain parameter.
func RemoveWeightNorm[T gotorch.DType](m normedModule[T], name string) error {
	base := m.normBase()
	rep := base.wnRep
	if rep == nil || rep.kind != repWeightNorm || rep.name != name {
		return fmt.Errorf("nn: weight_norm of %q not found in module", name)
	}
	var w *gotorch.Tensor[T]
	if err := gotorch.NoGrad(func() error {
		var err error
		w, err = rep.apply(false)
		return err
	}); err != nil {
		return err
	}
	takeParam(base, name+"_g")
	takeParam(base, name+"_v")
	if err := w.SetRequiresGrad(true); err != nil {
		return err
	}
	base.wnRep = nil
	m.setWeightTensor(w)
	return base.RegisterParameter(name, w)
}

// SpectralNorm applies torch.nn.utils.spectral_norm with the defaults
// (n_power_iterations=1, dim=0, eps=1e-12).
func SpectralNorm[T gotorch.DType](m normedModule[T], name string) error {
	return SpectralNormWith(m, name, 1, 0, 1e-12)
}

// SpectralNormWith is SpectralNorm with the torch exposed knobs. torch
// 2.4.0 探针钉语义：参数 name → name_orig（同一张量重新注册），buffers
// name_u/name_v；train 每次 forward 先跑 nPowerIterations 步幂迭代
// （v=normalize(Wᵀu), u=normalize(Wv)，就地写回 buffer），再以本轮新值算
// σ=uᵀ(Wv)、weight=W/σ（σ 链留在图上，梯度回 weight_orig——探针 orig.grad
// 钉值）；eval 冻结 u/v 只用存储值重算 σ（探针 eval 连调两次结果不变）。
// u/v 初值 torch 用随机正态归一（RNG 依赖），本壳取确定性的 1/√n（裁量，
// 报告注明）；钉值测试显式设置 u/v。
func SpectralNormWith[T gotorch.DType](m normedModule[T], name string, nPowerIterations, dim int, eps float64) error {
	if nPowerIterations <= 0 {
		return fmt.Errorf("nn: Expected n_power_iterations to be positive, but got n_power_iterations=%d", nPowerIterations)
	}
	base := m.normBase()
	if base.wnRep != nil {
		return fmt.Errorf("nn: cannot register two spectral_norm hooks on the same parameter %q", name)
	}
	w, ok := base.params[name]
	if !ok {
		return fmt.Errorf("nn: spectral_norm: parameter %q not found", name)
	}
	h, vLen, err := matDims(w.Shape(), dim, w.Numel())
	if err != nil {
		return err
	}
	u, err := gotorch.Zeros[T](h)
	if err != nil {
		return err
	}
	v, err := gotorch.Zeros[T](vLen)
	if err != nil {
		return err
	}
	// normalize(ones(n)) = 1/√n：确定性单位向量（torch 为随机正态归一）。
	if err := initx.Constant_(u, 1/math.Sqrt(float64(h))); err != nil {
		return err
	}
	if err := initx.Constant_(v, 1/math.Sqrt(float64(vLen))); err != nil {
		return err
	}
	takeParam(base, name)
	if err := base.RegisterParameter(name+"_orig", w); err != nil {
		return err
	}
	if err := base.RegisterBuffer(name+"_u", u); err != nil {
		return err
	}
	if err := base.RegisterBuffer(name+"_v", v); err != nil {
		return err
	}
	base.wnRep = &weightReparam[T]{
		kind: repSpectral, name: name, dim: dim,
		apply: func(training bool) (*gotorch.Tensor[T], error) {
			wm, _, err := weightMat(w, dim) // [h,-1] 视图（Reshape/Permute 带图）
			if err != nil {
				return nil, err
			}
			ucur, vcur := u, v
			if training {
				if err := gotorch.NoGrad(func() error {
					for range nPowerIterations {
						wt, err := wm.Transpose(0, 1)
						if err != nil {
							return err
						}
						wtu, err := gotorch.Mv(wt, ucur)
						if err != nil {
							return err
						}
						vn, err := normalizeVec(wtu, eps)
						if err != nil {
							return err
						}
						wv, err := gotorch.Mv(wm, vn)
						if err != nil {
							return err
						}
						un, err := normalizeVec(wv, eps)
						if err != nil {
							return err
						}
						if _, err := v.CopyInplace(vn); err != nil {
							return err
						}
						if _, err := u.CopyInplace(un); err != nil {
							return err
						}
						// 本轮 σ 用新值张量（数据自持，torch 迭代后 clone 的等价）：
						// 之后 forward 再写 buffer 不影响已进图的前向。
						ucur, vcur = un, vn
					}
					return nil
				}); err != nil {
					return nil, err
				}
			}
			wv, err := gotorch.Mv(wm, vcur)
			if err != nil {
				return nil, err
			}
			sigma, err := gotorch.Dot(ucur, wv)
			if err != nil {
				return nil, err
			}
			return gotorch.Div(w, sigma)
		},
	}
	return nil
}

// RemoveSpectralNorm undoes SpectralNorm (torch.nn.utils.remove_spectral_norm,
// 探针：用存储 u/v 算 σ 固化 weight，state_dict 回到 ['weight']).
func RemoveSpectralNorm[T gotorch.DType](m normedModule[T], name string) error {
	base := m.normBase()
	rep := base.wnRep
	if rep == nil || rep.kind != repSpectral || rep.name != name {
		return fmt.Errorf("nn: spectral_norm of %q not found in module", name)
	}
	var w *gotorch.Tensor[T]
	if err := gotorch.NoGrad(func() error {
		var err error
		w, err = rep.apply(false)
		return err
	}); err != nil {
		return err
	}
	takeParam(base, name+"_orig")
	takeBuffer(base, name+"_u")
	takeBuffer(base, name+"_v")
	if err := w.SetRequiresGrad(true); err != nil {
		return err
	}
	base.wnRep = nil
	m.setWeightTensor(w)
	return base.RegisterParameter(name, w)
}

// matDims validates dim against the weight rank and returns the
// reshape_weight_to_matrix sizes [h, numel/h].
func matDims(sizes []int, dim, numel int) (int, int, error) {
	r := len(sizes)
	if dim < -r || dim >= r {
		return 0, 0, fmt.Errorf("%w: spectral_norm dim %d out of range [%d, %d)", gotorch.ErrDimInvalid, dim, -r, r)
	}
	d := dim
	if d < 0 {
		d += r
	}
	return sizes[d], numel / sizes[d], nil
}

// weightMat builds the [h,-1] matrix view of w with the graph attached
// (torch reshape_weight_to_matrix: dim≠0 先 permute 到前再 reshape).
func weightMat[T gotorch.DType](w *gotorch.Tensor[T], dim int) (*gotorch.Tensor[T], int, error) {
	h, _, err := matDims(w.Shape(), dim, w.Numel())
	if err != nil {
		return nil, 0, err
	}
	mat := w
	if dim != 0 {
		r := len(w.Shape())
		perm := make([]int, 0, r)
		perm = append(perm, dim)
		for i := range r {
			if i != dim {
				perm = append(perm, i)
			}
		}
		p, err := mat.Permute(perm...)
		if err != nil {
			return nil, 0, err
		}
		mat = p
	}
	out, err := mat.Reshape(h, -1)
	if err != nil {
		return nil, 0, err
	}
	return out, h, nil
}

// normalizeVec is F.normalize(x, dim=0, eps) for 1-D vectors: x/max(‖x‖₂,
// eps). 幂迭代专用（NoGrad 内），标量范数走 f64。
func normalizeVec[T gotorch.DType](x *gotorch.Tensor[T], eps float64) (*gotorch.Tensor[T], error) {
	s := 0.0
	for v := range x.IterSeq() {
		f := toF64(v)
		s += f * f
	}
	den := math.Sqrt(s)
	if den < eps {
		den = eps
	}
	dv, err := gotorch.Full(fromF64[T](den))
	if err != nil {
		return nil, err
	}
	return x.Div(dv)
}

// OneHot is torch.nn.functional.one_hot（torch 2.4.0 探针：无 dtype/on_value/
// off_value 形参，输出恒 int64 的 0/1；num_classes=-1 按 max+1 推断；越界/
// 负值报 torch 文案错误）。数值构建复用 root gotorch.OneHot。
func OneHot(x *gotorch.Tensor[int64], numClasses int) (*gotorch.Tensor[int64], error) {
	if numClasses == -1 {
		mx, n := int64(-1), 0
		for v := range x.IterSeq() {
			mx = max(mx, v)
			n++
		}
		if n == 0 {
			return nil, fmt.Errorf("nn: Can not infer total number of classes from empty tensor.")
		}
		numClasses = int(mx) + 1
	}
	// torch 检查顺序（OneHot.cpp）：先值域后……num_classes=0 时值域检查先命中
	// "smaller" 文案（探针）；空张量 + 非正 classes 落 root 的 numClasses 守卫。
	mn, mx := int64(math.MaxInt64), int64(math.MinInt64)
	for v := range x.IterSeq() {
		mn = min(mn, v)
		mx = max(mx, v)
	}
	if mn < 0 {
		return nil, fmt.Errorf("nn: Class values must be non-negative.")
	}
	if mx >= int64(numClasses) {
		return nil, fmt.Errorf("nn: Class values must be smaller than num_classes.")
	}
	return gotorch.OneHot(x, numClasses)
}

// ClipGradValue is torch.nn.utils.clip_grad_value_：参数梯度逐元素钳制到
// [-clipValue, clipValue]（torch clamp_=min(max(v,−c),c)，探针 c<0 时全落
// c）；无梯度参数跳过；逐参数生成新 grad 张量（root ClipGradNorm 同款）。
func ClipGradValue[T gotorch.DType](params []*gotorch.Tensor[T], clipValue float64) error {
	for _, p := range params {
		g := p.Impl.Grad
		if g == nil {
			continue
		}
		gd := make([]T, 0, g.Impl.Numel)
		for v := range g.IterSeq() {
			f := toF64(v)
			if f < -clipValue {
				f = -clipValue
			}
			if f > clipValue {
				f = clipValue
			}
			gd = append(gd, fromF64[T](f))
		}
		ng, err := gotorch.New(gd, g.Shape()...)
		if err != nil {
			return err
		}
		p.Impl.Grad = ng
	}
	return nil
}

// ParametersToVector is torch.nn.utils.parameters_to_vector：参数按注册序
// 展平成一个 1-D 向量。经 Cat(view(-1)) 落图——torch 探针 vec.requires_grad/
// grad_fn 为真、sum().backward() 每参数 grad=1。
func ParametersToVector[T gotorch.DType](params []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(params) == 0 {
		return nil, fmt.Errorf("%w: cat of empty tensor list", gotorch.ErrShapeMismatch)
	}
	views := make([]*gotorch.Tensor[T], len(params))
	for i, p := range params {
		v, err := p.View(-1)
		if err != nil {
			return nil, err
		}
		views[i] = v
	}
	return gotorch.Cat(views, 0)
}

// VectorToParameters is torch.nn.utils.vector_to_parameters：1-D 向量按参数
// 序逐段拷回参数。torch 用 param.data = vec 切片（共享存储），本壳拷值不共
// 享（裁量，报告注明）；vec 长度必须等于参数总元素数。
func VectorToParameters[T gotorch.DType](vec *gotorch.Tensor[T], params []*gotorch.Tensor[T]) error {
	if !vec.Impl.Contig {
		return fmt.Errorf("%w: vector_to_parameters expects a contiguous 1-D vector", gotorch.ErrShapeMismatch)
	}
	total := 0
	for _, p := range params {
		total += p.Numel()
	}
	if vec.Numel() != total {
		return fmt.Errorf("%w: vector_to_parameters: vector has %d elements, parameters have %d", gotorch.ErrShapeMismatch, vec.Numel(), total)
	}
	data := vec.Impl.Data
	at := vec.Impl.Offset
	for _, p := range params {
		n := p.Numel()
		seg, err := gotorch.New(data[at:at+n], p.Shape()...)
		if err != nil {
			return err
		}
		if _, err := p.CopyFrom(seg); err != nil {
			return err
		}
		at += n
	}
	return nil
}

// fromF64/toF64 live in generic.go (root 转换链)。

// OneHot is torch.nn.functional.one_hot
