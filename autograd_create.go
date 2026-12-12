package gotorch

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"strings"
)

// create_graph 首期（torch backward(create_graph=True) /
// autograd.grad(..., create_graph=True)）：引擎在 createGraph 模式下重放
// backward 闭包时，闭包内的 recorded 调用会建出梯度图（leaf 的 .grad 保留
// grad_fn），对 first-backward 产物再次 Backward/Grad 即得二阶导。本文件：
// 二阶可图化白名单（红线：白名单外干净报错）、sumToShape 的建图变体、
// torch.autograd.grad 对齐的 Grad API。

// ErrNotDoubleBackward is returned by a create_graph engine run when the
// traversed graph contains ops whose backward is a raw numeric kernel (no
// recorded formula), listing the offending op names.
var ErrNotDoubleBackward = errors.New("gotorch: create_graph backward through ops without double-backward formulas")

// ErrUnusedInput is returned by Grad when an input does not participate in
// the graph and neither AllowUnused nor MaterializeGrads is set (torch's
// "One of the differentiated Tensors appears to not have been used in the
// graph"; allow_unused / materialize_grads opt out via GradOpts).
var ErrUnusedInput = errors.New("gotorch: One of the differentiated Tensors appears to not have been used in the graph")

// doubleGradOK is the phase-1 create_graph whitelist: ops whose backward
// closures are record-clean (call recorded ops) or constant-safe (gradient is
// a constant factor, e.g. Sign/Relu masks — torch marks those non-differentiable
// in the mask argument too). Anything outside (conv/pool/index/loss/raw
// kernels) makes a create_graph engine run fail fast with ErrNotDoubleBackward.
var doubleGradOK = map[string]bool{
	// 算术
	"Add": true, "Sub": true, "Mul": true, "Div": true,
	// 一元（含 Sign/Abs 的常数符号掩码）
	"Abs": true, "Neg": true, "Exp": true, "Log": true, "Sqrt": true,
	"Rsqrt": true, "Sigmoid": true, "Tanh": true, "Sin": true, "Cos": true,
	"Relu": true, "ReluGradM": true, "LeakyRelu": true, "LeakyReluGradM": true, "LeakyReLU": true, "LeakyReLUGradM": true,
	"SiLU": true, "Softplus": true,
	"GELU": true, "GeluGradF": true, "Square": true, "Reciprocal": true,
	"Sign": true,
	// matmul 族
	"MatMul": true, "MM": true, "Bmm": true,
	"Addmm": true, "Addbmm": true, "Baddbmm": true,
	// 归约
	"Sum": true, "Mean": true, "Max": true, "Min": true,
	// 归一化
	"Softmax": true, "LogSoftmax": true,
	// 二阶子集扩展（R-next 首期，torch 2.12.1 double-backward 逐位探针钉值）：
	// 掩码族——grad 槽可微（同 fused 内核，掩码因子常数）、掩码槽零贡献
	//（relu/ReluGradM 先例；clamp/clamp_min/clamp_max 分段线性 → 二阶 0）。
	"Where": true, "WhereGradM": true,
	"Clamp": true, "ClampGradM": true, "ClampMin": true, "ClampMinGradM": true,
	"ClampMax": true, "ClampMaxGradM": true,
	// 激活族——ELU/SELU 经 ELUGradM/SeluGradM（grad 槽同斜率公式可微、
	// output 槽严格负支掩码）；Hardswish 经 HardswishGradM（带内 ⅓ 严格开
	// 区间）；Mish 全 recorded 平滑复合；Pow recorded 复合（PowS 即 b 为
	// 常数张量的 Pow，同一节点）。
	"ELU": true, "ELUGradM": true, "Selu": true, "SeluGradM": true,
	"Hardswish": true, "HardswishGradM": true, "Mish": true, "Pow": true,
	// 视图族（backward = recorded 自逆视图/求和，线性、值精确）
	"T": true, "Transpose": true, "Squeeze": true, "Unsqueeze": true,
	"View": true, "Reshape": true, "Contiguous": true, "Clone": true,
	"Expand": true,
	// pool 二阶收官（T4；探针 probe_pool_dd*.py：torch 2.12.1 avg/max/
	// adaptive/frac/unpool 全族 double backward = 0——backward 对 input 无
	// 依赖、对 grad 槽线性可微，d²/dx²=0（lp_pool 非线性除外，不收））。
	// 经 poolGradM/unpoolGradM 模板：forward = 原 backward 公式（raw 路径
	// 逐字节不变），grad 槽导数 = 转置核（spread↔forward、scatter↔gather），
	// input 槽零贡献（unpool 无依赖 → nil，torch allow_unused=None 同型）。
	"AvgPool1d": true, "AvgPool2d": true, "AvgPool3d": true,
	"AdaptiveAvgPool1d": true, "AdaptiveAvgPool2d": true, "AdaptiveAvgPool3d": true,
	"MaxPool1dWithIndices": true, "MaxPool2dWithIndices": true, "MaxPool3dWithIndices": true,
	"AdaptiveMaxPool1dWithIndices": true, "AdaptiveMaxPool2d": true, "AdaptiveMaxPool3d": true,
	"FractionalMaxPool2d": true, "FractionalMaxPool3d": true,
	"MaxUnpool1d": true, "MaxUnpool2d": true, "MaxUnpool3d": true,
	"AvgPool1dGradM": true, "AvgPool2dGradM": true, "AvgPool3dGradM": true,
	"AdaptiveAvgPool1dGradM": true, "AdaptiveAvgPool2dGradM": true, "AdaptiveAvgPool3dGradM": true,
	"MaxPool1dWithIndicesGradM": true, "MaxPool2dWithIndicesGradM": true, "MaxPool3dWithIndicesGradM": true,
	"AdaptiveMaxPool1dWithIndicesGradM": true, "AdaptiveMaxPool2dGradM": true, "AdaptiveMaxPool3dGradM": true,
	"FractionalMaxPool2dGradM": true, "FractionalMaxPool3dGradM": true,
	"MaxUnpool1dGradM": true, "MaxUnpool2dGradM": true, "MaxUnpool3dGradM": true,
}

// checkDoubleGrad walks the graph reachable from root and reports every node
// whose op is not in doubleGradOK (deduped, sorted for determinism).
func checkDoubleGrad[T DType](root *Node[T]) error {
	visited := map[*Node[T]]bool{}
	var bad []string
	var walk func(n *Node[T])
	walk = func(n *Node[T]) {
		if visited[n] {
			return
		}
		visited[n] = true
		if n.Leaf == nil && !doubleGradOK[n.Name] {
			bad = append(bad, n.Name)
		}
		for _, e := range n.NextEdges {
			if e.Fn != nil {
				walk(e.Fn)
			}
		}
	}
	walk(root)
	if len(bad) == 0 {
		return nil
	}
	sort.Strings(bad)
	return fmt.Errorf("%w: %s (backward 为原始数值内核，首期不支持 create_graph)",
		ErrNotDoubleBackward, strings.Join(bad, ", "))
}

// sumToShapeG is sumToShape with a create_graph-recorded body: same shape is
// the identity (gradient passes through untouched, like torch's AddBackward);
// rank reduction goes through recorded Sum(0), size-1 dims through recorded
// Sum(dims)+Unsqueeze, expansion through recorded broadcast Mul with ones.
// Values match the raw sumToShape exactly (same kernels, same accumulation
// order); only graph connectivity differs.
func sumToShapeG[T DType](g *Tensor[T], sizes []int) (*Tensor[T], error) {
	if slices.Equal(g.Impl.Sizes, sizes) {
		return g, nil
	}
	gn, n := len(g.Impl.Sizes), len(sizes)
	if gn > n {
		for range gn - n {
			s, err := g.Sum(0)
			if err != nil {
				return nil, err
			}
			g = s
		}
		return sumToShapeG(g, sizes)
	}
	if gn < n {
		// 秩更低：g 左补 1 维（右对齐）后经 ones 广播回展（recorded；逐元素
		// 复制与 raw 展开支逐位一致——[k]→[n,k] 探针钉 2026-12；原尾部补 1
		// 会把 g 映到目标首维，Mul 对非同形非 1 维报 ErrShapeMismatch）。
		for range n - gn {
			u, err := g.Unsqueeze(0)
			if err != nil {
				return nil, err
			}
			g = u
		}
		ones, err := Ones[T](sizes...)
		if err != nil {
			return nil, err
		}
		return g.Mul(ones)
	}
	var dims []int
	for j := range n {
		gd, td := g.Impl.Sizes[j], sizes[j]
		if gd != 1 && td != 1 && gd != td {
			return nil, fmt.Errorf("%w: cannot sum grad %v to %v", ErrShapeMismatch, g.Impl.Sizes, sizes)
		}
		if td == 1 && gd != 1 {
			dims = append(dims, j)
		}
	}
	if len(dims) > 0 {
		s, err := g.Sum(dims...)
		if err != nil {
			return nil, err
		}
		g = s
		for _, j := range dims {
			u, err := g.Unsqueeze(j)
			if err != nil {
				return nil, err
			}
			g = u
		}
	}
	if slices.Equal(g.Impl.Sizes, sizes) {
		return g, nil
	}
	// size-1 维广播回展（recorded）。
	ones, err := Ones[T](sizes...)
	if err != nil {
		return nil, err
	}
	return g.Mul(ones)
}

// reducedSizes returns the shape after reducing dims (empty dims = full
// reduce to scalar shape).
func reducedSizes(sizes []int, dims []int) []int {
	if len(dims) == 0 {
		return []int{}
	}
	drop := map[int]bool{}
	for _, d := range dims {
		drop[normDim(d, len(sizes))] = true
	}
	out := make([]int, 0, len(sizes))
	for i, s := range sizes {
		if !drop[i] {
			out = append(out, s)
		}
	}
	return out
}

// normDims normalizes reduce dims (negative allowed) and dedups ascending.
func normDims(dims []int, n int) []int {
	seen := map[int]bool{}
	out := make([]int, 0, len(dims))
	for _, d := range dims {
		j := normDim(d, n)
		if j >= 0 && !seen[j] {
			seen[j] = true
			out = append(out, j)
		}
	}
	sort.Ints(out)
	return out
}

// GradOpts mirrors torch.autograd.grad's keyword arguments (phase-1 subset).
type GradOpts[T DType] struct {
	// Seeds are the grad_outputs (torch autograd.grad grad_outputs); at most
	// one (single-output graph). Omitted for scalar out means ones_like.
	Seeds []*Tensor[T]
	// CreateGraph keeps a graph on the returned gradients so they can be
	// differentiated again (torch create_graph=True). retain_graph needs no
	// counterpart: graphs live as long as their tensors.
	CreateGraph bool
	// AllowUnused returns nil gradients for inputs absent from the graph
	// instead of ErrUnusedInput (torch allow_unused=True).
	AllowUnused bool
	// MaterializeGrads turns nil (unused) gradients into zero tensors
	// (torch materialize_grads=True; probe 2.12.1: materialize alone
	// yields zeros without error, taking precedence over AllowUnused).
	MaterializeGrads bool
}

// Grad computes gradients of out w.r.t. inputs (torch.autograd.grad). It does
// not touch the inputs' .grad (torch semantics: .Grad values are returned and
// prior .Grad state is restored). With CreateGraph the returned gradients
// carry a graph and can be passed to another Grad/Backward call (double
// backward); the graph ops must all be in the create_graph whitelist
// (ErrNotDoubleBackward otherwise). Inputs must require grad; an input
// absent from the graph errors with ErrUnusedInput unless GradOpts
// AllowUnused (nil gradient) or MaterializeGrads (zero tensor) is set.
func Grad[T DType](out *Tensor[T], inputs []*Tensor[T], opts ...GradOpts[T]) ([]*Tensor[T], error) {
	var o GradOpts[T]
	if len(opts) > 0 {
		o = opts[0]
	}
	if out.Impl.GradFn == nil {
		return nil, fmt.Errorf("%w: grad()", ErrNoGradFn)
	}
	for i, in := range inputs {
		if !requiresGradOf(in) {
			return nil, fmt.Errorf("gotorch: One of the differentiated Tensors does not require grad (index %d)", i)
		}
	}
	var seed *Tensor[T]
	switch {
	case len(o.Seeds) > 1:
		return nil, fmt.Errorf("%w: grad accepts one grad_output", ErrShapeMismatch)
	case len(o.Seeds) == 1:
		seed = o.Seeds[0]
		if !slices.Equal(seed.Impl.Sizes, out.Impl.Sizes) {
			return nil, fmt.Errorf("%w: seed %v for output %v", ErrShapeMismatch, seed.Impl.Sizes, out.Impl.Sizes)
		}
	default:
		if out.Impl.Numel != 1 {
			return nil, fmt.Errorf("%w: grad() output has %d elements", ErrNonScalarSeed, out.Impl.Numel)
		}
		one, err := Ones[T](out.Impl.Sizes...)
		if err != nil {
			return nil, err
		}
		seed = one
	}

	// capture: leaves via save/nil/restore of .Grad, non-leaves via a capture
	// hook on their node's incoming (buffered) gradient — torch.grad never
	// accumulates into .grad.
	savedCG := createGraph
	createGraph = o.CreateGraph
	type slot struct {
		leaf bool
		old  *Tensor[T]
		h    *HookHandle
		got  *Tensor[T]
	}
	slots := make([]slot, len(inputs))
	defer func() { createGraph = savedCG }()
	for i, in := range inputs {
		if in.Impl.GradFn == nil {
			slots[i].leaf = true
			slots[i].old = in.Impl.Grad
			in.Impl.Grad = nil
		} else {
			i := i
			slots[i].h = in.RegisterHook(func(g *Tensor[T]) *Tensor[T] {
				slots[i].got = g
				return nil
			})
		}
	}
	err := out.Backward(seed)
	res := make([]*Tensor[T], len(inputs))
	for i, in := range inputs {
		if slots[i].h != nil {
			slots[i].h.Remove()
		}
		if slots[i].leaf {
			res[i] = in.Impl.Grad
			in.Impl.Grad = slots[i].old
		} else {
			res[i] = slots[i].got
		}
	}
	if err != nil {
		return nil, err
	}
	for i := range res {
		if res[i] == nil {
			if o.MaterializeGrads {
				// torch 探针：materialize_grads=True 单独开启时未使用输入
				// 物化为零张量、不报错（优先于 allow_unused 的 None）。
				z, err := Zeros[T](inputs[i].Impl.Sizes...)
				if err != nil {
					return nil, err
				}
				res[i] = z
				continue
			}
			if !o.AllowUnused {
				return nil, fmt.Errorf("%w (index %d)", ErrUnusedInput, i)
			}
		}
	}
	return res, nil
}

// GradMany computes gradients of several outputs w.r.t. inputs
// (torch.autograd.grad with a sequence of outputs — the multi-output Grad).
// Each output needs a grad_fn; Seeds[i] must match outs[i] shape exactly
// (torch 2.12.1 rejects scalar/broadcast seeds for non-scalar outputs:
// "Mismatch in shape"); an omitted seed list defaults each output to
// ones_like (scalar outputs only). Per-input gradients accumulate across
// outputs (probe: grad([o1, o2]) = Σ single-output grads), the partial sums
// through recorded Add under CreateGraph so the accumulated gradient keeps
// a graph. Unused-in-every-run inputs follow the AllowUnused /
// MaterializeGrads policy. Divergence vs torch (cost only, values pinned):
// one engine run per output instead of a single multi-root pass.
func GradMany[T DType](outs []*Tensor[T], inputs []*Tensor[T], opts ...GradOpts[T]) ([]*Tensor[T], error) {
	var o GradOpts[T]
	if len(opts) > 0 {
		o = opts[0]
	}
	if len(outs) == 0 {
		return nil, fmt.Errorf("%w: grad requires at least one output", ErrShapeMismatch)
	}
	if len(o.Seeds) > 0 && len(o.Seeds) != len(outs) {
		return nil, fmt.Errorf("%w: %d seeds for %d outputs", ErrShapeMismatch, len(o.Seeds), len(outs))
	}
	res := make([]*Tensor[T], len(inputs))
	for k, out := range outs {
		var seeds []*Tensor[T]
		if len(o.Seeds) > 0 {
			seeds = []*Tensor[T]{o.Seeds[k]}
		}
		// 部分输出未用某输入不算错：逐轮放行（AllowUnused=true），未使用
		// 策略在累加后统一裁决。
		gk, err := Grad(out, inputs, GradOpts[T]{
			Seeds:       seeds,
			CreateGraph: o.CreateGraph,
			AllowUnused: true,
		})
		if err != nil {
			return nil, err
		}
		for i := range inputs {
			switch {
			case gk[i] == nil:
			case res[i] == nil:
				res[i] = gk[i]
			default:
				sum, err := res[i].Add(gk[i])
				if err != nil {
					return nil, err
				}
				res[i] = sum
			}
		}
	}
	for i := range res {
		if res[i] == nil {
			if o.MaterializeGrads {
				z, err := Zeros[T](inputs[i].Impl.Sizes...)
				if err != nil {
					return nil, err
				}
				res[i] = z
				continue
			}
			if !o.AllowUnused {
				return nil, fmt.Errorf("%w (index %d)", ErrUnusedInput, i)
			}
		}
	}
	return res, nil
}

// maskGrad runs a fused grad·mask backward kernel as a graph node in
// create_graph mode: the Custom node saves (g, t); its backward differentiates
// the gradient slot (same fused kernel → mask factor constant) and yields
// zeros for the mask slot — exactly torch, where relu/leaky_relu backward
// formulas are differentiable in the grad argument only (probe: double
// backward returns zeros, mask slot contributes none). Outside create_graph
// mode it is the plain fused kernel (byte-identical legacy path).
func maskGrad[T DType](name string, g, t *Tensor[T], fused func(g, t *Tensor[T]) (*Tensor[T], error)) ([]*Tensor[T], error) {
	if !graphingBackward() {
		ga, err := fused(g, t)
		return []*Tensor[T]{ga}, err
	}
	ga, err := Custom[T](name, []*Tensor[T]{g, t},
		func() (*Tensor[T], error) { return fused(g, t) },
		func(g2, _ *Tensor[T]) ([]*Tensor[T], error) {
			gm, err := fused(g2, t)
			if err != nil {
				return nil, err
			}
			gz, err := Zeros[T](t.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gm, gz}, nil
		})
	return []*Tensor[T]{ga}, err
}

// poolGradM is the pool create_graph template (probe probe_pool_dd*.py):
// the pool backward is linear in g and independent of x, so torch's double
// backward is zeros for x and the transposed kernel on the grad slot (avg
// spread ↔ forward average, max/unpool scatter ↔ gather). The Custom node's
// forward is the plain backward kernel (legacy path byte-identical outside
// create_graph), the grad slot runs gradSlot(g2) and the x slot returns zeros
// (torch d²/dx² = 0 — x counted as used, zero gradient).
func poolGradM[T DType](name string, g, x *Tensor[T], fwd, gradSlot func(*Tensor[T]) (*Tensor[T], error)) ([]*Tensor[T], error) {
	if !graphingBackward() {
		ga, err := fwd(g)
		return []*Tensor[T]{ga}, err
	}
	ga, err := Custom[T](name, []*Tensor[T]{g, x},
		func() (*Tensor[T], error) { return fwd(g) },
		func(g2, _ *Tensor[T]) ([]*Tensor[T], error) {
			gm, err := gradSlot(g2)
			if err != nil {
				return nil, err
			}
			gz, err := Zeros[T](x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gm, gz}, nil
		})
	return []*Tensor[T]{ga}, err
}

// unpoolGradM is poolGradM for max_unpool: the backward (gather at recorded
// positions) does not read the input at all, so torch's grad(gx, x) reports
// the input unused (None with allow_unused) — the x slot here contributes
// nothing (nil), leaving x unconnected exactly like the torch probe; the
// grad slot is the scatter-add transpose of the gather (torch pins: duplicate
// indices accumulate).
func unpoolGradM[T DType](name string, g, x *Tensor[T], fwd, gradSlot func(*Tensor[T]) (*Tensor[T], error)) ([]*Tensor[T], error) {
	if !graphingBackward() {
		ga, err := fwd(g)
		return []*Tensor[T]{ga}, err
	}
	ga, err := Custom[T](name, []*Tensor[T]{g, x},
		func() (*Tensor[T], error) { return fwd(g) },
		func(g2, _ *Tensor[T]) ([]*Tensor[T], error) {
			gm, err := gradSlot(g2)
			return []*Tensor[T]{gm, nil}, err
		})
	return []*Tensor[T]{ga}, err
}

// expandDimsBack is the recorded inverse of a dims-reduction (torch
// sum.dim_IntList backward = unsqueeze the grad at each summed dim, then
// broadcast to the source shape via ones). Values are exact copies of g's
// elements, matching raw sumToShape's expansion branch bit-for-bit.
func expandDimsBack[T DType](g *Tensor[T], sizes []int, dims []int) (*Tensor[T], error) {
	r := g
	for _, d := range dims {
		u, err := r.Unsqueeze(d)
		if err != nil {
			return nil, err
		}
		r = u
	}
	if !slices.Equal(r.Impl.Sizes, sizes) {
		ones, err := Ones[T](sizes...)
		if err != nil {
			return nil, err
		}
		return r.Mul(ones)
	}
	return r, nil
}
