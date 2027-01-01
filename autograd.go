package gotorch

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"time"
)

// Autograd (docs/architecture/03-autograd.md): graph is same-dtype
// (Node[T DType]) so the whole chain stays type-assertion-free. The engine is
// a single-goroutine ready queue; no sync (AGENTS.md zero-dependency rule).

var (
	// ErrNoGradFn is returned by Backward on a tensor without a grad_fn
	// (PyTorch: "element 0 of tensors does not require grad").
	ErrNoGradFn = errors.New("gotorch: backward on a tensor that does not require grad")
	// ErrNonScalarSeed is returned when seed is omitted for a non-scalar
	// output (PyTorch only auto-creates a gradient for scalar results).
	ErrNonScalarSeed = errors.New("gotorch: only scalar outputs can be backwarded without an explicit seed")
	// ErrNonLeafSetGrad is returned when setting requires_grad on a
	// non-leaf tensor (PyTorch: "you can only change requires_grad flags
	// of leaf variables").
	ErrNonLeafSetGrad = errors.New("gotorch: requires_grad can only be set on leaf tensors")
)

// Node is one backward computation (PyTorch autograd::Node). Every op has
// a single output, so a node receives exactly one gradient and returns one
// gradient per input slot. Leaf != nil marks the leaf-exclusive
// AccumulateGrad node for that tensor.
type Node[T DType] struct {
	Name      string
	NextEdges []Edge[T] // one per input slot; gradients flow toward them
	Leaf      *Tensor[T]
	Out       *Tensor[T] // the tensor this node produced (nil on AccumulateGrad); hook lookup reads its gradHooks
	Apply     func(grad *Tensor[T]) ([]*Tensor[T], error)
	// Anomaly carries the record-time call stack (SetAnomaly(true)); read
	// by the backward engine when a node's gradient turns non-finite.
	Anomaly *anomalyNode
}

// Edge points at the node that produced this node's input. InputNr is that
// producer's output slot (always 0: every op is single-output, kept for
// fidelity with torch/csrc/autograd/edge.h).
type Edge[T DType] struct {
	Fn      *Node[T]
	InputNr uint32
}

// gradMode is package-level and single-goroutine by design (the engine
// runs on the caller's goroutine; no sync allowed).
var gradMode = true

// SetGradEnabled toggles graph recording globally.
func SetGradEnabled(v bool) { gradMode = v }

// IsGradEnabled reports whether graph recording is on.
func IsGradEnabled() bool { return gradMode }

// createGraph is the torch create_graph mode bit: while an engine run is
// active, record calls made from backward closures build a gradient graph
// (torch: backward(create_graph=True) makes the backward computation itself
// differentiable). Package-level set/restore per the gradMode/autocast
// precedent; single-goroutine.
var createGraph = false

// inBackward counts active engine runs (Backward/Grad; nesting-safe for a
// createGraph Grad inside another engine run). Backward closures' record
// calls use it to detect the backward phase.
var inBackward = 0

// SetCreateGraph toggles the torch create_graph mode: engine runs started
// while it is on keep a gradient graph (leaf .grad tensors carry grad_fn and
// can be backwarded/Grad'd again). It does not affect forward recording
// (gradMode rules there).
func SetCreateGraph(v bool) { createGraph = v }

// IsCreateGraph reports whether create_graph mode is on.
func IsCreateGraph() bool { return createGraph }

// graphingBackward reports whether a record call made from inside a backward
// closure should build a graph (engine run active && create_graph on). When
// an engine run is active with create_graph off, recorded ops degrade to the
// plain kernels — the zero-overhead first-order path.
func graphingBackward() bool { return inBackward > 0 && createGraph }

// NoGrad runs fn with recording disabled and restores the previous mode.
func NoGrad[V any](fn func() V) V {
	saved := gradMode
	gradMode = false
	defer func() { gradMode = saved }()
	return fn()
}

// SetRequiresGrad toggles the leaf grad flag; non-leaf tensors error
// (PyTorch semantics). Views of a leaf are separate impls and keep their own
// flag, matching the rule that view+inplace+grad is unsupported.
func (t *Tensor[T]) SetRequiresGrad(v bool) error {
	if t.Impl.GradFn != nil {
		return fmt.Errorf("%w: tensor has grad_fn %s", ErrNonLeafSetGrad, t.Impl.GradFn.Name)
	}
	t.Impl.RequiresGrad = v
	return nil
}

// Grad returns the accumulated gradient, nil until Backward runs (lazy, like
// PyTorch's grad_ before accumulation).
func (t *Tensor[T]) Grad() *Tensor[T] { return t.Impl.Grad }

// ZeroGrad resets the accumulated gradient to none (setToNone semantics:
// PyTorch's grad_.set_to_none(True) default). Setting to zero
// instead is not exposed yet.
func (t *Tensor[T]) ZeroGrad() { t.Impl.Grad = nil }

// requiresGradOf is the PyTorch criterion requires_grad = flag || grad_fn.
func RequiresGradOf[T DType](t *Tensor[T]) bool {
	return t.Impl.RequiresGrad || t.Impl.GradFn != nil
}

// record is the per-op autograd skeleton from VariableType.cpp, transcribed:
// 1) compute_requires_grad = GradMode && any input requires grad,
// 2) false → pure forward (zero graph overhead),
// 3) true → build the Node, save inputs/output in closures (SavedVariable
// equivalent), attach it as the output's grad_fn (rebase_history).
// Record is the profiler dispatch wrapper: profiling off (the default) adds
// a single bool comparison to the record hot path and calls the
// implementation directly (no closure/defer); profiling on pairs monotonic
// time.Now around the whole record call (flat table, nested records count
// their own rows too).
func Record[T DType](opName string, inputs []*Tensor[T], forward func() (*Tensor[T], error), backward func(grad, out *Tensor[T]) ([]*Tensor[T], error), jvp ...jvpRuleFn[T]) (*Tensor[T], error) {
	probe := profilerOn || debugActive() || anomalyMode
	if !probe {
		return recordImpl(opName, inputs, forward, backward, jvp...)
	}
	start := time.Now()
	var stack *anomalyNode
	if anomalyMode {
		stack = anomalyCapture()
	}
	out, err := recordImpl(opName, inputs, forward, backward, jvp...)
	if profilerOn {
		profAdd(opName, time.Since(start))
	}
	if debugActive() && err == nil {
		debugRecordLine(opName, inputs, out)
	}
	if anomalyMode && err == nil && out != nil && out.Impl.GradFn != nil {
		out.Impl.GradFn.Anomaly = stack
	}
	return out, err
}

func recordImpl[T DType](opName string, inputs []*Tensor[T], forward func() (*Tensor[T], error), backward func(grad, out *Tensor[T]) ([]*Tensor[T], error), jvp ...jvpRuleFn[T]) (*Tensor[T], error) {
	out, err := forward()
	if err != nil {
		return nil, err
	}
	// ONNX 导出 tracing：模式关闭时零开销（一次布尔比较），行为逐位不变；
	// 开启时前向已真实执行（trace 语义），这里只补捕获。
	if tracingMode {
		traceCapture(opName, inputs, out)
	}
	// forward-AD：先于建图门（切线传播独立于 requires_grad/gradMode），
	// 模式关闭零开销（一次整数比较）；带参算子经变参闭包覆盖注册表。
	var override jvpRuleFn[T]
	if len(jvp) > 0 {
		override = jvp[0]
	}
	if err := jvpPropagate(opName, inputs, out, override); err != nil {
		return nil, err
	}
	if !gradMode || !anyRequiresGrad(inputs) || (inBackward > 0 && !createGraph) {
		return out, nil
	}
	node := &Node[T]{Name: opName, NextEdges: make([]Edge[T], len(inputs))}
	for i, in := range inputs {
		switch {
		case in.Impl.GradFn != nil:
			node.NextEdges[i] = Edge[T]{Fn: in.Impl.GradFn}
		case in.Impl.RequiresGrad:
			// one AccumulateGrad per leaf (torch grad_accumulator): shared
			// so multi-branch leaves buffer+sum before firing once.
			if in.Impl.accumFn == nil {
				in.Impl.accumFn = newAccumNode(in)
			}
			node.NextEdges[i] = Edge[T]{Fn: in.Impl.accumFn}
		}
		// default: constant input, its gradient is dropped
	}
	node.Apply = func(g *Tensor[T]) ([]*Tensor[T], error) { return backward(g, out) }
	node.Out = out
	out.Impl.GradFn = node
	out.Impl.RequiresGrad = true
	return out, nil
}

// Custom is the exported graph-building entry for ops defined outside this
// package (the torch.autograd.Function pattern; nn uses it for
// log_softmax/batch_norm/conv2d kernels). Thin wrapper over record — the
// semantics are identical: forward runs first, the node is attached only
// when GradMode is on and some input requires grad, and backward receives
// (grad, savedOutput) returning one gradient per input slot (nil drops it).

// record is the package-internal spelling of Record (extension packages
// call Record directly); kept as a thin shell so the ~370 in-package call
// sites stay untouched.
func record[T DType](opName string, inputs []*Tensor[T], forward func() (*Tensor[T], error), backward func(grad, out *Tensor[T]) ([]*Tensor[T], error), jvp ...jvpRuleFn[T]) (*Tensor[T], error) {
	return Record(opName, inputs, forward, backward, jvp...)
}

func Custom[T DType](name string, inputs []*Tensor[T], forward func() (*Tensor[T], error), backward func(grad, out *Tensor[T]) ([]*Tensor[T], error)) (*Tensor[T], error) {
	return record(name, inputs, forward, backward)
}

// CustomJVP is Custom with a forward-AD rule override: same node contract,
// plus the tangent rule applied when a jvp frame reaches the node
// (extension packages attach rules to their Custom nodes; nn.Conv* 先例 —
// 线性算子切线 = 同核作用于切线)。
func CustomJVP[T DType](name string, inputs []*Tensor[T], forward func() (*Tensor[T], error), backward func(grad, out *Tensor[T]) ([]*Tensor[T], error), jvp func(inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error)) (*Tensor[T], error) {
	return record(name, inputs, forward, backward, jvp)
}

// anyRequiresGrad reports whether any input participates in the graph.
func anyRequiresGrad[T DType](inputs []*Tensor[T]) bool {
	return slices.ContainsFunc(inputs, requiresGradOf)
}

// newAccumNode builds the AccumulateGrad node: applying it adds the incoming
// gradient into the leaf's Grad, giving cross-Backward accumulation.
func newAccumNode[T DType](leaf *Tensor[T]) *Node[T] {
	return &Node[T]{
		Name: "AccumulateGrad",
		Leaf: leaf,
		Apply: func(g *Tensor[T]) ([]*Tensor[T], error) {
			// 梯度以连续布局落地：view 反向可能回传非连续视图，
			// 而 .grad 的读取（Data/Index）假定可寻址连续存储。
			g = g.Contiguous()
			// capture 遍（图链）的 leaf 梯度覆盖语义（AccumulateGrad 窗
			// 内覆盖——窗内 Backward 前 leaf.Grad 置 nil，Add 累积会
			// nil-deref；窗外 Add 累积，非窗常量在 nil 守卫内跳过）。
			if capturingGradWindow() {
				leaf.Impl.Grad = g
				return nil, nil
			}
			if leaf.Impl.Grad == nil {
				// 窗外首累积（torch set_to_none 后重累计语义）
				leaf.Impl.Grad = g
				return nil, nil
			}
			// create_graph：累计经 recorded Add，.grad 保留梯度图（可继续
			// 求导）；Add 内部 anyRequiresGrad 决定是否真建图（常数种子
			// 累计仍落常数，与 torch 一致）。
			if graphingBackward() {
				sum, err := leaf.Impl.Grad.Add(g)
				if err != nil {
					return nil, err
				}
				leaf.Impl.Grad = sum
				return nil, nil
			}
			if leaf.Impl.Grad.Impl.Dev != nil || g.Impl.Dev != nil {
				// 驻留梯度：走 Add 分发（保持驻留，SGDStep 依赖 Grad.Dev）
				sum, err := leaf.Impl.Grad.Add(g)
				if err != nil {
					return nil, err
				}
				leaf.Impl.Grad = sum
				return nil, nil
			}
			sum, err := binaryOp(nil, leaf.Impl.Grad, g, arith[T]().add)
			if err != nil {
				return nil, err
			}
			leaf.Impl.Grad = sum
			return nil, nil
		},
	}
}

// Backward runs the engine: count pending dependencies backwards from the
// output node, then execute a FIFO ready queue on the caller's goroutine.
// Node outputs are distributed along NextEdges; gradients for a node with
// several producers are buffered in notReady until its dependency count
// reaches zero (PyTorch engine's InputBuffer). Leaf gradients land in
// AccumulateGrad, accumulating into the leaf's Grad.
//
// Tensor grad hooks fire when the owning node is dequeued, with the
// buffered/seed gradient; a non-nil hook return replaces it for both the
// node's Apply and further propagation (torch 2.4 probes: hooks chain in
// registration order; a leaf's hook fires once with the accumulated sum and
// its return becomes .grad). A graph is never freed by Backward (its
// lifetime is the Tensor's — torch retain_graph semantics hold naturally),
// so repeated Backward calls re-run every node and re-fire every hook.
func (t *Tensor[T]) Backward(seed *Tensor[T]) error {
	root := t.Impl.GradFn
	if root == nil {
		return fmt.Errorf("%w: no grad_fn", ErrNoGradFn)
	}
	// steal 门代数快照：本轮开始时的分配代数——快照之后分配的驻留
	// 梯度为引擎本轮新产（无图外别名），notReady 合并点可流式收编。
	genBefore := uint64(0)
	if genSnapshotFn != nil {
		genBefore = genSnapshotFn()
	}
	// 死亡梯度缓冲延后归还：立即归还（并入点就地 Free）在跨节点别名
	// 场景会把仍被引用的驻留缓冲提前归还——同指针被后续 Alloc 复用
	// 即梯度静默污染（eager 多步训练发散实证）；Backward 尾部统一
	// 归还保留跨步显存收益，同窗别名风险消除。
	var pendingFree []*Tensor[T]
	defer func() {
		if len(pendingFree) == 0 {
			return
		}
		// 归还前全量同步：异步流的尾部 kernel 仍可能在写这些缓冲，
		// Free 后指针被下一步 Alloc 复用即数值污染（loss 震荡发散实证）。
		if GPUHook != nil && GPUHook.SyncHook != nil {
			if err := GPUHook.SyncHook(); err != nil {
				return
			}
		}
		for _, t := range pendingFree {
			freeGradBuffer(t)
		}
	}()
	if seed == nil {
		if t.Impl.Numel != 1 {
			return fmt.Errorf("%w: output has %d elements", ErrNonScalarSeed, t.Impl.Numel)
		}
		one, err := Ones[T](t.Impl.Sizes...)
		if err != nil {
			return err
		}
		seed = one
	} else if !slices.Equal(seed.Impl.Sizes, t.Impl.Sizes) {
		return fmt.Errorf("%w: seed %v for output %v", ErrShapeMismatch, seed.Impl.Sizes, t.Impl.Sizes)
	}

	// create_graph：先对整图做二阶可图化审计（名字白名单），不可图化算子
	// 在任何计算发生前干净报错（红线：拒绝静默错值）。
	if createGraph {
		if err := checkDoubleGrad(root); err != nil {
			return err
		}
	}
	// 引擎执行深度计数：闭包里的 record（含已建 forward 图节点的重放闭包）
	// 据此+createGraph 判定是否建梯度图。
	inBackward++
	defer func() { inBackward-- }()

	// 1) dependency counting: every edge into a node counts once — leaves
	// included, so a multi-branch leaf's AccumulateGrad (and its hooks) run
	// exactly once with the summed gradient, like torch's InputBuffer.
	deps := map[*Node[T]]int{}
	visited := map[*Node[T]]bool{}
	var walk func(n *Node[T])
	walk = func(n *Node[T]) {
		if visited[n] {
			return
		}
		visited[n] = true
		for _, e := range n.NextEdges {
			if e.Fn == nil {
				continue
			}
			deps[e.Fn]++
			if e.Fn.Leaf == nil {
				walk(e.Fn)
			}
		}
	}
	walk(root)

	// 2) ready queue execution.
	notReady := map[*Node[T]]*Tensor[T]{}
	queue := []*Node[T]{root}
	for len(queue) > 0 {
		n := queue[0]
		queue = queue[1:]
		g := seed
		if buf, ok := notReady[n]; ok {
			g = buf
			delete(notReady, n)
		}
		// tensor grad hooks fire on the node's incoming gradient, before
		// Apply; a non-nil return replaces it (torch post-hooks).
		if owner := n.hookOwner(); owner != nil && len(owner.Impl.gradHooks) > 0 {
			g = fireGradHooks(owner.Impl.gradHooks, g)
		}
		engineObserve("pre", n.Name, g)
		inGrads, err := n.Apply(g)
		engineObserve("post", n.Name, g)
		if err != nil {
			return err
		}
		if anomalyMode {
			if aerr := anomalyCheck(n, inGrads); aerr != nil {
				return aerr
			}
		}
		for i, ig := range inGrads {
			if ig == nil || i >= len(n.NextEdges) {
				continue
			}
			fn := n.NextEdges[i].Fn
			if fn == nil {
				continue
			}
			if buf, ok := notReady[fn]; ok {
				var sum *Tensor[T]
				var err error
				// steal 门（流式累加）：ig 是本轮 Backward 新产驻留梯度
				//（gen > 快照）且连续 → notReady 首入时收编 buf 为累加
				// 器（零拷贝），后续 AddInto dst 写——消灭 2k-1 份全量
				// 合并临时缓冲（capture 窗内显存峰值 22GB 实证）。
				// 门不过（旧产/别名风险/宿主/非连续/hook 未接）→ 原路径。
				f32buf, bufIsF32 := any(buf).(*Tensor[float32])
				f32ig, igIsF32 := any(ig).(*Tensor[float32])
				stealOK := bufIsF32 && igIsF32 &&
					buf.Impl.Dev != nil && ig.Impl.Dev != nil &&
					buf.Impl.Offset == 0 && buf.Impl.Contig && ig.Impl.Offset == 0 &&
					stealGate(uint64(buf.Impl.Dev.Ptr()), buf.Impl.Dev.Bytes(),
						uint64(ig.Impl.Dev.Ptr()), ig.Impl.Dev.Bytes(),
						ig.Gen(), genBefore, ig.Impl.Contig, genSnapshotFn != nil)
				// create_graph：缓冲和经 recorded Add（梯度图连通）；
				// steal 命中：buf += ig 就地累加（零新分配），sum=buf
				//（notReady 继续持有累加器）；门不过走原路径（正确性
				// 优先，steal 是优化非依赖）。
				switch {
				case graphingBackward():
					sum, err = buf.Add(ig)
				case stealOK:
					if err = GPUHook.AddInto(f32buf, f32ig); err != nil {
						return err
					}
					sum = buf
				case buf.Impl.Dev != nil || ig.Impl.Dev != nil:
					// 驻留梯度：走 Add 分发（GPU 钩子或 CPU 内核），
					// 宿主 binaryOp 遍历假定 Data 可寻址
					sum, err = buf.Add(ig)
				default:
					sum, err = binaryOp(nil, buf, ig, arith[T]().add)
				}
				if err != nil {
					return err
				}
				notReady[fn] = sum
				// 旧累加缓冲与被并入的分支梯度已死：显式归还（驻留走
				// 缓冲池——图驻留中间张量不再依赖 GC 时序回收，显存
				// 水位随步数累积的根源）。同指针无 Reuse 语义，仅池化。
				// 引擎显式梯度归还：notReady 累加和产出后，被并入的
				// 死亡缓冲立即归还（驻留走 internal/gpu 缓冲池语义的
				// 同流复用；ig==buf 别名去重、createGraph/Out 排除）
				if !graphingBackward() {
					if !stealOK {
						pendingFree = append(pendingFree, buf)
					}
					if ig != buf {
						pendingFree = append(pendingFree, ig)
					}
				}
			} else {
				notReady[fn] = ig
			}
			deps[fn]--
			if deps[fn] == 0 {
				queue = append(queue, fn)
			}
		}
	}
	return nil
}

// hookOwner returns the tensor whose gradHooks this node fires: the leaf on
// AccumulateGrad, otherwise the node's own output tensor.
func (n *Node[T]) hookOwner() *Tensor[T] {
	if n.Leaf != nil {
		return n.Leaf
	}
	return n.Out
}

// EngineObserver 引擎执行观察者：Backward 就绪队列每个节点 Apply 前后
// 调用（ev="pre"/"post"，name=算子名，g=流入该节点的梯度）。驻留张量
// 的 Dev buffer 指针即事件关联键——arena liveness 分析（capture 准备
// 遍）据此得出每个中间张量的 alloc→last-read 区间。nil（默认）=
// 单次函数指针比较，逐算子路径零开销。
var engineObserver func(ev, name string, g any)

// genSnapshotFn 返回全局分配代数当前值（internal/gpu 注入；nil 时
// 返回 0 = steal 门全关，回落 Add-sum 路径）。
var genSnapshotFn func() uint64

// SetGenSnapshot 注入代数快照函数（gotorch/gpu init 接线）。
func SetGenSnapshot(fn func() uint64) { genSnapshotFn = fn }

// capturingGradWindowFn capture 遍 Backward 的叶子梯度覆盖语义开关
// （internal/gpu 注入——窗内 AccumulateGrad 覆盖 leaf.Grad，窗外 Add 累积）。
var capturingGradWindowFn func() bool

// SetCapturingGradWindow 注入 capture 遍判定（gotorch/gpu init 接线）。
func SetCapturingGradWindow(fn func() bool) { capturingGradWindowFn = fn }

func capturingGradWindow() bool {
	return capturingGradWindowFn != nil && capturingGradWindowFn()
}

// stealGate 纯判定（可单测）：本轮新产（gen>快照）+ f32 驻留连续 +
// AddInto 已接线 + 与累加器存储区间不相交（别名排除——view 家族
// backward 返回源缓冲视图，区间相交时 dst 写 = 读写别名污染，
// V8nGPUGradParity normRel 0.44 全线回归实证）。参数为原始地址/
// 字节数（调用方从 Buffer.Ptr/Bytes 提取）。
func stealGate(bufLo, bufBytes, igLo, igBytes, igGen, genBefore uint64, igContig, wired bool) bool {
	if !wired || igGen <= genBefore || !igContig {
		return false
	}
	iHi := igLo + igBytes
	bHi := bufLo + bufBytes
	return iHi <= bufLo || bHi <= igLo
}

func SetEngineObserver(fn func(ev, name string, g any)) { engineObserver = fn }

func engineObserve(ev, name string, g any) {
	if engineObserver != nil {
		engineObserver(ev, name, g)
	}
}

// freeGradBuffer 引擎内部的死亡梯度缓冲显式归还：驻留 Impl.Dev 直接
// Free（internal/gpu 归池，同流复用）；宿主张量无驻留可归还。
// 池化语义 = 缓冲进池等复用，数据不再被引用是调用方契约（引擎在
// 累加和产出后调用；ig==buf 别名由调用方去重）。
func freeGradBuffer[T DType](t *Tensor[T]) {
	if t == nil || t.Impl.Dev == nil {
		return
	}
	// 叶子参数不可归还：某些节点 backward 返回的梯度直接引用参数
	//（bias 恒等类），误归还=销毁参数（Dev.Free + Data 原本 nil，
	// 参数壳化——后续 forward 读参数即垃圾/panic，训练发散实证）。
	if t.Impl.GradFn == nil {
		return
	}
	_ = t.Impl.Dev.Free()
	t.Impl.Dev = nil
}

// fireGradHooks chains the tensor's hooks over g in registration order; a
// nil return keeps the incoming (possibly in-place modified) gradient. A
// hook panic propagates out of Backward, like torch's hook exceptions.
func fireGradHooks[T DType](entries []*gradHookEntry[T], g *Tensor[T]) *Tensor[T] {
	for _, e := range entries {
		if e.gone {
			continue
		}
		if out := e.fn(g); out != nil {
			g = out
		}
	}
	return g
}

// sumToShape reduces grad to sizes by summing broadcast-expanded dims
// (PyTorch sum_to_size plus leading-dim sums, needed when batch broadcast
// raised the grad rank above the input's). Handles: extra leading dims
// summed out, size-1 dims accumulated, missing leading dims broadcast.
func sumToShape[T DType](g *Tensor[T], sizes []int) (*Tensor[T], error) {
	// GPU 驻留梯度漏进宿主折算（混合图：驻留算子梯度回传到 CPU 广播
	// 反向，如驻留 Relu → Expand）——先 D2H（round-trip fallback 惯例，
	// gpu/dispatch.go 头注释）。f32-only 与 gradToHost 同限。
	if g.Impl.Dev != nil {
		if gf, ok := any(g).(*Tensor[float32]); ok {
			if h, err := GPUHook.FetchToHost(gf); err == nil {
				g = any(h).(*Tensor[T])
			}
		}
	}
	if slices.Equal(g.Impl.Sizes, sizes) {
		return g, nil
	}
	gn, n := len(g.Impl.Sizes), len(sizes)
	if gn > n {
		// 挤掉多出的前导维（批广播来源）：逐维求和压回目标 rank。
		for range gn - n {
			var err error
			g, err = sumDim0(g)
			if err != nil {
				return nil, err
			}
		}
		return sumToShape(g, sizes)
	}
	for j := range g.Impl.Sizes {
		gd, td := g.Impl.Sizes[j], sizes[n-gn+j]
		if gd != 1 && td != 1 && gd != td {
			return nil, fmt.Errorf("%w: cannot sum grad %v to %v", ErrShapeMismatch, g.Impl.Sizes, sizes)
		}
	}
	out, err := Zeros[T](sizes...)
	if err != nil {
		return nil, err
	}
	acc := arith[T]().add
	if gn >= n {
		// g 秩不低于目标：枚举 g 每个逻辑位置，右对齐映射到输出槽位
		//（目标 size-1 与缺失维折 0），逐位置累加——广播展开的逆。
		// f64 累加、末端单次编码：槽内元素可达 1e5+，f32 顺序累加与
		// torch 成对求和的差在近零槽值上超 elemwise 容差（mul 广播
		// backward 对拍钉）。
		idx := make([]int, gn)
		accs := make([]float64, out.Impl.Numel)
		for v := range g.IterSeq() {
			off := 0
			mul := 1
			for i := n - 1; i >= 0; i-- {
				j := i - (n - gn)
				d := 0
				if j >= 0 && sizes[i] != 1 {
					d = idx[j]
				}
				off += d * mul
				mul *= sizes[i]
			}
			accs[off] += asFloat64(v)
			for i := gn - 1; i >= 0; i-- {
				idx[i]++
				if idx[i] < g.Impl.Sizes[i] {
					break
				}
				idx[i] = 0
			}
		}
		for p := range out.Impl.Numel {
			out.Impl.Data[p] = fromFloat64[T](accs[p])
		}
		return out, nil
	}
	// g 秩更低（如标量 loss 展开回去）：枚举输出每个位置，读取折 0 后
	// 的 grad 槽位——每个目标位置取同一个 grad 元素。
	idx := make([]int, n)
	for p := range out.Impl.Numel {
		goff := g.Impl.Offset
		for i := range n {
			j := i - (n - gn)
			if j < 0 || g.Impl.Sizes[j] == 1 {
				continue
			}
			goff += idx[i] * g.Impl.Strides[j]
		}
		out.Impl.Data[p] = acc(out.Impl.Data[p], g.Impl.Data[goff])
		for i := n - 1; i >= 0; i-- {
			idx[i]++
			if idx[i] < sizes[i] {
				break
			}
			idx[i] = 0
		}
	}
	return out, nil
}

// sumDim0 sums over dim 0 of t (the leading batch dim).
func sumDim0[T DType](t *Tensor[T]) (*Tensor[T], error) {
	if len(t.Impl.Sizes) == 0 {
		return nil, fmt.Errorf("%w: cannot reduce 0-dim further", ErrShapeMismatch)
	}
	return t.Sum(0)
}

// scatterExtreme scatters the scalar gradient onto the extremum element of
// t, zeros elsewhere (PyTorch max backward). 首现规则同 reduceKeepMinMax
// 探针钉值 fold（tie/NaN 取更小位置）。
func scatterExtreme[T DType](t, g *Tensor[T], wantMax bool) (*Tensor[T], error) {
	if t.Impl.Numel == 0 || g.Impl.Numel != 1 {
		return nil, fmt.Errorf("%w: scatter grad needs non-empty input and scalar grad", ErrShapeMismatch)
	}
	best := t.Impl.Data[t.Impl.Offset]
	flat := 0
	i := 0
	for v := range t.IterSeq() {
		if (wantMax && argMaxBeats(v, best)) || (!wantMax && argMinBeats(v, best)) {
			best, flat = v, i
		}
		i++
	}
	out, err := Zeros[T](t.Impl.Sizes...)
	if err != nil {
		return nil, err
	}
	out.Impl.Data[flat] = g.Impl.Data[g.Impl.Offset]
	return out, nil
}

// --- 梯度旗标/句柄族 ---

// RequiresGradSet toggles the leaf grad flag (aten::requires_grad_;
// SetRequiresGrad 的薄壳映射，非 leaf 报错同 torch).
func RequiresGradSet[T DType](t *Tensor[T], v bool) error { return t.SetRequiresGrad(v) }

// RequiresGradSet is the method form of RequiresGradSet.
func (t *Tensor[T]) RequiresGradSet(v bool) error { return t.SetRequiresGrad(v) }

// RetainGrad is a no-op (aten::retain_grad): 本仓库 backward 后梯度恒保留在
// 各节点上，无需 retain 旗标。torch 差异：requires_grad=False 的张量调用
// retain_grad 会报错，本壳不设防（doc-only divergence）。
func (t *Tensor[T]) RetainGrad() {}

// RetainGrad is the function form of (*Tensor[T]).RetainGrad.
func RetainGrad[T DType](t *Tensor[T]) {}

// RetainsGrad reports the torch retains_grad flag (aten::retains_grad;
// 探针：leaf 恒 False、retain 过的非 leaf True). 本仓库非 leaf 梯度总保留，
// 故非 leaf → True（torch 未 retain 的非 leaf 为 False——doc 差异）。
func (t *Tensor[T]) RetainsGrad() bool { return !t.IsLeaf() }

// RetainsGrad is the function form of (*Tensor[T]).RetainsGrad.
func RetainsGrad[T DType](t *Tensor[T]) bool { return t.RetainsGrad() }

// SetData points t's logical tensor at src's content (aten::set_data; Set_
// 薄壳). torch set_data/set_ 交换底层 Storage（self.data_ptr == src.data_ptr
// 而 self 的旧视图保留旧 storage）——本仓库无 storage 对象，语义=内容拷贝+
// 形状替换（Set_ 先例，doc 差异）；图内张量沿 Set_ 的守卫拒绝。
func SetData[T DType](t, src *Tensor[T]) (*Tensor[T], error) { return t.Set_(src) }

// SetData is the method form of SetData.
func (t *Tensor[T]) SetData(src *Tensor[T]) (*Tensor[T], error) { return t.Set_(src) }

// requiresGradOf is the package-internal spelling of RequiresGradOf.
func requiresGradOf[T DType](t *Tensor[T]) bool { return RequiresGradOf(t) }

// --- 梯度钩子族（torch.Tensor.register_hook）---

// HookHandle removes one grad hook; Remove is idempotent (torch 2.4 探针:
// double remove 不报错). Handles are not tied to the tensor's dtype.
type HookHandle struct {
	remove func()
}

// Remove unregisters the hook; the hook no longer fires on later Backward
// runs. Safe to call multiple times.
func (h *HookHandle) Remove() {
	if h != nil && h.remove != nil {
		h.remove()
		h.remove = nil
	}
}

// RegisterHook attaches hook to t's gradient (torch register_hook; 探针钉值
// 见 grad_hooks_test.go): it fires when t's node is dequeued in Backward —
// non-leaf: once per run with the incoming (buffered) gradient, before the
// node's Apply; leaf: once per run with the final accumulated sum, and the
// hook's return becomes .grad. Hooks chain in registration order; a non-nil
// return replaces the gradient for Apply and further propagation, nil keeps
// it (in-place edits inside the hook then propagate). A hook panic aborts
// Backward and unwinds to the caller (torch raises out of backward). Hooks
// live on TensorImpl, fire only on the engine goroutine, and are never
// serialized.
func (t *Tensor[T]) RegisterHook(hook func(*Tensor[T]) *Tensor[T]) *HookHandle {
	entry := &gradHookEntry[T]{fn: hook}
	t.Impl.gradHooks = append(t.Impl.gradHooks, entry)
	return &HookHandle{remove: func() { entry.gone = true }}
}

// --- 梯度裁剪族（torch.nn.utils.clip_grad_norm_，root 放置：仓内 nn 只是
// module 层，utils 类顶层函数照 reduce/stats 先例落 root）---

// ErrNonFiniteGrad is returned by ClipGradNormWith under errorIfNonfinite
// when the total norm is NaN or ±Inf (torch RuntimeError message).
var ErrNonFiniteGrad = errors.New("gotorch: the total norm of gradients is non-finite")

// ClipGradNorm scales params' gradients in place so their joint L2 norm
// does not exceed maxNorm (torch.nn.utils.clip_grad_norm_ defaults:
// normType=2, errorIfNonfinite=false) and returns the total norm measured
// before clipping. Params whose Grad is nil are skipped (torch set_to_none
// reduction); an empty list or all-nil grads return 0.
func ClipGradNorm[T DType](params []*Tensor[T], maxNorm float64) (float64, error) {
	return ClipGradNormWith(params, maxNorm, 2, false)
}

// ClipGradNormWith is ClipGradNorm with explicit normType (positive number,
// or +Inf/-Inf for max/min-abs) and the errorIfNonfinite guard. Semantics
// pinned against torch 2.4 (probe in grad_hooks_test.go): total norm is
// joint over all params' grads; clipCoef = maxNorm/(total+1e-6) applies only
// when clipCoef < 1 (total == maxNorm still rescales by m/(m+1e-6)); NaN
// grads yield NaN total and, like torch, leave grads untouched (NaN < 1 is
// false); +Inf total gives coef 0 (grads ×0 → Inf slots become NaN, IEEE).
func ClipGradNormWith[T DType](params []*Tensor[T], maxNorm, normType float64, errorIfNonfinite bool) (float64, error) {
	if normType <= 0 && !math.IsInf(normType, -1) {
		return 0, fmt.Errorf("%w: clip norm type %v (need > 0 or ±Inf)", ErrShapeMismatch, normType)
	}
	sum := 0.0
	maxAbs := 0.0
	minAbs := math.Inf(1)
	anyGrad := false
	for _, p := range params {
		g := p.Impl.Grad
		if g == nil {
			continue
		}
		anyGrad = true
		for v := range g.IterSeq() {
			a := math.Abs(asFloat64(v))
			switch {
			case math.IsInf(normType, 1):
				if a > maxAbs {
					maxAbs = a
				}
			case math.IsInf(normType, -1):
				if a < minAbs {
					minAbs = a
				}
			default:
				sum += math.Pow(a, normType)
			}
		}
	}
	var total float64
	switch {
	case math.IsInf(normType, 1):
		total = maxAbs
	case math.IsInf(normType, -1):
		if anyGrad {
			total = minAbs
		}
	default:
		total = math.Pow(sum, 1/normType)
	}
	if errorIfNonfinite && (math.IsInf(total, 0) || math.IsNaN(total)) {
		return total, fmt.Errorf("%w: norm %v of order %v (torch error_if_nonfinite)", ErrNonFiniteGrad, total, normType)
	}
	clipCoef := maxNorm / (total + 1e-6)
	if clipCoef < 1 {
		for _, p := range params {
			if p.Impl.Grad == nil {
				continue
			}
			ng, err := p.Impl.Grad.MulS(fromFloat64[T](clipCoef))
			if err != nil {
				return total, err
			}
			p.Impl.Grad = ng
		}
	}
	return total, nil
}
