package gpu

import (
	"fmt"
	"io"
	"math"
	"os"
	"sync"
	"time"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// GPU 分发实现：root 算子（MatMul/Add/Relu/MseLoss/optim.SGD）经
// gotorch.GPUHook 钩到此处。任一操作数驻留即接手（宿主操作数自动
// H2D 暂存）；驻留但不支持 → error（不漏进读 Data 的 CPU 内核）。
//
// 驻留 fallback 约定：新增驻留算子（含宿主 round-trip 类 fallback）时，
// 前向与 backward 两条路都必须过 hook——backward 闭包必须显式处理
// g.Impl.Dev != nil 分支（训练链上游 loss 产驻留梯度），且测试须覆盖
// 「上游产驻留梯度」的链式场景。仅 Backward(host seed) 的测试不算数：
// host seed 不经过驻留路径，初次 Backward(nil) 之外的真实训练链会 panic
// （upsample round-trip 初版即漏于此）。

func init() {
	// debug 面镜像：gotorch.SetTrace 写下的区域掩码同步到 internal/gpu
	//（后者不得反向 import gotorch 包——import cycle；单点注册）。
	gotorch.SetTracePropagator(func(a gotorch.TraceArea) { igpu.SetTraceAreas(igpu.TraceArea(a)) })
	// 诊断 sink 镜像：internal/gpu 的聚合/生命周期行走 gotorch 统一 sink。
	igpu.SetSinkGetter(func() io.Writer { return gotorch.DebugSink() })
	// 窗口联动：SetDebugSteps 进窗自动启用 launch journal（深查模式），
	// 出窗恢复——容量取用户显式设定（journalUserCap，0=默认 64）。
	gotorch.SetWindowJournalHooks(
		func() { igpu.SetLaunchJournal(journalCapForWindow()) },
		func() { igpu.SetLaunchJournal(journalUserCap) },
	)
	// DebugOn bundle GPU 侧接线：开=watchdog 60s + journal 64 + leak
	// alarm 8MiB/step + alloc 聚合行；关=全关归零。四件事后设施默认随
	// bundle 在——收益在用户不知道需要它的时候。
	gotorch.SetDebugBundleHooks(
		func() {
			igpu.SetWatchdog(60 * time.Second)
			igpu.SetLaunchJournal(journalCapForWindow())
			SetLeakAlarm(8)
			igpu.SetAllocSummary(true)
		},
		func() {
			igpu.SetWatchdog(0)
			igpu.SetLaunchJournal(0)
			SetLeakAlarm(0)
			igpu.SetAllocSummary(false)
		},
	)
	gotorch.RegisterGPUHook(wrapHookForDebug(&gotorch.GPUDispatch{
		ResidentFromHost: Resident,
		FetchToHost:      Fetch,
		MatMul:           dispatchMM,
		Add:              dispatchAdd,
		Relu:             dispatchRelu,
		MseLoss:          dispatchMSE,
		SGDStep:          dispatchSGD,
		Unary:            dispatchUnary,
		LeakyRelu:        dispatchLeakyRelu,
		Binary:           dispatchBinary,
		SoftmaxLastDim:   dispatchSoftmax,
		DropoutTrain:     dispatchDropout,
		LayerNorm:        dispatchLayerNorm,
		GroupNorm:        dispatchGroupNorm,
		Embedding:        dispatchEmbedding,
		IndexSelect:      dispatchIndexSelect,
		RMSNorm:          dispatchRMSNorm,
		ElemLoss:         dispatchElemLoss,
		Reduce:           dispatchReduce,
		ClampMin:         dispatchClampMin,
	}))
}

// hookTraceOn reports the per-op dispatch trace switch (AreaHook).
func hookTraceOn() bool { return gotorch.TraceOnPkg(gotorch.AreaHook) }

// tracefDispatch prints one dispatch trace line to stderr (AreaHook).
func tracefDispatch(op string, kv ...any) {
	fmt.Fprintf(os.Stderr, "TRACE %s %s\n", op, gotorch.KVLine(kv...))
}

// wrapHookForDebug wraps dispatch entries with the unified AreaHook trace
// tap — one registration point replaces the per-site env guards. Residency
// renders as the `@gpu`/`@cpu` tensor tag, not bare bools.
func wrapHookForDebug(h *gotorch.GPUDispatch) *gotorch.GPUDispatch {
	w := *h
	w.SyncHook = func() error { return igpu.Sync() }
	if h.MatMul != nil {
		inner := h.MatMul
		w.MatMul = func(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
			if hookTraceOn() {
				tracefDispatch("MM", "in0", tagDev(a), "in1", tagDev(b), "shape", fmt.Sprintf("%v·%v", a.Impl.Sizes, b.Impl.Sizes))
			}
			return inner(a, b)
		}
	}
	if h.Add != nil {
		inner := h.Add
		w.Add = func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
			if hookTraceOn() {
				tracefDispatch("Add", "in0", tagDev(x), "in1", tagDev(y), "shape", fmt.Sprintf("%v·%v", x.Impl.Sizes, y.Impl.Sizes))
			}
			return inner(x, y)
		}
	}
	return &w
}

// tagDev is the @gpu|@cpu residency tag for hook trace lines.
func tagDev(t *gotorch.Tensor[float32]) string {
	if t.Impl.Dev != nil {
		return "@gpu"
	}
	return "@cpu"
}

// layout 分类驻留张量的存储布局。
const (
	layContig    = 0 // 行主连续
	layTranspose = 1 // 2D 转置视图（strides 交换、offset 0）
)

func devLayout(t *gotorch.Tensor[float32]) (int, error) {
	if t.Impl.Contig {
		if t.Impl.Offset != 0 {
			// 连续 offset 视图（Narrow）：igemm 基址须加 offset——统一
			// 报错走 contiguize 物化路径，避免静默读错存储段
			return -1, nil
		}
		return layContig, nil
	}
	s, st := t.Impl.Sizes, t.Impl.Strides
	if len(s) == 2 && t.Impl.Offset == 0 && st[0] == 1 && st[1] == s[0] {
		return layTranspose, nil
	}
	return -1, fmt.Errorf("%w: unsupported device layout %v/%v", ErrUnsupported, s, st)
}

// stageCache 捕获准备期宿主常量的驻留暂存缓存：测量遍（H2D 合法）把
// 宿主张量上传一次并留存宿主字节副本，捕获遍按内容键命中后 D2D 拷入
// arena——图回放读取稳定指针，宿主常量零逐 iter H2D。键 = 形状签名
// + 数据 FNV64（MulS 标量等每 iter 新建的张量按内容复用）；捕获遍命中
// 还须字节逐一对账（防 hash 碰撞错值——错值红线）。仅 AllocSession 期
// 读写，逐算子/训练路径零影响；每个 CaptureGraph 会话清空重建。
var stageCache sync.Map // stageKey → stageEntry

type stageKey struct {
	shape string
	hash  uint64
}

type stageEntry struct {
	buf  *igpu.Buffer
	host []float32
}

func stageCacheKey(t *gotorch.Tensor[float32]) (stageKey, []float32, bool) {
	impl := t.Impl
	data := impl.Data
	if impl.Offset != 0 || len(data) < impl.Offset+impl.Numel {
		// offset 视图/存储形态非平凡：不复用（走常规 Resident）
		return stageKey{}, nil, false
	}
	vals := data[impl.Offset : impl.Offset+impl.Numel]
	h := uint64(14695981039346656037)
	for _, v := range vals {
		bits := math.Float32bits(v)
		for _, b := range [4]byte{byte(bits), byte(bits >> 8), byte(bits >> 16), byte(bits >> 24)} {
			h ^= uint64(b)
			h *= 1099511628211
		}
	}
	return stageKey{fmt.Sprint(impl.Sizes, impl.Strides), h}, vals, true
}

// stageCacheReset 会话开始前清空（由 CaptureGraph 调用）。
func stageCacheReset() { stageCache.Range(func(k, _ any) bool { stageCache.Delete(k); return true }) }

// stageCached 捕获准备期的宿主常量驻留：测量遍 H2D 上传并留存字节副本；
// 捕获遍按内容键命中且字节对账一致后 D2D 拷入 arena。返回 nil 表示非
// 会话期 / 未命中 / 字节不符（走常规 Resident 或显式捕获失败）。
func stageCached(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	active, measuring := igpu.AllocSessionState()
	if !active {
		return nil, nil
	}
	key, vals, ok := stageCacheKey(t)
	if !ok || len(vals) > 1<<20 {
		return nil, nil
	}
	if measuring {
		if e, loaded := stageCache.Load(key); loaded && floatEq(e.(stageEntry).host, vals) {
			// 内容重复（同常量多用点）：复用已上传缓冲
			return residentWrap(t.Impl.Sizes, e.(stageEntry).buf), nil
		}
		r, err := Resident(t)
		if err != nil {
			return nil, err
		}
		stageCache.Store(key, stageEntry{r.Impl.Dev, append([]float32(nil), vals...)})
		return r, nil
	}
	// 捕获遍：命中且字节对账一致才可 D2D 入 arena；否则显式失败。
	if e, loaded := stageCache.Load(key); loaded {
		en := e.(stageEntry)
		if !floatEq(en.host, vals) {
			return nil, fmt.Errorf("%w: staged host constant changed between measure and capture (gpu: op illegal)", ErrUnsupported)
		}
		b, err := igpu.NewBuffer(uint64(t.Impl.Numel) * 4) // arena
		if err != nil {
			return nil, err
		}
		if err := igpu.D2D(b.Ptr(), en.buf.Ptr(), uint64(t.Impl.Numel)*4); err != nil {
			b.Free()
			return nil, err
		}
		return residentWrap(t.Impl.Sizes, b), nil
	}
	return nil, nil
}

func floatEq(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// residentWrap 以连续行主呈现已驻留缓冲。
func residentWrap(sizes []int, b *igpu.Buffer) *gotorch.Tensor[float32] {
	impl := &gotorch.TensorImpl[float32]{Dev: b}
	// 尺寸复制自合法张量，不会失败。
	_ = impl.SetSizesAndStrides(sizes, nil)
	return &gotorch.Tensor[float32]{Impl: impl}
}

// stage 返回驻留副本：已驻留原样返回；宿主张量 H2D（数据侧，不建图；
// 参与梯度的宿主张量不支持——参数须先行驻留）。
func stage(t *gotorch.Tensor[float32], what string) (*gotorch.Tensor[float32], error) {
	if t.Impl.Dev != nil {
		// 2D 转置视图留给 devLayout（nn.Linear w.T()）；strided 与
		// Offset≠0 视图（Narrow 段）显式物化——内核 Ptr()/归约假设
		// 连续且从段基址读
		if t.Impl.Offset != 0 || (!t.Impl.Contig && !(len(t.Impl.Sizes) == 2 && t.Impl.Strides[0] == 1 && t.Impl.Strides[1] == t.Impl.Sizes[0])) {
			c := t.CloneImpl()
			return &gotorch.Tensor[float32]{Impl: c}, nil
		}
		return t, nil
	}
	if t.Impl.RequiresGrad || t.Impl.GradFn != nil {
		return nil, fmt.Errorf("%w: %s: host tensor requiring grad (make params resident first)", ErrUnsupported, what)
	}
	if c, err := stageCached(t); c != nil || err != nil {
		return c, err
	}
	return Resident(t)
}

// dispatchMM 2D·2D：B 允许转置视图（nn.Linear 的 w.T()）。
// 反向按布局映射 GEMM trans 组合：dA = g·opB(B)、dB = opA(A)·g，
// 转置视图的梯度以转置视图回传（叶子拿到正确物理布局）。
func dispatchMM(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	if a.Impl.Dev == nil && b.Impl.Dev == nil {
		return nil, false, nil
	}
	if len(a.Impl.Sizes) >= 3 || len(b.Impl.Sizes) >= 3 {
		if out, handled, err := dispatchMMBatched(a, b); handled {
			return out, handled, err
		}
	}
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	if len(as) != 2 || len(bs) != 2 || as[1] != bs[0] {
		return nil, true, fmt.Errorf("%w: gpu MM needs 2D (m,k)·(k,n), got %v·%v", ErrUnsupported, as, bs)
	}
	aR, err := stage(a, "MM a")
	if err != nil {
		return nil, true, err
	}
	bR, err := stage(b, "MM b")
	if err != nil {
		return nil, true, err
	}
	la, err := devLayout(aR)
	if err != nil {
		return nil, true, err
	}
	lb, err := devLayout(bR)
	if err != nil {
		return nil, true, err
	}
	m, k, n := as[0], as[1], bs[1]
	tA, tB := la == layTranspose, lb == layTranspose
	if tA {
		// a 转置布局（物理 (k,m)）：forward/bwd 的 dB 路径在此布局上有
		// 未修的数值/指针缺陷（parity sweep mm transpose dB 全元素错钉
		// 104/106）——诚实拒绝，待内核修复；nn.Linear 路径仅用 tB 不受
		// 影响（红线：拒绝静默错值）。
		return nil, true, fmt.Errorf("%w: gpu MM transposed-A layout pending kernel fix (mm transpose dB)", ErrUnsupported)
	}
	ig := func(a2, b2, c *gotorch.Tensor[float32], mm, nn, kk int, ta, tb bool) error {
		if a2.Impl.Dev == nil || b2.Impl.Dev == nil || c.Impl.Dev == nil {
			return fmt.Errorf("%w: gpu MM operand not resident (a=%v b=%v)", ErrUnsupported, a2.Impl.Dev != nil, b2.Impl.Dev != nil)
		}
		return igemm(a2.Impl.Dev.Ptr(), b2.Impl.Dev.Ptr(), c.Impl.Dev.Ptr(), mm, nn, kk, ta, tb)
	}
	out, err := gotorch.Record("gpu.MatMul", []*gotorch.Tensor[float32]{a, b},
		func() (*gotorch.Tensor[float32], error) {
			o, err := newResident(m*n, m, n)
			if err != nil {
				return nil, err
			}
			if err := ig(aR, bR, o, m, n, k, tA, tB); err != nil {
				return nil, err
			}
			return o, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			ga, err := newResident(m*k, m, k)
			if err != nil {
				return nil, err
			}
			// dA = g·opB(B)：B 转置视图时物理 W(n,k) 直接乘；连续时取 transB
			if err := ig(g, bR, ga, m, k, n, false, !tB); err != nil {
				return nil, err
			}
			gb, err := newResident(k*n, k, n)
			if err != nil {
				return nil, err
			}
			if tB {
				// B 为 W(n,k)^T 视图：dW(n,k) = g^T·A，以转置视图回传 (k,n)
				dw, err := newResident(n*k, n, k)
				if err != nil {
					return nil, err
				}
				if err := ig(g, aR, dw, n, k, m, true, false); err != nil {
					return nil, err
				}
				if err := dw.Impl.SetSizesAndStrides([]int{k, n}, []int{1, k}); err != nil {
					return nil, err
				}
				gb = dw
			} else {
				// dB(k,n) = A^T·g
				if err := ig(aR, g, gb, k, n, m, true, false); err != nil {
					return nil, err
				}
			}
			return []*gotorch.Tensor[float32]{ga, gb}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// dispatchAdd 全同形或 (m,n)+(n) 行广播；反向 passthrough / 列归约。
func dispatchAdd(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil && y.Impl.Dev == nil {
		return nil, false, nil
	}
	if x.Impl.Dev == nil && x.Impl.Data == nil {
		panic(fmt.Sprintf("DIAG dispatchAdd x: Data-nil host tensor sizes=%v gradfn=%v", x.Impl.Sizes, x.Impl.GradFn != nil))
	}
	if y.Impl.Dev == nil && y.Impl.Data == nil {
		panic(fmt.Sprintf("DIAG dispatchAdd y: Data-nil host tensor sizes=%v gradfn=%v", y.Impl.Sizes, y.Impl.GradFn != nil))
	}
	xR, err := stage(x, "Add x")
	if err != nil {
		return nil, true, err
	}
	yR, err := stage(y, "Add y")
	if err != nil {
		return nil, true, err
	}
	xs, ys := xR.Impl.Sizes, y.Impl.Sizes
	var prog *igpu.Program
	numel := xR.Impl.Numel
	// suffixBcast: ys 右对齐补 1 后与 xs 全等（如 [1,C,N]+[C,N]）——
	// numel 相同，ModeFull 逐元素即正确（VM 广播 pickmode 同约定）
	suffixBcast := len(ys) <= len(xs) && x.Impl.Numel == y.Impl.Numel && func() bool {
		off := len(xs) - len(ys)
		for j, d := range ys {
			if xs[off+j] != d {
				return false
			}
		}
		return true
	}()
	switch {
	case y.Impl.Numel == 1:
		// 标量 y：ModeScalar 广播（dispatchBinary 的 scalar 分支，dy=0）
		return dispatchBinary("add", x, y)
	case len(ys) == 1 && len(xs) >= 2 && xs[len(xs)-1] == ys[0]:
		// 任意秩 + 末维广播（bias）
		prog = biasAddProgram(ys[0])
	case suffixBcast:
		prog = sameShapeOpProgram(igpu.OpAdd)
	case fmt.Sprint(xs) == fmt.Sprint(ys):
		prog = sameShapeOpProgram(igpu.OpAdd)
	default:
		// 首维广播（[1,C,A] + [B,C,A] 类）：块重复语义，
		// 与 dispatchBinary 的 bcast0 分支同内核（idx % numelIn）
		xs0, ys0 := x.Impl.Sizes, y.Impl.Sizes
		if len(xs0) == len(ys0) && len(xs0) >= 2 && (ys0[0] == 1 || xs0[0] == 1) &&
			xs0[0] != ys0[0] && func() bool {
			for j := 1; j < len(xs0); j++ {
				if xs0[j] != ys0[j] {
					return false
				}
			}
			return true
		}() {
			return dispatchBinary("add", x, y)
		}
		// 中间轴广播（[B,C,H,W] 上采样路 (b,c,hw)+(c,hw) 类）：y 物化成
		// x 形状后走同形加；dy = batch 维归约（ReduceSum 分块）
		if len(ys) == 2 && len(xs) == 3 && xs[1] == ys[0] && xs[2] == ys[1] &&
			xR.Impl.Contig && yR.Impl.Contig {
			yE, berr := yR.BroadcastTo(xR.Impl.Sizes...)
			if berr != nil {
				return nil, true, berr
			}
			yEx, aerr := stage(yE, "Add bcast-mid y")
			if aerr != nil {
				return nil, true, aerr
			}
			numel := xR.Impl.Numel
			out, rerr := gotorch.Record("gpu.Add:bcastMid", []*gotorch.Tensor[float32]{x, y},
				func() (*gotorch.Tensor[float32], error) {
					o, serr := newResident(numel, xR.Impl.Sizes...)
					if serr != nil {
						return nil, serr
					}
					if serr := launchBinary(sameShapeOpProgram(igpu.OpAdd), xR.Impl.Dev, yEx.Impl.Dev, o.Impl.Dev, numel); serr != nil {
						return nil, serr
					}
					return o, nil
				},
				func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
					gR2, serr := stage(g, "Add bcastMid grad")
					if serr != nil {
						return nil, serr
					}
					gy, serr := newResident(y.Impl.Numel, y.Impl.Sizes...)
					if serr != nil {
						return nil, serr
					}
					// dy = Σ over batch：[B, C*HW] 跨行（axis 0）归约 → [C*HW]
					if serr := igpu.ColReduceF32(gR2.Impl.Dev.Ptr(), gy.Impl.Dev.Ptr(), uint64(xR.Impl.Sizes[0]), uint64(y.Impl.Numel), igpu.ReduceSum); serr != nil {
						return nil, serr
					}
					return []*gotorch.Tensor[float32]{gR2, gy}, nil
				})
			if rerr != nil {
				return nil, true, rerr
			}
			return out, true, nil
		}
		// 其余广播形态（标量/尾维 mod）交 dispatchBinary 统一处理
		// （含 backward 归约）；不支持的形状在其内部显式报错。
		if out, handled, err := dispatchBinary("add", x, y); handled {
			return out, handled, err
		}
		return nil, true, fmt.Errorf("%w: gpu Add supports (m,n)+(n), same-shape 或标量/尾维广播, got %v+%v", ErrUnsupported, xs, ys)
	}
	if !xR.Impl.Contig {
		return nil, true, fmt.Errorf("%w: gpu Add x must be contiguous", ErrUnsupported)
	}
	out, err := gotorch.Record("gpu.Add", []*gotorch.Tensor[float32]{x, y},
		func() (*gotorch.Tensor[float32], error) {
			o, err := newResident(numel, xR.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(prog, xR.Impl.Dev, yR.Impl.Dev, o.Impl.Dev, numel); err != nil {
				return nil, err
			}
			return o, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// dx = g（广播/同形加对 x 均为 passthrough）；g 可为宿主 seed
			gR, err := stage(g, "Add grad")
			if err != nil {
				return nil, err
			}
			var gy *gotorch.Tensor[float32]
			if len(ys) == 1 && len(xs) >= 2 {
				gy, err = newResident(ys[0], ys[0])
				if err != nil {
					return nil, err
				}
				if err := igpu.ColReduceF32(gR.Impl.Dev.Ptr(), gy.Impl.Dev.Ptr(), uint64(numel/xs[len(xs)-1]), uint64(xs[len(xs)-1]), igpu.ReduceSum); err != nil {
					return nil, err
				}
			} else {
				gy = gR
			}
			return []*gotorch.Tensor[float32]{gR, gy}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// dispatchRelu 逐元素（1D/2D 连续）。
func dispatchRelu(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	out, err := Relu(x)
	return out, true, err
}

// dispatchMSE mean((x-y)²) 融合内核；Sum/None 回落 CPU（handled=false）。
func dispatchMSE(input, target *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	if input.Impl.Dev == nil && target.Impl.Dev == nil {
		return nil, false, nil
	}
	out, err := MSELoss(input, target)
	return out, true, err
}

// dispatchSGD 单参数原地更新：buf=nil 为 vanilla；buf 非 nil 为 momentum
// 路径（dampening=0 语义，torch sgd.py:366），wd 缩放与 nesterov 修正均
// 为一般逐元素规则（d=gs·g+wd·p；nesterov 时 d'=d+μ·buf'）。gs 为梯度
// 预缩放（clip_grad_norm_ 先缩 .grad 再 SGD，等价于缩 g 项）。
func dispatchSGD(p, buf *gotorch.Tensor[float32], lr, momentum, wd float64, nesterov bool, gs float64) (bool, error) {
	if p.Impl.Dev == nil {
		return false, nil
	}
	g := p.Impl.Grad
	if g == nil {
		return true, nil // 同 CPU 路径：无梯度跳过
	}
	if g.Impl.Dev == nil {
		return true, fmt.Errorf("%w: sgd grad must be device-resident", ErrUnsupported)
	}
	if buf == nil {
		prog := sgdProgram(float32(lr), float32(wd), float32(gs))
		if err := launchSGDMulti(prog, [2]*igpu.Buffer{p.Impl.Dev, g.Impl.Dev}); err != nil {
			return true, err
		}
		return true, nil
	}
	if buf.Impl.Dev == nil {
		return true, fmt.Errorf("%w: sgd momentum buffer must be device-resident", ErrUnsupported)
	}
	prog, err := momentumSGDProgram(float32(lr), float32(momentum), float32(wd), float32(gs), nesterov)
	if err != nil {
		return true, err
	}
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(p.Impl.Dev.Ptr())
	ptrs.InPtrs[1] = uint64(g.Impl.Dev.Ptr())
	ptrs.InPtrs[2] = uint64(buf.Impl.Dev.Ptr())
	ptrs.OutPtrs[0] = uint64(p.Impl.Dev.Ptr())
	ptrs.OutPtrs[1] = uint64(buf.Impl.Dev.Ptr())
	return true, igpu.LaunchElemVM(prog, &ptrs, uint64(p.Impl.Numel))
}

// momentumSGDProgram d=gs·g+wd·p；buf'=μ·buf+d；p'=p−lr·d'，d'=buf'+μ·buf'
// （nesterov，常量折算 lr·(1+μ)；torch 的 bg+μ·bg 两步式仅在寄存器预算内
// 且 gs==1&&wd==0 的既有验证形态保留）。首步 buf=g 的语义由零初始化 buf
// 代跑（μ·0+d=d，torch 首步 buf=d_p 逐位一致）。
// ElemVM 预算（16 寄存器/12 常量/48 指令）内构建，超限显式报错——
// builder 错误不可忽略：寄存器耗尽时会静默产出错值程序。
func momentumSGDProgram(lr, mu, wd, gs float32, nesterov bool) (*igpu.Program, error) {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0) // p
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0) // g
	b.SetInput(2, igpu.DTF32, igpu.ModeFull, 0, 0) // buf
	b.SetOutputDType(1, igpu.DTF32)
	rp, _ := b.LoadInput(0)
	rg, _ := b.LoadInput(1)
	rb, _ := b.LoadInput(2)
	cmu, _ := b.LoadConstF32(mu)
	build := func() (*igpu.Program, error) {
		// 既有验证形态（gs==1 && wd==0）：torch bg+μ·bg 两步式 nesterov，
		// 逐位保留
		if gs == 1 && wd == 0 {
			clr, err := b.LoadConstF32(lr)
			if err != nil {
				return nil, err
			}
			nb, err := b.Emit(igpu.OpMul, rb, cmu)
			if err != nil {
				return nil, err
			}
			bg, err := b.Emit(igpu.OpAdd, nb, rg)
			if err != nil {
				return nil, err
			}
			stepped, err := b.Emit(igpu.OpMul, bg, clr)
			if err != nil {
				return nil, err
			}
			if nesterov {
				mb, err := b.Emit(igpu.OpMul, bg, cmu)
				if err != nil {
					return nil, err
				}
				nd, err := b.Emit(igpu.OpAdd, bg, mb)
				if err != nil {
					return nil, err
				}
				if stepped, err = b.Emit(igpu.OpMul, nd, clr); err != nil {
					return nil, err
				}
			}
			pd, err := b.Emit(igpu.OpSub, rp, stepped)
			if err != nil {
				return nil, err
			}
			b.Store(0, pd)
			b.Store(1, bg)
			return b.Program()
		}
		// 扩展组合：寄存器预算内用折算常量（nesterov: lr·(1+μ)）
		cstep, err := b.LoadConstF32(lr)
		if err != nil {
			return nil, err
		}
		if nesterov {
			if cstep, err = b.LoadConstF32(lr * (1 + mu)); err != nil {
				return nil, err
			}
		}
		d := rg
		if gs != 1 {
			cgs, err := b.LoadConstF32(gs)
			if err != nil {
				return nil, err
			}
			if d, err = b.Emit(igpu.OpMul, rg, cgs); err != nil {
				return nil, err
			}
		}
		if wd != 0 {
			cwd, err := b.LoadConstF32(wd)
			if err != nil {
				return nil, err
			}
			wp, err := b.Emit(igpu.OpMul, rp, cwd)
			if err != nil {
				return nil, err
			}
			if d, err = b.Emit(igpu.OpAdd, d, wp); err != nil {
				return nil, err
			}
		}
		nb, err := b.Emit(igpu.OpMul, rb, cmu)
		if err != nil {
			return nil, err
		}
		bg, err := b.Emit(igpu.OpAdd, nb, d)
		if err != nil {
			return nil, err
		}
		step, err := b.Emit(igpu.OpMul, bg, cstep)
		if err != nil {
			return nil, err
		}
		pd, err := b.Emit(igpu.OpSub, rp, step)
		if err != nil {
			return nil, err
		}
		b.Store(0, pd)
		b.Store(1, bg)
		return b.Program()
	}
	return build()
}
