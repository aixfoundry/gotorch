package gpu

// 训练链 CUDA Graph（fwd 图 + bwd 图，每步两次 graphLaunch）：
//
//	fwd 图   x(驻留) → 若干驻留输出（ForwardTrain 的 box/cls）
//	宿主段   assigner 按设计在窗外（D2H 读输出、算 target、H2D 回传——
//	         目标写进调用方持有的驻留缓冲，同指针逐 iter 覆盖）
//	bwd 图   box/cls + 驻留 targets → loss 链 + total.Backward → 叶子梯度
//	         （AccumulateGrad 捕获遍以 Grad=nil 录得赋值内核 + arena 常驻
//	          梯度指针；每步重放覆写——图路径梯度不跨步累积，训练循环
//          须每步 Step，等价 acc=1）
//
// 与推理 CaptureGraph 同约定：暖机测量遍（H2D 合法、stageCache 计容）→
// arena 捕获遍（指针稳定、同步禁忌）。失败显式报错，回退归调用方。

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"time"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// allowMissingLeaves：capture 窗内 Backward 后 Grad 仍为 nil 的叶子
// 处置——false（默认）显式报错（fail-fast：缺梯度应该响，torch 语义）；
// true 豁免（跳过该叶的梯度槽写与 SyncGrads 挂钩，warn 落
// AreaTrainGraph 可查）。豁免是用户决定（当前 v8n 有 1 叶 capture
// 窗内分支梯度 drop 待查根因，豁免保持可用）。
var allowMissingLeaves bool

// AllowMissingLeaves 设置 nil-Grad 叶子豁免（须在 CaptureTrainGraph
// 前调用；false = 缺梯度叶子显式报错）。
func AllowMissingLeaves(v bool) { allowMissingLeaves = v }

// TrainGraph 一对已实例化的训练链执行图（fwd + bwd）及其 arena 输出。
type TrainGraph struct {
	fwd       *igpu.GraphExec
	bwd       *igpu.GraphExec
	in        *igpu.Buffer // x 的捕获缓冲
	inBytes   uint64
	outs      []*gotorch.Tensor[float32] // fwd 图输出（arena 常驻，回放原地刷新）
	total     *gotorch.Tensor[float32]   // bwd 图 total（arena 常驻，回放原地刷新）
	slots     []*igpu.Buffer             // 叶子梯度常驻槽（进程生命周期）
	leaves    []*gotorch.Tensor[float32] // 叶子（参数）——SyncGrads 重挂 Grad 用
	wraps     []*gotorch.Tensor[float32] // 槽的驻留视图
	gradSeen  []bool                     // 本步产生了梯度的叶子（SyncGrads 挂钩依据）
	leafArena []igpu.DevicePtr           // 每叶子本步梯度的 arena 地址（SyncGrads D2D 源）
}

// ZeroGrad 图路径 no-op：梯度槽由回放内核覆盖（零累积 acc=1），
// opt.ZeroGrad 会切断引用——调本方法替代（语义等价 no-op）。
func (tg *TrainGraph) ZeroGrad() {}

// SyncGrads 把本步产生了梯度的叶子 Grad 重挂到常驻槽（dispatchSGD 的
// set_to_none 清 nil 之后、opt.Step 之前调用——图链调用序：
// StepFwd → StepBwd → SyncGrads → opt.Step → opt.ZeroGrad）。
// 无梯度叶子保持 nil：SGD 按 grad==None 语义跳过（torch 对齐），不产生
// 旧槽值的错误更新。
func (tg *TrainGraph) SyncGrads() error {
	for i := range tg.leaves {
		if !tg.gradSeen[i] {
			continue
		}
		// arena 梯度 → 常驻槽（窗外阻塞 D2D，回放刚写完 arena）。
		if err := igpu.D2D(tg.slots[i].Ptr(), tg.leafArena[i],
			uint64(tg.leaves[i].Impl.Numel)*4); err != nil {
			return err
		}
		tg.leaves[i].Impl.Grad = tg.wraps[i]
	}
	return nil
}

// trainGraphTrace AreaTrainGraph 开启时打印捕获训练链阶段行。
func trainGraphTrace(format string, args ...any) {
	if gotorch.TraceOnPkg(gotorch.AreaTrainGraph) {
		fmt.Fprintf(os.Stderr, "TRACE traingraph "+format+"\n", args...)
	}
}

// CaptureTrainGraph 捕获训练链两段图。forward(x) 返回驻留中间输出；
// bwdSeg 在捕获窗内以驻留 outs + 驻留 targets 跑 loss 链并 total.Backward
// （seed nil = 标量 ones）。caller 契约：
//   - bwdSeg 内除 outs 外的全部常量输入必须是调用方预建驻留缓冲
//     （同指针逐 iter 覆盖，窗外 H2D）；
//   - Backward 前所有叶子 Grad 为 nil（零累积；图路径每步 Step）。
//
// leaves 为可训练叶子（模型参数）列表——必传。图路径的梯度写回是
// 内核化的：bwd 窗内 Backward 后每个叶子的梯度（arena 常驻缓冲）被
// Copy 内核拷入进程生命周期常驻槽，leaf.Grad 恒指向槽；窗外
// opt.Step 读槽更新参数，回放时 Copy 覆盖槽（零累积 acc=1 语义，
// 图路径约定——不要调 opt.ZeroGrad，它会切断 leaf.Grad→槽引用）。
//
// 返回 total 为 bwd 图 arena 常驻标量（StepBwd 后读取）。
func CaptureTrainGraph(x *gotorch.Tensor[float32],
	forward func(*gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error),
	bwdSeg func(outs []*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error),
	leaves []*gotorch.Tensor[float32]) (*TrainGraph, error) {
	if err := igpu.Init(); err != nil {
		return nil, err
	}
	if x == nil || x.Impl.Dev == nil || !x.Impl.Contig || x.Impl.Offset != 0 {
		return nil, fmt.Errorf("%w: train graph input must be contiguous device-resident f32", ErrUnsupported)
	}
	stageCacheReset()
	liveReset()
	// ---- 测量遍：fwd + bwd 全链真实跑一遍（真实 Backward 逐算子消化
	// 梯度缓冲/cublas workspace/模块懒加载），两段各计容。liveness 模式
	// 逐分配登记 (size,序)——Free 打点回填 death，布局器给出压缩
	// offset（表模式 arena 的容量 = 峰值而非总和）。
	igpu.SetLivenessNoteAlloc(liveNoteAlloc)
	igpu.SetLivenessNoteUse(liveNoteUse)
	defer igpu.SetLivenessNoteAlloc(nil)
	defer igpu.SetLivenessNoteUse(nil)
	var outs []*gotorch.Tensor[float32]
	fwdBytes, err := igpu.MeasureAlloc(func() error {
		var e error
		outs, e = forward(x)
		return e
	})
	if err != nil {
		return nil, fmt.Errorf("train graph fwd warmup: %w", err)
	}
	if err := checkResidents("fwd warmup", outs); err != nil {
		return nil, err
	}
	if err := igpu.Sync(); err != nil {
		return nil, err
	}
	// fwd 测量遍产物仅作 bwd 测量遍的输入：跑完同步后立刻断引用 +
	// 强制回收（两轮测量分配都走真实路径，不丢弃会与 18GB arena 叠加
	// OOM）。捕获遍的产物才是常驻集。
	bwdBytes, err := func() (uint64, error) {
		b, e := igpu.MeasureAlloc(func() error {
			_, e := bwdSeg(outs)
			return e
		})
		if e != nil {
			return 0, fmt.Errorf("train graph bwd warmup: %w", e)
		}
		if e := igpu.Sync(); e != nil {
			return 0, e
		}
		return b, nil
	}()
	outs = nil
	runtime.GC()
	// finalizer 排空窗口：GC 标记的测量遍 Buffer 的 cuMemFreeAsync 在
	// finalizer goroutine 异步执行——与捕获窗重叠会挂驱动（stderr trace
	// 的毫秒级延迟实证可解，同等排空用 Sync+sleep 显式化）。GC 只标记
	// 不运行 finalizer；多轮 Gosched+短睡让它们跑完，Sync 保证驱动侧
	// 回收调用全部返回。
	for range 20 {
		runtime.Gosched()
		time.Sleep(10 * time.Millisecond)
	}
	if e := igpu.Sync(); e != nil {
		return nil, e
	}
	// 驱动侧窗前沉降：finalizer 的 cuMemFreeAsync 即使 Sync 后仍可能与
	// 开窗竞态（record window 内内核 launch 挂死，trace 打印的毫秒延迟
	// 实证掩盖竞态）——200ms 静默窗让驱动回收路径彻底退出。
	time.Sleep(200 * time.Millisecond)
	// ---- 捕获遍：fwd + bwd 双窗共享一个 bump arena（两窗产物互相引用、
	// 梯度缓冲大——独立 arena 翻倍显存 OOM）。arena 容量 = 两段测量之和；
	// liveness 模式 = 布局器压缩峰值（sum→peak），offset 表挂到 arena。
	res := liveLayout()
	fmt.Fprintf(os.Stderr, "INFO traingraph %s\n", liveReport(res))
	trainGraphTrace("allocating arena %.1f MiB", float64(fwdBytes+bwdBytes+arenaSlack)/(1<<20))
	arena, err := igpu.NewArenaForCapture(fwdBytes + bwdBytes + arenaSlack)
	if err != nil {
		return nil, err
	}
	// WinAlloc：capture 窗内分配（fwd+bwd 两窗全部）路由窗内专属区，
	// 容量 = 两段测量遍实测×1.1（精确预算，消除递增扩容峰值交错）。
	// 测量遍 liveness 布局表不再挂载：窗内 Backward 的 death 观测来自
	// finalizer 时机不可靠（stem conv 梯度 0 实证），压缩语义不成立。
	winMult := 1.5
	if m := os.Getenv("GOTORCH_WIN_CAP_MULT"); m != "" {
		if v, err := strconv.ParseFloat(m, 64); err == nil && v > 0 {
			winMult = v
		}
	}
	arena.SetWinCapacity(uint64(float64(fwdBytes+bwdBytes) / 2 * winMult * 2))
	trainGraphTrace("arena ok, capturing fwd")
	ge, err := igpu.CaptureShared(0, arena, func() error {
		var e error
		outs, e = forward(x)
		return e
	})
	trainGraphTrace("fwd capture done")
	if err != nil {
		_ = arena.Release()
		return nil, err
	}
	if err := checkResidents("fwd capture", outs); err != nil {
		e := ge.Free()
		_ = arena.Release()
		return nil, fmt.Errorf("%w (fwd freed: %v)", err, e)
	}
	// 窗间强制回收：测量遍产物此刻可被收集，其 Buffer finalizer 的
	// cuMemFreeAsync（默认流）会以 GLOBAL 捕获模式使任何开着的窗失效
	//（bwd 窗 layer0 STREAM_CAPTURE_INVALIDATED 实测）——必须在窗关闭
	// 间隙排空 finalizer。FreeOSMemory 的同步 finalizer 遍历会与驱动
	// 上下文死锁（finalizer 线程 cuMemFreeAsync），只用 runtime.GC。
	runtime.GC()
	// 窗间排空：GC 标记的 finalizer 异步跑 cuMemFreeAsync，开 bwd 窗前
	// 必须排完（fwd 窗同款处理；901 INVALIDATED 实证）。
	for range 20 {
		runtime.Gosched()
		time.Sleep(10 * time.Millisecond)
	}
	if e := igpu.Sync(); e != nil {
		return nil, e
	}
	// fwd 窗内入队的释放块真实归还（captureFreeQueue 排空——bwd 图引用
	// 的块全部在 arena 内（arenaOwned Free 不入队），排空安全）。
	igpu.DrainCaptureFrees()
	// ---- 捕获遍（bwd 图）：独立窗口录 loss 链 + 反向（共享 arena）。
	// 叶子常驻槽：进程生命周期（非 arena——arena 槽会与回放序内其它
	// 分配按测量遍语义复用，Grad 的图外引用对布局器不可见）。
	type leafSlot struct {
		t        *gotorch.Tensor[float32] // leaf（参数）
		slot     *igpu.Buffer             // 常驻梯度槽
		wrap     *gotorch.Tensor[float32] // 槽的驻留视图（SyncGrads 挂 leaf.Grad 用）
		arenaPtr igpu.DevicePtr           // 本步梯度的 arena 地址（Backward 后记录）
	}
	slots := make([]leafSlot, 0, len(leaves))
	gradSeen := make([]bool, len(leaves))
	for _, p := range leaves {
		numel := 1
		for _, d := range p.Impl.Sizes {
			numel *= d
		}
		b, err := igpu.NewBuffer(uint64(numel) * 4)
		if err != nil {
			ge.Free()
			_ = arena.Release()
			for _, s := range slots {
				_ = s.slot.Free()
			}
			return nil, fmt.Errorf("train graph grad slot: %w", err)
		}
		impl := &gotorch.TensorImpl[float32]{Dev: b}
		// 尺寸复制自合法张量，不会失败。
		_ = impl.SetSizesAndStrides(p.Impl.Sizes, nil)
		slots = append(slots, leafSlot{t: p, slot: b,
			wrap: &gotorch.Tensor[float32]{Impl: impl}})
	}
	var total *gotorch.Tensor[float32]
	gb, err := igpu.CaptureShared(0, arena, func() error {
		var e error
		// Backward 前 leaf.Grad 置 nil（零累积录制语义）。
		trainGraphTrace("pre-zero leaves x%d", len(slots))
		for _, s := range slots {
			s.t.Impl.Grad = nil
		}
		total, e = bwdSeg(outs)
		if e != nil {
			return e
		}
		// 梯度写回内核化：每个叶子的梯度（arena 常驻缓冲）Copy 进常驻
		// 槽——内核进图，回放时覆盖槽（零累积 acc=1）；leaf.Grad 恢复
		// 指向槽（窗外 opt.Step 读槽）。
		trainGraphTrace("bwd total gradfn=%v", total.Impl.GradFn != nil)
		nilLeaves := 0
		for i := range slots {
			g := slots[i].t.Impl.Grad
			if g == nil || g.Impl.Dev == nil {
				// 缺梯度叶子：backward drop（torch 语义：缺梯度应该响）
				// 或调度器稀疏参与。默认 fail-fast 列出定位信息；
				// AllowMissingLeaves(true) 豁免（warn 落 trace 可查，
				// 槽保持原值，SyncGrads 不挂该叶，SGD 按 grad==None 跳过）。
				if !allowMissingLeaves {
					_ = ge.Free()
					_ = arena.Release()
					for _, s := range slots {
						_ = s.slot.Free()
					}
					return fmt.Errorf(
						"train graph: leaf %d (shape %v) has no grad after backward — "+
							"backward branch dropped (AllowMissingLeaves(true) to exempt)",
						i, slots[i].t.Impl.Sizes)
				}
				trainGraphTrace("leaf %d grad nil (exempt) shape=%v", i, slots[i].t.Impl.Sizes)
				nilLeaves++
				continue
			}
			slots[i].arenaPtr = g.Impl.Dev.Ptr() + igpu.DevicePtr(g.Impl.Offset*4)
			gradSeen[i] = true
		}
		if nilLeaves > 0 {
			trainGraphTrace("leaf grads: %d/%d nil (skipped)", nilLeaves, len(slots))
		}
		return nil
	})
	trainGraphTrace("bwd capture done arena-seq=%d", arena.Seq())
	if err != nil {
		e := ge.Free()
		_ = arena.Release()
		for _, s := range slots {
			_ = s.slot.Free()
		}
		return nil, fmt.Errorf("train graph bwd capture: %w (fwd freed: %v)", err, e)
	}
	if total == nil || total.Impl.Dev == nil {
		e1, e2 := ge.Free(), gb.Free()
		_ = arena.Release()
		return nil, fmt.Errorf("%w: train graph bwd total not resident (free: %v/%v)", ErrUnsupported, e1, e2)
	}
	tg := &TrainGraph{fwd: ge, bwd: gb,
		in: x.Impl.Dev, inBytes: uint64(x.Impl.Numel) * 4, outs: outs, total: total,
		gradSeen: gradSeen,
	}
	for i := range slots {
		tg.slots = append(tg.slots, slots[i].slot)
		tg.leaves = append(tg.leaves, slots[i].t)
		tg.wraps = append(tg.wraps, slots[i].wrap)
	}
	for i := range slots {
		tg.leafArena = append(tg.leafArena, slots[i].arenaPtr)
	}
	// 双窗全关后的最终排空（捕获期入队的释放块归还；此后训练循环
	// 内 non-capture Free 正常直发）。
	igpu.DrainCaptureFrees()
	// 解除布局表挂载：表序已耗尽，后续非 capture 分配（训练循环的
	// eager step 等）若走查表会落错位（ILLEGAL_ADDRESS 实证）。
	arena.DetachLiveness()
	return tg, nil
}

// checkResidents 全部输出驻留（图输出的指针契约）。
func checkResidents(what string, ts []*gotorch.Tensor[float32]) error {
	for i, o := range ts {
		if o == nil || o.Impl.Dev == nil {
			return fmt.Errorf("%w: train graph %s output %d not device-resident", ErrUnsupported, what, i)
		}
	}
	return nil
}

// StepFwd 更新输入缓冲（同指针）并回放 fwd 图，返回 arena 常驻输出
// （每次回放原地刷新——跨 iter 持有旧输出会被覆盖）。
func (tg *TrainGraph) StepFwd(input *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
	if err := tg.updateIn(input); err != nil {
		return nil, err
	}
	if err := tg.fwd.Launch(); err != nil {
		return nil, err
	}
	return tg.outs, nil
}

// StepBwd 回放 bwd 图（targets 已由调用方窗外 H2D 进驻留缓冲）。
func (tg *TrainGraph) StepBwd() error {
	return tg.bwd.Launch()
}

// Total 返回 bwd 图的 total 标量（arena 常驻，StepBwd 后读取；
// 每次回放原地刷新）。
func (tg *TrainGraph) Total() *gotorch.Tensor[float32] { return tg.total }

func (tg *TrainGraph) updateIn(input *gotorch.Tensor[float32]) error {
	if input == nil {
		return fmt.Errorf("%w: replay input nil", ErrUnsupported)
	}
	if uint64(input.Impl.Numel)*4 != tg.inBytes {
		return fmt.Errorf("%w: replay input numel %d ≠ captured %d", ErrUnsupported, input.Impl.Numel, tg.inBytes/4)
	}
	if input.Impl.Dev != nil {
		if !input.Impl.Contig {
			return fmt.Errorf("%w: replay resident input must be contiguous", ErrUnsupported)
		}
		src := input.Impl.Dev.Ptr() + igpu.DevicePtr(input.Impl.Offset*4)
		return tg.fwd.D2DAsync(tg.in.Ptr(), src, tg.inBytes)
	}
	if !input.Impl.Contig || input.Impl.Offset != 0 {
		return fmt.Errorf("%w: replay host input must be contiguous", ErrUnsupported)
	}
	return tg.fwd.H2DAsync(tg.in.Ptr(), igpu.F32Bytes(input.Impl.Data[input.Impl.Offset:input.Impl.Offset+input.Impl.Numel]))
}

// Free 销毁两图及 arena。此后 outs 与梯度 arena 槽失效。
func (tg *TrainGraph) Free() error {
	e1 := tg.fwd.Free()
	e2 := tg.bwd.Free()
	for _, b := range tg.slots {
		if err := b.Free(); err != nil && e1 == nil {
			e1 = err
		}
	}
	if e1 != nil {
		return e1
	}
	return e2
}
