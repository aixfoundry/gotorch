package gotorch

import (
	"runtime"
	"sync"
)

// 并行内核基础设施：输出分区并行——每个 worker 独占不相交的输出
// 元素集合，缩减维/内层 k 循环保持串行顺序，因此每个输出元素的计算路径
// 与单线程完全相同，结果逐位一致。worker 只读写自己的输出切片并只读共享
// 输入，绝不触碰 engine 状态（gradMode/autocast/jvp）。

// parallelWorkers overrides the worker count of the parallel kernels (test
// and benchmark knob); 0 = auto (GOMAXPROCS(0)). Values resolve to at least
// 1, and 1 selects the original serial kernel path unchanged.
var parallelWorkers = 0

// parallelThreshold is the minimum estimated work (multiply-accumulates or
// folds) for a kernel to run on multiple workers. Below it the spawn/join
// overhead dominates, so the original serial kernel runs unchanged. Tuned
// against BenchmarkParallelMatmulScaling; keep conservative margin.
var parallelThreshold = 1 << 20

// elementwiseParallelThreshold is the elementwise binary-op gate (minimum
// output elements for Add/Sub/Mul/Div to run on multiple workers). It is a
// separate variable from parallelThreshold: elementwise per-element cost is
// far below a matmul MAC, so the spawn/join crossover sits at different
// sizes. Calibrated against BenchmarkParallelElementwiseScaling; keep a
// conservative margin above the measured crossover.
var elementwiseParallelThreshold = 1 << 20

// parallelWorkerCount resolves the parallelWorkers knob to a concrete count.
func parallelWorkerCount() int {
	w := parallelWorkers
	if w <= 0 {
		w = runtime.GOMAXPROCS(0)
	}
	return max(w, 1)
}

// parallelFor partitions [0,total) into contiguous chunks of at most
// total/workers elements and runs f on each chunk in its own goroutine,
// joining before it returns. The first worker panic is recovered, all
// workers are awaited, and the panic is rethrown on the calling goroutine
// (workers keep running to completion; no cancellation, API has no context).
func parallelFor(total int, f func(lo, hi int)) {
	if total <= 0 {
		return
	}
	workers := min(parallelWorkerCount(), total)
	chunk := (total + workers - 1) / workers
	var (
		wg     sync.WaitGroup
		once   sync.Once
		raised any
	)
	for lo := 0; lo < total; lo += chunk {
		hi := min(lo+chunk, total)
		wg.Go(func() {
			defer func() {
				if p := recover(); p != nil {
					once.Do(func() { raised = p })
				}
			}()
			f(lo, hi)
		})
	}
	wg.Wait()
	if raised != nil {
		panic(raised)
	}
}

// ParallelFor is the public parallel primitive for extension authors
// (at::parallel_for equivalent): it partitions [0,total) into contiguous
// chunks and runs f concurrently on each, joining before it returns. Each
// invocation may write only within its own [lo,hi) range to keep parallel
// results bit-identical to the serial order (fastpath clause 3); results
// that accumulate across chunks are not bitwise-safe.
func ParallelFor(total int, f func(lo, hi int)) {
	parallelFor(total, f)
}

// mmParallel computes out = ad·bd for matmul geometry d with output rows
// partitioned across workers: each worker owns a disjoint set of (batch
// slot, row) units and runs the same per-row k-accumulation as the serial
// kernel, so results are bitwise identical to the single-threaded path.
// Rows inside a worker take the vectorized fast path when available (same
// as the serial mmFast decline conditions, e.g. non-row-major b); int64 has
// no vectorized kernel and always runs the scalar range loop. It returns
// false when the problem is below parallelThreshold; the caller then runs
// the original serial kernel unchanged.
func mmParallel[F float32 | float64 | int64](out, ad, bd []F, d mmDims) bool {
	if parallelWorkerCount() < 2 || product(d.batch)*d.m*d.n*d.k < parallelThreshold {
		return false
	}
	units := product(d.batch) * d.m
	parallelFor(units, func(lo, hi int) {
		switch ao := any(ad).(type) {
		case []float32:
			if mmFastRange(any(out).([]float32), ao, any(bd).([]float32), d, lo, hi) {
				return
			}
		case []float64:
			if mmFastRange(any(out).([]float64), ao, any(bd).([]float64), d, lo, hi) {
				return
			}
		}
		mmLoopRange(out, ad, bd, d, lo, hi)
	})
	return true
}

// mmLoopRange is mmLoop restricted to output rows [lo,hi) of the flattened
// (batch slot, row) unit space; per-row arithmetic and visitation order are
// identical to the serial mmLoop.
func mmLoopRange[F float32 | float64 | int64](out, ad, bd []F, d mmDims, lo, hi int) {
	if d.m == 0 || lo >= hi {
		return // 空 matmul / 空区间：与串行空循环等价
	}
	m, n, k := d.m, d.n, d.k
	u := lo
	for flat := lo / m; u < hi; flat++ {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		for i := u - flat*m; i < m && u < hi; i, u = i+1, u+1 {
			for j := range n {
				var s F
				for kk := range k {
					s += ad[ao+i*d.aM+kk*d.aK] * bd[bo+j*d.bN+kk*d.bK]
				}
				out[flat*m*n+i*n+j] = s
			}
		}
	}
}

// reduceParallelInto sums t into data (one slot per output element) with
// output-slot partitioning: each worker owns disjoint output slots and folds
// each slot's contributing elements in the global row-major visitation
// order, identical to the serial reduceKeep loop, so results are bitwise
// identical. Restricted to one output slot that order is always the
// row-major odometer over the reduced dims (later reduced dims fastest),
// whatever the free/reduced dim interleaving — so any layout folds here:
// leading/trailing blocks, separated blocks (F R F, R F R) and broadcast
// (stride 0) or strided views. A reduced block whose strides are canonical
// (stride_j = unit × product of later block sizes, true for contiguous
// row-major) collapses to a flat r*unit walk; every other layout uses a
// per-slot odometer. Declines (caller keeps the serial loop): below-
// threshold work, degenerate folds (redSize ≤ 1) and single-slot outputs.
func reduceParallelInto[T DType](data []T, impl *TensorImpl[T], drop map[int]bool, f func(T, T) T) bool {
	if parallelWorkerCount() < 2 || impl.Numel < parallelThreshold {
		return false
	}
	var (
		freeDims []int
		redDims  []int
		redSize  = 1
	)
	for i := range impl.Sizes {
		if drop[i] {
			redDims = append(redDims, i)
			redSize *= impl.Sizes[i]
		} else {
			freeDims = append(freeDims, i)
		}
	}
	if redSize <= 1 || len(freeDims) == 0 {
		return false // 退化归约（0/1 长度或全归约单槽）没有可分区输出
	}
	slots := 1
	for _, d := range freeDims {
		slots *= impl.Sizes[d]
	}
	if slots < 2 {
		return false
	}
	// 规范连续归约块（stride_j = unit × 后继归约维 size 乘积，连续行主序
	// 恒成立）塌缩为平面 r*unit 步进（unit=末归约维 stride）；strided 视图
	// 等多维非规范布局走逐槽里程计（单归约维恒规范：任意 stride 都可平面
	// 步进）。
	canonical := true
	unit := impl.Strides[redDims[len(redDims)-1]]
	for j, step := len(redDims)-2, unit; j >= 0; j-- {
		step *= impl.Sizes[redDims[j+1]]
		if impl.Strides[redDims[j]] != step {
			canonical = false
			break
		}
	}
	nd := len(freeDims)
	k := len(redDims)
	parallelFor(slots, func(lo, hi int) {
		// lo 的自由坐标（维序里程计，末维最快），随后逐槽递增。
		idx := make([]int, nd)
		for j, rem := nd-1, lo; j >= 0; j-- {
			d := freeDims[j]
			idx[j] = rem % impl.Sizes[d]
			rem /= impl.Sizes[d]
		}
		ridx := make([]int, k) // 非规范块的归约维里程计
		for o := lo; o < hi; o++ {
			base := impl.Offset
			for j, d := range freeDims {
				base += idx[j] * impl.Strides[d]
			}
			acc := impl.Data[base]
			if canonical {
				for r := 1; r < redSize; r++ {
					acc = f(acc, impl.Data[base+r*unit])
				}
			} else {
				clear(ridx)
				for r := 1; r < redSize; r++ {
					for j := k - 1; j >= 0; j-- {
						ridx[j]++
						if ridx[j] < impl.Sizes[redDims[j]] {
							break
						}
						ridx[j] = 0
					}
					off := base
					for j := range k {
						off += ridx[j] * impl.Strides[redDims[j]]
					}
					acc = f(acc, impl.Data[off])
				}
			}
			data[o] = acc
			for j := nd - 1; j >= 0; j-- {
				idx[j]++
				if idx[j] < impl.Sizes[freeDims[j]] {
					break
				}
				idx[j] = 0
			}
		}
	})
	return true
}

// binParallel computes dst = a⊙b for the same-shape contiguous float32/64
// case on the parallel kernels: output elements are partitioned across
// workers, and each element is one order-free scalar op (no accumulation),
// so the result is bitwise identical to the serial fast path — the simd
// lanes compute the same IEEE add/sub/mul/div as the scalar ops. It returns
// (nil,false) whenever the call must fall through to binaryOpFast/binaryOp:
// broadcast shapes, non-contiguous inputs, non-float dtypes, or a dst that
// cannot be written linearly (identical eligibility to binaryOpFast). Below
// elementwiseParallelThreshold or with a single worker the same kernels run
// on one thread instead of declining (the nosimd binaryOpFast stub would
// otherwise drop these sizes into the broadcast odometer).
func binParallel[T DType](dst, a, b *Tensor[T], op binOpCode) (*Tensor[T], bool) {
	dst, n, ok := binPrepare(dst, a, b)
	if !ok {
		return nil, false
	}
	if parallelWorkerCount() < 2 || n < elementwiseParallelThreshold {
		// 单线程档：同形连续已由 binPrepare 确认；binFastRange 单线程调用
		// （simd 构建）或 binScalarRange（nosimd 构建 fallback），与串行广播
		// 循环逐位一致（binScalarRange 注释已声明该契约）。
		ad := a.Impl.Data[a.Impl.Offset : a.Impl.Offset+n]
		bd := b.Impl.Data[b.Impl.Offset : b.Impl.Offset+n]
		switch dd := any(dst.Impl.Data).(type) {
		case []float32:
			dd = dd[:n]
			a32, b32 := any(ad).([]float32), any(bd).([]float32)
			if !binFastRange(dd, a32, b32, op, 0, n) {
				binScalarRange(dd, a32, b32, op, 0, n)
			}
		case []float64:
			dd = dd[:n]
			a64, b64 := any(ad).([]float64), any(bd).([]float64)
			if !binFastRange(dd, a64, b64, op, 0, n) {
				binScalarRange(dd, a64, b64, op, 0, n)
			}
		default:
			return nil, false
		}
		return dst, true
	}
	ad := a.Impl.Data[a.Impl.Offset : a.Impl.Offset+n]
	bd := b.Impl.Data[b.Impl.Offset : b.Impl.Offset+n]
	switch dd := any(dst.Impl.Data).(type) {
	case []float32:
		dd = dd[:n]
		a32, b32 := any(ad).([]float32), any(bd).([]float32)
		parallelFor(n, func(lo, hi int) {
			if !binFastRange(dd, a32, b32, op, lo, hi) {
				binScalarRange(dd, a32, b32, op, lo, hi)
			}
		})
	case []float64:
		dd = dd[:n]
		a64, b64 := any(ad).([]float64), any(bd).([]float64)
		parallelFor(n, func(lo, hi int) {
			if !binFastRange(dd, a64, b64, op, lo, hi) {
				binScalarRange(dd, a64, b64, op, lo, hi)
			}
		})
	default:
		return nil, false
	}
	return dst, true
}

// binScalarRange is the scalar inner kernel for binParallel (nosimd builds
// and any range the simd kernel declines): plain ops over [lo,hi), bitwise
// identical to the serial broadcast loop for same-shape contiguous inputs.
func binScalarRange[F float32 | float64](dst, a, b []F, op binOpCode, lo, hi int) {
	switch op {
	case opAdd:
		for i := lo; i < hi; i++ {
			dst[i] = a[i] + b[i]
		}
	case opSub:
		for i := lo; i < hi; i++ {
			dst[i] = a[i] - b[i]
		}
	case opMul:
		for i := lo; i < hi; i++ {
			dst[i] = a[i] * b[i]
		}
	default:
		for i := lo; i < hi; i++ {
			dst[i] = a[i] / b[i]
		}
	}
}
