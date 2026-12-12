package gotorch

import (
	"runtime"
	"sync"
)

// 并行内核基础设施（D6）：输出分区并行——每个 worker 独占不相交的输出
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

// mmParallel computes out = ad·bd for matmul geometry d with output rows
// partitioned across workers: each worker owns a disjoint set of (batch
// slot, row) units and runs the same per-row k-accumulation as the serial
// kernel, so results are bitwise identical to the single-threaded path.
// Rows inside a worker take the vectorized fast path when available (same
// as the serial mmFast decline conditions, e.g. non-row-major b). It returns
// false when the problem is below parallelThreshold; the caller then runs
// the original serial kernel unchanged.
func mmParallel[F float32 | float64](out, ad, bd []F, d mmDims) bool {
	if parallelWorkerCount() < 2 || product(d.batch)*d.m*d.n*d.k < parallelThreshold {
		return false
	}
	units := product(d.batch) * d.m
	parallelFor(units, func(lo, hi int) {
		if mmFastRange(out, ad, bd, d, lo, hi) {
			return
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
// identical. The reduced dims must form a leading or trailing block (a
// single virtual reduced dim); any other layout returns false and the caller
// keeps the serial loop. Broadcast (stride 0) and strided views are handled.
func reduceParallelInto[T DType](data []T, impl *TensorImpl[T], drop map[int]bool, f func(T, T) T) bool {
	if parallelWorkerCount() < 2 || impl.Numel < parallelThreshold {
		return false
	}
	var (
		freeDims    []int
		redSize     = 1
		redStride   int
		prev        = -1 // 上一维类型：0=自由, 1=归约
		transitions = 0
	)
	for i := range impl.Sizes {
		cur := 0
		if drop[i] {
			cur = 1
			redSize *= impl.Sizes[i]
			redStride = impl.Strides[i]
		} else {
			freeDims = append(freeDims, i)
		}
		if prev >= 0 && cur != prev {
			transitions++
		}
		prev = cur
	}
	// 恰 0/1 次类型转变 = 归约维成整体前缀块（R…RF…F）或整体后缀块
	// （F…FR…R），可折叠为单个虚拟归约维；≥2 次转变即分离块（F R F 等），
	// 走串行原路径。
	if transitions > 1 {
		return false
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
	nd := len(freeDims)
	parallelFor(slots, func(lo, hi int) {
		// lo 的自由坐标（维序里程计，末维最快），随后逐槽递增。
		idx := make([]int, nd)
		for j, rem := nd-1, lo; j >= 0; j-- {
			d := freeDims[j]
			idx[j] = rem % impl.Sizes[d]
			rem /= impl.Sizes[d]
		}
		for o := lo; o < hi; o++ {
			base := impl.Offset
			for j, d := range freeDims {
				base += idx[j] * impl.Strides[d]
			}
			acc := impl.Data[base]
			for r := 1; r < redSize; r++ {
				acc = f(acc, impl.Data[base+r*redStride])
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
