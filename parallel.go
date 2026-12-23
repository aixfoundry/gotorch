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
	// 标量核按 4 行分组共享 b 读取；行分块至少 4 行（微内核行组宽）避免
	// 退化为逐行重流。行主 b 的小 m 大 n GEMM（conv 的 im2col 布局是典型：
	// m=out_channels、n=batch·H·W，b 达数十 MB）行数不足以铺满机器时，
	// 按 oneDNN/MKL 的输出 2D 切分再分列——列块互相不交，逐元素仍由单一
	// worker 按 kk 升序折叠，结果逐位一致。simd 构建优先走 panel-8 分块
	// 内核（8 行组），拒绝时回标量块核。
	if d.bN == 1 && d.bK == d.n && d.n >= 4096 && units/8 < parallelWorkerCount() {
		rowGroups := (units + 7) / 8
		colGroups := max(parallelWorkerCount()/rowGroups, 1)
		colChunk := ((d.n+colGroups-1)/colGroups + 15) &^ 15 // vl 对齐列块
		tasks := rowGroups * min(colGroups, (d.n+colChunk-1)/colGroups)
		var (
			wg     sync.WaitGroup
			once   sync.Once
			raised any
		)
		for task := 0; task < tasks; task++ {
			rl := (task / colGroups) * 8
			cl := (task % colGroups) * colChunk
			if rl >= units || cl >= d.n {
				continue
			}
			wg.Go(func() {
				defer func() {
					if p := recover(); p != nil {
						once.Do(func() { raised = p })
					}
				}()
				rl, hi, cl, chi := rl, min(rl+8, units), cl, min(cl+colChunk, d.n)
				switch ao := any(ad).(type) {
				case []float32:
					if mmFastBlockRange(any(out).([]float32), ao, any(bd).([]float32), d, rl, hi, cl, chi) {
						return
					}
				case []float64:
					if mmFastBlockRange(any(out).([]float64), ao, any(bd).([]float64), d, rl, hi, cl, chi) {
						return
					}
				}
				mmBlockRange(out, ad, bd, d, rl, hi, cl, chi)
			})
		}
		wg.Wait()
		if raised != nil {
			panic(raised)
		}
		return true
	}
	workers := min(parallelWorkerCount(), max(units/4, 1))
	// b 转置 packing：行主连续 b + 单批 + 规模过门（float）时，worker
	// 内核改读 bT[j*k+kk] 连续列流（每元素 kk 升序左折不变，位级一致）
	var bTf32 []float32
	var bTf64 []float64
	packOK := false
	if d.bN == 1 && d.bK == d.n && product(d.batch) == 1 && d.k*d.n >= bPackThreshold {
		switch ao := any(bd).(type) {
		case []float32:
			bTf32 = make([]float32, d.k*d.n)
			packBTransposed(bTf32, ao, d.k, d.n)
			packOK = true
		case []float64:
			bTf64 = make([]float64, d.k*d.n)
			packBTransposed(bTf64, ao, d.k, d.n)
			packOK = true
		}
	}
	chunk := (units + workers - 1) / workers
	var (
		wg     sync.WaitGroup
		once   sync.Once
		raised any
	)
	for lo := 0; lo < units; lo += chunk {
		hi := min(lo+chunk, units)
		wg.Go(func() {
			defer func() {
				if p := recover(); p != nil {
					once.Do(func() { raised = p })
				}
			}()
			if packOK {
				switch ao := any(ad).(type) {
				case []float32:
					mmBlockRangePacked(any(out).([]float32), ao, bTf32, d, lo, hi)
				case []float64:
					mmBlockRangePacked(any(out).([]float64), ao, bTf64, d, lo, hi)
				}
				return
			}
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
	}
	wg.Wait()
	if raised != nil {
		panic(raised)
	}
	return true
}

// mmLoopRange is mmLoop restricted to output rows [lo,hi) of the flattened
// (batch slot, row) unit space; per-row arithmetic and visitation order are
// identical to the serial mmLoop.
// bPackThreshold：b 转置 packing 的资格门（k×n 元素数）。低于此 packing
// 拷贝开销不回本。
const bPackThreshold = 1 << 20

// packBTransposed 把行主连续 b(k,n) 转置为 bT[j*k+kk]（j 主序列流），
// tile 并行（256×512 tile：读侧行连续满 cache line，写侧 tile 跨度 L2
// 驻留）——4 列微块的 kk 循环从「每 kk 踩新 cache line（16B/64B）」
// 变为 4 条连续列流。
func packBTransposed[F float32 | float64](bT, b []F, k, n int) {
	const (
		kTile = 256
		nTile = 512
	)
	tilesPerRow := (n + nTile - 1) / nTile
	total := ((k + kTile - 1) / kTile) * tilesPerRow
	parallelFor(total, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			kl := (t / tilesPerRow) * kTile
			jl := (t % tilesPerRow) * nTile
			khi, jhi := min(kl+kTile, k), min(jl+nTile, n)
			for kk := kl; kk < khi; kk++ {
				brow := b[kk*n:]
				for j := jl; j < jhi; j++ {
					bT[j*k+kk] = brow[j]
				}
			}
		}
	})
}

// mmBlockRangePacked 是 mmBlockRange 的 b 转置版：b 读自 bT[j*k+kk]，
// 微块 kk 循环读 4 条连续列流（cache line 满用）。每输出元素仍按 kk
// 升序严格左折——与 mmBlockRange 逐位一致（fastpath 条文 4）。
// 前置：d.bN==1 && d.bK==n（行主连续 b）、product(d.batch)==1、F 为
// float32/float64。
func mmBlockRangePacked[F float32 | float64](out, ad, bT []F, d mmDims, lo, hi int) {
	m, n, k := d.m, d.n, d.k
	u := lo
	for flat := lo / m; u < hi; flat++ {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		for i := u - flat*m; i < m && u < hi; {
			if hi-i >= 4 && m-i >= 4 {
				r0 := ad[ao+i*d.aM:]
				r1 := ad[ao+(i+1)*d.aM:]
				r2 := ad[ao+(i+2)*d.aM:]
				r3 := ad[ao+(i+3)*d.aM:]
				obase := flat*m*n + i*n
				for j0 := 0; j0+4 <= n; j0 += 4 {
					c0 := bT[j0*k:]
					c1 := bT[(j0+1)*k:]
					c2 := bT[(j0+2)*k:]
					c3 := bT[(j0+3)*k:]
					var s00, s01, s02, s03, s10, s11, s12, s13,
						s20, s21, s22, s23, s30, s31, s32, s33 F
					for kk := range k {
						a0 := r0[kk*d.aK]
						a1 := r1[kk*d.aK]
						a2 := r2[kk*d.aK]
						a3 := r3[kk*d.aK]
						s00 += a0 * c0[kk]
						s01 += a0 * c1[kk]
						s02 += a0 * c2[kk]
						s03 += a0 * c3[kk]
						s10 += a1 * c0[kk]
						s11 += a1 * c1[kk]
						s12 += a1 * c2[kk]
						s13 += a1 * c3[kk]
						s20 += a2 * c0[kk]
						s21 += a2 * c1[kk]
						s22 += a2 * c2[kk]
						s23 += a2 * c3[kk]
						s30 += a3 * c0[kk]
						s31 += a3 * c1[kk]
						s32 += a3 * c2[kk]
						s33 += a3 * c3[kk]
					}
					out[obase+j0], out[obase+j0+1], out[obase+j0+2], out[obase+j0+3] = s00, s01, s02, s03
					out[obase+n+j0], out[obase+n+j0+1], out[obase+n+j0+2], out[obase+n+j0+3] = s10, s11, s12, s13
					out[obase+2*n+j0], out[obase+2*n+j0+1], out[obase+2*n+j0+2], out[obase+2*n+j0+3] = s20, s21, s22, s23
					out[obase+3*n+j0], out[obase+3*n+j0+1], out[obase+3*n+j0+2], out[obase+3*n+j0+3] = s30, s31, s32, s33
				}
				// 尾列（n 非 4 对齐）：每行独立点积
				for j := n - n%4; j < n; j++ {
					col := bT[j*k:]
					for r := range 4 {
						arow := ad[ao+(i+r)*d.aM:]
						var s F
						for kk := range k {
							s += arow[kk*d.aK] * col[kk]
						}
						out[obase+r*n+j] = s
					}
				}
				i, u = i+4, u+4
				continue
			}
			// 行尾（<4 行）：逐行 8 列微块
			outRow := out[flat*m*n+i*n : flat*m*n+(i+1)*n]
			arow := ad[ao+i*d.aM:]
			j0 := 0
			for ; j0+8 <= n; j0 += 8 {
				var s0, s1, s2, s3, s4, s5, s6, s7 F
				c0 := bT[j0*k:]
				c1 := bT[(j0+1)*k:]
				c2 := bT[(j0+2)*k:]
				c3 := bT[(j0+3)*k:]
				c4 := bT[(j0+4)*k:]
				c5 := bT[(j0+5)*k:]
				c6 := bT[(j0+6)*k:]
				c7 := bT[(j0+7)*k:]
				for kk := range k {
					av := arow[kk*d.aK]
					s0 += av * c0[kk]
					s1 += av * c1[kk]
					s2 += av * c2[kk]
					s3 += av * c3[kk]
					s4 += av * c4[kk]
					s5 += av * c5[kk]
					s6 += av * c6[kk]
					s7 += av * c7[kk]
				}
				outRow[j0], outRow[j0+1], outRow[j0+2], outRow[j0+3] = s0, s1, s2, s3
				outRow[j0+4], outRow[j0+5], outRow[j0+6], outRow[j0+7] = s4, s5, s6, s7
			}
			for j := j0; j < n; j++ {
				col := bT[j*k:]
				var s F
				for kk := range k {
					s += arow[kk*d.aK] * col[kk]
				}
				outRow[j] = s
			}
			i, u = i+1, u+1
		}
	}
}

func mmLoopRange[F float32 | float64 | int64](out, ad, bd []F, d mmDims, lo, hi int) {
	mmBlockRange(out, ad, bd, d, lo, hi, 0, d.n)
}

// mmBlockRange is mmLoopRange restricted to output rows [lo,hi) and columns
// [clo,chi) of each row — the 2D tile the parallel wrapper hands out. Each
// output element is computed by exactly one call with the same strict
// ascending-kk left fold as the full-range kernel, so any split is bitwise
// identical to it.
func mmBlockRange[F float32 | float64 | int64](out, ad, bd []F, d mmDims, lo, hi, clo, chi int) {
	if d.m == 0 || lo >= hi {
		return // 空 matmul / 空区间：与串行空循环等价
	}
	m, n, k := d.m, d.n, d.k
	u := lo
	for flat := lo / m; u < hi; flat++ {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		for i := u - flat*m; i < m && u < hi; {
			if d.bN == 1 && hi-i >= 4 && m-i >= 4 {
				// b 行内连续（j 步长 1）：4 行分组 × 4 列微块，每组 kk
				// 循环读一次 b[kk][j0..j0+4] 共享给 4 行——逐元素仍按
				// kk 升序严格左折，与原逐行核逐位一致。原核每输出行
				// 独立重流整个 b（小 m 大 n 时 b 达数十 MB，内存
				// 带宽即墙）；行分组把 b 流量除以 4。
				r0 := ad[ao+i*d.aM:]
				r1 := ad[ao+(i+1)*d.aM:]
				r2 := ad[ao+(i+2)*d.aM:]
				r3 := ad[ao+(i+3)*d.aM:]
				obase := flat*m*n + i*n
				for j0 := clo; j0+4 <= chi; j0 += 4 {
					var s00, s01, s02, s03, s10, s11, s12, s13,
						s20, s21, s22, s23, s30, s31, s32, s33 F
					for kk := range k {
						bp := bd[bo+kk*d.bK+j0:]
						b0, b1, b2, b3 := bp[0], bp[1], bp[2], bp[3]
						a0 := r0[kk*d.aK]
						a1 := r1[kk*d.aK]
						a2 := r2[kk*d.aK]
						a3 := r3[kk*d.aK]
						s00 += a0 * b0
						s01 += a0 * b1
						s02 += a0 * b2
						s03 += a0 * b3
						s10 += a1 * b0
						s11 += a1 * b1
						s12 += a1 * b2
						s13 += a1 * b3
						s20 += a2 * b0
						s21 += a2 * b1
						s22 += a2 * b2
						s23 += a2 * b3
						s30 += a3 * b0
						s31 += a3 * b1
						s32 += a3 * b2
						s33 += a3 * b3
					}
					out[obase+j0], out[obase+j0+1], out[obase+j0+2], out[obase+j0+3] = s00, s01, s02, s03
					out[obase+n+j0], out[obase+n+j0+1], out[obase+n+j0+2], out[obase+n+j0+3] = s10, s11, s12, s13
					out[obase+2*n+j0], out[obase+2*n+j0+1], out[obase+2*n+j0+2], out[obase+2*n+j0+3] = s20, s21, s22, s23
					out[obase+3*n+j0], out[obase+3*n+j0+1], out[obase+3*n+j0+2], out[obase+3*n+j0+3] = s30, s31, s32, s33
				}
				// 列区间非 4 对齐的尾列：每行独立点积（仅本 tile 负责）
				for j := max(chi-((chi-clo)%4), clo); j < chi; j++ {
					for r := range 4 {
						arow := ad[ao+(i+r)*d.aM:]
						var s F
						for kk := range k {
							s += arow[kk*d.aK] * bd[bo+kk*d.bK+j]
						}
						out[obase+r*n+j] = s
					}
				}
				i, u = i+4, u+4
				continue
			}
			// 行分组不足 8（区间/槽尾）或 b 行内跨步：逐行处理
			outRow := out[flat*m*n+i*n : flat*m*n+(i+1)*n]
			arow := ad[ao+i*d.aM:]
			if d.bN == 1 {
				j0 := clo
				for ; j0+8 <= chi; j0 += 8 {
					var s0, s1, s2, s3, s4, s5, s6, s7 F
					for kk := range k {
						av := arow[kk*d.aK]
						bp := bd[bo+kk*d.bK+j0:]
						s0 += av * bp[0]
						s1 += av * bp[1]
						s2 += av * bp[2]
						s3 += av * bp[3]
						s4 += av * bp[4]
						s5 += av * bp[5]
						s6 += av * bp[6]
						s7 += av * bp[7]
					}
					outRow[j0], outRow[j0+1], outRow[j0+2], outRow[j0+3] = s0, s1, s2, s3
					outRow[j0+4], outRow[j0+5], outRow[j0+6], outRow[j0+7] = s4, s5, s6, s7
				}
				for j := j0; j < chi; j++ {
					var s F
					for kk := range k {
						s += arow[kk*d.aK] * bd[bo+kk*d.bK+j]
					}
					outRow[j] = s
				}
			} else {
				for j := clo; j < chi; j++ {
					var s F
					for kk := range k {
						s += arow[kk*d.aK] * bd[bo+j*d.bN+kk*d.bK]
					}
					outRow[j] = s
				}
			}
			i, u = i+1, u+1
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
