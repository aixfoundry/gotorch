//go:build goexperiment.simd

package gotorch

import (
	"simd"
)

// binaryOpFast runs a same-shape contiguous arithmetic op with simd vectors.
// It returns ok=false for any case the scalar broadcast loop must handle:
// broadcasting, non-contiguous inputs, non-float dtypes, or a dst that cannot
// be written linearly.
func binaryOpFast[T DType](dst, a, b *Tensor[T], op binOpCode) (*Tensor[T], bool) {
	dst, n, ok := binPrepare(dst, a, b)
	if !ok {
		return nil, false
	}
	ad := a.Impl.Data[a.Impl.Offset : a.Impl.Offset+n]
	bd := b.Impl.Data[b.Impl.Offset : b.Impl.Offset+n]
	switch x := any(dst.Impl.Data).(type) {
	case []float32:
		binFastF32(x[:n], any(ad).([]float32), any(bd).([]float32), op)
		return dst, true
	case []float64:
		binFastF64(x[:n], any(ad).([]float64), any(bd).([]float64), op)
		return dst, true
	}
	return nil, false
}

// binFastF32 runs op over a and b into dst with simd, scalar-free tails via
// StorePart/LoadFloat32sPart.
func binFastF32(dst, a, b []float32, op binOpCode) {
	binFastF32Range(dst, a, b, op, 0, len(dst))
}

// binFastF32Range is binFastF32 restricted to [lo,hi) (parallel wrapper
// inner kernel). The op switch is inlined per vector: go1.27.5 实测，
// 用户函数按值传递 simd 向量（binF32 形态）在新 goroutine 栈上会读到
// 未初始化的参数区得到全零向量——simd 内建方法恒内联无此问题，因此
// 禁止跨函数传向量。Full-vector stores are bounded to exactly [i,i+vl)
// (never rely on store slice-remainder behavior).
func binFastF32Range(dst, a, b []float32, op binOpCode, lo, hi int) {
	var z simd.Float32s
	vl := z.Len()
	i := lo
	for ; i+vl <= hi; i += vl {
		x := simd.LoadFloat32s(a[i:])
		y := simd.LoadFloat32s(b[i:])
		var r simd.Float32s
		switch op {
		case opAdd:
			r = x.Add(y)
		case opSub:
			r = x.Sub(y)
		case opMul:
			r = x.Mul(y)
		default:
			r = x.Div(y)
		}
		r.Store(dst[i : i+vl])
	}
	if i < hi {
		x, _ := simd.LoadFloat32sPart(a[i:hi])
		y, _ := simd.LoadFloat32sPart(b[i:hi])
		var r simd.Float32s
		switch op {
		case opAdd:
			r = x.Add(y)
		case opSub:
			r = x.Sub(y)
		case opMul:
			r = x.Mul(y)
		default:
			r = x.Div(y)
		}
		r.StorePart(dst[i:hi])
	}
}

// binFastF64 is the float64 twin of binFastF32.
func binFastF64(dst, a, b []float64, op binOpCode) {
	binFastF64Range(dst, a, b, op, 0, len(dst))
}

// binFastF64Range is binFastF64 restricted to [lo,hi) (op 内联与 store
// 定界理由同 binFastF32Range).
func binFastF64Range(dst, a, b []float64, op binOpCode, lo, hi int) {
	var z simd.Float64s
	vl := z.Len()
	i := lo
	for ; i+vl <= hi; i += vl {
		x := simd.LoadFloat64s(a[i:])
		y := simd.LoadFloat64s(b[i:])
		var r simd.Float64s
		switch op {
		case opAdd:
			r = x.Add(y)
		case opSub:
			r = x.Sub(y)
		case opMul:
			r = x.Mul(y)
		default:
			r = x.Div(y)
		}
		r.Store(dst[i : i+vl])
	}
	if i < hi {
		x, _ := simd.LoadFloat64sPart(a[i:hi])
		y, _ := simd.LoadFloat64sPart(b[i:hi])
		var r simd.Float64s
		switch op {
		case opAdd:
			r = x.Add(y)
		case opSub:
			r = x.Sub(y)
		case opMul:
			r = x.Mul(y)
		default:
			r = x.Div(y)
		}
		r.StorePart(dst[i:hi])
	}
}

// binFastRange dispatches the elementwise vectorized kernel for [lo,hi)
// (parallel wrapper entry point, mirroring mmFastRange).
func binFastRange[F float32 | float64](dst, a, b []F, op binOpCode, lo, hi int) bool {
	switch x := any(dst).(type) {
	case []float32:
		binFastF32Range(x, any(a).([]float32), any(b).([]float32), op, lo, hi)
		return true
	case []float64:
		binFastF64Range(x, any(a).([]float64), any(b).([]float64), op, lo, hi)
		return true
	}
	return false
}

// mmFast vectorizes the matmul inner loop when b's last dim is contiguous
// (bN==1, the row-major case); any other b layout returns false for the
// scalar loop. The kernel is the panel-8 Mul+Add form: 8 output rows × one
// vl-lane B segment share each B row load, and the per-lane accumulation is
// RNE-mul + RNE-add (acc.Add(av.Mul(bseg)) — 禁止 MulAdd/FMA: VFMADD 合并
// 舍入与标量两段舍入逐位不同，探针 64/64 lane 位异；Mul/Add 指令
// VMULPS/VADDPS 语义与标量 MULSS/ADDSS 一致，因此跨 GOEXPERIMENT 档位
// 与标量 mmLoop 逐位相同，fastpath.go 条文 4).
func mmFast[F float32 | float64](out, ad, bd []F, d mmDims) bool {
	switch any(ad).(type) {
	case []float32:
		return mmFastF32(any(out).([]float32), any(ad).([]float32), any(bd).([]float32), d)
	case []float64:
		return mmFastF64(any(out).([]float64), any(ad).([]float64), any(bd).([]float64), d)
	}
	return false
}

func mmFastF32(out, ad, bd []float32, d mmDims) bool {
	return mmFastF32Range(out, ad, bd, d, 0, product(d.batch)*d.m)
}

// mmFastRange dispatches the row-range vectorized kernel for [lo,hi) of the
// flattened (batch, row) unit space (parallel wrapper entry point).
func mmFastRange[F float32 | float64](out, ad, bd []F, d mmDims, lo, hi int) bool {
	switch any(ad).(type) {
	case []float32:
		return mmFastF32Range(any(out).([]float32), any(ad).([]float32), any(bd).([]float32), d, lo, hi)
	case []float64:
		return mmFastF64Range(any(out).([]float64), any(ad).([]float64), any(bd).([]float64), d, lo, hi)
	}
	return false
}

// mmRowPanel8F32 computes rows [0,rows) of one batch slot's local view:
// out[i*n+j] = Σ_k a[i*k+kk]·b[kk*n+j], 8-row register blocking over vl-lane
// B segments. Requires n%vl==0 (caller declines otherwise) and a/b already
// shifted to the slot (a row stride = k).
func mmRowPanel8F32(out, ad, bd []float32, n, k, rows int) {
	var z simd.Float32s
	vl := z.Len()
	i8 := rows - rows%8
	for s := 0; s < i8; s += 8 {
		for j := 0; j < n; j += vl {
			var accs [8]simd.Float32s
			for kk := range k {
				bseg := simd.LoadFloat32s(bd[kk*n+j:])
				for ii := range 8 {
					av := simd.BroadcastFloat32s(ad[(s+ii)*k+kk])
					accs[ii] = accs[ii].Add(av.Mul(bseg))
				}
			}
			for ii := range 8 {
				accs[ii].Store(out[(s+ii)*n+j:])
			}
		}
	}
	if i8 < rows {
		mmRowVL1F32(out, ad, bd, n, k, i8, rows)
	}
}

// mmRowVL1F32 is the 1×vl tail variant of mmRowPanel8F32 (rows i0..i1 of
// the local view).
func mmRowVL1F32(out, ad, bd []float32, n, k, i0, i1 int) {
	var z simd.Float32s
	vl := z.Len()
	for i := i0; i < i1; i++ {
		row := out[i*n : (i+1)*n]
		for j := 0; j < n; j += vl {
			var acc simd.Float32s
			for kk := range k {
				av := simd.BroadcastFloat32s(ad[i*k+kk])
				acc = acc.Add(av.Mul(simd.LoadFloat32s(bd[kk*n+j:])))
			}
			acc.Store(row[j:])
		}
	}
}

// mmFastF32Range is the row-range kernel over [lo,hi) of the flattened
// (batch,row) unit space. Rejects non-row-major b (bN!=1, b 行内跨步 bK!=n)
// and non-vl-multiple n up front (条文 2: 拒绝无副作用); the empty range is
// complete with zero writes (条文 3). Strided A views (aT, backward gradW
// 路径) are gathered into per-slot row-major scratch so the panel kernel
// keeps streaming — accept, not decline. The per-lane visitation order stays
// k-increasing, so every output element matches the scalar mmLoop bitwise
// (条文 4), and workers own disjoint (batch,row) units (条文 3 并行:
// worker 写互斥输出).
func mmFastF32Range(out, ad, bd []float32, d mmDims, lo, hi int) bool {
	if d.bN != 1 {
		return false
	}
	if d.m == 0 || lo >= hi {
		return true // 空输出：与串行空循环等价
	}
	n, k := d.n, d.k
	var z simd.Float32s
	if n%z.Len() != 0 || d.bK != n {
		return false // 尾 lane / b 行内非连续：整段拒绝，回标量核
	}
	aCont := d.aM == k && d.aK == 1 && k > 0
	m := d.m
	u := lo
	for flat := lo / m; u < hi; flat++ {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		i0 := u - flat*m
		i1 := min(hi-u+i0, m)
		rows := i1 - i0
		// row 0 of the local view = global row i0 (must not reset to slot
		// row 0 — the panel kernel writes out rows [0,rows) and A rows are
		// indexed from i0).
		u += rows
		if rows <= 0 {
			continue
		}
		base := flat*m*n + i0*n
		asrc := ad[ao:]
		if !aCont {
			asrc = gatherRowsF32(ad[ao:], d.aM, d.aK, i0, rows, k)
		} else {
			asrc = asrc[i0*k:]
		}
		mmRowPanel8F32(out[base:base+rows*n], asrc, bd[bo:], n, k, rows)
	}
	return true
}

// gatherRowsF32 materializes rows [i0,i0+rows) of a strided A view into
// row-major scratch so the panel kernel can stream A contiguously.
func gatherRowsF32(ad []float32, aM, aK, i0, rows, k int) []float32 {
	scratch := make([]float32, rows*k)
	for i := range rows {
		arow := ad[(i0+i)*aM:]
		srow := scratch[i*k:]
		for kk := range k {
			srow[kk] = arow[kk*aK]
		}
	}
	return scratch
}

func mmFastF64(out, ad, bd []float64, d mmDims) bool {
	return mmFastF64Range(out, ad, bd, d, 0, product(d.batch)*d.m)
}

// mmRowPanel8F64 computes rows [0,rows) of one batch slot's local view
// (f64 twin of mmRowPanel8F32).
func mmRowPanel8F64(out, ad, bd []float64, n, k, rows int) {
	var z simd.Float64s
	vl := z.Len()
	i8 := rows - rows%8
	for s := 0; s < i8; s += 8 {
		for j := 0; j < n; j += vl {
			var accs [8]simd.Float64s
			for kk := range k {
				bseg := simd.LoadFloat64s(bd[kk*n+j:])
				for ii := range 8 {
					av := simd.BroadcastFloat64s(ad[(s+ii)*k+kk])
					accs[ii] = accs[ii].Add(av.Mul(bseg))
				}
			}
			for ii := range 8 {
				accs[ii].Store(out[(s+ii)*n+j:])
			}
		}
	}
	if i8 < rows {
		mmRowVL1F64(out, ad, bd, n, k, i8, rows)
	}
}

// mmRowVL1F64 is the 1×vl tail variant of mmRowPanel8F64 (rows i0..i1 of
// the local view).
func mmRowVL1F64(out, ad, bd []float64, n, k, i0, i1 int) {
	var z simd.Float64s
	vl := z.Len()
	for i := i0; i < i1; i++ {
		row := out[i*n : (i+1)*n]
		for j := 0; j < n; j += vl {
			var acc simd.Float64s
			for kk := range k {
				av := simd.BroadcastFloat64s(ad[i*k+kk])
				acc = acc.Add(av.Mul(simd.LoadFloat64s(bd[kk*n+j:])))
			}
			acc.Store(row[j:])
		}
	}
}

// mmFastF64Range is the float64 twin of mmFastF32Range (拒绝/空区间/位级
// 契约同上，跨步 A 同样 gather 保档).
func mmFastF64Range(out, ad, bd []float64, d mmDims, lo, hi int) bool {
	if d.bN != 1 {
		return false
	}
	if d.m == 0 || lo >= hi {
		return true // 空输出：与串行空循环等价
	}
	n, k := d.n, d.k
	var z simd.Float64s
	if n%z.Len() != 0 || d.bK != n {
		return false // 尾 lane / b 行内非连续：整段拒绝，回标量核
	}
	aCont := d.aM == k && d.aK == 1 && k > 0
	m := d.m
	u := lo
	for flat := lo / m; u < hi; flat++ {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		i0 := u - flat*m
		i1 := min(hi-u+i0, m)
		rows := i1 - i0
		u += rows
		if rows <= 0 {
			continue
		}
		base := flat*m*n + i0*n
		asrc := ad[ao:]
		if !aCont {
			asrc = gatherRowsF64(ad[ao:], d.aM, d.aK, i0, rows, k)
		} else {
			asrc = asrc[i0*k:]
		}
		mmRowPanel8F64(out[base:base+rows*n], asrc, bd[bo:], n, k, rows)
	}
	return true
}

// gatherRowsF64 is the float64 twin of gatherRowsF32.
func gatherRowsF64(ad []float64, aM, aK, i0, rows, k int) []float64 {
	scratch := make([]float64, rows*k)
	for i := range rows {
		arow := ad[(i0+i)*aM:]
		srow := scratch[i*k:]
		for kk := range k {
			srow[kk] = arow[kk*aK]
		}
	}
	return scratch
}

// addReluF32Range is the simd fused add+relu kernel over [lo,hi) — dst[i] =
// max(a[i]+b[i], 0), the fused tier of AddRelu (fastpath.go 契约条文 1-3：
// 全写或全拒；本构建恒接受，拒门在 addReluTry 的 binPrepare). Lane
// semantics bitwise-pinned to the scalar fallback: simd Add lane == scalar
// +, zeros.IfElse(s<=0, s) == Go max(s,0)（探针：-0→+0 规范化、NaN 原样
// 直通、±inf 保持，fastpath_test.go 对拍钉值）.
func addReluF32Range(dst, a, b []float32, lo, hi int) bool {
	var z simd.Float32s
	vl := z.Len()
	zeros := simd.BroadcastFloat32s(0)
	i := lo
	for ; i+vl <= hi; i += vl {
		x := simd.LoadFloat32s(a[i:])
		y := simd.LoadFloat32s(b[i:])
		s := x.Add(y)
		zeros.IfElse(s.LessEqual(zeros), s).Store(dst[i : i+vl])
	}
	if i < hi {
		x, _ := simd.LoadFloat32sPart(a[i:hi])
		y, _ := simd.LoadFloat32sPart(b[i:hi])
		s := x.Add(y)
		zeros.IfElse(s.LessEqual(zeros), s).StorePart(dst[i:hi])
	}
	return true
}

// addReluF64Range is addReluF32Range in float64（lane 语义同上）.
func addReluF64Range(dst, a, b []float64, lo, hi int) bool {
	var z simd.Float64s
	vl := z.Len()
	zeros := simd.BroadcastFloat64s(0)
	i := lo
	for ; i+vl <= hi; i += vl {
		x := simd.LoadFloat64s(a[i:])
		y := simd.LoadFloat64s(b[i:])
		s := x.Add(y)
		zeros.IfElse(s.LessEqual(zeros), s).Store(dst[i : i+vl])
	}
	if i < hi {
		x, _ := simd.LoadFloat64sPart(a[i:hi])
		y, _ := simd.LoadFloat64sPart(b[i:hi])
		s := x.Add(y)
		zeros.IfElse(s.LessEqual(zeros), s).StorePart(dst[i:hi])
	}
	return true
}

// unPrepare is the unary eligibility gate (binPrepare minus broadcast):
// contiguous f32/f64 source, fresh contiguous dst with the source shape.
// The kernel result must stay bitwise-identical to the scalar unary lambda
// for every accepted input (条文 4).
func unPrepare[T DType](t *Tensor[T]) (*Tensor[T], int, bool) {
	if !t.Impl.Contig {
		return nil, 0, false
	}
	n := t.Impl.Numel
	switch any(t.Impl.Data).(type) {
	case []float32, []float64:
	default:
		return nil, 0, false
	}
	dst := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, n)}}
	// setSizesAndStrides 不会失败：sizes 复制自合法源。
	_ = dst.Impl.SetSizesAndStrides(t.Impl.Sizes, nil)
	return dst, n, true
}

// unaryFast runs op elementwise over contiguous f32/f64 t with simd —
// output-partitioned parallel above elementwiseParallelThreshold, single
// range below (binParallel/binFast 两级同款). lo/hi carry the clamp scalars
// (unused by unRelu/unAbs). (nil,false) declines before any write (条文 2).
func unaryFast[T DType](t *Tensor[T], op unOpCode, lo, hi T) (*Tensor[T], bool) {
	dst, n, ok := unPrepare(t)
	if !ok {
		return nil, false
	}
	flo, fhi := asFloat64(lo), asFloat64(hi)
	switch x := any(dst.Impl.Data).(type) {
	case []float32:
		src := any(t.Impl.Data).([]float32)[t.Impl.Offset : t.Impl.Offset+n]
		d := x[:n]
		if parallelWorkerCount() >= 2 && n >= elementwiseParallelThreshold {
			parallelFor(n, func(l, h int) { unFastF32Range(d, src, op, float32(flo), float32(fhi), l, h) })
		} else {
			unFastF32Range(d, src, op, float32(flo), float32(fhi), 0, n)
		}
		return dst, true
	case []float64:
		src := any(t.Impl.Data).([]float64)[t.Impl.Offset : t.Impl.Offset+n]
		d := x[:n]
		if parallelWorkerCount() >= 2 && n >= elementwiseParallelThreshold {
			parallelFor(n, func(l, h int) { unFastF64Range(d, src, op, flo, fhi, l, h) })
		} else {
			unFastF64Range(d, src, op, flo, fhi, 0, n)
		}
		return dst, true
	}
	return nil, false
}

// unFastF32Range is the unary range kernel: op switch inlined per vector
// (禁跨函数传向量), Part-store tails bounded to exactly [i,hi). Bitwise
// mirror of the scalar lambdas (IfElse(mask,y)=mask?x:y，true 分支=接收者):
// NaN 由 NotEqual 自检路由回 v（fnRelu=Go 内建 max 传播 NaN、零 tie 取 +0）；
// clamp 保序 min>v 先于 v>max（退化 min>max 与标量一致）；±0 由 select 保位。
func unFastF32Range(dst, src []float32, op unOpCode, lo, hi float32, l, h int) {
	var z simd.Float32s
	vl := z.Len()
	zeros := simd.BroadcastFloat32s(0)
	zlo := simd.BroadcastFloat32s(lo)
	zhi := simd.BroadcastFloat32s(hi)
	i := l
	for ; i+vl <= h; i += vl {
		v := simd.LoadFloat32s(src[i:])
		isNan := v.NotEqual(v)
		var r simd.Float32s
		switch op {
		case unRelu:
			r = v.IfElse(isNan, v.IfElse(v.Greater(zeros), zeros))
		case unClamp:
			r = v.IfElse(isNan, zlo.IfElse(zlo.Greater(v), zhi.IfElse(v.Greater(zhi), v)))
		case unClampMin:
			r = v.IfElse(isNan, zlo.IfElse(zlo.Greater(v), v))
		case unClampMax:
			r = v.IfElse(isNan, zhi.IfElse(v.Greater(zhi), v))
		default: // unAbs
			r = v.Abs()
		}
		r.Store(dst[i : i+vl])
	}
	if i < h {
		v, _ := simd.LoadFloat32sPart(src[i:h])
		isNan := v.NotEqual(v)
		var r simd.Float32s
		switch op {
		case unRelu:
			r = v.IfElse(isNan, v.IfElse(v.Greater(zeros), zeros))
		case unClamp:
			r = v.IfElse(isNan, zlo.IfElse(zlo.Greater(v), zhi.IfElse(v.Greater(zhi), v)))
		case unClampMin:
			r = v.IfElse(isNan, zlo.IfElse(zlo.Greater(v), v))
		case unClampMax:
			r = v.IfElse(isNan, zhi.IfElse(v.Greater(zhi), v))
		default: // unAbs
			r = v.Abs()
		}
		r.StorePart(dst[i:h])
	}
}

// unFastF64Range is unFastF32Range in float64（lane 语义同上）.
func unFastF64Range(dst, src []float64, op unOpCode, lo, hi float64, l, h int) {
	var z simd.Float64s
	vl := z.Len()
	zeros := simd.BroadcastFloat64s(0)
	zlo := simd.BroadcastFloat64s(lo)
	zhi := simd.BroadcastFloat64s(hi)
	i := l
	for ; i+vl <= h; i += vl {
		v := simd.LoadFloat64s(src[i:])
		isNan := v.NotEqual(v)
		var r simd.Float64s
		switch op {
		case unRelu:
			r = v.IfElse(isNan, v.IfElse(v.Greater(zeros), zeros))
		case unClamp:
			r = v.IfElse(isNan, zlo.IfElse(zlo.Greater(v), zhi.IfElse(v.Greater(zhi), v)))
		case unClampMin:
			r = v.IfElse(isNan, zlo.IfElse(zlo.Greater(v), v))
		case unClampMax:
			r = v.IfElse(isNan, zhi.IfElse(v.Greater(zhi), v))
		default: // unAbs
			r = v.Abs()
		}
		r.Store(dst[i : i+vl])
	}
	if i < h {
		v, _ := simd.LoadFloat64sPart(src[i:h])
		isNan := v.NotEqual(v)
		var r simd.Float64s
		switch op {
		case unRelu:
			r = v.IfElse(isNan, v.IfElse(v.Greater(zeros), zeros))
		case unClamp:
			r = v.IfElse(isNan, zlo.IfElse(zlo.Greater(v), zhi.IfElse(v.Greater(zhi), v)))
		case unClampMin:
			r = v.IfElse(isNan, zlo.IfElse(zlo.Greater(v), v))
		case unClampMax:
			r = v.IfElse(isNan, zhi.IfElse(v.Greater(zhi), v))
		default: // unAbs
			r = v.Abs()
		}
		r.StorePart(dst[i:h])
	}
}

// transFast negotiates the transcendental fast tier (Exp/Tanh/Sigmoid/SiLU):
// unPrepare 门（contiguous f32/f64、fresh dst）+ 两级并行
// （elementwiseParallelThreshold 同款）。(nil,false) declines before any
// write (条文 2); scalar poly baseline (transcendental.go) is the bitwise
// oracle for every accepted input (条文 4).
func transFast[T DType](t *Tensor[T], op transOpCode) (*Tensor[T], bool) {
	dst, n, ok := unPrepare(t)
	if !ok {
		return nil, false
	}
	switch x := any(dst.Impl.Data).(type) {
	case []float32:
		src := any(t.Impl.Data).([]float32)[t.Impl.Offset : t.Impl.Offset+n]
		if parallelWorkerCount() >= 2 && n >= elementwiseParallelThreshold {
			parallelFor(n, func(l, h int) { transFastF32Range(x[:n], src, op, l, h) })
		} else {
			transFastF32Range(x[:n], src, op, 0, n)
		}
		return dst, true
	case []float64:
		src := any(t.Impl.Data).([]float64)[t.Impl.Offset : t.Impl.Offset+n]
		if parallelWorkerCount() >= 2 && n >= elementwiseParallelThreshold {
			parallelFor(n, func(l, h int) { transFastF64Range(x[:n], src, op, l, h) })
		} else {
			transFastF64Range(x[:n], src, op, 0, n)
		}
		return dst, true
	}
	return nil, false
}

// transFastF32Range runs the f32 transcendental kernel by widening the
// chunk into an f64 scratch (go1.27.5 simd 无 f32→f64 lane 加宽，也无
// f64→f32 收窄原语，故加宽/收窄走标量 RNE——与标量 polyExp32/polyTanh32
// 的 f64 分级 + float32 编码完全同序，位级一致)。
func transFastF32Range(dst, src []float32, op transOpCode, l, h int) {
	n := h - l
	if n <= 0 {
		return
	}
	// shortcut: 大块 scratch 每次分配约 1%（8MB 零化 vs 多项式计算），
	// lane 数据流要求与标量严格同序，不做分块复用。
	scratch := make([]float64, n)
	j := 0
	for i := l; i < h; i++ {
		scratch[j] = float64(src[i])
		j++
	}
	transFastF64Range(scratch, scratch, op, 0, n)
	j = 0
	for i := l; i < h; i++ {
		dst[i] = float32(scratch[j])
		j++
	}
}

// transFastF64Range is the f64 transcendental range kernel: op switch
// inlined per vector（禁跨函数传向量）, Part-load/Store 尾块, per-lane
// sequence identical to the scalar baselines (expHorner64/expPos64/
// tanhCore64/sigmoidK/siluK — 同常数、同运算顺序、两段舍入). IfElse(mask,y)
// = mask?x:y (true 分支=接收者).
func transFastF64Range(dst, src []float64, op transOpCode, l, h int) {
	var z simd.Float64s
	vl := z.Len()
	zero := simd.BroadcastFloat64s(0)
	one := simd.BroadcastFloat64s(1)
	half := simd.BroadcastFloat64s(0.5)
	two := simd.BroadcastFloat64s(2)
	inv256 := simd.BroadcastFloat64s(inv256)
	thB := simd.BroadcastFloat64s(tanhTh)
	// erf/gelu lane 常量。
	invS2 := simd.BroadcastFloat64s(invSqrt2)
	thrB := simd.BroadcastFloat64s(erfTh)
	t1B := simd.BroadcastFloat64s(erfT1)
	negOne := simd.BroadcastFloat64s(-1)
	var cG [21]simd.Float64s
	for k, c := range erfC {
		cG[k] = simd.BroadcastFloat64s(c)
	}
	var cQ [15]simd.Float64s
	for k, c := range erfQC {
		cQ[k] = simd.BroadcastFloat64s(c)
	}
	// log1p lane 常量（softplus/logsigmoid 共用）。
	twentyB := simd.BroadcastFloat64s(20)
	logThB := simd.BroadcastFloat64s(logTh)
	sqrt2B := simd.BroadcastFloat64s(sqrt2C)
	ln2B := simd.BroadcastFloat64s(ln2C)
	var cLS [7]simd.Float64s
	for k, c := range logSC {
		cLS[k] = simd.BroadcastFloat64s(c)
	}
	var cLH [7]simd.Float64s
	for k, c := range logHC {
		cLH[k] = simd.BroadcastFloat64s(c)
	}
	mantMaskB := simd.BroadcastUint64s(mantMask)
	oneTopB := simd.BroadcastUint64s(oneTop)
	b1023I := simd.BroadcastInt64s(1023)
	zeroI64 := simd.BroadcastInt64s(0)
	oneI64 := simd.BroadcastInt64s(1)
	oneShl := [5]simd.Int64s{simd.BroadcastInt64s(1), simd.BroadcastInt64s(2),
		simd.BroadcastInt64s(4), simd.BroadcastInt64s(8), simd.BroadcastInt64s(16)}
	wPow := [5]simd.Float64s{one, two, simd.BroadcastFloat64s(4),
		simd.BroadcastFloat64s(8), simd.BroadcastFloat64s(16)}
	// expC 常量 lane（Estrin 叶子用；一次广播，全程复用）。
	var cB [28]simd.Float64s
	for k, c := range expC {
		cB[k] = simd.BroadcastFloat64s(c)
	}
	i := l
	for ; i+vl <= h; i += vl {
		v := simd.LoadFloat64s(src[i:])
		var r simd.Float64s
		switch op {
		case trExp:
			// polyExp64/polyExp32 lanes: |x|·inv256 → Estrin(expC) → 8 次
			// 平方链 → 负侧取 1/E（f32 分级走同一 lane 序列，见 polyExp32）。
			neg := v.Less(zero)
			y := v.Abs().Mul(inv256)
			y2 := y.Mul(y)
			y4 := y2.Mul(y2)
			y8 := y4.Mul(y4)
			y16 := y8.Mul(y8)
			p01 := y.Mul(cB[1]).Add(cB[0])
			p23 := y.Mul(cB[3]).Add(cB[2])
			p45 := y.Mul(cB[5]).Add(cB[4])
			p67 := y.Mul(cB[7]).Add(cB[6])
			p89 := y.Mul(cB[9]).Add(cB[8])
			pAB := y.Mul(cB[11]).Add(cB[10])
			pCD := y.Mul(cB[13]).Add(cB[12])
			pEF := y.Mul(cB[15]).Add(cB[14])
			pGH := y.Mul(cB[17]).Add(cB[16])
			pIJ := y.Mul(cB[19]).Add(cB[18])
			pKL := y.Mul(cB[21]).Add(cB[20])
			pMN := y.Mul(cB[23]).Add(cB[22])
			pOP := y.Mul(cB[25]).Add(cB[24])
			pQR := y.Mul(cB[27]).Add(cB[26])
			a0 := p23.Mul(y2).Add(p01)
			a1 := p67.Mul(y2).Add(p45)
			a2 := pAB.Mul(y2).Add(p89)
			a3 := pEF.Mul(y2).Add(pCD)
			a4 := pIJ.Mul(y2).Add(pGH)
			a5 := pMN.Mul(y2).Add(pKL)
			a6 := pQR.Mul(y2).Add(pOP)
			b0 := a1.Mul(y4).Add(a0)
			b1 := a3.Mul(y4).Add(a2)
			b2 := a5.Mul(y4).Add(a4)
			c0 := b1.Mul(y8).Add(b0)
			c1 := a6.Mul(y8).Add(b2)
			e := c1.Mul(y16).Add(c0)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			r = one.Div(e).IfElse(neg, e)
		default: // trTanh/trSigmoid/trSilu 共享 tanh lane 序列（tanhCore64）
			w := v
			if op != trTanh {
				w = v.Mul(half) // sigmoid/silu 输入 x/2（2 的幂，精确）
			}
			ab := w.Abs()
			big := ab.Greater(thB)
			// 大 |x| 分支：e2 = expPos64(2|x|) lanes，t = 2/(e2+1)，
			// 负侧 t−1、正侧 1−t（符号由公式恢复）。
			y2 := ab.Mul(two).Mul(inv256)
			z4 := y2.Mul(y2)
			z8 := z4.Mul(z4)
			z16 := z8.Mul(z8)
			z32 := z16.Mul(z16)
			q01 := y2.Mul(cB[1]).Add(cB[0])
			q23 := y2.Mul(cB[3]).Add(cB[2])
			q45 := y2.Mul(cB[5]).Add(cB[4])
			q67 := y2.Mul(cB[7]).Add(cB[6])
			q89 := y2.Mul(cB[9]).Add(cB[8])
			qAB := y2.Mul(cB[11]).Add(cB[10])
			qCD := y2.Mul(cB[13]).Add(cB[12])
			qEF := y2.Mul(cB[15]).Add(cB[14])
			qGH := y2.Mul(cB[17]).Add(cB[16])
			qIJ := y2.Mul(cB[19]).Add(cB[18])
			qKL := y2.Mul(cB[21]).Add(cB[20])
			qMN := y2.Mul(cB[23]).Add(cB[22])
			qOP := y2.Mul(cB[25]).Add(cB[24])
			qQR := y2.Mul(cB[27]).Add(cB[26])
			r0 := q23.Mul(z4).Add(q01)
			r1 := q67.Mul(z4).Add(q45)
			r2 := qAB.Mul(z4).Add(q89)
			r3 := qEF.Mul(z4).Add(qCD)
			r4 := qIJ.Mul(z4).Add(qGH)
			r5 := qMN.Mul(z4).Add(qKL)
			r6 := qQR.Mul(z4).Add(qOP)
			s0 := r1.Mul(z8).Add(r0)
			s1 := r3.Mul(z8).Add(r2)
			s2 := r5.Mul(z8).Add(r4)
			t0 := s1.Mul(z16).Add(s0)
			t1 := r6.Mul(z16).Add(s2)
			e2 := t1.Mul(z32).Add(t0)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			tq := two.Div(e2.Add(one))
			large := tq.Sub(one).IfElse(w.Less(zero), one.Sub(tq))
			// 小 |x| 分支：奇式 x·g(x²)，Horner(tanhC)。
			z2 := w.Mul(w)
			p := simd.BroadcastFloat64s(tanhC[9])
			for k := 8; k >= 0; k-- {
				p = p.Mul(z2).Add(simd.BroadcastFloat64s(tanhC[k]))
			}
			th := large.IfElse(big, w.Mul(p))
			switch op {
			case trSilu:
				r = v.Mul(th.Add(one).Mul(half))
			case trSigmoid:
				r = th.Add(one).Mul(half)
			default:
				r = th
			}
		case trGelu:
			// geluF64 lanes: t=x·invSqrt2 → polyErf64 三段（|t|≥erfTh 钉
			// ±1、|t|≤erfT1 奇式 t·g(t²)、补段 1−a·e^{−t²}·q(t²)）→
			// 0.5·x·(1+erf)（0.5x 精确）。补段的 exp(-u) 复用 exp lane 序列
			// （u=t²≥0 直入，无符号拆分）；运算序与标量 geluF64/polyErf64
			// 逐运算同构。
			tv := v.Mul(invS2)
			ab := tv.Abs()
			big := ab.Greater(thrB)
			neg := tv.Less(zero)
			u := tv.Mul(tv)
			// 主段：Horner(erfC) 奇式。
			gp := cG[20]
			for k := 19; k >= 0; k-- {
				gp = gp.Mul(u).Add(cG[k])
			}
			erfA := tv.Mul(gp)
			// 补段：Horner(erfQC) + exp(-u) = 1/E。
			qp := cQ[14]
			for k := 13; k >= 0; k-- {
				qp = qp.Mul(u).Add(cQ[k])
			}
			eu := u.Mul(inv256)
			e2 := eu.Mul(eu)
			e4 := e2.Mul(e2)
			e8 := e4.Mul(e4)
			e16 := e8.Mul(e8)
			w01 := eu.Mul(cB[1]).Add(cB[0])
			w23 := eu.Mul(cB[3]).Add(cB[2])
			w45 := eu.Mul(cB[5]).Add(cB[4])
			w67 := eu.Mul(cB[7]).Add(cB[6])
			w89 := eu.Mul(cB[9]).Add(cB[8])
			wAB := eu.Mul(cB[11]).Add(cB[10])
			wCD := eu.Mul(cB[13]).Add(cB[12])
			wEF := eu.Mul(cB[15]).Add(cB[14])
			wGH := eu.Mul(cB[17]).Add(cB[16])
			wIJ := eu.Mul(cB[19]).Add(cB[18])
			wKL := eu.Mul(cB[21]).Add(cB[20])
			wMN := eu.Mul(cB[23]).Add(cB[22])
			wOP := eu.Mul(cB[25]).Add(cB[24])
			wQR := eu.Mul(cB[27]).Add(cB[26])
			x0 := w23.Mul(e2).Add(w01)
			x1 := w67.Mul(e2).Add(w45)
			x2 := wAB.Mul(e2).Add(w89)
			x3 := wEF.Mul(e2).Add(wCD)
			x4 := wIJ.Mul(e2).Add(wGH)
			x5 := wMN.Mul(e2).Add(wKL)
			x6 := wQR.Mul(e2).Add(wOP)
			y0 := x1.Mul(e4).Add(x0)
			y1 := x3.Mul(e4).Add(x2)
			y2 := x5.Mul(e4).Add(x4)
			z0 := y1.Mul(e8).Add(y0)
			z1 := x6.Mul(e8).Add(y2)
			eE := z1.Mul(e16).Add(z0)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			erfc := ab.Mul(one.Div(eE)).Mul(qp)
			// neg ? erfc−1 : 1−erfc（IfElse(mask,y)=mask?接收者:y）；
			// 主段/补段按 ab>erfT1 分（main），钉值按 ab>erfTh 分（big）。
			erfB := erfc.Sub(one).IfElse(neg, one.Sub(erfc))
			main := ab.Greater(t1B)
			inner := erfB.IfElse(main, erfA)
			pin := negOne.IfElse(neg, one)
			erf := pin.IfElse(big, inner)
			r = v.Mul(half).Mul(one.Add(erf))
		case trSoftplus:
			// softplusF64 lanes: x>20 钉 x（aten 阈值选择），否则
			// log1p(exp(x))。exp lane 与 trExp 同构（负侧 1/E）；log1p
			// lane 与 polyLog1p64 同构。
			neg := v.Less(zero)
			ay := v.Abs().Mul(inv256)
			ey2 := ay.Mul(ay)
			ey4 := ey2.Mul(ey2)
			ey8 := ey4.Mul(ey4)
			ey16 := ey8.Mul(ey8)
			e01 := ay.Mul(cB[1]).Add(cB[0])
			e23 := ay.Mul(cB[3]).Add(cB[2])
			e45 := ay.Mul(cB[5]).Add(cB[4])
			e67 := ay.Mul(cB[7]).Add(cB[6])
			e89 := ay.Mul(cB[9]).Add(cB[8])
			eAB := ay.Mul(cB[11]).Add(cB[10])
			eCD := ay.Mul(cB[13]).Add(cB[12])
			eEF := ay.Mul(cB[15]).Add(cB[14])
			eGH := ay.Mul(cB[17]).Add(cB[16])
			eIJ := ay.Mul(cB[19]).Add(cB[18])
			eKL := ay.Mul(cB[21]).Add(cB[20])
			eMN := ay.Mul(cB[23]).Add(cB[22])
			eOP := ay.Mul(cB[25]).Add(cB[24])
			eQR := ay.Mul(cB[27]).Add(cB[26])
			ea0 := e23.Mul(ey2).Add(e01)
			ea1 := e67.Mul(ey2).Add(e45)
			ea2 := eAB.Mul(ey2).Add(e89)
			ea3 := eEF.Mul(ey2).Add(eCD)
			ea4 := eIJ.Mul(ey2).Add(eGH)
			ea5 := eMN.Mul(ey2).Add(eKL)
			ea6 := eQR.Mul(ey2).Add(eOP)
			eb0 := ea1.Mul(ey4).Add(ea0)
			eb1 := ea3.Mul(ey4).Add(ea2)
			eb2 := ea5.Mul(ey4).Add(ea4)
			ec0 := eb1.Mul(ey8).Add(eb0)
			ec1 := ea6.Mul(ey8).Add(eb2)
			ee := ec1.Mul(ey16).Add(ec0)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			u := one.Div(ee).IfElse(neg, ee)
			gt20 := v.Greater(twentyB)
			// polyLog1p64 lane（0 ≤ u ≤ ~2^29；与标量 polyLog1p64 逐
			// 运算同构）：NaN 直通；小参数奇式级数；主域位提取归约
			// （m∈[1,2) 位掩码精确 → √2 分界 0.5 缩放、k 经指数域整数
			// → 5 位加权选和浮点化）。
			small := u.Less(logThB)
			nanM := u.NotEqual(u)
			vv := one.Add(u)
			bi := vv.ToBits()
			eInt := bi.ShiftAllRight(52).BitsToInt64().Sub(b1023I)
			m := bi.And(mantMaskB).Or(oneTopB).BitsToFloat64()
			bigM := m.Greater(sqrt2B)
			m2 := m.Mul(half).IfElse(bigM, m)
			kI := eInt.Add(oneI64.IfElse(bigM, zeroI64))
			kF := zero
			for pj := 0; pj < 5; pj++ {
				kF = kF.Add(wPow[pj].IfElse(kI.And(oneShl[pj]).Greater(zeroI64), zero))
			}
			f := m2.Sub(one)
			s := f.Div(two.Add(f))
			w := s.Mul(s)
			h := cLH[6]
			for k2 := 5; k2 >= 0; k2-- {
				h = h.Mul(w).Add(cLH[k2])
			}
			lg := kF.Mul(ln2B).Add(s.Mul(h))
			sp := cLS[6]
			for k2 := 5; k2 >= 0; k2-- {
				sp = sp.Mul(u).Add(cLS[k2])
			}
			lg = u.Mul(sp).IfElse(small, lg)
			lg = u.IfElse(nanM, lg)
			r = v.IfElse(gt20, lg)
		case trLogSigmoid:
			// logSigmoidF64 lanes: u = exp(−|x|)（expPos 同构，无符号
			// 拆分），lg = log1p(u)（与 trSoftplus 同一条 lane 序列），
			// x<0 取 x−lg、否则 −lg（NaN 经 x−lg 直通）。
			abv := v.Abs()
			ay := abv.Mul(inv256)
			ey2 := ay.Mul(ay)
			ey4 := ey2.Mul(ey2)
			ey8 := ey4.Mul(ey4)
			ey16 := ey8.Mul(ey8)
			e01 := ay.Mul(cB[1]).Add(cB[0])
			e23 := ay.Mul(cB[3]).Add(cB[2])
			e45 := ay.Mul(cB[5]).Add(cB[4])
			e67 := ay.Mul(cB[7]).Add(cB[6])
			e89 := ay.Mul(cB[9]).Add(cB[8])
			eAB := ay.Mul(cB[11]).Add(cB[10])
			eCD := ay.Mul(cB[13]).Add(cB[12])
			eEF := ay.Mul(cB[15]).Add(cB[14])
			eGH := ay.Mul(cB[17]).Add(cB[16])
			eIJ := ay.Mul(cB[19]).Add(cB[18])
			eKL := ay.Mul(cB[21]).Add(cB[20])
			eMN := ay.Mul(cB[23]).Add(cB[22])
			eOP := ay.Mul(cB[25]).Add(cB[24])
			eQR := ay.Mul(cB[27]).Add(cB[26])
			ea0 := e23.Mul(ey2).Add(e01)
			ea1 := e67.Mul(ey2).Add(e45)
			ea2 := eAB.Mul(ey2).Add(e89)
			ea3 := eEF.Mul(ey2).Add(eCD)
			ea4 := eIJ.Mul(ey2).Add(eGH)
			ea5 := eMN.Mul(ey2).Add(eKL)
			ea6 := eQR.Mul(ey2).Add(eOP)
			eb0 := ea1.Mul(ey4).Add(ea0)
			eb1 := ea3.Mul(ey4).Add(ea2)
			eb2 := ea5.Mul(ey4).Add(ea4)
			ec0 := eb1.Mul(ey8).Add(eb0)
			ec1 := ea6.Mul(ey8).Add(eb2)
			ee := ec1.Mul(ey16).Add(ec0)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			u := one.Div(ee)
			negV := v.Less(zero)
			// polyLog1p64 lane（0 ≤ u ≤ ~2^29；与标量 polyLog1p64 逐
			// 运算同构）：NaN 直通；小参数奇式级数；主域位提取归约
			// （m∈[1,2) 位掩码精确 → √2 分界 0.5 缩放、k 经指数域整数
			// → 5 位加权选和浮点化）。
			small := u.Less(logThB)
			nanM := u.NotEqual(u)
			vv := one.Add(u)
			bi := vv.ToBits()
			eInt := bi.ShiftAllRight(52).BitsToInt64().Sub(b1023I)
			m := bi.And(mantMaskB).Or(oneTopB).BitsToFloat64()
			bigM := m.Greater(sqrt2B)
			m2 := m.Mul(half).IfElse(bigM, m)
			kI := eInt.Add(oneI64.IfElse(bigM, zeroI64))
			kF := zero
			for pj := 0; pj < 5; pj++ {
				kF = kF.Add(wPow[pj].IfElse(kI.And(oneShl[pj]).Greater(zeroI64), zero))
			}
			f := m2.Sub(one)
			s := f.Div(two.Add(f))
			w := s.Mul(s)
			h := cLH[6]
			for k2 := 5; k2 >= 0; k2-- {
				h = h.Mul(w).Add(cLH[k2])
			}
			lg := kF.Mul(ln2B).Add(s.Mul(h))
			sp := cLS[6]
			for k2 := 5; k2 >= 0; k2-- {
				sp = sp.Mul(u).Add(cLS[k2])
			}
			lg = u.Mul(sp).IfElse(small, lg)
			lg = u.IfElse(nanM, lg)
			r = v.Sub(lg).IfElse(negV, lg.Neg())
		}
		r.Store(dst[i : i+vl])
	}
	if i < h {
		v, _ := simd.LoadFloat64sPart(src[i:h])
		var r simd.Float64s
		switch op {
		case trExp:
			neg := v.Less(zero)
			y := v.Abs().Mul(inv256)
			y2 := y.Mul(y)
			y4 := y2.Mul(y2)
			y8 := y4.Mul(y4)
			y16 := y8.Mul(y8)
			p01 := y.Mul(cB[1]).Add(cB[0])
			p23 := y.Mul(cB[3]).Add(cB[2])
			p45 := y.Mul(cB[5]).Add(cB[4])
			p67 := y.Mul(cB[7]).Add(cB[6])
			p89 := y.Mul(cB[9]).Add(cB[8])
			pAB := y.Mul(cB[11]).Add(cB[10])
			pCD := y.Mul(cB[13]).Add(cB[12])
			pEF := y.Mul(cB[15]).Add(cB[14])
			pGH := y.Mul(cB[17]).Add(cB[16])
			pIJ := y.Mul(cB[19]).Add(cB[18])
			pKL := y.Mul(cB[21]).Add(cB[20])
			pMN := y.Mul(cB[23]).Add(cB[22])
			pOP := y.Mul(cB[25]).Add(cB[24])
			pQR := y.Mul(cB[27]).Add(cB[26])
			a0 := p23.Mul(y2).Add(p01)
			a1 := p67.Mul(y2).Add(p45)
			a2 := pAB.Mul(y2).Add(p89)
			a3 := pEF.Mul(y2).Add(pCD)
			a4 := pIJ.Mul(y2).Add(pGH)
			a5 := pMN.Mul(y2).Add(pKL)
			a6 := pQR.Mul(y2).Add(pOP)
			b0 := a1.Mul(y4).Add(a0)
			b1 := a3.Mul(y4).Add(a2)
			b2 := a5.Mul(y4).Add(a4)
			c0 := b1.Mul(y8).Add(b0)
			c1 := a6.Mul(y8).Add(b2)
			e := c1.Mul(y16).Add(c0)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			e = e.Mul(e)
			r = one.Div(e).IfElse(neg, e)
		default:
			w := v
			if op != trTanh {
				w = v.Mul(half)
			}
			ab := w.Abs()
			big := ab.Greater(thB)
			ty := ab.Mul(two).Mul(inv256)
			tz4 := ty.Mul(ty)
			tz8 := tz4.Mul(tz4)
			tz16 := tz8.Mul(tz8)
			tz32 := tz16.Mul(tz16)
			tq01 := ty.Mul(cB[1]).Add(cB[0])
			tq23 := ty.Mul(cB[3]).Add(cB[2])
			tq45 := ty.Mul(cB[5]).Add(cB[4])
			tq67 := ty.Mul(cB[7]).Add(cB[6])
			tq89 := ty.Mul(cB[9]).Add(cB[8])
			tqAB := ty.Mul(cB[11]).Add(cB[10])
			tqCD := ty.Mul(cB[13]).Add(cB[12])
			tqEF := ty.Mul(cB[15]).Add(cB[14])
			tqGH := ty.Mul(cB[17]).Add(cB[16])
			tqIJ := ty.Mul(cB[19]).Add(cB[18])
			tqKL := ty.Mul(cB[21]).Add(cB[20])
			tqMN := ty.Mul(cB[23]).Add(cB[22])
			tqOP := ty.Mul(cB[25]).Add(cB[24])
			tqQR := ty.Mul(cB[27]).Add(cB[26])
			tr0 := tq23.Mul(tz4).Add(tq01)
			tr1 := tq67.Mul(tz4).Add(tq45)
			tr2 := tqAB.Mul(tz4).Add(tq89)
			tr3 := tqEF.Mul(tz4).Add(tqCD)
			tr4 := tqIJ.Mul(tz4).Add(tqGH)
			tr5 := tqMN.Mul(tz4).Add(tqKL)
			tr6 := tqQR.Mul(tz4).Add(tqOP)
			ts0 := tr1.Mul(tz8).Add(tr0)
			ts1 := tr3.Mul(tz8).Add(tr2)
			ts2 := tr5.Mul(tz8).Add(tr4)
			tt0 := ts1.Mul(tz16).Add(ts0)
			tt1 := tr6.Mul(tz16).Add(ts2)
			e2 := tt1.Mul(tz32).Add(tt0)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			e2 = e2.Mul(e2)
			tq := two.Div(e2.Add(one))
			large := tq.Sub(one).IfElse(w.Less(zero), one.Sub(tq))
			z2 := w.Mul(w)
			p := simd.BroadcastFloat64s(tanhC[9])
			for k := 8; k >= 0; k-- {
				p = p.Mul(z2).Add(simd.BroadcastFloat64s(tanhC[k]))
			}
			th := large.IfElse(big, w.Mul(p))
			switch op {
			case trSilu:
				r = v.Mul(th.Add(one).Mul(half))
			case trSigmoid:
				r = th.Add(one).Mul(half)
			default:
				r = th
			}
		case trGelu:
			tv := v.Mul(invS2)
			ab := tv.Abs()
			big := ab.Greater(thrB)
			neg := tv.Less(zero)
			u := tv.Mul(tv)
			gp := cG[20]
			for k := 19; k >= 0; k-- {
				gp = gp.Mul(u).Add(cG[k])
			}
			erfA := tv.Mul(gp)
			qp := cQ[14]
			for k := 13; k >= 0; k-- {
				qp = qp.Mul(u).Add(cQ[k])
			}
			eu := u.Mul(inv256)
			e2 := eu.Mul(eu)
			e4 := e2.Mul(e2)
			e8 := e4.Mul(e4)
			e16 := e8.Mul(e8)
			w01 := eu.Mul(cB[1]).Add(cB[0])
			w23 := eu.Mul(cB[3]).Add(cB[2])
			w45 := eu.Mul(cB[5]).Add(cB[4])
			w67 := eu.Mul(cB[7]).Add(cB[6])
			w89 := eu.Mul(cB[9]).Add(cB[8])
			wAB := eu.Mul(cB[11]).Add(cB[10])
			wCD := eu.Mul(cB[13]).Add(cB[12])
			wEF := eu.Mul(cB[15]).Add(cB[14])
			wGH := eu.Mul(cB[17]).Add(cB[16])
			wIJ := eu.Mul(cB[19]).Add(cB[18])
			wKL := eu.Mul(cB[21]).Add(cB[20])
			wMN := eu.Mul(cB[23]).Add(cB[22])
			wOP := eu.Mul(cB[25]).Add(cB[24])
			wQR := eu.Mul(cB[27]).Add(cB[26])
			x0 := w23.Mul(e2).Add(w01)
			x1 := w67.Mul(e2).Add(w45)
			x2 := wAB.Mul(e2).Add(w89)
			x3 := wEF.Mul(e2).Add(wCD)
			x4 := wIJ.Mul(e2).Add(wGH)
			x5 := wMN.Mul(e2).Add(wKL)
			x6 := wQR.Mul(e2).Add(wOP)
			y0 := x1.Mul(e4).Add(x0)
			y1 := x3.Mul(e4).Add(x2)
			y2 := x5.Mul(e4).Add(x4)
			z0 := y1.Mul(e8).Add(y0)
			z1 := x6.Mul(e8).Add(y2)
			eE := z1.Mul(e16).Add(z0)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			eE = eE.Mul(eE)
			erfc := ab.Mul(one.Div(eE)).Mul(qp)
			// neg ? erfc−1 : 1−erfc（IfElse(mask,y)=mask?接收者:y）；
			// 主段/补段按 ab>erfT1 分（main），钉值按 ab>erfTh 分（big）。
			erfB := erfc.Sub(one).IfElse(neg, one.Sub(erfc))
			main := ab.Greater(t1B)
			inner := erfB.IfElse(main, erfA)
			pin := negOne.IfElse(neg, one)
			erf := pin.IfElse(big, inner)
			r = v.Mul(half).Mul(one.Add(erf))
		case trSoftplus:
			neg := v.Less(zero)
			ay := v.Abs().Mul(inv256)
			ey2 := ay.Mul(ay)
			ey4 := ey2.Mul(ey2)
			ey8 := ey4.Mul(ey4)
			ey16 := ey8.Mul(ey8)
			e01 := ay.Mul(cB[1]).Add(cB[0])
			e23 := ay.Mul(cB[3]).Add(cB[2])
			e45 := ay.Mul(cB[5]).Add(cB[4])
			e67 := ay.Mul(cB[7]).Add(cB[6])
			e89 := ay.Mul(cB[9]).Add(cB[8])
			eAB := ay.Mul(cB[11]).Add(cB[10])
			eCD := ay.Mul(cB[13]).Add(cB[12])
			eEF := ay.Mul(cB[15]).Add(cB[14])
			eGH := ay.Mul(cB[17]).Add(cB[16])
			eIJ := ay.Mul(cB[19]).Add(cB[18])
			eKL := ay.Mul(cB[21]).Add(cB[20])
			eMN := ay.Mul(cB[23]).Add(cB[22])
			eOP := ay.Mul(cB[25]).Add(cB[24])
			eQR := ay.Mul(cB[27]).Add(cB[26])
			ea0 := e23.Mul(ey2).Add(e01)
			ea1 := e67.Mul(ey2).Add(e45)
			ea2 := eAB.Mul(ey2).Add(e89)
			ea3 := eEF.Mul(ey2).Add(eCD)
			ea4 := eIJ.Mul(ey2).Add(eGH)
			ea5 := eMN.Mul(ey2).Add(eKL)
			ea6 := eQR.Mul(ey2).Add(eOP)
			eb0 := ea1.Mul(ey4).Add(ea0)
			eb1 := ea3.Mul(ey4).Add(ea2)
			eb2 := ea5.Mul(ey4).Add(ea4)
			ec0 := eb1.Mul(ey8).Add(eb0)
			ec1 := ea6.Mul(ey8).Add(eb2)
			ee := ec1.Mul(ey16).Add(ec0)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			u := one.Div(ee).IfElse(neg, ee)
			gt20 := v.Greater(twentyB)
			// polyLog1p64 lane（0 ≤ u ≤ ~2^29；与标量 polyLog1p64 逐
			// 运算同构）：NaN 直通；小参数奇式级数；主域位提取归约
			// （m∈[1,2) 位掩码精确 → √2 分界 0.5 缩放、k 经指数域整数
			// → 5 位加权选和浮点化）。
			small := u.Less(logThB)
			nanM := u.NotEqual(u)
			vv := one.Add(u)
			bi := vv.ToBits()
			eInt := bi.ShiftAllRight(52).BitsToInt64().Sub(b1023I)
			m := bi.And(mantMaskB).Or(oneTopB).BitsToFloat64()
			bigM := m.Greater(sqrt2B)
			m2 := m.Mul(half).IfElse(bigM, m)
			kI := eInt.Add(oneI64.IfElse(bigM, zeroI64))
			kF := zero
			for pj := 0; pj < 5; pj++ {
				kF = kF.Add(wPow[pj].IfElse(kI.And(oneShl[pj]).Greater(zeroI64), zero))
			}
			f := m2.Sub(one)
			s := f.Div(two.Add(f))
			w := s.Mul(s)
			h := cLH[6]
			for k2 := 5; k2 >= 0; k2-- {
				h = h.Mul(w).Add(cLH[k2])
			}
			lg := kF.Mul(ln2B).Add(s.Mul(h))
			sp := cLS[6]
			for k2 := 5; k2 >= 0; k2-- {
				sp = sp.Mul(u).Add(cLS[k2])
			}
			lg = u.Mul(sp).IfElse(small, lg)
			lg = u.IfElse(nanM, lg)
			r = v.IfElse(gt20, lg)
		case trLogSigmoid:
			abv := v.Abs()
			ay := abv.Mul(inv256)
			ey2 := ay.Mul(ay)
			ey4 := ey2.Mul(ey2)
			ey8 := ey4.Mul(ey4)
			ey16 := ey8.Mul(ey8)
			e01 := ay.Mul(cB[1]).Add(cB[0])
			e23 := ay.Mul(cB[3]).Add(cB[2])
			e45 := ay.Mul(cB[5]).Add(cB[4])
			e67 := ay.Mul(cB[7]).Add(cB[6])
			e89 := ay.Mul(cB[9]).Add(cB[8])
			eAB := ay.Mul(cB[11]).Add(cB[10])
			eCD := ay.Mul(cB[13]).Add(cB[12])
			eEF := ay.Mul(cB[15]).Add(cB[14])
			eGH := ay.Mul(cB[17]).Add(cB[16])
			eIJ := ay.Mul(cB[19]).Add(cB[18])
			eKL := ay.Mul(cB[21]).Add(cB[20])
			eMN := ay.Mul(cB[23]).Add(cB[22])
			eOP := ay.Mul(cB[25]).Add(cB[24])
			eQR := ay.Mul(cB[27]).Add(cB[26])
			ea0 := e23.Mul(ey2).Add(e01)
			ea1 := e67.Mul(ey2).Add(e45)
			ea2 := eAB.Mul(ey2).Add(e89)
			ea3 := eEF.Mul(ey2).Add(eCD)
			ea4 := eIJ.Mul(ey2).Add(eGH)
			ea5 := eMN.Mul(ey2).Add(eKL)
			ea6 := eQR.Mul(ey2).Add(eOP)
			eb0 := ea1.Mul(ey4).Add(ea0)
			eb1 := ea3.Mul(ey4).Add(ea2)
			eb2 := ea5.Mul(ey4).Add(ea4)
			ec0 := eb1.Mul(ey8).Add(eb0)
			ec1 := ea6.Mul(ey8).Add(eb2)
			ee := ec1.Mul(ey16).Add(ec0)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			ee = ee.Mul(ee)
			u := one.Div(ee)
			negV := v.Less(zero)
			// polyLog1p64 lane（0 ≤ u ≤ ~2^29；与标量 polyLog1p64 逐
			// 运算同构）：NaN 直通；小参数奇式级数；主域位提取归约
			// （m∈[1,2) 位掩码精确 → √2 分界 0.5 缩放、k 经指数域整数
			// → 5 位加权选和浮点化）。
			small := u.Less(logThB)
			nanM := u.NotEqual(u)
			vv := one.Add(u)
			bi := vv.ToBits()
			eInt := bi.ShiftAllRight(52).BitsToInt64().Sub(b1023I)
			m := bi.And(mantMaskB).Or(oneTopB).BitsToFloat64()
			bigM := m.Greater(sqrt2B)
			m2 := m.Mul(half).IfElse(bigM, m)
			kI := eInt.Add(oneI64.IfElse(bigM, zeroI64))
			kF := zero
			for pj := 0; pj < 5; pj++ {
				kF = kF.Add(wPow[pj].IfElse(kI.And(oneShl[pj]).Greater(zeroI64), zero))
			}
			f := m2.Sub(one)
			s := f.Div(two.Add(f))
			w := s.Mul(s)
			h := cLH[6]
			for k2 := 5; k2 >= 0; k2-- {
				h = h.Mul(w).Add(cLH[k2])
			}
			lg := kF.Mul(ln2B).Add(s.Mul(h))
			sp := cLS[6]
			for k2 := 5; k2 >= 0; k2-- {
				sp = sp.Mul(u).Add(cLS[k2])
			}
			lg = u.Mul(sp).IfElse(small, lg)
			lg = u.IfElse(nanM, lg)
			r = v.Sub(lg).IfElse(negV, lg.Neg())
		}
		r.StorePart(dst[i:h])
	}
}
