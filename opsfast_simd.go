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
		j := 0
		for ; j+vl <= n; j += vl {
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
		if j < n {
			// 部分向量尾列：Part lane 与向量 body 同款 RNE mul/add，
			// 逐位一致（条文 4）
			mmRowPanelTailF32(out[s*n:(s+8)*n], ad[s*k:], bd, n, k, 8, j, n)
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
		j := 0
		for ; j+vl <= n; j += vl {
			var acc simd.Float32s
			for kk := range k {
				av := simd.BroadcastFloat32s(ad[i*k+kk])
				acc = acc.Add(av.Mul(simd.LoadFloat32s(bd[kk*n+j:])))
			}
			acc.Store(row[j:])
		}
		if j < n {
			mmRowPanelTailF32(out[i*n:(i+1)*n], ad[i*k:], bd, n, k, 1, j, n)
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
	if d.bK != n {
		return false // b 行内非连续：整段拒绝，回标量核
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
		j := 0
		for ; j+vl <= n; j += vl {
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
		if j < n {
			mmRowPanelTailF64(out[s*n:(s+8)*n], ad[s*k:], bd, n, k, 8, j, n)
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
		j := 0
		for ; j+vl <= n; j += vl {
			var acc simd.Float64s
			for kk := range k {
				av := simd.BroadcastFloat64s(ad[i*k+kk])
				acc = acc.Add(av.Mul(simd.LoadFloat64s(bd[kk*n+j:])))
			}
			acc.Store(row[j:])
		}
		if j < n {
			mmRowPanelTailF64(out[i*n:(i+1)*n], ad[i*k:], bd, n, k, 1, j, n)
		}
	}
}

// mmFastBlockRange is the 2D-tile simd kernel over rows [lo,hi) × cols
// [clo,chi) of the flattened (batch,row) unit space — the parallel wrapper's
// split for skinny-M/huge-N GEMMs (row-major b; the conv im2col layout is
// the dominant instance). Same row-major-b gates as
// mmFastF32Range (bN==1, bK==n); any col range works (partial vl tails fall
// to the scalar sub-loop, same Mul/Add rounding ⇒ bitwise vs the scalar
// mmBlockRange). Per-element accumulation stays the ascending-kk left fold.
func mmFastBlockRange[F float32 | float64](out, ad, bd []F, d mmDims, lo, hi, clo, chi int) bool {
	switch ao := any(ad).(type) {
	case []float32:
		return mmFastF32Block(any(out).([]float32), ao, any(bd).([]float32), d, lo, hi, clo, chi)
	case []float64:
		return mmFastF64Block(any(out).([]float64), ao, any(bd).([]float64), d, lo, hi, clo, chi)
	}
	return false
}

func mmFastF32Block(out, ad, bd []float32, d mmDims, lo, hi, clo, chi int) bool {
	if d.bN != 1 || d.bK != d.n {
		return false
	}
	if d.m == 0 || lo >= hi || clo >= chi {
		return true // 空 tile：与串行空循环等价
	}
	n, k := d.n, d.k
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
			asrc = gatherRowsF32(ad[ao:], d.aM, d.aK, i0, rows, k)
		} else {
			asrc = asrc[i0*k:]
		}
		mmRowPanel8BlockF32(out[base:base+rows*n], asrc, bd[bo:], n, k, rows, clo, chi)
	}
	return true
}

// mmRowPanel8BlockF32 computes rows [0,rows) × cols [clo,chi) of one slot's
// local view: out[i*n+j] = Σ_k a[i*k+kk]·b[kk*n+j], the 8-row register panel
// over vl-lane B segments with a scalar partial-vl tail.
func mmRowPanel8BlockF32(out, ad, bd []float32, n, k, rows, clo, chi int) {
	var z simd.Float32s
	vl := z.Len()
	i8 := rows - rows%8
	for s := 0; s < i8; s += 8 {
		j := clo
		for ; j+vl <= chi; j += vl {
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
		if j < chi {
			mmRowPanelTailF32(out[s*n:(s+8)*n], ad[s*k:], bd, n, k, 8, j, chi)
		}
	}
	if i8 < rows {
		rowsTail := rows - i8
		j := clo
		for ; j+vl <= chi; j += vl {
			for ii := range rowsTail {
				row := out[(i8+ii)*n : (i8+ii+1)*n]
				var acc simd.Float32s
				for kk := range k {
					av := simd.BroadcastFloat32s(ad[(i8+ii)*k+kk])
					acc = acc.Add(av.Mul(simd.LoadFloat32s(bd[kk*n+j:])))
				}
				acc.Store(row[j:])
			}
		}
		if j < chi {
			mmRowPanelTailF32(out[i8*n:], ad[i8*k:], bd, n, k, rowsTail, j, chi)
		}
	}
}

// mmRowScalarBlockF32 is the scalar sub-loop for partial-vl column tails:
// rows [0,rr) × cols [clo,chi), one strict ascending-kk left fold per
// element — identical rounding to the vector lanes.
func mmRowScalarBlockF32(out, ad, bd []float32, n, k, rr, clo, chi int) {
	for i := range rr {
		for j := clo; j < chi; j++ {
			var s float32
			for kk := range k {
				s += ad[i*k+kk] * bd[kk*n+j]
			}
			out[i*n+j] = s
		}
	}
}

// mmRowPanelTailF32 is the partial-vl column tail ([clo,chi), len < vl) of
// the 8-row panel, computed on Part lanes — the same Mul/Add rounding as the
// full-vector body (only lanes [clo,chi) load/store), so the result stays
// bitwise identical to the scalar tail it replaces.
func mmRowPanelTailF32(out, ad, bd []float32, n, k, rows, clo, chi int) {
	var z simd.Float32s
	vl := z.Len()
	if chi-clo >= vl || chi <= clo {
		mmRowScalarBlockF32(out, ad, bd, n, k, rows, clo, chi)
		return
	}
	i8 := rows - rows%8
	for s := 0; s < i8; s += 8 {
		var accs [8]simd.Float32s
		for kk := range k {
			bseg, _ := simd.LoadFloat32sPart(bd[kk*n+clo : kk*n+chi])
			for ii := range 8 {
				av := simd.BroadcastFloat32s(ad[(s+ii)*k+kk])
				accs[ii] = accs[ii].Add(av.Mul(bseg))
			}
		}
		for ii := range 8 {
			accs[ii].StorePart(out[ii*n+clo : ii*n+chi])
		}
	}
	for i := i8; i < rows; i++ {
		var acc simd.Float32s
		for kk := range k {
			bseg, _ := simd.LoadFloat32sPart(bd[kk*n+clo : kk*n+chi])
			acc = acc.Add(simd.BroadcastFloat32s(ad[i*k+kk]).Mul(bseg))
		}
		acc.StorePart(out[i*n+clo : i*n+chi])
	}
}

// mmRowPanelTailF64 is the f64 twin of mmRowPanelTailF32.
func mmRowPanelTailF64(out, ad, bd []float64, n, k, rows, clo, chi int) {
	var z simd.Float64s
	vl := z.Len()
	if chi-clo >= vl || chi <= clo {
		mmRowScalarBlockF64(out, ad, bd, n, k, rows, clo, chi)
		return
	}
	i8 := rows - rows%8
	for s := 0; s < i8; s += 8 {
		var accs [8]simd.Float64s
		for kk := range k {
			bseg, _ := simd.LoadFloat64sPart(bd[kk*n+clo : kk*n+chi])
			for ii := range 8 {
				av := simd.BroadcastFloat64s(ad[(s+ii)*k+kk])
				accs[ii] = accs[ii].Add(av.Mul(bseg))
			}
		}
		for ii := range 8 {
			accs[ii].StorePart(out[ii*n+clo : ii*n+chi])
		}
	}
	for i := i8; i < rows; i++ {
		var acc simd.Float64s
		for kk := range k {
			bseg, _ := simd.LoadFloat64sPart(bd[kk*n+clo : kk*n+chi])
			acc = acc.Add(simd.BroadcastFloat64s(ad[i*k+kk]).Mul(bseg))
		}
		acc.StorePart(out[i*n+clo : i*n+chi])
	}
}

func mmFastF64Block(out, ad, bd []float64, d mmDims, lo, hi, clo, chi int) bool {
	if d.bN != 1 || d.bK != d.n {
		return false
	}
	if d.m == 0 || lo >= hi || clo >= chi {
		return true
	}
	n, k := d.n, d.k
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
		mmRowPanel8BlockF64(out[base:base+rows*n], asrc, bd[bo:], n, k, rows, clo, chi)
	}
	return true
}

// mmRowPanel8BlockF64 is the f64 twin of mmRowPanel8BlockF32.
func mmRowPanel8BlockF64(out, ad, bd []float64, n, k, rows, clo, chi int) {
	var z simd.Float64s
	vl := z.Len()
	i8 := rows - rows%8
	for s := 0; s < i8; s += 8 {
		j := clo
		for ; j+vl <= chi; j += vl {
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
		if j < chi {
			mmRowPanelTailF64(out[s*n:(s+8)*n], ad[s*k:], bd, n, k, 8, j, chi)
		}
	}
	if i8 < rows {
		rowsTail := rows - i8
		j := clo
		for ; j+vl <= chi; j += vl {
			for ii := range rowsTail {
				row := out[(i8+ii)*n : (i8+ii+1)*n]
				var acc simd.Float64s
				for kk := range k {
					av := simd.BroadcastFloat64s(ad[(i8+ii)*k+kk])
					acc = acc.Add(av.Mul(simd.LoadFloat64s(bd[kk*n+j:])))
				}
				acc.Store(row[j:])
			}
		}
		if j < chi {
			mmRowPanelTailF64(out[i8*n:], ad[i8*k:], bd, n, k, rowsTail, j, chi)
		}
	}
}

// mmRowScalarBlockF64 is the f64 twin of mmRowScalarBlockF32.
func mmRowScalarBlockF64(out, ad, bd []float64, n, k, rr, clo, chi int) {
	for i := range rr {
		for j := clo; j < chi; j++ {
			var s float64
			for kk := range k {
				s += ad[i*k+kk] * bd[kk*n+j]
			}
			out[i*n+j] = s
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
	if d.bK != n {
		return false // b 行内非连续：整段拒绝，回标量核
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
