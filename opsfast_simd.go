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
// (bN==1, the row-major case). Each (i,j) block accumulates k-dot products in
// a register via MulAdd; any other b layout returns false for the scalar loop.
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

func mmFastF32Range(out, ad, bd []float32, d mmDims, lo, hi int) bool {
	if d.bN != 1 {
		return false
	}
	if d.m == 0 || lo >= hi {
		return true // 空输出：与串行空循环等价
	}
	var z simd.Float32s
	vl := z.Len()
	m, n, k := d.m, d.n, d.k
	u := lo
	for flat := lo / m; u < hi; flat++ {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		base := flat * m * n
		for i := u - flat*m; i < m && u < hi; i, u = i+1, u+1 {
			aRow := ao + i*d.aM
			row := out[base+i*n : base+(i+1)*n]
			for j := 0; j < n; j += vl {
				var acc simd.Float32s
				for kk := range k {
					av := simd.BroadcastFloat32s(ad[aRow+kk*d.aK])
					seg := bd[bo+kk*d.bK+j:]
					if n-j >= vl {
						acc = av.MulAdd(simd.LoadFloat32s(seg), acc)
					} else {
						bv, _ := simd.LoadFloat32sPart(seg[:n-j])
						acc = av.MulAdd(bv, acc)
					}
				}
				if n-j >= vl {
					acc.Store(row[j:])
				} else {
					acc.StorePart(row[j:])
				}
			}
		}
	}
	return true
}

func mmFastF64(out, ad, bd []float64, d mmDims) bool {
	return mmFastF64Range(out, ad, bd, d, 0, product(d.batch)*d.m)
}

func mmFastF64Range(out, ad, bd []float64, d mmDims, lo, hi int) bool {
	if d.bN != 1 {
		return false
	}
	if d.m == 0 || lo >= hi {
		return true // 空输出：与串行空循环等价
	}
	var z simd.Float64s
	vl := z.Len()
	m, n, k := d.m, d.n, d.k
	u := lo
	for flat := lo / m; u < hi; flat++ {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		base := flat * m * n
		for i := u - flat*m; i < m && u < hi; i, u = i+1, u+1 {
			aRow := ao + i*d.aM
			row := out[base+i*n : base+(i+1)*n]
			for j := 0; j < n; j += vl {
				var acc simd.Float64s
				for kk := range k {
					av := simd.BroadcastFloat64s(ad[aRow+kk*d.aK])
					seg := bd[bo+kk*d.bK+j:]
					if n-j >= vl {
						acc = av.MulAdd(simd.LoadFloat64s(seg), acc)
					} else {
						bv, _ := simd.LoadFloat64sPart(seg[:n-j])
						acc = av.MulAdd(bv, acc)
					}
				}
				if n-j >= vl {
					acc.Store(row[j:])
				} else {
					acc.StorePart(row[j:])
				}
			}
		}
	}
	return true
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
