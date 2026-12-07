//go:build goexperiment.simd

package gotorch

import (
	"simd"
	"slices"
)

// binaryOpFast runs a same-shape contiguous arithmetic op with simd vectors.
// It returns ok=false for any case the scalar broadcast loop must handle:
// broadcasting, non-contiguous inputs, non-float dtypes, or a dst that cannot
// be written linearly.
func binaryOpFast[T DType](dst, a, b *Tensor[T], op binOpCode) (*Tensor[T], bool) {
	shape, err := broadcastShapes(a.impl.sizes, b.impl.sizes)
	if err != nil || !slices.Equal(shape, a.impl.sizes) || !slices.Equal(shape, b.impl.sizes) {
		return nil, false
	}
	if !a.impl.contig || !b.impl.contig {
		return nil, false
	}
	switch any(a.impl.data).(type) {
	case []float32, []float64:
	default:
		return nil, false
	}
	n := product(shape)
	if dst != nil {
		// 只有能整段写入的 dst 才走快路径；其余交回 binaryOp 处理。
		if !slices.Equal(dst.impl.sizes, shape) || !dst.impl.contig || dst.impl.offset != 0 || len(dst.impl.data) < n {
			return nil, false
		}
	} else {
		dst = &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, n)}}
		_ = dst.impl.setSizesAndStrides(shape, nil)
	}
	ad := a.impl.data[a.impl.offset : a.impl.offset+n]
	bd := b.impl.data[b.impl.offset : b.impl.offset+n]
	switch x := any(dst.impl.data).(type) {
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
	var z simd.Float32s
	vl := z.Len()
	n := len(dst)
	i := 0
	for ; i+vl <= n; i += vl {
		binF32(simd.LoadFloat32s(a[i:]), simd.LoadFloat32s(b[i:]), op).Store(dst[i:])
	}
	if i < n {
		x, _ := simd.LoadFloat32sPart(a[i:n])
		y, _ := simd.LoadFloat32sPart(b[i:n])
		binF32(x, y, op).StorePart(dst[i:])
	}
}

// binFastF64 is the float64 twin of binFastF32.
func binFastF64(dst, a, b []float64, op binOpCode) {
	var z simd.Float64s
	vl := z.Len()
	n := len(dst)
	i := 0
	for ; i+vl <= n; i += vl {
		binF64(simd.LoadFloat64s(a[i:]), simd.LoadFloat64s(b[i:]), op).Store(dst[i:])
	}
	if i < n {
		x, _ := simd.LoadFloat64sPart(a[i:n])
		y, _ := simd.LoadFloat64sPart(b[i:n])
		binF64(x, y, op).StorePart(dst[i:])
	}
}

func binF32(x, y simd.Float32s, op binOpCode) simd.Float32s {
	switch op {
	case opAdd:
		return x.Add(y)
	case opSub:
		return x.Sub(y)
	case opMul:
		return x.Mul(y)
	default:
		return x.Div(y)
	}
}

func binF64(x, y simd.Float64s, op binOpCode) simd.Float64s {
	switch op {
	case opAdd:
		return x.Add(y)
	case opSub:
		return x.Sub(y)
	case opMul:
		return x.Mul(y)
	default:
		return x.Div(y)
	}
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
	if d.bN != 1 {
		return false
	}
	var z simd.Float32s
	vl := z.Len()
	m, n, k := d.m, d.n, d.k
	for flat := range product(d.batch) {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		base := flat * m * n
		for i := range m {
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
	if d.bN != 1 {
		return false
	}
	var z simd.Float64s
	vl := z.Len()
	m, n, k := d.m, d.n, d.k
	for flat := range product(d.batch) {
		ao := d.ao + revMapOffset(d.batch, d.aBatch, flat)
		bo := d.bo + revMapOffset(d.batch, d.bBatch, flat)
		base := flat * m * n
		for i := range m {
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
