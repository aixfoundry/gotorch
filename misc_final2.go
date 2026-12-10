package gotorch

import (
	encbin "encoding/binary"
	"fmt"
	"math"
	"os"
)

// This file closes out the last small gaps in the ops ledger: div-mode out=
// forms, from_file, matrix square root (PSD), masked_scatter_, ormqr.

// DivModeOut computes a/b with rounding mode and writes the result into dst
// (aten::div.out_mode). Same contract as other Out wrappers: dst non-nil,
// matching shape, contiguous.
func DivModeOut[T DType](dst, a, b *Tensor[T], roundingMode string) error {
	res, err := DivMode(a, b, roundingMode)
	if err != nil {
		return err
	}
	_, err = outInto(dst, res)
	return err
}

// DivideModeOut is the divide spelling of DivModeOut (aten::divide.out_mode).
func DivideModeOut[T DType](dst, a, b *Tensor[T], roundingMode string) error {
	return DivModeOut(dst, a, b, roundingMode)
}

// FromFile reads a little-endian binary file of the given dtype into a 1-D
// tensor (aten::from_file). Supported dtypes: float64, float32, int64, bool.
func FromFile[T DType](filename string) (*Tensor[T], error) {
	raw, err := os.ReadFile(filename)
	if err != nil {
		return nil, fmt.Errorf("from_file: %w", err)
	}
	switch any(zeroTyped[T]()).(type) {
	case float64:
		out := make([]T, len(raw)/8)
		for i := range out {
			out[i] = any(math.Float64frombits(encbin.LittleEndian.Uint64(raw[i*8:]))).(T)
		}
		return tensorFrom(out, []int{len(out)})
	case float32:
		out := make([]T, len(raw)/4)
		for i := range out {
			out[i] = any(math.Float32frombits(encbin.LittleEndian.Uint32(raw[i*4:]))).(T)
		}
		return tensorFrom(out, []int{len(out)})
	case int64:
		out := make([]T, len(raw)/8)
		for i := range out {
			out[i] = any(int64(encbin.LittleEndian.Uint64(raw[i*8:]))).(T)
		}
		return tensorFrom(out, []int{len(out)})
	case bool:
		out := make([]T, len(raw))
		for i, v := range raw {
			out[i] = any(v != 0).(T)
		}
		return tensorFrom(out, []int{len(out)})
	default:
		return nil, fmt.Errorf("from_file: unsupported dtype")
	}
}

// MatrixSqrth returns the square root of a symmetric positive-definite matrix
// via eigendecomposition: V·diag(√λ)·Vᵀ (aten::linalg_matrix_sqrth).
// Non-positive eigenvalues yield NaN per LAPACK convention.
func MatrixSqrth[T DType](t *Tensor[T]) (*Tensor[T], error) {
	vals, vecs, err := t.Eigh("L")
	if err != nil {
		return nil, err
	}
	n := vals.impl.numel
	sqrtD := make([]float64, n*n)
	for i := range n {
		lam := asFloat64(vals.impl.data[i])
		v := math.Sqrt(lam)
		if math.IsNaN(lam) || lam < 0 {
			v = math.NaN()
		}
		sqrtD[i*n+i] = v
	}
	d, err := tensorFrom(toT[T](sqrtD), []int{n, n})
	if err != nil {
		return nil, err
	}
	vt, err := vecs.Transpose(0, 1)
	if err != nil {
		return nil, err
	}
	vd, err := MatMul(vecs, d)
	if err != nil {
		return nil, err
	}
	return MatMul(vd, vt)
}

func toT[T DType](v []float64) []T {
	out := make([]T, len(v))
	for i, x := range v {
		out[i] = fromFloat64[T](x)
	}
	return out
}

// MaskedScatterInplace writes source values at mask positions in place
// (aten::masked_scatter_). Same semantics as MaskedScatter, returned self.
func MaskedScatterInplace[T DType](t *Tensor[T], mask *Tensor[bool], source *Tensor[T]) (*Tensor[T], error) {
	res, err := MaskedScatter(t, mask, source)
	if err != nil {
		return nil, err
	}
	if _, err := outInto(t, res); err != nil {
		return nil, err
	}
	return t, nil
}

// Ormqr multiplies other by the orthogonal Q from geqrf factors
// (aten::ormqr): left ? (transpose ? Qᵀ·other : Q·other)
//
//	: (transpose ? other·Qᵀ : other·Q).
func Ormqr[T DType](input, tau, other *Tensor[T], left, transpose bool) (*Tensor[T], error) {
	q, err := HouseholderProduct(input, tau)
	if err != nil {
		return nil, err
	}
	qt, err := q.Transpose(len(q.impl.sizes)-2, len(q.impl.sizes)-1)
	if err != nil {
		return nil, err
	}
	if left {
		if transpose {
			return MatMul(qt, other)
		}
		return MatMul(q, other)
	}
	if transpose {
		return MatMul(other, qt)
	}
	return MatMul(other, q)
}
