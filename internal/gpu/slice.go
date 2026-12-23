package gpu

import (
	"unsafe"
)

// unsafeSlice 在相邻元素定长的切片类型间零拷贝重解释（[]T ↔ []byte）。
func unsafeSlice[F, T any](v []F) []T {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*T)(unsafe.Pointer(unsafe.SliceData(v))), len(v)*int(unsafe.Sizeof(*new(F)))/int(unsafe.Sizeof(*new(T))))
}

// F32Bytes / BytesF32 零拷贝切换 []float32 ↔ []byte。
func F32Bytes(v []float32) []byte { return unsafeSlice[float32, byte](v) }
func BytesF32(b []byte) []float32 { return unsafeSlice[byte, float32](b) }

// I64Bytes 零拷贝 []int64 ↔ []byte。
func I64Bytes(v []int64) []byte   { return unsafeSlice[int64, byte](v) }
func F64Bytes(v []float64) []byte { return unsafeSlice[float64, byte](v) }
func BytesF64(b []byte) []float64 { return unsafeSlice[byte, float64](b) }
func I32Bytes(v []int32) []byte   { return unsafeSlice[int32, byte](v) }
func BytesI32(b []byte) []int32   { return unsafeSlice[byte, int32](b) }
func U16Bytes(v []uint16) []byte  { return unsafeSlice[uint16, byte](v) }
func BytesU16(b []byte) []uint16  { return unsafeSlice[byte, uint16](b) }
