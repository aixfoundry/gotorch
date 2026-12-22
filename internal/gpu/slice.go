package gpu

import "unsafe"

// unsafeSlice 在相邻元素定长的切片类型间零拷贝重解释（[]T ↔ []byte）。
func unsafeSlice[F, T any](v []F) []T {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*T)(unsafe.Pointer(unsafe.SliceData(v))), len(v)*int(unsafe.Sizeof(*new(F)))/int(unsafe.Sizeof(*new(T))))
}
