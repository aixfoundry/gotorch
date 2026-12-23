//go:build !amd64 || noasm || gccgo || safe
// +build !amd64 noasm gccgo safe

package gotorch

// AxpyUnitary 计算 y[i] += alpha * x[i]（非 amd64 纯 Go 回退，
// 同 gonum stubs_noasm.go）。
func AxpyUnitary(alpha float32, x, y []float32) {
	for i, v := range x {
		y[i] += alpha * v
	}
}
