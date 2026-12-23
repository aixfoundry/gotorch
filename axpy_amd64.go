//go:build amd64 && !noasm && !gccgo && !safe
// +build amd64,!noasm,!gccgo,!safe

package gotorch

// AxpyUnitary 计算 y[i] += alpha * x[i]。汇编实现见 axpy_amd64.s
// （内嵌 gonum v0.18.0 internal/asm/f32，BSD-3；MULPS/ADDPS 分离无
// FMA——与标量乘加语义逐位一致，fastpath 条文 4）。
func AxpyUnitary(alpha float32, x, y []float32)
