//go:build amd64 && !noasm && !gccgo && !safe
// +build amd64,!noasm,!gccgo,!safe

package nn

// dotCross4 是 convWeightGrad 的跨链 SIMD 点积累加一步：acc[0:4] 逐元素
// 左折累加 xr[p]·gp[p·oc+oc0+k]（p 升序遍历整段 xr）。每条 acc lane 是一条
// 独立输出链，链内顺序与标量 d += a[p]*b[p] 完全同序——MULPS/ADDPS 分离
// 无 FMA（gonum axpy 同款 lane 语义，逐位一致）。gp 为 p-major 转置布局
// [cols][oc]，xr 为一条 xcol 行 [cols]。调用方保证 len(acc)==4 且
// oc0+4 ≤ oc。
func dotCross4(acc, gp, xr []float32, oc, oc0 int)
