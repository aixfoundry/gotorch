//go:build goexperiment.simd

package nn

import (
	"simd"
)

// dotTol 是容差契约（AGENTS.md 数值契约）下的 dotT 向量
// 内核：8 组 vl-lane 多累加器（lane k 处理 k·vl 对齐段，每 lane 内 p 升
// 序独立折叠，lane 间确定序合并）——torch/oneDNN 同语义。返回 false 时
// 调用方回退标量。
func dotTol(a, b []float32) (float32, bool) {
	var z simd.Float32s
	vl := z.Len()
	n := len(a)
	if n < 8*vl {
		return 0, false
	}
	var acc [8]simd.Float32s
	i := 0
	for ; i+8*vl <= n; i += 8 * vl {
		for k := range 8 {
			base := i + k*vl
			acc[k] = acc[k].Add(simd.LoadFloat32s(a[base:]).Mul(simd.LoadFloat32s(b[base:])))
		}
	}
	// 残整 vl 段进 lane 0（段序延续），尾部标量左折
	for ; i+vl <= n; i += vl {
		acc[0] = acc[0].Add(simd.LoadFloat32s(a[i:]).Mul(simd.LoadFloat32s(b[i:])))
	}
	s := acc[0]
	for k := 1; k < 8; k++ {
		s = s.Add(acc[k])
	}
	tmp := make([]float32, vl)
	s.Store(tmp)
	sum := float32(0)
	for _, v := range tmp {
		sum += v
	}
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum, true
}

// dotCrossTol 是容差制跨链内核：acc[k] += Σ_p xr[p]·gpt[p·4+k]。gpt 行内
// 4 连续经 Part load 进向量低 4 lane（其余 lane 零），broadcast(xr[p]) 逐
// p 累加——每 lane 一条独立链（lane k = gw 行 oc0+k），p 升序。
// vl<4 时退标量（返回 false）。
func dotCrossTol(acc, gpt, xr []float32) bool {
	var z simd.Float32s
	vl := z.Len()
	if vl < 4 {
		return false
	}
	var accv simd.Float32s
	{
		tmp := make([]float32, vl)
		copy(tmp[:4], acc[:4])
		accv = simd.LoadFloat32s(tmp)
	}
	for p, x := range xr {
		gv, _ := simd.LoadFloat32sPart(gpt[p*4 : p*4+4])
		accv = accv.Add(simd.BroadcastFloat32s(x).Mul(gv))
	}
	tmp := make([]float32, vl)
	accv.Store(tmp)
	copy(acc[:4], tmp[:4])
	return true
}
