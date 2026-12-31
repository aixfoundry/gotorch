//go:build !goexperiment.simd

package nn

// dotTol 的纯 Go 版：4 路多累加器（容差契约下 lane 分段独立折叠，确定序
// 合并）——标量 IPC 墙的软件缓解（依赖链断开），收益 ~1.5-2×。
func dotTol(a, b []float32) (float32, bool) {
	n := len(a)
	if n < 64 {
		return 0, false
	}
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	sum := ((s0 + s1) + s2) + s3
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum, true
}

// dotCrossTol 纯 Go 版：acc[k] 逐 p 独立链（4 输出共享 xr[p] 读）。
func dotCrossTol(acc, gpt, xr []float32) bool {
	for p, x := range xr {
		g := gpt[p*4:]
		acc[0] += x * g[0]
		acc[1] += x * g[1]
		acc[2] += x * g[2]
		acc[3] += x * g[3]
	}
	return true
}
