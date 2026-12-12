package kernel

// Increment advances idx over sizes as a row-major odometer（root 归约族与
// linalg diag/trace 计数共享的跨包内核；linalg 原副本循环体用 break、root
// 用 return，语义等价，正本取 root 版）。
func Increment(idx, sizes []int) {
	for i := len(idx) - 1; i >= 0; i-- {
		idx[i]++
		if idx[i] < sizes[i] {
			return
		}
		idx[i] = 0
	}
}
