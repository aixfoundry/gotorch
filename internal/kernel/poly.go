// Package kernel 集中跨包共享的数值内核（root 与 special/linalg 等子包
// 双份副本的单一事实源）。只收不依赖 Tensor/DType 的纯函数内核——依赖
// Tensor 的共享件（如 OutInto）以 root 导出函数为正本：internal 反向
// import root 会成环，且哨兵错误 ErrShapeMismatch 的身份无法跨包复制。
package kernel

// ChebyshevT evaluates T_n(x) = cos(n·arccos x) via the three-term
// recurrence T_{n+1} = 2x·T_n − T_{n−1}（f64 精确递推，torch 同）。
func ChebyshevT(n int64, x float64) float64 {
	t0, t1 := 1.0, x
	if n == 0 {
		return t0
	}
	for range n - 1 {
		t0, t1 = t1, 2*x*t1-t0
	}
	return t1
}

// ChebyshevU evaluates U_n(x)（第二类）via U_{n+1} = 2x·U_n − U_{n−1},
// U_0 = 1, U_1 = 2x.
func ChebyshevU(n int64, x float64) float64 {
	u0, u1 := 1.0, 2*x
	if n == 0 {
		return u0
	}
	for range n - 1 {
		u0, u1 = u1, 2*x*u1-u0
	}
	return u1
}

// ChebyshevV evaluates V_n(x)（第三类，V_0 = 1, V_1 = 2x−1）:
// V_{n+1} = 2x·V_n − V_{n−1}.
func ChebyshevV(n int64, x float64) float64 {
	v0, v1 := 1.0, 2*x-1
	if n == 0 {
		return v0
	}
	for range n - 1 {
		v0, v1 = v1, 2*x*v1-v0
	}
	return v1
}

// ChebyshevW evaluates W_n(x)（第四类，W_0 = 1, W_1 = 2x+1）:
// W_{n+1} = 2x·W_n − W_{n−1}.
func ChebyshevW(n int64, x float64) float64 {
	w0, w1 := 1.0, 2*x+1
	if n == 0 {
		return w0
	}
	for range n - 1 {
		w0, w1 = w1, 2*x*w1-w0
	}
	return w1
}

// ShiftedCheb maps x to 2x−1（shifted Chebyshev 定义域 [0,1]）。
func ShiftedCheb(x float64) float64 { return 2*x - 1 }

// HermiteH evaluates the physicists' Hermite polynomial H_n(x) by forward
// recurrence H_{n+1} = 2x·H_n − 2n·H_{n−1}（与 torch 内核同款循环；大 n
// 自然溢出到 ±Inf，torch 同，见 hermite 200 阶探针）。
func HermiteH(n int64, x float64) float64 {
	h0, h1 := 1.0, 2*x
	if n == 0 {
		return h0
	}
	for i := int64(1); i < n; i++ {
		h0, h1 = h1, 2*x*h1-2*float64(i)*h0
	}
	return h1
}

// HermiteHe evaluates the probabilists' Hermite polynomial He_n(x):
// He_{n+1} = x·He_n − n·He_{n−1}, He_0 = 1, He_1 = x.
func HermiteHe(n int64, x float64) float64 {
	h0, h1 := 1.0, x
	if n == 0 {
		return h0
	}
	for i := int64(1); i < n; i++ {
		h0, h1 = h1, x*h1-float64(i)*h0
	}
	return h1
}

// LaguerreL evaluates the Laguerre polynomial L_n(x):
// (n+1)L_{n+1} = (2n+1−x)L_n − n·L_{n−1}, L_0 = 1, L_1 = 1−x.
func LaguerreL(n int64, x float64) float64 {
	l0, l1 := 1.0, 1-x
	if n == 0 {
		return l0
	}
	for i := int64(1); i < n; i++ {
		l0, l1 = l1, ((2*float64(i)+1-x)*l1-float64(i)*l0)/float64(i+1)
	}
	return l1
}

// LegendreP evaluates the Legendre polynomial P_n(x):
// (n+1)P_{n+1} = (2n+1)x·P_n − n·P_{n−1}, P_0 = 1, P_1 = x.
func LegendreP(n int64, x float64) float64 {
	p0, p1 := 1.0, x
	if n == 0 {
		return p0
	}
	for i := int64(1); i < n; i++ {
		p0, p1 = p1, ((2*float64(i)+1)*x*p1-float64(i)*p0)/float64(i+1)
	}
	return p1
}
