package fft

import (
	"math"
	"math/cmplx"
)

// fft_bluestein.go：Bluestein chirp-z 变换——任意长度 DFT 归约为 2 幂 FFT。
// 由 jk=(j²+k²−(k−j)²)/2 拆相位：
//
//	X[k] = w[k]·Σ_j (x[j]·w[j])·conj(w[k−j])，w[j]=e^{−πij²/n}
//
// 内层是 a=x·w 与 b（b[0]=1、b[j]=conj(w[j])）的线性卷积，用长度
// m=≥2n−1 的 2 幂 FFT 计算：X = w·IFFT_m(FFT_m(a)·B)。B 不依赖输入，
// 与 chirp 表一起按 n 缓存（单 goroutine 设计：裸 map+惰性构建，无锁；
// 本包 fft 管线为单线程内核约定，见 AGENTS.md）。
// 相位用 j² mod 2n 的整数周期性归约（|angle|≤π），大素数 n 不损失精度；
// chirp 与累计一律 f64——与 promoteComplex 的 c128 内核链一致，输出按
// C 参数编码（f32→complex64 等既有语义不变）。

// bluesteinMin：低于该长度 dftDirect 更快（微基准探针钉定：交叉点 n≈4–8，
// dftDirect 每元素 cmplx.Exp 常数远大于 m 点 FFT；radix-2 长度不进此分支）。
const bluesteinMin = 8

// bluesteinPlan holds the per-n cached chirp table and pre-spread kernel B.
type bluesteinPlan struct {
	m int          // 卷积 FFT 长度（2 幂 ≥ 2n−1）
	w []complex128 // chirp w[j]=e^{−πij²/n}
	b []complex128 // B=FFT_m(b)，谱域卷积核（预变换，省一次 FFT）
}

var bluesteinPlans = map[int]*bluesteinPlan{}

// chirpPhase computes e^{sign·iπj²/n} with j² reduced mod 2n（周期性把幅角
// 压进 (−π, π]，避免大 j² 的浮点角度损失）.
func chirpPhase(j2 int64, n int, sign float64) complex128 {
	jj := j2 % int64(2*n)
	if jj > int64(n) {
		jj -= int64(2 * n)
	}
	return cmplx.Exp(complex(0, sign*math.Pi*float64(jj)/float64(n)))
}

// bluesteinPlanFor lazily builds (and caches) the plan for length n.
func bluesteinPlanFor(n int) *bluesteinPlan {
	if p, ok := bluesteinPlans[n]; ok {
		return p
	}
	m := 1
	for m < 2*n-1 {
		m <<= 1
	}
	p := &bluesteinPlan{m: m, w: make([]complex128, n)}
	for j := range n {
		p.w[j] = chirpPhase(int64(j)*int64(j), n, -1)
	}
	// 卷积核铺到圆周：负延迟 conj(w[k−j]) 落在 b[m−j]。
	b := make([]complex128, m)
	b[0] = 1
	for j := 1; j < n; j++ {
		c := cmplx.Conj(p.w[j])
		b[j] = c
		b[m-j] = c
	}
	fftRadix2(b)
	p.b = b
	bluesteinPlans[n] = p
	return p
}

// bluesteinFFT computes the unnormalized forward DFT of an arbitrary-length
// row via chirp-z：每次调用 2 次 m 点 radix-2 FFT（B 已在 plan 预缓存）。
func bluesteinFFT(row []complex128) []complex128 {
	n := len(row)
	p := bluesteinPlanFor(n)
	a := make([]complex128, p.m)
	for j := range n {
		a[j] = row[j] * p.w[j]
	}
	fftRadix2(a)
	for k := range a {
		a[k] *= p.b[k]
	}
	// IFFT_m = conj(FFT_m(conj(·)))/m（kernel 逆约定，1/m 归一在此）。
	for k := range a {
		a[k] = cmplx.Conj(a[k])
	}
	fftRadix2(a)
	s := complex(1/float64(p.m), 0)
	out := make([]complex128, n)
	for k := range n {
		out[k] = cmplx.Conj(a[k]) * s * p.w[k]
	}
	return out
}
