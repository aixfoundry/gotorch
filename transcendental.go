package gotorch

import "math"

// 超越函数标量基准（exp/tanh 族）：固定分裂 + Estrin 多项式 + 平方链，
// 禁 FMA/math.FMA（位级红线：向量档无 FMA 原语，标量必须两段舍入）。
// 标量版与 opsfast_simd.go 的向量 lane 是同一个数据流图：同常数、同运算
// 顺序、每步 Mul/Add 各一次 RNE——跨档位级一致由构造保证（fastpath.go 条文 4）。
//
// 与任务规格的四处偏离（均为精度/延迟所迫，实测数据见
// transcendental_test.go 与 polygen2.py）：
//  1. poly 定义域取单侧（负侧走倒数恢复符号）：双侧 minimax 在 f64 下因
//     中间量达 e^11.7 尺度的交错抵消，实测相对误差 3e-7；全正系数的
//     Taylor 条件数恒为 1。核输入 y=a/256，精度域 [0, 709.78/256=2.7726]
//     （溢出界外只需 p(y)≥16 使平方链仍溢出为 +Inf，大 y 全 +Inf 无 NaN
//     ——tanh 的 exp(2|x|) 路径依赖该性质）。
//  2. 核长 28 系数（deg-27）Estrin 求值 + s=8 平方链：平方数从 6 增到 8
//     换 poly 定义域减半，deg-27 截断 8.3e-18；Estrin 对数深度断开 deg-58
//     Horner 的 116 op 依赖链（标量 12× 慢于 math.Exp 的根因）。全链实测
//     max rel err 1.3e-13（s=8 的 256× 放大仍在 1e-12 钉值容差内）。
//  3. polyExp32 的 f32 lane 在 f64 域分级（与 f64 同一条 lane 序列）：
//     go1.27.5 simd 无 f32→f64 lane 加宽，纯 f32 算术的舍入下限
//     ~(deg+s)·2^-24 ≈ 1e-6，无法达到规格的 2.5e-8；f64 分级后 f32 结果
//     与 float32(math.Exp(f64(x))) 在 20 万随机点仅 1 处 1ulp 位差。
//     向量内核把 f32 元素标量加宽进 f64 scratch、走同一 f64 lane 序列、
//     再标量 RNE 收窄——与 polyExp32 逐位一致。
//
// 系数来源：numpy（/home/pana/.local/share/gotorch-pylibs/gotorch-py3），
// 生成脚本 polygen2.py（工作目录 /tmp/opencode）；expC 为 exp 的 Taylor
// 截断（1/i! 的 f64 值），tanhC 为 g(z)=tanh(√z)/√z 在 [0, (ln3/2)²] 的
// Chebyshev 拟合转幂基。实测（vs math.Exp/math.Tanh）：
// polyExp64 全值域 max rel err 1.2e-13（正常输出点，43 万+扫点）；
// polyTanh64 max rel err 6.5e-14；polyExp32/polyTanh32 对 f64 分级参考
// 1ulp 内。分段衔接（tanhTh 处两公式差 ~4.7e-15，≈85 ulp@0.4）：
// 标量/向量用同一比较与同一分支值，档位间无衔接差异。
const (
	inv256 = 1.0 / 256.0 // exp 核：y = a/256（2 的幂，精确；s=8 平方链）
	// tanhTh 是 tanh 分段阈值 ln3/2（正确舍入的 f64 字面量；此处两公式
	// 自然衔接：e^{2·ln3/2}=3，tanh=1−2/(3+1)=0.5）。
	tanhTh = 0.5493061443340549
)

// expC 是 exp 的 Taylor 截断系数（度 27，28 个 1/i! 的 f64 值；精度域
// [0,2.7726] 上截断误差 8.3e-18）。全正系数保证 y≥0 时 Estrin 无抵消
// （条件数 1），且大 y（→±Inf 输入）逐级 +Inf 溢出、不产生 NaN。
var expC = [28]float64{
	1.0, 1.0, 0.5,
	0.16666666666666666, 0.041666666666666664, 0.008333333333333333,
	0.001388888888888889, 0.0001984126984126984, 2.48015873015873e-05,
	2.7557319223985893e-06, 2.755731922398589e-07, 2.505210838544172e-08,
	2.08767569878681e-09, 1.6059043836821613e-10, 1.1470745597729725e-11,
	7.647163731819816e-13, 4.779477332387385e-14, 2.8114572543455206e-15,
	1.5619206968586225e-16, 8.22063524662433e-18, 4.110317623312165e-19,
	1.9572941063391263e-20, 8.896791392450574e-22, 3.8681701706306835e-23,
	1.6117375710961184e-24, 6.446950284384474e-26, 2.4795962632247972e-27,
	9.183689863795546e-29,
}

// tanhC 是 g(z)=tanh(√z)/√z 在 [0,(ln3/2)²] 的 Chebyshev 拟合转幂基系数
// （度 9；[−ln3/2,ln3/2] 上 tanh poly max rel err 9e-15）。
var tanhC = [10]float64{
	1.0000000000000004, -0.3333333333333685, 0.1333333333169574,
	-0.05396825275834515, 0.021869455451132766, -0.008862767110940086,
	0.0035882640757909983, -0.001436418470700192, 0.0005306513242853498,
	-0.0001337072362060749,
}

// erf 分段阈值：|t|≥erfTh 钉 ±1（erfc(5.2)=1.9e-13 → gelu rel err
// 9.6e-14，钉值容差内）；|t|≤erfT1 主段奇式，其余补段。
const (
	erfTh = 5.2
	erfT1 = 3.0
	// gelu 用 t = x·invSqrt2（乘常数，非除法——向量 lane 的 Mul 同序）。
	invSqrt2 = 1.0 / math.Sqrt2
)

// erfC 是 g(u)=erf(√u)/√u 在 [0,9] 的 Chebyshev 拟合转幂基（度 20；numpy
// erfgen.py）。幂基系数=原始 u 变量（cheb.convert 的 raw-u 约定），奇式
// erf(t)=t·g(t²)。实测 |t|≤3 上 erf abs err 7.3e-14。
var erfC = [21]float64{
	1.128379167095508,
	-0.3761263890315737,
	0.11283791670617,
	-0.026866170626390906,
	0.005223977568532918,
	-0.0008548325945479071,
	0.00012055319173909801,
	-1.4925524120753099e-05,
	1.6461258955433338e-06,
	-1.6361430669016596e-07,
	1.478950420196717e-08,
	-1.223471948047855e-09,
	9.282527436864203e-11,
	-6.429247374992136e-12,
	4.0066372243124964e-13,
	-2.1875403143338716e-14,
	1.0055624436289273e-15,
	-3.684242094987891e-17,
	9.953641296697522e-19,
	-1.743574279355727e-20,
	1.4733393306468326e-22,
}

// erfQC 是 q(u)=e^u·erfc(√u)/√u 在 [9,27.04] 的 Chebyshev 拟合转幂基
// （度 14）。补段 erfc(t)=t·e^{−t²}·q(t²)：e^{−t²}=1/expPos64(t²) 复用
// exp 核；erfc 的复零点（|u|≈10.4）限制单段收敛率，故主段止于 t=3。
// 实测 3<t<5.2 上 erf abs err 8.7e-14（erfc 段 abs 误差随 erfc 本身衰减，
// 对 gelu 的影响可忽略）。
var erfQC = [15]float64{
	0.4484042255396877,
	-0.1875862493725345,
	0.04958361859999626,
	-0.009080659962170189,
	0.0012130463136539097,
	-0.00012181252574905144,
	9.353277180374151e-06,
	-5.534012476583312e-07,
	2.5225226698986334e-08,
	-8.785631473967399e-10,
	2.296202442508756e-11,
	-4.3598792666352535e-13,
	5.678497699935429e-15,
	-4.53725971948135e-17,
	1.6769774723474092e-19,
}

// erfGHorner64 按 lane 序列求值 erfC。
func erfGHorner64(u float64) float64 {
	p := erfC[20]
	for k := 19; k >= 0; k-- {
		p = p*u + erfC[k]
	}
	return p
}

// erfQHorner64 按 lane 序列求值 erfQC。
func erfQHorner64(u float64) float64 {
	p := erfQC[14]
	for k := 13; k >= 0; k-- {
		p = p*u + erfQC[k]
	}
	return p
}

// polyErf64 是 erf 的标量基准（f64）：奇式主段 + e^{−u}·q 补段 + 尾部
// ±1 钉死。边界：±Inf→±1、erf(−0)=−0（奇式）、NaN→NaN。全值域实测
// max abs err 1.9e-13（钉值界 5.2 处 erfc 本身，gelu rel 9.6e-14；
// 供 GELU 使用，Erf/Erfc 算子保持 math.Erf/Erfc）。
func polyErf64(t float64) float64 {
	a := math.Abs(t)
	if a >= erfTh {
		if t < 0 {
			return -1
		}
		return 1
	}
	u := t * t
	if a <= erfT1 {
		return t * erfGHorner64(u)
	}
	// 运算序与向量 lane 一致：(a/E)·q。
	erfc := a / expPos64(u) * erfQHorner64(u)
	r := 1 - erfc
	if t < 0 {
		return -r
	}
	return r
}

// expEstrin64 按 lane 序列求值 expC（deg-27 Estrin：对数深度数据流，
// 每步 Mul、Add 各一次 RNE；标量版与 opsfast_simd.go 的向量 lane 逐运算
// 同构，位级由构造保证）。全正系数：无抵消、大 y 单调溢出为 +Inf。
func expEstrin64(y float64) float64 {
	y2 := y * y
	y4 := y2 * y2
	y8 := y4 * y4
	y16 := y8 * y8
	p01 := expC[1]*y + expC[0]
	p23 := expC[3]*y + expC[2]
	p45 := expC[5]*y + expC[4]
	p67 := expC[7]*y + expC[6]
	p89 := expC[9]*y + expC[8]
	pAB := expC[11]*y + expC[10]
	pCD := expC[13]*y + expC[12]
	pEF := expC[15]*y + expC[14]
	pGH := expC[17]*y + expC[16]
	pIJ := expC[19]*y + expC[18]
	pKL := expC[21]*y + expC[20]
	pMN := expC[23]*y + expC[22]
	pOP := expC[25]*y + expC[24]
	pQR := expC[27]*y + expC[26]
	a0 := p23*y2 + p01
	a1 := p67*y2 + p45
	a2 := pAB*y2 + p89
	a3 := pEF*y2 + pCD
	a4 := pIJ*y2 + pGH
	a5 := pMN*y2 + pKL
	a6 := pQR*y2 + pOP
	b0 := a1*y4 + a0
	b1 := a3*y4 + a2
	b2 := a5*y4 + a4
	c0 := b1*y8 + b0
	c1 := a6*y8 + b2
	return c1*y16 + c0
}

// expPos64 计算 exp(a)（a≥0）：Estrin + 8 次平方链（s=8；256× 误差放大
// 实测 1.3e-13，仍在钉值容差内）。
func expPos64(a float64) float64 {
	e := expEstrin64(a * inv256)
	e = e * e
	e = e * e
	e = e * e
	e = e * e
	e = e * e
	e = e * e
	e = e * e
	e = e * e
	return e
}

// polyExp64 是 exp 的标量基准（f64）：固定分裂 + 平方链。符号拆分：
// 负侧经倒数恢复（1/exp(|x|)），poly 保持单侧正系数无抵消。边界语义自然
// 涌现：overflow→+Inf、deep underflow→0（|x|≥745.13）、NaN→NaN、
// exp(±0)=1（poly 常数项=1，平方链精确保持）。与 math.Exp 的差异：
// 全值域正常输出 max rel err 1.3e-13；|x|≤7e-15 时结果量化为 1（平方链
// 粒度，abs err ≤7e-15）；x=−745 附近 subnormal 输出可能为 0。
func polyExp64(x float64) float64 {
	e := expPos64(math.Abs(x))
	if x < 0 {
		e = 1 / e
	}
	return e
}

// polyExp32 是 exp 的标量基准（f32）：f64 lane 序列（与 f64 同一条 Estrin
// + s=8 链）一次 RNE 编码。a≤88 时 e^{88}≈1.65e38 在 f64 域不溢出，负侧
// 倒数与 f32 编码自然给出 subnormal/0/Inf 边界（x≥89.7 → +Inf，
// x≤−103.97 → 0）。
func polyExp32(x float32) float32 {
	e := expPos64(math.Abs(float64(x)))
	if x < 0 {
		e = 1 / e
	}
	return float32(e)
}

// tanhHorner64 按 lane 序列求值 tanhC（奇式 tanh(x)=x·g(x²)）。
func tanhHorner64(z float64) float64 {
	p := tanhC[9]
	for k := 8; k >= 0; k-- {
		p = p*z + tanhC[k]
	}
	return p
}

// tanhCore64 是 tanh 的 f64 lane 序列（标量基准与向量内核共用）：
// |x|>tanhTh 走 1−2/(exp(2|x|)+1)（负侧 2/(·)−1，符号由公式本身恢复），
// 否则 x·g(x²)。±1 处钉死符号（±Inf→±1），tanh(−0)=−0（奇式保符号），
// NaN→NaN。
func tanhCore64(x float64) float64 {
	a := math.Abs(x)
	if a > tanhTh {
		e2 := expPos64(2 * a)
		t := 2 / (e2 + 1)
		if x < 0 {
			return t - 1
		}
		return 1 - t
	}
	return x * tanhHorner64(x*x)
}

// polyTanh64 是 tanh 的标量基准（f64）。
func polyTanh64(x float64) float64 { return tanhCore64(x) }

// polyTanh32 是 tanh 的标量基准（f32）：f64 lane 序列 + 一次 RNE 编码。
func polyTanh32(x float32) float32 { return float32(tanhCore64(float64(x))) }

// sigmoidK32 是 sigmoid 的 f32 标量基准：tanh 形态 0.5·(tanh(x/2)+1)，
// f64 lane 序列一次 RNE 编码（与向量 f32 内核同序；f32 中途编码会有 1ulp
// 序差）。注意：x ≲ −36.7 时 tanh(x/2) 舍入为 −1，结果为 +0（真值
// <1.2e-16，abs 误差 <1.2e-16；f32 钉值若涉及该域需绝对容差）。
func sigmoidK32(x float32) float32 {
	a := float64(x)
	return float32((tanhCore64(a*0.5) + 1) * 0.5)
}

// siluK32 是 silu 的 f32 标量基准：x·σ(x) 全 f64 分级后一次编码。
func siluK32(x float32) float32 {
	a := float64(x)
	return float32(a * ((tanhCore64(a*0.5) + 1) * 0.5))
}

// geluF64 是 gelu 的 f64 标量基准：0.5·x·(1+erf(x·invSqrt2))，erf 走
// polyErf64。运算序与向量 lane 一致：t=x·invSqrt2（乘常数）、0.5x 精确、
// 一次乘 (1+erf)。
func geluF64(x float64) float64 {
	return 0.5 * x * (1 + polyErf64(x*invSqrt2))
}

// geluK32 是 gelu 的 f32 标量基准：f64 lane 序列一次 RNE 编码。
func geluK32(x float32) float32 {
	return float32(geluF64(float64(x)))
}

// --- log1p poly（Softplus/LogSigmoid；约定 0 ≤ u ≤ ~2^29）---

// logTh 是 log1p 小参数分支阈值：|u| < logTh 走奇式级数（fl(1+u) 的
// 舍入在此域会吞掉有效位）；主域 rel 误差由 fl(1+u) 的 2^-53 绝对损失
// 主导，实测 ≤1.1e-13（u≈logTh 边界，随 u 增大衰减到机器精度）。
const (
	logTh    = 1e-3
	sqrt2C   = 1.4142135623730951
	ln2C     = 0.6931471805599453
	mantMask = 0x000fffffffffffff
	oneTop   = 0x3ff0000000000000
)

// logSC 是 log1p 奇式级数 q（log1p(u) = u·q(u)，deg 6；u < logTh 截断
// 误差 u⁷/7 < 1.5e-22）。
var logSC = [7]float64{1, -0.5, 0.3333333333333333, -0.25, 0.2,
	-0.16666666666666666, 0.14285714285714285}

// logHC 是 H(w) = 2·artanh(√w)/√w 在 [0, 0.029437] 的 Chebyshev 拟合转
// 幂基（度 6；主域归约 s = f/(2+f) ∈ ±0.1716 → w = s² ≤ 0.029437，
// 截断 1.3e-15，实测全链 ≤1.1e-13 rel）。
var logHC = [7]float64{
	2.000000000000001,
	0.6666666666643482,
	0.40000000104282896,
	0.2857141027131244,
	0.22223792413820337,
	0.18111528747337088,
	0.16952207974333897,
}

// logSHorner64 按 lane 序列求值 logSC。
func logSHorner64(u float64) float64 {
	p := logSC[6]
	for k := 5; k >= 0; k-- {
		p = p*u + logSC[k]
	}
	return p
}

// logHHorner64 按 lane 序列求值 logHC。
func logHHorner64(w float64) float64 {
	p := logHC[6]
	for k := 5; k >= 0; k-- {
		p = p*w + logHC[k]
	}
	return p
}

// polyLog1p64 是 log1p 的标量基准（f64，0 ≤ u ≤ ~2^29）：小参数奇式
// 级数 + 主域位提取归约（m ∈ [√2/2,√2) 经位掩码精确、k 经指数域整数）。
// 运算序与 opsfast_simd.go 的向量 lane 逐运算同构（k 的浮点化两侧同值：
// 位加权求和与直接转换对 ≤2^5 的整数同为精确）。NaN→NaN。
func polyLog1p64(u float64) float64 {
	if u != u {
		return u
	}
	if u < logTh {
		return u * logSHorner64(u)
	}
	v := 1 + u
	b := math.Float64bits(v)
	kInt := int64(b>>52) - 1023
	m := math.Float64frombits(b&mantMask | oneTop)
	adj := int64(0)
	if m >= sqrt2C {
		m *= 0.5
		adj = 1
	}
	// kf = float(kInt+adj)：k ≤ 2^5，逐位加权和（向量 lane 的 IfElse
	// 选和）同值精确。
	k := kInt + adj
	kf := float64(0)
	for j := range 5 {
		if k&(1<<j) != 0 {
			kf += float64(int64(1) << j)
		}
	}
	f := m - 1
	s := f / (2 + f)
	return kf*ln2C + s*logHHorner64(s*s)
}

// softplusF64 是 softplus 的 f64 标量基准：x > 20 钉 x（aten 约定），
// 否则 log1p(exp(x))（exp/log1p 走 poly 基准）。
func softplusF64(x float64) float64 {
	if x > 20 {
		return x
	}
	return polyLog1p64(polyExp64(x))
}

// softplusK32 是 softplus 的 f32 标量基准：f64 lane 序列一次 RNE 编码。
func softplusK32(x float32) float32 {
	return float32(softplusF64(float64(x)))
}

// logSigmoidF64 是 logsigmoid 的 f64 标量基准：lg = log1p(exp(−|x|))
// （两支同一 u），x<0 取 x−lg、否则 −lg。
func logSigmoidF64(x float64) float64 {
	lg := polyLog1p64(1 / expPos64(math.Abs(x)))
	if x < 0 {
		return x - lg
	}
	return -lg
}

// logSigmoidK32 是 logsigmoid 的 f32 标量基准：f64 lane 序列一次编码。
func logSigmoidK32(x float32) float32 {
	return float32(logSigmoidF64(float64(x)))
}

// expK 是 exp 算子的标量内核（f64/f32 走 poly；half/int64/complex 保持
// floatKernel(math.Exp) 原语义）。
func expK[T DType](v T) T {
	switch x := any(v).(type) {
	case float64:
		return any(polyExp64(x)).(T)
	case float32:
		return any(polyExp32(x)).(T)
	default:
		return floatKernel(v, math.Exp)
	}
}

// tanhK 是 tanh 算子的标量内核（half 保持 floatKernel(math.Tanh)）。
func tanhK[T DType](v T) T {
	switch x := any(v).(type) {
	case float64:
		return any(polyTanh64(x)).(T)
	case float32:
		return any(polyTanh32(x)).(T)
	default:
		return floatKernel(v, math.Tanh)
	}
}

// sigmoidK 是 sigmoid 算子的标量内核（tanh 形态；half 保持原路径）。
func sigmoidK[T DType](v T) T {
	switch x := any(v).(type) {
	case float64:
		return any(SigmoidStable(x)).(T)
	case float32:
		return any(sigmoidK32(x)).(T)
	default:
		return floatKernel(v, sigmoidStable)
	}
}

// siluK 是 silu 算子的标量内核：x·σ(x)（σ 与 Sigmoid 同式，传导）。
func siluK[T DType](v T) T {
	switch x := any(v).(type) {
	case float64:
		return any(x * SigmoidStable(x)).(T)
	case float32:
		return any(siluK32(x)).(T)
	default:
		return floatKernel(v, siluKernel)
	}
}
