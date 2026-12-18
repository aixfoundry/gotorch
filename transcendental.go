package gotorch

import "math"

// 超越函数标量基准（exp/tanh 族）：固定分裂 + Horner 多项式 + 平方链，
// 禁 FMA/math.FMA（位级红线：向量档无 FMA 原语，标量必须两段舍入）。
// 标量版与 opsfast_simd.go 的向量 lane 是同一个数据流图：同常数、同运算
// 顺序、每步 Mul/Add 各一次 RNE——跨档位级一致由构造保证（fastpath.go 条文 4）。
//
// 与任务规格的两处偏离（均为精度所迫，实测数据见 transcendental_test.go）：
//  1. poly 定义域取单侧 [0, 11.7]（负侧走倒数恢复符号）：双侧 minimax 在
//     f64 Horner 下因中间量达 e^11.7 尺度的交错抵消，实测相对误差 3e-7；
//     全正系数的截断 Taylor 条件数恒为 1，实测全链 max rel err 4.1e-14。
//  2. polyExp32 的 f32 lane 在 f64 域分级（s=4 平方链 + 一次 RNE 编码）：
//     go1.27.5 simd 无 f32→f64 lane 加宽，纯 f32 算术的舍入下限
//     ~(deg+s)·2^-24 ≈ 1e-6，无法达到规格的 2.5e-8；f64 分级后 f32 结果
//     与 float32(math.Exp(f64(x))) 在 20 万随机点仅 1 处 1ulp 位差。
//     向量内核把 f32 元素标量加宽进 f64 scratch、走同一 f64 lane 序列、
//     再标量 RNE 收窄——与 polyExp32 逐位一致。
//
// 系数来源：numpy（/home/pana/.local/share/gotorch-pylibs/gotorch-py3），
// 生成脚本 polygen.py（工作目录 /tmp/opencode）；expC 为 exp 在 [0,11.7]
// 的 Taylor 截断（1/i! 的 f64 值），tanhC 为 g(z)=tanh(√z)/√z 在
// [0, (ln3/2)²] 的 Chebyshev 拟合转幂基。实测（vs math.Exp/math.Tanh）：
// polyExp64 全值域 max rel err 4.1e-14（正常输出点，20 万+扫点）；
// polyTanh64 max rel err 9.0e-15；polyExp32/polyTanh32 对 f64 分级参考
// 1ulp 内。分段衔接（tanhTh 处两公式差 4.7e-15，≈85 ulp@0.4）：
// 标量/向量用同一比较与同一分支值，档位间无衔接差异。
const (
	inv64 = 1.0 / 64.0 // exp f64 核：y = a/64（2 的幂，精确）
	inv16 = 1.0 / 16.0 // exp f32 核：y = a/16（s=4）
	// tanhTh 是 tanh 分段阈值 ln3/2（正确舍入的 f64 字面量；此处两公式
	// 自然衔接：e^{2·ln3/2}=3，tanh=1−2/(3+1)=0.5）。
	tanhTh = 0.5493061443340549
)

// expC 是 exp 在 [0,11.7] 的 Taylor 截断系数（度 58，截断误差 7.6e-18，
// 低于 Horner 舍入下限）。全正系数保证 y≥0 时 Horner 无抵消（条件数 1）。
var expC = [59]float64{
	1.0, 1.0, 0.5,
	0.16666666666666666, 0.041666666666666664, 0.008333333333333333,
	0.001388888888888889, 0.0001984126984126984, 2.48015873015873e-05,
	2.7557319223985893e-06, 2.755731922398589e-07, 2.505210838544172e-08,
	2.08767569878681e-09, 1.6059043836821613e-10, 1.1470745597729725e-11,
	7.647163731819816e-13, 4.779477332387385e-14, 2.8114572543455206e-15,
	1.5619206968586225e-16, 8.22063524662433e-18, 4.110317623312165e-19,
	1.9572941063391263e-20, 8.896791392450574e-22, 3.8681701706306835e-23,
	1.6117375710961184e-24, 6.446950284384474e-26, 2.4795962632247972e-27,
	9.183689863795546e-29, 3.2798892370698385e-30, 1.1309962886447718e-31,
	3.769987628815906e-33, 1.2161250415535181e-34, 3.800390754854744e-36,
	1.151633562077195e-37, 3.387157535521162e-39, 9.67759295863189e-41,
	2.6882202662866367e-42, 7.265460179153072e-44, 1.9119632050402823e-45,
	4.902469756513544e-47, 1.225617439128386e-48, 2.989310827142405e-50,
	7.11740673129144e-52, 1.6552108677421951e-53, 3.761842881232262e-55,
	8.359650847182804e-57, 1.8173154015614793e-58, 3.866628513960594e-60,
	8.055476070751238e-62, 1.643974708316579e-63, 3.2879494166331584e-65,
	6.446959640457174e-67, 1.2397999308571486e-68, 2.3392451525606576e-70,
	4.331935467704922e-72, 7.876246304918039e-74, 1.4064725544496498e-75,
	2.467495709560789e-77, 4.2543029475186016e-79,
}

// tanhC 是 g(z)=tanh(√z)/√z 在 [0,(ln3/2)²] 的 Chebyshev 拟合转幂基系数
// （度 9；[−ln3/2,ln3/2] 上 tanh poly max rel err 9e-15）。
var tanhC = [10]float64{
	1.0000000000000004, -0.3333333333333685, 0.1333333333169574,
	-0.05396825275834515, 0.021869455451132766, -0.008862767110940086,
	0.0035882640757909983, -0.001436418470700192, 0.0005306513242853498,
	-0.0001337072362060749,
}

// expHorner64 按 lane 序列求值 expC（每步 Mul、Add 各一次 RNE）。
func expHorner64(y float64) float64 {
	e := expC[58]
	for k := 57; k >= 0; k-- {
		e = e*y + expC[k]
	}
	return e
}

// expPos64 计算 exp(a)（a≥0）：Horner + 6 次平方链（s=6）。
func expPos64(a float64) float64 {
	e := expHorner64(a * inv64)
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
// 全值域正常输出 max rel err 4.1e-14；|x|≤7e-15 时结果量化为 1（平方链
// 粒度，abs err ≤7e-15）；x=−745 附近 subnormal 输出可能为 0。
func polyExp64(x float64) float64 {
	e := expPos64(math.Abs(x))
	if x < 0 {
		e = 1 / e
	}
	return e
}

// expPos32Staged 是 f32 lane 的 f64 分级核（s=4）：y=a/16，Horner + 4 次
// 平方链。a≤88 时 e^{88}≈1.65e38 在 f64 域不溢出，负侧倒数与 f32 编码
// 自然给出 subnormal/0/Inf 边界（x≥89.7 → +Inf，x≤−103.97 → 0）。
func expPos32Staged(a float64) float64 {
	e := expHorner64(a * inv16)
	e = e * e
	e = e * e
	e = e * e
	e = e * e
	return e
}

// polyExp32 是 exp 的标量基准（f32）：f64 分级后一次 RNE 编码。
func polyExp32(x float32) float32 {
	e := expPos32Staged(math.Abs(float64(x)))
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
