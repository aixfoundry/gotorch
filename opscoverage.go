package gotorch

// D1 对拍守护基建的矩阵半边：op×能力支持矩阵。能力标志（jvp / double）不
// 在本文件存储——它们运行时从 jvpRules（autograd_jvp.go）与 doubleGradOK
// （autograd_create.go）枚举（见 coverageMatrix），白名单因此保持单一事实
// 源；本文件只持「需要 FD 验证 / 需要豁免说明」的手工条目。三源拼装出的
// 矩阵由 opscoverage_test.go 做交叉断言：新增算子漏登注册表（jvp 规则）或
// 漏登矩阵（样本/豁免）都会被测试抓住。

// fdSample registers one FD-harness sample: canonical small float64 inputs
// plus the op expression whose gradient GradCheck verifies.
type fdSample struct {
	// in holds one flat data slice per input leaf.
	in [][]float64
	// sizes holds the per-input sizes; a nil table (or nil entry) means 1-D
	// of len(in[i]).
	sizes [][]int
	// expr maps the leaves to the (sum-wrapped by GradCheck) output.
	expr func(xs []*Tensor[float64]) (*Tensor[float64], error)
	// opts overrides GradCheck defaults; zero value = dtype-calibrated
	// defaults (f64: h=1e-5, relTol 1e-6).
	opts GradCheckOpts
}

// opCoverEntry is one hand-maintained matrix row: the FD obligation for one
// op. sample 与 excludeReason 互斥且必居其一.
type opCoverEntry struct {
	sample        *fdSample // 非 nil：harness 用 GradCheck 对拍该样本
	excludeReason string    // 非空：显式豁免 FD（写明原因）
}

// opCoverage is the hand-maintained FD registry（矩阵的义务列）。能力标志
// 刻意缺席：jvp 列由 jvpRules 运行时枚举、double 列由 doubleGradOK 枚举，
// 避免第二份白名单副本悄悄漂移。
var opCoverage = map[string]opCoverEntry{
	// --- 算术（线性/双线性，向量样本直用）---
	"Add":  {sample: fdB([]float64{0.3, -1.1, 2.2}, []float64{0.7, 0.4, -0.9}, (*Tensor[float64]).Add)},
	"Sub":  {sample: fdB([]float64{0.3, -1.1, 2.2}, []float64{0.7, 0.4, -0.9}, (*Tensor[float64]).Sub)},
	"Mul":  {sample: fdB([]float64{0.3, -1.1, 2.2}, []float64{0.7, 0.4, -0.9}, (*Tensor[float64]).Mul)},
	"Div":  {sample: fdB([]float64{0.3, -1.1, 2.2}, []float64{1.7, 0.4, -0.9}, (*Tensor[float64]).Div)},
	"Neg":  {sample: fdU([]float64{0.6, -1.7, 2.4}, (*Tensor[float64]).Neg)},
	"Pow":  {sample: fdB([]float64{2.0, 3.5, 0.8}, []float64{1.5, -0.7, 2.2}, func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Pow(b) })}, // a>0 域
	"Lerp": {sample: fdN([][]float64{{0.3, -1.1, 2.2}, {1.7, 0.4, -0.9}, {0.3, 0.5, 0.8}}, nil, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return Lerp(xs[0], xs[1], xs[2]) })},

	// --- 一元数学/激活（避开定义域边界与分段线性 kink）---
	"Exp":         {sample: fdU([]float64{0.2, -0.5, 1.1}, (*Tensor[float64]).Exp)},
	"Log":         {sample: fdU([]float64{0.7, 1.4, 2.2}, (*Tensor[float64]).Log)},
	"Sqrt":        {sample: fdU([]float64{0.8, 1.3, 2.5}, (*Tensor[float64]).Sqrt)},
	"Rsqrt":       {sample: fdU([]float64{0.8, 1.3, 2.5}, (*Tensor[float64]).Rsqrt)},
	"Sin":         {sample: fdU([]float64{0.3, -1.1, 2.2}, (*Tensor[float64]).Sin)},
	"Cos":         {sample: fdU([]float64{0.3, -1.1, 2.2}, (*Tensor[float64]).Cos)},
	"Tan":         {sample: fdU([]float64{0.3, -1.1, 0.9}, (*Tensor[float64]).Tan)},
	"Asin":        {sample: fdU([]float64{0.3, -0.7, 0.5}, (*Tensor[float64]).Asin)},
	"Acos":        {sample: fdU([]float64{0.3, -0.7, 0.5}, (*Tensor[float64]).Acos)},
	"Atan":        {sample: fdU([]float64{0.3, -1.1, 2.2}, (*Tensor[float64]).Atan)},
	"Atan2":       {sample: fdB([]float64{0.3, -1.1, 0.4}, []float64{1.7, 0.4, -0.9}, func(a, b *Tensor[float64]) (*Tensor[float64], error) { return Atan2(a, b) })},
	"Sinh":        {sample: fdU([]float64{0.3, -1.1, 2.2}, (*Tensor[float64]).Sinh)},
	"Cosh":        {sample: fdU([]float64{0.3, -1.1, 1.2}, (*Tensor[float64]).Cosh)},
	"Cbrt":        {sample: fdU([]float64{0.8, -1.3, 2.5}, (*Tensor[float64]).Cbrt)},
	"Frac":        {sample: fdU([]float64{0.3, -1.7, 2.2}, (*Tensor[float64]).Frac)},
	"NanToNum":    {sample: fdU([]float64{0.6, -1.7, 2.4}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NanToNum(nil, nil, nil) })},
	"Exp2":        {sample: fdU([]float64{0.2, -0.5, 1.1}, (*Tensor[float64]).Exp2)},
	"Log1p":       {sample: fdU([]float64{0.3, 0.9, 2.2}, (*Tensor[float64]).Log1p)},
	"Log2":        {sample: fdU([]float64{0.7, 1.4, 2.2}, (*Tensor[float64]).Log2)},
	"Log10":       {sample: fdU([]float64{0.7, 1.4, 2.2}, (*Tensor[float64]).Log10)},
	"Expm1":       {sample: fdU([]float64{0.2, -0.5, 1.1}, (*Tensor[float64]).Expm1)},
	"Erf":         {sample: fdU([]float64{-0.9, 0.4, 1.5}, (*Tensor[float64]).Erf)},
	"Erfc":        {sample: fdU([]float64{-1.5, 0.4, 0.9}, (*Tensor[float64]).Erfc)},
	"Abs":         {sample: fdU([]float64{-1.2, 0.9, -0.3}, (*Tensor[float64]).Abs)},
	"Square":      {sample: fdU([]float64{0.6, -1.7, 2.4}, (*Tensor[float64]).Square)},
	"Reciprocal":  {sample: fdU([]float64{0.8, 1.3, -2.5}, (*Tensor[float64]).Reciprocal)},
	"Sign":        {sample: fdU([]float64{0.6, -1.7, 2.4}, (*Tensor[float64]).Sign)},
	"Trunc":       {sample: fdU([]float64{0.6, -1.7, 2.4}, (*Tensor[float64]).Trunc)},
	"Floor":       {sample: fdU([]float64{0.6, -1.7, 2.4}, (*Tensor[float64]).Floor)},
	"Ceil":        {sample: fdU([]float64{0.6, -1.7, 2.4}, (*Tensor[float64]).Ceil)},
	"Round":       {sample: fdU([]float64{0.6, -1.7, 2.4}, (*Tensor[float64]).Round)},
	"Sigmoid":     {sample: fdU([]float64{-0.4, 0.9, 2.2}, (*Tensor[float64]).Sigmoid)},
	"Tanh":        {sample: fdU([]float64{-1.2, 0.5, 1.6}, (*Tensor[float64]).Tanh)},
	"SiLU":        {sample: fdU([]float64{-0.6, 0.9, 1.4}, (*Tensor[float64]).SiLU)},
	"Softplus":    {sample: fdU([]float64{-1.5, 0.3, 2.1}, (*Tensor[float64]).Softplus)},
	"GELU":        {sample: fdU([]float64{-1.3, 0.4, 1.7}, (*Tensor[float64]).GELU)},
	"GELUApprox":  {sample: fdU([]float64{-1.3, 0.4, 1.7}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GELUApprox("tanh") })},
	"Relu":        {sample: fdU([]float64{-0.8, 0.5, 1.6}, (*Tensor[float64]).Relu)},
	"Relu6":       {sample: fdU([]float64{-1.2, 0.9, 3.3, 7.5}, (*Tensor[float64]).Relu6)},
	"LogSigmoid":  {sample: fdU([]float64{-0.5, 0.9, 2.2}, (*Tensor[float64]).LogSigmoid)},
	"Softsign":    {sample: fdU([]float64{-1.3, 0.4, 1.7}, (*Tensor[float64]).Softsign)},
	"Tanhshrink":  {sample: fdU([]float64{-1.3, 0.4, 1.7}, (*Tensor[float64]).Tanhshrink)},
	"Hardsigmoid": {sample: fdU([]float64{-1.3, 0.4, 2.2}, (*Tensor[float64]).Hardsigmoid)},
	"Hardswish":   {sample: fdU([]float64{-4.0, 1.4, 4.0}, (*Tensor[float64]).Hardswish)},
	"Mish":        {sample: fdU([]float64{-1.3, 0.4, 1.7}, (*Tensor[float64]).Mish)},
	"Selu":        {sample: fdU([]float64{-1.3, 0.4, 1.7}, (*Tensor[float64]).Selu)},
	"I0":          {sample: fdU([]float64{0.5, 1.2, 2.3}, (*Tensor[float64]).I0)},
	"I0e":         {sample: withTol(fdU([]float64{0.5, 1.2, 2.3}, (*Tensor[float64]).I0e), 1e-4)},
	"I1":          {sample: withTol(fdU([]float64{0.5, 1.2, 2.3}, (*Tensor[float64]).I1), 1e-4)},
	"I1e":         {sample: withTol(fdU([]float64{0.5, 1.2, 2.3}, (*Tensor[float64]).I1e), 1e-4)},
	"Ndtri":       {sample: fdU([]float64{0.25, 0.5, 0.75}, (*Tensor[float64]).Ndtri)},
	"Digamma":     {sample: fdU([]float64{0.5, 1.5, 2.7}, (*Tensor[float64]).Digamma)},
	"Trigamma":    {sample: fdU([]float64{0.5, 1.5, 2.7}, (*Tensor[float64]).Trigamma)},
	"Xlogy":       {sample: fdB([]float64{0.5, 1.2, -0.7}, []float64{1.7, 2.3, 0.6}, func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Xlogy(b) })},
	"Xlog1py":     {sample: fdB([]float64{0.5, 1.2, -0.7}, []float64{1.7, 2.3, 0.6}, func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Xlog1py(b) })},
	"Fmod": {sample: fdN([][]float64{{0.3, 2.2, -0.5}}, nil, func(xs []*Tensor[float64]) (*Tensor[float64], error) {
		// 除数为常数叶子：Fmod backward 对 b 显式置 nil（torch 对齐，
		// 见 ops.go Fmod 注释），故只对拍 a 的梯度。
		b, err := New([]float64{1.7, 1.3, 0.9}, 3)
		if err != nil {
			return nil, err
		}
		return xs[0].Fmod(b)
	})},
	"Remainder": {sample: fdB([]float64{0.3, 2.2, -0.5}, []float64{1.7, 1.3, 0.9}, (*Tensor[float64]).Remainder)},
	"Maximum":   {sample: fdB([]float64{0.3, 2.2, -1.1}, []float64{0.7, -0.4, 1.3}, (*Tensor[float64]).Maximum)},
	"Minimum":   {sample: fdB([]float64{0.3, 2.2, -1.1}, []float64{0.7, -0.4, 1.3}, (*Tensor[float64]).Minimum)},
	"Copysign":  {sample: fdB([]float64{0.3, -1.1, 2.2}, []float64{1.7, 0.4, -0.9}, (*Tensor[float64]).Copysign)},
	"Hypot":     {sample: fdB([]float64{0.3, -1.1, 2.2}, []float64{1.7, 0.4, -0.9}, func(a, b *Tensor[float64]) (*Tensor[float64], error) { return Hypot(a, b) })},

	// --- matmul 族（形状敏感：专属小样本）---
	"MatMul": {sample: fdN([][]float64{
		{0.3, -1.1, 2.2, 0.8, 1.5, 0.6},
		{0.7, 0.4, -0.9, 1.3, 0.2, 0.5},
	}, [][]int{{2, 3}, {3, 2}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return MatMul(xs[0], xs[1]) })},
	"MM": {sample: fdN([][]float64{
		{0.3, -1.1, 2.2, 0.8, 1.5, 0.6},
		{0.7, 0.4, -0.9, 1.3, 0.2, 0.5},
	}, [][]int{{2, 3}, {3, 2}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return MM(xs[0], xs[1]) })},
	"Bmm": {sample: fdN([][]float64{
		{0.3, -1.1, 2.2, 0.8},
		{0.7, 0.4, -0.9, 1.3},
	}, [][]int{{1, 2, 2}, {1, 2, 2}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return Bmm(xs[0], xs[1]) })},
	"Dot":   {sample: fdB([]float64{0.3, -1.1, 2.2}, []float64{0.7, 0.4, -0.9}, func(a, b *Tensor[float64]) (*Tensor[float64], error) { return Dot(a, b) })},
	"Mv":    {sample: fdN([][]float64{{0.3, -1.1, 2.2, 0.8}, {0.7, 0.4}}, [][]int{{2, 2}, {2}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return Mv(xs[0], xs[1]) })},
	"Outer": {sample: fdB([]float64{0.3, -1.1, 2.2}, []float64{0.7, 0.4, -0.9}, func(a, b *Tensor[float64]) (*Tensor[float64], error) { return Outer(a, b) })},
	"PReLU": {sample: fdN([][]float64{{-1.3, 0.4, 1.7, -0.2}, {0.3}}, [][]int{{4}, {1}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return xs[0].PReLU(xs[1]) })},

	// --- 归约（值互异避开并列 kink）---
	"Max": {sample: fdU([]float64{0.3, 2.2, 1.1}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Max() })},
	"Min": {sample: fdU([]float64{0.3, -2.2, 1.1}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Min() })},

	// --- 视图族（backward 线性精确；FD 验证接线不接错）---
	"View":       {sample: viewSample(func(x *Tensor[float64]) (*Tensor[float64], error) { return x.View(2, 3) })},
	"Reshape":    {sample: viewSample(func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Reshape(3, 2) })},
	"T":          {sample: viewSample(tSample())},
	"Expand":     {sample: fdN([][]float64{{0.3, -1.1, 2.2}}, [][]int{{1, 3}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return xs[0].Expand(2, 3) })},
	"Contiguous": {sample: viewSample(contigSample())},
	"Clone":      {sample: fdU([]float64{0.3, -1.1, 2.2, 0.8}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Clone(), nil })},

	// --- doubleGradOK 独有算子的抽样牙齿（无覆盖门槛，抽样护栏）---
	"Transpose":  {sample: fdN([][]float64{{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}}, [][]int{{2, 3}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return xs[0].Transpose(0, 1) })},
	"Squeeze":    {sample: fdN([][]float64{{0.3, -1.1, 2.2}}, [][]int{{3, 1}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return xs[0].Squeeze(1) })},
	"Unsqueeze":  {sample: fdN([][]float64{{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}}, [][]int{{2, 3}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return xs[0].Unsqueeze(0) })},
	"Sum":        {sample: fdU([]float64{0.3, -1.1, 2.2}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Sum() })},
	"Mean":       {sample: fdN([][]float64{{0.3, -1.1, 2.2, 0.8}}, [][]int{{2, 2}}, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return xs[0].Mean() })},
	"Clamp":      {sample: fdU([]float64{0.3, -1.1, 2.2}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Clamp(-0.5, 1.5) })},
	"ClampMin":   {sample: fdU([]float64{0.3, -1.1, 2.2}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ClampMin(0.0) })},
	"ELU":        {sample: fdU([]float64{-1.3, 0.4, 1.7}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ELU(1.0) })},
	"LeakyRelu":  {sample: fdU([]float64{-1.3, 0.4, 1.7}, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LeakyRelu(0.2) })},
	"Where":      {sample: whereSample()},
	"Softmax":    {sample: softmaxSample(true)},
	"LogSoftmax": {sample: softmaxSample(false)},
}

// fdU wraps a unary tensor method as a one-input 1-D sample.
func fdU(data []float64, f func(*Tensor[float64]) (*Tensor[float64], error)) *fdSample {
	return fdN([][]float64{data}, nil, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return f(xs[0]) })
}

// fdB wraps a binary op (method expression or package func) as a two-input
// 1-D sample.
func fdB(a, b []float64, f func(a, b *Tensor[float64]) (*Tensor[float64], error)) *fdSample {
	return fdN([][]float64{a, b}, nil, func(xs []*Tensor[float64]) (*Tensor[float64], error) { return f(xs[0], xs[1]) })
}

// fdN is the free-form builder: n inputs with explicit per-input sizes
// (nil sizes → each input 1-D of its data length).
func fdN(in [][]float64, sizes [][]int, expr func(xs []*Tensor[float64]) (*Tensor[float64], error)) *fdSample {
	return &fdSample{in: in, sizes: sizes, expr: expr}
}

// withTol pins an explicit op-specific RelTol（op 特例显式列，如 bessel 族
// 链式公式自身在 x→2+ 的数值误差 ~1e-5）.
func withTol(s *fdSample, relTol float64) *fdSample {
	s.opts.RelTol = relTol
	return s
}

// viewSample: 2×3 视图链样本.
func viewSample(f func(x *Tensor[float64]) (*Tensor[float64], error)) *fdSample {
	return fdN([][]float64{{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}}, [][]int{{2, 3}},
		func(xs []*Tensor[float64]) (*Tensor[float64], error) { return f(xs[0]) })
}

// tSample / contigSample: T 与 Contiguous 的 fallible 视图链.
func tSample() func(x *Tensor[float64]) (*Tensor[float64], error) {
	return func(x *Tensor[float64]) (*Tensor[float64], error) {
		v, err := x.View(2, 3)
		if err != nil {
			return nil, err
		}
		return v.T()
	}
}

func contigSample() func(x *Tensor[float64]) (*Tensor[float64], error) {
	return func(x *Tensor[float64]) (*Tensor[float64], error) {
		tr, err := x.Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		return tr.Contiguous(), nil
	}
}

// whereSample: bool cond 为非叶子常数，梯度只流向 x/y 两叶.
func whereSample() *fdSample {
	return fdN([][]float64{{0.3, -1.1, 2.2}, {0.7, 0.4, -0.9}}, nil,
		func(xs []*Tensor[float64]) (*Tensor[float64], error) {
			cond, err := New([]bool{true, false, true}, 3)
			if err != nil {
				return nil, err
			}
			return Where(cond, xs[0], xs[1])
		})
}

// softmaxSample: [2,3] 行 softmax（sum 封口下 Softmax 解析梯度=0，FD 同为
// 0，验证接线；LogSoftmax 是实质数值检查）.
func softmaxSample(exp bool) *fdSample {
	return fdN([][]float64{{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}}, [][]int{{2, 3}},
		func(xs []*Tensor[float64]) (*Tensor[float64], error) {
			v, err := xs[0].View(2, 3)
			if err != nil {
				return nil, err
			}
			if exp {
				return v.Softmax(1)
			}
			return v.LogSoftmax(1)
		})
}

// coverageRow is one assembled op×capability matrix row: capability flags
// derived live from the whitelists plus the hand-maintained FD obligation.
type coverageRow struct {
	jvp           bool
	double        bool
	sample        *fdSample
	excludeReason string
}

// coverageMatrix assembles the full op×capability matrix from its three
// sources: jvpRules（jvp 列，运行时枚举）、doubleGradOK（double 列，运行时
// 枚举）、opCoverage（FD 义务列，手工条目）。
func coverageMatrix() map[string]coverageRow {
	m := make(map[string]coverageRow)
	for k := range jvpRules {
		r := m[k.name]
		r.jvp = true
		m[k.name] = r
	}
	for n := range doubleGradOK {
		r := m[n]
		r.double = true
		m[n] = r
	}
	for n, e := range opCoverage {
		r := m[n]
		r.sample, r.excludeReason = e.sample, e.excludeReason
		m[n] = r
	}
	return m
}
