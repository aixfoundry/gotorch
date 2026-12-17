package gotorch

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// Float constrains the numeric float dtypes used by RNG/linspace/window
// constructors. f16/bf16 支持加入后含 Float16/BFloat16（torch half/bf16 对 linspace/logspace/
// rand/randn/cauchy_ 全族可用——2.4.0 探针；f16 序列语义 = f32 采样后 RNE
// 舍回，torch 的 half RNG 消耗流不同源，本仓 doc 语义即 f32 采样+舍回）。
type Float interface {
	~float32 | ~float64 | Float16 | BFloat16
}

// rootRand is the root-package RNG shared by Rand/Randn/Randint/RandPerm.
// It is deliberately independent of nn.SetSeed (nn has its own package-level
// source for parameter initialisation): seeding one does not affect the
// other, matching PyTorch where the global generator is a single object but
// the nn init helpers here were written before this API existed.
var rootRand = rand.New(rand.NewPCG(0x5EED, 0))

// Seed re-seeds the root-package RNG (Rand/Randn/Randint/RandPerm). It does
// not touch nn.SetSeed's generator; both are independent by design.
func Seed(seed int64) {
	rootRand = rand.New(rand.NewPCG(2, uint64(seed)))
}

// tensorFrom builds a tensor over data with the given sizes.
func TensorFrom[T DType](data []T, sizes []int) (*Tensor[T], error) {
	impl, err := newImpl(data, sizes)
	if err != nil {
		return nil, err
	}
	return &Tensor[T]{Impl: impl}, nil
}

// oneTyped returns the numeric (or bool) one of T.
func oneTyped[T DType]() T {
	var one T
	switch any(one).(type) {
	case bool:
		one = any(true).(T)
	case float32:
		one = any(float32(1)).(T)
	case float64:
		one = any(float64(1)).(T)
	case Float16:
		one = any(F16(1)).(T)
	case BFloat16:
		one = any(BF16(1)).(T)
	default:
		one = any(int64(1)).(T)
	}
	return one
}

// Arange returns 1-D values start, start+step, ... less than stop (PyTorch
// aten::arange.start_step semantics). Float steps use ceil((stop-start)/step)
// elements; int64 steps are exact. A zero step is an error.
func Arange[T DType](start, stop, step T) (*Tensor[T], error) {
	var n int
	switch s := any(start).(type) {
	case Float16:
		st, en, sp := float64(s.Float32()), float64(any(stop).(Float16).Float32()), float64(any(step).(Float16).Float32())
		if sp == 0 {
			return nil, fmt.Errorf("%w: arange step 0", ErrShapeMismatch)
		}
		n = arangeCountF(st, en, sp)
	case BFloat16:
		st, en, sp := float64(s.Float32()), float64(any(stop).(BFloat16).Float32()), float64(any(step).(BFloat16).Float32())
		if sp == 0 {
			return nil, fmt.Errorf("%w: arange step 0", ErrShapeMismatch)
		}
		n = arangeCountF(st, en, sp)
	case float32:
		st, en, sp := float64(s), float64(any(stop).(float32)), float64(any(step).(float32))
		if sp == 0 {
			return nil, fmt.Errorf("%w: arange step 0", ErrShapeMismatch)
		}
		n = arangeCountF(st, en, sp)
	case float64:
		st, en, sp := s, any(stop).(float64), any(step).(float64)
		if sp == 0 {
			return nil, fmt.Errorf("%w: arange step 0", ErrShapeMismatch)
		}
		n = arangeCountF(st, en, sp)
	case int64:
		st, en, sp := s, any(stop).(int64), any(step).(int64)
		if sp == 0 {
			return nil, fmt.Errorf("%w: arange step 0", ErrShapeMismatch)
		}
		n = arangeCountI(st, en, sp)
	default:
		return nil, fmt.Errorf("%w: arange not supported for bool", ErrShapeMismatch)
	}
	data := make([]T, n)
	switch d := any(data).(type) {
	case []Float16:
		sv, sp := float64(any(start).(Float16).Float32()), float64(any(step).(Float16).Float32())
		for i := range d {
			d[i] = f64ToF16(sv + float64(i)*sp)
		}
	case []BFloat16:
		sv, sp := float64(any(start).(BFloat16).Float32()), float64(any(step).(BFloat16).Float32())
		for i := range d {
			d[i] = f64ToBF16(sv + float64(i)*sp)
		}
	case []float32:
		sv, sp := any(start).(float32), any(step).(float32)
		for i := range d {
			d[i] = sv + float32(i)*sp
		}
	case []float64:
		sv, sp := any(start).(float64), any(step).(float64)
		for i := range d {
			d[i] = sv + float64(i)*sp
		}
	case []int64:
		sv, sp := any(start).(int64), any(step).(int64)
		for i := range d {
			d[i] = sv + int64(i)*sp
		}
	}
	return tensorFrom(data, []int{n})
}

// arangeCountF counts float arange elements; a non-positive span yields zero.
func arangeCountF(start, stop, step float64) int {
	n := math.Ceil((stop - start) / step)
	if n <= 0 {
		return 0
	}
	return int(n)
}

// arangeCountI counts int64 arange elements exactly.
func arangeCountI(start, stop, step int64) int {
	if step > 0 {
		if start >= stop {
			return 0
		}
		return int((stop - start + step - 1) / step)
	}
	if start <= stop {
		return 0
	}
	return int((start - stop - step - 1) / -step)
}

// Eye returns an n×m tensor with ones on the k-th diagonal (k<0 is below the
// main diagonal, k>0 above), zeros elsewhere (aten::eye.m semantics).
func Eye[T DType](n, m, k int) (*Tensor[T], error) {
	if n < 0 || m < 0 {
		return nil, fmt.Errorf("%w: eye %dx%d", ErrShapeMismatch, n, m)
	}
	data := make([]T, n*m)
	one := oneTyped[T]()
	for i := range n {
		j := i + k
		if j >= 0 && j < m {
			data[i*m+j] = one
		}
	}
	return tensorFrom(data, []int{n, m})
}

// Rand returns a tensor of the given sizes filled with U[0,1) from the
// root-package RNG (seed it with Seed).
func Rand[T Float](sizes ...int) (*Tensor[T], error) {
	data := make([]T, product(sizes))
	switch d := any(data).(type) {
	case []Float16:
		// f32 采样流 → RNE 舍回（torch half RNG 消耗流不同源，doc 语义）。
		for i := range d {
			d[i] = F16(float32(rootRand.Float64()))
		}
	case []BFloat16:
		for i := range d {
			d[i] = BF16(float32(rootRand.Float64()))
		}
	case []float32:
		for i := range d {
			d[i] = float32(rootRand.Float64())
		}
	case []float64:
		for i := range d {
			d[i] = rootRand.Float64()
		}
	}
	return tensorFrom(data, sizes)
}

// Randn returns a tensor of the given sizes filled with N(0,1) from the
// root-package RNG.
func Randn[T Float](sizes ...int) (*Tensor[T], error) {
	data := make([]T, product(sizes))
	switch d := any(data).(type) {
	case []Float16:
		for i := range d {
			d[i] = F16(float32(rootRand.NormFloat64()))
		}
	case []BFloat16:
		for i := range d {
			d[i] = BF16(float32(rootRand.NormFloat64()))
		}
	case []float32:
		for i := range d {
			d[i] = float32(rootRand.NormFloat64())
		}
	case []float64:
		for i := range d {
			d[i] = rootRand.NormFloat64()
		}
	}
	return tensorFrom(data, sizes)
}

// Randint returns an int64 tensor of the given sizes with values in
// [low, high) drawn from the root-package RNG (aten::randint.low semantics).
func Randint(low, high int64, sizes ...int) (*Tensor[int64], error) {
	if high <= low {
		return nil, fmt.Errorf("%w: randint low %d >= high %d", ErrShapeMismatch, low, high)
	}
	data := make([]int64, product(sizes))
	for i := range data {
		data[i] = low + rootRand.Int64N(high-low)
	}
	return tensorFrom(data, sizes)
}

// RandPerm returns a random permutation of 0..n-1 as an int64 tensor
// (aten::randperm semantics).
func RandPerm(n int) (*Tensor[int64], error) {
	if n < 0 {
		return nil, fmt.Errorf("%w: randperm n %d", ErrShapeMismatch, n)
	}
	data := make([]int64, n)
	for i := range data {
		data[i] = int64(i)
	}
	for i := n - 1; i > 0; i-- {
		j := rootRand.IntN(i + 1)
		data[i], data[j] = data[j], data[i]
	}
	return tensorFrom(data, []int{n})
}

// ---------------------------------------------------------------------------
// creation 补缺（empty 族 + FullLike）。Empty 不初始化（zero 值初始化
// 复用 Zeros 的零值 make 语义——Go make 本即零值，torch empty 未定义值）。
// ---------------------------------------------------------------------------

// Empty returns an uninitialized tensor of the given sizes（Go make 的零值
// 初始化是 torch empty 的合法实现：torch 只保证 shape/dtype，值未定义）.
func Empty[T DType](sizes ...int) (*Tensor[T], error) {
	return Zeros[T](sizes...)
}

// EmptyLike returns an uninitialized tensor with t's sizes（aten::empty_like）.
func EmptyLike[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return Zeros[T](t.Impl.Sizes...)
}

// EmptyLike is the method form of EmptyLike.
func (t *Tensor[T]) EmptyLike() (*Tensor[T], error) { return EmptyLike(t) }

// FullLike returns a tensor with t's sizes filled with value（aten::full_like；
// torch 探针 full_like(t, 7) 值钉）.
func FullLike[T DType](t *Tensor[T], value T) (*Tensor[T], error) {
	return Full(value, t.Impl.Sizes...)
}

// FullLike is the method form of FullLike.
func (t *Tensor[T]) FullLike(value T) (*Tensor[T], error) { return FullLike(t, value) }

// EmptyPermuted returns an uninitialized tensor with sizes and strides
// permuted per permutation（aten::empty_permuted；探针钉 [2,3,5]/[1,2,0] →
// strides (1,10,2)：out.stride[k] = 原布局把维度 perm[k] 排到 stride 位序
// 后的重排 strides——等价于先按 perm 重排 sizes 再取 contiguous strides，
// 再把 sizes 转回原序。非法 permutation（重复维）报错——torch 探针钉）.
func EmptyPermuted[T DType](sizes []int, permutation []int) (*Tensor[T], error) {
	n := len(sizes)
	if len(permutation) != n {
		return nil, fmt.Errorf("%w: empty_permuted %d permutation dims for %d sizes", ErrShapeMismatch, len(permutation), n)
	}
	seen := make([]bool, n)
	for _, p := range permutation {
		if p < 0 || p >= n || seen[p] {
			return nil, fmt.Errorf("%w: empty_permuted: Duplicate dim not allowed in permutation %v", ErrShapeMismatch, permutation)
		}
		seen[p] = true
	}
	// permSizes[k] = sizes[perm[k]]；contiguous strides of that layout。
	permSizes := make([]int, n)
	for k, p := range permutation {
		permSizes[k] = sizes[p]
	}
	cs := contigStrides(permSizes)
	strides := make([]int, n)
	for k := range n {
		strides[permutation[k]] = cs[k]
	}
	impl := &TensorImpl[T]{Data: make([]T, product(sizes))}
	if err := impl.SetSizesAndStrides(sizes, strides); err != nil {
		return nil, err
	}
	return &Tensor[T]{Impl: impl}, nil
}

// EmptyStrided returns an uninitialized tensor with explicit strides
// （aten::empty_strided；offset 是内部部件参数，Python 层无——砍掉，报告项）.
func EmptyStrided[T DType](sizes, strides []int) (*Tensor[T], error) {
	if len(sizes) != len(strides) {
		return nil, fmt.Errorf("%w: empty_strided %d strides for %d sizes", ErrShapeMismatch, len(strides), len(sizes))
	}
	for _, st := range strides {
		if st < 0 {
			return nil, fmt.Errorf("%w: empty_strided negative stride %d", ErrShapeMismatch, st)
		}
	}
	// storage span：offset=0 的 as_strided 判据（per-dim max 不够，取 sum）。
	need := 0
	for i := range sizes {
		if sizes[i] > 0 {
			need += (sizes[i] - 1) * strides[i]
		}
	}
	need++
	impl := &TensorImpl[T]{Data: make([]T, need)}
	if err := impl.SetSizesAndStrides(sizes, strides); err != nil {
		return nil, err
	}
	return &Tensor[T]{Impl: impl}, nil
}

// Binomial draws one Bernoulli trial per (count, prob) element pair with
// broadcasting (aten::binomial), using the root package RNG (seed with
// Seed). counts is the trial multiplicity, probs the success probability.
// Non-differentiable: discrete samples, never recorded. torch restricts
// binomial to floating dtypes and returns the input dtype; this impl reads
// values as float64 and returns T.
func Binomial[T DType](counts, probs *Tensor[T]) (*Tensor[T], error) {
	shape, err := broadcastShapes(counts.Impl.Sizes, probs.Impl.Sizes)
	if err != nil {
		return nil, fmt.Errorf("binomial: %w", err)
	}
	ic := broadcastImpls(shape, counts)
	ip := broadcastImpls(shape, probs)
	data := make([]T, product(shape))
	for i := range data {
		c := asFloat64(ic.Data[broadcastIndex(ic, shape, i)])
		if c < 0 || math.IsNaN(c) {
			return nil, fmt.Errorf("%w: binomial count %v must be >= 0", ErrShapeMismatch, c)
		}
		p := asFloat64(ip.Data[broadcastIndex(ip, shape, i)])
		if p < 0 || p > 1 || math.IsNaN(p) {
			return nil, fmt.Errorf("%w: binomial probability %v outside [0,1]", ErrShapeMismatch, p)
		}
		data[i] = fromFloat64[T](binomialSample(c, p))
	}
	return contig(nil, data, shape)
}

// Binomial is the method form of Binomial; the receiver is counts.
func (t *Tensor[T]) Binomial(probs *Tensor[T]) (*Tensor[T], error) { return Binomial(t, probs) }

// binomialSample draws once from B(n, p) as n Bernoulli(p) trials — exact
// for the small counts this op sees; the TJW inversion torch uses only pays
// off at large n (a reported shortcut: upgrade if large-n sampling matters).
func binomialSample(n, p float64) float64 {
	if p <= 0 {
		return 0
	}
	if p >= 1 {
		return math.Round(n)
	}
	var k int64
	for i := int64(0); i < int64(n); i++ {
		if rootRand.Float64() < p {
			k++
		}
	}
	return float64(k)
}

// contig builds a tensor from data with shape (dst kept for out= forms).
func contig[T DType](dst *Tensor[T], data []T, shape []int) (*Tensor[T], error) {
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	if err := res.Impl.SetSizesAndStrides(shape, nil); err != nil {
		return nil, err
	}
	if dst == nil {
		return res, nil
	}
	if len(dst.Impl.Data) < len(data) {
		return nil, fmt.Errorf("%w: dst storage %d < %d", ErrShapeMismatch, len(dst.Impl.Data), len(data))
	}
	copy(dst.Impl.Data, data)
	if err := dst.Impl.SetSizesAndStrides(shape, nil); err != nil {
		return nil, err
	}
	return dst, nil
}

// Normal returns a tensor of the given sizes filled with N(mean, std) from
// the root package RNG (aten::normal). mean/std may each be nil (scalar
// default 0/1), a 0-dim tensor, or a tensor broadcast against the other and
// the output size; std entries must be >= 0. Non-differentiable sampling,
// never recorded.
func Normal[T DType](mean, std *Tensor[T], sizes ...int) (*Tensor[T], error) {
	md, err := normalParam(mean, "mean")
	if err != nil {
		return nil, err
	}
	sd, err := normalParam(std, "std")
	if err != nil {
		return nil, err
	}
	shape := sizes
	if len(shape) == 0 {
		if md == nil {
			md = []float64{0}
		}
		if sd == nil {
			sd = []float64{1}
		}
		mt, _ := tensorFrom(md, append([]int(nil), sizesOf(mean)...))
		st, _ := tensorFrom(sd, append([]int(nil), sizesOf(std)...))
		shape, err = broadcastShapes(mt.Impl.Sizes, st.Impl.Sizes)
		if err != nil {
			return nil, fmt.Errorf("normal: %w", err)
		}
		if len(shape) == 0 {
			return nil, fmt.Errorf("%w: normal needs sizes or tensor params", ErrShapeMismatch)
		}
	}
	// Missing dims fill with the scalar default (NaN sentinel below).
	me, err := normalExpand(md, sizesOf(mean), shape)
	if err != nil {
		return nil, err
	}
	se, err := normalExpand(sd, sizesOf(std), shape)
	if err != nil {
		return nil, err
	}
	data := make([]float64, product(shape))
	for i := range data {
		m, s := me[i], se[i]
		if math.IsNaN(m) {
			m = 0
		}
		if math.IsNaN(s) {
			s = 1
		}
		if s < 0 {
			return nil, fmt.Errorf("%w: normal expects std >= 0.0, but found std %v", ErrShapeMismatch, s)
		}
		data[i] = m + s*rootRand.NormFloat64()
	}
	out := make([]T, len(data))
	for i, v := range data {
		out[i] = fromFloat64[T](v)
	}
	return contig(nil, out, shape)
}

// Normal is the method form of Normal; the receiver is mean.
func (t *Tensor[T]) Normal(std *Tensor[T], sizes ...int) (*Tensor[T], error) {
	return Normal(t, std, sizes...)
}

// normalParam validates one Normal parameter: nil (absent scalar) or a
// non-empty numeric tensor; returns its logical values.
func normalParam[T DType](t *Tensor[T], name string) ([]float64, error) {
	if t == nil || len(t.Impl.Sizes) == 0 {
		return nil, nil
	}
	if t.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: normal %s tensor is empty", ErrShapeMismatch, name)
	}
	return logicalFloats(t), nil
}

// sizesOf is nil-safe shape access.
func sizesOf[T DType](t *Tensor[T]) []int {
	if t == nil {
		return nil
	}
	return t.Impl.Sizes
}

// normalExpand broadcasts a parameter (values + source sizes) to shape;
// missing positions get NaN and are replaced by the scalar default in the
// fill loop (m=0, s=1 — torch's absent-parameter semantics).
func normalExpand(vals []float64, srcSizes, shape []int) ([]float64, error) {
	out := make([]float64, product(shape))
	for i := range out {
		out[i] = math.NaN()
	}
	if vals == nil {
		return out, nil
	}
	src, err := tensorFrom(append([]float64(nil), vals...), append([]int(nil), srcSizes...))
	if err != nil {
		return nil, err
	}
	view := broadcastImpls(shape, src)
	for i := range out {
		out[i] = view.Data[broadcastIndex(view, shape, i)]
	}
	return out, nil
}

// RandintLike returns a tensor like like with values in [low, high) from the
// root package RNG (aten::randint_like). The result keeps like's shape; the
// dtype is int64 matching Randint (torch preserves the input dtype — a
// documented Go-side divergence since Randint here is int64-typed). The
// empty-interval error matches Randint/torch's `from >= to` failure.
func RandintLike[T DType](like *Tensor[T], low, high int64) (*Tensor[int64], error) {
	return Randint(low, high, like.Shape()...)
}

// LinspaceOut writes steps evenly spaced values from start to stop inclusive
// into dst (allocated when nil) — the out variant of the existing Linspace
// (aten::linspace.out). dst storage must hold steps elements.
func LinspaceOut[T Float](dst *Tensor[T], start, stop float64, steps int) (*Tensor[T], error) {
	lin, err := Linspace[T](start, stop, steps)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, lin)
}

// copyInto copies src's data and shape into dst (out= semantics; dst storage
// must hold src's numel, like binaryOp's dst rule).
func copyInto[T DType](dst, src *Tensor[T]) (*Tensor[T], error) {
	if dst == nil {
		return src, nil
	}
	if len(dst.Impl.Data) < src.Impl.Numel {
		return nil, fmt.Errorf("%w: dst storage %d < %d", ErrShapeMismatch, len(dst.Impl.Data), src.Impl.Numel)
	}
	copy(dst.Impl.Data[:src.Impl.Numel], src.Impl.Data[src.Impl.Offset:src.Impl.Offset+src.Impl.Numel])
	if err := dst.Impl.SetSizesAndStrides(src.Impl.Sizes, nil); err != nil {
		return nil, err
	}
	return dst, nil
}

// LogspaceBase writes base**Linspace(start, stop, steps) into dst when
// non-nil (aten::logspace.out). base must be positive; torch's default is
// 10. steps==1 yields exactly [base**start]; steps<=0 errors (torch allows
// steps=0 => empty, but the existing Linspace lane chose steps>0; kept for
// consistency — a reported divergence).
func LogspaceBase[T Float](dst *Tensor[T], start, stop float64, steps int, base float64) (*Tensor[T], error) {
	if base <= 0 {
		return nil, fmt.Errorf("%w: logspace base %v", ErrShapeMismatch, base)
	}
	lin, err := Linspace[T](start, stop, steps)
	if err != nil {
		return nil, err
	}
	data := make([]T, steps)
	for i, v := range lin.Data() {
		data[i] = fromFloat64[T](math.Pow(base, asFloat64(v)))
	}
	return contig(dst, data, []int{steps})
}

// scalar1Of pins a Tensor-valued parameter to a single scalar value: torch's
// Tensor overloads of linspace/logspace/randint only admit 0-dim (or
// numel==1) start/end/low/high — a rank-1 tensor errors ("linspace only
// supports 0-dimensional start and end tensors", torch 2.12.1 探针钉).
func scalar1Of[T DType](t *Tensor[T], name string) (float64, error) {
	if t.Impl.Numel != 1 {
		return 0, fmt.Errorf("%w: %s only supports 0-dimensional %s tensors, but got %s with %d dimension(s)/numel %d", ErrShapeMismatch, name, name, name, len(t.Impl.Sizes), t.Impl.Numel)
	}
	return asFloat64(flatValue(t, 0)), nil
}

// LinspaceT writes steps evenly spaced values from the Tensor start to the
// Tensor end inclusive (aten::linspace.Tensor; torch.linspace(start, end)).
// Both bounds must be 0-dim / single-element tensors (torch rejects rank-1;
// scalar1Of), values are read in float64 and written into T. Non-recorded
// leaf construction like Linspace.
func LinspaceT[T Float](start, end *Tensor[T], steps int) (*Tensor[T], error) {
	s, err := scalar1Of(start, "linspace")
	if err != nil {
		return nil, err
	}
	e, err := scalar1Of(end, "linspace")
	if err != nil {
		return nil, err
	}
	return linspaceTensor[T](s, e, steps)
}

// linspaceTensor is the DType-wide linspace kernel (Linspace constrains to
// Float; the Tensor-bound methods must also admit int64 bounds like torch's
// linspace(int64 start, int64 end) probe).
func linspaceTensor[T DType](start, stop float64, steps int) (*Tensor[T], error) {
	if steps <= 0 {
		return nil, fmt.Errorf("%w: linspace steps %d", ErrShapeMismatch, steps)
	}
	vals := make([]float64, steps)
	for i := range vals {
		if steps == 1 {
			vals[i] = start
		} else {
			vals[i] = start + (stop-start)*float64(i)/float64(steps-1)
		}
	}
	return tensorFrom(floatsAsT[T](vals), []int{steps})
}

// LinspaceT is the method form of LinspaceT.
func (t *Tensor[T]) LinspaceT(end *Tensor[T], steps int) (*Tensor[T], error) {
	s, err := scalar1Of(t, "linspace")
	if err != nil {
		return nil, err
	}
	e, err := scalar1Of(end, "linspace")
	if err != nil {
		return nil, err
	}
	return linspaceTensor[T](s, e, steps)
}

// LogspaceT returns base raised to LinspaceT(start, end, steps)
// (aten::logspace.Tensor). Same 0-dim bound rule and base > 0 as Logspace.
func LogspaceT[T Float](start, end *Tensor[T], steps int, base float64) (*Tensor[T], error) {
	s, err := scalar1Of(start, "logspace")
	if err != nil {
		return nil, err
	}
	e, err := scalar1Of(end, "logspace")
	if err != nil {
		return nil, err
	}
	return logspaceTensor[T](s, e, steps, base)
}

// logspaceTensor is the DType-wide logspace kernel (see linspaceTensor).
func logspaceTensor[T DType](start, stop float64, steps int, base float64) (*Tensor[T], error) {
	if base <= 0 {
		return nil, fmt.Errorf("%w: logspace base %v", ErrShapeMismatch, base)
	}
	lin, err := linspaceTensor[T](start, stop, steps)
	if err != nil {
		return nil, err
	}
	data := make([]T, steps)
	for i, v := range lin.Data() {
		data[i] = fromFloat64[T](math.Pow(base, asFloat64(v)))
	}
	return tensorFrom(data, []int{steps})
}

// LogspaceT is the method form of LogspaceT.
func (t *Tensor[T]) LogspaceT(end *Tensor[T], steps int, base float64) (*Tensor[T], error) {
	s, err := scalar1Of(t, "logspace")
	if err != nil {
		return nil, err
	}
	e, err := scalar1Of(end, "logspace")
	if err != nil {
		return nil, err
	}
	return logspaceTensor[T](s, e, steps, base)
}

// RandintT returns an int64 tensor of the given sizes with values in
// [low, high) drawn from the root package RNG, where low/high are (scalar)
// Tensors (aten::randint.low_tensor). Both bounds must be numel==1 tensors
// (torch only admits 0-dim tensor bounds; broadcast/multi-element forms are
// a TypeError there, pinned as numel!=1 rejection here).
func RandintT[T DType](low, high *Tensor[T], size ...int) (*Tensor[int64], error) {
	l, err := scalar1Of(low, "randint")
	if err != nil {
		return nil, err
	}
	h, err := scalar1Of(high, "randint")
	if err != nil {
		return nil, err
	}
	return Randint(int64(l), int64(h), size...)
}

// RandintT is the method form of RandintT (receiver is low).
func (t *Tensor[T]) RandintT(high *Tensor[T], size ...int) (*Tensor[int64], error) {
	return RandintT(t, high, size...)
}

// RandintLikeT fills a tensor like like (same shape) with values in
// [low, high) from Tensor bounds (aten::randint_like with Tensor low/high).
// Values are int64 (torch preserves like's dtype — the documented Go-side
// divergence shared with RandintLike); the empty-interval error matches
// Randint.
func RandintLikeT[T DType](like *Tensor[T], low, high *Tensor[T]) (*Tensor[int64], error) {
	return RandintT(low, high, like.Shape()...)
}

// 与 inplace_ops 的随机族一致：inplaceGuard 拒绝图内张量，rootRand 采样。

// cauchySample draws one standard Cauchy via inverse transform: u∈(0,1),
// x = tan(π(u-1/2)) (torch cauchy_ kernel). Mean/variance undefined (heavy
// tail) — tests pin quantiles instead.
func cauchySample() float64 {
	return math.Tan(math.Pi * (rootRand.Float64() - 0.5))
}

// Cauchy_ samples the Cauchy distribution with the given median and scale in
// place (aten::cauchy_). sigma must be > 0 (torch: "cauchy_ expects sigma >
// 0.0, but found sigma=-1"); float dtypes only (torch rejects integer
// dtypes for the continuous distribution).
func (t *Tensor[T]) Cauchy_(median, sigma float64) (*Tensor[T], error) {
	if err := inplaceGuard("cauchy_", t); err != nil {
		return nil, err
	}
	if err := checkFloatT[T]("cauchy_"); err != nil {
		return nil, err
	}
	if sigma <= 0 {
		return nil, fmt.Errorf("%w: cauchy_ expects sigma > 0.0, but found sigma=%v", ErrShapeMismatch, sigma)
	}
	for i := range t.Impl.Numel {
		t.WriteFlat(i, fromFloat64[T](median+sigma*cauchySample()))
	}
	return t, nil
}

// geometricSample draws one Geometric(p) draw count in {1,2,...} by inverse
// transform on the support torch uses (probe: min 1, mean 1/p): u∈(0,1),
// k = ceil(log1p(-u)/log1p(-p)).
func geometricSample(p float64) int64 {
	u := 1 - rootRand.Float64() // (0,1]
	return int64(math.Ceil(math.Log(u) / math.Log1p(-p)))
}

// Geometric_ samples Geometric(p) — the number of Bernoulli(p) trials up to
// and including the first success, support {1,2,...} (torch geometric_)
// — in place (aten::geometric_). p must lie strictly in (0,1) (torch:
// "geometric_ expects p to be in (0, 1), but got p=1.5"; p=0/1 rejected by
// probe). Non-bool dtypes allowed (torch supports int64/float, rejects
// Bool).
func (t *Tensor[T]) Geometric_(p float64) (*Tensor[T], error) {
	if err := inplaceGuard("geometric_", t); err != nil {
		return nil, err
	}
	if _, isBool := any(zeroTyped[T]()).(bool); isBool {
		return nil, fmt.Errorf("%w: geometric_ not implemented for Bool", ErrShapeMismatch)
	}
	if p <= 0 || p >= 1 {
		return nil, fmt.Errorf("%w: geometric_ expects p to be in (0, 1), but got p=%v", ErrShapeMismatch, p)
	}
	for i := range t.Impl.Numel {
		v := geometricSample(p)
		var w T
		if _, isInt := any(w).(int64); isInt {
			w = any(v).(T)
		} else {
			w = fromFloat64[T](float64(v))
		}
		t.WriteFlat(i, w)
	}
	return t, nil
}

// LogNormal_ samples exp(N(mean, std)) in place (aten::log_normal_). std
// must be > 0 (torch: "log_normal_ expects std > 0.0, but found std=-1");
// float dtypes only (continuous distribution, like cauchy_).
func (t *Tensor[T]) LogNormal_(mean, std float64) (*Tensor[T], error) {
	if err := inplaceGuard("log_normal_", t); err != nil {
		return nil, err
	}
	if err := checkFloatT[T]("log_normal_"); err != nil {
		return nil, err
	}
	if std <= 0 {
		return nil, fmt.Errorf("%w: log_normal_ expects std > 0.0, but found std=%v", ErrShapeMismatch, std)
	}
	for i := range t.Impl.Numel {
		t.WriteFlat(i, fromFloat64[T](math.Exp(mean+std*rootRand.NormFloat64())))
	}
	return t, nil
}

// RandintLow returns an int64 tensor of the given sizes with values in
// [0, high) (aten::randint 单边界重载). Reproducibility and the empty-interval
// error match Randint (torch: `random_ expects 'from' to be less than 'to'`).
func RandintLow(high int64, sizes ...int) (*Tensor[int64], error) {
	return Randint(0, high, sizes...)
}

// RandintLikeLow fills a tensor like like (same shape) with values in [0, high)
// (aten::randint_like 的单边界重载). Same int64-dtype note as RandintLike.
func RandintLikeLow[T DType](like *Tensor[T], high int64) (*Tensor[int64], error) {
	return RandintLow(high, like.Shape()...)
}

// BlockDiag (aten::block_diag). 0-D inputs contribute a 1x1 block, 1-D an
// n x n diagonal block, 2-D a rows x cols block. 3-D is rejected (torch
// 2.12.1 probe: "Input tensors must have 2 or fewer dimensions"). All inputs
// must share dtype. Not differentiable through the zero padding (torch pins
// grad zero there via materialization; we return a non-graph copy).

// BlockDiag constructs a block-diagonal matrix from the inputs.
func BlockDiag[T DType](tensors ...*Tensor[T]) (*Tensor[T], error) {
	rows, cols := 0, 0
	for i, t := range tensors {
		n := len(t.Impl.Sizes)
		if n > 2 {
			return nil, fmt.Errorf("%w: block_diag: input tensors must have 2 or fewer dimensions. input %d has %d dimensions", ErrShapeMismatch, i, n)
		}
		switch n {
		case 0:
			rows, cols = rows+1, cols+1
		case 1:
			rows, cols = rows+t.Impl.Sizes[0], cols+t.Impl.Sizes[0]
		default:
			rows, cols = rows+t.Impl.Sizes[0], cols+t.Impl.Sizes[1]
		}
	}
	out, err := Zeros[T](rows, cols)
	if err != nil {
		return nil, err
	}
	r, c := 0, 0
	for _, t := range tensors {
		rs, cs := 1, 1
		switch len(t.Impl.Sizes) {
		case 1:
			rs, cs = t.Impl.Sizes[0], t.Impl.Sizes[0]
		case 2:
			rs, cs = t.Impl.Sizes[0], t.Impl.Sizes[1]
		}
		for i := range t.Impl.Numel {
			// rank<=2：i 展开为 [row, col]，rank<2 时退化。
			dr, dc := 0, 0
			switch {
			case len(t.Impl.Sizes) == 1:
				dr, dc = i, i
			default:
				dr, dc = i/cs, i%cs
			}
			out.Impl.Data[(r+dr)*cols+(c+dc)] = flatValue(t, i)
		}
		r += rs
		c += cs
	}
	return out, nil
}

// CartesianProd (aten::cartesian_prod). Inputs must be 1-D and share dtype;
// the result is [prod, n]. An empty input anywhere yields [0, n]. Not
// differentiable per-element order but torch defines grad as scatter into
// the inputs by construction; we expose it non-graph (build-only utility in
// torch too: grad flows as scatter-add, unused in tests — FD-verified below
// via Custom only when needed). Pinned: 0-D input errors "Expect a 1D

// vector".

// CartesianProd returns the cartesian product of the 1-D inputs as a
// [prod, n] tensor. n==1 returns a 1-D tensor (torch pins rank 1 for a
// single input).
func CartesianProd[T DType](tensors ...*Tensor[T]) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: cartesian_prod of empty tensor list", ErrShapeMismatch)
	}
	n := len(tensors)
	rows := 1
	for i, t := range tensors {
		if len(t.Impl.Sizes) != 1 {
			return nil, fmt.Errorf("%w: cartesian_prod: expect a 1D vector, but got shape %v at input %d", ErrShapeMismatch, t.Impl.Sizes, i)
		}
		rows *= t.Impl.Sizes[0]
	}
	outSizes := []int{rows}
	if n > 1 {
		outSizes = append(outSizes, n)
	}
	out, err := Zeros[T](outSizes...)
	if err != nil {
		return nil, err
	}
	idx := make([]int, n)
	for r := range rows {
		for c := range n {
			out.Impl.Data[r*n+c] = tensors[c].Impl.Data[tensors[c].Impl.Offset+idx[c]*tensors[c].Impl.Strides[0]]
		}
		for c := n - 1; c >= 0; c-- {
			idx[c]++
			if idx[c] < tensors[c].Impl.Sizes[0] {
				break
			}
			idx[c] = 0
		}
	}
	return out, nil
}

// Combinations (aten::combinations). 1-D input, r>=1; the result is
// [C(n,r), r]. Pinned by probe (torch 2.12.1): r==0 and r>n both return an
// EMPTY tensor (shape [0] / [0, r] — no error).

// Combinations returns all r-length combinations of the 1-D input in
// lexicographic order as a [C(n,r), r] tensor (aten::combinations). r==0 or
// r>n returns an empty tensor (torch pin).
func (t *Tensor[T]) Combinations(r int) (*Tensor[T], error) {
	if len(t.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: combinations: expect a 1D vector, but got shape %v", ErrShapeMismatch, t.Impl.Sizes)
	}
	if r < 1 {
		// torch pin: r==0 -> 空张量 [0]，不报错。
		return Zeros[T](0)
	}
	n := t.Impl.Sizes[0]
	if r > n {
		// torch pin: 空张量 [0, r]（r>1 时），不报错；r==0 同为空。
		sz := []int{0, r}
		out, err := Zeros[T](sz...)
		if err != nil {
			return nil, err
		}
		return out, nil
	}
	count := binom(n, r)
	out, err := Zeros[T](count, r)
	if err != nil {
		return nil, err
	}
	// 字典序枚举：首组合 (0,1,...,r-1)，每次先前进 odometer 再取值。
	idx := make([]int, r)
	for c := range r {
		idx[c] = c
	}
	for i := range count {
		if i > 0 {
			for c := r - 1; c >= 0; c-- {
				idx[c]++
				if idx[c] < n-(r-1-c) {
					break
				}
				idx[c] = 0
			}
			// 低位归零后须重新接续高位（组合枚举：j = prev+1 …）。
			for c := 1; c < r; c++ {
				if idx[c] <= idx[c-1] {
					idx[c] = idx[c-1] + 1
				}
			}
		}
		for c := range r {
			out.Impl.Data[i*r+c] = t.Impl.Data[t.Impl.Offset+idx[c]]
		}
	}
	return out, nil
}

// Combinations is the function form of (*Tensor[T]).Combinations.
func Combinations[T DType](t *Tensor[T], r int) (*Tensor[T], error) { return t.Combinations(r) }

// binom returns C(n,k) as int.
func binom(n, k int) int {
	k = min(k, n-k)
	out := 1
	for i := range k {
		out = out * (n - i) / (i + 1)
	}
	return out
}

// --- linspace 混合标量/张量界 4 变体（探针钉：numel-1 的 rank-1 界也拒绝
// ——"linspace only supports 0-dimensional start and end tensors"；steps=1
// 返回 [start]）---

// scalar0Of pins a bound tensor to 0-D（比既有 scalar1Of 严：rank-1 numel-1
// 亦拒绝，torch 2.12.1 探针钉）.
func scalar0Of[T DType](t *Tensor[T], name, which string) (float64, error) {
	if len(t.Impl.Sizes) != 0 {
		return 0, fmt.Errorf("%w: %s only supports 0-dimensional %s tensors, but got %s with %d dimension(s)", ErrShapeMismatch, name, which, which, len(t.Impl.Sizes))
	}
	return asFloat64(flatValue(t, 0)), nil
}

// LinspaceST writes steps evenly spaced values from the scalar start to the
// 0-D tensor end inclusive (aten::linspace.Scalar_Tensor).
func LinspaceST[T Float](start float64, end *Tensor[T], steps int) (*Tensor[T], error) {
	e, err := scalar0Of(end, "linspace", "end")
	if err != nil {
		return nil, err
	}
	return linspaceTensor[T](start, e, steps)
}

// LinspaceSTOut is the out= form of LinspaceST (aten::linspace
// .Scalar_Tensor_out).
func LinspaceSTOut[T Float](dst *Tensor[T], start float64, end *Tensor[T], steps int) (*Tensor[T], error) {
	out, err := LinspaceST(start, end, steps)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}

// LinspaceTS writes steps evenly spaced values from the 0-D tensor start to
// the scalar end inclusive (aten::linspace.Tensor_Scalar).
func LinspaceTS[T Float](start *Tensor[T], end float64, steps int) (*Tensor[T], error) {
	s, err := scalar0Of(start, "linspace", "start")
	if err != nil {
		return nil, err
	}
	return linspaceTensor[T](s, end, steps)
}

// LinspaceTS is the method form of LinspaceTS：receiver 的 T（DType）无法
// 作 Float 约束的类型实参直接传给函数形态，故用 0-D 界标量内核直调（同一
// scalar0Of 校验，语义逐位一致）.
func (t *Tensor[T]) LinspaceTS(end float64, steps int) (*Tensor[T], error) {
	s, err := scalar0Of(t, "linspace", "start")
	if err != nil {
		return nil, err
	}
	return linspaceTensor[T](s, end, steps)
}

// LinspaceTSOut is the out= form of LinspaceTS (aten::linspace
// .Tensor_Scalar_out).
func LinspaceTSOut[T Float](dst *Tensor[T], start *Tensor[T], end float64, steps int) (*Tensor[T], error) {
	out, err := LinspaceTS(start, end, steps)
	if err != nil {
		return nil, err
	}
	return copyInto(dst, out)
}

// --- rand_like / randn_like（grep 确认缺；[0,1) 与标准正态，同形同 dtype；
// torch 仅浮点，沿 Rand/Randn 的 Float 约束）---

// RandLike draws U[0,1) samples in like's shape (aten::rand_like).
func RandLike[T Float](like *Tensor[T]) (*Tensor[T], error) { return Rand[T](like.Shape()...) }

// RandLike is the method form of RandLike（randLike 直调：Rand 是 Float 约
// 束，receiver 的 T 是 DType，类型实参传不过——同 LinspaceTS 方法注释）.
func (t *Tensor[T]) RandLike() (*Tensor[T], error) { return randLike(t) }

// RandnLike draws N(0,1) samples in like's shape (aten::randn_like).
func RandnLike[T Float](like *Tensor[T]) (*Tensor[T], error) { return Randn[T](like.Shape()...) }

// RandnLike is the method form of RandnLike（randnLike 直调）.
func (t *Tensor[T]) RandnLike() (*Tensor[T], error) { return randnLike(t) }

// randLike/randnLike draw into T via the any() switch (Rand/Randn bodies,
// callable from DType-generic methods).
func randLike[T DType](like *Tensor[T]) (*Tensor[T], error) {
	data := make([]T, like.Impl.Numel)
	switch d := any(data).(type) {
	case []float32:
		for i := range d {
			d[i] = float32(rootRand.Float64())
		}
	case []float64:
		for i := range d {
			d[i] = rootRand.Float64()
		}
	}
	return tensorFrom(data, like.Impl.Sizes)
}

func randnLike[T DType](like *Tensor[T]) (*Tensor[T], error) {
	data := make([]T, like.Impl.Numel)
	switch d := any(data).(type) {
	case []float32:
		for i := range d {
			d[i] = float32(rootRand.NormFloat64())
		}
	case []float64:
		for i := range d {
			d[i] = rootRand.NormFloat64()
		}
	}
	return tensorFrom(data, like.Impl.Sizes)
}

// Meshgrid broadcasts 1-D inputs into coordinate grids (torch.meshgrid;
// indexing "ij" or "xy", default "ij").
func Meshgrid[T DType](tensors []*Tensor[T], indexing ...string) ([]*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: meshgrid needs at least one tensor", ErrShapeMismatch)
	}
	mode := "ij"
	if len(indexing) > 0 {
		mode = indexing[0]
	}
	if mode != "ij" && mode != "xy" {
		return nil, fmt.Errorf("%w: meshgrid indexing %q (want ij or xy)", ErrDimInvalid, mode)
	}
	sizes := make([]int, len(tensors))
	for k, tk := range tensors {
		if len(tk.Impl.Sizes) != 1 {
			return nil, fmt.Errorf("%w: meshgrid expects 1-D tensors, input %d has rank %d", ErrShapeMismatch, k, len(tk.Impl.Sizes))
		}
		sizes[k] = tk.Impl.Sizes[0]
	}
	outSizes := append([]int(nil), sizes...)
	if mode == "xy" && len(sizes) >= 2 {
		outSizes[0], outSizes[1] = outSizes[1], outSizes[0]
	}
	// varyDim maps input k to the output dim holding its values.
	varyDim := func(k int) int {
		if mode == "xy" && len(sizes) >= 2 {
			switch k {
			case 0:
				return 1
			case 1:
				return 0
			}
		}
		return k
	}
	numel := product(outSizes)
	outs := make([]*Tensor[T], len(tensors))
	for k, tk := range tensors {
		data := make([]T, numel)
		idx := make([]int, len(outSizes))
		sd := tk.Impl.Strides[0]
		for flat := range numel {
			data[flat] = tk.Impl.Data[tk.Impl.Offset+idx[varyDim(k)]*sd]
			increment(idx, outSizes)
		}
		out, err := tensorFrom(data, outSizes)
		if err != nil {
			return nil, err
		}
		outs[k] = out
	}
	return outs, nil
}

// tensorFrom is the package-internal spelling of TensorFrom (extension
// packages call the exported form); thin shell keeps in-package call sites
// unchanged.
func tensorFrom[T DType](data []T, sizes []int) (*Tensor[T], error) { return TensorFrom(data, sizes) }

// boolToInt64 keeps trace attrs in a single numeric domain (bool → 0/1);
// consumed by the onnx exporter via TraceOp.Attrs (tracing-only value).
func boolToInt64(b bool) int64 {
	if b {
		return 1
	}
	return 0
}
