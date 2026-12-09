package gotorch

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// Float constrains the numeric float dtypes used by RNG constructors.
type Float interface {
	~float32 | ~float64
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
func tensorFrom[T DType](data []T, sizes []int) (*Tensor[T], error) {
	impl, err := newImpl(data, sizes)
	if err != nil {
		return nil, err
	}
	return &Tensor[T]{impl: impl}, nil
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
// W60 creation 补缺（empty 族 + FullLike）。Empty 不初始化（zero 值初始化
// 复用 Zeros 的零值 make 语义——Go make 本即零值，torch empty 未定义值）。
// ---------------------------------------------------------------------------

// Empty returns an uninitialized tensor of the given sizes（Go make 的零值
// 初始化是 torch empty 的合法实现：torch 只保证 shape/dtype，值未定义）.
func Empty[T DType](sizes ...int) (*Tensor[T], error) {
	return Zeros[T](sizes...)
}

// EmptyLike returns an uninitialized tensor with t's sizes（aten::empty_like）.
func EmptyLike[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return Zeros[T](t.impl.sizes...)
}

// EmptyLike is the method form of EmptyLike.
func (t *Tensor[T]) EmptyLike() (*Tensor[T], error) { return EmptyLike(t) }

// FullLike returns a tensor with t's sizes filled with value（aten::full_like；
// torch 探针 full_like(t, 7) 值钉）.
func FullLike[T DType](t *Tensor[T], value T) (*Tensor[T], error) {
	return Full(value, t.impl.sizes...)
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
	impl := &tensorImpl[T]{data: make([]T, product(sizes))}
	if err := impl.setSizesAndStrides(sizes, strides); err != nil {
		return nil, err
	}
	return &Tensor[T]{impl: impl}, nil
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
	impl := &tensorImpl[T]{data: make([]T, need)}
	if err := impl.setSizesAndStrides(sizes, strides); err != nil {
		return nil, err
	}
	return &Tensor[T]{impl: impl}, nil
}
