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
