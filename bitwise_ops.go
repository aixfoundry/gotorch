package gotorch

import "fmt"

// BitwiseAnd returns a&b elementwise with broadcasting for int64 and bool
// (aten::bitwise_and.Tensor). Non-differentiable: never recorded.
func BitwiseAnd[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return bitwiseOp(a, b, andBits[T])
}

// BitwiseAnd is the method form of BitwiseAnd.
func (a *Tensor[T]) BitwiseAnd(b *Tensor[T]) (*Tensor[T], error) { return BitwiseAnd(a, b) }

// BitwiseOr returns a|b elementwise with broadcasting for int64 and bool
// (aten::bitwise_or.Tensor). Non-differentiable: never recorded.
func BitwiseOr[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return bitwiseOp(a, b, orBits[T])
}

// BitwiseOr is the method form of BitwiseOr.
func (a *Tensor[T]) BitwiseOr(b *Tensor[T]) (*Tensor[T], error) { return BitwiseOr(a, b) }

// BitwiseXor returns a^b elementwise with broadcasting for int64 and bool
// (aten::bitwise_xor.Tensor). Non-differentiable: never recorded.
func BitwiseXor[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return bitwiseOp(a, b, xorBits[T])
}

// BitwiseXor is the method form of BitwiseXor.
func (a *Tensor[T]) BitwiseXor(b *Tensor[T]) (*Tensor[T], error) { return BitwiseXor(a, b) }

// bitwiseOp broadcasts a and b and applies a bitwise kernel; floats error
// (torch rejects them the same way).
func bitwiseOp[T DType](a, b *Tensor[T], f func(T, T) T) (*Tensor[T], error) {
	switch any(zeroTyped[T]()).(type) {
	case float32, float64:
		return nil, fmt.Errorf("%w: bitwise ops not supported for float", ErrShapeMismatch)
	}
	return binaryOp(nil, a, b, f)
}

// andBits/orBits/xorBits dispatch on the concrete dtype (floats rejected
// before the kernel runs).
func andBits[T DType](a, b T) T {
	switch x := any(a).(type) {
	case int64:
		return any(x & any(b).(int64)).(T)
	case bool:
		return any(x && any(b).(bool)).(T)
	default:
		return zeroTyped[T]()
	}
}

func orBits[T DType](a, b T) T {
	switch x := any(a).(type) {
	case int64:
		return any(x | any(b).(int64)).(T)
	case bool:
		return any(x || any(b).(bool)).(T)
	default:
		return zeroTyped[T]()
	}
}

func xorBits[T DType](a, b T) T {
	switch x := any(a).(type) {
	case int64:
		return any(x ^ any(b).(int64)).(T)
	case bool:
		return any(x != any(b).(bool)).(T)
	default:
		return zeroTyped[T]()
	}
}

// Bincount counts occurrences of each value in the 1-D non-negative int64
// tensor, returning length max(max(x)+1, minlength) (aten::bincount).
// Non-differentiable: never recorded.
func Bincount(x *Tensor[int64], minlength int) (*Tensor[int64], error) {
	if len(x.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: bincount expects 1-D input, got %v", ErrShapeMismatch, x.impl.sizes)
	}
	if minlength < 0 {
		return nil, fmt.Errorf("%w: bincount minlength %d", ErrShapeMismatch, minlength)
	}
	hist := map[int64]int{}
	maxV := int64(-1)
	for v := range x.iterSeq() {
		if v < 0 {
			return nil, fmt.Errorf("%w: bincount negative value %d", ErrDimInvalid, v)
		}
		hist[v]++
		if v > maxV {
			maxV = v
		}
	}
	n := int64(minlength)
	if maxV+1 > n {
		n = maxV + 1
	}
	data := make([]int64, n)
	for v, c := range hist {
		data[v] = int64(c)
	}
	return tensorFrom(data, []int{int(n)})
}

// OneHot encodes each int64 class label as a one-hot vector of numClasses
// (aten::one_hot); labels must be in [0, numClasses). Non-differentiable.
func OneHot(x *Tensor[int64], numClasses int) (*Tensor[int64], error) {
	if numClasses <= 0 {
		return nil, fmt.Errorf("%w: one_hot numClasses %d", ErrShapeMismatch, numClasses)
	}
	data := make([]int64, x.impl.numel*numClasses)
	i := 0
	for v := range x.iterSeq() {
		if v < 0 || int(v) >= numClasses {
			return nil, fmt.Errorf("%w: one_hot label %d out of range [0,%d)", ErrDimInvalid, v, numClasses)
		}
		data[i*numClasses+int(v)] = 1
		i++
	}
	sizes := append(append([]int(nil), x.impl.sizes...), numClasses)
	return tensorFrom(data, sizes)
}
