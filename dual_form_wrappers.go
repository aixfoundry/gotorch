package gotorch

// 方法侧缺口补齐：这些算子此前只有包级函数形态，按「算子双形态」约定补一行体
// 方法包装（对齐 FractionalMaxPool2d/MaxPool3d 等批次的惯例）。
// All/Any（bool 专属）与 Bincount/OneHot（int64 专属）按 W17 特例规则保持
// 仅函数形态：Go 方法无法约束元素类型，方法版会把误用从编译期推迟到运行期。

// NonZero is the method form of NonZero (aten::nonzero).
func (t *Tensor[T]) NonZero() (*Tensor[int64], error) { return NonZero(t) }

// AddTo is the method form of AddTo（dst 收报者，即 torch 的 out= 形态）.
func (t *Tensor[T]) AddTo(a, b *Tensor[T]) (*Tensor[T], error) {
	return AddTo(t, a, b)
}

// SubTo is the method form of SubTo.
func (t *Tensor[T]) SubTo(a, b *Tensor[T]) (*Tensor[T], error) {
	return SubTo(t, a, b)
}

// MulTo is the method form of MulTo.
func (t *Tensor[T]) MulTo(a, b *Tensor[T]) (*Tensor[T], error) {
	return MulTo(t, a, b)
}

// DivTo is the method form of DivTo.
func (t *Tensor[T]) DivTo(a, b *Tensor[T]) (*Tensor[T], error) {
	return DivTo(t, a, b)
}

// Cat is the method form of Cat (aten::cat).
func (t *Tensor[T]) Cat(others []*Tensor[T], dim int) (*Tensor[T], error) {
	return Cat(append([]*Tensor[T]{t}, others...), dim)
}

// Stack is the method form of Stack (aten::stack).
func (t *Tensor[T]) Stack(others []*Tensor[T], dim int) (*Tensor[T], error) {
	return Stack(append([]*Tensor[T]{t}, others...), dim)
}

// Einsum is the method form of Einsum (aten::einsum); the receiver is the
// first operand, so the equation is rewritten to drop its first label.
func (t *Tensor[T]) Einsum(equation string, operands ...*Tensor[T]) (*Tensor[T], error) {
	return Einsum(equation, append([]*Tensor[T]{t}, operands...))
}

// Meshgrid is the method form of Meshgrid; receiver is the first axis input.
func (t *Tensor[T]) Meshgrid(others []*Tensor[T], indexing ...string) ([]*Tensor[T], error) {
	return Meshgrid(append([]*Tensor[T]{t}, others...), indexing...)
}
