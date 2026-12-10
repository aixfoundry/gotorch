package nn

import "github.com/aixfoundry/gotorch"

// RNNBase 是 torch nn.RNNBase 的导出薄基座：RNN/LSTM/GRU 共享的构造选项
// 字段（num_layers / batch_first / bidirectional / dropout）。nn 包内部由
// rnnCommon（rnn.go）嵌入承载；设计裁量：Forward 不在基座分发——torch 的
// RNNBase 同样只定义选项骨架，三个序列模块的 forward 签名互不兼容（RNN/
// GRU 为 (x, h0)，LSTM 为 (x, h0, c0)），强行统一需要 any 装箱接口，故
// Forward 由具体子类承载，基座只暴露字段与公共访问器。
type RNNBase[T gotorch.DType] struct {
	NumLayers     int
	BatchFirst    bool
	Bidirectional bool
	Dropout       float64
}

// NumDirections reports 2 for bidirectional stacks, 1 otherwise
// (rnn.py:167-209 direction count).
func (b *RNNBase[T]) NumDirections() int {
	if b.Bidirectional {
		return 2
	}
	return 1
}
