package nn

// SyncBatchNorm（torch/nn/modules/batchnorm.py SyncBatchNorm）：探针实测
// （torch 2.12.1 CPU，单进程非 DDP）train/eval 输出与 BatchNorm2d 逐位一致
// （4D 与 5D 输入皆然——5D 同样 fold 到 batch_norm 核），DDP 的跨进程均值/
// 方差同步在单进程下退化为本地统计。实现为 BatchNorm3d 别名薄壳；多进程
// 同步不适用（本仓无 DDP），doc 注明。

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// SyncBatchNorm is BatchNorm3d's alias shell: single-process forward is
// bit-identical to BatchNorm (probed torch 2.12.1, train + eval, 4D/5D);
// the DDP cross-process statistics sync is a no-op here (no distributed
// runtime in this repo).
type SyncBatchNorm[T gotorch.DType] struct {
	BatchNorm3d[T]
}

// NewSyncBatchNorm builds the single-process SyncBatchNorm (defaults
// momentum 0.1, eps 1e-5).
func NewSyncBatchNorm[T gotorch.DType](numFeatures int, momentum, eps float64) (*SyncBatchNorm[T], error) {
	b3, err := NewBatchNorm3d[T](numFeatures, momentum, eps)
	if err != nil {
		return nil, err
	}
	return &SyncBatchNorm[T]{BatchNorm3d: *b3}, nil
}

// Forward mirrors BatchNorm3d: 4D input folds to the 3-D batch norm path
// (probe equivalence), 5D passes through.
func (b *SyncBatchNorm[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	switch len(x.Shape()) {
	case 4:
		s := x.Shape()
		x5, err := x.Reshape(s[0], s[1], 1, s[2], s[3])
		if err != nil {
			return nil, err
		}
		out, err := b.BatchNorm3d.Forward(x5)
		if err != nil {
			return nil, err
		}
		return out.Reshape(s...)
	case 5:
		return b.BatchNorm3d.Forward(x)
	default:
		return nil, fmt.Errorf("nn: syncbatchnorm expects [N,C,H,W] or [N,C,D,H,W], got %v", x.Shape())
	}
}
