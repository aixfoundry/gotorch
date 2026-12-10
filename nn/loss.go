package nn

import (
	"fmt"
	"slices"

	"github.com/aixfoundry/gotorch"
)

// Loss functions. The computation kernels live in the root package (loss.go,
// torch F 实现本体下沉处); these wrappers delegate to them — torch 的架构
// (F.xxx 是实现本体, nn 模块包装 F)。Reduction/常量沿用本包定义（int 同值,
// 委托处显式转换）。

// Reduction selects mean (default), sum or none.
type Reduction int

const (
	// ReduceMean averages element losses (torch "mean").
	ReduceMean Reduction = iota
	// ReduceSum adds element losses (torch "sum").
	ReduceSum
	// ReduceNone returns the element-wise loss tensor (torch "none").
	ReduceNone
)

// applyReduction folds element losses per the reduction.
func applyReduction[T gotorch.DType](elements *gotorch.Tensor[T], r Reduction) (*gotorch.Tensor[T], error) {
	switch r {
	case ReduceNone:
		return elements, nil
	case ReduceSum:
		return elements.Sum()
	default:
		return elements.Mean()
	}
}

// applyReductionT reduces a freshly built element-loss buffer.
func applyReductionT[T gotorch.DType](elements []T, shape []int, r Reduction) (*gotorch.Tensor[T], error) {
	t, err := gotorch.New(elements, shape...)
	if err != nil {
		return nil, err
	}
	return applyReduction(t, r)
}

// MSELoss computes mean/sum/none of (input − target)²；委托 root MseLoss
// (F.mse_loss 实现本体)。
func MSELoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.MseLoss(input, target, gotorch.Reduction(reduction))
}

// L1Loss computes mean/sum/none of |input − target|；委托 root L1Loss。
func L1Loss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.L1Loss(input, target, gotorch.Reduction(reduction))
}

// BCEWithLogitsLoss computes the numerically stable fused BCE on logits；
// 委托 root BceWithLogitsLoss。
func BCEWithLogitsLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.BceWithLogitsLoss(input, target, gotorch.Reduction(reduction))
}

// CrossEntropyLoss = log_softmax + nll on [N,C] logits with []int64 class
// indices；委托 root CrossEntropyLoss（含 log_softmax 组合语义，探针钉值）。
func CrossEntropyLoss[T gotorch.DType](input *gotorch.Tensor[T], target []int64, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.CrossEntropyLoss(input, target, gotorch.Reduction(reduction))
}

// SmoothL1Loss: quadratic below beta, |d| − beta/2 above；委托 root
// SmoothL1Loss。
func SmoothL1Loss[T gotorch.DType](input, target *gotorch.Tensor[T], beta float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.SmoothL1Loss(input, target, beta, gotorch.Reduction(reduction))
}

// HuberLoss: quadratic below delta, delta(|d| − delta/2) above；委托 root
// HuberLoss。
func HuberLoss[T gotorch.DType](input, target *gotorch.Tensor[T], delta float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.HuberLoss(input, target, delta, gotorch.Reduction(reduction))
}

// BCELoss on probabilities；委托 root BceLoss。
func BCELoss[T gotorch.DType](input, target, weight *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.BceLoss(input, target, weight, gotorch.Reduction(reduction))
}

// KLDivLoss: xlogy(t,t) − t·input on log-prob inputs；委托 root KLDiv
// (reduction 沿 torch 字符串形态)。
func KLDivLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction string) (*gotorch.Tensor[T], error) {
	return gotorch.KLDiv(input, target, reduction)
}

// PoissonNLLLoss: exp(input) − t·input (log_input) or input − t·log(input+eps)
// plus the Stirling term for full；委托 root PoissonNllLoss。
func PoissonNLLLoss[T gotorch.DType](input, target *gotorch.Tensor[T], logInput, full bool, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.PoissonNllLoss(input, target, logInput, full, gotorch.Reduction(reduction))
}

// GaussianNLLLoss: 0.5·(log var + (input−target)²/var)；委托 root
// GaussianNllLoss。
func GaussianNLLLoss[T gotorch.DType](input, target, varT *gotorch.Tensor[T], full bool, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.GaussianNllLoss(input, target, varT, full, gotorch.Reduction(reduction))
}

// MarginRankingLoss: max(0, margin − target·(input1 − input2))；委托 root
// MarginRankingLoss。
func MarginRankingLoss[T gotorch.DType](input1, input2, target *gotorch.Tensor[T], margin float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.MarginRankingLoss(input1, input2, target, margin, gotorch.Reduction(reduction))
}

// HingeEmbeddingLoss: target==1 → input, target==−1 → max(0, margin−input)；
// 委托 root HingeEmbeddingLoss。
func HingeEmbeddingLoss[T gotorch.DType](input, target *gotorch.Tensor[T], margin float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.HingeEmbeddingLoss(input, target, margin, gotorch.Reduction(reduction))
}

// SoftMarginLoss: log(1 + exp(−target·input))；委托 root SoftMarginLoss。
func SoftMarginLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.SoftMarginLoss(input, target, gotorch.Reduction(reduction))
}

// MultiMarginLoss: Σ_{j≠y} max(0, margin − x[y]^p + x[j]^p)·w[y] / C；委托
// root MultiMarginLoss。
func MultiMarginLoss[T gotorch.DType](input *gotorch.Tensor[T], target []int64, p int, margin float64, weight *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.MultiMarginLoss(input, target, p, margin, weight, gotorch.Reduction(reduction))
}

// MultiLabelSoftMarginLoss: −Σ_c [t·logsigmoid(x) + (1−t)·logsigmoid(−x)] / C；
// 委托 root MultiLabelSoftMarginLoss。
func MultiLabelSoftMarginLoss[T gotorch.DType](input, target, weight *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.MultiLabelSoftMarginLoss(input, target, weight, gotorch.Reduction(reduction))
}

// CosineEmbeddingLoss: target=1 → 1 − cos, target=−1 → max(0, cos − margin)；
// 委托 root CosineEmbeddingLoss。
func CosineEmbeddingLoss[T gotorch.DType](input1, input2, target *gotorch.Tensor[T], margin float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.CosineEmbeddingLoss(input1, input2, target, margin, gotorch.Reduction(reduction))
}

// TripletMarginLoss: max(0, margin + d(a,p) − min(d(a,n), d(p,n) if swap))；
// 委托 root TripletMarginLoss。
func TripletMarginLoss[T gotorch.DType](anchor, positive, negative *gotorch.Tensor[T], margin, p float64, swap bool, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.TripletMarginLoss(anchor, positive, negative, margin, p, swap, gotorch.Reduction(reduction))
}

// TripletMarginWithDistanceLoss: triplet hinge with a caller-supplied
// distance fn；委托 root TripletMarginWithDistanceLoss。
func TripletMarginWithDistanceLoss[T gotorch.DType](anchor, positive, negative *gotorch.Tensor[T], distanceFn func(a, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error), margin float64, swap bool, reduction Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.TripletMarginWithDistanceLoss(anchor, positive, negative, distanceFn, margin, swap, gotorch.Reduction(reduction))
}

// NLLLoss: negative log likelihood on [N,C] log-probs with class indices
// (functional.nll_loss, functional.py:3126). mean divides by the non-ignored
// targets (weights included); ignoreIndex targets contribute nothing.
func NLLLoss[T gotorch.DType](input *gotorch.Tensor[T], target []int64, weight *gotorch.Tensor[T], ignoreIndex int64, reduction Reduction) (*gotorch.Tensor[T], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: nll expects [N,C] log-probs, got %v", shape)
	}
	n, c := shape[0], shape[1]
	if len(target) != n {
		return nil, fmt.Errorf("nn: nll %d targets for batch %d", len(target), n)
	}
	for i, y := range target {
		if y != ignoreIndex && (y < 0 || int(y) >= c) {
			return nil, fmt.Errorf("nn: target[%d]=%d outside [0,%d)", i, y, c)
		}
	}
	return gotorch.Custom("nn.NLLLoss", []*gotorch.Tensor[T]{input},
		func() (*gotorch.Tensor[T], error) {
			xd := input.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]T, n)
			var wsum float64
			for i := range n {
				y := target[i]
				if y == ignoreIndex {
					var zero T
					out[i] = zero
					continue
				}
				v := -toF64(xd[i*c+int(y)])
				if wd != nil {
					v *= toF64(wd[y])
					wsum += toF64(wd[y])
				}
				out[i] = fromF64[T](v)
			}
			var sum float64
			var cnt int
			for i := range n {
				if target[i] == ignoreIndex {
					continue
				}
				sum += toF64(out[i])
				cnt++
			}
			// mean denominator: weighted → Σw, else the kept-target count
			switch reduction {
			case ReduceNone:
				return gotorch.New(out, n)
			case ReduceMean:
				den := float64(cnt)
				if wd != nil {
					den = wsum
				}
				if den == 0 {
					return gotorch.New([]T{zeroT[T]()}, 1)
				}
				return gotorch.New([]T{fromF64[T](sum / den)}, 1)
			default:
				return gotorch.New([]T{fromF64[T](sum)}, 1)
			}
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			var wsum float64
			if wd != nil {
				for i := range n {
					if target[i] != ignoreIndex {
						wsum += toF64(wd[target[i]])
					}
				}
			}
			// ReduceNone routes element grads row-wise; mean/sum share the
			// scalar seed. Build gx in one pass for all reductions.
			var scale float64
			switch reduction {
			case ReduceMean:
				if wd != nil {
					scale = 1 / wsum
				} else {
					kept := 0
					for i := range n {
						if target[i] != ignoreIndex {
							kept++
						}
					}
					if kept == 0 {
						scale = 0
					} else {
						scale = 1 / float64(kept)
					}
				}
			case ReduceSum:
				scale = 1
			}
			gx := make([]T, n*c)
			for i := range n {
				y := target[i]
				if y == ignoreIndex {
					continue
				}
				var s float64
				if reduction == ReduceNone {
					s = toF64(g.Data()[i])
					if wd != nil {
						s *= toF64(wd[y])
					}
				} else {
					s = scale * toF64(g.Data()[0])
					if wd != nil {
						s *= toF64(wd[y])
					}
				}
				gx[i*c+int(y)] = fromF64[T](-s)
			}
			gxt, err := gotorch.New(gx, shape...)
			return []*gotorch.Tensor[T]{gxt}, err
		})
}

// MultiLabelMarginLoss: Σ over target labels y and non-target classes j of
// max(0, 1 − x[y] + x[j]) / C; targets −1 end each row's label list
// (functional.multilabel_margin_loss, functional.py:4058; TH kernel where the
// hinge is 1 − x[y] + x[j], verified numerically).
func MultiLabelMarginLoss[T gotorch.DType](input *gotorch.Tensor[T], target [][]int64, reduction Reduction) (*gotorch.Tensor[T], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: multilabel margin expects [N,C], got %v", shape)
	}
	n, c := shape[0], shape[1]
	if len(target) != n {
		return nil, fmt.Errorf("nn: multilabel margin %d rows for batch %d", len(target), n)
	}
	labels := make([][]int64, n)
	for i, row := range target {
		if len(row) > c {
			return nil, fmt.Errorf("nn: multilabel margin row %d has %d labels for %d classes", i, len(row), c)
		}
		for _, y := range row {
			if y != -1 && (y < 0 || int(y) >= c) {
				return nil, fmt.Errorf("nn: target[%d] label %d outside [0,%d)", i, y, c)
			}
		}
		seen := map[int64]bool{}
		for _, y := range row {
			if y == -1 {
				break // labels after −1 are padding
			}
			seen[y] = true
		}
		list := make([]int64, 0, len(seen))
		for y := range seen {
			list = append(list, y)
		}
		labels[i] = list
	}
	return gotorch.Custom("nn.MultiLabelMarginLoss", []*gotorch.Tensor[T]{input},
		func() (*gotorch.Tensor[T], error) {
			xd := input.Data()
			out := make([]T, n)
			for i := range n {
				var sum float64
				for _, y := range labels[i] {
					for j := range c {
						if contains64(labels[i], int64(j)) {
							continue
						}
						if z := 1 - toF64(xd[i*c+int(y)]) + toF64(xd[i*c+j]); z > 0 {
							sum += z
						}
					}
				}
				out[i] = fromF64[T](sum / float64(c))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd := input.Data()
			var seed []float64
			if reduction == ReduceNone {
				gd := g.Data()
				seed = make([]float64, n)
				for i := range n {
					seed[i] = toF64(gd[i])
				}
			} else {
				s := toF64(g.Data()[0])
				seed = make([]float64, n)
				for i := range n {
					seed[i] = s
				}
			}
			gx := make([]T, n*c)
			for i := range n {
				for _, y := range labels[i] {
					for j := range c {
						if contains64(labels[i], int64(j)) {
							continue
						}
						if 1-toF64(xd[i*c+int(y)])+toF64(xd[i*c+j]) <= 0 {
							continue
						}
						s := seed[i] / float64(c)
						gx[i*c+int(y)] = tAdd(gx[i*c+int(y)], fromF64[T](-s))
						gx[i*c+j] = tAdd(gx[i*c+j], fromF64[T](s))
					}
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			return []*gotorch.Tensor[T]{gxt}, err
		})
}

// contains64 reports membership in a small label list (linear scan; rows
// hold at most C labels).
func contains64(list []int64, v int64) bool {
	return slices.Contains(list, v)
}

// NLLLoss2d is torch.nn.NLLLoss2d (loss.py:263, deprecated alias of
// NLLLoss for spatial inputs): a module shell over the shared NLLLoss
// kernel. Unlike the plain [N,C] path it flattens rank-3/4 inputs
// ([N,C,D1] / [N,C,D1,D2]) with spatial targets ([N,D1] / [N,D1,D2]) to
// rows×classes, runs NLLLoss verbatim (weight/ignoreIndex/reduction all
// honored) and reshapes the none-reduction output back to the target shape.
// Probes pin torch 2.12.1: [1,3,1,4] log-probs mean = 1.499253, weighted
// mean = 2.134500; rank-2 input raises "only batches of spatial targets
// supported" (a spatial-target shell rejects the flat form).
type NLLLoss2d[T gotorch.DType] struct {
	Module[T]
	weight      *gotorch.Tensor[T]
	ignoreIndex int64
	reduction   Reduction
}

// NewNLLLoss2d builds the module (loss.py NLLLoss2d.__init__).
func NewNLLLoss2d[T gotorch.DType](weight *gotorch.Tensor[T], ignoreIndex int64, reduction Reduction) (*NLLLoss2d[T], error) {
	return &NLLLoss2d[T]{weight: weight, ignoreIndex: ignoreIndex, reduction: reduction}, nil
}

// Forward computes the spatial NLL: rank-3/4 input with matching spatial
// targets; rank-2 input is rejected (torch's nll_loss_nd spatial-target
// contract, probed on 2.12.1).
func (m *NLLLoss2d[T]) Forward(input *gotorch.Tensor[T], target []int64) (*gotorch.Tensor[T], error) {
	shape := input.Shape()
	if len(shape) != 3 && len(shape) != 4 {
		return nil, fmt.Errorf("nn: nll_loss2d expects 3-D/4-D spatial input, got %v", shape)
	}
	n, c := shape[0], shape[1]
	sz := 1
	for _, s := range shape[2:] {
		sz *= s
	}
	if len(target) != n*sz {
		return nil, fmt.Errorf("nn: nll_loss2d %d targets for spatial size %d", len(target), n*sz)
	}
	rows := n * sz
	// channels-last flatten: [N,C,S…] → [N,S…,C] → [rows,C] matches torch's
	// input[b,c,s] ↔ target[b,s] pairing (permute + view, both graph-aware).
	pc := len(shape) + 1
	dims := make([]int, 0, pc)
	for i := 2; i < len(shape); i++ {
		dims = append(dims, i)
	}
	dims = append(dims, 0, 1)
	pv, err := input.Permute(dims...)
	if err != nil {
		return nil, err
	}
	in, err := pv.Contiguous().View(rows, c)
	if err != nil {
		return nil, err
	}
	out, err := NLLLoss(in, target, m.weight, m.ignoreIndex, m.reduction)
	if err != nil {
		return nil, err
	}
	if m.reduction == ReduceNone {
		return out.View(append([]int{n}, shape[2:]...)...)
	}
	return out, nil
}
