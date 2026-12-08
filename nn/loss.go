package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Loss functions transcribed from torch/nn/functional.py. Reduction selects
// mean (default), sum or none.
type Reduction int

const (
	// ReduceMean averages element losses (torch "mean").
	ReduceMean Reduction = iota
	// ReduceSum adds element losses (torch "sum").
	ReduceSum
	// ReduceNone returns the element-wise loss tensor (torch "none").
	ReduceNone
)

func reduceErr(r Reduction) string {
	switch r {
	case ReduceMean:
		return "mean"
	case ReduceSum:
		return "sum"
	default:
		return "none"
	}
}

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

// MSELoss computes mean/sum/none of (input - target)².
func MSELoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	diff, err := input.Sub(target)
	if err != nil {
		return nil, err
	}
	sq, err := diff.Mul(diff)
	if err != nil {
		return nil, err
	}
	return applyReduction(sq, reduction)
}

// L1Loss computes mean/sum/none of |input - target|.
func L1Loss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	diff, err := input.Sub(target)
	if err != nil {
		return nil, err
	}
	abs, err := diff.Abs()
	if err != nil {
		return nil, err
	}
	return applyReduction(abs, reduction)
}

// BCEWithLogitsLoss computes −[y·log σ(x) + (1−y)·log σ(1−x)] on logits, the
// numerically stable fused form (functional.binary_cross_entropy_with_logits).
// One Custom node: forward saves x, backward = (σ(x) − y)/numel.
func BCEWithLogitsLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: bce shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.BCEWithLogitsLoss", []*gotorch.Tensor[T]{input, target},
		func() (*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				// −log σ(x) with y: log(1+e^x) − y·x, the overflow-safe branch
				x := toF64(xd[i])
				out[i] = fromF64[T](max(x, 0) - x*toF64(yd[i]) + math.Log1p(math.Exp(-math.Abs(x))))
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, out *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			// d elem/dx = σ(x) − y; chain with the reduction seed.
			gd := g.Data()
			xd, yd := input.Data(), target.Data()
			seed := 1.0
			switch reduction {
			case ReduceSum:
				seed = toF64(gd[0])
			case ReduceMean:
				seed = toF64(gd[0]) / float64(n)
			}
			gx := make([]T, n)
			gy := make([]T, n)
			for i := range gx {
				s := 1 / (1 + math.Exp(-toF64(xd[i])))
				gx[i] = fromF64[T](seed * (s - toF64(yd[i])))
				// d/dy = −log σ(x) = x − log(1+e^x); rarely used, kept exact
				gy[i] = fromF64[T](0) // target gradients are not needed (indices/labels)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			if err != nil {
				return nil, err
			}
			gyt, err := gotorch.New(gy, input.Shape()...)
			return []*gotorch.Tensor[T]{gxt, gyt}, err
		})
}

// applyReductionT reduces a freshly built element-loss buffer.
func applyReductionT[T gotorch.DType](elements []T, shape []int, r Reduction) (*gotorch.Tensor[T], error) {
	t, err := gotorch.New(elements, shape...)
	if err != nil {
		return nil, err
	}
	return applyReduction(t, r)
}

// CrossEntropyLoss = log_softmax + nll on [N,C] logits with []int64 class
// indices (functional.cross_entropy). One fused Custom node: forward computes
// log_softmax stably, backward scatters (softmax(x) − onehot(y))/N.
func CrossEntropyLoss[T gotorch.DType](input *gotorch.Tensor[T], target []int64, reduction Reduction) (*gotorch.Tensor[T], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: cross entropy expects [N,C] logits, got %v", shape)
	}
	n, c := shape[0], shape[1]
	if len(target) != n {
		return nil, fmt.Errorf("nn: cross entropy %d targets for batch %d", len(target), n)
	}
	for i, y := range target {
		if y < 0 || int(y) >= c {
			return nil, fmt.Errorf("nn: target[%d]=%d outside [0,%d)", i, y, c)
		}
	}
	return gotorch.Custom("nn.CrossEntropyLoss", []*gotorch.Tensor[T]{input},
		func() (*gotorch.Tensor[T], error) {
			xd := input.Data()
			out := make([]T, n)
			for i := range n {
				base := i * c
				mx := toF64(xd[base])
				for j := 1; j < c; j++ {
					mx = max(mx, toF64(xd[base+j]))
				}
				var sum float64
				for j := range c {
					sum += math.Exp(toF64(xd[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				out[i] = fromF64[T](logZ - toF64(xd[base+int(target[i])]))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd := input.Data()
			seed := 1.0
			if reduction == ReduceMean {
				seed = toF64(g.Data()[0]) / float64(n)
			} else if reduction == ReduceSum {
				seed = toF64(g.Data()[0])
			}
			gx := make([]T, n*c)
			for i := range n {
				base := i * c
				mx := toF64(xd[base])
				for j := 1; j < c; j++ {
					mx = max(mx, toF64(xd[base+j]))
				}
				var sum float64
				for j := range c {
					sum += math.Exp(toF64(xd[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				for j := range c {
					sm := math.Exp(toF64(xd[base+j]) - logZ)
					g := seed * sm
					if j == int(target[i]) {
						g -= seed
					}
					gx[base+j] = fromF64[T](g)
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			return []*gotorch.Tensor[T]{gxt}, err
		})
}

// sameShape compares two shapes.
func sameShape[T gotorch.DType](a, b *gotorch.Tensor[T]) bool {
	as, bs := a.Shape(), b.Shape()
	if len(as) != len(bs) {
		return false
	}
	for i := range as {
		if as[i] != bs[i] {
			return false
		}
	}
	return true
}
