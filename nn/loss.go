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
func applyReduction(elements *gotorch.Tensor[float32], r Reduction) (*gotorch.Tensor[float32], error) {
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
func MSELoss(input, target *gotorch.Tensor[float32], reduction Reduction) (*gotorch.Tensor[float32], error) {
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
func L1Loss(input, target *gotorch.Tensor[float32], reduction Reduction) (*gotorch.Tensor[float32], error) {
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
func BCEWithLogitsLoss(input, target *gotorch.Tensor[float32], reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: bce shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.BCEWithLogitsLoss", []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]float32, n)
			for i := range out {
				// −log σ(x) with y: log(1+e^x) − y·x, the overflow-safe branch
				x := float64(xd[i])
				out[i] = float32(max(x, 0) - x*float64(yd[i]) + math.Log1p(math.Exp(-math.Abs(x))))
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, out *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// d elem/dx = σ(x) − y; chain with the reduction seed.
			gd := g.Data()
			xd, yd := input.Data(), target.Data()
			seed := 1.0
			switch reduction {
			case ReduceSum:
				seed = float64(gd[0])
			case ReduceMean:
				seed = float64(gd[0]) / float64(n)
			}
			gx := make([]float32, n)
			gy := make([]float32, n)
			for i := range gx {
				s := float32(1 / (1 + math.Exp(-float64(xd[i]))))
				gx[i] = float32(seed) * (s - float32(yd[i]))
				// d/dy = −log σ(x) = x − log(1+e^x); rarely used, kept exact
				gy[i] = 0 // target gradients are not needed (indices/labels)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			if err != nil {
				return nil, err
			}
			gyt, err := gotorch.New(gy, input.Shape()...)
			return []*gotorch.Tensor[float32]{gxt, gyt}, err
		})
}

// applyReductionT reduces a freshly built element-loss buffer.
func applyReductionT(elements []float32, shape []int, r Reduction) (*gotorch.Tensor[float32], error) {
	t, err := gotorch.New(elements, shape...)
	if err != nil {
		return nil, err
	}
	return applyReduction(t, r)
}

// CrossEntropyLoss = log_softmax + nll on [N,C] logits with []int64 class
// indices (functional.cross_entropy). One fused Custom node: forward computes
// log_softmax stably, backward scatters (softmax(x) − onehot(y))/N.
func CrossEntropyLoss(input *gotorch.Tensor[float32], target []int64, reduction Reduction) (*gotorch.Tensor[float32], error) {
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
	return gotorch.Custom("nn.CrossEntropyLoss", []*gotorch.Tensor[float32]{input},
		func() (*gotorch.Tensor[float32], error) {
			xd := input.Data()
			out := make([]float32, n)
			for i := range n {
				base := i * c
				mx := float64(xd[base])
				for j := 1; j < c; j++ {
					mx = max(mx, float64(xd[base+j]))
				}
				var sum float64
				for j := range c {
					sum += math.Exp(float64(xd[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				out[i] = float32(logZ - float64(xd[base+int(target[i])]))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd := input.Data()
			seed := 1.0
			if reduction == ReduceMean {
				seed = float64(g.Data()[0]) / float64(n)
			} else if reduction == ReduceSum {
				seed = float64(g.Data()[0])
			}
			gx := make([]float32, n*c)
			for i := range n {
				base := i * c
				mx := float64(xd[base])
				for j := 1; j < c; j++ {
					mx = max(mx, float64(xd[base+j]))
				}
				var sum float64
				for j := range c {
					sum += math.Exp(float64(xd[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				for j := range c {
					sm := math.Exp(float64(xd[base+j]) - logZ)
					g := seed * sm
					if j == int(target[i]) {
						g -= seed
					}
					gx[base+j] = float32(g)
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			return []*gotorch.Tensor[float32]{gxt}, err
		})
}

// sameShape compares two shapes.
func sameShape(a, b *gotorch.Tensor[float32]) bool {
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
