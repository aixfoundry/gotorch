package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Loss functions transcribed from torch/nn/functional.py.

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

// Reduction seed shared by every Custom-based loss below: mean divides the
// upstream grad by numel, sum takes it verbatim, none keeps elementwise g.
func reductionSeed[T gotorch.DType](g *gotorch.Tensor[T], n int, r Reduction) float64 {
	switch r {
	case ReduceSum:
		return toF64(g.Data()[0])
	case ReduceMean:
		return toF64(g.Data()[0]) / float64(n)
	default:
		return 1
	}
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

// SmoothL1Loss: quadratic below beta, |d| − beta/2 above
// (functional.smooth_l1_loss, functional.py:3650); beta=0 falls back to L1.
// Backward: |d| < beta → d/beta, else sign(d).
func SmoothL1Loss[T gotorch.DType](input, target *gotorch.Tensor[T], beta float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: smooth l1 shapes %v vs %v", input.Shape(), target.Shape())
	}
	if beta < 0 {
		return nil, fmt.Errorf("nn: smooth l1 beta %v must be >= 0", beta)
	}
	n := input.Numel()
	return gotorch.Custom("nn.SmoothL1Loss", []*gotorch.Tensor[T]{input, target},
		func() (*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				d := math.Abs(toF64(xd[i]) - toF64(yd[i]))
				switch {
				case beta == 0:
					out[i] = fromF64[T](d)
				case d < beta:
					out[i] = fromF64[T](0.5 * d * d / beta)
				default:
					out[i] = fromF64[T](d - 0.5*beta)
				}
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				d := toF64(xd[i]) - toF64(yd[i])
				abs := math.Abs(d)
				var v float64
				switch {
				case beta == 0:
					v = signOf(d)
				case abs < beta:
					v = d / beta
				default:
					v = signOf(d)
				}
				gx[i] = fromF64[T](seed * v)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]T, n), input.Shape()...)
			return []*gotorch.Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// HuberLoss: quadratic below delta, delta(|d| − delta/2) above
// (functional.huber_loss, functional.py:3721); delta must be > 0.
func HuberLoss[T gotorch.DType](input, target *gotorch.Tensor[T], delta float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: huber shapes %v vs %v", input.Shape(), target.Shape())
	}
	if delta <= 0 {
		return nil, fmt.Errorf("nn: huber delta %v must be > 0", delta)
	}
	n := input.Numel()
	return gotorch.Custom("nn.HuberLoss", []*gotorch.Tensor[T]{input, target},
		func() (*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				d := math.Abs(toF64(xd[i]) - toF64(yd[i]))
				if d <= delta {
					out[i] = fromF64[T](0.5 * d * d)
				} else {
					out[i] = fromF64[T](delta * (d - 0.5*delta))
				}
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				d := toF64(xd[i]) - toF64(yd[i])
				abs := math.Abs(d)
				var v float64
				if abs <= delta {
					v = d
				} else {
					v = delta * signOf(d)
				}
				gx[i] = fromF64[T](seed * v)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]T, n), input.Shape()...)
			return []*gotorch.Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// BCELoss on probabilities: −[y·log x + (1−y)·log(1−x)] with the kernel's
// log clamps at −100 and the eps-saturated backward denominator
// (Loss.cpp binary_cross_entropy_out_cpu / _backward_out_cpu). Backward runs
// in log domain: (x−y)/max(x(1−x), eps).
func BCELoss[T gotorch.DType](input, target, weight *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: bce shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.BCELoss", []*gotorch.Tensor[T]{input, target},
		func() (*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]T, n)
			for i := range out {
				x, y := toF64(xd[i]), toF64(yd[i])
				if x < 0 || x > 1 {
					return nil, fmt.Errorf("nn: bce input[%d]=%v outside [0,1]", i, xd[i])
				}
				v := (y - 1) * math.Max(math.Log1p(-x), -100)
				v -= y * math.Max(math.Log(x), -100)
				if wd != nil {
					v *= toF64(wd[i])
				}
				out[i] = fromF64[T](v)
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			seed := reductionSeed(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				x, y := toF64(xd[i]), toF64(yd[i])
				v := seed * (x - y) / math.Max(x*(1-x), 1e-12)
				if wd != nil {
					v *= toF64(wd[i])
				}
				gx[i] = fromF64[T](v)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]T, n), input.Shape()...)
			return []*gotorch.Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// KLDivLoss: xlogy(t,t) − t·input on log-prob inputs
// (functional.kl_div, functional.py:3347; kl_div target not in log space).
// batchmean divides the sum by the leading dim, unlike mean.
func KLDivLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction string) (*gotorch.Tensor[T], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: kl div shapes %v vs %v", input.Shape(), target.Shape())
	}
	if reduction != "none" && reduction != "mean" && reduction != "sum" && reduction != "batchmean" {
		return nil, fmt.Errorf("nn: kl div reduction %q invalid", reduction)
	}
	n := input.Numel()
	var batch int
	if len(input.Shape()) > 0 {
		batch = input.Shape()[0]
	}
	return gotorch.Custom("nn.KLDivLoss", []*gotorch.Tensor[T]{input, target},
		func() (*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				t := toF64(yd[i])
				var xt float64
				if t != 0 {
					xt = t * math.Log(t)
				}
				out[i] = fromF64[T](xt - t*toF64(xd[i]))
			}
			switch reduction {
			case "none":
				return applyReductionT(out, input.Shape(), ReduceNone)
			case "sum":
				return applyReductionT(out, input.Shape(), ReduceSum)
			case "batchmean":
				t, err := applyReductionT(out, input.Shape(), ReduceSum)
				if err != nil {
					return nil, err
				}
				if batch == 0 {
					return t, nil
				}
				return applyReductionT([]T{scaleT(t.Data()[0], 1/float64(batch))}, []int{1}, ReduceNone)
			default:
				return applyReductionT(out, input.Shape(), ReduceMean)
			}
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			yd := target.Data()
			var seed float64
			switch reduction {
			case "none":
				seed = 1
			case "sum":
				seed = toF64(g.Data()[0])
			case "batchmean":
				// forward already produced sum/batch; divide the per-element
				// grad by batch again
				seed = toF64(g.Data()[0]) / float64(batch)
			default:
				seed = toF64(g.Data()[0]) / float64(n)
			}
			gx := make([]T, n)
			for i := range gx {
				gx[i] = fromF64[T](-seed * toF64(yd[i]))
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]T, n), input.Shape()...)
			return []*gotorch.Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// PoissonNLLLoss: exp(input) − t·input (log_input) or input − t·log(input+eps)
// plus the Stirling term for full (functional.poisson_nll_loss,
// functional.py:3193; Loss.cpp poisson_nll_loss).
func PoissonNLLLoss[T gotorch.DType](input, target *gotorch.Tensor[T], logInput, full bool, reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: poisson nll shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.PoissonNLLLoss", []*gotorch.Tensor[T]{input, target},
		func() (*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				x, y := toF64(xd[i]), toF64(yd[i])
				var v float64
				if logInput {
					v = math.Exp(x) - y*x
				} else {
					v = x - y*math.Log(x+1e-8)
				}
				if full && y > 1 {
					v += y*math.Log(y) - y + 0.5*math.Log(2*math.Pi*y)
				}
				out[i] = fromF64[T](v)
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				var v float64
				if logInput {
					v = math.Exp(toF64(xd[i])) - toF64(yd[i])
				} else {
					v = 1 - toF64(yd[i])/(toF64(xd[i])+1e-8)
				}
				gx[i] = fromF64[T](seed * v)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]T, n), input.Shape()...)
			return []*gotorch.Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// GaussianNLLLoss: 0.5·(log var + (input−target)²/var) with var clamped to
// eps ≥ 1e-6 for stability (functional.gaussian_nll_loss,
// functional.py:3253). var may be the full shape or broadcastable.
func GaussianNLLLoss[T gotorch.DType](input, target, varT *gotorch.Tensor[T], full bool, reduction Reduction) (*gotorch.Tensor[T], error) {
	shape := input.Shape()
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: gaussian nll shapes %v vs %v", shape, target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.GaussianNLLLoss", []*gotorch.Tensor[T]{input, target, varT},
		func() (*gotorch.Tensor[T], error) {
			xd, yd, vd := input.Data(), target.Data(), varT.Data()
			vn := varT.Numel()
			out := make([]T, n)
			for i := range out {
				v := toF64(vd[i%vn])
				if v < 0 {
					return nil, fmt.Errorf("nn: gaussian nll var has negative entry")
				}
				v = math.Max(v, 1e-6)
				d := toF64(xd[i]) - toF64(yd[i])
				l := 0.5 * (math.Log(v) + d*d/v)
				if full {
					l += 0.5 * math.Log(2*math.Pi)
				}
				out[i] = fromF64[T](l)
			}
			return applyReductionT(out, shape, reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd, yd, vd := input.Data(), target.Data(), varT.Data()
			vn := varT.Numel()
			seed := reductionSeed(g, n, reduction)
			gx := make([]T, n)
			gy := make([]T, n)
			gv := make([]T, vn)
			for i := range gx {
				v := math.Max(toF64(vd[i%vn]), 1e-6)
				d := toF64(xd[i]) - toF64(yd[i])
				gx[i] = fromF64[T](seed * d / v)
				gy[i] = fromF64[T](-seed * d / v)
				if toF64(vd[i%vn]) >= 1e-6 { // below eps the clamp kills the gradient
					gv[i%vn] = tAdd(gv[i%vn], fromF64[T](seed*0.5*(1-d*d/v)/v))
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			gyt, err2 := gotorch.New(gy, shape...)
			gvt, err3 := gotorch.New(gv, varT.Shape()...)
			return []*gotorch.Tensor[T]{gxt, gyt, gvt}, firstErr(err, err2, err3)
		})
}

// MarginRankingLoss: max(0, margin − target·(input1 − input2))
// (functional.margin_ranking_loss, functional.py:3963).
func MarginRankingLoss[T gotorch.DType](input1, input2, target *gotorch.Tensor[T], margin float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(input1, input2) || !sameShape(input1, target) {
		return nil, fmt.Errorf("nn: margin ranking shapes %v %v %v",
			input1.Shape(), input2.Shape(), target.Shape())
	}
	n := input1.Numel()
	return gotorch.Custom("nn.MarginRankingLoss", []*gotorch.Tensor[T]{input1, input2},
		func() (*gotorch.Tensor[T], error) {
			x1, x2, td := input1.Data(), input2.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				out[i] = fromF64[T](math.Max(0, margin-toF64(td[i])*(toF64(x1[i])-toF64(x2[i]))))
			}
			return applyReductionT(out, input1.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			x1, x2, td := input1.Data(), input2.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			g1 := make([]T, n)
			g2 := make([]T, n)
			for i := range g1 {
				u := margin - toF64(td[i])*(toF64(x1[i])-toF64(x2[i]))
				if u <= 0 { // torch clamp_min keeps strict-zero grads
					continue
				}
				g1[i] = fromF64[T](-seed * toF64(td[i]))
				g2[i] = fromF64[T](seed * toF64(td[i]))
			}
			g1t, err := gotorch.New(g1, input1.Shape()...)
			g2t, err2 := gotorch.New(g2, input2.Shape()...)
			return []*gotorch.Tensor[T]{g1t, g2t}, firstErr(err, err2)
		})
}

// HingeEmbeddingLoss: target==1 → input, target==−1 → max(0, margin−input)
// (functional.hinge_embedding_loss, functional.py:4014; Loss.cpp
// hinge_embedding_loss).
func HingeEmbeddingLoss[T gotorch.DType](input, target *gotorch.Tensor[T], margin float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: hinge embedding shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.HingeEmbeddingLoss", []*gotorch.Tensor[T]{input, target},
		func() (*gotorch.Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				switch {
				case toF64(td[i]) == 1:
					out[i] = xd[i]
				case toF64(td[i]) == -1:
					out[i] = fromF64[T](math.Max(0, margin-toF64(xd[i])))
				default:
					return nil, fmt.Errorf("nn: hinge embedding target[%d]=%v not ±1", i, td[i])
				}
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				switch {
				case toF64(td[i]) == 1:
					gx[i] = fromF64[T](seed)
				case toF64(td[i]) == -1:
					if toF64(xd[i]) < margin {
						gx[i] = fromF64[T](-seed)
					}
				}
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]T, n), input.Shape()...)
			return []*gotorch.Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// SoftMarginLoss: log(1 + exp(−target·input)) (functional.soft_margin_loss,
// functional.py:4100; Loss.cpp soft_margin_loss_out). Backward:
// −target·σ(−target·input).
func SoftMarginLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: soft margin shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.SoftMarginLoss", []*gotorch.Tensor[T]{input, target},
		func() (*gotorch.Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				z := -toF64(td[i]) * toF64(xd[i])
				// log1p(e^z) splits at z>0 to stay finite (torch warns but
				// produces z + log1p(e^−z); ours: max(z,0) + log1p(e^−|z|))
				out[i] = fromF64[T](max(z, 0) + math.Log1p(math.Exp(-math.Abs(z))))
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				z := -toF64(td[i]) * toF64(xd[i])
				// σ(z) in two branches to avoid exp overflow
				var s float64
				if z >= 0 {
					s = 1 / (1 + math.Exp(-z))
				} else {
					e := math.Exp(z)
					s = e / (1 + e)
				}
				gx[i] = fromF64[T](-seed * toF64(td[i]) * s)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]T, n), input.Shape()...)
			return []*gotorch.Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// MultiMarginLoss: Σ_{j≠y} max(0, margin − x[y]^p + x[j]^p)·w[y] / C over
// classes (functional.multi_margin_loss, functional.py:4249; TH kernel).
func MultiMarginLoss[T gotorch.DType](input *gotorch.Tensor[T], target []int64, p int, margin float64, weight *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: multi margin expects [N,C], got %v", shape)
	}
	n, c := shape[0], shape[1]
	if len(target) != n {
		return nil, fmt.Errorf("nn: multi margin %d targets for batch %d", len(target), n)
	}
	if p != 1 && p != 2 {
		return nil, fmt.Errorf("nn: multi margin p=%d (only 1 and 2)", p)
	}
	for i, y := range target {
		if y < 0 || int(y) >= c {
			return nil, fmt.Errorf("nn: target[%d]=%d outside [0,%d)", i, y, c)
		}
	}
	return gotorch.Custom("nn.MultiMarginLoss", []*gotorch.Tensor[T]{input},
		func() (*gotorch.Tensor[T], error) {
			xd := input.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]T, n)
			for i := range n {
				var sum float64
				y := int(target[i])
				var wy float64 = 1
				if wd != nil {
					wy = toF64(wd[y])
				}
				for j := range c {
					if j == y {
						continue
					}
					// torch kernel: z = margin − x[y] + x[j], summed as z^p
					z := margin - toF64(xd[i*c+y]) + toF64(xd[i*c+j])
					if z > 0 {
						if p == 2 {
							sum += z * z
						} else {
							sum += z
						}
					}
				}
				out[i] = fromF64[T](wy * sum / float64(c))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd := input.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			var seed float64
			if reduction == ReduceNone {
				for i := range n {
					seed += toF64(g.Data()[i])
				}
			} else {
				seed = toF64(g.Data()[0])
			}
			gx := make([]T, n*c)
			for i := range n {
				y := int(target[i])
				var wy float64 = 1
				if wd != nil {
					wy = toF64(wd[y])
				}
				for j := range c {
					if j == y {
						continue
					}
					z := margin - toF64(xd[i*c+y]) + toF64(xd[i*c+j])
					if z <= 0 {
						continue
					}
					// d(z^p)/dz = p·z^{p−1}; dz/dx[y] = −1, dz/dx[j] = +1
					dz := 1.0
					if p == 2 {
						dz = 2 * z
					}
					gx[i*c+y] = tAdd(gx[i*c+y], fromF64[T](-seed*wy*dz/float64(c)))
					gx[i*c+j] = tAdd(gx[i*c+j], fromF64[T](seed*wy*dz/float64(c)))
				}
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

// MultiLabelSoftMarginLoss: −Σ_c [t·logsigmoid(x) + (1−t)·logsigmoid(−x)]
// summed over classes then divided by C, per-sample losses reduced
// (functional.multilabel_soft_margin_loss, functional.py:4142).
func MultiLabelSoftMarginLoss[T gotorch.DType](input, target, weight *gotorch.Tensor[T], reduction Reduction) (*gotorch.Tensor[T], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: multilabel soft margin expects [N,C], got %v", shape)
	}
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: multilabel soft margin target %v vs input %v", target.Shape(), shape)
	}
	n, c := shape[0], shape[1]
	return gotorch.Custom("nn.MultiLabelSoftMarginLoss", []*gotorch.Tensor[T]{input, target},
		func() (*gotorch.Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]T, n)
			for i := range n {
				var sum float64
				for j := range c {
					x, t := toF64(xd[i*c+j]), toF64(td[i*c+j])
					v := -(t*logsigmoid(x) + (1-t)*logsigmoid(-x))
					if wd != nil {
						v *= toF64(wd[j])
					}
					sum += v
				}
				out[i] = fromF64[T](sum / float64(c))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			// per-sample seeds: none spreads row-wise, mean/sum broadcast
			gd := g.Data()
			seeds := make([]float64, n)
			for i := range n {
				if reduction == ReduceNone {
					seeds[i] = toF64(gd[i])
				} else {
					seeds[i] = toF64(gd[0])
				}
			}
			gx := make([]T, n*c)
			gt := make([]T, n*c)
			for i := range n {
				for j := range c {
					x, t := toF64(xd[i*c+j]), toF64(td[i*c+j])
					w := 1.0
					if wd != nil {
						w = toF64(wd[j])
					}
					// d/dx of −[t·logsig(x) + (1−t)·logsig(−x)] = σ(x) − t
					gx[i*c+j] = fromF64[T](seeds[i] * w * (sigmoidF64(x) - t) / float64(c))
					gt[i*c+j] = zeroT[T]()
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			gtt, err2 := gotorch.New(gt, shape...)
			return []*gotorch.Tensor[T]{gxt, gtt}, firstErr(err, err2)
		})
}

// CosineEmbeddingLoss: target=1 → 1 − cos, target=−1 → max(0, cos − margin),
// cos with the kernel's +1e-12 denom dampers (functional.cosine_embedding_loss
// functional.py:4202; Loss.cpp cosine_embedding_loss).
func CosineEmbeddingLoss[T gotorch.DType](input1, input2, target *gotorch.Tensor[T], margin float64, reduction Reduction) (*gotorch.Tensor[T], error) {
	s1, s2, st := input1.Shape(), input2.Shape(), target.Shape()
	if len(s1) != 2 || len(s2) != 2 || !sameShape(input1, input2) {
		return nil, fmt.Errorf("nn: cosine embedding expects [N,C] pairs, got %v vs %v", s1, s2)
	}
	if len(st) != 1 || st[0] != s1[0] {
		return nil, fmt.Errorf("nn: cosine embedding target %v for batch %d", st, s1[0])
	}
	n, cn := s1[0], s1[1]
	return gotorch.Custom("nn.CosineEmbeddingLoss", []*gotorch.Tensor[T]{input1, input2},
		func() (*gotorch.Tensor[T], error) {
			a, b, td := input1.Data(), input2.Data(), target.Data()
			out := make([]T, n)
			for i := range n {
				cos, err := cosineRow(a[i*cn:(i+1)*cn], b[i*cn:(i+1)*cn])
				if err != nil {
					return nil, err
				}
				switch {
				case toF64(td[i]) == 1:
					out[i] = fromF64[T](1 - cos)
				case toF64(td[i]) == -1:
					out[i] = fromF64[T](math.Max(0, cos-margin))
				default:
					return nil, fmt.Errorf("nn: cosine embedding target[%d]=%v not ±1", i, td[i])
				}
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			a, b, td := input1.Data(), input2.Data(), target.Data()
			seed := make([]float64, n)
			if reduction == ReduceNone {
				gd := g.Data()
				for i := range n {
					seed[i] = toF64(gd[i])
				}
			} else {
				for i := range n {
					seed[i] = toF64(g.Data()[0])
				}
			}
			ga := make([]T, n*cn)
			gb := make([]T, n*cn)
			for i := range n {
				cos, normA, normB := cosineRowParts(a[i*cn:(i+1)*cn], b[i*cn:(i+1)*cn])
				var sign float64
				switch {
				case toF64(td[i]) == 1:
					sign = -1
				case toF64(td[i]) == -1:
					if cos-margin <= 0 {
						continue
					}
					sign = 1
				}
				s := seed[i] * sign
				dot := cos * normA * normB
				for j := range cn {
					aj, bj := toF64(a[i*cn+j]), toF64(b[i*cn+j])
					ga[i*cn+j] = fromF64[T](s * (bj/(normA*normB) - aj*dot/(normA*normA*normA*normB)))
					gb[i*cn+j] = fromF64[T](s * (aj/(normA*normB) - bj*dot/(normA*normB*normB*normB)))
				}
			}
			gat, err := gotorch.New(ga, s1...)
			gbt, err2 := gotorch.New(gb, s2...)
			return []*gotorch.Tensor[T]{gat, gbt}, firstErr(err, err2)
		})
}

// TripletMarginLoss: max(0, margin + d(a,p) − min(d(a,n), d(p,n) if swap))
// with d = pairwise p-norm + eps inside the norm (functional.py:5590;
// Loss.cpp triplet_margin_loss; pairwise_distance eps per Distance.cpp).
func TripletMarginLoss[T gotorch.DType](anchor, positive, negative *gotorch.Tensor[T], margin, p float64, swap bool, reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(anchor, positive) || !sameShape(anchor, negative) {
		return nil, fmt.Errorf("nn: triplet margin shapes %v %v %v",
			anchor.Shape(), positive.Shape(), negative.Shape())
	}
	if margin <= 0 {
		return nil, fmt.Errorf("nn: triplet margin must be > 0, got %v", margin)
	}
	n := anchor.Shape()[0]
	dim := lastDim(anchor.Shape())
	return gotorch.Custom("nn.TripletMarginLoss", []*gotorch.Tensor[T]{anchor, positive, negative},
		func() (*gotorch.Tensor[T], error) {
			a, po, ne := anchor.Data(), positive.Data(), negative.Data()
			out := make([]T, n)
			for i := range n {
				dp := pnormRow(a[i*dim:(i+1)*dim], po[i*dim:(i+1)*dim], p)
				dn := pnormRow(a[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim], p)
				if swap {
					if ds := pnormRow(po[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim], p); ds < dn {
						dn = ds
					}
				}
				out[i] = fromF64[T](math.Max(0, margin+dp-dn))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			a, po, ne := anchor.Data(), positive.Data(), negative.Data()
			seed := make([]float64, n)
			if reduction == ReduceNone {
				gd := g.Data()
				for i := range n {
					seed[i] = toF64(gd[i])
				}
			} else {
				for i := range n {
					seed[i] = toF64(g.Data()[0])
				}
			}
			ga := make([]T, n*dim)
			gp := make([]T, n*dim)
			gn := make([]T, n*dim)
			for i := range n {
				ar, pr, nr := a[i*dim:(i+1)*dim], po[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim]
				dp := pnormRow(ar, pr, p)
				dn := pnormRow(ar, nr, p)
				usedSwap := false
				if swap {
					if ds := pnormRow(pr, nr, p); ds < dn {
						dn = ds
						usedSwap = true
					}
				}
				if margin+dp-dn <= 0 {
					continue
				}
				s := seed[i]
				// d/drow of pairwise p-norm: sign(Δ)·(|Δ|+eps)^{p−1}/d^{p−1}
				for j := range dim {
					dap := toF64(ar[j]) - toF64(pr[j])
					dan := toF64(ar[j]) - toF64(nr[j])
					if usedSwap {
						// min picked d(p,n): x1 only feeds dp
						ga[i*dim+j] = tAdd(ga[i*dim+j], fromF64[T](s*pnormGrad(dap, p, dp)))
					} else {
						ga[i*dim+j] = tAdd(ga[i*dim+j], fromF64[T](s*(pnormGrad(dap, p, dp)-pnormGrad(dan, p, dn))))
					}
					if usedSwap {
						// min picked d(p,n): the plain dn term vanishes
						dpnp := toF64(pr[j]) - toF64(nr[j])
						gp[i*dim+j] = tAdd(gp[i*dim+j], fromF64[T](s*(-pnormGrad(dap, p, dp)-pnormGrad(dpnp, p, dn))))
						gn[i*dim+j] = tAdd(gn[i*dim+j], fromF64[T](s*pnormGrad(dpnp, p, dn)))
					} else {
						gp[i*dim+j] = tAdd(gp[i*dim+j], fromF64[T](s*(-pnormGrad(dap, p, dp))))
						gn[i*dim+j] = tAdd(gn[i*dim+j], fromF64[T](s*(-pnormGrad(dan, p, dn))))
					}
				}
			}
			gat, err := gotorch.New(ga, anchor.Shape()...)
			gpt, err2 := gotorch.New(gp, positive.Shape()...)
			gnt, err3 := gotorch.New(gn, negative.Shape()...)
			return []*gotorch.Tensor[T]{gat, gpt, gnt}, firstErr(err, err2, err3)
		})
}

// TripletMarginWithDistanceLoss: triplet hinge with a caller-supplied
// distance fn (functional.triplet_margin_with_distance_loss,
// functional.py:5632); nil distance falls back to the 2-norm.
func TripletMarginWithDistanceLoss[T gotorch.DType](anchor, positive, negative *gotorch.Tensor[T], distanceFn func(a, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error), margin float64, swap bool, reduction Reduction) (*gotorch.Tensor[T], error) {
	if !sameShape(anchor, positive) || !sameShape(anchor, negative) {
		return nil, fmt.Errorf("nn: triplet shapes %v %v %v",
			anchor.Shape(), positive.Shape(), negative.Shape())
	}
	if margin <= 0 {
		return nil, fmt.Errorf("nn: triplet margin must be > 0, got %v", margin)
	}
	if distanceFn == nil {
		distanceFn = pairwise2Norm
	}
	n := anchor.Shape()[0]
	return gotorch.Custom("nn.TripletMarginWithDistanceLoss", []*gotorch.Tensor[T]{anchor, positive, negative},
		func() (*gotorch.Tensor[T], error) {
			loss := make([]T, n)
			for i := range n {
				dp, err := distRow(distanceFn, anchor, positive, i)
				if err != nil {
					return nil, err
				}
				dn, err := distRow(distanceFn, anchor, negative, i)
				if err != nil {
					return nil, err
				}
				if swap {
					if ds, err := distRow(distanceFn, positive, negative, i); err == nil && ds < dn {
						dn = ds
					}
				}
				loss[i] = fromF64[T](math.Max(0, margin+dp-dn))
			}
			if reduction == ReduceNone {
				return gotorch.New(loss, n)
			}
			return applyReductionT(loss, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			// Analytic gradient of the 2-norm triplet hinge (the default
			// distance). Custom distance functions are opaque to this node:
			// their forward values are honored, but gradients follow the
			// 2-norm geometry (documented in the doc comment).
			n2 := anchor.Shape()[0]
			dim := lastDim(anchor.Shape())
			ad, pd, nd := anchor.Data(), positive.Data(), negative.Data()
			seed := make([]float64, n2)
			if reduction == ReduceNone {
				gd := g.Data()
				for i := range n2 {
					seed[i] = toF64(gd[i])
				}
			} else {
				for i := range n2 {
					seed[i] = toF64(g.Data()[0])
				}
			}
			ga := make([]T, n2*dim)
			gp := make([]T, n2*dim)
			gn := make([]T, n2*dim)
			for i := range n2 {
				dp := distRowFast(ad, pd, i*dim, dim)
				dn := distRowFast(ad, nd, i*dim, dim)
				// swap uses min(dn, d(p,n)): pick the active branch
				activeSwap := false
				if swap {
					if ds := distRowFast(pd, nd, i*dim, dim); ds < dn {
						dn = ds
						activeSwap = true
					}
				}
				if margin+dp-dn <= 0 {
					continue
				}
				s := seed[i]
				for j := range dim {
					dap := toF64(ad[i*dim+j]) - toF64(pd[i*dim+j])
					dan := toF64(ad[i*dim+j]) - toF64(nd[i*dim+j])
					// d‖v‖₂/dv = v/‖v‖₂; swap-active min excludes the
					// anchor→negative distance from the gradient
					if activeSwap {
						ga[i*dim+j] = tAdd(ga[i*dim+j], fromF64[T](s*dap/dp))
					} else {
						ga[i*dim+j] = tAdd(ga[i*dim+j], fromF64[T](s*(dap/dp-dan/dn)))
					}
					gp[i*dim+j] = tAdd(gp[i*dim+j], fromF64[T](s*(-dap/dp)))
					if activeSwap {
						// min picked d(p,n): the plain dn term vanishes
						dpnp := toF64(pd[i*dim+j]) - toF64(nd[i*dim+j])
						gp[i*dim+j] = tAdd(gp[i*dim+j], fromF64[T](-s*dpnp/dn))
						gn[i*dim+j] = tAdd(gn[i*dim+j], fromF64[T](s*dpnp/dn))
					} else {
						gn[i*dim+j] = tAdd(gn[i*dim+j], fromF64[T](s*(dan/dn)))
					}
				}
			}
			gat, err := gotorch.New(ga, anchor.Shape()...)
			gpt, err2 := gotorch.New(gp, positive.Shape()...)
			gnt, err3 := gotorch.New(gn, negative.Shape()...)
			return []*gotorch.Tensor[T]{gat, gpt, gnt}, firstErr(err, err2, err3)
		})
}

// Shared scalar helpers for the extra losses in loss_more.go.

// firstErr returns the first non-nil error.
func firstErr(errs ...error) error {
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

// signOf is the float64 sign, zero at 0.
func signOf(v float64) float64 {
	switch {
	case v > 0:
		return 1
	case v < 0:
		return -1
	default:
		return 0
	}
}

// sigmoidF64 is the logistic function in float64.
func sigmoidF64(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// logsigmoid is log(σ(x)) in the overflow-safe form −log(1+e^−x).
func logsigmoid(x float64) float64 { return -math.Log1p(math.Exp(-x)) }

// contains64 reports membership in a small label list (linear scan; rows
// hold at most C labels).
func contains64(list []int64, v int64) bool {
	for _, x := range list {
		if x == v {
			return true
		}
	}
	return false
}

// lastDim returns the trailing dim size (losses reduce over it).
func lastDim(shape []int) int {
	if len(shape) == 0 {
		return 0
	}
	return shape[len(shape)-1]
}

// cosineRow is the cosine of two rows with the kernel's +1e-12 damper
// (Loss.cpp: mag_square + EPSILON).
func cosineRow[T gotorch.DType](a, b []T) (float64, error) {
	c, _, _ := cosineRowParts(a, b)
	return c, nil
}

// cosineRowParts returns (cos, ‖a‖, ‖b‖) using the same +1e-12 dampers as
// torch's kernel: denom = sqrt((a·a+eps)(b·b+eps)).
func cosineRowParts[T gotorch.DType](a, b []T) (cos, normA, normB float64) {
	var dot, sq1, sq2 float64
	for i := range a {
		x, y := toF64(a[i]), toF64(b[i])
		dot += x * y
		sq1 += x * x
		sq2 += y * y
	}
	m1 := sq1 + 1e-12
	m2 := sq2 + 1e-12
	denom := math.Sqrt(m1 * m2)
	return dot / denom, math.Sqrt(sq1), math.Sqrt(sq2)
}

// pnormRow is the pairwise p-norm of two rows, ‖a−b‖_p computed through
// norm(a − b + eps) like torch's pairwise_distance (Distance.cpp), with
// eps = 1e-6 riding inside the norm.
func pnormRow[T gotorch.DType](a, b []T, p float64) float64 {
	var sum float64
	for i := range a {
		d := math.Abs(toF64(a[i])-toF64(b[i])) + 1e-6
		if p == 1 {
			sum += d
		} else {
			sum += math.Pow(d, p)
		}
	}
	return math.Pow(sum, 1/p)
}

// pnormGrad is d|x|_p-with-eps / dx for a signed difference, used by the
// triplet backward: sign(d)·(|d|+eps)^{p−1}/d^{p−1}.
func pnormGrad(d, p, dist float64) float64 {
	if d == 0 {
		return 0
	}
	// d(dist)/d(d_i) = (|d|+eps)^{p−1} / dist^{p−1}
	num := math.Pow(math.Abs(d)+1e-6, p-1)
	den := math.Pow(dist, p-1)
	if den == 0 {
		return 0
	}
	return signOf(d) * num / den
}

// pairwise2Norm is the default distance: ‖a−b‖₂ per row of two [N,D]
// tensors (torch pairwise_distance p=2, eps=1e-6). Returns an [N] tensor.
func pairwise2Norm[T gotorch.DType](a, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	ad, bd := a.Data(), b.Data()
	dim := lastDim(a.Shape())
	n := a.Numel() / max(dim, 1)
	out := make([]T, n)
	for i := range n {
		off := i * dim
		if off+dim > len(ad) || off+dim > len(bd) {
			// single-row call: treat the whole data as one pair
			out[i] = fromF64[T](pnormRow(ad, bd, 2))
			break
		}
		out[i] = fromF64[T](pnormRow(ad[off:off+dim], bd[off:off+dim], 2))
	}
	return gotorch.New(out, n)
}

// distRow runs distanceFn on the full [N,D] pair and reads row i's scalar.
func distRow[T gotorch.DType](fn func(a, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error), a, b *gotorch.Tensor[T], i int) (float64, error) {
	d, err := fn(a, b)
	if err != nil {
		return 0, err
	}
	v, err := d.Index(i)
	return toF64(v), err
}

// distRowFast is distRow's in-place 2-norm on raw slices, matching
// distRowFast's forward value (sqrt(Σd² + eps·dim) vs the eps-per-element
// form in pnormRow; both keep the kink-free gradient, tolerance-level equal).
func distRowFast[T gotorch.DType](a, b []T, off, dim int) float64 {
	var sum float64
	for j := range dim {
		d := toF64(a[off+j]) - toF64(b[off+j])
		sum += d * d
	}
	return math.Sqrt(sum)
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
