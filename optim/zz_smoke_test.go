package optim

import (
	"fmt"
	"testing"

	"github.com/aixfoundry/gotorch"
)

func TestSmokeProbe(t *testing.T) {
	show := func(name string, s interface{ Step() }, get func() float64, n int) {
		vals := []float64{get()}
		for range n {
			s.Step()
			vals = append(vals, get())
		}
		fmt.Printf("%s: %v\n", name, vals)
	}
	p := func() *gotorch.Tensor[float32] { return mustTensor([]float32{1}, []int{1}) }

	o := NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	show("constantlr", NewConstantLR(o, 0.5, 4), func() float64 { return o.groups[0].LR }, 6)

	o = NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	show("linearlr", NewLinearLR(o, 0.1, 1.0, 4), func() float64 { return o.groups[0].LR }, 6)

	o = NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	show("multiplicative", NewMultiplicativeLR(o, func(int) float64 { return 0.9 }), func() float64 { return o.groups[0].LR }, 6)

	o = NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	show("polynomial", NewPolynomialLR(o, 2, 4, 0), func() float64 { return o.groups[0].LR }, 7)

	o = NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	show("coswarm", NewCosineAnnealingWarmRestarts(o, 3, 2), func() float64 { return o.groups[0].LR }, 11)

	o = NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	show("cycliclr", NewCyclicLR(o, 0.05, 0.1, 3, 3, "triangular", 1), func() float64 { return o.groups[0].LR }, 10)

	o = NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	show("onecycle", NewOneCycleLR(o, 0.2, 8, 0.5, 10, 100), func() float64 { return o.groups[0].LR }, 8)

	// sequential
	o = NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	s1 := NewConstantLR(o, 0.5, 3)
	s2 := NewLinearLR(o, 0.1, 1.0, 4)
	show("sequential", NewSequentialLR(o, []*LRScheduler[float32]{s1, s2}, []int{3}), func() float64 { return o.groups[0].LR }, 9)

	// chained
	o = NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	a := NewExponentialLRSGD(o, 0.9)
	b := NewMultiStepLR(o, []int{4}, 0.1)
	show("chained", NewChainedScheduler([]*LRScheduler[float32]{a, b}), func() float64 { return o.groups[0].LR }, 7)

	// plateau
	o = NewSGD([]*gotorch.Tensor[float32]{p()}, WithLR(0.1))
	rp := NewReduceLROnPlateau(o, "min", 0.1, 2, 1e-4, 1)
	for _, m := range []float64{1.0, 0.9, 0.95, 0.95, 0.94, 0.94, 0.5, 0.5, 0.49} {
		rp.Step(m)
		fmt.Printf("plateau m=%v lr=%v\n", m, o.groups[0].LR)
	}
}
