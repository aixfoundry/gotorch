package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Forwarder is the module forward contract used by Sequential stages
// (the generic successor of FloatForwarder).
type Forwarder[T gotorch.DType] interface {
	Forward(*gotorch.Tensor[T]) (*gotorch.Tensor[T], error)
}

// Sequential chains child modules under keys "0","1","2",… and forwards
// through them in order (torch/nn/modules/container.py Sequential). Stages
// are stored both as children (for Parameters/Train recursion) and as the
// concrete forwarders.
type Sequential[T gotorch.DType] struct {
	Module[T]
	stages []Forwarder[T]
}

// NewSequential registers the children under "0","1",… and returns the
// container. Each stage must implement Forward.
func NewSequential[T gotorch.DType](stages ...Forwarder[T]) (*Sequential[T], error) {
	s := &Sequential[T]{stages: stages}
	for i, m := range stages {
		child, ok := m.(interface{ modulePtr() *Module[T] })
		if !ok {
			return nil, fmt.Errorf("nn: Sequential stage %d does not embed Module", i)
		}
		if err := s.Module.RegisterModule(fmt.Sprint(i), child.modulePtr()); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// Forward pipes x through the stages in order (each hop through Call so
// stage hooks fire, depth-first like torch Module.__call__).
func (s *Sequential[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	for i, m := range s.stages {
		var err error
		x, err = Call(m, x)
		if err != nil {
			return nil, fmt.Errorf("nn: Sequential stage %d: %w", i, err)
		}
	}
	return x, nil
}
