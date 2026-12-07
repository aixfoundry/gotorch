package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// FloatForwarder is the module forward contract used by Sequential stages.
type FloatForwarder interface {
	Forward(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
}

// Sequential chains child modules under keys "0","1","2",… and forwards
// through them in order (torch/nn/modules/container.py Sequential). Stages
// are stored both as children (for Parameters/Train recursion) and as the
// concrete forwarders.
type Sequential struct {
	Module
	stages []FloatForwarder
}

// NewSequential registers the children under "0","1",… and returns the
// container. Each stage must implement Forward.
func NewSequential(stages ...FloatForwarder) (*Sequential, error) {
	s := &Sequential{stages: stages}
	for i, m := range stages {
		child, ok := m.(interface{ modulePtr() *Module })
		if !ok {
			return nil, fmt.Errorf("nn: Sequential stage %d does not embed Module", i)
		}
		if err := s.Module.RegisterModule(fmt.Sprint(i), child.modulePtr()); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// Forward pipes x through the stages in order.
func (s *Sequential) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	for i, m := range s.stages {
		var err error
		x, err = m.Forward(x)
		if err != nil {
			return nil, fmt.Errorf("nn: Sequential stage %d: %w", i, err)
		}
	}
	return x, nil
}
