package nn

import (
	"fmt"
	"iter"

	"github.com/aixfoundry/gotorch"
)

// Module is the base struct every gotorch module embeds (docs 04-nn.md).
// Python's __setattr__ interception becomes explicit registration; the three
// registries are name-sorted maps with insertion-ordered key slices so every
// traversal is deterministic. The dtype is a compile-time parameter: T
// selects the parameter/buffer tensor type (float32 and float64 models both
// work end to end). optim still assumes float32 parameters — float64 models
// support forward/backward but need manual optimizers until the optim batch.
type Module[T gotorch.DType] struct {
	params    map[string]*gotorch.Tensor[T]
	buffers   map[string]*gotorch.Tensor[T]
	children  map[string]*Module[T]
	paramKeys []string // insertion order for deterministic iteration
	bufKeys   []string
	childKeys []string
	Training  bool
}

// RegisterParameter adds a trainable parameter under name; duplicates error.
func (m *Module[T]) RegisterParameter(name string, p *gotorch.Tensor[T]) error {
	if _, dup := m.params[name]; dup {
		return fmt.Errorf("nn: parameter %q already registered", name)
	}
	if m.params == nil {
		m.params = map[string]*gotorch.Tensor[T]{}
	}
	m.params[name] = p
	m.paramKeys = append(m.paramKeys, name)
	return nil
}

// RegisterBuffer adds a non-trainable state tensor (BatchNorm running stats);
// duplicates error.
func (m *Module[T]) RegisterBuffer(name string, b *gotorch.Tensor[T]) error {
	if _, dup := m.buffers[name]; dup {
		return fmt.Errorf("nn: buffer %q already registered", name)
	}
	if m.buffers == nil {
		m.buffers = map[string]*gotorch.Tensor[T]{}
	}
	m.buffers[name] = b
	m.bufKeys = append(m.bufKeys, name)
	return nil
}

// RegisterModule adds a child under name; duplicates error.
func (m *Module[T]) RegisterModule(name string, child *Module[T]) error {
	if _, dup := m.children[name]; dup {
		return fmt.Errorf("nn: child module %q already registered", name)
	}
	if m.children == nil {
		m.children = map[string]*Module[T]{}
	}
	m.children[name] = child
	m.childKeys = append(m.childKeys, name)
	return nil
}

// Parameters walks trainable parameters recursively in prefix order with
// dotted names ("fc1.weight"), matching named_parameters.
func (m *Module[T]) Parameters() iter.Seq2[string, *gotorch.Tensor[T]] {
	return func(yield func(string, *gotorch.Tensor[T]) bool) {
		m.walkParams("", yield)
	}
}

// walkParams is the recursive prefix walk; each child gets prefix+"key.".
func (m *Module[T]) walkParams(prefix string, yield func(string, *gotorch.Tensor[T]) bool) bool {
	for _, k := range m.paramKeys {
		if !yield(prefix+k, m.params[k]) {
			return false
		}
	}
	for _, k := range m.childKeys {
		if !m.children[k].walkParams(prefix+k+".", yield) {
			return false
		}
	}
	return true
}

// Buffers walks registered buffers recursively in prefix order.
func (m *Module[T]) Buffers() iter.Seq2[string, *gotorch.Tensor[T]] {
	return func(yield func(string, *gotorch.Tensor[T]) bool) {
		m.walkBuffers("", yield)
	}
}

// walkBuffers mirrors walkParams over the buffer registry.
func (m *Module[T]) walkBuffers(prefix string, yield func(string, *gotorch.Tensor[T]) bool) bool {
	for _, k := range m.bufKeys {
		if !yield(prefix+k, m.buffers[k]) {
			return false
		}
	}
	for _, k := range m.childKeys {
		if !m.children[k].walkBuffers(prefix+k+".", yield) {
			return false
		}
	}
	return true
}

// Modules walks every registered module (self first, then children in
// insertion order) with dotted names; matches named_modules prefix order.
func (m *Module[T]) Modules() iter.Seq2[string, *Module[T]] {
	return func(yield func(string, *Module[T]) bool) {
		m.walkModules("", yield)
	}
}

// walkModules yields self under prefix then recurses; children are reached
// with prefix+k (self-yield names the child), grandchildren with prefix+k+"."
// so nested names read "0.0" like named_modules.
func (m *Module[T]) walkModules(prefix string, yield func(string, *Module[T]) bool) bool {
	if !yield(prefix, m) {
		return false
	}
	for _, k := range m.childKeys {
		next := k
		if prefix != "" {
			next = prefix + "." + k
		}
		if !m.children[k].walkModules(next, yield) {
			return false
		}
	}
	return true
}

// Module returns the embedded base (Sequential registration helper).
func (m *Module[T]) modulePtr() *Module[T] { return m }

// Train recurses the training flag over all modules (Python train(mode)).
func (m *Module[T]) Train(mode bool) {
	m.Training = mode
	for _, k := range m.childKeys {
		m.children[k].Train(mode)
	}
}

// ZeroGrad sets every parameter's accumulated gradient to none (recursive).
func (m *Module[T]) ZeroGrad() {
	for _, k := range m.paramKeys {
		m.params[k].ZeroGrad()
	}
	for _, k := range m.childKeys {
		m.children[k].ZeroGrad()
	}
}
