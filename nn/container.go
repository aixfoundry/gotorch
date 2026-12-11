package nn

import (
	"errors"
	"fmt"
	"iter"
	"maps"
	"slices"
	"strconv"

	"github.com/aixfoundry/gotorch"
)

// Container modules transcribed from torch/nn/modules/container.py: ModuleList,
// ModuleDict, ParameterList and ParameterDict. Children/parameters register
// into the embedded Module registries (children under "0","1",… for lists) so
// Parameters/Modules traversal and Sequential composition behave like the
// Python side.

// moduleOf asserts the container stage contract (embeds Module) shared by
// ModuleList/ModuleDict/Sequential.
func moduleOf[T gotorch.DType](m Forwarder[T], what string) (*Module[T], error) {
	ptr, ok := m.(interface{ modulePtr() *Module[T] })
	if !ok {
		return nil, fmt.Errorf("nn: %s does not embed Module", what)
	}
	return ptr.modulePtr(), nil
}

// modulePtrOf returns the embedded Module carrying a stage's hooks, or nil
// when the stage does not embed Module (then Call forwards untouched).
func modulePtrOf[T gotorch.DType](m Forwarder[T]) *Module[T] {
	ptr, ok := m.(interface{ modulePtr() *Module[T] })
	if !ok {
		return nil
	}
	return ptr.modulePtr()
}

// ModuleList indexes child modules under registry keys "0","1",…
// (container.py ModuleList). Python's forward raises NotImplementedError;
// here Forward pipes x through the children in index order so the list itself
// composes inside Sequential.
type ModuleList[T gotorch.DType] struct {
	Module[T]
	stages []Forwarder[T]
}

// NewModuleList builds the list, appending each module in order.
func NewModuleList[T gotorch.DType](modules ...Forwarder[T]) (*ModuleList[T], error) {
	l := &ModuleList[T]{}
	for _, m := range modules {
		if err := l.Append(m); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// Append adds a module at the end under key strconv.Itoa(len).
func (l *ModuleList[T]) Append(m Forwarder[T]) error {
	if _, err := moduleOf(m, "ModuleList stage"); err != nil {
		return err
	}
	l.stages = append(l.stages, m)
	l.reregister()
	return nil
}

// Insert inserts a module at index (negative wraps, out-of-range clamps —
// Python list.insert semantics) and renumbers the later keys.
func (l *ModuleList[T]) Insert(index int, m Forwarder[T]) error {
	if _, err := moduleOf(m, "ModuleList stage"); err != nil {
		return err
	}
	if index < 0 {
		index += len(l.stages)
	}
	index = min(max(index, 0), len(l.stages))
	l.stages = slices.Insert(l.stages, index, m)
	l.reregister()
	return nil
}

// Iter walks the children in index order (Python __iter__).
func (l *ModuleList[T]) Iter() iter.Seq[*Module[T]] {
	return func(yield func(*Module[T]) bool) {
		for _, m := range l.stages {
			// append/insert already verified the embed
			ptr, _ := moduleOf(m, "ModuleList stage")
			if !yield(ptr) {
				return
			}
		}
	}
}

// Len is the child count (Python __len__).
func (l *ModuleList[T]) Len() int { return len(l.stages) }

// Forward pipes x through the children in index order (hops through Call so
// stage hooks fire).
func (l *ModuleList[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	for i, m := range l.stages {
		var err error
		if x, err = Call(m, x); err != nil {
			return nil, fmt.Errorf("nn: ModuleList stage %d: %w", i, err)
		}
	}
	return x, nil
}

// reregister rebuilds the child registry under "0".."n-1": mutation
// renumbers keys and RegisterModule rejects duplicates, so the registry is
// wiped and replayed after every append/insert.
func (l *ModuleList[T]) reregister() {
	l.children = make(map[string]*Module[T], len(l.stages))
	l.childKeys = l.childKeys[:0]
	for i, m := range l.stages {
		k := strconv.Itoa(i)
		// append/insert already verified the embed
		l.children[k], _ = moduleOf(m, "ModuleList stage")
		l.childKeys = append(l.childKeys, k)
	}
}

// ModuleDict stores children by name (container.py ModuleDict). Traversal
// follows insertion order; NewModuleDict registers the given map in sorted
// key order because Go maps are unordered.
type ModuleDict[T gotorch.DType] struct {
	Module[T]
	mods map[string]Forwarder[T]
	keys []string // insertion order
}

// NewModuleDict builds the dict; nil/empty yields an empty container.
func NewModuleDict[T gotorch.DType](modules map[string]Forwarder[T]) (*ModuleDict[T], error) {
	d := &ModuleDict[T]{mods: map[string]Forwarder[T]{}}
	for _, name := range slices.Sorted(maps.Keys(modules)) {
		if err := d.Put(name, modules[name]); err != nil {
			return nil, err
		}
	}
	return d, nil
}

// Put registers a module under name (duplicate names error, like Python's
// duplicate-key Module.__setattr__ guard).
func (d *ModuleDict[T]) Put(name string, m Forwarder[T]) error {
	ptr, err := moduleOf(m, "ModuleDict value")
	if err != nil {
		return err
	}
	if err := d.Module.RegisterModule(name, ptr); err != nil {
		return err
	}
	d.mods[name] = m
	d.keys = append(d.keys, name)
	return nil
}

// Get returns the child registered under name.
func (d *ModuleDict[T]) Get(name string) (*Module[T], bool) {
	m, ok := d.mods[name]
	if !ok {
		return nil, false
	}
	return m.(interface{ modulePtr() *Module[T] }).modulePtr(), true
}

// Keys lists the names in insertion order.
func (d *ModuleDict[T]) Keys() []string { return d.keys }

// Forward pipes x through the children in insertion order (hops through Call
// so stage hooks fire).
func (d *ModuleDict[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	for _, k := range d.keys {
		var err error
		if x, err = Call(d.mods[k], x); err != nil {
			return nil, fmt.Errorf("nn: ModuleDict stage %q: %w", k, err)
		}
	}
	return x, nil
}

// ParameterList holds parameters under registry keys "0","1",… in the
// embedded Module's parameter namespace (container.py ParameterList), so a
// parent's Parameters() yields "plist.0", "plist.1", ….
type ParameterList[T gotorch.DType] struct {
	Module[T]
	ps []*gotorch.Tensor[T]
}

// NewParameterList builds an empty parameter list.
func NewParameterList[T gotorch.DType]() *ParameterList[T] { return &ParameterList[T]{} }

// Append adds a parameter at the end under key strconv.Itoa(len).
func (l *ParameterList[T]) Append(p *gotorch.Tensor[T]) error {
	l.ps = append(l.ps, p)
	l.reregister()
	return nil
}

// Insert inserts at index (negative wraps, out-of-range clamps) and
// renumbers the later keys.
func (l *ParameterList[T]) Insert(index int, p *gotorch.Tensor[T]) error {
	if index < 0 {
		index += len(l.ps)
	}
	index = min(max(index, 0), len(l.ps))
	l.ps = slices.Insert(l.ps, index, p)
	l.reregister()
	return nil
}

// Iter walks the parameters in index order.
func (l *ParameterList[T]) Iter() iter.Seq[*gotorch.Tensor[T]] {
	return slices.Values(l.ps)
}

// Len is the parameter count (Python __len__).
func (l *ParameterList[T]) Len() int { return len(l.ps) }

// Forward mirrors Python's NotImplementedError: parameter containers hold no
// input→output mapping.
func (l *ParameterList[T]) Forward(*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return nil, errors.New("nn: ParameterList has no forward (parameter container)")
}

// reregister rebuilds the parameter registry under "0".."n-1" after a
// renumbering mutation.
func (l *ParameterList[T]) reregister() {
	l.params = make(map[string]*gotorch.Tensor[T], len(l.ps))
	l.paramKeys = l.paramKeys[:0]
	for i, p := range l.ps {
		k := strconv.Itoa(i)
		l.params[k] = p
		l.paramKeys = append(l.paramKeys, k)
	}
}

// ParameterDict holds parameters by name in the embedded Module's parameter
// namespace (container.py ParameterDict); traversal follows insertion order.
type ParameterDict[T gotorch.DType] struct {
	Module[T]
}

// NewParameterDict builds an empty parameter dict.
func NewParameterDict[T gotorch.DType]() *ParameterDict[T] { return &ParameterDict[T]{} }

// Put registers a parameter under name (duplicates error).
func (d *ParameterDict[T]) Put(name string, p *gotorch.Tensor[T]) error {
	return d.Module.RegisterParameter(name, p)
}

// Get returns the parameter registered under name.
func (d *ParameterDict[T]) Get(name string) (*gotorch.Tensor[T], bool) {
	p, ok := d.params[name]
	return p, ok
}

// Keys lists the names in insertion order.
func (d *ParameterDict[T]) Keys() []string { return d.paramKeys }

// Forward mirrors Python's NotImplementedError (see ParameterList).
func (d *ParameterDict[T]) Forward(*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return nil, errors.New("nn: ParameterDict has no forward (parameter container)")
}
