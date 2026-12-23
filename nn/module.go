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
	// syncSelf is the embedding block's concrete self (set by built-in
	// blocks at construction) so SwapParams can re-point plain fields.
	syncSelf any
	preHooks []*fwdPreHookEntry[T] // forward_pre_hook registrations, firing order
	fwdHooks []*fwdHookEntry[T]    // forward_hook registrations, firing order
	// wnRep is the nn-utils weight reparametrization installed by
	// WeightNorm/SpectralNorm (nn/utils.go); nil keeps the plain weight.
	wnRep *weightReparam[T]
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

// NamedParameter pairs one dotted parameter name with its tensor.
type NamedParameter[T gotorch.DType] struct {
	Name   string
	Tensor *gotorch.Tensor[T]
}

// Parameters collects the module's trainable parameters into a slice in
// Parameters() prefix order — the one-call form optim.New* constructors
// take. Collection rides the registration registry (every parameter enters
// via RegisterParameter at construction), so no reflection is involved.
func Parameters[T gotorch.DType](m *Module[T]) []*gotorch.Tensor[T] {
	var ps []*gotorch.Tensor[T]
	for _, p := range m.Parameters() {
		ps = append(ps, p)
	}
	return ps
}

// NamedParameters collects the parameters with their dotted names, same
// order as Parameters.
func NamedParameters[T gotorch.DType](m *Module[T]) []NamedParameter[T] {
	var ps []NamedParameter[T]
	for name, p := range m.Parameters() {
		ps = append(ps, NamedParameter[T]{Name: name, Tensor: p})
	}
	return ps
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

// --- 前向钩子族（torch nn.Module forward_pre_hook / forward_hook，torch 2.4
// 探针钉值见 module_hooks_test.go）---

// ForwardPreHook mirrors torch forward_pre_hook: it runs before Forward and a
// non-nil return replaces the input entering Forward (nil keeps it). Torch
// passes the input as a tuple; gotorch Forward is single-input, so the hook
// sees that one tensor.
type ForwardPreHook[T gotorch.DType] func(m *Module[T], input *gotorch.Tensor[T]) *gotorch.Tensor[T]

// ForwardHook mirrors torch forward_hook: it runs after Forward and a
// non-nil return replaces the output handed to the caller and parent
// containers (nil keeps it). Hooks chain: each one sees the previous hook's
// replacement as its output argument.
type ForwardHook[T gotorch.DType] func(m *Module[T], input, output *gotorch.Tensor[T]) *gotorch.Tensor[T]

// fwdPreHookEntry is one registered forward_pre_hook; gone retires it.
type fwdPreHookEntry[T gotorch.DType] struct {
	gone bool
	fn   ForwardPreHook[T]
}

// fwdHookEntry is one registered forward_hook; gone retires it.
type fwdHookEntry[T gotorch.DType] struct {
	gone bool
	fn   ForwardHook[T]
}

// ModuleHookHandle removes one module forward hook; Remove is idempotent
// (same contract as the tensor-level HookHandle, torch RemovableHandle).
type ModuleHookHandle struct {
	remove func()
}

// Remove unregisters the hook so it no longer fires on later Calls. Safe to
// call multiple times.
func (h *ModuleHookHandle) Remove() {
	if h != nil && h.remove != nil {
		h.remove()
		h.remove = nil
	}
}

// RegisterForwardPreHook attaches a pre-forward hook (torch
// register_forward_pre_hook). It fires on every Call before Forward, in
// registration order; a hook panic propagates out of Call (torch raises out
// of the forward). Backward (full_backward) hooks are not covered — tensor
// level RegisterHook already is.
func (m *Module[T]) RegisterForwardPreHook(hook ForwardPreHook[T]) *ModuleHookHandle {
	entry := &fwdPreHookEntry[T]{fn: hook}
	m.preHooks = append(m.preHooks, entry)
	return &ModuleHookHandle{remove: func() { entry.gone = true }}
}

// RegisterForwardHook attaches a post-forward hook (torch
// register_forward_hook). It fires on every Call after Forward, in
// registration order; the same contract as RegisterForwardPreHook applies.
func (m *Module[T]) RegisterForwardHook(hook ForwardHook[T]) *ModuleHookHandle {
	entry := &fwdHookEntry[T]{fn: hook}
	m.fwdHooks = append(m.fwdHooks, entry)
	return &ModuleHookHandle{remove: func() { entry.gone = true }}
}

// Call is the hook-instrumented call entry (torch nn.Module.__call__, the
// interception point direct Forward calls lack): pre hooks in registration
// order may replace the input → m.Forward → forward hooks in registration
// order may replace the output. Without registered hooks it is a bare
// m.Forward passthrough, so container hops over Call cost nothing extra and
// stay byte-identical to the old Forward chains. Modules that do not embed
// Module carry no hooks and forward untouched.
func Call[T gotorch.DType](m Forwarder[T], x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	mod := modulePtrOf(m)
	if mod == nil || (len(mod.preHooks) == 0 && len(mod.fwdHooks) == 0) {
		return m.Forward(x)
	}
	for _, e := range mod.preHooks {
		if e.gone {
			continue
		}
		if v := e.fn(mod, x); v != nil {
			x = v
		}
	}
	out, err := m.Forward(x)
	if err != nil {
		return nil, err
	}
	for _, e := range mod.fwdHooks {
		if e.gone {
			continue
		}
		if v := e.fn(mod, x, out); v != nil {
			out = v
		}
	}
	return out, nil
}

// paramSyncer lets a built-in block re-point its plain tensor fields when
// SwapParams replaces a registered parameter or buffer (Conv2d.weight etc —
// the fields are what Forward reads, the registry is bookkeeping).
type paramSyncer[T gotorch.DType] interface {
	syncParam(name string, t *gotorch.Tensor[T])
}

// SwapParams replaces registered parameters and buffers via f (dotted name,
// current tensor → new tensor; nil skips that entry), recursing into child
// modules. Built-in blocks keep their plain tensor fields in sync, so
// Forward picks the replacement up. GPU residency is the caller's business
// (gotorch/gpu.SwapParamsResident wraps this with device copies).
func (m *Module[T]) SwapParams(f func(name string, t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error)) error {
	return m.swapParams("", f)
}

func (m *Module[T]) swapParams(prefix string, f func(name string, t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error)) error {
	for _, k := range m.paramKeys {
		t := m.params[k]
		nt, err := f(prefix+k, t)
		if err != nil {
			return fmt.Errorf("nn: swap param %q: %w", prefix+k, err)
		}
		if nt == nil || nt == t {
			continue
		}
		m.params[k] = nt
		m.syncField(k, nt)
	}
	for _, k := range m.bufKeys {
		t := m.buffers[k]
		nt, err := f(prefix+k, t)
		if err != nil {
			return fmt.Errorf("nn: swap buffer %q: %w", prefix+k, err)
		}
		if nt == nil || nt == t {
			continue
		}
		m.buffers[k] = nt
		m.syncField(k, nt)
	}
	for _, k := range m.childKeys {
		if err := m.children[k].swapParams(prefix+k+".", f); err != nil {
			return err
		}
	}
	return nil
}

// syncField re-points a block's plain tensor field after a registry
// replacement: the block registered its concrete self in syncSelf at
// construction (children are stored as *Module, so the embedding block is
// unreachable from here otherwise).
func (m *Module[T]) syncField(name string, nt *gotorch.Tensor[T]) {
	if s, ok := m.syncSelf.(paramSyncer[T]); ok {
		s.syncParam(name, nt)
	}
}
