package nn

import (
	"fmt"
	"io"
	"slices"

	"github.com/aixfoundry/gotorch"
)

// StateDict returns every parameter and buffer keyed by its dotted registry
// path ("weight", "0.weight", "block1.running_mean"), the same naming rule as
// Parameters/Buffers (torch Module.state_dict; docs/architecture/04-nn.md).
// Parameter and buffer names must be distinct within a module, as in PyTorch.
func (m *Module[T]) StateDict() map[string]*gotorch.Tensor[T] {
	out := map[string]*gotorch.Tensor[T]{}
	m.walkState("", func(k string, t *gotorch.Tensor[T]) { out[k] = t })
	return out
}

// walkState is params, then buffers, then children with prefix+"key.".
func (m *Module[T]) walkState(prefix string, yield func(string, *gotorch.Tensor[T])) {
	for _, k := range m.paramKeys {
		yield(prefix+k, m.params[k])
	}
	for _, k := range m.bufKeys {
		yield(prefix+k, m.buffers[k])
	}
	for _, k := range m.childKeys {
		m.children[k].walkState(prefix+k+".", yield)
	}
}

// LoadStateDict copies sd into the registered parameters and buffers with
// strict=True semantics: an unexpected key, a missing key or a shape mismatch
// is an error, reported before any tensor is written. Tensors must be
// contiguous (the same rule optim already assumes for parameters).
func (m *Module[T]) LoadStateDict(sd map[string]*gotorch.Tensor[T]) error {
	own := m.StateDict()
	for k, src := range sd {
		dst, ok := own[k]
		if !ok {
			return fmt.Errorf("nn: unexpected key %q in state dict", k)
		}
		if src == nil {
			return fmt.Errorf("nn: state dict entry %q is nil", k)
		}
		if !slices.Equal(dst.Shape(), src.Shape()) {
			return fmt.Errorf("nn: state %q has shape %v, want %v", k, src.Shape(), dst.Shape())
		}
	}
	for k := range own {
		if _, ok := sd[k]; !ok {
			return fmt.Errorf("nn: missing key %q in state dict", k)
		}
	}
	for k, src := range sd {
		copy(own[k].Data(), src.Contiguous().Data())
	}
	return nil
}

// Save writes the module's StateDict as a GTCH container.
func (m *Module[T]) Save(w io.Writer) error {
	sd := m.StateDict()
	entries := make(map[string]any, len(sd))
	for k, v := range sd {
		entries[k] = v
	}
	return gotorch.SaveTensors(w, entries)
}

// LoadModule reads a container written by Module.Save into m under strict
// state-dict rules (see LoadStateDict).
func LoadModule[T gotorch.DType](m *Module[T], r io.Reader) error {
	sd, err := gotorch.LoadTensorsAs[T](r)
	if err != nil {
		return err
	}
	return m.LoadStateDict(sd)
}

// SavePT writes the module's StateDict as a PyTorch .pt file
// (torch.save(model.state_dict(), w)); torch.load reads it back.
func (m *Module[T]) SavePT(w io.Writer) error {
	sd := m.StateDict()
	entries := make(map[string]any, len(sd))
	for k, v := range sd {
		entries[k] = v
	}
	return gotorch.SavePT(w, entries)
}

// LoadModulePT reads a PyTorch .pt file into m under strict state-dict rules
// (torch model.load_state_dict(torch.load(path))). Every entry must be a
// tensor of dtype T; non-tensor entries (extra metadata) error with their key.
func LoadModulePT[T gotorch.DType](m *Module[T], r io.Reader) error {
	entries, err := gotorch.LoadPT(r)
	if err != nil {
		return err
	}
	sd := make(map[string]*gotorch.Tensor[T], len(entries))
	for k, v := range entries {
		t, ok := v.(*gotorch.Tensor[T])
		if !ok {
			return fmt.Errorf("load module: entry %q is %T, want *Tensor[T]", k, v)
		}
		sd[k] = t
	}
	return m.LoadStateDict(sd)
}
