package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestSwapParamsRepointsFields SwapParams 必须同时换注册表与块内裸字段
// （Forward 读字段）：Embedding/Conv2d/MHA 三类覆盖。
func TestSwapParamsRepointsFields(t *testing.T) {
	emb, err := NewEmbedding[float32](4, 3, -1)
	if err != nil {
		t.Fatal(err)
	}
	conv, err := NewConv2d[float32](1, 1, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	mha, err := NewMultiheadAttention[float32](4, 2, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	// 先抓旧值，再整体 ×2 换入
	type entry struct {
		name    string
		field   **gotorch.Tensor[float32]
		get     func() *gotorch.Tensor[float32]
		oldData []float32
	}
	entries := []entry{
		{"embedding.weight", &emb.weight, func() *gotorch.Tensor[float32] { return emb.params["weight"] }, nil},
		{"conv.weight", &conv.weight, func() *gotorch.Tensor[float32] { return conv.params["weight"] }, nil},
		{"mha.in_proj_weight", &mha.inProjWeight, func() *gotorch.Tensor[float32] { return mha.params["in_proj_weight"] }, nil},
		{"mha.in_proj_bias", &mha.inProjBias, func() *gotorch.Tensor[float32] { return mha.params["in_proj_bias"] }, nil},
	}
	for i := range entries {
		entries[i].oldData = append([]float32(nil), entries[i].get().Data()...)
	}
	double := func(name string, src *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		d := src.Data()
		out := make([]float32, len(d))
		for i := range d {
			out[i] = d[i] * 2
		}
		return gotorch.New(out, src.Shape()...)
	}
	if err := emb.Module.SwapParams(double); err != nil {
		t.Fatal(err)
	}
	if err := conv.Module.SwapParams(double); err != nil {
		t.Fatal(err)
	}
	if err := mha.Module.SwapParams(double); err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		field, registry := *e.field, e.get()
		if field != registry {
			t.Fatalf("%s: field %p != registry %p", e.name, field, registry)
		}
		fd := field.Data()
		for i := range fd {
			if want := e.oldData[i] * 2; fd[i] != want {
				t.Fatalf("%s[%d] = %v, want %v", e.name, i, fd[i], want)
			}
		}
	}
}
