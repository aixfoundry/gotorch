// save_dump.go writes .pt files with SavePT and emits the expected values
// as JSON for the python side to verify with real torch.load.
//
// Usage: go run testdata/pt_interop/save_dump.go <outdir>
// Schema: {"files": {name: {"entries": {key: node}}}} where node is
//
//	{"t":"tensor","dtype","size","stride","offset","bits"} (bits: hex
//	strings for f32/f64, signed decimal strings for i64, 0/1 for bool)
//	{"t":"str"|"int"|"float"|"bool"|"none"|"list"|"map", ...}
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"

	gotorch "github.com/aixfoundry/gotorch"
)

// ptNode converts one entry value to the verification schema.
func ptNode(v any) map[string]any {
	switch x := v.(type) {
	case *gotorch.Tensor[float32]:
		return dumpTensor(x, "float32")
	case *gotorch.Tensor[float64]:
		return dumpTensor(x, "float64")
	case *gotorch.Tensor[int64]:
		return dumpTensor(x, "int64")
	case *gotorch.Tensor[bool]:
		return dumpTensor(x, "bool")
	case string:
		return map[string]any{"t": "str", "v": x}
	case int:
		return map[string]any{"t": "int", "v": fmt.Sprintf("%d", x)}
	case int64:
		return map[string]any{"t": "int", "v": fmt.Sprintf("%d", x)}
	case float64:
		return map[string]any{"t": "float", "bits": fmt.Sprintf("%016x", math.Float64bits(x))}
	case bool:
		return map[string]any{"t": "bool", "v": x}
	case nil:
		return map[string]any{"t": "none"}
	case []any:
		items := make([]any, len(x))
		for i, e := range x {
			items[i] = ptNode(e)
		}
		return map[string]any{"t": "list", "items": items}
	case map[string]any:
		m := map[string]any{}
		for k, e := range x {
			m[k] = ptNode(e)
		}
		return map[string]any{"t": "map", "entries": m}
	}
	panic(fmt.Sprintf("unhandled %T", v))
}

// dumpTensor describes a tensor for cross-language verification: logical
// (row-major) bit patterns plus size/stride/offset. Values are read through
// Index, so non-contiguous views serialize in logical order.
func dumpTensor[T gotorch.DType](t *gotorch.Tensor[T], dtype string) map[string]any {
	bits := []string{}
	push := func(v T) {
		switch d := any(v).(type) {
		case float32:
			bits = append(bits, fmt.Sprintf("%08x", math.Float32bits(d)))
		case float64:
			bits = append(bits, fmt.Sprintf("%016x", math.Float64bits(d)))
		case int64:
			bits = append(bits, fmt.Sprintf("%d", d))
		case bool:
			if d {
				bits = append(bits, "1")
			} else {
				bits = append(bits, "0")
			}
		}
	}
	idx := make([]int, len(t.Shape()))
	for range numelOf(t.Shape()) {
		v, err := t.Index(idx...)
		if err != nil {
			panic(err)
		}
		push(v)
		for j := len(idx) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < t.Shape()[j] {
				break
			}
			idx[j] = 0
		}
	}
	strides := make([]int, len(t.Strides()))
	copy(strides, t.Strides())
	sizes := make([]int, len(t.Shape()))
	copy(sizes, t.Shape())
	return map[string]any{
		"t": "tensor", "dtype": dtype, "size": sizes, "stride": strides,
		"offset": t.Impl.Offset, "bits": bits,
	}
}

func numelOf(sizes []int) int {
	n := 1
	for _, s := range sizes {
		n *= s
	}
	return n
}

func main() {
	out := os.Args[1]
	if err := os.MkdirAll(out, 0o755); err != nil {
		panic(err)
	}
	// f32 with NaN, -0, Inf and a subnormal: exercises bit-exact compare.
	f32data := []float32{1.5, float32(math.NaN()), float32(math.Copysign(0, -1)),
		float32(math.Inf(-1)), float32(math.Float32frombits(1)), -2.25}
	f32t, _ := gotorch.New(f32data, 2, 3)
	base, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	tr, _ := base.AsStrided([]int{3, 2}, []int{1, 3}, 0)
	sl, _ := base.AsStrided([]int{4}, []int{1}, 1)
	ex, _ := base.AsStrided([]int{4, 3}, []int{0, 1}, 0)
	i64t, _ := gotorch.New([]int64{-1, 1 << 40, 255, 256, 65535, 65536, -1 << 31, (-1 << 31) - 1}, 8)
	f64t, _ := gotorch.New([]float64{math.Pi, 1e-300, -7, 0}, 4)
	dim0, _ := gotorch.New([]float64{3.14})
	empt, _ := gotorch.New([]float32{}, 3, 0)
	bt, _ := gotorch.New([]bool{true, false, true}, 3)

	files := map[string]map[string]any{
		"go_f32.pt":    {"x": f32t},
		"go_f64.pt":    {"x": f64t},
		"go_i64.pt":    {"x": i64t},
		"go_bool.pt":   {"x": bt},
		"go_dim0.pt":   {"z": dim0},
		"go_empty.pt":  {"e": empt},
		"go_views.pt":  {"tr": tr, "sl": sl, "ex": ex},
		"go_state.pt":  {"weight": f32t, "bias": dim0, "epoch": int64(5)},
		"go_nested.pt": {"cfg": map[string]any{"lr": 0.001, "flags": []any{true, false}, "name": "net"}, "groups": []any{[]any{int64(1), int64(2)}, []any{3.5}, []any{"s", nil}}, "big": int64(1) << 62, "neg": -3, "uni": "héllo→ψ"},
	}
	expect := map[string]any{}
	for name, entries := range files {
		var buf bytes.Buffer
		if err := gotorch.SavePT(&buf, entries); err != nil {
			panic(err)
		}
		if err := os.WriteFile(out+"/"+name, buf.Bytes(), 0o644); err != nil {
			panic(err)
		}
		nodes := map[string]any{}
		for k, v := range entries {
			nodes[k] = ptNode(v)
		}
		expect[name] = map[string]any{"entries": nodes}
	}
	blob, _ := json.MarshalIndent(map[string]any{"files": expect}, "", " ")
	if err := os.WriteFile(out+"/go_expect.json", blob, 0o644); err != nil {
		panic(err)
	}
	fmt.Println("wrote", len(files), "pt files to", out)
}
