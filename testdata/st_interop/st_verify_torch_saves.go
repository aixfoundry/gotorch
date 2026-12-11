// st_verify_torch_saves.go — LoadST each safetensors.torch.save_file-produced
// file and compare bit-exactly against go_expect.json (f16/bf16 widened to
// float32; LoadST returns tensors only, metadata validated to be present in
// the raw header but absent from the map).
//
// Usage: go run testdata/st_interop/st_verify_torch_saves.go <outdir>
package main

import (
	"bytes"
	bin "encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"

	gotorch "github.com/aixfoundry/gotorch"
)

var (
	fails []string
	total int
)

func fail(name, format string, args ...any) {
	fails = append(fails, name+": "+fmt.Sprintf(format, args...))
}

func eqBits(got []string, want []any) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i].(string) {
			return false
		}
	}
	return true
}

func eqShape(got []int, want []any) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if int(want[i].(float64)) != got[i] {
			return false
		}
	}
	return true
}

func checkTensor(name string, v any, node map[string]any) {
	total++
	dtype := node["dtype"].(string)
	wantBits := node["bits"].([]any)
	wantSize := node["size"].([]any)
	var size []int
	var bits []string
	switch d := v.(type) {
	case *gotorch.Tensor[float32]:
		if dtype != "float32" {
			fail(name, "is *Tensor[float32], want dtype %s", dtype)
			return
		}
		size = d.Shape()
		for _, x := range d.Impl.Data {
			bits = append(bits, fmt.Sprintf("%08x", math.Float32bits(x)))
		}
	case *gotorch.Tensor[float64]:
		if dtype != "float64" {
			fail(name, "is *Tensor[float64], want dtype %s", dtype)
			return
		}
		size = d.Shape()
		for _, x := range d.Impl.Data {
			bits = append(bits, fmt.Sprintf("%016x", math.Float64bits(x)))
		}
	case *gotorch.Tensor[int64]:
		if dtype != "int64" {
			fail(name, "is *Tensor[int64], want dtype %s", dtype)
			return
		}
		size = d.Shape()
		for _, x := range d.Impl.Data {
			bits = append(bits, fmt.Sprintf("%d", x))
		}
	case *gotorch.Tensor[bool]:
		if dtype != "bool" {
			fail(name, "is *Tensor[bool], want dtype %s", dtype)
			return
		}
		size = d.Shape()
		for _, x := range d.Impl.Data {
			if x {
				bits = append(bits, "1")
			} else {
				bits = append(bits, "0")
			}
		}
	default:
		fail(name, "is %T, want *Tensor[float32|float64]", v)
		return
	}
	if !eqShape(size, wantSize) {
		fail(name, "shape %v, want %v", size, wantSize)
	}
	if !eqBits(bits, wantBits) {
		fail(name, "bits differ\n  got  %v\n  want %v", bits, wantBits)
	}
}

func main() {
	out := os.Args[1]
	expectJSON, err := os.ReadFile(out + "/go_expect.json")
	if err != nil {
		panic(err)
	}
	var expect struct {
		Files map[string]struct {
			Metadata map[string]any `json:"metadata"`
			Entries  map[string]any `json:"entries"`
		} `json:"files"`
	}
	if err := json.Unmarshal(expectJSON, &expect); err != nil {
		panic(err)
	}
	for fname, spec := range expect.Files {
		b, err := os.ReadFile(out + "/" + fname)
		if err != nil {
			panic(err)
		}
		m, err := gotorch.LoadST(bytes.NewReader(b))
		if err != nil {
			fail(fname, "LoadST: %v", err)
			continue
		}
		// Metadata is in the raw header but never leaks into the map.
		if len(b) >= 8 {
			n := bin.LittleEndian.Uint64(b[:8])
			if !strings.Contains(string(b[8:8+n]), "__metadata__") {
				fail(fname, "header has no __metadata__ though save_file wrote one")
			}
		}
		if _, ok := m["__metadata__"]; ok {
			fail(fname, "LoadST leaked __metadata__ into the entry map")
		}
		for key, node := range spec.Entries {
			name := fname + ":" + key
			v, ok := m[key]
			if !ok {
				fail(name, "missing entry")
				continue
			}
			checkTensor(name, v, node.(map[string]any))
		}
		for k := range m {
			if _, ok := spec.Entries[k]; !ok {
				fail(fname, "unexpected entry %q", k)
			}
		}
	}
	n := 0
	for _, spec := range expect.Files {
		n += len(spec.Entries)
	}
	fmt.Printf("== safetensors.torch.save_file -> LoadST: %d/%d entries bit-exact PASS\n", n-len(fails), n)
	for _, f := range fails {
		fmt.Println("FAIL", f)
	}
	if len(fails) > 0 {
		os.Exit(1)
	}
}
