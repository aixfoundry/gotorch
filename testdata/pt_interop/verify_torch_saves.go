// verify_torch_saves.go — LoadPT each torch.save-produced file and compare
// bit-exactly against go_expect.json (f16/bf16 widened to float32).
//
// Usage: go run testdata/pt_interop/verify_torch_saves.go <dir>
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	gotorch "github.com/aixfoundry/gotorch"
)

var fails []string
var total int

func fail(name, msg string, args ...any) {
	fails = append(fails, name+": "+fmt.Sprintf(msg, args...))
}

func ints(v any) []int {
	l, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]int, len(l))
	for i, e := range l {
		f := e.(float64)
		out[i] = int(f)
	}
	return out
}

func eqInt(a []int, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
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

func nodeTensor(name string, v any, node map[string]any) {
	dtype := node["dtype"].(string)
	want := node["bits"].([]any)
	var size, stride []int
	var offset int
	var bits []string
	var numel int
	push := func(x any) {
		switch d := x.(type) {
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
	walk := func(t any) error {
		idx := make([]int, len(size))
		for range numel {
			switch tv := t.(type) {
			case *gotorch.Tensor[float32]:
				x, err := tv.Index(idx...)
				if err != nil {
					return err
				}
				push(any(x))
			case *gotorch.Tensor[float64]:
				x, err := tv.Index(idx...)
				if err != nil {
					return err
				}
				push(any(x))
			case *gotorch.Tensor[int64]:
				x, err := tv.Index(idx...)
				if err != nil {
					return err
				}
				push(any(x))
			case *gotorch.Tensor[bool]:
				x, err := tv.Index(idx...)
				if err != nil {
					return err
				}
				push(any(x))
			}
			for j := len(idx) - 1; j >= 0; j-- {
				idx[j]++
				if idx[j] < size[j] {
					break
				}
				idx[j] = 0
			}
		}
		return nil
	}
	switch dtype {
	case "float32":
		t, isT := v.(*gotorch.Tensor[float32])
		if !isT {
			fail(name, "type %T, want *Tensor[float32]", v)
			return
		}
		size, stride, offset = t.Shape(), t.Strides(), t.Impl.Offset
		numel = t.Numel()
		if err := walk(t); err != nil {
			fail(name, "index walk: %v", err)
			return
		}
	case "float64":
		t, isT := v.(*gotorch.Tensor[float64])
		if !isT {
			fail(name, "type %T, want *Tensor[float64]", v)
			return
		}
		size, stride, offset = t.Shape(), t.Strides(), t.Impl.Offset
		numel = t.Numel()
		if err := walk(t); err != nil {
			fail(name, "index walk: %v", err)
			return
		}
	case "int64":
		t, isT := v.(*gotorch.Tensor[int64])
		if !isT {
			fail(name, "type %T, want *Tensor[int64]", v)
			return
		}
		size, stride, offset = t.Shape(), t.Strides(), t.Impl.Offset
		numel = t.Numel()
		if err := walk(t); err != nil {
			fail(name, "index walk: %v", err)
			return
		}
	case "bool":
		t, isT := v.(*gotorch.Tensor[bool])
		if !isT {
			fail(name, "type %T, want *Tensor[bool]", v)
			return
		}
		size, stride, offset = t.Shape(), t.Strides(), t.Impl.Offset
		numel = t.Numel()
		if err := walk(t); err != nil {
			fail(name, "index walk: %v", err)
			return
		}
	default:
		fail(name, "unexpected dtype %s", dtype)
		return
	}
	if !eqInt(size, ints(node["size"])) || !eqInt(stride, ints(node["stride"])) ||
		offset != int(node["offset"].(float64)) {
		fail(name, "meta shape %v stride %v offset %d, want %v %v %v",
			size, stride, offset, node["size"], node["stride"], node["offset"])
	}
	if !eqBits(bits, want) {
		fail(name, "bits differ\n  got  %v\n  want %v", bits, want)
	}
}

func nodeCmp(name string, v any, node map[string]any) {
	switch node["t"] {
	case "tensor":
		nodeTensor(name, v, node)
	case "str":
		if v != node["v"].(string) {
			fail(name, "%#v != %q", v, node["v"])
		}
	case "int":
		f, ok := v.(int64)
		if !ok {
			fail(name, "type %T, want int64", v)
			return
		}
		var want int64
		fmt.Sscanf(node["v"].(string), "%d", &want)
		if f != want {
			fail(name, "%d != %d", f, want)
		}
	case "float":
		f, ok := v.(float64)
		if !ok || math.Float64bits(f) != mustHex(node["bits"].(string)) {
			fail(name, "%#v != float bits %s", v, node["bits"])
		}
	case "bool":
		if v != node["v"].(bool) {
			fail(name, "%#v != %v", v, node["v"])
		}
	case "none":
		if v != nil {
			fail(name, "%#v != nil", v)
		}
	case "list":
		l, ok := v.([]any)
		if !ok || len(l) != len(node["items"].([]any)) {
			fail(name, "list mismatch (%T)", v)
			return
		}
		for i, nn := range node["items"].([]any) {
			nodeCmp(fmt.Sprintf("%s[%d]", name, i), l[i], nn.(map[string]any))
		}
	case "map":
		m, ok := v.(map[string]any)
		if !ok {
			fail(name, "map is %T", v)
			return
		}
		for k, nn := range node["entries"].(map[string]any) {
			got, has := m[k]
			if !has {
				fail(name, "missing key %q", k)
				continue
			}
			nodeCmp(name+"."+k, got, nn.(map[string]any))
		}
	}
}

func mustHex(s string) uint64 {
	var v uint64
	fmt.Sscanf(s, "%x", &v)
	return v
}

func main() {
	dir := os.Args[1]
	blob, err := os.ReadFile(dir + "/go_expect.json")
	if err != nil {
		panic(err)
	}
	var expect struct {
		Files map[string]struct {
			Entries map[string]map[string]any `json:"entries"`
		} `json:"files"`
	}
	if err := json.Unmarshal(blob, &expect); err != nil {
		panic(err)
	}
	for fname, spec := range expect.Files {
		f, err := os.Open(dir + "/" + fname)
		if err != nil {
			panic(err)
		}
		got, err := gotorch.LoadPT(f)
		f.Close()
		if err != nil {
			fail(fname, "LoadPT: %v", err)
			continue
		}
		for key, node := range spec.Entries {
			total++
			name := fname + ":" + key
			gv, has := got[key]
			if !has {
				fail(name, "missing entry")
				continue
			}
			nodeCmp(name, gv, node)
		}
	}
	fmt.Printf("== torch.save -> LoadPT: %d/%d entries bit-exact PASS\n", total-len(fails), total)
	for _, f := range fails {
		fmt.Println("FAIL", f)
	}
	if len(fails) > 0 {
		os.Exit(1)
	}
}
