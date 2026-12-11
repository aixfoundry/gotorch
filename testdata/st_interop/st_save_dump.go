// st_save_dump.go — SaveST a battery of tensors into outdir and emit
// go_expect.json describing the bit-exact file contents (raw uint16 bits
// for half/bfloat16, IEEE bits for floats) for st_verify_go_saves.py.
//
// Usage: go run testdata/st_interop/st_save_dump.go <outdir>
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"

	gotorch "github.com/aixfoundry/gotorch"
)

func fill[T gotorch.DType](v T, vs []T, sizes ...int) *gotorch.Tensor[T] {
	t, err := gotorch.Full(v, sizes...)
	if err != nil {
		panic(err)
	}
	copy(t.Impl.Data, vs)
	return t
}

// tensorNode renders the expectation schema; bits are hex strings for
// floats (raw uint16 for half/bfloat16), decimal for int64, 0/1 for bool.
func tensorNode(dtype string, sizes []int, bits []string) map[string]any {
	if sizes == nil {
		sizes = []int{}
	}
	return map[string]any{"t": "tensor", "dtype": dtype, "size": sizes, "bits": bits}
}

func main() {
	out := os.Args[1]
	if err := os.MkdirAll(out, 0o755); err != nil {
		panic(err)
	}
	f16s := []gotorch.Float16{
		gotorch.F16(1.5), gotorch.F16(-2.25), gotorch.F16(65504),
		gotorch.HalfFromBits(0xfc00), // -inf
		gotorch.HalfFromBits(0x7e01), // NaN, payload 1
	}
	bf16s := []gotorch.BFloat16{
		gotorch.BF16(1.5), gotorch.BF16(-2.25), gotorch.BF16(1e-40),
		gotorch.BFloat16FromBits(0x7f81), // NaN, payload 1
	}
	files := map[string]map[string]any{
		"st_go_basic.safetensors": {
			"f32":   fill(float32(0), []float32{1.5, -2.25, 3, 4}, 2, 2),
			"f64":   fill(float64(0), []float64{math.Pi, -2.25}, 2),
			"f16":   fill(gotorch.Float16{}, f16s, 5),
			"bf16":  fill(gotorch.BFloat16{}, bf16s, 4),
			"i64":   fill(int64(0), []int64{1, -2, 1 << 62}, 3),
			"b":     fill(false, []bool{true, false, true, true}, 4),
			"z":     fill(float32(3.5), []float32{3.5}),
			"empty": fill(float32(0), nil, 0),
			"__metadata__": map[string]string{
				"format": "pt", "source": "gotorch",
			},
		},
		"st_go_nan.safetensors": {
			"f32": fill(float32(0), []float32{
				float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)),
				float32(math.Copysign(0, -1))}, 4),
			"f64": fill(float64(0), []float64{
				math.NaN(), math.Inf(-1), math.Copysign(0, -1)}, 3),
			"i64": fill(int64(0), []int64{math.MaxInt64, math.MinInt64}, 2),
			"b":   fill(false, []bool{false, true}, 2),
		},
	}
	expect := map[string]any{"files": map[string]any{}}
	for fname, entries := range files {
		meta, _ := entries["__metadata__"].(map[string]string)
		var buf bytes.Buffer
		if err := gotorch.SaveST(&buf, entries); err != nil {
			panic(err)
		}
		if err := os.WriteFile(out+"/"+fname, buf.Bytes(), 0o644); err != nil {
			panic(err)
		}
		ent := map[string]any{}
		for name, v := range entries {
			if name == "__metadata__" {
				continue
			}
			switch t := v.(type) {
			case *gotorch.Tensor[float32]:
				bits := []string{}
				for _, x := range t.Impl.Data {
					bits = append(bits, fmt.Sprintf("%08x", math.Float32bits(x)))
				}
				ent[name] = tensorNode("float32", t.Impl.Sizes, bits)
			case *gotorch.Tensor[float64]:
				bits := []string{}
				for _, x := range t.Impl.Data {
					bits = append(bits, fmt.Sprintf("%016x", math.Float64bits(x)))
				}
				ent[name] = tensorNode("float64", t.Impl.Sizes, bits)
			case *gotorch.Tensor[int64]:
				bits := []string{}
				for _, x := range t.Impl.Data {
					bits = append(bits, strconv.FormatInt(x, 10))
				}
				ent[name] = tensorNode("int64", t.Impl.Sizes, bits)
			case *gotorch.Tensor[bool]:
				bits := []string{}
				for _, x := range t.Impl.Data {
					if x {
						bits = append(bits, "1")
					} else {
						bits = append(bits, "0")
					}
				}
				ent[name] = tensorNode("bool", t.Impl.Sizes, bits)
			case *gotorch.Tensor[gotorch.Float16]:
				bits := []string{}
				for _, x := range t.Impl.Data {
					bits = append(bits, fmt.Sprintf("%04x", x.Bits()))
				}
				ent[name] = tensorNode("float16", t.Impl.Sizes, bits)
			case *gotorch.Tensor[gotorch.BFloat16]:
				bits := []string{}
				for _, x := range t.Impl.Data {
					bits = append(bits, fmt.Sprintf("%04x", x.Bits()))
				}
				ent[name] = tensorNode("bfloat16", t.Impl.Sizes, bits)
			}
		}
		expect["files"].(map[string]any)[fname] = map[string]any{
			"metadata": meta, "entries": ent,
		}
	}
	b, err := json.MarshalIndent(expect, "", " ")
	if err != nil {
		panic(err)
	}
	if err := os.WriteFile(out+"/go_expect.json", b, 0o644); err != nil {
		panic(err)
	}
	fmt.Println("go saves written to", out)
}
