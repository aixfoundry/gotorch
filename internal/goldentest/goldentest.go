// Package goldentest 统一对拍框架：加载 tools/golden/gen.py（真 torch
// oracle）生成的 golden JSON，做 forward 数值断言 + backward 梯度断言。
//
// golden schema（最小 6 字段，沿 testdata/float16_pins.json 结构先例，
// gradients 为新增）：
//
//	{"cases":[{
//	  "meta":      {"op","dtype","oracle","seed","gen_args"},
//	  "inputs":    {"<name>": {"shape":[...], "data":[...]}},
//	  "outputs":   {"out":    {"shape":[...], "data":[...]}},
//	  "gradients": {"<leaf>": {"shape":[...], "data":[...]}} | null
//	}]}
//
// gradients 是 d(sum(out))/d(leaf)（torch autograd.grad(out.sum(), leaves)，
// 标量 out 等价直取）；null 表示 oracle forward-only（无 autograd 公式，
// 如 chebyshev 全族）。data 以 f64 十进制存（f32 值可精确表示），容差
// dtype 感知沿 L2 惯例：f64 1e-12、f32 5e-6。
package goldentest

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Meta 记录 oracle 与生成参数（可复现：oracle+seed+gen_args 足以重放）。
type Meta struct {
	Op      string         `json:"op"`
	Dtype   string         `json:"dtype"`
	Oracle  string         `json:"oracle"`
	Seed    int64          `json:"seed"`
	GenArgs map[string]any `json:"gen_args"`
}

// Tensor is one golden payload tensor: logical shape + row-major data.
type Tensor struct {
	Shape []int     `json:"shape"`
	Data  []float64 `json:"data"`
}

// Case is one golden case（schema 见包注释）。
type Case struct {
	Meta      Meta              `json:"meta"`
	Inputs    map[string]Tensor `json:"inputs"`
	Outputs   map[string]Tensor `json:"outputs"`
	Gradients map[string]Tensor `json:"gradients"`
}

type goldenFile struct {
	Cases []Case `json:"cases"`
}

// LoadGolden parses a golden JSON file into its cases.
func LoadGolden(path string) ([]Case, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var f goldenFile
	if err := json.Unmarshal(raw, &f); err != nil {
		return nil, fmt.Errorf("goldentest: %s: %w", path, err)
	}
	return f.Cases, nil
}

// Tolerance is the dtype-aware L2-convention comparison tolerance.
func Tolerance(dtype string) float64 {
	if dtype == "float32" {
		return 5e-6
	}
	return 1e-12
}

// InputTensor materializes golden input name as a gotorch tensor（不自动
// requires grad——梯度 leaves 由 RunGoldenCase 构造，此处供 bias/target 等
// 非微分输入复用）。
func InputTensor[T gotorch.DType](c Case, name string) (*gotorch.Tensor[T], error) {
	in, ok := c.Inputs[name]
	if !ok {
		return nil, fmt.Errorf("goldentest: %s: golden input %q missing", c.Meta.Op, name)
	}
	data := make([]T, len(in.Data))
	for i, v := range in.Data {
		data[i] = gotorch.FromFloat64[T](v)
	}
	return gotorch.New(data, in.Shape...)
}

// TargetInts reads an integer-valued golden input (class targets etc.).
func TargetInts(c Case, name string) []int64 {
	in, ok := c.Inputs[name]
	if !ok {
		return nil
	}
	out := make([]int64, len(in.Data))
	for i, v := range in.Data {
		out[i] = int64(v)
	}
	return out
}

// ArgInt / ArgInts / ArgStr read gen_args entries（JSON 解码后的 any）。
func ArgInt(c Case, key string) int {
	v, _ := c.Meta.GenArgs[key].(float64)
	return int(v)
}

func ArgInts(c Case, key string) []int {
	raw, _ := c.Meta.GenArgs[key].([]any)
	out := make([]int, len(raw))
	for i, v := range raw {
		f, _ := v.(float64)
		out[i] = int(f)
	}
	return out
}

// ArgIntList normalizes a gen_args entry that may be missing, scalar or
// list into a non-empty []int（缺失→[1,1]；标量广播成 [h,w]——convNormalize
// 语义）。
func ArgIntList(c Case, key string, def ...int) []int {
	if _, isList := c.Meta.GenArgs[key].([]any); isList {
		return ArgInts(c, key)
	}
	if _, ok := c.Meta.GenArgs[key]; !ok {
		return def
	}
	v := ArgInt(c, key)
	return []int{v, v}
}

func ArgStr(c Case, key string) string {
	v, _ := c.Meta.GenArgs[key].(string)
	return v
}

// RunGoldenCase asserts one golden case end to end: builds float leaves in
// leafNames order（requires grad）, runs op, compares forward output and
// per-leaf gradients d(sum out) against golden. Gradients nil（oracle
// forward-only）skips the backward leg. 失败列出坐标。
func RunGoldenCase[T gotorch.DType](t *testing.T, c Case, leafNames []string, run func(leaves []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error)) {
	t.Helper()
	tol := Tolerance(c.Meta.Dtype)
	leaves := make([]*gotorch.Tensor[T], len(leafNames))
	for i, name := range leafNames {
		lt, err := InputTensor[T](c, name)
		if err != nil {
			t.Fatal(err)
		}
		if err := lt.SetRequiresGrad(true); err != nil {
			t.Fatalf("%s: leaf %s: %v", c.Meta.Op, name, err)
		}
		leaves[i] = lt
	}
	out, err := run(leaves)
	if err != nil {
		t.Fatalf("%s forward: %v", c.Meta.Op, err)
	}
	compare(t, c.Meta.Op+"/forward", logical(out), c.Outputs["out"], tol)
	if c.Gradients == nil {
		return
	}
	seed, err := gotorch.Ones[T](out.Shape()...)
	if err != nil {
		t.Fatalf("%s: ones seed: %v", c.Meta.Op, err)
	}
	grads, err := gotorch.Grad(out, leaves, gotorch.GradOpts[T]{Seeds: []*gotorch.Tensor[T]{seed}})
	if err != nil {
		t.Fatalf("%s backward: %v", c.Meta.Op, err)
	}
	for i, name := range leafNames {
		want, ok := c.Gradients[name]
		if !ok {
			continue // oracle 只记录部分叶子的梯度（如 CE 的 int64 target）
		}
		compare(t, c.Meta.Op+"/grad:"+name, logical(grads[i]), want, tol)
	}
}

func logical[T gotorch.DType](t *gotorch.Tensor[T]) []float64 {
	d := t.Data()
	out := make([]float64, len(d))
	for i, v := range d {
		out[i] = gotorch.AsFloat64(v)
	}
	return out
}

// compare checks row-major values with L2-convention tolerance（1 以内比
// abs、以上比 rel）and reports the first mismatching coordinate.
func compare(t *testing.T, name string, got []float64, want Tensor, tol float64) {
	t.Helper()
	if len(got) != len(want.Data) {
		t.Fatalf("%s: numel %d, golden %d (shape %v)", name, len(got), len(want.Data), want.Shape)
	}
	for i, wv := range want.Data {
		gv := got[i]
		d := math.Abs(gv - wv)
		if denom := math.Max(math.Abs(gv), math.Abs(wv)); denom > 1 {
			d /= denom
		}
		if d > tol {
			t.Fatalf("%s[%d] (shape %v): got %.17g, golden %.17g, diff %.3g > tol %g",
				name, i, want.Shape, gv, wv, d, tol)
		}
	}
}
