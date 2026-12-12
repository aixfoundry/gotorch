package gotorch

// type_logic_test.go：ResultType/CanCast/PromoteTypes 全组合表驱动测试。
// 期望值由真 torch 2.12.1（wrapper /home/pana/.local/share/gotorch-pylibs/
// gotorch-py3）探针生成：torch.result_type / can_cast / promote_types 对
// bool/int64/float32/float64/complex64/complex128 全 36 组合。
import (
	"slices"
	"testing"
)

// rtFloat64 探针期望：ResultType 在 float64 实例化下的 6×6 结果（dtype 名）。
// 行=第二操作数 bool/int64/f32/f64/c64/c128，列=第一操作数同序。
var rtFloat64 = [6][6]string{
	{"bool", "int64", "float32", "float64", "complex64", "complex128"},                   // bool ×
	{"int64", "int64", "float32", "float64", "complex64", "complex128"},                  // int64 ×
	{"float32", "float32", "float32", "float64", "complex64", "complex128"},              // float32 ×
	{"float64", "float64", "float64", "float64", "complex128", "complex128"},             // float64 ×
	{"complex64", "complex64", "complex64", "complex128", "complex64", "complex128"},     // complex64 ×
	{"complex128", "complex128", "complex128", "complex128", "complex128", "complex128"}, // complex128 ×
}

// cc 探针期望：CanCast[a][b]，同序。
var cc = [6][6]bool{
	{true, true, true, true, true, true},
	{false, true, true, true, true, true},
	{false, false, true, true, true, true},
	{false, false, true, true, true, true},
	{false, false, false, false, true, true},
	{false, false, false, false, true, true},
}

type dtypeCase struct {
	name string
	rank any // 零值用于分派
}

var dtypeCases = []dtypeCase{
	{"bool", bool(false)},
	{"int64", int64(0)},
	{"float32", float32(0)},
	{"float64", float64(0)},
	{"complex64", complex64(0)},
	{"complex128", complex128(0)},
}

// dispatchResultType 逐 dtype 显式实例化 ResultType（返回 dtype 名字符串）。
func dispatchResultType(rank1, rank2 any) string {
	switch rank1.(type) {
	case bool:
		return dispatchRT2[bool](rank2)
	case int64:
		return dispatchRT2[int64](rank2)
	case float32:
		return dispatchRT2[float32](rank2)
	case float64:
		return dispatchRT2[float64](rank2)
	case complex64:
		return dispatchRT2[complex64](rank2)
	case complex128:
		return dispatchRT2[complex128](rank2)
	}
	return "unknown"
}

func dispatchRT2[T DType](rank2 any) string {
	switch rank2.(type) {
	case bool:
		return ResultType[T, bool]()
	case int64:
		return ResultType[T, int64]()
	case float32:
		return ResultType[T, float32]()
	case float64:
		return ResultType[T, float64]()
	case complex64:
		return ResultType[T, complex64]()
	case complex128:
		return ResultType[T, complex128]()
	}
	return "unknown"
}

func dispatchCanCast(rank1, rank2 any) bool {
	switch rank1.(type) {
	case bool:
		return dispatchCC2[bool](rank2)
	case int64:
		return dispatchCC2[int64](rank2)
	case float32:
		return dispatchCC2[float32](rank2)
	case float64:
		return dispatchCC2[float64](rank2)
	case complex64:
		return dispatchCC2[complex64](rank2)
	case complex128:
		return dispatchCC2[complex128](rank2)
	}
	return false
}

func dispatchCC2[T DType](rank2 any) bool {
	switch rank2.(type) {
	case bool:
		return CanCast[T, bool]()
	case int64:
		return CanCast[T, int64]()
	case float32:
		return CanCast[T, float32]()
	case float64:
		return CanCast[T, float64]()
	case complex64:
		return CanCast[T, complex64]()
	case complex128:
		return CanCast[T, complex128]()
	}
	return false
}

func dispatchPromote(rank1, rank2 any) string {
	switch rank1.(type) {
	case bool:
		return dispatchPT2[bool](rank2)
	case int64:
		return dispatchPT2[int64](rank2)
	case float32:
		return dispatchPT2[float32](rank2)
	case float64:
		return dispatchPT2[float64](rank2)
	case complex64:
		return dispatchPT2[complex64](rank2)
	case complex128:
		return dispatchPT2[complex128](rank2)
	}
	return "unknown"
}

func dispatchPT2[T DType](rank2 any) string {
	switch rank2.(type) {
	case bool:
		return PromoteTypes[T, bool]()
	case int64:
		return PromoteTypes[T, int64]()
	case float32:
		return PromoteTypes[T, float32]()
	case float64:
		return PromoteTypes[T, float64]()
	case complex64:
		return PromoteTypes[T, complex64]()
	case complex128:
		return PromoteTypes[T, complex128]()
	}
	return "unknown"
}

func TestResultTypeFullTable(t *testing.T) {
	for i, c1 := range dtypeCases {
		for j, c2 := range dtypeCases {
			got := dispatchResultType(c1.rank, c2.rank)
			if got != rtFloat64[i][j] {
				t.Errorf("ResultType(%s, %s) = %s, want %s (torch probe)",
					c1.name, c2.name, got, rtFloat64[i][j])
			}
		}
	}
}

func TestCanCastFullTable(t *testing.T) {
	for i, c1 := range dtypeCases {
		for j, c2 := range dtypeCases {
			got := dispatchCanCast(c1.rank, c2.rank)
			if got != cc[i][j] {
				t.Errorf("CanCast(%s, %s) = %v, want %v (torch probe)",
					c1.name, c2.name, got, cc[i][j])
			}
		}
	}
}

func TestPromoteTypesMatchesResultType(t *testing.T) {
	for i, c1 := range dtypeCases {
		for j, c2 := range dtypeCases {
			got := dispatchPromote(c1.rank, c2.rank)
			if got != rtFloat64[i][j] {
				t.Errorf("PromoteTypes(%s, %s) = %s, want %s",
					c1.name, c2.name, got, rtFloat64[i][j])
			}
		}
	}
}

func TestIsinSemantics(t *testing.T) {
	// IS1 (torch [F,T,T,T])
	is, err := Isin(int64T(t, []int64{1, 5, 3, 7}, 4), int64T(t, []int64{3, 7, 5}, 3), false, false)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := New([]bool{false, true, true, true}, 4)
	if !slices.Equal(is.Data(), want.Data()) || !slices.Equal(is.Shape(), []int{4}) {
		t.Fatalf("isin %v %v", is.Data(), is.Shape())
	}
	// IS2 invert (torch [T,F,F,F])
	is2, _ := Isin(int64T(t, []int64{1, 5, 3, 7}, 4), int64T(t, []int64{3, 7, 5}, 3), false, true)
	w2, _ := New([]bool{true, false, false, false}, 4)
	if !slices.Equal(is2.Data(), w2.Data()) {
		t.Fatalf("isin invert %v", is2.Data())
	}
	// IS3 2-D elements vs 1-D test (torch [[F,T],[T,F]])
	is3, _ := Isin(int64T(t, []int64{1, 2, 3, 4}, 2, 2), int64T(t, []int64{2, 3}, 2), false, false)
	w3, _ := New([]bool{false, true, true, false}, 2, 2)
	if !slices.Equal(is3.Data(), w3.Data()) || !slices.Equal(is3.Shape(), []int{2, 2}) {
		t.Fatalf("isin 2d %v %v", is3.Data(), is3.Shape())
	}
	// probe-pinned: [4] vs [3] is legal (no broadcast error), out = [4]
	is4, err := Isin(int64T(t, []int64{1, 2}, 2), int64T(t, []int64{3, 7, 5}, 3), false, false)
	if err != nil {
		t.Fatalf("isin [2] vs [3] must not error: %v", err)
	}
	if !slices.Equal(is4.Shape(), []int{2}) {
		t.Fatalf("isin [2] vs [3] shape %v", is4.Shape())
	}
	// float test values (torch [F,T])
	is5, _ := Isin(f64X(t, []float64{1.5, 2.0}, 2), f64X(t, []float64{2, 3}, 2), false, false)
	w5, _ := New([]bool{false, true}, 2)
	if !slices.Equal(is5.Data(), w5.Data()) {
		t.Fatalf("isin float %v", is5.Data())
	}
	// assumeUnique both ways agree
	a, _ := Isin(int64T(t, []int64{1, 2, 2, 3}, 4), int64T(t, []int64{2, 2, 4}, 3), false, false)
	b, _ := Isin(int64T(t, []int64{1, 2, 2, 3}, 4), int64T(t, []int64{2, 2, 4}, 3), true, false)
	if !slices.Equal(a.Data(), b.Data()) {
		t.Fatalf("assume_unique changed results: %v vs %v", a.Data(), b.Data())
	}
	// method form
	m, _ := int64T(t, []int64{1, 5}, 2).Isin(int64T(t, []int64{5}, 1), false, false)
	wm, _ := New([]bool{false, true}, 2)
	if !slices.Equal(m.Data(), wm.Data()) {
		t.Fatalf("isin method %v", m.Data())
	}
}

// TestResultTypeScalars: 探针 bool×bool→bool、bool×int→int64、int×float→
// float64、float×f32→f32（dtype 名组合提升）。
func TestResultTypeScalars(t *testing.T) {
	cases := []struct{ a, b, want string }{
		{"bool", "bool", "bool"},
		{"bool", "int64", "int64"},
		{"int64", "bool", "int64"},
		{"int64", "int64", "int64"},
		{"bool", "float32", "float32"},
		{"bool", "float64", "float64"},
		{"int64", "float32", "float32"},
		{"int64", "float64", "float64"},
		{"float32", "float32", "float32"},
		{"float32", "float64", "float64"},
		{"float64", "float64", "float64"},
	}
	for _, c := range cases {
		got, err := ResultTypeSS(c.a, c.b)
		if err != nil || got != c.want {
			t.Fatalf("ResultTypeSS(%s,%s)=%v err %v want %s", c.a, c.b, got, err, c.want)
		}
	}
	// Scalar_Tensor / Tensor_Scalar：f32 张量 × float 标量 → float32（探针
	// d32 float×f32→f32）、× int → float32、bool 张量 × int → int64。
	tf := f64T(t, []float64{1}) // float64 tensor
	got, err := ResultTypeST("float32", tf)
	if err != nil || got != "float64" {
		t.Fatalf("ST f64 tensor × f32 scalar = %s err %v", got, err)
	}
	got, err = ResultTypeTS(tf, "int64")
	if err != nil || got != "float64" {
		t.Fatalf("TS = %s err %v", got, err)
	}
	ti, _ := New([]int64{1})
	if got, _ := ResultTypeST("float64", ti); got != "float64" {
		t.Fatalf("ST i64 × f64 = %s", got)
	}
	if _, err := ResultTypeSS("nonsense", "bool"); err == nil {
		t.Fatal("unknown dtype name must error")
	}
}
