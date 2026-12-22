package gpu

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

func requireGPU(t *testing.T) {
	t.Helper()
	if !Available() {
		t.Skip("GPU unavailable")
	}
}

func randF32(t *testing.T, shape []int) *gotorch.Tensor[float32] {
	t.Helper()
	numel := 1
	for _, d := range shape {
		numel *= d
	}
	data := make([]float32, numel)
	rng := rand.New(rand.NewSource(8))
	for i := range data {
		data[i] = rng.Float32()*8 - 4
	}
	x, err := gotorch.New(data, shape...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func flat(t *testing.T, x *gotorch.Tensor[float32]) []float32 {
	t.Helper()
	return x.Impl.Data[x.Impl.Offset : x.Impl.Offset+x.Impl.Numel]
}

func almostEq(got, want []float32, tol float64) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		g, w := float64(got[i]), float64(want[i])
		if g == w {
			continue
		}
		d := mathAbs(g - w)
		// 失配 = 相对超差 且 绝对超差（GEMM 累加重排在近零输出处的绝对
		// 噪声 ~ k·|a|·|b|·eps，与 |C| 无关，故需独立绝对地板）。
		if d > tol*max(mathAbs(g), mathAbs(w)) && d > 1e-4 {
			return false
		}
	}
	return true
}

func mathAbs(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

func TestMatMulF32Bridge(t *testing.T) {
	requireGPU(t)
	for _, shape := range [][3]int{{1, 1, 1}, {8, 16, 4}, {64, 96, 32}} {
		m, k, n := shape[0], shape[1], shape[2]
		a := randF32(t, []int{m, k})
		b := randF32(t, []int{k, n})
		got, err := MatMulF32(a, b)
		if err != nil {
			t.Fatalf("%dx%dx%d: %v", m, k, n, err)
		}
		want, err := gotorch.MatMul(a, b)
		if err != nil {
			t.Fatal(err)
		}
		if !almostEq(flat(t, got), flat(t, want), 2e-4) {
			g, w := flat(t, got), flat(t, want)
			maxDiff, at := 0.0, 0
			for i := range g {
				if d := mathAbs(float64(g[i]) - float64(w[i])); d > maxDiff {
					maxDiff, at = d, i
				}
			}
			t.Fatalf("%dx%dx%d: max diff %.6g at [%d] got %v want %v", m, k, n, maxDiff, at, g[at], w[at])
		}
	}
}

func TestBinaryBroadcastF32(t *testing.T) {
	requireGPU(t)
	shape := []int{8, 32}
	x := randF32(t, shape)
	cases := []struct {
		name string
		y    *gotorch.Tensor[float32]
		op   uint8
		cpu  func(*gotorch.Tensor[float32], *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	}{
		{"add_full", randF32(t, shape), OpAdd, (*gotorch.Tensor[float32]).Add},
		{"sub_full", randF32(t, shape), OpSub, (*gotorch.Tensor[float32]).Sub},
		{"mul_full", randF32(t, shape), OpMul, (*gotorch.Tensor[float32]).Mul},
		{"div_full", randF32(t, []int{8, 32}), OpDiv, (*gotorch.Tensor[float32]).Div},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := BinaryF32(c.op, x, c.y)
			if err != nil {
				t.Fatal(err)
			}
			want, err := c.cpu(x, c.y)
			if err != nil {
				t.Fatal(err)
			}
			if !almostEq(flat(t, got), flat(t, want), 2e-4) {
				t.Fatalf("%s: GPU vs CPU mismatch", c.name)
			}
		})
	}
}

func TestBinaryBroadcastShapesF32(t *testing.T) {
	requireGPU(t)
	shape := []int{16, 64}
	x := randF32(t, shape)
	for _, bc := range [][]int{{1, 1}, {64}, {16, 1}, {1, 64}} {
		y := randF32(t, bc)
		t.Run(fmtShape(bc), func(t *testing.T) {
			got, err := BinaryF32(OpAdd, x, y)
			if err != nil {
				t.Fatalf("broadcast %v: %v", bc, err)
			}
			want, err := x.Add(y)
			if err != nil {
				t.Fatal(err)
			}
			if !almostEq(flat(t, got), flat(t, want), 2e-4) {
				t.Fatalf("broadcast %v: GPU vs CPU mismatch", bc)
			}
		})
	}
}

func TestUnaryF32(t *testing.T) {
	requireGPU(t)
	x := randF32(t, []int{4, 256})
	cases := []struct {
		name string
		op   uint8
		cpu  func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
		tol  float64
	}{
		{"relu", OpRelu, (*gotorch.Tensor[float32]).Relu, 0},
		{"neg", OpNeg, (*gotorch.Tensor[float32]).Neg, 0},
		{"exp", OpExp, (*gotorch.Tensor[float32]).Exp, 2e-4},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := UnaryF32(c.op, x)
			if err != nil {
				t.Fatal(err)
			}
			want, err := c.cpu(x)
			if err != nil {
				t.Fatal(err)
			}
			if !almostEq(flat(t, got), flat(t, want), c.tol) {
				t.Fatalf("%s: GPU vs CPU mismatch", c.name)
			}
		})
	}
}

func TestReduceBridge(t *testing.T) {
	requireGPU(t)
	x := randF32(t, []int{512})

	sum, err := Sum32(x)
	if err != nil {
		t.Fatal(err)
	}
	wantSum, err := x.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if !almostEq(flat(t, sum), flat(t, wantSum), 1e-4) {
		t.Fatalf("sum: GPU %v vs CPU %v", flat(t, sum), flat(t, wantSum))
	}

	mx, err := Max32(x)
	if err != nil {
		t.Fatal(err)
	}
	wantMax, err := x.Max()
	if err != nil {
		t.Fatal(err)
	}
	if !almostEq(flat(t, mx), flat(t, wantMax), 0) {
		t.Fatalf("max: GPU %v vs CPU %v", flat(t, mx), flat(t, wantMax))
	}
}

func fmtShape(s []int) string {
	out := "("
	for i, d := range s {
		if i > 0 {
			out += ","
		}
		out += fmt.Sprintf("%d", d)
	}
	return out + ")"
}

func randF64(t *testing.T, shape []int) *gotorch.Tensor[float64] {
	t.Helper()
	numel := 1
	for _, d := range shape {
		numel *= d
	}
	data := make([]float64, numel)
	rng := rand.New(rand.NewSource(9))
	for i := range data {
		data[i] = rng.Float64()*8 - 4
	}
	x, err := gotorch.New(data, shape...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func flatF64(t *testing.T, x *gotorch.Tensor[float64]) []float64 {
	t.Helper()
	return x.Impl.Data[x.Impl.Offset : x.Impl.Offset+x.Impl.Numel]
}

// TestF64Bridge 对拍 f64 域逐元素桥（BinaryF64/UnaryF64）vs gotorch CPU。
func TestF64Bridge(t *testing.T) {
	requireGPU(t)
	shape := []int{8, 32}
	x := randF64(t, shape)
	y := randF64(t, shape)
	bin := []struct {
		name string
		op   uint8
		cpu  func(*gotorch.Tensor[float64], *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error)
	}{
		{"add", OpAdd, (*gotorch.Tensor[float64]).Add},
		{"sub", OpSub, (*gotorch.Tensor[float64]).Sub},
		{"mul", OpMul, (*gotorch.Tensor[float64]).Mul},
		{"div", OpDiv, (*gotorch.Tensor[float64]).Div},
	}
	for _, c := range bin {
		t.Run("bin_"+c.name, func(t *testing.T) {
			got, err := BinaryF64(c.op, x, y)
			if err != nil {
				t.Fatal(err)
			}
			want, err := c.cpu(x, y)
			if err != nil {
				t.Fatal(err)
			}
			g, w := flatF64(t, got), flatF64(t, want)
			for i := range g {
				if g[i] != w[i] {
					t.Fatalf("[%d]: got %v want %v", i, g[i], w[i])
				}
			}
		})
	}
	un := []struct {
		name string
		op   uint8
		cpu  func(*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error)
	}{
		{"exp", OpExp, (*gotorch.Tensor[float64]).Exp},
		{"relu", OpRelu, (*gotorch.Tensor[float64]).Relu},
	}
	for _, c := range un {
		t.Run("un_"+c.name, func(t *testing.T) {
			got, err := UnaryF64(c.op, x)
			if err != nil {
				t.Fatal(err)
			}
			want, err := c.cpu(x)
			if err != nil {
				t.Fatal(err)
			}
			g, w := flatF64(t, got), flatF64(t, want)
			for i := range g {
				// 超越函数 GPU/Go libm 有 1-2 ULP 实现差，用相对容差
				d := mathAbs(g[i] - w[i])
				if d > 1e-15*math.Max(mathAbs(g[i]), mathAbs(w[i])) {
					t.Fatalf("[%d]: got %v want %v", i, g[i], w[i])
				}
			}
		})
	}
}
