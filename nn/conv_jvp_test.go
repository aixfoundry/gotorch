package nn

// nn.Conv* 模块节点 jvp 探针钉值（torch 2.12.1 torch.func.jvp，p12/p13/p16
// 2026-12）：线性算子切线 = 同核作用于切线；torch CPU 侧 conv_transpose
// 模块探针带 f32 噪底（末位 ~1e-7），钉值容差 1e-6 吸收。

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// jvpTanNN runs Jvp of forward(x) with tangent vx and checks the tangent
// against pin values.
func jvpTanNN[T gotorch.DType](t *testing.T, name string, forward func(*gotorch.Tensor[T]) (*gotorch.Tensor[T], error),
	x, vx *gotorch.Tensor[T], pin []float64, tol float64) {
	t.Helper()
	out, tan, err := gotorch.Jvp(func() *gotorch.Tensor[T] {
		y, err := forward(x)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return y
	}, []*gotorch.Tensor[T]{x}, []*gotorch.Tensor[T]{vx})
	if err != nil {
		t.Fatalf("%s jvp: %v", name, err)
	}
	if out == nil || tan == nil {
		t.Fatalf("%s: nil jvp result", name)
	}
	got := make([]float64, 0, tan.Impl.Numel)
	for v := range tan.IterSeq() {
		got = append(got, asFloat64NN(v))
	}
	if len(got) != len(pin) {
		t.Fatalf("%s: tangent numel %d, want %d", name, len(got), len(pin))
	}
	for i := range got {
		if math.Abs(got[i]-pin[i]) > tol {
			t.Fatalf("%s: tan[%d]=%v, want %v (d %v > %v)", name, i, got[i], pin[i], math.Abs(got[i]-pin[i]), tol)
		}
	}
}

func asFloat64NN(v any) float64 {
	switch x := v.(type) {
	case float64:
		return x
	case float32:
		return float64(x)
	default:
		panic("nn jvp test: non-float dtype")
	}
}

// TestConvModulesJvp pins the module-node tangent rules on f64.
func TestConvModulesJvp(t *testing.T) {
	xv := []float64{0, 1, 2, 3, 4, 5, 6, 7}
	tan := []float64{1.0, 0.5, 0.25, 2.0, 0.5, 1.5, 1.0, 0.5}

	t.Run("conv2d", func(t *testing.T) {
		c, err := NewConv2d[float64](2, 3, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true, 1)
		if err != nil {
			t.Fatal(err)
		}
		copy(c.weight.Data(), []float64{
			0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
			-0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, -0.8,
			0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85,
		})
		copy(c.bias.Data(), []float64{0.05, -0.05, 0.1})
		x, _ := gotorch.New(xv, 1, 2, 2, 2)
		vx, _ := gotorch.New(tan, 1, 2, 2, 2)
		// torch p12：conv2d tan = [3.325, 0.375, 3.6875]（out [16.85,-1.65,18.3]）
		jvpTanNN(t, "nn.Conv2d", c.Forward, x, vx, []float64{3.325000047683716, 0.3749999552965164, 3.687499962747097}, 1e-6)
	})
	t.Run("conv3d", func(t *testing.T) {
		c, err := NewConv3d[float64](2, 2, [3]int{1, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, true, 1)
		if err != nil {
			t.Fatal(err)
		}
		copy(c.weight.Data(), []float64{
			0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
			-0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, -0.8,
		})
		copy(c.bias.Data(), []float64{0.05, -0.05})
		x, _ := gotorch.New(xv, 1, 2, 1, 2, 2)
		vx, _ := gotorch.New(tan, 1, 2, 1, 2, 2)
		// torch p13：conv3d tan = [3.325, 0.375]
		jvpTanNN(t, "nn.Conv3d", c.Forward, x, vx, []float64{3.325000047683716, 0.3749999552965164}, 1e-6)
	})
	t.Run("convTranspose2d", func(t *testing.T) {
		c, err := NewConvTranspose2d[float64](2, 3, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, [2]int{0, 0}, true)
		if err != nil {
			t.Fatal(err)
		}
		copy(c.weight.Data(), []float64{
			0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
			-0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, -0.8,
			0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85,
		})
		copy(c.bias.Data(), []float64{0.05, -0.05, 0.1})
		x, _ := gotorch.New(xv, 1, 2, 2, 2)
		vx, _ := gotorch.New(tan, 1, 2, 2, 2)
		jvpTanNN(t, "nn.ConvTranspose2d", c.Forward, x, vx, []float64{
			0.3500000014901161, 0.6999999918043613, -0.8000000342726707,
			1.1750000063329935, 1.0999999679625034, -0.9000000208616257,
			0.7749999910593033, 0.2500000074505806, 0.4000000059604645,
			0.5750000029802322, 1.2000000327825546, 0.675000011920929,
			1.1499999910593033, 3.375, 2.400000035762787,
			0.5249999910593033, 2.224999964237213, 1.8250000178813934,
			0.17500000447034836, 1.3000000081956387, 1.0749999657273293,
			0.599999999627471, 2.5749999918043613, 2.2000000327825546,
			0.6749999970197678, 0.7250000014901161, 1.225000023841858,
		}, 1e-6)
	})
	t.Run("convTranspose3d", func(t *testing.T) {
		c, err := NewConvTranspose3d[float64](2, 2, [3]int{1, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, true, 1)
		if err != nil {
			t.Fatal(err)
		}
		copy(c.weight.Data(), []float64{
			0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
			-0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, -0.8,
		})
		copy(c.bias.Data(), []float64{0.05, -0.05})
		x, _ := gotorch.New(xv, 1, 2, 1, 2, 2)
		vx, _ := gotorch.New(tan, 1, 2, 1, 2, 2)
		jvpTanNN(t, "nn.ConvTranspose3d", c.Forward, x, vx, []float64{
			0.05000000074505806, 0.20000000298023224, 0.4000000059604645,
			0.07500000484287739, 0.7000000029802322, 1.3000000193715096,
			-0.22500000894069672, 0.950000025331974, 1.0000000149011612,
			0.75, 1.300000011920929, -0.6000000238418579,
			1.6749999821186066, 2.599999964237213, 0.10000002384185791,
			0.8749999850988388, 1.149999961256981, 1.2000000178813934,
		}, 1e-6)
	})
}
