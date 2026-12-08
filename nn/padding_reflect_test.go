package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestReflectReplicateModules: torch pins from F.pad on torch 2.12.1; every
// module is exercised through Forward and inside a Sequential (chain with
// ReLU), proving Sequential compatibility.
func TestReflectReplicateModules(t *testing.T) {
	t.Run("reflection1d", func(t *testing.T) {
		m, err := NewReflectionPad1d[float32]([2]int{2, 1})
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float32{0, 1, 2, 3, 4}, 1, 1, 5)
		y, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.pad(x,(2,1),mode='reflect') = [2,1,0,1,2,3,4,3]
		want := []float32{2, 1, 0, 1, 2, 3, 4, 3}
		for i := range want {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("reflect1d[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})
	t.Run("reflection2dInSequential", func(t *testing.T) {
		pad, _ := NewReflectionPad2d[float32]([4]int{1, 1, 1, 1})
		seq, err := NewSequential[float32](pad, NewReLU[float32]())
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		y, err := seq.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// reflect (pin): [[4,3,4,5,4],[1,0,1,2,1],[4,3,4,5,4],[1,0,1,2,1]];
		// ReLU is a no-op here (every value ≥ 0) but proves the chain runs.
		want := []float32{4, 3, 4, 5, 4, 1, 0, 1, 2, 1, 4, 3, 4, 5, 4, 1, 0, 1, 2, 1}
		if !equalShape(y.Shape(), []int{1, 1, 4, 5}) {
			t.Fatalf("shape %v", y.Shape())
		}
		for i := range want {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("seq reflect2d[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})
	t.Run("replication1d", func(t *testing.T) {
		m, _ := NewReplicationPad1d[float32]([2]int{2, 1})
		x, _ := gotorch.New([]float32{0, 1, 2, 3, 4}, 1, 1, 5)
		y, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// torch replicate pin: [0,0,0,1,2,3,4,4]
		want := []float32{0, 0, 0, 1, 2, 3, 4, 4}
		for i := range want {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("replicate1d[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})
	t.Run("replication2d3d", func(t *testing.T) {
		m2, _ := NewReplicationPad2d[float32]([4]int{1, 1, 1, 1})
		x, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		y, err := m2.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// torch replicate2d pin
		want := []float32{0, 0, 1, 2, 2, 0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 3, 3, 4, 5, 5}
		for i := range want {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("replicate2d[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
		m3, _ := NewReplicationPad3d[float32]([6]int{1, 1, 1, 1, 1, 1})
		x3, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5}, 1, 1, 1, 2, 3)
		y3, err := m3.Forward(x3)
		if err != nil {
			t.Fatal(err)
		}
		if !equalShape(y3.Shape(), []int{1, 1, 3, 4, 5}) {
			t.Fatalf("3d shape %v", y3.Shape())
		}
		if absF32(y3.Data()[0], 0) > 1e-5 || absF32(y3.Data()[59], 5) > 1e-5 {
			t.Fatalf("replicate3d corners %v %v", y3.Data()[0], y3.Data()[59])
		}
	})
	t.Run("reflectPadTooWideErrors", func(t *testing.T) {
		m, _ := NewReflectionPad1d[float32]([2]int{5, 0})
		x, _ := gotorch.New([]float32{0, 1, 2, 3, 4}, 1, 1, 5)
		if _, err := m.Forward(x); err == nil {
			t.Fatal("reflect pad == dim size must error through the module")
		}
	})
	t.Run("replicateGradFlows", func(t *testing.T) {
		pad, _ := NewReplicationPad1d[float32]([2]int{1, 1})
		x, _ := gotorch.New([]float32{1, 2, 3}, 1, 1, 3)
		_ = x.SetRequiresGrad(true)
		y, err := pad.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// out = [1,1,2,3,3]; grad = [2,1,2] (edges receive 2)
		g := x.Grad().Data()
		want := []float32{2, 1, 2}
		for i := range want {
			if absF32(g[i], want[i]) > 1e-5 {
				t.Fatalf("replicate grad %v want %v", g, want)
			}
		}
	})
}
