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

// TestCircularPadModules: torch pins from F.pad(mode='circular') on
// torch 2.12.1; every module runs Forward and inside a Sequential
// (chain with ReLU). Wrap semantics: out[i] = x[(i−before) mod size];
// negative amounts crop (torch probe (2,-1): [1,2,0,1,2]); pads ≥ dim
// size error ("wrapping around more than once"); backward is the
// root kernel's FD-checked gather-scatter.
func TestCircularPadModules(t *testing.T) {
	t.Run("circular1d", func(t *testing.T) {
		m, err := NewCircularPad1d[float32]([2]int{1, 2})
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float32{0, 1, 2, 3}, 1, 1, 4)
		y, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.pad(x,(1,2),'circular') = [3,0,1,2,3,0,1]
		want := []float32{3, 0, 1, 2, 3, 0, 1}
		if !equalShape(y.Shape(), []int{1, 1, 7}) {
			t.Fatalf("shape %v", y.Shape())
		}
		for i := range want {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("circular1d[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})
	t.Run("circular2d3d", func(t *testing.T) {
		m2, _ := NewCircularPad2d[float32]([4]int{1, 1, 1, 0})
		x2, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		y2, err := m2.Forward(x2)
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.pad(arange(6).view(1,1,2,3), (1,1,1,0), 'circular')
		want2 := []float32{5, 3, 4, 5, 3, 2, 0, 1, 2, 0, 5, 3, 4, 5, 3}
		if !equalShape(y2.Shape(), []int{1, 1, 3, 5}) {
			t.Fatalf("2d shape %v", y2.Shape())
		}
		for i := range want2 {
			if absF32(y2.Data()[i], want2[i]) > 1e-5 {
				t.Fatalf("circular2d[%d]=%v want %v", i, y2.Data()[i], want2[i])
			}
		}
		m3, _ := NewCircularPad3d[float32]([6]int{1, 0, 1, 0, 1, 0})
		x3, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y3, err := m3.Forward(x3)
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.pad(arange(8).view(1,1,2,2,2), (1,0,1,0,1,0), 'circular')
		want3 := []float32{7, 6, 7, 5, 4, 5, 7, 6, 7, 3, 2, 3, 1, 0, 1, 3, 2, 3, 7, 6, 7, 5, 4, 5, 7, 6, 7}
		if !equalShape(y3.Shape(), []int{1, 1, 3, 3, 3}) {
			t.Fatalf("3d shape %v", y3.Shape())
		}
		for i := range want3 {
			if absF32(y3.Data()[i], want3[i]) > 1e-5 {
				t.Fatalf("circular3d[%d]=%v want %v", i, y3.Data()[i], want3[i])
			}
		}
	})
	t.Run("cropAndErrors", func(t *testing.T) {
		// negative pad crops (torch probe (2,-1): [2,3,0,1,2,3])
		m, _ := NewCircularPad1d[float32]([2]int{2, -1})
		x, _ := gotorch.New([]float32{0, 1, 2, 3, 4}, 1, 1, 5)
		y, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{2, 3, 0, 1, 2, 3}
		for i := range want {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("crop[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
		// wrap > once errors (pad=4 on size 5 is legal; 5 wraps twice)
		big, _ := NewCircularPad1d[float32]([2]int{6, 0})
		if _, err := big.Forward(x); err == nil {
			t.Fatal("circular pad > size must error")
		}
	})
	t.Run("sequential", func(t *testing.T) {
		pad, _ := NewCircularPad2d[float32]([4]int{1, 1, 1, 1})
		seq, err := NewSequential[float32](pad, NewReLU[float32]())
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		y, err := seq.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// circular (1,1,1,1) pin then ReLU (all values ≥ 0 here)
		want := []float32{5, 3, 4, 5, 3, 2, 0, 1, 2, 0, 5, 3, 4, 5, 3, 2, 0, 1, 2, 0}
		if !equalShape(y.Shape(), []int{1, 1, 4, 5}) {
			t.Fatalf("shape %v", y.Shape())
		}
		for i := range want {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("seq circular2d[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})
	t.Run("backwardFD", func(t *testing.T) {
		m, _ := NewCircularPad2d[float32]([4]int{1, 1, 1, 0})
		x, _ := gotorch.New([]float32{0.5, -1, 2, 1.5, 0.25, -0.75}, 1, 1, 2, 3)
		_ = x.SetRequiresGrad(true)
		fn := func() float32 {
			y, err := m.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			s, err := y.Sum()
			if err != nil {
				t.Fatal(err)
			}
			v, _ := s.Item()
			return v
		}
		l := fn()
		_ = l
		y, _ := m.Forward(x)
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		checkFD(t, "circular2d.x", x, x.Grad(), 1e-2, 5e-4, fn)
	})
}
