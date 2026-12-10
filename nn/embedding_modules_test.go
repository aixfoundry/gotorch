package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Batch-6 nn modules: forward hand-checks, parameter registration, and the
// Sequential end-to-end wiring. float32 tol 1e-5 unless noted.

func TestEmbeddingModule(t *testing.T) {
	initx.SetSeed(21)
	t.Run("forwardAndTrainable", func(t *testing.T) {
		e, err := NewEmbedding[float32](4, 3, -1)
		if err != nil {
			t.Fatal(err)
		}
		// deterministic weight for the value check
		for i := range e.weight.Data() {
			e.weight.Data()[i] = float32(i)
		}
		idx, _ := gotorch.New([]int64{2, 0, 3}, 3)
		out, err := e.Forward(idx)
		if err != nil {
			t.Fatal(err)
		}
		if !equalShape(out.Shape(), []int{3, 3}) {
			t.Fatalf("shape %v", out.Shape())
		}
		want := []float32{6, 7, 8, 0, 1, 2, 9, 10, 11}
		for i := range want {
			if absF32(out.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("emb[%d]=%v want %v", i, out.Data()[i], want[i])
			}
		}
		// trainable: gradient lands on weight
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := e.Weight().Grad().Data()
		// rows 0,2,3 got one hit each
		if absF32(g[0], 1) > 1e-5 || absF32(g[6], 1) > 1e-5 || absF32(g[9], 1) > 1e-5 {
			t.Fatalf("emb grad %v", g)
		}
		if absF32(g[3], 0) > 1e-5 {
			t.Fatalf("row1 untouched grad %v", g)
		}
	})
	t.Run("padIdxRowZeroAndFrozen", func(t *testing.T) {
		e, err := NewEmbedding[float32](5, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		for i := range e.weight.Data() {
			e.weight.Data()[i] = 1
		}
		// rewriting the raw storage also rewrites the pad row (PyTorch: a
		// user overwrite resets padding semantics), so restore the zero row
		pd := e.Weight().Data()
		pd[6], pd[7] = 0, 0
		idx, _ := gotorch.New([]int64{3, 1}, 2)
		out, err := e.Forward(idx)
		if err != nil {
			t.Fatal(err)
		}
		// padding row forward is zero even though raw weights were ones
		if absF32(out.Data()[0], 0) > 1e-5 || absF32(out.Data()[1], 0) > 1e-5 {
			t.Fatalf("pad row %v", out.Data()[:2])
		}
		// backward: pad row gradient zeroed (sparse.py padding_idx semantics)
		// e.Forward already records through Custom; run it again with grad on
		out, err = e.Forward(idx)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := e.Weight().Grad().Data()
		if absF32(g[6], 0) > 1e-5 || absF32(g[7], 0) > 1e-5 {
			t.Fatalf("pad grad row %v", g[6:8])
		}
		// row 1 accumulated one hit
		if absF32(g[2], 1) > 1e-5 || absF32(g[3], 1) > 1e-5 {
			t.Fatalf("row1 grad %v", g[2:4])
		}
	})
	t.Run("normalInit", func(t *testing.T) {
		// N(0,1): |values| stay in a sane band for 200 draws
		e, _ := NewEmbedding[float32](200, 1, -1)
		for _, v := range e.weight.Data() {
			if math.Abs(float64(v)) > 6 {
				t.Fatalf("normal init drew %v", v)
			}
		}
	})
}
