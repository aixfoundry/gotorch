package gotorch

import (
	"slices"
	"testing"
)

// BroadcastTensors / BroadcastShapes.

func TestBroadcastTensorsAndShapes(t *testing.T) {
	t.Run("shapes", func(t *testing.T) {
		s, err := BroadcastShapes([][]int64{{2, 1, 3}, {1, 3}, {}})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(s, []int64{2, 1, 3}) {
			t.Fatalf("shapes %v", s)
		}
		if _, err := BroadcastShapes([][]int64{{2, 3}, {4, 3}}); err == nil {
			t.Fatal("incompatible dims must error")
		}
		if s, err := BroadcastShapes(nil); err != nil || s != nil {
			t.Fatalf("empty %v %v", s, err)
		}
	})
	t.Run("tensors", func(t *testing.T) {
		// torch pin: 0-D scalar + [2,3] + [1,2,3] -> all [1,2,3].
		a, _ := New([]float64{5})
		b, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		c, _ := New([]float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
		out, err := BroadcastTensors(a, b, c)
		if err != nil {
			t.Fatal(err)
		}
		for i, o := range out {
			if !slices.Equal(o.Shape(), []int{1, 2, 3}) {
				t.Fatalf("out[%d] %v", i, o.Shape())
			}
		}
		if !logicalEq(out[0], []float64{5, 5, 5, 5, 5, 5}) {
			t.Fatalf("scalar bcast %v", logical(out[0]))
		}
		// 视图语义：stride-0，共享 base。
		if out[0].Impl.Data != nil && len(out[0].Impl.Data) != 1 {
			t.Fatal("broadcast view must share storage")
		}
	})
	t.Run("errors", func(t *testing.T) {
		a, _ := New([]float64{1, 2}, 2)
		b, _ := New([]float64{1, 2, 3, 4, 5}, 5)
		if _, err := BroadcastTensors(a, b); err == nil {
			t.Fatal("incompatible must error")
		}
	})
}
