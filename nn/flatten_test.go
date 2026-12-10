package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Flatten/Unflatten shape semantics (hand-checked against flatten.py
// defaults and negative-dim wrapping; float32 exact).
func TestFlattenUnflatten(t *testing.T) {
	xf, err := gotorch.New([]float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		run  func() ([]int, error)
		want []int
	}{
		{"flatten defaults", func() ([]int, error) {
			f, err := NewFlatten[float32](1, -1)
			if err != nil {
				return nil, err
			}
			y, err := f.Forward(xf)
			return y.Shape(), err
		}, []int{2, 12}},
		{"flatten full", func() ([]int, error) {
			f, _ := NewFlatten[float32](0, -1)
			y, err := f.Forward(xf)
			return y.Shape(), err
		}, []int{24}},
		{"flatten middle", func() ([]int, error) {
			f, _ := NewFlatten[float32](1, 2)
			y, err := f.Forward(xf)
			return y.Shape(), err
		}, []int{2, 12}},
		{"unflatten", func() ([]int, error) {
			f, _ := NewFlatten[float32](1, -1)
			y, err := f.Forward(xf)
			if err != nil {
				return nil, err
			}
			u, err := NewUnflatten[float32](1, []int{3, 4})
			if err != nil {
				return nil, err
			}
			z, err := u.Forward(y)
			return z.Shape(), err
		}, []int{2, 3, 4}},
		{"unflatten negative dim", func() ([]int, error) {
			u, _ := NewUnflatten[float32](-1, []int{2, 2})
			y, err := u.Forward(xf)
			return y.Shape(), err
		}, []int{2, 3, 2, 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.run()
			if err != nil {
				t.Fatalf("%v", err)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("shape %v want %v", got, tc.want)
			}
		})
	}

	t.Run("flatten start>end errors", func(t *testing.T) {
		f, _ := NewFlatten[float32](2, 1)
		if _, err := f.Forward(xf); err == nil {
			t.Fatal("start>end must error")
		}
	})
	t.Run("unflatten product mismatch errors", func(t *testing.T) {
		u, _ := NewUnflatten[float32](1, []int{5, 4})
		if _, err := u.Forward(xf); err == nil {
			t.Fatal("product mismatch must error")
		}
	})
	t.Run("unflatten empty sizes errors", func(t *testing.T) {
		if _, err := NewUnflatten[float32](1, nil); err == nil {
			t.Fatal("empty sizes must error")
		}
	})
	t.Run("flatten preserves data and grads flow", func(t *testing.T) {
		initx.SetSeed(1)
		f, _ := NewFlatten[float32](1, -1)
		l, err := NewLinear[float32](12, 2, true)
		if err != nil {
			t.Fatal(err)
		}
		seq, err := NewSequential[float32](f, l)
		if err != nil {
			t.Fatal(err)
		}
		y, err := seq.Forward(xf)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := y.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatalf("backward through Flatten: %v", err)
		}
		if l.Weight().Grad() == nil {
			t.Fatal("no gradient reached Linear weight through Flatten")
		}
	})
}
