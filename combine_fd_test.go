package gotorch

import "testing"

// TestFDCombine finite-difference checks for shape/composition ops.
func TestFDCombine(t *testing.T) {
	t.Run("cat", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8}, 2, 2)
		b := fdLeafT([]float64{1.5, 0.6, -0.7, 0.4}, 2, 2)
		runFDAll(t, "cat", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Cat(ls, 0)
		})
	})
	t.Run("stack", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		b := fdLeafT([]float64{1.5, 0.6, -0.7}, 3)
		runFDAll(t, "stack", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Stack(ls, 1)
		})
	})
	t.Run("flatten", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7}, 2, 2, 2)
		runFDAll(t, "flatten", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Flatten(1, 2)
		})
	})
	t.Run("permute", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		runFDAll(t, "permute", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Permute(1, 0)
		})
	})
	t.Run("narrow", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7, 1.1, 0.2, -0.5, 0.9}, 3, 4)
		runFDAll(t, "narrow", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Narrow(0, 1, 2)
		})
	})
	t.Run("split", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		runFDAll(t, "split", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			parts, err := ls[0].Split([]int{1, 2}, 1)
			if err != nil {
				return nil, err
			}
			s0, err := parts[0].Sum()
			if err != nil {
				return nil, err
			}
			s1, err := parts[1].Sum()
			if err != nil {
				return nil, err
			}
			return s0.Add(s1)
		})
	})
	t.Run("repeat", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		runFDAll(t, "repeat", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Repeat(2, 3)
		})
	})
	t.Run("flip", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		runFDAll(t, "flip", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Flip(0, 1)
		})
	})
	t.Run("roll", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		runFDAll(t, "roll", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Roll([]int{1}, []int{1})
		})
	})
	t.Run("rollFlat", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5}, 5)
		runFDAll(t, "rollFlat", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Roll([]int{-2}, nil)
		})
	})
	t.Run("catFlipPermuteChain", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 2, 3)
		runFDAll(t, "catFlipPermute", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			pa, err := ls[0].Permute(1, 0)
			if err != nil {
				return nil, err
			}
			fa, err := pa.Flip(0)
			if err != nil {
				return nil, err
			}
			pb, err := ls[1].Permute(1, 0)
			if err != nil {
				return nil, err
			}
			fb, err := pb.Flip(1)
			if err != nil {
				return nil, err
			}
			return Cat([]*Tensor[float64]{fa, fb}, 0)
		})
	})
}
