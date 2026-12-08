package gotorch

import (
	"fmt"
	"testing"
)

// runFDAll is runFD generalized to every leaf (multi-input ops such as AddMM
// and Dot need more than the first two checked).
func runFDAll(t *testing.T, name string, leaves []*Tensor[float64], expr func([]*Tensor[float64]) (*Tensor[float64], error)) {
	t.Helper()
	loss, err := expr(leaves)
	if err != nil {
		t.Fatalf("%s: forward: %v", name, err)
	}
	loss, err = loss.Sum()
	if err != nil {
		t.Fatalf("%s: sum wrap: %v", name, err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatalf("%s: backward: %v", name, err)
	}
	for i := range leaves {
		checkGrad(t, fmt.Sprintf("%s[%d]", name, i), func() (float64, error) {
			l, err := expr(leaves)
			if err != nil {
				return 0, err
			}
			s, err := l.Sum()
			if err != nil {
				return 0, err
			}
			return s.Item()
		}, leaves[i])
	}
}
