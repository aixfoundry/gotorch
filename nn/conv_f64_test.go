package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestF64Conv2dForwardPinned pins the Conv2d f64 forward against real torch
// 2.12.1 (wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3):
// F.conv2d(X, W, B, stride=1, padding=1, dilation=1) on float64 tensors.
func TestF64Conv2dForwardPinned(t *testing.T) {
	c, err := NewConv2d[float64](2, 3, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	copy(c.Weight().Data(), conv2dF64W)
	copy(c.Bias().Data(), conv2dF64B)
	x, err := gotorch.New(conv2dF64X, 1, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	checkF64(t, "conv2d_f64", out.Data(), conv2dF64Out, 1e-9) // pins printed at 9 decimals
}
