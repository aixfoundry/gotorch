package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestF64LSTMCellSingleStepPinned pins one LSTMCell step (in=3, H=2,
// gate order i,f,g,o) against real torch 2.12.1 nn.LSTMCell.float64().
func TestF64LSTMCellSingleStepPinned(t *testing.T) {
	c, err := NewLSTMCell[float64](3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(c.weightIH.Data(), lstmF64WIH)
	copy(c.weightHH.Data(), lstmF64WHH)
	copy(c.biasIH.Data(), lstmF64BIH)
	copy(c.biasHH.Data(), lstmF64BHH)
	x, _ := gotorch.New(lstmF64X, 1, 3)
	h, _ := gotorch.New(lstmF64H, 1, 2)
	cc, _ := gotorch.New(lstmF64C, 1, 2)
	hy, cy, err := c.Forward(x, h, cc)
	if err != nil {
		t.Fatal(err)
	}
	checkF64(t, "lstm_hy_f64", hy.Data(), lstmF64HY, 1e-9) // pins printed at 9 decimals
	checkF64(t, "lstm_cy_f64", cy.Data(), lstmF64CY, 1e-9)
}
