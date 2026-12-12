package gotorch

import (
	"testing"
)

// iotaRange builds 0..n-1.
func iotaRange(n int) []float64 {
	d := make([]float64, n)
	for i := range d {
		d[i] = float64(i)
	}
	return d
}

// ---------------------------------------------------------------------------
// 五、LinearBackward（linear_backward 薄壳）
// ---------------------------------------------------------------------------

// TestLinearBackwardPins：2-D / ND / 1-D 与 outputMask 槽位（autograd 钉值）。
func TestLinearBackwardPins(t *testing.T) {
	t.Run("2d", func(t *testing.T) {
		x := f64leaf(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		w := f64leaf(t, iotaRange(12), 4, 3)
		g := f64leaf(t, iotaRange(8), 2, 4)
		gx, gw, gb, err := LinearBackward(x, g, w, [3]bool{true, true, true})
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.linear autograd
		bfCheck(t, "lin2 gx", gx.Data(), []float64{42.0, 48.0, 54.0, 114.0, 136.0, 158.0})
		bfCheck(t, "lin2 gw", gw.Data(), []float64{12.0, 16.0, 20.0, 15.0, 21.0, 27.0, 18.0, 26.0, 34.0, 21.0, 31.0, 41.0})
		if gb == nil || !approxF64(gb.Data(), []float64{4.0, 6.0, 8.0, 10.0}, bfTol) {
			t.Fatalf("lin2 gb got %v", gb)
		}
		gx, gw, gb, _ = LinearBackward(x, g, w, [3]bool{true, false, false})
		if gw != nil || gb != nil {
			t.Fatal("masked slots must be nil")
		}
		if gx == nil {
			t.Fatal("gx nil")
		}
	})
	t.Run("nd", func(t *testing.T) {
		x := f64leaf(t, iotaRange(12), 2, 2, 3)
		w := f64leaf(t, iotaRange(12), 4, 3)
		g := f64leaf(t, iotaRange(16), 2, 2, 4)
		gx, gw, gb, err := LinearBackward(x, g, w, [3]bool{true, true, true})
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.linear ND autograd
		bfCheck(t, "lin3 gx", gx.Data(), []float64{42.0, 48.0, 54.0, 114.0, 136.0, 158.0, 186.0, 224.0, 262.0, 258.0, 312.0, 366.0})
		bfCheck(t, "lin3 gw", gw.Data(), []float64{168.0, 192.0, 216.0, 186.0, 214.0, 242.0, 204.0, 236.0, 268.0, 222.0, 258.0, 294.0})
		bfCheck(t, "lin3 gb", gb.Data(), []float64{24.0, 28.0, 32.0, 36.0})
	})
	t.Run("1d", func(t *testing.T) {
		x := f64leaf(t, []float64{0, 1, 2}, 3)
		w := f64leaf(t, iotaRange(12), 4, 3)
		g := f64leaf(t, iotaRange(4), 4)
		gx, gw, gb, err := LinearBackward(x, g, w, [3]bool{true, true, true})
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.linear 1-D autograd
		bfCheck(t, "lin1 gx", gx.Data(), []float64{42.0, 48.0, 54.0})
		bfCheck(t, "lin1 gw", gw.Data(), []float64{0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 2.0, 4.0, 0.0, 3.0, 6.0})
		if gb == nil || !slicesEqF64(gb.Data(), []float64{0.0, 1.0, 2.0, 3.0}) {
			t.Fatalf("lin1 gb got %v", gb)
		}
	})
}

// slicesEqF64 exact float equality helper.
func slicesEqF64(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
