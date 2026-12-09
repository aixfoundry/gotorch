package gotorch

import (
	"math"
	"slices"
	"testing"
)

// Torch 2.12.1 pin source: torch.hann_window / hamming_window /
// blackman_window / bartlett_window with dtype=torch.float64, printed at
// full precision and hard-coded below (f64 spec tolerance 1e-12).

func TestHannWindow(t *testing.T) {
	cases := []struct {
		n        int
		periodic bool
		want     []float64
	}{
		{1, true, []float64{1}},
		{1, false, []float64{1}},
		{2, true, []float64{0, 1}},
		{2, false, []float64{0, 0}},
		{5, true, []float64{0, 0.34549150281252627, 0.90450849718747373, 0.90450849718747373, 0.34549150281252639}},
		{5, false, []float64{0, 0.49999999999999994, 1, 0.50000000000000011, 0}},
		{8, true, []float64{0, 0.14644660940672621, 0.49999999999999994, 0.85355339059327373, 1, 0.85355339059327384, 0.50000000000000011, 0.14644660940672632}},
		{8, false, []float64{0, 0.18825509907063320, 0.61126046697815717, 0.95048443395120952, 0.95048443395120952, 0.61126046697815728, 0.18825509907063331, 0}},
	}
	for _, tc := range cases {
		w, err := HannWindow[float64](tc.n, tc.periodic)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(w.Shape(), []int{tc.n}) {
			t.Fatalf("hann n=%d shape %v", tc.n, w.Shape())
		}
		if !approxF(w.Data(), tc.want, 1e-12) {
			t.Fatalf("hann n=%d periodic=%v: got %v want %v", tc.n, tc.periodic, w.Data(), tc.want)
		}
	}
	// f32 dtype selector
	w32, err := HannWindow[float32](5, false)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(w32.Data(), []float32{0, 0.5, 1, 0.5, 0}, 1e-6) {
		t.Fatalf("hann f32 %v", w32.Data())
	}
	// n=0 → empty tensor (torch behavior)
	w0, err := HannWindow[float64](0, true)
	if err != nil || len(w0.Data()) != 0 || !slices.Equal(w0.Shape(), []int{0}) {
		t.Fatalf("hann n=0: %v %v", err, w0)
	}
}

func TestHammingWindow(t *testing.T) {
	cases := []struct {
		n        int
		periodic bool
		want     []float64
	}{
		{1, true, []float64{1}},
		{2, true, []float64{0.08000000000000002, 1}},
		{2, false, []float64{0.08000000000000002, 0.08000000000000002}},
		{5, true, []float64{0.08000000000000002, 0.39785218258752419, 0.91214781741247575, 0.91214781741247597, 0.39785218258752431}},
		{8, false, []float64{0.08000000000000002, 0.25319469114498255, 0.64235962961990467, 0.95444567923511281, 0.95444567923511281, 0.64235962961990478, 0.25319469114498266, 0.08000000000000002}},
	}
	for _, tc := range cases {
		w, err := HammingWindow[float64](tc.n, tc.periodic)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(w.Data(), tc.want, 1e-12) {
			t.Fatalf("hamming n=%d periodic=%v: got %v want %v", tc.n, tc.periodic, w.Data(), tc.want)
		}
	}
}

func TestBlackmanWindow(t *testing.T) {
	cases := []struct {
		n        int
		periodic bool
		want     []float64
	}{
		{1, true, []float64{1}},
		{5, true, []float64{0, 0.20077014326253045, 0.84922985673746942, 0.84922985673746965, 0.20077014326253056}},
		{8, true, []float64{0, 0.06644660940672620, 0.33999999999999997, 0.77355339059327366, 1, 0.77355339059327388, 0.34000000000000008, 0.06644660940672625}},
		{8, false, []float64{0, 0.09045342435412806, 0.45918295754596361, 0.92036361809990819, 0.92036361809990819, 0.45918295754596378, 0.09045342435412812, 0}},
	}
	for _, tc := range cases {
		w, err := BlackmanWindow[float64](tc.n, tc.periodic)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(w.Data(), tc.want, 1e-12) {
			t.Fatalf("blackman n=%d periodic=%v: got %v want %v", tc.n, tc.periodic, w.Data(), tc.want)
		}
	}
	// symmetric/periodic alias: periodic n == symmetric (n+1) minus last point
	ws, _ := BlackmanWindow[float64](9, false)
	wp, _ := BlackmanWindow[float64](8, true)
	if !approxF(wp.Data(), ws.Data()[:8], 1e-12) {
		t.Fatalf("blackman periodic alias %v vs %v", wp.Data(), ws.Data()[:8])
	}
}

func TestBartlettWindow(t *testing.T) {
	cases := []struct {
		n        int
		periodic bool
		want     []float64
	}{
		{1, true, []float64{1}},
		{3, true, []float64{0, 2.0 / 3.0, 2.0 / 3.0}},
		{5, true, []float64{0, 0.4, 0.8, 0.8, 0.4}},
		{8, true, []float64{0, 0.25, 0.5, 0.75, 1, 0.75, 0.5, 0.25}},
		{8, false, []float64{0, 2.0 / 7.0, 4.0 / 7.0, 6.0 / 7.0, 6.0 / 7.0, 4.0 / 7.0, 2.0 / 7.0, 0}},
	}
	for _, tc := range cases {
		w, err := BartlettWindow[float64](tc.n, tc.periodic)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(w.Data(), tc.want, 1e-12) {
			t.Fatalf("bartlett n=%d periodic=%v: got %v want %v", tc.n, tc.periodic, w.Data(), tc.want)
		}
	}
	// windows stay in [0,1] and are finite over a wider sweep
	for n := range 33 {
		for _, periodic := range []bool{true, false} {
			w, _ := HannWindow[float64](n, periodic)
			for _, v := range w.Data() {
				if math.IsNaN(v) || v < -1e-12 || v > 1+1e-12 {
					t.Fatalf("hann n=%d periodic=%v value %v out of range", n, periodic, v)
				}
			}
		}
	}
}
