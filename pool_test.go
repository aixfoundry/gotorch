package gotorch

import (
	"slices"
	"testing"
)

func TestMaxPool2dForward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
	y, err := MaxPool2d(x, []int{2, 2}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Shape(), []int{1, 1, 2, 2}) {
		t.Fatalf("shape %v", y.Shape())
	}
	if !approxF(y.Data(), []float64{6, 8, 14, 16}, 0) {
		t.Fatalf("maxpool %v", y.Data())
	}
}

// TestMaxPool2dTie checks the first-seen argmax rule via the backward pass.
func TestMaxPool2dTie(t *testing.T) {
	x, _ := New([]float64{1, 3, 3, 2}, 1, 1, 2, 2)
	_ = x.SetRequiresGrad(true)
	y, err := MaxPool2d(x, []int{2, 2}, []int{1, 1}, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := y.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(x.Grad().Data(), []float64{0, 1, 0, 0}, 0) {
		t.Fatalf("tie grad %v want [0 1 0 0]", x.Grad().Data())
	}
}

func TestFDMaxPool2d(t *testing.T) {
	cases := []struct {
		name   string
		data   []float64
		size   []int
		kernel []int
		stride []int
		pad    int
		dil    int
	}{
		{"stride2", []float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6, 1.1, 1.3, 0.45, 0.15, 0.95, -0.2, 0.35}, []int{1, 1, 4, 4}, []int{2, 2}, []int{2, 2}, 0, 0},
		{"pad1stride1", []float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6}, []int{1, 1, 3, 3}, []int{2, 2}, nil, 1, 0},
		{"dilation2", []float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6, -0.1, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 0.05, 0.15, 0.25, 0.35, 0.11, 0.22, 0.33, 0.44, 0.66}, []int{1, 1, 5, 5}, []int{2, 2}, []int{2, 2}, 0, 2},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := fdLeafT(tt.data, tt.size...)
			runFDAll(t, tt.name, []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return MaxPool2d(ls[0], tt.kernel, tt.stride, tt.pad, tt.dil)
			})
		})
	}
}

func TestAvgPool2dForward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
	withPad, err := AvgPool2d(x, []int{2, 2}, []int{1, 1}, 1, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(withPad.Data(), []float64{0.25, 0.75, 0.5, 1, 2.5, 1.5, 0.75, 1.75, 1}, 1e-12) {
		t.Fatalf("avgpool include-pad %v", withPad.Data())
	}
	noPad, _ := AvgPool2d(x, []int{2, 2}, []int{1, 1}, 1, 0, false)
	if !approxF(noPad.Data(), []float64{1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4}, 1e-12) {
		t.Fatalf("avgpool exclude-pad %v", noPad.Data())
	}
}

func TestFDAvgPool2d(t *testing.T) {
	data := []float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6}
	leafFor := func() *Tensor[float64] { return fdLeafT(data, 1, 1, 3, 3) }
	t.Run("includePad", func(t *testing.T) {
		runFDAll(t, "avgIncludePad", []*Tensor[float64]{leafFor()}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AvgPool2d(ls[0], []int{2, 2}, []int{1, 1}, 1, 0, true)
		})
	})
	t.Run("excludePad", func(t *testing.T) {
		runFDAll(t, "avgExcludePad", []*Tensor[float64]{leafFor()}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AvgPool2d(ls[0], []int{2, 2}, []int{1, 1}, 1, 0, false)
		})
	})
	t.Run("stride2", func(t *testing.T) {
		runFDAll(t, "avgStride2", []*Tensor[float64]{leafFor()}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AvgPool2d(ls[0], []int{2, 2}, []int{2, 2}, 0, 0, true)
		})
	})
}

func TestAdaptivePool2d(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
	avg, err := AdaptiveAvgPool2d(x, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(avg.Shape(), []int{1, 1, 1, 2}) || !approxF(avg.Data(), []float64{2, 3}, 1e-12) {
		t.Fatalf("adaptive avg %v shape %v", avg.Data(), avg.Shape())
	}
	mx, _ := AdaptiveMaxPool2d(x, 1, 2)
	if !approxF(mx.Data(), []float64{3, 4}, 1e-12) {
		t.Fatalf("adaptive max %v", mx.Data())
	}
	avg2, _ := AdaptiveAvgPool2d(x, 2, 1)
	if !approxF(avg2.Data(), []float64{1.5, 3.5}, 1e-12) {
		t.Fatalf("adaptive avg rows %v", avg2.Data())
	}
}

func TestFDAdaptivePool2d(t *testing.T) {
	data := []float64{0.1, 0.9, 0.3, 0.4, 0.2, 0.8, 0.7, 0.5, 0.6}
	t.Run("avg", func(t *testing.T) {
		a := fdLeafT(data, 1, 1, 3, 3)
		runFDAll(t, "adaptiveAvg", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AdaptiveAvgPool2d(ls[0], 2, 2)
		})
	})
	t.Run("max", func(t *testing.T) {
		a := fdLeafT(data, 1, 1, 3, 3)
		runFDAll(t, "adaptiveMax", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AdaptiveMaxPool2d(ls[0], 2, 2)
		})
	})
}

func TestPool2dErrors(t *testing.T) {
	x1, _ := New([]float64{1}, 1, 1, 1, 1)
	if _, err := MaxPool2d(x1, []int{2, 2}, nil, 0, 0); err == nil {
		t.Fatal("max_pool output size <1 must error")
	}
	if _, err := AvgPool2d(x1, []int{2, 2}, nil, 0, 0, true); err == nil {
		t.Fatal("avg_pool output size <1 must error")
	}
	if _, err := MaxPool2d(x1, []int{2, 2}, nil, 2, 0); err == nil {
		t.Fatal("padding too large must error")
	}
	x3, _ := New([]float64{1, 2, 3}, 1, 1, 3)
	if _, err := MaxPool2d(x3, []int{1, 1}, nil, 0, 0); err == nil {
		t.Fatal("non-4D input must error")
	}
	if _, err := MaxPool2d(x1, []int{1}, nil, 0, 0); err == nil {
		t.Fatal("bad kernel length must error")
	}
	if _, err := AdaptiveAvgPool2d(x3, 1, 1); err == nil {
		t.Fatal("adaptive non-4D must error")
	}
	if _, err := AdaptiveMaxPool2d(x1, 0, 1); err == nil {
		t.Fatal("adaptive zero output must error")
	}
}
