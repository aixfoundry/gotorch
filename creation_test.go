package gotorch

import (
	"errors"
	"slices"
	"testing"
)

func TestArange(t *testing.T) {
	t.Run("f64 unit step", func(t *testing.T) {
		x, err := Arange[float64](0, 5, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(x.Data(), []float64{0, 1, 2, 3, 4}, 1e-9) || len(x.Shape()) != 1 || x.Shape()[0] != 5 {
			t.Fatalf("got %v shape %v", x.Data(), x.Shape())
		}
	})
	t.Run("f32 fractional step", func(t *testing.T) {
		x, err := Arange[float32](1, 2, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(x.Data(), []float32{1, 1.5}, 1e-6) {
			t.Fatalf("got %v", x.Data())
		}
	})
	t.Run("i64 step", func(t *testing.T) {
		x, err := Arange[int64](0, 10, 3)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(x.Data(), []int64{0, 3, 6, 9}) {
			t.Fatalf("got %v", x.Data())
		}
	})
	t.Run("i64 negative step", func(t *testing.T) {
		x, err := Arange[int64](3, 0, -1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(x.Data(), []int64{3, 2, 1}) {
			t.Fatalf("got %v", x.Data())
		}
	})
	t.Run("zero step errors", func(t *testing.T) {
		if _, err := Arange[float64](0, 1, 0); err == nil {
			t.Fatal("step 0 must error")
		}
	})
}

func TestEye(t *testing.T) {
	tests := []struct {
		name string
		n, m int
		k    int
		want []float64
	}{
		{"3x3 main", 3, 3, 0, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}},
		{"3x4 above", 3, 4, 1, []float64{0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}},
		{"3x3 below", 3, 3, -1, []float64{0, 0, 0, 1, 0, 0, 0, 1, 0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			x, err := Eye[float64](tt.n, tt.m, tt.k)
			if err != nil {
				t.Fatal(err)
			}
			if !approxF(x.Data(), tt.want, 0) || x.Shape()[0] != tt.n || x.Shape()[1] != tt.m {
				t.Fatalf("got %v shape %v", x.Data(), x.Shape())
			}
		})
	}
	if _, err := Eye[float64](-1, 2, 0); err == nil {
		t.Fatal("negative eye size must error")
	}
}

func TestRNG(t *testing.T) {
	t.Run("rand reproducible", func(t *testing.T) {
		Seed(42)
		a, _ := Rand[float64](5)
		Seed(42)
		b, _ := Rand[float64](5)
		if !slices.Equal(a.Data(), b.Data()) {
			t.Fatalf("rand not reproducible: %v vs %v", a.Data(), b.Data())
		}
		for _, v := range a.Data() {
			if v < 0 || v >= 1 {
				t.Fatalf("rand value %v out of [0,1)", v)
			}
		}
	})
	t.Run("randn reproducible", func(t *testing.T) {
		Seed(7)
		a, _ := Randn[float32](4)
		Seed(7)
		b, _ := Randn[float32](4)
		if !slices.Equal(a.Data(), b.Data()) {
			t.Fatalf("randn not reproducible: %v vs %v", a.Data(), b.Data())
		}
	})
	t.Run("randint reproducible and bounded", func(t *testing.T) {
		Seed(3)
		a, err := Randint(2, 9, 20)
		if err != nil {
			t.Fatal(err)
		}
		Seed(3)
		b, _ := Randint(2, 9, 20)
		if !slices.Equal(a.Data(), b.Data()) {
			t.Fatalf("randint not reproducible: %v vs %v", a.Data(), b.Data())
		}
		for _, v := range a.Data() {
			if v < 2 || v >= 9 {
				t.Fatalf("randint value %d out of [2,9)", v)
			}
		}
		if _, err := Randint(5, 5); err == nil {
			t.Fatal("randint low>=high must error")
		}
	})
	t.Run("randperm reproducible permutation", func(t *testing.T) {
		Seed(11)
		a, err := RandPerm(10)
		if err != nil {
			t.Fatal(err)
		}
		Seed(11)
		b, _ := RandPerm(10)
		if !slices.Equal(a.Data(), b.Data()) {
			t.Fatalf("randperm not reproducible: %v vs %v", a.Data(), b.Data())
		}
		sorted := slices.Clone(a.Data())
		slices.Sort(sorted)
		for i, v := range sorted {
			if v != int64(i) {
				t.Fatalf("randperm is not a permutation: %v", a.Data())
			}
		}
		if _, err := RandPerm(-1); err == nil {
			t.Fatal("negative randperm must error")
		}
	})
}

// TestBatch10Creation linspace/logspace with boundary cases.
func TestBatch10Creation(t *testing.T) {
	t.Run("linspace", func(t *testing.T) {
		x, err := Linspace[float64](0, 1, 5)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(x.Data(), []float64{0, 0.25, 0.5, 0.75, 1}, 1e-12) {
			t.Fatalf("linspace %v", x.Data())
		}
		one, _ := Linspace[float64](2, 9, 1)
		if !approxF(one.Data(), []float64{2}, 0) {
			t.Fatalf("linspace steps=1 %v want [2]", one.Data())
		}
		same, _ := Linspace[float64](3, 3, 4)
		if !approxF(same.Data(), []float64{3, 3, 3, 3}, 0) {
			t.Fatalf("linspace start==stop %v", same.Data())
		}
	})
	t.Run("logspace", func(t *testing.T) {
		x, err := Logspace[float64](0, 2, 3, 10)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(x.Data(), []float64{1, 10, 100}, 1e-9) {
			t.Fatalf("logspace %v", x.Data())
		}
		one, _ := Logspace[float64](0, 5, 1, 2)
		if !approxF(one.Data(), []float64{1}, 1e-12) {
			t.Fatalf("logspace steps=1 %v want [1]", one.Data())
		}
		b2, _ := Logspace[float64](1, 3, 3, 2)
		if !approxF(b2.Data(), []float64{2, 4, 8}, 1e-12) {
			t.Fatalf("logspace base2 %v", b2.Data())
		}
	})
	t.Run("f32", func(t *testing.T) {
		x, err := Linspace[float32](0, 4, 3)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(x.Data(), []float32{0, 2, 4}, 1e-6) {
			t.Fatalf("linspace f32 %v", x.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := Linspace[float64](0, 1, 0); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("linspace steps=0 must error, got %v", err)
		}
		if _, err := Linspace[float64](0, 1, -2); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("linspace steps<0 must error, got %v", err)
		}
		if _, err := Logspace[float64](0, 1, 2, 0); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("logspace base=0 must error, got %v", err)
		}
		if _, err := Logspace[float64](0, 1, 2, -10); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("logspace base<0 must error, got %v", err)
		}
	})
}
