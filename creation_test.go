package gotorch

import (
	"errors"
	"math"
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

func f64X(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func i64X(t *testing.T, data []int64, size ...int) *Tensor[int64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func TestBinomialStats(t *testing.T) {
	// torch's binomial is stochastic; pin distribution statistics + repro.
	Seed(7)
	counts := fdLeafT([]float64{20, 20, 20}, 3)
	probs := fdLeafT([]float64{0.1, 0.5, 0.9}, 3)
	s1, err := counts.Binomial(probs)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{2, 10, 18}
	for i := range 3 {
		if math.Abs(asFloat64(s1.Impl.Data[i])-want[i]) > 5 {
			t.Fatalf("binomial mean[%d] %v far from %v", i, s1.Impl.Data[i], want[i])
		}
	}
	Seed(7)
	s2, _ := counts.Binomial(probs)
	if !slices.Equal(s1.Impl.Data, s2.Impl.Data) {
		t.Fatalf("binomial not reproducible under Seed: %v vs %v", s1.Impl.Data, s2.Impl.Data)
	}
	// support bound
	for _, v := range s1.Impl.Data {
		if v < 0 || v > 20 {
			t.Fatalf("binomial sample %v outside [0,20]", v)
		}
	}
	// p=0/1 corners (torch: n draws with p=0 give 0, p=1 give n)
	z, _ := f64X(t, []float64{5}, 1).Binomial(f64X(t, []float64{0}, 1))
	if z.Impl.Data[0] != 0 {
		t.Fatalf("p=0 gave %v", z.Impl.Data[0])
	}
	o, _ := f64X(t, []float64{5}, 1).Binomial(f64X(t, []float64{1}, 1))
	if o.Impl.Data[0] != 5 {
		t.Fatalf("p=1 gave %v", o.Impl.Data[0])
	}
	// broadcasting (torch: (5,) vs (2,) -> (2,))
	bc, err := f64X(t, []float64{5}, 1).Binomial(f64X(t, []float64{0.5, 0.5}, 2))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bc.Shape(), []int{2}) {
		t.Fatalf("binomial broadcast shape %v", bc.Shape())
	}
	// error paths: negative count, p outside [0,1]
	if _, err := f64X(t, []float64{-1}, 1).Binomial(f64X(t, []float64{0.5}, 1)); err == nil {
		t.Fatal("negative count must error")
	}
	if _, err := f64X(t, []float64{1}, 1).Binomial(f64X(t, []float64{1.5}, 1)); err == nil {
		t.Fatal("p>1 must error")
	}
}

func TestNormalForms(t *testing.T) {
	// Statistical pin: N(10, 2), 4000 samples.
	Seed(42)
	std := f64X(t, []float64{2}, 1)
	n, err := Normal[float64](f64X(t, []float64{10}, 1), std, 4000)
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for _, v := range n.Impl.Data {
		sum += v
	}
	mean := sum / 4000
	if math.Abs(mean-10) > 0.3 {
		t.Fatalf("normal mean %v far from 10", mean)
	}
	// std tensor broadcast against mean (torch: (2,) mean vs scalar-ish (1,) std -> (2,))
	Seed(1)
	mb := f64X(t, []float64{0, 100}, 2)
	nb, err := Normal(mb, f64X(t, []float64{1}, 1))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(nb.Shape(), []int{2}) {
		t.Fatalf("normal broadcast shape %v", nb.Shape())
	}
	// scalar-default forms: mean nil => 0
	Seed(2)
	nz, err := Normal[float64](nil, f64X(t, []float64{1}, 1), 100)
	if err != nil {
		t.Fatal(err)
	}
	var m2 float64
	for _, v := range nz.Impl.Data {
		m2 += v
	}
	if math.Abs(m2/100) > 0.3 {
		t.Fatalf("normal default mean %v", m2/100)
	}
	// reproducibility
	Seed(3)
	r1, _ := Normal[float64](nil, nil, 10)
	Seed(3)
	r2, _ := Normal[float64](nil, nil, 10)
	if !slices.Equal(r1.Impl.Data, r2.Impl.Data) {
		t.Fatal("normal not reproducible under Seed")
	}
	// error: negative std (tensor form, torch: "normal expects std >= 0.0")
	if _, err := Normal(f64X(t, []float64{0, 0}, 2), f64X(t, []float64{1, -2}, 2)); err == nil {
		t.Fatal("negative std must error")
	}
}

func TestRandintLikeAndErrors(t *testing.T) {
	Seed(11)
	like := f64X(t, make([]float64, 12), 3, 4)
	r, err := RandintLike(like, 2, 7)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Shape(), []int{3, 4}) {
		t.Fatalf("randint_like shape %v", r.Shape())
	}
	for _, v := range r.Impl.Data {
		if v < 2 || v >= 7 {
			t.Fatalf("randint value %d outside [2,7)", v)
		}
	}
	// reproducibility through the shared RNG
	Seed(11)
	r2, _ := RandintLike(like, 2, 7)
	if !slices.Equal(r.Impl.Data, r2.Impl.Data) {
		t.Fatal("randint_like not reproducible")
	}
	// empty interval errors (torch: "random_ expects 'from' to be less than 'to'")
	if _, err := RandintLike(like, 3, 3); err == nil {
		t.Fatal("low==high must error")
	}
	if _, err := RandintLike(like, 5, 2); err == nil {
		t.Fatal("low>high must error")
	}
}

func TestLinspaceOutLogspaceBase(t *testing.T) {
	// out= form matches the existing Linspace values (torch [2,6,10]).
	dst, _ := Zeros[float64](3)
	got, err := LinspaceOut[float64](dst, 2, 10, 3)
	if err != nil {
		t.Fatal(err)
	}
	if got != dst {
		t.Fatal("LinspaceOut must write into dst")
	}
	if !approxF(dst.Data(), []float64{2, 6, 10}, 1e-12) {
		t.Fatalf("linspace out %v", dst.Data())
	}
	// steps=1 => [start] (torch linspace(1,2,1) == [1])
	d1, _ := Zeros[float64](1)
	if _, err := LinspaceOut(d1, 1, 2, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(d1.Data(), []float64{1}, 1e-12) {
		t.Fatalf("linspace steps=1 %v", d1.Data())
	}
	// steps<0 errors; steps=0 errors in this repo (torch allows empty — a
	// documented divergence kept consistent with the existing Linspace lane)
	if _, err := LinspaceOut[float64](nil, 0, 1, -1); err == nil {
		t.Fatal("linspace steps<0 must error")
	}
	// LogspaceBase base=2 (torch logspace(0,2,3,base=2) = [1,2,4])
	lb, err := LogspaceBase[float64](nil, 0, 2, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(lb.Data(), []float64{1, 2, 4}, 1e-12) {
		t.Fatalf("logspace base 2 %v", lb.Data())
	}
	// base default 10 equivalent (torch logspace(0,2,3) = [1,10,100])
	l10, _ := LogspaceBase[float64](nil, 0, 2, 3, 10)
	if !approxF(l10.Data(), []float64{1, 10, 100}, 1e-12) {
		t.Fatalf("logspace base 10 %v", l10.Data())
	}
	// steps=1 => [base**start] (torch logspace(0,2,1) = [1])
	l1, _ := LogspaceBase[float64](nil, 0, 2, 1, 10)
	if !approxF(l1.Data(), []float64{1}, 1e-12) {
		t.Fatalf("logspace steps=1 %v", l1.Data())
	}
	if _, err := LogspaceBase[float64](nil, 0, 2, 3, 0); err == nil {
		t.Fatal("logspace base 0 must error")
	}
	// dual form consistency: out into preallocated buffer
	dl, _ := Zeros[float64](3)
	got2, err := LogspaceBase(dl, 0, 2, 3, 2)
	if err != nil || got2 != dl || !approxF(dl.Data(), []float64{1, 2, 4}, 1e-12) {
		t.Fatalf("logspace out form: %v %v", got2 != dl, dl.Data())
	}
}

func TestLinspaceTLogspaceTPinned(t *testing.T) {
	// torch.linspace(torch.tensor(2.), torch.tensor(10.), 3) = [2,6,10]
	s := f64X(t, []float64{2}, 1)
	e := f64X(t, []float64{10}, 1)
	ls, err := LinspaceT[float64](s, e, 3)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ls.Data(), []float64{2, 6, 10}, 1e-12) || !slices.Equal(ls.Shape(), []int{3}) {
		t.Fatalf("linspaceT %v %v", ls.Data(), ls.Shape())
	}
	// 0-dim form
	ls0, err := LinspaceT(f64X(t, []float64{2}), f64X(t, []float64{10}), 3)
	if err != nil || !approxF(ls0.Data(), []float64{2, 6, 10}, 1e-12) {
		t.Fatalf("linspaceT 0-dim %v", ls0.Data())
	}
	// steps=1 → [start] (torch [5.])
	ls1, _ := LinspaceT[float64](f64X(t, []float64{5}, 1), f64X(t, []float64{9}, 1), 1)
	if !approxF(ls1.Data(), []float64{5}, 1e-12) {
		t.Fatalf("linspaceT steps=1 %v", ls1.Data())
	}
	// method form
	lm, err := s.LinspaceT(e, 3)
	if err != nil || !approxF(lm.Data(), []float64{2, 6, 10}, 1e-12) {
		t.Fatalf("linspaceT method %v", lm.Data())
	}
	// int64 bounds are Tensor-int64-admissible via the method form (torch
	// linspace(int64 0-dim tensors) works); the pkg-level Float form covers
	// float bounds.
	li, err := i64X(t, []int64{2}, 1).LinspaceT(i64X(t, []int64{10}, 1), 3)
	if err != nil {
		t.Fatal(err)
	}
	if li.Data()[0] != 2 || li.Data()[1] != 6 || li.Data()[2] != 10 {
		t.Fatalf("linspaceT int64 %v", li.Data())
	}
	// numel != 1 errors (torch: "linspace only supports 0-dimensional start
	// and end tensors")
	if _, err := LinspaceT[float64](f64X(t, []float64{2, 3}, 2), e, 3); err == nil {
		t.Fatal("linspaceT multi-elem start must error")
	}
	if _, err := LinspaceT[float64](s, f64X(t, []float64{2, 3}, 2), 3); err == nil {
		t.Fatal("linspaceT multi-elem end must error")
	}
	// logspace: torch.logspace(torch.tensor(0.), torch.tensor(2.), 3, base=2) = [1,2,4]
	lo, err := LogspaceT[float64](f64X(t, []float64{0}, 1), f64X(t, []float64{2}, 1), 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(lo.Data(), []float64{1, 2, 4}, 1e-12) {
		t.Fatalf("logspaceT base2 %v", lo.Data())
	}
	// default base 10 (torch [1,10,100])
	l10, _ := LogspaceT(f64X(t, []float64{0}, 1), f64X(t, []float64{2}, 1), 3, 10)
	if !approxF(l10.Data(), []float64{1, 10, 100}, 1e-12) {
		t.Fatalf("logspaceT base10 %v", l10.Data())
	}
	lm2, err := f64X(t, []float64{0}, 1).LogspaceT(f64X(t, []float64{2}, 1), 3, 2)
	if err != nil || !approxF(lm2.Data(), []float64{1, 2, 4}, 1e-12) {
		t.Fatalf("logspaceT method %v", lm2.Data())
	}
	if _, err := LogspaceT[float64](f64X(t, []float64{0, 1}, 2), f64X(t, []float64{2}, 1), 3, 2); err == nil {
		t.Fatal("logspaceT multi-elem start must error")
	}
	if _, err := LogspaceT[float64](f64X(t, []float64{0}, 1), f64X(t, []float64{2}, 1), 3, 0); err == nil {
		t.Fatal("logspaceT base 0 must error")
	}
}

func TestRandintTStats(t *testing.T) {
	// torch.randint(torch.tensor(2), torch.tensor(7), (3,)) int64 samples
	Seed(21)
	r, err := RandintT(i64X(t, []int64{2}, 1), i64X(t, []int64{7}, 1), 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Shape(), []int{3, 4}) {
		t.Fatalf("randintT shape %v", r.Shape())
	}
	var sum float64
	for _, v := range r.Impl.Data {
		if v < 2 || v >= 7 {
			t.Fatalf("randint value %d outside [2,7)", v)
		}
		sum += float64(v)
	}
	mean := sum / 12
	if math.Abs(mean-4.5) > 2.0 { // wide: support [2,6], mean 4
		t.Fatalf("randintT mean %v far from 4.5", mean)
	}
	// reproducible via rootRand
	Seed(21)
	r2, _ := RandintT(i64X(t, []int64{2}, 1), i64X(t, []int64{7}, 1), 3, 4)
	if !slices.Equal(r.Impl.Data, r2.Impl.Data) {
		t.Fatal("randintT not reproducible")
	}
	// method form
	rm, err := i64X(t, []int64{2}, 1).RandintT(i64X(t, []int64{7}, 1), 2)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range rm.Impl.Data {
		if v < 2 || v >= 7 {
			t.Fatalf("randintT method value %d", v)
		}
	}
	// error paths: multi-element bounds (torch: TypeError — only 0-dim
	// tensor bounds admitted)
	if _, err := RandintT(i64X(t, []int64{2, 3}, 2), i64X(t, []int64{7}, 1), 2); err == nil {
		t.Fatal("randintT multi-elem low must error")
	}
	if _, err := RandintT(i64X(t, []int64{2}, 1), i64X(t, []int64{7, 8}, 2), 2); err == nil {
		t.Fatal("randintT multi-elem high must error")
	}
	// empty interval (torch randint low>=high raises)
	if _, err := RandintT(i64X(t, []int64{7}, 1), i64X(t, []int64{2}, 1), 2); err == nil {
		t.Fatal("randintT low>=high must error")
	}
	// RandintLikeT: same shape as like (bounds must share like's dtype T)
	like := f64X(t, make([]float64, 6), 2, 3)
	rl, err := RandintLikeT(like, f64X(t, []float64{0}, 1), f64X(t, []float64{5}, 1))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rl.Shape(), []int{2, 3}) {
		t.Fatalf("randint_likeT shape %v", rl.Shape())
	}
	for _, v := range rl.Impl.Data {
		if v < 0 || v >= 5 {
			t.Fatalf("randint_like value %d outside [0,5)", v)
		}
	}
}

func zeroT[T DType](t *testing.T, n ...int) *Tensor[T] {
	t.Helper()
	z, err := Zeros[T](n...)
	if err != nil {
		t.Fatal(err)
	}
	return z
}

func TestCauchyGeometricLogNormalStats(t *testing.T) {
	// cauchy_: quantiles q = median + sigma*tan(pi*(q-0.5)) — torch pinned
	// 1±2 for median=1 sigma=2 quartiles.
	Seed(31)
	c, _ := Zeros[float64](200000)
	if _, err := c.Cauchy_(1.0, 2.0); err != nil {
		t.Fatal(err)
	}
	sorted := append([]float64(nil), c.Data()...)
	slices.Sort(sorted)
	q := func(p float64) float64 { return sorted[int(p*float64(len(sorted)-1))] }
	if math.Abs(q(0.25)+1) > 0.2 || math.Abs(q(0.5)-1) > 0.1 || math.Abs(q(0.75)-3) > 0.2 {
		t.Fatalf("cauchy_ quartiles %v %v %v want -1/1/3", q(0.25), q(0.5), q(0.75))
	}
	// error path: sigma <= 0 (torch: "cauchy_ expects sigma > 0.0, but found sigma=-1")
	if _, err := zeroT[float64](t, 3).Cauchy_(0, -1); err == nil {
		t.Fatal("cauchy_ sigma<0 must error")
	}
	if _, err := zeroT[float64](t, 3).Cauchy_(0, 0); err == nil {
		t.Fatal("cauchy_ sigma=0 must error")
	}
	// geometric_: support {1,...}, mean 1/p (torch pinned: min 1, mean 1/p)
	Seed(41)
	g, _ := Zeros[int64](200000)
	if _, err := g.Geometric_(0.3); err != nil {
		t.Fatal(err)
	}
	var gsum float64
	gmin := int64(1 << 62)
	for _, v := range g.Data() {
		gsum += float64(v)
		gmin = min(gmin, v)
	}
	if gmin < 1 {
		t.Fatalf("geometric_ min %d below 1", gmin)
	}
	if gm := gsum / 200000; math.Abs(gm-1.0/0.3) > 0.15 {
		t.Fatalf("geometric_ mean %v far from %v", gm, 1.0/0.3)
	}
	// p=0.9 spot check (torch mean 1.111)
	Seed(42)
	g9z, _ := Zeros[int64](100000)
	g9, _ := g9z.Geometric_(0.9)
	var s9 float64
	for _, v := range g9.Data() {
		s9 += float64(v)
	}
	if m9 := s9 / 100000; math.Abs(m9-1.0/0.9) > 0.05 {
		t.Fatalf("geometric_ p=0.9 mean %v far from %v", m9, 1.0/0.9)
	}
	// error paths: p outside (0,1) (torch: "geometric_ expects p to be in (0, 1)")
	if _, err := zeroT[int64](t, 3).Geometric_(0); err == nil {
		t.Fatal("geometric_ p=0 must error")
	}
	if _, err := zeroT[int64](t, 3).Geometric_(1); err == nil {
		t.Fatal("geometric_ p=1 must error")
	}
	if _, err := zeroT[int64](t, 3).Geometric_(1.5); err == nil {
		t.Fatal("geometric_ p>1 must error")
	}
	// bool rejected (torch: "geometric_cpu not implemented for Bool")
	if _, err := zeroT[bool](t, 3).Geometric_(0.5); err == nil {
		t.Fatal("geometric_ bool must error")
	}
	// log_normal_: mean exp(mean+std²/2), median exp(mean) (torch pinned)
	Seed(51)
	ln, _ := Zeros[float64](200000)
	if _, err := ln.LogNormal_(0.5, 1.0); err != nil {
		t.Fatal(err)
	}
	ls := append([]float64(nil), ln.Data()...)
	slices.Sort(ls)
	var lsum float64
	for _, v := range ls {
		lsum += v
	}
	if m := lsum / 200000; math.Abs(m-math.Exp(1.0)) > 0.15 {
		t.Fatalf("log_normal_ mean %v far from %v", m, math.Exp(1.0))
	}
	if med := ls[100000]; math.Abs(med-math.Exp(0.5)) > 0.1 {
		t.Fatalf("log_normal_ median %v far from %v", med, math.Exp(0.5))
	}
	for _, v := range ls[:10] {
		if v <= 0 {
			t.Fatalf("log_normal_ sample %v <= 0", v)
		}
	}
	// error path: std <= 0 (torch: "log_normal_ expects std > 0.0")
	if _, err := zeroT[float64](t, 3).LogNormal_(0, -1); err == nil {
		t.Fatal("log_normal_ std<0 must error")
	}
	if _, err := zeroT[float64](t, 3).LogNormal_(0, 0); err == nil {
		t.Fatal("log_normal_ std=0 must error")
	}
	// int64 rejected (continuous distributions)
	if _, err := zeroT[int64](t, 3).Cauchy_(0, 1); err == nil {
		t.Fatal("cauchy_ int64 must error")
	}
	if _, err := zeroT[int64](t, 3).LogNormal_(0, 1); err == nil {
		t.Fatal("log_normal_ int64 must error")
	}
	// graph guard (inplace family convention)
	if _, err := fdLeafT([]float64{0, 0}, 2).Cauchy_(0, 1); err == nil {
		t.Fatal("cauchy_ on grad tensor must error")
	}
	if _, err := fdLeafT([]float64{0, 0}, 2).LogNormal_(0, 1); err == nil {
		t.Fatal("log_normal_ on grad tensor must error")
	}
	if _, err := fdLeafT([]float64{0, 0}, 2).Geometric_(0.5); err == nil {
		t.Fatal("geometric_ on grad tensor must error")
	}
	// reproducibility under Seed
	Seed(61)
	z1, _ := Zeros[float64](100)
	a1, _ := z1.Cauchy_(0, 1)
	Seed(61)
	z2, _ := Zeros[float64](100)
	a2, _ := z2.Cauchy_(0, 1)
	if !slices.Equal(a1.Data(), a2.Data()) {
		t.Fatal("cauchy_ not reproducible")
	}
}

func TestRandintLowVariants(t *testing.T) {
	Seed(42)
	r, err := RandintLow(10, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Shape(), []int{3, 4}) {
		t.Fatalf("randint_low shape %v", r.Shape())
	}
	for _, v := range r.Impl.Data {
		if v < 0 || v >= 10 {
			t.Fatalf("randint_low value %d outside [0,10)", v)
		}
	}
	Seed(42)
	r2, _ := RandintLow(10, 3, 4)
	if !slices.Equal(r.Impl.Data, r2.Impl.Data) {
		t.Fatal("randint_low not reproducible")
	}
	like := f64X(t, make([]float64, 6), 2, 3)
	rl, err := RandintLikeLow(like, 5)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rl.Shape(), []int{2, 3}) {
		t.Fatalf("randint_like_low shape %v", rl.Shape())
	}
	for _, v := range rl.Impl.Data {
		if v < 0 || v >= 5 {
			t.Fatalf("randint_like_low value %d outside [0,5)", v)
		}
	}
	// empty interval（torch: random_ expects 'from' < 'to'）
	if _, err := RandintLow(0, 3); err == nil {
		t.Fatal("randint_low high=0 must error")
	}
	if _, err := RandintLikeLow(like, 0); err == nil {
		t.Fatal("randint_like_low high=0 must error")
	}
}

// BlockDiag — 0-D/1-D/2-D 钉值；3-D 报错（torch pin）。

func TestBlockDiag(t *testing.T) {
	t.Run("1dAnd2d", func(t *testing.T) {
		a, _ := New([]float64{1, 2}, 2)
		b, _ := New([]float64{3, 4, 5, 6}, 2, 2)
		out, err := BlockDiag(a, b)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 4, 0, 0, 5, 6}
		if !slices.Equal(out.Shape(), []int{4, 4}) || !appx(out.Data(), want, 0) {
			t.Fatalf("block_diag %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("0d", func(t *testing.T) {
		a, _ := New([]float64{7}) // 0-D
		b, _ := New([]float64{1, 2}, 2)
		out, err := BlockDiag(a, b)
		if err != nil {
			t.Fatal(err)
		}
		// torch pin: [[7,0,0],[0,1,0],[0,0,2]].
		want := []float64{7, 0, 0, 0, 1, 0, 0, 0, 2}
		if !slices.Equal(out.Shape(), []int{3, 3}) || !appx(out.Data(), want, 0) {
			t.Fatalf("0d %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("3dErrors", func(t *testing.T) {
		b3, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
		if _, err := BlockDiag(b3); err == nil {
			t.Fatal("3-D input must error (torch pin)")
		}
	})
	t.Run("nonSquare2d", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		out, err := BlockDiag(a)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 3}) || !appx(out.Data(), []float64{1, 2, 3, 4, 5, 6}, 0) {
			t.Fatalf("non-square %v %v", out.Shape(), out.Data())
		}
	})
}

// CartesianProd — torch 钉值：空集 -> [0,n]，dtype 必须一致（编译期 T 保证），
// 2-D 输入报错。

func TestCartesianProd(t *testing.T) {
	t.Run("pairs", func(t *testing.T) {
		a, _ := New([]float64{1, 2}, 2)
		b, _ := New([]float64{3, 4, 5}, 3)
		out, err := CartesianProd(a, b)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 3, 1, 4, 1, 5, 2, 3, 2, 4, 2, 5}
		if !slices.Equal(out.Shape(), []int{6, 2}) || !appx(out.Data(), want, 0) {
			t.Fatalf("cartesian %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("singleInputRank1", func(t *testing.T) {
		// torch pin: 单输入返回 1-D。
		a, _ := New([]float64{1, 2, 3}, 3)
		out, err := CartesianProd(a)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{3}) || !appx(out.Data(), []float64{1, 2, 3}, 0) {
			t.Fatalf("single %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("threeInputsInt", func(t *testing.T) {
		a, _ := New([]int64{1, 2}, 2)
		b, _ := New([]int64{3, 4}, 2)
		c, _ := New([]int64{5, 6}, 2)
		out, err := CartesianProd(a, b, c)
		if err != nil {
			t.Fatal(err)
		}
		want := []int64{1, 3, 5, 1, 3, 6, 1, 4, 5, 1, 4, 6, 2, 3, 5, 2, 3, 6, 2, 4, 5, 2, 4, 6}
		if !slices.Equal(out.Shape(), []int{8, 3}) || !slices.Equal(out.Data(), want) {
			t.Fatalf("int %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("emptySet", func(t *testing.T) {
		// torch pin: 任一空输入 -> [0, n]。
		a, _ := New([]float64{1, 2}, 2)
		e, _ := New([]float64{}, 0)
		out, err := CartesianProd(a, e)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{0, 2}) || len(out.Data()) != 0 {
			t.Fatalf("empty %v", out.Shape())
		}
	})
	t.Run("errors", func(t *testing.T) {
		a2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		b, _ := New([]float64{1, 2}, 2)
		if _, err := CartesianProd(a2, b); err == nil {
			t.Fatal("2-D input must error")
		}
		d0, _ := New([]float64{1}) // 0-D
		if _, err := CartesianProd(d0, b); err == nil {
			t.Fatal("0-D input must error (torch pin)")
		}
	})
}

// Combinations — torch 钉值：r>n 与 r=0 返回空张量（不报错）。

func TestCombinations(t *testing.T) {
	t.Run("r2", func(t *testing.T) {
		x, _ := New([]int64{1, 2, 3}, 3)
		out, err := Combinations(x, 2)
		if err != nil {
			t.Fatal(err)
		}
		want := []int64{1, 2, 1, 3, 2, 3}
		if !slices.Equal(out.Shape(), []int{3, 2}) || !slices.Equal(out.Data(), want) {
			t.Fatalf("comb %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("floatsR1", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3}, 3)
		out, err := Combinations(x, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{3, 1}) {
			t.Fatalf("r1 %v", out.Shape())
		}
	})
	t.Run("rGreaterThanN", func(t *testing.T) {
		// torch pin: r>n 返回空张量 [0]，不报错。
		x, _ := New([]int64{1, 2}, 2)
		out, err := Combinations(x, 3)
		if err != nil {
			t.Fatal(err)
		}
		if len(out.Data()) != 0 {
			t.Fatalf("r>n %v", out.Data())
		}
	})
	t.Run("rZero", func(t *testing.T) {
		x, _ := New([]int64{1, 2}, 2)
		out, err := Combinations(x, 0)
		if err != nil {
			t.Fatal(err)
		}
		if len(out.Data()) != 0 {
			t.Fatalf("r=0 %v", out.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		x2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := Combinations(x2, 2); err == nil {
			t.Fatal("2-D input must error")
		}
	})
	t.Run("dualForm", func(t *testing.T) {
		x, _ := New([]int64{1, 2, 3, 4}, 4)
		f, err := x.Combinations(2)
		if err != nil {
			t.Fatal(err)
		}
		p, err := Combinations(x, 2)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(f.Data(), p.Data()) {
			t.Fatal("dual form mismatch")
		}
	})
}

// TestLinspaceMixedPins: 探针 linspace(0.5, tensor(2.5), 4) →
// [0.5,1.1666,1.8333,2.5]、steps=1 → [start]；rank-1 numel-1 界报
// "only supports 0-dimensional"。
func TestLinspaceMixedPins(t *testing.T) {
	e0, _ := New([]float64{2.5})
	s0, _ := New([]float64{0.5})
	a, err := LinspaceST(0.5, e0, 4)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Data(), []float64{0.5, 1.1666666666666665, 1.8333333333333335, 2.5}, 1e-12) {
		t.Fatalf("linspace ST %v", a.Data())
	}
	b, _ := LinspaceTS(s0, 2.5, 4)
	if !approxF(b.Data(), a.Data(), 0) {
		t.Fatalf("linspace TS %v", b.Data())
	}
	c, _ := LinspaceST(1.5, e0, 1)
	if !approxF(c.Data(), []float64{1.5}, 1e-12) {
		t.Fatalf("linspace steps1 %v", c.Data())
	}
	r1, _ := New([]float64{2.5}, 1)
	if _, err := LinspaceST(0.5, r1, 3); err == nil {
		t.Fatal("rank-1 end must error")
	}
	if _, err := LinspaceTS(r1, 2.5, 3); err == nil {
		t.Fatal("rank-1 start must error")
	}
	// out= 变体：写入 dst。
	dst := make([]float64, 4)
	dd, _ := tensorFrom(dst, []int{4})
	if _, err := LinspaceSTOut(dd, 0.5, e0, 4); err != nil {
		t.Fatal(err)
	}
	if !approxF(dd.Data(), a.Data(), 0) {
		t.Fatalf("linspace ST out %v", dd.Data())
	}
	dd2, _ := tensorFrom(make([]float64, 4), []int{4})
	if _, err := LinspaceTSOut(dd2, s0, 2.5, 4); err != nil {
		t.Fatal(err)
	}
	if !approxF(dd2.Data(), a.Data(), 0) {
		t.Fatalf("linspace TS out %v", dd2.Data())
	}
	// 方法形态。
	m, _ := s0.LinspaceTS(2.5, 4)
	if !approxF(m.Data(), a.Data(), 0) {
		t.Fatalf("linspace TS method %v", m.Data())
	}
}

// TestRandLikePins: 形状/值域统计断言（随机算子按惯例统计断言）。
func TestRandLikePins(t *testing.T) {
	Seed(42)
	x := mfF(t, []float64{0, 0, 0, 0, 0, 0}, 2, 3)
	r, err := x.RandLike()
	if err != nil || !slices.Equal(r.Shape(), []int{2, 3}) {
		t.Fatalf("rand_like %v err %v", r.Shape(), err)
	}
	for _, v := range r.Data() {
		if v < 0 || v >= 1 {
			t.Fatalf("rand_like out of [0,1): %v", r.Data())
		}
	}
	n, err := x.RandnLike()
	if err != nil || !slices.Equal(n.Shape(), []int{2, 3}) {
		t.Fatalf("randn_like %v err %v", n.Shape(), err)
	}
	var sum float64
	for _, v := range n.Data() {
		sum += v
	}
	mean := sum / 6
	if math.Abs(mean) > 1.5 {
		t.Fatalf("randn_like mean %v absurd", mean)
	}
	// 函数形态同形。
	rf, _ := RandLike(x)
	if !slices.Equal(rf.Shape(), []int{2, 3}) {
		t.Fatal("RandLike func shape")
	}
}

func TestMeshgridIJ(t *testing.T) {
	a := f64T(t, []float64{1, 2}, 2)
	b := f64T(t, []float64{10, 20, 30}, 3)
	gs, err := Meshgrid([]*Tensor[float64]{a, b})
	if err != nil {
		t.Fatal(err)
	}
	if len(gs) != 2 {
		t.Fatalf("meshgrid count %d", len(gs))
	}
	if !slices.Equal(gs[0].Shape(), []int{2, 3}) || !slices.Equal(gs[1].Shape(), []int{2, 3}) {
		t.Fatalf("meshgrid shapes %v %v", gs[0].Shape(), gs[1].Shape())
	}
	// ij: a varies along dim0, b along dim1.
	if !approxF(gs[0].Data(), []float64{1, 1, 1, 2, 2, 2}, 0) {
		t.Fatalf("ij a %v", gs[0].Data())
	}
	if !approxF(gs[1].Data(), []float64{10, 20, 30, 10, 20, 30}, 0) {
		t.Fatalf("ij b %v", gs[1].Data())
	}
}

// TestMeshgridXY checks the first-two-dims swap and explicit indexing.
func TestMeshgridXY(t *testing.T) {
	a := f64T(t, []float64{1, 2}, 2)
	b := f64T(t, []float64{10, 20, 30}, 3)
	gs, err := Meshgrid([]*Tensor[float64]{a, b}, "xy")
	if err != nil {
		t.Fatal(err)
	}
	// xy: out [3,2], a along dim1, b along dim0.
	if !slices.Equal(gs[0].Shape(), []int{3, 2}) {
		t.Fatalf("xy shape %v", gs[0].Shape())
	}
	if !approxF(gs[0].Data(), []float64{1, 2, 1, 2, 1, 2}, 0) {
		t.Fatalf("xy a %v", gs[0].Data())
	}
	if !approxF(gs[1].Data(), []float64{10, 10, 20, 20, 30, 30}, 0) {
		t.Fatalf("xy b %v", gs[1].Data())
	}
}

// TestMeshgridErrors covers empty input and bad indexing.
func TestMeshgridErrors(t *testing.T) {
	a := f64T(t, []float64{1}, 1)
	if _, err := Meshgrid([]*Tensor[float64]{}); err == nil {
		t.Fatal("empty input must error")
	}
	if _, err := Meshgrid([]*Tensor[float64]{a}, "yz"); err == nil {
		t.Fatal("bad indexing must error")
	}
	if _, err := Meshgrid([]*Tensor[float64]{f64T(t, []float64{1, 2, 3, 4}, 2, 2)}); err == nil {
		t.Fatal("non 1-D input must error")
	}
}
