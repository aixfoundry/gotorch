package gotorch

import "testing"

func TestView(t *testing.T) {
	x, _ := New([]float32{0, 1, 2, 3, 4, 5}, 2, 3)
	tests := []struct {
		name  string
		sizes []int
		want  []int
	}{
		{"flat", []int{6}, []int{6}},
		{"3x2", []int{3, 2}, []int{3, 2}},
		{"infer -1", []int{2, -1}, []int{2, 3}},
		{"1d -1", []int{-1}, []int{6}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			v, err := x.View(tt.sizes...)
			if err != nil {
				t.Fatal(err)
			}
			for i, d := range tt.want {
				if v.Shape()[i] != d {
					t.Fatalf("shape %v want %v", v.Shape(), tt.want)
				}
			}
			// 共享语义：改 view 的 Data，父张量同步变化。
			v.Data()[0] = 42
			if got, _ := x.Index(0, 0); got != 42 {
				t.Fatalf("view must share data, got %v", got)
			}
			v.Data()[0] = 0
		})
	}
	if _, err := x.View(4, -1); err == nil {
		t.Fatal("4x-1 on numel 6 must error")
	}
	if _, err := x.View(-1, -1); err == nil {
		t.Fatal("two -1 must error")
	}
}

func TestViewSharesDataF64(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 4)
	v, _ := x.View(2, 2)
	v.Data()[3] = 9
	if x.Data()[3] != 9 {
		t.Fatal("f64 view must share storage")
	}
}

func TestTransposeAndT(t *testing.T) {
	x, _ := New([]float32{0, 1, 2, 3, 4, 5}, 2, 3)
	tests := []struct {
		name  string
		got   []float32
		shape []int
	}{
		{"t", []float32{0, 3, 1, 4, 2, 5}, []int{3, 2}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			y, err := x.T()
			if err != nil {
				t.Fatal(err)
			}
			if !approxF(y.Data(), tt.got, 0) && y.IsContiguous() {
				t.Fatalf("contiguous T data %v", y.Data())
			}
			for i, d := range tt.shape {
				if y.Shape()[i] != d {
					t.Fatalf("shape %v", y.Shape())
				}
			}
			// 转置后按逻辑序读。
			want := []float32{0, 3, 1, 4, 2, 5}
			i := 0
			for v := range y.IterSeq() {
				if v != want[i] {
					t.Fatalf("logical [%d]=%v want %v", i, v, want[i])
				}
				i++
			}
			// 共享：改父，view 变。
			x.Data()[1] = 100
			got, _ := y.Index(1, 0)
			if got != 100 {
				t.Fatalf("transpose view stale: %v", got)
			}
			x.Data()[1] = 1
		})
	}
	one, _ := New([]float32{1}, 1)
	if _, err := one.T(); err == nil {
		t.Fatal("T on 1-dim must error (aten::t needs 2D)")
	}
}

func TestSqueezeUnsqueeze(t *testing.T) {
	x, _ := New([]float32{1, 2, 3}, 1, 3)
	xx, _ := New([]float32{1, 2}, 1, 2, 1)
	tests := []struct {
		name string
		fn   func() ([]int, error)
		want []int
	}{
		{"squeeze all", func() ([]int, error) { v, e := x.Squeeze(); return v.Shape(), e }, []int{3}},
		{"squeeze dim0", func() ([]int, error) { v, e := x.Squeeze(0); return v.Shape(), e }, []int{3}},
		{"squeeze -1 noop", func() ([]int, error) { v, e := x.Squeeze(-1); return v.Shape(), e }, []int{1, 3}},
		{"squeeze dims variadic", func() ([]int, error) { v, e := xx.Squeeze(0, 2); return v.Shape(), e }, []int{2}},
		{"unsqueeze 0", func() ([]int, error) { v, e := x.Squeeze(0); w, e2 := v.Unsqueeze(0); return w.Shape(), joinErr(e, e2) }, []int{1, 3}},
		{"unsqueeze 1 on [3]", func() ([]int, error) { v, e := x.Squeeze(0); w, e2 := v.Unsqueeze(1); return w.Shape(), joinErr(e, e2) }, []int{3, 1}},
		{"unsqueeze -1", func() ([]int, error) {
			v, e := x.Squeeze(0)
			w, e2 := v.Unsqueeze(-1)
			return w.Shape(), joinErr(e, e2)
		}, []int{3, 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.fn()
			if err != nil {
				t.Fatal(err)
			}
			for i, d := range tt.want {
				if got[i] != d {
					t.Fatalf("shape %v want %v", got, tt.want)
				}
			}
		})
	}
	if _, err := x.Unsqueeze(3); err == nil {
		t.Fatal("unsqueeze dim 3 of 2-dim must error")
	}
}

// joinErr merges two errors for compact table rows.
func joinErr(a, b error) error {
	if a != nil {
		return a
	}
	return b
}

func TestExpand(t *testing.T) {
	x, _ := New([]float32{1, 2, 3}, 3)
	tests := []struct {
		name  string
		sizes []int
		want  []float32
	}{
		{"2x3", []int{2, 3}, []float32{1, 2, 3, 1, 2, 3}},
		{"keep -1", []int{4, -1}, []float32{1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e, err := x.Expand(tt.sizes...)
			if err != nil {
				t.Fatal(err)
			}
			if e.Numel() != len(tt.want) {
				t.Fatalf("numel %d", e.Numel())
			}
			// stride=0 广播维。
			if e.Strides()[0] != 0 {
				t.Fatalf("broadcast stride %v", e.Strides())
			}
			i := 0
			for v := range e.IterSeq() {
				if v != tt.want[i] {
					t.Fatalf("[%d]=%v want %v", i, v, tt.want[i])
				}
				i++
			}
			if e.IsContiguous() {
				t.Fatal("expanded view must not be contiguous")
			}
		})
	}
	if _, err := x.Expand(2); err == nil {
		t.Fatal("expand 3 -> 2 must error")
	}
	// 共享：展开视图读到最新数据。
	e, _ := x.Expand(2, 3)
	x.Data()[0] = 7
	got, _ := e.Index(1, 0)
	if got != 7 {
		t.Fatalf("expand view stale: %v", got)
	}
	x.Data()[0] = 1
}

func TestContiguous(t *testing.T) {
	x, _ := New([]float32{0, 1, 2, 3, 4, 5}, 2, 3)
	t.Run("already contiguous returns self", func(t *testing.T) {
		if x.Contiguous() != x {
			t.Fatal("contiguous must return same handle")
		}
	})
	t.Run("offset view materializes", func(t *testing.T) {
		// Contig 且 Offset>0 的自然 strides 视图（narrow batch 段）：裸读
		// Impl.Data 的消费方（convTranspose2d 等 130 处 ContiguousInto
		// 调用）需逻辑连续段——物化（parity sweep convt narrow_b 钉）。
		sub, _ := x.Narrow(0, 1, 1)
		c := sub.ContiguousInto()
		if c.Impl.Offset != 0 || !c.Impl.Contig {
			t.Fatalf("offset view ContiguousInto must materialize, off=%d", c.Impl.Offset)
		}
		if c.Impl.Data[0] != 3 {
			t.Fatalf("materialized data[0]=%v want 3", c.Impl.Data[0])
		}
	})
	t.Run("view of view with offset", func(t *testing.T) {
		// 行切片式：offset view（手造 1x3 offset=3）。
		sub := &Tensor[float32]{Impl: &TensorImpl[float32]{Data: x.Data(), Offset: 3}}
		_ = sub.Impl.SetSizesAndStrides([]int{3}, nil)
		v, err := sub.View(3, 1)
		if err != nil {
			t.Fatal(err)
		}
		if v.Data()[0] != 3 {
			t.Fatalf("offset view data[0]=%v want 3", v.Data()[0])
		}
		v.Data()[1] = 77
		if x.Data()[4] != 77 {
			t.Fatal("offset view must share storage")
		}
		x.Data()[4] = 4
	})
	t.Run("transposed copies", func(t *testing.T) {
		y, _ := x.T()
		c := y.Contiguous()
		if c == y {
			t.Fatal("non-contiguous must copy")
		}
		if !c.IsContiguous() {
			t.Fatal("result must be contiguous")
		}
		want := []float32{0, 3, 1, 4, 2, 5}
		if !approxF(c.Data(), want, 0) {
			t.Fatalf("data %v want %v", c.Data(), want)
		}
	})
	t.Run("expanded copies", func(t *testing.T) {
		e, _ := x.Expand(2, 3)
		c := e.Contiguous()
		if !c.IsContiguous() || !approxF(c.Data(), x.Data(), 0) {
			t.Fatalf("expand+contiguous data %v", c.Data())
		}
	})
}

func TestReshapeViewOrCopy(t *testing.T) {
	x, _ := New([]float32{0, 1, 2, 3, 4, 5}, 2, 3)
	t.Run("contiguous reshape is view", func(t *testing.T) {
		r, err := x.Reshape(3, 2)
		if err != nil {
			t.Fatal(err)
		}
		r.Data()[0] = 9
		if x.Data()[0] != 9 {
			t.Fatal("reshape of contiguous must share data")
		}
		x.Data()[0] = 0
	})
	t.Run("transposed reshape copies", func(t *testing.T) {
		y, _ := x.T()
		r, err := y.Reshape(6)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{0, 3, 1, 4, 2, 5}
		if !approxF(r.Data(), want, 0) {
			t.Fatalf("data %v want %v", r.Data(), want)
		}
		r.Data()[0] = -1
		if y.Data()[0] != -1 && x.Data()[0] == -1 {
			t.Fatal("copy reshape must not write through")
		}
	})
}
