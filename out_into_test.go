package gotorch

import (
	"errors"
	"math"
	"testing"
)

// TestOutIntoLogicalOrder: 非连续 src（转置视图）按逻辑序拷入（torch 探针钉：
// arange(12).view(3,4).t() 经 abs out= 得 [[0,4,8],[1,5,9],[2,6,10],[3,7,11]]
// bitwise；raw 存储序拷贝会得转置前的存储布局，此前为静默错值）。
func TestOutIntoLogicalOrder(t *testing.T) {
	src, err := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4).T()
	if err != nil {
		t.Fatal(err)
	}
	dst, err := Zeros[float64](4, 3)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := OutInto(dst, src); err != nil {
		t.Fatal(err)
	}
	want := []float64{0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11}
	for i, w := range want {
		if math.Float64bits(dst.Data()[i]) != math.Float64bits(w) {
			t.Fatalf("dst[%d]=%v want %v（逻辑序）", i, dst.Data()[i], w)
		}
	}

	// 连续 src：raw 路径逐位不变。
	c := f64T(t, []float64{1, 2, 3}, 3)
	d2, _ := Zeros[float64](3)
	if _, err := OutInto(d2, c); err != nil {
		t.Fatal(err)
	}
	if d2.Data()[2] != 3 {
		t.Fatalf("contiguous path changed: %v", d2.Data())
	}

	// 形状不匹配契约不变。
	d3, _ := Zeros[float64](5)
	if _, err := OutInto(d3, c); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("shape mismatch expected, got %v", err)
	}
}
