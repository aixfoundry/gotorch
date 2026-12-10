package gotorch

import (
	"fmt"
	"testing"
)

func TestDbgRot(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
	for k := 1; k <= 3; k++ {
		y, _ := x.Rot90(k, []int{0, 1})
		fmt.Println("k", k, y.Contiguous().Data())
	}
}
