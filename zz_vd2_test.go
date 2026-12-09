package gotorch

import (
	"fmt"
	"testing"
)

func TestVd2Dbg(t *testing.T) {
	idx := []int{0, 1}
	fmt.Println("laneOrdinal((0,1),[2,3],1):", laneOrdinal(idx, []int{2, 3}, 1))
	idx = []int{1, 0}
	fmt.Println("laneOrdinal((1,0),[2,3],1):", laneOrdinal(idx, []int{2, 3}, 1))
}
