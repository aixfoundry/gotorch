package gpu

import "testing"

func TestPickInputMode(t *testing.T) {
	cases := []struct {
		out, in []int
		want    uint8
		p1      uint32
		ok      bool
	}{
		{[]int{16, 64}, []int{16, 64}, ModeFull, 0, true},
		{[]int{16, 64}, []int{1, 1}, ModeScalar, 0, true},
		{[]int{16, 64}, []int{64}, ModeMod, 64, true},
		{[]int{16, 64}, []int{1, 64}, ModeMod, 64, true},
		{[]int{16, 64}, []int{16, 1}, ModeDiv, 64, true},
		{[]int{8, 16, 64}, []int{64}, ModeMod, 64, true},
	}
	for _, c := range cases {
		mode, p1, ok := PickInputMode(c.out, c.in)
		if ok != c.ok || (ok && (mode != c.want || p1 != c.p1)) {
			t.Errorf("Pick(%v,%v) = (%d,%d,%v), want (%d,%d,%v)", c.out, c.in, mode, p1, ok, c.want, c.p1, c.ok)
		}
	}
}
