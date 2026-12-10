package gotorch

import "testing"

func TestSSDbgE(t *testing.T) {
	A, _ := New([]float64{2, 1, 1, 4, 3, 3, 8, 7, 9}, 3, 3)
	// repo LuP P = (0,0,1),(1,0,0),(0,1,0); torch P = (0,1,0),(0,0,1),(1,0,0).
	// Which is right? P·L·U with repo P must equal A (LuP test passes?). Verify:
	p, l, u, _ := A.LuP()
	pl, _ := MatMul(p, l)
	plu, _ := MatMul(pl, u)
	t.Log("P·L·U:", plu.impl.data)
	// torch check: A = P·L·U with torch P?
}
