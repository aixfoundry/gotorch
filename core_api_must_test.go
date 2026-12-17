package gotorch

import (
	"errors"
	"testing"
)

func TestMust(t *testing.T) {
	x := Must(New([]float64{1, 2}, 2))
	if x.Numel() != 2 {
		t.Fatalf("Must passthrough broken: %d", x.Numel())
	}
	boom := errors.New("boom")
	func() {
		defer func() {
			if r := recover(); r != boom {
				t.Fatalf("Must panic = %v, want boom", r)
			}
		}()
		Must((*Tensor[float64])(nil), boom)
	}()
	MustErr(nil)
	func() {
		defer func() {
			if r := recover(); r != boom {
				t.Fatalf("MustErr panic = %v, want boom", r)
			}
		}()
		MustErr(boom)
	}()
}
