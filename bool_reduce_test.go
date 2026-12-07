package gotorch

import "testing"

func boolOf(t *testing.T, v *Tensor[bool]) bool {
	t.Helper()
	b, err := v.Item()
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestAllAny(t *testing.T) {
	cases := []struct {
		name string
		data []bool
		size []int
		all  bool
		any  bool
	}{
		{"empty", []bool{}, []int{0}, true, false},
		{"allTrue", []bool{true, true, true}, []int{3}, true, true},
		{"withFalse", []bool{true, false, true}, []int{3}, false, true},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			x, err := New(tt.data, tt.size...)
			if err != nil {
				t.Fatal(err)
			}
			if got := boolOf(t, All(x)); got != tt.all {
				t.Fatalf("All %v want %v", got, tt.all)
			}
			if got := boolOf(t, Any(x)); got != tt.any {
				t.Fatalf("Any %v want %v", got, tt.any)
			}
		})
	}
}
