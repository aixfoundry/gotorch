package gotorch

// All returns whether every element of a bool tensor is true as a 0-dim bool
// tensor (aten::all). An empty tensor yields true (torch semantics).
// Non-differentiable: never records a graph node.
func All(t *Tensor[bool]) *Tensor[bool] {
	for v := range t.iterSeq() {
		if !v {
			return scalarTensor(false)
		}
	}
	return scalarTensor(true)
}

// Any returns whether any element of a bool tensor is true as a 0-dim bool
// tensor (aten::any). An empty tensor yields false (torch semantics).
// Non-differentiable: never records a graph node.
func Any(t *Tensor[bool]) *Tensor[bool] {
	for v := range t.iterSeq() {
		if v {
			return scalarTensor(true)
		}
	}
	return scalarTensor(false)
}
