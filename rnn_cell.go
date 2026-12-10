package gotorch

import "fmt"

// rnnCellGates computes x@wIhᵀ+bIh + h@wHhᵀ+bHh ([*, chunks*H])，nn/rnn.go
// rnnCellBase.gates 的无状态版本。
func rnnCellGates[T DType](x, h, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	ih, err := AddMM(oneTyped[T](), oneTyped[T](), x, transposed(wIh), bIh)
	if err != nil {
		return nil, err
	}
	hh, err := AddMM(oneTyped[T](), oneTyped[T](), h, transposed(wHh), bHh)
	if err != nil {
		return nil, err
	}
	return ih.Add(hh)
}

// rnnCellCheck validates the cell weight shapes ([4H,in]/[H,in] LSTM、
// [H,in]/[H,H] Elman；bias 形状 [4H]/[H]）。
func rnnCellCheck[T DType](x, h, wIh, wHh, bIh, bHh *Tensor[T], chunks int) (int, error) {
	xs, hs := x.Impl.Sizes, h.Impl.Sizes
	if len(xs) != 2 || len(hs) != 2 {
		return 0, fmt.Errorf("%w: rnn cell expects 2-D [*,in]/[*,H], got %v/%v", ErrShapeMismatch, xs, hs)
	}
	if xs[0] != hs[0] {
		return 0, fmt.Errorf("%w: rnn cell batch %d vs %d", ErrShapeMismatch, xs[0], hs[0])
	}
	if len(wIh.Impl.Sizes) != 2 || len(wHh.Impl.Sizes) != 2 {
		return 0, fmt.Errorf("%w: rnn cell weights must be 2-D, got %v/%v", ErrShapeMismatch, wIh.Impl.Sizes, wHh.Impl.Sizes)
	}
	if wIh.Impl.Sizes[1] != xs[1] || wHh.Impl.Sizes[1] != hs[1] {
		return 0, fmt.Errorf("%w: rnn cell weight cols %v/%v vs inputs %v/%v", ErrShapeMismatch, wIh.Impl.Sizes, wHh.Impl.Sizes, xs, hs)
	}
	H := wIh.Impl.Sizes[0] / chunks
	if wIh.Impl.Sizes[0] != H*chunks || wHh.Impl.Sizes[0] != H*chunks {
		return 0, fmt.Errorf("%w: rnn cell weight rows %v/%v vs H=%d×%d", ErrShapeMismatch, wIh.Impl.Sizes, wHh.Impl.Sizes, H, chunks)
	}
	if bIh.Impl.Numel != H*chunks || bHh.Impl.Numel != H*chunks {
		return 0, fmt.Errorf("%w: rnn cell bias numel %d/%d vs %d", ErrShapeMismatch, bIh.Impl.Numel, bHh.Impl.Numel, H*chunks)
	}
	return H, nil
}

// LstmCell computes one LSTM cell step returning (h', c')（nn/rnn.go
// lstmStep 照抄：i,f,o = σ(chunk₀,₁,₃)、g = tanh(chunk₂)、c' = f⊙c + i⊙g、
// h' = o⊙tanh(c')；gate 顺序 i,f,g,o 沿 RNN.cpp:830-845）。无 proj 形态。
// 双形态：方法态 (t *Tensor[T]).LstmCell。
func LstmCell[T DType](x, hx, cx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], *Tensor[T], error) {
	H, err := rnnCellCheck(x, hx, wIh, wHh, bIh, bHh, 4)
	if err != nil {
		return nil, nil, err
	}
	g, err := rnnCellGates(x, hx, wIh, wHh, bIh, bHh)
	if err != nil {
		return nil, nil, err
	}
	parts, err := g.Split([]int{H, H, H, H}, -1)
	if err != nil {
		return nil, nil, err
	}
	i, err := parts[0].Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	f, err := parts[1].Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	gg, err := parts[2].Tanh()
	if err != nil {
		return nil, nil, err
	}
	o, err := parts[3].Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	fc, err := f.Mul(cx)
	if err != nil {
		return nil, nil, err
	}
	ig, err := i.Mul(gg)
	if err != nil {
		return nil, nil, err
	}
	cy, err := fc.Add(ig)
	if err != nil {
		return nil, nil, err
	}
	cyt, err := cy.Tanh()
	if err != nil {
		return nil, nil, err
	}
	hy, err := o.Mul(cyt)
	if err != nil {
		return nil, nil, err
	}
	return hy, cy, nil
}

// LstmCell is the method form of LstmCell (the receiver is x).
func (x *Tensor[T]) LstmCell(hx, cx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], *Tensor[T], error) {
	return LstmCell(x, hx, cx, wIh, wHh, bIh, bHh)
}

// RnnTanhCell computes one Elman cell step with tanh activation
// (nn/rnn.go rnnStep tanh 分支；h' = tanh(x@wIhᵀ+bIh + h@wHhᵀ+bHh)).
func RnnTanhCell[T DType](x, hx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	if _, err := rnnCellCheck(x, hx, wIh, wHh, bIh, bHh, 1); err != nil {
		return nil, err
	}
	g, err := rnnCellGates(x, hx, wIh, wHh, bIh, bHh)
	if err != nil {
		return nil, err
	}
	return g.Tanh()
}

// RnnTanhCell is the method form of RnnTanhCell (the receiver is x).
func (x *Tensor[T]) RnnTanhCell(hx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	return RnnTanhCell(x, hx, wIh, wHh, bIh, bHh)
}

// RnnReluCell computes one Elman cell step with relu activation (nn/rnn.go
// rnnStep relu 分支).
func RnnReluCell[T DType](x, hx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	if _, err := rnnCellCheck(x, hx, wIh, wHh, bIh, bHh, 1); err != nil {
		return nil, err
	}
	g, err := rnnCellGates(x, hx, wIh, wHh, bIh, bHh)
	if err != nil {
		return nil, err
	}
	return g.Relu()
}

// RnnReluCell is the method form of RnnReluCell (the receiver is x).
func (x *Tensor[T]) RnnReluCell(hx, wIh, wHh, bIh, bHh *Tensor[T]) (*Tensor[T], error) {
	return RnnReluCell(x, hx, wIh, wHh, bIh, bHh)
}
