package gotorch

import (
	"fmt"
	"slices"
	"strings"
)

// Einsum evaluates einsum notation over 1 or 2 operands (aten::einsum),
// composed from Permute/Reshape/MatMul/Sum, so the autograd graph comes from
// those ops for free. Restrictions (upgrade path: an opt_einsum-style
// contraction path search would remove both — more operands decompose into
// pairwise contractions once the path is chosen, and repeated letters per
// operand need an explicit diagonal step; both need planning code skipped
// here):
//   - at most 2 operands,
//   - no repeated letter inside one operand.
//
// Either violation returns ErrDimInvalid. Without "->" the output letters
// are the sorted input letters (PyTorch implicit mode).
func Einsum[T DType](equation string, operands []*Tensor[T]) (*Tensor[T], error) {
	if len(operands) < 1 || len(operands) > 2 {
		return nil, fmt.Errorf("%w: einsum supports 1-2 operands, got %d", ErrDimInvalid, len(operands))
	}
	terms, rhs, err := parseEinsum(equation, len(operands))
	if err != nil {
		return nil, err
	}
	sizes, err := einsumSizes(terms, operands)
	if err != nil {
		return nil, err
	}
	if len(operands) == 1 {
		return einsumSingle(terms[0], rhs, operands[0])
	}
	return einsumPair(terms[0], terms[1], rhs, operands[0], operands[1], sizes)
}

// parseEinsum splits the equation into per-operand letter lists and the
// output letter list. Letters are lowercase a-z without repeats; the output
// (when explicit) may not repeat a letter either.
func parseEinsum(equation string, nOperands int) ([][]byte, []byte, error) {
	if strings.Count(equation, ",") != nOperands-1 {
		return nil, nil, fmt.Errorf("%w: einsum %q has %d operands", ErrShapeMismatch, equation, nOperands)
	}
	lhs, rhsStr, explicit := strings.Cut(equation, "->")
	seenAll := [26]bool{}
	terms := make([][]byte, 0, nOperands)
	for _, part := range strings.Split(lhs, ",") {
		inTerm := [26]bool{}
		term := make([]byte, 0, len(part))
		for i := range len(part) {
			c := part[i]
			if c < 'a' || c > 'z' {
				return nil, nil, fmt.Errorf("%w: einsum letter %q (only a-z, no ellipsis)", ErrDimInvalid, part[i:i+1])
			}
			if inTerm[c-'a'] {
				return nil, nil, fmt.Errorf("%w: einsum repeated letter %q in one operand", ErrDimInvalid, part[i:i+1])
			}
			inTerm[c-'a'] = true
			seenAll[c-'a'] = true
			term = append(term, c)
		}
		terms = append(terms, term)
	}
	var rhs []byte
	if explicit {
		inOut := [26]bool{}
		for i := range len(rhsStr) {
			c := rhsStr[i]
			if c < 'a' || c > 'z' || !seenAll[c-'a'] {
				return nil, nil, fmt.Errorf("%w: einsum output letter %q", ErrDimInvalid, rhsStr[i:i+1])
			}
			if inOut[c-'a'] {
				return nil, nil, fmt.Errorf("%w: einsum repeated output letter %q", ErrDimInvalid, rhsStr[i:i+1])
			}
			inOut[c-'a'] = true
			rhs = append(rhs, c)
		}
	} else {
		for c := byte('a'); c <= 'z'; c++ {
			if seenAll[c-'a'] {
				rhs = append(rhs, c)
			}
		}
	}
	return terms, rhs, nil
}

// einsumSizes binds each letter to a dim size, checking operand ranks and
// cross-operand size agreement.
func einsumSizes[T DType](terms [][]byte, operands []*Tensor[T]) ([26]int, error) {
	var sizes [26]int
	for i, op := range operands {
		if len(terms[i]) != len(op.impl.sizes) {
			return sizes, fmt.Errorf("%w: einsum term %q has %d letters for rank %d", ErrShapeMismatch, string(terms[i]), len(terms[i]), len(op.impl.sizes))
		}
		for j, c := range terms[i] {
			k := c - 'a'
			switch {
			case sizes[k] == 0:
				sizes[k] = op.impl.sizes[j]
			case sizes[k] != op.impl.sizes[j]:
				return sizes, fmt.Errorf("%w: einsum letter %q size %d vs %d", ErrShapeMismatch, string(rune(c)), sizes[k], op.impl.sizes[j])
			}
		}
	}
	return sizes, nil
}

// einsumSingle reduces one operand: letters absent from the output are
// summed, the rest permuted into output order.
func einsumSingle[T DType](term, rhs []byte, x *Tensor[T]) (*Tensor[T], error) {
	var sumDims []int
	var kept []byte
	for i, c := range term {
		if slices.Contains(rhs, c) {
			kept = append(kept, c)
		} else {
			sumDims = append(sumDims, i)
		}
	}
	out := x
	if len(sumDims) > 0 {
		s, err := out.Sum(sumDims...)
		if err != nil {
			return nil, err
		}
		out = s
	}
	perm := make([]int, len(kept))
	identity := true
	for i, c := range rhs {
		p := slices.Index(kept, c)
		perm[i] = p
		identity = identity && p == i
	}
	if identity {
		return out, nil
	}
	pc, err := out.Permute(perm...)
	if err != nil {
		return nil, err
	}
	// 输出转连续布局（torch einsum 返回连续张量；Permute 是视图）。
	return pc.Contiguous(), nil
}

// einsumPair contracts two operands through one MatMul:
//  1. letters exclusive to one operand and missing from the output are summed
//     from that operand first,
//  2. each operand's surviving dims are permuted to (batch..., free...,
//     contract...) / (batch..., contract..., free...) and reshaped so MatMul
//     runs with the contraction letters as k (no shared letters degenerates
//     to k=1: the outer product; shared letters kept in the output degenerate
//     to elementwise product via the batch loop),
//  3. the matmul result is permuted into output order; phantom size-1 dims
//     from empty free groups are folded away by the final reshape.
func einsumPair[T DType](t1, t2, rhs []byte, x1, x2 *Tensor[T], sizes [26]int) (*Tensor[T], error) {
	inRhs := func(c byte) bool { return slices.Contains(rhs, c) }
	inT2 := func(c byte) bool { return slices.Contains(t2, c) }
	inT1 := func(c byte) bool { return slices.Contains(t1, c) }
	var sumDims1, sumDims2 []int
	var keep1, keep2 []byte
	for i, c := range t1 {
		if !inT2(c) && !inRhs(c) {
			sumDims1 = append(sumDims1, i)
		} else {
			keep1 = append(keep1, c)
		}
	}
	for i, c := range t2 {
		if !inT1(c) && !inRhs(c) {
			sumDims2 = append(sumDims2, i)
		} else {
			keep2 = append(keep2, c)
		}
	}
	a, b := x1, x2
	if len(sumDims1) > 0 {
		s, err := x1.Sum(sumDims1...)
		if err != nil {
			return nil, err
		}
		a = s
	}
	if len(sumDims2) > 0 {
		s, err := x2.Sum(sumDims2...)
		if err != nil {
			return nil, err
		}
		b = s
	}
	// 按 rhs 顺序分桶：batch = 共有且在输出；free = 本操作数独有且在输出。
	var batch, free1, free2, contr []byte
	for _, c := range rhs {
		in1, in2 := slices.Contains(keep1, c), slices.Contains(keep2, c)
		switch {
		case in1 && in2:
			batch = append(batch, c)
		case in1:
			free1 = append(free1, c)
		case in2:
			free2 = append(free2, c)
		}
	}
	for _, c := range keep1 {
		if !inRhs(c) {
			contr = append(contr, c)
		}
	}
	aR, err := permuteTo(a, keep1, concatBytes(concatBytes(batch, free1), contr))
	if err != nil {
		return nil, err
	}
	bR, err := permuteTo(b, keep2, concatBytes(concatBytes(batch, contr), free2))
	if err != nil {
		return nil, err
	}
	prod := func(letters []byte) int {
		n := 1
		for _, c := range letters {
			n *= sizes[c-'a']
		}
		return n
	}
	a3, err := aR.Reshape(prod(batch), prod(free1), prod(contr))
	if err != nil {
		return nil, err
	}
	b3, err := bR.Reshape(prod(batch), prod(contr), prod(free2))
	if err != nil {
		return nil, err
	}
	mm, err := MatMul(a3, b3)
	if err != nil {
		return nil, err
	}
	// mm 维字母序 = batch+free1+free2（与 rhs 同一字母集合），映射回 rhs
	// 顺序；幻影 1 维（空 free/batch 桶）由最终 Reshape 折掉。
	outLetters := concatBytes(concatBytes(batch, free1), free2)
	permOut := make([]int, len(outLetters))
	identity := true
	for i, c := range rhs {
		p := slices.Index(outLetters, c)
		permOut[i] = p
		identity = identity && p == i
	}
	out := mm
	if !identity {
		pc, err := mm.Permute(permOut...)
		if err != nil {
			return nil, err
		}
		// 输出转连续布局（torch einsum 返回连续张量；Permute 是视图）。
		out = pc.Contiguous()
	}
	rhsSizes := make([]int, len(rhs))
	for i, c := range rhs {
		rhsSizes[i] = sizes[c-'a']
	}
	if !slices.Equal(out.impl.sizes, rhsSizes) {
		out, err = out.Reshape(rhsSizes...)
	}
	return out, err
}

// permuteTo permutes x so its dims follow order; identity passes x through.
func permuteTo[T DType](x *Tensor[T], keep, order []byte) (*Tensor[T], error) {
	same := len(order) == len(keep)
	perm := make([]int, len(order))
	for i, c := range order {
		p := slices.Index(keep, c)
		perm[i] = p
		same = same && p == i
	}
	if same {
		return x, nil
	}
	return x.Permute(perm...)
}

// concatBytes joins two letter slices.
func concatBytes(a, b []byte) []byte {
	return append(append([]byte{}, a...), b...)
}
