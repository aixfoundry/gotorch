package gotorch

import (
	"fmt"
	"slices"
	"strings"
)

// Einsum evaluates einsum notation over any number of operands (aten::einsum),
// composed from Permute/Reshape/MatMul/Sum, so the autograd graph comes from
// those ops for free. Semantics follow torch/functional.py einsum:
//   - "..." covers the broadcast batch dims (right-aligned across operands;
//     operands below the rank are unsqueezed/expanded first) and may sit
//     anywhere inside an operand (letters keep their positional order),
//   - 3+ operands are contracted pairwise left to right; after each step the
//     intermediate keeps every letter still needed by the output or a later
//     operand (a letter is contracted at the step it last appears),
//   - implicit mode (no "->") keeps the ellipsis dims first, then letters
//     appearing exactly once, in first-appearance order.
//
// One letter per operand (no diagonal) is still enforced (ErrDimInvalid) —
// that would need an explicit diagonal step, skipped here.
func Einsum[T DType](equation string, operands []*Tensor[T]) (*Tensor[T], error) {
	if len(operands) < 1 {
		return nil, fmt.Errorf("%w: einsum needs at least 1 operand, got %d", ErrDimInvalid, len(operands))
	}
	terms, rhs, err := parseEinsum(equation, len(operands))
	if err != nil {
		return nil, err
	}
	ellRank := 0
	for i := range terms {
		ellRank = max(ellRank, terms[i].ell)
	}
	sizes, err := einsumSizes(terms, operands)
	if err != nil {
		return nil, err
	}
	ellSizes, err := einsumEllSizes(terms, operands, ellRank)
	if err != nil {
		return nil, err
	}
	// Normalize operands to the broadcast ellipsis rank; splice the canonical
	// ellipsis labels (ellLabel+j) into each letter list. 局部副本：不得改写
	// 调用者的 operands 切片（否则调用方看到的 leaf 被换成 normalize 视图）。
	ops := make([]*Tensor[T], len(operands))
	labels := make([][]int, len(operands))
	for i := range operands {
		ops[i], labels[i], err = einsumNormalize(terms[i], operands[i], ellRank, ellSizes)
		if err != nil {
			return nil, err
		}
	}
	if len(ops) == 1 {
		return einsumReduce(labels[0], rhs, ops[0], sizes, ellSizes)
	}
	// Pairwise contraction, left to right; each intermediate keeps the
	// labels needed by the output or any later operand（rhs ∪ 后续字母，
	// 去重：字母集合语义，无对角线所以字母不会在同一张量重复）。
	acc, accLabels := ops[0], labels[0]
	for k := 1; k < len(ops); k++ {
		keep := dedupInts(append(append([]int{}, rhs...), flattenLater(terms[k+1:])...))
		acc, accLabels, err = einsumContract(acc, accLabels, ops[k], labels[k], keep, sizes, ellSizes)
		if err != nil {
			return nil, err
		}
	}
	_ = accLabels // 末轮 keep == rhs，acc 已是输出布局（字母集合与顺序）
	return acc, nil
}

// dedupInts removes duplicates preserving first-appearance order.
func dedupInts(s []int) []int {
	out := s[:0:0]
	for _, v := range s {
		if !slices.Contains(out, v) {
			out = append(out, v)
		}
	}
	return out
}

// ellLabel marks ellipsis dims in the integer label space (letters are 0-25,
// ellipsis dim j is ellLabel+j).
const ellLabel = 26

func isEll(l int) bool { return l >= ellLabel }

// einsumTerm is one parsed operand: subscript labels per dim (letters 0-25,
// ellipsis dims carrying placeholder labels ellLabel.. until einsumNormalize
// re-binds them to the broadcast positions).
type einsumTerm struct {
	labels []int
	ell    int // ellipsis dim count (0 when absent)
	ellPos int // first ellipsis dim index, -1 when absent
}

// parseEinsum splits the equation into per-operand terms and the output label
// list. Letters are a-z without repeats inside one operand; "..." appears at
// most once per operand and per output.
func parseEinsum(equation string, nOperands int) ([]einsumTerm, []int, error) {
	if strings.Count(equation, ",") != nOperands-1 {
		return nil, nil, fmt.Errorf("%w: einsum %q has %d operands", ErrShapeMismatch, equation, nOperands)
	}
	lhs, rhsStr, explicit := strings.Cut(equation, "->")
	seen := [26]int{}
	terms := make([]einsumTerm, 0, nOperands)
	for _, part := range strings.Split(lhs, ",") {
		term, err := parseEinsumTerm(part, &seen)
		if err != nil {
			return nil, nil, err
		}
		terms = append(terms, term)
	}
	var rhs []int
	if explicit {
		inOut := [26]bool{}
		ellSeen := false
		for i := 0; i < len(rhsStr); {
			if strings.HasPrefix(rhsStr[i:], "...") {
				if ellSeen {
					return nil, nil, fmt.Errorf("%w: einsum %q repeated ellipsis in output", ErrDimInvalid, equation)
				}
				ellSeen = true
				rhs = append(rhs, ellLabel)
				i += 3
				continue
			}
			c := rhsStr[i]
			if c == '.' || c < 'a' || c > 'z' || seen[c-'a'] == 0 {
				return nil, nil, fmt.Errorf("%w: einsum output letter %q", ErrDimInvalid, rhsStr[i:min(i+1, len(rhsStr))])
			}
			if inOut[c-'a'] {
				return nil, nil, fmt.Errorf("%w: einsum repeated output letter %q", ErrDimInvalid, rhsStr[i:i+1])
			}
			inOut[c-'a'] = true
			rhs = append(rhs, int(c-'a'))
			i++
		}
	} else {
		// implicit: ellipsis dims first (when any operand has them), then the
		// letters appearing exactly once, alphabetically（torch 默认输出 =
		// 省略号维在前 + 出现一次的字母按字母序，'ji'→[i,j] 即转置）。
		for _, t := range terms {
			if t.ell > 0 {
				for j := range t.ell {
					rhs = append(rhs, ellLabel+j)
				}
				break
			}
		}
		for c := 0; c < 26; c++ {
			if seen[c] == 1 {
				rhs = append(rhs, c)
			}
		}
	}
	return terms, rhs, nil
}

// parseEinsumTerm parses one operand: a-z letters (no repeats) plus at most
// one contiguous "..." (placeholder labels spliced at its position). seen
// accumulates per-letter appearance counts across the equation.
func parseEinsumTerm(part string, seen *[26]int) (einsumTerm, error) {
	var t einsumTerm
	t.ellPos = -1
	letters := []int{}
	inTerm := [26]bool{}
	for i := 0; i < len(part); {
		if strings.HasPrefix(part[i:], "...") {
			if t.ellPos >= 0 {
				return t, fmt.Errorf("%w: einsum repeated ellipsis in %q", ErrDimInvalid, part)
			}
			t.ellPos = len(letters)
			t.ell = 1
			i += 3
			continue
		}
		c := part[i]
		if c == '.' {
			return t, fmt.Errorf("%w: einsum letter %q (only a-z, '...' for ellipsis)", ErrDimInvalid, part[i:i+1])
		}
		if c < 'a' || c > 'z' {
			return t, fmt.Errorf("%w: einsum letter %q (only a-z)", ErrDimInvalid, part[i:i+1])
		}
		if inTerm[c-'a'] {
			return t, fmt.Errorf("%w: einsum repeated letter %q in one operand", ErrDimInvalid, part[i:i+1])
		}
		inTerm[c-'a'] = true
		seen[c-'a']++
		letters = append(letters, int(c-'a'))
		i++
	}
	if t.ell > 0 {
		ph := make([]int, t.ell)
		for j := range ph {
			ph[j] = ellLabel + j
		}
		letters = append(letters[:t.ellPos], append(ph, letters[t.ellPos:]...)...)
	}
	t.labels = letters
	return t, nil
}

// einsumSizes binds each letter to a dim size, checking operand ranks and
// cross-operand size agreement (letters must match exactly; broadcasting is
// reserved for the ellipsis dims).
func einsumSizes[T DType](terms []einsumTerm, operands []*Tensor[T]) ([26]int, error) {
	var sizes [26]int
	for i, op := range operands {
		if len(terms[i].labels) != len(op.impl.sizes) {
			return sizes, fmt.Errorf("%w: einsum term %q has %d labels for rank %d", ErrShapeMismatch, termStr(terms[i]), len(terms[i].labels), len(op.impl.sizes))
		}
		for j, l := range terms[i].labels {
			if isEll(l) {
				continue
			}
			switch {
			case sizes[l] == 0:
				sizes[l] = op.impl.sizes[j]
			case sizes[l] != op.impl.sizes[j]:
				return sizes, fmt.Errorf("%w: einsum letter %q size %d vs %d", ErrShapeMismatch, string(rune('a'+l)), sizes[l], op.impl.sizes[j])
			}
		}
	}
	return sizes, nil
}

// einsumEllSizes right-align broadcasts the per-operand ellipsis blocks into
// one output ellipsis shape (ExpandUtils infer_size rule).
func einsumEllSizes[T DType](terms []einsumTerm, operands []*Tensor[T], ellRank int) ([]int, error) {
	ellSizes := make([]int, ellRank)
	for i := range operands {
		t := terms[i]
		if t.ell == 0 {
			continue
		}
		off := ellRank - t.ell
		for j := range t.ell {
			d := operands[i].impl.sizes[t.ellPos+j]
			switch {
			case ellSizes[off+j] == 0, ellSizes[off+j] == 1:
				ellSizes[off+j] = d
			case d != 1 && d != ellSizes[off+j]:
				return nil, fmt.Errorf("%w: einsum ellipsis dim %d size %d vs %d", ErrShapeMismatch, off+j, ellSizes[off+j], d)
			}
		}
	}
	for j := range ellSizes {
		if ellSizes[j] == 0 {
			ellSizes[j] = 1
		}
	}
	return ellSizes, nil
}

// einsumNormalize raises one operand to the broadcast ellipsis rank: re-binds
// the canonical ellipsis labels and unsqueezes/expands the tensor to the
// broadcast shape. Both Reshape and Expand build autograd nodes, so gradients
// flow through the normalization.
func einsumNormalize[T DType](t einsumTerm, x *Tensor[T], ellRank int, ellSizes []int) (*Tensor[T], []int, error) {
	labels := slices.Clone(t.labels)
	if t.ell == 0 {
		return x, labels, nil
	}
	off := ellRank - t.ell
	for j := range t.ell {
		labels[t.ellPos+j] = ellLabel + off + j
	}
	out := x
	// 省略号块可能位于张量中部：在 ellPos 前逐个插入 off 个 1 维（索引会
	// 随插入后移，i 递增补偿），把块抬到广播秩。
	for i := range off {
		u, err := out.Unsqueeze(t.ellPos + i)
		if err != nil {
			return nil, nil, err
		}
		out = u
	}
	// 目标形状 = 广播省略号块 + 命名维原尺寸；Expand 只放大 1 维。
	target := make([]int, 0, len(labels))
	for di := range out.impl.sizes {
		if di >= t.ellPos && di < t.ellPos+ellRank {
			target = append(target, ellSizes[di-t.ellPos])
			continue
		}
		target = append(target, out.impl.sizes[di])
	}
	same := slices.Equal(out.impl.sizes, target)
	if !same {
		e, err := out.Expand(target...)
		if err != nil {
			return nil, nil, err
		}
		out = e
	}
	return out, labels, nil
}

// einsumReduce reduces one operand: labels absent from the output are summed,
// the rest permuted into output order.
func einsumReduce[T DType](labels, rhs []int, x *Tensor[T], sizes [26]int, ellSizes []int) (*Tensor[T], error) {
	var sumDims []int
	var kept []int
	for i, l := range labels {
		if slices.Contains(rhs, l) {
			kept = append(kept, l)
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
	// kept 是张量维顺序；perm[i] = rhs 第 i 个字母在张量维中的位置
	// （kept 里查），恒等当且仅当 kept 本身已是 rhs 顺序。
	perm := make([]int, len(kept))
	identity := true
	for i, l := range rhs {
		p := slices.Index(kept, l)
		perm[i] = p
		identity = identity && p == i
	}
	if !identity {
		pc, err := out.Permute(perm...)
		if err != nil {
			return nil, err
		}
		// 输出转连续布局（torch einsum 返回连续张量；Permute 是视图）。
		out = pc.Contiguous()
	}
	return out, nil
}

// flattenLater collects the labels still needed by the remaining operands.
func flattenLater(terms []einsumTerm) []int {
	var out []int
	for _, t := range terms {
		out = append(out, t.labels...)
	}
	return out
}

// einsumContract contracts x1 (labels l1) with x2 (labels l2) through one
// MatMul, keeping every label in keep:
//  1. labels missing from keep are summed from their side — but a label that
//     appears on BOTH sides is never pre-summed: it is this step's
//     contraction letter and must go through the MatMul k dim,
//  2. surviving dims permute to (batch..., free...,
//     contract...) / (batch..., contract..., free...) and reshape so MatMul
//     runs with the shared non-keep letters as k (no shared letters degrade
//     to the outer product; shared keep letters degrade to elementwise
//     product through the batch loop),
//  3. the result permutes into keep order (the labels of the intermediate)
//     and reshapes to exact label sizes, folding the phantom size-1 dims of
//     empty free/batch groups.
func einsumContract[T DType](x1 *Tensor[T], l1 []int, x2 *Tensor[T], l2 []int, keep []int, sizes [26]int, ellSizes []int) (*Tensor[T], []int, error) {
	inKeep := func(l int) bool { return slices.Contains(keep, l) }
	var sumDims1, sumDims2 []int
	var keep1, keep2 []int
	for i, l := range l1 {
		if inKeep(l) || slices.Contains(l2, l) {
			keep1 = append(keep1, l)
		} else {
			sumDims1 = append(sumDims1, i)
		}
	}
	for i, l := range l2 {
		if inKeep(l) || slices.Contains(l1, l) {
			keep2 = append(keep2, l)
		} else {
			sumDims2 = append(sumDims2, i)
		}
	}
	a, b := x1, x2
	if len(sumDims1) > 0 {
		s, err := x1.Sum(sumDims1...)
		if err != nil {
			return nil, nil, err
		}
		a = s
	}
	if len(sumDims2) > 0 {
		s, err := x2.Sum(sumDims2...)
		if err != nil {
			return nil, nil, err
		}
		b = s
	}
	// keep 顺序分桶：batch = 两侧共有且在 keep；free = 单侧独有且在 keep；
	// contr = 两侧共有但不在 keep（本次经 MatMul k 维收缩的字母）。
	var batch, free1, free2, contr []int
	for _, l := range keep {
		in1, in2 := slices.Contains(keep1, l), slices.Contains(keep2, l)
		switch {
		case in1 && in2:
			batch = append(batch, l)
		case in1:
			free1 = append(free1, l)
		case in2:
			free2 = append(free2, l)
		}
	}
	for _, l := range keep1 {
		if !inKeep(l) && slices.Contains(keep2, l) {
			contr = append(contr, l)
		}
	}
	aR, err := permuteLabels(a, keep1, concatInts(concatInts(batch, free1), contr))
	if err != nil {
		return nil, nil, err
	}
	bR, err := permuteLabels(b, keep2, concatInts(concatInts(batch, contr), free2))
	if err != nil {
		return nil, nil, err
	}
	prod := func(labels []int) int {
		n := 1
		for _, l := range labels {
			n *= labelSize(l, sizes, ellSizes)
		}
		return n
	}
	a3, err := aR.Reshape(prod(batch), prod(free1), prod(contr))
	if err != nil {
		return nil, nil, err
	}
	b3, err := bR.Reshape(prod(batch), prod(contr), prod(free2))
	if err != nil {
		return nil, nil, err
	}
	mm, err := MatMul(a3, b3)
	if err != nil {
		return nil, nil, err
	}
	// mm 维字母序 = batch+free1+free2；映射回 keep 顺序。keep 里可能带
	// 「未来字母」（尚未出现在任一操作数），不在 outLetters 里的直接丢弃，
	// 由后续步骤从自己的操作数提供。
	outLetters := concatInts(concatInts(batch, free1), free2)
	produced := make([]int, 0, len(outLetters))
	for _, l := range keep {
		if slices.Contains(outLetters, l) {
			produced = append(produced, l)
		}
	}
	permOut := make([]int, len(produced))
	identity := true
	for i, l := range produced {
		p := slices.Index(outLetters, l)
		permOut[i] = p
		identity = identity && p == i
	}
	out := mm
	if !identity {
		pc, err := mm.Permute(permOut...)
		if err != nil {
			return nil, nil, err
		}
		// 输出转连续布局（torch einsum 返回连续张量；Permute 是视图）。
		out = pc.Contiguous()
	}
	outSizes := make([]int, len(produced))
	for i, l := range produced {
		outSizes[i] = labelSize(l, sizes, ellSizes)
	}
	// 中间结果转连续 + 折掉幻影维：形状必须精确等于 produced 字母的尺寸。
	if !slices.Equal(out.impl.sizes, outSizes) {
		out, err = out.Reshape(outSizes...)
		if err != nil {
			return nil, nil, err
		}
	} else {
		out = out.Contiguous()
	}
	return out, produced, nil
}

// permuteLabels permutes x so its dims follow order; identity passes x
// through (order must be a permutation of have).
func permuteLabels[T DType](x *Tensor[T], have, order []int) (*Tensor[T], error) {
	same := len(order) == len(have)
	perm := make([]int, len(order))
	for i, l := range order {
		p := slices.Index(have, l)
		if p < 0 {
			return nil, fmt.Errorf("gotorch: einsum internal label %d missing", l)
		}
		perm[i] = p
		same = same && p == i
	}
	if same {
		return x, nil
	}
	return x.Permute(perm...)
}

// labelSize maps a label to its dim size.
func labelSize(l int, sizes [26]int, ellSizes []int) int {
	if isEll(l) {
		return ellSizes[l-ellLabel]
	}
	return sizes[l]
}

// termStr renders a term's labels for error messages.
func termStr(t einsumTerm) string {
	var b strings.Builder
	for i, l := range t.labels {
		if isEll(l) {
			if i == t.ellPos {
				b.WriteString("...")
			}
			continue
		}
		b.WriteByte(byte('a' + l))
	}
	return b.String()
}

// concatInts joins two label slices.
func concatInts(a, b []int) []int { return append(append([]int{}, a...), b...) }
