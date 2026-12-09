package gotorch

// matmul_more.go：matmul 域薄包装（Mv）、conj_physical 物理/原地版，以及
// W53 的 addmm/bmm/addbmm/baddbmm/addmv/chain_matmul 具名函数与 in-place 版。
// 只调用既有内核（matmulInto/matmulND/matmulGrad/record/unary/reduceKeep）。
// W53 函数式签名沿 torch（input 在首），与既有 AddMM/AddMV（标量在前、
// receiver=input）并存；beta=0 沿 Addr 先例不读 input（NaN 不传播）。
import "fmt"

// Mv computes matrix-vector product mat[n,m] @ vec[m] -> [n]
// (aten::mv). 与 MatMul 的 2D×1D 路径同核（探针钉：torch.mv 就是 matmul
// 的 2D×1D 特化，可微性沿 Matmul：mat: g⊗vec, vec: matᵀ@g）。非 2D/1D
// 形状直接报错（torch: "size mismatch, got input (n), mat (n×m), vec (k)"）。
func Mv[T DType](mat, vec *Tensor[T]) (*Tensor[T], error) {
	if len(mat.impl.sizes) != 2 || len(vec.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: mv expects 2-D mat and 1-D vec, got %v and %v", ErrShapeMismatch, mat.impl.sizes, vec.impl.sizes)
	}
	if mat.impl.sizes[1] != vec.impl.sizes[0] {
		return nil, fmt.Errorf("%w: size mismatch, got input (%d), mat %v, vec (%d)", ErrShapeMismatch, vec.impl.sizes[0], mat.impl.sizes, mat.impl.sizes[1])
	}
	return record("Mv", []*Tensor[T]{mat, vec},
		func() (*Tensor[T], error) { return matmulInto(mat, vec) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad(g, mat, vec) })
}

// Mv is the method form of Mv.
func (mat *Tensor[T]) Mv(vec *Tensor[T]) (*Tensor[T], error) { return Mv(mat, vec) }

// ConjPhysical returns the physically materialized complex conjugate
// (aten::conj_physical). 与 Conj（torch conj 视图语义）不同：物理版总是
// 物化新张量（real 输入也返回拷贝，torch 探针 data_ptr 不同），backward
// 同为 grad.conj_physical()（derivatives.yaml: _conj_physical self:
// grad.conj_physical()——对 real 恒等）。
func ConjPhysical[T DType](z *Tensor[T]) (*Tensor[T], error) {
	return record("ConjPhysical", []*Tensor[T]{z},
		func() (*Tensor[T], error) {
			out, err := unary(z, conjVal[T])
			if err != nil {
				return nil, err
			}
			// unary 对 real conjVal 恒等但已物化新存储；确保非视图：再拷贝一次防御 z 非连续。
			return out.Contiguous(), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc, err := unary(g.Contiguous(), conjVal[T])
			return []*Tensor[T]{gc}, err
		})
}

// ConjPhysical is the method form of ConjPhysical.
func (z *Tensor[T]) ConjPhysical() (*Tensor[T], error) { return ConjPhysical(z) }

// ConjPhysicalInplace writes conj(z) back into z (aten::conj_physical_,
// variants: function, method). in-place 写数据不挂图（版本计数由调用方
// foreach 家族同款规则处理；本 lane 无 bump 钩子，与 ForeachAddInplace 一致）。
func ConjPhysicalInplace[T DType](z *Tensor[T]) error {
	out, err := unary(z, conjVal[T])
	if err != nil {
		return err
	}
	forEachWrite(z, out)
	return nil
}

// ConjPhysicalInplace is the method form of ConjPhysicalInplace.
func (z *Tensor[T]) ConjPhysicalInplace() error { return ConjPhysicalInplace(z) }

// --- W53：bmm 家族 + addmm/bmm 语义 in-place + chain_matmul ---

// Bmm multiplies batched 3-D matrices [b,n,m]@[b,m,p] → [b,n,p]
// (aten::bmm). Batch dims must match exactly（torch bmm 无广播）。Backward
// 沿 matmulGrad ND 路径（grad[i] = g@bᵀ / aᵀ@g，批广播 sumToShape 退化为直通）。
func Bmm[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.impl.sizes) != 3 || len(b.impl.sizes) != 3 {
		return nil, fmt.Errorf("%w: batch1 must be a 3D tensor, batch2 must be a 3D tensor, got %v and %v", ErrShapeMismatch, a.impl.sizes, b.impl.sizes)
	}
	if a.impl.sizes[0] != b.impl.sizes[0] || a.impl.sizes[2] != b.impl.sizes[1] {
		return nil, fmt.Errorf("%w: expected size for first two dimensions of batch2 tensor to be: [%d, %d] but got: [%d, %d]", ErrShapeMismatch, a.impl.sizes[0], a.impl.sizes[2], b.impl.sizes[0], b.impl.sizes[1])
	}
	return record("Bmm", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) { return matmulND(a, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return matmulGrad(g, a, b) })
}

// Bmm is the method form of Bmm.
func (a *Tensor[T]) Bmm(b *Tensor[T]) (*Tensor[T], error) { return Bmm(a, b) }

// addmmScaled computes alpha·(mat1@mat2) + beta·input with the Addr probe
// semantics: beta=0 skips the input read entirely (NaN input does not
// propagate; input never joins the recorded graph). input broadcasts against
// the matmul result shape.
func addmmScaled[T DType](input, m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	mm, err := matmulInto(m1, m2)
	if err != nil {
		return nil, err
	}
	acc, err := unary(mm, func(v T) T { return arith[T]().mul(alpha, v) })
	if err != nil {
		return nil, err
	}
	if beta == zeroTyped[T]() {
		return acc, nil
	}
	scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
	if err != nil {
		return nil, err
	}
	return acc.Add(scaled)
}

// Addmm computes beta·input + alpha·(mat1@mat2) (aten::addmm, torch
// functional order: input first). beta=0 不读 input；input 对 mm 结果广播。
// Backward 三向：mat1/mat2 走 alpha 缩放后的 matmul 梯度，input 拿 beta·grad
// （beta=0 时 input 完全不进图，梯度恒零——探针钉）。
func Addmm[T DType](input, m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	var mmSizes []int
	return record("Addmm", []*Tensor[T]{m1, m2, input},
		func() (*Tensor[T], error) {
			mm, err := matmulInto(m1, m2)
			if err != nil {
				return nil, err
			}
			mmSizes = mm.impl.sizes
			return addmmScaled(input, m1, m2, beta, alpha)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gmm, err := sumToShape(g, mmSizes)
			if err != nil {
				return nil, err
			}
			gAlpha, err := unary(gmm, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			grads, err := matmulGrad(gAlpha, m1, m2)
			if err != nil {
				return nil, err
			}
			gi, err := unary(g, func(v T) T { return arith[T]().mul(beta, v) })
			if err != nil {
				return nil, err
			}
			gi, err = sumToShape(gi, input.impl.sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{grads[0], grads[1], gi}, nil
		})
}

// Addmm is the method form of Addmm (torch Tensor.addmm(mat1, mat2, ·)).
func (input *Tensor[T]) Addmm(m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return Addmm(input, m1, m2, beta, alpha)
}

// AddmmInplace writes beta·input + alpha·(mat1@mat2) back into input
// (aten::addmm_). 输出 shape 必须等于 input（torch in-place 契约），图安全
// 沿 inplaceGuard 判据。
func AddmmInplace[T DType](input, m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return inplaceWrite("addmm_", input, func() (*Tensor[T], error) {
		return addmmScaled(input, m1, m2, beta, alpha)
	})
}

// AddmmInplace is the method form of AddmmInplace.
func (input *Tensor[T]) AddmmInplace(m1, m2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddmmInplace(input, m1, m2, beta, alpha)
}

// batchedMatmulStack reduces [b,n,m] batch products by summation to [n,m]
// (aten::addbmm core): out = Σ_b a[b]@b[b].
func batchedMatmulStack[T DType](b1, b2 *Tensor[T]) (*Tensor[T], error) {
	mm, err := matmulND(b1, b2)
	if err != nil {
		return nil, err
	}
	return mm.Sum(0)
}

// Addbmm computes beta·input + alpha·Σ_b (b1[b]@b2[b]) (aten::addbmm):
// 批乘逐批求和降维，input [n,m]（或可广播的更小 rank）对 [n,m] 广播。
// beta=0 不读 input。Backward：b1[b] += α·g@b2ᵀ[b]、b2[b] += α·b1ᵀ[b]@g
// （沿批展开的 matmul 梯度再求和），input 拿 beta·grad。
func Addbmm[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if len(b1.impl.sizes) != 3 || len(b2.impl.sizes) != 3 {
		return nil, fmt.Errorf("%w: batch1 must be a 3D tensor, batch2 must be a 3D tensor, got %v and %v", ErrShapeMismatch, b1.impl.sizes, b2.impl.sizes)
	}
	if b1.impl.sizes[0] != b2.impl.sizes[0] || b1.impl.sizes[2] != b2.impl.sizes[1] {
		return nil, fmt.Errorf("%w: expected size for first two dimensions of batch2 tensor to be: [%d, %d] but got: [%d, %d]", ErrShapeMismatch, b1.impl.sizes[0], b1.impl.sizes[2], b2.impl.sizes[0], b2.impl.sizes[1])
	}
	// torch addbmm 要求 input expand 到 [n,m]：rank > 2 直接报 expand 错误（探针钉）。
	if len(input.impl.sizes) > 2 {
		return nil, fmt.Errorf("%w: expand %v with size [%d, %d]: the number of sizes provided (%d) must be greater or equal to the number of dimensions in the tensor (%d)", ErrShapeMismatch, input.impl.sizes, b1.impl.sizes[1], b2.impl.sizes[2], 2, len(input.impl.sizes))
	}
	return record("Addbmm", []*Tensor[T]{b1, b2, input},
		func() (*Tensor[T], error) {
			stack, err := batchedMatmulStack(b1, b2)
			if err != nil {
				return nil, err
			}
			acc, err := unary(stack, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			if beta == zeroTyped[T]() {
				return acc, nil
			}
			scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
			if err != nil {
				return nil, err
			}
			return acc.Add(scaled)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gAlpha, err := unary(g, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			// g [n,m] 对每批展开为 gᵀ 批视图，matmulGrad 逐批算完再 sum 回。
			batch := b1.impl.sizes[0]
			ge, err := gAlpha.Unsqueeze(0)
			if err != nil {
				return nil, err
			}
			ge, err = ge.Expand(batch, ge.impl.sizes[len(ge.impl.sizes)-2], ge.impl.sizes[len(ge.impl.sizes)-1])
			if err != nil {
				return nil, err
			}
			g1, err := matmulGrad(ge, b1, b2)
			if err != nil {
				return nil, err
			}
			gb1, err := sumToShape(g1[0], b1.impl.sizes)
			if err != nil {
				return nil, err
			}
			gb2, err := sumToShape(g1[1], b2.impl.sizes)
			if err != nil {
				return nil, err
			}
			gi, err := unary(g, func(v T) T { return arith[T]().mul(beta, v) })
			if err != nil {
				return nil, err
			}
			gi, err = sumToShape(gi, input.impl.sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gb1, gb2, gi}, nil
		})
}

// Addbmm is the method form of Addbmm (torch Tensor.addbmm(batch1, batch2, ·)).
func (input *Tensor[T]) Addbmm(b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return Addbmm(input, b1, b2, beta, alpha)
}

// AddbmmInplace writes beta·input + alpha·Σ_b (b1[b]@b2[b]) back into input
// (aten::addbmm_). 结果 shape 必须等于 input。
func AddbmmInplace[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return inplaceWrite("addbmm_", input, func() (*Tensor[T], error) {
		return Addbmm(input, b1, b2, beta, alpha)
	})
}

// AddbmmInplace is the method form of AddbmmInplace.
func (input *Tensor[T]) AddbmmInplace(b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddbmmInplace(input, b1, b2, beta, alpha)
}

// baddbmmScaled computes beta·input + alpha·(b1@b2) batchwise ([b,n,p]).
func baddbmmScaled[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	mm, err := matmulND(b1, b2)
	if err != nil {
		return nil, err
	}
	acc, err := unary(mm, func(v T) T { return arith[T]().mul(alpha, v) })
	if err != nil {
		return nil, err
	}
	if beta == zeroTyped[T]() {
		return acc, nil
	}
	scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
	if err != nil {
		return nil, err
	}
	return acc.Add(scaled)
}

// Baddbmm computes beta·input + alpha·(b1@b2) batchwise (aten::baddbmm):
// input [b,n,p]（或可广播 [1,n,p]/[n,p]）对批结果广播。beta=0 不读 input。
// Backward 三向沿批 matmul 梯度（b1: α·g@b2ᵀ、b2: α·b1ᵀ@g、input: β·grad）。
func Baddbmm[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if len(b1.impl.sizes) != 3 || len(b2.impl.sizes) != 3 {
		return nil, fmt.Errorf("%w: batch1 must be a 3D tensor, batch2 must be a 3D tensor, got %v and %v", ErrShapeMismatch, b1.impl.sizes, b2.impl.sizes)
	}
	if b1.impl.sizes[0] != b2.impl.sizes[0] || b1.impl.sizes[2] != b2.impl.sizes[1] {
		return nil, fmt.Errorf("%w: expected size for first two dimensions of batch2 tensor to be: [%d, %d] but got: [%d, %d]", ErrShapeMismatch, b1.impl.sizes[0], b1.impl.sizes[2], b2.impl.sizes[0], b2.impl.sizes[1])
	}
	return record("Baddbmm", []*Tensor[T]{b1, b2, input},
		func() (*Tensor[T], error) { return baddbmmScaled(input, b1, b2, beta, alpha) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gAlpha, err := unary(g, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			grads, err := matmulGrad(gAlpha, b1, b2)
			if err != nil {
				return nil, err
			}
			gi, err := unary(g, func(v T) T { return arith[T]().mul(beta, v) })
			if err != nil {
				return nil, err
			}
			gi, err = sumToShape(gi, input.impl.sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{grads[0], grads[1], gi}, nil
		})
}

// Baddbmm is the method form of Baddbmm (torch Tensor.baddbmm(batch1, batch2, ·)).
func (input *Tensor[T]) Baddbmm(b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return Baddbmm(input, b1, b2, beta, alpha)
}

// BaddbmmInplace writes beta·input + alpha·(b1@b2) back into input
// (aten::baddbmm_). 结果 shape 必须等于 input。
func BaddbmmInplace[T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return inplaceWrite("baddbmm_", input, func() (*Tensor[T], error) {
		return baddbmmScaled(input, b1, b2, beta, alpha)
	})
}

// BaddbmmInplace is the method form of BaddbmmInplace.
func (input *Tensor[T]) BaddbmmInplace(b1, b2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return BaddbmmInplace(input, b1, b2, beta, alpha)
}

// Addmv computes beta·input + alpha·(mat@vec) (aten::addmv, torch
// functional order: input first). beta=0 不读 input。Backward：mat:
// α·g⊗vec、vec: α·matᵀ@g、input: β·grad。
func Addmv[T DType](input, mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	if len(mat.impl.sizes) != 2 || len(vec.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: addmv expects 2-D mat and 1-D vec, got %v and %v", ErrShapeMismatch, mat.impl.sizes, vec.impl.sizes)
	}
	if mat.impl.sizes[1] != vec.impl.sizes[0] {
		return nil, fmt.Errorf("%w: size mismatch, got input (%d), mat %v, vec (%d)", ErrShapeMismatch, vec.impl.sizes[0], mat.impl.sizes, mat.impl.sizes[1])
	}
	return record("Addmv", []*Tensor[T]{mat, vec, input},
		func() (*Tensor[T], error) {
			mv, err := matmulInto(mat, vec)
			if err != nil {
				return nil, err
			}
			acc, err := unary(mv, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			if beta == zeroTyped[T]() {
				return acc, nil
			}
			scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
			if err != nil {
				return nil, err
			}
			return acc.Add(scaled)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gAlpha, err := unary(g, func(v T) T { return arith[T]().mul(alpha, v) })
			if err != nil {
				return nil, err
			}
			grads, err := matmulGrad(gAlpha, mat, vec)
			if err != nil {
				return nil, err
			}
			gi, err := unary(g, func(v T) T { return arith[T]().mul(beta, v) })
			if err != nil {
				return nil, err
			}
			gi, err = sumToShape(gi, input.impl.sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{grads[0], grads[1], gi}, nil
		})
}

// Addmv is the method form of Addmv (torch Tensor.addmv(mat, vec, ·)).
func (input *Tensor[T]) Addmv(mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return Addmv(input, mat, vec, beta, alpha)
}

// AddmvInplace writes beta·input + alpha·(mat@vec) back into input
// (aten::addmv_). 结果 shape 必须等于 input。
func AddmvInplace[T DType](input, mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return inplaceWrite("addmv_", input, func() (*Tensor[T], error) {
		mv, err := matmulInto(mat, vec)
		if err != nil {
			return nil, err
		}
		acc, err := unary(mv, func(v T) T { return arith[T]().mul(alpha, v) })
		if err != nil {
			return nil, err
		}
		if beta == zeroTyped[T]() {
			return acc, nil
		}
		scaled, err := unary(input, func(v T) T { return arith[T]().mul(beta, v) })
		if err != nil {
			return nil, err
		}
		return acc.Add(scaled)
	})
}

// AddmvInplace is the method form of AddmvInplace.
func (input *Tensor[T]) AddmvInplace(mat, vec *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddmvInplace(input, mat, vec, beta, alpha)
}

// ChainMatmul multiplies 2-D matrices in DP-optimal association
// (aten::chain_matmul; torch deprecated in favor of linalg.multi_dot —
// 该先例在 linalg.go MultiDot，本函数是 torch 钉值等价薄壳；错误文案钉
// torch: "multi_dot(): tensors %d and %d with shapes ... cannot be
// multiplied"; 空表报 "expected at least 2 matrices")。
func ChainMatmul[T DType](mats []*Tensor[T]) (*Tensor[T], error) {
	if len(mats) < 2 {
		return nil, fmt.Errorf("%w: expected at least 2 matrices, got %d", ErrShapeMismatch, len(mats))
	}
	for i, m := range mats {
		if len(m.impl.sizes) != 2 {
			return nil, fmt.Errorf("%w: Tensor dimension is %d, expected 2 instead (matrix %d)", ErrShapeMismatch, len(m.impl.sizes), i)
		}
		if i > 0 && mats[i-1].impl.sizes[1] != m.impl.sizes[0] {
			return nil, fmt.Errorf("%w: multi_dot(): tensors %d and %d with shapes [%d, %d] and [%d, %d] cannot be multiplied", ErrShapeMismatch, i-1, i, mats[i-1].impl.sizes[0], mats[i-1].impl.sizes[1], m.impl.sizes[0], m.impl.sizes[1])
		}
	}
	return MultiDot(mats)
}

// ChainMatmul is the method form of ChainMatmul.
func (first *Tensor[T]) ChainMatmul(rest ...*Tensor[T]) (*Tensor[T], error) {
	return ChainMatmul(append([]*Tensor[T]{first}, rest...))
}

// --- W57：kron / inner / ger（Kronecker 积、末维收缩积、外积别名） ---

// Kron returns the Kronecker product of a and b (aten::kron). torch 探针钉
// 语义：rank 左对齐（短侧前导补 1），输出逐维两两相乘（无独立 batch 维——
// [2,3]⊗[3]→[2,9] 探针；0-dim 侧 = 值缩放）。实现为可微组合：a→view 插
// size-1 → expand(逐维积 shape)；b 同理错位 → mul → reshape（torch 探针
// kron grad = 梯度按块配对折回，等于 sumToShape 链语义）。
func Kron[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.impl.sizes, b.impl.sizes
	if len(as) == 0 && len(bs) == 0 {
		// 0-dim ⊗ 0-dim = 标量乘积（探针 shape []，值 a₀·b₀）。
		return Mul(a, b)
	}
	rank := max(len(as), len(bs))
	// a 视图 (a0,1,a1,1,…)、b 视图 (1,b0,1,b1,…)：pair 交错布局，各维
	// expand 到 ai·bi 后逐位相乘即为克罗内克积的行主序展开。
	aV := make([]int, 0, 2*rank)
	bV := make([]int, 0, 2*rank)
	out := make([]int, 0, 2*rank)
	for i := range rank {
		ai := dimOr1(as, i, rank)
		bi := dimOr1(bs, i, rank)
		aV = append(aV, ai, 1)
		bV = append(bV, 1, bi)
		out = append(out, ai, bi)
	}
	av, err := a.leftPadReshape(aV)
	if err != nil {
		return nil, err
	}
	av, err = av.Expand(aV...)
	if err != nil {
		return nil, err
	}
	bv, err := b.leftPadReshape(bV)
	if err != nil {
		return nil, err
	}
	bv, err = bv.Expand(bV...)
	if err != nil {
		return nil, err
	}
	prod, err := av.Mul(bv)
	if err != nil {
		return nil, err
	}
	return prod.Reshape(flattenPairs(out)...)
}

// dimOr1 returns t's dim i counting from the left with size-1 padding for
// the short side (kron rank 对齐）。
func dimOr1(sizes []int, i, rank int) int {
	pad := rank - len(sizes)
	if i < pad {
		return 1
	}
	return sizes[i-pad]
}

// leftPadReshape reshapes t to sizes (前导补 1 后 numel 不变，纯重排).
func (t *Tensor[T]) leftPadReshape(sizes []int) (*Tensor[T], error) {
	return t.Reshape(sizes...)
}

// flattenPairs folds an interleaved pair layout [a0,b0,a1,b1,…] into
// [a0·b0, a1·b1, …]（克罗内克积的最终逐维 shape）。
func flattenPairs(pairs []int) []int {
	out := make([]int, len(pairs)/2)
	for i := range out {
		out[i] = pairs[2*i] * pairs[2*i+1]
	}
	return out
}

// Inner contracts the last dimension of a and b (aten::inner): out =
// a @ bᵀ over the trailing axis with independent batch dims on both sides
// （torch 探针：[2,3,4]·[5,4]→[2,3,5] 批维各自广播；1D·1D→标量；[4]·[5,6,4]
// →[5,6]，1D 侧视作 [1,n]；0-dim 侧 = 值缩放）。实现复用 matmul 内核：
// b 侧先虚化成 bT（1D → [n,1] 视图、ND → 末两维转置视图），走 matmulInto
// 与 matmulGrad（可微链同 MatMul），b 是 1D 时输出挤掉末维 1。
func Inner[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	if len(a.impl.sizes) == 0 || len(b.impl.sizes) == 0 {
		// 0-dim 侧 = 值缩放（探针 inner(0d,[2,3]) shape [2,3]）。
		return Mul(a, b)
	}
	na, nb := a.impl.sizes[len(a.impl.sizes)-1], b.impl.sizes[len(b.impl.sizes)-1]
	if na != nb {
		return nil, fmt.Errorf("%w: inner() the last dimension must match on both input tensors but got shapes %v and %v", ErrShapeMismatch, a.impl.sizes, b.impl.sizes)
	}
	oneD := len(b.impl.sizes) == 1
	bt := b
	if oneD {
		// 1D b → [1,n] 视图 → 转置 [n,1]。
		bt = transposed(mustUnsqueeze(b, 0))
	} else {
		bt = transposed(b)
	}
	out, err := matmulInto(a, bt)
	if err != nil {
		return nil, err
	}
	return record("Inner", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			if oneD {
				return out.Squeeze(-1)
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// out = a@bt：梯度沿 matmulGrad（bt 恒 rank≥2，1D a 走其
			// "1D @ ND" 分支），b 侧梯度从 bt 布局转置/挤维折回。
			g2 := g
			var err error
			if oneD {
				g2, err = g.Unsqueeze(-1)
				if err != nil {
					return nil, err
				}
			}
			grads, err := matmulGrad(g2, a, bt)
			if err != nil {
				return nil, err
			}
			gbT := grads[1]
			gbT, err = gbT.Transpose(-1, -2)
			if err != nil {
				return nil, err
			}
			if oneD {
				gbT, err = gbT.Squeeze(0)
				if err != nil {
					return nil, err
				}
			}
			gb, err := sumToShape(gbT, b.impl.sizes)
			return []*Tensor[T]{grads[0], gb}, err
		})
}

// mustUnsqueeze unsqueezes dim 0; [n]→[1,n] 在合法输入上不会失败。
func mustUnsqueeze[T DType](t *Tensor[T], dim int) *Tensor[T] {
	out, err := t.Unsqueeze(dim)
	if err != nil {
		panic(err)
	}
	return out
}

// Inner is the method form of Inner.
func (a *Tensor[T]) Inner(b *Tensor[T]) (*Tensor[T], error) { return Inner(a, b) }

// Ger returns the outer product of two 1-D tensors (aten::ger, deprecated
// alias of outer). torch 探针：ger(u,v) 与 outer(u,v) 逐位一致（同值同
// shape）；2-D 报错沿 outer（"Expected 1-D argument self"）。薄别名复用
// Outer 内核与反向。
func Ger[T DType](a, b *Tensor[T]) (*Tensor[T], error) { return Outer(a, b) }

// --- W61：matmul out_dtype 变体（aten::mm.dtype / addmm.dtype / bmm.dtype /
// baddbmm.dtype）---

// checkOutDtype mirrors torch 2.12.1 的 out_dtype 校验（meta 探针：
// common_meta_baddbmm_bmm + mm.dtype 注册检查——"out_dtype only supported
// for torch.float32 output with float16/bfloat16 inputs or same as input
// dtypes"；CPU kernel 未实现，仅 CUDA）。本仓库无 f16/bf16 DType，因此唯一
// 允许的目标 dtype 是与输入相同——语义上等价于「在目标 dtype（即输入精度）
// 下计算」，不存在算完再 cast 的路径（torch 钉结论：f16→f32 才有高精度累加，
// f32→f64 直接报不支持）。
func checkOutDtype[T, C DType]() error {
	var cin C
	if _, ok := any(cin).(T); ok {
		return nil
	}
	return fmt.Errorf("%w: out_dtype only supported for torch.float32 output with float16/bfloat16 inputs or same as input dtypes (no f16/bf16 in gotorch), got %v", ErrDTypeMismatch, cin)
}

// MmDtype computes the 2-D product with an explicit output dtype
// (aten::mm.dtype, torch.mm(input, mat2, out_dtype=...)). C==T 时与 MM 同核
// （native 计算）；跨 dtype（含 f32→f64）钉 torch 报不支持。backward 沿 MM。
func MmDtype[T, C DType](a, b *Tensor[T]) (*Tensor[C], error) {
	if err := checkOutDtype[T, C](); err != nil {
		return nil, err
	}
	out, err := MM(a, b)
	if err != nil {
		return nil, err
	}
	return any(out).(*Tensor[C]), nil
}

// MmDtype is the method form of MmDtype.
func (a *Tensor[T]) MmDtype[C DType](b *Tensor[T]) (*Tensor[C], error) {
	return MmDtype[T, C](a, b)
}

// BmmDtype computes the batched product with an explicit output dtype
// (aten::bmm.dtype). C==T 时与 Bmm 同核；dtype 校验/错误钉 torch。
func BmmDtype[T, C DType](a, b *Tensor[T]) (*Tensor[C], error) {
	if err := checkOutDtype[T, C](); err != nil {
		return nil, err
	}
	out, err := Bmm(a, b)
	if err != nil {
		return nil, err
	}
	return any(out).(*Tensor[C]), nil
}

// BmmDtype is the method form of BmmDtype.
func (a *Tensor[T]) BmmDtype[C DType](b *Tensor[T]) (*Tensor[C], error) {
	return BmmDtype[T, C](a, b)
}

// AddmmDtype computes beta·input + alpha·(mat1@mat2) with an explicit output
// dtype (aten::addmm.dtype, torch.addmm(input, mat1, mat2, out_dtype=...);
// schema: (Tensor self, Tensor mat1, Tensor mat2, ScalarType out_dtype, *,
// Scalar beta, Scalar alpha)). C==T 时与 Addmm 同核（beta=0 不读 input）。
func AddmmDtype[T, C DType](input, m1, m2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	if err := checkOutDtype[T, C](); err != nil {
		return nil, err
	}
	out, err := Addmm(input, m1, m2, beta, alpha)
	if err != nil {
		return nil, err
	}
	return any(out).(*Tensor[C]), nil
}

// AddmmDtype is the method form of AddmmDtype.
func (input *Tensor[T]) AddmmDtype[C DType](m1, m2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	return AddmmDtype[T, C](input, m1, m2, beta, alpha)
}

// BaddbmmDtype computes beta·input + alpha·(b1@b2) batchwise with an explicit
// output dtype (aten::baddbmm.dtype). C==T 时与 Baddbmm 同核。
func BaddbmmDtype[T, C DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	if err := checkOutDtype[T, C](); err != nil {
		return nil, err
	}
	out, err := Baddbmm(input, b1, b2, beta, alpha)
	if err != nil {
		return nil, err
	}
	return any(out).(*Tensor[C]), nil
}

// BaddbmmDtype is the method form of BaddbmmDtype.
func (input *Tensor[T]) BaddbmmDtype[C DType](b1, b2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	return BaddbmmDtype[T, C](input, b1, b2, beta, alpha)
}
