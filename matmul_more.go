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
