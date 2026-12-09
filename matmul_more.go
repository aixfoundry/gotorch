package gotorch

// matmul_more.go：matmul 域薄包装（Mv）与 conj_physical 物理/原地版。
// 只调用既有内核（matmulInto/record/unary/conjVal），不新增计算循环。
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
