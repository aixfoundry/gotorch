package gotorch

import (
	"fmt"
	"math"
)

// Norm returns the p-norm over dims (aten::norm.ScalarOpt_dim). Supported p
// values are 1, 2 and +Inf; anything else errors. keepdims keeps the reduced
// dims as size 1. Backward is the analytic gradient; p=2 takes 0 at x=0.
func (t *Tensor[T]) Norm(p float64, dims []int, keepdims bool) (*Tensor[T], error) {
	if p != 1 && p != 2 && !math.IsInf(p, 1) {
		return nil, fmt.Errorf("%w: norm p=%v (supported 1, 2, +Inf)", ErrShapeMismatch, p)
	}
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	keepShape := make([]int, len(sizes))
	outShape := make([]int, 0, len(sizes))
	for i := range sizes {
		if drop[i] {
			keepShape[i] = 1
		} else {
			keepShape[i] = sizes[i]
			outShape = append(outShape, sizes[i])
		}
	}
	var vals, maxAbs []float64
	return record("Norm", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			out, v, m, err := normForward(t, drop, keepShape, outShape, p, keepdims)
			vals, maxAbs = v, m
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return normBackward(g, t, drop, vals, maxAbs, p)
		},
		// jvp：slot 内 Σ ∂out/∂x⊙t（p=1 sign；p=2 x/‖x‖；inf 极值位置
		// sign 均值——torch 探针钉平局 (Σt·sign)/tie_count）。
		func(_, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			outNum := product(o.Impl.Sizes)
			sums := make([]float64, outNum)
			counts := make([]int, outNum)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.IterSeq() {
				of := outIndex(idx, sizes, drop)
				gv := asFloat64(flatValue(tans[0], i))
				x := asFloat64(v)
				switch {
				case p == 1:
					sums[of] += gv * signFloat(x)
				case p == 2:
					norm := asFloat64(flatValue(o, of))
					if norm != 0 {
						sums[of] += gv * x / norm
					}
				default:
					mx := asFloat64(flatValue(o, of))
					if mx > 0 && math.Abs(x) == mx {
						sums[of] += gv * signFloat(x)
						counts[of]++
					}
				}
				increment(idx, sizes)
				i++
			}
			data := make([]T, outNum)
			for j := range data {
				c := counts[j]
				if p != 1 && p != 2 && c > 1 {
					data[j] = fromFloat64[T](sums[j] / float64(c))
				} else {
					data[j] = fromFloat64[T](sums[j])
				}
			}
			tan := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = tan.Impl.SetSizesAndStrides(o.Impl.Sizes, nil)
			return tan, nil
		})
}

// Norm is the function form of (*Tensor[T]).Norm.
func Norm[T DType](t *Tensor[T], p float64, dims []int, keepdims bool) (*Tensor[T], error) {
	return t.Norm(p, dims, keepdims)
}

// normForward computes the norm values (flat over the output slots) and, for
// p=+Inf, the per-slot max absolute value.
func normForward[T DType](t *Tensor[T], drop []bool, keepShape, outShape []int, p float64, keepdims bool) (*Tensor[T], []float64, []float64, error) {
	sizes := t.Impl.Sizes
	outNum := product(keepShape)
	sums := make([]float64, outNum)
	maxAbs := make([]float64, outNum)
	seen := make([]bool, outNum)
	idx := make([]int, len(sizes))
	for v := range t.IterSeq() {
		of := outIndex(idx, sizes, drop)
		a := math.Abs(asFloat64(v))
		switch {
		case p == 1:
			sums[of] += a
		case p == 2:
			sums[of] += a * a
		default:
			if !seen[of] || a > maxAbs[of] {
				maxAbs[of], seen[of] = a, true
			}
		}
		increment(idx, sizes)
	}
	vals := make([]float64, outNum)
	data := make([]T, outNum)
	for i := range vals {
		switch {
		case p == 1:
			vals[i] = sums[i]
		case p == 2:
			vals[i] = math.Sqrt(sums[i])
		default:
			vals[i] = maxAbs[i]
		}
		data[i] = fromFloat64[T](vals[i])
	}
	outKeep, err := tensorFrom(data, keepShape)
	if err != nil {
		return nil, nil, nil, err
	}
	if keepdims {
		return outKeep, vals, maxAbs, nil
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(outShape, nil)
	return out, vals, maxAbs, nil
}

// normBackward computes the analytic norm gradient.
func normBackward[T DType](g *Tensor[T], t *Tensor[T], drop []bool, vals, maxAbs []float64, p float64) ([]*Tensor[T], error) {
	sizes := t.Impl.Sizes
	data := make([]T, t.Impl.Numel)
	idx := make([]int, len(sizes))
	i := 0
	for v := range t.IterSeq() {
		of := outIndex(idx, sizes, drop)
		gv := asFloat64(flatValue(g, of))
		x := asFloat64(v)
		var d float64
		switch {
		case p == 1:
			d = gv * signFloat(x)
		case p == 2:
			if vals[of] != 0 {
				d = gv * x / vals[of]
			}
		default:
			if maxAbs[of] > 0 && math.Abs(x) == maxAbs[of] {
				d = gv * signFloat(x)
			}
		}
		data[i] = fromFloat64[T](d)
		increment(idx, sizes)
		i++
	}
	ga, err := tensorFrom(data, sizes)
	return []*Tensor[T]{ga}, err
}

// signFloat returns -1, 0 or +1.
func signFloat(x float64) float64 {
	switch {
	case x > 0:
		return 1
	case x < 0:
		return -1
	default:
		return 0
	}
}

// Prod returns the product of all elements as a 0-dim tensor (aten::prod).
// Backward computes each cofactor as the product of the other elements, which
// stays exact when some inputs are zero.
//
// shortcut: backward is O(n²), recomputing each cofactor directly; replace
// with prefix/suffix products if Prod is used on large tensors.
func (t *Tensor[T]) Prod() (*Tensor[T], error) {
	vals := make([]T, 0, t.Impl.Numel)
	for v := range t.IterSeq() {
		vals = append(vals, v)
	}
	return record("Prod", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mul := arith[T]().mul
			p := oneTyped[T]()
			for _, v := range vals {
				p = mul(p, v)
			}
			return scalarTensor(p), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gv, err := g.Item()
			if err != nil {
				return nil, err
			}
			mul := arith[T]().mul
			data := make([]T, len(vals))
			for i := range vals {
				p := oneTyped[T]()
				for j := range vals {
					if i != j {
						p = mul(p, vals[j])
					}
				}
				data[i] = mul(gv, p)
			}
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		},
		// jvp：Σ t_i·cofactor_i（零元素语义沿 cofactor 精确重算，探针
		// prod/prod_zero）。
		func(_, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			mul := arith[T]().mul
			add := arith[T]().add
			acc := zeroTyped[T]()
			for i := range vals {
				p := oneTyped[T]()
				for j := range vals {
					if i != j {
						p = mul(p, vals[j])
					}
				}
				acc = add(acc, mul(flatValue(tans[0], i), p))
			}
			return scalarTensor(acc), nil
		})
}

// Prod is the function form of (*Tensor[T]).Prod.
func Prod[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Prod() }

// NuclearNorm returns the nuclear norm (sum of singular values) of the
// matrices in the last two dims, or over the given dim pair (torch
// nuclear_norm / linalg.matrix_norm(A, 'nuc', dims)；torch 2.12 已把
// nuclear_norm 标记 deprecated，语义钉 linalg.matrix_norm)。dims 为 nil 时
// 2-D 输入归约为 0-dim 标量、>2-D 输入按最后两维逐矩阵返回 batch 形状；
// dims 恰好两个（可负，归一后须不同）。backward：dA = U·diag(g)·Vh（和式
// 经奇异向量行/列空间；奇异值退化时病态，与 Svdvals 同约定）。
func nuclearNormImpl[T DType](t *Tensor[T], dims []int, keepdims bool) (*Tensor[T], error) {
	const op = "nuclear_norm"
	if err := rejectComplex[T](op); err != nil {
		return nil, err
	}
	m, n, batch, err := lastMatDims(t, op, false)
	if err != nil {
		return nil, err
	}
	if len(dims) > 2 {
		return nil, fmt.Errorf("%w: %s dims must be a pair, got %v", ErrDimInvalid, op, dims)
	}
	// dims 归一：nil 或空 → 最后两维；否则恰两个不同维。
	var drop []bool
	sizes := t.Impl.Sizes
	if len(dims) == 0 {
		drop = make([]bool, len(sizes))
		drop[len(sizes)-2], drop[len(sizes)-1] = true, true
	} else {
		if len(dims) != 2 {
			return nil, fmt.Errorf("%w: %s dims must be a pair, got %v", ErrDimInvalid, op, dims)
		}
		d1, d2 := normDim(dims[0], len(sizes)), normDim(dims[1], len(sizes))
		if d1 < 0 || d2 < 0 || d1 == d2 {
			return nil, fmt.Errorf("%w: %s dims must be different in range, got %v", ErrDimInvalid, op, dims)
		}
		drop = make([]bool, len(sizes))
		drop[d1], drop[d2] = true, true
		// 转置视图把所选两维搬到末尾，逐矩阵 SVD 复用 last-two-dims 内核。
		// permuteView 不带 autograd meta，会断图——走可记录的 Permute
		// （backward 恒等逆置换，梯度流回原输入）。
		perm := make([]int, 0, len(sizes))
		for i := range sizes {
			if !drop[i] {
				perm = append(perm, i)
			}
		}
		perm = append(perm, d1, d2)
		tp, perr := t.Permute(perm...)
		if perr != nil {
			return nil, perr
		}
		t = tp
		m, n = sizes[d1], sizes[d2]
		// batch 须按转置后的张量重算（entry 的 batch 对应原 last-two-dims）。
		_, _, batch, err = lastMatDims(t, op, false)
		if err != nil {
			return nil, err
		}
	}
	batchShape := batchShapeOf(t)
	outShape := batchShape
	if keepdims {
		outShape = make([]int, len(sizes))
		for i := range sizes {
			if drop[i] {
				outShape[i] = 1
			} else {
				outShape[i] = sizes[i]
			}
		}
	}
	aBases := matBases(t, batch)
	p := min(m, n)
	// outShape 的元素数：keepdims 或 dims 变体 → 每槽一个值（batch*p 折叠成
	// 槽和）；nil dims 2-D → 单标量；nil dims batch → 每矩阵一个和。
	outNum := product(outShape)
	return record(op, []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			// 每个输出槽 = 对应矩阵的 Σσ（nuclear norm 本义），槽布局按
			// outShape 行major（batchShape 序 = matBases 序）。
			sums := make([]float64, outNum)
			for b := range batch {
				_, sm, _ := svdThin(matToF64(t, aBases[b], m, n), m, n)
				s := 0.0
				for _, sv := range sm[:p] {
					s += sv
				}
				sums[b] = s
			}
			data := make([]T, outNum)
			for i, v := range sums {
				data[i] = fromFloat64[T](v)
			}
			return tensorFrom(data, outShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			// dA = Σⱼ g·uⱼ·vⱼᵀ（svdvals 闭式，无 1/s 权重；torch autograd
			// 探针钉 2x2 与 U@Vh 一致）。m<n 分支经 svdThin 的转置路径拿不到
			// 完整 V（u 是 m x m、vh 只有 p x p），直接对 Aᵀ 跑 svdJacobi
			// （m>=n 分支 u/v 全量可用）再转置回来。输出按 t 的逻辑连续布局
			// （b*m*n + i*n + k；dims 变体的 t 是 Permute 视图，其存储偏移
			// 与逻辑序不同——Permute backward 期望连续梯度）。
			data := make([]T, t.Impl.Numel)
			for b := range batch {
				am := matToF64(t, aBases[b], m, n)
				gb := asFloat64(flatValue(gc, b))
				if gb == 0 {
					continue
				}
				base := b * m * n
				if m >= n {
					u, _, v := svdJacobi(append([]float64(nil), am...), m, n)
					// v 的第 j 列 = vⱼ：vⱼ[k] = v[k*n+j]。
					vh := make([]float64, 0, p*n)
					for j := range p {
						for k := range n {
							vh = append(vh, v[k*n+j])
						}
					}
					for j := range p {
						for i := range m {
							for k := range n {
								idx := base + i*n + k
								data[idx] = fromFloat64[T](
									asFloat64(data[idx]) + gb*u[i*p+j]*vh[j*n+k])
							}
						}
					}
				} else {
					// Aᵀ (n x m) 的 Jacobi：u' 列 = uⱼ（在 n 空间）、v' 列 =
					// vⱼ（在 m 空间）；dAᵀ = Σ g·u'ⱼ·v'ⱼᵀ，dA 转置回。
					ut, _, vt := svdJacobi(transposeF64(am, m, n), n, m)
					dT := make([]float64, m*n)
					for j := range p {
						for i := range n {
							for k := range m {
								dT[i*m+k] += gb * ut[i*m+j] * vt[k*n+j]
							}
						}
					}
					for i := range m {
						for k := range n {
							idx := base + i*n + k
							data[idx] = fromFloat64[T](asFloat64(data[idx]) + dT[k*m+i])
						}
					}
				}
			}
			ga, err := tensorFrom(data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
}

// NuclearNorm is the method form of NuclearNorm.
func (t *Tensor[T]) NuclearNorm(dims []int, keepdims bool) (*Tensor[T], error) {
	return nuclearNormImpl(t, dims, keepdims)
}

// NuclearNorm is the function form of (*Tensor[T]).NuclearNorm.
func NuclearNorm[T DType](t *Tensor[T], dims []int, keepdims bool) (*Tensor[T], error) {
	return nuclearNormImpl(t, dims, keepdims)
}

// NormExceptDim computes the L2 norm over all dims except dim (aten::
// norm_except_dim, weight_norm 的分母；p=2 — aten 的 pow 形参本壳固定 2).
// 探针钉 dim 语义：dim == -1 → 全维归约成标量（torch weight_norm.cpp 特例）；
// 其余 keepdim=true 输出除 dim 外全 1（rank3 dim1 → (1,3,1)）；rank1 dim0
// 无维可归约 → 逐元 |x|。keepdim=false 压掉被归约维。Backward: g·x/vals.
func NormExceptDim[T DType](t *Tensor[T], dim int, keepdim bool) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	if dim == -1 {
		// 全维归约 → 标量（探针 r3 dim-1 → ()）。
		ss := 0.0
		for v := range t.IterSeq() {
			f := asFloat64(v)
			ss += f * f
		}
		val := math.Sqrt(ss)
		return record("NormExceptDim", []*Tensor[T]{t},
			func() (*Tensor[T], error) { return Full(fromFloat64[T](val)) },
			func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
				gf := asFloat64(flatValue(g, 0))
				data := make([]T, t.Impl.Numel)
				i := 0
				for v := range t.IterSeq() {
					x := asFloat64(v)
					if val != 0 {
						data[i] = fromFloat64[T](gf * x / val)
					}
					i++
				}
				return []*Tensor[T]{contigLike(t, data)}, nil
			})
	}
	if dim < -n || dim >= n {
		return nil, fmt.Errorf("%w: Dimension out of range (expected to be in range of [%d, %d], but got %d)", ErrDimInvalid, -n, n-1, dim)
	}
	d := normDim(dim, n)
	drop := make([]bool, n)
	for i := range n {
		drop[i] = i != d
	}
	sizes := t.Impl.Sizes
	keepShape := make([]int, n)
	outShape := []int{sizes[d]}
	for i := range n {
		if drop[i] {
			keepShape[i] = 1
		} else {
			keepShape[i] = sizes[i]
		}
	}
	noReduce := n == 1 // rank1 dim0：无归约维 → 逐元 |x|（探针 [0,1,2,3]）
	var vals []float64
	return record("NormExceptDim", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			out, vs, _, err := normForward(t, drop, keepShape, outShape, 2, true)
			vals = vs
			if noReduce || keepdim {
				return out, err
			}
			return (&Tensor[T]{Impl: out.Impl}).Reshape(outShape...)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			idx := make([]int, n)
			i := 0
			for v := range t.IterSeq() {
				x := asFloat64(v)
				of := outIndex(idx, sizes, drop)
				if !noReduce && vals[of] != 0 {
					data[i] = fromFloat64[T](asFloat64(flatValue(g, of)) * x / vals[of])
				} else if noReduce {
					// |x| 逐元导数 = sign(x)
					data[i] = fromFloat64[T](asFloat64(flatValue(g, of)) * signFloat(x))
				}
				i++
				increment(idx, sizes)
			}
			return []*Tensor[T]{contigLike(t, data)}, nil
		})
}

// NormExceptDim is the method form of NormExceptDim.
func (t *Tensor[T]) NormExceptDim(dim int, keepdim bool) (*Tensor[T], error) {
	return NormExceptDim(t, dim, keepdim)
}

// Renorm rescales every sub-tensor along dim whose p-norm (computed over all
// other dims) exceeds maxnorm down to exactly maxnorm (aten::renorm). p must
// be 1, 2 or +Inf and maxnorm positive. Backward follows the aten
// renorm_backward formula with invnorm = 1/(norm+1e-7):
//
//	norm > maxnorm → maxnorm·invnorm·(grad − invnorm·nb),  else grad
//
// where nb is the norm gradient carrying Σ_reduce(self·grad) upstream.
func (t *Tensor[T]) Renorm(p float64, dim int, maxnorm float64) (*Tensor[T], error) {
	if p != 1 && p != 2 && !math.IsInf(p, 1) {
		return nil, fmt.Errorf("%w: renorm p=%v (supported 1, 2, +Inf)", ErrShapeMismatch, p)
	}
	if maxnorm <= 0 {
		return nil, fmt.Errorf("%w: renorm maxnorm %v (want > 0)", ErrShapeMismatch, maxnorm)
	}
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: renorm dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	reduceDims := make([]int, 0, n-1)
	for i := range n {
		if i != d {
			reduceDims = append(reduceDims, i)
		}
	}
	sizes := t.Impl.Sizes
	drop, err := reduceMask(sizes, reduceDims)
	if err != nil {
		return nil, err
	}
	keepShape := make([]int, n)
	for i := range n {
		if drop[i] {
			keepShape[i] = 1
		} else {
			keepShape[i] = sizes[i]
		}
	}
	var vals, maxAbs []float64
	return record("Renorm", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			_, ns, ma, err := normForward(t, drop, keepShape, nil, p, true)
			if err != nil {
				return nil, err
			}
			vals, maxAbs = ns, ma
			data := make([]T, t.Impl.Numel)
			idx := make([]int, n)
			i := 0
			for x := range t.IterSeq() {
				nv := vals[outIndex(idx, sizes, drop)]
				if nv > maxnorm {
					data[i] = scaleFloat(x, maxnorm/nv)
				} else {
					data[i] = x
				}
				i++
				increment(idx, sizes)
			}
			return contigLike(t, data), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			prod, err := binaryOp(nil, t, g, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gradOut, err := reduceKeep(prod, reduceDims, true, addRed[T])
			if err != nil {
				return nil, err
			}
			nbs, err := normBackward(gradOut, t, drop, vals, maxAbs, p)
			if err != nil {
				return nil, err
			}
			nb := nbs[0]
			data := make([]T, t.Impl.Numel)
			idx := make([]int, n)
			i := 0
			for gv := range g.IterSeq() {
				of := outIndex(idx, sizes, drop)
				if nv := vals[of]; nv > maxnorm {
					inv := 1 / (nv + 1e-7)
					// nb has self's shape; read the same logical position.
					nbv := asFloat64(flatValue(nb, i))
					data[i] = fromFloat64[T](maxnorm * inv * (asFloat64(gv) - inv*nbv))
				} else {
					data[i] = gv
				}
				i++
				increment(idx, sizes)
			}
			return []*Tensor[T]{contigLike(t, data)}, nil
		},
		// jvp：子向量 norm 链复合（torch 探针 jvp_s3_final.py：rescale 槽
		// f = maxnorm/(nv+1e-7)——与 backward 的 inv 约定同源，forward 值
		// 1.7→0.99999994 逐位吻合；dy = t·f + x·(−f²·maxnorm·dnv)，
		// dnv = 道内 Σ∂nv/∂x·t（p=1 sign 和；p=2 Σx·t/nv；inf 极值位）。
		// passthrough 槽（nv ≤ maxnorm）切线直通。
		func(_ []*Tensor[T], tan []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			// 道内 dnv：norm 对 x 的偏导逐元素（normBackward cot=1 公式）
			slotOf := func(idx []int) int { return outIndex(idx, sizes, drop) }
			dnv := make([]float64, len(vals))
			idx := make([]int, n)
			i := 0
			tan0 := tan[0]
			for v := range t.IterSeq() {
				of := slotOf(idx)
				gv := asFloat64(flatValue(tan0, i))
				x := asFloat64(v)
				switch {
				case p == 1:
					dnv[of] += gv * signFloat(x)
				case p == 2:
					if nv := vals[of]; nv != 0 {
						dnv[of] += gv * x / nv
					}
				default:
					if maxAbs[of] > 0 && math.Abs(x) == maxAbs[of] {
						dnv[of] += gv * signFloat(x)
					}
				}
				increment(idx, sizes)
				i++
			}
			data := make([]T, t.Impl.Numel)
			idx = make([]int, n)
			i = 0
			for x := range t.IterSeq() {
				of := slotOf(idx)
				tx := asFloat64(flatValue(tan0, i))
				if nv := vals[of]; nv > maxnorm {
					inv := 1 / (nv + 1e-7)
					f := maxnorm * inv
					d := -f * inv * dnv[of]
					data[i] = fromFloat64[T](asFloat64(x)*d + tx*f)
				} else {
					data[i] = fromFloat64[T](tx)
				}
				increment(idx, sizes)
				i++
			}
			return contigLike(t, data), nil
		})
}

// Renorm is the function form of (*Tensor[T]).Renorm.
func Renorm[T DType](t *Tensor[T], p float64, dim int, maxnorm float64) (*Tensor[T], error) {
	return t.Renorm(p, dim, maxnorm)
}

// ClampMin clamps to at least min (aten::clamp_min). Backward passes the
// gradient only where self > min (strict, per torch).
