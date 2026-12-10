package gotorch

import "fmt"

// backward_misc.go：残余 backward 件 + forward-mode（jvp）切向规则，逐条对齐
// torch 2.12.1 探针（wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3）。
// 约定：jvp 对「前向/反向公式」做切向传播（数学规则，torch fwad 双向对照钉值）；
// aten 裸核的偏差在各条注明。

// gluJvpCheck validates dim/tangent for the glu jvp pair: dim must halve an
// even axis of primal, tangent must match primal's shape. Returns
// (dim, half, inner, outer): inner/outer are the flattened strides around
// the split axis (row-major): outer·inner·2·half = numel.
func gluJvpCheck[T DType](primal, tangent *Tensor[T], dim int) (int, int, int, int, error) {
	n := len(primal.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return 0, 0, 0, 0, fmt.Errorf("%w: glu dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	size := primal.impl.sizes[d]
	if size%2 != 0 {
		return 0, 0, 0, 0, fmt.Errorf("%w: glu dim %d has odd size %d (halving needs even)", ErrShapeMismatch, dim, size)
	}
	if !equalInts(tangent.impl.sizes, primal.impl.sizes) {
		return 0, 0, 0, 0, fmt.Errorf("%w: tangent %v must match primal %v", ErrShapeMismatch, tangent.impl.sizes, primal.impl.sizes)
	}
	half := size / 2
	inner := product(primal.impl.sizes[d:]) / size
	outer := product(primal.impl.sizes) / (inner * size)
	return d, half, inner, outer, nil
}

// GluJvp returns the forward-mode tangent of glu: d(a·σ(b)) =
// da·σ(b) + glu·(1−σ(b))·db, where gradPrimal is the saved forward glu
// output, primal the glu input and tangent its tangent
// (aten::glu_jvp；探针钉 torch.ops.aten.glu_jvp，f64 误差 ≤1e-16).
func GluJvp[T DType](gradPrimal, primal, tangent *Tensor[T], dim int) (*Tensor[T], error) {
	d, half, inner, outer, err := gluJvpCheck(primal, tangent, dim)
	if err != nil {
		return nil, err
	}
	outSizes := append([]int(nil), primal.impl.sizes...)
	outSizes[d] = half
	glu := gradPrimal.contiguousInto().impl.data
	if !equalInts(gradPrimal.impl.sizes, outSizes) {
		return nil, fmt.Errorf("%w: glu_jvp gradPrimal %v must be glu-output shaped %v", ErrShapeMismatch, gradPrimal.impl.sizes, outSizes)
	}
	p := primal.contiguousInto().impl.data
	dx := tangent.contiguousInto().impl.data
	add, mul, sub := arith[T]().add, arith[T]().mul, arith[T]().sub
	one := oneTyped[T]()
	data := make([]T, product(outSizes))
	on := 0
	for o := range outer {
		obase := o * inner * 2 * half
		for i := range inner {
			for j := range half {
				// 展平位置：obase + j·inner + i（j 沿 dim 轴），配对
				// (a_j, b_j) = (j, j+half)；glu 行主序输出位置逐个推进。
				bOff := obase + (j+half)*inner + i
				s := sigmoidStable(asFloat64(p[bOff]))
				sig := fromFloat64[T](s)
				// da·σ(b) + glu·(1−σ(b))·db
				v := mul(dx[obase+j*inner+i], sig)
				data[on] = add(v, mul(glu[on], mul(mul(sub(one, sig), dx[bOff]), one)))
				on++
			}
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	if err := out.impl.setSizesAndStrides(outSizes, nil); err != nil {
		return nil, err
	}
	return out, nil
}

// GluBackwardJvp returns the forward-mode tangent of the glu backward
// d[go·σ(b), go·a·σ(b)·(1−σ(b))] along (gradTangent for gradPrimal, tangent
// for primal): first half dgo·σ(b) + go·σ(1−σ)·db, second half
// dgo·a·σ(1−σ) + go·da·σ(1−σ) + go·a·σ(1−σ)(1−2σ)·db. Pinned against torch
// fwad (dual_level around aten glu_backward, err 1e-16). Note: aten's raw
// glu_backward_jvp kernel deviates from this mathematical rule (reads only
// grad_x[:half], ignores grad_glu — it encodes derivatives.yaml's glu_jvp
// backward, not a general tangent rule).
func GluBackwardJvp[T DType](gradPrimal, gradTangent, primal, tangent *Tensor[T], dim int) (*Tensor[T], error) {
	if !equalInts(gradPrimal.impl.sizes, gradTangent.impl.sizes) {
		return nil, fmt.Errorf("%w: glu_backward_jvp gradTangent %v must match gradPrimal %v", ErrShapeMismatch, gradTangent.impl.sizes, gradPrimal.impl.sizes)
	}
	_, half, inner, outer, err := gluJvpCheck(primal, tangent, dim)
	if err != nil {
		return nil, err
	}
	g := gradPrimal.contiguousInto().impl.data
	dg := gradTangent.contiguousInto().impl.data
	p := primal.contiguousInto().impl.data
	dx := tangent.contiguousInto().impl.data
	add, mul := arith[T]().add, arith[T]().mul
	data := make([]T, product(primal.impl.sizes))
	on := 0
	for o := range outer {
		obase := o * inner * 2 * half
		for i := range inner {
			for j := range half {
				aOff := obase + j*inner + i
				bOff := aOff + half*inner
				a := asFloat64(p[aOff])
				s := sigmoidStable(asFloat64(p[bOff]))
				da, db := asFloat64(dx[aOff]), asFloat64(dx[bOff])
				ss := s * (1 - s) // σ(1−σ)
				// dgo·σ(b) + go·σ(1−σ)·db
				data[aOff] = mul(dg[on], fromFloat64[T](s))
				data[aOff] = add(data[aOff], mul(g[on], fromFloat64[T](ss*db)))
				// dgo·a·σ(1−σ) + go·[da·σ(1−σ) + a·σ(1−σ)(1−2σ)·db]
				data[bOff] = mul(dg[on], fromFloat64[T](a*ss))
				data[bOff] = add(data[bOff], mul(g[on], fromFloat64[T](ss*(da+a*(1-2*s)*db))))
				on++
			}
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	if err := out.impl.setSizesAndStrides(primal.impl.sizes, nil); err != nil {
		return nil, err
	}
	return out, nil
}

// GluJvp is the method form of GluJvp (receiver = saved forward output).
func (t *Tensor[T]) GluJvp(primal, tangent *Tensor[T], dim int) (*Tensor[T], error) {
	return GluJvp(t, primal, tangent, dim)
}

// GluBackwardJvp is the method form of GluBackwardJvp (receiver = gradPrimal).
func (t *Tensor[T]) GluBackwardJvp(gradTangent, primal, tangent *Tensor[T], dim int) (*Tensor[T], error) {
	return GluBackwardJvp(t, gradTangent, primal, tangent, dim)
}
