package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// dtype_ops.go：跨 dtype/复数域算子（torch.complex/real/imag/angle/conj/
// view_as_real/view_as_complex/resolve_neg/resolve_conj + dtype 转换族）。
// 复数方案沿 fft.go 先例：DType 已含 complex64/128，内核统一 complex128
//（cmplxVal/fromCmplx）；跨 dtype 图回传沿 promoteComplex/RealSink 先例
//（fft.go）。视图算子复用 impl 的 offset/strides 共享机制（view.go）。

// sinkAny accumulates gt into t's .grad when F and T coincide at runtime
// (angle 实输入：输出 dtype F == 输入 dtype T；跨 dtype 无梯度可回传).
func sinkAny[F, T DType](t *Tensor[T], gt *Tensor[F]) error {
	g, ok := any(gt).(*Tensor[T])
	if !ok {
		return nil
	}
	return accumInto(t, g)
}

// c128Data materializes x's values as contiguous complex128 (值提升，仅读).
func c128Data[T DType](x *Tensor[T]) []complex128 {
	data := make([]complex128, x.Impl.Numel)
	for i := range x.Impl.Numel {
		data[i] = cmplxVal(flatValue(x, i))
	}
	return data
}

// ---- 1. Complex（re + im → complex，可微）----

// Complex combines real and imaginary parts into a complex tensor
// (aten::complex). Inputs broadcast (torch.complex(re, im)).
// Backward: d/dre = real(g)，d/dim = i·imag(g) 的值语义（torch 钉值：
// re.grad=g.real、im.grad=g.imag）.
func Complex[T, C DType](re, im *Tensor[T]) (*Tensor[C], error) {
	shape, err := broadcastShapes(re.Impl.Sizes, im.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	rg, ig := requiresGradOf(re), requiresGradOf(im)
	outImpl := &TensorImpl[C]{Data: make([]C, product(shape))}
	if err := outImpl.SetSizesAndStrides(shape, nil); err != nil {
		return nil, err
	}
	out := &Tensor[C]{Impl: outImpl}
	for i := range outImpl.Numel {
		a := re.Impl.Offset + revMapOffset(re.Impl.Sizes, re.Impl.Strides, broadcastFlat(re.Impl.Sizes, shape, i))
		b := im.Impl.Offset + revMapOffset(im.Impl.Sizes, im.Impl.Strides, broadcastFlat(im.Impl.Sizes, shape, i))
		ra, rb := cmplxVal(re.Impl.Data[a]), cmplxVal(im.Impl.Data[b])
		outImpl.Data[i] = fromCmplx[C](complex(real(ra), real(rb)))
	}
	if !gradMode || (!rg && !ig) {
		return out, nil
	}
	// 图上跨 dtype 沿 fft.go：节点挂在 complex128 视角（C 运行时即 complex128
	// 才可微；torch 同样要求输出 complex 才有复数 autograd）。
	outC, ok := any(out).(*Tensor[complex128])
	if !ok {
		return out, nil
	}
	node := &Node[complex128]{Name: "Complex", NextEdges: []Edge[complex128]{
		edgeOfC(re), edgeOfC(im)}}
	node.Apply = func(g *Tensor[complex128]) ([]*Tensor[complex128], error) {
		gc := g.Contiguous()
		// Complex backward（torch 钉值）：re.grad = real(g)，im.grad = imag(g)。
		reD := make([]T, gc.Impl.Numel)
		imD := make([]T, gc.Impl.Numel)
		for i, v := range gc.Impl.Data {
			c := cmplxVal(v)
			reD[i] = fromCmplx[T](complex(real(c), 0))
			imD[i] = fromCmplx[T](complex(imag(c), 0))
		}
		if rg {
			gt, err := tensorFrom(reD, shape)
			if err != nil {
				return nil, err
			}
			if err := accumInto(re, gt); err != nil {
				return nil, err
			}
		}
		if ig {
			gt, err := tensorFrom(imD, shape)
			if err != nil {
				return nil, err
			}
			if err := accumInto(im, gt); err != nil {
				return nil, err
			}
		}
		return nil, nil
	}
	outC.Impl.GradFn = node
	outC.Impl.RequiresGrad = true
	return out, nil
}

// edgeOfC builds the complex-view graph edge for a real leaf whose gradient
// the op's Apply writes directly（Complex 直接写叶子 .grad）；边供引擎计数，
// Leaf 槽位 nil——叶子积累已在 Apply 内完成（RealSink 先例）。
func edgeOfC[T DType](x *Tensor[T]) Edge[complex128] {
	if !requiresGradOf(x) {
		return Edge[complex128]{}
	}
	return Edge[complex128]{Fn: &Node[complex128]{Name: "PartSink",
		Apply: func(g *Tensor[complex128]) ([]*Tensor[complex128], error) { return nil, nil }}}
}

// broadcastFlat maps output flat index i to the input's flat index under
// broadcasting (size-1 dims collapse).
func broadcastFlat(srcSizes, shape []int, flat int) int {
	// 从输出 flat 反推各维坐标，再按 src 的 size-1 维折叠。
	n := len(shape)
	idx := make([]int, n)
	rem := flat
	for i := n - 1; i >= 0; i-- {
		idx[i] = rem % shape[i]
		rem /= shape[i]
	}
	off := n - len(srcSizes)
	mul := 1
	out := 0
	for i, srcSize := range slices.Backward(srcSizes) {
		d := idx[i+off]
		if srcSize == 1 {
			d = 0
		}
		out += d * mul
		mul *= srcSize
	}
	return out
}

// Complex is also exposed as a method form (算子双形态).
func (t *Tensor[T]) Complex(im *Tensor[T]) (*Tensor[complex128], error) {
	return Complex[T, complex128](t, im)
}

// ---- 2. Real / Imag（复 → 实，梯度直通）----

// Real returns the real part as a real-dtype tensor (aten::real). Same-dtype
// real input returns the input itself (torch: x.real is x for real dtypes).
// Backward（torch 钉值）: z.grad = g + 0i.
func Real[T, F DType](z *Tensor[T]) (*Tensor[F], error) {
	if isRealType[T]() {
		// torch 探针：实输入 real 返回自身；跨 dtype 走转换族语义。
		return convertOut[T, F](z)
	}
	data := make([]F, z.Impl.Numel)
	for i := range z.Impl.Numel {
		data[i] = fromCmplx[F](complex(real(cmplxVal(flatValue(z, i))), 0))
	}
	out, _ := tensorFrom(data, z.Impl.Sizes)
	if !gradMode || !requiresGradOf(z) {
		return out, nil
	}
	node := &Node[F]{Name: "Real", NextEdges: []Edge[F]{}}
	node.Apply = func(g *Tensor[F]) ([]*Tensor[F], error) {
		// torch 钉值：real backward z.grad = g + 0i（导数 1，直通实部）。
		if err := realSinkC(z, g); err != nil {
			return nil, err
		}
		return nil, nil
	}
	out.Impl.GradFn = node
	out.Impl.RequiresGrad = true
	return out, nil
}

// Imag returns the imaginary part as a real-dtype tensor (aten::imag).
// Backward（torch 钉值）: z.grad = i·g.
func Imag[T, F DType](z *Tensor[T]) (*Tensor[F], error) {
	if isRealType[T]() {
		// torch: 实输入 imag 返回全零张量（非视图）。
		zeros := make([]F, z.Impl.Numel)
		out, _ := tensorFrom(zeros, z.Impl.Sizes)
		return out, nil
	}
	data := make([]F, z.Impl.Numel)
	for i := range z.Impl.Numel {
		data[i] = fromCmplx[F](complex(imag(cmplxVal(flatValue(z, i))), 0))
	}
	out, _ := tensorFrom(data, z.Impl.Sizes)
	if !gradMode || !requiresGradOf(z) {
		return out, nil
	}
	node := &Node[F]{Name: "Imag", NextEdges: []Edge[F]{}}
	node.Apply = func(g *Tensor[F]) ([]*Tensor[F], error) {
		if err := imagSinkC(z, g); err != nil {
			return nil, err
		}
		return nil, nil
	}
	out.Impl.GradFn = node
	out.Impl.RequiresGrad = true
	return out, nil
}

// realSinkC accumulates g（real dtype）into complex leaf z's .grad as g+0i.
func realSinkC[F, C DType](z *Tensor[C], g *Tensor[F]) error {
	gc := g.Contiguous()
	data := make([]C, gc.Impl.Numel)
	for i, v := range gc.Impl.Data {
		data[i] = fromCmplx[C](complex(real(cmplxVal(v)), 0))
	}
	gt, err := tensorFrom(data, gc.Impl.Sizes)
	if err != nil {
		return err
	}
	return accumInto(z, gt)
}

// imagSinkC accumulates g into complex leaf z's .grad as i·g（imag 钉值）.
func imagSinkC[F, C DType](z *Tensor[C], g *Tensor[F]) error {
	gc := g.Contiguous()
	data := make([]C, gc.Impl.Numel)
	for i, v := range gc.Impl.Data {
		data[i] = fromCmplx[C](complex(0, real(cmplxVal(v))))
	}
	gt, err := tensorFrom(data, gc.Impl.Sizes)
	if err != nil {
		return err
	}
	return accumInto(z, gt)
}

// accumInto accumulates gt into t's .grad (AccumulateGrad body).
func accumInto[T DType](t *Tensor[T], gt *Tensor[T]) error {
	if t.Impl.Grad == nil {
		t.Impl.Grad = gt
		return nil
	}
	sum, err := binaryOp(nil, t.Impl.Grad, gt, arith[T]().add)
	if err != nil {
		return err
	}
	t.Impl.Grad = sum
	return nil
}

// ---- 3. ViewAsReal / ViewAsComplex（零拷贝视图）----

// ViewAsReal reinterprets a complex tensor [..., N] as a real tensor
// [..., N, 2] sharing storage (aten::view_as_real). Go 泛型下无法零拷贝
// 重解释元素类型（impl.data 是 []T，无 unsafe），这里物化为拷贝并在
// 报告注明与 torch 视图语义的差异；形状/ strides 语义与 torch 一致。
func ViewAsReal[T, F DType](z *Tensor[T]) (*Tensor[F], error) {
	if isRealType[T]() {
		return nil, fmt.Errorf("%w: view_as_real on real tensor", ErrDTypeMismatch)
	}
	n := z.Impl.Numel
	outSizes := append(append([]int{}, z.Impl.Sizes...), 2)
	data := make([]F, 2*n)
	for i := range n {
		c := cmplxVal(flatValue(z, i))
		data[2*i] = fromCmplx[F](complex(real(c), 0))
		data[2*i+1] = fromCmplx[F](complex(imag(c), 0))
	}
	out, err := tensorFrom(data, outSizes)
	if err != nil {
		return nil, err
	}
	if !gradMode || !requiresGradOf(z) {
		return out, nil
	}
	// backward（torch 钉值）：[..,2] 实种子按 (re,im) 对折回复数种子。
	node := &Node[F]{Name: "ViewAsReal", NextEdges: []Edge[F]{}}
	node.Apply = func(g *Tensor[F]) ([]*Tensor[F], error) {
		gc := g.Contiguous()
		data := make([]T, z.Impl.Numel)
		for i := range z.Impl.Numel {
			re := real(cmplxVal(gc.Impl.Data[2*i]))
			im := real(cmplxVal(gc.Impl.Data[2*i+1]))
			data[i] = fromCmplx[T](complex(re, im))
		}
		gt, err := tensorFrom(data, z.Impl.Sizes)
		if err != nil {
			return nil, err
		}
		if err := accumInto(z, gt); err != nil {
			return nil, err
		}
		return nil, nil
	}
	out.Impl.GradFn = node
	out.Impl.RequiresGrad = true
	return out, nil
}

// ViewAsComplex reinterprets a real tensor [..., 2] as complex (aten::view_
// as_complex). torch 语义（探针钉定）：尾维 size 必须为 2、尾维 stride 必须为
// 1、其余维 stride 须被 2 整除；dtype 须为浮点。物化为拷贝（同上，报告注明）。
func ViewAsComplex[T, C DType](r *Tensor[T]) (*Tensor[C], error) {
	if !isRealType[T]() {
		return nil, fmt.Errorf("%w: view_as_complex on complex tensor", ErrDTypeMismatch)
	}
	n := len(r.Impl.Sizes)
	if n == 0 || r.Impl.Sizes[n-1] != 2 {
		return nil, fmt.Errorf("%w: view_as_complex: last dim size %v, want 2", ErrShapeMismatch, lastDim(r))
	}
	if r.Impl.Strides[n-1] != 1 {
		return nil, fmt.Errorf("%w: view_as_complex: last dim stride %d, want 1", ErrViewIncompatible, r.Impl.Strides[n-1])
	}
	for i := range n - 1 {
		if r.Impl.Strides[i]%2 != 0 {
			return nil, fmt.Errorf("%w: view_as_complex: stride[%d]=%d not divisible by 2", ErrViewIncompatible, i, r.Impl.Strides[i])
		}
	}
	pairs := product(r.Impl.Sizes) / 2
	outSizes := append([]int{}, r.Impl.Sizes[:n-1]...)
	data := make([]C, pairs)
	for i := range pairs {
		re := real(cmplxVal(flatValue(r, 2*i)))
		im := real(cmplxVal(flatValue(r, 2*i+1)))
		data[i] = fromCmplx[C](complex(re, im))
	}
	out, err := tensorFrom(data, outSizes)
	if err != nil {
		return nil, err
	}
	if !gradMode || !requiresGradOf(r) {
		return out, nil
	}
	// backward：复数种子按 (re,im) 展开回实种子（torch 钉值 [[1,1],[2,2]]）。
	node := &Node[C]{Name: "ViewAsComplex", NextEdges: []Edge[C]{}}
	node.Apply = func(g *Tensor[C]) ([]*Tensor[C], error) {
		gc := g.Contiguous()
		data := make([]T, 2*gc.Impl.Numel)
		for i, v := range gc.Impl.Data {
			c := cmplxVal(v)
			data[2*i] = fromCmplx[T](complex(real(c), 0))
			data[2*i+1] = fromCmplx[T](complex(imag(c), 0))
		}
		gt, err := tensorFrom(data, expandLast2(r.Impl.Sizes))
		if err != nil {
			return nil, err
		}
		if err := accumInto(r, gt); err != nil {
			return nil, err
		}
		return nil, nil
	}
	out.Impl.GradFn = node
	out.Impl.RequiresGrad = true
	return out, nil
}

// expandLast2 returns sizes with the trailing 2 dropped ([.., 2] → [..]).
func expandLast2(sizes []int) []int { return sizes[:len(sizes)-1] }

// lastDim reports the size of the last dimension (0 for rank-0).
func lastDim[T DType](t *Tensor[T]) int {
	if len(t.Impl.Sizes) == 0 {
		return 0
	}
	return t.Impl.Sizes[len(t.Impl.Sizes)-1]
}

// ---- 4. Angle / Conj（复→幅角、共轭）----

// Angle returns the elementwise argument atan2(im, re)（复输入→实输出；
// 实输入同样支持：正→0、负→π、+0/-0 依 atan2 符号约定）。
// Backward（torch 钉值）: z.grad = g · i/z（d atan2 = (-im, re)/|z|²）.
func Angle[T, F DType](z *Tensor[T]) (*Tensor[F], error) {
	realIn := isRealType[T]()
	data := make([]F, z.Impl.Numel)
	for i := range z.Impl.Numel {
		c := cmplxVal(flatValue(z, i))
		var ang float64
		if realIn {
			// torch 实输入特例（探针钉值）：±0 → +0、负 → π；atan2(0,-0)
			// 的 Go 裸值是 π，须按符号位分派。
			switch x := any(flatValue(z, i)).(type) {
			case float64:
				ang = angleRealF64(x)
			case float32:
				ang = float64(angleRealF64(float64(x)))
			}
		} else {
			ang = math.Atan2(imag(c), real(c))
		}
		data[i] = fromCmplx[F](complex(ang, 0))
	}
	out, err := tensorFrom(data, z.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	if !gradMode || !requiresGradOf(z) {
		return out, nil
	}
	if isRealType[T]() {
		// 实输入 angle 的导数处处为 0（探针钉值：grad 全零）。
		node := &Node[F]{Name: "AngleReal", NextEdges: []Edge[F]{}}
		node.Apply = func(g *Tensor[F]) ([]*Tensor[F], error) {
			zeros := make([]F, g.Impl.Numel)
			gt, err := tensorFrom(zeros, g.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			if err := sinkAny(z, gt); err != nil {
				return nil, err
			}
			return nil, nil
		}
		out.Impl.GradFn = node
		out.Impl.RequiresGrad = true
		return out, nil
	}
	saved := c128Data(z)
	node := &Node[F]{Name: "Angle", NextEdges: []Edge[F]{}}
	node.Apply = func(g *Tensor[F]) ([]*Tensor[F], error) {
		gc := g.Contiguous()
		data := make([]T, gc.Impl.Numel)
		for i, gv := range gc.Impl.Data {
			gf := cmplxVal(gv)
			zz := saved[i]
			// z.grad = g·i·z/|z|²（i·z = -im + i·re，即 ∂θ/∂x=-im/d、
			// ∂θ/∂y=re/d；三例 torch 钉值反推验证）。
			d := real(zz)*real(zz) + imag(zz)*imag(zz)
			var grad complex128
			if d != 0 {
				grad = gf * complex(0, 1) * zz / complex(d, 0)
			}
			data[i] = fromCmplx[T](grad)
		}
		gt, err := tensorFrom(data, gc.Impl.Sizes)
		if err != nil {
			return nil, err
		}
		if err := accumInto(z, gt); err != nil {
			return nil, err
		}
		return nil, nil
	}
	out.Impl.GradFn = node
	out.Impl.RequiresGrad = true
	return out, nil
}

// angleRealF64 implements torch angle's real-input branch: positive → 0,
// negative → π, ±0 → +0（torch 探针钉值，与 Go atan2 的 -0 特例不同）.
func angleRealF64(x float64) float64 {
	switch {
	case x == 0:
		return 0 // 含 -0（torch 输出 +0）
	case x < 0:
		return math.Pi
	default:
		return 0
	}
}

// Conj returns the complex conjugate (aten::conj). Real input returns the
// tensor itself（torch 探针：同一对象/同一存储）。Backward: z.grad = conj(g).
func Conj[T DType](z *Tensor[T]) (*Tensor[T], error) {
	if isRealType[T]() {
		return z, nil
	}
	return record("Conj", []*Tensor[T]{z},
		func() (*Tensor[T], error) { return unary(z, conjVal[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc, err := unary(g.Contiguous(), conjVal[T])
			return []*Tensor[T]{gc}, err
		})
}

// ---- 5. dtype 转换族 ----

// CastTo converts t to dtype C elementwise（torch .to(dtype)）. Values go
// through complex128/float64 中转：real→real 直接、complex→real 落实部
// （torch 警告 discard imag）、bool 非零→true、int 截断向零。梯度：转换是
// 值域变换，梯度按恒等直通复数/浮点可微 dtypes，int/bool 目的地丢梯度。
func CastTo[In, C DType](t *Tensor[In]) (*Tensor[C], error) {
	// 本地转换而非 convertOut：fromCmplx 无 int64/bool case（fft.go 只覆盖
	// float/complex 内核需求），int64 目的地会落 default 返回 0。
	outImpl := &TensorImpl[C]{Data: make([]C, t.Impl.Numel)}
	_ = outImpl.SetSizesAndStrides(t.Impl.Sizes, nil)
	for i := range t.Impl.Numel {
		outImpl.Data[i] = castVal[In, C](flatValue(t, i))
	}
	out := &Tensor[C]{Impl: outImpl}
	if !gradMode || !requiresGradOf(t) || !isGradDtype[C]() {
		return out, nil
	}
	// 恒等直通：g 原样回传源叶子（.grad 形状同源）。
	node := &Node[C]{Name: "CastTo", NextEdges: []Edge[C]{}}
	node.Apply = func(g *Tensor[C]) ([]*Tensor[C], error) {
		gc := g.Contiguous()
		data := make([]In, gc.Impl.Numel)
		for i, v := range gc.Impl.Data {
			data[i] = fromCmplx[In](cmplxVal(v))
		}
		gt, err := tensorFrom(data, gc.Impl.Sizes)
		if err != nil {
			return nil, err
		}
		if err := accumInto(t, gt); err != nil {
			return nil, err
		}
		return nil, nil
	}
	out.Impl.GradFn = node
	out.Impl.RequiresGrad = true
	return out, nil
}

// castVal converts one element In → C（torch .to(dtype) 逐元素语义）：
// bool 源 true→1；int64 源经 float64；half 源经 f32 解码；complex 源保
// re/im；real 目的地 int64 截断向零、bool 非零为 true、float/half/complex
// 直落（half 目的地经 f32 RNE encode，torch double→half 也走 f32——探针
// 65519.499→0x7bff 一致）。
func castVal[In, C DType](v In) C {
	var re, im float64
	switch x := any(v).(type) {
	case bool:
		if x {
			re = 1
		}
	case int64:
		re = float64(x)
	case Float16:
		re = float64(x.Float32())
	case BFloat16:
		re = float64(x.Float32())
	default:
		c := cmplxVal(v)
		re, im = real(c), imag(c)
	}
	var out C
	switch any(out).(type) {
	case complex128:
		return any(complex(re, im)).(C)
	case complex64:
		return any(complex64(complex(re, im))).(C)
	case float64:
		return any(re).(C)
	case float32:
		return any(float32(re)).(C)
	case Float16:
		return any(f64ToF16(re)).(C)
	case BFloat16:
		return any(f64ToBF16(re)).(C)
	case int64:
		return any(int64(re)).(C)
	case bool:
		return any(re != 0).(C)
	default:
		return out
	}
}

// isGradDtype reports whether C can carry a gradient (float/complex/half).
func isGradDtype[C DType]() bool {
	switch any(zeroTyped[C]()).(type) {
	case float32, float64, complex64, complex128, Float16, BFloat16:
		return true
	default:
		return false
	}
}

// CastDouble ... _cast_ 八件（torch t.byte()/char()/double()/float()/half()/int()/long()/
// short()）。本仓库 DType 只有 Float32/Float64/Int64/Bool/Complex64/128：
// Byte/Char/Half/Short 无对应 DType，不可映射（报告注明）；Double→Float64、
// Float→Float32、Int/Long→Int64（torch int 与 long 同 int64）。
func CastDouble[T, C DType](t *Tensor[T]) (*Tensor[C], error) { return CastTo[T, C](t) }

// CastFloat converts to C (aten::_cast_Float / t.float(), shell over CastTo).
func CastFloat[T, C DType](t *Tensor[T]) (*Tensor[C], error) { return CastTo[T, C](t) }

// CastLong converts to C (aten::_cast_Long / t.long(), shell over CastTo).
func CastLong[T, C DType](t *Tensor[T]) (*Tensor[C], error) { return CastTo[T, C](t) }

// CastInt converts to C (aten::_cast_Int / t.int(), shell over CastTo).
func CastInt[T, C DType](t *Tensor[T]) (*Tensor[C], error) { return CastTo[T, C](t) }

// CastBool converts to C (aten::_cast_Bool / t.bool(), shell over CastTo).
func CastBool[T, C DType](t *Tensor[T]) (*Tensor[C], error) { return CastTo[T, C](t) }

// CastComplex converts to C (aten::_cast_Complex128 / t.complex(), shell over CastTo).
func CastComplex[T, C DType](t *Tensor[T]) (*Tensor[C], error) { return CastTo[T, C](t) }

// CastComplex64 converts to C (aten::_cast_ComplexFloat / t.cfloat(), shell over CastTo).
func CastComplex64[T, C DType](t *Tensor[T]) (*Tensor[C], error) {
	return CastTo[T, C](t)
}

// Cfloat converts to Complex64 (aten::_cast_ComplexFloat / t.cfloat()).
func Cfloat[T, C DType](t *Tensor[T]) (*Tensor[C], error) { return CastTo[T, C](t) }

// Cdouble converts to Complex128 (aten::_cast_ComplexDouble / t.cdouble()).
func Cdouble[T, C DType](t *Tensor[T]) (*Tensor[C], error) { return CastTo[T, C](t) }

// ---- 方法形态（算子双形态）----

// ViewAsReal is the method form of ViewAsReal.
func (t *Tensor[T]) ViewAsReal[F DType]() (*Tensor[F], error) { return ViewAsReal[T, F](t) }

// ViewAsComplex is the method form of ViewAsComplex.
func (t *Tensor[T]) ViewAsComplex[C DType]() (*Tensor[C], error) { return ViewAsComplex[T, C](t) }

// Angle is the method form of Angle.
func (t *Tensor[T]) Angle[F DType]() (*Tensor[F], error) { return Angle[T, F](t) }

// Real is the method form of Real.
func (t *Tensor[T]) Real[F DType]() (*Tensor[F], error) { return Real[T, F](t) }

// Imag is the method form of Imag.
func (t *Tensor[T]) Imag[F DType]() (*Tensor[F], error) { return Imag[T, F](t) }

// Conj is the method form of Conj.
func (t *Tensor[T]) Conj() (*Tensor[T], error) { return Conj(t) }

// To is the method form of CastTo (torch .to(dtype)).
func (t *Tensor[T]) To[C DType]() (*Tensor[C], error) { return CastTo[T, C](t) }

// ResolveNeg is the method form of ResolveNeg (torch resolve_neg).
func (t *Tensor[T]) ResolveNeg() (*Tensor[T], error) { return ResolveNeg(t) }

// ResolveConj is the method form of ResolveConj (torch resolve_conj).
func (t *Tensor[T]) ResolveConj() (*Tensor[T], error) { return ResolveConj(t) }

// ---- 6. ResolveNeg / ResolveConj ----

// ResolveNeg normalizes neg views into plain values (aten::resolve_neg).
// Go 侧无 neg/conj 视图类型（Neg 是值语义），恒返回等值张量；复输入返回
// 自身（torch 探针：resolve_neg(z) is z），实输入同样值语义透传。
func ResolveNeg[T DType](z *Tensor[T]) (*Tensor[T], error) { return z, nil }

// ResolveConj normalizes conj views into plain values (aten::resolve_conj).
// torch 对 conj 视图物化取实；Go 侧 Conj 是值语义，无视图可物化，复输入
// 返回自身（值已共轭），实输入透传。
func ResolveConj[T DType](z *Tensor[T]) (*Tensor[T], error) { return z, nil }
