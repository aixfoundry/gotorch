package gotorch

import (
	"fmt"
	"math"
	"math/cmplx"
)

// fft.go：FFT 族（torch.fft 全家桶）。复数方案：DType 纳入 ~complex64 /
// ~complex128（torch 张量本就以 complex 存储；见 DType），算子内核用标准库
// math/cmplx。norm 语义对照 aten fft normalization：backward（默认）= 正变
// 不缩放、逆变 1/n；forward = 正变 1/n、逆变不缩放；ortho 两边各 1/√n。
// 多维 norm 的 n 是 dims 逐维长度乘积（torch 2.12.1 探针确认逐维组合等价）。

// Fft returns the 1-D complex DFT along dim (aten::fft_fft, radix-2
// Cooley-Tukey; non-power-of-two sizes fall back to the O(n²) direct DFT —
// performance shortcut, note for a Bluestein/mixed-radix upgrade).
// Backward = adjoint transform (torch: real leaf gets the real part).
// torch: fft(f32)→complex64、fft(f64)→complex128；实/复输入皆可，输出 complex，
// 双类型参数显式（Fft[float64, complex128](x, dim, norm)）.
func Fft[T, C DType](t *Tensor[T], dim int, norm string) (*Tensor[C], error) {
	out, err := fftND(promoteComplex(t), []int{dim}, norm, "Fft", true)
	if err != nil {
		return nil, err
	}
	return convertOut[complex128, C](out)
}

// Ifft returns the inverse 1-D DFT along dim (aten::fft_ifft).
func Ifft[T, C DType](t *Tensor[T], dim int, norm string) (*Tensor[C], error) {
	out, err := fftND(promoteComplex(t), []int{dim}, norm, "Ifft", false)
	if err != nil {
		return nil, err
	}
	return convertOut[complex128, C](out)
}

// checkNorm validates the norm string (torch: invalid normalization mode).
func checkNorm(norm string) error {
	switch norm {
	case "", "backward", "forward", "ortho":
		return nil
	default:
		return fmt.Errorf("%w: invalid normalization mode %q", ErrDimInvalid, norm)
	}
}

// normFactors returns the forward/backward scale factors for a transform of
// logical length n along the reduced dims (product over dims for N-D).
func normFactors(norm string, n int) (float64, float64) {
	switch norm {
	case "forward":
		return 1 / float64(n), 1
	case "ortho":
		return 1 / math.Sqrt(float64(n)), 1 / math.Sqrt(float64(n))
	default: // "" 与 "backward"
		return 1, 1 / float64(n)
	}
}

// fftKernel computes the forward FFT (inverse=false) or ifft(x) =
// conj(fft(conj(x)))/n (inverse=true). Power-of-two rows use the iterative
// radix-2 Cooley-Tukey butterfly; non-power-of-two rows take the O(n²) direct
// DFT slow path.
//
// shortcut: 非 2 幂长度走 O(n²) DFT——正确但慢；升级路径为 Bluestein（chirp
// z-transform 归约为 2 幂 FFT）或混合基分解。
func fftKernel(row []complex128, inverse bool) []complex128 {
	n := len(row)
	out := make([]complex128, n)
	if inverse {
		conj := make([]complex128, n)
		for i, v := range row {
			conj[i] = cmplx.Conj(v)
		}
		row = conj
	}
	if n&(n-1) == 0 {
		copy(out, row)
		fftRadix2(out)
	} else {
		dftDirect(out, row, false)
	}
	if inverse {
		// kernel 约定：返回 conj(fft(conj(x)))，不除 n（torch ifft 的 1/n
		// 由 norm 因子 bwdScale 统一处理）。
		for i := range out {
			out[i] = cmplx.Conj(out[i])
		}
	}
	return out
}

// fftRadix2 is the in-place iterative radix-2 Cooley-Tukey butterfly.
func fftRadix2(buf []complex128) {
	n := len(buf)
	// bit-reversal permutation
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j |= bit
		if i < j {
			buf[i], buf[j] = buf[j], buf[i]
		}
	}
	for length := 2; length <= n; length <<= 1 {
		ang := -2 * math.Pi / float64(length)
		wLen := cmplx.Exp(complex(0, ang))
		for start := 0; start < n; start += length {
			w := complex(1, 0)
			for k := start; k < start+length/2; k++ {
				u := buf[k]
				v := buf[k+length/2] * w
				buf[k] = u + v
				buf[k+length/2] = u - v
				w *= wLen
			}
		}
	}
}

// dftDirect is the O(n²) direct DFT for non-power-of-two sizes.
func dftDirect(out, row []complex128, inverse bool) {
	n := len(row)
	sign := -2 * math.Pi / float64(n)
	if inverse {
		sign = -sign
	}
	for k := range n {
		var s complex128
		for j, v := range row {
			s += v * cmplx.Exp(complex(0, sign*float64(j*k%n)))
		}
		out[k] = s
	}
}

// cmplxVal converts a scalar to complex128 (complex pass-through, real promote).
func CmplxVal[T DType](v T) complex128 {
	switch x := any(v).(type) {
	case complex128:
		return x
	case complex64:
		return complex128(x)
	case float64:
		return complex(x, 0)
	case float32:
		return complex(float64(x), 0)
	default:
		return 0
	}
}

// fromCmplx converts complex128 back to T (real types drop the imag part).
func FromCmplx[T DType](c complex128) T {
	switch any(zeroTyped[T]()).(type) {
	case complex128:
		return any(c).(T)
	case complex64:
		return any(complex64(c)).(T)
	case float64:
		return any(real(c)).(T)
	case float32:
		return any(float32(real(c))).(T)
	default:
		return zeroTyped[T]()
	}
}

// scaleCmplx multiplies a scalar by a real factor.
func scaleCmplx[T DType](v T, s float64) T {
	return fromCmplx[T](cmplxVal(v) * complex(s, 0))
}

// scaleVec scales a complex row.
func scaleVec(v []complex128, s float64) []complex128 {
	if s == 1 {
		return v
	}
	for i := range v {
		v[i] *= complex(s, 0)
	}
	return v
}

// isRealType reports whether T is a real (non-complex) dtype.
func IsRealType[T DType]() bool {
	switch any(zeroTyped[T]()).(type) {
	case complex128, complex64:
		return false
	default:
		return true
	}
}

// realOf projects to the real part for real-typed tensors (no-op on complex).
func realOf[T DType](t *Tensor[T]) *Tensor[T] {
	if !isRealType[T]() {
		return t
	}
	data := make([]T, t.Impl.Numel)
	for i, v := range t.Impl.Data {
		c := cmplxVal(v)
		data[i] = fromCmplx[T](complex(real(c), 0))
	}
	return contigLike(t, data)
}

// ---- one-sided 实输入族（Rfft/Irfft/Hfft/IHfft）----

// Rfft returns the one-sided DFT of a real input along dim: output length
// m = n/2 + 1 (aten::fft_rfft). Values equal Fft's first m bins. 实输入→复
// 输出跨越 dtype，双类型参数 C 需显式给出（torch: rfft(f32)→complex64、
// rfft(f64)→complex128，调用处 Rfft[float64, complex128](x, dim, norm)）。
func Rfft[T, C DType](x *Tensor[T], dim int, norm string) (*Tensor[C], error) {
	return Rfftn[T, C](x, []int{dim}, norm)
}

// Irfft returns the one-sided inverse: input length m along dim is extended
// to n = 2*(m-1) by Hermitian symmetry, then inverted with a real result
// (aten::fft_irfft; norm 对照 aten irfft 文档，backward 默认). 复输入→实输出
// 双类型参数显式（Irfft[complex128, float64](c, dim, norm)）。
func Irfft[T, C DType](x *Tensor[T], dim int, norm string) (*Tensor[C], error) {
	return Irfftn[T, C](x, []int{dim}, norm, nil)
}

// Hfft returns the inverse of IHfft: Hermitian-extend the input to n=2*(m-1)
// and apply the forward transform with a real result (aten::fft_hfft).
// 复输入→实输出，双类型参数显式（Hfft[complex128, float64](c, dim, norm)）。
func Hfft[T, C DType](x *Tensor[T], dim int, norm string) (*Tensor[C], error) {
	out, err := Hfftn[T, C](x, []int{dim}, norm, nil)
	if err != nil {
		return nil, err
	}
	return out, nil
}

// IHfft returns conj(Rfft(x))/n along dim (aten::fft_ihfft). 实输入→复输出，
// 双类型参数显式（IHfft[float64, complex128](x, dim, norm)）。
func IHfft[T, C DType](x *Tensor[T], dim int, norm string) (*Tensor[C], error) {
	return IHfftn[T, C](x, []int{dim}, norm)
}

// promoteComplex reinterprets a real tensor as complex (f32→c64→? 本实现统一
// c128 内核精度；torch 会在 f32 用 c64，输出前统一，见 convertOut). 经
// Custom 记录恒等节点，保证 real 叶子的梯度沿图回传（输出侧由内核取实部）.
func promoteComplex[T DType](x *Tensor[T]) *Tensor[complex128] {
	// complex 输入：零拷贝重解释（impl 类型切换），梯度沿原 gradFn 续传。
	if c, ok := any(x).(*Tensor[complex128]); ok {
		return c
	}
	leaf := x
	if !requiresGradOf(leaf) {
		// 无梯度需求：纯数据重解释，零图开销。
		out := &Tensor[complex128]{Impl: &TensorImpl[complex128]{Data: make([]complex128, x.Impl.Numel)}}
		_ = out.Impl.SetSizesAndStrides(x.Impl.Sizes, nil)
		for i := range x.Impl.Numel {
			out.Impl.Data[i] = cmplxVal(flatValue(x, i))
		}
		return out
	}
	// real 叶子：record 失败不可能（合法 sizes）。
	out, _ := record("PromoteComplex", []*Tensor[complex128]{promotedLeaf(leaf)},
		func() (*Tensor[complex128], error) {
			out := &Tensor[complex128]{Impl: &TensorImpl[complex128]{Data: make([]complex128, x.Impl.Numel)}}
			_ = out.Impl.SetSizesAndStrides(x.Impl.Sizes, nil)
			for i := range x.Impl.Numel {
				out.Impl.Data[i] = cmplxVal(flatValue(x, i))
			}
			return out, nil
		},
		func(g, _ *Tensor[complex128]) ([]*Tensor[complex128], error) {
			// 恒等直通：梯度继续沿 RealSink 边回传 real 叶子。
			return []*Tensor[complex128]{g}, nil
		})
	return out
}

// promotedLeaf marks the (non-recording) source tensor for promoteComplex:
// Go 泛型下 real 叶子无法进入 []*Tensor[complex128] 槽位，这里透传 nil 槽
// 并以闭包捕获 real 叶子，backward 直接把实部梯度写回其 AccumulateGrad。
func promotedLeaf[T DType](x *Tensor[T]) *Tensor[complex128] {
	if !requiresGradOf(x) {
		return nil
	}
	out := &Tensor[complex128]{Impl: &TensorImpl[complex128]{Data: nil}}
	_ = out.Impl.SetSizesAndStrides(x.Impl.Sizes, nil)
	out.Impl.RequiresGrad = true
	out.Impl.GradFn = newRealSinkNode(x)
	return out
}

// newRealSinkNode builds a node whose Apply forwards the real part of the
// gradient into the real leaf's accumulation (promoteComplex 的梯度汇).
func newRealSinkNode[T DType](leaf *Tensor[T]) *Node[complex128] {
	return &Node[complex128]{
		Name: "RealSink",
		Leaf: nil,
		Apply: func(g *Tensor[complex128]) ([]*Tensor[complex128], error) {
			gc := g.Contiguous()
			// 写入 real 叶子 .grad（等价 AccumulateGrad 的 setToNone/累加）。
			gt := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, gc.Impl.Numel)}}
			_ = gt.Impl.SetSizesAndStrides(gc.Impl.Sizes, nil)
			for i, v := range gc.Impl.Data {
				gt.Impl.Data[i] = fromCmplx[T](complex(real(v), 0))
			}
			if leaf.Impl.Grad == nil {
				leaf.Impl.Grad = gt
			} else {
				sum, err := binaryOp(nil, leaf.Impl.Grad, gt, arith[T]().add)
				if err != nil {
					return nil, err
				}
				leaf.Impl.Grad = sum
			}
			return nil, nil
		},
	}
}

// convertOut maps any input dtype to the requested output dtype C via the
// complex128 kernel value（real→real 直拷、complex→real 落实部，torch 同）.
// C == complex128（any 相等判定）时返回原张量保图；跨 dtype 是数据变换，
// 图上梯度由各算子自身的图节点（fftND/promote/内核）回传.
func ConvertOut[In, C DType](x *Tensor[In]) (*Tensor[C], error) {
	var zeroIn In
	var zeroC C
	if any(zeroIn) == any(zeroC) {
		return any(x).(*Tensor[C]), nil
	}
	out := &Tensor[C]{Impl: &TensorImpl[C]{Data: make([]C, x.Impl.Numel)}}
	_ = out.Impl.SetSizesAndStrides(x.Impl.Sizes, nil)
	for i := range x.Impl.Numel {
		out.Impl.Data[i] = fromCmplx[C](cmplxVal(flatValue(x, i)))
	}
	return out, nil
}

// ---- N-D 族 ----

// FftN applies Fft along each dim in dims (aten::fft_fftn; dims 空为全体维，
// norm 缩放按 dims 长度乘积——torch 2.12.1 逐维组合等价性探针确认).
func FftN[T, C DType](t *Tensor[T], dims []int, norm string) (*Tensor[C], error) {
	out, err := fftND(promoteComplex(t), dims, norm, "FftN", true)
	if err != nil {
		return nil, err
	}
	return convertOut[complex128, C](out)
}

// IfftN applies Ifft along each dim in dims (aten::fft_ifftn).
func IfftN[T, C DType](t *Tensor[T], dims []int, norm string) (*Tensor[C], error) {
	out, err := fftND(promoteComplex(t), dims, norm, "IfftN", false)
	if err != nil {
		return nil, err
	}
	return convertOut[complex128, C](out)
}

// Fft2 is FftN over the last two dims by default (aten::fft_fft2); dims 显式
// 给定时按指定两维.
func Fft2[T, C DType](t *Tensor[T], dims []int, norm string) (*Tensor[C], error) {
	ds, err := defaultDims2(t, dims)
	if err != nil {
		return nil, err
	}
	out, err2 := fftND(promoteComplex(t), ds, norm, "Fft2", true)
	if err2 != nil {
		return nil, err2
	}
	return convertOut[complex128, C](out)
}

// Ifft2 is IfftN over the last two dims by default (aten::fft_ifft2).
func Ifft2[T, C DType](t *Tensor[T], dims []int, norm string) (*Tensor[C], error) {
	ds, err := defaultDims2(t, dims)
	if err != nil {
		return nil, err
	}
	out, err2 := fftND(promoteComplex(t), ds, norm, "Ifft2", false)
	if err2 != nil {
		return nil, err2
	}
	return convertOut[complex128, C](out)
}

// defaultDims2 resolves nil dims to the last two.
func defaultDims2[T DType](t *Tensor[T], dims []int) ([]int, error) {
	if len(dims) == 0 {
		n := len(t.Impl.Sizes)
		if n < 2 {
			return nil, fmt.Errorf("%w: fft2 of rank %d", ErrDimInvalid, n)
		}
		return []int{n - 2, n - 1}, nil
	}
	return dims, nil
}

// fftND validates dims (越界/重复错误，torch: dimension out of range /
// FFT dims must be unique), then chains 1-D transforms as one record 节点，
// backward 沿同一 dims 串共轭伴随，norm 因子按长度乘积取逆。
func fftND[T DType](t *Tensor[T], dims []int, norm, name string, forward bool) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	if len(dims) == 0 {
		for i := range n {
			dims = append(dims, i)
		}
	}
	seen := map[int]bool{}
	var ds []int
	prod := 1
	for _, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: %s dim %d of rank %d", ErrDimInvalid, name, d, n)
		}
		if seen[j] {
			return nil, fmt.Errorf("%w: %s dims must be unique", ErrShapeMismatch, name)
		}
		seen[j] = true
		ds = append(ds, j)
		prod *= t.Impl.Sizes[j]
	}
	if err := checkNorm(norm); err != nil {
		return nil, err
	}
	if t.Impl.Numel == 0 || prod == 0 {
		return nil, fmt.Errorf("%w: %s of zero-length dim", ErrShapeMismatch, name)
	}
	fwdScale, bwdScale := normFactors(norm, prod)
	return record(name, []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			cur := t.Contiguous()
			for _, d := range ds {
				cur = fftRows(cur, d, forward)
			}
			return scaleAll(cur, pickScale(forward, fwdScale, bwdScale)), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 共轭伴随：沿逆序 dims 做对应 adjoint 核（fft↔ifft_un）。
			cur := g.Contiguous()
			for i := len(ds) - 1; i >= 0; i-- {
				cur = fftRows(cur, ds[i], !forward)
			}
			// 伴随 kernel（torch 探针钉定）：fft adjoint = F^H·g =
			// n·ifft_un(g)；ifft adjoint = Fp^H·g/n = fft_un(g)。
			// 缩放取正向因子本身（y=s·Ax → grad = s·A^H g，实缩放共轭不变）。
			if forward {
				// kernel 已是 F^H（n·ifft_un 一体），仅乘正向 norm 因子。
				cur = scaleAll(cur, fwdScale)
			} else {
				cur = scaleAll(cur, bwdScale)
			}
			return []*Tensor[T]{realOf(cur)}, nil
		})
}

// pickScale selects the forward or backward norm factor.
func pickScale(forward bool, fwdScale, bwdScale float64) float64 {
	if forward {
		return fwdScale
	}
	return bwdScale
}

// fftRows transforms every row along dim (contiguous input) in place into a
// fresh tensor; norm 缩放留给调用方.
func fftRows[T DType](t *Tensor[T], dim int, forward bool) *Tensor[T] {
	n := len(t.Impl.Sizes)
	size := t.Impl.Sizes[dim]
	outer := 1
	for i := 0; i < dim; i++ {
		outer *= t.Impl.Sizes[i]
	}
	inner := 1
	for i := dim + 1; i < n; i++ {
		inner *= t.Impl.Sizes[i]
	}
	out := contigLike(t, make([]T, t.Impl.Numel))
	row := make([]complex128, size)
	for o := 0; o < outer; o++ {
		for c := 0; c < inner; c++ {
			for k := 0; k < size; k++ {
				row[k] = cmplxVal(t.Impl.Data[(o*size+k)*inner+c])
			}
			var res []complex128
			if forward {
				res = fftKernel(row, false)
			} else {
				res = fftKernel(row, true)
			}
			for k, v := range res {
				out.Impl.Data[(o*size+k)*inner+c] = fromCmplx[T](v)
			}
		}
	}
	return out
}

// scaleAll multiplies every element by a real factor (no-op when 1).
func scaleAll[T DType](t *Tensor[T], s float64) *Tensor[T] {
	if s == 1 {
		return t
	}
	data := make([]T, t.Impl.Numel)
	for i, v := range t.Impl.Data {
		data[i] = scaleCmplx(v, s)
	}
	return contigLike(t, data)
}

// Rfftn is the N-D one-sided forward: full FFT over dims, then halve the
// LAST dim in dims (torch 2.12.1 探针: rfftn 单边维取 dims 列表末位).
// 实输入→复输出，双类型参数显式（Rfftn[float64, complex128](x, dims, norm)）.
func Rfftn[T, C DType](x *Tensor[T], dims []int, norm string) (*Tensor[C], error) {
	full, err := fftND(promoteComplex(x), dims, norm, "Rfftn", true)
	if err != nil {
		return nil, err
	}
	n := len(full.Impl.Sizes)
	ds := append([]int(nil), dims...)
	if len(ds) == 0 {
		for i := range n {
			ds = append(ds, i)
		}
	}
	last := normDim(ds[len(ds)-1], n)
	if last < 0 {
		return nil, fmt.Errorf("%w: Rfftn dim %d of rank %d", ErrDimInvalid, ds[len(ds)-1], n)
	}
	// Narrow 保图（backward scatter 免费获得），替代裸 halfSpec 拷贝。
	half, err := narrowLast(full, last, full.Impl.Sizes[last]/2+1)
	if err != nil {
		return nil, err
	}
	return convertOut[complex128, C](half)
}

// narrowLast narrows dim to [0, m) as a graph-tracked view (aten::narrow).
func narrowLast[T DType](t *Tensor[T], dim, m int) (*Tensor[T], error) {
	return t.Narrow(dim, 0, m)
}

// Rfft2 is Rfftn over the last two dims by default (aten::fft_rfft2).
func Rfft2[T, C DType](x *Tensor[T], dims []int, norm string) (*Tensor[C], error) {
	ds, err := defaultDims2(x, dims)
	if err != nil {
		return nil, err
	}
	return Rfftn[T, C](x, ds, norm)
}

// halfSpec narrows the last-half of dim to size m = n/2+1 as a contiguous
// copy (后续 kernel 按连续布局读行，视图与存储间隙会错位).
func halfSpec[T DType](t *Tensor[T], dim int) *Tensor[T] {
	m := t.Impl.Sizes[dim]/2 + 1
	sizes := append([]int(nil), t.Impl.Sizes...)
	sizes[dim] = m
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, product(sizes))}}
	_ = out.Impl.SetSizesAndStrides(sizes, nil)
	inner := 1
	for i := dim + 1; i < len(sizes); i++ {
		inner *= sizes[i]
	}
	outer := t.Impl.Numel / (t.Impl.Sizes[dim] * inner)
	srcSize := t.Impl.Sizes[dim]
	for o := 0; o < outer; o++ {
		for c := 0; c < inner; c++ {
			for k := 0; k < m; k++ {
				v := flatValue(t, (o*srcSize+k)*inner+c)
				out.Impl.Data[(o*m+k)*inner+c] = v
			}
		}
	}
	return out
}

// Irfftn is the N-D one-sided inverse (aten::fft_irfftn): full Hermitian
// extension + inverse along dims, real output n=2*(m-1)（s[0] 覆盖 last dim
// 重建长度，torch irfftn n 语义）. 复输入→实输出双类型参数显式
// （Irfftn[complex128, float64](c, dims, norm, nil)）.
func Irfftn[T, C DType](x *Tensor[T], dims []int, norm string, s []int) (*Tensor[C], error) {
	n := len(x.Impl.Sizes)
	ds := append([]int(nil), dims...)
	if len(ds) == 0 {
		for i := range n {
			ds = append(ds, i)
		}
	}
	last := normDim(ds[len(ds)-1], n)
	if last < 0 {
		return nil, fmt.Errorf("%w: Irfftn dim %d of rank %d", ErrDimInvalid, ds[len(ds)-1], n)
	}
	for i, d := range ds {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: Irfftn dim %d of rank %d", ErrDimInvalid, d, n)
		}
		ds[i] = j
	}
	// s[0] 作用于 one-sided last dim（torch irfftn n 语义）。
	if len(s) > 0 && s[0] != x.Impl.Sizes[last] {
		var err error
		x, err = resizeDim(x, last, s[0])
		if err != nil {
			return nil, err
		}
	}
	// C 域图：forward 内核直接跑，backward 用探针钉定的伴随公式；
	// 复输入叶子经 complexSink 接入同型图。
	sink, _ := complexSink[T, C](x)
	prod := irfftProd(x.Impl.Sizes, ds, last)
	fwdScale, bwdScale := normFactors(norm, prod)
	forward := func() (*Tensor[C], error) {
		cur := promoteComplex(x).Contiguous()
		// torch irfftn 顺序（探针验证）：先非单边维 ifft（共轭核保持
		// herm 对称），最后单边维 Hermitian 补全后 ifft。
		for i := 0; i < len(ds)-1; i++ {
			cur = fftRows(cur, ds[i], false)
		}
		cur = hermExtendDim(cur, last)
		cur = fftRows(cur, last, false)
		cur = scaleAll(cur, bwdScale)
		return convertOut[complex128, C](cur)
	}
	if sink == nil {
		// 无梯度需求：纯前向，零图开销。
		return forward()
	}
	return record("Irfftn", []*Tensor[C]{sink},
		forward,
		func(g, _ *Tensor[C]) ([]*Tensor[C], error) {
			// 伴随（torch 2.12.1 探针钉定）：C 域梯度 → 复谱域做逆链
			// adjoint，one-sided 权重投影 w=[1,2,…,2,1]，norm 因子取逆；
			// 复谱梯度直写复数叶子 .grad（sink 终端节点）。
			cur := promoteComplex(g)
			for i := len(ds) - 1; i >= 0; i-- {
				cur = fftRows(cur, ds[i], true)
			}
			cur = oneSidedAdjoint(cur, last)
			// torch pin: grad = w·fft_un(g)·(1/prod)（backward norm 因子）。
			cur = scaleAll(cur, fwdScale*bwdScale)
			gt, err := convertOut[complex128, T](cur)
			if err != nil {
				return nil, err
			}
			if x.Impl.Grad == nil {
				x.Impl.Grad = gt
			} else {
				sum, err := binaryOp(nil, x.Impl.Grad, gt, arith[T]().add)
				if err != nil {
					return nil, err
				}
				x.Impl.Grad = sum
			}
			return []*Tensor[C]{nil}, nil
		})
}

// irfftProd returns the norm scale product: n=2*(m-1) on last, raw sizes elsewhere.
func irfftProd(sizes []int, ds []int, last int) int {
	prod := 1
	for _, d := range ds {
		sz := sizes[d]
		if d == last && 2*(sz-1) != sz {
			sz = 2 * (sz - 1)
		}
		prod *= sz
	}
	return prod
}

// Irfft2 is Irfftn over the last two dims by default (aten::fft_irfft2).
func Irfft2[T, C DType](x *Tensor[T], dims []int, norm string, s []int) (*Tensor[C], error) {
	ds, err := defaultDims2(x, dims)
	if err != nil {
		return nil, err
	}
	return Irfftn[T, C](x, ds, norm, s)
}

// resizeDim truncates or zero-pads dim (contiguous tensor) along d.
func resizeDim[T DType](t *Tensor[T], d, want int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	outer, inner := 1, 1
	for i := 0; i < d; i++ {
		outer *= t.Impl.Sizes[i]
	}
	for i := d + 1; i < n; i++ {
		inner *= t.Impl.Sizes[i]
	}
	size := t.Impl.Sizes[d]
	out, err := Zeros[T](replacedSize(t.Impl.Sizes, d, want)...)
	if err != nil {
		return nil, err
	}
	for o := 0; o < outer; o++ {
		for c := 0; c < inner; c++ {
			for k := 0; k < want && k < size; k++ {
				v, err := t.Index(o*size+k, c)
				if err != nil {
					return nil, err
				}
				out.Impl.Data[(o*want+k)*inner+c] = v
			}
		}
	}
	return out, nil
}

// replacedSize copies sizes with dims[d] = want.
func replacedSize(sizes []int, d, want int) []int {
	out := append([]int(nil), sizes...)
	out[d] = want
	return out
}

// oneSidedAdjoint projects the gradient onto the one-sided spectrum with
// Hermitian pair weights（端点 1，内部 2），对照 torch irfft backward 探针.
func oneSidedAdjoint[T DType](t *Tensor[T], dim int) *Tensor[T] {
	// fftRows(forward) 已含 1/n 与全长度求和；伴随需只对 one-sided 部分求和
	// 并把共轭对计权 ×2。等价实现：取前 m 项 ×2 再扣端点。
	n := len(t.Impl.Sizes)
	// narrow 到 m 然后端点减半：proj = 2·full[:m] - 端点·full[:m]。
	halved := halfSpec(t, dim)
	out := scaleAll(halved.Contiguous(), 2)
	// 端点（k=0，偶 n 还有 Nyquist）权重 1 → 从 2x 中扣回 1x。
	outer := t.Impl.Numel / t.Impl.Sizes[dim]
	inner := 1
	for i := dim + 1; i < n; i++ {
		inner *= t.Impl.Sizes[i]
	}
	size := t.Impl.Sizes[dim]
	subtract := []int{0}
	if size%2 == 0 {
		subtract = append(subtract, size/2)
	}
	for _, k := range subtract {
		for o := 0; o < outer; o++ {
			for c := 0; c < inner; c++ {
				idx := (o*size+k)*inner + c
				v := cmplxVal(t.Impl.Data[idx])
				out.Impl.Data[idx] = fromCmplx[T](cmplxVal(out.Impl.Data[idx]) - v)
			}
		}
	}
	return out
}

// hermExtendDim extends the one-sided dim of a contiguous tensor in place to
// full length n = 2*(m-1)（偶 n Nyquist 原值保留）.
func hermExtendDim[T DType](t *Tensor[T], dim int) *Tensor[T] {
	n := len(t.Impl.Sizes)
	size := t.Impl.Sizes[dim]
	full := 2 * (size - 1)
	if full == size {
		return t
	}
	outer := t.Impl.Numel / size
	inner := 1
	for i := dim + 1; i < n; i++ {
		inner *= t.Impl.Sizes[i]
	}
	data := make([]T, outer*full*inner)
	for o := 0; o < outer; o++ {
		for c := 0; c < inner; c++ {
			for k := 0; k < size; k++ {
				v := cmplxVal(t.Impl.Data[(o*size+k)*inner+c])
				if k == size-1 {
					// Nyquist 项取实部（torch irfft 假定 herm 谱 Nyquist 为实）。
					v = complex(real(v), 0)
				}
				data[(o*full+k)*inner+c] = fromCmplx[T](v)
			}
			for k := size; k < full; k++ {
				src := full - k // 1..m-1
				v := cmplxVal(t.Impl.Data[(o*size+src)*inner+c])
				data[(o*full+k)*inner+c] = fromCmplx[T](cmplx.Conj(v))
			}
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(replacedSize(t.Impl.Sizes, dim, full), nil)
	return out
}

// Hfftn is the N-D Hermitian forward (aten::fft_hfftn): full Hermitian
// extension (n=2*(m-1)，s[0] 覆盖 last dim 重建长度) + FORWARD chain over
// dims, real output. 复输入→实输出，双类型参数显式
// （Hfftn[complex128, float64](c, dims, norm, nil)）.
func Hfftn[T, C DType](x *Tensor[T], dims []int, norm string, s []int) (*Tensor[C], error) {
	n := len(x.Impl.Sizes)
	ds := append([]int(nil), dims...)
	if len(ds) == 0 {
		for i := range n {
			ds = append(ds, i)
		}
	}
	for i, d := range ds {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: Hfftn dim %d of rank %d", ErrDimInvalid, d, n)
		}
		ds[i] = j
	}
	last := ds[len(ds)-1]
	in := promoteComplex(x)
	if len(s) > 0 && s[0] != in.Impl.Sizes[last] {
		var err error
		in, err = resizeDim(in, last, s[0])
		if err != nil {
			return nil, err
		}
	}
	prod := 1
	for i, d := range ds {
		if i == len(ds)-1 {
			sz := in.Impl.Sizes[d]
			if 2*(sz-1) != sz {
				sz = 2 * (sz - 1)
			}
			prod *= sz
		} else {
			prod *= in.Impl.Sizes[d]
		}
	}
	if err := checkNorm(norm); err != nil {
		return nil, err
	}
	fwdScale, _ := normFactors(norm, prod)
	// C 域图（同 Irfftn 的 sink 模式）：输出 real dtype，梯度经 kernel
	// 闭包直写复数叶子 .grad。
	sink, hasSink := complexSink[T, C](x)
	forward := func() (*Tensor[C], error) {
		cur := in.Contiguous()
		cur = hermExtendDim(cur, last)
		for _, d := range ds {
			cur = fftRows(cur, d, true)
		}
		cur = scaleAll(cur, fwdScale)
		return convertOut[complex128, C](realOf(cur))
	}
	if !hasSink {
		return forward()
	}
	return record("Hfftn", []*Tensor[C]{sink},
		forward,
		func(g, _ *Tensor[C]) ([]*Tensor[C], error) {
			// hfft backward（torch 2.12.1 探针钉定）：grad = w·n·ifft_un(g)[:m]，
			// w=[1,2,…,2,1]（端点 1 内部 2）；norm 取逆（伴随缩 1/s）。
			cur := promoteComplex(g)
			for i := len(ds) - 1; i >= 0; i-- {
				cur = fftRows(cur, ds[i], false)
			}
			// torch pin（探针17 全 norm 钉定，ifft_norm 基准）：backward = w·ifft_un、
			// ortho/forward = w·ifft_un·fwdScale（√n / n 缩放随 norm 正向因子）。
			cur = oneSidedAdjointTrunc(cur, last)
			cur = scaleAll(cur, fwdScale)
			gt, err := convertOut[complex128, T](cur)
			if err != nil {
				return nil, err
			}
			if x.Impl.Grad == nil {
				x.Impl.Grad = gt
			} else {
				sum, err := binaryOp(nil, x.Impl.Grad, gt, arith[T]().add)
				if err != nil {
					return nil, err
				}
				x.Impl.Grad = sum
			}
			return []*Tensor[C]{nil}, nil
		})
}

// Hfft2 is Hfftn over the last two dims by default (aten::fft_hfft2).
func Hfft2[T, C DType](x *Tensor[T], dims []int, norm string) (*Tensor[C], error) {
	ds, err := defaultDims2(x, dims)
	if err != nil {
		return nil, err
	}
	return Hfftn[T, C](x, ds, norm, nil)
}

// IHfftn is the N-D conj-Rfft (aten::fft_ihfftn): full forward chain then
// conj + halve the last dim（输出 one-sided）. 实输入→复输出，双类型参数显式
// （IHfftn[float64, complex128](x, dims, norm)）.
func IHfftn[T, C DType](x *Tensor[T], dims []int, norm string) (*Tensor[C], error) {
	n := len(x.Impl.Sizes)
	ds := append([]int(nil), dims...)
	if len(ds) == 0 {
		for i := range n {
			ds = append(ds, i)
		}
	}
	last := normDim(ds[len(ds)-1], n)
	if last < 0 {
		return nil, fmt.Errorf("%w: IHfftn dim %d of rank %d", ErrDimInvalid, ds[len(ds)-1], n)
	}
	ds[len(ds)-1] = last
	prod := 1
	for i, d := range ds {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: IHfftn dim %d of rank %d", ErrDimInvalid, d, n)
		}
		ds[i] = j
		prod *= x.Impl.Sizes[j]
	}
	if err := checkNorm(norm); err != nil {
		return nil, err
	}
	_, bwdScale := normFactors(norm, prod)
	// C 域图（sink 模式）：real 叶子直接接图（record T=C=float 域）。
	sink, hasSink := complexSink[T, C](x)
	forward := func() (*Tensor[C], error) {
		cur := promoteComplex(x).Contiguous()
		for _, d := range ds {
			cur = fftRows(cur, d, true)
		}
		cur = conjAll(cur)
		cur = scaleAll(cur, bwdScale)
		return convertOut[complex128, C](halfSpec(cur, last))
	}
	if !hasSink {
		return forward()
	}
	return record("IHfftn", []*Tensor[C]{sink},
		forward,
		func(g, _ *Tensor[C]) ([]*Tensor[C], error) {
			// ihfft backward（torch 2.12.1 探针34/钉值）：
			// grad = Re(Σₖ gₖ·e^{-2πijk/n})·{backward:1, ortho:√n, forward:n}。
			// 截断核（m×n 矩阵）非方阵 → 1-D 沿 last dim 直接矩阵乘实现。
			cur := promoteComplex(g)
			for i := len(ds) - 2; i >= 0; i-- {
				cur = fftRows(cur, ds[i], true)
			}
			cur = fftTruncAdjoint(cur, last)
			// torch（探针35 全 norm 钉定）：grad = Re(Σ)/n，norm 乘
			// {bw:1, ortho:√n, fwd:n} = ·1/fwdScale… 实测 backward 钉值 = Σ·bwdScale
			//（1/n）；ortho/forward 的 n·/√n 因子由 bwdScale 覆盖（b: 1/n,1/√n,1）。
			cur = scaleAll(cur, bwdScale)
			gt, err := convertOut[complex128, T](realOf(cur))
			if err != nil {
				return nil, err
			}
			if x.Impl.Grad == nil {
				x.Impl.Grad = gt
			} else {
				sum, err := binaryOp(nil, x.Impl.Grad, gt, arith[T]().add)
				if err != nil {
					return nil, err
				}
				x.Impl.Grad = sum
			}
			return []*Tensor[C]{nil}, nil
		})
}

// IHfft2 is IHfftn over the last two dims by default (aten::fft_ihfft2).
func IHfft2[T, C DType](x *Tensor[T], dims []int, norm string) (*Tensor[C], error) {
	ds, err := defaultDims2(x, dims)
	if err != nil {
		return nil, err
	}
	return IHfftn[T, C](x, ds, norm)
}

// conjAll conjugates every element.
func conjAll[T DType](t *Tensor[T]) *Tensor[T] {
	if isRealType[T]() {
		return t
	}
	data := make([]T, t.Impl.Numel)
	for i, v := range t.Impl.Data {
		data[i] = fromCmplx[T](cmplx.Conj(cmplxVal(v)))
	}
	return contigLike(t, data)
}

// oneSidedAdjointTrunc is oneSidedAdjoint for hfft backward：梯度已做全长度
// ifft，需要窄化到 one-sided m 并计权（端点 1，内部 2）.
func oneSidedAdjointTrunc[T DType](t *Tensor[T], dim int) *Tensor[T] {
	return oneSidedAdjoint(t, dim)
}

// ---- 辅助：FftFreq / RfftFreq / FftShift / IfftShift ----

// FftFreq returns the DFT sample frequencies [0, 1, ..., n/2-1, -n/2, ...]
// scaled by 1/(n*d) (aten::fft_fftfreq). Index bookkeeping: no gradient.
func FftFreq[T Float](n int, d float64) (*Tensor[T], error) {
	if n == 0 {
		return nil, fmt.Errorf("%w: fftfreq of n 0", ErrShapeMismatch)
	}
	if d == 0 {
		d = 1
	}
	val := 1.0 / (float64(n) * d)
	data := make([]T, n)
	for i := range n {
		if i < (n+1)/2 {
			data[i] = fromFloat64[T](float64(i) * val)
		} else {
			data[i] = fromFloat64[T](float64(i-n) * val)
		}
	}
	return tensorFrom(data, []int{n})
}

// RfftFreq returns the one-sided frequencies [0, 1/(n*d), ..., (n/2)/(n*d)]
// (aten::fft_rfftfreq).
func RfftFreq[T Float](n int, d float64) (*Tensor[T], error) {
	if n == 0 {
		return nil, fmt.Errorf("%w: rfftfreq of n 0", ErrShapeMismatch)
	}
	if d == 0 {
		d = 1
	}
	m := n/2 + 1
	val := 1.0 / (float64(n) * d)
	data := make([]T, m)
	for i := range data {
		data[i] = fromFloat64[T](float64(i) * val)
	}
	return tensorFrom(data, []int{m})
}

// FftShift rolls the zero-frequency bin to the center of each dim
// (aten::fft_fftshift; dims 空为全体). Backward = IfftShift（Roll 互逆免费）.
func (t *Tensor[T]) FftShift(dims []int) (*Tensor[T], error) {
	return fftShiftLike(t, dims, 1, "FftShift")
}

// FftShift is the function form of (*Tensor[T]).FftShift.
func FftShift[T DType](t *Tensor[T], dims []int) (*Tensor[T], error) {
	return t.FftShift(dims)
}

// IfftShift is the inverse of FftShift (aten::fft_ifftshift).
func (t *Tensor[T]) IfftShift(dims []int) (*Tensor[T], error) {
	return fftShiftLike(t, dims, -1, "IfftShift")
}

// IfftShift is the function form of (*Tensor[T]).IfftShift.
func IfftShift[T DType](t *Tensor[T], dims []int) (*Tensor[T], error) {
	return t.IfftShift(dims)
}

// fftShiftLike shifts each dim by +n/2 (or -n/2 when dir<0), 组合 Roll 的
// backward（shift 取反）免费获得梯度.
func fftShiftLike[T DType](t *Tensor[T], dims []int, dir int, name string) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	if len(dims) == 0 {
		for i := range n {
			dims = append(dims, i)
		}
	}
	shifts := make([]int, len(dims))
	for i, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: %s dim %d of rank %d", ErrDimInvalid, name, d, n)
		}
		shifts[i] = dir * (t.Impl.Sizes[j] / 2)
	}
	return t.Roll(shifts, dims)
}

// complexSink 把复数叶子包装成 C 域伪输入，供输出为 real dtype 的算子
// （Irfft/Hfft 家族）接入同型 autograd 图：record 的 T=C，sink 节点的
// Apply 在 backward 时把 C 域梯度转换后累加进复数叶子（复谱梯度）。
func complexSink[In, C DType](x *Tensor[In]) (*Tensor[C], bool) {
	if !requiresGradOf(x) {
		return nil, false
	}
	out := &Tensor[C]{Impl: &TensorImpl[C]{Data: make([]C, x.Impl.Numel)}}
	_ = out.Impl.SetSizesAndStrides(x.Impl.Sizes, nil)
	out.Impl.RequiresGrad = true
	out.Impl.GradFn = newComplexSinkNode[In, C](x)
	return out, true
}

// newComplexSinkNode builds the sink: Apply converts the C-domain gradient
// (取复谱投影，见各算子 backward 探针公式) 并累加进复数叶子的 .grad.
// 梯度换算由调用方节点闭包完成——sink 只存「已就绪」的复谱梯度缓冲.
func newComplexSinkNode[In, C DType](x *Tensor[In]) *Node[C] {
	return &Node[C]{
		Name: "ComplexSink",
		Leaf: nil,
		Apply: func(g *Tensor[C]) ([]*Tensor[C], error) {
			gc := g.Contiguous()
			gt := &Tensor[In]{Impl: &TensorImpl[In]{Data: make([]In, gc.Impl.Numel)}}
			_ = gt.Impl.SetSizesAndStrides(gc.Impl.Sizes, nil)
			for i := range gc.Impl.Numel {
				gt.Impl.Data[i] = fromCmplx[In](cmplxVal(flatValue(gc, i)))
			}
			if x.Impl.Grad == nil {
				x.Impl.Grad = gt
			} else {
				sum, err := binaryOp(nil, x.Impl.Grad, gt, arith[In]().add)
				if err != nil {
					return nil, err
				}
				x.Impl.Grad = sum
			}
			return nil, nil
		},
	}
}

// fftTruncAdjoint computes the truncated-kernel adjoint along dim:
// out[j] = Σₖ gₖ·e^{+2πijk/n}（j=0..n-1, k=0..m-1），即 ihfft backward 核
// （conj 与 realOf 由调用方组合；这里给 e^{-} 核伴随 = e^{+} 和）.
func fftTruncAdjoint[T DType](t *Tensor[T], dim int) *Tensor[T] {
	n := len(t.Impl.Sizes)
	m := t.Impl.Sizes[dim]
	full := 2 * (m - 1)
	outer := t.Impl.Numel / m
	inner := 1
	for i := dim + 1; i < n; i++ {
		inner *= t.Impl.Sizes[i]
	}
	data := make([]T, outer*full*inner)
	row := make([]complex128, m)
	for o := 0; o < outer; o++ {
		for c := 0; c < inner; c++ {
			for k := 0; k < m; k++ {
				row[k] = cmplxVal(t.Impl.Data[(o*m+k)*inner+c])
			}
			for j := 0; j < full; j++ {
				var s complex128
				for k, g := range row {
					s += g * cmplx.Exp(complex(0, -2*math.Pi*float64(j*k)/float64(full)))
				}
				data[(o*full+j)*inner+c] = fromCmplx[T](s)
			}
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(replacedSize(t.Impl.Sizes, dim, full), nil)
	return out
}

// cmplxVal is the package-internal spelling of CmplxVal (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func cmplxVal[T DType](v T) complex128 {
	return CmplxVal[T](v)
}

// fromCmplx is the package-internal spelling of FromCmplx (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func fromCmplx[T DType](c complex128) T {
	return FromCmplx[T](c)
}

// isRealType is the package-internal spelling of IsRealType (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func isRealType[T DType]() bool {
	return IsRealType[T]()
}

// convertOut is the package-internal spelling of ConvertOut (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func convertOut[In, C DType](x *Tensor[In]) (*Tensor[C], error) {
	return ConvertOut[In, C](x)
}
