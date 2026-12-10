package fft

import (
	"fmt"
	gotorch "github.com/aixfoundry/gotorch"
	"math"
	"math/cmplx"
)

// stft.go：短时傅里叶变换族（aten::stft / aten::istft）。
// 语义对照 torch 2.12.1（torch/functional.py + ATen ISTFT.cpp）：
//
//   - 帧数 T = 1 + (L − nFft)/hop（center=false）；center=true 先两侧各
//     nFft/2 反射填充，帧 t 中心对齐 t·hop，T = 1 + L/hop；
//   - normalized=true 正变换乘 1/√nFft、逆变换乘 √nFft（ortho 语义）；
//   - onesided 输出 m = nFft/2 + 1 个频点；逆变换按 Hermitian 对称重建；
//   - ISTFT 沿 Griffin–Lim：逐帧 Irfft → 反窗 → overlap-add，分母为窗平方
//     的重叠和；NOLA（nonzero overlap）违反时报错；
//   - center=true 的 ISTFT 裁掉首尾各 nFft/2；默认 length 保守重建
//     nFft + (T−1)·hop − 2·(nFft/2)（center）或 nFft + (T−1)·hop，给定
//     length 时不足补零、超长裁剪。
//
// 复数管线复用 fft.go 的 Rfft/Irfft 内核（f64/complex128 内核精度，输出按
// C 参数回落 c64/c128；torch f32→complex64 同）。STFT/ISTFT 为组合算子，
// 按惯例保持仅函数形态（窗口函数同，见 windows.go 末注）。

// StftOpts collects the torch.stft keyword arguments.
type StftOpts struct {
	HopLength     int                      // default nFft/4
	WinLength     int                      // default nFft; must be ≤ nFft
	Window        *gotorch.Tensor[float64] // 1-D, len ≤ nFft (torch: float window)
	Center        bool                     // pad nFft/2 both sides (padMode)
	PadMode       string                   // "constant" | "reflect" (default reflect)
	Normalized    bool                     // scale forward by 1/√nFft
	Onesided      bool                     // output nFft/2+1 freq bins
	ReturnComplex bool                     // true → complex output; requires !Onesided
}

// IstftOpts collects the torch.istft keyword arguments.
type IstftOpts struct {
	HopLength     int                      // default nFft/4
	WinLength     int                      // default nFft
	Window        *gotorch.Tensor[float64] // 1-D, len ≤ nFft
	Center        bool
	Normalized    bool
	Onesided      bool // input has nFft/2+1 freq bins
	Length        int  // 0 → torch default length
	ReturnComplex bool // true → complex output; requires !Onesided
}

// stftWindow resolves the analysis window: nil → rectangular ones(winLen);
// otherwise validate 1-D float64 of length winLen (torch raises for
// non-1-D/longer windows). winLen ≤ 0 resolves to nFft first.
func stftWindow(winLen, nFft int, window *gotorch.Tensor[float64]) ([]float64, int, error) {
	if winLen <= 0 {
		winLen = nFft
	}
	if winLen > nFft {
		return nil, 0, fmt.Errorf("stft: win_length %d must not exceed n_fft %d", winLen, nFft)
	}
	if window == nil {
		w := make([]float64, winLen)
		for i := range w {
			w[i] = 1
		}
		return w, winLen, nil
	}
	if len(window.Impl.Sizes) != 1 {
		return nil, 0, fmt.Errorf("%w: stft window must be 1-D, got %v", gotorch.ErrShapeMismatch, window.Impl.Sizes)
	}
	if window.Impl.Sizes[0] != winLen {
		return nil, 0, fmt.Errorf("%w: stft window len %d does not match win_length %d", gotorch.ErrShapeMismatch, window.Impl.Sizes[0], winLen)
	}
	w := make([]float64, window.Impl.Sizes[0])
	for i := range window.Impl.Numel {
		w[i] = window.Impl.Data[window.Impl.Offset+i]
	}
	return w, winLen, nil
}

// stftCheckArgs validates the common scalar arguments (torch: n_fft,
// hop_length must be positive; hop 0 raises — torch has no zero-hop default).
func stftCheckArgs(op string, nFft, hop int) error {
	if nFft <= 0 {
		return fmt.Errorf("%w: %s n_fft must be positive, got %d", gotorch.ErrDimInvalid, op, nFft)
	}
	if hop <= 0 {
		return fmt.Errorf("%w: %s hop_length must be positive, got %d", gotorch.ErrDimInvalid, op, hop)
	}
	return nil
}

// Stft computes the short-time Fourier transform of a real signal
// (aten::stft). x is [.., L] (1-D or batched); output is [.., F, T] with
// F = nFft/2+1 (Onesided) or nFft. ReturnComplex=false 即 torch 废弃的
// return_complex=False 拆维格式，不复刻——复数张量即可（砍除裁量）。
//
// 逐帧沿最后一维按 hop 步长直接循环取窗（fold 思路，无中间 unfold 视图），
// 每帧与窗逐点相乘后走 Rfft/Fft 内核堆叠频轴 [.., freq, time]。
func Stft[T, C gotorch.DType](x *gotorch.Tensor[T], nFft int, opts StftOpts) (*gotorch.Tensor[C], error) {
	hop := opts.HopLength
	if hop == 0 {
		// torch: hop_length=None 默认 n_fft//4（显式 0 是错误，torch raise）。
		hop = nFft / 4
	}
	if err := stftCheckArgs("stft", nFft, hop); err != nil {
		return nil, err
	}
	win, _, err := stftWindow(opts.WinLength, nFft, opts.Window)
	if err != nil {
		return nil, err
	}
	// batch shape: last dim is time; leading dims (0 or 1 extra) are batch.
	nd := len(x.Impl.Sizes)
	if nd < 1 {
		return nil, fmt.Errorf("%w: stft expects at least 1-D input", gotorch.ErrShapeMismatch)
	}
	batch := x.Impl.Sizes[:nd-1]
	L := x.Impl.Sizes[nd-1]

	// torch.functional.stft: center=true pads nFft//2 on both sides of the
	// LAST dim (reflect/constant), then views as [B, 1, L+2p] for _VF.
	padded := x
	if opts.Center {
		switch opts.PadMode {
		case "", "reflect":
			pad := nFft / 2
			if pad >= L {
				return nil, fmt.Errorf("%w: stft center padding %d >= input length %d", gotorch.ErrShapeMismatch, pad, L)
			}
			r, err := gotorch.ReflectReplicatePad[T](x, nil, []int{pad, pad}, true)
			if err != nil {
				return nil, err
			}
			padded = r
		case "constant":
			pad := nFft / 2
			z := gotorch.ZeroTyped[T]()
			p, err := gotorch.ConstantPadNd(x, []int{pad, pad}, z)
			if err != nil {
				return nil, err
			}
			padded = p
		default:
			return nil, fmt.Errorf("%w: stft unknown pad_mode %q", gotorch.ErrDimInvalid, opts.PadMode)
		}
	}
	Lp := padded.Impl.Sizes[nd-1]
	if Lp < nFft {
		return nil, fmt.Errorf("%w: stft input length %d < n_fft %d", gotorch.ErrShapeMismatch, Lp, nFft)
	}
	frames := 1 + (Lp-nFft)/hop
	freq := nFft
	if opts.Onesided {
		freq = nFft/2 + 1
	}

	// flat time-ordered view of padded (row-major last-dim time).
	src := padded.Contiguous()
	batchNumel := gotorch.Product(batch)
	outSizes := append(append([]int(nil), batch...), freq, frames)

	// Work in complex128 kernel space; convert to C at the end.
	kout := make([]complex128, batchNumel*freq*frames)
	frame := make([]float64, nFft)
	norm := 1.0
	if opts.Normalized {
		norm = 1 / math.Sqrt(float64(nFft))
	}
	// torch: a shorter window is zero-padded to nFft, centered, extra zero
	// at the end (ATen SpectralOps.cpp complete_window padding).
	left := (nFft - len(win)) / 2
	wfull := make([]float64, nFft)
	for k := range nFft {
		if k >= left && k < left+len(win) {
			wfull[k] = win[k-left]
		}
	}
	for b := range batchNumel {
		base := b * Lp
		for f := range frames {
			start := base + f*hop
			for k := range nFft {
				v := gotorch.FlatValue(src, start+k)
				frame[k] = gotorch.AsFloat64(v) * wfull[k]
			}
			spec := dftReal(frame, opts.Onesided)
			off := b * freq * frames
			for k, v := range spec {
				kout[off+k*frames+f] = v * complex(norm, 0)
			}
		}
	}

	// Assemble output in torch layout [B, F, T] row-major.
	outC := &gotorch.Tensor[complex128]{Impl: &gotorch.TensorImpl[complex128]{Data: kout}}
	if err := outC.Impl.SetSizesAndStrides(outSizes, nil); err != nil {
		return nil, err
	}
	return gotorch.ConvertOut[complex128, C](outC)
}

// dftReal runs the forward real FFT over one frame (freq onesided flag
// mirrors torch stft onesided).
func dftReal(frame []float64, onesided bool) []complex128 {
	// 复用 fftKernel（fft.go）：拼 [re,im] 复帧走 radix-2/direct DFT。
	n := len(frame)
	row := make([]complex128, n)
	for i, v := range frame {
		row[i] = complex(v, 0)
	}
	spec := fftKernel(row, false)
	if !onesided {
		return spec
	}
	m := n/2 + 1
	return spec[:m]
}

// Istft inverts a Stft spectrogram (aten::istft), Griffin–Lim overlap-add:
// per-frame Irfft → divide by window → accumulate with window² weights →
// normalize → center-trim → length crop/pad. spec is [B?, F, T] complex.
func Istft[T, C gotorch.DType](spec *gotorch.Tensor[T], nFft int, opts IstftOpts) (*gotorch.Tensor[C], error) {
	hop := opts.HopLength
	if hop <= 0 {
		hop = nFft / 4
	}
	if err := stftCheckArgs("istft", nFft, hop); err != nil {
		return nil, err
	}
	win, _, err := stftWindow(opts.WinLength, nFft, opts.Window)
	if err != nil {
		return nil, err
	}
	nd := len(spec.Impl.Sizes)
	if nd < 2 {
		return nil, fmt.Errorf("%w: istft expects [F, T] or [B, F, T], got %v", gotorch.ErrShapeMismatch, spec.Impl.Sizes)
	}
	freq := spec.Impl.Sizes[nd-2]
	frames := spec.Impl.Sizes[nd-1]
	wantFreq := nFft
	if opts.Onesided {
		wantFreq = nFft/2 + 1
	}
	if freq != wantFreq {
		return nil, fmt.Errorf("%w: istft freq dim %d does not match n_fft %d (onesided=%v wants %d)", gotorch.ErrShapeMismatch, freq, nFft, opts.Onesided, wantFreq)
	}
	if opts.ReturnComplex && opts.Onesided {
		return nil, fmt.Errorf("istft: cannot have onesided output when input is onesided (torch: Cannot have onesided output if window or input is complex)")
	}
	batch := spec.Impl.Sizes[:nd-2]
	batchNumel := gotorch.Product(batch)

	sc := spec.Contiguous()
	left := (nFft - len(win)) / 2
	wfull := make([]float64, nFft)
	for k := range nFft {
		if k >= left && k < left+len(win) {
			wfull[k] = win[k-left]
		}
	}
	// NOLA denominator over the RECONSTRUCTED span. center=true 的重建覆盖
	// 整个 padded 区间（帧 0 从样本 0 开始），裁剪发生在 overlap-add 之后，
	// 因此首尾各 nFft/2 的检查点不参与 NOLA（torch ISTFT.cpp 同：先判
	// window_sum 再裁剪 center）。非 center 时不裁剪，全部点都判。
	total := nFft + (frames-1)*hop
	wsum := make([]float64, total)
	for f := range frames {
		start := f * hop
		for k := range nFft {
			wsum[start+k] += wfull[k] * wfull[k]
		}
	}
	const nolaEps = 1e-11
	var minSum float64 = math.Inf(1)
	for i, v := range wsum {
		if opts.Center && (i < nFft/2 || i >= len(wsum)-nFft/2) {
			continue // 将被裁剪的端部
		}
		if v < minSum {
			minSum = v
		}
	}
	if minSum <= nolaEps {
		return nil, fmt.Errorf("istft: window overlap add min: %v — NOLA condition violated (torch: hann/bartlett zero edges non-center)", minSum)
	}

	norm := 1.0
	if opts.Normalized {
		norm = math.Sqrt(float64(nFft))
	}
	out := make([]float64, batchNumel*total)
	frame := make([]complex128, nFft)
	for b := range batchNumel {
		for f := range frames {
			off := b*freq*frames + f
			// assemble full spectrum with Hermitian symmetry for onesided.
			if opts.Onesided {
				for k := range freq {
					frame[k] = complex128(gotorch.CmplxVal(gotorch.FlatValue(sc, off+k*frames)))
				}
				for k := freq; k < nFft; k++ {
					frame[k] = cmplx.Conj(frame[nFft-k])
				}
			} else {
				for k := range nFft {
					frame[k] = complex128(gotorch.CmplxVal(gotorch.FlatValue(sc, off+k*frames)))
				}
			}
			ts := fftKernel(frame, true) // unscaled inverse
			start := b*total + f*hop
			for k := range nFft {
				// torch irfft 含 1/n 缩放（normFactors backward 语义）。
				v := real(ts[k]) / float64(nFft) * norm * wfull[k]
				idx := start + k
				if idx >= b*total+total {
					break // 末帧越界丢弃（torch 同：帧覆盖超出重建区间即截断）
				}
				out[idx] += v / wsum[idx-b*total]
			}
		}
	}

	// center trim: drop nFft/2 from both ends (torch keeps left trim exact,
	// right trim conservative default length).
	if opts.Center {
		trim := nFft / 2
		out = out[trim : len(out)-trim]
	}
	// default length (torch): nFft + (T-1)*hop for center=false … but after
	// center trim the torch default equals the trimmed buffer; given Length:
	// zero-pad or crop.
	defLen := len(out) / max(batchNumel, 1)
	length := defLen
	if opts.Length > 0 {
		length = opts.Length
	}
	outSizes := append(append([]int(nil), batch...), length)
	flat := make([]float64, batchNumel*length)
	for b := range batchNumel {
		src := out[b*defLen : (b+1)*defLen]
		dst := flat[b*length : (b+1)*length]
		copy(dst, src) // longer → crop, shorter → zero-pad
	}
	r := &gotorch.Tensor[float64]{Impl: &gotorch.TensorImpl[float64]{Data: flat}}
	if err := r.Impl.SetSizesAndStrides(outSizes, nil); err != nil {
		return nil, err
	}
	if !opts.ReturnComplex {
		return gotorch.ConvertOut[float64, C](r)
	}
	// complex output: lift real signal into complex dtype C.
	cc := &gotorch.Tensor[complex128]{Impl: &gotorch.TensorImpl[complex128]{Data: make([]complex128, len(flat))}}
	_ = cc.Impl.SetSizesAndStrides(outSizes, nil)
	for i, v := range flat {
		cc.Impl.Data[i] = complex(v, 0)
	}
	return gotorch.ConvertOut[complex128, C](cc)
}
