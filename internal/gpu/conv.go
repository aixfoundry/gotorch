package gpu

import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// conv 路径（gen_conv_pool_bn.ptx，快照自 compute-cuda v0.1.10）：
// im2col → GEMM → col2im。v1 覆盖 NCHW f32、groups=1、dilation=1，
// stride/pad 任意。内核 ABI 以 conv_specs.go 镜像 + 布局哨兵固化。

// Im2Col2DNCHWSpec 镜像 struct Im2Col2DNHWCSpec（64B，4 字节对齐）。
type Im2Col2DNCHWSpec struct {
	Batch   uint32
	InH     uint32
	InW     uint32
	CIn     uint32
	OutH    uint32
	OutW    uint32
	KH      uint32
	KW      uint32
	StrideH uint32
	StrideW uint32
	PadH    int32
	PadW    int32
	InDilH  uint32
	InDilW  uint32
	KDilH   uint32
	KDilW   uint32
}

// Col2Im2DNCHWSpec 镜像 struct Col2Im2DNCHWSpec（48B，4 字节对齐）。
type Col2Im2DNCHWSpec struct {
	Batch  uint32
	InH    uint32
	InW    uint32
	OutH   uint32
	OutW   uint32
	COut   uint32
	KH     uint32
	KW     uint32
	InDilH uint32
	InDilW uint32
	PadH   int32
	PadW   int32
}

// 布局哨兵：错位 = 静默数据损坏。
func init() {
	if unsafe.Sizeof(Im2Col2DNCHWSpec{}) != 64 {
		panic(fmt.Sprintf("gpu: Im2Col2DNCHWSpec layout mismatch: got %d, want 64", unsafe.Sizeof(Im2Col2DNCHWSpec{})))
	}
	if unsafe.Sizeof(Col2Im2DNCHWSpec{}) != 48 {
		panic(fmt.Sprintf("gpu: Col2Im2DNCHWSpec layout mismatch: got %d, want 48", unsafe.Sizeof(Col2Im2DNCHWSpec{})))
	}
}

var (
	convMod      uintptr
	convGradMod  uintptr
	convTMod     uintptr
	convErr      error
	convOnce     sync.Once
	convGradOnce sync.Once
	convGradErr  error
	convTOnce    sync.Once
	convTErr     error
)

func ensureConvModule() error {
	convOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleConvPoolBN)
		if err != nil {
			convErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			convErr = err
			return
		}
		convMod = mod
		gi, err := ptx.Get(ptx.ModuleConvGrad)
		if err != nil {
			convErr = err
			return
		}
		gm, err := LoadModule(gi)
		if err != nil {
			convErr = err
			return
		}
		convGradMod = gm
	})
	return convErr
}

// ConvInputGradF32 标准 conv 输入梯度（scatter atomicAdd）：dx 须预清零。
func ConvInputGradF32(g, w, dx DevicePtr, b, co, c, oh, ow, ih, iw, kh, kw, sh, sw, ph, pw, kdh, kdw, coff int) error {
	if err := ensureConvModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convGradMod, "conv_input_grad_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&g), unsafe.Pointer(&w), unsafe.Pointer(&dx),
		unsafe.Pointer(&b), unsafe.Pointer(&co), unsafe.Pointer(&c),
		unsafe.Pointer(&oh), unsafe.Pointer(&ow),
		unsafe.Pointer(&ih), unsafe.Pointer(&iw),
		unsafe.Pointer(&kh), unsafe.Pointer(&kw),
		unsafe.Pointer(&sh), unsafe.Pointer(&sw),
		unsafe.Pointer(&ph), unsafe.Pointer(&pw),
		unsafe.Pointer(&kdh), unsafe.Pointer(&kdw),
		unsafe.Pointer(&coff),
	}
	total := uint64(b * co * oh * ow)
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// Im2Col2DNCHWF32 NCHW 输入 → col(K=C·kh·kw, oH·oW) 每 batch 段。
// col 总长 B·K·outHW；total 为元素数。
func Im2Col2DNCHWF32(in, col DevicePtr, b, cIn, inH, inW, oH, oW, kh, kw, sh, sw, ph, pw, kdh, kdw int) error { // cIn=组内通道
	if err := ensureConvModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convMod, "im2col_2d_nchw_b4")
	if err != nil {
		return err
	}
	spec := Im2Col2DNCHWSpec{
		Batch: uint32(b), InH: uint32(inH), InW: uint32(inW), CIn: uint32(cIn),
		OutH: uint32(oH), OutW: uint32(oW), KH: uint32(kh), KW: uint32(kw),
		StrideH: uint32(sh), StrideW: uint32(sw), PadH: int32(ph), PadW: int32(pw),
		KDilH: uint32(kdh), KDilW: uint32(kdw), InDilH: 1, InDilW: 1,
	}
	total := uint64(b * cIn * kh * kw * oH * oW) // col 元素数（B·K·outHW）
	args := []unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&col), unsafe.Pointer(&total), unsafe.Pointer(&spec)}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// Col2Im2DNCHWF32 transposed-conv 专用（cols [B,cOut,kh,kw,ih,iw]，
// stride 语义为 input dilation）——标准 conv 的输入梯度用
// ConvInputGradF32（scatter），两者不可混用。
func Col2Im2DNCHWF32(col, dx DevicePtr, b, cOut, inH, inW, oH, oW, kh, kw, sh, sw, ph, pw int) error {
	if err := ensureConvModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convMod, "col2im_2d_nchw_f32")
	if err != nil {
		return err
	}
	spec := Col2Im2DNCHWSpec{
		Batch: uint32(b), InH: uint32(inH), InW: uint32(inW),
		OutH: uint32(oH), OutW: uint32(oW), COut: uint32(cOut),
		KH: uint32(kh), KW: uint32(kw), InDilH: 1, InDilW: 1,
		PadH: int32(ph), PadW: int32(pw),
	}
	total := uint64(b * cOut * oH * oW)
	args := []unsafe.Pointer{unsafe.Pointer(&col), unsafe.Pointer(&dx), unsafe.Pointer(&total), unsafe.Pointer(&spec)}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// ConvColScatterF32 dcol(B,K,ohw)→dx 通道段散布（标准 conv 输入梯度；
// groups 时 K=icg·kh·kw、COFF=g·icg）。dx 须预清零。
func ConvColScatterF32(dcol, dx DevicePtr, b, cFull, c, oh, ow, ih, iw, kh, kw, sh, sw, ph, pw, coff, boff int) error {
	if err := ensureConvModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convGradMod, "conv_col_scatter_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&dcol), unsafe.Pointer(&dx),
		unsafe.Pointer(&b), unsafe.Pointer(&cFull), unsafe.Pointer(&c),
		unsafe.Pointer(&oh), unsafe.Pointer(&ow),
		unsafe.Pointer(&ih), unsafe.Pointer(&iw),
		unsafe.Pointer(&kh), unsafe.Pointer(&kw),
		unsafe.Pointer(&sh), unsafe.Pointer(&sw),
		unsafe.Pointer(&ph), unsafe.Pointer(&pw),
		unsafe.Pointer(&coff), unsafe.Pointer(&boff),
	}
	total := uint64(b * c * kh * kw * oh * ow)
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// ConvGroupGatherF32 通道段连续化（分组 conv 输入重排）。
func ConvGroupGatherF32(x, out DevicePtr, b, cFull, ic, ih, iw, coff int) error {
	if err := ensureConvGradModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convGradMod, "conv_group_gather_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&out),
		unsafe.Pointer(&b), unsafe.Pointer(&cFull), unsafe.Pointer(&ic),
		unsafe.Pointer(&ih), unsafe.Pointer(&iw), unsafe.Pointer(&coff),
	}
	total := uint64(b * ic * ih * iw)
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// ConvGroupScatterF32 分组 dx 梯度写回通道段（atomicAdd）。
func ConvGroupScatterF32(src, dx DevicePtr, b, cFull, ic, ih, iw, coff int) error {
	if err := ensureConvGradModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convGradMod, "conv_group_scatter_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&src), unsafe.Pointer(&dx),
		unsafe.Pointer(&b), unsafe.Pointer(&cFull), unsafe.Pointer(&ic),
		unsafe.Pointer(&ih), unsafe.Pointer(&iw), unsafe.Pointer(&coff),
	}
	total := uint64(b * ic * ih * iw)
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// ConvColScatterF32 dcol(B,K,ohw)→dx 通道段散布（标准 conv 输入梯度；
// groups 时 K=icg·kh·kw、COFF=g·icg）。dx 须预清零。

// ConvTransposeFwdF32 ConvTranspose2d 前向 gather 内核（torch
// slow_conv_transpose2d 的 col2im gather 语义，见 conv_transpose.cu）：
// out[b,oc,y,x] = bias? + Σ x[b,ic,i,j]·W[ic,oc,kh,kw]，源位置 i 由
// y = i·s−p+kh·d 逆解（i=(y+p−kh·d)/s 整除时有效）。确定性、无 atomic；
// bias 可空。x/w/out 连续 NCHW。
func ConvTransposeFwdF32(x, w, bias, out DevicePtr, b, ic, oc, ih, iw, oh, ow, kh, kw, sh, sw, ph, pw, dh, dw int, hasBias bool) error {
	if err := ensureConvTransposeModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convTMod, "conv_transpose_fwd_f32")
	if err != nil {
		return err
	}
	hb := 0
	if hasBias {
		hb = 1
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&bias), unsafe.Pointer(&out),
		unsafe.Pointer(&b), unsafe.Pointer(&ic), unsafe.Pointer(&oc),
		unsafe.Pointer(&ih), unsafe.Pointer(&iw), unsafe.Pointer(&oh), unsafe.Pointer(&ow),
		unsafe.Pointer(&kh), unsafe.Pointer(&kw), unsafe.Pointer(&sh), unsafe.Pointer(&sw),
		unsafe.Pointer(&ph), unsafe.Pointer(&pw), unsafe.Pointer(&dh), unsafe.Pointer(&dw),
		unsafe.Pointer(&hb),
	}
	total := uint64(b * oc * oh * ow)
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// ConvTransposeDxF32 ConvTranspose2d 输入梯度 gather 内核（conv_transpose.cu）：
// dx[b,ic,i,j] = Σ g[b,oc,y,x]·W[ic,oc,kh,kw]，y = i·s−p+kh·d。确定性、无 atomic。
func ConvTransposeDxF32(g, w, dx DevicePtr, b, ic, oc, ih, iw, oh, ow, kh, kw, sh, sw, ph, pw, dh, dw int) error {
	if err := ensureConvTransposeModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convTMod, "conv_transpose_dx_f32")
	if err != nil {
		return err
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&g), unsafe.Pointer(&w), unsafe.Pointer(&dx),
		unsafe.Pointer(&b), unsafe.Pointer(&ic), unsafe.Pointer(&oc),
		unsafe.Pointer(&ih), unsafe.Pointer(&iw), unsafe.Pointer(&oh), unsafe.Pointer(&ow),
		unsafe.Pointer(&kh), unsafe.Pointer(&kw), unsafe.Pointer(&sh), unsafe.Pointer(&sw),
		unsafe.Pointer(&ph), unsafe.Pointer(&pw), unsafe.Pointer(&dh), unsafe.Pointer(&dw),
	}
	total := uint64(b * ic * ih * iw)
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

func ensureConvGradModule() error {
	// 独立 Once：内层 convOnce.Do 在 convGradOnce.Do 内会自重入死锁
	convGradOnce.Do(func() {
		if err := ensureConvModule(); err != nil {
			convGradErr = err
			return
		}
		image, err := ptx.Get(ptx.ModuleConvGrad)
		if err != nil {
			convGradErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			convGradErr = err
			return
		}
		convGradMod = mod
	})
	return convGradErr
}

// ensureConvTransposeModule 独立 Once（与 convGrad 同理，防自重入死锁）。
func ensureConvTransposeModule() error {
	convTOnce.Do(func() {
		if err := Init(); err != nil {
			convTErr = err
			return
		}
		image, err := ptx.Get(ptx.ModuleConvTranspose)
		if err != nil {
			convTErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			convTErr = err
			return
		}
		convTMod = mod
	})
	return convTErr
}

// Conv2DFusedSpec 镜像 struct Conv2DFusedSpec（64B，4 字节对齐，
// conv_bn_silu.cu）。
type Conv2DFusedSpec struct {
	Batch   uint32
	InH     uint32
	InW     uint32
	CIn     uint32
	OutH    uint32
	OutW    uint32
	COut    uint32
	KH      uint32
	KW      uint32
	StrideH uint32
	StrideW uint32
	PadH    int32
	PadW    int32
	KDilH   uint32
	KDilW   uint32
	Groups  uint32
}

var (
	convFusedMod  uintptr
	convFusedErr  error
	convFusedOnce sync.Once
)

func ensureConvFusedModule() error {
	convFusedOnce.Do(func() {
		if err := Init(); err != nil {
			convFusedErr = err
			return
		}
		image, err := ptx.Get(ptx.ModuleConvFused)
		if err != nil {
			convFusedErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			convFusedErr = err
			return
		}
		convFusedMod = mod
	})
	return convFusedErr
}

func init() {
	if unsafe.Sizeof(Conv2DFusedSpec{}) != 64 {
		panic(fmt.Sprintf("gpu: Conv2DFusedSpec layout mismatch: got %d, want 64", unsafe.Sizeof(Conv2DFusedSpec{})))
	}
}

// Conv2DBNSiluF32 推理融合前向：out = silu(BN_fold(conv(x)))。x/w 连续
// NCHW；scale/shift 为逐输出通道驻留常量（BN γ/β/running/bias 由调用方
// 折叠：scale=γ/√(σ²+eps)，shift=β−γμ/√(σ²+eps)+convBias）。groups=1
// 标准与 groups=cIn depthwise 均覆盖（权重索引式通用）。
func Conv2DBNSiluF32(x, w, scale, shift, out DevicePtr, b, cIn, h, wDim, cOut, oh, ow, kh, kw, sh, sw, ph, pw, kdh, kdw, groups int) error {
	if err := ensureConvFusedModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convFusedMod, "conv2d_bn_silu_f32")
	if err != nil {
		return err
	}
	spec := Conv2DFusedSpec{
		Batch: uint32(b), InH: uint32(h), InW: uint32(wDim), CIn: uint32(cIn),
		OutH: uint32(oh), OutW: uint32(ow), COut: uint32(cOut),
		KH: uint32(kh), KW: uint32(kw), StrideH: uint32(sh), StrideW: uint32(sw),
		PadH: int32(ph), PadW: int32(pw), KDilH: uint32(kdh), KDilW: uint32(kdw),
		Groups: uint32(groups),
	}
	total := uint64(b * cOut * oh * ow)
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&scale),
		unsafe.Pointer(&shift), unsafe.Pointer(&out), unsafe.Pointer(&total),
		unsafe.Pointer(&spec),
	}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// Conv2DDWBackSpec 镜像 struct Conv2DDWBackSpec（64B，4 字节对齐，
// conv_dw.cu）。
type Conv2DDWBackSpec struct {
	Batch   uint32
	InH     uint32
	InW     uint32
	CIn     uint32
	OutH    uint32
	OutW    uint32
	COut    uint32
	KH      uint32
	KW      uint32
	StrideH uint32
	StrideW uint32
	PadH    int32
	PadW    int32
	KDilH   uint32
	KDilW   uint32
	Groups  uint32
}

var (
	convDWMod  uintptr
	convDWErr  error
	convDWOnce sync.Once
)

func ensureConvDWModule() error {
	convDWOnce.Do(func() {
		if err := Init(); err != nil {
			convDWErr = err
			return
		}
		image, err := ptx.Get(ptx.ModuleConvDW)
		if err != nil {
			convDWErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			convDWErr = err
			return
		}
		convDWMod = mod
	})
	return convDWErr
}

func init() {
	if unsafe.Sizeof(Conv2DDWBackSpec{}) != 64 {
		panic(fmt.Sprintf("gpu: Conv2DDWBackSpec layout mismatch: got %d, want 64", unsafe.Sizeof(Conv2DDWBackSpec{})))
	}
}

// Conv2DDWFwdF32 depthwise conv 前向直连（conv+bias，无激活；BN+SiLU
// 链走 Conv2DBNSiluF32）。替代 groups gather→per-group 小 GEMM 链。
func Conv2DDWFwdF32(x, w, bias, out DevicePtr, b, c, h, wDim, oh, ow, kh, kw, sh, sw, ph, pw, kdh, kdw int, hasBias bool) error {
	if err := ensureConvDWModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convDWMod, "conv_dw_fwd_f32")
	if err != nil {
		return err
	}
	spec := Conv2DDWBackSpec{
		Batch: uint32(b), InH: uint32(h), InW: uint32(wDim), CIn: uint32(c),
		OutH: uint32(oh), OutW: uint32(ow), COut: uint32(c),
		KH: uint32(kh), KW: uint32(kw), StrideH: uint32(sh), StrideW: uint32(sw),
		PadH: int32(ph), PadW: int32(pw), KDilH: uint32(kdh), KDilW: uint32(kdw),
		Groups: 1,
	}
	total := uint64(b * c * oh * ow)
	_ = hasBias // bias 指针为 0 时内核按 nullptr 跳过
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&bias),
		unsafe.Pointer(&out), unsafe.Pointer(&total), unsafe.Pointer(&spec),
	}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// Conv2DDWDxF32 depthwise conv 输入梯度（gather，确定性无 atomic）。
// g (B,cOut,OH,OW) 连续；w torch [oc,ic,KH,KW]（DW 直读 [c,KH,KW] 视图）；
// dx (B,cIn,H,W) 预分配。
func Conv2DDWDxF32(g, w, dx DevicePtr, b, c, h, wDim, oh, ow, kh, kw, sh, sw, ph, pw, kdh, kdw int) error {
	if err := ensureConvDWModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convDWMod, "conv_dw_dx_f32")
	if err != nil {
		return err
	}
	spec := Conv2DDWBackSpec{
		Batch: uint32(b), InH: uint32(h), InW: uint32(wDim), CIn: uint32(c),
		OutH: uint32(oh), OutW: uint32(ow), COut: uint32(c),
		KH: uint32(kh), KW: uint32(kw), StrideH: uint32(sh), StrideW: uint32(sw),
		PadH: int32(ph), PadW: int32(pw), KDilH: uint32(kdh), KDilW: uint32(kdw),
		Groups: 1,
	}
	total := uint64(b * c * h * wDim)
	args := []unsafe.Pointer{
		unsafe.Pointer(&g), unsafe.Pointer(&w), unsafe.Pointer(&dx),
		unsafe.Pointer(&total), unsafe.Pointer(&spec),
	}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}

// Conv2DDWdWF32 depthwise conv 权重梯度（per-(c,tap) 归约）。dw torch
// [c,1,KH,KW] 布局（= [c,KH,KW] 连续）。
func Conv2DDWdWF32(x, g, dw DevicePtr, b, c, h, wDim, oh, ow, kh, kw, sh, sw, ph, pw, kdh, kdw int) error {
	if err := ensureConvDWModule(); err != nil {
		return err
	}
	fn, err := GetFunction(convDWMod, "conv_dw_dweight_f32")
	if err != nil {
		return err
	}
	spec := Conv2DDWBackSpec{
		Batch: uint32(b), InH: uint32(h), InW: uint32(wDim), CIn: uint32(c),
		OutH: uint32(oh), OutW: uint32(ow), COut: uint32(c),
		KH: uint32(kh), KW: uint32(kw), StrideH: uint32(sh), StrideW: uint32(sw),
		PadH: int32(ph), PadW: int32(pw), KDilH: uint32(kdh), KDilW: uint32(kdw),
		Groups: 1,
	}
	total := uint64(c * kh * kw)
	args := []unsafe.Pointer{
		unsafe.Pointer(&x), unsafe.Pointer(&g), unsafe.Pointer(&dw),
		unsafe.Pointer(&total), unsafe.Pointer(&spec),
	}
	return Launch(fn, [3]uint32{(uint32(total) + elemVMBlockDim - 1) / elemVMBlockDim, 1, 1}, [3]uint32{elemVMBlockDim, 1, 1}, 0, args)
}
