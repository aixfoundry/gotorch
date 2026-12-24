// Copyright 2026 The gotorch Authors. MIT License.
//
// Depthwise Conv2D backward kernels (own kernel, NOT a compute-cuda
// snapshot fork): input gradient (gather, deterministic, no atomics) and
// weight gradient (per-(oc,tap) reduction over batch·output positions).
// NCHW f32; groups==cIn==cOut (depthwise); stride/pad/dilation arbitrary.
//
// Compiled to compute_75 PTX (gen_conv_fused.ptx) for driver-JIT forward
// compatibility.

#include <cstdint>

// 与 conv_bn_silu.cu 的 Conv2DFusedSpec 同布局（共享 gen_conv_fused.ptx
// module，避免重复镜像；单独 struct 名避免 ODR 冲突——不同 module 内各自
// 编译，布局哨兵在 Go 侧统一校验）。
struct Conv2DDWBackSpec {
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t c_in;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t c_out;
    uint32_t kh;
    uint32_t kw;
    uint32_t stride_h;
    uint32_t stride_w;
    int32_t  pad_h;
    int32_t  pad_w;
    uint32_t k_dil_h;
    uint32_t k_dil_w;
    uint32_t groups; // 恒 1（DW 打包进通用 spec，groups 由 c_in==c_out 表达）
};

// dx[b,ic,i,j] = Σ_{kh,kw} g[b,ic,o_h,o_w]·W[ic,ic,kh,kw]，o = i·s−p+kh·d
// 命中输出窗时有效。每线程一个 dx 元素；W 布局 torch [oc,ic,kh,kw]
//（oc==ic 恒等，[c,1,kh,kw] 视图）。
extern "C" __global__ void conv_dw_dx_f32(
    const float* __restrict__ g,
    const float* __restrict__ w,
    float* __restrict__ dx,
    uint64_t total,
    Conv2DDWBackSpec s
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t ihw = s.in_h * s.in_w;
    uint64_t bcihw = static_cast<uint64_t>(s.c_in) * ihw;
    uint32_t b = static_cast<uint32_t>(idx / bcihw);
    uint64_t rem = idx - static_cast<uint64_t>(b) * bcihw;
    uint32_t c = static_cast<uint32_t>(rem / ihw);
    uint32_t sp = static_cast<uint32_t>(rem - static_cast<uint64_t>(c) * ihw);
    uint32_t ih_i = sp / s.in_w;
    uint32_t iw_i = sp - ih_i * s.in_w;

    const float* gb = g + static_cast<uint64_t>(b) * s.c_out * s.out_h * s.out_w;
    const float* wc = w + static_cast<uint64_t>(c) * s.kh * s.kw; // [c,1,kh,kw] = [c,kh,kw]
    float acc = 0.0f;
    for (uint32_t kh = 0; kh < s.kh; ++kh) {
        int32_t oh_i = static_cast<int32_t>(ih_i) + s.pad_h - static_cast<int32_t>(kh * s.k_dil_h);
        if (oh_i < 0 || oh_i % static_cast<int32_t>(s.stride_h) != 0) continue;
        oh_i /= static_cast<int32_t>(s.stride_h);
        if (oh_i >= static_cast<int32_t>(s.out_h)) continue;
        for (uint32_t kw = 0; kw < s.kw; ++kw) {
            int32_t ow_i = static_cast<int32_t>(iw_i) + s.pad_w - static_cast<int32_t>(kw * s.k_dil_w);
            if (ow_i < 0 || ow_i % static_cast<int32_t>(s.stride_w) != 0) continue;
            ow_i /= static_cast<int32_t>(s.stride_w);
            if (ow_i >= static_cast<int32_t>(s.out_w)) continue;
            uint64_t go = (static_cast<uint64_t>(c) * s.out_h + oh_i) * s.out_w + ow_i;
            acc = fmaf(gb[go], wc[kh * s.kw + kw], acc);
        }
    }
    dx[idx] = acc;
}

// dW[c,1,kh,kw] = Σ_{b,oh,ow} g[b,c,oh,ow]·x[b,c,oh·s−p+kh·d, …]。
// 每线程一个 (c,kh,kw) tap，扫 batch·输出位置（输入越界跳过）。
extern "C" __global__ void conv_dw_dweight_f32(
    const float* __restrict__ x,
    const float* __restrict__ g,
    float* __restrict__ dw,
    uint64_t total, // c·kh·kw
    Conv2DDWBackSpec s
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t kk = s.kh * s.kw;
    uint32_t c = static_cast<uint32_t>(idx / kk);
    uint32_t tap = static_cast<uint32_t>(idx - static_cast<uint64_t>(c) * kk);
    uint32_t kh = tap / s.kw;
    uint32_t kw = tap - kh * s.kw;
    int32_t doh = static_cast<int32_t>(kh * s.k_dil_h) - s.pad_h;
    int32_t dow = static_cast<int32_t>(kw * s.k_dil_w) - s.pad_w;

    const float* xc = x + static_cast<uint64_t>(c) * s.in_h * s.in_w;
    const float* gc = g + static_cast<uint64_t>(c) * s.out_h * s.out_w;
    float acc = 0.0f;
    for (uint32_t bi = 0; bi < s.batch; ++bi) {
        const float* xpb = xc + static_cast<uint64_t>(bi) * s.c_in * s.in_h * s.in_w;
        const float* gpb = gc + static_cast<uint64_t>(bi) * s.c_out * s.out_h * s.out_w;
        for (uint32_t oh_i = 0; oh_i < s.out_h; ++oh_i) {
            int32_t ih_i = static_cast<int32_t>(oh_i) * s.stride_h + doh;
            if (ih_i < 0 || ih_i >= static_cast<int32_t>(s.in_h)) continue;
            const float* xr = xpb + static_cast<uint64_t>(ih_i) * s.in_w;
            const float* gr = gpb + static_cast<uint64_t>(oh_i) * s.out_w;
            for (uint32_t ow_i = 0; ow_i < s.out_w; ++ow_i) {
                int32_t iw_i = static_cast<int32_t>(ow_i) * s.stride_w + dow;
                if (iw_i >= 0 && iw_i < static_cast<int32_t>(s.in_w)) {
                    acc = fmaf(gr[ow_i], xr[iw_i], acc);
                }
            }
        }
    }
    dw[idx] = acc;
}

// DW 前向直连（无激活）：out[b,co,oh,ow] = bias[co]? + conv(x)[…]。
// 与 conv_bn_silu_f32 同卷积核，仅 epilogue 差异（conv+bias 语义，供
// nn.Conv2d groups==cIn 分发；BN+SiLU 链走 conv_bn_silu_f32）。
extern "C" __global__ void conv_dw_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    uint64_t total,
    Conv2DDWBackSpec s
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t ohw = s.out_h * s.out_w;
    uint64_t bcohw = static_cast<uint64_t>(s.c_out) * ohw;
    uint32_t b = static_cast<uint32_t>(idx / bcohw);
    uint64_t rem = idx - static_cast<uint64_t>(b) * bcohw;
    uint32_t co = static_cast<uint32_t>(rem / ohw);
    uint32_t sp = static_cast<uint32_t>(rem - static_cast<uint64_t>(co) * ohw);
    uint32_t oh_i = sp / s.out_w;
    uint32_t ow_i = sp - oh_i * s.out_w;

    int32_t base_ih = static_cast<int32_t>(oh_i * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow_i * s.stride_w) - s.pad_w;
    uint64_t x_plane = static_cast<uint64_t>(s.in_h) * s.in_w;
    const float* xc = x + (static_cast<uint64_t>(b) * s.c_in + co) * x_plane;
    const float* wc = w + static_cast<uint64_t>(co) * s.kh * s.kw;

    float acc = 0.0f;
    for (uint32_t kh = 0; kh < s.kh; ++kh) {
        int32_t ih = base_ih + static_cast<int32_t>(kh * s.k_dil_h);
        if (ih < 0 || ih >= static_cast<int32_t>(s.in_h)) continue;
        const float* xr = xc + static_cast<uint64_t>(ih) * s.in_w;
        const float* wr = wc + static_cast<uint64_t>(kh) * s.kw;
        for (uint32_t kw = 0; kw < s.kw; ++kw) {
            int32_t iw = base_iw + static_cast<int32_t>(kw * s.k_dil_w);
            if (iw >= 0 && iw < static_cast<int32_t>(s.in_w)) {
                acc = fmaf(xr[iw], wr[kw], acc);
            }
        }
    }
    out[idx] = (s.c_out != 0U && bias != nullptr) ? acc + bias[co] : acc;
}
