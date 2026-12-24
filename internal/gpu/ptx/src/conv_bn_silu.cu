// Copyright 2026 The gotorch Authors. MIT License.
//
// Fused Conv2D + BatchNorm(scale/shift) + SiLU inference kernel (own kernel,
// NOT a compute-cuda snapshot fork): one thread per output element computes
// the c·k² MAC direct convolution, applies per-output-channel BN as
// scale[co]·acc + shift[co] (γ/β/running-mean/var and conv bias pre-folded
// by the caller), then the SiLU tail. NCHW f32, arbitrary groups (groups=1
// standard, groups=cIn depthwise — the weight index formula covers both),
// stride/pad/dilation arbitrary.
//
// Compiled to compute_75 PTX (gen_conv_fused.ptx) for driver-JIT forward
// compatibility.

#include <cstdint>

struct Conv2DFusedSpec {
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
    uint32_t groups;
};

extern "C" __global__ void conv2d_bn_silu_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    float* __restrict__ out,
    uint64_t total,
    Conv2DFusedSpec s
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

    uint32_t icg = s.c_in / s.groups;          // 组内输入通道
    uint32_t ocg = s.c_out / s.groups;         // 组内输出通道
    uint32_t grp = co / ocg;
    int32_t base_ih = static_cast<int32_t>(oh_i * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow_i * s.stride_w) - s.pad_w;
    uint32_t kk = s.kh * s.kw;
    uint64_t x_plane = static_cast<uint64_t>(s.in_h) * s.in_w;
    const float* xb = x + static_cast<uint64_t>(b) * s.c_in * x_plane;
    const float* wb = w + static_cast<uint64_t>(co) * icg * kk;

    float acc = 0.0f;
    for (uint32_t il = 0; il < icg; ++il) {
        const float* xc = xb + static_cast<uint64_t>(grp * icg + il) * x_plane;
        const float* wc = wb + static_cast<uint64_t>(il) * kk;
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
    }
    float v = fmaf(acc, scale[co], shift[co]);
    out[idx] = v / (1.0f + expf(-v));
}
