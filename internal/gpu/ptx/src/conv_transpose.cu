// conv_transpose2d gather 内核（gotorch 自有，MIT）：
//
// ConvTranspose2d 前向 = 标准 conv 的 x 梯度语义。参照 torch
// slow_conv_transpose2d（NaiveConvolutionTranspose2d.cpp：GEMM + col2im，
// col2im_kernel 即「每输出元素 gather 其全部来源 tap、无 atomic」形态）：
//
//	out[b,oc,y,x] = bias[oc] + Σ_{ic,kh,kw} x[b,ic,i,j]·W[ic,oc,kh,kw]
//	  y = i·SH − PH + kh·DH ⟹ i = (y + PH − kh·DH) / SH（整除时有效）
//
// 注意方向性：给定输出 y，源位置 i 是 (y+p−kh·d)/s 的整除解（scatter 语义
// 的逆），不是 y·s−p+kh（那是 im2col 方向）——初版内核曾用错方向，被 CPU
// 对拍抓出。线程 = out 元素（B·OC·OH·OW），每线程独立求和：确定性、无 atomic。
// torch 的 col2im 布局 col[oc·kk, ihw] 与本公式一一对应（tap→(kh,kw)，
// 列位→(i,j)），索引映射经 CPU 对拍逐元素验证。
extern "C" __global__ void conv_transpose_fwd_f32(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ out,
    int B, int IC, int OC, int IH, int IW, int OH, int OW,
    int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW,
    int HASBIAS)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * OC * OH * OW;
    if (tid >= total) return;
    int xw = (int)(tid % OW);
    int y  = (int)((tid / OW) % OH);
    int oc = (int)((tid / ((int64_t)OW * OH)) % OC);
    int b  = (int)(tid / ((int64_t)OW * OH * OC));
    float acc = 0.0f;
    for (int ic = 0; ic < IC; ++ic) {
        for (int kh = 0; kh < KH; ++kh) {
            int remH = y + PH - kh * DH;
            if (remH < 0 || remH % SH != 0) continue;
            int i = remH / SH;
            if (i >= IH) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int remW = xw + PW - kw * DW;
                if (remW < 0 || remW % SW != 0) continue;
                int j = remW / SW;
                if (j >= IW) continue;
                acc += x[(((int64_t)b * IC + ic) * IH + i) * IW + j] *
                       w[(((int64_t)ic * OC + oc) * KH + kh) * KW + kw];
            }
        }
    }
    if (HASBIAS) acc += bias[oc];
    out[tid] = acc;
}

// dx gather：dx[b,ic,i,j] = Σ_{oc,kh,kw} g[b,oc,y,x]·W[ic,oc,kh,kw]，
// y = i·SH − PH + kh·DH ∈ [0,OH)——transposed conv 的输入梯度
// （＝标准 conv dgrad 的 gather 形态，W 直接吃 torch [ic,oc,kh,kw] 布局，
// 免去 Wᵀ 重排与 atomicAdd scatter；ConvInputGradF32 为其 scatter 版）。
// 此处 y 由线程坐标 i 正向推出（与 fwd 的逆向解除方向相反），
// 线程 = dx 元素，确定性、无 atomic。
extern "C" __global__ void conv_transpose_dx_f32(
    const float* __restrict__ g, const float* __restrict__ w,
    float* __restrict__ dx,
    int B, int IC, int OC, int IH, int IW, int OH, int OW,
    int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * IC * IH * IW;
    if (tid >= total) return;
    int j = (int)(tid % IW);
    int i = (int)((tid / IW) % IH);
    int ic = (int)((tid / ((int64_t)IW * IH)) % IC);
    int b  = (int)(tid / ((int64_t)IW * IH * IC));
    float acc = 0.0f;
    for (int oc = 0; oc < OC; ++oc) {
        for (int kh = 0; kh < KH; ++kh) {
            int y = i * SH - PH + kh * DH;
            if (y < 0 || y >= OH) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int xo = j * SW - PW + kw * DW;
                if (xo < 0 || xo >= OW) continue;
                acc += g[(((int64_t)b * OC + oc) * OH + y) * OW + xo] *
                       w[(((int64_t)ic * OC + oc) * KH + kh) * KW + kw];
            }
        }
    }
    dx[tid] = acc;
}
