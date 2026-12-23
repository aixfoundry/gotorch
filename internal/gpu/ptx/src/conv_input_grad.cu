// conv 输入梯度 scatter 内核（gotorch 自有，MIT）：
// dx(b,c,ih,iw) += g(b,co,oh,ow) · W(co,c,kh,kw)，线程=g 元素，atomicAdd。
// 补 compute-cuda col2im_2d_nchw（transposed-conv 专用，stride 语义不符）的缺口。
extern "C" __global__ void conv_input_grad_f32(
    const float* __restrict__ g, const float* __restrict__ w, float* __restrict__ dx,
    int B, int CO, int C, int OH, int OW, int IH, int IW, int KH, int KW, int SH, int SW, int PH, int PW,
    int KDH, int KDW, int COFF)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * CO * OH * OW;
    if (tid >= total) return;
    int ow = (int)(tid % OW);
    int oh = (int)((tid / OW) % OH);
    int co = (int)((tid / ((int64_t)OW * OH)) % CO);
    int b  = (int)(tid / ((int64_t)OW * OH * CO));
    const float gv = g[tid];
    for (int c = 0; c < C; ++c) {
        for (int kh = 0; kh < KH; ++kh) {
            int ih = oh * SH - PH + kh * KDH;
            if (ih < 0 || ih >= IH) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int iw = ow * SW - PW + kw * KDW;
                if (iw < 0 || iw >= IW) continue;
                const float wv = w[((co * C + c) * KH + kh) * KW + kw];
                atomicAdd(&dx[(((int64_t)b * C + COFF + c) * IH + ih) * IW + iw], gv * wv);
            }
        }
    }
}

// 分组 gather：x(B,C,IH,IW) 通道段 [coff, coff+IC) → 连续 (B,IC,IH,IW)。
extern "C" __global__ void conv_group_gather_f32(
    const float* __restrict__ x, float* __restrict__ out,
    int B, int C, int IC, int IH, int IW, int COFF)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * IC * IH * IW;
    if (tid >= total) return;
    int iw = (int)(tid % IW);
    int ih = (int)((tid / IW) % IH);
    int ic = (int)((tid / ((int64_t)IW * IH)) % IC);
    int b  = (int)(tid / ((int64_t)IW * IH * IC));
    out[tid] = x[(((int64_t)b * C + COFF + ic) * IH + ih) * IW + iw];
}

// 分组 scatter：dx 梯度写入通道段 [coff, coff+C)（atomicAdd 累加）。
extern "C" __global__ void conv_group_scatter_f32(
    const float* __restrict__ src, float* __restrict__ dx,
    int B, int CFULL, int C, int IH, int IW, int COFF)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * C * IH * IW;
    if (tid >= total) return;
    int iw = (int)(tid % IW);
    int ih = (int)((tid / IW) % IH);
    int c  = (int)((tid / ((int64_t)IW * IH)) % C);
    int b  = (int)(tid / ((int64_t)IW * IH * C));
    int64_t dst = (((int64_t)b * CFULL + COFF + c) * IH + ih) * IW + iw;
    float v = src[tid];
    if (v != 0.0f) atomicAdd(&dx[dst], v);
    else dx[dst] += 0.0f; // 保持已清零语义
}

// col→dx 散布（标准 conv 输入梯度，含 stride/pad；dcol 布局 (B,K,ohw)，
// K=c·kh·kw；线程=dcol 元素，atomicAdd 累加；COFF 为 dx 通道段偏移，
// BOFF 为 dx 批次偏移；CFULL 为 dx 全通道数——批次步长必须用全通道）。
extern "C" __global__ void conv_col_scatter_f32(
    const float* __restrict__ dcol, float* __restrict__ dx,
    int B, int CFULL, int C, int OH, int OW, int IH, int IW,
    int KH, int KW, int SH, int SW, int PH, int PW, int COFF, int BOFF)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * C * KH * KW * OH * OW;
    if (tid >= total) return;
    int ow = (int)(tid % OW);
    int oh = (int)((tid / OW) % OH);
    int bkc = (int)(tid / ((int64_t)OH * OW));
    int ksp = bkc % (KH * KW);
    int b  = (int)(tid / ((int64_t)OH * OW * KH * KW * C));
    int c  = (int)((tid / ((int64_t)OH * OW * KH * KW)) % C);
    int kh = ksp / KW;
    int kw = ksp - kh * KW;
    int ih = oh * SH - PH + kh;
    int iw = ow * SW - PW + kw;
    if (ih < 0 || ih >= IH || iw < 0 || iw >= IW) return;
    int64_t dst = (((int64_t)(b + BOFF) * CFULL + COFF + c) * IH + ih) * IW + iw;
    atomicAdd(&dx[dst], dcol[tid]);
}
