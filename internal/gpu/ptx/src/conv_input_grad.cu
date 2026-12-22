// conv 输入梯度 scatter 内核（gotorch 自有，MIT）：
// dx(b,c,ih,iw) += g(b,co,oh,ow) · W(co,c,kh,kw)，线程=g 元素，atomicAdd。
// 补 compute-cuda col2im_2d_nchw（transposed-conv 专用，stride 语义不符）的缺口。
extern "C" __global__ void conv_input_grad_f32(
    const float* __restrict__ g, const float* __restrict__ w, float* __restrict__ dx,
    int B, int CO, int C, int OH, int OW, int IH, int IW, int KH, int KW, int SH, int SW, int PH, int PW,
    int KDH, int KDW)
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
                atomicAdd(&dx[(((int64_t)b * C + c) * IH + ih) * IW + iw], gv * wv);
            }
        }
    }
}
