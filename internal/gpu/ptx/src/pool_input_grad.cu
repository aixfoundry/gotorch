// pool 输入梯度 scatter（gotorch 自有，MIT）：
// max：线程=输出元素，扫描窗口首个最大（first-seen，匹配 torch tie 规则），
//      atomicAdd 到该位置（需要前向输入定位 argmax）。
// avg：均匀散布 g/count 到窗口有效位置（count 含/不含 padding 由调用方传）。
extern "C" __global__ void pool_input_grad_f32(
    const float* __restrict__ g, const float* __restrict__ in, float* __restrict__ dx,
    int B, int C, int OH, int OW, int IH, int IW,
    int KH, int KW, int SH, int SW, int PH, int PW, int ismax, int countIncludePad)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * C * OH * OW;
    if (tid >= total) return;
    int ow = (int)(tid % OW);
    int oh = (int)((tid / OW) % OH);
    int bc = (int)(tid / ((int64_t)OW * OH));
    float gv = g[tid];
    if (ismax) {
        // 扫窗口找首个最大（(kh,kw) 行主序 = 输入平面内 lowest flat index）
        const float* plane = in + (int64_t)bc * IH * IW;
        float best = 0.0f; bool first = true; int bkh = 0, bkw = 0;
        for (int kh = 0; kh < KH; ++kh) {
            int ih = oh * SH - PH + kh;
            if (ih < 0 || ih >= IH) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int iw = ow * SW - PW + kw;
                if (iw < 0 || iw >= IW) continue;
                float v = plane[ih * IW + iw];
                if (first || v > best) { best = v; bkh = kh; bkw = kw; first = false; }
            }
        }
        int ih = oh * SH - PH + bkh;
        int iw = ow * SW - PW + bkw;
        atomicAdd(&dx[(int64_t)bc * IH * IW + ih * IW + iw], gv);
    } else {
        float cnt = (float)(KH * KW);
        if (!countIncludePad) {
            cnt = 0.0f;
            for (int kh = 0; kh < KH; ++kh) {
                int ih = oh * SH - PH + kh;
                if (ih < 0 || ih >= IH) continue;
                for (int kw = 0; kw < KW; ++kw) {
                    int iw = ow * SW - PW + kw;
                    if (iw < 0 || iw >= IW) continue;
                    cnt += 1.0f;
                }
            }
        }
        if (cnt <= 0.0f) return;
        for (int kh = 0; kh < KH; ++kh) {
            int ih = oh * SH - PH + kh;
            if (ih < 0 || ih >= IH) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int iw = ow * SW - PW + kw;
                if (iw < 0 || iw >= IW) continue;
                atomicAdd(&dx[(int64_t)bc * IH * IW + ih * IW + iw], gv / cnt);
            }
        }
    }
}
