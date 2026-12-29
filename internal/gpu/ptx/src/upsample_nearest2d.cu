// upsample_nearest2d.cu — gotorch 自有内核（MIT）。
// nearest 2D 上采样前向（无 align/半像素偏移，torch upsample_nearest2d
// 语义）：src = floor(dst·in/out)，整数运算与宿主 nearestMaps 逐位一致。
// 替代驻留路径的 D2H→宿主→H2D round-trip（消 PCIe 往返 + 捕获窗合法）。
extern "C" __global__ void upsample_nearest2d_f32(
    const float* __restrict__ x, float* __restrict__ out,
    int n, int c, int ih, int iw, int oh, int ow)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n * c * oh * ow;
    if (i >= total) return;
    int owi = (int)(i % ow);
    long long tmp = i / ow;
    int ohi = (int)(tmp % oh);
    tmp /= oh;
    int ci = (int)(tmp % c);
    int ni = (int)(tmp / c);
    int sy = (int)((long long)ohi * ih / oh);
    int sx = (int)((long long)owi * iw / ow);
    out[i] = x[((long long)ni * c + ci) * ih * iw + (long long)sy * iw + sx];
}

// 反向（gather 形，确定性无 atomic）：每源元素累加映射到它的输出梯度
// （贡献 outy ∈ [ceil(sy·oh/ih), ceil((sy+1)·oh/ih))，与宿主
// nearestMaps floor(oy·in/out) 互逆；ky/kx 升序求和 = 宿主按 out 升序
// scatter-add 的同序，可位级一致）。dx 全量覆写无须预清零。
extern "C" __global__ void upsample_nearest2d_backward_f32(
    const float* __restrict__ g, float* __restrict__ dx,
    int n, int c, int ih, int iw, int oh, int ow)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n * c * ih * iw;
    if (i >= total) return;
    int sx = (int)(i % iw);
    long long tmp = i / iw;
    int sy = (int)(tmp % ih);
    tmp /= ih;
    int nc = (int)tmp;
    int y0 = (int)(((long long)sy * oh + ih - 1) / ih);
    int y1 = (int)(((long long)(sy + 1) * oh + ih - 1) / ih);
    int x0 = (int)(((long long)sx * ow + iw - 1) / iw);
    int x1 = (int)(((long long)(sx + 1) * ow + iw - 1) / iw);
    float acc = 0.0f;
    for (int oy = y0; oy < y1; ++oy) {
        for (int ox = x0; ox < x1; ++ox) {
            acc += g[((long long)nc * oh + oy) * ow + ox];
        }
    }
    dx[i] = acc;
}
