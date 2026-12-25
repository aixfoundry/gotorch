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
