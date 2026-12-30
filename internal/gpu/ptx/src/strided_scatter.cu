// strided_scatter.cu — gotorch 自有内核（MIT）。
// 通用 contiguous → strided f32 散布：dst[offset + Σ idx_d·stride_d] = src[i]。
// strided_gather 的镜像（写入方向）：驻留 Cat 段写入、驻留 strided 目标
// 区间物化，全部单内核 D2D，无宿主 round-trip（CUDA Graph 捕获窗内合法）。
// rank ≤ 8；sizes/strides 按值传参（64B×2，与 strided_gather 同模式）。
extern "C" __global__ void strided_scatter_f32(
    const float* __restrict__ src, float* __restrict__ dst,
    long long offset, int rank, long long total,
    long long sizes0, long long sizes1, long long sizes2, long long sizes3,
    long long sizes4, long long sizes5, long long sizes6, long long sizes7,
    long long strides0, long long strides1, long long strides2, long long strides3,
    long long strides4, long long strides5, long long strides6, long long strides7)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    long long s[8] = {sizes0, sizes1, sizes2, sizes3, sizes4, sizes5, sizes6, sizes7};
    long long st[8] = {strides0, strides1, strides2, strides3,
                       strides4, strides5, strides6, strides7};
    long long lin = i, didx = offset;
    for (int d = rank - 1; d >= 0; --d) {
        long long idx = lin % s[d];
        lin /= s[d];
        didx += idx * st[d];
    }
    dst[didx] = src[i];
}
