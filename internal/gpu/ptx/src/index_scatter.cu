// index_scatter.cu — gotorch 自有内核（MIT）。
// 索引 gather/scatter（f32）：驻留 reorg/space-to-depth 前向与
// unfold/reorg 反向（驻留梯度路径）——单内核 D2D，无宿主 round-trip
// （CUDA Graph 捕获窗内合法）。索引数组驻留（int64）。
//
//   index_gather_f32       out[i] = src[idx[i]]
//   index_scatter_add_f32  dst[idx[i]] += src[i]
//                          （重叠窗口 unfold 反向的重叠累加需原子；
//                            单射索引 reorg 反向原子退化为普通写，
//                            语义仍正确——dst 预先由调用方 Memset 清零）
extern "C" __global__ void index_gather_f32(
    const float* __restrict__ src, float* __restrict__ out,
    const long long* __restrict__ idx, long long total)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = src[idx[i]];
}

extern "C" __global__ void index_scatter_add_f32(
    const float* __restrict__ src, float* __restrict__ dst,
    const long long* __restrict__ idx, long long total)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    atomicAdd(&dst[idx[i]], src[i]);
}
