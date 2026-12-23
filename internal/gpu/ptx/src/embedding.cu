// Copyright (c) 2026 gotorch contributors. MIT licensed.
// Embedding gather/scatter（自有内核）：weight(V,D) 行聚集与梯度散布。
// indices 为 int64；out (num, D)；dw 须预清零（atomicAdd 累加）。

extern "C" __global__ void embedding_gather_f32(
    const float* __restrict__ w, const long long* __restrict__ idx,
    float* __restrict__ out, int num, int dim)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)num * dim;
    if (tid >= total) return;
    int row = (int)(tid / dim);
    int col = (int)(tid % dim);
    out[tid] = w[(int64_t)idx[row] * dim + col];
}

extern "C" __global__ void embedding_scatter_f32(
    const float* __restrict__ g, const long long* __restrict__ idx,
    float* __restrict__ dw, int num, int dim)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)num * dim;
    if (tid >= total) return;
    int row = (int)(tid / dim);
    int col = (int)(tid % dim);
    atomicAdd(&dw[(int64_t)idx[row] * dim + col], g[tid]);
}
