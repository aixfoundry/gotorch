// Copyright (c) 2026 gotorch contributors. MIT licensed.
// DFL 两桶 gather 与其梯度散布（自有内核）：DFL 损失 = Σ_bin w[i,bin]·logp[i,bin]
// 的 gather 形式（tl/tr 两桶线性插值）。索引数组驻留（CUDA Graph 训练链
// 专用：UpdateTargets 窗外覆盖，捕获窗内零 H2D）。
//
//   dfl_gather_f32      out[N] = wl[i]·logp[i·R + tl[i]] + wr[i]·logp[i·R + tr[i]]
//   dfl_gather_bwd_f32  dlogp[i·R + b] = (b==tl[i])·wl[i]·g[i] + (b==tr[i])·wr[i]·g[i]
//                       （tr==tl+1 恒不重复，(i,b) 地址唯一——无原子、无竞争、
//                        逐元素确定性，与 CPU 逐 i 累加同值）

extern "C" __global__ void dfl_gather_f32(
    const float* __restrict__ logp, const long long* __restrict__ tl,
    const long long* __restrict__ tr, const float* __restrict__ wl,
    const float* __restrict__ wr, float* __restrict__ out,
    int n, int r_bins)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if ((int)i >= n) return;
    const int64_t base = i * r_bins;
    out[i] = wl[i] * logp[base + tl[i]] + wr[i] * logp[base + tr[i]];
}

extern "C" __global__ void dfl_gather_bwd_f32(
    const float* __restrict__ g, const long long* __restrict__ tl,
    const long long* __restrict__ tr, const float* __restrict__ wl,
    const float* __restrict__ wr, float* __restrict__ dlogp,
    int64_t total, int r_bins)
{
    int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    const int64_t i = j / r_bins;
    const int b = (int)(j % r_bins);
    float v = 0.0f;
    if ((long long)b == tl[i]) v += wl[i] * g[i];
    if ((long long)b == tr[i]) v += wr[i] * g[i];
    dlogp[j] = v;
}
