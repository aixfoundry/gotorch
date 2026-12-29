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

// 确定性 scatter-add：宿主侧按目标行 CSR 分组（packed = [rows | offs(R+1)
// | list(num)]），每 block 负责一个出现行，行内按源索引升序串行累加——
// 与 CPU 逐 i 累加同序（可位级一致），跨 run 稳定。atomicAdd 变体的求和
// 序随块调度漂移（fp32 不可结合），训练 loss 逐 run 涨落；per-row 全表
// 扫描变体 O(vocab·num) 在大张量上不可行。out 须预清零（未出现行保 0）。
extern "C" __global__ void scatter_rows_det_f32(
    const float* __restrict__ g, const int* __restrict__ packed,
    float* __restrict__ out, int rows, int dim)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int* offs = packed + rows;
    const int* list = offs + rows + 1;
    const int beg = offs[r], end = offs[r + 1];
    const int64_t dst = (int64_t)packed[r] * dim;
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        float acc = out[dst + col];
        for (int j = beg; j < end; ++j) {
            acc += g[(int64_t)list[j] * dim + col];
        }
        out[dst + col] = acc;
    }
}
