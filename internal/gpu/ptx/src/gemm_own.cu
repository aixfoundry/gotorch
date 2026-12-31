// gemm_own.cu — gotorch 自有内核（MIT）。
// f32 GEMM（row-major 逻辑域）：C(m,n) = α·opA(A)·opB(B) + β·C。
//
//   gemm_own_f32        朴素版：每线程一个输出元素，k 循环内按逻辑 op
//                       索引（lda/ldb 为物理行长，与 gemm() 归一化一致）。
//                       通用兜底（任意形状，小形状低开销）。
//   gemm_own_t64_f32    64×64 block tiling 版：block 搬 A/B 的 64×64 tile
//                       进 shared memory，每线程 4×4 寄存器分片累加，
//                       k 循环外提。边界 tile 按零填充（C 只写回 m×n 内）。
//                       通用启发式：m≥64 且 n≥64 时分派（tiling 收益来自
//                       每元素 A/B 数据复用 64 倍；小形状朴素版 launch
//                       开销更低）。
//
// ABI 约定（cuLaunchKernel kernelParams 逐参拷贝）：标量一律 int（4B，
// 与 Go int32 同宽）——C 内核签名禁用 bool/char（1B，Go 无 1B 数值类型
// 同宽对应，8B bool 传参会错位后续全部标量参数，实测 ILLEGAL_ADDRESS）。
extern "C" __global__ void gemm_own_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k,
    int transA, int transB,
    float alpha, float beta,
    int lda, int ldb)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)m * n;
    if (i >= total) return;
    int r = (int)(i / n);
    int col = (int)(i % n);
    const bool tA = transA != 0, tB = transB != 0;
    float acc = 0.f;
    for (int t = 0; t < k; ++t) {
        float av = tA ? a[(long long)t * lda + r] : a[(long long)r * lda + t];
        float bv = tB ? b[(long long)col * ldb + t] : b[(long long)t * ldb + col];
        acc += av * bv;
    }
    c[i] = alpha * acc + beta * c[i];
}

#define GEMM_TILE 64
#define GEMM_REG 4  // 每线程寄存器分片边长（16 线程/维 → 64×64/block）

// tiling 版逻辑域索引 helper：op 物理寻址与朴素版一致。
__device__ __forceinline__ float gemmAt(
    const float* __restrict__ p, int r, int t, int ld, bool trans)
{
    return trans ? p[(long long)t * ld + r] : p[(long long)r * ld + t];
}

extern "C" __global__ void gemm_own_t64_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k,
    int transA, int transB,
    float alpha, float beta,
    int lda, int ldb)
{
    __shared__ float sa[GEMM_TILE][GEMM_TILE];
    __shared__ float sb[GEMM_TILE][GEMM_TILE];

    int row0 = blockIdx.y * GEMM_TILE;
    int col0 = blockIdx.x * GEMM_TILE;
    int tx = threadIdx.x, ty = threadIdx.y;  // 16×16
    const bool tA = transA != 0, tB = transB != 0;

    float acc[GEMM_REG][GEMM_REG] = {};

    for (int t0 = 0; t0 < k; t0 += GEMM_TILE) {
        // 协作搬运 tile：256 线程搬 64×64=4096 元素（每线程 16 个）
        for (int idx = ty * 16 + tx; idx < GEMM_TILE * GEMM_TILE; idx += 256) {
            int tr = idx / GEMM_TILE, tc = idx % GEMM_TILE;
            int gr = row0 + tr, gc = t0 + tc;
            sa[tr][tc] = (gr < m && gc < k)
                ? gemmAt(a, gr, gc, lda, tA) : 0.f;
            gr = t0 + tr;
            gc = col0 + tc;
            sb[tr][tc] = (gr < k && gc < n)
                ? gemmAt(b, gr, gc, ldb, tB) : 0.f;
        }
        __syncthreads();
        for (int t = 0; t < GEMM_TILE; ++t) {
            float av[GEMM_REG], bv[GEMM_REG];
            for (int p = 0; p < GEMM_REG; ++p) {
                av[p] = sa[ty * GEMM_REG + p][t];
                bv[p] = sb[t][tx * GEMM_REG + p];
            }
            for (int p = 0; p < GEMM_REG; ++p)
                for (int q = 0; q < GEMM_REG; ++q)
                    acc[p][q] += av[p] * bv[q];
        }
        __syncthreads();
    }
    for (int p = 0; p < GEMM_REG; ++p) {
        int gr = row0 + ty * GEMM_REG + p;
        if (gr >= m) continue;
        for (int q = 0; q < GEMM_REG; ++q) {
            int gc = col0 + tx * GEMM_REG + q;
            if (gc < n) {
                long long i = (long long)gr * n + gc;
                c[i] = alpha * acc[p][q] + beta * c[i];
            }
        }
    }
}
