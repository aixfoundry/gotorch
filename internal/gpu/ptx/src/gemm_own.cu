// gemm_own.cu — gotorch 自有内核（MIT）。
// f32 GEMM（row-major 逻辑域）：C(m,n) = α·opA(A)·opB(B) + β·C。
// 朴素单线程单输出版本（正确性基线；性能版 tiling 同文件演进）。
//
//   gemm_own_f32        每线程一个输出元素，k 循环内按逻辑 op 索引
//                       （lda/ldb 为物理行长，与 gemm() 归一化一致）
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
