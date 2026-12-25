package gpu

import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// cuBLAS 绑定（GEMM）。row-major 约定：存储均为 row-major，
// 列主序缓冲恰好是逻辑转置，故 cublas 侧 op 与逻辑 trans 取反，
// leading dim = 逻辑列数（约束 op=N: lda≥m'、op=T: lda≥k' 自动满足）。
//
// 约定公式（C(m,n) = α·opA(A)·opB(B) + β·C，A/B/C 均 row-major）：
//	cublasGemm(opB_cb, opA_cb, n, m, k, α, bBuf, ldb, aBuf, lda, β, cBuf, ldc=n)
//	op_cb = 逻辑 trans ? N : T；lda = ca（A 逻辑列数）、ldb = cb。

const (
	cublasOpN  int32 = 0
	cublasOpT  int32 = 1
	cublasStat int32 = 0
)

var (
	cublasOnce  sync.Once
	cublasLib   uintptr
	cublasErr   error
	cublasHdl   uintptr
	cbSgemm     func(hdl uintptr, ta, tb, m, n, k int32, alpha unsafe.Pointer, a uint64, lda int32, b uint64, ldb int32, beta unsafe.Pointer, c uint64, ldc int32) int32
	cbDgemm     func(hdl uintptr, ta, tb, m, n, k int32, alpha unsafe.Pointer, a uint64, lda int32, b uint64, ldb int32, beta unsafe.Pointer, c uint64, ldc int32) int32
	cbCreate    func(hdl *uintptr) int32
	cbSetStream func(hdl, stream uintptr) int32
	// SetWorkspace_v2 固定 cublas 内部 workspace 到我们预分配的显存块：
	// 捕获窗内 cublas 首次在捕获流上跑 GEMM 会 lazily 分配 workspace
	//（cuMemAlloc 入捕获流即捕获失败），固定后分配只发生在捕获前。
	cbSetWorkspace func(hdl uintptr, ptr uint64, bytes uintptr) int32
	// GemmStridedBatchedEx 单符号（无 _v2 分叉；computeType=COMPUTE_32F
	// 语义下 alpha/beta 传 float*，同 GemmEx）。
	cbGemmStridedBatched func(hdl uintptr, ta, tb, m, n, k int32, alpha unsafe.Pointer,
		a uint64, atype int32, lda int32, strideA int64,
		b uint64, btype int32, ldb int32, strideB int64,
		beta unsafe.Pointer, c uint64, ctype int32, ldc int32, strideC int64,
		batchCount int32, computeType, algo int32) int32
)

func ensureCublas() error {
	cublasOnce.Do(func() {
		lib, err := purego.Dlopen("libcublas.so.12", purego.RTLD_NOW)
		if err != nil {
			if lib, err = purego.Dlopen("libcublas.so.11", purego.RTLD_NOW); err != nil {
				cublasErr = fmt.Errorf("%w: %v", ErrGPUNotAvailable, err)
				return
			}
		}
		cublasLib = lib
		purego.RegisterLibFunc(&cbCreate, lib, "cublasCreate_v2")
		purego.RegisterLibFunc(&cbSetStream, lib, "cublasSetStream_v2")
		purego.RegisterLibFunc(&cbSetWorkspace, lib, "cublasSetWorkspace_v2")
		// gemm 有 legacy/_v2 双符号，绑 _v2（与 libcuda 的 _v2 陷阱同理）。
		purego.RegisterLibFunc(&cbSgemm, lib, "cublasSgemm_v2")
		purego.RegisterLibFunc(&cbDgemm, lib, "cublasDgemm_v2")
		// GemmEx 单符号（无 _v2 分叉，nm 实证）。
		purego.RegisterLibFunc(&cbGemmEx, lib, "cublasGemmEx")
		purego.RegisterLibFunc(&cbGemmStridedBatched, lib, "cublasGemmStridedBatchedEx")
		if err := withCtx(func(a *drvAPI) error {
			if st := cbCreate(&cublasHdl); st != cublasStat {
				return fmt.Errorf("gpu: cublasCreate failed: status %d", st)
			}
			if st := cbSetStream(cublasHdl, 0); st != cublasStat {
				return fmt.Errorf("gpu: cublasSetStream failed: status %d", st)
			}
			return nil
		}); err != nil {
			cublasErr = err
		}
	})
	return cublasErr
}

func cublasOp(trans bool) int32 {
	if trans {
		return cublasOpN
	}
	return cublasOpT
}

func cbStatus(what string, st int32) error {
	return fmt.Errorf("gpu: %s failed: cublas status %d", what, st)
}

// GemmF32 计算 C = α·opA(A)·opB(B) + β·C。
// A/B/C 为 row-major：!transA 时 A 逻辑 (m,k)，transA 时 (k,m)；B/C 同理 (k,n)/(m,n)。
//
// cuBLAS 列主序映射（实证，见下）：C^T(n×m)（存于同一 row-major C 缓冲）
// = M1(n×k)·M2(k×m)，第一矩阵取 b 缓冲、第二取 a 缓冲。
func GemmF32(a, b, c DevicePtr, m, n, k int32, transA, transB bool, alpha, beta float32) error {
	if err := ensureCublas(); err != nil {
		return err
	}
	return gemm(cbSgemm, 4, a, b, c, m, n, k, transA, transB, float64(alpha), float64(beta))
}

// GemmF64 同 GemmF32，f64 域。
func GemmF64(a, b, c DevicePtr, m, n, k int32, transA, transB bool, alpha, beta float64) error {
	if err := ensureCublas(); err != nil {
		return err
	}
	return gemm(cbDgemm, 8, a, b, c, m, n, k, transA, transB, alpha, beta)
}

func gemm(gemmFn func(hdl uintptr, ta, tb, m, n, k int32, alpha unsafe.Pointer, a uint64, lda int32, b uint64, ldb int32, beta unsafe.Pointer, c uint64, ldc int32) int32,
	elemSize int, a, b, c DevicePtr, m, n, k int32, transA, transB bool, alpha, beta float64) error {
	// 实证约束（RTX 3090，cublas status 7/0 对拍）：
	// base=!trans 时 op=N、ld=行长；trans 时 op=T、ld=内维 k。
	// 仅 transA && m<k 无解（packed row-major A^T 不满足 op=T 的 ld≥k），
	// 此时物理转置为 (m,k) 后按非转置走。
	opA := cublasOpN
	lda := int32(k)
	if transA {
		opA = cublasOpT
		lda = int32(m)
		if m < k {
			tmp, err := Alloc(uint64(m) * uint64(k) * uint64(elemSize))
			if err != nil {
				return err
			}
			defer Free(tmp)
			if err := Transpose2D(tmp, a, 1, uint64(k), uint64(m), elemSize); err != nil {
				return err
			}
			a, transA, opA, lda = tmp, false, cublasOpN, int32(k)
		}
	}
	opB := cublasOpN
	ldb := int32(n)
	if transB {
		opB = cublasOpT
		ldb = int32(k)
	}
	return withCtx(func(_ *drvAPI) error {
		af, bf := float32(alpha), float32(beta)
		var ap, bp unsafe.Pointer
		if elemSize == 4 {
			ap, bp = unsafe.Pointer(&af), unsafe.Pointer(&bf)
		} else {
			ap, bp = unsafe.Pointer(&alpha), unsafe.Pointer(&beta)
		}
		// handle 绑 stream 0：与内核/H2D/D2H 同流按序，同步点在数据搬运。
		if st := gemmFn(cublasHdl, opB, opA, n, m, k,
			ap, uint64(b), ldb, uint64(a), lda,
			bp, uint64(c), int32(n)); st != cublasStat {
			return cbStatus("cublasGemm", st)
		}
		if launchSyncOn {
			return Sync()
		}
		return nil
	})
}

// cuBLAS GemmEx 相关枚举（cudaDataType / cublasComputeType_t / cublasGemmAlgo_t）。
const (
	cudaR16F    int32 = 2  // CUDA_R_16F
	cudaR16BF   int32 = 14 // CUDA_R_16BF
	compute32F  int32 = 68 // CUBLAS_COMPUTE_32F（f32 累加，alpha/beta 为 float）
	gemmDefAlgo int32 = -1 // CUBLAS_GEMM_DEFAULT
)

var cbGemmEx func(hdl uintptr, ta, tb, m, n, k int32, alpha unsafe.Pointer,
	a uint64, atype, lda int32, b uint64, btype, ldb int32, beta unsafe.Pointer,
	c uint64, ctype, ldc int32, computeType, algo int32) int32

// halfGemm 计算 C = A(m,k)·B(k,n)（row-major，f16/bf16 存储、f32 累加）。
// 行列映射与 gemm() 同一套实证公式；GemmEx 无 legacy/_v2 双符号（nm 实证），
// alpha/beta 按 computeType=COMPUTE_32F 语义传 float*。
func halfGemm(a, b, c DevicePtr, m, n, k int32, transA, transB bool, dtype int32) error {
	if err := ensureCublas(); err != nil {
		return err
	}
	opA := cublasOpN
	lda := int32(k)
	if transA {
		opA = cublasOpT
		lda = int32(m)
		if m < k { // 与 gemm() 同一无解兜底：物理转置后按非转置走
			tmp, err := Alloc(uint64(m) * uint64(k) * 2)
			if err != nil {
				return err
			}
			defer Free(tmp)
			if err := Transpose2D(tmp, a, 1, uint64(k), uint64(m), 2); err != nil {
				return err
			}
			a, opA, lda = tmp, cublasOpN, int32(k)
		}
	}
	opB := cublasOpN
	ldb := int32(n)
	if transB {
		opB = cublasOpT
		ldb = int32(k)
	}
	return withCtx(func(_ *drvAPI) error {
		alpha, beta := float32(1), float32(0)
		if st := cbGemmEx(cublasHdl, opB, opA, n, m, k,
			unsafe.Pointer(&alpha), uint64(b), dtype, ldb,
			uint64(a), dtype, lda,
			unsafe.Pointer(&beta), uint64(c), dtype, int32(n),
			compute32F, gemmDefAlgo); st != cublasStat {
			return cbStatus("cublasGemmEx", st)
		}
		return nil
	})
}

// GemmF16 计算 C(m,n) = A·B（row-major，半精度存储、f32 累加）。
func GemmF16(a, b, c DevicePtr, m, n, k int32, transA, transB bool) error {
	return halfGemm(a, b, c, m, n, k, transA, transB, cudaR16F)
}

// GemmBF16 同 GemmF16，bfloat16 存储。
func GemmBF16(a, b, c DevicePtr, m, n, k int32, transA, transB bool) error {
	return halfGemm(a, b, c, m, n, k, transA, transB, cudaR16BF)
}

// cudaR32F CUDA_R_32F。
const cudaR32F int32 = 0

// GemmStridedBatchedF32 批量 GEMM：C_i = A_i·B_i，batch 个 (m,k)·(k,n)
// row-major 矩阵，批间元素步长 strideA/B/C。单次 launch（消 launch×batch）。
// op 映射与 gemm() 同一套实证公式（第一矩阵取 b 缓冲）。
func GemmStridedBatchedF32(a, b, c DevicePtr, m, n, k int32, transA, transB bool,
	strideA, strideB, strideC int64, batch int32) error {
	if err := ensureCublas(); err != nil {
		return err
	}
	// trans 映射与 gemm() 相同：物理转置布局在 row-major 下 op 取反。
	opA := cublasOpN
	lda := int32(k)
	if transA {
		opA = cublasOpT
		lda = int32(m)
	}
	opB := cublasOpN
	ldb := int32(n)
	if transB {
		opB = cublasOpT
		ldb = int32(k)
	}
	return withCtx(func(_ *drvAPI) error {
		alpha, beta := float32(1), float32(0)
		if st := cbGemmStridedBatched(cublasHdl, opB, opA, n, m, k,
			unsafe.Pointer(&alpha), uint64(b), cudaR32F, ldb, strideB,
			uint64(a), cudaR32F, lda, strideA,
			unsafe.Pointer(&beta), uint64(c), cudaR32F, int32(n), strideC,
			batch, compute32F, gemmDefAlgo); st != cublasStat {
			return cbStatus("cublasGemmStridedBatchedEx", st)
		}
		if launchSyncOn {
			return Sync()
		}
		return nil
	})
}

// cublas 固定 workspace：64 MiB 覆盖 sm75–sm90 全部默认档（默认约
// 4–32 MiB 视架构），进程生命周期持有——cublasSetWorkspace 之后 cublas
// 不再自行 Alloc/Free workspace（捕获窗内致命）。对逐算子路径无害
// （等价换一块预分配 scratch），只做一次。
const cublasWSBytes = 64 << 20

var (
	cublasWSOnce sync.Once
	cublasWSErr  error
)

func cublasUseFixedWorkspace() error {
	cublasWSOnce.Do(func() {
		if err := ensureCublas(); err != nil {
			cublasWSErr = err
			return
		}
		p, err := Alloc(cublasWSBytes)
		if err != nil {
			cublasWSErr = err
			return
		}
		cublasWSErr = withCtx(func(_ *drvAPI) error {
			if st := cbSetWorkspace(cublasHdl, uint64(p), cublasWSBytes); st != cublasStat {
				return cbStatus("cublasSetWorkspace", st)
			}
			return nil
		})
	})
	return cublasWSErr
}

// cublasBindStream 把全局 cublas handle 绑到指定流（捕获会话：暖机/
// 录制/回放均用 capture stream，结束还原 stream 0）。
func cublasBindStream(stream uintptr) error {
	if err := ensureCublas(); err != nil {
		return err
	}
	return withCtx(func(_ *drvAPI) error {
		if st := cbSetStream(cublasHdl, stream); st != cublasStat {
			return cbStatus("cublasSetStream", st)
		}
		return nil
	})
}
