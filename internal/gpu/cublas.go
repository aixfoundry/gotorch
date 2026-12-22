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
		// gemm 有 legacy/_v2 双符号，绑 _v2（与 libcuda 的 _v2 陷阱同理）。
		purego.RegisterLibFunc(&cbSgemm, lib, "cublasSgemm_v2")
		purego.RegisterLibFunc(&cbDgemm, lib, "cublasDgemm_v2")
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
	return withCtx(func(d *drvAPI) error {
		af, bf := float32(alpha), float32(beta)
		var ap, bp unsafe.Pointer
		if elemSize == 4 {
			ap, bp = unsafe.Pointer(&af), unsafe.Pointer(&bf)
		} else {
			ap, bp = unsafe.Pointer(&alpha), unsafe.Pointer(&beta)
		}
		if st := gemmFn(cublasHdl, opB, opA, n, m, k,
			ap, uint64(b), ldb, uint64(a), lda,
			bp, uint64(c), int32(n)); st != cublasStat {
			return cbStatus("cublasGemm", st)
		}
		if code := d.cuCtxSynchronize(); code != 0 {
			return cudaErr("cuCtxSynchronize", code)
		}
		return nil
	})
}
