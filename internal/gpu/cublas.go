package gpu

import (
	"fmt"
	"os"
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
	gemmShapeNote(m, n, k, transA, transB)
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
	// cublasLt 优先（capture-safe：窗内无内核搜索/内部分配）；窗内计划
	// 未命中或 Lt 不可用回落 legacy Sgemm（预热后其窗内失败为显式
	// status 13 而非挂死）。仅 f32 走 Lt（f64 形状计划用 f64 域，暂回落）。
	if elemSize == 4 {
		// 非法形状族白名单（或 SetOwnGemmAllForTest 全量模式）→ 自有内核；
		// 自有内核 launch 失败回落 cublas（显式报错，不静默错值）。
		if ownGemm(a, b, c, m, n, k, transA, transB, lda, ldb, alpha, beta) {
			return nil
		}
		if cublasLtOn {
			ok, err := ltMatmul(ltPlanKey{m, n, k, opA, opB, lda, ldb}, a, b, c, alpha, beta)
			if ok {
				return err
			}
			// Lt 无解（启发式无 plan，负缓存）→ 自有内核兜底：捕获窗
			// 内 legacy Sgemm 对部分形状 EXECUTION_FAILED（内核选择与
			// 捕获流交互，GraphCaptureParity Linear (2,6,512,tB) 实证），
			// 自有 PTX launch 无 cublas 内部行为——窗内唯一可靠后备。
			if ownGemmRun(a, b, c, m, n, k, transA, transB, lda, ldb, alpha, beta) {
				return nil
			}
		}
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
		if launchSyncOn() {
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
		if launchSyncOn() {
			return Sync()
		}
		return nil
	})
}

// cublas 固定 workspace：64 MiB 覆盖 sm75–sm90 全部默认档（默认约
// 4–32 MiB 视架构），进程生命周期持有——cublasSetWorkspace 之后 cublas
// 之后 cublas 不自行 Alloc/Free workspace（捕获窗内致命）。对逐算子路径无害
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

// ---- cublasLt 路径（CUDA Graph capture-safe GEMM）----
//
// 3090/驱动 580.178：legacy cublasSgemm 的部分形状分支在流捕获窗内
// 首调驱动级挂死；窗前形状预热把挂死转为 status 13（EXECUTION_FAILED）
// ——该形状内核在捕获语义下根本跑不通。torch 的 CUDA Graph 路径用的是
// cublasLt：algo 由启发式在窗外选好（显式 workspace 预分配），窗内调用
// 不触发内部分配/内核搜索——这是文档明示的 capture-safe 路径。
//
// 布局映射与 legacy gemm() 同一套实证公式（列主序镜像 row-major）：
//	desc TRANSA=opB、TRANSB=opA；A'=b 缓冲 (n,k) ld=ldb、B'=a 缓冲 (k,m)
//	ld=lda、C'/D'=c 缓冲 (n,m) ld=n；COMPUTE_32F、alpha/beta 宿主指针。
//
// 计划缓存：每形状（归一化 op/ld 后）一次 AlgoGetHeuristic——只允许发生在
// 捕获窗外的首次调用（capture 准备遍保证测量遍先于捕获遍走同一算子序
// 列）；窗内未命中回落 legacy Sgemm（预热后为显式 status 13 错误而非挂
// 死，红线：不静默错值）。

const (
	ltMaxWS                 = 64 << 20 // 启发式 workspace 上限（与 legacy 固定 workspace 同档）
	ltPrefMaxWorkspaceBytes = 1        // CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
	ltDescTransA            = 3        // CUBLASLT_MATMUL_DESC_TRANSA
	ltDescTransB            = 4        // CUBLASLT_MATMUL_DESC_TRANSB
)

var (
	cublasLtOnce         sync.Once
	cublasLtErr          error
	cublasLtHdl          uintptr
	ltWS                 uintptr // 进程生命周期 workspace（图节点引用，不释放）
	ltWSBytes            uintptr
	cbLtCreate           func(hdl *uintptr) int32
	cbLtDescCreate       func(desc *uintptr, computeType, scaleType int32) int32
	cbLtDescSetAttr      func(desc uintptr, attr uint32, buf unsafe.Pointer, size uint64) int32
	cbLtLayoutCreate     func(layout *uintptr, dtype int32, rows, cols uint64, ld int64) int32
	cbLtPrefCreate       func(pref *uintptr) int32
	cbLtPrefSetAttr      func(pref uintptr, attr uint32, buf unsafe.Pointer, size uint64) int32
	cbLtAlgoGetHeuristic func(hdl, opDesc, adesc, bdesc, cdesc, ddesc, pref uintptr,
		count int32, results unsafe.Pointer, returned *int32) int32
	cbLtMatmul func(hdl, computeDesc uintptr, alpha unsafe.Pointer,
		a uint64, adesc uintptr, b uint64, bdesc uintptr, beta unsafe.Pointer,
		c uint64, cdesc uintptr, d uint64, ddesc uintptr,
		algo unsafe.Pointer, workspace uintptr, workspaceSize uintptr,
		stream uintptr) int32
)

// cublasLtMatmulHeuristicResult 镜像头文件结构（algo data[8] uint64 + ws）。
// 镜像 cublasLtMatmulHeuristicResult_t（cublasLt.h）：algo(64B) +
// workspaceSize(size_t) + state(int) + wavesCount(float) + reserved(4×u64)。
type cublasLtMatmulHeuristicResult struct {
	algo     [8]uint64
	wsSize   uint64
	state    int32
	waves    float32
	reserved [4]uint64
}

func ensureCublasLt() error {
	cublasLtOnce.Do(func() {
		lib, err := purego.Dlopen("libcublasLt.so.12", purego.RTLD_NOW)
		if err != nil {
			if lib, err = purego.Dlopen("libcublasLt.so.11", purego.RTLD_NOW); err != nil {
				cublasLtErr = err // Lt 不可用 = 回落 legacy（非致命）
				return
			}
		}
		purego.RegisterLibFunc(&cbLtCreate, lib, "cublasLtCreate")
		purego.RegisterLibFunc(&cbLtDescCreate, lib, "cublasLtMatmulDescCreate")
		purego.RegisterLibFunc(&cbLtDescSetAttr, lib, "cublasLtMatmulDescSetAttribute")
		purego.RegisterLibFunc(&cbLtLayoutCreate, lib, "cublasLtMatrixLayoutCreate")
		purego.RegisterLibFunc(&cbLtPrefCreate, lib, "cublasLtMatmulPreferenceCreate")
		purego.RegisterLibFunc(&cbLtPrefSetAttr, lib, "cublasLtMatmulPreferenceSetAttribute")
		purego.RegisterLibFunc(&cbLtAlgoGetHeuristic, lib, "cublasLtMatmulAlgoGetHeuristic")
		purego.RegisterLibFunc(&cbLtMatmul, lib, "cublasLtMatmul")
		if err := withCtx(func(_ *drvAPI) error {
			if st := cbLtCreate(&cublasLtHdl); st != cublasStat {
				return fmt.Errorf("gpu: cublasLtCreate failed: status %d", st)
			}
			return nil
		}); err != nil {
			cublasLtErr = err
			return
		}
		// 固定 workspace：图节点跨回放引用该指针，进程生命周期持有。
		p, err := Alloc(ltMaxWS)
		if err != nil {
			cublasLtErr = err
			return
		}
		ltWS, ltWSBytes = uintptr(p), ltMaxWS
	})
	return cublasLtErr
}

// ltPlan 一个归一化形状的窗内直通计划（desc+layouts+algo）。
type ltPlan struct {
	desc, la, lb, lc uintptr
	algo             [8]uint64
	wsSize           uintptr
}

// ltPlans 计划缓存。key = 归一化形状（gemm() 内 op/ld 归一化之后）。
// 窗外惰性建（测量遍/预热遍首个该形状调用）；窗内只读命中。
var ltPlans sync.Map

type ltPlanKey struct {
	m, n, k  int32
	opA, opB int32
	lda, ldb int32
}

// ltGetPlan 返回形状计划；窗内未命中返回 nil（回落 legacy）。
func ltGetPlan(key ltPlanKey) *ltPlan {
	if Capturing() {
		if p, ok := ltPlans.Load(key); ok {
			return p.(*ltPlan)
		}
		return nil // 窗内不跑启发式（cublasLt 内部分配 = 捕获非法）
	}
	if p, ok := ltPlans.Load(key); ok {
		return p.(*ltPlan)
	}
	if err := ensureCublasLt(); err != nil {
		return nil // Lt 不可用：永久回落 legacy
	}
	p, err := ltBuildPlan(key)
	if err != nil {
		// 启发式无解（形状不支持等）：缓存负结果避免窗内重试
		ltPlans.Store(key, (*ltPlan)(nil))
		return nil
	}
	ltPlans.Store(key, p)
	return p
}

// ltBuildPlan 窗外一次构建：desc/layouts + 启发式选 algo。
func ltBuildPlan(key ltPlanKey) (*ltPlan, error) {
	var desc, la, lb, lc, pref uintptr
	mk := func(st int32, what string) error {
		if st != cublasStat {
			return fmt.Errorf("gpu: cublasLt %s: status %d", what, st)
		}
		return nil
	}
	if err := withCtx(func(_ *drvAPI) error { return mk(cbLtDescCreate(&desc, compute32F, cudaR32F), "MatmulDescCreate") }); err != nil {
		return nil, err
	}
	ta, tb := key.opB, key.opA // Lt 侧 A'=b（op=opB）、B'=a（op=opA）
	if err := withCtx(func(_ *drvAPI) error {
		if err := mk(cbLtDescSetAttr(desc, ltDescTransA, unsafe.Pointer(&ta), 4), "SetAttr TRANSA"); err != nil {
			return err
		}
		return mk(cbLtDescSetAttr(desc, ltDescTransB, unsafe.Pointer(&tb), 4), "SetAttr TRANSB")
	}); err != nil {
		return nil, err
	}
	if err := withCtx(func(_ *drvAPI) error {
		return mk(cbLtLayoutCreate(&la, cudaR32F, uint64(key.n), uint64(key.k), int64(key.ldb)), "Layout A")
	}); err != nil {
		return nil, err
	}
	if err := withCtx(func(_ *drvAPI) error {
		return mk(cbLtLayoutCreate(&lb, cudaR32F, uint64(key.k), uint64(key.m), int64(key.lda)), "Layout B")
	}); err != nil {
		return nil, err
	}
	if err := withCtx(func(_ *drvAPI) error {
		return mk(cbLtLayoutCreate(&lc, cudaR32F, uint64(key.n), uint64(key.m), int64(key.n)), "Layout C")
	}); err != nil {
		return nil, err
	}
	if err := withCtx(func(_ *drvAPI) error { return mk(cbLtPrefCreate(&pref), "PrefCreate") }); err != nil {
		return nil, err
	}
	maxWS := uint64(ltMaxWS)
	if err := withCtx(func(_ *drvAPI) error {
		return mk(cbLtPrefSetAttr(pref, ltPrefMaxWorkspaceBytes, unsafe.Pointer(&maxWS), 8), "PrefSetAttr WS")
	}); err != nil {
		return nil, err
	}
	var res cublasLtMatmulHeuristicResult
	var returned int32
	if err := withCtx(func(_ *drvAPI) error {
		return mk(cbLtAlgoGetHeuristic(cublasLtHdl, desc, la, lb, lc, lc, pref, 1,
			unsafe.Pointer(&res), &returned), "AlgoGetHeuristic")
	}); err != nil {
		return nil, err
	}
	if returned < 1 || res.state != cublasStat {
		return nil, fmt.Errorf("gpu: cublasLt heuristic: no algo for (%d,%d,%d)", key.m, key.n, key.k)
	}
	return &ltPlan{desc: desc, la: la, lb: lb, lc: lc, algo: res.algo, wsSize: uintptr(min(res.wsSize, uint64(ltMaxWS)))}, nil
	// NOTE: pref 描述符进程生命周期小对象，不 Destroy（与 module 同策略）。
}

// ltMatmul 窗内/窗外直通 GEMM（列主序归一化参数与 legacy gemm() 同口径）。
// plan 缺失（窗内未命中）返回 handled=false。
func ltMatmul(key ltPlanKey, a, b, c DevicePtr, alpha, beta float64) (bool, error) {
	p := ltGetPlan(key)
	if ltTraceOn() {
		fmt.Fprintf(os.Stderr, "TRACE lt-matmul m=%d n=%d k=%d opA=%d opB=%d plan=%v cap=%v\n",
			key.m, key.n, key.k, key.opA, key.opB, p != nil, Capturing())
	}
	if p == nil {
		return false, nil
	}
	return true, withCtx(func(_ *drvAPI) error {
		af, bf := float32(alpha), float32(beta)
		if st := cbLtMatmul(cublasLtHdl, p.desc, unsafe.Pointer(&af),
			uint64(b), p.la, uint64(a), p.lb, unsafe.Pointer(&bf),
			uint64(c), p.lc, uint64(c), p.lc,
			unsafe.Pointer(&p.algo[0]), ltWS, p.wsSize, curStream()); st != cublasStat {
			return cbStatus("cublasLtMatmul", st)
		}
		if launchSyncOn() {
			return Sync()
		}
		return nil
	})
}

// cublasLtAvailable 报告 Lt 路径是否可用（测试门控用）。
func cublasLtAvailable() bool { return ensureCublasLt() == nil }

// cublasLtOn Lt 路径启用位（gemm() 的 Lt 优先分派）。
var cublasLtOn = true

// SetCublasLtEnabled 开关 Lt 路径（诊断：关闭后 gemm() 全量回落
// legacy cublas——Lt 行为对照/挂死定位用）。
func SetCublasLtEnabled(v bool) { cublasLtOn = v }

// ---- 窗前形状预热（捕获流 GEMM 首调挂死规避）----
//
// 3090/驱动 580.178 实证：测量遍（默认流）已跑过的 GEMM 形状，捕获流上
// 首调仍可能驱动级挂死（v8n b8 640² 捕获遍 conv1x1 c48→32 160² 与 conv3x3
// c16→16 160² 两处复现；fresh 操作数对照排除了缓冲依赖，锁定「内核选择/
// 加载与 stream 绑定相关」的 cublas 内部行为）。规避：开窗前把测量遍记录
// 的全部 GEMM 形状在捕获流上回放一遍（cublasBindStream 之后），迫使
// cublas 在该流上完成全部形状分支的内核选择/加载——捕获窗内即无首调。
// 与「窗前 finalizer 排空」同族：捕获准备遍的应有语义。

// gemmShape 一类 GEMM 形状（逻辑 row-major 口径，op 映射前的 trans）。
type gemmShape struct {
	m, n, k        int32
	transA, transB bool
}

// gemmShapes 测量会话（AllocSession 且非捕获窗）记录的去重形状集；
// cublasShapesWarmup 消费后清空。多测一次开销 = 每形状一次小 GEMM。
var (
	gemmShapesMu sync.Mutex
	gemmShapes   []gemmShape
)

// gemmShapeNote 测量会话期间登记形状（去重，容量上限防异常膨胀）。
func gemmShapeNote(m, n, k int32, transA, transB bool) {
	h := allocHookLoad()
	if h == nil || h.arena != nil { // 仅测量遍登记；捕获窗/常规路径零开销
		return
	}
	s := gemmShape{m, n, k, transA, transB}
	gemmShapesMu.Lock()
	defer gemmShapesMu.Unlock()
	for _, g := range gemmShapes {
		if g == s {
			return
		}
	}
	if len(gemmShapes) < 4096 {
		gemmShapes = append(gemmShapes, s)
	}
}

var warmupScan bool

// SetWarmupScan 开关形状枚举模式：预热遇非法形状不中断（清单打完后由
// 调用方终止进程；窗内 GEMM 一律无合法降级路径）。
func SetWarmupScan(on bool) { warmupScan = on }

// CublasWarmupShapesOnStream 把已登记的 GEMM 形状在指定流上逐形状回放
// （小缓冲 β=0 空跑，仅迫使 cublas 完成该流上的内核选择/加载；输出缓冲
// 即刻释放）。stream 须已 cublasBindStream——这是本预热的目的所在。
func CublasWarmupShapesOnStream(stream uintptr) error {
	gemmShapesMu.Lock()
	shapes := gemmShapes
	gemmShapes = nil
	gemmShapesMu.Unlock()
	if len(shapes) == 0 {
		return nil
	}
	var bad []gemmShape
	if err := cublasBindStream(stream); err != nil {
		return err
	}
	defer func() { _ = cublasBindStream(0) }()
	for _, g := range shapes {
		// 每形状最小合法缓冲：m×k + k×n + m×n（f32）。异常超大形状跳过
		//（显存保护；测量遍真实跑过、窗内首调已不成立——预热是冗余保险）。
		const capElems = 1 << 28 // 1G 元素 = 4 GiB 上限单形状
		if int64(g.m)*int64(g.k) > capElems || int64(g.k)*int64(g.n) > capElems {
			continue
		}
		ab, err := Alloc(uint64(g.m) * uint64(g.k) * 4)
		if err != nil {
			return err
		}
		bb, err := Alloc(uint64(g.k) * uint64(g.n) * 4)
		if err != nil {
			_ = Free(ab)
			return err
		}
		cb, err := Alloc(uint64(g.m) * uint64(g.n) * 4)
		if err != nil {
			_, _ = Free(ab), Free(bb)
			return err
		}
		err = gemm(cbSgemm, 4, ab, bb, cb, g.m, g.n, g.k, g.transA, g.transB, 0, 0)
		_, _ = Free(ab), Free(bb)
		_ = Free(cb)
		if err != nil {
			if warmupScan {
				// 枚举模式：非法形状不中断（内核非法已污染上下文——
				// 清单打完后由调用方终止进程；窗内 GEMM 一律无合法
				// 降级路径，此处仅收集路线②立项材料）
				fmt.Fprintf(os.Stderr, "WARN warmup illegal m=%d n=%d k=%d transA=%t transB=%t\n",
					g.m, g.n, g.k, g.transA, g.transB)
				bad = append(bad, g)
				continue
			}
			return fmt.Errorf("gpu: cublas shape warmup (%d,%d,%d,t%t,t%t): %w", g.m, g.n, g.k, g.transA, g.transB, err)
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("gpu: cublas shape warmup: %d illegal shapes (SetWarmupScan list above)", len(bad))
	}
	if err := withCtx(func(a *drvAPI) error {
		if code := a.cuStreamSynchronize(stream); code != 0 {
			return cudaErr("cuStreamSynchronize(warmup)", code)
		}
		return nil
	}); err != nil {
		return err
	}
	return nil
}
