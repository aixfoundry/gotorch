package gpu

import (
	"sync"
	"unsafe"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// 自有 f32 GEMM（ModuleGemmOwn）：cublas 非法形状族（流捕获窗内核执行
// 挂死/ILLEGAL，legacy 与 cublasLt 双路径同病）的替代执行路径。
// gemm() 按形状分派：白名单形状走自有内核，其余维持 Lt/legacy 顺序；
//
// 逻辑域与 cublas gemm() 一致：C(m,n) = opA(A)·opB(B)，row-major，
// lda/ldb 为物理行长（!trans=逻辑列数、trans=内维 k，见 gemm() 归一化）。

var (
	gemmOwnMod  uintptr
	gemmOwnErr  error
	gemmOwnOnce sync.Once
)

func ensureGemmOwnModule() error {
	gemmOwnOnce.Do(func() {
		image, err := ptx.Get(ptx.ModuleGemmOwn)
		if err != nil {
			gemmOwnErr = err
			return
		}
		mod, err := LoadModule(image)
		if err != nil {
			gemmOwnErr = err
			return
		}
		gemmOwnMod = mod
	})
	return gemmOwnErr
}

// ownGemmAll 全量自有模式（测试对拍：自有内核 vs Lt/legacy 同链对照）。
// 测试专用——SetOwnGemmAllForTest(true) 后 gemm() 分派忽略白名单全走
// 自有内核；生产路径恒按白名单分派。
var ownGemmAllForTest bool

func ownGemmAll() bool { return ownGemmAllForTest }

// SetOwnGemmAllForTest 全量自有模式开关（仅测试面使用）。
func SetOwnGemmAllForTest(v bool) { ownGemmAllForTest = v }

// gemmOwnShape 形状白名单成员资格：已知 cublas 非法形状族走自有内核。
// 静态表（立项实测清单：捕获窗内核执行挂死/ILLEGAL，双路径同病）+ 分派
// 通用启发式注释依据见各条目。命中即自有内核接管（窗外窗外同路，行为
// 不随 Capturing 分叉——图捕获窗内不得引入新的首调路径）。
var gemmOwnShapes = map[gemmShape]bool{
	{16, 25600, 144, false, true}:  true, // dfl 反向 gᵀ·col 链（640² 实测挂死）
	{32, 25600, 48, false, true}:   true, // dfl 反向 c32 段（640² 实测挂死）
	{64, 144, 25600, false, false}: true, // dfl 前向 col·w（同族镜像形状）
	{64, 48, 25600, false, false}:  true, // dfl 前向 c32 段（同族镜像形状）
}

func gemmOwnDispatch(m, n, k int32, transA, transB bool) bool {
	if ownGemmAll() {
		return true
	}
	return gemmOwnShapes[gemmShape{m, n, k, transA, transB}]
}

// GemmOwnF32 自有内核 f32 GEMM。参数域与 gemm() 归一化后完全一致
// （物理布局 + 物理行长），调用方负责先做 transA && m<k 物理转置兜底。
func GemmOwnF32(a, b, c DevicePtr, m, n, k int32, transA, transB bool, lda, ldb int32, alpha, beta float32) error {
	if err := ensureGemmOwnModule(); err != nil {
		return err
	}
	fnName := "gemm_own_f32"
	if m >= 64 && n >= 64 {
		fnName = "gemm_own_t64_f32"
	}
	fn, err := GetFunction(gemmOwnMod, fnName)
	if err != nil {
		return err
	}
	total := uint64(m) * uint64(n)
	grid := gridOf(total)
	blockDim := [3]uint32{elemVMBlockDim, 1, 1}
	if m >= 64 && n >= 64 {
		// t64：block 16×16 线程，grid 覆盖 64×64 tile
		grid = [3]uint32{(uint32(n) + 63) / 64, (uint32(m) + 63) / 64, 1}
		blockDim = [3]uint32{16, 16, 1}
	}
	tA, tB := int32(0), int32(0)
	if transA {
		tA = 1
	}
	if transB {
		tB = 1
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&c),
		unsafe.Pointer(&m), unsafe.Pointer(&n), unsafe.Pointer(&k),
		unsafe.Pointer(&tA), unsafe.Pointer(&tB),
		unsafe.Pointer(&alpha), unsafe.Pointer(&beta),
		unsafe.Pointer(&lda), unsafe.Pointer(&ldb),
	}
	return Launch(fn, grid, blockDim, 0, args)
}

// ownGemm gemm() 白名单分派钩子：handled=false 回落 cublas 常规路径。
func ownGemm(a, b, c DevicePtr, m, n, k int32, transA, transB bool, lda, ldb int32, alpha, beta float64) bool {
	if !gemmOwnDispatch(m, n, k, transA, transB) {
		return false
	}
	return ownGemmRun(a, b, c, m, n, k, transA, transB, lda, ldb, alpha, beta)
}

// ownGemmRun 无门直呼（Lt 无解兜底路径走此入口——任何合法形状）。
// m*n 上限 1<<31（grid.x 上限 2^31-1，朴素版每线程一输出）。
func ownGemmRun(a, b, c DevicePtr, m, n, k int32, transA, transB bool, lda, ldb int32, alpha, beta float64) bool {
	if uint64(m)*uint64(n) > 1<<31 {
		return false
	}
	af, bf := float32(alpha), float32(beta)
	if err := GemmOwnF32(a, b, c, m, n, k, transA, transB, lda, ldb, af, bf); err != nil {
		return false // 拒绝静默错值：自有内核不可用即回落 cublas 显式报错路径
	}
	if launchSyncOn() {
		_ = Sync()
	}
	return true
}
