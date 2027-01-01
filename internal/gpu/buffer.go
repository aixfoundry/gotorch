package gpu

import (
	"fmt"
	"runtime"
	"sync/atomic"
)

// Buffer 是一段常驻显存的设备缓冲区。
type Buffer struct {
	ptr   DevicePtr
	bytes uint64
	gen   uint64 // 分配代数（全局计数快照；steal 门的新产判定依据）
}

// allocGen 全局分配代数计数器（每次 NewBuffer 自增）。
var allocGen atomic.Uint64

// NewBuffer 分配 bytes 字节显存。挂 finalizer 兜底：Go 侧引用消失后
// 由 GC 回收显存（正常路径仍应显式 Free）。
func NewBuffer(bytes uint64) (*Buffer, error) {
	if bytes == 0 {
		return &Buffer{}, nil
	}
	p, err := Alloc(bytes)
	if err != nil {
		return nil, err
	}
	if scribbleOn2() {
		if err := Memset8(p, 0xAA, bytes); err != nil {
			return nil, err
		}
	}
	b := &Buffer{ptr: p, bytes: bytes, gen: allocGen.Add(1)}
	runtime.SetFinalizer(b, (*Buffer).Free)
	// 窗内分配的图缓冲登记 keep-alive：实例化图回放重写这些缓冲，
	// finalizer 触发的 Free 在窗内入 captureFreeQueue，窗关闭排空时
	// 跳过 keep-alive 块（延迟到图 Free 时随 GraphExec 真实释放）——
	// 否则排空释放 = 回放写已释放显存（ILLEGAL_ADDRESS 根因）。
	if Capturing() {
		CaptureKeepAlive(p, bytes)
	}
	return b, nil
}

// Ptr 返回设备指针；空 buffer 返回 0。
func (b *Buffer) Ptr() DevicePtr { return b.ptr }

// Gen 返回分配代数（steal 门的新产判定依据；只读）。
func (b *Buffer) Gen() uint64 { return b.gen }

// CurrentAllocGen 返回全局分配代数当前值（快照 API——Backward 引擎
// steal 门的 genBefore）。
func CurrentAllocGen() uint64 { return allocGen.Load() }

// Bytes 返回容量。
func (b *Buffer) Bytes() uint64 { return b.bytes }

// Write 阻塞拷贝主机数据入缓冲区（长度必须 ≤ 容量）。
func (b *Buffer) Write(data []byte) error {
	if uint64(len(data)) > b.bytes {
		return fmt.Errorf("gpu: write %d bytes overflows buffer of %d", len(data), b.bytes)
	}
	return H2D(b.ptr, data)
}

// Read 阻塞拷贝缓冲区数据到主机（长度必须 ≤ 容量）。
func (b *Buffer) Read(data []byte) error {
	if uint64(len(data)) > b.bytes {
		return fmt.Errorf("gpu: read %d bytes overflows buffer of %d", len(data), b.bytes)
	}
	return D2H(data, b.ptr)
}

// Free 释放显存；幂等。
func (b *Buffer) Free() error {
	if b.ptr == 0 {
		return nil
	}
	err := Free(b.ptr)
	b.ptr, b.bytes = 0, 0
	return err
}
