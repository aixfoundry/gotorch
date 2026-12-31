// Copyright ©2026 gotorch authors. 内嵌风格沿 axpy_amd64.s（gonum 布局）。
// Use of this source code is governed by the repo LICENSE file.

// +build !noasm,!gccgo,!safe

#include "textflag.h"

// func dotCross4(acc []float32, gp []float32, xr []float32, oc int, oc0 int)
// acc[0:4] += Σ_p xr[p]·gp[p·oc+oc0+k]，p 升序，每 lane 独立左折链；
// MULPS/ADDPS 分离无 FMA——与标量 d += a[p]*b[p] 逐位一致。
TEXT ·dotCross4(SB), NOSPLIT, $0
	MOVQ acc_base+0(FP), DI   // DI = &acc
	MOVQ gp_base+24(FP), SI   // SI = &gp
	MOVQ xr_base+48(FP), DX   // DX = &xr
	MOVQ xr_len+56(FP), BX    // BX = len(xr)
	CMPQ BX, $0
	JE  cross_end
	MOVQ oc+72(FP), R8        // R8 = oc·4 (byte stride between p rows)
	SHLQ $2, R8
	MOVQ oc0+80(FP), R9       // R9 = oc0
	MOVQ SI, CX
	LEAQ (CX)(R9*4), SI       // SI = &gp[oc0]
	MOVUPS (DI), X0           // X0 = acc[0:4]
	XORQ AX, AX               // p = 0
	MOVQ BX, CX
	ANDQ $1, CX               // CX = len&1 (tail rows)
	SUBQ CX, BX               // BX = even row count
	JE   cross_tail_even0     // nothing even
cross_loop:                   // 2 p-rows per iter (second xr load off AX*4+4)
	MOVSS (DX)(AX*4), X1      // xr[p]
	SHUFPS $0, X1, X1         // broadcast
	MOVUPS (SI), X2           // gp[p·oc+oc0 .. +4]
	MULPS X1, X2              // X2 = xr[p]·gp[..]
	ADDPS X2, X0              // acc += (per-lane left fold, same order)
	ADDQ R8, SI               // next p row
	MOVSS 4(DX)(AX*4), X1     // xr[p+1]
	SHUFPS $0, X1, X1
	MOVUPS (SI), X2
	MULPS X1, X2
	ADDPS X2, X0
	ADDQ R8, SI
	ADDQ $2, AX
	CMPQ AX, BX
	JB   cross_loop
	TESTQ CX, CX
	JE   cross_store
	JMP  cross_tail
cross_tail_even0:             // no even rows; enter the tail only if odd
	TESTQ CX, CX
	JE   cross_store
cross_tail:
	MOVSS (DX)(AX*4), X1
	SHUFPS $0, X1, X1
	MOVUPS (SI), X2
	MULPS X1, X2
	ADDPS X2, X0
cross_store:
	MOVUPS X0, (DI)
cross_end:
	RET
