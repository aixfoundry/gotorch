package gotorch

// type_logic.go：torch dtype 类型提升逻辑的纯域函数（无张量 I/O）。
// 对齐 torch.result_type / torch.can_cast / torch.promote_types，用真
// torch 2.12.1 探针钉全组合表（6 dtypes × 6 dtypes）。

// dtypeRank 是本仓库 6 个 DType 的 torch 类型提升层级
// bool < int64 < float32 < float64 < complex64 < complex128。
// 下标即排名；浮点优先规则在 combine 中体现。
var dtypeRank = map[any]int{
	float32(0):    2,
	float64(0):    3,
	int64(0):      1,
	bool(false):   0,
	complex64(0):  4,
	complex128(0): 5,
}

// combine 按 torch promotion 数值规则合并两个 rank。对本 6-dtype 子集
// max(rank) 不够：torch 的「complex 宽度提升」例外把 f64×c64 提到 c128
// ——仅当实 float 与 complex 实部同宽或更宽时升级，bool/int64 传入不升级
// （c64×int64→c64、c64×f32→c64）。其余组合 max(rank) 等价探针结果。
func combinePromotion(ra, rb int) int {
	ka, kb := kindOf(ra), kindOf(rb)
	if ka == kindComplex && kb == kindComplex {
		return max(ra, rb)
	}
	if ka == kindComplex || kb == kindComplex {
		cr, fr := ra, rb
		if ka != kindComplex {
			cr, fr = fr, cr
		}
		// complex64 实部 rank2、complex128 实部 rank3；仅 rank3（f64）
		// 实 float 把 complex64 升到 complex128。
		if cr == 4 && fr == 3 {
			return 5
		}
		return cr
	}
	return max(ra, rb)
}

// ResultType returns the dtype two operand dtypes promote to under torch
// type promotion (torch.result_type on 0-dim operands, no value category
// involvement since gotorch has no Python scalars). 表由 torch 2.12.1 探针
// 生成（见 type_logic_test.go 全组合断言）。
//
// 返回值以第一操作数类型 T1 实例化：若 T1 是提升的胜者则原样，否则结果
// dtype 与 T1 的内存表示不同——因此签名返回胜者的 kind 名义值需按 T1 表示
// 重解释是不安全的。改为返回 dtype 名（字符串）让调用方无歧义地拿结果，
// 与探针表逐格对齐。CanCast 不受影响（bool 返回）。
func ResultType[T1, T2 DType]() string {
	var a T1
	var b T2
	ra, rb := dtypeRank[any(a)], dtypeRank[any(b)]
	return rankName[combinePromotion(ra, rb)]
}

var rankName = [6]string{"bool", "int64", "float32", "float64", "complex64", "complex128"}

// CanCast reports whether torch.can_cast(a, b) allows the conversion:
// same-kind 允许上下行（float↔float、complex↔complex），bool→一切允许，
// int→float/complex 允许，float→int/bool 否，complex→real 否。表由 torch
// 2.12.1 探针生成。
func CanCast[T1, T2 DType]() bool {
	var a T1
	var b T2
	ra, rb := dtypeRank[any(a)], dtypeRank[any(b)]
	if ra == rb {
		return true
	}
	ka, kb := kindOf(ra), kindOf(rb)
	// bool→一切
	if ka == kindBool {
		return true
	}
	// complex→real 否
	if ka == kindComplex && kb != kindComplex {
		return false
	}
	// real→complex 允许；int→float 允许；float→int 否；float/int→bool 否。
	// 同类（int→int 等）上下行允许：本子集只有 int64，无下行案例。
	if ka == kindFloat && kb == kindInt {
		return false
	}
	// float/int→bool 否（kb==kindBool 且 ka!=kindBool 落到这里）
	if kb == kindBool {
		return false
	}
	return true
}

type dtypeKind int

const (
	kindBool dtypeKind = iota
	kindInt
	kindFloat
	kindComplex
)

func kindOf(r int) dtypeKind {
	switch r {
	case 0:
		return kindBool
	case 1:
		return kindInt
	case 2, 3:
		return kindFloat
	default:
		return kindComplex
	}
}

// PromoteTypes is torch.promote_types：类型提升表的传递闭包，全表由 torch
// 探针钉死，与本子集上 ResultType 一致。返回 dtype 名字符串（理由同
// ResultType：胜者 dtype 可能与任一实参类型不同）。
func PromoteTypes[T1, T2 DType]() string {
	return ResultType[T1, T2]()
}

// Isin reports for each element of elements whether it equals any value of
// testElements (aten::isin.Tensor_Tensor). Probe-pinned against torch 2.12:
// the output shape equals elements' shape (never test-shaped — ([3],[2]),
// (3x1) vs (1x2), (2x3) vs (2x2) all keep elements' shape) and membership
// runs against the union of all test values, so incompatible shapes never
// error here ([4] vs [3] is legal for torch.isin while add would fail).
// Output is bool and never graphed (Compare-family convention). assumeUnique
// is an advisory hint (torch's searchsorted fast path; results are
// identical either way in this linear-scan implementation). invert flips
// the test (torch's invert=True).
func Isin[T DType](elements, testElements *Tensor[T], assumeUnique, invert bool) (*Tensor[bool], error) {
	_ = assumeUnique // hint only: linear scan is duplicate-safe
	tests := make([]any, 0, testElements.impl.numel)
	for v := range testElements.iterSeq() {
		tests = append(tests, any(v))
	}
	data := make([]bool, elements.impl.numel)
	i := 0
	for ev := range elements.iterSeq() {
		hit := false
		for _, tv := range tests {
			if eqAny(any(ev), tv) {
				hit = true
				break
			}
		}
		data[i] = hit != invert
		i++
	}
	out := &Tensor[bool]{impl: &tensorImpl[bool]{data: data}}
	_ = out.impl.setSizesAndStrides(append([]int(nil), elements.impl.sizes...), nil)
	return out, nil
}

// Isin is the method form of Isin; the receiver is elements.
func (t *Tensor[T]) Isin(testElements *Tensor[T], assumeUnique, invert bool) (*Tensor[bool], error) {
	return Isin(t, testElements, assumeUnique, invert)
}
