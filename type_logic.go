package gotorch

import "fmt"

// type_logic.go：torch dtype 类型提升逻辑的纯域函数（无张量 I/O）。
// 对齐 torch.result_type / torch.can_cast / torch.promote_types，用真
// torch 2.12.1 探针钉全组合表（6 dtypes × 6 dtypes）。

// dtypeRank 是本仓库 8 个 DType 的 torch 类型提升层级
// bool < int64 < bfloat16 < float16 < float32 < float64 < complex64 < complex128。
// 下标即排名；浮点优先规则在 combine 中体现。bfloat16/float16 探针钉值
// （torch 2.4.0）：互不可比——bf16×f16 提升到 f32（combine 特例）。
var dtypeRank = map[any]int{
	float32(0):    4,
	float64(0):    5,
	int64(0):      1,
	bool(false):   0,
	Float16{}:     3,
	BFloat16{}:    2,
	complex64(0):  6,
	complex128(0): 7,
}

// combine 按 torch promotion 数值规则合并两个 rank。对本 8-dtype 子集
// max(rank) 不够：torch 的「complex 宽度提升」例外把 f64×c64 提到 c128
// ——仅当实 float 与 complex 实部同宽或更宽时升级，bool/int64/half 传入
// 不升级（c64×int64→c64、c64×f32→c64、c64×f16→c64 探针）；另一例外是
// bf16×f16→f32（两种 half 互不包含，torch promote_types 探针钉）。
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
		// complex64 实部 rank4（f32）、complex128 实部 rank5（f64）；仅
		// rank5（f64）实 float 把 complex64 升到 complex128。
		if cr == 6 && fr == 5 {
			return 7
		}
		return cr
	}
	if (ra == 2 && rb == 3) || (ra == 3 && rb == 2) {
		return 4 // bfloat16 × float16 → float32（torch 探针钉）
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

var rankName = [8]string{"bool", "int64", "bfloat16", "float16", "float32", "float64", "complex64", "complex128"}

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
	case 2, 3, 4, 5:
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
	tests := make([]any, 0, testElements.Impl.Numel)
	for v := range testElements.IterSeq() {
		tests = append(tests, any(v))
	}
	data := make([]bool, elements.Impl.Numel)
	i := 0
	for ev := range elements.IterSeq() {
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
	out := &Tensor[bool]{Impl: &TensorImpl[bool]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(append([]int(nil), elements.Impl.Sizes...), nil)
	return out, nil
}

// Isin is the method form of Isin; the receiver is elements.
func (t *Tensor[T]) Isin(testElements *Tensor[T], assumeUnique, invert bool) (*Tensor[bool], error) {
	return Isin(t, testElements, assumeUnique, invert)
}

// --- result_type.Scalar_Scalar/Scalar_Tensor/Tensor_Scalar（dtype 名字符串
// 组合提升；探针钉标量按其 dtype 名的 rank 参与提升：bool×int64→int64、
// float×f32→f64（f64 标量默认）/f32（f32 默认）——即 max-rank 规则）---

// dtypeRankOfName maps a torch dtype name to its promotion rank.
func dtypeRankOfName(name string) (int, error) {
	switch name {
	case "bool":
		return 0, nil
	case "int64":
		return 1, nil
	case "bfloat16":
		return 2, nil
	case "float16":
		return 3, nil
	case "float32":
		return 4, nil
	case "float64":
		return 5, nil
	case "complex64":
		return 6, nil
	case "complex128":
		return 7, nil
	}
	return 0, fmt.Errorf("%w: unknown dtype name %q", ErrDTypeMismatch, name)
}

// rankOfT is T's promotion rank.
func rankOfT[T DType]() int {
	var v T
	return dtypeRank[any(v)]
}

// resultTypeNames combines two ranks into the promoted dtype name.
func resultTypeNames(ra, rb int) (string, error) {
	if ra < 0 || rb < 0 {
		return "", fmt.Errorf("%w: unknown dtype rank", ErrDTypeMismatch)
	}
	return rankName[combinePromotion(ra, rb)], nil
}

// ResultTypeSS returns result_type(s, t) for two scalars given by dtype name
// (aten::result_type.Scalar_Scalar; 探针 bool×bool→bool、bool×int→int64、
// int×float→float64、float×float→标量默认 dtype 的 rank).
func ResultTypeSS(a, b string) (string, error) {
	ra, err := dtypeRankOfName(a)
	if err != nil {
		return "", err
	}
	rb, err := dtypeRankOfName(b)
	if err != nil {
		return "", err
	}
	return resultTypeNames(ra, rb)
}

// ResultTypeST returns result_type(scalar, tensor) with the scalar's dtype
// given by name (aten::result_type.Scalar_Tensor).
func ResultTypeST[T DType](s string, t *Tensor[T]) (string, error) {
	ra, err := dtypeRankOfName(s)
	if err != nil {
		return "", err
	}
	return resultTypeNames(ra, rankOfT[T]())
}

// ResultTypeTS returns result_type(tensor, scalar) (aten::result_type
// .Tensor_Scalar).
func ResultTypeTS[T DType](t *Tensor[T], s string) (string, error) {
	return ResultTypeST[T](s, t)
}
