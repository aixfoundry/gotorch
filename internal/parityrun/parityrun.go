package parityrun

// Package parityrun：配套差分参考生成器（私有工作区）产出的差分对拍
// golden 的 gotorch 侧 runner（格式与 op→API 映射见生成器的 schema 文档）。
// 独立内部包：gotorch 根测试（CPU 路径）与 gpu 包测试（GPU 驻留路径）
// 共享同一套解析/分派/对拍逻辑——gpu 不可被根包 import（反向依赖），
// 故 runner 落 internal 并以函数钩子注入 H2D/D2H。
//
// golden 布局：PARITY_GOLDEN 环境变量指定的根目录（golden 不入库）下
// 每 family 一个 JSON 索引 + 一个 fp32/i64 二进制 blob。逐 case：按
// inputs 重建 base 叶子 → 套视图 recipe → 调 gotorch 算子 → 前向对拍
// output/aux、Backward（全 1 种子）对拍各叶子梯度，容差按 tol.class 分级。
//
// 门禁档位：
//   - 默认（go test -run TestParity）：probe 档（<64²，快档）
//   - PARITY_FULL=1：全量含 mid/real（real = 640² 真实几何）
//   - 双路径：CPU 常扫；GPU 驻留路径在有 GPU 时扫（输入/种子驻留，
//     叶子梯度 Fetch 回宿主对拍）——gpu 包 init 注册 hook 后透明分发。
//
// 容差边界注意（工程实例）：容差内 ≠ 训练等价。梯度对拍容差吸收的是
// 单算子浮点误差；改变浮点加法顺序的优化（如批量归约替代逐批 β 累加）
// 单步数值落在容差内，但经训练链多 epoch 的混沌放大可产生可测的训练
// 轨迹分叉（2026-12-30 实例：b 2D 广播 mm 的 gb 归约版 10ep mAP 轨迹
// 偏移，见 goyolo docs/bench_matrix.md）。故共享代码路径上改变梯度累
// 加顺序须以端到端训练对拍（同种子 10ep loss/mAP 序列）复核，不可仅
// 以 sweep 全绿放行。
//
// 失败输出：case id（family:op:tier:view:序号）+ 张量名 + maxdiff 定位。

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// GoldenDir resolves the golden root from PARITY_GOLDEN (the only source —
// no hardcoded sibling default). Skips when unset or unavailable.
func GoldenDir(t *testing.T) string {
	t.Helper()
	d := os.Getenv("PARITY_GOLDEN")
	if d == "" {
		t.Skip("golden not configured (PARITY_GOLDEN); skipping differential sweep")
	}
	if _, err := os.Stat(d); err != nil {
		t.Skipf("golden not configured (PARITY_GOLDEN=%s unavailable: %v); skipping differential sweep", d, err)
	}
	return d
}

type BlobRec struct {
	Shape  []int  `json:"shape"`
	Dtype  string `json:"dtype"`
	Off    int64  `json:"off"`
	Nbytes int    `json:"nbytes"`
}

type Input struct {
	Name   string  `json:"name"`
	Gen    string  `json:"gen"`
	Hi     *int64  `json:"hi"`
	Leaf   bool    `json:"leaf"`
	Dtype  string  `json:"dtype"`
	Shape  []int   `json:"shape"`
	Recipe [][]any `json:"recipe"`
	Blob   BlobRec `json:"blob"`
}

type Case struct {
	ID      string             `json:"id"`
	Family  string             `json:"family"`
	Op      string             `json:"op"`
	Tier    string             `json:"tier"`
	View    string             `json:"view"`
	Attrs   map[string]any     `json:"attrs"`
	Scalars map[string]float64 `json:"scalars"`
	Tol     struct {
		Class string  `json:"class"`
		Rtol  float64 `json:"rtol"`
		Atol  float64 `json:"atol"`
	} `json:"tol"`
	// NoiseBand 逐叶子噪声带（torch 双内核序自差，P1 实测校准）；
	// nil 键回退 class 容差。
	NoiseBand map[string]float64 `json:"noise_band"`
	Inputs    []Input            `json:"inputs"`
	Output    BlobRec            `json:"output"`
	Aux       map[string]BlobRec `json:"aux"`
	Grads     map[string]BlobRec `json:"grads"`
}

type File struct {
	Meta struct {
		Format int            `json:"format"`
		Blob   string         `json:"blob"`
		Bytes  int64          `json:"bytes"`
		Counts map[string]int `json:"counts"`
	} `json:"meta"`
	Cases []Case `json:"cases"`
}

// Reader exposes one family's blob with aligned reads.
type Reader struct {
	dir   string
	meta  File
	blob  []byte
	f32   map[string][]float32 // lazily decoded named records (out/aux/grads)
	names map[string]BlobRec
}

func Open(t *testing.T, dir, family string) *Reader {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, family+".json"))
	if err != nil {
		t.Fatalf("read %s.json: %v", family, err)
	}
	var pf File
	if err := json.Unmarshal(raw, &pf); err != nil {
		t.Fatalf("parse %s.json: %v", family, err)
	}
	if pf.Meta.Format != 1 {
		t.Fatalf("%s: golden format %d (want 1)", family, pf.Meta.Format)
	}
	blob, err := os.ReadFile(filepath.Join(dir, pf.Meta.Blob))
	if err != nil {
		t.Fatalf("read %s: %v", pf.Meta.Blob, err)
	}
	if int64(len(blob)) != pf.Meta.Bytes {
		t.Fatalf("%s: blob %d bytes, meta says %d", pf.Meta.Blob, len(blob), pf.Meta.Bytes)
	}
	return &Reader{dir: dir, meta: pf, blob: blob, f32: map[string][]float32{}, names: map[string]BlobRec{}}
}

// getF32 decodes a blob record into host fp32 (row-major little-endian).
func (pr *Reader) getF32(rec BlobRec) []float32 {
	n := rec.Nbytes / 4
	out := make([]float32, n)
	for i := range n {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(pr.blob[rec.Off+int64(i)*4:]))
	}
	return out
}

// GetF32 decodes a blob record to host fp32 (tests debug helpers).
func (pr *Reader) GetF32(rec BlobRec) []float32 { return pr.getF32(rec) }

// Cases exposes the family's cases for sweeps and targeted pins.
func (pr *Reader) Cases() []Case { return pr.meta.Cases }

// getI64 decodes a blob record into host int64.
func (pr *Reader) getI64(rec BlobRec) []int64 {
	n := rec.Nbytes / 8
	out := make([]int64, n)
	for i := range n {
		out[i] = int64(binary.LittleEndian.Uint64(pr.blob[rec.Off+int64(i)*8:]))
	}
	return out
}

// parityAttr pulls a typed attribute with shape coercion ([2] lists → 2-int).
func AttrInts(m map[string]any, key string) []int {
	v, ok := m[key]
	if !ok {
		return nil
	}
	switch tv := v.(type) {
	case []any:
		out := make([]int, len(tv))
		for i, e := range tv {
			out[i] = int(toF64(e))
		}
		return out
	case float64:
		return []int{int(tv)}
	}
	return nil
}

func AttrInt(m map[string]any, key string, def int) int {
	v, ok := m[key]
	if !ok {
		return def
	}
	switch tv := v.(type) {
	case []any:
		// [h,w] 列表属性取首元（p/d 在 pool 家族单值语义）
		if len(tv) > 0 {
			return int(toF64(tv[0]))
		}
		return def
	default:
		return int(toF64(v))
	}
}

func toF64(v any) float64 {
	switch tv := v.(type) {
	case float64:
		return tv
	case int:
		return float64(tv)
	case int64:
		return float64(tv)
	}
	return 0
}

// BuildView applies the recipe steps to a base leaf (schema 视图 recipe 表).
func BuildView[T gotorch.DType](base *gotorch.Tensor[T], steps [][]any) (*gotorch.Tensor[T], error) {
	x := base
	for _, st := range steps {
		if len(st) == 0 {
			continue
		}
		kind, _ := st[0].(string)
		arg := func(i int) int { return int(toF64(st[i])) }
		var err error
		switch kind {
		case "narrow":
			x, err = x.Narrow(arg(1), arg(2), arg(3))
		case "chunk":
			var parts []*gotorch.Tensor[T]
			parts, err = x.Chunk(arg(2), arg(1))
			if err == nil {
				x = parts[arg(3)]
			}
		case "transpose":
			x, err = x.Transpose(arg(1), arg(2))
		case "expand":
			sizes := make([]int, len(st[1].([]any)))
			for i, e := range st[1].([]any) {
				sizes[i] = int(toF64(e))
			}
			x, err = x.Expand(sizes...)
		default:
			return nil, fmt.Errorf("recipe step %q", kind)
		}
		if err != nil {
			return nil, err
		}
	}
	return x, nil
}

// eqTol checks |got-ref| <= atol + rtol·|ref| elementwise.
func eqTol(got, ref []float32, rtol, atol float64) (float64, int, int) {
	maxd, bad, first := 0.0, 0, -1
	for i := range ref {
		d := math.Abs(float64(got[i]) - float64(ref[i]))
		if d > atol+rtol*math.Abs(float64(ref[i])) {
			bad++
			if first < 0 {
				first = i
			}
		}
		if d > maxd {
			maxd = d
		}
	}
	return maxd, bad, first
}

// RunOp dispatches case.op per the schema mapping table. All tensor
// inputs arrive as views (recipe applied); scalars/attrs come from the case.
// ErrEmbeddingLeaf 随错误通道携带模块 weight（padding embedding 的梯度
// 落点），run case 处换叶子。
type ErrEmbeddingLeaf struct{ weight *gotorch.Tensor[float32] }

func (e ErrEmbeddingLeaf) Error() string { return "embedding module leaf" }
func RunOp(op string, ts map[string]*gotorch.Tensor[float32], idx map[string]*gotorch.Tensor[int64], c *Case) (*gotorch.Tensor[float32], error) {
	x := ts["x"]
	y := ts["y"]
	w := ts["w"]
	b := ts["b"]
	a := c.Attrs
	sc := c.Scalars
	switch op {
	// unary
	case "relu":
		return x.Relu()
	case "silu":
		return x.SiLU()
	case "mish":
		return x.Mish()
	case "gelu":
		return x.GELU()
	case "gelu_tanh":
		return x.GELUApprox("tanh")
	case "sigmoid":
		return x.Sigmoid()
	case "tanh":
		return x.Tanh()
	case "softplus":
		return x.Softplus()
	case "exp":
		return x.Exp()
	case "log":
		return x.Log()
	case "sqrt":
		return x.Sqrt()
	case "rsqrt":
		return x.Rsqrt()
	case "neg":
		return x.Neg()
	case "abs":
		return x.Abs()
	case "clamp":
		return x.Clamp(T(a["lo"].(float64)), T(a["hi"].(float64)))
	case "clamp_min":
		return x.ClampMin(T(a["lo"].(float64)))
	case "clamp_max":
		return x.ClampMax(T(a["hi"].(float64)))
	// binary tensor form
	case "add":
		return x.Add(y)
	case "sub":
		return x.Sub(y)
	case "mul":
		return x.Mul(y)
	case "div":
		return x.Div(y)
	case "fmod":
		return x.Fmod(y)
	case "maximum":
		return x.Maximum(y)
	case "minimum":
		return x.Minimum(y)
	case "pow":
		return x.Pow(y)
	// binary scalar form
	case "add_s":
		return x.AddS(T32(sc["c"]))
	case "sub_s":
		return x.SubS(T32(sc["c"]))
	case "mul_s":
		return x.MulS(T32(sc["c"]))
	case "div_s":
		return x.DivS(T32(sc["c"]))
	case "fmod_s":
		return x.FmodS(T32(sc["c"]))
	case "pow_s":
		return x.PowS(T32(sc["c"]))
	// reduce
	case "sum":
		return reduceDim(x, a, x.Sum)
	case "mean":
		return reduceDim(x, a, x.Mean)
	case "amax":
		return reduceKeep(x, a, true)
	case "amin":
		return reduceKeep(x, a, false)
	// softmax
	case "softmax":
		return x.Softmax(AttrInt(a, "dim", -1))
	case "log_softmax":
		return x.LogSoftmax(AttrInt(a, "dim", -1))
	// batch_norm（F.batch_norm 函数形；running buffers 原地更新，aux
	// 对拍在 run case 里比对 rm/rv 更新后值；affine 缺失传 nil）
	case "batch_norm":
		rm, rv := ts["rm"], ts["rv"]
		training := false
		if v, ok := a["training"].(bool); ok {
			training = v
		}
		return x.BatchNorm(rm, rv, w, b, training, 0.1, 1e-5)
	// conv
	case "conv2d":
		return gotorch.Conv2d(x, w, b, AttrInts(a, "s"), AttrInts(a, "p"),
			AttrInts(a, "d"), AttrInt(a, "g", 1))
	case "conv_transpose2d":
		op := AttrInt(a, "op", 0)
		return gotorch.ConvTranspose2d(x, w, b, AttrInts(a, "s"), AttrInts(a, "p"),
			[]int{op, op}, AttrInts(a, "d"), AttrInt(a, "g", 1))
	// pool
	case "maxpool2d":
		return gotorch.MaxPool2d(x, AttrInts(a, "k"), AttrInts(a, "s"),
			AttrInt(a, "p", 0), AttrInt(a, "d", 1)%100)
	case "avgpool2d":
		cip := false
		if v, ok := a["cip"].(bool); ok {
			cip = v
		}
		return gotorch.AvgPool2d(x, AttrInts(a, "k"), AttrInts(a, "s"),
			AttrInt(a, "p", 0), 1, cip)
	case "adaptive_avgpool2d":
		out := AttrInts(a, "out")
		return gotorch.AdaptiveAvgPool2d(x, out[0], out[1])
	case "upsample_nearest2d":
		out := AttrInts(a, "out")
		return x.UpsampleNearest2d(out[0], out[1])
	// matmul
	case "mm":
		return gotorch.MatMul(x, y)
	case "bmm":
		return gotorch.Bmm(x, y)
	case "mm_bcast":
		return gotorch.MatMul(x, y)
	// embedding / index
	case "embedding":
		// padding_idx ≥ 0：torch 语义 = pad 行梯度冻结（forward 值不变）。
		// nn.Embedding 模块形（Custom 反向清零 pad 行）；梯度落在模块
		// weight 节点——runner 以其作为 "w" 叶子对拍（数据由叶子拷入）。
		pad := AttrInt(a, "pad", -1)
		if pad >= 0 {
			rows, dim := w.Shape()[0], w.Shape()[1]
			mod, err := nn.NewEmbedding[float32](rows, dim, pad)
			if err != nil {
				return nil, err
			}
			// GPU 路径 w 是驻留叶子：CopyFrom 读宿主 Data——先 D2H
			//（梯度落点 = 模块 weight，叶子本身的驻留与此路径无关）。
			wh := w
			if w.Impl.Dev != nil && gotorch.GPUHook != nil && gotorch.GPUHook.FetchToHost != nil {
				h, ferr := gotorch.GPUHook.FetchToHost(w)
				if ferr != nil {
					return nil, ferr
				}
				wh = h
			}
			if _, err := mod.Weight().CopyFrom(wh); err != nil {
				return nil, err
			}
			out, errEmbed := mod.Forward(idx["idx"])
			if errEmbed != nil {
				return nil, errEmbed
			}
			return out, ErrEmbeddingLeaf{mod.Weight()}
		}
		return w.Embedding(idx["idx"])
	case "index_select":
		return x.IndexSelect(AttrInt(a, "dim", 0), idx["idx"])
	// shape ops
	case "view":
		// 生成器为 x.contiguous().view(shape)（torch view 非连续即报错
		// 同款物化前置）。
		vx := x
		if !vx.Impl.Contig {
			vx = vx.Contiguous()
		}
		return vx.View(AttrInts(a, "shape")...)
	case "reshape":
		return x.Reshape(AttrInts(a, "shape")...)
	case "permute":
		return x.Permute(AttrInts(a, "dims")...)
	case "transpose":
		return x.Transpose(AttrInt(a, "d0", 0), AttrInt(a, "d1", 1))
	case "narrow":
		return x.Narrow(AttrInt(a, "dim", 0), AttrInt(a, "start", 0), AttrInt(a, "len", 1))
	case "chunk_cat":
		parts, err := x.Chunk(AttrInt(a, "parts", 2), AttrInt(a, "dim", 0))
		if err != nil {
			return nil, err
		}
		return gotorch.Cat(parts, AttrInt(a, "dim", 0))
	case "cat":
		names, _ := a["inputs"].([]any)
		var ts2 []*gotorch.Tensor[float32]
		for _, n := range names {
			ts2 = append(ts2, ts[n.(string)])
		}
		return gotorch.Cat(ts2, AttrInt(a, "dim", 0))
	case "expand":
		return x.Expand(AttrInts(a, "shape")...)
	case "flatten":
		return x.Flatten(AttrInt(a, "start", 0), AttrInt(a, "end", -1))
	}
	return nil, fmt.Errorf("%w: parity op %q", gotorch.ErrShapeMismatch, op)
}

// T32 narrows a float64 scalar attribute to float32 (DType conversion).
func T32(v float64) float32 { return float32(v) }

func T(v float64) float32 { return float32(v) }

// reduceDim maps {dim, keepdim} attrs onto Sum/Mean (dims variadic, dims
// dropped; keepdim handled by the caller reshaping after — see below).
func reduceDim(x *gotorch.Tensor[float32], a map[string]any, f func(...int) (*gotorch.Tensor[float32], error)) (*gotorch.Tensor[float32], error) {
	dim, has := a["dim"]
	keep, _ := a["keepdim"].(bool)
	if !has || dim == nil {
		out, err := f()
		if err != nil || !keep {
			return out, err
		}
		return out.Reshape(onesShape(x.Shape())...)
	}
	dims := AttrInts(map[string]any{"d": dim}, "d")
	out, err := f(dims...)
	if err != nil || !keep {
		return out, err
	}
	// keepdim: reinsert size-1 dims at the reduced positions.
	sizes := x.Shape()
	keepShape := make([]int, 0, len(sizes))
	drop := map[int]bool{}
	for _, d := range dims {
		dd := d
		if dd < 0 {
			dd += len(sizes)
		}
		drop[dd] = true
	}
	for i, s := range sizes {
		if drop[i] {
			keepShape = append(keepShape, 1)
		} else {
			keepShape = append(keepShape, s)
		}
	}
	return out.Reshape(keepShape...)
}

// reduceKeep covers amax/amin (dims []int, keepDims signature).
func reduceKeep(x *gotorch.Tensor[float32], a map[string]any, wantMax bool) (*gotorch.Tensor[float32], error) {
	dim, has := a["dim"]
	keep, _ := a["keepdim"].(bool)
	var dims []int
	if has && dim != nil {
		dims = AttrInts(map[string]any{"d": dim}, "d")
	}
	if wantMax {
		return x.Amax(dims, keep)
	}
	return x.Amin(dims, keep)
}

func onesShape(sizes []int) []int {
	out := make([]int, len(sizes))
	for i := range out {
		out[i] = 1
	}
	return out
}

// buildLeaves reconstructs base tensors from the blob and applies
// recipes. Returns the leaf tensors (name→tensor, requires-grad per spec)
// and the operator-level view tensors. GPU mode uploads leaves as resident
// grad leaves (NewLeafParam semantics via gpu-free hook path: Resident then
// SetRequiresGrad — mirrors gpu/conv_gpu_test.go).
// BuildLeavesForTest exposes leaf/view reconstruction for gpu-package pins.
func BuildLeavesForTest(t *testing.T, pr *Reader, c *Case, gpu bool) (map[string]*gotorch.Tensor[float32], map[string]*gotorch.Tensor[float32], map[string]*gotorch.Tensor[int64], error) {
	var res, fet func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	if gpu {
		res, fet = publicGPUHooks()
	}
	return buildLeaves(t, pr, c, fet, res)
}

func buildLeaves(t *testing.T, pr *Reader, c *Case, gpuFetch func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error), gpuResident func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)) (map[string]*gotorch.Tensor[float32], map[string]*gotorch.Tensor[float32], map[string]*gotorch.Tensor[int64], error) {
	t.Helper()
	views := map[string]*gotorch.Tensor[float32]{}
	leaves := map[string]*gotorch.Tensor[float32]{}
	idxs := map[string]*gotorch.Tensor[int64]{}
	// deterministic per-case order: leaves in inputs order (torch autograd
	// order matches; only the name→grad mapping matters for comparison).
	for i := range c.Inputs {
		spec := &c.Inputs[i]
		var base *gotorch.Tensor[float32]
		switch spec.Dtype {
		case "i64":
			data := pr.getI64(spec.Blob)
			it, err := gotorch.New(data, spec.Blob.Shape...)
			if err != nil {
				return nil, nil, nil, err
			}
			// idx inputs never leaf and carry no recipe in current golden
			// (schema: recipe applies to first input only); pass through.
			idxs[spec.Name] = it
			continue
		default:
			data := pr.getF32(spec.Blob)
			var err error
			base, err = gotorch.New(data, spec.Blob.Shape...)
			if err != nil {
				return nil, nil, nil, err
			}
		}
		if gpuResident != nil {
			// GPU path: resident grad leaf (real training shape per
			// gpu/conv_gpu_test.go), recipe views ride the resident base.
			r, err := gpuResident(base)
			if err != nil {
				return nil, nil, nil, err
			}
			base = r
		}
		if spec.Leaf {
			if err := base.SetRequiresGrad(true); err != nil {
				return nil, nil, nil, err
			}
			leaves[spec.Name] = base
		}
		v, err := BuildView(base, spec.Recipe)
		if err != nil {
			return nil, nil, nil, err
		}
		views[spec.Name] = v
	}
	// batch_norm buffers (rm/rv) must stay plain host tensors: gotorch
	// BatchNorm updates them in-place on host. Non-leaf inputs already
	// handled above (leaf=false resident upload would break the update).
	return views, leaves, idxs, nil
}

// checkTensor compares one got-vs-golden pair under the case tolerance.
func checkTensor(what, cid string, got *gotorch.Tensor[float32], ref []float32, c *Case) (float64, int, int, bool) {
	if got == nil {
		return 0, 0, -1, false
	}
	// shape-op 结果可能是非连续视图：Data() 返回存储序而非逻辑序，
	// 对拍前物化（数值恒等重排）。
	if !got.Impl.Contig {
		got = got.Contiguous()
	}
	gd := got.Data()
	if len(gd) != len(ref) {
		return 0, len(ref), -1, false
	}
	maxd, bad, first := eqTol(gd, ref, c.Tol.Rtol, c.Tol.Atol)
	return maxd, bad, first, bad == 0
}

// RunCase executes one case on one path and reports a failure detail.
func RunCase(t *testing.T, pr *Reader, c *Case, gpu bool) (failMsg string) {
	t.Helper()
	var gpuResident func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	var gpuFetch func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	if gpu {
		res, fet := publicGPUHooks()
		gpuResident, gpuFetch = res, fet
		if gpuResident == nil {
			return "SKIP: no gpu hooks"
		}
	}
	views, leaves, idxs, err := buildLeaves(t, pr, c, gpuFetch, gpuResident)
	if err != nil {
		return fmt.Sprintf("build: %v", err)
	}
	// batch_norm: buffers rm/rv (leaf=false) need host copies the kernel can
	// mutate; resident upload is skipped for them inside build (they arrive
	// non-resident on the GPU path too — hook dispatch handles host x with
	// resident operands; BN with resident x carries buffers through the
	// nn module path, so for BN the GPU run pins x resident only).
	out, opErr := RunOp(c.Op, views, idxs, c)
	if opErr != nil {
		var leafSwap ErrEmbeddingLeaf
		if errors.As(opErr, &leafSwap) {
			// padding embedding：梯度节点 = 模块 weight；换对拍叶子。
			leaves["w"] = leafSwap.weight
		} else if gpu && (strings.Contains(opErr.Error(), "resident tensor in CPU") ||
			strings.Contains(opErr.Error(), "op unsupported on GPU") ||
			strings.Contains(opErr.Error(), "no dilation support")) {
			// GPU 支持边界如实上报：算子无 GPU hook（或 hook 不覆盖该
			// 形状），驻留链不可持续——skip（红线：不静默换 CPU 值充数，
			// GPU 列只收 hook 覆盖内算子的真实对拍）。
			return fmt.Sprintf("SKIP: %v", opErr)
		} else {
			return fmt.Sprintf("forward: %v", opErr)
		}
	}
	// seed = ones (torch autograd.grad grad_outputs=ones_like)
	seed, err := gotorch.Ones[float32](out.Shape()...)
	if err != nil {
		return fmt.Sprintf("seed: %v", err)
	}
	if gpu {
		if r, err := gpuResident(seed); err != nil {
			return fmt.Sprintf("seed resident: %v", err)
		} else {
			seed = r
		}
	}
	if err := out.Backward(seed); err != nil {
		return fmt.Sprintf("backward: %v", err)
	}
	// forward compare
	ref := pr.getF32(c.Output)
	// forward 对拍容差带 = max(class tol, 案例噪声带峰值)：noise_band 按
	// 输入名标注梯度噪声，同一算子/几何的前向重排噪声同量级（real 档
	// 640² conv 实测 5e-4 vs class atol 1e-5；无 band 案例回退 class）。
	tolOut := *c
	tolOut.Tol = c.Tol
	for _, nb := range c.NoiseBand {
		if nb > tolOut.Tol.Atol {
			tolOut.Tol.Atol = nb
		}
	}
	if outF, err := toHost(t, out, gpuFetch); err != nil {
		return fmt.Sprintf("fetch out: %v", err)
	} else if maxd, bad, first, ok := checkTensor("out", c.ID, outF, ref, &tolOut); !ok {
		return fmt.Sprintf("out: %d/%d over tol maxd=%g first=%d", bad, len(ref), maxd, first)
	}
	// aux (batch_norm running buffers, mutated in place by the forward;
	// golden blob = pre-update 值、aux = post-update（P1 618edff 修复
	// 后语义），views 持有的 buffer 在 forward 后即含更新值，直接对拍）
	auxName := map[string]string{"running_mean": "rm", "running_var": "rv"}
	for name, rec := range c.Aux {
		inName := auxName[name]
		buf := views[inName]
		if buf == nil || buf.Impl.Dev != nil {
			return fmt.Sprintf("aux %s: buffer not host", name)
		}
		if maxd, bad, first, ok := checkTensor("aux."+name, c.ID, buf, pr.getF32(rec), c); !ok {
			return fmt.Sprintf("aux.%s: %d/%d over tol maxd=%g first=%d", name, bad, rec.Nbytes/4, maxd, first)
		}
	}
	// grads per leaf
	for name, rec := range c.Grads {
		leaf := leaves[name]
		if leaf == nil {
			return fmt.Sprintf("grad %s: leaf missing", name)
		}
		g := leaf.Grad()
		if g == nil {
			return fmt.Sprintf("grad %s: nil", name)
		}
		gh, err := toHost(t, g, gpuFetch)
		if err != nil {
			return fmt.Sprintf("fetch grad %s: %v", name, err)
		}
		// 容差 = max(class tol, case.noise_band[name])——P1 以 torch 双
		// 内核序自差实测写入（f32 参考在大和相关求和上的重排噪声带，
		// 见 parity_schema；无 band 回退 class 容差）。
		tol := c.Tol
		if nb, ok := c.NoiseBand[name]; ok && nb > tol.Atol {
			tol.Atol = nb
		}
		tolCase := *c
		tolCase.Tol = tol
		if maxd, bad, first, ok := checkTensor("grad."+name, c.ID, gh, pr.getF32(rec), &tolCase); !ok {
			return fmt.Sprintf("grad.%s: %d/%d over tol maxd=%g first=%d", name, bad, rec.Nbytes/4, maxd, first)
		}
	}
	return ""
}

// toHost pulls a tensor to host memory on either path.
func toHost(t *testing.T, x *gotorch.Tensor[float32], gpuFetch func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)) (*gotorch.Tensor[float32], error) {
	t.Helper()
	if x.Impl.Dev == nil {
		return x, nil
	}
	if gpuFetch == nil {
		return nil, fmt.Errorf("resident tensor without gpu fetch hook")
	}
	return gpuFetch(x)
}

// publicGPUHooks resolves the gpu package's Resident/Fetch via the public
// hook registry (gpu init populates GPUHook; this package cannot import gpu
// — the hook struct carries the H2D/D2H channels).
func publicGPUHooks() (func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error), func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)) {
	h := gotorch.GPUHook
	if h == nil || h.ResidentFromHost == nil || h.FetchToHost == nil {
		return nil, nil
	}
	return h.ResidentFromHost, h.FetchToHost
}

// TierEnabled: probe always; mid/real under PARITY_FULL=1.
func TierEnabled(tier string) bool {
	if tier == "probe" {
		return true
	}
	return os.Getenv("PARITY_FULL") == "1"
}

// Families is the sweep order (schema family 列表)。
var Families = []string{"unary", "binary", "reduce", "softmax", "batchnorm",
	"conv2d", "conv_transpose", "pool", "upsample", "matmul", "embedding", "shape"}

// Sweep runs the golden scan for both paths under t. gpuPath controls whether
// the resident chain is exercised (hook registry populated → enabled).
func Sweep(t *testing.T, gpuPath bool) {
	t.Helper()
	dir := GoldenDir(t)
	for _, family := range Families {
		pr := Open(t, dir, family)
		for i := range pr.meta.Cases {
			c := &pr.meta.Cases[i]
			if !TierEnabled(c.Tier) {
				continue
			}
			paths := []bool{false}
			if gpuPath {
				paths = append(paths, true)
			}
			for _, gpu := range paths {
				pathName := "cpu"
				if gpu {
					pathName = "gpu"
				}
				t.Run(c.ID+"/"+pathName, func(t *testing.T) {
					if msg := RunCase(t, pr, c, gpu); msg != "" {
						if strings.HasPrefix(msg, "SKIP") {
							t.Skip(msg)
						}
						t.Fatalf("%s [%s]: %s", c.ID, pathName, msg)
					}
				})
			}
		}
	}
}
