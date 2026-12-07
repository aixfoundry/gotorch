#!/usr/bin/env python3
"""从 PyTorch native_functions.yaml 生成 docs/reference/ops.md 算子对照清单。

用法:
    python3 docs/tools/gen_op_list.py /path/to/pytorch

仅用标准库；行级解析（native_functions.yaml 中 `- func:` 的 schema 恒为单行）。
输出: docs/reference/ops.md（覆盖）。
"""
import re
import sys
from collections import OrderedDict
from pathlib import Path

FUNC = re.compile(r'^\s*-\s*func:\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)\s*\(')

# 规则按序匹配，先具体后一般；未命中任何规则的名字归入「逐元素/数学」。
RULES = [
    (r'^_',                                    '内部/私有（通常不转录）'),
    (r'quantized',                             '量化（不做，仅清单）'),
    (r'(_c10d|_allreduce|all_reduce|all_gather|all_to_all|broadcast|reduce_scatter|send|recv|_ nn)', '分布式（不做，仅清单）'),
    (r'^sparse|^_?sparse',                     '稀疏（后置阶段）'),
    (r'^special',                              '特殊数学函数 (torch.special)'),
    (r'^(fft_|stft|istft)',                    '谱变换 FFT'),
    (r'^linalg_|^(cholesky|svd|eig|eigh|eigvals|qr|solve|lstsq|lu|matrix_|cholesky|triangular|geqrf|orgqr|ormqr|householder|cumprod)', '线性代数'),
    (r'loss|nll|kl_div|cosine_embedding|triplet|margin', '损失函数'),
    (r'^(conv|pool|adaptive_|upsample|interpolate|unfold|fold|pad|dropout|embedding|relu|gelu|silu|selu|mish|softplus|softmax|log_softmax|sigmoid|hardsigmoid|tanhshrink|softshrink|hardshrink|softmin|rnn|lstm|gru|batch_norm|group_norm|instance_norm|layer_norm|local_response_norm|linear|bilinear|one_hot|pixel|feature_alpha|multi_head|scaled_dot)', 'NN 层/激活/归一化'),
    (r'^(rand|randn|randint|randperm|random_|uniform_|normal|poisson|multinomial|bernoulli|geometric|exponential|cauchy|log_normal|manual_seed|get_rng_state|set_rng_state|initial_seed|Generator)', '随机数生成'),
    (r'^(empty|zeros|ones|full|arange|range|linspace|logspace|eye|tensor|scalar|as_tensor|new_|_like|like|from|clone|detach|copy|to|item|dict|list|tuple|stack|hstack|vstack|dstack|cat|concat|complex|real|imag|polar)', '创建/组合'),
    (r'^(eq|ne|lt|le|gt|ge|logical|bitwise|not_|is_|isclose|isin|signbit|where|masked|allclose|equal|count_nonzero|nonzero|argsort)', '比较/逻辑/掩码'),
    (r'^(view|reshape|permute|transpose|swap|moveaxis|squeeze|unsqueeze|expand|narrow|select|index|slice|split|chunk|unbind|gather|scatter|take|repeat|tile|roll|flip|rot90|diagonal|diag|tril|triu|as_strided|flatten|unflatten|unfold|fold|resolve|_make|alias|contiguous|set_|resize|_flat|flat)', '形状/索引/视图'),
    (r'^(sum|mean|prod|std|var|norm|amax|amin|argmax|argmin|max|min|mode|median|kthvalue|topk|sort|msort|cumsum|cumprod|cummax|cummin|logcumsumexp|histc|histogram|bincount|bucketize|digitize|unique|all|any)', '归约/统计'),
]


def categorize(name):
    base = name.split('.')[0]
    for pat, cat in RULES:
        if re.search(pat, base):
            return cat
    return '逐元素/数学（默认）'


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    root = Path(sys.argv[1])
    yaml = root / 'aten/src/ATen/native/native_functions.yaml'
    ops = sorted({m.group(1) for line in yaml.open(encoding='utf-8')
                  if (m := FUNC.match(line))})

    groups = OrderedDict()
    for op in ops:
        groups.setdefault(categorize(op), []).append(op)

    out = Path(__file__).resolve().parent.parent / 'reference' / 'ops.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8') as f:
        f.write('# PyTorch 算子全量对照清单\n\n')
        f.write(f'> 生成自 `{yaml.relative_to(root)}`（本地快照），共 **{len(ops)}** 个算子（含 overload）。\n')
        f.write(f'> 重新生成：`python3 docs/tools/gen_op_list.py <pytorch仓库路径>`。\n')
        f.write('> 勾选表示 gotorch 已实现并通过数值对照。类别为启发式分组，仅供排期参考。\n\n')
        for cat, names in sorted(groups.items(),
                                 key=lambda kv: kv[0].startswith('内部/私有')):
            f.write(f'## {cat}（{len(names)}）\n\n')
            for n in names:
                f.write(f'- [ ] `aten::{n}`\n')
            f.write('\n')
    print(f'{len(ops)} ops -> {out}')
    for cat, names in groups.items():
        print(f'  {len(names):5d}  {cat}')


if __name__ == '__main__':
    main()
