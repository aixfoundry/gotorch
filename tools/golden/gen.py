#!/usr/bin/env python3
"""E3 golden 生成器：真 torch oracle → testdata/golden/*.json。

用法（torch 2.4.0+cu121 wrapper）：
  /home/pana/.local/share/gotorch-pylibs/gotorch-py3 tools/golden/gen.py
  # 只重算部分域：
  /home/pana/.local/share/gotorch-pylibs/gotorch-py3 tools/golden/gen.py poly loss conv

幂等：固定 seed（每域硬编码），重跑 byte-diff 为空。schema 沿
testdata/float16_pins.json 结构先例：meta{op,dtype,oracle,seed,gen_args}
+ inputs + outputs + gradients（d(sum out)/d leaf；oracle forward-only 时
为 null，如 torch 2.4 chebyshev 全族无 grad_fn）。
"""
import json
import sys
from pathlib import Path

import torch

ORACLE = f"torch {torch.__version__}"
OUT = Path(__file__).resolve().parents[2] / "testdata" / "golden"

F64 = torch.float64
F32 = torch.float32


def dump(path, cases):
    text = json.dumps({"cases": cases}, indent=1, sort_keys=False) + "\n"
    path.write_text(text)


def tens(t):
    return {"shape": list(t.shape), "data": t.detach().double().flatten().tolist()}


def grads_of(out, leaves):
    """d(sum out)/d leaf per leaf（标量 out 等价 autograd.grad(out)）。"""
    gs = torch.autograd.grad(out.sum(), leaves, allow_unused=True)
    return {lf._golden_name: tens(g) for lf, g in zip(leaves, gs) if g is not None}


def leaf(t, name):
    t.requires_grad_(True)
    t._golden_name = name
    return t


def case(op, dtype, seed, gen_args, inputs, output, gradients):
    return {
        "meta": {"op": op, "dtype": dtype, "oracle": ORACLE, "seed": seed, "gen_args": gen_args},
        "inputs": inputs,
        "outputs": {"out": tens(output)},
        "gradients": gradients,
    }


# --- special 多项式域 ----------------------------------------------------

def gen_poly():
    torch.manual_seed(101)
    cases = []
    for op, fn in [("chebyshev_polynomial_t", torch.special.chebyshev_polynomial_t),
                   ("chebyshev_polynomial_u", torch.special.chebyshev_polynomial_u),
                   ("shifted_chebyshev_polynomial_u", torch.special.shifted_chebyshev_polynomial_u)]:
        for n in (3, 6):
            for dt in (F64, F32):
                x = torch.rand(6, dtype=dt) * 1.6 - 0.8  # (−0.8, 0.8)：远离 ±1 折点
                y = fn(x, n)
                cases.append(case(f"special.{op}", str(dt).replace("torch.", ""), 101,
                                  {"n": n}, {"x": tens(x)}, y, None))  # torch 2.4 前向无 grad_fn
    # 梯度 case：poly 域同族可微算子 special.expit（sigmoid；torch 2.4 有
    # grad_fn），同 seed 输入对拍 forward + d(sum)/dx。
    x = leaf(torch.rand(8, dtype=F64) * 4 - 2, "x")
    y = torch.special.expit(x)
    cases.append(case("special.expit", "float64", 101, {}, {"x": tens(x)}, y,
                      grads_of(y, [x])))
    return cases


# --- loss 域 -------------------------------------------------------------

def gen_loss():
    torch.manual_seed(202)
    cases = []
    # CrossEntropy：forward + 对 logits 梯度（int64 target 非微分）。
    logits = leaf(torch.randn(4, 5, dtype=F64), "logits")
    tg = torch.tensor([2, 0, 4, 1])
    ce = torch.nn.functional.cross_entropy(logits, tg, reduction="mean")
    cases.append(case("mse-l1-ce.CrossEntropyLoss", "float64", 202,
                      {"reduction": "mean"}, {"logits": tens(logits), "target": tens(tg.double())},
                      ce, grads_of(ce, [logits])))
    # MSE + L1：reduction=sum 时对 input 与 target 双梯度（mean 在 f32 下）。
    a = leaf(torch.randn(3, 4, dtype=F64), "input")
    b = leaf(torch.randn(3, 4, dtype=F64), "target")
    mse = torch.nn.functional.mse_loss(a, b, reduction="sum")
    cases.append(case("mse-l1-ce.MseLoss", "float64", 202, {"reduction": "sum"},
                      {"input": tens(a), "target": tens(b)}, mse, grads_of(mse, [a, b])))
    af = leaf((torch.randn(3, 4, dtype=F32) * 0.5), "input")
    bf = leaf(torch.randn(3, 4, dtype=F32), "target")
    l1 = torch.nn.functional.l1_loss(af, bf, reduction="mean")
    cases.append(case("mse-l1-ce.L1Loss", "float32", 202, {"reduction": "mean"},
                      {"input": tens(af), "target": tens(bf)}, l1, grads_of(l1, [af, bf])))
    return cases


# --- conv 域 -------------------------------------------------------------

def gen_conv():
    torch.manual_seed(303)
    cases = []
    geom = [
        ("conv2d_basic", {"stride": 1, "padding": 0}, (1, 2, 5, 5), (3, 2, 3, 3), True),
        ("conv2d_stride_pad", {"stride": 2, "padding": 1}, (2, 3, 6, 6), (2, 3, 3, 3), False),
        ("conv2d_dilation", {"stride": 1, "padding": 1, "dilation": 2}, (1, 2, 7, 7), (4, 2, 3, 3), False),
    ]
    for name, args, xs, ws, with_bias in geom:
        x = leaf(torch.randn(*xs, dtype=F64), "x")
        w = leaf(torch.randn(*ws, dtype=F64), "weight")
        b = leaf(torch.randn(ws[0], dtype=F64), "bias") if with_bias else None
        y = torch.nn.functional.conv2d(x, w, b, **args)
        leaves = [x, w] + ([b] if b is not None else [])
        cases.append(case(f"conv.{name}", "float64", 303,
                          {**args, "groups": 1, "bias": with_bias}, {lf._golden_name: tens(lf) for lf in leaves},
                          y, grads_of(y, leaves)))
    return cases


DOMAINS = {"poly": gen_poly, "loss": gen_loss, "conv": gen_conv}


def main():
    want = sys.argv[1:] or list(DOMAINS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in want:
        dump(OUT / f"{name}.json", DOMAINS[name]())
        print(f"wrote {OUT / (name + '.json')}")


if __name__ == "__main__":
    main()
