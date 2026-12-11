#!/usr/bin/env python3
"""st_save_gen.py — safetensors.torch.save_file a battery of tensors into
outdir (metadata, empty/0-dim, unicode names, NaN/Inf/subnormals) and emit
go_expect.json in LoadST semantics: f16/bf16 widen losslessly to float32.

Usage: gotorch-py3 st_save_gen.py <outdir>
"""
import json, struct, sys
import torch
import safetensors.torch as stt

OUT = sys.argv[1]

def f32bits(x):
    return "%08x" % struct.unpack("<I", struct.pack("<f", x))[0]

def widen_bits(raw, dt):
    """f16/bf16 raw uint16 -> widened f32 bit pattern (exact)."""
    if dt == "float16":
        f = struct.unpack("<e", struct.pack("<H", raw))[0]  # IEEE half
    else:
        f = struct.unpack("<f", struct.pack("<I", raw << 16))[0]
    return f32bits(f)

def tensor_node(t, name):
    flat = t.contiguous().reshape(-1)
    dt = str(t.dtype)[6:]
    if dt in ("float16", "bfloat16"):
        view = torch.int16 if dt == "float16" else torch.uint16
        bits = [widen_bits(v & 0xFFFF, dt) for v in flat.view(view).tolist()]
        return {"t": "tensor", "dtype": "float32", "size": list(t.shape), "bits": bits}
    if dt == "float32":
        bits = [f32bits(v) for v in flat.tolist()]
    elif dt == "float64":
        bits = ["%016x" % struct.unpack("<Q", struct.pack("<d", v))[0] for v in flat.tolist()]
    elif dt == "int64":
        bits = [str(int(v)) for v in flat.tolist()]
    elif dt == "bool":
        bits = ["1" if v else "0" for v in flat.tolist()]
    else:
        raise ValueError(dt)
    return {"t": "tensor", "dtype": dt, "size": list(t.shape), "bits": bits}

files = {}

files["st_pt_basic.safetensors"] = ({
    "f32": torch.tensor([[1.5, -2.25], [3.0, 4.0]], dtype=torch.float32),
    "f64": torch.tensor([float.fromhex("0x1.921fb54442d18p+1"), -2.25], dtype=torch.float64),
    "f16": torch.tensor([1.5, -2.25, 65504.0, float("-inf")], dtype=torch.float16),
    "bf16": torch.tensor([1.5, -2.25, 1e-40], dtype=torch.bfloat16),
    "i64": torch.tensor([1, -2, 2**62], dtype=torch.int64),
    "b": torch.tensor([True, False, True, True], dtype=torch.bool),
    "z": torch.tensor(3.5, dtype=torch.float32),
    "empty": torch.zeros(0, dtype=torch.float32),
    "wéird ✓": torch.ones(2, dtype=torch.float32),
}, {"format": "pt", "model": "probe"})

files["st_pt_nan.safetensors"] = ({
    "f32": torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0], dtype=torch.float32),
    "f64": torch.tensor([float("nan"), float("-inf"), -0.0, 1e-300], dtype=torch.float64),
    "f16": torch.tensor([float("nan"), 65504.0, -0.0], dtype=torch.float16),
    "bf16": torch.tensor([float("nan"), -3.4e38, 1e-40], dtype=torch.bfloat16),
    "i64": torch.tensor([2**63 - 1, -(2**63)], dtype=torch.int64),
    "b": torch.tensor([False, True], dtype=torch.bool),
}, {"format": "pt"})

expect = {"files": {}}
for fname, (entries, meta) in files.items():
    stt.save_file(entries, f"{OUT}/{fname}", metadata=meta)
    expect["files"][fname] = {
        "metadata": meta,
        "entries": {k: tensor_node(v, k) for k, v in entries.items()},
    }

with open(f"{OUT}/go_expect.json", "w") as f:
    json.dump(expect, f, indent=1)
print("torch saves written to", OUT)
