#!/usr/bin/env python3
"""fixture_gen.py — generate the CI fixture st_mixed.safetensors with real
safetensors.torch.save_file and print the bit-level expectations the Go test
pins against. Run with the wrapper python from testdata/st_interop:
  gotorch-py3 fixture_gen.py <repo>/testdata
"""
import json, struct, sys
import torch
import safetensors.torch as stt

OUT = sys.argv[1]

cases = {}
cases["f32"] = torch.tensor([[1.5, -2.25], [float("nan"), float("inf")]], dtype=torch.float32)
cases["f64"] = torch.tensor([float.fromhex("0x1.921fb54442d18p+1"), -0.0, 1e-300], dtype=torch.float64)
cases["f16"] = torch.tensor([1.5, -2.25, 65504.0, float("-inf")], dtype=torch.float16)
cases["bf16"] = torch.tensor([1.5, -2.25, 1e-40], dtype=torch.bfloat16)
cases["i64"] = torch.tensor([1, -2, 2 ** 62], dtype=torch.int64)
cases["b"] = torch.tensor([True, False, True, True], dtype=torch.bool)
cases["empty"] = torch.zeros(0, dtype=torch.float32)
cases["z"] = torch.tensor(3.5, dtype=torch.float32)
stt.save_file(cases, f"{OUT}/st_mixed.safetensors", metadata={"format": "pt"})

def f32bits(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]

def f64bits(x):
    return "0x%016x" % struct.unpack("<Q", struct.pack("<d", x))[0]

for name, t in cases.items():
    flat = t.contiguous().reshape(-1)
    dt = str(t.dtype)[6:]
    if dt in ("float16", "bfloat16"):
        bits = ["0x%04x" % (v & 0xFFFF) for v in flat.view(torch.int16 if dt == "float16" else torch.uint16).tolist()]
    elif dt == "float32":
        bits = [f32bits(v) for v in flat.tolist()]
    elif dt == "float64":
        bits = [f64bits(v) for v in flat.tolist()]
    elif dt == "int64":
        bits = [str(int(v)) for v in flat.tolist()]
    else:
        bits = ["1" if v else "0" for v in flat.tolist()]
    print(f'{{"{name}", {{"{dt}"}}}}, // shape {list(t.shape)} bits {bits}')

with open(f"{OUT}/st_mixed.safetensors", "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
print("header keys:", list(hdr.keys()))
print("metadata:", hdr.get("__metadata__"))
