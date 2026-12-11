#!/usr/bin/env python3
"""save_gen.py — torch.save a battery of objects (both zip and legacy
formats) into outdir, and emit two expectation files:
  torch_expect.json  what torch.load must return (torch semantics)
  go_expect.json     what LoadPT must return (f16/bf16 widen to f32)
Usage: gotorch-py3 save_gen.py <outdir>"""
import json, math, os, struct, sys
import torch

OUT = sys.argv[1]

def f32bits(x):
    return format(struct.unpack("<I", struct.pack("<f", x))[0], "08x")

def tensor_node(t, go_semantics=False):
    """Schema node for a torch tensor; go_semantics widens f16/bf16 to f32."""
    t = t.detach()
    flat = t.contiguous().reshape(-1)
    dt = str(t.dtype)[6:]
    if go_semantics and dt in ("float16", "bfloat16"):
        flat = flat.float()
        dt = "float32"
    if dt == "float32":
        bits = [f32bits(v) for v in flat.tolist()]
    elif dt == "float64":
        bits = [format(struct.unpack("<Q", struct.pack("<d", v))[0], "016x") for v in flat.tolist()]
    elif dt == "int64":
        bits = [str(int(v)) for v in flat.tolist()]
    elif dt == "bool":
        bits = ["1" if v else "0" for v in flat.tolist()]
    elif dt == "float16":
        bits = [format(v & 0xFFFF, "04x") for v in flat.view(torch.int16).tolist()]
    elif dt == "bfloat16":
        bits = [format(v, "04x") for v in flat.view(torch.uint16).tolist()]
    else:
        raise ValueError(dt)
    return {"t": "tensor", "dtype": dt, "size": list(t.shape),
            "stride": list(t.stride()), "offset": t.storage_offset(), "bits": bits}

def scalar(v):
    if v is None:
        return {"t": "none"}
    if isinstance(v, bool):
        return {"t": "bool", "v": v}
    if isinstance(v, int):
        return {"t": "int", "v": str(v)}
    if isinstance(v, float):
        return {"t": "float", "bits": format(struct.unpack("<Q", struct.pack("<d", v))[0], "016x")}
    if isinstance(v, str):
        return {"t": "str", "v": v}
    if isinstance(v, list):
        return {"t": "list", "items": [scalar(x) for x in v]}
    if isinstance(v, dict):
        return {"t": "map", "entries": {k: scalar(x) for k, x in v.items()}}
    raise ValueError(type(v))

torch.manual_seed(3)
cases = {}
cases["torch_f32.pt"] = {"x": torch.tensor([[1.5, -2.25], [float("nan"), float("inf")]], dtype=torch.float32)}
cases["torch_f64.pt"] = {"x": torch.tensor([math.pi, -0.0, 1e-300], dtype=torch.float64)}
cases["torch_i64.pt"] = {"x": torch.tensor([-1, 2, 2**40, 255, 65536], dtype=torch.int64)}
cases["torch_bool.pt"] = {"x": torch.tensor([True, False], dtype=torch.bool)}
cases["torch_f16.pt"] = {"h": torch.tensor([1.0, 2.5, -0.75, 6.1e-5], dtype=torch.float16)}
cases["torch_bf16.pt"] = {"bf": torch.tensor([0.1, -3.5], dtype=torch.bfloat16)}
cases["torch_dim0.pt"] = {"z": torch.tensor(3.14, dtype=torch.float64),
                          "i": torch.tensor(-7, dtype=torch.int64)}
cases["torch_empty.pt"] = {"e": torch.empty(2, 0, dtype=torch.float32)}
base = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
cases["torch_views.pt"] = {"tr": base.t(), "sl": base.flatten()[1:5],
                           "ex": torch.tensor([7.0, 8.0]).expand(4, 2),
                           "row": base[1:]}
cases["torch_state.pt"] = {"weight": torch.randn(2, 3), "bias": torch.randn(2), "epoch": 5}
cases["torch_nested.pt"] = {"cfg": {"lr": 0.001, "flags": [True, False], "name": "net"},
                            "groups": [[1, 2], [3.5], ["s", None]],
                            "big": 2**62, "neg": -3, "uni": "héllo→ψ"}
cases["torch_proto5.pt"] = {"x": torch.tensor([1.0, 2.0]), "y": "-meta"}
# saved at pickle protocol 5 (FRAME / MEMOIZE / SHORT_BINUNICODE opcodes)

def save_zip(name, obj):
    torch.save(obj, os.path.join(OUT, name), pickle_protocol=5)

def save_legacy(name, obj):
    torch.save(obj, os.path.join(OUT, name), _use_new_zipfile_serialization=False)

files = {}
for name, obj in cases.items():
    save_zip(name, obj)
    files[name] = obj

# legacy pre-1.6 format (read-only support)
lg = {"x": torch.tensor([1.5, 2.5]), "y": torch.arange(4)[2:]}
save_legacy("torch_legacy.pt", lg)
files["torch_legacy.pt"] = lg

torch_expect, go_expect = {}, {}
for name, obj in files.items():
    torch_expect[name] = {"entries": {k: (tensor_node(v) if torch.is_tensor(v) else scalar(v))
                                      for k, v in obj.items()}}
    go_expect[name] = {"entries": {k: (tensor_node(v, go_semantics=True) if torch.is_tensor(v) else scalar(v))
                                   for k, v in obj.items()}}

json.dump({"files": torch_expect}, open(os.path.join(OUT, "torch_expect.json"), "w"), indent=1)
json.dump({"files": go_expect}, open(os.path.join(OUT, "go_expect.json"), "w"), indent=1)
print("wrote", len(files), "torch pt files to", OUT)
