#!/usr/bin/env python3
"""st_verify_go_saves.py — safetensors.torch.load_file each SaveST-produced
file and compare bit-exactly against go_expect.json (dtype, shape, raw IEEE
or uint16 bits); safe_open cross-checks metadata. Prints a PASS/FAIL line.

Usage: gotorch-py3 st_verify_go_saves.py <outdir>/go_expect.json <outdir>
"""
import json, struct, sys
import torch
import safetensors.torch as stt
from safetensors import safe_open

expect = json.load(open(sys.argv[1]))
outdir = sys.argv[2]
fails = []
total = 0

def bits_of(t):
    flat = t.contiguous().reshape(-1)
    if t.dtype == torch.float32:
        return ["%08x" % (x & 0xFFFFFFFF) for x in flat.view(torch.int32).tolist()]
    if t.dtype == torch.float64:
        return ["%016x" % (x & (2**64 - 1)) for x in flat.view(torch.int64).tolist()]
    if t.dtype == torch.int64:
        return [str(int(v)) for v in flat.tolist()]
    if t.dtype == torch.bool:
        return ["1" if b else "0" for b in flat.tolist()]
    if t.dtype == torch.float16:
        return ["%04x" % (v & 0xFFFF) for v in flat.view(torch.int16).tolist()]
    if t.dtype == torch.bfloat16:
        return ["%04x" % (v & 0xFFFF) for v in flat.view(torch.uint16).tolist()]
    raise ValueError(t.dtype)

for fname, spec in expect["files"].items():
    path = f"{outdir}/{fname}"
    loaded = stt.load_file(path)
    with safe_open(path, framework="pt") as f:
        meta = f.metadata()
        keys = sorted(f.keys())
    if meta != spec["metadata"]:
        fails.append(f"{fname}: metadata {meta}, want {spec['metadata']}")
    want_keys = sorted(spec["entries"].keys())
    if keys != want_keys:
        fails.append(f"{fname}: safe_open keys {keys}, want {want_keys}")
    if "__metadata__" in loaded:
        fails.append(f"{fname}: load_file leaked __metadata__")
    for key, node in spec["entries"].items():
        total += 1
        name = f"{fname}:{key}"
        if key not in loaded:
            fails.append(f"{name}: missing entry")
            continue
        t = loaded[key]
        if str(t.dtype)[6:] != node["dtype"]:
            fails.append(f"{name}: dtype {t.dtype}, want {node['dtype']}")
        if list(t.shape) != node["size"]:
            fails.append(f"{name}: shape {list(t.shape)}, want {node['size']}")
        if bits_of(t) != node["bits"]:
            fails.append(f"{name}: bits differ\n  got  {bits_of(t)}\n  want {node['bits']}")

print(f"== SaveST -> safetensors.torch.load_file: {total - len(fails)}/{total} entries bit-exact PASS")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)
