#!/usr/bin/env python3
"""verify_go_saves.py — torch.load each SavePT-produced file and compare
bit-exactly against go_expect.json (dtype, shape, stride, storage_offset,
raw IEEE bits, scalars). Prints one PASS/FAIL line per entry."""
import json, math, struct, sys
import torch

DTYPE = {"float32": torch.float32, "float64": torch.float64,
         "int64": torch.int64, "bool": torch.bool}


def bits_of(t):
    """Raw bit patterns of logical values as python ints."""
    flat = t.contiguous().reshape(-1)
    if t.dtype == torch.float32:
        return [x & 0xFFFFFFFF for x in flat.view(torch.int32).tolist()]
    if t.dtype == torch.float64:
        return [x & (2**64 - 1) for x in flat.view(torch.int64).tolist()]
    if t.dtype == torch.int64:
        return flat.tolist()
    if t.dtype == torch.bool:
        return [1 if b else 0 for b in flat.tolist()]
    raise ValueError(t.dtype)


def cmp_tensor(name, t, node, fails):
    if not torch.is_tensor(t):
        fails.append(f"{name}: not a tensor ({type(t)})")
        return
    if str(t.dtype)[6:] != node["dtype"]:
        fails.append(f"{name}: dtype {t.dtype}, want {node['dtype']}")
    if list(t.shape) != node["size"]:
        fails.append(f"{name}: shape {list(t.shape)}, want {node['size']}")
    if list(t.stride()) != node["stride"]:
        fails.append(f"{name}: stride {list(t.stride())}, want {node['stride']}")
    if t.storage_offset() != node["offset"]:
        fails.append(f"{name}: offset {t.storage_offset()}, want {node['offset']}")
    if node["dtype"] == "int64":
        want = [int(b) for b in node["bits"]]
    elif node["dtype"] == "bool":
        want = [int(b) for b in node["bits"]]
    else:
        want = [int(b, 16) for b in node["bits"]]
    if bits_of(t) != want:
        fails.append(f"{name}: bits differ\n  got  {bits_of(t)}\n  want {want}")


def cmp_node(name, v, node, fails):
    kind = node["t"]
    if kind == "tensor":
        cmp_tensor(name, v, node, fails)
    elif kind == "str":
        if v != node["v"]:
            fails.append(f"{name}: {v!r} != {node['v']!r}")
    elif kind == "int":
        if int(v) != int(node["v"]):
            fails.append(f"{name}: {v!r} != int {node['v']}")
    elif kind == "float":
        if not isinstance(v, float) or struct.pack(">d", v) != struct.pack(">Q", int(node["bits"], 16)):
            fails.append(f"{name}: {v!r} != float bits {node['bits']}")
    elif kind == "bool":
        if v is not node["v"]:
            fails.append(f"{name}: {v!r} != bool {node['v']}")
    elif kind == "none":
        if v is not None:
            fails.append(f"{name}: {v!r} != None")
    elif kind == "list":
        if not isinstance(v, list) or len(v) != len(node["items"]):
            fails.append(f"{name}: list {type(v)} len mismatch")
            return
        for i, (vv, nn) in enumerate(zip(v, node["items"])):
            cmp_node(f"{name}[{i}]", vv, nn, fails)
    elif kind == "map":
        if not isinstance(v, dict):
            fails.append(f"{name}: map {type(v)}")
            return
        for k, nn in node["entries"].items():
            if k not in v:
                fails.append(f"{name}: missing key {k}")
            else:
                cmp_node(f"{name}.{k}", v[k], nn, fails)


def main():
    expect = json.load(open(sys.argv[1]))
    fails = []
    total = 0
    for fname, spec in expect["files"].items():
        loaded = torch.load(sys.argv[2] + "/" + fname, weights_only=False)
        for key, node in spec["entries"].items():
            total += 1
            name = f"{fname}:{key}"
            if key not in loaded:
                fails.append(f"{name}: missing entry")
                continue
            cmp_node(name, loaded[key], node, fails)
    print(f"== SavePT -> torch.load: {total - len(fails)}/{total} entries bit-exact PASS")
    for f in fails:
        print("FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
