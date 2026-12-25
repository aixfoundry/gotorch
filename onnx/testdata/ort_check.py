#!/usr/bin/env python3
"""onnx.checker + onnxruntime acceptance runner for gotorch exports.

Usage: ort_check.py <model.onnx> <feeds-json> [input.npy ...]
  feeds-json: {"input_name": [dims...], ...}; every input_i (graph order)
  is read from inputs_<i>.npy next to the model when present, else filled
  with deterministic pseudo-random values. GOTORCH_REF=<npy> compares ORT
  output 0 against that array (rel ≤ 1e-5 → "OK rel=…").
"""
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort


def check_one(path, feeds, ref_path):
    m = onnx.load(path)
    onnx.checker.check_model(m)
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    base = os.path.dirname(path)
    rng = np.random.default_rng(42)
    feed = {}
    for i, (name, dims) in enumerate(feeds.items()):
        npy = os.path.join(base, "input_%d.npy" % i)
        if os.path.exists(npy):
            feed[name] = np.load(npy)
        else:
            feed[name] = rng.standard_normal(dims).astype(np.float32)
    outs = sess.run(None, feed)
    if not ref_path:
        return "OK no-ref"
    ref = np.load(ref_path)
    got = outs[0]
    if got.shape != ref.shape:
        return "FAIL shape %s vs %s" % (got.shape, ref.shape)
    denom = np.maximum(np.abs(ref).max(), 1e-8)
    rel = np.abs(got - ref).max() / denom
    tol = float(os.environ.get("GOTORCH_TOL", "1e-5"))
    if rel > tol:
        return "FAIL rel=%.3e" % rel
    return "OK rel=%.3e" % rel


def serve():
    # 常驻模式：每行 "path\tfeeds_json\tref_path"，逐行回显结果。
    # import onnxruntime 只做一次（逐用例 spawn 的启动成本是主要耗时）。
    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t")
        path, feeds = parts[0], json.loads(parts[1])
        ref_path = parts[2] if len(parts) > 2 else ""
        try:
            res = check_one(path, feeds, ref_path)
        except Exception as e:  # noqa: BLE001 — 回显给 Go 侧断言失败
            res = "FAIL err: %s" % e
        sys.stdout.write(res + "\n")
        sys.stdout.flush()


def main():
    if sys.argv[1] == "--serve":
        serve()
        return
    path, feeds = sys.argv[1], json.loads(sys.argv[2])
    ref_path = os.environ.get("GOTORCH_REF") or ""
    res = check_one(path, feeds, ref_path)
    print(res, end="")
    if res.startswith("FAIL"):
        sys.exit(1)


if __name__ == "__main__":
    main()
