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


def main():
    path, feeds = sys.argv[1], json.loads(sys.argv[2])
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
    ref_path = os.environ.get("GOTORCH_REF")
    if not ref_path:
        print("OK no-ref", end="")
        return
    ref = np.load(ref_path)
    got = outs[0]

    if got.shape != ref.shape:
        print("FAIL shape %s vs %s" % (got.shape, ref.shape), end="")
        sys.exit(1)
    denom = np.maximum(np.abs(ref).max(), 1e-8)
    rel = np.abs(got - ref).max() / denom
    tol = float(os.environ.get("GOTORCH_TOL", "1e-5"))
    if rel > tol:
        print("FAIL rel=%.3e" % rel, end="")
        sys.exit(1)
    print("OK rel=%.3e" % rel, end="")


if __name__ == "__main__":
    main()
