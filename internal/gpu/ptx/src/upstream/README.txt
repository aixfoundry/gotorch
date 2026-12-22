Upstream CUDA sources for the snapshotted PTX modules.

Source: github.com/gomlx/compute-cuda v0.1.10 (kernels/gomlx/*.cu)
License: Apache-2.0 (see upstream LICENSE; attribution preserved in
internal/gpu/ptx/ptx.go).

These are vendored verbatim so every embedded gen_*.ptx is traceable to
an in-repo .cu generation source. They are NOT embedded into the binary —
only the generated .ptx files are (see go:generate in generate.go).

Regeneration (needs nvcc 12.x, compute_75 target):

  go generate ./internal/gpu/ptx

Note: the committed snapshot .ptx files are the upstream build
(nvvm CL-34097967, .version 8.4). Regenerating locally produces
.version 8.0 artifacts — run the full GPU test suite if you swap them.
