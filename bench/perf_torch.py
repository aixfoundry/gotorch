# 五方性能对比的 PyTorch 侧（形状/迭代数与 gotorch bench/perf 严格一致）。
# 用法：perf_torch.py <cpu|cuda>
import sys
import time
import torch

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.manual_seed(7)


def bench(name, iters, step):
    # 预热（GPU 触发 JIT/内存池；CPU 触发线程池）
    step()
    if dev == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        last = step()
    if dev == "cuda":
        torch.cuda.synchronize()
    elif isinstance(last, torch.Tensor):
        _ = float(last.flatten()[0])
    per = (time.perf_counter() - start) / iters * 1000
    print(f"{name:<14} {per:9.3f} ms/iter ({iters} iters)")


# matmul
a = torch.randn(2048, 2048, device=dev)
b = torch.randn(2048, 2048, device=dev)
bench("matmul", 20, lambda: a @ b)

# elementwise add
a = torch.randn(4096, 4096, device=dev)
b = torch.randn(4096, 4096, device=dev)
bench("elemwise-add", 100, lambda: a + b)

# softmax 行
a = torch.randn(4096, 1024, device=dev)
bench("softmax", 50, lambda: torch.softmax(a, dim=-1))

# conv2d fwd
conv = torch.nn.Conv2d(64, 64, 3, stride=1, padding=1, bias=True).to(dev)
x = torch.randn(16, 64, 56, 56, device=dev)
bench("conv2d-fwd", 10, lambda: conv(x))

# mlp fwd+bwd
mlp = torch.nn.Sequential(
    torch.nn.Linear(4096, 2048),
    torch.nn.ReLU(),
    torch.nn.Linear(2048, 1024),
).to(dev)
x = torch.randn(32, 4096, device=dev, requires_grad=True)
seed = torch.ones(32, 1024, device=dev)
bench("mlp-fwd-bwd", 20, lambda: (lambda o: o.backward(seed))(mlp(x)))
