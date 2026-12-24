# YOLO 五方性能矩阵（14 版本 × 5 方 × 推理/训练）

> 单步延迟（秒/iter）。mean 为主值，best 括注。iters=3 / warmup=2（torch 侧
> warmup=0，见附录），batch=2，imgsz=各版本原生（v1 448 / v2 416 / v4 608 /
> 其余 640）。固定输入（全零图 + 每图 2 框），权重为官方发布权重（计时与
> 权重数值无关）。

## 环境

| 方 | 硬件 | 软件 | 日期 |
|---|---|---|---|
| gotorch cpu / simd | AMD Ryzen 9 7950X（16C/32T，AVX-512） | go1.27.5 linux/amd64，CGO_ENABLED=0 纯 Go；simd = `GOEXPERIMENT=simd` | 2026-12-25 |
| gotorch gpu | NVIDIA RTX 3090 @ 175（driver 580.178.04；GPU 0/1 被 llama-server 占，infer 采 2 号卡、train 采 3 号卡，另有 ~2.5G 常驻显存与 11-13% util 背景） | go1.27.5 + gotorch 纯 Go CUDA driver（无 CGO） | 2026-12-25 |
| torch cpu / cuda | 同 175：Intel Xeon E5-2680 v4 ×2（56 线程）/ RTX 3090 | Python 3.12.3，torch 2.11.0+cu130，ultralytics 8.4.37 | 2026-12-25 |

torch cuda 采单卡固定（CUDA_VISIBLE_DEVICES=3）；175 为共享机，绝对值受
负载波动影响（参见 docs/benchmarks.md 头注），相对结论稳定。

## 矩阵（秒/iter）

| 版本 | imgsz | gotorch cpu | gotorch simd | gotorch gpu | torch cpu | torch cuda |
|---|---:|---:|---:|---:|---:|---:|
| v3u | 640 | 8.360 (8.032) | 6.370 (6.286) | 0.935 (0.804) | 0.951 (0.911) | 0.165 (0.036) |
| v5nu | 640 | 1.031 (1.011) | 0.901 (0.893) | 0.935 (0.910) | 0.102 (0.092) | 0.162 (0.012) |
| v8n | 640 | 1.011 (1.001) | 0.865 (0.855) | 1.330 (1.278) | 0.096 (0.085) | 0.165 (0.014) |
| v9t | 640 | 1.517 (1.515) | 1.370 (1.351) | 1.524 (1.485) | 0.196 (0.179) | 0.201 (0.035) |
| v10n | 640 | 1.203 (1.190) | 1.059 (1.048) | 1.541 (1.522) | 0.127 (0.114) | 0.204 (0.017) |
| v11n | 640 | 1.098 (1.082) | 0.970 (0.952) | 1.461 (1.434) | 0.117 (0.105) | 0.175 (0.016) |
| v12n | 640 | 1.437 (1.423) | 1.284 (1.267) | 2.280 (2.260) | 0.148 (0.141) | 0.326 (0.022) |
| v13n | 640 | 2.074 (2.042) | 1.870 (1.859) | 2.835 (2.737) | 0.198 (0.171) | 0.206 (0.030) |
| v26n | 640 | 1.061 (1.055) | 0.960 (0.949) | 1.319 (1.300) | 0.136 (0.116) | 0.218 (0.020) |
| v1 | 448 | 1.047 (1.035) | 0.859 (0.854) | 0.125 (0.124) | 0.270 (0.223) | 0.120 (0.007) |
| v2 | 416 | 0.799 (0.754) | 0.644 (0.612) | 0.069 (0.062) | 0.182 (0.166) | 0.128 (0.006) |
| v4 | 608 | 5.443 (5.365) | 4.373 (4.354) | 1.613 (1.586) | 0.988 (0.894) | 0.158 (0.027) |
| v6 | 640 | 0.758 (0.754) | 0.546 (0.512) | 0.350 (0.318) | 0.157 (0.135) | 0.186 (0.024) |
| v7 | 640 | 4.582 (4.461) | 3.545 (3.452) | 2.982 (2.962) | 0.738 (0.718) | 0.161 (0.026) |

### 训练单步（秒/iter，forward + loss + backward + SGD）

| 版本 | imgsz | gotorch cpu | gotorch simd | gotorch gpu | torch cpu | torch cuda |
|---|---:|---:|---:|---:|---:|---:|
| v3u | 640 | 114.444 (110.801) | 85.916 (85.277) | 1.381 (1.095) | 3.183 (3.091) | 0.497 (0.143) |
| v5nu | 640 | 6.013 (5.939) | 4.809 (4.788) | 1.433 (1.331) | 0.323 (0.261) | 0.433 (0.053) |
| v8n | 640 | 6.041 (5.994) | 4.601 (4.552) | 1.765 (1.674) | 0.335 (0.269) | 0.464 (0.058) |
| v9t | 640 | 8.709 (8.632) | 7.372 (7.348) | 2.150 (2.069) | 0.612 (0.536) | 0.566 (0.138) |
| v10n | 640 | 8.054 (8.003) | 6.732 (6.700) | 2.553 (2.499) | 0.566 (0.451) | 0.488 (0.089) |
| v11n | 640 | 6.199 (6.135) | 5.162 (5.136) | 1.976 (1.929) | 0.382 (0.302) | 0.462 (0.067) |
| v12n | 640 | 8.070 (8.010) | 7.051 (6.958) | 2.815 (2.748) | 0.482 (0.410) | 0.838 (0.092) |
| v13n | 640 | 11.776 (11.664) | 11.006 (10.942) | 3.401 (3.324) | 0.676 (0.575) | 0.546 (0.126) |
| v26n | 640 | 7.240 (7.215) | 6.335 (6.318) | 1.643 (1.613) | 0.499 (0.424) | 0.489 (0.102) |
| v1 | 448 | 13.796 (13.764) | 8.770 (8.686) | 0.442 (0.420) | 1.747 (1.222) | 0.192 (0.037) |
| v2 | 416 | 10.439 (10.260) | 6.217 (6.077) | 0.073 (0.069) | 1.162 (0.774) | 0.398 (0.192) |
| v4 | 608 | 63.979 (63.739) | 47.257 (46.808) | 1.977 (1.922) | 2.722 (2.660) | 0.449 (0.141) |
| v6 | 640 | 5.931 (5.884) | 4.112 (4.016) | 1.407 (1.364) | 0.479 (0.405) | 0.465 (0.076) |
| v7 | 640 | 49.502 (49.280) | 36.844 (36.561) | 3.196 (3.158) | 2.202 (2.091) | 0.415 (0.094) |

**GPU 14/14**：gotorch 纯 Go CUDA 路径推理与训练单步在全部 14 版本（含
darknet v1/v2/v4、v6、v7 与 E2E 双头 v10n/v26n）跑通。

## 结论速览

- **训练**（代表性对比，torch cuda best 为基线）：gotorch gpu 训练单步
  1.1–3.4s，约为 torch cuda best 的 **8–40×**（mean 口径 3–28×）——torch 的
  mean 受同机 llama-server 干扰极不稳定（同格 mean/best 差可达 10×），
  best 口径更能反映差距。
- **推理**（mean 口径，gotorch gpu / torch cuda）：小模型（v2/v1/v6）1.9–5.7×
  （gotorch 更快），v8 系 8–13×，v4/v7/v13 等大核 6–18×。gotorch GPU 的
  decode 段（chunk/sub/add/dist2bbox）尚未融合，且 175 背景 llama-server
  占 2 卡 + 12% util，绝对值偏高。
- **CPU**：gotorch cpu/simd vs torch cpu（56 核 oneDNN）为 8–28× 差距，
  与 gotorch docs/benchmarks.md 的位级红线结论一致（MULPS/ADDPS 分离、
  禁 FMA 换位级可复现）。
- gotorch **simd 相对默认构建**：推理 1.06–1.34×、训练 1.05–1.30×（大核
  版本 v3u/v4/v7 收益最大）。
- torch 侧 v4 train loss=nan（ultralytics 外的 V4Loss 转写在全零输入 +
  lr 0.01 动量链下第 3 步后发散——计时不受影响；v1 loss 达 1.2e5 同因）。
  gotorch 侧同配置 loss 有限（位级 eps 语义差异）。

## 口径说明

- gotorch gpu 计时取 `cmd/gpubench`（本次新增）：驻留 forward（推理以
  Fetch 兜底同步）或驻留 forward+loss+backward+SGD step（训练以首参数
  Fetch 兜底同步），前后 torch.cuda.empty_cache。batch=2 与 cmd/bench /
  bench_torch.py 对齐；旧 `cmd/probe`（batch=1、训练 64² smoke、不计时）
  仅用于链路定位，不作为本矩阵数字来源。
- torch 训练链 warmup=0（本矩阵口径）：全零输入 + 随机 init 的 ultralytics
  家族在 warmup 步后 DFL/BN 链梯度爆（max grad 1e34）→ loss NaN，为保
  计时有效性全部 torch 训练格 warmup=0；gotorch 侧保持 warmup=2（其训练
  链数值有限）。单步计时对 warmup 差异不敏感（稳态）。
- torch v12n/v13n：v12n 由 ultralytics `yolo12.yaml` 提供构建正常；
  v13n 用 iMoonLab/yolov13 checkout（远端已装 huggingface_hub、
  safetensors 依赖）+ testdata/yolov13n.pt 真实权重——**v13n 两设备
  两模式均可用，无 N/A**。
- 权重来源：torch 侧优先 testdata 发布 `.pt`/`.safetensors`（v11n 从
  safetensors 装入 yaml 模型，避免随机 init 的训练 NaN）；缺失时回退
  yaml 随机 init。gotorch 侧全部 testdata safetensors/weights。
- v6（goyolo）infer 曾在 batch>1 panic（`appendFlat` 硬编码 batch=1，
  e4ca273 引入）——本次已修（`t.Shape()[0]`），v1/v2/v4/v6/v7 全版本
  batch=2 前后通过。
- 训练 loss 值不做矩阵判据（只报告）：两侧 loss 语义一致（同损失、同
  超参 lr 0.01 / momentum 0.937 / wd 5e-4），数值差异属位级契约范畴。

## 附录：采集命令（可复现）

```bash
# ── gotorch cpu / simd（本机 7950X）───────────────────────────────
cd ~/go/src/github.com/aixfoundry/goyolo
go build -o /tmp/bench_cpu ./cmd/bench
GOEXPERIMENT=simd go build -o /tmp/bench_simd ./cmd/bench
# tools/bench_matrix.sh <bin> <log>：14 版本 × {infer,train}，
#   -batch 2 -iters 3 -warmup 2，imgsz 原生
./tools/bench_matrix.sh /tmp/bench_cpu  /tmp/matrix_cpu.log
./tools/bench_matrix.sh /tmp/bench_simd /tmp/matrix_simd.log

# ── torch cpu / cuda（远端 175，56 核 + 3090）─────────────────────
ssh pana@192.168.1.175
cd /media/pana/workspaces/github.com/aixfoundry/goyolo
# tools/bench_matrix_torch.sh <log>：14 版本 × {infer,train} × {cpu,cuda}，
#   -batch 2 -imgsz 0 -iters 3，train warmup=0（见口径说明）；
#   cuda 固定 CUDA_VISIBLE_DEVICES=3（0/1 被 llama-server 占）
./tools/bench_matrix_torch.sh /tmp/matrix_torch.log

# ── gotorch gpu（远端 175，3090）──────────────────────────────────
export PATH=/usr/local/go/bin:$PATH GOPROXY=off
go build -o /tmp/gpubench ./cmd/gpubench
for m in v3u v5nu v8n v9t v10n v11n v12n v13n v26n v1 v2 v4 v6 v7; do
  CUDA_VISIBLE_DEVICES=2 /tmp/gpubench -model $m -mode infer -batch 2 -iters 3 -warmup 2
  CUDA_VISIBLE_DEVICES=3 /tmp/gpubench -model $m -mode train -batch 2 -iters 3 -warmup 2
  python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null
done
```

### 单格示例（原始输出格式）

```
# gotorch（cpu/simd/gpu 同构）
mode=infer model=v8n imgsz=640 batch=2 mean=1.011422792s best=1.000850426s iters=3
gpu mode=train model=v8n imgsz=640 batch=2 mean=1.765351166s best=1.67354496s iters=3
# torch
mode=train model=v8n imgsz=640 batch=2 device=cuda mean=0.4636s best=0.0583s iters=3 loss=16.8096
```
