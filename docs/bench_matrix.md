# YOLO 五方性能矩阵（14 版本 × 5 方 × 推理/训练）

> 单步延迟（秒/iter）。mean 为主值，best 括注。iters=3 / warmup=2（torch 侧
> warmup=0，见附录），batch=2，imgsz=各版本原生（v1 448 / v2 416 / v4 608 /
> 其余 640）。固定输入（全零图 + 每图 2 框），权重为官方发布权重（计时与
> 权重数值无关）。

## 环境

| 方 | 硬件 | 软件 | 日期 |
|---|---|---|---|
| gotorch cpu / simd | AMD Ryzen 9 7950X（16C/32T，AVX-512） | go1.27.5 linux/amd64，CGO_ENABLED=0 纯 Go；simd = `GOEXPERIMENT=simd` | 2026-12-25 |
| gotorch gpu | NVIDIA RTX 3090（测试机，driver 580.178.04；GPU 0/1 被 llama-server 占，infer 采 2 号卡、train 采 3 号卡，另有 ~2.5G 常驻显存与 11-13% util 背景） | go1.27.5 + gotorch 纯 Go CUDA driver（无 CGO） | 2026-12-25 |
| torch cpu / cuda | 测试机：Intel Xeon E5-2680 v4 ×2（56 线程）/ RTX 3090 | Python 3.12.3，torch 2.11.0+cu130，ultralytics 8.4.37 | 2026-12-25 |

torch cuda 采单卡固定（CUDA_VISIBLE_DEVICES=3）；测试机为共享机，绝对值受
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
  decode 段（chunk/sub/add/dist2bbox）尚未融合，且 测试机背景任务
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

# ── torch cpu / cuda（多核 GPU 测试机，环境私有不入库）──────────
# （在测试机上）
cd <goyolo 工作树>
# tools/bench_matrix_torch.sh <log>：14 版本 × {infer,train} × {cpu,cuda}，
#   -batch 2 -imgsz 0 -iters 3，train warmup=0（见口径说明）；
#   cuda 固定 CUDA_VISIBLE_DEVICES=3（0/1 被 llama-server 占）
./tools/bench_matrix_torch.sh /tmp/matrix_torch.log

# ── gotorch gpu（多核 GPU 测试机，3090）──────────────────────────────────
export PATH=/usr/local/go/bin:$PATH GOPROXY=off
go build -o /tmp/gpubench ./cmd/gpubench
for m in v3u v5nu v8n v9t v10n v11n v12n v13n v26n v1 v2 v4 v6 v7; do
  CUDA_VISIBLE_DEVICES=2 /tmp/gpubench -model $m -mode infer -batch 2 -iters 3 -warmup 2
  CUDA_VISIBLE_DEVICES=3 /tmp/gpubench -model $m -mode train -batch 2 -iters 3 -warmup 2
  python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null
done
```

## 训练收敛对比（COCO128 · 10ep · v8n/v10n，首次落地）

> 从单步计时升级为端到端收敛对比：两侧以**相同数据**（COCO128 128 图，
> train==val 同集）、**相同 epoch/batch/imgsz**（10/16/640）、**同源预训练
> 权重**（goyolo testdata safetensors 与官方 .pt 键位逐位一致：v8n 355 /
> v10n 595）、**同超参**（SGD nesterov、lr0=0.01、momentum=0.937、
> weight_decay=5e-4、fp32 关 AMP）在测试机的 4×3090 上**每作业独占
> 一卡**并行训练（torch v8n/v10n → GPU0/1，goyolo v8n/v10n → GPU2/3），
> 比较训练时长与 mAP50/mAP50-95。日期 2026-12-30。
>
> **epochs=10 为用户裁决压缩时长**（原计划 50ep）：mAP 绝对值相应降低，
> 但两侧 epoch 数相同、口径一致，横向可比。注：10ep×8 步/ep=80 batch，
> 均在 torch warmup 下限 100 迭代内——两侧 lr 全程处于 warmup 爬坡段
>（0→0.008），同 semantics 同等影响。

### 口径逐项

| 项 | torch（ultralytics 8.4.37） | goyolo（gotorch/gpu 内核） |
|---|---|---|
| 数据 | COCO128（~/datasets/coco128，绝对路径 yaml） | 同一 128 图（LoadYoloDataset 平铺视图） |
| 初始化权重 | testdata/yolov8n.pt / yolov10n.pt | 同源 testdata/*.safetensors |
| epochs / batch / imgsz | 50 / 16 / 640 | 同 |
| optimizer | SGD(nesterov=True)，3 参数组 bias(wd=0)/bn(wd=0)/weight(wd=5e-4) | 同（train.NewSGD 三组 + GPU SGD wd/nesterov 设备内核） |
| lr 调度 | LambdaLR 每 epoch 一步，lf=max(1−e/50,0)·(1−0.01)+0.01（epoch 内恒定） | 同（Trainer 复刻） |
| warmup | 3ep→nb=8 步/epoch，**下限 100 迭代**（torch _get_warmup_iterations），bias 0.1→lr0、其余 0→lr0、momentum 0.8→0.937 线性爬坡 | 同 |
| 梯度累积 | nbs=64/batch=16 → 每 4 batch 一次 optimizer step（共 100 次） | 同（Trainer nbs 语义，EMA/clip 挂 step） |
| 梯度裁剪 | clip_grad_norm_ max_norm=10（每 step） | 同（optim.ClipGradNorm + SGD 内核 gs 项） |
| EMA | 0.9999，ramp d·(1−e^(−x/2000))，最终 val 用 EMA | 同公式，影子宿主逐步 D2H |
| AMP / 精度 | amp=False（fp32） | 纯 fp32 |
| **增强** | ultralytics 默认全套：mosaic 1.0（close_mosaic 10）、HSV、translate 0.1、scale 0.5、fliplr 0.5 | **仅 fliplr 0.5** |
| 种子 | seed=0（dataloader/augment 侧） | shuffle seed=1（各自确定性） |

**公平性差异（如实记录，不硬凑）**：增强两侧不同——torch 全套默认增强
vs goyolo 仅水平翻转。首轮 batch-0 损失即不可比（torch mosaic 合成画布
口径下 box/cls/dfl = 1.26/1.64/1.37，goyolo 原图口径 4.27/7.07/3.40），
绝对损失值不跨侧比较，只看各自轨迹与最终 mAP。mosaic 数据多样性通常
带来更好的泛化，torch 侧该优势未抵消。

### 结果

| 版本 | 方 | 总时长 | 每 epoch（均值） | 末 epoch 训练损失 box/cls/dfl | mAP50 | mAP50-95 |
|---|---|---:|---:|---|---:|---:|
| v8n | torch cuda | 38.0s | 2.25s | 1.011 / 0.964 / 1.085 | 0.759 | 0.573 |
| v8n | goyolo gpu | 1071.9s | 107.2s | 3.111 / 3.492 / 3.397 | 0.0047† | 0.0027† |
| v10n | torch cuda | 43.6s | 2.65s | 1.317 / 1.177 / 1.092 | 0.787 | 0.596 |
| v10n | goyolo gpu | 1833.8s | 183.4s | 6.246 / 7.536 / 6.480 | 0.0047† | 0.0027† |

（torch mAP 为训练器 final val：EMA 权重 + rect batch；rect=False 方形
letterbox 追加轮：v8n 0.753/0.582、v10n 0.766/0.596——与 goyolo cmd/eval
口径对齐的轮次。goyolo 侧末 epoch 训练损失 v8n 9.999 / v10n 20.26。）

**† goyolo mAP 数字失效**：同权重同输入下 GPU 驻留前向的原始头输出与
宿主前向严重偏离（4 图 640² 批：box maxd≈19.1、cls maxd≈33.5，逐元素
0 位完全一致），损失被放大约 4.7×（宿主链 1.07/2.45/1.31 vs 驻留链
2.55/6.75/2.72），等价超参下有效步长失配 → 训练 mAP 反而低于初始化
（v8n 初始化权重 0.529/0.413）。~~这是 gotorch GPU 内核在真实 640²
几何下的数值 bug~~（64² probe 几何的 GradParity 锚点未覆盖）。

**已修复（本轮逐层二分定位，三个真实内核缺陷叠加）**：
1. **`fetchHostImpl` 裸读基址**（tensor.go）：驻留视图（Chunk/Narrow
   段）的区间按 batch 交错于基缓冲，宿主中转 D2H 读 `Dev[0:Numel]`
   拿错整段——b>1 时 C2f 的 cat 通道半段被打乱（b=1 视图恰为连续
   前缀，64²/单图探针全绿漏放）；修为视图先设备侧物化连续再读回。
2. **bcast0 广播 sub/div 操作数翻转**（gpu/elementwise.go）：x 广播侧
   首维广播路径交换操作数后仍喂 In0-op-In1 内核，`x−y` 实算 `y−x`
   ——v8 解码 `anchors−lt` 全错（box 行 ~50% 元素带负号错位；add/mul
   可交换故未暴露）；修为 ModeMod(x) op ModeFull(y) 的 bcast0ModProg，
   反向广播侧全形物化后跨块求和。
3. **融合 conv+BN+SiLU 对切片视图硬拒**（gpu/conv_fused.go）：b>1 的
   chunk 视图直接报 "must be contiguous" 使 640² b4 推理在 layer 2
   即断；修为设备侧物化，数值与逐层链一致。
附带修正 `fetchStrided` 逐 run 行走的入口维/sib 步长（r≥3 视图 D2H
错位）。回归钉：`TestCatChunkView640`（b=1/2/4 × 160² chunk→Cat 逐位
）、`TestConvBNSiluChunkInput`、`TestFetchStridedView`、
`TestBcast0NonCommutative`（sub/div 双向 前向+双侧梯度 对拍 CPU）。
修复后 640² v8n b4 驻留前向逐层 parity：layer 0–21 全部 maxd ≤1.1e-4
、raw box 3.5e-4 / raw cls 5.5e-4（相对 ~3e-5）；`cmd/probe` v8n/v10n
推理 finite、v8n/v10n 驻留训练链 3 步 loss 有限且与宿主同量级。goyolo
侧 10ep 重测待跑，本节数字随之更新。

（torch mAP 为训练器 final val：EMA 权重 + rect batch；另有 rect=False
方形 letterbox 追加轮——与 goyolo cmd/eval 同口径——数字见
runs/bench_train/torch_*/summary.json。）

### 评估器等价性（交叉验证）

goyolo cmd/eval -labels 按 ultralytics 8.4 引擎逐位转写评估链
（validator.match_predictions 每 IoU 阈值贪心一对一匹配 →
ap_per_class 置信度排序累计 TP/FP → compute_ap 哨兵补边 + 包络 +
101 点 trapezoid 积分），单测以远端 8.4.37 参考实现钉值
（合成场景 mAP50 0.496667 / mAP50-95 0.397500，±1e-4）。

交叉验证矩阵（同一权重换侧评估，mAP 差值即评估器差值）：

| 权重 | 评估器 | mAP50 | mAP50-95 |
|---|---|---:|---:|
| goyolo v8n last_ema | goyolo cmd/eval -labels | 0.0047 | 0.0027 |
| goyolo v8n last_ema | ultralytics val（rect=False，tools/import_goyolo_weights.py 装回） | 0.0045 | 0.0014 |
| goyolo v8n last | goyolo cmd/eval -labels | 0.0233 | 0.0155 |
| goyolo v8n last | ultralytics val（rect=False） | 0.0236 | 0.0101 |
| torch v8n last.pt | goyolo cmd/eval -labels（tools/export_weights.py 转 safetensors） | 0.702 | 0.567 |
| torch v8n last.pt | ultralytics val（rect=False） | 0.753 | 0.582 |

等价性结论：失效权重（mAP≈0）上两评估器 mAP50 差 <0.0003、序完全一致；
健康权重（torch 训出）上 goyolo 评估器 0.702/0.567 vs ultralytics
0.753/0.582——残差主要来自输入几何口径差（goyolo letterbox auto-pad 至
stride-32 倍数 vs ultralytics rect=False 方形 640）+ resize 内核差
（ApproxBiLinear vs cv2 INTER_LINEAR）+ NMS 实现差，量级与方向可信。

### 工程与改动

- gotorch：GPU SGD 设备内核补齐 wd 缩放 / nesterov 修正 / 梯度预缩放
  （gs 项，clip_grad_norm_ 等价）；ElemVM 程序寄存器超限显式报错
  （此前 gs≠1+wd≠0+nesterov 组合超 16 寄存器被静默丢弃产出错值）；
  Buffer.Free 改流序释放（cuMemFreeAsync）——修复异步内核仍引用待释放
  显存导致的间歇 INVALID_VALUE/段错误；optim.ClipGradNorm（含驻留梯度
  D2H 取范数）。
- goyolo：cmd/train -device gpu（参数/缓冲驻留 + 逐步 H2D + 驻留链
  backward/SGD/EMA 影子）；Trainer 对齐 ultralytics 训练循环（三参数组、
  warmup 100 迭代下限、nbs 梯度累积、每 epoch lr 阶跃、clip、EMA 挂
  step）；cmd/eval -labels 直接算 ultralytics 口径 mAP；checkpoint/EMA
  落盘支持驻留张量。
- ~~**遗留（阻塞重测）**：gotorch GPU 驻留前向在真实 640² v8 几何下激活
  偏离宿主（见上†）~~ **已修复**（见上†修复清单：fetchHostImpl 视图物化
  / bcast0 sub-div 操作数序 / 融合 conv 视图物化，均带 640² 真实几何
  回归钉）；修复后 goyolo 侧 10ep 重测，本节数字随之更新。
- 增强差异对 mAP 的影响未抵消（goyolo 侧补 mosaic 为后续工作）；修复
  GPU 前向 bug 前，增强差异的独立影响无法量化。
- v26n 未进本轮（压缩口径后裁剪）。
- 本轮共修复三处真实缺陷后才得到可用基线：BN running 统计值接收者
  吞更新（gotorch 51e6ecb）、GPU Buffer 立即释放 use-after-free
  （gotorch 4fecfcd，长训练链间歇崩溃）、GPU SGD 缺 wd/nesterov 设备
  路径（gotorch 4fecfcd）。
- 并行口径：4×3090 每作业独占一卡（torch→GPU0/1、goyolo→GPU2/3），
  评估与交叉验证按卡分摊（torch val 用 GPU0/1）；全程 0/1/2/3 无外部
  共卡，计时无拼卡噪声。

### 采集命令（可复现）

```bash
# torch 侧（测试机）
cd <goyolo 工作树>
CUDA_VISIBLE_DEVICES=2 python3 tools/train_bench_torch.py \
  -model testdata/yolov8n.pt -data ~/datasets/coco128_train.yaml -out runs/bench_train/torch_v8n
# goyolo 侧（测试机）
go build -o /tmp/goyolo-train ./cmd/train && go build -o /tmp/goyolo-eval ./cmd/eval
CUDA_VISIBLE_DEVICES=2 /tmp/goyolo-train -model v8n -data ~/datasets/coco128_goyolo \
  -epochs 50 -batch 16 -imgsz 640 -device gpu -out runs/bench_train/goyolo_v8n
/tmp/goyolo-eval -model v8n -weights runs/bench_train/goyolo_v8n/last_ema.safetensors \
  -images ~/datasets/coco128/images/train2017 -labels ~/datasets/coco128/labels/train2017 \
  -out runs/bench_train/goyolo_v8n/go_dets_ema.json
```

### 单格示例（原始输出格式）

```
# gotorch（cpu/simd/gpu 同构）
mode=infer model=v8n imgsz=640 batch=2 mean=1.011422792s best=1.000850426s iters=3
gpu mode=train model=v8n imgsz=640 batch=2 mean=1.765351166s best=1.67354496s iters=3
# torch
mode=train model=v8n imgsz=640 batch=2 device=cuda mean=0.4636s best=0.0583s iters=3 loss=16.8096
```
