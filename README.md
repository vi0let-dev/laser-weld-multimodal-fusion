# 高分辨率工业多源传感器 + 图像联合融合（`DR-QGateNet`）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vi0let-dev/laser-weld-multimodal-fusion/blob/main/scripts/colab_train.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://raw.githubusercontent.com/vi0let-dev/laser-weld-multimodal-fusion/main/scripts/kaggle_train.ipynb)

本项目围绕 **Nonastreda Multimodal Tool Wear Dataset**（Hugging Face [`hubtru/nonastreda`](https://huggingface.co/datasets/hubtru/nonastreda)，*Data in Brief* 2025，CC BY 4.0 免审批），严格遵循 **Clean-Room 原则**从零独立实现高分辨率图像（`≥1K`）与 1000 Hz 多轴传感器时序联合融合全链路，涵盖时间对齐索引、跨模态范围查询、轻量级融合网络 `DR-QGateNet`、单模态基线（`sensor_only` / `image_only`）、训练/断点续训引擎、可视化分析、ONNX Opset-17 静态图导出与产物打包。

- 决策依据与架构细节：[docs/DECISION.md](docs/DECISION.md)
- 文献调研与三套方案比较：[docs/paper_and_architecture_plan.md](docs/paper_and_architecture_plan.md)

## 数据集说明（`hubtru/nonastreda`）

| 项目 | 详情 |
| :--- | :--- |
| **数据集名称** | Nonastreda Multimodal Dataset for Efficient Tool Wear State Monitoring（*Data in Brief* 2025） |
| **来源与协议** | Hugging Face `hubtru/nonastreda`（Mendeley DOI `10.17632/m892d2wtzh.1`），**CC BY 4.0** 公开免审批 |
| **图像模态（≥1K RGB）** | `tool/*.jpg`：**`3100 × 1000` RGB**（默认主视觉模态）；`chip/*.jpg`：**`1024 × 1024` RGB**；可选辅助灰度图 `work/*.png`（`512 × 512`） |
| **时序传感器模态** | `raw/forces_xyz_raw.mat`（**1000 Hz** 三轴切削力 $F_x, F_y, F_z$，每样本约 97k 采样点），准备脚本会一次性抽取为 `sensors/{sample_id}.npy` |
| **样本规模与任务** | **512 个样本**（10 把独立刀具 `T1`–`T10`），三分类状态识别：`sharp`（0）、`used`（1）、`dulled`（2） |
| **防泄漏划分** | 严格按 `tool_id` 分组划分（默认 `60% / 20% / 20%` → 6 训练 / 2 验证 / 2 测试刀具） |

## 目录结构

```text
.
├── configs/default.yaml              # 全相对路径与超参数统一配置（device: auto）
├── data/
│   ├── download.py                   # Hugging Face 按需拉取 Nonastreda 与 .mat -> .npy 提取
│   ├── temporal_index.py             # 核心：时间窗对齐索引、高分辨加载与跨模态查询接口
│   └── dataset.py                    # 刀具分组防泄漏划分、标准化器、PyTorch Dataset 与合成数据生成器
├── docs/
│   ├── DECISION.md                   # 最终锁定方案与 Nonastreda 数据说明
│   └── paper_and_architecture_plan.md
├── engine/
│   ├── metrics.py                    # 分类指标（Acc / Macro-F1 / AUROC / ECE / 混淆矩阵）
│   ├── trainer.py                    # Warmup-Cosine / Modality Dropout / ModelEMA / 梯度累积 / 断点续训
│   └── onnx_export.py                # ONNX Opset-17 静态图导出与 ORT 数值一致性校验
├── models/
│   ├── sensor_encoder.py             # 双尺度现代纯卷积时序编码器（ModernConv1D）
│   ├── visual_encoder.py             # 高分辨率可扩展双光谱视觉编码器（custom_hr / custom_32 / timm）
│   ├── fusion.py                     # DLB-CA 正交瓶颈交互 + UQ-Gate EMA 去偏质量门控
│   ├── baselines.py                  # 单模态基线（sensor_only / image_only）
│   └── dr_qgate_net.py               # DR-QGateNet 主模型、联合损失与 ONNX 包装器
├── scripts/
│   ├── prepare_data.py               # 一键拉取 Nonastreda、提取力信号并构建时间对齐索引缓存
│   ├── visualize_runs.py             # 训练/推理结果可视化分析图表与对比汇总表生成器
│   ├── package_artifacts.py          # 将有用权重、日志、指标与图表打包为下载压缩包
│   ├── colab_train.ipynb             # Colab T4 一键拉数据、训练、可视化与打包笔记本（含目录）
│   └── kaggle_train.ipynb            # Kaggle GPU 一键拉数据、训练、可视化与打包笔记本（含目录）
├── tests/
│   ├── test_temporal_index.py        # 时间对齐索引、高分辨 RGB 预处理与防泄漏单元测试
│   └── test_models_and_pipeline.py   # 全模型前/反向、正交性、双光谱接口与 ONNX 测试
├── train.py                          # 训练入口（支持 --fast_dev_run、--resume、--image_size、--visual_backbone）
└── infer.py                          # 推理入口（支持按时间范围 / 单时刻查询、--drop_image 与 ONNX 导出）
```

## 高分辨率（≥1K）架构与训练设计

- **默认视觉主干 `custom_hr`**：采用 `4×` 早期下采样 Stem + 4-Stage `InvertedResidualSE` 骨干（总下采样 `32×`）+ ONNX 兼容多尺度汇聚（`16×` 中层 + `32×` 深层特征）→ **`8×8`（64）视觉 Token**，同时保留 `aux_stem` + `SpectralCrossGate` 双光谱扩展接口。
- **可选主干切换**（`configs/default.yaml` 或 `--visual_backbone`）：`custom_hr`（默认轻量高分辨）、`custom_32`（低分辨兼容）、`mobilenetv3_large` / `convnext_atto`（可选轻量 `timm` 预训练主干，懒加载）。
- **流式高分辨管线**：默认 `cache_images: false`（`num_workers: 2` + `persistent_workers`），支持 `resize_mode`（`resize` / `center_crop`）与 `image_norm_mode`（`imagenet` / `zero_one` / `zscore`）；传感器力信号 `.npy` 支持全量内存缓存（`max_cached_samples: null`）。
- **训练稳定性**：默认启用 `ModelEMA`（`model_ema_decay: 0.995`）与 `grad_accum_steps`（`batch_size: 16` × `grad_accum_steps: 2`），采用 FP32 保障数值稳定。

## 快速开始（无下载合成数据冒烟测试）

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行单元测试
pytest -v tests/

# 3. 使用与 Nonastreda 同构的迷你合成数据执行全链路冒烟测试
python3 train.py --config configs/default.yaml --synthetic --data_root outputs/smoke_data --output_dir outputs/smoke_run --image_size 64 --fast_dev_run

# 4. 按时间范围查询推理并导出 ONNX + ORT 校验
python3 infer.py --config configs/default.yaml --data_root outputs/smoke_data --checkpoint outputs/smoke_run/best.pt --mode range --sample_id T1R1B1 --t_start 0.4 --t_end 1.4 --step_s 0.25 --export_onnx outputs/smoke_run/dr_qgate_net.onnx
```

## 云端 GPU 正式训练（Colab / Kaggle）

> **自动下载与目录导航**：两份笔记本均内置 **Table of Contents** 章节导航，并在运行时自动从 Hugging Face 拉取 `hubtru/nonastreda` 所需子集（仓库不包含数据集与权重文件）。第 6 格默认 `RUN_BASELINES = False`，如需运行单模态基线对照（`sensor_only` / `image_only`）改为 `True` 即可。
>
> **日志、可视化与打包下载**：训练输出自动追加保存至各实验目录 `train.log`，数据准备、推理、可视化与打包日志保存在 `runs/logs/`；训练完成后自动生成训练曲线、三分类混淆矩阵、推理时序图与汇总表（`runs/plots/runs_summary.md`），并打包有用产物为 `multimodal_fusion_artifacts.zip` 供下载到本地。

### Google Colab（GPU T4）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vi0let-dev/laser-weld-multimodal-fusion/blob/main/scripts/colab_train.ipynb)

### Kaggle（GPU T4 x2 / P100）

运行前请在右侧 **Notebook Settings** 中开启 **Accelerator: GPU T4 x2 / GPU P100** 与 **Internet: On**；代码与数据存放在 `/tmp/multimodal_fusion/repo`，持久化输出位于 `/kaggle/working/runs` 与 `/kaggle/working/multimodal_fusion_artifacts.zip`：

[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://raw.githubusercontent.com/vi0let-dev/laser-weld-multimodal-fusion/main/scripts/kaggle_train.ipynb)

### 手动命令行分步运行

```bash
# 1. 下载 Nonastreda 所需子集、提取三轴力信号并构建时间对齐索引
python3 scripts/prepare_data.py --config configs/default.yaml --visual_modality tool

# 2. 训练 DR-QGateNet（可改 --image_size 1024 或 --visual_backbone mobilenetv3_large）
python3 train.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --model dr_qgate_net --output_dir runs/dr_qgate_net

# 3. 断点续训
python3 train.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --model dr_qgate_net --output_dir runs/dr_qgate_net --resume runs/dr_qgate_net/last.pt

# 4. 可选单模态基线对照
python3 train.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --model sensor_only --output_dir runs/sensor_only
python3 train.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --model image_only --output_dir runs/image_only

# 5. 跨模态时间范围推理 + 缺失视觉降级验证 + 导出 ONNX
python3 infer.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --checkpoint runs/dr_qgate_net/best.pt --mode range --sample_id T1R2B1 --t_start 10.0 --t_end 20.0 --step_s 0.5 --export_onnx runs/dr_qgate_net/dr_qgate_net.onnx
python3 infer.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --checkpoint runs/dr_qgate_net/best.pt --mode single --sample_id T1R2B1 --timestamp 15.0 --drop_image
```
