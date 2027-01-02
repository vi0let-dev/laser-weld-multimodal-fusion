# 激光对接焊多源异构传感器 + 红外热成像联合融合（`DR-QGateNet`）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vi0let-dev/laser-weld-multimodal-fusion/blob/main/scripts/colab_train.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://raw.githubusercontent.com/vi0let-dev/laser-weld-multimodal-fusion/main/scripts/kaggle_train.ipynb)

本项目围绕 **Laser Beam Butt Welding** 公开数据集（Figshare `27877413`, 86.25 MB），严格遵循 **Clean-Room 原则**从零独立实现多模态时间对齐索引、轻量级融合网络 `DR-QGateNet`、单模态基线模型（`sensor_only` / `image_only`）、训练/断点续训引擎、跨模态查询推理与 ONNX 导出全链路。

- 决策依据与架构细节：[docs/DECISION.md](docs/DECISION.md)
- 文献调研与三套方案比较：[docs/paper_and_architecture_plan.md](docs/paper_and_architecture_plan.md)

## 目录结构

```text
.
├── configs/default.yaml              # 全相对路径与超参数统一配置（device: auto）
├── data/
│   ├── download.py                   # Figshare 直链下载、体积校验与解压
│   ├── temporal_index.py             # 核心：时间窗对齐索引与跨模态查询接口
│   └── dataset.py                    # 焊缝分组划分、标准化器、PyTorch Dataset 与合成数据生成器
├── docs/
│   ├── DECISION.md                   # 最终锁定方案与数据避坑说明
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
│   ├── prepare_data.py               # 一键拉取数据集并构建时间对齐索引缓存
│   ├── visualize_runs.py             # 训练/推理结果可视化分析图表与对比汇总表生成器
│   ├── package_artifacts.py          # 将有用权重、日志、指标与图表打包为下载压缩包
│   ├── colab_train.ipynb             # Colab T4 一键挂载 Drive、拉数据、训练、可视化与打包笔记本
│   └── kaggle_train.ipynb            # Kaggle GPU 一键拉数据、训练、可视化、打包与输出持久化笔记本
├── tests/
│   ├── test_temporal_index.py        # 时间对齐索引、放射不变性与防泄漏单元测试
│   └── test_models_and_pipeline.py   # 全模型前/反向、正交性、双光谱接口与 ONNX 测试
├── train.py                          # 训练入口（支持 --fast_dev_run 与 --resume）
└── infer.py                          # 推理入口（支持按时间范围 / 单时刻查询与 ONNX 导出）
```

## 快速开始（本地无 GPU 冒烟测试）

```bash
# 1. 安装依赖（本地无卡环境可先装 CPU 版 torch）
pip install -r requirements.txt

# 2. 运行单元测试
pytest -v tests/

# 3. 使用与真实数据集同构的迷你合成数据执行全链路 CPU 冒烟测试
python3 train.py --config configs/default.yaml --synthetic --data_root outputs/smoke_data/Dataset --output_dir outputs/smoke_run --fast_dev_run

# 4. 按时间范围查询推理并导出 ONNX + ORT 校验
python3 infer.py --config configs/default.yaml --data_root outputs/smoke_data/Dataset --checkpoint outputs/smoke_run/best.pt --mode range --weld_id 001-000 --t_start 0.5 --t_end 2.0 --export_onnx outputs/smoke_run/dr_qgate_net.onnx
```

## 高分辨率（≥1K）图像适配说明

为直接衔接后续 ≥1K 自采图像（如 `1024×1024`、`1280×720`、`1920×1080`），视觉编码器与数据加载管线已升级为流式高分辨率架构：

- **默认视觉主干 `custom_hr`**：采用 `4×` 早期下采样 Stem + 4-Stage `InvertedResidualSE` 骨干（总下采样 `32×`）+ ONNX 兼容多尺度汇聚（`16×` 中层 + `32×` 深层特征）→ **`8×8`（64）视觉 Token**，同时保留 `aux_stem` + `SpectralCrossGate` 双光谱扩展接口。
- **可选主干切换**（`configs/default.yaml` 或命令行 `--visual_backbone`）：
  - `custom_hr`：默认轻量高分辨主干（适配 `512×512`、`1024×1024` 及以上输入，无需额外依赖）。
  - `custom_32`：保留原 `32×32` 低分辨率兼容分支（`stride=1` Stem，`8×` 下采样）。
  - `mobilenetv3_large` / `convnext_atto`：可选轻量 `timm` 预训练主干（仅选用时懒加载，适合小样本复杂 RGB 场景，可配合 `--pretrained_visual`）。
- **数据管线与训练稳定性**：
  - 默认 `cache_images: false`（流式读取 + `num_workers: 2` + `persistent_workers`），避免 ≥1K 图像全量缓存导致内存溢出；传感器 CSV 仍保持全量内存缓存（`max_cached_welds: null`）。
  - 支持 `resize_mode`（`resize` / `center_crop`）与 `image_norm_mode`（`thermal_zscore` / `imagenet` / `zero_one`），以及 `ModelEMA`（权重指数滑动平均，`model_ema_decay: 0.995`）与 `grad_accum_steps`（默认 `batch_size: 16` × `grad_accum_steps: 2`）。

## 云端 GPU 正式训练（Colab / Kaggle）

> **数据集获取**：仓库不包含本地数据集与历史训练产物；运行笔记本时会自动拉取公开数据集（`scripts/prepare_data.py`），如需切换自采 ≥1K 图像，只需修改 `IMAGE_SIZE`（如 `512` / `1024`）、`VISUAL_BACKBONE` 与 `configs/default.yaml` 中的 `image_channels` / `image_norm_mode`。
>
> **运行时长与开关**：两份笔记本第 6 格默认设置 `RUN_BASELINES = False`，一键 **Run All** 会快速完成主模型 `DR-QGateNet` 训练 + 推理 + ONNX 导出 + 可视化 + 打包；如需补跑单模态基线对照（`sensor_only` / `image_only`），将第 6 格改为 `RUN_BASELINES = True` 即可。
>
> **日志、可视化与打包下载**：训练过程会自动将终端输出追加保存至各实验目录下的 `train.log`，数据准备、推理、可视化与打包日志保存在 `runs/logs/`；训练完成后自动运行 `scripts/visualize_runs.py` 在 Notebook 中直接展示训练曲线、混淆矩阵、推理时序图与汇总表（`runs/plots/runs_summary.md`），并通过 `scripts/package_artifacts.py` 将有用产物（默认含 `best.pt`、ONNX、指标、日志、图表与配置，不含体积较大的 `last.pt`）打包为 `weld_fusion_artifacts.zip` 供下载到本地。

### Google Colab（GPU T4）

点击下方按钮直接跳转至 Google Colab 打开 [`scripts/colab_train.ipynb`](scripts/colab_train.ipynb)，将运行时切换为 **GPU（T4）** 后即可一键完成挂载 Drive、拉取代码与数据集、正式训练与断点续训：

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vi0let-dev/laser-weld-multimodal-fusion/blob/main/scripts/colab_train.ipynb)

### Kaggle（GPU T4 x2 / P100）

点击下方按钮直接导入 [`scripts/kaggle_train.ipynb`](scripts/kaggle_train.ipynb) 至 Kaggle Notebooks。运行前请在右侧 **Notebook Settings** 中开启 **Accelerator: GPU T4 x2 / GPU P100** 与 **Internet: On**；代码与解压数据会放在 `/tmp/weld_fusion/repo`（避免污染输出目录），所有模型权重、指标与 ONNX 产物统一保存在 `/kaggle/working/runs` 供 Version Output 持久化，并支持从上一版本挂载至 `/kaggle/input` 的 `last.pt` 自动断点续训：

[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://raw.githubusercontent.com/vi0let-dev/laser-weld-multimodal-fusion/main/scripts/kaggle_train.ipynb)

### 手动命令行分步运行

也可以在终端中手动分步运行：

```bash
# 1. 下载数据集（86.25 MB）并构建时间对齐索引缓存
python3 scripts/prepare_data.py --config configs/default.yaml

# 2. 启动 DR-QGateNet 正式训练（checkpoint 与指标自动落盘至指定输出目录）
python3 train.py --config configs/default.yaml --model dr_qgate_net --output_dir /content/drive/MyDrive/weld_fusion_runs/dr_qgate_net

# 3. 中断后断点续训
python3 train.py --config configs/default.yaml --model dr_qgate_net --output_dir /content/drive/MyDrive/weld_fusion_runs/dr_qgate_net --resume /content/drive/MyDrive/weld_fusion_runs/dr_qgate_net/last.pt

# 4. 单模态基线对照
python3 train.py --config configs/default.yaml --model sensor_only --output_dir /content/drive/MyDrive/weld_fusion_runs/sensor_only
python3 train.py --config configs/default.yaml --model image_only --output_dir /content/drive/MyDrive/weld_fusion_runs/image_only

# 5. 导出 ONNX 并执行测试时间窗查询
python3 infer.py --config configs/default.yaml --checkpoint /content/drive/MyDrive/weld_fusion_runs/dr_qgate_net/best.pt --mode range --weld_id 001-000 --t_start 2.0 --t_end 5.0 --export_onnx /content/drive/MyDrive/weld_fusion_runs/dr_qgate_net/dr_qgate_net.onnx
```
