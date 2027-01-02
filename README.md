# 工业多源传感器时序 + 图像二分类联合融合（`DR-QGateNet`）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vi0let-dev/laser-weld-multimodal-fusion/blob/main/scripts/colab_train.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://raw.githubusercontent.com/vi0let-dev/laser-weld-multimodal-fusion/main/scripts/kaggle_train.ipynb)

本项目围绕 **`kantine/BotFails` 工业 4 任务二分类多模态基准**（Hugging Face [`kantine/BotFails`](https://huggingface.co/datasets/kantine/BotFails)，Apache-2.0 免审批），严格遵循 **Clean-Room 原则**从零独立实现多通道传感器时序与 RGB 图像联合融合全链路，涵盖时间对齐索引、跨模态范围查询、面向后续 **`≥1K` 自采图像**设计的轻量融合网络 `DR-QGateNet`、单模态基线（`sensor_only` / `image_only`）、训练/断点续训引擎、可视化分析、ONNX Opset-17 静态图导出与产物打包。

- 决策依据与架构细节：[docs/DECISION.md](docs/DECISION.md)
- 文献调研与三套方案比较：[docs/paper_and_architecture_plan.md](docs/paper_and_architecture_plan.md)

## 数据集说明（`kantine/BotFails` 工业 4 任务合集）

| 项目 | 详情 |
| :--- | :--- |
| **数据集名称** | **BotFails**（Industrial 4-Task Subset：工业锡焊、螺钉分拣、舱盖探针、按钮操作） |
| **来源与协议** | Hugging Face `kantine/BotFails`，**Apache-2.0** 公开免审批 |
| **子任务（50 段连续作业）** | `industrial_soldering_anomaly`（15 段）、`industrial_screws_sorting_anomaly`（10 段）、`industrial_robothon_hatchAndProbe_anomaly`（15 段）、`industrial_robothon_buttons_anomaly`（10 段） |
| **图像模态（`480 × 640` RGB）** | 双工业相机 AV1 视频 `observation.images.logitech_1` / `logitech_2`（30 FPS，默认抽取主相机 `frame_stride=6` 即 5 Hz，约 9,580 帧；可选启用双相机） |
| **时序传感器模态** | Parquet 同步 **12 通道 @ 30 Hz** 连续时序（6 轴状态 `observation.state` + 6 轴指令 `action`），精确附带逐帧时间戳 |
| **任务与标签** | **原生逐帧二分类**：`normal`（`0`）/ `anomaly`（`1`），精确标注每段作业中异常起止区间 |
| **防泄漏划分** | 严格按 `episode_id` 分层分组划分（默认 `70% / 15% / 15%`，按任务覆盖异常作业段，零同段帧泄漏） |

> **向未来 `≥1K` 自采图像平滑迁移**：视觉编码器 `ExtensibleVisualEncoder`（默认 `custom_hr`）本身面向高分辨率图像设计。当前公开数据以 `image_size: 512`（`32×8` 的整数倍）运行；未来切换至自采 `≥1K` 图像时，**无需改动网络结构**，仅需将配置中的 `image_size` 调整为 `1024`（并保持流式加载 `cache_images: false`）即可。

## 目录结构

```text
.
├── configs/default.yaml              # 全相对路径与超参数统一配置（device: auto）
├── data/
│   ├── download.py                   # Hugging Face 按需拉取 BotFails 工业子集与 Parquet/AV1 解码提取
│   ├── temporal_index.py             # 核心：时间窗对齐索引、高分辨加载与跨模态查询接口
│   └── dataset.py                    # 作业段分层防泄漏划分、标准化器、Dataset 与合成数据生成器
├── docs/
│   ├── DECISION.md                   # 最终锁定方案与 BotFails-Industrial 数据说明
│   └── paper_and_architecture_plan.md
├── engine/
│   ├── metrics.py                    # 二分类指标（Acc / Macro-F1 / AUROC / ECE / 混淆矩阵）
│   ├── trainer.py                    # Warmup-Cosine / Modality Dropout / ModelEMA / 梯度累积 / 断点续训
│   └── onnx_export.py                # ONNX Opset-17 静态图导出与 ORT 数值一致性校验
├── models/
│   ├── sensor_encoder.py             # 双尺度现代纯卷积时序编码器（ModernConv1D，自适应窗口长度）
│   ├── visual_encoder.py             # 高分辨率可扩展双光谱视觉编码器（custom_hr / custom_32 / timm）
│   ├── fusion.py                     # DLB-CA 正交瓶颈交互 + UQ-Gate EMA 去偏质量门控
│   ├── baselines.py                  # 单模态基线（sensor_only / image_only）
│   └── dr_qgate_net.py               # DR-QGateNet 主模型、联合损失与 ONNX 包装器
├── scripts/
│   ├── prepare_data.py               # 一键拉取 BotFails 工业子集、提取帧/时序并构建对齐索引缓存
│   ├── prepare_4sensor_data.py       # 单图像 + 4 传感器×3 特征（当前值+变化率+滚动标准差）数据准备
│   ├── visualize_runs.py             # 训练曲线、混淆矩阵、异常区间时序图与跨实验对比表生成器
│   ├── package_artifacts.py          # 将有用权重、日志、指标与图表打包为下载压缩包
│   ├── colab_train.ipynb             # Colab T4 一键拉数据、训练、可视化与打包笔记本（含目录）
│   ├── kaggle_train.ipynb            # Kaggle GPU 一键拉数据、训练、可视化与打包笔记本（含目录）
│   ├── colab_train_4sensor.ipynb     # Colab T4（单图像 + 4 传感器×3 特征，支持双数据源）
│   └── kaggle_train_4sensor.ipynb    # Kaggle GPU（单图像 + 4 传感器×3 特征，支持双数据源）
├── tests/
│   ├── test_temporal_index.py        # 时间对齐索引、帧级标签与分层防泄漏单元测试
│   └── test_models_and_pipeline.py   # 全模型前/反向、1024 输入、正交性、双光谱接口与 ONNX 测试
├── train.py                          # 训练入口（支持 --fast_dev_run、--resume、--image_size、--visual_backbone）
└── infer.py                          # 推理入口（支持按时间范围 / 单时刻查询、--drop_image 与 ONNX 导出）
```

## 高分辨率（≥1K 就绪）架构与训练设计

- **默认视觉主干 `custom_hr`**：采用 `4×` 早期下采样 Stem + 4-Stage `InvertedResidualSE` 骨干（总下采样 `32×`）+ ONNX 兼容多尺度汇聚（`16×` 中层 + `32×` 深层特征）→ **`8×8`（64）视觉 Token**，同时保留 `aux_stem` + `SpectralCrossGate` 双光谱/双视角扩展接口。
- **可选主干切换**（`configs/default.yaml` 或 `--visual_backbone`）：`custom_hr`（默认轻量高分辨）、`custom_32`（低分辨兼容）、`mobilenetv3_large` / `convnext_atto`（可选轻量 `timm` 预训练主干，懒加载）。
- **自适应双尺度时序编码**：`DualScaleModernConvEncoder` 按 `window_samples` 自动计算宏/微两路 `Patch Conv1d` 步长（当前 `12×64` 与未来高频 `3×512` 均精确输出 `16` 个时序 Token，无动态池化）。
- **流式管线与训练稳定性**：默认 `cache_images: false`（`num_workers: 2` + `persistent_workers`）、`ModelEMA`（`decay: 0.995`）、梯度累积（`batch_size: 16` × `grad_accum_steps: 2`）及 FP32 稳定训练（`amp: false`）。

## 快速开始（无下载合成数据冒烟测试）

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行单元测试
pytest -v tests/

# 3. 使用与 BotFails 同构的迷你合成数据执行全链路冒烟测试
python3 train.py --config configs/default.yaml --synthetic --data_root outputs/smoke_data --output_dir outputs/smoke_run --image_size 256 --fast_dev_run

# 4. 按时间范围查询推理并导出 ONNX + ORT 校验
python3 infer.py --config configs/default.yaml --data_root outputs/smoke_data --checkpoint outputs/smoke_run/best.pt --mode range --episode_id industrial_soldering_ep000 --t_start 0.0 --t_end 5.0 --export_onnx outputs/smoke_run/dr_qgate_net.onnx
```

## 云端 GPU 正式训练（Colab / Kaggle）

> **自动下载与目录导航**：两份笔记本均内置 **Table of Contents** 章节导航，并在运行时自动从 Hugging Face 拉取 `kantine/BotFails` 工业 4 任务子集（仓库不包含数据集与权重文件）。第 6 格默认 `RUN_BASELINES = False`，如需运行单模态基线对照（`sensor_only` / `image_only`）改为 `True` 即可。
>
> **日志、可视化与打包下载**：训练输出自动追加保存至各实验目录 `train.log`，数据准备、推理、可视化与打包日志保存在 `runs/logs/`；训练完成后自动生成训练曲线、二分类混淆矩阵、含真实异常区间阴影的推理时序图与汇总表（`runs/plots/runs_summary.md`），并打包有用产物为 `multimodal_fusion_artifacts.zip` 供下载到本地。

### Google Colab（GPU T4）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vi0let-dev/laser-weld-multimodal-fusion/blob/main/scripts/colab_train.ipynb)

### Kaggle（GPU T4 x2 / P100）

运行前请在右侧 **Notebook Settings** 中开启 **Accelerator: GPU T4 x2 / GPU P100** 与 **Internet: On**；代码与数据存放在 `/tmp/multimodal_fusion/repo`，持久化输出位于 `/kaggle/working/runs` 与 `/kaggle/working/multimodal_fusion_artifacts.zip`：

[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://raw.githubusercontent.com/vi0let-dev/laser-weld-multimodal-fusion/main/scripts/kaggle_train.ipynb)

### 单图像 + 4 传感器 × 3 特征（12 通道）专用版

面向 **单路图像 + 4 个传感器 ×（当前值 + 变化率 + 滑动窗口标准差）= 12 通道** 的云端笔记本（模型结构、二分类流程、基线选项、日志、可视化、ONNX 导出与打包保持一致；第 4 格默认 `DATA_SOURCE = 'botfails_4sensor'` 开箱即跑，也可切换为 `'custom'` 接入自采 `episodes/<episode_id>/sensor.csv` + 单相机 `frames/`，兼容 4 列原始值或 12 列预计算特征）：

- **Colab（T4）**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vi0let-dev/laser-weld-multimodal-fusion/blob/main/scripts/colab_train_4sensor.ipynb)
- **Kaggle（GPU T4 x2 / P100）**：[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://raw.githubusercontent.com/vi0let-dev/laser-weld-multimodal-fusion/main/scripts/kaggle_train_4sensor.ipynb)

### 手动命令行分步运行

```bash
# 1. 下载 BotFails 工业 4 任务子集、抽取视频帧/时序并构建时间对齐索引
python3 scripts/prepare_data.py --config configs/default.yaml --camera_key logitech_1 --frame_stride 6

# 2. 训练 DR-QGateNet（后续自采 >=1K 图像可改 --image_size 1024 或 --visual_backbone mobilenetv3_large）
python3 train.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --model dr_qgate_net --output_dir runs/dr_qgate_net

# 3. 断点续训
python3 train.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --model dr_qgate_net --output_dir runs/dr_qgate_net --resume runs/dr_qgate_net/last.pt

# 4. 可选单模态基线对照
python3 train.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --model sensor_only --output_dir runs/sensor_only
python3 train.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --model image_only --output_dir runs/image_only

# 5. 跨模态时间范围推理 + 缺失视觉降级验证 + 导出 ONNX
python3 infer.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --checkpoint runs/dr_qgate_net/best.pt --mode range --episode_id industrial_soldering_ep005 --t_start 0.0 --t_end 29.8 --export_onnx runs/dr_qgate_net/dr_qgate_net.onnx
python3 infer.py --config configs/default.yaml --index_cache data/processed/temporal_index.json --checkpoint runs/dr_qgate_net/best.pt --mode single --episode_id industrial_soldering_ep005 --timestamp 15.0 --drop_image
```
