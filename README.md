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
│   ├── paper_and_architecture_plan.md
│   └── figures/                      # README 实验结果可视化图表
├── engine/
│   ├── metrics.py                    # 分类指标（Acc / Macro-F1 / AUROC / ECE / 混淆矩阵）
│   ├── trainer.py                    # Warmup-Cosine / Modality Dropout / EMA / 断点续训
│   └── onnx_export.py                # ONNX Opset-17 静态图导出与 ORT 数值一致性校验
├── models/
│   ├── sensor_encoder.py             # 双尺度现代纯卷积时序编码器（ModernConv1D）
│   ├── visual_encoder.py             # 可插拔双光谱视觉编码器（单光 IR / 预留 RGB+IR）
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

## 实验结果与跨模态推理示例

以下结果基于 **Laser Beam Butt Welding** 公开数据集按 `weld_id` 分组并按工况（`001`/`002`）分层 `70% / 15% / 15%` 零泄漏划分，统一使用 30 epoch FP32 训练配置（`configs/default.yaml`，随机种子 `42`）。数据集共索引 100 条焊缝（97 条有标注，16,362 帧，其中 `sound` 10,877 帧、`unsound` 5,485 帧），并天然包含 2 条真实缺失 LWIR 热成像焊缝（`001-015`、`002-047`）。

### 1. 主模型与单模态基线对比

| 模型 | 参数量 | Best Val Macro-F1 | Test Macro-F1 | Test Acc | Test Precision | Test Recall | Test AUROC | Test ECE | 平均模态权重 `[Sensor, Visual]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dr_qgate_net`** | 969,043 | **0.9817** | **0.9764** | **0.9786** | **0.9789** | **0.9740** | **0.9979** | 0.0232 | `[0.5408, 0.4592]` |
| `image_only` | 281,291 | 0.9808 | 0.9738 | 0.9763 | 0.9758 | 0.9719 | 0.9873 | 0.0195 | `[0.0000, 1.0000]` |
| `sensor_only` | 445,955 | 0.9621 | 0.9375 | 0.9447 | 0.9517 | 0.9270 | 0.9927 | **0.0131** | `[1.0000, 0.0000]` |

- `dr_qgate_net` 在验证集与测试集的核心判别指标（`Macro-F1`、`Accuracy`、`Precision`、`Recall`、`AUROC`）上均优于两个单模态基线；测试集 `Macro-F1` 较 `image_only` 提升 `+0.26%`、较 `sensor_only` 提升 `+3.88%`，`AUROC` 达到 `0.9979`。
- 融合模型学到了均衡的模态权重（`[0.5408, 0.4592]`），在有效利用两种模态互补信息的同时避免了单模态主导。

### 2. 训练曲线与模型对比可视化

![DR-QGateNet Training Curves](docs/figures/dr_qgate_net_training_curves.png)

![DR-QGateNet Test Confusion Matrix](docs/figures/dr_qgate_net_confusion_matrix.png)

![Cross-Run Comparison](docs/figures/runs_comparison.png)

### 3. 跨模态时间范围查询、缺失模态降级与 ONNX 导出校验

- **时间范围联合查询（`001-000`, `2.0s–5.0s`）**：共检索到 `3,001` 条传感采样记录与 `22` 帧对齐 LWIR 图像，逐帧联合预测与标注全部一致（`sound`），且动态模态权重随焊缝过程平滑调整。

![DR-QGateNet Inference Timeline](docs/figures/dr_qgate_net_inference_timeline.png)

- **真实缺失 LWIR 焊缝降级（`001-015`, `t=2.0s`）**：自动识别无对应热成像帧，返回 `modality_mask=[1.0, 0.0]`、`modality_weights=[1.0, 0.0]`，基于传感器窗口 `[1.744s, 2.255s]` 稳定输出 `sound`（概率 `0.9721`）。
- **ONNX Opset-17 静态图导出校验**：导出模型体积 **3.81 MB**（`3,995,112` bytes），与 PyTorch 数值对齐校验全部通过（容差 `1e-4`）：
  - `max_abs_diff_logits`: `7.15e-07`
  - `max_abs_diff_weights`: `1.19e-07`
  - `max_abs_diff_missing_lwir`: `7.15e-07`

## 云端 GPU 正式训练（Colab / Kaggle）

> **运行时长说明**：默认已开启传感器与 LWIR 热图全量内存缓存（总计 < 90 MB RAM），且两份笔记本第 6 格默认设置 `RUN_BASELINES = False`，一键 **Run All** 会快速完成主模型 `DR-QGateNet` 训练 + 推理 + ONNX 导出 + 可视化 + 打包；如需补跑单模态基线对照（`sensor_only` / `image_only`），将第 6 格改为 `RUN_BASELINES = True` 即可。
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
