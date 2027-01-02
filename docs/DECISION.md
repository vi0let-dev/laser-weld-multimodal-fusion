# 项目最终决策文档（`DECISION.md`）

> **决策状态**：已锁定（Locked）
> **核心原则**：严格 **Clean-Room** 从零独立实现（仅借鉴论文架构思想与数学机理，不复制外部仓库代码）；零绝对路径硬编码；面向 **二分类多模态异常识别** 并保留对后续 **≥1K 自采高分辨率图像** 的无缝扩展能力。

---

## 1. 最终选定数据集：`kantine/BotFails`（工业 4 任务合集）

| 项目 | 详情 |
| :--- | :--- |
| **数据集名称** | **BotFails: A Multimodal Dataset for Robotic Failure Detection**（仅取全部 4 个工业任务子集） |
| **公开来源与协议** | Hugging Face [`kantine/BotFails`](https://huggingface.co/datasets/kantine/BotFails)，**Apache-2.0** 公开免审批 |
| **工业子任务（50 段作业）** | `industrial_soldering_anomaly`（15 段，13,440 帧）、`industrial_screws_sorting_anomaly`（10 段，14,926 帧）、`industrial_robothon_hatchAndProbe_anomaly`（15 段，20,149 帧）、`industrial_robothon_buttons_anomaly`（10 段，8,960 帧） |
| **图像模态（`480 × 640` RGB）** | 双工业相机 AV1 视频 `observation.images.logitech_1` / `logitech_2`（30 FPS，默认抽取主相机 `frame_stride=6` 即 5 Hz，约 9,580 帧；可选 `include_aux_camera: true` 启用双视角） |
| **传感器时序模态** | Parquet 同步 **12 通道 @ 30 Hz** 连续时序（6 轴状态 `observation.state` + 6 轴指令 `action`），附带精确帧级时间戳 |
| **任务与标签** | **原生逐帧二分类**：`normal`（`0`）/ `anomaly`（`1`），精确标注每段作业异常起止区间 |
| **防泄漏划分** | 严格按 **`episode_id`** 分层分组划分（默认 `70% / 15% / 15%`，按任务覆盖含异常的作业段），传感器标准化仅在训练集作业段上拟合 |

### 数据工程对策

1. **按需拉取与级联 AV1 解码**：`data/download.py` 仅下载 4 个工业任务的 Parquet、标签 CSV 与目标相机 MP4，并按 **PyAV (`av`) → `ffmpeg` → OpenCV** 级联解码抽取 JPEG 帧至 `extracted/{episode_id}/frames/`，同步保存 `sensor.npy`、`timestamps.npy`、`labels.npy` 与 `meta.json`。
2. **流式加载与 ≥1K 兼容**：默认 `cache_images: false` + `DataLoader(num_workers=2, persistent_workers=True)`，支持 `resize_mode`（`resize` / `center_crop`）与 `image_norm_mode`（`imagenet` / `zero_one` / `zscore`）；传感器 `.npy` 数组保持全量内存缓存（`max_cached_episodes: null`）。
3. **跨模态时间窗索引与降级**：`data/temporal_index.py` 提供 `query_at_timestamp` 与 `query_by_time_range(episode_id, t_start, t_end)`，支持 `--drop_image` / 缺失视觉自动置 `modality_mask=[1.0, 0.0]` 并触发缺失原型降级。

---

## 2. 架构选型：`DR-QGateNet`（高分辨率就绪版）

| 阶段 / 模块 | 输入张量 | 核心算子（ONNX Opset-17 原生） | 输出张量 |
| :--- | :--- | :--- | :--- |
| **输入层** | `sensor: (B, 12, 64)`<br>`image: (B, 3, H, W)`（默认 `512×512`，支持 `1024×1024`）<br>`modality_mask: (B, 2)` | `2.13 s @ 30 Hz` 12 通道时序窗口 + 缩放/裁剪归一化后的 RGB 图像 + 模态掩码 | — |
| **1. 双尺度时序编码器**<br>`DualScaleModernConvEncoder` | `sensor: (B, 12, 64)` | 自适应窗口步长：宏观支路（`AvgPool1d(2)` + `Patch Conv1d(k=2,s=2)` + 2× `ModernConv1DBlock`）+ 微观支路（窗口中心化 + `Patch Conv1d(k=4,s=4)` + 2× `ModernConv1DBlock`）→ 通道门控汇合 | `H_s: (B, 16, 128)` |
| **2. 高分辨可扩展视觉编码器**<br>`ExtensibleVisualEncoder` | `image: (B, 3, H, W)`<br>*（双光/双视角另接 `aux_image` + `aux_mask`）* | `custom_hr`：`4×` 早期下采样 Stem + 4-Stage `InvertedResidualSE`（`32×` 总下采样）+ 多尺度汇聚（`16×` + `32×`）→ `8×8` Token 网格；可选 `custom_32`、`mobilenetv3_large`、`convnext_atto` | `H_v: (B, 64, 128)` |
| **3. 正交解耦潜在瓶颈交互**<br>`DLBCrossAttention` | `H_s: (B, 16, 128)`<br>`H_v: (B, 64, 128)`<br>`modality_mask: (B, 2)` | 逐样本解析 Frobenius 正交分解（`P_m ⊥ S_m`）→ `M=4` 瓶颈锚点 Gather-Scatter 纯矩阵乘 MHA（线性复杂度）→ 门控私有残差回注 + 注意力池化 | `u_s, u_v: (B, 128)` |
| **4. 无偏质量感知门控**<br>`UnbiasedQualityGate` | `u_s, u_v: (B, 128)`<br>`modality_mask: (B, 2)` | 缺失模态原型 `e_miss` + 噪声校准不确定性头 `log_sigma2` + 训练期 EMA 依赖度先验 `ema_alpha`（评估/ONNX 固化为静态常量） | `z_fused: (B, 128)`<br>`modality_weights: (B, 2)` |
| **5. 二分类头与辅助头** | `z_fused, u_s, u_v: (B, 128)` | `LayerNorm` → `Dropout` → `Linear(128, 2)` | `logits: (B, 2)`<br>`aux_logits: dict` |

---

## 3. 训练与验证范围

- **主模型与单模态基线**：`dr_qgate_net`（主模型），`sensor_only` 与 `image_only`（两个单模态基线对照，可通过笔记本 `RUN_BASELINES` 开关按需运行）。
- **训练稳定化**：FP32 数值稳定训练（`amp: false`）+ Warmup-Cosine 学习率 + Modality Dropout + `ModelEMA`（`decay=0.995`）+ 梯度累积（`batch_size=16, grad_accum_steps=2`）+ 断点续训与 `train.log` 实时落盘。
- **预留扩展**：支持将 `model.use_dual_spectrum` 设为 `true` 以接入第二路相机 `logitech_2` 或未来红外/可见光双光谱配对图像，并将 `image_size` 调至 `1024` 适配 `≥1K` 自采数据。
