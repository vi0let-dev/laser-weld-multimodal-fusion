# 项目最终决策文档（`DECISION.md`）

> **决策状态**：已锁定（Locked）
> **核心原则**：严格 **Clean-Room** 从零独立实现（仅借鉴论文架构思想与数学机理，不复制外部仓库代码）；零绝对路径硬编码；适配 **≥1K 高分辨率工业图像 + 1000 Hz 多轴传感器时序** 联合融合、云端 GPU 训练与 ONNX Opset-17 静态图部署。

---

## 1. 最终选定数据集：`Nonastreda`

| 项目 | 详情 |
| :--- | :--- |
| **数据集名称** | **Nonastreda Multimodal Dataset for Efficient Tool Wear State Monitoring**（*Data in Brief* 2025, DOI `10.1016/j.dib.2025.111905`） |
| **公开来源与协议** | Hugging Face [`hubtru/nonastreda`](https://huggingface.co/datasets/hubtru/nonastreda)（Mendeley DOI `10.17632/m892d2wtzh.1`），**CC BY 4.0** 公开免审批 |
| **图像模态（≥1K RGB）** | `tool/*.jpg`：**`3100 × 1000` RGB**（默认主视觉模态）；`chip/*.jpg`：**`1024 × 1024` RGB**；可选辅助灰度图 `work/*.png`（`512 × 512`） |
| **传感器时序模态** | `raw/forces_xyz_raw.mat`（MATLAB v5 cell array `baseDatastore`, 形状 `(512, 5)`，第 0 列为文件名，第 3 列为 **`(3, N)` 1000 Hz 三轴切削力 $F_x, F_y, F_z$**，每样本约 97k 点） |
| **规模与任务** | **512 个样本**（10 把独立刀具 `T1`–`T10`），三分类状态识别：`sharp`（0）、`used`（1）、`dulled`（2） |
| **防泄漏划分** | 严格按 **`tool_id`** 分组划分（默认 `60% / 20% / 20%` → 6 训练 / 2 验证 / 2 测试刀具），传感器标准化仅在训练刀具上拟合 |

### 数据工程对策

1. **按需拉取与一次性提取**：`data/download.py` 通过 `huggingface_hub.snapshot_download` 仅下载 `metadata.csv`、`raw/forces_xyz_raw.mat` 与选定图像模态目录（`tool/*` 或 `chip/*`），并一次性将 `baseDatastore` 内的力信号提取为 `sensors/{sample_id}.npy`，避免训练/推理重复解析约 270 MB 的 `.mat` 文件。
2. **高分辨率流式加载**：默认 `cache_images: false` + `DataLoader(num_workers=2, persistent_workers=True)`，配合 `resize_mode`（`resize` / `center_crop`）与 `image_norm_mode`（`imagenet` / `zero_one` / `zscore`）；传感器 `.npy` 文件保持全量内存缓存（`max_cached_samples: null`）。
3. **跨模态时间窗索引与降级**：`data/temporal_index.py` 提供 `query_at_timestamp` 与 `query_by_time_range(sample_id, t_start, t_end, step_s)`，支持 `--drop_image` / 缺失图像自动置 `modality_mask=[1.0, 0.0]` 并触发缺失原型降级。

---

## 2. 架构选型：`DR-QGateNet`（高分辨率升级版）

针对 **≥1K RGB 工业图像 + 1000 Hz 三轴切削力波形**，保留 `DualScaleModernConvEncoder`、`DLBCrossAttention` 与 `UnbiasedQualityGate` 核心融合结构，升级视觉编码器为 `ExtensibleVisualEncoder`（默认 `custom_hr`）：

| 阶段 / 模块 | 输入张量 | 核心算子（ONNX Opset-17 原生） | 输出张量 |
| :--- | :--- | :--- | :--- |
| **输入层** | `sensor: (B, 3, 512)`<br>`image: (B, 3, H, W)`（默认 `512×512`，支持 `1024×1024`）<br>`modality_mask: (B, 2)` | `0.512 s @ 1000 Hz` 三轴切削力窗口 + 缩放/裁剪归一化后的高分辨 RGB 图像 + 模态掩码 | — |
| **1. 双尺度时序编码器**<br>`DualScaleModernConvEncoder` | `sensor: (B, 3, 512)` | 宏观趋势支路（`AvgPool1d(4)` + `Patch Conv1d` + 2× `ModernConv1DBlock`）+ 微观动态支路（窗口中心化 + `Patch Conv1d` + 2× `ModernConv1DBlock`）→ 通道门控汇合 | `H_s: (B, 16, 128)` |
| **2. 高分辨可扩展视觉编码器**<br>`ExtensibleVisualEncoder` | `image: (B, 3, H, W)`<br>*（双光模式另接 `aux_image` + `aux_mask`）* | `custom_hr`：`4×` 早期下采样 Stem + 4-Stage `InvertedResidualSE`（`32×` 总下采样）+ 多尺度汇聚（`16×` + `32×`）→ `8×8` Token 网格；可选 `custom_32`、`mobilenetv3_large`、`convnext_atto` | `H_v: (B, 64, 128)` |
| **3. 正交解耦潜在瓶颈交互**<br>`DLBCrossAttention` | `H_s: (B, 16, 128)`<br>`H_v: (B, 64, 128)`<br>`modality_mask: (B, 2)` | 逐样本解析 Frobenius 正交分解（`P_m ⊥ S_m`）→ `M=4` 瓶颈锚点 Gather-Scatter 纯矩阵乘 MHA（线性复杂度）→ 门控私有残差回注 + 注意力池化 | `u_s, u_v: (B, 128)` |
| **4. 无偏质量感知门控**<br>`UnbiasedQualityGate` | `u_s, u_v: (B, 128)`<br>`modality_mask: (B, 2)` | 缺失模态原型 `e_miss` + 噪声校准不确定性头 `log_sigma2` + 训练期 EMA 依赖度先验 `ema_alpha`（评估/ONNX 固化为静态常量） | `z_fused: (B, 128)`<br>`modality_weights: (B, 2)` |
| **5. 分类头与辅助头** | `z_fused, u_s, u_v: (B, 128)` | `LayerNorm` → `Dropout` → `Linear(128, 3)` | `logits: (B, 3)`<br>`aux_logits: dict` |

---

## 3. 训练与验证范围

- **主模型与单模态基线**：`dr_qgate_net`（主模型），`sensor_only` 与 `image_only`（两个单模态基线对照，可通过笔记本 `RUN_BASELINES` 开关按需运行）。
- **训练稳定化**：FP32 数值稳定训练（`amp: false`）+ Warmup-Cosine 学习率 + Modality Dropout + `ModelEMA`（`decay=0.995`）+ 梯度累积（`batch_size=16, grad_accum_steps=2`）+ 断点续训与 `train.log` 实时落盘。
- **预留扩展**：支持将 `model.use_dual_spectrum` 设为 `true` 以接入 `work/*.png`（或未来红外/可见光双光谱配对图）。
