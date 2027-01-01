# 项目最终决策文档（`DECISION.md`）

> **决策状态**：已锁定（Locked）
> **核心原则**：严格 **Clean-Room** 从零独立实现（仅借鉴论文架构思想与数学机理，严禁克隆或复制任何外部仓库代码）；零绝对路径硬编码；适配“本地无 GPU 开发测试 + Colab T4 单卡正式训练 + ONNX 静态图轻量部署”。

---

## 1. 最终选定数据集

### 1.1 数据集基本信息与可下载性核验

| 项目 | 详情 |
| :--- | :--- |
| **数据集名称** | **Dataset for Weld Seam Analysis and Discontinuity Prediction for Laser Beam Butt Welding**（TU Ilmenau, *Data in Brief* 2025, 59:111381） |
| **官方 DOI** | `10.6084/m9.figshare.27877413.v1`（Figshare Article `27877413`） |
| **实测直链** | `https://ndownloader.figshare.com/files/50684688`（`Dataset.zip`） |
| **核验结果** | 无需人工审批、免费公开直下；实测 `curl -L --range 0-63` 跳转 Cloudflare R2 返回 `HTTP 206`，文件头为标准 ZIP 魔数 `PK\x03\x04` |
| **压缩包大小** | **86.25 MB**（`90,442,191` 字节，远低于 5 GB 上限；共 37,310 个条目） |
| **论文参考** | [Data in Brief (PMC11914272)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11914272/) |

### 1.2 为何优于其他候选数据集

1. **vs. PRONTO（Zenodo `1341583`, 1.7 GB）**：实测脚本请求 Zenodo API 返回 `HTTP 403 Forbidden`，不利于 Colab 一键自动拉取与复现；且多通道音视频体积更大、预处理链路更重。
2. **vs. Nonastreda（Hugging Face, 2.55 GB）**：属于离散铣削刀片快照 + `.mat` 大数组，缺乏连续物理时间戳同步流。
3. **本数据集优势**：86.25 MB 极速拉取、格式干净（CSV + TIFF）、自带 24 V EtherCAT 硬件触发同步、含 **100 次独立焊缝**与 **16,362 帧精细标注**，同时天然包含 **2 条真实缺失图像模态的焊缝**（`001-015`、`002-047`），可直接验证缺失模态降级鲁棒性。

### 1.3 核实后的目录与字段结构

```text
Dataset/
├── Raw/
│   ├── Inductive_Probes/
│   │   ├── 001/001-000.csv ... 001-049.csv   # 工况 001：1 m/min, 400 W（约 19–21 s，1000 Hz）
│   │   └── 002/002-000.csv ... 002-049.csv   # 工况 002：5 m/min, 1000 W（约 4.1 s，1000 Hz）
│   └── LWIR/
│       ├── 001-000/001-000-001.tiff ...      # 32×32 长波红外热成像帧（部分 0 起始，部分 1 起始）
│       ├── 001-015-missing-data/             # 真实缺失 LWIR 焊缝（保留电感探头 CSV）
│       └── 002-047-missing-data/             # 真实缺失 LWIR 焊缝（保留电感探头 CSV）
├── Preprocessed/
│   ├── Inductiv_Probes/                      # ⚠️ 目录拼写缺 "e" 且 .npy 形状不统一（见避坑）
│   └── LWIR/
│       ├── Labels/001-000.csv ...            # 97 份 CSV（缺 001-015, 002-002, 002-047）
│       └── Labeled_Frames/{weld_id}/{sound|unsound}/{weld_id}-{frame:03d}.tiff
└── read_files.ipynb
```

- **传感器 CSV 字段（统一格式）**：`Time (s),Trigger (V),Taster 1 (mm),Taster 2 (mm),Taster 3 (mm)`，采样率 **1000 Hz**（`dt = 0.001 s`）。三支电感位移探头分别布置在可动钢板起点、中点、末端（精度 4 μm，量程 ±2 mm）。
- **标签 CSV 字段**：`,Frame,Label`，包含三类标签 `Beginning`（焊缝起弧前无热辐射帧）、`Sound`（10,877 帧，标签 `0`）、`Unsound`（5,485 帧，标签 `1`）。二分类任务默认过滤 `Beginning`（可通过配置 `include_beginning` 开关切换）。

### 1.4 实测发现的关键数据陷阱与对策

| 核实发现的问题 | 工程对策 |
| :--- | :--- |
| `Preprocessed/Inductiv_Probes/*.npy` 目录拼写缺 `e`，且不同批次数组形状在 `(4, T)` 与 `(3, T)` 间不一致 | **统一读取 `Raw/Inductive_Probes/{001,002}/{weld_id}.csv`**，确保三通道位移与物理时间戳字段 100% 一致 |
| LWIR TIFF 跨采集批次编码不同：Session 1（`001-000..014`, `002-000..014`）为 `I;16`（约 `10,000–37,000` 计数），Session 2（`001-016..049`, `002-015..049`）为 `F`（float32 开尔文温度约 `430–450`） | 读取时统一转为 `float32`，并执行**单帧辐射 Z-score 标准化** `(x - mean) / (std + 1e-6)`，对仿射标定变换 `a*T + b` 严格不变；**严禁**对热成像施加色彩抖动增强 |
| 帧编号存在 0 起始（如 `0..372`）与 1 起始（如 `1..219`）混用，且实际帧率随批次在 `~10–31 Hz` 间波动 | 按每条焊缝的 24 V 触发起止时间与实际帧编号范围做线性映射：`t_frame(k) = ((k - f_min) / max(f_max - f_min, 1)) * T_end`；并保留可配置物理滞后参数 `lag_offset_s`（相机位于激光点后 115 mm） |
| 同一焊缝相邻滑窗高度自相关 | **严格按 `weld_id` 分组并按工况 `001`/`002` 分层划分**（默认 `70% / 15% / 15%`），传感器均值/标准差仅在训练焊缝上拟合，彻底杜绝数据泄漏 |
| `001-015`、`002-047` 真实缺少 LWIR 帧 | 索引层标记 `has_lwir=False`，查询与推理自动返回 `modality_mask=[1.0, 0.0]` 并触发缺失原型降级 |

---

## 2. 最终选定原创架构：`DR-QGateNet`

*(Dual-Scale Disentangled & Quality-Calibrated Bottleneck Fusion Network)*

参考 [paper_and_architecture_plan.md](./paper_and_architecture_plan.md) 的方案一，针对激光对接焊“**3 通道 1 kHz 位移时序 + 32×32 单通道 LWIR 热成像（预留双光谱 RGB+IR 扩展接口）**”做了精确维度定制。总参数量约 **1.0M–1.2M**，Colab T4 显存占用 **< 1.5 GB**，全部算子为标准 **ONNX Opset-17** 静态原语。

### 2.1 输入输出与张量维度流转表（以 `B=32, D=128, N_t=16, N_v=16, M=4` 为例）

| 阶段 / 模块 | 输入张量 | 核心算子（全部 ONNX 原生） | 输出张量 |
| :--- | :--- | :--- | :--- |
| **输入层** | `sensor: (B, 3, 512)`<br>`image: (B, 1, 32, 32)`<br>`modality_mask: (B, 2)`<br>*（可扩展 `aux_image: (B, 3, 32, 32)`）* | `0.512 s @ 1000 Hz` 3 通道探头窗口 + 单帧标准化热图 + `[sensor_valid, visual_valid]` 掩码 | — |
| **1. 双尺度现代卷积时序编码器**<br>`DualScaleModernConvEncoder` | `sensor: (B, 3, 512)` | **宏观趋势支路**（`AvgPool1d(4)` → `(B,3,128)` → Patch `Conv1d(k=8,s=8)` → 2× `ModernConv1DBlock(D=128, k=7)`，保留绝对间隙 mm）+ **微观动态支路**（窗口中心化 `x - mean_t(x)` → Patch `Conv1d(k=32,s=32)` → 2× `ModernConv1DBlock(D=128, k=7)`，捕捉局部突变）→ 逐时间步 Sigmoid 通道门控 + 位置编码 | `H_s: (B, 16, 128)` |
| **2. 可插拔双光谱视觉编码器**<br>`ExtensibleVisualEncoder` | `image: (B, 1, 32, 32)`<br>*（双光模式另接 `aux_image` + `aux_mask`）* | 独立浅层 `primary_stem` (`Conv2d(1→32, k=3, s=1)`)；若 `use_dual_spectrum=True` 启用 `aux_stem` (`Conv2d(3→32, k=3, s=1)`) 与中层 `SpectralCrossGate`（通道 SE + 空间门控，尊重 `aux_mask`）；共享 3-Stage 轻量 `InvertedResidualSE` 骨干（`32→16→8→4`，通道 `48→96→128`）→ `AdaptiveAvgPool2d((4,4))` → 线性投影 + 2D 位置编码 | `H_v: (B, 16, 128)` |
| **3. 创新点一：正交解耦潜在瓶颈交互**<br>`DLBCrossAttention` | `H_s, H_v: (B, 16, 128)`<br>`modality_mask: (B, 2)` | 逐样本解析 **Frobenius 正交分解**（`S_m = H_m W_sh`，`P_m ⊥ S_m`）→ `M=4` 可学习瓶颈锚点 `Z_bot: (B, 4, 128)` 执行 Gather-Scatter 纯矩阵乘 `CleanRoomMHA`（加性浮点掩码 `(1 - mask) * (-1e4)`）→ 门控私有残差回注 → 注意力池化 | `u_s, u_v: (B, 128)` |
| **4. 创新点二：无偏质量感知门控**<br>`UnbiasedQualityGate` | `u_s, u_v: (B, 128)`<br>`modality_mask: (B, 2)` | 静态掩码混合缺失模态原型 `e_miss` → 噪声感知不确定性头预测 `log_sigma2`（裁剪 `[-6, 6]`，训练期施控噪 + 梯度阻断 `detach()`）→ 读取训练期 **EMA 模态依赖度先验** `ema_alpha`（`register_buffer`，评估/ONNX 推理固化为常量）→ 加权融合 | `z_fused: (B, 128)`<br>`modality_weights: (B, 2)` |
| **5. 任务头与辅助头** | `z_fused, u_s, u_v: (B, 128)` | `LayerNorm` → `Dropout` → `Linear(128, 2)`（主头 + 传感器/视觉单模态辅助头） | `logits: (B, 2)`<br>`aux_logits: dict` |

### 2.2 两个核心原创点

1. **解析 Frobenius 正交解耦 + 线性潜在瓶颈交叉注意力（`DLB-CA`）**：
   $$S_m = H_m W_m^{\text{sh}}, \qquad P_m = H_m - \frac{\langle H_m, S_m \rangle_F}{\|S_m\|_F^2 + \epsilon} S_m \quad \Longrightarrow \quad \langle P_m, S_m \rangle_F = 0$$
   先在潜空间将跨模态共享语义 $S_m$ 与模态私有特征 $P_m$ 严格正交解耦，再通过 $M=4$ 锚点进行 Gather-Scatter 交互，复杂度从 $O(N_s N_v D)$ 降至线性 $O((N_s + N_v) M D)$。既防止热图背景伪影或传感器高频尖峰互相污染，又作为信息瓶颈抑制中小样本过拟合。
2. **训练期 EMA 去偏的无偏质量门控（`UQ-Gate`）**：
   $$w_m = \operatorname{Softmax}_m\!\Big(-\tau \log \sigma_m^2 - \gamma \log(\bar{\alpha}_m + \epsilon) + (1 - \text{mask}_m)\cdot(-10^4)\Big)$$
   不确定性头通过受控高斯扰动 + `detach()` 阻断梯度校准噪声强度 $\log\sigma_m^2$，结合训练期 EMA 统计的单模态移除 logit 偏移先验 $\bar{\alpha}_m$ 消除“强模态对弱模态的双重抑制”。**推理与导出 ONNX 时 $\bar{\alpha}_m$ 固化为静态 buffer，实现单次前向无偏自适应融合**；缺失图像（如 `001-015`）自动回退至可学习原型 $e_{\text{miss}}$。

### 2.3 总损失函数

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{ce}}(\hat{y}, y) + \lambda_{\text{aux}} \sum_{m \in \{s,v\}} \text{mask}_m \cdot \mathcal{L}_{\text{ce}}(\hat{y}_m, y) + \lambda_{\text{unc}} \sum_{m \in \{s,v\}} \mathcal{L}_{\text{mse}}\!\big(\log \hat{\sigma}_m^2(\text{sg}(u_m^{\text{noisy}})),\, \log(\sigma_{\text{inj}}^2 + \epsilon)\big)$$

---

## 3. 消融实验与鲁棒性验证设计

所有基线与消融组均通过统一工厂 `build_model(cfg)` 与命令行开关一键复现，严格使用相同的 `weld_id` 分层划分：

| 实验编号 | 模型 / 配置开关 | 验证目标 |
| :--- | :--- | :--- |
| **`M0a-SensorOnly`** | `--model sensor_only` | 纯电感位移探头时序单模态基线 |
| **`M0b-ImageOnly`** | `--model image_only` | 纯 32×32 LWIR 红外图像单模态基线 |
| **`M1-Concat`** | `--model concat_fusion` | 双分支简单特征拼接 + MLP 融合基线 |
| **`M2-DRQGate (single-scale)`** | `--model dr_qgate_net --no_dual_scale --no_orthogonal --no_uq_gate` | 仅保留瓶颈交叉注意力，对齐单尺度前端 |
| **`M3-+DualScale`** | `--model dr_qgate_net --no_orthogonal --no_uq_gate` | 验证宏观趋势 + 微观动态双尺度解耦卷积收益 |
| **`M4-+Orthogonal (DLB-CA)`** | `--model dr_qgate_net --no_uq_gate` | 验证 Frobenius 正交解耦去污染增益 |
| **`M5-+UQGate (no EMA)`** | `--model dr_qgate_net --no_ema_debias` | 对比未去偏动态不确定性门控与双重抑制现象 |
| **`M6-Full DR-QGateNet`** | `--model dr_qgate_net`（默认全开） | 完整方案（双尺度 + DLB-CA + UQ-Gate + EMA 去偏 + 辅助头） |
| **鲁棒性压力测试** | `--drop_image_prob {0.0, 0.3, 0.5, 1.0}`、`--sensor_noise_std {0.1, 0.3, 0.5}` | 评估图像掉线（含真实 `001-015`/`002-047`）与传感加噪下的性能降级曲线 |

---

## 4. 下一步预留扩展

- **双光谱（RGB + LWIR）扩展**：在 `configs/default.yaml` 中将 `model.use_dual_spectrum` 设为 `true` 并传入 `aux_image: (B, 3, H, W)` 与 `aux_mask`，视觉编码器自动启用 `aux_stem` 与中层 `SpectralCrossGate`，无需改动融合层与训练框架。
- **物理滞后偏移标定**：支持通过 `data.lag_offset_s` 调整传感窗口相对于 LWIR 帧中心的偏移（对应激光与相机 115 mm 安装距）。
