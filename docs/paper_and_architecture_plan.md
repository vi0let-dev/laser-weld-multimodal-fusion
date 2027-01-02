# 多通道传感器时序 + 图像联合融合：前沿文献调研与原创架构设计方案

> **声明与执行边界（Clean-Room 原则）**
> 本文档面向**“时间窗口对齐后的多通道传感器时序数据 + 单模态图像（可见光/红外，并预留双光谱 RGB+IR 扩展接口）联合融合分析”**任务。文中涉及的全部 2024–2026 年代表性论文及开源资料**仅用于学习架构思想与数学机理**，**严禁**直接克隆、搬运或复用任何外部代码。后续所有 PyTorch 模块均在方案确认后从零独立编写。当前阶段仅输出调研与架构设计文档，不包含任何模型实现代码。

---

## 1. 最新代表性论文总览表（2024–2026，全部已联网核实）

以下精选 **8 篇**发表于主流期刊/顶会（IEEE TCSVT、Information Fusion、ACS Engineering Au、ICLR、NeurIPS、CVPR Findings）或高关注度 arXiv 预印本的代表性工作，覆盖工业“时序+图像”故障诊断/异常检测、异构采样率对齐、轻量纯卷积骨干及动态/缺失模态鲁棒融合四大主线。

| 编号 | 论文简称与完整标题（附链接） | 作者与发表年份 / 期刊会议 | 输入模态 | 时间 / 特征对齐方式 | 核心融合结构 | 核心亮点与局限性 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **FmFormer**<br>[Cross-Modal Learning for Anomaly Detection in Complex Industrial Process: Methodology and Benchmark](https://arxiv.org/abs/2406.09016) | Gaochang Wu, Yapeng Zhang, Lan Deng, Jingxin Zhang, Tianyou Chai；**IEEE TCSVT**, 2024（`arXiv:2406.09016`） | 电熔镁炉工业监控 RGB 视频（3D）+ 三相交流电弧电流时序（1D 多通道） | 硬件方波同步采集；多尺度空洞 3D 视频 Patch Tokenization + 1D 电流线性 Tokenization 映射到同维 Token 空间，附加可学习位置编码 | 交替级联的“模态内 Self-Attention + 双向 Cross-Attention（`current→visual` & `visual→current`）”+ 分类/像素定位双头解码器 | **亮点**：在真实高温水雾遮挡、强烈弧光与电流高频波动场景下验证了视觉与时序跨模态互补增益。<br>**局限**：纯 Transformer 双向注意力复杂度高（$O(N_v^2 + N_v N_c)$），依赖超大样本（220 万样本）防过拟合；缺乏模态质量门控与缺失模态容错，不利于 ≤5 GB 中小数据集与嵌入式端部署。 |
| **2** | **OmniFuser**<br>[OmniFuser: Adaptive Multimodal Fusion for Service-Oriented Predictive Maintenance](https://arxiv.org/abs/2511.01320) | Ziqi Wang, Hailiang Zhao, Yuhao Yang, Daojiang Hu, Cheng Bao, Mingyi Liu, Kai Di, Schahram Dustdar, Zhongjie Wang, Shuiguang Deng；**arXiv preprint**, Nov 2025（`arXiv:2511.01320`） | 高分辨率铣削刀具表面 RGB 图像 + 1 kHz 多轴切削力时序信号 | 时间窗内多分辨率时序分解（MRTE/RTD：深度可分离步长卷积 + 低秩趋势/残差分解）+ 视觉帧经 EfficientNet 与时序图注意力（GAT）编码至同维序列 | **$\text{C}^2\text{F}$（Contamination-Free Cross-Modal Fusion）**：Frobenius 正交投影分离共享/私有子空间 → 共享部分采用地标代理交叉注意力 **PCMA**（复杂度由 $O(T^2 d)$ 降至 $O(T k d)$）→ 线性 + Conv1d 混合门控 + 递归残差锚点精炼 | **亮点**：针对工业“高维图像污染低维时序、慢退化趋势与高频扰动混叠”给出严谨解耦方案（含互信息下界与 CUR 近似界证明）。<br>**局限**：多步递归精炼与视觉 GAT 增加了计算图复杂度，未显式处理缺失模态，静态 ONNX 边缘部署不够精简。 |
| **3** | **TIMELY**<br>[Lazy Fusion of Multimodal Sensors for Cost-Effective Process Monitoring](https://doi.org/10.1021/acsengineeringau.5c00009) | Akash Das, Vinay Prasad, Rajagopalan Srinivasan；**ACS Engineering Au**, 2025, 5(4): 370–383（直接评测于 PRONTO 多相流基准） | 27 路 1 Hz 过程传感（压力/流量/温度/密度）+ SCADA 报警 + 30 Hz RGB 流型视频 + 5 kHz 高频压力波形 | 时间窗级多速率同步，按采集与计算代价划分为 Tier 1（过程+报警）→ Tier 2（视频）→ Tier 3（5 kHz 高频） | 置信度阈值驱动的分层按需（Lazy）加权决策融合；低置信度触发高层且某模态缺失（如 PRONTO 进气堵塞段无视频）时自动跃迁至下一层级 | **亮点**：仅在 15%–30% 时段启用视频/高频分支即可大幅降低诊断延迟并天然兼容缺失模态，非常贴合工业成本与降级需求。<br>**局限**：属于晚期决策级融合，缺乏特征层跨模态细粒度耦合交互。 |
| **4** | **CMDIAD**<br>[Incomplete Multimodal Industrial Anomaly Detection via Cross-Modal Distillation](https://doi.org/10.1016/j.inffus.2025.103572)（[arXiv:2405.13571](https://arxiv.org/abs/2405.13571)） | Wenbo Sui, Daniel Lichau, Josselin Lefèvre, Harold Phelippeau；**Information Fusion**, Vol. 126, Article 103572, 2026 | 工业产线多模态视觉/传感（RGB + 3D 点云，讨论了产线光学/红外在线与近线检测协同场景） | 冻结预训练编码器提取特征并对齐至统一空间网格，通过特征到特征（F2F）蒸馏网络对齐缺失模态隐空间 | **MTFI（多模态训练、少模态推理）**跨模态特征蒸馏框架 + 多模态记忆库异常评分 | **亮点**：直击工业现场“训练期模态齐全、部署推理期受成本/故障限制仅保留部分模态”的痛点，揭示了主次模态间非对称互补规律。<br>**局限**：依赖大型冻结骨干与多记忆库检索，在高频实时时序流与内存受限嵌入式设备上开销偏大。 |
| **5** | **ModernTCN**<br>[ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis](https://openreview.net/forum?id=vpJMJerXHU) | Donghao Luo, Xue Wang；**ICLR 2024 (Spotlight)** | 多通道/多变量传感器时间序列（覆盖分类、异常检测、预测与插补） | Patch 化嵌入将原始长序列压缩为规整 1D 特征序列，显式保留独立变量维度 $M$ 与特征维度 $D$ | 纯 1D 现代化卷积模块——大核深度可分离卷积 **DWConv**（获取跨时间大有效感受野 ERF）+ 解耦双分组前馈 **ConvFFN1（跨特征）+ ConvFFN2（跨变量/通道耦合）** | **亮点**：在时序分类与异常检测任务上超越 PatchTST 等 Transformer，同时纯 Conv1d/GroupConv 算子在小样本上不易过拟合且 **100% 原生友好导出 ONNX/TensorRT**。<br>**局限**：属于单模态时序骨干，需与视觉分支及跨模态融合层组合使用。 |
| **6** | **FuseMoE**<br>[FuseMoE: Mixture-of-Experts Transformers for Fleximodal Fusion](https://arxiv.org/abs/2402.03226) | Xing Han, Huy Nguyen, Carl Harris, Nhat Ho, Suchi Saria；**NeurIPS 2024**（`arXiv:2402.03226`） | 不规则/异步采样多通道时序 + 图像/文本等任意数量模态（FlexiModal） | 采用 **mTAND（Multi-Time Attention Network）** 对不规则异步时序做连续时间参考点插值对齐，各模态编码至统一维度序列 | 稀疏门控混合专家（Sparse MoE）融合层 + 理论收敛率优于 Softmax 的 **Laplace 门控函数**，缺失模态自动降低对应专家权重 | **亮点**：统一解决“多模态可扩展 + 异构异步采样对齐 + 缺失模态路由”三大难题，Laplace 门控具参数收敛率理论保证。<br>**局限**：稀疏 Top-K MoE 路由引入动态 Scatter/Gather 算子，中小数据集易发生专家坍缩，不利于边缘端静态图导出。 |
| **7** | **Flex-MoE**<br>[Flex-MoE: Modeling Arbitrary Modality Combination via the Flexible Mixture-of-Experts](https://arxiv.org/abs/2410.08245) | Sukwon Yun, Inyoung Choi, Jie Peng, Yangfan Wu, Jingxuan Bao, Qiao Zhang, Jiayi Xin, Qi Long, Tianlong Chen；**NeurIPS 2024 (Spotlight)**（`arXiv:2410.08245`） | 2D/3D 影像 + 结构化/时序观测等任意缺失组合（多达 4 模态） | 观测模态经独立编码器投影，缺失模态由可学习的 **Missing Modality Bank（缺失模态原型库）** 按当前观测组合补齐嵌入 | 双阶段路由 MoE——通用路由器 **$\mathcal{G}$-Router** 在全模态样本上注入通用跨模态知识，特化路由器 **$\mathcal{S}$-Router** 按观测子集路由至专属专家 | **亮点**：对训练与测试期任意模态缺失组合具备优异泛化能力，“缺失模态原型库”极易迁移至工业单光/双光及传感器掉线场景。<br>**局限**：随模态数 $M$ 增长组合数呈 $2^M - 1$ 膨胀，多专家参数量在中小工业数据集上偏大。 |
| **8** | **UDML**<br>[Unbiased Dynamic Multimodal Fusion](https://openaccess.thecvf.com/content/CVPR2026F/papers/Wei_Unbiased_Dynamic_Multimodal_Fusion_CVPRF_2026_paper.pdf) | Shicai Wei, Kaijie Zhang, Luyi Chen, Tao He, Guiduo Duan；**CVPR 2026 Findings**（`arXiv:2603.19681`） | 异构多模态（音视频时频图 + RGB 帧、图像 + 文本，框架架构无关，可直接用于传感器 + 图像） | 将各模态编码为高斯分布表征 $\mathcal{N}(\mu_m, \Sigma_m)$，显式解耦语义均值 $\mu_m$ 与噪声不确定性方差 $\Sigma_m$ | **噪声感知不确定性估计器（NUE）**（受控扰动回归噪声强度，阻断梯度回传编码器）+ **模态依赖度计算器（MC）**（借 Modality Dropout 量化固有依赖偏置 $\alpha_m$，以 $w_m \propto (\rho_m \alpha_m)^{-1}$ 消除“双重抑制”）+ 两阶段渐进优化（POS） | **亮点**：深刻揭示了多模态动态融合劣于静态融合的根因（难学模态被优化偏置与高不确定性双重惩罚），轻量、架构无关、极适配中小工业数据。（*注：同脉络可参考 ICML 2024 的 [Predictive Dynamic Fusion](https://arxiv.org/abs/2406.04802) 协同置信度泛化界思想*）<br>**局限**：推理期若实时运行 MC 需多次模态遮蔽前向，边缘部署需改造为训练期 EMA 统计先验以消除额外推理延迟。 |

---

## 2. 主流架构范式拆解（面向本项目约束的取舍结论）

结合本项目的核心约束——**≤ 5 GB 中小规模数据集、单卡 Colab T4 训练、ONNX 静态图与嵌入式轻量部署、预留 RGB+IR 双光谱扩展、Clean-Room 从零 PyTorch 实现**——下面从五个维度提炼当前最有效的设计思路与工程取舍：

### 2.1 时序编码器（Sensor Time-Series Encoder）

| 技术路线 | 优势 | 劣势 / 部署与小样本风险 | 本项目适配结论 |
| :--- | :--- | :--- | :--- |
| 传统 1D-CNN / ResNet | 实现简单、归纳偏置强、ONNX 极友好 | 小卷积核有效感受野受限，难以同时建模长周期退化趋势与高频局部冲击 | 适合作为基线与浅层 Stem |
| PatchTST（Transformer） | 全局感受野、通道独立建模防小样本过拟合 | $O(N^2)$ 自注意力开销，中小样本下位置编码易过拟合，缺少原生跨变量交互 | 可仅在低 Token 数（$N_t \le 16$）处保留 1–2 层轻量版 |
| Mamba / SSM | 线性复杂度长序列建模能力强 | `selective_scan` 依赖定制 CUDA 算子，**ONNX/TensorRT 及嵌入式 NPU 导出兼容性差**，Clean-Room 手写内核维护成本高 | **当前阶段不推荐用于部署主干** |
| **ModernTCN（大核 DWConv + 解耦 ConvFFN）** | 兼顾大有效感受野（$O(k_s \sqrt{n_l})$）、跨时间/跨变量解耦、低参数与纯卷积归纳偏置 | 原版需配合外部模块才能处理异构多采样率与跨模态交互 | **首推主力时序骨干** |

* **高低频异构采样处理准则**：面对如 PRONTO（1 Hz 过程量 + 5 kHz 压力 + 10 kHz 超声波）或焊接监测（低频工况 + 高频电信号/位移）的悬殊采样率，**切忌强行上/下采样插值到同一序列长度**（上采样引入大量虚假冗余，下采样抹杀高频瞬态故障冲击）。主流有效范式是：**“RevIN 实例归一化 + 分速率独立 Stride-Conv1d Patch Stem 对齐至相同时间窗网格 $N_t$”**，或**“时域波形支路 + 多带滤波/频谱能量支路并行编码”**，再在潜空间做门控汇合。

### 2.2 图像编码器（Image Encoder & 双光谱可扩展设计）

* **骨干选型取舍**：在 ≤ 5 GB 数据集与端侧约束下，大参数 ViT/Swin 缺乏卷积局部平移等变性归纳偏置，易在小样本下过拟合且注意力重排对端侧内存带宽不友好。优先选用 **ConvNeXt-Nano/Tiny 或 MobileNetV3 / Inverted-Residual 风格轻量化 CNN（0.5M–3M 参数，标准 `Conv2d + DWConv2d + BN/LN + SiLU/GELU + SE`）**，算子规整且对 ONNX 量化（INT8/FP16）友好。
* **多分辨率兼容**：工业图像尺寸跨度极大——例如从百像素级缩略图、标准工业相机（`480×640`）到 **≥1K 高分辨率工业 RGB（如 `1024×1024` / `1920×1080`）**。设计时通过可配置的 `visual_backbone` 与阶段下采样配置（高分辨采用 `4×` Stem + `32×` 总下采样并汇聚为 `8×8` Token 网格；低分辨保留 `8×` 兼容分支），避免早期显存爆炸或细节塌缩。
* **预留双光谱（RGB + IR）扩展接口（`VisualStreamAdapter`）**：
  * **单模态模式**：仅实例化 1 个浅层 `Stem`（3 通道 RGB 或 1 通道红外辐射矩阵）接共享主干。
  * **双光谱扩展模式**：RGB 与 IR 分别经过**独立浅层 Stem**（适配可见光纹理与红外辐射分布差异），在中层（Stage-2/3）插入极轻量的 **光谱交叉门控（Spectral SE-Gate / 空间-通道残差加权）**，高层共享主体骨干权重，避免参数量翻倍并支持两光谱任意一路缺失时平滑退化。

### 2.3 跨模态对齐机制（Cross-Modal Alignment）

1. **物理时间轴与空间滞后对齐**：
   * 在数据索引层完成 `[t_start, t_end]` 时间窗对齐的基础上，工业现场仍普遍存在传感器与相机之间的**物理安装滞后**或轻度异步抖动（可通过 `lag_offset_s` 配置）。
   * 模型层可通过**相对时间偏移位置编码**（简化版连续时间嵌入，借鉴 FuseMoE 中 mTAND 思路）结合**适度宽感受野卷积/跨帧注意力**来吸收残余时序错位。
2. **潜空间语义与分布对齐**：
   * **共享-私有正交分解**（借鉴 OmniFuser）：将各模态显式拆分为跨模态共享成分 $S_m$ 与模态私有成分 $P_m$，令 $P_m \perp S_m$，仅在共享子空间交互，防止高频传感噪声或视觉反光/水雾污染对方表征。
   * **对称对比对齐（InfoNCE）**：对同一时间窗的传感器与图像全局表征做对称拉近、跨窗推远，显著缓解小样本下的“模态鸿沟（Modality Gap）”。
   * **跨模态预测/蒸馏**（借鉴 CMDIAD）：训练轻量映射预测对方模态特征，既可作为辅助自监督正则防过拟合，又能在缺失模态推理时提供特征补偿或物理耦合一致性残差。

### 2.4 融合策略（Fusion Strategies）

跨模态融合已形成清晰的四代演进趋势：

1. **第一代：早/晚直接拼接与线性加权** — 算力最省，但忽视异构分布差异与样本级质量波动，易被强模态或高噪模态主导。
2. **第二代：全量双向 Cross-Attention（如 FmFormer）** — 交互细腻，但复杂度达 $O(N_t N_v d)$，小数据集易过拟合，且对模态缺失敏感。
3. **第三代：低秩潜在瓶颈 / 代理交叉注意力（如 OmniFuser PCMA、Bottleneck Attention）与双向 FiLM 调制** — 将复杂度从二次降至线性 $O((\sum_m N_m) M d)$ 或纯逐元素乘加 $O(Nd)$，同时充当天然**信息瓶颈正则器**，大幅降低中小样本过拟合风险并天然兼容 3+ 模态扩展。
4. **第四代：质量/不确定性校准动态门控（如 UDML、PDF）与软路由微专家（如 FuseMoE/Flex-MoE 静态化变体）** — 根据每个样本实时噪声强度与模态贡献度动态分配权重，解决工业场景下“某模态受干扰/掉线拖垮全局”与“强模态双重抑制弱模态”的核心痛点。

### 2.5 抗过拟合与缺失模态鲁棒性

* **中小规模（≤ 5 GB）抗过拟合组合拳**：
  1. **严控参数量**：主模型总参控制在 **0.9M–4.0M** 区间（与有效独立样本数匹配），优先使用共享权重与低秩瓶颈。
  2. **结构与优化正则**：DropPath（Stochastic Depth）、Feature Dropout、AdamW 强权重衰减（`1e-2`–`5e-2`）、Cosine Annealing + Warmup、Label Smoothing（0.05–0.1）。
  3. **物理保真数据增强**：时序施加轻微幅值缩放、高斯噪声、随机局部时间掩码；RGB 图像施加轻微亮度/对比度扰动与随机裁剪；**红外热成像严禁破坏绝对温场标定意义的随机色彩/色调抖动**，仅允许轻微空间平移/噪声或与物理对齐一致的翻转。
  4. **严格防泄漏验证**：训练集/验证集/测试集**必须按独立物理实体分组划分**（`episode_id` / `run_id` / `sample_id`），严禁将同一连续运行段的相邻滑窗拆入不同集合。
* **缺失模态鲁棒机制（ONNX 静态图友好）**：
  * 训练期引入 **Modality Dropout（概率 $p = 0.15\text{–}0.25$）** + **可学习缺失原型向量 $e_m^{\text{miss}} \in \mathbb{R}^D$**（借鉴 Flex-MoE 思想，避免零填充导致分布骤变）+ **单模态辅助损失 $\mathcal{L}_{\text{uni}}$**（迫使每条分支具备独立判别力）+ **显式二值掩码 `modality_mask`**（支持如 PRONTO 进气堵塞段无视频的真实缺失测试）。

---

## 3. 原创改进方案设计（3 套可 Clean-Room 独立实现方案）

以下设计 **3 套定位鲜明、均严格满足 ≤ 5 GB 数据集、Colab T4 单卡训练、100% 标准 ONNX 静态图算子兼容且预留 RGB+IR 双光扩展接口**的原创架构方案。

---

### 方案一（主推综合平衡方案）：`DR-QGateNet` — 双速率解耦与无偏质量校准瓶颈融合网络

*(Dual-Rate Disentangled & Quality-Calibrated Bottleneck Fusion Network)*

#### 1) 改进动机
针对现有工业多模态模型在中小数据集与端侧部署中的三大痛点：
1. **高低频异构采样率难兼顾**：如 PRONTO 同时存在 1 Hz 过程量与 5–10 kHz 波形，强行插值会造成高频失真或低频冗余。
2. **跨模态污染与弱模态“双重抑制”**：高维视觉特征与低维时序直接做交叉注意力时，水雾/光照伪影或高频噪声易污染另一模态；动态融合若未校正优化偏置，会导致难学模态被权重进一步压制（UDML 揭示的核心问题）。
3. **二次注意力过拟合与双光扩展开销**：全量 Cross-Attention 在中小样本上易过拟合，且未来由单光扩展为“传感器 + RGB + IR”三模态时，两两交叉注意力开销呈组合增长。

#### 2) 整体架构与数据流 / 张量维度流转

```text
  [低频传感器 X_low]          [高频传感器 X_hf]             [单光 I^(1) 或 双光 I^rgb, I^ir]
   (B, C_low, T_low)            (B, C_hf, T_hf)                 (B, C_k, H, W), k∈{1,(2)}
          │                            │                                  │
    RevIN + Stride               RevIN + Stride                 独立浅层 Stem_k (Conv2d)
     Patch Stem1d                 Patch Stem1d                  + 共享轻量化 DWConv 主干
          │                            │                        (双光在Stage2/3插SE门控)
   ModernConv ×2                ModernConv ×2                             │
   (DW k=7 + 解耦FFN)           (DW k=7 + 解耦FFN)                 PatchFlatten + Proj
          ▼                            ▼                                  ▼
   H_low (B,N_t,D)              H_hf (B,N_t,D)                   H_{v,k} (B,N_v,D)
          └──────────┬─────────────────┘                                  │
              时间步通道门控汇合                                           │
              + 可选滞后偏移编码                                           │
                     ▼                                                    ▼
              H_s (B, N_t, D)                                  H_{v,k} (B, N_v, D)
                     │                                                    │
         ┌───────────┴────────────────── 正交解耦 + 瓶颈交叉注意力 (DLB-CA) ───┘
         │  各模态 Frobenius 正交分解: H_m = S_m + P_m  (严格 P_m ⊥ S_m)
         │  Gather: Z'_bot = MHA(Z_bot[B,M,D], Concat([S_m]))    [M=4 锚点]
         │  Scatter: S'_m  = MHA(S_m, Z'_bot)
         │  私有残差门控回拼 + 池化 (缺失模态替换为可学习原型 e_miss_m)
         ▼                                                    ▼
   u_s (B, D)                                          u_{v,k} (B, D)
         │                                                    │
         ├── 单模态辅助头 Head_m → L_uni (防弱模态退化)          │
         ├── 不确定性头 MLP_unc → log(σ_m²) (受控扰动+阻断梯度)   │
         └── UQ-Gate (结合训练期 EMA 去偏先验 ᾱ_m 与 modality_mask)
                                  ▼
                         z_fused = Σ w_m · u_m   (B, D)
                                  ▼
                         TaskHead → 分类 logits (B, K) / 异常分 / 回归值
```

**典型张量维度流转表**（以 $B=32, D=128, N_t=16, N_v=16 \text{ 或 } 49, M=4$ 为例）：

| 阶段 / 模块 | 输入张量 | 核心算子（均 ONNX 原生） | 输出张量 |
| :--- | :--- | :--- | :--- |
| 低/高频时序编码（双速率可配置） | $X_{\text{low}} \in \mathbb{R}^{B \times C_{\text{low}} \times T_{\text{low}}}$<br>$X_{\text{hf}} \in \mathbb{R}^{B \times C_{\text{hf}} \times T_{\text{hf}}}$ | `RevIN` → `Conv1d(stride)` → `ModernConvBlock`（大核 `DWConv1d(k=7)` + `ConvFFN1/2`）→ 逐时间步 `Sigmoid` 门控融合 | $H_s \in \mathbb{R}^{B \times N_t \times D}$ |
| 可扩展视觉编码 | 单光：$(B, C_1, H, W)$<br>双光：$(B, 3, H, W), (B, 1, H, W)$ | 独立浅层 `Conv2d-BN-SiLU Stem` → 共享 4-Stage 轻量 `DWConv2d + SE` 骨干（双光模式中层启用 `Spectral SE-Gate`）→ `Linear` 投影 | $H_{v,k} \in \mathbb{R}^{B \times N_v \times D}$<br>（$k \in \{1\}$ 或 $\{1,2\}$） |
| **原创 A：DLB-CA 正交瓶颈交互** | $\{H_m\}_{m \in \mathcal{M}}$ | 解析 Frobenius 正交分解得共享 $S_m$ 与私有 $P_m$（公式见下）；$M=4$ 锚点 $Z_{\text{bot}} \in \mathbb{R}^{B \times M \times D}$ 做线性复杂度 Gather-Scatter `MHA`；私有特征经门控回拼后池化 | $\{u_m \in \mathbb{R}^{B \times D}\}_{m \in \mathcal{M}}$ |
| **原创 B：UQ-Gate 无偏质量门控** | $\{u_m\}$、$\text{mask} \in \{0,1\}^{B \times |\mathcal{M}|}$ | 缺失槽位替换为 $e_m^{\text{miss}} \in \mathbb{R}^D$；预测 $\log \sigma_m^2 \in \mathbb{R}^{B \times 1}$；结合训练期 EMA 依赖先验 $\bar{\alpha}_m$ 计算 $w_m$ 并加权求和 | $z_{\text{fused}} \in \mathbb{R}^{B \times D}$<br>$w \in \mathbb{R}^{B \times |\mathcal{M}|}$ |
| 下游任务头 | $z_{\text{fused}} \in \mathbb{R}^{B \times D}$ | `LayerNorm` → `Dropout` → `Linear(D, K)`（及单模态辅助头 $\hat{y}_m$） | $\hat{y} \in \mathbb{R}^{B \times K}$ |

**核心数学机理**：
1. **解析式 Frobenius 正交解耦**（确保共享/私有严格正交，无需不稳定对抗训练）：
   $$S_m = H_m W_m^{\text{sh}}, \qquad P_m = H_m - \frac{\langle H_m, S_m \rangle_F}{\|S_m\|_F^2 + \epsilon} S_m \quad \Longrightarrow \quad \langle P_m, S_m \rangle_F = 0$$
2. **线性复杂度潜在瓶颈交互（Gather-Scatter）**（双光新增模态仅线性增加 Token 数，无 $O(K^2)$ 组合爆炸）：
   $$Z'_{\text{bot}} = \text{MHA}\!\big(Z_{\text{bot}},\, [S_s;\, S_{v_1}(;\, S_{v_2})]\big), \qquad S'_m = \text{MHA}\!\big(S_m,\, Z'_{\text{bot}}\big)$$
   复杂度为 $O\!\big((\sum_m N_m) \cdot M \cdot D\big)$，且因 $M=4 \ll N_m$ 具备强正则瓶颈效应。
3. **EMA 去偏质量感知门控与损失函数**（推理期零额外前向开销）：
   $$w_m = \operatorname{Softmax}_m\!\Big(-\tau \log \sigma_m^2 - \gamma \log \bar{\alpha}_m + \log(\text{mask}_m + \epsilon)\Big)$$
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}}(z_{\text{fused}}, y) + \lambda_1 \sum_{m \in \mathcal{M}} \text{mask}_m \cdot \mathcal{L}_{\text{ce}}(\hat{y}_m, y) + \lambda_2 \sum_{m \in \mathcal{M}} \mathcal{L}_{\text{unc}}\!\big(\text{sg}(u_m^{\text{noisy}}),\, \sigma_{\text{noise}}\big)$$
   其中 $\text{sg}(\cdot)$ 为停止梯度操作（借鉴 UDML 防止不确定性回归破坏主任务特征），$\bar{\alpha}_m$ 为训练阶段通过 EMA 统计的模态去除前后 logit 变化先验 $d_m = \|\pi_{\text{fused}} - \pi_{-m}\|_1$，**在评估/导出 ONNX 时固化为常量 buffer**，从而在消除“双重抑制”的同时避免推理期多次前向。

* **体量与资源预估**：总参数约 **1.8M–3.2M**；Colab T4（FP16 AMP, `batch_size=32`）显存占用 **< 3.0 GB**；**100% 标准 ONNX Opset-17 算子**。

#### 3) 原创点与可解释性
* **原创点提炼**：
  1. **Dual-Rate ModernConv 解耦对齐前端**：在不重采样破环高频冲击的前提下，用大核纯卷积与时间步通道门控对齐异构采样率传感器。
  2. **正交解耦 + 潜在瓶颈交互（DLB-CA）**：将“解析正交去污染”与“$M$-锚点低秩瓶颈”结合，既防小样本过拟合，又让单光→双光谱扩展保持线性复杂度。
  3. **EMA 去偏不确定性门控（UQ-Gate）**：将 UDML 的“消除双重抑制”机制轻量化改造为训练期 EMA 先验 + 推理期静态 buffer，同时融合缺失原型回退，实现**单次前向下的噪声自适应与缺失降级**。
* **可解释性输出**：可直接绘制（a）不同故障类别与噪声/遮挡工况下的模态信任权重轨迹 $(w_s, w_{v_1}(, w_{v_2}))$；（b）瓶颈锚点 $Z_{\text{bot}}$ 指向图像热区/流型区域与高频传感器关键时间窗的双向注意力热力图，辅助工程故障溯源。

#### 4) 消融实验设计（严格按物理实体分组划分）

| 实验组 | 配置说明 | 验证目标 |
| :--- | :--- | :--- |
| `M0-SensorOnly` | 仅双速率时序编码器 + 分类头 | 时序单模态基线 |
| `M0-ImageOnly` | 仅轻量视觉编码器 + 分类头 | 图像单模态基线 |
| `M1-Concat` | 双分支特征拼接（Concat + MLP） | 朴素融合基线，量化跨模态基础增益 |
| `M2-+DualRateModernConv` | 在 M1 上将常规 1D-CNN/重采样替换为双速率 ModernConv 前端 | 验证高低频解耦编码有效性 |
| `M3-+DLB-CA` | 在 M2 上加入正交解耦 + $M=4$ 潜在瓶颈交叉注意力（可再拆 `w/o Orth`） | 验证去污染与低秩瓶颈交互收益 |
| `M4-+UQ-Gate(no EMA)` | 在 M3 上加入不确定性门控与缺失原型，但关闭 EMA 去偏先验 $\bar{\alpha}_m$ | 对比“未去偏动态融合”与“双重抑制”影响 |
| `M5-Full DR-QGateNet` | 完整方案（含 $\mathcal{L}_{\text{uni}}$、$\mathcal{L}_{\text{unc}}$、EMA 去偏与 Modality Dropout） | 全面验证最终性能、校准度（ECE）与稳定性 |
| **压力测试** | 测试集随机丢弃图像 0% / 30% / 50% / 100%，并测试传感加噪 $\sigma \in \{0.1, 0.3, 0.5\}$ | 验证缺失模态降级与抗噪鲁棒性 |

---

### 方案二（极致轻量与异常一致性导向）：`SpecAlign-FiLMNet` — 跨模态对比对齐与双向频空调制网络

*(Contrastive Spectral-Spatial Cross-Modulation & Consistency Network)*

#### 1) 改进动机
针对**极小样本、极低算力边缘设备（低端 ARM / Jetson Nano / 轻量化 CPU 推理）**以及**无监督/半监督异常检测**需求：即便线性化注意力仍有矩阵乘法与 Softmax 归一化开销；同时，许多工业早期异常表现为**“传感器频带能量与视觉表观之间的物理耦合关系破裂”**（例如振动/位移异常升高但热场分布尚未同步演变，或反之），传统判别式融合头难以显式捕捉这种跨模态一致性偏离。

#### 2) 整体架构与数据流 / 张量维度流转

```text
 [传感器时域 X_s]   [多带能量谱 X_spec]              [单光 I^(1) 或 双光 I^rgb, I^ir]
   (B, C_s, T)         (B, C_s, F)                       (B, C_k, H, W)
        │                   │                                   │
  Multi-Scale DWConv1d   MLP / Conv1d                   独立浅层 Stem_k + 轻量 CNN
        └────────┬──────────┘                           (保留空间结构 H'×W')
                 ▼                                              ▼
     H_s (B, N_t, D) & g_s (B, D)                     F_v (B, D, H', W')
                 │                                              │
                 ├────── Sensor→Vision FiLM (γ_v, β_v) ────────►│
                 │                                      F̃_v = (1+γ_v)⊙F_v + β_v
                 │                                      空间注意力池化 → g_v (B, D)
                 │◄───── Vision→Sensor FiLM (γ_s, β_s) ─────────┤
         H̃_s = (1+γ_s)⊙H_s + β_s                                │
         时序池化 → g̃_s (B, D)                                  │
                 │                                              │
                 ├── 对称 InfoNCE 对齐损失 L_InfoNCE(g̃_s, g_v) ──┤
                 │                                              │
                 └── 跨模态双向预测器 (CMR-Head) ────────────────┘
                     ĝ_v = ψ_{s→v}(g̃_s),   ĝ_s = ψ_{v→s}(g_v)
                     残差: r_v = |g_v - ĝ_v|,  r_s = |g̃_s - ĝ_s|
                     异常分: s_cm = ||r_v||_2 + ||r_s||_2
                     (缺失模态推理时直接以预测特征 ĝ_v 或 ĝ_s 补位！)
                                  ▼
                 分类头: Linear([g̃_s, g_v, r_v, r_s]) → (B, K)
                 或 无监督异常评分: s_cm + α · s_recon
```

**典型张量维度流转表**（以 $B=32, D=96 \text{ 或 } 128, N_t=16, H'\times W'=4\times 4$ 为例）：

| 阶段 / 模块 | 输入张量 | 核心算子（纯卷积/逐元素乘加） | 输出张量 |
| :--- | :--- | :--- | :--- |
| 时-频双支传感器编码 | $X_s \in \mathbb{R}^{B \times C_s \times T}$<br>$X_{\text{spec}} \in \mathbb{R}^{B \times C_s \times F}$ | 离线计算或轻量可导实数带通滤波器组（规避 ONNX 复数 FFT 算子坑）+ Multi-Scale `DWConv1d` + 汇合投影 | $H_s \in \mathbb{R}^{B \times N_t \times D}$<br>$g_s \in \mathbb{R}^{B \times D}$ |
| 空间保留视觉编码 | $(B, C_k, H, W)$ | 轻量 `Conv2d-DWConv-BN-SiLU`（双光用双 Stem + 逐像素通道对齐门控） | $F_v \in \mathbb{R}^{B \times D \times H' \times W'}$ |
| **原创 A：Bi-FiLM 双向调制桥** | $H_s, g_s, F_v$ | 轻量两层 MLP 生成仿射参数 $(\gamma, \beta)$ 并做 $\tanh$ 限幅，纯逐元素乘加，**零 Attention 矩阵** | $\tilde{g}_s, g_v \in \mathbb{R}^{B \times D}$ |
| **原创 B：CMR 跨模态残差与补全头** | $\tilde{g}_s, g_v$ | 对称 InfoNCE 投影 + 两层瓶颈 MLP 预测器 $\psi_{s\to v}, \psi_{v\to s}$；计算绝对残差向量与 $L_2$ 异常分 | $r_s, r_v \in \mathbb{R}^{B \times D}$<br>$s_{\text{cm}} \in \mathbb{R}^{B \times 1}$ |
| 下游任务头 | $[\tilde{g}_s, g_v, r_v, r_s] \in \mathbb{R}^{B \times 4D}$ | `LayerNorm` → `Dropout` → `Linear(4D, K)`（或无监督直接输出 $s_{\text{cm}}$） | $\hat{y} \in \mathbb{R}^{B \times K}$ 或异常分 |

**核心损失函数**：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \lambda_1 \mathcal{L}_{\text{InfoNCE}}(\tilde{g}_s, g_v) + \lambda_2 \big(\|g_v - \text{sg}(\hat{g}_v)\|_2^2 \text{ 仅对正常样本}\big)$$
（注：全监督故障分类时，预测器 $\psi$ 可设为在正常子集上最小化重构残差，或对全部样本做对比对齐，使故障样本天然产生高耦合残差 $r_s, r_v$ 以强化判别边界。）

* **体量与资源预估**：总参数仅 **~0.9M–1.8M**；Colab T4 显存 **< 2.0 GB**；**三套方案中 ONNX 推理延迟最低、端侧算子最纯粹**。

#### 3) 原创点与可解释性
* **原创点提炼**：
  1. **零注意力 Bi-FiLM 双向频空调制桥**：用 Sensor 频域上下文调制图像空间特征图，再用视觉状态回调制时序通道，计算量降至最低且天然抑制小样本注意力过拟合。
  2. **物理耦合一致性残差头（CMR-Head）**：在统一对比对齐流形上显式学习双向特征映射，把跨模态预测误差转化为可解释的“物理规律违背特征”$(r_s, r_v)$ 与标量异常分 $s_{\text{cm}}$，同时天然支持 **MTFI 缺失模态特征幻觉补全**。
* **可解释性输出**：可直接对比正常样本与故障样本的 $s_{\text{cm}}$ 分布直方图，定位异常究竟源自 `Sensor→Vision` 偏差还是 `Vision→Sensor` 偏差（即判定“表观正常但内在传感异常”或“表面污损/遮挡但工况正常”）。

#### 4) 消融实验设计
* `S0-SensorOnly` / `S0-ImageOnly`（单模态基线）
* `S1-Concat`（直接拼接 + MLP 基线）
* `S2-+FreqBranch`（验证实数多带频谱支路对高频特征的增益）
* `S3-+Bi-FiLM`（验证双向调制相比单向 FiLM 及拼接的优势）
* `S4-+InfoNCE`（验证对称对比流形对齐对模态鸿沟的缓解）
* `S5-Full SpecAlign-FiLMNet`（加入 CMR 残差拼接/评分与缺失模态特征补全测试，重点评测 **AUROC / F1** 以及极少样本 10%/30% 标注比例下的泛化表现）

---

### 方案三（多工况切换与多模态强扩展导向）：`RegimeSoftMoE-Net` — 工况感知静态软路由微专家融合网络

*(Regime-Aware Soft-Routing Micro-MoE Fusion Network)*

#### 1) 改进动机
针对**多工况剧烈切换**（如 PRONTO 多气液流量切换、Tandem-GMAW 多焊接模式切换）以及未来可能扩展至 **3–4 种异构模态**（传感器 + RGB + 红外 + 音频/3D 点云）的复杂场景：不同工况下各模态的诊断主导权会发生反转；而传统 Sparse Top-K MoE 在中小数据集上容易发生**专家路由坍缩**，且动态 `Scatter/Gather` 索引算子对 ONNX 静态图与嵌入式推理极为不友好。

#### 2) 整体架构与数据流 / 张量维度流转

```text
 [多速率传感 X_s]      [单光 I^(1) / 双光 I^rgb, I^ir]      [预留: 音频/点云]
        │                           │                              │
  Sensor_Adapter              Visual_Adapter(k)             Aux_Adapter (可选)
  + mod_type_emb              + mod_type_emb                + mod_type_emb
        ▼                           ▼                              ▼
  z_s (B, D)                  z_{v,k} (B, D)               z_aux (B, D)
        │                           │                              │
        ├── 工况统计上下文提取器 (Regime Context Summarizer) ────────┤
        │   [μ_s, σ_s, E_s (传感统计量) , global_v , modality_mask]
        │   → MLP → c_reg (B, D_c)
        │                                                          │
        └─────────► 聚合表征 z_in = Linear(Concat/Mean([z_m])) ◄────┘
                               (B, D)
                                 │
              ┌──────────────────┴───────────────────────────┐
              │   Static Soft-MicroMoE 层 (E=4 轻量化瓶颈专家)  │
              │   E_e: D → D/2 → GELU → D   (无动态控制流!)   │
              │   Laplace 距离门控 (借鉴 FuseMoE 理论优势):    │
              │     g_e = Softmax_e(-||W_r c_reg - p_e||_1/τ)│
              │   正交多样性正则 L_div 防专家坍缩              │
              └──────────────────┬───────────────────────────┘
                                 ▼
                    z_moe = Σ_{e=1..4} g_e · E_e(z_in)  (B, D)
                                 ▼
                    残差连接 z_out = z_in + z_moe → TaskHead (B, K)
```

**典型张量维度流转表**（以 $B=32, D=128, D_c=64, E=4$ 为例）：

| 阶段 / 模块 | 输入张量 | 核心算子（100% 静态图） | 输出张量 |
| :--- | :--- | :--- | :--- |
| 即插即用模态适配器池 | 各模态原始窗口 | 各自独立轻量编码器（与方案一前端复用），附加可学习 `modality_type_emb` | $\{z_m \in \mathbb{R}^{B \times D}\}_{m=1..K}$ |
| 工况统计上下文编码器 | $X_s$ 统计量 + 视觉全局均值 + `modality_mask` | `Cat` → `LayerNorm` → `Linear` → `SiLU` | $c_{\text{reg}} \in \mathbb{R}^{B \times D_c}$ |
| **原创：Static Soft-MicroMoE** | $z_{\text{in}} \in \mathbb{R}^{B \times D}, c_{\text{reg}} \in \mathbb{R}^{B \times D_c}$ | 并行执行 4 个极轻量瓶颈 MLP 专家；基于 $L_1$ 距离计算 **Laplace 软门控权重** $g \in \mathbb{R}^{B \times E}$ 并稠密加权求和 | $z_{\text{moe}} \in \mathbb{R}^{B \times D}$<br>$g \in \mathbb{R}^{B \times 4}$ |
| 下游任务头 | $z_{\text{in}} + z_{\text{moe}} \in \mathbb{R}^{B \times D}$ | `LayerNorm` → `Dropout` → `Linear(D, K)` | $\hat{y} \in \mathbb{R}^{B \times K}$ |

**核心数学机理**：
* **Laplace 软路由门控**（规避 Top-K 不可导/动态索引，保留 FuseMoE 更优参数收敛率性质）：
  $$g_e(c_{\text{reg}}) = \frac{\exp\!\big(-\|W_r c_{\text{reg}} - p_e\|_1 / \tau\big)}{\sum_{j=1}^{E} \exp\!\big(-\|W_r c_{\text{reg}} - p_j\|_1 / \tau\big)}, \qquad z_{\text{moe}} = \sum_{e=1}^{E} g_e(c_{\text{reg}})\, E_e(z_{\text{in}})$$
* **专家输出余弦正交多样性正则**（防止中小数据上 4 个专家退化为相同映射）：
  $$\mathcal{L}_{\text{div}} = \frac{1}{E(E-1)} \sum_{i \neq j} \left(\frac{\langle \bar{E}_i, \bar{E}_j \rangle}{\|\bar{E}_i\|_2 \|\bar{E}_j\|_2 + \epsilon}\right)^2$$
  （其中 $\bar{E}_i$ 为 batch 内专家 $i$ 的输出特征向量，配合负载均衡软熵约束，无需辅助容量丢弃超参。）

* **体量与资源预估**：总参数约 **2.2M–4.0M**；Colab T4 显存 **< 3.5 GB**；因采用全稠密静态加权，**100% 兼容 ONNX 静态计算图**。

#### 3) 原创点与可解释性
* **原创点提炼**：
  1. **工况显式统计驱动路由**：将物理可解释的传感器统计特征（均值、波动方差、能量、掩码状态）直接送入路由器，使专家分工天然与物理工况挂钩。
  2. **静态图 Laplace 软路由微专家 + 正交多样性约束**：去除传统 Sparse MoE 的硬 Top-K 路由与动态 Scatter/Gather 算子，既根治了小样本专家坍缩，又保持了嵌入式静态图部署友好性。
* **可解释性输出**：可绘制**“工况/故障类型 × 4 专家平均路由权重 $g_e$”热力图**及随时间窗切换的专家权重演化曲线，直观验证不同工况下网络是否自发激活专属专家。

#### 4) 消融实验设计
* `R0-SensorOnly` / `R0-ImageOnly`（单模态基线）
* `R1-Concat`（朴素拼接基线）
* `R2-SingleFFN`（将 4 个专家替换为**等参数量**单一大型 FFN，排除单纯扩参红利）
* `R3-SoftmaxTop2-SparseMoE`（对比传统 Softmax + Top-2 硬路由在中小数据上的收敛与坍缩情况）
* `R4-LaplaceSoftMoE (w/o RegimeCtx)`（仅用潜特征路由，去掉物理工况统计上下文）
* `R5-Full RegimeSoftMoE-Net`（完整方案 + 跨工况留一验证/泛化测试，对比未见工况下的鲁棒性）

---

## 4. 综合对比与最终选型建议

### 4.1 三套方案多维决策矩阵

| 评估维度 | 方案一：`DR-QGateNet`（主推） | 方案二：`SpecAlign-FiLMNet` | 方案三：`RegimeSoftMoE-Net` |
| :--- | :---: | :---: | :---: |
| **核心定位** | 双速率解耦 + 去污染瓶颈 + 无偏抗噪/缺失 | 极致轻量 + 无监督异常残差 + 对比对齐 | 多工况动态切换 + 3+ 模态弹性扩展 |
| **参数量级（参考）** | **~1.8M–3.2M** | **~0.9M–1.8M** | ~2.2M–4.0M |
| **Clean-Room 实现难度** | 中等（模块职责极清晰，易单元测试） | **低**（纯卷积 + 逐元素乘加） | 中偏高（需调路由温度与多样性正则） |
| **Colab T4 训练成本与稳定性** | **显存 < 3.0 GB，收敛稳** | **显存 < 2.0 GB，最快最稳** | 显存 < 3.5 GB，需防小样本专家坍缩 |
| **≤ 5 GB 抗过拟合能力** | **极强**（低秩瓶颈 + 正交 + 辅助头） | **极强**（参数最小 + 对比正则） | 较强（依赖 $\mathcal{L}_{\text{div}}$ 约束） |
| **ONNX / 嵌入式部署友好度** | **高**（100% 标准 Opset-17 算子） | **极高**（零注意力矩阵，延迟最低） | 高（静态稠密加权，但 4 专家并算） |
| **双光谱（RGB+IR）扩展便捷度** | **极佳**（线性复杂度，仅增浅层 Stem） | 良好（双 Stem + 门控融合） | **极佳**（注册新 Adapter 即可） |
| **论文 / 技术报告创新点强度** | **极强**（可解释性图表丰富、理论脉络清晰） | 强（异常残差物理意义突出） | 强（工况专家分工可视化吸睛） |
| **最适配的代表数据集** | **BotFails-Industrial（`480×640` RGB + 30 Hz 12 通道时序，可扩展至 ≥1K 自采图像）、PRONTO（多速率+视频缺失）** | 极小样本或无监督异常检测任务 | 多模式切换与 3+ 模态扩展 |

### 4.2 最终推荐优先落地：**方案一 `DR-QGateNet`**

**推荐理由**：
1. **与目标数据集及工程痛点契合度最高**：无论是 BotFails-Industrial 的“同步 `480×640` RGB 视频帧 + 30 Hz 12 通道状态/控制时序（以及未来 ≥1K 自采图像）”，还是 PRONTO 的“1 Hz 过程量 + 5 kHz/10 kHz 波形 + 30 Hz 视频 + 视频缺失”，`DR-QGateNet` 的双尺度解耦前端、滞后偏移编码与 UQ-Gate 缺失原型回退都能无缝贴合，无需削足适履。
2. **Clean-Room 工程可维护性与渐进迭代最优**：四大核心子模块（`DualRateModernConv` / `ExtensibleVisualBackbone` / `DLB-CA` / `UQ-Gate`）边界清晰、形状接口标准，最适合从零逐模块编写、做 CPU 形状/梯度冒烟测试，并逐项运行消融实验。
3. **训练成本、防过拟合与部署性能三者平衡**：~2–3M 参数在 Colab T4 上秒级跑完一个 epoch；EMA 去偏先验在推理期固化为静态 buffer，完全消除 UDML 推理期多次前向的额外延迟，且所有算子均为标准 ONNX Opset-17 原语，无任何定制 CUDA 核障碍。
4. **预留平滑升级路线（融合方案二精华）**：后续若项目需要增强**无监督异常评分**或**缺失模态特征级幻觉补全**，可直接将方案二中的轻量 **CMR 跨模态重构残差头** 以独立插件形式挂接到 `DR-QGateNet` 池化表征 $\{u_s, u_v\}$ 之上，无需推倒重来。

### 4.3 下一步确认事项
待您确认以下两项后，我们即可进入 **Clean-Room PyTorch 从零编码 + CPU 冒烟测试**阶段：
1. **确认主选架构**：是否优先落地 **方案一 `DR-QGateNet`**（或调整为方案二/方案三）？
2. **确认首轮联调目标输入规格**：当前已锁定 **BotFails-Industrial**（`480×640` RGB + 30 Hz 12 通道时序，原生逐帧二分类，支持通过统一配置切换至 ≥1K 自采数据）。
