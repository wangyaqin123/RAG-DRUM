# RAG-B2-v2 必需代码清单与工作近况

整理日期：2026-12-01
范围：实验二（B2）RAG-DRUM v2 全量检索库路线。实验一（单日任务 / v4、v5）代码不在本清单内，除非被 import 链引用。

---

## 一、必须要用的代码

### 1. 入口脚本（训练 / 建库 / 评估）

| 文件 | 作用 | 说明 |
|---|---|---|
| `codes/train_rag_b2_v2.py` | v2 主模型训练 | 400 轮、tau=0.03、全量库软加权；支持 `--ref_dropout`、`--random_retrieval`（内容消融） |
| `codes/precompute_library_full.py` | 建 v2 全量库 + `load_library_full` | 库 = 训练期每天一条（含普通日），531 流域约 182 万条 |
| `codes/evaluate_fig5.py` | 正式评估总入口 | 一次采样产出全部指标：分预见期 CRPS、尾部分位 CRPS、LP3 事件检测、峰值/峰现、spread/coverage；支持 `--random_retrieval`、`--spread_inflate`、`--save_preds` |
| `codes/evaluate_experiment2.py` | 实验二基础评估 | `prepare_test_basins_b2/evaluate_basin_b2` 被 fig5 依赖；`prepare_test_basins_v2` 负责 qkey 管线 |
| `codes/recompute_fig5.py` | 离线指标重算 | 仅基于缓存 npy，支持 `--spread_inflate`，秒级重算，避免重复采样 |

### 2. 检索核心

| 文件 | 作用 |
|---|---|
| `codes/retrieval_full.py` | v2 检索实现：`make_qkey`（训练/建库/评估三端共用 key 公式）、`soft_retrieve_full`（tau 软加权 + target_dates 泄漏掩码 + `random` 随机消融开关） |
| 产物 `rag_data/retrieval_library_full.pt` | v2 全量库（已建好，勿删） |

### 3. 模型结构（`epsilon_conditional_rag_b2.py` 的依赖链）

| 文件 | 作用 |
|---|---|
| `codes/epsilon_conditional_rag_b2.py` | `EpsModel_RAG_B2`：DRUM 骨干 + cross_attn + dis_proj + q_dis_proj；含 `load_rag_b2_from_pretrained`、`freeze_encoder_b2`（冻结骨干，仅训交叉注意力相关参数） |
| `codes/cross_attention.py` | `MultiHeadCrossAttention`（参考注入通道） |
| `codes/time_embedding.py` | 扩散时间步嵌入 |
| `codes/forcing_embedding.py` | 强迫（气象）嵌入 |
| `codes/mlp_conditional.py` | 骨干 MLP |
| `codes/diffusion.py` | `Diffusion`：训练噪声过程 / 采样调度 |

### 4. 数据管线（训练与评估共同依赖）

| 文件 | 作用 |
|---|---|
| `codes/create_data.py` | `create_X`（365 天强迫输入窗口） |
| `codes/create_data_exp2.py` | `create_X_forecast / create_Y_seq / ForecastDataset`（1~7 天预见期任务） |
| `codes/load_forcing.py` | 气象强迫加载（daymet/nldas/maurer，标准化口径） |
| `codes/load_discharge.py` | 径流加载（面积换算、标准化） |
| `codes/load_attribute.py` + `codes/get_normal_attribute.py` | 流域静态属性 |
| `codes/predefined_stats.py` | `get_mean_std_values`（强迫标准化参数，训练/建库/评估必须同口径） |
| `codes/check_basin_start_date.py` | 各流域起测日期修正（训练起点调整） |
| `codes/extreme_events.py` | `load_basin_daily`（v2 qkey 的 31 天径流窗口取自全期序列） |
| `codes/rag_config.py` + `config/rag_config_b2_drum.yaml` | 配置（time_step=365，测试期 1995-10-01~2005-09-30） |

### 5. 评估支撑（import 链必需，功能属实验一遗留）

| 文件 | 为何必需 |
|---|---|
| `codes/evaluate_rag.py` | 提供 `ddim_sample` / `empirical_crps`（B2 评估直接调用）；其顶层 import 拖入实验一模型文件 |
| `codes/epsilon_conditional.py`、`codes/epsilon_conditional_rag.py`、`codes/precompute_library.py`、`codes/retrieval.py` | 仅因 `evaluate_rag.py` 顶层 import 而必需，功能不被 B2 使用 |
| `codes/precompute_library_b2.py` + `codes/retrieval_b2.py` + `codes/retrieval_b.py` | `evaluate_fig5` 顶层 import 链必需；`retrieval_b.DIS_KEY_DIM` 被模型文件引用；DRUM 基线权重（no_retrieval）由 v1-B2 脚本训练而来 |

### 6. 分析与出图脚本（仓库根目录，论文素材）

| 文件 | 作用 |
|---|---|
| `_cmp_531.py` | 全 531 流域 RAG vs DRUM 配对对比（Wilcoxon） |
| `_var_inflate_sweep.py` / `_calib_split_k.py` | 集合方差膨胀扫描 / 验证集（前 20% 流域）拟合 k*=1.4 |
| `_fig_gain_quantile.py` | 图：增益-分位曲线（增益随极端分位单调递增） |
| `_fig_basin_map.py` | 图：逐流域增益地图（geopandas + CAMELS topo） |
| `_fig_event.py` / `_pick_event.py` | 图：典型极端事件集合预报对比（流域 02178400，2004-09-17） |
| `_cmp_v2ep400_42.py` | 42 极端流域池对比 |
| `codes/select_extreme_basins.py` | 42 极端流域池选取 |

### 7. 权重与结果产物

| 路径 | 内容 |
|---|---|
| `epsmodel/rag_b2_v2_soft/eps_rag_b2_epoch_400.pt` | RAG-B2-v2 主模型（400 轮） |
| `epsmodel/rag_b2_no_retrieval/eps_rag_b2_epoch_400.pt` | DRUM 基线（同配置无检索） |
| `epsmodel/rag_b2_v2_random/` | Random 内容消融（待训练） |
| `rag_results_b2_v2ep400_531/`、`rag_results_b2_drum_531/`、`rag_results_b2_v2ep400_531_calib14/` | 全 531 流域正式评估结果（含缓存 npy，勿删——后续指标重算全靠它） |
| `rag_results_b2_v2ep400_42basins/` | 42 极端流域池结果 |
| `figs/fig_gain_vs_quantile`、`figs/fig_basin_gain_map`、`figs/fig_event_ensemble`（png+pdf） | 论文三图 |

---

## 二、与 B2-v2 无关、可独立归档的代码

以下文件不被 B2-v2 任何 import 链引用（实验一专属或历史版本）：

- 实验一训练/评估：`train.py`、`train_rag.py`、`train_rag_b.py`、`train_rag_b2.py`（仅 DRUM 基线权重的训练出处，留档）、`evaluate_experiment1.py`、`evaluate_rag_b.py`
- 实验一模型/库：`epsilon_conditional_rag_b.py`、`precompute_library_b.py`
- 诊断工具：`diagnose_retrieval_b2.py`（v1 库诊断）、`candidate_pool.py`、`basin_similarity.py`
- 采样工具：`DDIM.py`、`get_predict_ddim.py`（B2 评估链未引用）
- 其他：`pre_data.py`、`calculate_forcing_stats.py`、`crps_from_drum_npy.py`（官方 CSV 审计用，待办时再启用）、`plot_figure2_rag.py`、`plot_experiment1.py`、历史对比脚本 `_cmp_v2ep25.py`、`_cmp_531_partial.py`、`_cmp_rescale21.py`（失败方案留档）、`_cmp_three_dirs.py`、`_compare_triggers.py`、`_compare_tau.py`、`_compare_b2.py`

---

## 三、目前工作近况（截至 2026-12-01）

### 已完成

1. **v2 全量检索库建成**：覆盖全部 531 流域训练期每天一条（含普通日），从源头解决 v1 的普通日参考虚高、极端日参考天花板、形态键辨别力弱三个问题；实测 query 峰值与 top50 命中峰值相关系数 0.62~0.81。
2. **主模型训练完成**：RAG-B2-v2，400 轮、tau=0.03、全程软加权（训练/测试同形态，无训练-测试不一致）、冻结骨干仅训 cross_attn+dis_proj+q_dis_proj、seed=42。
3. **全 531 流域正式评估完成**：100 样本 × 120 步 DDIM，与 DRUM 基线完全同口径，预测 npy 已缓存。
4. **核心结论（逐流域配对 Wilcoxon）**：
   - 全期 CRPS 未校准 -0.78%（不显著）；**离线方差校准 k=1.4 后 -2.27%（p=6e-42，407/531 流域胜出）**，留出集验证 -2.35%（p=2.7e-30，318/425）。
   - 尾部 top10%~top0.1% 稳定领先 2.3%~3.3%，全部统计显著（top2% p=5e-24）；增益随极端分位单调递增。
   - NSE Lead1 +0.007 / Lead7 +0.025；覆盖率 0.560 → 0.705（DRUM 0.589）。
   - 事件检测：精确率上升、召回率下降（平滑化权衡）；tau=0.05 为纯推理最优。
5. **论文三图完成**（300dpi + PDF）：增益-分位曲线、逐流域增益地图、典型极端事件集合预报对比（lead1 峰值误差 9% vs DRUM 32%）。
6. **Random 内容消融代码落地并冒烟通过**（4 个文件：retrieval_full / train_rag_b2_v2 / evaluate_experiment2 / evaluate_fig5），训练/测试双端同口径随机抽参考，对齐 RATD Table-3 对照逻辑。

### 进行中 / 待办

1. **Random-retrieval 消融**（容量混杂质疑的封口实验）：训练命令已交付（`--random_retrieval 1`，400 轮），训完后先跑 42 流域评估 → 出 main/DRUM/Random 三方对比表 → 视结果决定是否全量 531。判读：Random ≈ 或差于 DRUM → 检索内容有实质价值；Random ≈ main → 增益主要来自容量。
2. **LSTM 官方口径审计**（离线分钟级）：官方 CSV 与官方 npy 极端分位存在 20~30% 系统性偏差，跨模型对比只信自跑管线，LSTM 官方值引用前需审计。

### 已知遗留问题

- 事件检测的精度-召回结构性权衡与覆盖率缺口：纯推理优化（tau 集中化、多样化抽样）已到天花板，剩余缺口需改口径或重训调整参考注入。
- 逐流域相对增益口径（All -0.16%、top1% +2.22%）与跨流域均值口径（top2% -3.34%）数值不同，论文需统一口径声明。
- `retrieval_full.py` 的 `mean_std` 字段为死代码（全库无读取），已确认可删（连带 `precompute_library_full.py` 两处），删除不影响已建好的库文件。

### 论文证据链现状

- 主线创新点：检索历史相似事件引导扩散去噪 + 形态键全量库 + 全程软加权 + 增益集中于极端区间。
- 消融三组规划：内容消融（Random，进行中）、注入方式（软 vs 硬检索塌缩，实验一已有负结果可引）、推理期操作（幅度重标定失败 vs 方差校准成功，天然成对负/正消融）。
- 现有素材已足够支撑论文撰写，无需补充 v1 库 531 消融（tau 混杂不严谨）。
