# 手册合规性逐条自查表（对照《AIAA4220 期末仿真项目手册》中英文版）

> **目的**：将课程手册 §2.1 / §2.2 / §3.2 / §5 / §6 / §7 的每一项硬性要求逐条映射到本仓库的可验证文件与 `4090` 实测数据，确保**唯一主修改（单帧 ABC 注意力融合，`branches/b6_georel_unified/`，`s3_map1h_relbias`）**、**双基线无混淆对比**、**全部规定次指标（含完整 4 点数据效率）**及组件消融/替代对照（`AB / A / FiLM` + 辅助支线 `B1/B3/B4/B5`）100% 合规可溯源。

---

## A. 共同要求（手册 §2.1 / §2.2）

| # | 手册要求 | 状态 | 仓库证据与溯源路径 |
|---|---|---|---|
| A1 | 冻结软件版本 | ✅ | `requirements-lock.txt`（36 个依赖包精确锁定：`torch==2.15.0+cpu`, `minigrid==3.2.0`, `gymnasium==1.4.0`, `numpy==2.5.4`）、`pyproject.toml` |
| A2 | 记录所用硬件 | ✅ | `docs/environment.md` §1：规范重跑服务器 `hkust-ESC8000A-E11`（`4090`，双路 AMD EPYC 7453 112 逻辑核、503 GiB RAM、全程纯 CPU 单线程），并如实记录历史探索节点 `ai-precog-machine13` |
| A3 | 记录运行配置 | ✅ | `docs/environment.md` §3：`torch.set_num_threads(1)`、`OMP_NUM_THREADS=1`、`SDL_VIDEODRIVER=dummy`、全链路固定种子与防泄漏断言 `assert_no_leak()` |
| A4 | 记录代码 commit | ✅ | 每个 `runs/*/config.json` 均记录 `git_commit`：原基线 `018a695f`，`BC30`/`FiLM` `6d91f9c1`，`A (spatial_softmax_attn)` 与 B1/B3-v2/B4/B5 `84dfe118`，`4090` 全部 24 组 `AB/ABC` 运行均为 `2db3a851`（历史 `ai-precog-machine13` 的 `git_commit=unknown` 已如实披露不伪造，详见 `docs/environment.md` §5） |
| A5 | 复现未修改的基线 + sanity checks | ✅ | 原冻结基线（`patience=5`）：S6N3 `0.747 ± 0.093`（`val_acc 0.843 ± 0.033`，S7N4 `0.674 ± 0.082`）；受控满 30 epoch 基线 `BC30`：S6N3 `0.814 ± 0.045`（`val_acc 0.873 ± 0.013`，S7N4 `0.697 ± 0.056`，S8N6 `0.490 ± 0.019`）。Sanity checks（`reports/baseline_eval.json`, `reports/ablation_eval.json`）：`always_forward`（训练集占比 `56.4%`）闭环 Success 仅 **`0.060`**、`always_left` `0.000`、`uniform_random` `0.543`（中位长度 13.0 步）；单 seed 消融（对比 `baseline_seed0` `0.877`）：`div255` `0.700`、`no_language` `0.727` |
| A6 | **选择一项主要修改 + 可检验假设** | ✅ | **唯一主修改：单帧 `ABC` 注意力融合（`branches/b6_georel_unified/`，`s3_map1h_relbias`，230,436 参数）**，主比较为 `BC30` vs `ABC`。`AB (s2_map1h)`（留一移除 C）、`A (spatial_softmax_attn)`（乘性权重消融）、`FiLM (film_nwd)`（强替代通道调制对照）及 B1/B3/B4/B5 定位为支持性消融与辅助研究（见 `docs/ATTENTION_STORY.md`） |
| A7 | 同预算、同 seed、同评估代码公平比较 | ✅ | `ABC` 与 `BC30` **零额外专家样本**（共用逐字节一致的 `data/expert_5000.pkl`，4,500 训练 + 500 验证）、同 30 epoch 仅按 `val_action_acc` 选模、同 seed `0/1/2`、100% 调用冻结 `src/eval_closed_loop.py:evaluate()` 评测固定未见种子 `4500:4800` 与 `10000:10300` |
| A8 | 报告不确定性 | ✅ | 全部模型与缩放点均报告 3-seed `mean ± SD`（总体标准差 `ddof=0`）及配对差值（如 `ABC − BC30` S6N3 配对 **`+0.161 ± 0.044`**，3/3 全正），且不在 `n=3` 种子上对微小差值做显著性夸大 |
| A9 | **至少解释一例成功与一例失败** | ✅ | `docs/CASE_ANALYSIS.md` 完整核验全部 **10 个诊断案例**（含 `4501` 绕障、`4502/4516/4560/4565/4570/4582` 6 例语言接地/拥挤干扰案例、`4630/4716` 执行覆盖案例及 `4568` 背后盲区边界），并诚实剖析 `ABC` 自身在 `4568` (`0/3`) 与 `4716` (`2/3`, seed 2 `turn_oscillation`) 的失败以及 `BC30 4568 = 1/3` |
| A10 | 逐 episode / 细粒度原始结果文件 | ✅ | `reports/b6_georel_results.json`（5 模型核心指标与逐 seed 明细）、`reports/b6_georel_episodes.json`（紧凑逐 episode 轨迹）、`reports/b6_georel_scaling.json`（4 点缩放逐 run）、`reports/b6_georel_extra_probes.json`（5 模型 Probe 1/2、10 案例逐 seed 轨迹、per-mission 分解、跨服务器核对）及冻结基线 `reports/baseline_eval.json`、`reports/failures/seed*.json` |
| A11 | 汇总表 | ✅ | `reports/b6_georel_summary.md`（主线完整 5 模型汇总表，由 `make_summary.py` 从原始 JSON 确定性生成）、`reports/figures/summary_table.md`（基线汇总表） |
| A12 | 作图脚本 | ✅ | 主线：`branches/b6_georel_unified/make_summary.py`（4 组 300-DPI 图表与矢量 SVG：`reports/figures/b6_georel_unified/`）、`scripts/make_report_figures.py`（5 组 300-DPI 书面报告插图：`reports/figures/final_report/fig{1..5}_*.png`）、`scripts/build_abc_report.py`（7 页英文 DOCX/PDF 书面报告构建）；基线：`src/make_figures.py` |
| A13 | 30–60 秒演示视频 | ✅ | **`videos/demo_abc_mainline.gif`**（149 帧、**39.6 秒**，严格位于 30–60 秒区间，同屏对比 `BC30 / FiLM / AB / ABC` 在 `4502 / 4501 / 4516 / 4568` 上的未见闭环轨迹，标注真实 `[solved/3]` 含 `BC30 4568 = 1/3`）；原基线存档视频保留在 `videos/demo_all.gif`（49 秒） |
| A14 | 简短 README（安装/基线/主修改/评估/作图命令） | ✅ | `README.md` 提供完整可复现命令：`src/gen_expert.py --seed-set all`、`bash run_baseline.sh`、`bash branches/b6_georel_unified/run_attention_all.sh`、`make_summary.py`、`render_demo_abc.py`、`scripts/make_report_figures.py`、`scripts/build_abc_report.py` |
| A15 | 团队贡献说明 | ✅ | 书面报告 `Appendix A.1`（`reports/AIAA4220_Project3_Report_EN.{docx,pdf}` 第 7 页）、`docs/SUBMISSION.md` §3 及最终 18 页演示文稿（`presentation/AIAA4220_Project3_Presentation.{pptx,pdf}`）均已完整填写三名成员署名与分工（Yuming Zhang、Enzheng Zhu、Fanxi Jin） |
| A16 | 生成式 AI 使用披露 | ✅ | 书面报告 `Appendix A.2`（`reports/AIAA4220_Project3_Report_EN.{docx,pdf}` 第 7 页）与 `docs/AI_USAGE.md`（按手册 §7 完整披露工具、涵盖 B1–B5 → FiLM → Attn v2 → ABC 主线演进、书面报告/PPT 构建、人工核验及已拦截/修正的 AI 错误） |

---

## B. 赛道 2 专属要求（手册 §3.2：BabyAI 接地语言模仿学习）

| # | 手册要求 | 状态 | 仓库证据与 `4090` 实测数值 |
|---|---|---|---|
| B1 | 规定环境 `BabyAI-GoToLocalS6N3-v0` | ✅ | 全程一致（`src/common.py:ENV_ID`） |
| B2 | 专家预算 ≤ 5,000 条成功专家 episode | ✅ | `data/expert_5000.pkl`：**训练 4,500 + 验证 500 = 5,000 条**（100% 成功，零超限；主修改 `ABC` 额外专家数为 **0**） |
| B3 | 训练预算 ≤ 30 epoch（含早停） | ✅ | 原基线 `patience=5`（上限 30）；受控 `BC30` 与主修改 `ABC` 统一跑满 30 epoch 后仅按 `val_action_acc` 选模（偏差说明见 §D） |
| B4 | 3 个神经网络初始化 seed | ✅ | 全部实验组均固定 `seed 0, 1, 2` |
| B5 | 每模型评估 300 个未见环境 seed | ✅ | S6N3 固定 `4500:4800`（300 局），S7N4 / S8N6 固定 `10000:10300`（各 300 局） |
| B6 | 使用 `BabyAIBot` 生成成功专家轨迹 | ✅ | `src/gen_expert.py` 调用 `minigrid.utils.baby_ai_bot.BabyAIBot`，失败轨迹 0 条 |
| B7 | 按环境 seed 划分，测试 seed 绝不进训练 | ✅ | `src/common.py:split_of` 与 `assert_no_leak()` 在每次训练入口硬断言拦截 |
| B8 | 小型 CNN 编码 7×7 图像 | ✅ | `nn.Embedding(11, 8)` 逐通道查表 → 24 通道 → `Conv1(24→32) + ReLU` → `Conv2`（基线 32→32；`AB/ABC` 为 `[H;M]` 33→32） |
| B9 | 固定词表 + 平均 32 维词嵌入 | ✅ | `VOCAB` 14 词（含 `<pad>`），非 pad 词掩码均值池化为 32 维向量（基线与 `ABC` 完全一致，448 参数） |
| B10 | one-hot 编码方向 | ✅ | `F.one_hot(direction, num_classes=4)` |
| B11 | 拼接 + 128 隐层 + 交叉熵预测 7 动作 | ✅ | 策略头严格保持 `Linear(1604→128) → ReLU → Linear(128→7)` + `CrossEntropyLoss` |
| B12 | **仅用验证集动作准确率选择 checkpoint** | ✅ | `src/train_bc.py` 与 `branches/b6_georel_unified/train_georel.py` 全程仅以 `val_acc` 选出 `best_model.pt`，严禁用闭环 Success 选模 |
| B13 | 闭环任务 Success 为评估，单独准确率不是任务指标 | ✅ | 报告并列呈现 `always_forward`（`56.4%` 动作占比 vs `0.060` 闭环 Success）以及全部模型的 `val_acc` 与闭环 Success 对比 |
| B14 | **主指标：未见 S6N3 闭环 Success** | ✅ | 原基线 `0.747 ± 0.093` → 受控 `BC30` `0.814 ± 0.045` → **主修改 `ABC (s3_map1h_relbias)` `0.976 ± 0.004`**（配对 `+0.161 ± 0.044`, 3/3 正）；支持对照：`AB` `0.979 ± 0.003`、`A` `0.971 ± 0.003`、`FiLM` `0.959 ± 0.006` |
| B15 | 次指标：平均回报 (`mean_return`) | ✅ | 原基线 `0.656 ± 0.084` → `BC30` `0.723 ± 0.037` → **`ABC` `0.887 ± 0.004`**（`AB 0.889`、`A 0.884`、`FiLM 0.871`） |
| B16 | 次指标：成功 episode 长度中位数 | ✅ | 原基线与 `BC30` 均为 **`4.0` 步** → **`ABC`（及 `AB / A / FiLM`）缩短至 `3.0` 步** |
| B17 | 次指标：留出验证集动作准确率 (`val_action_acc`) | ✅ | 原基线 `0.843 ± 0.033` → `BC30` `0.873 ± 0.013` → **`ABC` `0.984 ± 0.003`**（全 5 模型最高；`A 0.981`、`AB 0.979`、`FiLM 0.972`） |
| B18 | **次指标：`BabyAI-GoToLocalS7N4-v0` 零样本迁移 Success** | ✅ | 原基线 `0.674 ± 0.082` → `BC30` `0.697 ± 0.056` → **`ABC` `0.943 ± 0.026`（`+24.67 pp`）**；支持对照：`AB` `0.949 ± 0.028`、`A` `0.964 ± 0.010`、`FiLM` `0.900 ± 0.021`（并附 `S8N6` 扩展迁移：`BC30 0.490 → ABC 0.813 / AB 0.853 / A 0.887 / FiLM 0.738`） |
| B19 | **次指标：数据效率（10% / 20% / 50% / 100%）** | ✅ | 完整 5 模型步数对齐（16,534 转移/epoch，`reports/b6_georel_scaling.json` & `b6_scaling_curves.png`）：**S6N3** `BC30 0.722/0.742/0.751/0.814` · `FiLM 0.733/0.814/0.929/0.959` · `A 0.802/0.898/0.958/0.971` · `AB 0.802/0.883/0.970/0.979` · **`ABC 0.812/0.882/0.968/0.976`**（10% 数据即几乎追平 100% `BC30`，50% 即超 100% `FiLM`）；**S7N4** `BC30 0.564/0.627/0.634/0.697` · `FiLM 0.633/0.750/0.873/0.900` · `A 0.732/0.854/0.911/0.964` · `AB 0.740/0.853/0.934/0.949` · **`ABC 0.710/0.802/0.891/0.943`**（诚实呈现 C 的低数据 OOD 代价）。另保留非步数对齐基线 20/50/100%（`0.732/0.747/0.814`，`reports/b5_data_efficiency_eval.json`） |
| B20 | 规定证据：3-seed 训练/验证损失与准确率曲线 | ✅ | 主线 5 模型完整 30 轮 3-seed 曲线：`reports/figures/b6_georel_unified/b6_learning_curves.png` 及书面报告精简曲线 `reports/figures/final_report/fig5_learning_curves.png`（源数据 `runs/*/history.json`）；冻结基线曲线：`reports/figures/fig1_loss_curves.png` |
| B21 | 规定证据：三 seed Success 对比与架构图 | ✅ | `reports/b6_georel_summary.md`、`reports/figures/b6_georel_unified/b6_attention_comparison.png`、矢量架构图 `b6_abc_architecture.{svg,png}` 及书面报告 5 组 300-DPI 成品图 `reports/figures/final_report/fig{1..5}_*.png` |
| B22 | 规定证据：按 mission 类型分解 | ✅ | 5 模型合并 900 局分解表见 `reports/b6_georel_summary.md` §4 与 `reports/b6_georel_extra_probes.json#/per_mission_breakdown_all5`（按冠词 `a/the`、6 种颜色、3 种物体汇总并标注 `n_train < 20` 低覆盖任务）；原基线逐任务热图见 `reports/mission_breakdown.{csv,md}` |
| B23 | 规定证据：**至少三个语言接地失败案例** | ✅ | `docs/CASE_ANALYSIS.md` 与 `reports/b6_georel_summary.md` §3 给出 **6 个语言接地/拥挤干扰案例（`4502, 4516, 4560, 4565, 4570, 4582`）+ 4 个绕障/覆盖/盲区案例（`4501, 4568, 4630, 4716`）** 的全 5 模型实测对照与逐步动作归因 |

---

## C. 多候选探索与「唯一主修改」合规界定（手册 §3.2）

手册 §3.2 明确要求：「*If you test several variants, designate one primary comparison and treat the rest as ablations.*」
- **唯一指定主要比较（Primary Comparison）**：**`BC30`（受控 30-epoch 基线） vs `ABC`（`s3_map1h_relbias`，单帧 ABC 注意力融合）**，严格遵守 5,000 静态专家预算（零额外样本）。
- **组件消融与替代对照**：`AB`（`s2_map1h`，隔离 C 的留一消融，并如实汇报 C 的非单调/OOD 权衡）、`A`（`spatial_softmax_attn`，乘性空间权重消融）、`FiLM`（`film_nwd`，强替代通道调制对照）。
- **已封存历史主线与辅助研究**：`v1.0-film-archive`（`30bcb35`）、`v2.0-attn-v2-archive`（`2e143d6`）以及辅助支线 B1 / B3 / B4 / B5。

---

## D. 主动向评审披露的三项协议偏离与方法边界（手册 §5 强制要求）

1. **偏离 1 — 专家种子补足段 `[4800:5300]`（严守 5,000 上限与零泄漏）**：
   - 将专家种子固定划分为 **训练 `[0:4000] ∪ [4800:5300]`（4,500 条）+ 验证 `[4000:4500]`（500 条）= 恰好 5,000 条唯一成功专家 episode**，既避免在 `0:4000` 内重复抽样凑 5,000 条，又保证验证集选模不突破 5,000 总预算；与测试集 `4500:4800` 及迁移集 `10000:10300` 严格不相交（`assert_no_leak()` 硬断言保护）。
2. **偏离 2 — 关闭 `patience=5` 早停，统一跑满 30 epoch 仅按 `val_action_acc` 选模**：
   - 原基线因 `patience=5` 在 `seed1/2` 过早截断而低估 `0.068`（`0.747` vs `0.814`）。为剥离早停混淆，受控主比较 `BC30` vs `ABC` 及全部对照均跑满 30 epoch 并仅按验证集动作准确率选出 `best_model.pt`，同时在 §1 总表中并列保留原早停基线（`0.747 ± 0.093`）供核对。
3. **偏离 3 — 探索阶段测试集可见性披露（不宣称未观测确认集）**：
   - 固定测试种子段 `S6N3 4500:4800` 在前期 `b2_film` 与 `b2_attn` 探索阶段已被反复评估与案例分析，因此本分支的 `ABC` 结论定位为**受控比较与诊断证据的组织与复现**，绝不宣称 `4500:4800` 是未参与设计迭代的独立确认集；同样不宣称 `n=3` 种子上的微小差值具备统计显著性。
