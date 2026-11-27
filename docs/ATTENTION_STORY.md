# zez-attention-method / `main`：一个主方法（ABC 注意力融合）及其完整证据

## 研究范围

选择手册 Track 2 的 Cross-modal fusion。唯一主方法是单帧 **ABC**（`s3_map1h_relbias`，230,436 参数）：
- **A**：1-head 语言条件空间指针热图 `M = 49 · softmax_49(⟨W_q ℓ, Conv1×1(H)⟩ / √32)`；
- **B**：原视觉特征与热图拼接 `[H; M] → Conv2(33→32) + ReLU`；
- **C**：4-head 带 `13×13` 2D 相对位置偏置与零初始化残差尺度 `α_rel` 的网格关系自注意力。

主比较为 **`BC30` vs `ABC`**。`AB`（`s2_map1h`，移除 C 的留一消融）与 `A`（`spatial_softmax_attn`，乘性融合消融）是组件/设计消融，`FiLM`（`film_nwd`）是强替代融合对照。时间记忆及 Residual 平行路线不属于本主线研究问题。

工作假设：与晚期拼接 `BC30` 相比，`ABC` 的早期空间融合可以提高未见 `S6N3` 场景中的闭环成功率；目标选择与导航信息的利用是待诊断的解释。这个假设用于组织现有探索证据，不宣称事先注册或虚构研发时间线。

## 按展示模板组织（9 页核心，8 分钟陈述 + 2 分钟问答）

| 页 | 内容 | 证据与边界 |
|---|---|---|
| 1 | ABC attention fusion 标题与成员 | 一个完整方法（`230,436` 参数） |
| 2 | 任务、观察/动作、主要假设 | `S6N3` 主指标；一个拥挤示例（如 `4502`） |
| 3 | `BCNet` 基线 | 输入到动作、CE 模仿学习；不能说 MLP 理论上无法组合属性 |
| 4 | 基线复现与 sanity checks | 原始早停基线（`0.747`）+ `BC30`（`0.814`）+ `always_forward`（`0.060`）；说明关闭早停的偏离 |
| 5 | 一个完整的 ABC 方法图 | 先讲设计职责；A（1-head）生成 `M`，B 拼接 `[H;M] → Conv2`，C（4-head）相对位置偏置网格自注意力；使用 `b6_abc_architecture.{svg,png}` |
| 6 | 受控协议与针对性验证 | 数据/seed/预算/选模/不确定性；三项诊断问题 |
| 7 | 主结果，然后辅助比较 | `BC30` vs `ABC` 在前，`A / AB / FiLM` 与 4 点数据效率（`10/20/50/100%`）在后；主指标先于迁移 |
| 8 | 成功、失败与局限 | 三个以上接地案例可放备份；正文至少两类失败与 39.6 s 对比短视频（`videos/demo_abc_mainline.gif`）；诚实标注 `BC30 4568 = 1/3` |
| 9 | 回答假设 | 定量结果、不确定性、`AB vs ABC` 真实权衡与局限；不引入新方法 |

三项诊断问题：
1. **是否响应指令（Probe 1）**：固定观察和朝向，替换颜色/类型（183 状态：138 颜色对 / 59 类型对）；**动作翻转不是正确性标签**。
2. **是否保留导航所需信息**：B 在拼接点保留原 `H`，结合 `4501` 绕障结果检查实际行为；不能推导后续层永远不丢信息。
3. **C 是否提供额外收益**：直接对照 `AB` 与 `ABC`，结合 `S6N3 / S7N4 / S8N6`、`10%–100%` 缩放和失败类型。**结果可以为负，不预设逐级改善**。

**科学严谨性红线（全仓库严格遵守）：**
- 特征几何（`b6_georel_extra_probes.json#/probe2_feature_geometry_all5`）只作为补充；`[H; M]` 与 `M ⊙ H` / FiLM 的 `h_mod` 范数具有不同语义，**严禁跨算子排列成通用质量分数**，且严禁混用 `eval_georel.py` 与旧 `probe_feature_mechanics.py` 的不同采样协议。
- 2D 相对位置偏置仅在网格对之间共享偏移偏置，**不等于**整个有限视野、带 `Flatten` 的策略严格平移等变。
- 仅 `n = 3` 个训练初始化种子，**不宣称小差值具有统计显著性**。
- `BC30` 在背后盲区案例 `4568` 上为 **`1/3`**（`seed 1` 3 步成功），不做全称单帧不可能宣称。
- `FiLM`（`S6N3 0.959`, `S7N4 0.900`）是强替代融合对照，而非完全失败的方法。

## 报告模板映射（正文最多 6 页）

1. **Problem and hypothesis**：任务与一个假设。
2. **Baseline reproduction**：精确基线、软件/硬件/预算、sanity checks、早停差异。
3. **Proposed modification**：ABC 架构及基线/修改项对照；明确训练权重并未冻结，区分 A（1-head）与 C（4-head）。
4. **Experimental protocol**：主比较在前、辅助实验在后；披露模型选择、5,000 预算种子补足段 `[4800:5300]`、以及探索阶段已观测 `4500:4800` 测试集（不能宣称未参与设计的新确认集）。
5. **Results**：主表先给 `BC30` 与 `ABC`（含原早停基线锚点）；辅助表再给 `A / AB / FiLM` 及完整的 `10/20/50/100%` 步数对齐数据效率。列 `S6N3`、return、成功长度中位数、`val_acc`、`S7N4`、`S8N6`、mission breakdown 与不确定性（`ddof=0`）。
6. **Failure analysis and limitations**：分析改善、保留与引入的失败（含 10 案例核验）；公开 C 在 OOD 与低数据迁移上的代价。仅 3 个训练种子，不声称小差值显著。
7. **Conclusion**：回答同一假设。参考文献、团队贡献及生成式 AI 使用披露另附（Appendix A）。

## 不应删掉的证据

- 原始早停基线（`patience=5`, `0.747 ± 0.093`）的复现、sanity checks（`always_forward = 0.060`）与 `BC30`（`0.814 ± 0.045`）的来源。
- 三个初始化种子的完整 30 轮训练/验证曲线（`reports/figures/b6_georel_unified/b6_learning_curves.png`）与单 seed 数值，不能只保留最好种子。
- 5 模型合并 900 局 per-mission breakdown（含 `n_train < 20` 低覆盖提示）、10 个诊断案例核验（含 ≥5 个语言接地案例），以及 39.6 s 主线对比视频（`videos/demo_abc_mainline.gif`）与基线存档视频（`videos/demo_all.gif`）。
- 全部 5 模型完整的 4 点步数对齐数据效率曲线（`10% / 20% / 50% / 100%`，`reports/b6_georel_scaling.json` 与 `b6_scaling_curves.png`）—— `AB / ABC` 现已补齐真实 `10%` 与 `50%` 实测，无需借用其他架构。
- 双服务器历史来源与代码版本说明：`4090` 重跑记录清晰 `git_commit=2db3a85...` 与数据集 SHA256；历史 `ai-precog-machine13` 的 `git_commit=unknown` 如实保留不伪造。

## 当前交付状态（已同步至 `4090` 完整重跑与 4 点缩放）

- **`4090` 完整 24 组训练与评估已完成**：在 `hkust-ESC8000A-E11`（与冻结 `BC30 / A / FiLM` 完全一致的硬件与软件栈 `Python 3.12.14 / Torch 2.15.0+cpu`，逐字节相同的 `data/expert_5000.pkl` `SHA256: a57bdcd107d1...`）上完成了 `AB (s2_map1h)` 与 `ABC (s3_map1h_relbias)` 全部 **24 组**运行（`10% / 20% / 50% / 100%` × 3 seeds）、统一 5 模型 Probe 1 & Probe 2、全部 10 个案例逐 seed 轨迹核验、5 模型合并 per-mission 分解，以及 39.6 s 主线对比 GIF（`videos/demo_abc_mainline.gif`）。
- **规范主结果（`4090` 存盘可复现权重，`reports/b6_georel_results.json`）**：
  - **主比较**：`ABC` `S6N3` **`0.976 ± 0.004`** vs `BC30` **`0.814 ± 0.045`**（配对 `+0.161 ± 0.044`, `3/3` 全正；`S7N4 0.943` vs `0.697`；`S8N6 0.813` vs `0.490`；`val_acc 0.984` 全 5 模型最高；启发式接地失败 `1.667/300` 全 5 模型最低）。
  - **`AB vs ABC` 真实权衡（双服务器一致成立）**：在 `4090` 上 `AB` 为 `S6N3 0.979` / `S7N4 0.949` / `S8N6 0.853`（`ABC − AB`: `S6N3 -0.33 pp`, `S7N4 -0.56 pp`, `S8N6 -4.00 pp`；低数据 `S7N4` 上 `AB` 在 `10%/20%/50%` 均高于 `ABC` `3.0–5.1 pp`）；在历史 `ai-precog-machine13`（`2db3a85`）上 `ABC` 与 `AB` 并列 `S6N3 0.974` 而 `S7N4/S8N6` 分别低 `-1.56 / -1.44 pp`（完整跨机对照见 `b6_georel_extra_probes.json#/reproduction_4090_vs_machine13`）。因此**绝不能把 C 写成已验证有效的必要组件**，而应诚实报告：A+B 贡献主体跃升，C 提升验证准确率与低接地错误率，但在小网格单目标 OOD 与低数据迁移上付出额外容量代价。
  - **替代控制**：`FiLM`（`S6N3 0.959`, `S7N4 0.900`, `S8N6 0.738`）显著优于 `BC30`，定位为强替代融合对照。
- **仓库与归档状态**：代码、JSON、`reports/b6_georel_summary.md`、300-DPI 图表与矢量 SVG（`reports/figures/b6_georel_unified/`）、以及 `README.md` / `branches/README.md` / `docs/*` 已全面对齐本分支 ABC 主线；历史主线已安全封存于 `archive/film-mainline`（`v1.0-film-archive` @ `30bcb35`）与 `archive/attn-v2-mainline`（`v2.0-attn-v2-archive` @ `2e143d6`）。
- **演示文稿与待重建项**：`presentation/` 已全面按本分支 ABC 主线重建并逐数核验（`AIAA4220_Project3_Presentation.{pptx,pdf}` 与 `讲稿与QA准备.md`：14 页舒展核心正片 = 精确 `480 s / 8 min 00 s` + 10 页备份 `B1–B10`，含 39.6 s 对比 GIF 与 18 题答辩 Q&A，`verify_deck.py` 零报错；旧 `v2.0-attn-v2` 演示已完整归档）。本地未跟踪的书面报告草稿（`FINAL_REPORT_*` / `AIAA4220_Project3_Report_*`，属旧 FiLM 阶段）仍**待按本文件与 `reports/b6_georel_summary.md` 重建**。
