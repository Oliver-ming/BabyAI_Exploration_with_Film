# 生成式 AI 使用披露（手册 §7 强制要求）

> **手册 §7 原文要求**：「生成式 AI 工具可用于学习、代码辅助与调试，前提是披露工具与用途、概括实质性帮助、核验全部生成内容，且每位成员都能解释提交成果。未披露的生成内容、伪造结果或不可核验的实验，可能按学术不端处理。」
> 本文件按上述四项要素如实、完整披露全项目从基线复现、多支线探索（B1–B5 / FiLM / Attention v1–v2）到最终收敛为 **单帧 ABC 注意力融合主线（`branches/b6_georel_unified/`）** 全过程中的生成式 AI 使用与人工核验记录。

---

## 1. 使用的生成式 AI 工具清单

| 工具 / 平台 | 形态与模型 | 使用阶段与用途 |
|---|---|---|
| Cursor（AI 代码编辑器） | Agent 模式（`deepseek-v4.1-flash` 等） | 基线复现脚手架（`src/`）、早期 B2（FiLM）与 B3（DAgger v1）代码编写、环境调试、初步实验日志整理 |
| Antigravity（Google DeepMind Agentic IDE） | 多智能体协作模式（实验运行、独立审计、文档整合、只读验证） | 补齐 B1/B3-v2/B4/B5 辅助支线与 `b2_attn` v1/v2 探索；整合队友 `zez-attention-method` 分支至 `main` 主干并在 `4090` 完成全部 24 组 `AB/ABC` 复现与 `10%/50%` 缩放实验；构建统一 5 模型探针、10 案例核验、300-DPI 图表/SVG、39.6 s 对比视频以及仓库全文档反夸大对齐与只读交叉审计 |
| Codex / 代码评审助手（队友 `zez` 支线开发） | 代码重构与严谨性自审 | 将早期探索收敛为单帧 ABC 注意力融合（`branches/b6_georel_unified/`），梳理 `docs/ATTENTION_STORY.md` 的诊断框架与防夸大红线 |
| 内置文献与文档检索工具 | WebSearch | 核验 FiLM（Perez et al., 2018）、BabyAI（Chevalier-Boisvert et al., 2019）、Relational Deep RL（Zambaldi et al., 2019）、Chaplot Gated-Attention（2018）及 MiniGrid 官方文档 |

---

## 2. 实质性帮助的范围（如实列举）

| 模块类别 | AI 协助生成或重构的具体内容 |
|---|---|
| 环境与冻结基线管线（`src/`） | `uv` 虚拟环境锁定、`src/common.py`（seed 划分、`BCNet`、`assert_no_leak`）、`src/gen_expert.py`、`src/audit_data.py`、`src/train_bc.py`、`src/eval_closed_loop.py`、`src/render_episodes.py`、`src/make_figures.py` |
| **★ 主修改 ABC 注意力融合（`branches/b6_georel_unified/`）** | `georel_net.py`（`SpatialPointer1H`、`RelBiasRelationalBlock`、`GeoRelBCNet`）、`train_georel.py`、`eval_georel.py`、`eval_scaling_and_probes.py`、`study.py`（Schema 与 `validate_results()` 校验）、`make_summary.py`（汇总表 + 4 组 300-DPI 图表/矢量 SVG）、`render_demo_abc.py`（39.6 s 同屏对比视频）、`run_attention_all.sh` |
| 已封存主线与辅助支线（`b1–b5`, `b2_attn`） | `b2_film/`（FiLM 通道调制对照与 `probe_language.py`）、`b2_attn/`（14 模型 v1+v2 探索，产出冻结消融 `A: spatial_softmax_attn`）、`b1_langenc/`、`b3_dagger/`（早停诊断 `BC30` 与正交 DAgger）、`b4_curriculum/`、`b5_data_eff/` |
| 文档整合、合规模板与只读验证 | 统一修订 `README.md`、`branches/README.md`、`docs/{ATTENTION_STORY,HANDBOOK_COMPLIANCE,SUBMISSION,CASE_ANALYSIS,environment,AI_USAGE}.md`，并与全部原始 JSON 进行逐数交叉验证 |

---

## 3. 人工主导决策与逐项核验记录（确保 100% 真实可解释）

全部关键研究决策、主线演进取舍与定量数值均基于服务器实测并经自动化脚本交叉校验，绝无任何编造、推算或未运行数字：

1. **主线演进决策（`B3 DAgger → B2 FiLM → b2_attn v2 → ABC Attention Fusion`）**：
   - 在完成 B1–B5 与 `b2_attn` 探索并审阅队友 `zez` 的聚焦重构后，团队决定以**单帧 `ABC`（`s3_map1h_relbias`）**作为最终 `main` 唯一主修改（并将早期 FiLM 与 Attention v2 完整封存为 `v1.0-film-archive` 与 `v2.0-attn-v2-archive`），以 `BC30` vs `ABC` 为主要比较，把 `AB`（移除 C）、`A`（乘性空间权重）和 `FiLM`（强替代通道调制）作为支持对照，同时坚持**绝不夸大 C 的单调收益**。
2. **双服务器复现与零偏差核验**：
   - 在 `4090` 上使用逐字节相同的 `data/expert_5000.pkl`（`SHA256: a57bdcd107d1...`）完整重跑并补齐全部 24 组 `AB/ABC` 运行（`10/20/50/100%` × 3 seeds），将 `4090` 与历史 `ai-precog-machine13` 的差异完整写入 `reports/b6_georel_extra_probes.json#/reproduction_4090_vs_machine13`；
   - 通过 `study.validate_results()` 与自动化数值核对确保 `reports/b6_georel_summary.md`、`README.md` 及全部 `docs/` 与原始 JSON 零偏差；冻结核心区 `src/`、`runs/baseline_*`、`runs/b2_*` 与人工备注 `阅读我.md` 均通过 `git diff` 验证零未授权修改。

---

## 4. 开发与审计过程中发现并修正的 AI / 方法论错误（诚实记录）

| 阶段 | 初稿引入的缺陷或方法论陷阱 | 实测后果 | 发现与修正方式 |
|---|---|---|---|
| 基线实现 | `BCNet.encode_image` 漏写 `.permute(0,3,1,2)`；`render_episodes.py` 误读 `u.direction`；默认 `--threads 4` | 通道错位报错；渲染异常；多线程浮点抖动破坏复现性 | 实测捕获后修正为 `u.agent_dir`、`imageio.mimread` 与单线程 `torch.set_num_threads(1)` |
| **早停协议** | **照搬教程设置 `patience=5`** | `seed1/2` 在第 13/14 轮被提前截断，基线被低估 `0.068`（`0.747` vs `0.814`） | 检查 `history.json` 定位原因，建立满 30 epoch 按 `val_acc` 选模的 `BC30`（`0.814 ± 0.045`）并并列展示原早停基线 |
| 支线实验控制 | B3 v1 额外专家误用已训练种子 `0:1500`；B1 `mean_pos` 定长平均抵消位置嵌入；B2 全局 `wd=1e-4` 伤害窄主干 | 新颖状态为 0；位置敏感度 0.000；`concat` 暴跌 `-0.129` | 分别以未见种子 `5300:6800`、`pos_mlp/dan` 与 `wd=0` 对照修正 |
| **文档/叙述过度宣称** | 旧 `README.md` 跨算子排列 `h_mod` 范数比（`7.67×` vs `1.005×`）、宣称「所有单帧模型 4568 均 `0/3`」、暗示严格平移等变，且引用不存在的 `src/collect_expert.py` | 混淆不同算子范数语义；与原始 JSON 中 **`BC30 4568 = 1/3`** 矛盾；命令不可运行 | 独立审计对照原始 JSON 与 `docs/ATTENTION_STORY.md` 红线全面重写全仓库文档，更正为 `src/gen_expert.py --seed-set all`，明确禁止跨算子排名与严格等变夸大，诚实呈现 `AB vs ABC` 权衡 |
| **`b6_georel` 工程与探针口径** | 初版 `eval_georel.py` 未弹出 `_trajectories` 致 `b6_georel_results.json` 膨胀至 `4.4 MB`；Probe 2 采样协议（`t=0` 134/108 场景）与 `b2_attn`（150 多转向场景）不可直接混比；`AB/ABC` 缺失 `10%/50%` 缩放与 `4582`/Probe 1 对照 | Git 体积膨胀；跨文件对比风险；手册 `50%` 数据效率项空缺 | 拆出紧凑 `reports/b6_georel_episodes.json`（主 JSON 降至 `217 KB`）；在 `4090` 补跑全部 24 组运行并建立统一口径 `reports/b6_georel_extra_probes.json`（明确标注禁止与旧 Probe 2 混用） |

---

## 5. 合规声明

本团队确认遵守课程手册 §7 的全部规定：
- 所有使用生成式 AI 辅助编写的代码、实验脚本、图表与文档均已如实披露；
- 仓库内所有定量指标均可由 `bash run_baseline.sh`、`bash branches/b6_georel_unified/run_attention_all.sh` 与 `branches/b6_georel_unified/make_summary.py` 在锁定环境 `env_embodied` 中确定性复现；
- 全部负结果与方法边界（包括 `patience=5` 误早停、Component **C** 在 OOD/低数据上的非单调权衡、`BC30 4568 = 1/3`、`ABC 4716 = 2/3` 及单帧背后盲区限制）均已诚实呈现，每位成员均能独立解释完整项目链路。
