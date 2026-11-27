# 支线隔离契约与研究路线总览（ABC 注意力融合主线 + 全部对照与辅助支线）

本项目的**基线复现（`src/`）**已完成并严格**冻结**。围绕课程手册 §3.2（赛道 2：BabyAI 接地语言模仿学习），我们在严格隔离的 `branches/` 子目录下完成了多轮受控实验，并遵循手册「**指定一项主要比较（One Primary Modification），其余作为消融/辅助实验**」的规范，确立 **`b6_georel_unified/`（单帧 ABC 注意力融合：`s3_map1h_relbias`）** 为当前 `main` 主干的**唯一主修改（Primary Modification）**，以受控 30-epoch 基线 `BC30` vs `ABC` 为主要比较。

其余分支均明确定位为组件消融、替代融合对照、辅助/正交研究或已封存的历史主线：
- **组件消融与替代融合对照**：`AB`（`s2_map1h`，从 ABC 移除 C）、`A`（`b2_attn/` 中的 `spatial_softmax_attn`，乘性空间权重）、`FiLM`（`b2_film/` 中的 `film_nwd`，强替代通道调制对照）。
- **已封存的历史主线**：`archive/film-mainline`（tag `v1.0-film-archive` @ `30bcb35`）与 `archive/attn-v2-mainline`（tag `v2.0-attn-v2-archive` @ `2e143d6`）。
- **辅助与次指标支线**：`b1_langenc`（语言编码器）、`b3_dagger`（早停诊断 `BC30` 与正交 DAgger）、`b4_curriculum`（课程学习谱）、`b5_data_eff`（步数对齐数据效率基线/FiLM 曲线）。

---

## 1. 冻结区（任何支线与文档整理均不得修改）

| 路径 | 内容 | 为什么冻结 |
|---|---|---|
| `src/common.py` | seed 分段、14 词词表、`BCNet`、编码工具、`assert_no_leak` | **实验协议的唯一出处**，确保数据划分与基线定义跨支线零漂移 |
| `src/train_bc.py` | 原 BC 基线训练循环（`patience=5`，上限 30 epoch） | 冻结原基线数字（`val_acc 0.843` / S6N3 `0.747`）的出处 |
| `src/eval_closed_loop.py` | 闭环评估函数 `evaluate()` | **主指标唯一口径**，全部支线直接只读复用 |
| `src/gen_expert.py`、`src/audit_data.py` | 专家数据生成与审计 | 5,000 条成功 `BabyAIBot` 专家 episode（4,500 训练 + 500 验证）固定预算 |
| `src/mission_breakdown.py`、`src/analyze_failures.py`、`src/render_episodes.py`、`src/make_figures.py`、`src/make_report.py`、`src/check_env.py` | 分析、启发式失败分类器 `classify_failure` 与基线报告 | 只读复用，确保失败归因与基线指标口径一致 |
| `data/expert_5000.pkl` | 5,000 条专家数据（`SHA256: a57bdcd107d1...`） | 跨服务器（`4090` 与历史 `ai-precog-machine13`）逐字节一致，禁止改写 |
| `runs/baseline_seed{0,1,2}`、`runs/ablation_*`、`runs/b2_*` | 冻结基线与历史对照模型 checkpoint | 全项目对照锚点，禁止改动 |
| `reports/baseline_*`、`reports/b2_film_*`、`reports/b2_attn_v2_*`、`videos/demo_all.gif` | 基线与已封存对照的原始 JSON 与视频 | 保持可溯源，不篡改历史实测 |

自检命令（期望无任何输出）：

```bash
git diff --stat -- src/ data/expert_5000.pkl \
  runs/baseline_seed0 runs/baseline_seed1 runs/baseline_seed2 \
  reports/baseline_eval.json reports/b2_film_eval.json reports/b2_attn_v2_eval.json
```

---

## 2. 支线目录结构与命名规范

```text
branches/
├── README.md                 ← 本文件（隔离契约与全支线总览）
├── _shared/                  ← 共用只读辅助工具 + 归档的语言接地失败案例
├── _template/                ← 支线实验记录骨架（LOG.md / run.sh）
├── b6_georel_unified/        ← ★ 唯一主修改（Primary Modification）：单帧 ABC 注意力融合（含 AB 消融、4 点缩放、探针与汇总）
├── b2_attn/                  ← 历史 Attention v1+v2 探索归档（含冻结对照 A: spatial_softmax_attn；v2.0-attn-v2-archive）
├── b2_film/                  ← 替代融合对照：FiLM 跨模态通道调制 + 反事实探针工具（v1.0-film-archive）
├── b1_langenc/               ← 辅助支线 1：语言编码器消融（GRU / Transformer / DAN / PosMLP）
├── b3_dagger/                ← 辅助支线 3：早停混淆诊断（BC30）与 DAgger-lite 正交研究
├── b4_curriculum/            ← 辅助支线 4：课程学习与多尺度泛化谱（S5N2..S8N6）
└── b5_data_eff/              ← 次指标与辅助支线 5：步数对齐数据效率（BC30 / FiLM）与 D4 群等变增广
```

每条支线仅写自身前缀产物（`runs/bN_*`、`reports/bN_*`、`reports/figures/bN_*`），互不覆盖。`b6_georel_unified/` 保留目录名以兼容 `runs/b6_georel_*` 路径，但仅暴露单帧 `AB (s2_map1h)` 与 `ABC (s3_map1h_relbias)`，不包含 GRU 或 Residual 平行路线。

---

## 3. 统一方法论约定：双基线锚点与反夸大红线

### 3.1 消除早停混淆的双基线锚点
原冻结基线 `runs/baseline_seed{0,1,2}` 因 `patience=5` 在 `seed1`（epoch 13 停）和 `seed2`（epoch 14 停）过早终止，闭环 S6N3 为 **`0.747 ± 0.093`**（`val_acc = 0.843 ± 0.033`，S7N4 `0.674 ± 0.082`）。在不改任何参数、数据与超参下仅跑满 30 epoch 并严格按 `val_action_acc` 选模，受控基线 **`BC30`** 升至 **`0.814 ± 0.045`**（`val_acc = 0.873 ± 0.013`，S7N4 `0.697 ± 0.056`，S8N6 `0.490 ± 0.019`）。全项目统一以 `BC30` 为公平比较分母，同时在报告中保留原早停基线与 `always_forward`（`56.4%` 动作占比 / `0.060` 闭环 Success）等 sanity checks。

### 3.2 共享评估与诊断口径
1. **闭环评估**：统一调用 `src/eval_closed_loop.py:evaluate()`，S6N3 未见集 `4500:4800`（300 局），S7N4 / S8N6 零样本迁移 `10000:10300`（各 300 局），总体标准差 `ddof=0`（`n=3` 初始化种子 `{0,1,2}`）。
2. **选模与防泄漏**：所有模型仅用验证集 `4000:4500` 的 `val_action_acc` 选择 `best_model.pt`，入口由 `assert_no_leak()` 硬断言保护；同时按手册 §5 如实披露 `4500:4800` 在前期探索阶段已被观测，不宣称未参与设计的独立确认集。
3. **反事实语言探针（Probe 1）**：183 个含同类/同色候选物体的测试状态（138 组颜色替换、59 组类型替换），统计动作翻转率；**翻转率衡量响应性而非正确性**。
4. **反夸大红线**：
   - 不把 C 写成已证明绝对必要的组件（如实公开 `ABC − AB` 在 S7N4/S8N6 与低数据迁移上的权衡）；
   - 不跨算子排列 `h_mod` 范数比（`[H; M]` 与 `M ⊙ H` / FiLM 语义不同）；
   - 不将 2D 相对位置偏置等同于整网（有限视野 + `Flatten`）严格平移等变；
   - 不在 `n=3` 种子上宣称微小差值具有统计显著性；
   - `BC30` 在盲区案例 `4568` 上为 **`1/3`**（`seed 1` 3 步成功），不做全称单帧不可能宣称。

---

## 4. 全支线状态总览（全部完成 · `4090` 可复现数值，对比 `BC30`: S6N3 `0.814 ± 0.045`, S7N4 `0.697 ± 0.056`）

| 支线 | 目录 | 角色定位与状态 | 核心定量结论（`n = 3` seeds，`ddof = 0`） |
|---|---|---|---|
| **★ 6 · ABC 注意力融合** | `b6_georel_unified/` | **✅ 完成（唯一主修改 Primary Modification）** | 零额外样本；主方法 **`ABC (s3_map1h_relbias)`**（230,436 参数）：S6N3 **`0.976 ± 0.004`**（配对 `+0.161 ± 0.044`, 3/3 正）、`val_acc` **`0.984 ± 0.003`**（全 5 模型最高）、S7N4 **`0.943 ± 0.026`**、S8N6 **`0.813 ± 0.014`**、接地失败 **`1.7/300`**（全 5 模型最低）、Probe 1 颜色翻转 `0.297`、`10%/20%/50%/100%` S6N3 = `0.812/0.882/0.968/0.976`。留一消融 **`AB (s2_map1h)`**（225,471 参数）：S6N3 `0.979 ± 0.003`、S7N4 `0.949 ± 0.028`、S8N6 `0.853 ± 0.050`、`50%` S7N4 `0.934 > ABC 0.891` —— 诚实揭示 A+B 贡献主体跃升、C 存在容量与 OOD 泛化权衡 |
| **2b · Attention v1+v2** | `b2_attn/` | **✅ 完成（`v2.0-attn-v2-archive` 归档 + 提供对照 `A`）** | 14 模型受控基准；提供乘性空间权重消融对照 **`A (spatial_softmax_attn)`**（225,183 参数）：S6N3 `0.971 ± 0.003`、S7N4 `0.964 ± 0.010`、S8N6 `0.887 ± 0.018`、`20%` S6/S7 `0.898/0.854`，但在绕障案例 `4501` 上仅 `1/3`（乘性衰减干扰物/障碍） |
| **2a · FiLM 跨模态融合** | `b2_film/` | **✅ 完成（`v1.0-film-archive` 归档 + 强替代融合对照）** | 零额外样本；**`FiLM (film_nwd)`**（225,183 参数）：S6N3 `0.959 ± 0.006`（`+0.144`）、S7N4 `0.900 ± 0.021`（`+0.203`）、S8N6 `0.738 ± 0.031`、颜色翻转 `0.268`、接地失败 `6.3/300`；等参数 `concat_wide` 仅 `0.718` 排除参数容量解释 |
| **5 · 数据效率** | `b5_data_eff/` | **✅ 完成（次指标基线/FiLM 曲线与扩展消融）** | 提供 `BC30`（`0.722/0.742/0.751/0.814`）与 `FiLM`（`0.733/0.814/0.929/0.959`）步数对齐 4 点缩放曲线（并与 `b6_georel_scaling.json` 整合），以及基线非步数对齐 20/50/100%（`0.732/0.747/0.814`）和 D4 群等变增广 |
| **1 · 语言编码器** | `b1_langenc/` | **✅ 完成（辅助/消融支线）** | 11 组受控对比：纯拼接下最强 `gru_small` 仅达 S6N3 `0.868 ± 0.013`（颜色翻转仅 `0.058`）；证明瓶颈在跨模态早期空间绑定而非语言编码器容量 |
| **3 · DAgger-lite** | `b3_dagger/` | **✅ 完成（辅助/正交支线，v1+v2）** | 定位并修正 `patience=5` 早停低估（`0.747 → 0.814`）；等预算 `Split-DAgger` `0.851`、两轮 `Loop-Unsticking` `0.909`、正交叠加 `FiLM+DAgger` `0.970`（并验证可修复背后盲区 `seed 4568`） |
| **4 · 课程学习** | `b4_curriculum/` | **✅ 完成（辅助/泛化支线）** | 14 组 × 5 环境谱：同域排序 `pace_easy`（`0.857`）优于反课程 `pace_hard`（`0.818`）；FiLM + 多尺度训练将未见 S7N4 推至 `0.924`、S8N6 推至 `0.844` |
