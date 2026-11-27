# 提交清单核对（对照手册 §6 全部七大项 · ABC 注意力融合主线）

> 对照《AIAA4220 期末仿真项目手册》§6 提交清单逐项核对仓库交付物状态（当前 `main` 唯一主修改：**单帧 ABC 注意力融合 `branches/b6_georel_unified/`，`s3_map1h_relbias`**）。
> 状态图例：✅ = 已在 `4090` 仓库就绪并核验通过；⚠️ = 待人工补齐或按 ABC 主线重建后再导出。

---

## 1. 手册 §6 提交物逐项核对表

| # | 手册 §6 规定提交物 | 状态 | 仓库对应文件与真实状态说明 |
|---|---|---|---|
| 1 | **PPTX 与 PDF 格式的汇报幻灯片** | ✅ 已按 ABC 主线重建 | 仓库内 `presentation/AIAA4220_Project3_Presentation.{pptx,pdf}` 及 `presentation/讲稿与QA准备.md` 已全面重建为 **ABC 注意力融合主线**（14 页舒展核心正片 + 10 页备份 `B1–B10`，严格对应 `docs/ATTENTION_STORY.md` 全部要素与 `reports/b6_georel_summary.md` 规范 `4090` 数值，嵌入 39.6 s 对比 GIF，自动化校验 `verify_deck.py` 通过 `No issues.`）。严格对齐官方评分细则 **10 分钟 = 8 分钟陈述（精确 `480 s`）+ 2 分钟 Q&A**（3 位讲者 A/B/C 均发言：A `2:30` / B `3:05` / C `2:25`），已补齐成员署名（Yuming Zhang、Enzheng Zhu、Fanxi Jin） |
| 2 | **DOCX 与 PDF 格式的书面报告** | ⚠️ 待按 ABC 主线重建 | 本地未跟踪草稿 `reports/FINAL_REPORT_{EN,CN}.md` 与 `reports/AIAA4220_Project3_Report_{EN,CN}.{docx,pdf}`（由 `.gitignore` 排除出 Git）属于更早的 **FiLM 主线**版本，**尚未更新至 ABC 主线**。重建书面报告时请按 `docs/ATTENTION_STORY.md` 7 节映射与 `reports/b6_georel_summary.md` 重写，严守**正文 ≤ 6 页（含图表）+ Appendix A ≤ 1 页（团队贡献与 AI 披露）**限制 |
| 3 | **代码仓库压缩包或可访问 URL** | ✅ | 完整仓库位于 `p3-babyai/`：冻结核心 `src/`、唯一主修改 `branches/b6_georel_unified/`、组件/替代对照与辅助支线 `branches/b{1,2_attn,2_film,3,4,5}_*/`，以及两个已封存历史主线分支/标签（`v1.0-film-archive` @ `30bcb35`、`v2.0-attn-v2-archive` @ `2e143d6`） |
| 4 | **锁定的环境规格与完整 README 命令** | ✅ | `requirements-lock.txt`（36 包精确锁定）、`pyproject.toml`、`docs/environment.md`（双服务器 `4090` + 历史 `ai-precog-machine13` 溯源/耗时/commit）与 `README.md`（安装、数据生成、基线、**ABC 主修改 `run_attention_all.sh`**、汇总作图 `make_summary.py` 完整命令；注：旧 `run_film_main.sh` 保留为 FiLM 归档脚本） |
| 5 | **原始结果文件（Raw result files）** | ✅ | 主线 ABC：`reports/b6_georel_results.json`、`reports/b6_georel_scaling.json`、`reports/b6_georel_extra_probes.json`、`reports/b6_georel_episodes.json`；基线与冻结对照：`reports/baseline_eval.json`、`reports/s7n4_transfer.json`、`reports/ablation_eval.json`、`reports/b2_attn_v2_*.json`、`reports/b2_film_*.json`、`reports/b5_data_eff_*.json`、`reports/failures/seed*.json` |
| 6 | **处理后的汇总表、作图脚本与配置文件** | ✅ | 汇总表：`reports/b6_georel_summary.md`、`reports/figures/summary_table.md`、`reports/mission_breakdown.csv`；作图脚本：`branches/b6_georel_unified/make_summary.py`（确定性生成 `reports/figures/b6_georel_unified/` 下 4 组 300-DPI PNG + 矢量 SVG）、`src/make_figures.py`；配置与曲线：全部 24 组 `runs/b6_georel_*/{config,history,vocab}.json` 及历史 `runs/*/` |
| 7 | **至少一段 30–60 秒演示视频** | ✅ | **`videos/demo_abc_mainline.gif`**（149 帧、**39.6 秒**，同屏展示 `BC30 / FiLM / AB / ABC` 在 `4502 / 4501 / 4516 / 4568` 的闭环对比，由 `branches/b6_georel_unified/render_demo_abc.py` 生成）；基线存档视频保留在 `videos/demo_all.gif`（49 秒） |
| 8 | **团队贡献说明与生成式 AI 使用披露** | ✅ | 生成式 AI 披露：`docs/AI_USAGE.md`（✅ 已同步至 ABC 主线并完整核验）；团队贡献表见下方 §3（已填写 Yuming Zhang、Enzheng Zhu、Fanxi Jin 署名与分工） |

---

## 2. 书面报告与汇报幻灯片结构对齐（主修改：单帧 ABC 注意力融合）

与课程报告模板（正文 ≤ 6 页）及 `docs/ATTENTION_STORY.md`（`presentation/` 已按 14 页舒展核心 PPT + 10 页备份 B1–B10 重建，精确 `480 s = 8 分钟陈述 + 2 分钟 Q&A`）严格对齐：

1. **任务与工作假设**：`BabyAI-GoToLocalS6N3-v0` 部分可观测语言导航模仿学习；提出早期单帧空间-关系融合（`ABC`）改善未见 `S6N3` 闭环成功率的组织性工作假设（如实声明不虚构事先注册）。
2. **基线复现与双基线协议**：复现冻结 `BCNet`（原 `patience=5` 为 `0.747 ± 0.093`）、展示 sanity checks（`always_forward = 0.060`、`uniform_random = 0.543`），披露关闭早停偏离以建立公平受控基线 **`BC30`（S6N3 `0.814 ± 0.045`，S7N4 `0.697 ± 0.056`，S8N6 `0.490 ± 0.019`）**。
3. **唯一主修改（`ABC`）与消融分解**：明确 A（1-head 空间指针 `M`）、B（原始特征拼接 `[H; M] → Conv2`）、C（4-head `13×13` 2D 相对位置偏置自注意力 + 零初始化 `α_rel`），所有参数端到端训练；主比较 `BC30` vs `ABC`，支持对照 `AB (ABC − C)`、`A (Spatial-Softmax)`、`FiLM`。
4. **受控定量结果与次指标（`4090` 规范数值）**：`ABC` S6N3 **`0.976 ± 0.004`**（配对 `+0.161 ± 0.044`, 3/3 正）、return `0.887`、成功中位步数 `3.0`、`val_acc 0.984`（最高）、S7N4 `0.943`（`+24.67 pp`）、S8N6 `0.813`（`+32.33 pp`）；完整 4 点步数对齐缩放（`10/20/50/100%`）显示 `ABC@10% = 0.812` 几近追平 `100% BC30`，`50% = 0.968` 超越 `100% FiLM`。
5. **诚实权衡、失败归因与局限**：`AB` vs `ABC` 直接隔离 C —— A+B 贡献主体增益，C 降低启发式接地失败至 `1.667/300`（最低）但带来 OOD/低数据迁移代价（`4090` 上 `ABC − AB` 为 S6N3 `-0.33 pp`、S7N4 `-0.56 pp`、S8N6 `-4.00 pp`、50% S7N4 `-4.33 pp`）；结合 10 案例核验（含 `BC30 4568 = 1/3`、`ABC 4716 = 2/3`）与 39.6 s 视频总结部分可观测边界，不在 `n=3` 上宣称微小差值显著。

---

## 3. 团队贡献说明表

| 成员姓名 | 主要负责工作 | 可独立解释的完整模块 |
|---|---|---|
| **Yuming Zhang** | 环境锁定、基线复现与数据审计、双基线（`patience=5` vs `BC30`）、`4090` 24 组复现与 4 点数据效率实验、PPT 重构与同步 | 全项目实验协议、基线架构、评估指标、跨机复现与失败分类 |
| **Enzheng Zhu** | 主修改 `ABC` 注意力融合架构设计（`georel_net.py`）、`AB/ABC` 消融分析与 `docs/ATTENTION_STORY.md` 严谨性规范 | 全项目实验协议、`ABC` 数学形式（1-head A + B + 4-head C）、`AB vs ABC` 权衡与诊断边界 |
| **Fanxi Jin** | 统一 5 模型探针与 10 案例轨迹核验、300-DPI 图表与 39.6 s 对比视频核对、失败归因与合规文档整合 | 全项目实验协议、样本效率曲线、10 案例失败轨迹归因与合规审计 |

> 手册 §7 提示：每位团队成员均须理解并能回答关于**完整项目**（而非仅个人代码片段）的技术问题。

---

## 4. 提交前最终自检命令

```bash
# 1. 核验冻结核心代码、专家数据、历史基线与阅读我.md 零改动
git diff --stat -- src/ data/ runs/baseline_seed0 runs/baseline_seed1 runs/baseline_seed2 reports/baseline_eval.json
git diff 2db3a85 -- 阅读我.md

# 2. 校验主线 JSON Schema 完整性并验证 make_summary.py 确定性零漂移运行
OMP_NUM_THREADS=1 env_embodied/bin/python -c "import json, sys; sys.path.insert(0, 'branches/b6_georel_unified'); import study; study.validate_results(json.load(open('reports/b6_georel_results.json'))); print('VALIDATE_OK')"
OMP_NUM_THREADS=1 env_embodied/bin/python branches/b6_georel_unified/make_summary.py
git status -sb

# 3. 确认未将禁止文件（FINAL_REPORT_* / Report_*.{docx,pdf} 及新增 b6_georel_*.{pt,npz}）纳入 Git 跟踪
# （注：历史冻结基线与早期 b2/b3/b5 检查点在添加 .gitignore 规则前已入库并保持冻结，故此处限定校验禁止报告与新主线权重）
git ls-files | grep -E 'FINAL_REPORT|AIAA4220_Project3_Report|runs/b6_georel_.*\.(pt|npz)$' || echo "CLEAN_TRACKING"
git diff --name-only 2db3a85..HEAD | grep -E 'FINAL_REPORT|AIAA4220_Project3_Report|\.(pt|npz)$' || echo "CLEAN_NEW_COMMITS"
```
