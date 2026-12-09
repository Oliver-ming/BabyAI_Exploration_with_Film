# 提交清单核对（对照手册 §6 全部七大项 · ABC 注意力融合主线）

> 对照《AIAA4220 期末仿真项目手册》§6 提交清单逐项核对仓库交付物状态（当前 `main` 唯一主修改：**单帧 ABC 注意力融合 `branches/b6_georel_unified/`，`s3_map1h_relbias`**）。
> 状态图例：✅ = 已在 `4090` 仓库就绪并通过独立审计核验（全 8 项交付物 100% 就绪）。

---

## 1. 手册 §6 提交物逐项核对表

| # | 手册 §6 规定提交物 | 状态 | 仓库对应文件与真实状态说明 |
|---|---|---|---|
| 1 | **PPTX 与 PDF 格式的汇报幻灯片** | ✅ 已同步最终 18 页定稿 | `presentation/AIAA4220_Project3_Presentation.{pptx,pdf}` 已同步为团队最终定稿的 **18 页 ABC 注意力融合合并版幻灯片**（11 页核心正片 + 1 页 Q&A 分隔页 + 6 页技术备份 `B1–B6`，与本地 `Embodied_AI_PPT/AIAA4220_Project3_Final_Merged.{pptx,pdf}` 逐字节一致：PPTX SHA-256 `dc0b9da2...`，PDF SHA-256 `4bfa3c74...`；严格对齐官方 10 分钟 = 8 分钟陈述 + 2 分钟 Q&A、3 位成员 Yuming Zhang / Enzheng Zhu / Fanxi Jin 均发言；已清理旧版 25 页构建残留） |
| 2 | **DOCX 与 PDF 格式的书面报告** | ✅ 已按 ABC 主线重建并审计通过 | 英文正式书面报告已按 ABC 主线完整重建并通过独立数值与逐页视觉审计（`.gitignore` 排除出 Git 跟踪，保留于 `4090`）：`reports/FINAL_REPORT_EN.md`（`36,902 B`，SHA-256 `82b59c63...`，Abstract 188 词）、`reports/AIAA4220_Project3_Report_EN.docx`（`2,092,525 B`，SHA-256 `3a1e1c12...`）、`reports/AIAA4220_Project3_Report_EN.pdf`（`1,147,252 B`，SHA-256 `eadf9cbd...`，**精确 7 页**：第 1–6 页为标题/元数据/摘要/§§1–7/全部 5 图 5 表/参考文献 `[1]–[15]`，第 7 页为 Appendix A 团队贡献与 GenAI 披露）。由 `scripts/make_report_figures.py` 与 `scripts/build_abc_report.py` 从 `4090` 原始 JSON 确定性构建（旧 FiLM 阶段草稿已清理） |
| 3 | **代码仓库压缩包或可访问 URL** | ✅ | 完整仓库位于 `p3-babyai/`：冻结核心 `src/`、唯一主修改 `branches/b6_georel_unified/`、组件/替代对照与辅助支线 `branches/b{1,2_attn,2_film,3,4,5}_*/`，以及两个已封存历史主线分支/标签（`v1.0-film-archive` @ `30bcb35`、`v2.0-attn-v2-archive` @ `2e143d6`） |
| 4 | **锁定的环境规格与完整 README 命令** | ✅ | `requirements-lock.txt`（36 包精确锁定）、`pyproject.toml`、`docs/environment.md`（双服务器 `4090` + 历史 `ai-precog-machine13` 溯源/耗时/commit）与 `README.md`（安装、数据生成、基线、**ABC 主修改 `run_attention_all.sh`**、汇总作图 `make_summary.py` 完整命令；注：旧 `run_film_main.sh` 保留为 FiLM 归档脚本） |
| 5 | **原始结果文件（Raw result files）** | ✅ | 主线 ABC：`reports/b6_georel_results.json`、`reports/b6_georel_scaling.json`、`reports/b6_georel_extra_probes.json`、`reports/b6_georel_episodes.json`；基线与冻结对照：`reports/baseline_eval.json`、`reports/s7n4_transfer.json`、`reports/ablation_eval.json`、`reports/b2_attn_v2_*.json`、`reports/b2_film_*.json`、`reports/b5_data_eff_*.json`、`reports/failures/seed*.json` |
| 6 | **处理后的汇总表、作图脚本与配置文件** | ✅ | 汇总表：`reports/b6_georel_summary.md`、`reports/figures/summary_table.md`、`reports/mission_breakdown.csv`；作图与报告构建脚本：`branches/b6_georel_unified/make_summary.py`（生成 `reports/figures/b6_georel_unified/` 4 组 300-DPI PNG + 矢量 SVG）、`scripts/make_report_figures.py`（生成 `reports/figures/final_report/fig{1..5}_*.png` 5 组 300-DPI 报告插图）、`scripts/build_abc_report.py`（确定性导出 DOCX/PDF 报告）、`src/make_figures.py`；配置与曲线：全部 24 组 `runs/b6_georel_*/{config,history,vocab}.json` 及历史 `runs/*/` |
| 7 | **至少一段 30–60 秒演示视频** | ✅ | **`videos/demo_abc_mainline.gif`**（149 帧、**39.6 秒**，同屏展示 `BC30 / FiLM / AB / ABC` 在 `4502 / 4501 / 4516 / 4568` 的闭环对比，由 `branches/b6_georel_unified/render_demo_abc.py` 生成）；基线存档视频保留在 `videos/demo_all.gif`（49 秒） |
| 8 | **团队贡献说明与生成式 AI 使用披露** | ✅ | 完整写入书面报告 `Appendix A`（`AIAA4220_Project3_Report_EN.{docx,pdf}` 第 7 页，含 3 成员分工核验表、§7 GenAI 披露与复现溯源），并同步于 `docs/AI_USAGE.md` 与下方 §3（Yuming Zhang、Enzheng Zhu、Fanxi Jin） |

---

## 2. 书面报告与汇报幻灯片结构对齐（主修改：单帧 ABC 注意力融合）

与课程报告模板（正文 ≤ 6 页 + Appendix A ≤ 1 页，最终英文 PDF 精确 **7 页**）及 `docs/ATTENTION_STORY.md`（`presentation/` 已同步为最终定稿 **18 页**合并版 PPT：11 页核心正片 + 1 页分隔 + 6 页技术备份 `B1–B6`，适配 8 分钟陈述 + 2 分钟 Q&A）严格对齐：

1. **任务与工作假设**：`BabyAI-GoToLocalS6N3-v0` 部分可观测语言导航模仿学习；提出早期单帧空间-关系融合（`ABC`）改善未见 `S6N3` 闭环成功率的组织性工作假设（如实声明不虚构事先注册）。
2. **基线复现与双基线协议**：复现冻结 `BCNet`（原 `patience=5` 为 `0.747 ± 0.093`）、展示 sanity checks（`always_forward = 0.060`、`uniform_random = 0.543`），披露关闭早停偏离以建立公平受控基线 **`BC30`（S6N3 `0.814 ± 0.045`，S7N4 `0.697 ± 0.056`，S8N6 `0.490 ± 0.019`）**。
3. **唯一主修改（`ABC`）与消融分解**：明确 A（1-head 空间指针 `M`）、B（原始特征拼接 `[H; M] → Conv2`）、C（4-head `13×13` 2D 相对位置偏置自注意力 + 零初始化 `α_rel`），所有参数端到端训练；主比较 `BC30` vs `ABC`，支持对照 `AB (ABC − C)`、`A (Spatial-Softmax)`、`FiLM`。
4. **受控定量结果与次指标（`4090` 规范数值）**：`ABC` S6N3 **`0.976 ± 0.004`**（配对 `+0.161 ± 0.044`, 3/3 正）、return `0.887`、成功中位步数 `3.0`、`val_acc 0.984`（最高）、S7N4 `0.943`（`+24.67 pp`）、S8N6 `0.813`（`+32.33 pp`）；完整 4 点步数对齐缩放（`10/20/50/100%`）显示 `ABC@10% = 0.812` 几近追平 `100% BC30`，`50% = 0.968` 超越 `100% FiLM`。
5. **诚实权衡、失败归因与局限**：`AB` vs `ABC` 直接隔离 C —— A+B 贡献主体增益，C 降低启发式接地失败至 `1.667/300`（最低）但带来 OOD/低数据迁移代价（`4090` 上 `ABC − AB` 为 S6N3 `-0.33 pp`、S7N4 `-0.56 pp`、S8N6 `-4.00 pp`、50% S7N4 `-4.33 pp`）；结合 10 案例核验（含 `BC30 4568 = 1/3`、`ABC 4716 = 2/3`）与 39.6 s 视频总结部分可观测边界，不在 `n=3` 上宣称微小差值显著。

---

## 3. 团队贡献说明表

> 主修改 **ABC 注意力融合（模块 A、B、C）** 由全体三位成员共同讨论、设计与迭代研制，具体执行与交叉核验分工如下：

| 成员姓名 | 主要负责工作 | 可独立解释的完整模块 |
|---|---|---|
| **Yuming Zhang** | 共同设计 ABC（A/B/C）三模块架构；环境锁定、基线复现与数据审计、双基线（`patience=5` vs `BC30`）、`4090` 24 组复现与 4 点数据效率实验、失败归因与 PPT 整合 | 全项目实验协议、基线与 ABC 架构、评估指标、跨机复现与失败分类 |
| **Enzheng Zhu** | 共同设计 ABC（A/B/C）三模块架构；实现 `branches/b6_georel_unified/georel_net.py`、`AB/ABC` 消融协议与方法展示、维护实验严谨性规范（`docs/ATTENTION_STORY.md`） | 全项目实验协议、ABC 数学形式（1-head A + B + 4-head C）、`AB vs ABC` 权衡与诊断边界 |
| **Fanxi Jin** | 共同设计 ABC（A/B/C）三模块架构；基线设置与合理性检验展示、统一 5 模型探针与 10 案例轨迹核验、300-DPI 图表与 39.6 s 对比视频核对、合规文档整合 | 全项目实验协议、样本效率曲线、10 案例失败轨迹归因与合规审计 |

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
