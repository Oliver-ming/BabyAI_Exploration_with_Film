# 环境、硬件与双服务器运行溯源记录（手册 §2.1 要求）

> 手册 §2.1 要求：「冻结软件版本，并记录所用硬件、配置与代码 commit」。
> 本文件完整记录规范主服务器 **`4090`（`hkust-ESC8000A-E11`）** 与历史探索节点 **`ai-precog-machine13`** 的硬件与软件差异、单线程 CPU 确定性运行配置、全项目各阶段（含 `b6_georel_unified` 24 组运行与 `b2_attn`）实测墙钟耗时，以及逐运行 `git_commit` 与数据集哈希溯源；完整 36 个锁定包版本见 `requirements-lock.txt`。

---

## 1. 服务器硬件与双节点溯源

### 1.1 规范主服务器：`4090`（`hkust-ESC8000A-E11`）—— 全部规范评估与 24 组 `AB/ABC` 重跑节点

| 项目 | 实测规格 |
|---|---|
| 主机 / 架构 | `hkust-ESC8000A-E11`（`x86_64`） |
| CPU | 双路 AMD EPYC 7453 28-Core Processor（2 Sockets × 28 Cores × 2 Threads = **112 逻辑核**，最高 3.49 GHz） |
| 内存 | 503 GiB DDR4（训练/评估期间可用 > 400 GiB） |
| GPU | NVIDIA GeForce RTX 4090 × 8（每卡 24 GiB，驱动 `575.57.08` —— **全程未使用**） |
| 存储 | NVMe SSD `/dev/nvme1n1p1`（3.6 TB） |
| 操作系统 / 内核 | Ubuntu 20.04.6 LTS，Linux `5.15.0-139-generic`（`glibc 2.31`） |

**重要说明：全项目所有训练与闭环评估均在纯 CPU 单线程上完成，GPU 全程未使用。**

```python
torch.cuda.is_available()  # False —— 锁定虚拟环境 env_embodied/ 使用纯 CPU wheel (torch==2.15.0+cpu)
```

理由：GoToLocal 训练数据展开仅 `16,534` 个转移样本（模型参数 `223k–231k`），纯 CPU 单线程（`OMP_NUM_THREADS=1`）每 30 epoch 仅需 ~1–3 分钟，且彻底消除 GPU 非确定性原子归约与 OpenMP 线程竞争，实现同节点同 seed 逐字节复现。

### 1.2 历史探索节点：`ai-precog-machine13`（`zez-attention-method` @ `2db3a85` 原始记录）

队友 `zez` 在开发 `zez-attention-method` 分支（`2db3a85`）时，在 `ai-precog-machine13`（Python `3.12.3`、CPU 单线程、因工作区无 `.git` 元数据记录为 `git_commit="unknown"`）上完成了 12 组 `AB/ABC`（`20% / 100%`）探索运行。合并入 `main` 后，我们在规范主服务器 `4090` 上重新运行了全部 **24 组** `AB/ABC` 训练与评估（`10% / 20% / 50% / 100%` × 3 seeds），确保：
1. **数据集逐字节一致**：两台服务器使用的 `data/expert_5000.pkl` 的 SHA256 完全一致（`a57bdcd107d17e7028a319f9b15cb991de1b0c0cfe67010097ce126e411deb25`）。
2. **与冻结对照同机可比**：`4090` 存盘的 `runs/b6_georel_*` 权重与冻结 `BC30 / A / FiLM` 运行于**完全相同的硬件（EPYC 7453）和软件栈（Python `3.12.14`, Torch `2.15.0+cpu`）**，且带有干净的 `git_commit=2db3a851...`。
3. **跨机差异完全透明**：两节点完整逐项对比归档于 `reports/b6_georel_extra_probes.json#/reproduction_4090_vs_machine13` 与 `reports/b6_georel_summary.md` §2.3（`ABC S6N3`: `4090 0.976` vs `machine13 0.974`, `+0.11 pp`；`S7N4`: `0.943` vs `0.944`, `-0.11 pp`；`S8N6`: `0.813` vs `0.814`, `-0.11 pp`；两节点均一致复现 `AB > ABC` 于 OOD `S7N4/S8N6` 且 `ABC` 拥有最低接地错误与最高 `val_acc`）。历史 `git_commit="unknown"` 记录如实披露、绝不篡改。

---

## 2. 冻结软件栈（`4090` `env_embodied/`）

| 组件 | 锁定版本 | 作用说明 |
|---|---|---|
| Python | `3.12.14` | 由 `uv` 管理的独立解释器（历史 `machine13` 为 `3.12.3`） |
| `uv` | `0.12.17` | 环境与依赖锁定工具 |
| 虚拟环境目录 | `env_embodied/` | 冻结虚拟环境（实验归档后禁止额外 `pip install`） |
| `torch` | **`2.15.0+cpu`** | 模型训练与推理（纯 CPU wheel） |
| `minigrid` | **`3.2.0`** | 决定 `BabyAI-GoToLocalS6N3-v0` / `S7N4-v0` / `S8N6-v0` 观测编码、终止语义与 `BabyAIBot` |
| `gymnasium` | **`1.4.0`** | 环境 step / reset 接口 |
| `numpy` | **`2.5.4`** | 数组与随机数 |
| `pygame-ce` / `imageio` / `Pillow` | `2.5.8` / `2.38.1` | 离屏轨迹渲染与 GIF 合成 |
| `matplotlib` / `pandas` | `3.11.2` / `3.1.1` | 汇总统计与 300-DPI 科学作图 / SVG 导出 |

完整 36 个包的精确锁定版本见根目录 `requirements-lock.txt`（`uv pip freeze` 原始导出）。

---

## 3. 确定性运行配置（复现关键）

| 配置项 | 设定值 | 为什么必须固定 |
|---|---|---|
| `torch.set_num_threads(1)` | **单线程 (`1`)** | 消除多线程浮点并行归约非确定性；同节点同 seed 重复训练产出的 `best_model.pt` 逐字节一致 |
| `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` | **`1`** | 避免 112 核服务器上多进程并发训练（`MAX_JOBS=4`）发生自旋锁竞争 |
| `SDL_VIDEODRIVER=dummy`、`SDL_AUDIODRIVER=dummy` | **必须导出** | 无显示器服务器离屏初始化 `minigrid` / `pygame` 必需 |
| 全链路随机种子固定 | `seed ∈ {0, 1, 2}` | `src/common.py:set_all_seeds` 同步固定 `random`、`numpy`、`torch` 与 `DataLoader(generator=g)` |
| 环境 seed 划分与防泄漏断言 | `src/common.py` | 每次训练入口自动执行 `assert_no_leak()`，硬断言训练集与验证集不含任何 `4500:4800` 或 `10000:10300` 测试种子 |

---

## 4. 墙钟耗时实测（`4090` CPU 单线程，全部取自 `runs/*/config.json` 与评估 JSON）

| 任务阶段 / 模型组 | 实测耗时（CPU 单线程） | 数据来源 |
|---|---|---|
| 生成 5,000 条 `BabyAIBot` 专家轨迹（`data/expert_5000.pkl`） | **8.8 秒** | `src/gen_expert.py` |
| 原冻结基线 `baseline_seed{0,1,2}`（`patience=5`，实跑 30 / 13 / 14 ep） | **57.2s / 26.3s / 26.8s** | `runs/baseline_seed*/config.json` |
| 受控基线 `BC30`（`b3_bc30_seed{0,1,2}`，30 ep，223,071 参数） | **62.2s / 62.6s / 58.0s**（均值 `61.0s`） | `runs/b3_bc30_seed*/config.json` |
| 替代对照 `FiLM`（`b2_film_nwd_seed{0,1,2}`，30 ep，225,183 参数） | **67.7s / 62.3s / 68.0s**（均值 `66.0s`） | `runs/b2_film_nwd_seed*/config.json` |
| 乘性消融 `A: Spatial-Softmax`（`b2_attn_spatial_softmax_attn_seed*`，225,183 参数） | **70.9s / 65.7s / 71.8s**（均值 `69.5s`） | `runs/b2_attn_spatial_softmax_attn_seed*/config.json` |
| 留一消融 **`AB: Map-Inject`**（`b6_georel_s2_map1h_seed*`，100% 30 ep，225,471 参数） | **87.8s / 89.9s / 88.0s**（均值 **`88.6s`**） | `runs/b6_georel_s2_map1h_seed*/config.json` |
| `AB` 步数对齐低数据（`f010 / f020 / f050`，各 3 seeds） | 均值 **`92.2s / 93.3s / 91.5s`** | `runs/b6_georel_s2_map1h_f*/config.json` |
| **★ 主修改 `ABC: Map + RelBias`**（`b6_georel_s3_map1h_relbias_seed*`，100% 30 ep，230,436 参数） | **170.6s / 165.6s / 167.7s**（均值 **`168.0s`**） | `runs/b6_georel_s3_map1h_relbias_seed*/config.json` |
| `ABC` 步数对齐低数据（`f010 / f020 / f050`，各 3 seeds） | 均值 **`173.4s / 172.6s / 173.7s`** | `runs/b6_georel_s3_map1h_relbias_f*/config.json` |
| 主线评估脚本 `eval_georel.py --workers 4`（12 组核心闭环+探针） | **14.8 秒** | `reports/b6_georel_results.json` |
| 4 点缩放与 5 模型扩展探针 `eval_scaling_and_probes.py --workers 4` | **8.0 秒** | `reports/b6_georel_extra_probes.json` |
| 汇总报告与 4 组 300-DPI 图表/SVG 生成 `make_summary.py` | **~3 秒** | 无需仿真器，逐字节确定性 |
| 全量 24 组主线训练 + 评估（`bash branches/b6_georel_unified/run_attention_all.sh`，`MAX_JOBS=4`） | **~13–15 分钟** | 4 进程并发单线程 |

---

## 5. 代码 `git_commit` 完整溯源链

| 运行目录组 | 记录的 `git_commit` | 阶段与语义等价性说明 |
|---|---|---|
| `runs/baseline_seed{0,1,2}`、`runs/ablation_*` | `018a695f04d0a92d50b72d3ba1073783dc4e2652` | 原早停基线与基线视频冻结时点 |
| `runs/b2_film*`、`runs/b3_bc30_seed*`、`runs/b3_dagger_seed*`、`runs/b5_defrac*` | `6d91f9c165f2ef8c9986d3cd6a36a2c4df9b7a01` | 受控 `BC30`、替代对照 `FiLM`（`v1.0-film-archive`）完成时点 |
| `runs/b2_attn_spatial_softmax_attn_*`、`runs/b1_*`、`runs/b3_v2_*`、`runs/b4_*`、`runs/b5_{bc,film,gru}_*` | `84dfe11897d4f7bdbd8e05427d86e60ee07add86` | 乘性消融 `A (Spatial-Softmax)` 及 B1/B3-v2/B4/B5 辅助支线完成时点 |
| `runs/b2_attn_v2_*` | `30bcb35d...` | Attention v2 探索分支（已封存于 `v2.0-attn-v2-archive` @ `2e143d6`） |
| **`runs/b6_georel_{s2_map1h,s3_map1h_relbias}{,_f010,_f020,_f050}_seed{0,1,2}`（全部 24 组）** | **`2db3a8512fe5fb584348c44ae2dd9e3176df6bf9`** | `4090` 规范重跑与 `10%/50%` 缩放补全时点（基于 `zez-attention-method` 合并基线，后由 `0484779` 固化结果 JSON 与脚本） |

**冻结核心区一致性验证**：从 `018a695f` 至当前 `main`，`src/` 下唯一改动为 `src/common.py` 与 `src/train_bc.py` 的只读防泄漏断言 `assert_no_leak()`（零随机数消耗、零模型/评估逻辑变更），因此跨全部 5 个模型与全部历史对照的训练数据与闭环评估语义 **100% 严格一致**。
