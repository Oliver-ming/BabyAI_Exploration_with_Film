# 10 案例逐 seed 实测分析：绕障成功 + 6 例语言接地/干扰案例 + 3 例覆盖/盲区边界（手册 §2.1 / §3.2）

> **手册要求**：§2.1 要求「至少解释一例成功与一例失败」；§3.2（赛道 2）要求「至少三个**语言接地**失败案例」。
> **模型溯源与口径**：本文件基于 `4090` 存盘可复现权重，在冻结环境 `BabyAI-GoToLocalS6N3-v0` 中对全部 **5 个受控模型**（`BC30`、`ABC: Map + RelBias [s3_map1h_relbias]`、`A: Spatial-Softmax`、`AB: Map-Inject [s2_map1h]`、`FiLM [film_nwd]`）× **3 个初始化种子 `{0, 1, 2}`** 逐局实测全部 **10 个诊断测试种子**（`4501, 4502, 4516, 4560, 4565, 4568, 4570, 4582, 4630, 4716`），完整逐 seed 动作序列、步数与启发式类别均保存于 `reports/b6_georel_extra_probes.json#/diagnostic_cases_all10` 与 `failure_deep_dive`。配套 39.6 秒同屏对比视频见 `videos/demo_abc_mainline.gif`。

---

## 一、全部 10 个诊断案例 5 模型全量实测总表（`4090` 规范权重，3 seeds）

| Seed | 指令 (`mission`) | 诊断角色 / 基线失败机制 | `BC30` | **`ABC` (主方法)** | `A` (`Spatial-SS`) | `AB` (`Map-Inject`) | `FiLM` (替代对照) |
|---|---|---|---|---|---|---|---|
| **`4501`** | `go to the blue key` | 干扰物挡路绕障（典型成功对照） | `1/3` `[8, 36, 36]` | **`3/3` `[8, 8, 8]`** *(m13: `2/3`)* | `1/3` `[36, 10, 36]` | `2/3` `[36, 8, 10]` *(m13: `3/3`)* | `2/3` `[8, 36, 10]` |
| **`4502`** | `go to the purple key` | 拥挤干扰物竞争（FiLM 亦 0/3） | `0/3` `[36, 36, 36]` | **`3/3` `[7, 7, 7]`** | `3/3` `[7, 17, 7]` | `3/3` `[7, 7, 7]` | `0/3` `[36, 36, 36]` |
| **`4516`** | `go to the purple box` | `attribute_confusion`（同色异类） | `0/3` `[36, 36, 36]` | **`3/3` `[8, 8, 8]`** *(m13: `2/3`)* | `3/3` `[8, 8, 8]` | `2/3` `[8, 8, 36]` *(m13: `2/3`)* | `3/3` `[8, 8, 8]` |
| **`4560`** | `go to the green ball` | `distractor_priority`（近距灰球） | `0/3` `[36, 36, 36]` | **`3/3` `[2, 2, 2]`** | `3/3` `[2, 2, 2]` | `3/3` `[2, 2, 2]` | `3/3` `[2, 2, 2]` |
| **`4565`** | `go to the yellow box` | `attribute_confusion`（双同色球挡路） | `1/3` `[36, 36, 7]` | **`3/3` `[4, 4, 4]`** | `3/3` `[4, 4, 4]` | `3/3` `[4, 4, 4]` | `2/3` `[4, 36, 4]` |
| **`4568`** | `go to the green ball` | 背后 7×7 视野盲区（无记忆边界） | **`1/3` `[36, 3, 36]`** | `0/3` `[36, 36, 36]` | `0/3` `[36, 36, 36]` | `0/3` `[36, 36, 36]` | `0/3` `[36, 36, 36]` |
| **`4570`** | `go to the grey ball` | `attribute_confusion`（三异色球） | `1/3` `[36, 36, 5]` | **`3/3` `[7, 5, 5]`** | `3/3` `[5, 5, 5]` | `3/3` `[5, 5, 5]` | `3/3` `[5, 5, 5]` |
| **`4582`** | `go to the blue box` | `attribute_confusion`（蓝/紫近似色） | `0/3` `[36, 36, 36]` | **`3/3` `[4, 4, 4]`** | `3/3` `[4, 4, 4]` | `3/3` `[4, 4, 4]` | `3/3` `[4, 12, 4]` |
| **`4630`** | `go to the grey key` | `approach_then_lost`（中途丢失） | `1/3` `[36, 36, 4]` | **`3/3` `[4, 4, 4]`** | `3/3` `[4, 4, 4]` | `3/3` `[4, 4, 4]` | `3/3` `[4, 4, 4]` |
| **`4716`** | `go to the yellow key` | `orientation_lock`（末端朝向锁死） | `2/3` `[36, 2, 2]` | `2/3` `[2, 2, 36]` | `3/3` `[2, 2, 2]` | `3/3` `[2, 2, 2]` | `3/3` `[2, 2, 2]` |

> **关键严谨性说明**：
> 1. 表中所有 `solved/3` 与步数均直接取自 `4090` 存盘权重实测，**零缺失（无 `—`）**；括号内 `m13` 如实标注历史 `ai-precog-machine13`（`2db3a85`）的 3 个差异项，以便跨机核对。
> 2. **`BC30` 在 `4568` 上为 `1/3`**（`seed 1` 以 3 步 `['right', 'forward', 'right']` 成功），因此**绝不做「单帧模型普遍不可能解 4568」的全称宣称**；`FiLM / A / AB / ABC` 在 `4568` 均为 `0/3`，体现了确定性贪心策略在初始目标完全落于 7×7 视野背后盲区时的原地振荡边界。

---

## 二、重点机制案例逐例剖析

### 1. 绕障与导航信息保留检验：`seed 4501` · `go to the blue key`
- **场景结构**：目标 `blue key` 在 `(3,1)`；干扰物 `yellow box` 正挡在北向走廊 `(3,2)`；`green box` 在 `(4,3)`；智能体初始在 `(3,4)` 朝东 `→(0)`。最优路径需在 `(3,3)` 见 `yellow box` 后左转借道 `x=2` 纵廊北上，8 步到达 `(2,1)` 朝东面向 `(3,1)` 触发终止（`['left', 'forward', 'left', 'forward', 'right', 'forward', 'forward', 'right']`，回报 `0.800`）。
- **5 模型对比与诊断含义**：
  - `BC30` 仅 `seed 0` 成功（`1/3`；`seed 1/2` 陷入 `turn_oscillation`）；
  - 纯乘性门控 **`A (Spatial-Softmax)` 仅 `1/3`**（`seed 0` `forward_stall` 36 步，`seed 2` `turn_oscillation` 36 步，仅 `seed 1` 10 步绕行成功），与乘性权重 `M ⊙ H` 可能衰减非目标挡路障碍特征的假设一致；
  - 保留原始 `H` 拼接的 **`ABC`** 在 `4090` 上 **`3/3`** 全部以精确 8 步最优轨迹通过，`AB` 在 `4090` 上 **`2/3`**（`seed 1/2` 8/10 步成功，`seed 0` 出现 `forward_stall` 36 步；而在历史 `machine13` 上 `AB` 为 `3/3`、`ABC` 为 `2/3`，`ABC seed 2` 在 `(3,3)` 面对 `yellow box` 处陷入 `right/left` 振荡）。
- **谨慎结论**：组件 **B** 在拼接边界保留了原始 `H`，但保留特征并不等于保证下游策略在任意随机种子上永不失效（`AB seed 0` 在 `4090`、`ABC seed 2` 在 `machine13` 均可能触发执行层振荡/停滞）。

### 2. 拥挤干扰物竞争（FiLM 与 BC30 均 0/3 → 注意力融合 3/3）：`seed 4502` · `go to the purple key`
- **现象对比**：`BC30`（`0/3`，2 例 `attribute_confusion` + 1 例 `distractor_priority`）与替代通道调制对照 **`FiLM`（`0/3`，3/3 全部 `attribute_confusion`）** 均在该局超时，而采用 49 格空间 softmax 指针竞争的 **`A`、`AB`、`ABC` 全部 `3/3` 通过**，其中 **`AB` 与 `ABC` 全部 3 个种子均以最优 7 步轨迹** `['left', 'left', 'forward', 'forward', 'forward', 'right', 'forward']`（回报 `0.825`）直接命中目标。
- **机制解读（作为诊断假说）**：`FiLM` 对全部 49 个网格广播同一组通道仿射参数 `(1+Δγ, Δβ)`，缺少显式跨网格空间归一化竞争；而 `A / AB / ABC` 的 1-head 空间指针 `M = 49 · softmax_49(...)` 通过单峰值空间竞争聚焦目标位置，显著缓解该类多干扰物混淆（同时仍应承认 `FiLM` 在全局 `S6N3 = 0.959` 上是强替代对照）。

### 3. 核心语言接地案例（满足并超出手册 §3.2「至少 3 例」要求）
- **`seed 4516`（`go to the purple box`，同色异类干扰物 `purple key`）**：
  - `BC30` 全部 `0/3` 陷入 `attribute_confusion`；`FiLM`、`A` 与 `4090` **`ABC`** 全部 **`3/3`** 以 8 步最优路径 `['right', 'forward', 'forward', 'right', 'forward', 'forward', 'forward', 'right']` 成功。
  - **诚实记录残余失误**：`4090` 上 **`AB` 为 `2/3`**（`seed 2` 在 `(4,3)` 紧邻干扰物 `purple key (3,3)` 处进入 `right/left` 2-状态交替振荡，被启发式分类器归为 `distractor_priority`）；历史 `machine13` 上 `AB seed 2` 与 `ABC seed 0` 同样在该位置触发相同的 2-状态振荡（完整步迹见 `b6_georel_extra_probes.json#/failure_deep_dive`）。
- **`seed 4560`（`go to the green ball`，近距干扰物灰球诱偏）**：`BC30` `0/3` 全部被近距干扰物带偏（`distractor_priority`）；`FiLM / A / AB / ABC` 全部 **`3/3` 仅 2 步** `['right', 'forward']`（回报 `0.950`）直接命中。
- **`seed 4565`（`go to the yellow box`，双同色球挡路）**：`BC30` 仅 `1/3`（`seed 0/1` `attribute_confusion`），`FiLM` `2/3`（`seed 1` 超时）；`A / AB / ABC` 全部 **`3/3` 4 步** `['right', 'forward', 'forward', 'left']`（回报 `0.900`）精准绕开同色黄球直取目标。
- **`seed 4570`（`go to the grey ball`，三异色球颜色区分）**：`BC30` 仅 `1/3`（`seed 0/1` `attribute_confusion`）；`FiLM / A / AB / ABC` 全部 **`3/3`** 在 5–7 步内解决。
- **`seed 4582`（`go to the blue box`，蓝/紫近似色区分）**：`BC30` `0/3`（1 例 `attribute_confusion` + 2 例 `distractor_priority`）；`FiLM / A / AB / ABC` 全部 **`3/3`** 解决（`A / AB / ABC` 3/3 均为 4 步 `['right', 'forward', 'right', 'forward']`，回报 `0.900`；`FiLM` 为 `[4, 12, 4]` 步）。

### 4. 执行覆盖与单帧部分可观测边界（诚实呈现主方法 `ABC` 的真实失败！）
- **`seed 4630`（`go to the grey key`，基线 `approach_then_lost`）**：`BC30` `1/3`；`FiLM / A / AB / ABC` 全部 **`3/3` 4 步** `['left', 'left', 'forward', 'left']` 解决。
- **`seed 4716`（`go to the yellow key`，`ABC` 自身引入的 1 例覆盖振荡失败）**：
  - `BC30` 为 `2/3`（`seed 0` `orientation_lock`），`FiLM / A / AB` 均为 `3/3`（2 步 `['forward', 'right']`）；
  - **`ABC` 在 `4090` 上为 `2/3`**（`seed 0/1` 2 步成功，但 **`seed 2` 陷入 `['left', 'right', 'left', 'right', ...]` 36 步 `turn_oscillation`**）。这与全测试集统计一致：`ABC` 虽然把启发式接地失败降到全 5 模型最低（`1.667/300`），但仍保留 `5.667/300` 的覆盖/循环类失败（略高于 `AB` 的 `4.333/300`）。
- **`seed 4568`（`go to the green ball`，初始目标落于背后 7×7 视野盲区）**：
  - 起点 `(3,2)` 朝西 `←(2)`，目标 `(4,1)` 在身后的视野盲区之外。`FiLM / A / AB / ABC` 全部 **`0/3`** 在 `(3,2)` 朝向 `←(2)` 与 `↓(1)` 之间陷入确定性二周期极限环 `['left', 'right', 'left', 'right', ...]`。
  - **关键事实纠偏**：**`BC30` 为 `1/3`** —— `BC30 seed 1` 在初始盲区观测下恰好向右转（`['right', 'forward', 'right']`），3 步扫入目标并终止成功！因此 `4568` 说明的是**无记忆确定性反应策略在盲区扫描上容易形成极限环的脆弱性**，而非「单帧策略数学上绝对不可能解决」。历史正交实验（`b3_dagger`）也表明交互式状态覆盖纠偏（如 `FiLM + DAgger`，4 步成功）能系统性打破此类振荡。

---

## 三、只读复现与逐例核验命令

```bash
source env_embodied/bin/activate
export OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy

# 1. 直接查看 4090 存盘的 10 案例全 5 模型完整记录（含历史 machine13 深度对比）
python -c "
import json
d = json.load(open('reports/b6_georel_extra_probes.json'))
for s in ['4501','4502','4516','4560','4565','4568','4570','4582','4630','4716']:
    row = [f'{m}:{d[\"diagnostic_cases_all10\"][\"by_model\"][m][s][\"solved\"]}/3' for m in ('bc30','s3_map1h_relbias','spatial_softmax_attn','s2_map1h','film_nwd')]
    print(s, d['diagnostic_cases_all10']['worlds'][s]['mission'], '|', ' '.join(row))
"

# 2. 重新运行全部 10 案例与 5 模型探针核验脚本（~8 秒）
python branches/b6_georel_unified/eval_scaling_and_probes.py --workers 4
```
