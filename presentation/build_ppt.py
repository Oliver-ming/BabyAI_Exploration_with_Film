"""Build AIAA4220 Project 3 presentation ON the official template
(ABC Attention Fusion Edition: 14 Spacious Core Slides = 480 s + 1 Divider + 10 Backup Slides B1-B10).

Primary comparison : BC30 (223,071p) vs ABC (s3_map1h_relbias, 230,436p)
Supporting controls: AB (s2_map1h, ABC - C ablation, 225,471p), A (spatial_softmax_attn, 225,183p), FiLM (film_nwd, 225,183p)

Output: AIAA4220_Project3_Presentation_ABC.pptx (synced to AIAA4220_Project3_Presentation.pptx)
"""
import copy
import json
import shutil
from pathlib import Path
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
A = ROOT / "assets"
J = ROOT / "src/remote/json" if (ROOT / "src/remote/json").exists() else ROOT.parent / "reports"
TEMPLATE = ROOT / "src/AIAA4220_Project3_Presentation_Template.pptx"
OUT_ABC = ROOT / "AIAA4220_Project3_Presentation_ABC.pptx"
OUT = ROOT / "AIAA4220_Project3_Presentation.pptx"

# Palette (clean academic theme matching plots & SVGs)
NAVY = RGBColor(0x11, 0x2B, 0x5C)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
DARK = RGBColor(0x1E, 0x29, 0x3B)
GREY = RGBColor(0x55, 0x5F, 0x6B)
SLATE = RGBColor(0x47, 0x55, 0x69)
LIGHT = RGBColor(0xF3, 0xF5, 0xF9)
ORANGE = RGBColor(0xC8, 0x5A, 0x0A)
RED = RGBColor(0xB9, 0x1C, 0x1C)
PURPLE = RGBColor(0x6D, 0x28, 0xD9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALEB = RGBColor(0xE8, 0xF0, 0xFE)
PALET = RGBColor(0xE6, 0xF4, 0xF1)
PALEO = RGBColor(0xFE, 0xF3, 0xC7)
PALER = RGBColor(0xFD, 0xEC, 0xEA)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
FONT = "Arial"


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# Load canonical JSON sources (zero hardcoded experimental numbers)
num_abc = load_json(A / "numbers_abc.json")
cases_abc = load_json(A / "cases_abc.json")
b6_res = load_json(J / "b6_georel_results.json")
b6_sc = load_json(J / "b6_georel_scaling.json")
b6_ep = load_json(J / "b6_georel_extra_probes.json")
base_eval = load_json(J / "baseline_eval.json")
ev2 = load_json(J / "b2_attn_v2_eval.json")
fl2 = load_json(J / "b2_attn_v2_failures.json")

M100 = num_abc["models_100pct"]
SC = num_abc["scaling"]
P1 = num_abc["probe1"]
FAIL = num_abc["failures"]
ANCH = num_abc["baseline_anchor"]
REPR = b6_ep["reproduction_4090_vs_machine13"]["models"]

# Paired delta ABC vs BC30 computed directly from canonical 3-seed S6N3 arrays
bc_s6_vals = np.array(b6_res["eval"]["bc30"]["S6N3"]["closed_loop_success"]["values"], dtype=float)
abc_s6_vals = np.array(b6_res["eval"]["s3_map1h_relbias"]["S6N3"]["closed_loop_success"]["values"], dtype=float)
paired_abc_bc = abc_s6_vals - bc_s6_vals
paired_mean = float(np.mean(paired_abc_bc))
paired_sd = float(np.std(paired_abc_bc, ddof=0))
paired_pos = int(np.sum(paired_abc_bc > 0))

# Build on official template
prs = Presentation(TEMPLATE)
SW, SH = prs.slide_width, prs.slide_height
tpl_slides = list(prs.slides)
TPL_CONTENT = tpl_slides[2]
LAYOUT = TPL_CONTENT.slide_layout
SECTION_LAYOUT = [l for l in prs.slide_layouts if l.name == "SECTION_HEADER"][0]


def _strip_placeholders(slide):
    for sh in list(slide.placeholders):
        sh._element.getparent().remove(sh._element)


def new_slide(title, title_size=21.5):
    s = prs.slides.add_slide(LAYOUT)
    _strip_placeholders(s)
    for sh in TPL_CONTENT.shapes:
        if sh.is_placeholder and sh.placeholder_format.idx == 1:
            continue
        s.shapes._spTree.append(copy.deepcopy(sh._element))
    t = s.shapes.title
    bp = t.text_frame._txBody.find(qn("a:bodyPr"))
    for c in list(bp):
        bp.remove(c)
    t.text_frame.text = title
    r = t.text_frame.paragraphs[0].runs[0]
    r.font.size = Pt(title_size)
    r.font.color.rgb = NAVY
    r.font.bold = True
    r.font.name = FONT
    return s


def tb(slide, x, y, w, h, paras, size=14.5, color=DARK, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, spacing=5, font=FONT, ml=0.05, mr=0.05, mt=0.03, mb=0.03):
    box_ = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box_.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(ml)
    tf.margin_right = Inches(mr)
    tf.margin_top = Inches(mt)
    tf.margin_bottom = Inches(mb)
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(spacing)
        runs = [(p, {})] if isinstance(p, str) else p
        for text, st in runs:
            r = para.add_run()
            r.text = text
            f = r.font
            f.name = font
            f.size = Pt(st.get("size", size))
            f.bold = st.get("bold", False)
            f.italic = st.get("italic", False)
            f.color.rgb = st.get("color", color)
    return box_


def card(slide, x, y, w, h, fill=LIGHT, line=BORDER, lw=0.9):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line
    sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    return sh


def pic(slide, path, x, y, w=None, h=None):
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def table(slide, rows, x, y, w, col_w, size=11.5, header_fill=NAVY, row_h=0.30,
          bold_first_col=True, hl_rows=(), hl_fill=PALET, align_right_cols=()):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    t = gt.table
    tblPr = gt._element.graphic.graphicData.tbl.tblPr
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i in range(nr):
        t.rows[i].height = Inches(row_h)
        for j in range(nc):
            cell = t.cell(i, j)
            cell.text = ""
            cell.margin_left = cell.margin_right = Inches(0.04)
            cell.margin_top = cell.margin_bottom = Inches(0.015)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            lines = str(rows[i][j]).split("\n")
            for li, ln in enumerate(lines):
                p = cell.text_frame.paragraphs[0] if li == 0 else cell.text_frame.add_paragraph()
                if j in align_right_cols and i > 0:
                    p.alignment = PP_ALIGN.RIGHT
                elif j in align_right_cols and i == 0:
                    p.alignment = PP_ALIGN.RIGHT
                r = p.add_run()
                r.text = ln
                r.font.name = FONT
                r.font.size = Pt(size)
                if i == 0:
                    r.font.bold = True
                    r.font.color.rgb = WHITE
                else:
                    r.font.color.rgb = DARK
                    r.font.bold = (j == 0 and bold_first_col) or (i in hl_rows)
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = hl_fill if i in hl_rows else (WHITE if i % 2 else LIGHT)
    return gt


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


def footer(slide, text, y=5.10, w=8.85, size=9.6):
    tb(slide, 0.35, y, w, 0.28, [[(text, {"color": GREY, "size": size})]], mt=0.01, mb=0.01)


def fmt_msd(d, nd=3):
    return f"{d['mean']:.{nd}f} ± {d['sd']:.{nd}f}"


def fmt_msd_compact(d, nd=3):
    return f"{d['mean']:.{nd}f}±{d['sd']:.{nd}f}"


# ==============================================================================
# SPEAKER A · SLIDES 1–5 (0:00–2:30 = 150 s): Task, Baseline & Controlled Protocol
# ==============================================================================

# ------------------------------------------------------------------ SLIDE 1 (15 s, A)
s1 = tpl_slides[0]
for sh in s1.placeholders:
    idx = sh.placeholder_format.idx
    if idx == 0:
        tf = sh.text_frame
        tf.text = "ABC Attention Fusion: Single-Frame Spatial-Relational Grounding in BabyAI"
        r = tf.paragraphs[0].runs[0]
        r.font.size = Pt(28)
        r.font.bold = True
        r.font.color.rgb = NAVY
        r.font.name = FONT
    elif idx == 1:
        tf = sh.text_frame
        bp = tf._txBody.find(qn("a:bodyPr"))
        for c in list(bp):
            bp.remove(c)
        for p in tf.paragraphs[1:]:
            p._p.getparent().remove(p._p)
        for r_ in list(tf.paragraphs[0].runs):
            r_._r.getparent().remove(r_._r)
        lines = [
            ("Track 2 · Cross-Modal Fusion · 1-Head Spatial Pointer + Feature Concat + 4-Head 2D RelBias", 15.0, GREY, False),
            ("Yuming Zhang     ·     Enzheng Zhu     ·     Fanxi Jin", 19.0, DARK, True),
            ("AIAA 4220 Project 3 · Embodied AI", 16.5, GREY, False),
        ]
        for i, (t_, sz, col, b_) in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            p.space_after = Pt(8)
            r = p.add_run()
            r.text = t_
            r.font.size = Pt(sz)
            r.font.color.rgb = col
            r.font.bold = b_
            r.font.name = FONT
notes(s1, """
【讲者 A｜0:00–0:15｜15 秒】
大家好，我们是赛道 2 BabyAI 小组。今天汇报唯一主修改——单帧 ABC 注意力融合（230,436 参数），通过空间指针、无损拼接与 2D 相对位置偏置突破晚期拼接瓶颈。
""")

# ------------------------------------------------------------------ SLIDE 2 (35 s, A)
s = new_slide("Task, crowded grounding challenge & working hypothesis", title_size=21.5)
pic(s, A / "p_task.png", 0.35, 1.14, h=3.80)
tb(s, 4.65, 1.18, 5.00, 3.78, [
    [("Environment  ", {"bold": True, "color": BLUE}),
     ("6×6 room, N=3 colored objects (key / ball / box); 7×7×3 partial ego-view + 5-token mission + heading → 7 actions within 36 steps", {})],
    [("Crowded trap  ", {"bold": True, "color": ORANGE}),
     ("seed 4502 (left): target purple key flanked by 2 yellow keys — both late-concat BC30 (0/3) & channel FiLM (0/3) fail, while ABC solves 3/3 in 7 steps", {})],
    [("Working hypothesis  ", {"bold": True, "color": TEAL}),
     ("early single-frame spatial-relational fusion (ABC) raises unseen S6N3 closed-loop success over late-concat BC30; target selection & navigation retention are tested diagnostically (organizing exploratory evidence, not pre-registered)", {"bold": True})],
], size=15.0, spacing=10)
footer(s, "Lit cells = agent's 7×7 egocentric view. Env: BabyAI [1], MiniGrid 3.2.0 [8]. Primary metric: unseen S6N3 closed-loop success.")
notes(s, """
【讲者 A｜0:15–0:50｜35 秒】
任务是 BabyAI-GoToLocalS6N3：6×6 房间内有 3 个物体，智能体仅看 7×7×3 局部视野、5 词指令和朝向，需 36 步内抵达并面朝目标。
左图 seed 4502 是典型拥挤陷阱：目标紫钥匙旁紧挨两把黄钥匙，BC30 和 FiLM 均 0/3，ABC 3/3 七步直达。
我们的工作假设是：早期空间-关系融合 ABC 优于晚期拼接 BC30，并诊断检验目标选择与导航保留；该假设用于组织探索证据，不宣称事前注册。
""")

# ------------------------------------------------------------------ SLIDE 3 (30 s, A)
s = new_slide("Prescribed baseline (BCNet) & late-concat bottleneck", title_size=21.5)
pic(s, A / "svg_slide03_bcnet.png", 0.35, 1.14, w=9.30)
tb(s, 0.35, 3.80, 9.30, 1.20, [
    [("Empirical late-concat bottleneck  ", {"bold": True, "color": ORANGE}),
     ("Conv1/Conv2 are mission-blind (Δh2 ≡ 0); after 7×7 Flatten, 1st-layer Linear(1604→128) binds color & type weakly on 4.5k demos → 5.1% color flip, 38.3/300 grounding fails", {})],
    [("Frozen setup  ", {"bold": True, "color": BLUE}),
     ("BabyAIBot 5,000 demos · ObjEmb(11→8)×3 (24 ch) → Conv1(24→32) · 223,071 params · CE loss · Adam 1e-3 · greedy argmax", {})],
], size=13.8, spacing=4)
footer(s, "Vector SVG: assets/svg/svg_slide03_bcnet.svg · BabyAI [1], MiniGrid 3.2.0 [8]. Full setup & disjoint seed split in Backup B1.", y=5.12)
notes(s, """
【讲者 A｜0:50–1:20｜30 秒】
冻结基线 BCNet 共 223,071 参数：7×7×3 观测经 ObjEmb(11→8)×3 与两层卷积展平为 1,568 维，才与 32 维词袋指令晚期拼接。
我们不把失败归因为 MLP 理论表达力不足；实证瓶颈在于 Conv1/Conv2 对指令完全盲视（Δh2 恒为 0），展平后在 4,500 局上绑定脆弱，换色翻转仅 5.1%，接地失败 38.3/300。
""")

# ------------------------------------------------------------------ SLIDE 4 (35 s, A)
s = new_slide("Baseline reproduction, early-stopping audit & sanity checks", title_size=21.5)
pic(s, A / "p_baseline.png", 0.35, 1.12, w=9.30)
tb(s, 0.35, 4.00, 9.30, 1.02, [
    [("Early-stopping audit  ", {"bold": True, "color": BLUE}),
     (f"handbook patience=5 stops seeds 1–2 at ep 13/14 ({ANCH['pat5_s6n3_mean']:.3f} ± {ANCH['pat5_s6n3_sd']:.3f}, S7N4 {ANCH['pat5_s7n4_mean']:.3f}) → full 30-epoch BC30 (max val_acc) yields fairer, stronger {fmt_msd(M100['bc30']['S6N3'])}", {})],
    [("Sanity & scale drop  ", {"bold": True, "color": ORANGE}),
     (f"always_forward holds 56.4% train share yet {ANCH['always_forward']:.3f} success (random {ANCH['uniform_random']:.3f}; div255 {ANCH['div255_s0']:.3f}; no_lang {ANCH['no_language_s0']:.3f}); BC30 drops to {M100['bc30']['S7N4']['mean']:.3f} (S7N4) & {M100['bc30']['S8N6']['mean']:.3f} (S8N6)", {})],
], size=13.7, spacing=3)
footer(s, "3 init seeds × 300 unseen episodes; bars = mean ± pop. SD (ddof=0), ○ □ △ = seeds 0/1/2. Raw: baseline_eval.json, b6_georel_results.json.", y=5.12)
notes(s, """
【讲者 A｜1:20–1:55｜35 秒】
这是 3 种子 × 300 未见局的基线复现与合理性检验。
左图显示默认 patience=5 在第 13、14 轮过早截断种子 1 和 2，仅得 0.747 ± 0.093。保持“最大验证准确率选模”跑满 30 轮得到更公平的 BC30：0.814 ± 0.045。
中右图验证评测可靠：always_forward 占 56.4% 训练动作但闭环仅 0.060；BC30 在 S7N4 跌至 0.697，S8N6 崩至 0.490。
""")

# ------------------------------------------------------------------ SLIDE 5 (35 s, A)
s = new_slide("Controlled protocol, 5-model hierarchy & diagnostic questions", title_size=21.0)
pic(s, A / "svg_slide05_protocol.png", 0.35, 1.10, w=9.25)
tb(s, 0.35, 4.56, 9.30, 0.48, [
    [("Strict single-factor isolation & §5 disclosures  ", {"bold": True, "color": BLUE}),
     ("identical expert_5000.pkl, Adam wd=0 & max val_acc; 3 disclosed deviations: (a) 30 ep no early stop, (b) disjoint [4800:5300], (c) exploratory [4500:4800]", {})],
], size=13.5)
footer(s, "Vector SVG: assets/svg/svg_slide05_protocol.svg · Full hyperparameters, seed provenance & dual-host specs in Backup B1 & B7.")
notes(s, """
【讲者 A｜1:55–2:30｜35 秒】
全部 5 个模型共用逐字节一致的 5,000 条静态数据、Adam wd=0 与验证准确率选模。我们按手册 §5 公开三项偏离：(a) 跑满 30 轮关闭早停；(b) 不相交段 [4800:5300] 凑齐 5,000 局防重复；(c) 测试段 [4500:4800] 已在探索期观测，不宣称独立确认集。
主比较为 BC30 对比 ABC，AB 隔离 C，A 与 FiLM 为融合对照，围绕三项诊断问题展开检验。下面交由 B。
""")


# ==============================================================================
# SPEAKER B · SLIDES 6–10 (2:30–5:35 = 185 s): ABC Architecture, Ablation & Results
# ==============================================================================

# ------------------------------------------------------------------ SLIDE 6 (40 s, B)
s = new_slide("Method I · Complete ABC architecture (230,436 params)", title_size=21.5)
pic(s, A / "svg_slide06_abc_arch.png", 0.35, 1.10, w=9.30)
tb(s, 0.35, 4.53, 9.30, 0.50, [
    [("Unified end-to-end policy  ", {"bold": True, "color": TEAL}),
     ("all 230,436 weights trained jointly (no frozen trunk): 1-head pointer A (+2,112p) + lossless concat B (+288p) + 4-head 2D RelBias C (+4,965p); cutting C yields exact AB (225,471p)", {})],
], size=13.5)
footer(s, "Vector SVG: assets/svg/svg_slide06_abc_arch.svg · Code: branches/b6_georel_unified/georel_net.py · learned |α_rel| = 0.17–0.24.")
notes(s, """
【讲者 B｜2:30–3:10｜40 秒】
谢谢。这一页展示唯一完整主方法——单帧 ABC（s3_map1h_relbias，230,436 参数，比 BC30 仅多 7,365 参数），全部权重端到端联合训练，无冻结主干。
视觉分支保持 ObjEmb(11→8)×3 到 Conv1(24→32) 输出特征 H，我们在 Conv1 与展平之间串联三步：
A 为 1-head 空间指针，计算 49 格归一热图 M；B 无损拼接原始 H 与 M 送入 Conv2(33→32)；C 接一层 4-head、带 13×13 2D 相对偏置的自注意力，零初始化尺度 |α_rel| 学到 0.17–0.24。沿蓝线切掉 C 即得留一消融 AB。
""")

# ------------------------------------------------------------------ SLIDE 7 (40 s, B)
s = new_slide("Method II · Inside components A, B & C (roles & controls)", title_size=21.5)
pic(s, A / "svg_slide07_abc_roles.png", 0.35, 1.12, w=9.30)
tb(s, 0.35, 4.46, 9.30, 0.56, [
    [("Design roles & strict boundaries  ", {"bold": True, "color": BLUE}),
     ("A (1-head competition) contrasts broadcast FiLM; B ([H; M]) avoids M⊙H dimming; C shares 13×13 offsets inside 7×7 FOV — NOT strict whole-policy equivariance", {})],
], size=13.5)
footer(s, "Vector SVG: assets/svg/svg_slide07_abc_roles.svg · Literature: Perez et al. [2], Xu et al. [4], Zambaldi et al. [5], Shaw et al. [6].", y=5.12)
notes(s, """
【讲者 B｜3:10–3:50｜40 秒】
拆解三组件的设计职责与严谨边界：
A（1-head 指针）契合单目标任务，用 49 格 softmax 显式竞争压制干扰物，区别于全图广播同一组仿射参数的 FiLM 对照；
B（无损拼接）避免了纯乘性 A（M ⊙ H）压暗挡路障碍物的问题，在拼接点完整保留 H，并用 4501 绕障实测检验（但不保证下游零失误）；
C（4-head 2D RelBias）实现目标与障碍的网格间交互，但 13×13 偏移偏置仅在有限 7×7 视野内共享且后接 Flatten，因此不宣称整条策略严格平移等变。
""")

# ------------------------------------------------------------------ SLIDE 8 (35 s, B)
s = new_slide("Results I · Primary comparison (BC30 vs ABC) & controls", title_size=21.5)
pic(s, A / "p_primary_scale.png", 0.35, 1.12, w=9.30)
tb(s, 0.35, 4.06, 9.30, 0.96, [
    [("Primary (BC30 → ABC)  ", {"bold": True, "color": TEAL}),
     (f"S6N3 {M100['bc30']['S6N3']['mean']:.3f} → {fmt_msd(M100['s3_map1h_relbias']['S6N3'])} (paired +{paired_mean:.3f} ± {paired_sd:.3f}, {paired_pos}/3 pos); return {M100['s3_map1h_relbias']['mean_return']:.3f}, med_len {M100['s3_map1h_relbias']['median_len_success']:.1f}, #1 val_acc {M100['s3_map1h_relbias']['val_acc']['mean']:.3f}; S7N4 {M100['s3_map1h_relbias']['S7N4']['mean']:.3f} (+24.7 pp), S8N6 {M100['s3_map1h_relbias']['S8N6']['mean']:.3f} (+32.3 pp)", {})],
    [("Supporting ablation & controls  ", {"bold": True, "color": BLUE}),
     (f"AB (ABC−C) reaches {M100['s2_map1h']['S6N3']['mean']:.3f} / {M100['s2_map1h']['S7N4']['mean']:.3f} / {M100['s2_map1h']['S8N6']['mean']:.3f}; A reaches {M100['spatial_softmax_attn']['S6N3']['mean']:.3f} / {M100['spatial_softmax_attn']['S7N4']['mean']:.3f} / {M100['spatial_softmax_attn']['S8N6']['mean']:.3f}; strong alternative FiLM hits {M100['film_nwd']['S6N3']['mean']:.3f} / {M100['film_nwd']['S7N4']['mean']:.3f} / {M100['film_nwd']['S8N6']['mean']:.3f}", {})],
], size=13.5, spacing=3)
footer(s, "4090 canonical checkpoints (n=3 seeds × 300 unseen eps, pop. SD ddof=0). Complete 5-model table & ddof=1 conversion in Backup B2.", y=5.12)
notes(s, """
【讲者 B｜3:50–4:25｜35 秒】
看 4090 全量主结果。左侧主比较：ABC 将 S6N3 从 BC30 的 0.814 提至 0.976 ± 0.004（配对 +0.161，3/3 全正），回报升至 0.887，步长缩至 3 步，val_acc 0.984 居五模型第一；零样本 S7N4 达 0.943，S8N6 达 0.813。
右侧支持对照表明：FiLM（0.959 / 0.900 / 0.738）是强替代对照但拥挤 S8N6 退化较快；而 AB 达 0.979 / 0.949 / 0.853，A 达 0.971 / 0.964 / 0.887，说明跃升主要由 A+B 驱动。
""")

# ------------------------------------------------------------------ SLIDE 9 (35 s, B)
s = new_slide("Results II · 4-point step-matched sample efficiency (10%–100%)", title_size=21.0)
pic(s, A / "p_scaling_abc.png", 0.35, 1.12, w=9.30)
tb(s, 0.35, 4.08, 9.30, 0.96, [
    [("Strong S6N3 sample efficiency  ", {"bold": True, "color": TEAL}),
     (f"ABC@10% (450 eps) hits {SC['s3_map1h_relbias']['f010']['S6N3']['mean']:.3f} ≈ 100% BC30 ({M100['bc30']['S6N3']['mean']:.3f}); at 50% (2,250 eps), AB ({SC['s2_map1h']['f050']['S6N3']['mean']:.3f}) & ABC ({SC['s3_map1h_relbias']['f050']['S6N3']['mean']:.3f}) surpass 100% FiLM ({M100['film_nwd']['S6N3']['mean']:.3f})", {})],
    [("Candid low-data OOD tradeoff  ", {"bold": True, "color": ORANGE}),
     (f"on zero-shot S7N4 at 10% / 20% / 50%, AB ({SC['s2_map1h']['f010']['S7N4']['mean']:.3f} / {SC['s2_map1h']['f020']['S7N4']['mean']:.3f} / {SC['s2_map1h']['f050']['S7N4']['mean']:.3f}) leads ABC ({SC['s3_map1h_relbias']['f010']['S7N4']['mean']:.3f} / {SC['s3_map1h_relbias']['f020']['S7N4']['mean']:.3f} / {SC['s3_map1h_relbias']['f050']['S7N4']['mean']:.3f}) by 3.0–5.1 pp — C's +4,965p costs OOD generalization", {})],
], size=13.5, spacing=3)
footer(s, "All fractions step-matched to 16,534 transitions/epoch (130 updates/ep) via RandomSampler. Raw: reports/b6_georel_scaling.json.", y=5.12)
notes(s, """
【讲者 B｜4:25–5:00｜35 秒】
这是 5 个模型完整的 4 点步数对齐缩放曲线（每轮严格 16,534 步）。
左图 S6N3：ABC 仅用 10% 数据（450 局）即达 0.812，逼近 100% BC30（0.814）；50% 数据时 AB（0.970）与 ABC（0.968）均超过 100% FiLM（0.959）。
右图零样本 S7N4 如实呈现 C 的代价：10%/20%/50% 低数据下，AB（0.740 / 0.853 / 0.934）领先 ABC（0.710 / 0.802 / 0.891）3.0 到 5.1 个百分点，说明 C 的额外容量在稀缺数据外推时有代价。
""")

# ------------------------------------------------------------------ SLIDE 10 (35 s, B)
s = new_slide("Results III · Answering the 3 diagnostic questions", title_size=21.5)
pic(s, A / "p_diag_abc.png", 0.35, 1.12, w=9.30)
tb(s, 0.35, 4.08, 9.30, 0.96, [
    [("Q1 & Q2 (Language & Navigation)  ", {"bold": True, "color": BLUE}),
     ("Probe 1 color flip rises 5.1% (BC30) → 29.7% (ABC, #1; flip ≠ correctness); lossless splice B raises detour 4501 from A 1/3 → AB 2/3 & ABC 3/3 (4090)", {})],
    [("Q3 (Candid AB vs ABC)  ", {"bold": True, "color": TEAL}),
     ("C delivers #1 val_acc (+0.5 pp) & fewest grounding fails (1.7 vs 2.0/300), at the cost of −0.3 / −0.6 / −4.0 pp on S6/S7/S8 (confirmed on 4090 & m13; n=3, no significance claims)", {})],
], size=13.5, spacing=3)
footer(s, "Sources: b6_georel_{results,extra_probes}.json · Supplementary within-family Probe 2 in B5 (never ranked cross-operator).", y=5.12)
notes(s, """
【讲者 B｜5:00–5:35｜35 秒】
直接回答三项诊断问题：
Q1（左图）：183 态换词探针中，ABC 换色翻转率从 BC30 的 5.1% 升至全场最高 29.7%（注：翻转仅度量响应，非正确性）。
Q2：无损拼接 B 将 4501 绕障从 A 的 1/3 改善到 AB 2/3 与 ABC 3/3。
Q3（右图 ABC − AB）：C 赢得最高 val_acc（+0.5 pp）与最低接地失败（1.7/300），但在 S8N6（−4.0 pp）与低数据 S7N4 付出代价，双机一致；n=3 不做显著性宣称。下面交由 C。
""")


# ==============================================================================
# SPEAKER C · SLIDES 11–14 (5:35–8:00 = 145 s): Demo, Failure Limit, Audit & Conclusions
# ==============================================================================

# ------------------------------------------------------------------ SLIDE 11 (35 s, C)
s = new_slide("Closed-loop rollout demo: BC30 vs FiLM vs AB vs ABC", title_size=21.5)
pic(s, A / "demo_abc_mainline.gif", 0.35, 1.24, w=4.95)
tb(s, 0.35, 4.06, 4.95, 0.86, [
    [("Live 39.6 s unseen rollout (149 frames)  ", {"bold": True, "color": NAVY, "size": 12.6}),
     ("side-by-side deterministic greedy eval on [4500:4800]; headers print verified 4090 3-seed solve counts [k/3], including BC30 1/3 on 4568.", {"size": 12.2, "color": SLATE})],
], spacing=2)
pic(s, A / "svg_slide11_demo_cards.png", 5.42, 1.12, w=4.23)
footer(s, "Left: videos/demo_abc_mainline.gif (39.6 s, 149 f); Right: svg_slide11_demo_cards.svg. Complete 10-case audit & m13 notes in Backup B4.")
notes(s, """
【讲者 C｜5:35–6:10｜35 秒】
谢谢。左图播放 39.6 秒未见种子确定性闭环对比，右图列出 4090 三种子通过率：
第一段拥挤 4502（紫钥匙）：BC30 与 FiLM 均 0/3，AB/ABC 3/3 七步命中；
第二段绕障 4501（蓝钥匙）：乘性 A 仅 1/3，4090 上 AB 2/3、ABC 3/3 八步绕行（m13 上 AB 3/3、ABC 2/3）；
第三段同色异类 4516（紫箱）：BC30 0/3，ABC 3/3；
第四段背后盲区 4568（绿球）：FiLM/A/AB/ABC 均 0/3，但如实标出 BC30 为 1/3（seed 1 三步碰巧右转），不做单帧不可能夸大。
""")

# ------------------------------------------------------------------ SLIDE 12 (35 s, C)
s = new_slide("300-episode failure decomposition & single-frame POMDP limit", title_size=21.0)
pic(s, A / "p_failshift_abc.png", 0.35, 1.14, h=2.96)
pic(s, A / "svg_slide12_pomdp.png", 4.72, 1.14, w=4.93)
tb(s, 0.35, 4.18, 9.30, 0.84, [
    [("Calibrated failure boundary  ", {"bold": True, "color": TEAL}),
     ("ABC cuts heuristic grounding errors by 95.7% vs BC30 (38.3 → 1.7/300, fewest of all 5 models), leaving ~5.7/300 coverage loops: behind-agent 4568 (FiLM/A/AB/ABC 0/3, BC30 1/3) & rare in-view oscillation (4716 s2)", {})],
], size=13.7, spacing=3)
footer(s, "Heuristic taxonomy (src/render_episodes.py:classify_failure), not proof of exclusive internal cause. Raw: b6_georel_{results,extra_probes}.json.")
notes(s, """
【讲者 C｜6:10–6:45｜35 秒】
看 300 局未见测试的启发式失败拆解（左图）：总失败从 BC30 的 55.7 降至 ABC 的 7.3 与 AB 的 6.3；其中 ABC 将接地失败从 38.3 锐减 95.7% 至全五模型最低 1.7/300！
残余约 5.7/300 主要是覆盖循环（右图）：一是视野内确定性打平振荡（如 ABC 在 4716 seed 2 左右摆头）；二是 4568 背后 7×7 视野盲区，目标像素为零易锁死无记忆贪心策略，需时序记忆（如 ConvGRU）解决。
""")

# ------------------------------------------------------------------ SLIDE 13 (35 s, C)
s = new_slide("Per-mission generalization & cross-host verification", title_size=21.5)
pic(s, A / "p_mission_abc.png", 0.35, 1.16, w=5.10)
tb(s, 0.35, 4.38, 5.10, 0.62, [
    [("Mission gains (n=900)  ", {"bold": True, "color": BLUE, "size": 11.8}),
     ("'the' (804): 0.797 → 0.973 / 0.976; 'a' (96): 0.958 → 1.000; weakest 'green': 0.793 → 0.948 / 0.956 (ABC/AB).", {"size": 11.6})],
], spacing=2)

tb(s, 5.55, 1.12, 4.10, 0.32, [
    [("Cross-Host Audit: 4090 vs machine13", {"bold": True, "color": NAVY, "size": 12.8})],
], spacing=0)

r_abc = REPR["s3_map1h_relbias"]
r_ab = REPR["s2_map1h"]
ch_rows = [
    ["Model · Metric", "4090", "m13", "Δ (pp)"],
    ["ABC · S6N3 (100%)", f"{r_abc['full_100']['S6N3']['4090_hkust_rerun']['mean']:.3f}",
     f"{r_abc['full_100']['S6N3']['ai_precog_machine13_2db3a85']['mean']:.3f}",
     f"{r_abc['full_100']['S6N3']['delta_pp']:+.2f}"],
    ["ABC · S7N4 (100%)", f"{r_abc['full_100']['S7N4']['4090_hkust_rerun']['mean']:.3f}",
     f"{r_abc['full_100']['S7N4']['ai_precog_machine13_2db3a85']['mean']:.3f}",
     f"{r_abc['full_100']['S7N4']['delta_pp']:+.2f}"],
    ["ABC · S8N6 (100%)", f"{r_abc['full_100']['S8N6']['4090_hkust_rerun']['mean']:.3f}",
     f"{r_abc['full_100']['S8N6']['ai_precog_machine13_2db3a85']['mean']:.3f}",
     f"{r_abc['full_100']['S8N6']['delta_pp']:+.2f}"],
    ["ABC · 20% S6N3", f"{r_abc['f020']['S6N3']['4090_hkust_rerun']['mean']:.3f}",
     f"{r_abc['f020']['S6N3']['ai_precog_machine13_2db3a85']['mean']:.3f}",
     f"{r_abc['f020']['S6N3']['delta_pp']:+.2f}"],
    ["ABC · Repr Fails", f"{r_abc['failures_S6N3']['4090_hkust_rerun']['repr_failures']['mean']:.1f}",
     f"{r_abc['failures_S6N3']['ai_precog_machine13_2db3a85']['repr_failures']['mean']:.1f}",
     "0.0"],
    ["AB · S6N3 (100%)", f"{r_ab['full_100']['S6N3']['4090_hkust_rerun']['mean']:.3f}",
     f"{r_ab['full_100']['S6N3']['ai_precog_machine13_2db3a85']['mean']:.3f}",
     f"{r_ab['full_100']['S6N3']['delta_pp']:+.2f}"],
    ["AB · S7N4 (100%)", f"{r_ab['full_100']['S7N4']['4090_hkust_rerun']['mean']:.3f}",
     f"{r_ab['full_100']['S7N4']['ai_precog_machine13_2db3a85']['mean']:.3f}",
     f"{r_ab['full_100']['S7N4']['delta_pp']:+.2f}"],
    ["AB · S8N6 (100%)", f"{r_ab['full_100']['S8N6']['4090_hkust_rerun']['mean']:.3f}",
     f"{r_ab['full_100']['S8N6']['ai_precog_machine13_2db3a85']['mean']:.3f}",
     f"{r_ab['full_100']['S8N6']['delta_pp']:+.2f}"],
    ["AB · Repr Fails", f"{r_ab['failures_S6N3']['4090_hkust_rerun']['repr_failures']['mean']:.1f}",
     f"{r_ab['failures_S6N3']['ai_precog_machine13_2db3a85']['repr_failures']['mean']:.1f}",
     "-0.7"],
]
table(s, ch_rows, 5.55, 1.46, 4.10, [1.52, 0.86, 0.86, 0.86], size=10.2, row_h=0.258,
      hl_rows=(1, 5, 6), hl_fill=PALET, align_right_cols=(1, 2, 3))
tb(s, 5.55, 4.10, 4.10, 0.88, [
    [("Reproducibility verified: ", {"bold": True, "color": TEAL, "size": 11.4}),
     ("byte-identical expert_5000.pkl (SHA256 a57bdcd...) & OMP=1; both hosts replicate AB > ABC on OOD S7N4/S8N6 and ABC lowest grounding fails.", {"size": 11.2, "color": SLATE})],
], spacing=2)
footer(s, "4090 (EPYC Py 3.12.14, commit 2db3a85) vs historical ai-precog-machine13 (Py 3.12.3, git_commit=unknown). Seed-by-seed audit in Backup B7.")
notes(s, """
【讲者 C｜6:45–7:20｜35 秒】
左图展示 900 局指令分解：占比最大的唯一目标 the（804 局）从 BC30 的 0.797 升至 ABC 0.973、AB 0.976；最弱颜色 green 从 0.793 升至 0.948–0.956，且排除不足 20 局的小子组避免过度解读。
右表为跨服务器核验：共用逐字节一致数据与单线程 CPU，4090 重跑与历史 machine13 在 ABC 三尺度上差值仅 ±0.11 pp，两机一致复现“AB 跨尺度更优、ABC 接地错误最低”。
""")

# ------------------------------------------------------------------ SLIDE 14 (40 s, C)
s = new_slide("Conclusions · Hypothesis answer, tradeoffs & next diagnostics", title_size=21.0)
pic(s, A / "svg_slide14_conclusions.png", 0.35, 1.14, w=9.30)
tb(s, 0.35, 4.24, 9.30, 0.64, [
    [("Thank you — happy to take questions!", {"bold": True, "color": NAVY, "size": 24})],
], align=PP_ALIGN.CENTER)
footer(s, "Canonical 4090 weights, raw JSONs, 39.6 s demo GIF & automated audit checks verified on main. Backup slides B1–B10 follow.")
notes(s, """
【讲者 C｜7:20–8:00｜40 秒】
总结三点结论并直接回答假设：
第一，假设成立：ABC 将 S6N3 从 0.814 推至 0.976（+16.1 pp，3/3 正），S7N4 +24.7 pp、S8N6 +32.3 pp，接地失败降 95.7% 至 1.7/300，10% 数据即接近全量基线。
第二，诚实权衡：主体跃升由 A+B 贡献；C 带来最高 val_acc（0.984）与最少接地错误，但在 OOD 与低数据付出代价，故不宣称 C 必不可少；FiLM 仍是强替代对照。
第三，明确边界：严守 3 种子不做显著性夸大并披露测试集可见性，下一步引入 ConvGRU 记忆攻克盲区，并在多目标关系任务上再测 C。谢谢，欢迎提问！
""")


# ==============================================================================
# SLIDE 15: SECTION DIVIDER — BACKUP SLIDES (B1–B10)
# ==============================================================================
s = prs.slides.add_slide(SECTION_LAYOUT)
s.shapes.title.text = "Backup slides (B1–B10)"
r = s.shapes.title.text_frame.paragraphs[0].runs[0]
r.font.color.rgb = NAVY
r.font.bold = True
r.font.name = FONT
for sh in TPL_CONTENT.shapes:
    if sh.is_placeholder and sh.placeholder_format.idx == 12:
        s.shapes._spTree.append(copy.deepcopy(sh._element))
tb(s, 0.5, 3.20, 9.0, 1.50, [
    "B1 config, disjoint split & §5 deviations · B2 complete 5-model master table · B3 30-epoch training & val curves",
    "B4 10-case diagnostic matrix (4090 + m13) · B5 unified Probe 2 feature geometry · B6 param-count & wd=0 controls",
    "B7 dual-host seed-by-seed audit · B8 auxiliary non-fusion branches · B9 archived Attn v2 summary · B10 refs, AI use & team",
], size=13.5, color=GREY, spacing=6)
notes(s, "【备份页，不计入 8 分钟】仅用于 2 分钟 Q&A 深度追问（B1–B10）。")


# ==============================================================================
# BACKUP SLIDES B1–B10 (SLIDES 16–25)
# ==============================================================================

# ------------------------------------------------------------------ B1 (Slide 16)
s = new_slide("B1 · Configuration, disjoint split, §5 deviations & dual-host stack", title_size=20.0)
b1_rows = [
    ["Item", "Exact setting (strictly shared across all 5 controlled models)"],
    ["Environments", "BabyAI-GoToLocalS6N3-v0 (H=36) · zero-shot S7N4 (7×7, N=4, H=49) & S8N6 (8×8, N=6, H=64)"],
    ["Expert data", "BabyAIBot 5,000 eps = 4,500 train (16,534 steps) + 500 val (1,844 steps); SHA256 a57bdcd107d1..."],
    ["Seed split (§5 Dev b)", "train [0:4000] ∪ [4800:5300] (disjoint) · val [4000:4500] · test [4500:4800] · OOD [10000:10300]"],
    ["Training (§5 Dev a)", "Adam lr=1e-3, wd=0, batch=128, full 30 epochs (no patience=5); select strictly by max val_action_acc"],
    ["Test reuse (§5 Dev c)", "S6N3 [4500:4800] seen in earlier exploration → exploratory benchmark (no untouched confirmatory claim)"],
    ["Param budget", "BC30 223,071 · FiLM 225,183 · A 225,183 · AB 225,471 · ABC 230,436 (all weights trained end-to-end)"],
    ["Low-data scaling", "10% (450) / 20% (900) / 50% (2,250) / 100% (4,500) step-matched to 16,534 steps/ep (130 updates/ep)"],
    ["4090 canonical host", "hkust-ESC8000A-E11 · dual EPYC 7453, CPU OMP=1, Py 3.12.14, Torch 2.15.0+cpu, commit 2db3a85"],
    ["Historical host (m13)", "ai-precog-machine13 · CPU OMP=1, Py 3.12.3, Torch 2.15.0+cpu, git_commit=unknown (snapshot 2db3a85)"],
]
table(s, b1_rows, 0.35, 1.14, 9.30, [1.75, 7.55], size=10.4, row_h=0.355)
footer(s, "Zero-leakage enforced via src/common.py:assert_no_leak(). Full 36-package lock in requirements-lock.txt & docs/environment.md.", y=5.12)
notes(s, "【备份 B1｜A 负责回答】共享超参数、不相交种子切分、三项手册 §5 协议偏离以及双服务器（4090 与历史 machine13）软件栈溯源。")

# ------------------------------------------------------------------ B2 (Slide 17)
s = new_slide("B2 · Complete 5-model master table (4090 · n=3 seeds, ddof=0)", title_size=20.0)


def _row_model(label, key):
    m = M100[key]
    sc_m = SC[key]
    fl = FAIL[key]
    p1 = P1[key]
    return [
        label,
        f"{m['n_params']:,}",
        fmt_msd_compact(m["S6N3"]),
        f"{m['mean_return']:.3f} / {m['median_len_success']:.1f}\nval {m['val_acc']['mean']:.3f}",
        fmt_msd_compact(m["S7N4"]),
        fmt_msd_compact(m["S8N6"]),
        f"{sc_m['f010']['S6N3']['mean']:.3f} / {sc_m['f020']['S6N3']['mean']:.3f}\n/ {sc_m['f050']['S6N3']['mean']:.3f}",
        f"{sc_m['f010']['S7N4']['mean']:.3f} / {sc_m['f020']['S7N4']['mean']:.3f}\n/ {sc_m['f050']['S7N4']['mean']:.3f}",
        f"{fl['total_failures']:.1f}\n({fl['repr_failures']:.1f}+{fl['cov_failures']:.1f})",
        f"{p1['color_swap']['mean']:.3f} /\n{p1['type_swap']['mean']:.3f}",
    ]


p5_runs = [r for r in base_eval["runs"] if "baseline_seed" in r["run"]]
p5_ret = float(np.mean([r["mean_return"] for r in p5_runs]))
p5_med = float(np.mean([r["median_len_success"] for r in p5_runs]))
p5_val = float(np.mean([r["val_action_acc"] for r in p5_runs]))

b2_rows = [
    ["Method", "Params", "S6N3", "Ret / MedL\n/ ValAcc", "S7N4", "S8N6", "10 / 20\n/ 50% S6", "10 / 20\n/ 50% S7", "Fails/300\n(G+C)", "Probe 1\nCol / Typ"],
    ["Orig (pat=5)", "223,071", f"{ANCH['pat5_s6n3_mean']:.3f}±{ANCH['pat5_s6n3_sd']:.3f}",
     f"{p5_ret:.3f} / {p5_med:.1f}\nval {p5_val:.3f}", f"{ANCH['pat5_s7n4_mean']:.3f}±{ANCH['pat5_s7n4_sd']:.3f}",
     "—", "—", "—", "—", "—"],
    _row_model("BC30 (Base)", "bc30"),
    _row_model("ABC (Primary)", "s3_map1h_relbias"),
    _row_model("AB (ABC−C)", "s2_map1h"),
    _row_model("A (Spatial-SS)", "spatial_softmax_attn"),
    _row_model("FiLM (Ctrl)", "film_nwd"),
]
table(s, b2_rows, 0.22, 1.12, 9.56,
      [1.16, 0.64, 0.98, 1.06, 0.96, 0.96, 1.02, 1.02, 0.92, 0.84],
      size=9.4, row_h=0.455, hl_rows=(3,), hl_fill=PALET)
tb(s, 0.25, 4.38, 9.50, 0.66, [
    [("Uncertainty & statistical discipline (n=3): ", {"bold": True, "color": NAVY, "size": 11.4}),
     ("all JSONs report population SD (ddof=0); converting to sample SD (ddof=1) scales by √(3/2) ≈ 1.225 (e.g., ABC S6N3 SD 0.004 → 0.005, BC30 0.045 → 0.056). Small deltas on n=3 seeds are NOT claimed statistically significant.", {"size": 11.2, "color": SLATE})],
], spacing=2)
footer(s, "Sources: reports/b6_georel_{results,scaling,extra_probes}.json, reports/baseline_eval.json, reports/s7n4_transfer.json.")
notes(s, "【备份 B2｜B 负责回答】全部 5 个受控模型加原早停基线的完整指标总表，并明确标注 ddof=0 到 ddof=1（乘 √(3/2)≈1.225）的换算及 n=3 不做显著性宣称。")

# ------------------------------------------------------------------ B3 (Slide 18)
s = new_slide("B3 · 30-epoch training CE & validation accuracy curves (3 seeds)", title_size=20.0)
pic(s, A / "p_learning_abc.png", 0.35, 1.14, w=9.30)
tb(s, 0.35, 4.34, 9.30, 0.68, [
    [("Convergence & model selection  ", {"bold": True, "color": TEAL}),
     (f"ABC reaches #1 held-out val_action_acc ({fmt_msd(M100['s3_map1h_relbias']['val_acc'])}, vs A {M100['spatial_softmax_attn']['val_acc']['mean']:.3f}, AB {M100['s2_map1h']['val_acc']['mean']:.3f}, FiLM {M100['film_nwd']['val_acc']['mean']:.3f}, BC30 {M100['bc30']['val_acc']['mean']:.3f}); A/AB/ABC surpass 0.95 val_acc by ep 6–8.", {})],
], size=13.0)
footer(s, "Shaded bands = ±1 pop. SD (ddof=0) across 3 seeds. Checkpoints selected strictly by max val_action_acc. Source: src/hist/*.json.")
notes(s, "【备份 B3｜A/B 负责回答】30 轮 3 种子训练交叉熵与验证准确率曲线：ABC 验证准确率 0.984 全场最高，全部模型严格按最大验证动作准确率选模。")

# ------------------------------------------------------------------ B4 (Slide 19)
s = new_slide("B4 · Complete 10-case diagnostic matrix (4090 · 3 seeds / model)", title_size=20.0)
case_order = [
    ("4501", "Detour: yellow box*", True),
    ("4502", "Crowded yellow keys", False),
    ("4516", "Same-color key/box*", True),
    ("4560", "Nearer grey ball", False),
    ("4565", "Blocking yellow balls", False),
    ("4568", "Behind-agent blind spot", False),
    ("4570", "3 diff-color balls", False),
    ("4582", "Blue vs purple box", False),
    ("4630", "Approach-then-lost", False),
    ("4716", "In-view orientation", False),
]
xs = [0.25, 2.17, 4.09, 6.01, 7.93]
ys = [1.12, 2.90]
for idx, (sd, short_role, has_m13) in enumerate(case_order):
    col_i = idx % 5
    row_i = idx // 5
    cx, cy = xs[col_i], ys[row_i]
    c = cases_abc[sd]
    ms = c["models"]
    n_bc = ms["bc30"]["n_solved"]
    n_fl = ms["film"]["n_solved"]
    n_a = ms["a"]["n_solved"]
    n_ab = ms["ab"]["n_solved"]
    n_abc = ms["abc"]["n_solved"]

    bg = PALER if sd == "4568" else (PALEO if sd == "4716" else LIGHT)
    bd = RED if sd == "4568" else (ORANGE if sd == "4716" else BORDER)
    card(s, cx, cy, 1.82, 1.68, fill=bg, line=bd, lw=0.9)
    pic(s, A / f"case_{sd}_t0.png", cx + 0.06, cy + 0.06, w=0.72)

    mission_short = c["mission"].replace("go to the ", "").replace("go to a ", "")
    tb(s, cx + 0.80, cy + 0.04, 1.00, 0.78, [
        [(f"seed {sd}", {"bold": True, "color": NAVY, "size": 10.6})],
        [(mission_short, {"italic": True, "color": DARK, "size": 9.4})],
        [(short_role, {"color": GREY, "size": 8.2})],
    ], spacing=1, ml=0.02, mr=0.02, mt=0.01, mb=0.01)

    abc_col = TEAL if n_abc == 3 else (ORANGE if n_abc == 2 else RED)
    bc_col = ORANGE if (sd == "4568" and n_bc == 1) else SLATE
    tb(s, cx + 0.06, cy + 0.82, 1.70, 0.82, [
        [(f"BC30 {n_bc}/3", {"bold": (sd == "4568"), "color": bc_col, "size": 9.2}),
         (f" · FiLM {n_fl}/3", {"color": SLATE, "size": 9.2})],
        [(f"A {n_a}/3 · AB {n_ab}/3", {"color": BLUE, "size": 9.2, "bold": True})],
        [(f"ABC {n_abc}/3" + ("  (*m13)" if has_m13 else ""), {"color": abc_col, "size": 9.8, "bold": True})],
    ], spacing=1.5, ml=0.03, mr=0.02, mt=0.02, mb=0.01)

tb(s, 0.25, 4.63, 9.50, 0.44, [
    [("4090 audit (zero missing): ", {"bold": True, "color": NAVY, "size": 9.8}),
     ("BC30 4568 = 1/3 (s1, 3 st ['right','forward','right']); ABC 4716 = 2/3 (s2 turn_oscillation). *Historical m13 (2db3a85): 4501 AB 3/3 vs ABC 2/3 (s2 R↔L loop); 4516 AB 2/3 & ABC 2/3 (2-state R↔L loop next to purple key).", {"size": 9.6, "color": SLATE})],
], spacing=0, mt=0.01, mb=0.01)
footer(s, "Source: assets/cases_abc.json & reports/b6_georel_extra_probes.json#/diagnostic_cases_all10 (6 grounding + 4 detour/coverage cases).", y=5.12, size=9.2)
notes(s, "【备份 B4｜C 负责回答】全部 10 个诊断案例的 5 模型实测总矩阵（满足并超出手册 §3.2 至少 3 例语言接地要求），标注 BC30 4568=1/3、ABC 4716=2/3 及 m13 在 4501/4516 的振荡注记。")

# ------------------------------------------------------------------ B5 (Slide 20)
s = new_slide("B5 · Unified 5-model Probe 2 feature geometry (supplementary)", title_size=20.0)
pic(s, A / "p_probe2_within.png", 0.35, 1.12, w=9.30)
tb(s, 0.35, 4.42, 9.30, 0.62, [
    [("Strict scientific boundary  ", {"bold": True, "color": RED}),
     ("h_mod L2 norm ratios have incompatible semantics across [H; M] (AB/ABC), M⊙H (A) & affine FiLM and are NOT ranked cross-operator. Within [H; M], AB retains lowest post-Conv2 bg drift (0.58 S6 / 0.50 S8 vs ABC 0.72 / 0.62); t=0 protocol (134/108 scenes) ≠ legacy v2 Probe 2.", {})],
], size=11.4, spacing=2)
footer(s, "Source: b6_georel_extra_probes.json#/probe2_feature_geometry_all5 (supplementary; never mix with legacy v2 Probe 2).", y=5.12)
notes(s, "【备份 B5｜B 负责回答】统一 t=0 口径下的 5 模型补充特征几何：严禁跨算子比较 h_mod 范数比，也严禁与旧版 b2_attn 多转向探针混比；同族内 AB 背景漂移最低。")

# ------------------------------------------------------------------ B6 (Slide 21)
s = new_slide("B6 · Parameter-count & zero-weight-decay controls", title_size=20.5)
pic(s, A / "p_ablation_abc.png", 0.55, 1.12, w=8.90)
tb(s, 0.35, 4.28, 9.30, 0.76, [
    [("Not parameter count  ", {"bold": True, "color": BLUE}),
     (f"Concat-Wide (224.7k, wd=1e-4) = {ANCH['concat_wide_wd_mean']:.3f} vs FiLM (225.2k) {M100['film_nwd']['S6N3']['mean']:.3f}, A (225.2k) {M100['spatial_softmax_attn']['S6N3']['mean']:.3f}, AB (225.5k) {M100['s2_map1h']['S6N3']['mean']:.3f}, ABC (230.4k) {M100['s3_map1h_relbias']['S6N3']['mean']:.3f}", {})],
    [("Uniform wd=0 control  ", {"bold": True, "color": TEAL}),
     (f"wd=1e-4 depresses BC30 ({M100['bc30']['S6N3']['mean']:.3f} → {ANCH['concat_wd_mean']:.3f}), so wd=0 is enforced uniformly across all 5 models", {})],
], size=12.0, spacing=2)
footer(s, "Sources: reports/b2_film_eval.json (wd & wide controls) and reports/b6_georel_results.json (5 controlled models, wd=0).", y=5.12)
notes(s, "【备份 B6｜B 负责回答】排除参数量与正则化混淆：加宽拼接 Concat-Wide（224.7k）仅 0.718，且 wd=1e-4 会压制窄基线（0.707 vs 0.814），故全部受控模型统一 wd=0。")

# ------------------------------------------------------------------ B7 (Slide 22)
s = new_slide("B7 · Dual-host reproducibility audit (4090 vs machine13, per seed)", title_size=19.5)


def _seed_str(d):
    return "[" + ", ".join(f"{v:.3f}" for v in d["values"]) + "]"


b7_rows = [["Variant · Metric", "4090 mean±SD", "4090 seeds [0, 1, 2]", "m13 mean±SD", "m13 seeds [0, 1, 2]", "Δ (pp)"]]
for vkey, vlbl in [("s3_map1h_relbias", "ABC"), ("s2_map1h", "AB")]:
    for grp, env, tag in [("full_100", "S6N3", "100% S6N3"), ("full_100", "S7N4", "100% S7N4"),
                          ("full_100", "S8N6", "100% S8N6"), ("f020", "S6N3", "20% S6N3"), ("f020", "S7N4", "20% S7N4")]:
        node = REPR[vkey][grp][env]
        h4 = node["4090_hkust_rerun"]
        hm = node["ai_precog_machine13_2db3a85"]
        b7_rows.append([
            f"{vlbl} · {tag}",
            fmt_msd_compact(h4),
            _seed_str(h4),
            fmt_msd_compact(hm),
            _seed_str(hm),
            f"{node['delta_pp']:+.2f}",
        ])
table(s, b7_rows, 0.25, 1.12, 9.50, [1.56, 1.24, 2.24, 1.24, 2.24, 0.98], size=9.8, row_h=0.310,
      hl_rows=(1, 2, 3, 6, 7, 8), hl_fill=PALEB, align_right_cols=(5,))
tb(s, 0.25, 4.60, 9.50, 0.44, [
    [("Provenance audit: ", {"bold": True, "color": NAVY, "size": 10.2}),
     ("same expert_5000.pkl SHA256 (a57bdcd...) & OMP=1. 4090 logs clean git_commit=2db3a851 (Py 3.12.14); historical m13 (Py 3.12.3) logged git_commit=unknown. AB > ABC on OOD holds on both hosts.", {"size": 10.0, "color": SLATE})],
], spacing=0, mt=0.01, mb=0.01)
footer(s, "Source: reports/b6_georel_extra_probes.json#/reproduction_4090_vs_machine13 & docs/environment.md.", y=5.12, size=9.4)
notes(s, "【备份 B7｜C 负责回答】双服务器逐种子复现审计表：4090（Py 3.12.14, git_commit=2db3a851）与历史 machine13（Py 3.12.3, git_commit=unknown）在相同数据与单线程下高度一致。")

# ------------------------------------------------------------------ B8 (Slide 23)
s = new_slide("B8 · Auxiliary non-fusion branches (isolated controls)", title_size=21.5)
b8_rows = [
    ["Branch", "What changed", "S6N3 Success (n=3)", "Take-away"],
    ["B1 language encoder", "GRU / Transformer / pos-MLP (concat fusion)", "0.819–0.868", "text encoder is not the main bottleneck"],
    ["B4 curriculum", "easy→hard pacing, multi-scale envs (concat)", "0.790–0.857", "curriculum pacing does not fix binding"],
    ["B3 DAgger", "loop-unsticking queries (+8,526 labels)", "0.890 ± 0.015", "improves state coverage, not grounding"],
    ["FiLM + DAgger", "Channel FiLM + B3 queries (+6,005 labels)", "0.970 ± 0.007", "exceeds 5,000-ep static demo budget"],
    ["ABC / AB (Mainline)", "1H pointer + concat (+4H RelBias), 0 extra labels", "0.976 / 0.979", "surpasses FiLM+DAgger inside frozen budget"],
]
table(s, b8_rows, 0.35, 1.18, 9.30, [1.85, 3.35, 1.55, 2.55], size=12.2, row_h=0.50, hl_rows=(5,), hl_fill=PALET)
footer(s, "Sources: b1_langenc_eval.json, b4_curriculum_eval.json, b3_v2_eval_s6n3.json, b6_georel_results.json. Separate from primary BC30 vs ABC claim.", y=4.42, size=10.2)
notes(s, "【备份 B8｜C 负责回答】非融合辅助支线横向对照：语言编码器与课程学习均无法破解接地瓶颈；DAgger 需额外在线标签，而零额外标签的 ABC（0.976）与 AB（0.979）在冻结预算内即超过 FiLM+DAgger（0.970）。")

# ------------------------------------------------------------------ B9 (Slide 24)
s = new_slide("B9 · Archived v2.0-attn-v2-archive (2e143d6) reference summary", title_size=20.0)
v2_spec = [
    ("cross_mha_nopos", "Cross-MHA (NoPE)", "Drop 6×6 abs pos_emb"),
    ("res_spatial_softmax", "Res-Spatial-SS", "(1 + λM) ⊙ H residual gate"),
    ("attn_map_inject", "Map-Inject (4H)", "4-head map concat → Conv2"),
    ("token_coattn_spatial", "Token-CoAttn", "Per-token bilinear co-attn"),
    ("mh_spatial_relational", "MH-Spatial-Rel", "4H res-SS + coord self-attn"),
]
b9_rows = [["Archived v2 variant", "Params", "S6N3", "S7N4", "S8N6", "Fails (G+C)", "Key exploratory role"]]
for k, nm, role in v2_spec:
    v = ev2["variants"][k]
    fa = fl2["aggregate"][k]
    b9_rows.append([
        nm,
        f"{v['S6N3']['n_params']:,}",
        fmt_msd_compact(v["S6N3"]["closed_loop_success"]),
        f"{v['S7N4']['closed_loop_success']['mean']:.3f}",
        f"{v['S8N6']['closed_loop_success']['mean']:.3f}",
        f"{fa['n_failure']['mean']:.1f} ({fa['representation']['mean']:.1f}+{fa['state_coverage']['mean']:.1f})",
        role,
    ])
table(s, b9_rows, 0.30, 1.14, 9.40, [1.80, 0.78, 1.14, 0.72, 0.72, 1.44, 2.80], size=10.8, row_h=0.44, hl_rows=(5,), hl_fill=PALEB)
tb(s, 0.35, 3.92, 9.30, 1.00, [
    [("Archive continuity  ", {"bold": True, "color": NAVY}),
     ("Prior mainlines are sealed at git tags v1.0-film-archive (30bcb35) & v2.0-attn-v2-archive (2e143d6). These multi-variant explorations distilled into one clean single-frame ABC architecture (1H pointer + lossless concat + 4H 2D RelBias, 230,436p) with full 4-point scaling & stricter anti-overclaim discipline.", {})],
], size=12.4, spacing=3)
footer(s, "Sources: reports/b2_attn_v2_{eval,failures}.json (frozen archive). Preserved here strictly for Q&A traceability.")
notes(s, "【备份 B9｜B 负责回答】已封存的 v2.0-attn-v2-archive（2e143d6）探索汇总表，说明前期 5 个代表变体如何收敛为最终单一主线 ABC 架构。")

# ------------------------------------------------------------------ B10 (Slide 25)
s = new_slide("B10 · References, AI-use disclosure (§7) & team contributions", title_size=20.0)
tb(s, 0.35, 1.13, 9.30, 2.10, [
    "[1] Chevalier-Boisvert et al., BabyAI: A platform to study sample efficiency of grounded language learning, ICLR 2019 (arXiv:1810.08272).",
    "[2] Perez et al., FiLM: Visual reasoning with a general conditioning layer, AAAI 2018 (arXiv:1709.07871).",
    "[3] Chaplot et al., Gated-Attention architectures for task-oriented language grounding, AAAI 2018.",
    "[4] Xu et al., Show, Attend and Tell (soft spatial attention), ICML 2015 · Wang et al., Residual Attention Network, CVPR 2017.",
    "[5] Mott et al., Attention Augmented Agents, NeurIPS 2019 · Zambaldi et al., Deep RL with Relational Inductive Biases, ICLR 2019.",
    "[6] Shaw et al., Self-Attention with Relative Position Representations, NAACL 2018 · Liu et al., CoordConv, NeurIPS 2018.",
    "[7] Hashemi Dijujin et al., Inductive biases for zero-shot systematic generalization in language-informed RL, arXiv:2501.15270.",
    "[8] Farama Foundation, MiniGrid 3.2.0 / Gymnasium 1.4.0 · Ross et al., DAgger, AISTATS 2011.",
], size=10.1, spacing=1.4)
tb(s, 0.35, 3.26, 9.30, 0.68, [
    [("Generative AI disclosure (Handbook §7): ", {"bold": True, "color": BLUE, "size": 10.5}),
     ("Cursor, Antigravity IDE agents & Codex assisted with scaffolding training/eval/plotting scripts, slide layout, wording, and consistency audits. Zero numbers, trajectories, or citations were AI-generated; every value comes from deterministic 4090 runs/* & reports/*.json (full audit in docs/AI_USAGE.md).", {"size": 10.3, "color": DARK})],
], spacing=1)
team_rows = [
    ["Member", "Role", "Primary Contributions (all members can explain the full project — Handbook §7)"],
    ["Yuming Zhang", "Speaker A", "Baseline reproduction, early-stop & seed-split audit, 4090 24-run scaling/probes & deck sync"],
    ["Enzheng Zhu", "Speaker B", "ABC attention fusion architecture (georel_net.py), AB/ABC ablation & rigor framing"],
    ["Fanxi Jin", "Speaker C", "10-case diagnostics, 39.6 s demo verification, failure taxonomy, cross-host audit & docs"],
]
table(s, team_rows, 0.35, 3.99, 9.30, [1.55, 1.00, 6.75], size=9.8, row_h=0.252)
notes(s, "【备份 B10｜C 负责回答】全部参考文献 [1]–[8]、手册 §7 生成式 AI 使用完整披露以及三位团队成员（Yuming Zhang、Enzheng Zhu、Fanxi Jin）的分工说明。")


# ==============================================================================
# DROP UNUSED TEMPLATE SLIDES (2..10) & REWRITE SLIDE NUMBERS
# ==============================================================================
sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst)[1:10]:
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)
for k, sl in enumerate(prs.slides, 1):
    for fld in sl._element.iter(qn("a:fld")):
        if fld.get("type") == "slidenum":
            fld.find(qn("a:t")).text = str(k)

prs.save(OUT_ABC)
shutil.copyfile(OUT_ABC, OUT)
print(f"saved {OUT_ABC.name} and {OUT.name} | total slides: {len(prs.slides)}")
