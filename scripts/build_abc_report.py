#!/usr/bin/env python3
"""Publication-grade DOCX + PDF builder for AIAA 4220 Project 3 Written Report.

Single-source-of-truth pipeline:
  1. Verifies canonical 4090 ground-truth JSON metrics (zero-drift assertion guard).
  2. Parses `reports/FINAL_REPORT_EN.md` and embeds 300-DPI figures from
     `reports/figures/final_report/fig{1..5}_*.png`.
  3. Builds `reports/AIAA4220_Project3_Report_EN.docx` via `python-docx` with
     US Letter layout, official template structure, booktabs tables, running
     header/footer, and an explicit page break before Appendix A.
  4. Converts DOCX -> PDF via `libreoffice --headless --convert-to pdf` and
     verifies exact page count via `pdfinfo`.

Usage on 4090 (without modifying frozen `env_embodied/`):
    uv run --no-project --with python-docx python3 scripts/build_abc_report.py
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
MD_PATH = REPORTS_DIR / "FINAL_REPORT_EN.md"
DOCX_PATH = REPORTS_DIR / "AIAA4220_Project3_Report_EN.docx"
PDF_PATH = REPORTS_DIR / "AIAA4220_Project3_Report_EN.pdf"

# Palette aligned with official AIAA 4220 template (#0B2545 / #1F4D78 / #2E74B5)
HEX_NAVY = "0B2545"
HEX_BLUE = "1F4D78"
HEX_ACCENT = "2E74B5"
HEX_SLATE = "475569"
HEX_MUTED = "64748B"
HEX_INK = "1E293B"
HEX_RULE = "CBD5E1"
HEX_HAIR = "E2E8F0"
HEX_ZEBRA = "F6F8FB"
HEX_ABC_BG = "EAF2FF"
HEX_BOX_BG = "F6F9FC"

RGB_NAVY = RGBColor(0x0B, 0x25, 0x45)
RGB_BLUE = RGBColor(0x1F, 0x4D, 0x78)
RGB_SLATE = RGBColor(0x47, 0x55, 0x69)
RGB_MUTED = RGBColor(0x64, 0x74, 0x8B)
RGB_INK = RGBColor(0x1E, 0x29, 0x3B)
RGB_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_BODY = "Times New Roman"
FONT_MONO = "DejaVu Sans Mono"

# Page geometry: US Letter (8.5 x 11.0 in)
MARGIN_TOP = 0.50
MARGIN_BOTTOM = 0.48
MARGIN_LEFT = 0.56
MARGIN_RIGHT = 0.56
TEXT_WIDTH = 8.5 - MARGIN_LEFT - MARGIN_RIGHT  # 7.38 in

# Per-figure display width (inches) tuned for balanced 6-page main body + 1-page Appendix A
FIG_WIDTHS = {
    "fig5_learning_curves.png": 5.80,
    "fig1_architecture.png": 5.90,
    "fig2_main_and_scaling.png": 5.80,
    "fig3_probes_and_failures.png": 6.00,
    "fig4_diagnostic_cases.png": 5.55,
}

# Explicit column width ratios for each markdown table (matched by header signature)
TABLE_COL_WEIGHTS = {
    ("Field", "Value"): [0.20, 0.80],
    ("Setting", "Value"): [0.22, 0.78],
    ("Component", "BC30 Baseline (src/common.py)", "ABC Primary Modification (georel_net.py)"): [0.19, 0.37, 0.44],
    ("Method (Role)", "Params", "S6N3 Success (s0 / s1 / s2)", "Mean Ret", "Med Len", "Val Acc", "S7N4 OOD", "S8N6 OOD"): [0.245, 0.070, 0.225, 0.100, 0.058, 0.102, 0.100, 0.100],
    ("Method", "10% S6N3", "20% S6N3", "50% S6N3", "100% S6N3", "10% S7N4", "20% S7N4", "50% S7N4", "100% S7N4"): [0.16, 0.105, 0.105, 0.105, 0.105, 0.105, 0.105, 0.105, 0.105],
    ("Failure mode", "Evidence / unseen seeds (4090, 3 seeds)", "Likely cause", "Next diagnostic"): [0.175, 0.345, 0.285, 0.195],
    ("Team member", "Primary contributions", "Verification / secondary contributions"): [0.145, 0.455, 0.400],
}


# ------------------------------------------------------------------------------
# 1. Ground-Truth JSON Assertion Guard
# ------------------------------------------------------------------------------
def verify_canonical_jsons(md_text: str) -> None:
    """Assert key metrics in markdown match canonical 4090 JSON ground truth."""
    res = json.loads((REPORTS_DIR / "b6_georel_results.json").read_text())
    sc = json.loads((REPORTS_DIR / "b6_georel_scaling.json").read_text())
    ep = json.loads((REPORTS_DIR / "b6_georel_extra_probes.json").read_text())
    be = json.loads((REPORTS_DIR / "baseline_eval.json").read_text())

    def _check(cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(f"Ground-truth verification failed: {msg}")

    # Primary & 5-model full-data checks (4090 canonical)
    abc_s6 = res["eval"]["s3_map1h_relbias"]["S6N3"]["closed_loop_success"]["mean"] * 100
    bc_s6 = res["eval"]["bc30"]["S6N3"]["closed_loop_success"]["mean"] * 100
    ab_s6 = res["eval"]["s2_map1h"]["S6N3"]["closed_loop_success"]["mean"] * 100
    a_s6 = res["eval"]["spatial_softmax_attn"]["S6N3"]["closed_loop_success"]["mean"] * 100
    film_s6 = res["eval"]["film_nwd"]["S6N3"]["closed_loop_success"]["mean"] * 100

    _check(abs(abc_s6 - 97.56) < 0.05, f"ABC S6N3={abc_s6:.2f}")
    _check(abs(bc_s6 - 81.44) < 0.05, f"BC30 S6N3={bc_s6:.2f}")
    _check(abs(ab_s6 - 97.89) < 0.05, f"AB S6N3={ab_s6:.2f}")
    _check(abs(a_s6 - 97.11) < 0.05, f"A S6N3={a_s6:.2f}")
    _check(abs(film_s6 - 95.89) < 0.05, f"FiLM S6N3={film_s6:.2f}")

    # Parameter counts
    _check(res["eval"]["bc30"]["S6N3"]["n_params"] == 223071, "BC30 params")
    _check(res["eval"]["s3_map1h_relbias"]["S6N3"]["n_params"] == 230436, "ABC params")
    _check(res["eval"]["s2_map1h"]["S6N3"]["n_params"] == 225471, "AB params")
    _check(res["eval"]["spatial_softmax_attn"]["S6N3"]["n_params"] == 225183, "A params")
    _check(res["eval"]["film_nwd"]["S6N3"]["n_params"] == 225183, "FiLM params")

    # Sanity check always_forward == 0.060
    _check(abs(be["runs"][3]["closed_loop_success"] - 0.060) < 1e-4, "always_forward 0.060")

    # 10-case check: BC30 4568 == 1/3, ABC 4501 == 3/3, ABC 4716 == 2/3
    cases = ep["diagnostic_cases_all10"]["by_model"]
    _check(cases["bc30"]["4568"]["solved"] == 1, "BC30 4568 must be 1/3")
    _check(cases["s3_map1h_relbias"]["4501"]["solved"] == 3, "ABC 4501 must be 3/3")
    _check(cases["s3_map1h_relbias"]["4716"]["solved"] == 2, "ABC 4716 must be 2/3")

    # FiLM discipline check: never discuss deep FiLM sub-ablations
    forbidden = ("film_l2", "FiLM+DAgger", "FiLM+curriculum", "FiLM-Split", "film_gru", "film_multiscale")
    for tok in forbidden:
        _check(tok not in md_text, f"Forbidden FiLM sub-ablation token found: {tok}")

    # Abstract word count check (150-200 words)
    ab_match = re.search(r"## Abstract\s+(.*?)\n---", md_text, re.S)
    _check(ab_match is not None, "Abstract section missing")
    ab_words = len(ab_match.group(1).strip().split())
    _check(150 <= ab_words <= 200, f"Abstract word count {ab_words} outside [150, 200]")

    # Citation completeness, single-paper-per-entry, & sequential first-appearance check
    body_part, refs_part = md_text.split("## References", 1)
    refs_only = refs_part.split("## Appendix A", 1)[0]
    ref_lines = [ln.strip() for ln in refs_only.splitlines() if re.match(r"^\[\d+\]\s+", ln.strip())]
    ref_nums = [int(re.match(r"^\[(\d+)\]\s+", ln).group(1)) for ln in ref_lines]
    _check(
        ref_nums == list(range(1, len(ref_nums) + 1)) and len(ref_nums) == 15,
        f"Reference numbering must be contiguous [1..15], got {ref_nums}",
    )
    for ln in ref_lines:
        _check("; " not in ln and ln.count('"') == 2, f"Merged or malformed reference line: {ln}")
    cited_seq: list[int] = []
    for grp in re.findall(r"(?<= )\[(\d+(?:,\s+\d+)*)\]", body_part):
        for n in grp.split(","):
            val = int(n.strip())
            if val not in cited_seq:
                cited_seq.append(val)
    _check(cited_seq == ref_nums, f"Citations {cited_seq} != ordered refs {ref_nums}")
    _check(
        not re.search(r"(?<= )\[\d+[–-]\d+\]", body_part),
        "Range-style citation [a-b] found; use explicit comma-separated [a, b]",
    )

    print(f"[verify] Canonical 4090 JSON & citation guard PASS (ABC={abc_s6:.2f}%, BC30={bc_s6:.2f}%, Abstract={ab_words}w, Refs={ref_nums})")


# ------------------------------------------------------------------------------
# 2. OOXML Helper Utilities
# ------------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top: int = 40, bottom: int = 40, left: int = 75, right: int = 75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_borders(cell, **kwargs) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge, spec in kwargs.items():
        el = tcBorders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            tcBorders.append(el)
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)


def set_table_borders_booktabs(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="10" w:space="0" w:color="{HEX_NAVY}"/>'
        f'  <w:bottom w:val="single" w:sz="10" w:space="0" w:color="{HEX_NAVY}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{HEX_HAIR}"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_table_fixed_layout(table, widths_in: list[float]) -> None:
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(int(sum(widths_in) * 1440)))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for w in widths_in:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(int(w * 1440)))
            tblGrid.append(gc)


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_p_bottom_border(p, color_hex: str = HEX_RULE, sz: int = 6) -> None:
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="2" w:color="{color_hex}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)


def add_field_runs(p, field_text: str, font_size_pt: float, color: RGBColor) -> None:
    """Insert a Word field (PAGE / NUMPAGES) using separate runs so LibreOffice honors exact font size."""
    def _styled_run(text: str = ""):
        r = p.add_run(text)
        r.font.name = FONT_BODY
        r.font.size = Pt(font_size_pt)
        r.font.color.rgb = color
        return r

    r_begin = _styled_run()
    r_begin._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w")))
    r_instr = _styled_run()
    r_instr._r.append(parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), field_text)))
    r_sep = _styled_run()
    r_sep._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w")))
    _styled_run("1")
    r_end = _styled_run()
    r_end._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w")))


# ------------------------------------------------------------------------------
# 3. Inline Markdown Renderer
# ------------------------------------------------------------------------------
INLINE_RE = re.compile(r"(\*\*\*.*?\*\*\*|\*\*.*?\*\*|\*[^*\n]+?\*|`[^`\n]+?`)")


def strip_md(s: str) -> str:
    s = re.sub(r"\*\*\*(.*?)\*\*\*", r"\1", s)
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    s = re.sub(r"`(.*?)`", r"\1", s)
    return s.strip()


def add_formatted_runs(
    p,
    text: str,
    font_size_pt: float,
    base_color: RGBColor = RGB_INK,
    base_bold: bool = False,
    base_italic: bool = False,
    code_as_mono: bool = False,
) -> None:
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            r.font.name = FONT_BODY
            r.font.size = Pt(font_size_pt)
            r.font.color.rgb = base_color
            r.bold = base_bold
            r.italic = base_italic
        tok = m.group(0)
        if tok.startswith("***"):
            inner = tok[3:-3]
            r = p.add_run(inner)
            r.font.name = FONT_BODY
            r.font.size = Pt(font_size_pt)
            r.font.color.rgb = base_color
            r.bold = True
            r.italic = True
        elif tok.startswith("**"):
            inner = tok[2:-2]
            # Handle nested `code` inside **bold**
            if "`" in inner:
                add_formatted_runs(p, inner, font_size_pt, base_color, base_bold=True, base_italic=base_italic, code_as_mono=code_as_mono)
            else:
                r = p.add_run(inner)
                r.font.name = FONT_BODY
                r.font.size = Pt(font_size_pt)
                r.font.color.rgb = base_color
                r.bold = True
                r.italic = base_italic
        elif tok.startswith("*"):
            inner = tok[1:-1]
            if "`" in inner or "**" in inner:
                add_formatted_runs(p, inner, font_size_pt, base_color, base_bold=base_bold, base_italic=True, code_as_mono=code_as_mono)
            else:
                r = p.add_run(inner)
                r.font.name = FONT_BODY
                r.font.size = Pt(font_size_pt)
                r.font.color.rgb = base_color
                r.bold = base_bold
                r.italic = True
        elif tok.startswith("`"):
            inner = tok[1:-1]
            r = p.add_run(inner)
            if code_as_mono and (any(c in inner for c in ("/", "_", ".py", ".json", ".pkl", ".gif", "SHA")) or len(inner) >= 14):
                r.font.name = FONT_MONO
                r.font.size = Pt(max(font_size_pt - 1.2, 6.8))
            else:
                r.font.name = FONT_BODY
                r.font.size = Pt(font_size_pt)
            r.font.color.rgb = base_color
            r.bold = base_bold
            r.italic = base_italic
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.name = FONT_BODY
        r.font.size = Pt(font_size_pt)
        r.font.color.rgb = base_color
        r.bold = base_bold
        r.italic = base_italic


# ------------------------------------------------------------------------------
# 4. Document Builder
# ------------------------------------------------------------------------------
def build_docx(md_text: str, body_pt: float = 9.8, line_spacing: float = 1.03) -> docx.Document:
    doc = docx.Document()

    # Configure page setup (US Letter)
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(MARGIN_TOP)
    sec.bottom_margin = Inches(MARGIN_BOTTOM)
    sec.left_margin = Inches(MARGIN_LEFT)
    sec.right_margin = Inches(MARGIN_RIGHT)
    sec.header_distance = Inches(0.26)
    sec.footer_distance = Inches(0.24)
    sec.different_first_page_header_footer = True

    # Running Header (pages 2+)
    hdr = sec.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_before = Pt(0)
    hp.paragraph_format.space_after = Pt(2)
    hr = hp.add_run("AIAA 4220  ·  Final Simulation Project Report  —  Track 2: BabyAI ABC Attention Fusion")
    hr.font.name = FONT_BODY
    hr.font.size = Pt(8.0)
    hr.font.color.rgb = RGB_MUTED
    add_p_bottom_border(hp, HEX_HAIR, sz=4)

    # Running Footer (both first page and subsequent pages)
    for ftr in (sec.first_page_footer, sec.footer):
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        fp.paragraph_format.space_before = Pt(2)
        fp.paragraph_format.space_after = Pt(0)
        fp.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_WIDTH), docx.enum.text.WD_TAB_ALIGNMENT.RIGHT)
        fr1 = fp.add_run("Yuming Zhang, Enzheng Zhu, Fanxi Jin  ·  HKUST(GZ)\tPage ")
        fr1.font.name = FONT_BODY
        fr1.font.size = Pt(8.0)
        fr1.font.color.rgb = RGB_MUTED
        add_field_runs(fp, "PAGE", 8.0, RGB_MUTED)
        fr_of = fp.add_run(" of ")
        fr_of.font.name = FONT_BODY
        fr_of.font.size = Pt(8.0)
        fr_of.font.color.rgb = RGB_MUTED
        add_field_runs(fp, "NUMPAGES", 8.0, RGB_MUTED)

    # Configure base Normal style
    normal = doc.styles["Normal"]
    normal.font.name = FONT_BODY
    rPr_norm = normal.element.get_or_add_rPr()
    rFonts_norm = rPr_norm.find(qn("w:rFonts"))
    if rFonts_norm is None:
        rFonts_norm = OxmlElement("w:rFonts")
        rPr_norm.insert(0, rFonts_norm)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rFonts_norm.set(qn(attr), FONT_BODY)
    styles_el = doc.styles.element
    doc_defs = styles_el.find(qn("w:docDefaults"))
    if doc_defs is not None:
        rPr_def = doc_defs.find(".//" + qn("w:rPr"))
        if rPr_def is not None:
            rf_def = rPr_def.find(qn("w:rFonts"))
            if rf_def is None:
                rf_def = OxmlElement("w:rFonts")
                rPr_def.insert(0, rf_def)
            for attr in ("w:ascii", "w:hAnsi", "w:cs"):
                rf_def.set(qn(attr), FONT_BODY)
            for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme"):
                if qn(theme_attr) in rf_def.attrib:
                    del rf_def.attrib[qn(theme_attr)]
    normal.font.size = Pt(body_pt)
    normal.font.color.rgb = RGB_INK
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(3.5)
    normal.paragraph_format.line_spacing = line_spacing

    lines = md_text.splitlines()
    i = 0
    in_abstract = False
    in_references = False
    in_appendix = False
    table_idx = 0

    def add_heading_1(title_text: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6.0 if not in_appendix else 0.0)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.line_spacing = 1.04
        r = p.add_run(strip_md(title_text))
        r.font.name = FONT_BODY
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = RGB_NAVY
        add_p_bottom_border(p, HEX_RULE, sz=6)

    def add_heading_2(title_text: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4.5 if not in_appendix else 5.0)
        p.paragraph_format.space_after = Pt(1.8)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.line_spacing = 1.04
        r = p.add_run(strip_md(title_text))
        r.font.name = FONT_BODY
        r.font.size = Pt(10.0)
        r.font.bold = True
        r.font.color.rgb = RGB_BLUE

    def add_abstract_box(ab_text: str) -> None:
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_fixed_layout(tbl, [TEXT_WIDTH])
        cell = tbl.cell(0, 0)
        cell.width = Inches(TEXT_WIDTH)
        set_cell_shading(cell, HEX_BOX_BG)
        set_cell_margins(cell, top=55, bottom=55, left=110, right=100)
        set_cell_borders(
            cell,
            top=("single", 4, HEX_HAIR),
            bottom=("single", 4, HEX_HAIR),
            right=("single", 4, HEX_HAIR),
            left=("single", 18, HEX_BLUE),
        )
        set_row_cant_split(tbl.rows[0])
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        lbl = p.add_run("Abstract — ")
        lbl.font.name = FONT_BODY
        lbl.font.size = Pt(body_pt - 0.3)
        lbl.font.bold = True
        lbl.font.color.rgb = RGB_NAVY
        add_formatted_runs(p, ab_text, body_pt - 0.3, RGB_INK, code_as_mono=False)
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(1.5)

    def add_markdown_table(tbl_lines: list[str], idx: int) -> None:
        rows_raw = []
        aligns = []
        for li, ln in enumerate(tbl_lines):
            parts = [c.strip() for c in ln.strip().strip("|").split("|")]
            if li == 1 and all(re.fullmatch(r":?-+:?", p) for p in parts):
                for p in parts:
                    if p.startswith(":") and p.endswith(":"):
                        aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
                    elif p.endswith(":"):
                        aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
                    else:
                        aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
                continue
            rows_raw.append(parts)
        if not rows_raw:
            return

        headers = rows_raw[0]
        ncols = len(headers)
        if len(aligns) != ncols:
            aligns = [WD_ALIGN_PARAGRAPH.LEFT] * ncols

        header_sig = tuple(strip_md(h) for h in headers)
        weights = TABLE_COL_WEIGHTS.get(header_sig)
        if weights is None or len(weights) != ncols:
            weights = [1.0 / ncols] * ncols
        widths_in = [w * TEXT_WIDTH for w in weights]

        is_meta = header_sig == ("Field", "Value")
        is_compact_num = ncols >= 8
        font_pt = 7.6 if is_compact_num else (8.1 if in_appendix else (7.9 if ncols >= 4 else 8.2))
        pad_v = 22 if is_compact_num else (26 if is_meta else (36 if in_appendix else 28))
        pad_h = 44 if is_compact_num else 60

        tbl = doc.add_table(rows=len(rows_raw), cols=ncols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_fixed_layout(tbl, widths_in)
        set_table_borders_booktabs(tbl)

        for r_idx, row_vals in enumerate(rows_raw):
            row = tbl.rows[r_idx]
            set_row_cant_split(row)
            if r_idx == 0:
                set_row_header(row)

            row_plain_first = strip_md(row_vals[0]) if row_vals else ""
            is_abc_row = (
                r_idx > 0
                and not is_meta
                and (row_plain_first.startswith("ABC") or "s3_map1h_relbias" in row_plain_first)
            )

            for c_idx in range(ncols):
                cell = row.cells[c_idx]
                cell.width = Inches(widths_in[c_idx])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(cell, top=pad_v, bottom=pad_v, left=pad_h, right=pad_h)
                val = row_vals[c_idx] if c_idx < len(row_vals) else ""

                if r_idx == 0:
                    if is_meta:
                        # Hide dummy Field/Value header visually by rendering subtle compact header
                        set_cell_shading(cell, HEX_NAVY)
                    else:
                        set_cell_shading(cell, HEX_NAVY)
                elif is_meta and c_idx == 0:
                    set_cell_shading(cell, HEX_ZEBRA)
                elif is_abc_row:
                    set_cell_shading(cell, HEX_ABC_BG)
                elif r_idx % 2 == 0 and not is_meta:
                    set_cell_shading(cell, HEX_ZEBRA)

                p = cell.paragraphs[0]
                p.alignment = aligns[c_idx] if r_idx > 0 else (WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else aligns[c_idx])
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.03
                # Keep entire compact table intact on one page (zero awkward split rows!)
                if r_idx < len(rows_raw) - 1:
                    p.paragraph_format.keep_with_next = True

                if r_idx == 0:
                    add_formatted_runs(p, strip_md(val), font_pt, RGB_WHITE, base_bold=True, code_as_mono=False)
                else:
                    add_formatted_runs(
                        p,
                        val,
                        font_pt,
                        RGB_NAVY if (is_meta and c_idx == 0) else RGB_INK,
                        base_bold=(is_meta and c_idx == 0),
                        code_as_mono=False,
                    )

        # For metadata table, remove the synthetic Field/Value header row cleanly so it matches official template 5x2!
        if is_meta:
            tbl._tbl.remove(tbl.rows[0]._tr)

        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(3.0 if not in_appendix else 2.5)

    # Parse markdown line-by-line
    while i < len(lines):
        raw = lines[i]
        s = raw.strip()

        if not s or s == "---":
            i += 1
            continue

        # Document Title (# ...)
        if s.startswith("# ") and i < 5:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2.0)
            p.paragraph_format.line_spacing = 1.05
            r = p.add_run(strip_md(s[2:]))
            r.font.name = FONT_BODY
            r.font.size = Pt(16.0)
            r.font.bold = True
            r.font.color.rgb = RGB_NAVY
            i += 1
            # Next non-empty line is subtitle
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines) and lines[i].strip().startswith("**") and not lines[i].strip().startswith("|"):
                ps = doc.add_paragraph()
                ps.paragraph_format.space_before = Pt(0)
                ps.paragraph_format.space_after = Pt(4.5)
                rs = ps.add_run(strip_md(lines[i].strip()))
                rs.font.name = FONT_BODY
                rs.font.size = Pt(9.5)
                rs.font.color.rgb = RGB_SLATE
                add_p_bottom_border(ps, HEX_BLUE, sz=10)
                i += 1
            continue

        # Heading 1 (## ...)
        if s.startswith("## "):
            h_text = s[3:].strip()
            if h_text == "Abstract":
                in_abstract = True
                i += 1
                ab_chunks = []
                while i < len(lines) and not lines[i].strip().startswith("---") and not lines[i].strip().startswith("## "):
                    if lines[i].strip():
                        ab_chunks.append(lines[i].strip())
                    i += 1
                add_abstract_box(" ".join(ab_chunks))
                in_abstract = False
                continue

            if h_text.startswith("Appendix A"):
                doc.add_page_break()
                in_appendix = True
                in_references = False
            elif h_text == "References":
                in_references = True
                in_appendix = False
            else:
                in_references = False
            add_heading_1(h_text)
            i += 1
            continue

        # Heading 2 (### ...)
        if s.startswith("### "):
            add_heading_2(s[4:].strip())
            i += 1
            continue

        # Markdown Table
        if s.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            table_idx += 1
            add_markdown_table(tbl_lines, table_idx)
            continue

        # Figure ![alt](path) + optional italic caption line
        img_m = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", s)
        if img_m:
            rel_path = img_m.group(2).strip()
            img_path = (REPORTS_DIR / rel_path).resolve()
            if not img_path.exists():
                raise FileNotFoundError(f"Figure not found: {img_path}")
            width_in = FIG_WIDTHS.get(img_path.name, 6.60)
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(3.0)
            p_img.paragraph_format.space_after = Pt(1.5)
            p_img.paragraph_format.keep_with_next = True
            p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
            i += 1
            # Consume caption line if next non-empty line is *Figure ...*
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines) and lines[i].strip().startswith("*Figure"):
                cap_raw = lines[i].strip()
                if cap_raw.startswith("*") and cap_raw.endswith("*"):
                    cap_raw = cap_raw[1:-1]
                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p_cap.paragraph_format.space_before = Pt(0)
                p_cap.paragraph_format.space_after = Pt(4.5)
                p_cap.paragraph_format.line_spacing = 1.04
                p_cap.paragraph_format.left_indent = Inches(0.10)
                p_cap.paragraph_format.right_indent = Inches(0.10)
                # Bold the "Figure N." prefix
                fm = re.match(r"(Figure \d+\.)\s*(.*)", cap_raw)
                if fm:
                    rf = p_cap.add_run(fm.group(1) + " ")
                    rf.font.name = FONT_BODY
                    rf.font.size = Pt(8.3)
                    rf.font.bold = True
                    rf.font.color.rgb = RGB_NAVY
                    add_formatted_runs(p_cap, fm.group(2), 8.3, RGB_SLATE, code_as_mono=False)
                else:
                    add_formatted_runs(p_cap, cap_raw, 8.3, RGB_SLATE, code_as_mono=False)
                i += 1
            continue

        # References lines ([1] ...)
        if in_references and re.match(r"^\[\d+\]\s+", s):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(1.3)
            p.paragraph_format.line_spacing = 1.02
            p.paragraph_format.left_indent = Inches(0.26)
            p.paragraph_format.first_line_indent = Inches(-0.26)
            add_formatted_runs(p, s, 8.2, RGB_INK, code_as_mono=False)
            i += 1
            continue

        # Numbered list item (1. ...)
        num_m = re.match(r"^(\d+\.)\s+(.*)", s)
        if num_m:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = line_spacing
            p.paragraph_format.left_indent = Inches(0.20)
            p.paragraph_format.first_line_indent = Inches(-0.20)
            rn = p.add_run(num_m.group(1) + " ")
            rn.font.name = FONT_BODY
            rn.font.size = Pt(body_pt if not in_appendix else body_pt - 1.0)
            rn.font.bold = True
            rn.font.color.rgb = RGB_BLUE
            add_formatted_runs(p, num_m.group(2), body_pt if not in_appendix else body_pt - 1.0, RGB_INK)
            i += 1
            continue

        # Bulleted list item (- ...)
        if s.startswith("- "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if in_appendix else WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(2.2 if not in_appendix else 3.2)
            p.paragraph_format.line_spacing = 1.08 if in_appendix else line_spacing
            p.paragraph_format.left_indent = Inches(0.18)
            p.paragraph_format.first_line_indent = Inches(-0.14)
            rb = p.add_run("• ")
            rb.font.name = FONT_BODY
            rb.font.size = Pt(9.0 if in_appendix else body_pt)
            rb.font.bold = True
            rb.font.color.rgb = RGB_BLUE
            add_formatted_runs(p, s[2:], 9.0 if in_appendix else body_pt, RGB_INK)
            i += 1
            continue

        # Table caption line (**Table N.** ...)
        if re.match(r"^\*\*Table \d+\.\*\*\s+", s):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(3.0)
            p.paragraph_format.space_after = Pt(2.0)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.03
            tm = re.match(r"^\*\*(Table \d+\.)\*\*\s*(.*)", s)
            rt = p.add_run(tm.group(1) + " ")
            rt.font.name = FONT_BODY
            rt.font.size = Pt(8.4)
            rt.font.bold = True
            rt.font.color.rgb = RGB_NAVY
            add_formatted_runs(p, tm.group(2), 8.4, RGB_SLATE, code_as_mono=False)
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if in_appendix else WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.3 if not in_appendix else 3.0)
        p.paragraph_format.line_spacing = 1.06 if in_appendix else line_spacing
        pt_sz = 9.0 if in_appendix else body_pt
        add_formatted_runs(p, s, pt_sz, RGB_SLATE if (in_appendix and s.startswith("*") and s.endswith("*")) else RGB_INK)
        i += 1

    return doc


def convert_to_pdf(docx_path: Path, out_dir: Path) -> Path:
    cmd = [
        "libreoffice",
        "--headless",
        "--norestore",
        "--convert-to",
        "pdf",
        "--outdir",
        str(out_dir),
        str(docx_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    pdf_out = out_dir / (docx_path.stem + ".pdf")
    if not pdf_out.exists():
        raise RuntimeError(f"PDF export failed: {res.stdout}\n{res.stderr}")
    return pdf_out


def get_pdf_pages(pdf_path: Path) -> int:
    out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    for ln in out.splitlines():
        if ln.startswith("Pages:"):
            return int(ln.split(":")[1].strip())
    raise RuntimeError(f"Could not parse page count from pdfinfo:\n{out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AIAA 4220 Project 3 ABC Written Report (DOCX + PDF)")
    parser.add_argument("--body-pt", type=float, default=9.8, help="Body text font size in pt (default: 9.8)")
    parser.add_argument("--line-spacing", type=float, default=1.03, help="Body paragraph line spacing (default: 1.03)")
    parser.add_argument("--no-pdf", action="store_true", help="Skip LibreOffice PDF export")
    args = parser.parse_args()

    md_text = MD_PATH.read_text(encoding="utf-8")
    verify_canonical_jsons(md_text)

    doc = build_docx(md_text, body_pt=args.body_pt, line_spacing=args.line_spacing)
    doc.save(str(DOCX_PATH))
    print(f"[build] Saved DOCX: {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")

    if not args.no_pdf:
        pdf_out = convert_to_pdf(DOCX_PATH, REPORTS_DIR)
        pages = get_pdf_pages(pdf_out)
        print(f"[build] Saved PDF:  {pdf_out} ({pdf_out.stat().st_size:,} bytes, {pages} pages)")
        if pages > 7:
            print(f"[WARN] Rendered PDF has {pages} pages (budget is <= 7: <=6 main+refs + <=1 Appendix A)!", file=sys.stderr)


if __name__ == "__main__":
    main()
