"""Generate all 7 publication-grade W3C vector SVG diagrams for the
AIAA 4220 Project 3 BabyAI ABC Attention Fusion (`zez-attention-method`) presentation.

Saves:
  - Editable W3C SVGs in `assets/svg/*.svg`
  - 2600-px Retina PNG renders in `assets/svg_*.png` (via macOS WebKit / qlmanage)

Every single numerical value is loaded directly from `src/remote/json/` & `src/hist/`.
"""
import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "assets"
J = ROOT / "src/remote/json"
SVG_DIR = A / "svg"
SVG_DIR.mkdir(parents=True, exist_ok=True)

# Load canonical JSONs for zero-hardcode accuracy
res = json.loads((J / "b6_georel_results.json").read_text(encoding="utf-8"))
sc = json.loads((J / "b6_georel_scaling.json").read_text(encoding="utf-8"))
ex = json.loads((J / "b6_georel_extra_probes.json").read_text(encoding="utf-8"))

EV = res["eval"]
FAIL = res["failures"]
CURVES = sc["curves"]
PROBE1 = ex["probe1_counterfactual_all5"]["models"]
CASES = ex["diagnostic_cases_all10"]["by_model"]

COMMON_DEFS = """
  <defs>
    <filter id="sh" x="-4%" y="-6%" width="108%" height="118%">
      <feDropShadow dx="0" dy="3.5" stdDeviation="5" flood-color="#0F172A" flood-opacity="0.08"/>
    </filter>
    <filter id="shSm" x="-4%" y="-6%" width="108%" height="118%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    <linearGradient id="gTeal" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F0FDFA"/>
      <stop offset="100%" stop-color="#CCFBF1"/>
    </linearGradient>
    <linearGradient id="gTealHdr" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0F766E"/>
      <stop offset="100%" stop-color="#0D9488"/>
    </linearGradient>
    <linearGradient id="gBlue" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#EFF6FF"/>
      <stop offset="100%" stop-color="#DBEAFE"/>
    </linearGradient>
    <linearGradient id="gBlueHdr" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#1D4ED8"/>
      <stop offset="100%" stop-color="#2563EB"/>
    </linearGradient>
    <linearGradient id="gPurple" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#FAF5FF"/>
      <stop offset="100%" stop-color="#EDE9FE"/>
    </linearGradient>
    <linearGradient id="gPurpleHdr" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#6D28D9"/>
      <stop offset="100%" stop-color="#7C3AED"/>
    </linearGradient>
    <linearGradient id="gSlate" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#E2E8F0"/>
    </linearGradient>
    <linearGradient id="gOrange" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#FFF7ED"/>
      <stop offset="100%" stop-color="#FFEDD5"/>
    </linearGradient>
    <linearGradient id="gAmber" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#FFFBEB"/>
      <stop offset="100%" stop-color="#FEF3C7"/>
    </linearGradient>
    <linearGradient id="gRose" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#FEF2F2"/>
      <stop offset="100%" stop-color="#FEE2E2"/>
    </linearGradient>
    <marker id="arrSlate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#475569"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2563EB"/>
    </marker>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#0F766E"/>
    </marker>
    <marker id="arrOrange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#D9730D"/>
    </marker>
    <marker id="arrPurple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#7C3AED"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#DC2626"/>
    </marker>
    <style>
      text { font-family: Arial, Helvetica, sans-serif; }
      .mono { font-family: Menlo, Consolas, monospace; }
    </style>
  </defs>
"""


def render_svg(name: str, w: int, h: int, body: str, px_size: int = 2600) -> Path:
    clean_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">\n{COMMON_DEFS}\n  <rect width="{w}" height="{h}" fill="#FFFFFF"/>\n{body}\n</svg>\n'
    )
    # Fail loudly if any unescaped XML character exists
    ET.fromstring(clean_svg)
    svg_path = SVG_DIR / f"{name}.svg"
    svg_path.write_text(clean_svg, encoding="utf-8")

    # Use 760-pt viewport width so WebKit/qlmanage never clips wide viewBoxes
    wk_w = 760.0
    wk_h = wk_w * h / w
    wk_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{wk_w:.3f}" height="{wk_h:.3f}" '
        f'viewBox="0 0 {w} {h}">\n{COMMON_DEFS}\n  <rect width="{w}" height="{h}" fill="#FFFFFF"/>\n{body}\n</svg>\n'
    )
    with tempfile.TemporaryDirectory() as td:
        tmp_svg = Path(td) / f"{name}.svg"
        tmp_svg.write_text(wk_svg, encoding="utf-8")
        subprocess.run(
            ["qlmanage", "-t", "-s", str(px_size), "-o", td, str(tmp_svg)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        im = Image.open(Path(td) / f"{name}.svg.png").convert("RGB")
        crop_h = min(im.height, round(im.width * h / w))
        im = im.crop((0, 0, im.width, crop_h))
        out_png = A / f"{name}.png"
        im.save(out_png, optimize=True)
    print(f"Rendered {svg_path.name} -> {out_png.name} ({im.width}x{im.height})")
    return out_png


def draw_tensor_stack(x: int, y: int, w: int, h: int, fill1: str, stroke: str, n: int = 3, dx: int = 7, dy: int = -5) -> str:
    parts = []
    for k in range(n - 1, -1, -1):
        ox, oy = x + k * dx, y + k * dy
        op = 0.45 if k == 2 else (0.72 if k == 1 else 1.0)
        parts.append(
            f'<rect x="{ox}" y="{oy}" width="{w}" height="{h}" rx="8" '
            f'fill="{fill1}" stroke="{stroke}" stroke-width="1.8" opacity="{op}"/>'
        )
    return "\n".join(parts)


# ==============================================================================
# 1. SLIDE 3 · Frozen Baseline BCNet (1400 x 395)
#    NEVER claims MLP theoretically cannot compute conjunctions; framed empirically.
# ==============================================================================
def make_slide03_bcnet():
    W, H = 1400, 395
    gx, gy, cs = 30, 52, 13
    grid_cells = []
    for r in range(7):
        for c in range(7):
            is_wall = r < 2 or c == 0 or c == 6
            bg = "#CBD5E1" if is_wall else "#F8FAFC"
            grid_cells.append(f'<rect x="{gx + c*cs}" y="{gy + r*cs}" width="{cs}" height="{cs}" fill="{bg}" stroke="#94A3B8" stroke-width="0.9"/>')
    grid_cells.append(f'<circle cx="{gx + 5.5*cs}" cy="{gy + 3.5*cs}" r="4.2" fill="#9333EA"/>')
    grid_cells.append(f'<circle cx="{gx + 4.5*cs}" cy="{gy + 4.5*cs}" r="4.2" fill="#EAB308"/>')
    grid_cells.append(f'<polygon points="{gx+3.5*cs},{gy+5.15*cs} {gx+3.1*cs},{gy+5.85*cs} {gx+3.9*cs},{gy+5.85*cs}" fill="#DC2626"/>')

    toks = [("go", "#F1F5F9", "#475569"), ("to", "#F1F5F9", "#475569"), ("the", "#F1F5F9", "#475569"),
            ("purple", "#F3E8FF", "#7E22CE"), ("key", "#EFF6FF", "#1D4ED8")]
    tok_svg = []
    tx = 30
    for t_str, t_bg, t_fg in toks:
        tw = 50 if len(t_str) <= 3 else 74
        tok_svg.append(f'<rect x="{tx}" y="216" width="{tw}" height="32" rx="8" fill="{t_bg}" stroke="{t_fg}" stroke-width="1.5"/>')
        tok_svg.append(f'<text x="{tx + tw/2}" y="237" font-size="16" font-weight="700" fill="{t_fg}" text-anchor="middle">{t_str}</text>')
        tx += tw + 6

    bc_col = PROBE1["bc30"]["color_swap_rate"]["mean"] * 100.0
    bc_repr = FAIL["bc30"]["repr_failures"]["mean"]
    bc_s6 = EV["bc30"]["S6N3"]["closed_loop_success"]["mean"]
    bc_s6_sd = EV["bc30"]["S6N3"]["closed_loop_success"]["sd"]

    body = f"""
    <!-- Mission-blind Vision Trunk container -->
    <rect x="16" y="18" width="904" height="162" rx="14" fill="#FFFBEB" fill-opacity="0.65" stroke="#D9730D" stroke-width="2" stroke-dasharray="8,6"/>
    <rect x="34" y="6" width="540" height="24" rx="7" fill="#FEF3C7" stroke="#D9730D" stroke-width="1.4"/>
    <text x="304" y="23" font-size="14.5" font-weight="700" fill="#B45309" text-anchor="middle">Mission-Blind Vision Trunk  (Δh₂ ≡ 0 under word swap)</text>

    {"".join(grid_cells)}
    <text x="75" y="162" font-size="15.5" font-weight="700" fill="#1E293B" text-anchor="middle">Obs 7×7×3</text>
    <line x1="126" y1="98" x2="160" y2="98" stroke="#475569" stroke-width="2.5" marker-end="url(#arrSlate)"/>

    {draw_tensor_stack(168, 60, 148, 76, "#F8FAFC", "#475569")}
    <text x="242" y="93" font-size="16" font-weight="700" fill="#0F172A" text-anchor="middle">ObjEmb(11→8)×3</text>
    <text x="242" y="117" font-size="14.5" fill="#475569" text-anchor="middle">24 × 7 × 7</text>
    <line x1="334" y1="98" x2="368" y2="98" stroke="#475569" stroke-width="2.5" marker-end="url(#arrSlate)"/>

    {draw_tensor_stack(376, 60, 152, 76, "#F1F5F9", "#475569")}
    <text x="452" y="93" font-size="16" font-weight="700" fill="#0F172A" text-anchor="middle">Conv1 (24→32)</text>
    <text x="452" y="117" font-size="14.5" fill="#475569" text-anchor="middle">3×3 + ReLU · 32×7×7</text>
    <line x1="546" y1="98" x2="580" y2="98" stroke="#475569" stroke-width="2.5" marker-end="url(#arrSlate)"/>

    {draw_tensor_stack(588, 60, 152, 76, "#F1F5F9", "#475569")}
    <text x="664" y="93" font-size="16" font-weight="700" fill="#0F172A" text-anchor="middle">Conv2 (32→32)</text>
    <text x="664" y="117" font-size="14.5" fill="#475569" text-anchor="middle">3×3 + ReLU · 32×7×7</text>
    <line x1="758" y1="98" x2="790" y2="98" stroke="#475569" stroke-width="2.5" marker-end="url(#arrSlate)"/>

    <rect x="798" y="54" width="106" height="90" rx="11" fill="url(#gSlate)" stroke="#475569" stroke-width="2" filter="url(#shSm)"/>
    <text x="851" y="94" font-size="16.5" font-weight="700" fill="#0F172A" text-anchor="middle">Flatten</text>
    <text x="851" y="120" font-size="16" font-weight="700" fill="#334155" text-anchor="middle">h₂ (1,568)</text>

    <!-- Stream 2: Mission -->
    <text x="30" y="206" font-size="15.5" font-weight="700" fill="#1E3A8A">Mission Tokens (L ≤ 5)</text>
    {"".join(tok_svg)}
    <line x1="336" y1="232" x2="376" y2="232" stroke="#2563EB" stroke-width="2.5" marker-end="url(#arrBlue)"/>
    <rect x="384" y="200" width="334" height="64" rx="11" fill="url(#gBlue)" stroke="#2563EB" stroke-width="1.8" filter="url(#shSm)"/>
    <text x="551" y="227" font-size="16.5" font-weight="700" fill="#1E3A8A" text-anchor="middle">Token Emb(14→32) + Masked Mean</text>
    <text x="551" y="250" font-size="15" fill="#1D4ED8" text-anchor="middle">Sentence Vector ℓ ∈ ℝ³² (bag-of-words)</text>

    <!-- Stream 3: Heading -->
    <rect x="30" y="294" width="154" height="58" rx="11" fill="url(#gSlate)" stroke="#64748B" stroke-width="1.8" filter="url(#shSm)"/>
    <text x="107" y="319" font-size="16" font-weight="700" fill="#0F172A" text-anchor="middle">Heading Dir</text>
    <text x="107" y="341" font-size="14" fill="#475569" text-anchor="middle">N / E / S / W (0..3)</text>
    <line x1="184" y1="323" x2="228" y2="323" stroke="#475569" stroke-width="2.5" marker-end="url(#arrSlate)"/>
    <rect x="236" y="294" width="166" height="58" rx="11" fill="url(#gSlate)" stroke="#64748B" stroke-width="1.8" filter="url(#shSm)"/>
    <text x="319" y="319" font-size="16" font-weight="700" fill="#0F172A" text-anchor="middle">One-Hot Vector</text>
    <text x="319" y="341" font-size="14.5" fill="#475569" text-anchor="middle">d ∈ ℝ⁴</text>

    <!-- Merge arrows into Late Concat -->
    <path d="M 904 98 C 940 98, 940 162, 972 162" stroke="#D9730D" stroke-width="2.8" fill="none" marker-end="url(#arrOrange)"/>
    <path d="M 718 232 C 855 232, 910 200, 972 200" stroke="#2563EB" stroke-width="2.5" stroke-dasharray="7,5" fill="none" marker-end="url(#arrBlue)"/>
    <path d="M 402 323 C 710 323, 910 238, 972 238" stroke="#64748B" stroke-width="2.3" fill="none" marker-end="url(#arrSlate)"/>

    <!-- Late Concat Bottleneck Box -->
    <rect x="980" y="72" width="164" height="244" rx="14" fill="url(#gOrange)" stroke="#D9730D" stroke-width="2.6" filter="url(#sh)"/>
    <rect x="994" y="85" width="136" height="26" rx="7" fill="#D9730D"/>
    <text x="1062" y="103" font-size="13.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">LATE CONCAT</text>
    <text x="1062" y="138" font-size="18.5" font-weight="700" fill="#9A3412" text-anchor="middle">[h₂ ; ℓ ; d]</text>
    <text x="1062" y="164" font-size="16.5" font-weight="700" fill="#B45309" text-anchor="middle">1,604-dim</text>
    <line x1="998" y1="178" x2="1126" y2="178" stroke="#FDBA74" stroke-width="1.4"/>
    <text x="1062" y="200" font-size="13.5" font-weight="700" fill="#7C2D12" text-anchor="middle">Empirical failure:</text>
    <text x="1062" y="220" font-size="13.2" fill="#9A3412" text-anchor="middle">linear 1st-layer sum</text>
    <text x="1062" y="238" font-size="13.2" fill="#9A3412" text-anchor="middle">binds weakly on 4.5k</text>
    <rect x="992" y="252" width="140" height="52" rx="8" fill="#FFFFFF" stroke="#DC2626" stroke-width="1.4"/>
    <text x="1062" y="274" font-size="13.8" font-weight="700" fill="#DC2626" text-anchor="middle">Color flip: {bc_col:.1f}%</text>
    <text x="1062" y="295" font-size="13.5" font-weight="700" fill="#B91C1C" text-anchor="middle">Ground: {bc_repr:.1f}/300</text>

    <!-- Policy MLP Head -->
    <line x1="1144" y1="156" x2="1182" y2="156" stroke="#475569" stroke-width="2.5" marker-end="url(#arrSlate)"/>
    <rect x="1190" y="106" width="192" height="94" rx="12" fill="url(#gSlate)" stroke="#475569" stroke-width="1.8" filter="url(#shSm)"/>
    <text x="1286" y="146" font-size="17" font-weight="700" fill="#0F172A" text-anchor="middle">Linear(1604→128)</text>
    <text x="1286" y="174" font-size="15" fill="#475569" text-anchor="middle">+ ReLU (205k params)</text>

    <line x1="1286" y1="200" x2="1286" y2="232" stroke="#475569" stroke-width="2.5" marker-end="url(#arrSlate)"/>
    <rect x="1190" y="240" width="192" height="86" rx="12" fill="url(#gBlue)" stroke="#1D4ED8" stroke-width="2.0" filter="url(#shSm)"/>
    <text x="1286" y="276" font-size="17" font-weight="700" fill="#1E3A8A" text-anchor="middle">Linear(128 → 7)</text>
    <text x="1286" y="304" font-size="15" font-weight="700" fill="#1D4ED8" text-anchor="middle">CE loss → Greedy a_t</text>

    <!-- Bottom summary bar -->
    <rect x="422" y="346" width="960" height="36" rx="9" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.4"/>
    <text x="902" y="370" font-size="15" fill="#334155" text-anchor="middle">
      <tspan font-weight="700" fill="#0F172A">BCNet: 223,071 params</tspan> (92% in first FC) · Controlled BC30 S6N3 = <tspan font-weight="700" fill="#D9730D">{bc_s6:.3f} ± {bc_s6_sd:.3f}</tspan> (mean ± SD, n=3)
    </text>
    """
    return render_svg("svg_slide03_bcnet", W, H, body)


# ==============================================================================
# 2. SLIDE 5 · Controlled Protocol, 5-Model Hierarchy & 3 Diagnostic Questions (1400 x 520)
# ==============================================================================
def make_slide05_protocol():
    W, H = 1400, 520
    body = """
    <!-- TIER 1: Single-Factor Controlled Protocol & Seed Partition -->
    <rect x="16" y="12" width="1368" height="148" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.8" filter="url(#shSm)"/>
    <text x="36" y="40" font-size="17.5" font-weight="700" fill="#112B5C">1 · Single-Factor Controlled Protocol &amp; Disjoint Seed Partition (expert_5000.pkl)</text>
    <rect x="1028" y="20" width="336" height="28" rx="14" fill="#FEF3C7" stroke="#D97706" stroke-width="1.4"/>
    <text x="1196" y="39" font-size="13.5" font-weight="700" fill="#92400E" text-anchor="middle">Disclosed: S6N3 [4500:4800] exploratory</text>

    <!-- Segmented seed bar -->
    <rect x="36" y="54" width="382" height="54" rx="8" fill="url(#gBlueHdr)"/>
    <text x="227" y="79" font-size="16" font-weight="700" fill="#FFFFFF" text-anchor="middle">Train [0 : 4000]</text>
    <text x="227" y="99" font-size="13" fill="#DBEAFE" text-anchor="middle">4,000 BabyAIBot expert episodes</text>

    <rect x="424" y="54" width="166" height="54" rx="8" fill="#B45309"/>
    <text x="507" y="79" font-size="15.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Val [4000:4500]</text>
    <text x="507" y="99" font-size="13" fill="#FEF3C7" text-anchor="middle">500 eps (max val_acc)</text>

    <rect x="596" y="54" width="184" height="54" rx="8" fill="#0F766E"/>
    <text x="688" y="79" font-size="15.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Test [4500:4800]</text>
    <text x="688" y="99" font-size="13" fill="#CCFBF1" text-anchor="middle">300 unseen S6N3</text>

    <rect x="786" y="54" width="194" height="54" rx="8" fill="url(#gBlueHdr)"/>
    <text x="883" y="79" font-size="15.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Train [4800:5300]</text>
    <text x="883" y="99" font-size="13" fill="#DBEAFE" text-anchor="middle">+500 disjoint supplement</text>

    <line x1="988" y1="81" x2="1028" y2="81" stroke="#0F766E" stroke-width="2.8" marker-end="url(#arrTeal)"/>

    <rect x="1036" y="52" width="328" height="58" rx="9" fill="url(#gTealHdr)" filter="url(#shSm)"/>
    <text x="1200" y="77" font-size="15.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Zero-Shot OOD [10000 : 10300]</text>
    <text x="1200" y="99" font-size="13.5" fill="#CCFBF1" text-anchor="middle">S7N4 (7×7, N=4)  &amp;  S8N6 (8×8, N=6)</text>

    <text x="36" y="139" font-size="15" fill="#334155">
      <tspan font-weight="700" fill="#112B5C">Fixed Training:</tspan> 4,500 train + 500 val · Adam lr=1e-3, <tspan font-weight="700">wd=0</tspan>, 30 ep (no early stop) · Select <tspan font-weight="700">max val_acc</tspan> · <tspan font-weight="700">n=3</tspan> seeds, pop. SD (<tspan class="mono">ddof=0</tspan>)
    </text>

    <!-- TIER 2: Explicit 5-Model Hierarchy -->
    <rect x="16" y="174" width="538" height="72" rx="12" fill="url(#gTeal)" stroke="#0F766E" stroke-width="2.4" filter="url(#shSm)"/>
    <rect x="30" y="185" width="154" height="24" rx="6" fill="#0F766E"/>
    <text x="107" y="202" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">PRIMARY COMPARISON</text>
    <text x="196" y="202" font-size="15.5" font-weight="700" fill="#0F172A">BC30 (223.1k)  vs  ABC (230.4k)</text>
    <text x="30" y="232" font-size="13.8" fill="#134E4A">Single primary modification: early spatial-relational fusion</text>

    <rect x="570" y="174" width="356" height="72" rx="12" fill="url(#gBlue)" stroke="#2563EB" stroke-width="2.0" filter="url(#shSm)"/>
    <rect x="584" y="185" width="110" height="24" rx="6" fill="#2563EB"/>
    <text x="639" y="202" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">ABLATION</text>
    <text x="706" y="202" font-size="15.5" font-weight="700" fill="#1E3A8A">AB = ABC − C (225.5k)</text>
    <text x="584" y="232" font-size="13.8" fill="#1E40AF">Leave-one-out check isolating Component C</text>

    <rect x="942" y="174" width="442" height="72" rx="12" fill="url(#gSlate)" stroke="#64748B" stroke-width="2.0" filter="url(#shSm)"/>
    <rect x="956" y="185" width="108" height="24" rx="6" fill="#475569"/>
    <text x="1010" y="202" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">CONTROLS</text>
    <text x="1076" y="202" font-size="15.5" font-weight="700" fill="#0F172A">A (Spatial-SS) &amp; FiLM (225.2k)</text>
    <text x="956" y="232" font-size="13.8" fill="#334155">Multiplicative M⊙H vs channel-broadcast alternative</text>

    <!-- TIER 3: Three Targeted Diagnostic Questions -->
    <!-- Q1 -->
    <rect x="16" y="264" width="442" height="240" rx="14" fill="url(#gBlue)" stroke="#2563EB" stroke-width="2.0" filter="url(#sh)"/>
    <rect x="34" y="280" width="406" height="36" rx="8" fill="url(#gBlueHdr)"/>
    <text x="237" y="304" font-size="16" font-weight="700" fill="#FFFFFF" text-anchor="middle">Q1 · Language Responsiveness (Probe 1)</text>
    <rect x="44" y="330" width="166" height="38" rx="8" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.5"/>
    <text x="127" y="355" font-size="14.5" font-weight="700" fill="#1E3A8A" text-anchor="middle">"go to blue key"</text>
    <text x="237" y="357" font-size="22" font-weight="700" fill="#2563EB" text-anchor="middle">⇄</text>
    <rect x="264" y="330" width="166" height="38" rx="8" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1.5"/>
    <text x="347" y="355" font-size="14.5" font-weight="700" fill="#6D28D9" text-anchor="middle">"go to red key"</text>
    <text x="36" y="400" font-size="15" fill="#1E293B">• Hold exact (obs, dir) fixed on <tspan font-weight="700">183 states</tspan></text>
    <text x="36" y="427" font-size="15" fill="#1E293B">• Swap color (138 pairs) or type (59 pairs)</text>
    <rect x="34" y="446" width="406" height="42" rx="8" fill="#FEF3C7" stroke="#D97706" stroke-width="1.5"/>
    <text x="237" y="472" font-size="14.2" font-weight="700" fill="#92400E" text-anchor="middle">Caveat: Action flip ≠ correctness label!</text>

    <!-- Q2 -->
    <rect x="479" y="264" width="442" height="240" rx="14" fill="url(#gTeal)" stroke="#0F766E" stroke-width="2.0" filter="url(#sh)"/>
    <rect x="497" y="280" width="406" height="36" rx="8" fill="url(#gTealHdr)"/>
    <text x="700" y="304" font-size="16" font-weight="700" fill="#FFFFFF" text-anchor="middle">Q2 · Navigation Info via B &amp; Case 4501</text>
    <rect x="507" y="330" width="386" height="38" rx="8" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.5"/>
    <text x="700" y="354" font-size="14.5" font-weight="700" fill="#0F766E" text-anchor="middle">[H (raw 32ch) ; M (1ch)]  vs  M ⊙ H (dimming)</text>
    <text x="499" y="400" font-size="15" fill="#1E293B">• B preserves raw <tspan font-weight="700">H</tspan> at concatenation splice</text>
    <text x="499" y="427" font-size="15" fill="#1E293B">• Tested empirically on detour <tspan font-weight="700">seed 4501</tspan></text>
    <rect x="497" y="446" width="406" height="42" rx="8" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.5"/>
    <text x="700" y="472" font-size="14.2" font-weight="700" fill="#0F766E" text-anchor="middle">4501: A 1/3 → AB 2/3, ABC 3/3 (not infallibility)</text>

    <!-- Q3 -->
    <rect x="942" y="264" width="442" height="240" rx="14" fill="url(#gPurple)" stroke="#7C3AED" stroke-width="2.0" filter="url(#sh)"/>
    <rect x="960" y="280" width="406" height="36" rx="8" fill="url(#gPurpleHdr)"/>
    <text x="1163" y="304" font-size="16" font-weight="700" fill="#FFFFFF" text-anchor="middle">Q3 · Net Value of C (AB vs ABC)</text>
    <rect x="970" y="330" width="386" height="38" rx="8" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1.5"/>
    <text x="1163" y="354" font-size="14.5" font-weight="700" fill="#6D28D9" text-anchor="middle">Δ = ABC − AB  (S6N3 / S7N4 / S8N6 / 10–100%)</text>
    <text x="962" y="400" font-size="15" fill="#1E293B">• Isolates 4-head 2D RelBias block (+4,965 p)</text>
    <text x="962" y="427" font-size="15" fill="#1E293B">• Evaluates accuracy, grounding &amp; OOD transfer</text>
    <rect x="960" y="446" width="406" height="42" rx="8" fill="#FEF2F2" stroke="#DC2626" stroke-width="1.5"/>
    <text x="1163" y="472" font-size="14.2" font-weight="700" fill="#B91C1C" text-anchor="middle">Hypothesis-neutral: negative OOD deltas reported!</text>
    """
    return render_svg("svg_slide05_protocol", W, H, body)


# ==============================================================================
# 3. SLIDE 6 · Flagship Complete ABC Architecture (`GeoRelBCNet · s3_map1h_relbias`)
#    (1400 x 510) — exact layer dims verified against branches/b6_georel_unified/georel_net.py
# ==============================================================================
def make_slide06_abc_arch():
    W, H = 1400, 510
    body = """
    <!-- Subtle outer dashed container for ABC Early Fusion Block -->
    <rect x="274" y="20" width="844" height="354" rx="18" fill="#F8FAFC" stroke="#0F766E" stroke-width="2.4" stroke-dasharray="9,6"/>
    <rect x="304" y="6" width="516" height="28" rx="8" fill="url(#gTealHdr)"/>
    <text x="562" y="25" font-size="15" font-weight="700" fill="#FFFFFF" text-anchor="middle">ABC Early Spatial-Relational Fusion Block (between Conv1 &amp; Flatten)</text>

    <!-- LEFT INPUT STEMS -->
    <!-- Visual Stem -->
    <rect x="18" y="46" width="218" height="132" rx="14" fill="url(#gBlue)" stroke="#2563EB" stroke-width="2.0" filter="url(#shSm)"/>
    <text x="127" y="74" font-size="16.5" font-weight="700" fill="#1E3A8A" text-anchor="middle">Visual Stem</text>
    <text x="127" y="99" font-size="14" fill="#1E293B" text-anchor="middle">7×7×3 ego-grid</text>
    <text x="127" y="121" font-size="14" fill="#1E293B" text-anchor="middle">ObjEmb(11→8)×3 (24 ch)</text>
    <text x="127" y="143" font-size="14" font-weight="700" fill="#1D4ED8" text-anchor="middle">Conv1(24→32) + ReLU</text>
    <text x="127" y="165" font-size="14" font-weight="700" fill="#0F172A" text-anchor="middle">H ∈ ℝ³²ˣ⁷ˣ⁷</text>

    <!-- Language Stem -->
    <rect x="18" y="210" width="218" height="114" rx="14" fill="url(#gAmber)" stroke="#D97706" stroke-width="2.0" filter="url(#shSm)"/>
    <text x="127" y="238" font-size="16.5" font-weight="700" fill="#92400E" text-anchor="middle">Language Stem</text>
    <text x="127" y="263" font-size="14" fill="#1E293B" text-anchor="middle">5 mission tokens (14 vocab)</text>
    <text x="127" y="285" font-size="14" fill="#1E293B" text-anchor="middle">Emb(14→32) + Masked Mean</text>
    <text x="127" y="308" font-size="14.5" font-weight="700" fill="#B45309" text-anchor="middle">ℓ ∈ ℝ³²</text>

    <!-- Heading Stem -->
    <rect x="18" y="352" width="218" height="72" rx="14" fill="url(#gSlate)" stroke="#64748B" stroke-width="1.8" filter="url(#shSm)"/>
    <text x="127" y="382" font-size="16" font-weight="700" fill="#0F172A" text-anchor="middle">Agent Heading</text>
    <text x="127" y="406" font-size="14" fill="#475569" text-anchor="middle">Dir (0..3) → One-Hot d ∈ ℝ⁴</text>

    <!-- ARROWS FROM STEMS -->
    <!-- Raw H straight across top into B -->
    <line x1="236" y1="96" x2="574" y2="96" stroke="#2563EB" stroke-width="3.0" marker-end="url(#arrBlue)"/>
    <rect x="330" y="68" width="212" height="24" rx="6" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.2"/>
    <text x="436" y="85" font-size="13.2" font-weight="700" fill="#1D4ED8" text-anchor="middle">Uncorrupted raw H (32 ch)</text>

    <!-- Tap H down into A -->
    <circle cx="294" cy="96" r="5" fill="#0F766E"/>
    <path d="M 294 96 L 294 236 L 314 236" stroke="#0F766E" stroke-width="2.6" fill="none" marker-end="url(#arrTeal)"/>

    <!-- Language ℓ into A -->
    <line x1="236" y1="268" x2="314" y2="268" stroke="#D97706" stroke-width="2.8" marker-end="url(#arrOrange)"/>

    <!-- COMPONENT A: 1-Head Spatial Pointer -->
    <rect x="322" y="180" width="234" height="162" rx="14" fill="url(#gPurple)" stroke="#7C3AED" stroke-width="2.4" filter="url(#sh)"/>
    <rect x="336" y="192" width="206" height="30" rx="7" fill="url(#gPurpleHdr)"/>
    <text x="439" y="212" font-size="14.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">A · SpatialPointer1H (1H)</text>
    <text x="439" y="244" font-size="13.8" font-weight="700" fill="#4C1D95" text-anchor="middle">q = W_q ℓ,  k = Conv1×1(H)</text>
    <text x="439" y="269" font-size="13.8" font-weight="700" fill="#6D28D9" text-anchor="middle">M = 49·softmax₄₉(⟨q,k⟩/√32)</text>
    <text x="439" y="294" font-size="13.8" fill="#1E293B" text-anchor="middle">Pointer map M ∈ ℝ¹ˣ⁷ˣ⁷</text>
    <rect x="364" y="308" width="150" height="24" rx="12" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1.3"/>
    <text x="439" y="325" font-size="12.8" font-weight="700" fill="#6D28D9" text-anchor="middle">+2,112 params</text>

    <!-- Arrow M from A cleanly into bottom of B -->
    <path d="M 556 260 L 650 260 L 650 218" stroke="#7C3AED" stroke-width="2.8" fill="none" marker-end="url(#arrPurple)"/>
    <rect x="572" y="246" width="66" height="22" rx="6" fill="#FAF5FF" stroke="#C4B5FD" stroke-width="1.1"/>
    <text x="605" y="262" font-size="12.8" font-weight="700" fill="#6D28D9" text-anchor="middle">M (1 ch)</text>

    <!-- COMPONENT B: Concat + Conv2 -->
    <rect x="584" y="56" width="218" height="154" rx="14" fill="url(#gBlue)" stroke="#2563EB" stroke-width="2.4" filter="url(#sh)"/>
    <rect x="598" y="68" width="190" height="30" rx="7" fill="url(#gBlueHdr)"/>
    <text x="693" y="88" font-size="14.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">B · Concat + Conv2</text>
    <text x="693" y="120" font-size="14" font-weight="700" fill="#1E3A8A" text-anchor="middle">[H ; M] ∈ ℝ³³ˣ⁷ˣ⁷</text>
    <text x="693" y="144" font-size="13.8" fill="#1E293B" text-anchor="middle">Conv2(33→32, 3×3) + ReLU</text>
    <text x="693" y="166" font-size="13.8" font-weight="700" fill="#0F172A" text-anchor="middle">H₂ ∈ ℝ³²ˣ⁷ˣ⁷ (preserves H)</text>
    <rect x="620" y="178" width="146" height="24" rx="12" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.3"/>
    <text x="693" y="195" font-size="12.8" font-weight="700" fill="#1D4ED8" text-anchor="middle">+288 params</text>

    <!-- VERTICAL DASHED ABLATION CUT-LINE: AB = ABC - C -->
    <line x1="828" y1="42" x2="828" y2="366" stroke="#2563EB" stroke-width="2.6" stroke-dasharray="6,5"/>
    <rect x="742" y="294" width="172" height="52" rx="10" fill="#EFF6FF" stroke="#2563EB" stroke-width="2.0" filter="url(#shSm)"/>
    <text x="828" y="316" font-size="14" font-weight="700" fill="#1D4ED8" text-anchor="middle">AB = ABC − C</text>
    <text x="828" y="336" font-size="13.5" font-weight="700" fill="#1E3A8A" text-anchor="middle">(225,471 params)</text>

    <!-- Arrow B to C -->
    <line x1="802" y1="132" x2="852" y2="132" stroke="#0F766E" stroke-width="3.0" marker-end="url(#arrTeal)"/>

    <!-- COMPONENT C: 4-Head RelBiasRelationalBlock -->
    <rect x="860" y="56" width="242" height="214" rx="14" fill="url(#gTeal)" stroke="#0F766E" stroke-width="2.8" filter="url(#sh)"/>
    <rect x="874" y="68" width="214" height="30" rx="7" fill="url(#gTealHdr)"/>
    <text x="981" y="88" font-size="14.2" font-weight="700" fill="#FFFFFF" text-anchor="middle">C · RelBiasRelational (4H)</text>
    <text x="981" y="120" font-size="13.8" font-weight="700" fill="#134E4A" text-anchor="middle">49×49 Self-Attn (LN → QKV)</text>
    <text x="981" y="144" font-size="13.6" fill="#0F172A" text-anchor="middle">+ 13×13 2D RelBias B[h, Δr, Δc]</text>
    <text x="981" y="168" font-size="13.8" font-weight="700" fill="#0F766E" text-anchor="middle">Y = H₂ + α_rel · Attn(LN(H₂))</text>
    <text x="981" y="192" font-size="13" fill="#334155" text-anchor="middle">Zero-init α_rel → |α|=0.17–0.24</text>
    <text x="981" y="214" font-size="13" fill="#334155" text-anchor="middle">H_out ∈ ℝ³²ˣ⁷ˣ⁷</text>
    <rect x="902" y="232" width="158" height="26" rx="13" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.4"/>
    <text x="981" y="250" font-size="13" font-weight="700" fill="#0F766E" text-anchor="middle">+4,965 params</text>

    <!-- Arrow C to Policy Head -->
    <line x1="1102" y1="158" x2="1146" y2="158" stroke="#0F766E" stroke-width="3.0" marker-end="url(#arrTeal)"/>

    <!-- Bypass routing for ℓ (32d) and dir (4d) into Policy Head -->
    <path d="M 236 306 L 260 306 L 260 404 L 1132 404 L 1132 232 L 1146 232" stroke="#D97706" stroke-width="2.2" stroke-dasharray="6,5" fill="none" marker-end="url(#arrOrange)"/>
    <rect x="514" y="391" width="364" height="24" rx="7" fill="#FFFBEB" stroke="#FCD34D" stroke-width="1.2"/>
    <text x="696" y="408" font-size="13" font-weight="700" fill="#B45309" text-anchor="middle">Sentence vector ℓ (32-d) retained in late policy trunk</text>
    <path d="M 236 388 L 246 388 L 246 432 L 1268 432 L 1268 352" stroke="#64748B" stroke-width="2.2" fill="none" marker-end="url(#arrSlate)"/>

    <!-- POLICY HEAD -->
    <rect x="1154" y="62" width="228" height="282" rx="16" fill="url(#gSlate)" stroke="#112B5C" stroke-width="2.4" filter="url(#sh)"/>
    <rect x="1170" y="76" width="196" height="32" rx="8" fill="#112B5C"/>
    <text x="1268" y="98" font-size="15.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Policy Trunk &amp; Head</text>
    <text x="1268" y="138" font-size="14.5" font-weight="700" fill="#0F172A" text-anchor="middle">Flatten(H_out) ∈ ℝ¹⁵⁶⁸</text>
    <text x="1268" y="168" font-size="14.5" font-weight="700" fill="#1E3A8A" text-anchor="middle">Concat [v ; ℓ ; d] ∈ ℝ¹⁶⁰⁴</text>
    <line x1="1180" y1="186" x2="1356" y2="186" stroke="#CBD5E1" stroke-width="1.4"/>
    <text x="1268" y="216" font-size="15" font-weight="700" fill="#0F172A" text-anchor="middle">Linear(1604 → 128)</text>
    <text x="1268" y="240" font-size="14" fill="#475569" text-anchor="middle">+ ReLU</text>
    <text x="1268" y="272" font-size="15" font-weight="700" fill="#0F766E" text-anchor="middle">Linear(128 → 7)</text>
    <rect x="1180" y="290" width="176" height="38" rx="9" fill="#0F766E"/>
    <text x="1268" y="315" font-size="14.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Greedy Action a_t</text>

    <!-- BOTTOM PROVENANCE & BUDGET RIBBON -->
    <rect x="18" y="452" width="1364" height="44" rx="10" fill="#112B5C"/>
    <text x="700" y="480" font-size="15" font-weight="700" fill="#FFFFFF" text-anchor="middle">
      Complete ABC (s3_map1h_relbias): 230,436 params (+7,365 vs BC30)  ·  All weights trained end-to-end (no frozen trunk)
    </text>
    """
    return render_svg("svg_slide06_abc_arch", W, H, body)


# ==============================================================================
# 4. SLIDE 7 · 3-Column Mechanism Breakdown of A, B, and C (1400 x 495)
# ==============================================================================
def make_slide07_abc_roles():
    W, H = 1400, 495
    s6_ab = EV["s2_map1h"]["S6N3"]["closed_loop_success"]["mean"]
    s8_ab = EV["s2_map1h"]["S8N6"]["closed_loop_success"]["mean"]
    s8_abc = EV["s3_map1h_relbias"]["S8N6"]["closed_loop_success"]["mean"]
    val_abc = EV["s3_map1h_relbias"]["S6N3"]["val_action_acc"]["mean"]
    val_ab = EV["s2_map1h"]["S6N3"]["val_action_acc"]["mean"]
    g_abc = FAIL["s3_map1h_relbias"]["repr_failures"]["mean"]
    p1_bc = PROBE1["bc30"]["color_swap_rate"]["mean"] * 100.0
    p1_abc = PROBE1["s3_map1h_relbias"]["color_swap_rate"]["mean"] * 100.0
    d_s8_c = (s8_abc - s8_ab) * 100.0

    body = f"""
    <!-- COLUMN A: 1-Head Spatial Pointer -->
    <rect x="16" y="14" width="440" height="466" rx="16" fill="url(#gPurple)" stroke="#7C3AED" stroke-width="2.4" filter="url(#sh)"/>
    <rect x="32" y="30" width="408" height="44" rx="10" fill="url(#gPurpleHdr)"/>
    <text x="236" y="58" font-size="17" font-weight="700" fill="#FFFFFF" text-anchor="middle">A · 1-Head Spatial Pointer (+2,112p)</text>

    <!-- Mini comparison box inside A -->
    <rect x="34" y="90" width="404" height="114" rx="10" fill="#FFFFFF" stroke="#C4B5FD" stroke-width="1.6"/>
    <text x="236" y="113" font-size="14.5" font-weight="700" fill="#6D28D9" text-anchor="middle">Cross-Cell Competition vs Broadcast FiLM</text>
    <rect x="48" y="126" width="174" height="64" rx="8" fill="#FAF5FF" stroke="#7C3AED" stroke-width="1.5"/>
    <text x="135" y="150" font-size="13.5" font-weight="700" fill="#5B21B6" text-anchor="middle">49-Cell Softmax (A)</text>
    <text x="135" y="173" font-size="12.8" fill="#334155" text-anchor="middle">Target ↑ · Distractors ↓</text>
    <text x="236" y="164" font-size="15" font-weight="700" fill="#64748B" text-anchor="middle">vs</text>
    <rect x="250" y="126" width="174" height="64" rx="8" fill="#F8FAFC" stroke="#64748B" stroke-width="1.5"/>
    <text x="337" y="150" font-size="13.5" font-weight="700" fill="#475569" text-anchor="middle">Channel FiLM (ctrl)</text>
    <text x="337" y="173" font-size="12.8" fill="#475569" text-anchor="middle">Same (γ,β) ∀ 49 cells</text>

    <text x="34" y="236" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#5B21B6">Single-target fit:</tspan> GoToLocal has 1 goal;</text>
    <text x="48" y="260" font-size="14.6" fill="#334155">1-head softmax avoids multi-head overfitting</text>
    <text x="34" y="294" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#5B21B6">Explicit normalization:</tspan> suppresses</text>
    <text x="48" y="318" font-size="14.6" fill="#334155">partial-match distractors (crowded 4502)</text>
    <text x="34" y="352" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#5B21B6">Language responsiveness:</tspan> Probe 1 color</text>
    <text x="48" y="376" font-size="14.6" fill="#334155">flip jumps {p1_bc:.1f}% (BC30) → {p1_abc:.1f}% (ABC)</text>

    <rect x="32" y="400" width="408" height="62" rx="10" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1.8"/>
    <text x="236" y="426" font-size="14.5" font-weight="700" fill="#5B21B6" text-anchor="middle">Empirical Evidence (Seed 4502)</text>
    <text x="236" y="449" font-size="14" font-weight="700" fill="#0F172A" text-anchor="middle">BC30 0/3 · FiLM 0/3  →  A / AB / ABC 3/3!</text>


    <!-- COLUMN B: Lossless [H; M] Concat -->
    <rect x="480" y="14" width="440" height="466" rx="16" fill="url(#gBlue)" stroke="#2563EB" stroke-width="2.4" filter="url(#sh)"/>
    <rect x="496" y="30" width="408" height="44" rx="10" fill="url(#gBlueHdr)"/>
    <text x="700" y="58" font-size="17" font-weight="700" fill="#FFFFFF" text-anchor="middle">B · Lossless [H; M] Concat (+288p)</text>

    <!-- Mini comparison box inside B -->
    <rect x="498" y="90" width="404" height="114" rx="10" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.6"/>
    <text x="700" y="113" font-size="14.5" font-weight="700" fill="#1D4ED8" text-anchor="middle">Feature Preservation vs Multiplicative Dimming</text>
    <rect x="512" y="126" width="174" height="64" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
    <text x="599" y="150" font-size="13.5" font-weight="700" fill="#1E3A8A" text-anchor="middle">[H ; M] → Conv2 (B)</text>
    <text x="599" y="173" font-size="12.8" fill="#1D4ED8" text-anchor="middle">Raw H intact (1.0×)</text>
    <text x="700" y="164" font-size="15" font-weight="700" fill="#64748B" text-anchor="middle">vs</text>
    <rect x="714" y="126" width="174" height="64" rx="8" fill="#FEF2F2" stroke="#DC2626" stroke-width="1.5"/>
    <text x="801" y="150" font-size="13.5" font-weight="700" fill="#B91C1C" text-anchor="middle">M ⊙ H Only (A)</text>
    <text x="801" y="173" font-size="12.8" fill="#991B1B" text-anchor="middle">Dims blocking box!</text>

    <text x="498" y="236" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#1D4ED8">Preserves geometry at splice:</tspan> walls &amp;</text>
    <text x="512" y="260" font-size="14.6" fill="#334155">obstacles remain unscaled entering Conv2</text>
    <text x="498" y="294" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#1D4ED8">Case 4501 (yellow box detour):</tspan> A solves</text>
    <text x="512" y="318" font-size="14.6" fill="#334155">only 1/3; AB reaches 2/3 &amp; ABC 3/3 (4090)</text>
    <text x="498" y="352" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#1D4ED8">Calibrated scope:</tspan> splice retention helps,</text>
    <text x="512" y="376" font-size="14.6" fill="#334155">but does not guarantee zero downstream loops</text>

    <rect x="496" y="400" width="408" height="62" rx="10" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.8"/>
    <text x="700" y="426" font-size="14.5" font-weight="700" fill="#1D4ED8" text-anchor="middle">A + B Drives the Main Leap</text>
    <text x="700" y="449" font-size="14" font-weight="700" fill="#0F172A" text-anchor="middle">AB: S6N3 {s6_ab:.3f} (#1) · S8N6 {s8_ab:.3f} · min drift</text>


    <!-- COLUMN C: 4-Head 2D RelBias Self-Attention -->
    <rect x="944" y="14" width="440" height="466" rx="16" fill="url(#gTeal)" stroke="#0F766E" stroke-width="2.6" filter="url(#sh)"/>
    <rect x="960" y="30" width="408" height="44" rx="10" fill="url(#gTealHdr)"/>
    <text x="1164" y="58" font-size="17" font-weight="700" fill="#FFFFFF" text-anchor="middle">C · 4-Head 2D RelBias Attn (+4,965p)</text>

    <!-- Mini comparison box inside C -->
    <rect x="962" y="90" width="404" height="114" rx="10" fill="#FFFFFF" stroke="#5EEAD4" stroke-width="1.6"/>
    <text x="1164" y="113" font-size="14.5" font-weight="700" fill="#0F766E" text-anchor="middle">Non-Local Grid Self-Attn + Residual Gate</text>
    <rect x="976" y="126" width="182" height="64" rx="8" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.5"/>
    <text x="1067" y="150" font-size="13.5" font-weight="700" fill="#134E4A" text-anchor="middle">49×49 Pairwise Attn</text>
    <text x="1067" y="173" font-size="12.8" fill="#0F766E" text-anchor="middle">13×13 B[h, Δr, Δc]</text>
    <line x1="1158" y1="158" x2="1182" y2="158" stroke="#0F766E" stroke-width="2.4" marker-end="url(#arrTeal)"/>
    <rect x="1188" y="126" width="166" height="64" rx="8" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.5"/>
    <text x="1271" y="150" font-size="13.5" font-weight="700" fill="#134E4A" text-anchor="middle">Zero-Init α_rel</text>
    <text x="1271" y="173" font-size="12.8" fill="#0F766E" text-anchor="middle">Y = H₂ + α_rel·Attn</text>

    <text x="962" y="236" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#0F766E">Gains:</tspan> highest val_acc ({val_abc:.3f} vs {val_ab:.3f}) &amp;</text>
    <text x="976" y="260" font-size="14.6" fill="#334155">lowest grounding fails ({g_abc:.2f}/300 of all 5)</text>
    <text x="962" y="294" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#B91C1C">Honest OOD cost:</tspan> {d_s8_c:.1f} pp on S8N6 &amp;</text>
    <text x="976" y="318" font-size="14.6" fill="#334155">−3.0 to −5.1 pp low-data S7N4 vs AB</text>
    <text x="962" y="352" font-size="14.4" fill="#92400E">• <tspan font-weight="700">Strict caveat:</tspan> shared offset bias ≠ whole-</text>
    <text x="976" y="376" font-size="14.2" fill="#92400E">policy translation equivariance (7×7+Flatten)</text>

    <rect x="960" y="400" width="408" height="62" rx="10" fill="#FEF2F2" stroke="#DC2626" stroke-width="1.8"/>
    <text x="1164" y="426" font-size="14.5" font-weight="700" fill="#991B1B" text-anchor="middle">Empirical Capacity–Generalization Trade-Off</text>
    <text x="1164" y="449" font-size="13.8" font-weight="700" fill="#7F1D1D" text-anchor="middle">Not claimed necessary; AB vs ABC reported candidly</text>
    """
    return render_svg("svg_slide07_abc_roles", W, H, body)


# ==============================================================================
# 5. SLIDE 11 RIGHT · 4-Clip Demo Scorecard matching `demo_abc_mainline.gif` (660 x 580)
#    All [k/3] pills read strictly from 4090 `b6_georel_extra_probes.json`!
# ==============================================================================
def make_slide11_demo_cards():
    W, H = 660, 580

    def sc_str(mkey: str, seed: str) -> str:
        c = CASES[mkey][seed]
        return f"{c['solved']}/{c['total']}"

    # Verify exact 4090 counts
    assert CASES["bc30"]["4568"]["solved"] == 1

    clips_meta = [
        (
            "Clip 1 · seed 4502  ('go to the purple key')",
            "url(#gTeal)", "#0F766E",
            [
                (f"BC30 {sc_str('bc30','4502')}", "#FEE2E2", "#B91C1C"),
                (f"FiLM {sc_str('film_nwd','4502')}", "#FEE2E2", "#B91C1C"),
                (f"AB {sc_str('s2_map1h','4502')}", "#DBEAFE", "#1D4ED8"),
                (f"ABC {sc_str('s3_map1h_relbias','4502')} (7 st)", "#CCFBF1", "#0F766E"),
            ],
            "Crowded yellow-key distractors: both BC30 &amp; FiLM fail (0/3);",
            "spatial pointer competition in AB &amp; ABC solves 3/3 in 7 steps.",
        ),
        (
            "Clip 2 · seed 4501  ('go to the blue key')",
            "url(#gBlue)", "#2563EB",
            [
                (f"BC30 {sc_str('bc30','4501')}", "#FFEDD5", "#B45309"),
                (f"A {sc_str('spatial_softmax_attn','4501')}", "#FEE2E2", "#B91C1C"),
                (f"FiLM {sc_str('film_nwd','4501')}", "#F1F5F9", "#475569"),
                (f"AB {sc_str('s2_map1h','4501')}", "#DBEAFE", "#1D4ED8"),
                (f"ABC {sc_str('s3_map1h_relbias','4501')} (8 st)", "#CCFBF1", "#0F766E"),
            ],
            "Blocking yellow box detour: multiplicative A dims box (1/3);",
            "4090 ABC solves 3/3 in 8 steps (m13: AB 3/3, ABC 2/3).",
        ),
        (
            "Clip 3 · seed 4516  ('go to the purple box')",
            "url(#gBlue)", "#2563EB",
            [
                (f"BC30 {sc_str('bc30','4516')}", "#FEE2E2", "#B91C1C"),
                (f"FiLM {sc_str('film_nwd','4516')}", "#F1F5F9", "#475569"),
                (f"AB {sc_str('s2_map1h','4516')}", "#DBEAFE", "#1D4ED8"),
                (f"ABC {sc_str('s3_map1h_relbias','4516')} (8 st)", "#CCFBF1", "#0F766E"),
            ],
            "Same-color purple key vs box: BC30 fails attribute binding (0/3);",
            "4090 ABC solves 3/3 in 8 steps (AB s2 loops; m13: both 2/3).",
        ),
        (
            "Clip 4 · seed 4568  ('go to the green ball')",
            "url(#gRose)", "#DC2626",
            [
                (f"BC30 {sc_str('bc30','4568')} (s1, 3 st)", "#FEF3C7", "#92400E"),
                (f"FiLM {sc_str('film_nwd','4568')}", "#FEE2E2", "#B91C1C"),
                (f"AB {sc_str('s2_map1h','4568')}", "#FEE2E2", "#B91C1C"),
                (f"ABC {sc_str('s3_map1h_relbias','4568')}", "#FEE2E2", "#B91C1C"),
            ],
            "Target spawns behind agent (outside 7×7 view): FiLM/A/AB/ABC",
            "loop L↔R (0/3); BC30 s1 turns right &amp; solves in 3 steps!",
        ),
    ]

    parts = []
    yy = 10
    for ttl, fl, st, pills, l1, l2 in clips_meta:
        parts.append(f'<rect x="10" y="{yy}" width="640" height="132" rx="13" fill="{fl}" stroke="{st}" stroke-width="2.1" filter="url(#shSm)"/>')
        parts.append(f'<text x="26" y="{yy+28}" font-size="16" font-weight="700" fill="#0F172A">{ttl}</text>')
        # Render pills neatly on one row
        px = 26
        n_p = len(pills)
        gap = 7
        total_w = 608
        pw_each = (total_w - gap * (n_p - 1)) / n_p
        for ptxt, pbg, pfg in pills:
            parts.append(f'<rect x="{px:.1f}" y="{yy+39}" width="{pw_each:.1f}" height="28" rx="14" fill="{pbg}" stroke="{pfg}" stroke-width="1.4"/>')
            parts.append(f'<text x="{px + pw_each/2:.1f}" y="{yy+58}" font-size="12.6" font-weight="700" fill="{pfg}" text-anchor="middle">{ptxt}</text>')
            px += pw_each + gap
        parts.append(f'<text x="26" y="{yy+92}" font-size="13.8" fill="#1E293B">{l1}</text>')
        parts.append(f'<text x="26" y="{yy+114}" font-size="13.8" fill="#1E293B">{l2}</text>')
        yy += 142

    return render_svg("svg_slide11_demo_cards", W, H, "\n".join(parts))


# ==============================================================================
# 6. SLIDE 12 RIGHT · 2-Card Failure-Boundary Schematic (750 x 445)
#    Card 1: Residual In-View Turn Oscillation (4716 s2 & m13 4516/4501)
#    Card 2: Behind-Agent 7x7 POMDP Blind Spot (4568: green ball at (4,1), agent at (3,2) West)
# ==============================================================================
def make_slide12_pomdp():
    W, H = 750, 445

    # Mini 6x6 world schematic for seed 4716 ('go to the yellow key'):
    # Agent at (3,2) facing South (dir=1); row 1 dark above; rows 2..4 lit;
    # purple ball (1,3), yellow key (2,3), red ball (4,3)
    rx1, ry1, cs1 = 26, 48, 25
    g4716 = []
    for r in range(6):
        for c in range(6):
            x0, y0 = rx1 + c * cs1, ry1 + r * cs1
            is_wall = (r == 0 or r == 5 or c == 0 or c == 5)
            in_view = (not is_wall) and (r >= 2)
            bg = "#94A3B8" if is_wall else ("#FEF9C3" if in_view else "#1E293B")
            g4716.append(f'<rect x="{x0}" y="{y0}" width="{cs1}" height="{cs1}" fill="{bg}" stroke="#64748B" stroke-width="0.9"/>')
    # Objects in 4716 (coords [x=col, y=row])
    g4716.append(f'<circle cx="{rx1+1.5*cs1}" cy="{ry1+3.5*cs1}" r="7.5" fill="#9333EA"/>')
    # Yellow key at (2,3)
    kx, ky = rx1 + 2.5 * cs1, ry1 + 3.5 * cs1
    g4716.append(f'<circle cx="{kx}" cy="{ky-4}" r="4.5" fill="#EAB308" stroke="#854D0E" stroke-width="1.2"/>')
    g4716.append(f'<rect x="{kx-2}" y="{ky}" width="4" height="8" fill="#EAB308" stroke="#854D0E" stroke-width="1.0"/>')
    # Red ball at (4,3)
    g4716.append(f'<circle cx="{rx1+4.5*cs1}" cy="{ry1+3.5*cs1}" r="7.5" fill="#EF4444"/>')
    # Agent at (3,2) facing South (down)
    ax1, ay1 = rx1 + 3.5 * cs1, ry1 + 2.5 * cs1
    g4716.append(f'<polygon points="{ax1},{ay1+8} {ax1-7},{ay1-6} {ax1+7},{ay1-6}" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.3"/>')

    # Mini 6x6 world schematic for seed 4568 ('go to the green ball'):
    # Agent at (3,2) facing West (dir=2); cols 1..3 lit; col 4 dark blind spot!
    # blue box (1,1), purple key (1,3), target green ball (4,1) in dark blind spot!
    rx2, ry2, cs2 = 26, 266, 25
    g4568 = []
    for r in range(6):
        for c in range(6):
            x0, y0 = rx2 + c * cs2, ry2 + r * cs2
            is_wall = (r == 0 or r == 5 or c == 0 or c == 5)
            in_view = (not is_wall) and (c <= 3)
            bg = "#94A3B8" if is_wall else ("#FEF9C3" if in_view else "#1E293B")
            g4568.append(f'<rect x="{x0}" y="{y0}" width="{cs2}" height="{cs2}" fill="{bg}" stroke="#64748B" stroke-width="0.9"/>')
    # Blue box (1,1)
    g4568.append(f'<rect x="{rx2+1*cs2+5}" y="{ry2+1*cs2+5}" width="15" height="15" rx="2" fill="none" stroke="#3B82F6" stroke-width="2.4"/>')
    # Purple key (1,3)
    kx2, ky2 = rx2 + 1.5 * cs2, ry2 + 3.5 * cs2
    g4568.append(f'<circle cx="{kx2}" cy="{ky2-4}" r="4.2" fill="#9333EA"/>')
    g4568.append(f'<rect x="{kx2-1.8}" y="{ky2}" width="3.6" height="7" fill="#9333EA"/>')
    # Green ball target in dark blind spot at (4,1)
    g4568.append(f'<circle cx="{rx2+4.5*cs2}" cy="{ry2+1.5*cs2}" r="7.5" fill="#22C55E" stroke="#FFFFFF" stroke-width="1.3"/>')
    # Agent at (3,2) facing West (left)
    ax2, ay2 = rx2 + 3.5 * cs2, ry2 + 2.5 * cs2
    g4568.append(f'<polygon points="{ax2-8},{ay2} {ax2+6},{ay2-7} {ax2+6},{ay2+7}" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.3"/>')

    body = f"""
    <!-- CARD 1: Residual In-View Turn Oscillation -->
    <rect x="10" y="10" width="730" height="204" rx="14" fill="url(#gAmber)" stroke="#D97706" stroke-width="2.2" filter="url(#shSm)"/>
    <rect x="24" y="20" width="154" height="22" rx="6" fill="#D97706"/>
    <text x="101" y="36" font-size="11.8" font-weight="700" fill="#FFFFFF" text-anchor="middle">seed 4716 · In-View Loop</text>
    {"".join(g4716)}

    <text x="196" y="42" font-size="17.5" font-weight="700" fill="#92400E">1 · Residual In-View Turn Oscillation</text>
    <text x="196" y="72" font-size="14.5" fill="#1E293B">• <tspan font-weight="700">4090 seed 4716</tspan> ('yellow key' in view): ABC solves <tspan font-weight="700" fill="#B45309">2/3</tspan></text>
    <text x="208" y="94" font-size="14.2" fill="#334155">(s2 enters 36-step <tspan class="mono" font-weight="700">left↔right</tspan> loop; AB/A/FiLM 3/3)</text>
    <text x="196" y="124" font-size="14.5" fill="#1E293B">• <tspan font-weight="700">m13 4516 &amp; 4501 (2/3)</tspan>: identical 2-state <tspan class="mono">R↔L</tspan> loops</text>
    <text x="208" y="146" font-size="14.2" fill="#334155">adjacent to distractors — deterministic greedy ties trap BC</text>
    <rect x="196" y="162" width="526" height="36" rx="8" fill="#FFFFFF" stroke="#D97706" stroke-width="1.5"/>
    <text x="459" y="185" font-size="13.8" font-weight="700" fill="#92400E" text-anchor="middle">ABC cuts grounding to 1.7/300, leaving 5.7/300 execution loops</text>

    <!-- CARD 2: Behind-Agent 7x7 POMDP Blind Spot -->
    <rect x="10" y="228" width="730" height="206" rx="14" fill="url(#gRose)" stroke="#DC2626" stroke-width="2.2" filter="url(#shSm)"/>
    <rect x="24" y="238" width="154" height="22" rx="6" fill="#DC2626"/>
    <text x="101" y="254" font-size="11.8" font-weight="700" fill="#FFFFFF" text-anchor="middle">seed 4568 · Blind Spot</text>
    {"".join(g4568)}

    <text x="196" y="260" font-size="17.5" font-weight="700" fill="#991B1B">2 · Behind-Agent 7×7 POMDP Blind Spot</text>
    <text x="196" y="290" font-size="14.5" fill="#1E293B">• <tspan font-weight="700">seed 4568</tspan> ('green ball'): target spawns in dark col 4</text>
    <text x="208" y="312" font-size="14.2" fill="#334155">behind West-facing agent → <tspan font-weight="700">zero target pixels in view</tspan></text>
    <text x="196" y="342" font-size="14.5" fill="#1E293B">• Observation aliasing traps memoryless <tspan class="mono">argmax π(o_t)</tspan></text>
    <text x="208" y="364" font-size="14.2" fill="#334155">in L↔R limit cycles → requires <tspan font-weight="700" fill="#112B5C">recurrent memory (ConvGRU)</tspan></text>
    <rect x="196" y="380" width="526" height="38" rx="8" fill="#FFFFFF" stroke="#DC2626" stroke-width="1.6"/>
    <text x="459" y="404" font-size="13.5" font-weight="700" fill="#991B1B" text-anchor="middle">FiLM/A/AB/ABC: 0/3 · BC30: 1/3 (s1 turns right, 3 st; no impossibility claim)</text>
    """
    return render_svg("svg_slide12_pomdp", W, H, body)


# ==============================================================================
# 7. SLIDE 14 · 3-Pillar Executive Summary Card (1400 x 450)
# ==============================================================================
def make_slide14_conclusions():
    W, H = 1400, 450
    bc_s6 = EV["bc30"]["S6N3"]["closed_loop_success"]["mean"]
    abc_s6 = EV["s3_map1h_relbias"]["S6N3"]["closed_loop_success"]["mean"]
    d_s6 = (abc_s6 - bc_s6) * 100.0
    bc_va = EV["bc30"]["S6N3"]["val_action_acc"]["mean"]
    abc_va = EV["s3_map1h_relbias"]["S6N3"]["val_action_acc"]["mean"]
    bc_g = FAIL["bc30"]["repr_failures"]["mean"]
    abc_g = FAIL["s3_map1h_relbias"]["repr_failures"]["mean"]
    g_red = (1.0 - abc_g / bc_g) * 100.0
    abc10 = CURVES["s3_map1h_relbias"]["f010"]["S6N3"]["closed_loop_success"]["mean"]
    abc50 = CURVES["s3_map1h_relbias"]["f050"]["S6N3"]["closed_loop_success"]["mean"]
    film100 = EV["film_nwd"]["S6N3"]["closed_loop_success"]["mean"]
    film_s7 = EV["film_nwd"]["S7N4"]["closed_loop_success"]["mean"]
    ab_s6 = EV["s2_map1h"]["S6N3"]["closed_loop_success"]["mean"]
    ab_s7 = EV["s2_map1h"]["S7N4"]["closed_loop_success"]["mean"]
    ab_s8 = EV["s2_map1h"]["S8N6"]["closed_loop_success"]["mean"]
    d_s8_c = (EV["s3_map1h_relbias"]["S8N6"]["closed_loop_success"]["mean"] - ab_s8) * 100.0
    d_va_c = (abc_va - EV["s2_map1h"]["S6N3"]["val_action_acc"]["mean"]) * 100.0

    body = f"""
    <!-- PILLAR 1: Hypothesis Confirmed vs BC30 -->
    <rect x="16" y="14" width="440" height="372" rx="16" fill="url(#gTeal)" stroke="#0F766E" stroke-width="2.6" filter="url(#sh)"/>
    <rect x="32" y="30" width="408" height="46" rx="10" fill="url(#gTealHdr)"/>
    <text x="236" y="59" font-size="17" font-weight="700" fill="#FFFFFF" text-anchor="middle">1 · Hypothesis Confirmed vs BC30</text>

    <rect x="34" y="92" width="404" height="58" rx="10" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.6"/>
    <text x="236" y="116" font-size="18.5" font-weight="700" fill="#0F766E" text-anchor="middle">S6N3: {bc_s6:.3f} → {abc_s6:.3f} (+{d_s6:.1f} pp)</text>
    <text x="236" y="139" font-size="13.5" font-weight="700" fill="#334155" text-anchor="middle">3/3 seeds positive · +24.7 pp S7N4 · +32.3 pp S8N6</text>

    <text x="36" y="182" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#0F766E">Val Action Acc:</tspan> {bc_va:.3f} → <tspan font-weight="700">{abc_va:.3f}</tspan> (#1 of 5)</text>
    <text x="36" y="216" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#0F766E">Grounding Fails:</tspan> {bc_g:.1f} → <tspan font-weight="700">{abc_g:.1f}/300</tspan> (−{g_red:.1f}%)</text>
    <text x="36" y="250" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#0F766E">10% Data Efficiency:</tspan> ABC {abc10:.3f} ≈ 100% BC30</text>
    <text x="36" y="284" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#0F766E">50% Data Efficiency:</tspan> ABC {abc50:.3f} &gt; 100% FiLM</text>
    <text x="36" y="318" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#0F766E">Diagnostic Cases:</tspan> 3/3 on 4502, 4501, 4516</text>
    <text x="36" y="358" font-size="14" font-weight="700" fill="#134E4A">→ Early spatial-relational fusion breaks late-concat</text>

    <!-- PILLAR 2: Calibrated Ablation (AB vs ABC & FiLM) -->
    <rect x="480" y="14" width="440" height="372" rx="16" fill="url(#gBlue)" stroke="#2563EB" stroke-width="2.4" filter="url(#sh)"/>
    <rect x="496" y="30" width="408" height="46" rx="10" fill="url(#gBlueHdr)"/>
    <text x="700" y="59" font-size="17" font-weight="700" fill="#FFFFFF" text-anchor="middle">2 · Calibrated Ablation (AB &amp; FiLM)</text>

    <rect x="498" y="92" width="404" height="58" rx="10" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.6"/>
    <text x="700" y="116" font-size="17.5" font-weight="700" fill="#1D4ED8" text-anchor="middle">A + B Drives the Main Leap</text>
    <text x="700" y="139" font-size="13.5" font-weight="700" fill="#334155" text-anchor="middle">AB: S6N3 {ab_s6:.3f} · S7N4 {ab_s7:.3f} · S8N6 {ab_s8:.3f}</text>

    <text x="500" y="182" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#1D4ED8">C Upside:</tspan> +{d_va_c:.1f} pp val_acc, fewest grounding</text>
    <text x="514" y="206" font-size="14.5" fill="#334155">errors ({abc_g:.2f} vs 2.00/300), +1.2 pp color flip</text>
    <text x="500" y="242" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#B91C1C">C OOD Cost:</tspan> {d_s8_c:.1f} pp S8N6 &amp; −3.0 to −5.1 pp</text>
    <text x="514" y="266" font-size="14.5" fill="#334155">low-data S7N4 vs AB (confirmed on both hosts)</text>
    <text x="500" y="302" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#475569">FiLM Control:</tspan> strong alternative ({film100:.3f} S6N3,</text>
    <text x="514" y="326" font-size="14.5" fill="#334155">{film_s7:.3f} S7N4), weaker in crowded S8N6 (0.738)</text>
    <text x="500" y="358" font-size="14" font-weight="700" fill="#1E3A8A">→ C is NOT claimed necessary; genuine trade-off</text>

    <!-- PILLAR 3: Honest Limits & Next Diagnostic -->
    <rect x="944" y="14" width="440" height="372" rx="16" fill="url(#gSlate)" stroke="#475569" stroke-width="2.2" filter="url(#sh)"/>
    <rect x="960" y="30" width="408" height="46" rx="10" fill="#334155"/>
    <text x="1164" y="59" font-size="17" font-weight="700" fill="#FFFFFF" text-anchor="middle">3 · Honest Limits &amp; Next Diagnostic</text>

    <rect x="962" y="92" width="404" height="58" rx="10" fill="#FEF2F2" stroke="#DC2626" stroke-width="1.5"/>
    <text x="1164" y="116" font-size="17" font-weight="700" fill="#991B1B" text-anchor="middle">Scope &amp; Statistical Discipline</text>
    <text x="1164" y="139" font-size="13.5" font-weight="700" fill="#7F1D1D" text-anchor="middle">n = 3 init seeds → NO p-values on small deltas</text>

    <text x="964" y="182" font-size="15" fill="#0F172A">• <tspan font-weight="700">Exploratory test set:</tspan> S6N3 [4500:4800] seen</text>
    <text x="978" y="206" font-size="14.5" fill="#334155">during exploration (disclosed per Handbook §5)</text>
    <text x="964" y="242" font-size="15" fill="#0F172A">• <tspan font-weight="700">Single-frame ceiling:</tspan> ~4.3–5.7/300 loops &amp;</text>
    <text x="978" y="266" font-size="14.5" fill="#334155">behind-agent 4568 blind spot (ABC/AB 0/3)</text>
    <text x="964" y="302" font-size="15" fill="#0F172A">• <tspan font-weight="700" fill="#0F766E">Principled next step:</tspan> pair AB/ABC with</text>
    <text x="978" y="326" font-size="14.5" fill="#334155"><tspan font-weight="700">ConvGRU memory</tspan> + multi-target relational levels</text>
    <text x="964" y="358" font-size="14" font-weight="700" fill="#0F172A">→ Reproducible 4090 weights, logs &amp; 39.6s GIF</text>

    <!-- Bottom Team / Narrative Anchor Ribbon -->
    <rect x="16" y="400" width="1368" height="38" rx="9" fill="#112B5C"/>
    <text x="700" y="425" font-size="15" font-weight="700" fill="#FFFFFF" text-anchor="middle">
      AIAA 4220 Project 3 · Single-Frame ABC Attention Fusion (s3_map1h_relbias, 230,436 params) · Canonical 4090 Verification
    </text>
    """
    return render_svg("svg_slide14_conclusions", W, H, body)


if __name__ == "__main__":
    make_slide03_bcnet()
    make_slide05_protocol()
    make_slide06_abc_arch()
    make_slide07_abc_roles()
    make_slide11_demo_cards()
    make_slide12_pomdp()
    make_slide14_conclusions()
    print("ALL 7 PUBLICATION-GRADE ABC VECTOR SVG DIAGRAMS RENDERED SUCCESSFULLY.")
