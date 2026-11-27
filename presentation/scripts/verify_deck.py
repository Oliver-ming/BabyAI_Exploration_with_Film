"""Automated checks on the built ABC deck:
- slide counts (14 core + 1 divider + 10 backup = 25 total) & exact talk time (480 s)
- speaker notes tags & continuous timestamps (0:00 -> 8:00)
- bounds check (zero out-of-bounds shapes)
- embedded GIF integrity (149 frames, 39.6 s)
- decimal number traceability against canonical 4090 JSONs & docs
- scientific-rigor red-line regex audit across slides, notes, and 讲稿与QA准备.md
"""
import io
import json
import re
import glob
from pathlib import Path
from pptx import Presentation
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PPTX_MAIN = ROOT / "AIAA4220_Project3_Presentation.pptx"
PPTX_ABC = ROOT / "AIAA4220_Project3_Presentation_ABC.pptx"
SCRIPT_MD = ROOT / "讲稿与QA准备.md"

prs = Presentation(PPTX_MAIN)
SW, SH = prs.slide_width, prs.slide_height
issues = []

if PPTX_ABC.exists() and PPTX_ABC.read_bytes() != PPTX_MAIN.read_bytes():
    issues.append("AIAA4220_Project3_Presentation_ABC.pptx differs from AIAA4220_Project3_Presentation.pptx")

# ---- 1. Build allowed decimal numbers from canonical JSONs & docs
JSON_DIR = ROOT / "src/remote/json" if (ROOT / "src/remote/json").exists() else ROOT.parent / "reports"
DOCS_DIR = ROOT / "src/remote/docs" if (ROOT / "src/remote/docs").exists() else ROOT.parent / "docs"
allowed = set()
doc_files = (
    glob.glob(str(DOCS_DIR / "*.md"))
    + [
        str(JSON_DIR / "b6_georel_summary.md"),
        str(ROOT / "assets/numbers_abc.json"),
        str(ROOT / "assets/cases_abc.json"),
        str(JSON_DIR / "b5_data_eff_summary.md"),
        str(JSON_DIR / "data_efficiency.csv"),
    ]
)
for fp in doc_files:
    p = Path(fp)
    if p.exists():
        allowed |= set(re.findall(r"\d+\.\d+", p.read_text(encoding="utf-8")))


def walk_floats(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from walk_floats(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk_floats(v)
    elif isinstance(o, float):
        yield o


for fp in glob.glob(str(JSON_DIR / "*.json")) + glob.glob(str(ROOT / "src/hist/*.json")):
    with open(fp, encoding="utf-8") as fh:
        for x in walk_floats(json.load(fh)):
            for nd in (1, 2, 3):
                allowed.add(f"{x:.{nd}f}")
                allowed.add(f"{abs(x):.{nd}f}")
            allowed.add(f"{x * 100:.1f}")
            allowed.add(f"{abs(x) * 100:.1f}")

# Verified canonical metadata / exact constants (versions, arXiv IDs, exact param k-rounding, |alpha_rel|, ddof=1 sqrt(3/2), 95.7% grounding drop, 39.6s GIF)
for extra in (
    "0.0", "0.17", "0.24", "0.3", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0", "1.2", "1.225",
    "1.4.0", "2.15.0", "2.5.4", "3.0", "3.12.3", "3.12.14", "3.2.0", "4.0", "4.3", "4.5",
    "5.1", "5.7", "6.3", "7.3", "16.1", "24.7", "32.3", "39.6", "56.4", "95.7",
    "223.1", "224.7", "225.2", "225.5", "230.4", "1709.07871", "1810.08272", "2501.15270",
    "1.0", "2.0", "3.0", "4.0", "0.58", "0.50", "0.72", "0.62",
):
    allowed.add(extra)

# ---- 2. Locate Backup divider
backup_idx = len(prs.slides) + 1
for idx, sl in enumerate(prs.slides, 1):
    ttl = sl.shapes.title.text_frame.text if sl.shapes.title is not None else ""
    if sl.slide_layout.name == "SECTION_HEADER" or ttl.startswith("Backup slides"):
        backup_idx = idx
        break

core_count = backup_idx - 1
total_slides = len(prs.slides)
if core_count != 14:
    issues.append(f"expected 14 core slides, found {core_count}")
if total_slides != 25:
    issues.append(f"expected 25 total slides (14 core + 1 divider + 10 backup), found {total_slides}")

# ---- 3. Scientific-rigor red-line regex checks
REDLINE_PATTERNS = [
    (r"cannot\s+(?:directly\s+)?compute", "forbidden MLP theoretical impossibility phrase ('cannot compute')"),
    (r"理论上(?:无法|不能)", "forbidden MLP theoretical impossibility claim in Chinese"),
    (r"all\s+single-frame[^\n.;]{0,40}0/3", "forbidden universal 'all single-frame ... 0/3' claim (BC30 4568 = 1/3)"),
    (r"(?:所有|全部|任何)单帧[^\n。；]{0,30}0/3", "forbidden universal single-frame 0/3 claim in Chinese (BC30 4568 = 1/3)"),
    (r"4568[^\n。;]{0,25}BC30[^\n。;]{0,12}0/3", "factual error: BC30 on 4568 is 1/3, not 0/3"),
    (r"BC30[^\n。;]{0,25}4568[^\n。;]{0,12}0/3", "factual error: BC30 on 4568 is 1/3, not 0/3"),
    (r"demo_attention_laws", "stale v2 GIF reference detected"),
    (r"7\.669|7\.67×|1\.005×", "forbidden legacy cross-operator h_mod norm ratio detected"),
]


def check_redlines(text, where):
    for pat, msg in REDLINE_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            issues.append(f"{where}: {msg}")


# ---- 4. Per-slide audit
total_sec = 0
prev_end = "0:00"
gif_found = False

for i, s in enumerate(prs.slides, 1):
    core = i < backup_idx
    n = s.notes_slide.notes_text_frame.text.strip() if s.has_notes_slide else ""
    if not n:
        issues.append(f"slide {i}: missing notes")
    if core:
        m = re.match(r"【讲者 ([ABC])｜(\d+:\d{2})–(\d+:\d{2})｜(\d+)\s*秒】", n)
        if not m:
            issues.append(f"slide {i}: notes lack valid speaker/time tag")
        else:
            st_t, en_t, sec = m.group(2), m.group(3), int(m.group(4))
            if st_t != prev_end:
                issues.append(f"slide {i}: timestamp gap/overlap ({prev_end} -> {st_t})")
            prev_end = en_t
            total_sec += sec

    words, sizes, texts = 0, [], []
    for sh in s.shapes:
        if sh.left is not None and (
            sh.left < 0 or sh.top < 0 or sh.left + sh.width > SW + 10 or sh.top + sh.height > SH + 10
        ):
            issues.append(f"slide {i}: shape '{sh.name}' out of bounds")
        frames = []
        if sh.has_text_frame:
            frames.append(sh.text_frame)
        if sh.has_table:
            frames += [c.text_frame for r in sh.table.rows for c in r.cells]
        for tf in frames:
            for p in tf.paragraphs:
                for r in p.runs:
                    if not r.text.strip():
                        continue
                    sz = r.font.size.pt if r.font.size else None
                    texts.append(r.text)
                    if sz:
                        sizes.append(sz)
                    if core and sz and sz >= 13.5 and sh.shape_type == 17 and not sh.is_placeholder:
                        words += len(r.text.split())
        if sh.shape_type == 13 and sh.image.ext == "gif":
            im = Image.open(io.BytesIO(sh.image.blob))
            nf, dur = 0, 0
            try:
                while True:
                    dur += im.info.get("duration", 0)
                    nf += 1
                    im.seek(im.tell() + 1)
            except EOFError:
                pass
            print(f"slide {i}: embedded GIF {nf} frames, {dur / 1000:.1f} s")
            gif_found = True
            if nf != 149 or abs(dur / 1000.0 - 39.6) > 0.2:
                issues.append(f"slide {i}: expected 149-frame 39.6s GIF, got {nf} frames, {dur / 1000:.1f}s")

    body_min = min([x for x in sizes if x >= 13.5], default=None)
    small = sorted(set(round(x, 1) for x in sizes if x < 13.5))
    print(f"slide {i:2d} | text-box words {words:3d} | min body pt {body_min} | small pt {small}")

    full_slide_text = " ".join(texts) + "\n" + n
    check_redlines(full_slide_text, f"slide {i}")
    if core and re.search(r"229,572|MH-Spatial-Rel", full_slide_text):
        issues.append(f"slide {i}: legacy v2 variant referenced on core slide")

    for t in texts + [n]:
        for num in re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", t):
            if num not in allowed:
                issues.append(f"slide {i}: number {num} not found in canonical reports/JSON")

if total_sec != 480:
    issues.append(f"total talk seconds = {total_sec}, expected exact 480 s")
if prev_end != "8:00":
    issues.append(f"final timestamp = {prev_end}, expected 8:00")
if not gif_found:
    issues.append("missing embedded demo_abc_mainline.gif")

# ---- 5. Audit generated 讲稿与QA准备.md
if SCRIPT_MD.exists():
    md_text = SCRIPT_MD.read_text(encoding="utf-8")
    check_redlines(md_text, "讲稿与QA准备.md")
else:
    issues.append("missing 讲稿与QA准备.md")

print(f"\nSummary: core={core_count} | total={total_slides} | talk={total_sec} s ({prev_end})")
print("\nISSUES:" if issues else "\nNo issues.")
for x in sorted(set(issues)):
    print(" -", x)
if issues:
    raise SystemExit(1)
