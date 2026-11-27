#!/bin/zsh
set -e
cd "$(dirname "$0")"
# Close any stale open PowerPoint window holding an older cached copy
osascript -e 'tell application "Microsoft PowerPoint" to if it is running then quit saving no' >/dev/null 2>&1 || true
rm -f '~$AIAA4220_Project3_Presentation'*.pptx(N)
python3 scripts/make_case_figs.py > /dev/null
python3 scripts/make_plots.py > /dev/null
python3 scripts/make_svg_diagrams.py > /dev/null
python3 build_ppt.py
scripts/export_pdf.sh AIAA4220_Project3_Presentation_ABC.pptx AIAA4220_Project3_Presentation_ABC.pdf
osascript -e 'tell application "Microsoft PowerPoint" to if it is running then quit saving no' >/dev/null 2>&1 || true
rm -f '~$AIAA4220_Project3_Presentation'*.pptx(N)
cp -f AIAA4220_Project3_Presentation_ABC.pdf AIAA4220_Project3_Presentation.pdf
rm -f renders/*.png(N)
pdftoppm -r 110 -png AIAA4220_Project3_Presentation_ABC.pdf renders/slide
ls renders
python3 scripts/make_script_md.py && python3 scripts/verify_deck.py
