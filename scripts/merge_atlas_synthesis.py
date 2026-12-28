"""Front matter of the brain-wide graph atlas: the synthesis pages take the place of the explanation page.

Takes an atlas PDF (scripts/brain_graph_atlas_pdf.py: cover, explanation, contents, atlas pages, limitations) and the synthesis PDF
(scripts/brain_graph_synthesis.py, pages S1-S6) and writes cover, synthesis pages, contents and atlas pages, without the explanation page.
Atlas pages keep the page numbers printed on them, which the contents page refers to. Needs pypdf (pages are copied from one reader, so
their shared images and fonts are written once).
Run, from the repo root:
    python scripts/merge_atlas_synthesis.py <atlas.pdf> --out <merged.pdf> [--synthesis outputs/brain_graph_atlas/brain_graph_synthesis.pdf]
"""
import argparse
from pathlib import Path
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("atlas"); ap.add_argument("--out", required=True)
    ap.add_argument("--synthesis", default=str(ROOT / "outputs" / "brain_graph_atlas" / "brain_graph_synthesis.pdf")); a = ap.parse_args()
    atlas, syn, out = Path(a.atlas), Path(a.synthesis), Path(a.out)
    if out.resolve() == atlas.resolve(): raise SystemExit("write to a new file, not over the input atlas")
    r, sy, w = PdfReader(str(atlas)), PdfReader(str(syn)), PdfWriter()
    w.add_page(r.pages[0])                                                   # cover
    for pg in sy.pages: w.add_page(pg)                                       # synthesis S1-S6
    for i in range(2, len(r.pages)): w.add_page(r.pages[i])                  # contents onward (the explanation page, 2, is left out)
    tmp = out.with_suffix(".tmp.pdf")
    with open(tmp, "wb") as f: w.write(f)
    tmp.rename(out)
    print(f"{out}: {len(r.pages) - 1 + len(sy.pages)} pages (atlas {len(r.pages)} - 1 explanation page + {len(sy.pages)} synthesis pages)")


if __name__ == "__main__":
    main()
