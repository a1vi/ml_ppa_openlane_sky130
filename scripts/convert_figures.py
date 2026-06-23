#!/usr/bin/env python3
"""
Convert PDF figures to PNG for GitHub README display.
Run: python3 scripts/convert_figures.py
Requires: pip install pdf2image
          sudo apt install poppler-utils
"""
import os
from pathlib import Path

def convert():
    try:
        from pdf2image import convert_from_path
    except ImportError:
        print("Install: pip install pdf2image && sudo apt install poppler-utils")
        return

    figures_dir = Path(__file__).parent.parent / "figures"
    pdfs = list(figures_dir.glob("*.pdf"))
    print(f"Converting {len(pdfs)} PDFs to PNG...")

    for pdf in sorted(pdfs):
        png_path = pdf.with_suffix(".png")
        if png_path.exists():
            print(f"  Skip (exists): {png_path.name}")
            continue
        try:
            pages = convert_from_path(str(pdf), dpi=150, first_page=1, last_page=1)
            pages[0].save(str(png_path), "PNG")
            print(f"  Saved: {png_path.name}")
        except Exception as e:
            print(f"  Error {pdf.name}: {e}")

    print("Done.")

if __name__ == "__main__":
    convert()
