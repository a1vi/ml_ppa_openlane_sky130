import fitz  # PyMuPDF
import os
from pathlib import Path

def convert():
    figures_dir = Path(__file__).parent.parent / "figures"
    pdfs = list(figures_dir.glob("*.pdf"))
    print(f"Converting {len(pdfs)} PDFs to PNG using PyMuPDF...")
    
    for pdf in sorted(pdfs):
        png_path = pdf.with_suffix(".png")
        try:
            doc = fitz.open(pdf)
            page = doc.load_page(0)
            pix = page.get_pixmap(dpi=150)
            pix.save(str(png_path))
            print(f"  Saved: {png_path.name}")
            doc.close()
        except Exception as e:
            print(f"  Error {pdf.name}: {e}")
            
    print("Done converting.")

if __name__ == "__main__":
    convert()
