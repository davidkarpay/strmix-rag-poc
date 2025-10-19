#!/usr/bin/env python3
"""
pdf_ocr_extract.py — Robust PDF text extractor with OCR fallback (macOS-friendly)

Extracts text from PDFs using PyMuPDF (digital text) and falls back to Tesseract OCR
for scanned/image-only pages. Designed to be simple to run on macOS (M1/M2), Linux, or Windows.

Dependencies (install in your virtual environment):
    pip install pymupdf pytesseract Pillow

System dependency for OCR:
    macOS (Homebrew):  brew install tesseract
    Ubuntu/Debian:     sudo apt-get install tesseract-ocr
    Windows (choco):   choco install tesseract

Usage:
    python pdf_ocr_extract.py INPUT.pdf [-o OUTPUT.txt] [--per-page OUT_DIR]
                                        [--lang eng] [--dpi 300]
                                        [--min-text-len 60]
                                        [--force-ocr] [--both]
                                        [--quiet]

Modes:
  - Default (hybrid): Use digital text if present; otherwise perform OCR.
  - --force-ocr: Always use OCR for every page.
  - --both: Combine digital text and OCR output with separators (for auditing).

Outputs:
  - Single text file (-o OUTPUT.txt) OR per-page text files (--per-page OUT_DIR).
  - A summary is printed to stdout (unless --quiet).

Examples:
  # Basic, single file output
  python pdf_ocr_extract.py report.pdf -o report.txt

  # Save each page's text separately
  python pdf_ocr_extract.py report.pdf --per-page out_text_pages

  # Force OCR with Spanish language pack at 400 DPI
  python pdf_ocr_extract.py report.pdf -o report.txt --force-ocr --lang spa --dpi 400
"""

import argparse
import os
import sys
from typing import List, Tuple

try:
    import fitz  # PyMuPDF
except Exception as e:
    print("ERROR: PyMuPDF (fitz) is not installed. Run: pip install pymupdf", file=sys.stderr)
    raise

try:
    import pytesseract
    from PIL import Image
    HAVE_TESS = True
except Exception:
    HAVE_TESS = False

def human_bool(x: bool) -> str:
    return "yes" if x else "no"

def page_text_is_empty(txt: str, min_len: int) -> bool:
    if not txt:
        return True
    # Consider whitespace-only or very short as empty
    if len(txt.strip()) < min_len:
        return True
    return False

def ocr_page(page, dpi: int, lang: str) -> str:
    """Render a PDF page to an image and run Tesseract OCR."""
    # Render high-res pixmap for better OCR
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)  # scale from 72 dpi
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    text = pytesseract.image_to_string(img, lang=lang)
    return text or ""

def extract_pdf_with_ocr(
    pdf_path: str,
    min_text_len: int = 60,
    dpi: int = 300,
    lang: str = "eng",
    force_ocr: bool = False,
    both: bool = False,
    quiet: bool = False,
) -> Tuple[List[str], List[int]]:
    """
    Returns:
        (pages_text, ocr_pages)
        pages_text: list of text per page (in order)
        ocr_pages: list of 1-based page numbers that were OCR'd
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Not found: {pdf_path}")

    doc = fitz.open(pdf_path)
    pages_out: List[str] = []
    ocr_pages: List[int] = []

    for i, page in enumerate(doc, start=1):
        digital = page.get_text("text") or ""
        need_ocr = force_ocr or page_text_is_empty(digital, min_text_len)

        if need_ocr and not HAVE_TESS:
            if not quiet:
                print(f"[WARN] Page {i}: needs OCR but pytesseract/Tesseract not available. Using digital text (may be empty).", file=sys.stderr)
            ocr_text = ""
        elif need_ocr:
            ocr_text = ocr_page(page, dpi=dpi, lang=lang)
            ocr_pages.append(i)
        else:
            ocr_text = ""

        if both:
            combined = []
            combined.append("----- BEGIN DIGITAL TEXT -----\n")
            combined.append(digital.strip() + "\n")
            combined.append("----- END DIGITAL TEXT -----\n")
            if ocr_text:
                combined.append("----- BEGIN OCR TEXT -----\n")
                combined.append(ocr_text.strip() + "\n")
                combined.append("----- END OCR TEXT -----\n")
            pages_out.append("".join(combined))
        else:
            # Hybrid: prefer digital if present; else OCR
            chosen = digital if (not page_text_is_empty(digital, min_text_len) and not force_ocr) else ocr_text
            pages_out.append(chosen)

    return pages_out, ocr_pages

def write_output_single(pages: List[str], out_path: str):
    dirn = os.path.dirname(os.path.abspath(out_path))
    if dirn:
        os.makedirs(dirn, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, text in enumerate(pages, start=1):
            f.write(f"\n\n===== PAGE {idx} =====\n")
            f.write(text or "")

def write_output_per_page(pages: List[str], out_dir: str, base: str):
    os.makedirs(out_dir, exist_ok=True)
    for idx, text in enumerate(pages, start=1):
        fname = f"{os.path.splitext(os.path.basename(base))[0]}_p{idx:04d}.txt"
        path = os.path.join(out_dir, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text or "")

def main():
    ap = argparse.ArgumentParser(description="Extract text from PDF with OCR fallback (Tesseract).")
    ap.add_argument("pdf", help="Path to the input PDF.")
    ap.add_argument("-o", "--output", help="Path to single output text file.")
    ap.add_argument("--per-page", dest="per_page", help="Directory to write per-page text files instead of a single file.")
    ap.add_argument("--lang", default="eng", help="Tesseract language (default: eng).")
    ap.add_argument("--dpi", type=int, default=300, help="Rasterization DPI for OCR (default: 300).")
    ap.add_argument("--min-text-len", type=int, default=60, help="Min length of digital text to consider a page 'non-empty' (default: 60).")
    ap.add_argument("--force-ocr", action="store_true", help="Force OCR for every page.")
    ap.add_argument("--both", action="store_true", help="Write digital text and OCR text together (for auditing).")
    ap.add_argument("--quiet", action="store_true", help="Reduce console output.")
    args = ap.parse_args()

    if not args.output and not args.per_page:
        # default single-file output next to the PDF
        args.output = os.path.splitext(args.pdf)[0] + ".txt"

    if not HAVE_TESS and (args.force_ocr or args.both):
        print("[WARN] pytesseract/Tesseract not available; install it for OCR.\n"
              "       macOS: brew install tesseract\n"
              "       Linux: sudo apt-get install tesseract-ocr\n"
              "       Windows: choco install tesseract", file=sys.stderr)

    pages, ocr_pages = extract_pdf_with_ocr(
        args.pdf,
        min_text_len=args.min_text_len,
        dpi=args.dpi,
        lang=args.lang,
        force_ocr=args.force_ocr,
        both=args.both,
        quiet=args.quiet,
    )

    if args.per_page:
        write_output_per_page(pages, args.per_page, args.pdf)
        out_desc = f"per-page text files in {args.per_page}"
    else:
        write_output_single(pages, args.output)
        out_desc = args.output

    if not args.quiet:
        print("----------- SUMMARY -----------")
        print(f"PDF:           {args.pdf}")
        print(f"Output:        {out_desc}")
        print(f"Tesseract:     {human_bool(HAVE_TESS)}")
        print(f"Force OCR:     {human_bool(args.force_ocr)}")
        print(f"Both modes:    {human_bool(args.both)}")
        print(f"DPI:           {args.dpi}")
        print(f"OCR language:  {args.lang}")
        print(f"Total pages:   {len(pages)}")
        print(f"OCR'd pages:   {len(ocr_pages)} -> {ocr_pages if ocr_pages else '[]'}")
        print("-------------------------------")

if __name__ == "__main__":
    main()
