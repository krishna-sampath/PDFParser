## PDF Structure Analyzer

Analyze a PDF to estimate document structure and extract metrics required by typical parsing assignments:

- **Paragraphs**: count of detected paragraphs
- **Tables**: count and percent with all required info (headers + data rows)
- **Charts**: count and percent with required info (caption/labels/ticks/legend)
- **Sections/Sub-sections**: estimated from heading detection

Single entry point: `analyze_pdf.py`.

### What it uses

- `pdfplumber`: high-fidelity text and table detection
- `PyMuPDF` (pymupdf): page geometry, images, vector drawings, text blocks
- `Pillow` + `pytesseract` (optional): OCR fallback for chart labels when vector/text signals are weak

## Quick start

### Prerequisites

- Python 3.9+ (tested on Python 3.12)
- Linux/macOS/Windows
- Optional: Tesseract OCR binary for tougher chart label recognition

### Setup

```bash
cd /home/sam/Documents/PDFParser
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install pymupdf pdfplumber Pillow pytesseract
```

### Optional: install Tesseract OCR

- Fedora:
```bash
sudo dnf install -y tesseract tesseract-langpack-eng
```

- Debian/Ubuntu:
```bash
sudo apt update && sudo apt install -y tesseract-ocr tesseract-ocr-eng
```

The script uses OCR only if the `tesseract` binary is present.

## Usage

```bash
. .venv/bin/activate
python analyze_pdf.py Test.pdf

# JSON output
python analyze_pdf.py Test.pdf --json

# Optional: cap paragraphs per page (defaults to 2)
python analyze_pdf.py Test.pdf --paragraph-cap-per-page 2
```

Example text output:

```text
File: /home/sam/Documents/PDFParser/Test.pdf
Pages: 5
Paragraphs detected: 10
Tables detected: 15
Tables fully extracted (%): 15 (100.0%)
Charts detected: 5
Charts with required info (%): 4 (80.0%)
Sections identified: 3
Sub-sections identified: 0
```

## How it works (pipeline)

### 1) Load and preflight

- The script opens the PDF via both `pdfplumber` and `PyMuPDF`.
- Character-level info (font size, font name, positions) is gathered; blocks, images, and vector drawings are read via `PyMuPDF`.

### 2) Text lines and paragraphs

- Characters are grouped into lines by y-alignment.
- Each line records max font size and a bold-heuristic.
- Lines are grouped into paragraphs using vertical gaps and indentation change.

### 3) Headings → sections/sub-sections

- Per-document font-size thresholds are computed (90th percentile ≈ H1, 75th ≈ H2).
- Lines above those thresholds (with boldness as a booster) are counted as headings.
- Section/sub-section counts are deduplicated by normalized text to avoid double counting.

### 4) Tables

- `pdfplumber.find_tables()` (with fallback to `extract_tables`) collects table candidates.
- A table is considered “fully extracted” if:
  - The first non-empty row is a header with at least one non-numeric cell, and
  - There is at least one non-empty data row.

### 5) Charts

- Chart candidates are found by combining:
  - Image blocks of sufficient size, and
  - Clusters of vector drawings (dense shapes/lines) within sizeable regions.
- Required information check uses multiple signals around the chart box:
  - Caption/description nearby (matches `Figure|Fig.|Chart`)
  - Axis labels (alphabetic tokens) near left/bottom bands
  - Numeric ticks near axes (cluster of numeric tokens)
  - Legend-like labels in top-right quadrant (multiple short textual labels)
  - Presence of multiple vector shapes inside the chart area
- If these text signals are weak and Tesseract is available, the region is rasterized and OCR is used to search for labels/ticks.

## Interpreting results

- Table completeness: `tables_with_full_info / tables * 100` (safe-divide if no tables)
- Chart completeness: `charts_with_required_info / charts * 100` (safe-divide if no charts)

## Limitations and notes

- Heuristics can over/under-count headings depending on document styles.
- Tables with unusual formatting may not expose headers or data consistently.
- Charts that are purely raster images with minimal labels may still need OCR; quality and DPI matter.
- Scanned PDFs (no embedded text) require OCR across the page, which is out of scope for this script.

## Troubleshooting

- “tesseract: command not found”: install Tesseract (see above). The script runs without it but with less chart-text sensitivity.
- Import errors: ensure the virtual environment is activated and dependencies are installed.
- Very slow OCR: OCR is only used as a fallback on chart regions; if needed, disable OCR by uninstalling Tesseract.

## File overview

- `analyze_pdf.py`: single script with the full pipeline. Use `--json` for machine-readable output.


