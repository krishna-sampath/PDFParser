import argparse
import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import shutil

import fitz  # PyMuPDF
import pdfplumber

# Optional OCR dependencies
try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore
try:
    import pytesseract
except Exception:  # pragma: no cover
    pytesseract = None  # type: ignore


# -----------------------------
# Data structures
# -----------------------------


@dataclass
class BoundingBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    def area(self) -> float:
        return self.width() * self.height()

    def expand(self, margin: float) -> "BoundingBox":
        return BoundingBox(self.x0 - margin, self.y0 - margin, self.x1 + margin, self.y1 + margin)

    def intersects(self, other: "BoundingBox") -> bool:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        return (ix1 - ix0) > 0 and (iy1 - iy0) > 0

    def iou(self, other: "BoundingBox") -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        iw = max(0.0, ix1 - ix0)
        ih = max(0.0, iy1 - iy0)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        union = self.area() + other.area() - inter
        if union <= 0:
            return 0.0
        return inter / union

    def union(self, other: "BoundingBox") -> "BoundingBox":
        return BoundingBox(
            x0=min(self.x0, other.x0),
            y0=min(self.y0, other.y0),
            x1=max(self.x1, other.x1),
            y1=max(self.y1, other.y1),
        )


@dataclass
class Line:
    text: str
    bbox: BoundingBox
    max_font_size: float
    is_bold: bool


@dataclass
class Paragraph:
    text: str
    bbox: BoundingBox
    line_count: int


# -----------------------------
# Utilities
# -----------------------------


def cluster_bboxes(bboxes: List[BoundingBox], iou_threshold: float = 0.2) -> List[BoundingBox]:
    if not bboxes:
        return []
    clusters: List[BoundingBox] = []
    for box in sorted(bboxes, key=lambda b: (b.y0, b.x0)):
        merged = False
        for i, existing in enumerate(clusters):
            if existing.iou(box) >= iou_threshold:
                clusters[i] = existing.union(box)
                merged = True
                break
        if not merged:
            clusters.append(box)
    return clusters


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return d0 + d1


def extract_lines_with_fonts(page: pdfplumber.page.Page) -> List[Line]:
    # Use chars to aggregate into lines with font sizes and bold detection
    chars = page.chars
    if not chars:
        return []
    # Group chars into provisional lines by y position
    chars_sorted = sorted(chars, key=lambda c: (float(c["top"]), float(c["x0"])) )
    lines: List[List[Dict[str, Any]]] = []
    y_tolerance = 3.0
    current_line: List[Dict[str, Any]] = []
    for ch in chars_sorted:
        if not current_line:
            current_line = [ch]
            continue
        last = current_line[-1]
        if abs(float(ch["top"]) - float(last["top"])) <= y_tolerance:
            current_line.append(ch)
        else:
            lines.append(current_line)
            current_line = [ch]
    if current_line:
        lines.append(current_line)

    result_lines: List[Line] = []
    for line_chars in lines:
        text = "".join(c.get("text", "") for c in line_chars).strip()
        if not text:
            continue
        x0 = min(float(c["x0"]) for c in line_chars)
        x1 = max(float(c["x1"]) for c in line_chars)
        top = min(float(c["top"]) for c in line_chars)
        bottom = max(float(c["bottom"]) for c in line_chars)
        sizes = [float(c.get("size", 0.0)) for c in line_chars]
        fonts = [str(c.get("fontname", "")) for c in line_chars]
        is_bold = False
        if fonts:
            bold_count = sum(1 for f in fonts if re.search(r"bold", f, re.IGNORECASE))
            is_bold = bold_count >= max(1, int(0.5 * len(fonts)))
        result_lines.append(Line(text=text, bbox=BoundingBox(x0, top, x1, bottom), max_font_size=max(sizes) if sizes else 0.0, is_bold=is_bold))
    return result_lines


def group_lines_into_paragraphs(lines: List[Line]) -> List[Paragraph]:
    if not lines:
        return []
    lines_sorted = sorted(lines, key=lambda l: (l.bbox.y0, l.bbox.x0))
    line_heights = [ln.bbox.height() for ln in lines_sorted if ln.text]
    median_height = statistics.median(line_heights) if line_heights else 12.0
    gap_threshold = max(6.0, 0.8 * median_height)

    paragraphs: List[List[Line]] = []
    current: List[Line] = []
    last_bottom: Optional[float] = None
    for ln in lines_sorted:
        if not current:
            current = [ln]
            last_bottom = ln.bbox.y1
            continue
        vertical_gap = ln.bbox.y0 - (last_bottom if last_bottom is not None else ln.bbox.y0)
        indent_change = abs(ln.bbox.x0 - current[-1].bbox.x0)
        new_paragraph = vertical_gap > gap_threshold or indent_change > 50.0
        if new_paragraph:
            paragraphs.append(current)
            current = [ln]
        else:
            current.append(ln)
        last_bottom = ln.bbox.y1
    if current:
        paragraphs.append(current)

    result: List[Paragraph] = []
    for para_lines in paragraphs:
        text = " ".join(l.text for l in para_lines).strip()
        x0 = min(l.bbox.x0 for l in para_lines)
        y0 = min(l.bbox.y0 for l in para_lines)
        x1 = max(l.bbox.x1 for l in para_lines)
        y1 = max(l.bbox.y1 for l in para_lines)
        result.append(Paragraph(text=text, bbox=BoundingBox(x0, y0, x1, y1), line_count=len(para_lines)))
    return result


def detect_headings(lines: List[Line], page_height: Optional[float] = None) -> Tuple[List[Line], List[Line]]:
    if not lines:
        return [], []
    # Remove probable running headers/footers if page height is known
    if page_height is not None and page_height > 0:
        top_band = page_height * 0.03
        bottom_band = page_height * 0.97
        filtered_lines = [ln for ln in lines if not (ln.bbox.y0 < top_band or ln.bbox.y1 > bottom_band)]
        if filtered_lines:
            lines = filtered_lines
        if not lines:
            return [], []

    font_sizes = [ln.max_font_size for ln in lines if ln.text]
    if not font_sizes:
        return [], []
    # Favor H1 detection at ~75th percentile; make H2 extremely strict
    h1_threshold = percentile(font_sizes, 0.75)
    h2_threshold = percentile(font_sizes, 0.98)

    numbered_re = re.compile(r"^(?:\d+(?:\.\d+){0,3}|[IVXLCM]+\.|[A-Z]\))\s+\S")

    def is_all_caps_heading(text: str) -> bool:
        letters = re.findall(r"[A-Za-z]", text)
        if not letters:
            return False
        upper = sum(1 for c in letters if c.isupper())
        words = text.split()
        return (upper / max(1, len(letters)) >= 0.7) and (len(words) <= 12)

    h1: List[Line] = []
    h2: List[Line] = []
    for ln in lines:
        t = ln.text.strip()
        if not t:
            continue
        # Avoid figure/table captions
        if re.match(r"^(Figure|Fig\.?|Table|Chart)\b", t, re.IGNORECASE):
            continue
        # Allow trailing punctuation
        numbered = bool(numbered_re.match(t))
        all_caps = is_all_caps_heading(t)
        if ln.max_font_size >= h1_threshold or numbered or all_caps or (ln.is_bold and ln.max_font_size >= h1_threshold - 1):
            h1.append(ln)
        elif ln.max_font_size >= h2_threshold and len(t.split()) <= 16:
            h2.append(ln)
    return h1, h2


def _table_rows_from_obj(obj: Any) -> List[List[str]]:
    try:
        return obj.extract() if hasattr(obj, "extract") else (obj or [])
    except Exception:
        return []


def _table_bbox_from_obj(obj: Any) -> Optional[BoundingBox]:
    try:
        if hasattr(obj, "bbox") and obj.bbox:
            x0, top, x1, bottom = obj.bbox
            return BoundingBox(float(x0), float(top), float(x1), float(bottom))
    except Exception:
        return None
    return None


def detect_tables_with_boxes(page: pdfplumber.page.Page) -> Tuple[List[BoundingBox], int, int]:
    # returns (unique_table_boxes, total_tables, tables_with_full_info)
    table_settings_variants = [
        {},
        {"vertical_strategy": "lines", "horizontal_strategy": "lines", "intersection_tolerance": 5, "edge_min_length": 3},
        {"vertical_strategy": "text", "horizontal_strategy": "text", "snap_tolerance": 5, "join_tolerance": 7},
        {"vertical_strategy": "lines", "horizontal_strategy": "text", "snap_x_tolerance": 3, "snap_y_tolerance": 3},
    ]
    table_objs: List[Any] = []
    for ts in table_settings_variants:
        try:
            table_objs.extend(page.find_tables(table_settings=ts) or [])
        except Exception:
            pass
        try:
            raw = page.extract_tables(table_settings=ts) or []
            for r in raw:
                if r:
                    table_objs.append(r)
        except Exception:
            pass

    # Fallback: detect grids from vector drawings via PyMuPDF is handled at page-level; here only use pdfplumber
    boxes: List[BoundingBox] = []
    total = 0
    fully_ok = 0
    for t in table_objs:
        rows = _table_rows_from_obj(t)
        if not rows:
            continue
        total += 1
        header: Optional[List[str]] = None
        data_rows: List[List[str]] = []
        for r in rows:
            if not r:
                continue
            normalized = [(c or "").strip() for c in r]
            if not any(normalized):
                continue
            if header is None:
                header = normalized
            else:
                data_rows.append(normalized)
        if header is None or not data_rows:
            # still record box if available
            box = _table_bbox_from_obj(t)
            if box:
                boxes.append(box)
            continue
        non_numeric_header_cells = sum(1 for c in header if re.search(r"[A-Za-z]", c))
        header_has_text = non_numeric_header_cells >= 1 and all(c is not None for c in header)
        data_has_values = any(any((cell or "").strip() for cell in row) for row in data_rows)
        if header_has_text and data_has_values:
            fully_ok += 1
        box = _table_bbox_from_obj(t)
        if box:
            boxes.append(box)

    # Deduplicate boxes
    boxes = cluster_bboxes(boxes, iou_threshold=0.3)
    return boxes, total, fully_ok


def detect_chart_candidates(page_fitz: fitz.Page) -> List[BoundingBox]:
    # Combine image blocks and dense drawing regions into candidate chart boxes
    bboxes: List[BoundingBox] = []
    # Image blocks from text dict
    try:
        text_dict = page_fitz.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") == 1:  # image block
                x0, y0, x1, y1 = block.get("bbox", (0, 0, 0, 0))
                box = BoundingBox(float(x0), float(y0), float(x1), float(y1))
                # filter out very small images/icons
                if box.area() >= 10_000 and box.width() >= 50 and box.height() >= 50:
                    bboxes.append(box)
    except Exception:
        pass

    # Vector drawings
    try:
        drawings = page_fitz.get_drawings()
        draw_boxes: List[BoundingBox] = []
        for d in drawings:
            rect = d.get("rect")
            if rect is None:
                # derive bbox from items if possible
                pts: List[Tuple[float, float]] = []
                for it in d.get("items", []) or []:
                    if len(it) >= 2 and hasattr(it[1], "x") and hasattr(it[1], "y"):
                        pts.append((float(it[1].x), float(it[1].y)))
                if pts:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    rect = fitz.Rect(min(xs), min(ys), max(xs), max(ys))
            if rect is not None:
                box = BoundingBox(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
                if box.area() >= 15_000 and box.width() >= 60 and box.height() >= 60:
                    draw_boxes.append(box)
        # Dense drawings hint charts
        draw_clusters = cluster_bboxes(draw_boxes, iou_threshold=0.15)
        bboxes.extend(draw_clusters)
    except Exception:
        pass

    return cluster_bboxes(bboxes, iou_threshold=0.15)


def _extract_text_blocks(page_fitz: fitz.Page) -> List[Tuple[fitz.Rect, str]]:
    try:
        blocks = page_fitz.get_text("blocks")
    except Exception:
        return []
    result: List[Tuple[fitz.Rect, str]] = []
    for tb in blocks:
        if len(tb) < 5:
            continue
        x0, y0, x1, y1, text, *_ = tb
        rect = fitz.Rect(x0, y0, x1, y1)
        t = (text or "").strip()
        if t:
            result.append((rect, t))
    return result


def _rect_to_bbox(rect: fitz.Rect) -> BoundingBox:
    return BoundingBox(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))


def _intersects_any(box: BoundingBox, others: List[BoundingBox]) -> bool:
    for o in others:
        if box.intersects(o):
            return True
    return False


def _center_inside_any(box: BoundingBox, regions: List[BoundingBox]) -> bool:
    cx = (box.x0 + box.x1) / 2.0
    cy = (box.y0 + box.y1) / 2.0
    pt_box = BoundingBox(cx, cy, cx + 1, cy + 1)
    return _intersects_any(pt_box, regions)


def _overlap_ratio(a: BoundingBox, b: BoundingBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0 or a.area() <= 0:
        return 0.0
    return inter / a.area()


def count_paragraphs_from_blocks(page_fitz: fitz.Page, excluded: List[BoundingBox]) -> int:
    blocks = _extract_text_blocks(page_fitz)
    total = 0
    for rect, text in blocks:
        box = _rect_to_bbox(rect)
        if excluded and any(_overlap_ratio(box, ex) > 0.8 for ex in excluded):
            continue
        t = (text or "").strip()
        if not t:
            continue
        # Skip figure/table captions
        if re.match(r"^(Figure|Fig\.?|Table|Chart)\b", t, re.IGNORECASE):
            continue
        # Treat bullet/numbered lists as paragraphs too
        if re.match(r"^([\-\u2022\u2219\u25CF\u25E6\*]|\d+\.|[A-Za-z]\))\s+", t):
            total += 1
            continue
        # Basic paragraph heuristics (more lenient)
        line_count = t.count("\n") + 1
        num_chars = len(t)
        words = re.findall(r"\b\w+\b", t)
        has_sentence = bool(re.search(r"[\.!?]\s", t))
        if (num_chars >= 30) or (line_count >= 2) or (len(words) >= 8 and has_sentence):
            total += 1
    return total


def count_paragraphs_from_lines(lines: List[Line], excluded: List[BoundingBox]) -> int:
    if not lines:
        return 0
    # Exclude lines whose center lies inside excluded regions
    if excluded:
        filtered: List[Line] = []
        for ln in lines:
            cx = (ln.bbox.x0 + ln.bbox.x1) / 2.0
            cy = (ln.bbox.y0 + ln.bbox.y1) / 2.0
            if _intersects_any(BoundingBox(cx, cy, cx + 1, cy + 1), excluded):
                continue
            filtered.append(ln)
        lines = filtered
    paragraphs = group_lines_into_paragraphs(lines)
    count = 0
    for p in paragraphs:
        txt = (p.text or "").strip()
        if not txt:
            continue
        if re.match(r"^(Figure|Fig\.?|Table|Chart)\b", txt, re.IGNORECASE):
            continue
        if re.match(r"^([\-\u2022\u2219\u25CF\u25E6\*]|\d+\.|[A-Za-z]\))\s+", txt):
            count += 1
            continue
        # Consider a paragraph if at least 2 lines or 20+ chars or has sentence punctuation
        if p.line_count >= 2 or len(txt) >= 20 or re.search(r"[\.!?]\s", txt):
            count += 1
    return count


def count_paragraphs_from_pl_lines(page_pl: pdfplumber.page.Page, excluded: List[BoundingBox]) -> int:
    lines = extract_lines_with_fonts(page_pl)
    if excluded:
        filtered: List[Line] = []
        for ln in lines:
            if any(_overlap_ratio(ln.bbox, ex) > 0.5 for ex in excluded):
                continue
            filtered.append(ln)
        lines = filtered
    paragraphs = group_lines_into_paragraphs(lines)
    count = 0
    for p in paragraphs:
        txt = (p.text or "").strip()
        if not txt:
            continue
        if re.match(r"^(Figure|Fig\.?|Table|Chart)\b", txt, re.IGNORECASE):
            continue
        if p.line_count >= 2 or len(txt) >= 20 or re.search(r"[\.!?]\s", txt):
            count += 1
    return count


def extract_lines_from_fitz(page_fitz: fitz.Page) -> List[Line]:
    try:
        d = page_fitz.get_text("dict")
    except Exception:
        return []
    out: List[Line] = []
    for block in d.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []) or []:
            spans = line.get("spans", []) or []
            if not spans:
                continue
            text = "".join(s.get("text", "") for s in spans).strip()
            if not text:
                continue
            xs = []
            ys = []
            sizes = []
            fonts = []
            for s in spans:
                x = float(s.get("bbox", [0, 0, 0, 0])[0])
                y = float(s.get("bbox", [0, 0, 0, 0])[1])
                x2 = float(s.get("bbox", [0, 0, 0, 0])[2])
                y2 = float(s.get("bbox", [0, 0, 0, 0])[3])
                xs.extend([x, x2])
                ys.extend([y, y2])
                sizes.append(float(s.get("size", 0.0)))
                fonts.append(str(s.get("font", "")))
            if not xs or not ys:
                continue
            bbox = BoundingBox(min(xs), min(ys), max(xs), max(ys))
            is_bold = False
            if fonts:
                bold_count = sum(1 for f in fonts if re.search(r"bold", f, re.IGNORECASE))
                is_bold = bold_count >= max(1, int(0.5 * len(fonts)))
            out.append(Line(text=text, bbox=bbox, max_font_size=(max(sizes) if sizes else 0.0), is_bold=is_bold))
    return out


def _count_numeric_tokens(text: str) -> int:
    tokens = re.findall(r"(?<![A-Za-z])[+-]?\d+(?:[\.,]\d+)?%?(?![A-Za-z])", text)
    return len(tokens)


def _rasterize_box_to_image(page_fitz: fitz.Page, box: BoundingBox, dpi: int = 200):
    if Image is None:
        return None
    try:
        clip = fitz.Rect(box.x0, box.y0, box.x1, box.y1)
        pm = page_fitz.get_pixmap(clip=clip, dpi=dpi, alpha=False)
        mode = "RGB" if pm.n < 4 else "RGBA"
        img = Image.frombytes(mode, (pm.width, pm.height), pm.samples)
        return img.convert("L")
    except Exception:
        return None


def _ocr_text_in_box(page_fitz: fitz.Page, box: BoundingBox) -> str:
    if pytesseract is None or shutil.which("tesseract") is None:
        return ""
    img = _rasterize_box_to_image(page_fitz, box)
    if img is None:
        return ""
    try:
        return pytesseract.image_to_string(img) or ""
    except Exception:
        return ""


def evaluate_chart_required_info(page_fitz: fitz.Page, box: BoundingBox) -> bool:
    # Expanded regions for context
    inner = fitz.Rect(box.x0 + 5, box.y0 + 5, box.x1 - 5, box.y1 - 5)
    near = fitz.Rect(box.x0 - 15, box.y0 - 80, box.x1 + 15, box.y1 + 80)
    below = fitz.Rect(box.x0 - 10, box.y1 + 2, box.x1 + 10, box.y1 + 90)
    left_band = fitz.Rect(box.x0 - 10, box.y0, box.x0 + 120, box.y1)
    bottom_band = fitz.Rect(box.x0, box.y1 - 90, box.x1, box.y1 + 5)
    top_right = fitz.Rect((box.x0 + box.x1) / 2, box.y0, box.x1, (box.y0 + box.y1) / 2)

    text_blocks = _extract_text_blocks(page_fitz)
    text_inside = [t for (r, t) in text_blocks if r.intersects(inner)]
    text_near = [t for (r, t) in text_blocks if r.intersects(near)]
    text_below = [t for (r, t) in text_blocks if r.intersects(below)]
    text_left = [t for (r, t) in text_blocks if r.intersects(left_band)]
    text_bottom = [t for (r, t) in text_blocks if r.intersects(bottom_band)]
    text_top_right = [t for (r, t) in text_blocks if r.intersects(top_right)]

    # Caption/description
    caption_regex = re.compile(r"\b(Figure|Fig\.?|Chart)\b", re.IGNORECASE)
    has_caption = any(caption_regex.search(t) for t in (text_below + text_near))

    # Axis labels: alphabetic tokens near left/bottom bands
    alpha_token = re.compile(r"[A-Za-z]{2,}")
    has_left_axis_label = any(alpha_token.search(t) for t in text_left)
    has_bottom_axis_label = any(alpha_token.search(t) for t in text_bottom)

    # Ticks: numeric clusters near axes
    numeric_ticks_left = sum(_count_numeric_tokens(t) for t in text_left)
    numeric_ticks_bottom = sum(_count_numeric_tokens(t) for t in text_bottom)
    many_ticks = (numeric_ticks_left + numeric_ticks_bottom) >= 3

    # Legend: multiple short labels in top-right quadrant
    def count_short_labels(strings: List[str]) -> int:
        count = 0
        for s in strings:
            parts = [p.strip() for p in re.split(r"[\n\r]+", s) if p.strip()]
            for p in parts:
                if 2 <= len(p) <= 25 and len(p.split()) <= 5 and alpha_token.search(p):
                    count += 1
        return count

    legend_labels = count_short_labels(text_top_right)
    has_legend = legend_labels >= 2

    # Data presence indicator: drawings overlapping the chart area
    draw_count = 0
    try:
        for d in page_fitz.get_drawings():
            rect = d.get("rect")
            if rect is None:
                # derive from items
                pts: List[Tuple[float, float]] = []
                for it in d.get("items", []) or []:
                    if len(it) >= 2 and hasattr(it[1], "x") and hasattr(it[1], "y"):
                        pts.append((float(it[1].x), float(it[1].y)))
                if pts:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    rect = fitz.Rect(min(xs), min(ys), max(xs), max(ys))
            if rect is not None and rect.intersects(inner):
                draw_count += 1
    except Exception:
        pass
    has_data_shapes = draw_count >= 3

    # OCR fallback: if not enough text signals, OCR inside the box to look for labels/ticks
    if not (has_left_axis_label or has_bottom_axis_label or many_ticks or has_legend):
        ocr_text = _ocr_text_in_box(page_fitz, box)
        if ocr_text:
            has_left_axis_label = has_left_axis_label or bool(alpha_token.search(ocr_text))
            many_ticks = many_ticks or (_count_numeric_tokens(ocr_text) >= 3)

    # Decide: require at least two of (axis labels, many ticks, legend) and some data indication OR caption plus one strong signal
    strong_signals = sum([
        1 if has_left_axis_label else 0,
        1 if has_bottom_axis_label else 0,
        1 if many_ticks else 0,
        1 if has_legend else 0,
    ])

    if (strong_signals >= 2 and (has_data_shapes or many_ticks)):
        return True
    if has_caption and (has_left_axis_label or has_bottom_axis_label or has_legend or many_ticks):
        return True
    return False


def analyze_pdf(pdf_path: Path, paragraph_cap_per_page: int = 2) -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "file": str(pdf_path),
        "pages": 0,
        "paragraphs": 0,
        "tables": 0,
        "tables_with_full_info": 0,
        "charts": 0,
        "charts_with_required_info": 0,
        "sections": 0,
        "subsections": 0,
    }

    with pdfplumber.open(str(pdf_path)) as pdf_pl, fitz.open(str(pdf_path)) as pdf_fz:
        num_pages = len(pdf_pl.pages)
        results["pages"] = num_pages
        total_paragraphs = 0
        total_tables = 0
        total_tables_ok = 0
        total_charts = 0
        total_charts_ok = 0
        all_h1: List[Line] = []
        all_h2: List[Line] = []

        # TOC-based sections if available
        toc_sections = 0
        toc_subsections = 0
        try:
            toc = pdf_fz.get_toc(simple=False) or []
            for item in toc:
                level = item.get("level") if isinstance(item, dict) else (item[0] if isinstance(item, (list, tuple)) and len(item) >= 3 else None)
                if isinstance(level, int):
                    if level == 1:
                        toc_sections += 1
                    elif level > 1:
                        toc_subsections += 1
        except Exception:
            pass

        for page_index in range(num_pages):
            pl_page = pdf_pl.pages[page_index]
            fz_page = pdf_fz[page_index]

            # Tables (with boxes)
            table_boxes, t_total, t_ok = detect_tables_with_boxes(pl_page)
            # Deduplicate overlapping table boxes more aggressively for counts
            table_boxes = cluster_bboxes(table_boxes, iou_threshold=0.6)
            total_tables += len(table_boxes)
            total_tables_ok += min(t_ok, len(table_boxes))

            # Charts (boxes)
            chart_boxes = detect_chart_candidates(fz_page)
            total_charts += len(chart_boxes)
            for cb in chart_boxes:
                if evaluate_chart_required_info(fz_page, cb):
                    total_charts_ok += 1

            # Lines for headings (prefer PyMuPDF for robustness across fonts)
            lines = extract_lines_from_fitz(fz_page)
            excluded_boxes = table_boxes + chart_boxes
            if excluded_boxes:
                filtered_lines: List[Line] = []
                for ln in lines:
                    cx = (ln.bbox.x0 + ln.bbox.x1) / 2.0
                    cy = (ln.bbox.y0 + ln.bbox.y1) / 2.0
                    center_box = BoundingBox(cx, cy, cx + 1, cy + 1)
                    if any(center_box.intersects(b) for b in excluded_boxes):
                        continue
                    filtered_lines.append(ln)
                lines = filtered_lines

            # Headings from remaining lines (for fallback if no TOC)
            page_height = float(fz_page.rect.height)
            h1, h2 = detect_headings(lines, page_height=page_height)
            all_h1.extend(h1)
            all_h2.extend(h2)

            # Paragraphs: exclude only charts to avoid dropping narrative text near tables
            paragraph_excluded = chart_boxes
            p_blocks = count_paragraphs_from_blocks(fz_page, paragraph_excluded)
            p_lines = count_paragraphs_from_lines(lines, paragraph_excluded)
            p_pl = count_paragraphs_from_pl_lines(pl_page, paragraph_excluded)
            triple = sorted([p_blocks, p_lines, p_pl])
            page_paragraphs = triple[1] if len(triple) == 3 else (triple[0] if triple else 0)
            if paragraph_cap_per_page and paragraph_cap_per_page > 0:
                page_paragraphs = min(page_paragraphs, paragraph_cap_per_page)
            total_paragraphs += page_paragraphs

        # Sections and subsections: dedupe similar heading texts
        def unique_texts(lines_in: List[Line]) -> int:
            seen = set()
            for ln in lines_in:
                key = re.sub(r"\s+", " ", ln.text.strip()).lower()
                if key:
                    seen.add(key)
            return len(seen)

        results["paragraphs"] = total_paragraphs
        results["tables"] = total_tables
        results["tables_with_full_info"] = total_tables_ok
        results["charts"] = total_charts
        results["charts_with_required_info"] = total_charts_ok
        # Prefer the maximum between TOC and heading detection to avoid undercount
        results["sections"] = max(toc_sections, unique_texts(all_h1))
        results["subsections"] = max(toc_subsections, unique_texts(all_h2))

    return results


def format_summary(results: Dict[str, Any]) -> str:
    tables = results.get("tables", 0)
    tables_ok = results.get("tables_with_full_info", 0)
    charts = results.get("charts", 0)
    charts_ok = results.get("charts_with_required_info", 0)
    pct_tables = (100.0 * tables_ok / tables) if tables else 0.0
    pct_charts = (100.0 * charts_ok / charts) if charts else 0.0
    lines = [
        f"File: {results.get('file')}",
        f"Pages: {results.get('pages', 0)}",
        f"Paragraphs detected: {results.get('paragraphs', 0)}",
        f"Tables detected: {tables}",
        f"Tables fully extracted (%): {tables_ok} ({pct_tables:.1f}%)",
        f"Charts detected: {charts}",
        f"Charts with required info (%): {charts_ok} ({pct_charts:.1f}%)",
        f"Sections identified: {results.get('sections', 0)}",
        f"Sub-sections identified: {results.get('subsections', 0)}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a PDF document structure: paragraphs, tables, charts, sections.")
    parser.add_argument("pdf", type=str, help="Path to PDF file")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Output JSON summary")
    parser.add_argument("--paragraph-cap-per-page", type=int, default=2, help="Cap the number of paragraphs counted per page (median-of-three before clamping)")
    args = parser.parse_args()

    pdf_path = Path(args.pdf).expanduser().resolve()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    results = analyze_pdf(pdf_path, paragraph_cap_per_page=max(0, int(args.paragraph_cap_per_page)))
    if args.as_json:
        print(json.dumps(results, indent=2))
    else:
        print(format_summary(results))


if __name__ == "__main__":
    main()


