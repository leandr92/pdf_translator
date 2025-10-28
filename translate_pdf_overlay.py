#!/usr/bin/env python3
import argparse
import sys
import os
import time
import io
from typing import Dict, Tuple
def contains_cjk(text: str) -> bool:
    """Return True if the string contains any CJK (Chinese) characters / punctuation.
    This is a lightweight offline detector to gate translation strictly to Chinese text.
    """
    for ch in text:
        cp = ord(ch)
        if (
            0x4E00 <= cp <= 0x9FFF   # CJK Unified Ideographs
            or 0x3400 <= cp <= 0x4DBF  # CJK Ext A
            or 0x20000 <= cp <= 0x2A6DF  # CJK Ext B
            or 0x2A700 <= cp <= 0x2B73F  # CJK Ext C
            or 0x2B740 <= cp <= 0x2B81F  # CJK Ext D
            or 0x2B820 <= cp <= 0x2CEAF  # CJK Ext E
            or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
            or 0x2F800 <= cp <= 0x2FA1F  # CJK Compatibility Ideographs Supplement
            or 0x3000 <= cp <= 0x303F  # CJK punctuation
            or 0xFF00 <= cp <= 0xFFEF  # full-width forms
        ):
            return True
    return False

try:
    import fitz  # PyMuPDF
except Exception as e:
    print("[error] PyMuPDF (pymupdf) is not installed:", e, file=sys.stderr)
    sys.exit(1)

try:
    from deep_translator import GoogleTranslator
except Exception as e:
    print("[error] deep-translator is not installed:", e, file=sys.stderr)
    sys.exit(1)

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = ImageDraw = ImageFont = None  # Pillow is optional; used for image fallback

# Optional: ReportLab for robust Unicode TTF embedding when drawing overlay as separate PDF
try:
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
except Exception:
    rl_canvas = None
    pdfmetrics = None
    TTFont = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Translate text in a PDF and overlay Russian text in place.")
    p.add_argument("input", help="Input PDF path")
    p.add_argument("output", help="Output PDF path")
    p.add_argument("--source", default="auto", help="Source language code (default: auto)")
    p.add_argument("--target", default="ru", help="Target language code (default: ru)")
    p.add_argument("--font", default=os.path.join("fonts", "DejaVuSans.ttf"), help="Path to a TTF font that supports Cyrillic")
    p.add_argument("--min-font-size", type=float, default=6.0, help="Minimum font size to try when fitting text")
    p.add_argument("--max-font-scale", type=float, default=1.0, help="Scale factor applied to original font size for initial guess")
    p.add_argument("--padding", type=float, default=0.7, help="Padding (points) around original line rect when drawing background and text")
    p.add_argument("--rate-limit", type=float, default=0.0, help="Optional sleep seconds between translation calls")
    p.add_argument("--pages", default=None, help="Optional page range like 1-3,5 (1-based). Default: all pages")
    p.add_argument("--cache", default="translation_cache_ru.json", help="Path to JSON cache file for translations")
    p.add_argument(
        "--mode",
        choices=["overlay", "replace"],
        default="overlay",
        help="overlay: draw translation without hiding original; replace: white-out and draw only translation",
    )
    p.add_argument("--offset-x", type=float, default=0.0, help="Translation X offset in points (positive: right)")
    p.add_argument("--offset-y", type=float, default=0.0, help="Translation Y offset in points (positive: down)")
    return p.parse_args()


def parse_page_selection(sel: str, page_count: int) -> set:
    """Parse a selection string like '1-3,5' into a set of 0-based page indices."""
    if not sel:
        return set(range(page_count))
    result = set()
    parts = sel.split(",")
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            try:
                start = max(1, int(a))
                end = min(page_count, int(b))
            except ValueError:
                continue
            if start <= end:
                result.update(range(start - 1, end))
        else:
            try:
                idx = int(part)
                if 1 <= idx <= page_count:
                    result.add(idx - 1)
            except ValueError:
                continue
    return result


def avg_span_fontsize(line: dict) -> float:
    sizes = [s.get("size", 10.0) for s in line.get("spans", []) if s.get("text")]
    if not sizes:
        return 10.0
    return sum(sizes) / len(sizes)


def line_bbox(line: dict) -> Tuple[float, float, float, float]:
    xs0, ys0, xs1, ys1 = [], [], [], []
    for s in line.get("spans", []):
        bbox = s.get("bbox")
        if not bbox:
            continue
        x0, y0, x1, y1 = bbox
        xs0.append(x0)
        ys0.append(y0)
        xs1.append(x1)
        ys1.append(y1)
    if not xs0:
        # fallback to line bbox if present
        bbox = line.get("bbox", (0, 0, 0, 0))
        return tuple(bbox)
    return min(xs0), min(ys0), max(xs1), max(ys1)


def ensure_font(font_path: str):
    if not os.path.isfile(font_path):
        raise FileNotFoundError(
            f"Font file not found: {font_path}. Provide a TTF font supporting Cyrillic with --font."
        )


def translate_pdf(
    input_path: str,
    output_path: str,
    source_lang: str,
    target_lang: str,
    font_path: str,
    min_font_size: float,
    max_font_scale: float,
    padding: float,
    rate_limit: float,
    page_selection: set | None,
    cache_path: str | None = None,
    mode: str = "overlay",
    offset_x: float = 0.0,
    offset_y: float = 0.0,
):
    # Keep font path for environments where external TTFs work,
    # but prefer reusing a Unicode font embedded in the PDF to avoid
    # missing glyphs / question marks in some viewers.
    ensure_font(font_path)
    translator = GoogleTranslator(source=source_lang, target=target_lang)
    cache: Dict[str, str] = {}
    # Load existing cache if provided
    if cache_path and os.path.isfile(cache_path):
        try:
            import json
            with open(cache_path, 'r', encoding='utf-8') as fh:
                cache.update(json.load(fh))
        except Exception:
            pass

    doc = fitz.open(input_path)
    try:
        if page_selection is None:
            page_selection = set(range(len(doc)))

        for pno in range(len(doc)):
            if pno not in page_selection:
                continue
            page = doc[pno]
            text_dict = page.get_text("dict")

            # Pick an embedded font alias that supports Unicode (Type0 / Identity-H)
            page_fonts = page.get_fonts()
            embedded_alias = None
            # Prefer MicrosoftYaHei if available – it exists in this file and supports Cyrillic
            for xref, subtype, ftype, fname, alias, enc in page_fonts:
                if ftype == 'Type0' and ('Identity' in str(enc)):
                    if 'MicrosoftYaHei' in fname:
                        embedded_alias = alias
                        break
                    if not embedded_alias:
                        embedded_alias = alias

            # Heuristic: if page appears to have no text, skip (likely scanned).
            has_text = False
            for b in text_dict.get("blocks", []):
                if b.get("type") == 0:
                    for l in b.get("lines", []):
                        for s in l.get("spans", []):
                            if s.get("text", "").strip():
                                has_text = True
                                break
                        if has_text:
                            break
                if has_text:
                    break

            if not has_text:
                print(f"[warn] Page {pno+1}: no selectable text detected (skipped).", file=sys.stderr)
                continue

            # First pass: collect all unique, non-empty Chinese (CJK) line strings on this page
            to_translate = []
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(s.get("text", "") for s in spans).strip()
                    if not line_text:
                        continue
                    # Only translate Chinese: skip if the line has no CJK characters
                    if not contains_cjk(line_text):
                        continue
                    if line_text not in cache and line_text not in to_translate:
                        to_translate.append(line_text)

            # Batch translate to reduce network overhead
            if to_translate:
                try:
                    # Deep-translator supports translate_batch
                    batch_size = 50
                    for i in range(0, len(to_translate), batch_size):
                        chunk = to_translate[i : i + batch_size]
                        results = translator.translate_batch(chunk)
                        for src, dst in zip(chunk, results):
                            cache[src] = dst or src
                        if rate_limit > 0:
                            time.sleep(rate_limit)
                except Exception as te:
                    # Fallback to per-line translate if batch fails
                    print(
                        f"[warn] Batch translation failed on page {pno+1}: {te} — falling back to per-line.",
                        file=sys.stderr,
                    )
                    for src in to_translate:
                        try:
                            cache[src] = translator.translate(src) or src
                            if rate_limit > 0:
                                time.sleep(rate_limit)
                        except Exception:
                            cache[src] = src

            # Collect draw operations to render via ReportLab overlay (keeps text as text with embedded TTF)
            overlay_items = []  # list of dict(rect, text, size, rotate)
            redact_rects = []   # rectangles to truly remove original text in replace-mode
            # Draw operations directly on base page using embedded font alias when possible
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue  # not text
                for line in block.get("lines", []):
                    # Compose the line text from spans
                    spans = line.get("spans", [])
                    line_text = "".join(s.get("text", "") for s in spans).strip()
                    if not line_text:
                        continue
                    # Only act on Chinese lines
                    if not contains_cjk(line_text):
                        continue

                    # Fetch from cache (already translated in batch or earlier)
                    translated = cache.get(line_text, line_text)

                    # Determine bbox for the whole line
                    x0, y0, x1, y1 = line_bbox(line)
                    rect = fitz.Rect(x0 - padding, y0 - padding, x1 + padding, y1 + padding)
                    if offset_x or offset_y:
                        rect = fitz.Rect(rect.x0 + offset_x, rect.y0 + offset_y, rect.x1 + offset_x, rect.y1 + offset_y)

                    # Decide rotation: many engineering drawings rotate labels 90°.
                    # Heuristic: if the bbox is much taller than wide, rotate text 90.
                    w = max(1e-3, rect.width)
                    h = max(1e-3, rect.height)
                    rotate_deg = 90 if (h / w) > 2.0 else 0

                    # Replace mode: schedule a redaction (removes text from content stream)
                    if mode == "replace":
                        redact_rects.append(rect)

                    # Determine initial font size guess based on original spans
                    original_avg_size = avg_span_fontsize(line)
                    init_size = max(min_font_size, original_avg_size * max_font_scale)

                    if mode == "overlay":
                        # Queue drawing onto overlay with extended width
                        new_x1 = min(page.rect.x1 - 5, rect.x0 + max(rect.width * 3.0, 200))
                        sz = max(min_font_size, original_avg_size)
                        extra_h = max(sz * 1.4, 2)
                        orect = fitz.Rect(rect.x0, rect.y0, new_x1, rect.y1 + extra_h)
                        overlay_items.append({
                            'rect': orect,
                            'text': translated,
                            'size': sz,
                            'rotate': rotate_deg,
                        })
                    else:
                        # Replace mode: fit text inside rect, single pass sizing.
                        # For tiny header lines near the bottom, expand the box to keep font readable.
                        if (page.rect.height - rect.y1) < 120 and rect.height <= 13.5 and rotate_deg == 0:
                            page_w = page.rect.width
                            new_x1 = min(page.rect.x1 - 5, rect.x0 + max(rect.width * 4.0, 220))
                            extra_h = max(original_avg_size * 1.6, 6)
                            rect = fitz.Rect(rect.x0, rect.y0, new_x1, rect.y1 + extra_h)

                        avail = rect.width
                        try:
                            text_w_at_init = max(
                                1e-3,
                                fitz.get_text_length(translated, fontsize=init_size, fontfile=font_path),
                            )
                        except Exception:
                            text_w_at_init = 1e-3

                        scale = min(1.0, avail / text_w_at_init)
                        sz = max(min_font_size, init_size * scale)

                        overlay_items.append({
                            'rect': rect,
                            'text': translated,
                            'size': sz,
                            'rotate': rotate_deg,
                        })

            # If in replace-mode, apply redactions now to physically remove original text
            if redact_rects:
                for r in redact_rects:
                    page.add_redact_annot(r, fill=(1, 1, 1))
                try:
                    page.apply_redactions()
                except Exception:
                    # Fallback to simple white rectangles if redaction not available
                    for r in redact_rects:
                        page.draw_rect(r, color=(1, 1, 1), fill=(1, 1, 1))

            # Build overlay PDF page with ReportLab to ensure Unicode font embedding
            if rl_canvas and pdfmetrics and TTFont and os.path.isfile(font_path) and overlay_items:
                buf = io.BytesIO()
                c = rl_canvas.Canvas(buf, pagesize=(page.rect.width, page.rect.height))
                font_name = "OverlayFont"
                try:
                    pdfmetrics.registerFont(TTFont(font_name, font_path))
                except Exception:
                    font_name = "Helvetica"
                for it in overlay_items:
                    r = it['rect']
                    txt = it['text']
                    sz = it['size']
                    rot = it['rotate']
                    # Adjust font-size to fit width
                    try:
                        sw = pdfmetrics.stringWidth(txt, font_name, sz)
                        avail = max(1.0, r.width)
                        if sw > avail:
                            sz = max(min_font_size, sz * (avail / sw))
                    except Exception:
                        pass
                    x = r.x0
                    y = page.rect.height - r.y1 + max(1, (r.height - sz * 0.8) / 2)
                    c.saveState()
                    c.setFont(font_name, sz)
                    if rot:
                        c.translate(x, y)
                        c.rotate(rot)
                        c.drawString(0, 0, txt)
                    else:
                        c.drawString(x, y, txt)
                    c.restoreState()
                c.showPage()
                c.save()
                buf.seek(0)
                ov = fitz.open("pdf", buf.read())
                page.show_pdf_page(page.rect, ov, 0)
                ov.close()

            print(f"[info] Translated page {pno+1}/{len(doc)}")

        # Save to output path
        # garbage=4 for full garbage collection, deflate=True to compress
        doc.save(output_path, deflate=True, garbage=4)
        print(f"[done] Wrote translated PDF to: {output_path}")
    finally:
        doc.close()
        # Persist cache if requested
        if cache_path:
            try:
                import json
                with open(cache_path, 'w', encoding='utf-8') as fh:
                    json.dump(cache, fh, ensure_ascii=False, indent=2)
            except Exception:
                pass


def main():
    args = parse_args()

    if not os.path.isfile(args.input):
        print(f"[error] Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    out_dir = os.path.dirname(os.path.abspath(args.output)) or "."
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # Open once to get page count for selection parsing
    with fitz.open(args.input) as tmp_doc:
        page_count = len(tmp_doc)
    page_selection = parse_page_selection(args.pages, page_count)

    translate_pdf(
        input_path=args.input,
        output_path=args.output,
        source_lang=args.source,
        target_lang=args.target,
        font_path=args.font,
        min_font_size=args.min_font_size,
        max_font_scale=args.max_font_scale,
        padding=args.padding,
        rate_limit=args.rate_limit,
        page_selection=page_selection,
        cache_path=args.cache,
        mode=args.mode,
        offset_x=args.offset_x,
        offset_y=args.offset_y,
    )


if __name__ == "__main__":
    main()
