"""OCR with character-level geometry.

The bundled RapidOCR models return line text *without spaces* but with a box per character. Spaces
are rebuilt from the horizontal gaps between characters, which also gives every character an exact x
range, so a PII span can be blacked out precisely instead of redacting a whole line.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from PIL import Image

Box = tuple[int, int, int, int]  # x0, y0, x1, y1


@dataclass
class OcrChar:
    ch: str
    x0: int
    x1: int


@dataclass
class OcrLine:
    text: str
    box: Box
    conf: float
    chars: list[OcrChar] = field(default_factory=list)

    def span_box(self, start: int, end: int) -> Box:
        """Pixel box of text[start:end]."""
        x0, y0, x1, y1 = self.box
        if self.chars and len(self.chars) == len(self.text):
            seg = self.chars[start:end]
            if seg:
                return (seg[0].x0, y0, seg[-1].x1, y1)
        # fall back to a proportional estimate
        n = max(1, len(self.text))
        w = x1 - x0
        return (x0 + round(w * start / n), y0, x0 + round(w * end / n), y1)


@dataclass
class OcrPage:
    lines: list[OcrLine]
    width: int
    height: int

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    def rows(self) -> list[str]:
        """Lines that share a baseline joined left to right, so a table row reads as one row."""
        rows: list[list[OcrLine]] = []
        for line in sorted(self.lines, key=lambda ln: (ln.box[1] + ln.box[3]) / 2):
            cy = (line.box[1] + line.box[3]) / 2
            h = max(1, line.box[3] - line.box[1])
            if rows:
                last = rows[-1]
                last_cy = sum((r.box[1] + r.box[3]) / 2 for r in last) / len(last)
                if abs(cy - last_cy) < 0.5 * h:
                    last.append(line)
                    continue
            rows.append([line])
        return ["  ".join(r.text for r in sorted(row, key=lambda ln: ln.box[0])) for row in rows]

    @property
    def mean_conf(self) -> float:
        if not self.lines:
            return 0.0
        weights = [max(1, len(line.text)) for line in self.lines]
        return sum(line.conf * w for line, w in zip(self.lines, weights, strict=True)) / sum(
            weights
        )


class OcrEngine(Protocol):
    name: str

    def read(self, image: Image.Image) -> OcrPage: ...


def word_segments(gray: np.ndarray, box: Box) -> list[tuple[int, int]]:
    """Word x-ranges inside a text line, from blank vertical gaps in the pixel projection.

    The recogniser drops spaces, and its per-character boxes are too loose to infer them. The ink
    profile of the line crop is a far better signal: a run of ink-free columns wider than a fraction
    of the line height is a word break.
    """
    x0, y0, x1, y1 = box
    crop = gray[max(0, y0) : y1, max(0, x0) : x1]
    if crop.size == 0:
        return [(x0, x1)]
    bg = np.median(crop)
    ink = np.abs(crop.astype(np.int16) - bg) > 60
    cols = ink.sum(axis=0) >= max(
        1, round(0.04 * crop.shape[0])
    )  # a column counts as ink if a few pixels are dark
    height = y1 - y0
    min_gap = max(5, round(0.28 * height))
    segments: list[tuple[int, int]] = []
    start: int | None = None
    blank = 0
    last_ink = 0
    for i, has in enumerate(cols):
        if has:
            if start is None:
                start = i
            blank = 0
            last_ink = i
        elif start is not None:
            blank += 1
            if blank >= min_gap:
                segments.append((x0 + start, x0 + last_ink + 1))
                start = None
    if start is not None:
        segments.append((x0 + start, x0 + last_ink + 1))
    return segments or [(x0, x1)]


def rebuild_spaces(
    chars: list[tuple[str, int, int]], segments: list[tuple[int, int]], height: int
) -> list[OcrChar]:
    """Place each recognised character in a word segment and put spaces between words.

    A word break is either a blank pixel gap between segments or a space the recogniser itself
    emitted (it does so unreliably, hence both signals). A gap wider than ~1.6 line heights is a
    column break and gets two spaces, so table rows can be split on double spaces.
    """
    out: list[OcrChar] = []
    prev_seg = -1
    pending_space = False
    for ch, x0, x1 in chars:
        if ch.isspace():
            pending_space = True
            continue
        centre = (x0 + x1) / 2
        seg = min(
            range(len(segments)),
            key=lambda i: (
                -1.0
                if segments[i][0] <= centre <= segments[i][1]
                else abs((segments[i][0] + segments[i][1]) / 2 - centre)
            ),
        )
        if out and prev_seg >= 0:
            gap = segments[seg][0] - segments[prev_seg][1] if seg != prev_seg else 0
            sep = ""
            if pending_space:
                sep = " "
            elif seg != prev_seg:
                # digit groups inside one number: this font leaves wide gaps after a "1"
                sep = "" if out[-1].ch.isdigit() and ch.isdigit() and gap < 0.45 * height else " "
            if gap > 1.6 * height and sep:
                sep = "  "
            edge = out[-1].x1
            for k, s in enumerate(sep):
                out.append(OcrChar(s, edge + k, min(x0, edge + k + 1)))
        out.append(OcrChar(ch, x0, x1))
        prev_seg = seg
        pending_space = False
    return out


class RapidOcrEngine:
    """Local OCR (PP-OCR models shipped inside the wheel; no download, no GPU)."""

    name = "rapidocr"
    _lock = threading.RLock()
    _engine = None

    @classmethod
    def _get(cls):
        with cls._lock:
            if cls._engine is None:
                from rapidocr_onnxruntime import RapidOCR

                cls._engine = RapidOCR()
            return cls._engine

    def read(self, image: Image.Image) -> OcrPage:
        rgb = np.array(image.convert("RGB"))
        gray = np.array(image.convert("L"))
        arr = rgb[:, :, ::-1]  # RGB -> BGR
        with self._lock:
            result, _ = self._get()(arr, return_word_box=True)
        lines: list[OcrLine] = []
        for item in result or []:
            quad, text, conf = item[0], item[1], float(item[2])
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            box = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
            height = max(1, box[3] - box[1])
            word_boxes = item[3] if len(item) > 3 else []
            word_texts = item[4] if len(item) > 4 else []
            if word_boxes and len(word_texts) == len(text) == len(word_boxes):
                raw = [
                    (ch, int(min(p[0] for p in b)), int(max(p[0] for p in b)))
                    for ch, b in zip(word_texts, word_boxes, strict=True)
                ]
                chars = rebuild_spaces(raw, word_segments(gray, box), height)
                text = "".join(c.ch for c in chars)
            else:
                chars = []
            lines.append(OcrLine(text=text, box=box, conf=conf, chars=chars))
        lines.sort(key=lambda ln: (round(ln.box[1] / 12), ln.box[0]))
        return OcrPage(lines=lines, width=image.width, height=image.height)


class FakeOcrEngine:
    """Returns scripted lines. Used where a test needs exact, known OCR output."""

    name = "fake-ocr"

    def __init__(self, pages: list[list[tuple[str, Box, float]]]):
        self.pages = pages
        self.calls = 0

    def read(self, image: Image.Image) -> OcrPage:
        spec = self.pages[min(self.calls, len(self.pages) - 1)]
        self.calls += 1
        lines = []
        for text, box, conf in spec:
            x0, y0, x1, y1 = box
            n = max(1, len(text))
            step = (x1 - x0) / n
            chars = [
                OcrChar(ch, round(x0 + i * step), round(x0 + (i + 1) * step))
                for i, ch in enumerate(text)
            ]
            lines.append(OcrLine(text=text, box=box, conf=conf, chars=chars))
        return OcrPage(lines=lines, width=image.width, height=image.height)
