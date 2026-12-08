"""Figures and files attached to a case, e.g. particle size distribution (PSD) curves.

Images and PDF pages are read by a vision model; CSV/Excel tables are parsed deterministically.
Extracted values are only proposals: the user reviews them before they enter the case.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from agentic_piping.case_data import CaseAttachment

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "psd"
IMAGE_SUFFIXES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
TABLE_SUFFIXES = {".csv", ".xlsx", ".xlsm"}
MAX_PDF_PAGES = 4
PDF_DPI = 110

# PSD quantity -> (case field, unit)
PSD_FIELDS = {
    "d10": ("soil.d10", "mm"),
    "d15": ("soil.d15", "mm"),
    "d50": ("soil.d50", "mm"),
    "d60": ("soil.d60", "mm"),
    "d70": ("soil.d70", "mm"),
    "d85": ("soil.d85", "mm"),
    "fines_percent": ("soil.fines_content", "%"),
    "cu": ("soil.uniformity_coefficient", "[-]"),
}
DIAMETERS = {"d10": 10, "d15": 15, "d50": 50, "d60": 60, "d70": 70, "d85": 85}
FINES_SIZE_MM = 0.063

EXTRACTION_PROMPT = (
    "You read particle size distribution (grain size) curves from soil reports. Return ONLY a JSON "
    "object with keys: d10, d15, d50, d60, d70, d85 (grain size in mm at that percent passing), "
    "fines_percent (percent passing 0.063 mm), cu (= d60/d10), curve (list of [size_mm, percent_passing] "
    "points read off the curve, at least 6 if visible), confidence ('high', 'medium' or 'low'), "
    "notes (axis units/scale you read, which curve you used if several, and anything uncertain). "
    "Use null for any value you cannot read reliably; never guess. Convert micrometres to mm."
)


@dataclass
class PsdResult:
    values: dict[str, float | None] = field(default_factory=dict)
    curve: list[tuple[float, float]] = field(default_factory=list)
    confidence: str = "high"
    notes: str = ""
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        shown = ", ".join(f"{key}={value:g}" for key, value in self.values.items() if value is not None)
        return f"PSD: {shown or 'no values'} (confidence {self.confidence}). {self.notes}".strip()


def attachment_kind(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix == ".pdf":
        return "pdf"
    if suffix in TABLE_SUFFIXES:
        return "table"
    raise ValueError(f"Unsupported attachment type {suffix!r}; use PNG/JPG, PDF, CSV or Excel")


def percentile_size(curve: Sequence[tuple[float, float]], percent: float) -> float | None:
    """Grain size at a percent passing, interpolated linearly in log(size); None outside the curve."""
    points = sorted((size, passing) for size, passing in curve if size > 0)
    for (s0, p0), (s1, p1) in zip(points, points[1:]):
        if p0 <= percent <= p1 and p1 > p0:
            fraction = (percent - p0) / (p1 - p0)
            return math.exp(math.log(s0) + fraction * (math.log(s1) - math.log(s0)))
    return None


def passing_at(curve: Sequence[tuple[float, float]], size: float) -> float | None:
    points = sorted((s, p) for s, p in curve if s > 0)
    for (s0, p0), (s1, p1) in zip(points, points[1:]):
        if s0 <= size <= s1 and s1 > s0:
            fraction = (math.log(size) - math.log(s0)) / (math.log(s1) - math.log(s0))
            return p0 + fraction * (p1 - p0)
    return None


def values_from_curve(curve: Sequence[tuple[float, float]]) -> dict[str, float | None]:
    values: dict[str, float | None] = {name: percentile_size(curve, pct) for name, pct in DIAMETERS.items()}
    values["fines_percent"] = passing_at(curve, FINES_SIZE_MM)
    values["cu"] = values["d60"] / values["d10"] if values["d60"] and values["d10"] else None
    return values


def check_values(values: dict[str, float | None]) -> list[str]:
    warnings = []
    sizes = [(name, values.get(name)) for name in ("d10", "d15", "d50", "d60", "d70", "d85")]
    known = [(name, value) for name, value in sizes if value is not None]
    if any(value <= 0 for _, value in known):
        warnings.append("Grain sizes must be positive.")
    if any(b[1] < a[1] for a, b in zip(known, known[1:])):
        warnings.append("Grain sizes are not increasing from d10 to d85.")
    if any(value > 10 for _, value in known):
        warnings.append("A grain size above 10 mm; check the unit (mm expected).")
    fines = values.get("fines_percent")
    if fines is not None and not 0 <= fines <= 100:
        warnings.append("Fines content must be between 0 and 100 %.")
    cu, d60, d10 = values.get("cu"), values.get("d60"), values.get("d10")
    if cu is not None and d60 and d10 and abs(cu - d60 / d10) > 0.05 * cu:
        warnings.append("Cu does not equal d60/d10.")
    return warnings


def psd_from_table(path: Path) -> PsdResult:
    """Read a two-column (size, percent passing) CSV or Excel table. Sizes in mm unless the header says µm."""
    if path.suffix.lower() == ".csv":
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        dialect = csv.Sniffer().sniff(text[:2000], delimiters=",;\t") if text.strip() else csv.excel
        rows = list(csv.reader(text.splitlines(), dialect))
    else:
        from openpyxl import load_workbook

        sheet = load_workbook(path, read_only=True, data_only=True).worksheets[0]
        rows = [["" if cell is None else str(cell) for cell in row] for row in sheet.iter_rows(values_only=True)]
    scale, curve = 1.0, []
    for row in rows:
        numbers = []
        for cell in row:
            try:
                numbers.append(float(str(cell).strip().replace(",", ".")))
            except ValueError:
                pass
        if len(numbers) >= 2:
            curve.append((numbers[0] * scale, numbers[1]))
        elif re.search(r"µm|μm|\bum\b|micron", " ".join(row), re.IGNORECASE):
            scale = 0.001
    if len(curve) < 3:
        raise ValueError("Could not find at least three (size, percent passing) rows in the table.")
    values = values_from_curve(curve)
    return PsdResult(
        values=values,
        curve=curve,
        confidence="high",
        notes="Interpolated log-linearly from the uploaded table; sizes read in mm.",
        warnings=check_values(values),
    )


def _png_pages(path: Path) -> list[bytes]:
    import fitz

    with fitz.open(path) as document:
        return [page.get_pixmap(dpi=PDF_DPI).tobytes("png") for page in list(document)[:MAX_PDF_PAGES]]


def _image_blocks(attachment_path: Path, kind: str) -> list[dict[str, Any]]:
    if kind == "pdf":
        images = [(data, "image/png") for data in _png_pages(attachment_path)]
    else:
        images = [(attachment_path.read_bytes(), IMAGE_SUFFIXES.get(attachment_path.suffix.lower(), "image/png"))]
    return [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"}}
        for data, mime in images
    ]


def _reply_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return str(content or "")


def _ask_vision(model: Any, path: Path, kind: str, prompt: str) -> str:
    from langchain_core.messages import HumanMessage

    content = [{"type": "text", "text": prompt}, *_image_blocks(path, kind)]
    try:
        return _reply_text(model.invoke([HumanMessage(content=content)]))
    except Exception as error:
        raise RuntimeError(
            f"The vision request failed ({type(error).__name__}: {error}). Check that the Azure OpenAI "
            "chat deployment accepts image input."
        ) from error


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_psd_reply(text: str) -> PsdResult:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("The vision model did not return JSON.")
    raw = json.loads(match.group(0))
    values = {name: _number(raw.get(name)) for name in PSD_FIELDS}
    curve = []
    for point in raw.get("curve") or []:
        if isinstance(point, (list, tuple)) and len(point) == 2 and None not in map(_number, point):
            curve.append((float(point[0]), float(point[1])))
    confidence = str(raw.get("confidence") or "low").lower()
    result = PsdResult(values=values, curve=curve, confidence=confidence, notes=str(raw.get("notes") or ""))
    result.warnings = check_values(values)
    return result


def extract_psd(model: Any, path: Path, kind: str) -> PsdResult:
    """Read PSD values from a table, image or PDF. Vision results are cached per file and prompt."""
    if kind == "table":
        return psd_from_table(path)
    key = hashlib.sha256((_file_sha256(path) + EXTRACTION_PROMPT).encode()).hexdigest()
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        reply = json.loads(cache_file.read_text(encoding="utf-8"))["reply"]
        return parse_psd_reply(reply)
    reply = _ask_vision(model, path, kind, EXTRACTION_PROMPT)
    result = parse_psd_reply(reply)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({"reply": reply}), encoding="utf-8")
    return result


def case_rows(result: PsdResult, section_id: str, filename: str) -> list[dict[str, str]]:
    """Case-table rows (one per extracted value), tagged with the figure as the source."""
    rows = []
    for name, (field_name, unit) in PSD_FIELDS.items():
        value = result.values.get(name)
        if value is None:
            continue
        rows.append(
            {
                "section_id": section_id,
                "field": field_name,
                "value": f"{value:.4g}",
                "unit": unit,
                "source": f"figure:{filename}",
                "location": "",
            }
        )
    return rows


def view_attachment(model: Any, attachment: CaseAttachment, question: str) -> str:
    """Answer a question about the original figure with a one-off vision call."""
    if attachment.kind == "table":
        return Path(attachment.path).read_text(encoding="utf-8", errors="replace")[:6000]
    prompt = (
        f"Figure '{attachment.filename}' for section {attachment.section_id}. Answer the question "
        "from what is visible, quote numbers with their axis units, and say so when something is "
        f"unreadable. Reply in at most 1200 characters.\n\nQuestion: {question}"
    )
    return _ask_vision(model, Path(attachment.path), attachment.kind, prompt)
