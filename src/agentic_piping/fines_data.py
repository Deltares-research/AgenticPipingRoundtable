from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from agentic_piping.case_data import ProfileSection
from agentic_piping.experimental_similarity import _case_values
from agentic_piping.knowledge import EvidenceChunk
from agentic_piping.sellmeijer import (
    WATER_DYNAMIC_VISCOSITY_PA_S,
    SellmeijerInputs,
    calculate_sellmeijer_critical_head,
)

# Case constants, used when a lab test has no Sellmeijer head in the workbook.
DEFAULT_ETA = 0.25
DEFAULT_PARTICLE_WEIGHT = 9000.0
DEFAULT_WATER_WEIGHT = 9810.0
DEFAULT_BEDDING_ANGLE = 37.0

FINES_WORKBOOK = Path(__file__).resolve().parents[2] / "data" / "ExpirementalAgent" / "Alldata.xlsx"
SOURCE = "Alldata.xlsx (fines experiments)"
FINES_BINS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 100.0))


@dataclass(frozen=True)
class FinesTest:
    sheet: str
    test_no: str
    name: str
    sand_type: str
    category: str
    seepage_length: float | None
    thickness: float | None
    fines_pct: float | None  # % < 63 um, measured (um63) else added fines
    d70_mm: float | None
    cu: float | None
    k_exp: float | None
    hc_exp: float | None
    hc_schm: float | None
    exit_type: str
    note: str
    schm_computed: bool = False  # Hc_schm computed here because the workbook has none
    description: str = ""

    @property
    def added_kaolinite(self) -> bool:
        return "kaolin" in f"{self.name} {self.description} {self.note}".casefold()

    @property
    def ratio(self) -> float | None:
        """Observed / Sellmeijer critical head: the strength factor."""
        if self.hc_exp and self.hc_schm:
            return self.hc_exp / self.hc_schm
        return None


def _num(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _computed_sellmeijer_head(
    length: float | None, thickness: float | None, d70_mm: float | None, k_exp: float | None
) -> float | None:
    """Equation [3] head for a lab test, with the case constants and permeability from k_exp."""
    if not (length and thickness and d70_mm and k_exp) or min(length, thickness, d70_mm, k_exp) <= 0:
        return None
    try:
        result = calculate_sellmeijer_critical_head(
            SellmeijerInputs(
                seepage_length_m=length,
                sand_layer_thickness_m=thickness,
                d70_m=d70_mm / 1000.0,
                intrinsic_permeability_m2=k_exp * WATER_DYNAMIC_VISCOSITY_PA_S / DEFAULT_WATER_WEIGHT,
                resistance_coefficient_eta=DEFAULT_ETA,
                submerged_particle_unit_weight_n_m3=DEFAULT_PARTICLE_WEIGHT,
                water_unit_weight_n_m3=DEFAULT_WATER_WEIGHT,
                bedding_angle_degrees=DEFAULT_BEDDING_ANGLE,
            )
        )
    except ValueError:
        return None
    return result.critical_head_m


@lru_cache(maxsize=1)
def load_fines_tests(path: Path = FINES_WORKBOOK) -> tuple[FinesTest, ...]:
    if not path.exists():
        return ()
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    tests = []
    for sheet in workbook:
        rows = sheet.iter_rows(values_only=True)
        header = next(rows, None)
        if not header:
            continue
        col: dict[str, int] = {}
        for index, name in enumerate(header):
            col.setdefault(_text(name), index)

        def get(row: tuple, name: str) -> object:
            index = col.get(name)
            return row[index] if index is not None and index < len(row) else None

        for row in rows:
            hc_exp = _num(get(row, "Hc_exp"))
            if hc_exp is None:
                continue
            um63 = _num(get(row, "um63"))
            added = _num(get(row, "PercAddedFines"))
            length = _num(get(row, "L"))
            thickness = _num(get(row, "D"))
            d70_mm = _num(get(row, "d70 (µm)")) or None
            k_exp = _num(get(row, "k_exp"))
            hc_schm = _num(get(row, "Hc_schm"))
            computed = False
            if hc_schm is None:
                hc_schm = _computed_sellmeijer_head(length, thickness, d70_mm, k_exp)
                computed = hc_schm is not None
            tests.append(
                FinesTest(
                    sheet=sheet.title,
                    test_no=_text(get(row, "Test_no")),
                    name=_text(get(row, "Description_short")),
                    sand_type=_text(get(row, "Sand type")),
                    category=_text(get(row, "Category")),
                    seepage_length=length,
                    thickness=thickness,
                    fines_pct=um63 if um63 else added,
                    d70_mm=d70_mm,
                    cu=_num(get(row, "Cu")),
                    k_exp=k_exp,
                    hc_exp=hc_exp,
                    hc_schm=hc_schm,
                    exit_type=_text(get(row, "exit")),
                    note=_text(get(row, "Opmerkingen")),
                    schm_computed=computed,
                    description=_text(get(row, "Description")),
                )
            )
    return tuple(tests)


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _stats(ratios: list[float]) -> str:
    return (
        f"n={len(ratios)}, strength factor P5={_quantile(ratios, 0.05):.2f}, "
        f"P50={statistics.median(ratios):.2f}, P95={_quantile(ratios, 0.95):.2f}"
    )


def _summary_chunk(tests: tuple[FinesTest, ...]) -> EvidenceChunk:
    lines = [
        "Strength factor = observed critical head / Sellmeijer critical head, per fines content "
        "(% < 63 um) across all sheets (Tidal, Tidal_MS, Allan, Lucker, Ram). Values below 1 mean "
        "Sellmeijer overpredicts; above 1 mean extra resistance (lab scale, mostly short seepage "
        "lengths). Sellmeijer heads missing in the workbook were computed here with the case "
        "constants and the test's k_exp. Tests with added kaolinite are reported separately "
        "because cohesive clay behaves differently from natural silt."
    ]
    for label, kaolinite in (("natural/silt fines", False), ("added kaolinite", True)):
        for low, high in FINES_BINS:
            ratios = [
                t.ratio
                for t in tests
                if t.ratio is not None
                and t.fines_pct is not None
                and t.added_kaolinite == kaolinite
                and low <= t.fines_pct < high
            ]
            if ratios:
                lines.append(f"Fines {low:g}-{high:g}% ({label}): {_stats(ratios)}.")
    return EvidenceChunk(SOURCE, "summary by fines content", " ".join(lines))


def _exit_chunk(tests: tuple[FinesTest, ...]) -> EvidenceChunk | None:
    groups: dict[str, list[float]] = {}
    for test in tests:
        if test.exit_type and test.ratio is not None:
            groups.setdefault(test.exit_type.casefold(), []).append(test.ratio)
    if not groups:
        return None
    lines = [
        "Strength factor (observed / Sellmeijer critical head) by exit type, from the Allan "
        "experiments (mostly uniform sands, small scale). A slot exit approximates 2D flow, as "
        "in Sellmeijer; a circular hole gives 3D flow."
    ]
    lines += [f"Exit {name}: {_stats(ratios)}." for name, ratios in sorted(groups.items())]
    return EvidenceChunk(SOURCE, "summary by exit type", " ".join(lines))


def fines_chunks(section: ProfileSection, limit: int = 8) -> tuple[EvidenceChunk, ...]:
    """Summaries by fines and exit type plus the tests closest in fines, d70 and Cu."""
    tests = load_fines_tests()
    if not tests:
        return ()
    chunks = [_summary_chunk(tests)]
    exit_chunk = _exit_chunk(tests)
    if exit_chunk:
        chunks.append(exit_chunk)
    case = _case_values(section)

    def distance(test: FinesTest) -> float:
        total, weight = 0.0, 0.0
        if case.get("fines") is not None and test.fines_pct is not None:
            total += 1.5 * abs(case["fines"] - test.fines_pct) / 5.0
            weight += 1.5
        if case.get("d70") and test.d70_mm:
            total += 2.0 * abs(math.log(case["d70"] / test.d70_mm)) / math.log(3)
            weight += 2.0
        if case.get("cu") and test.cu:
            total += abs(math.log(case["cu"] / test.cu)) / math.log(2)
            weight += 1.0
        return total / weight if weight else math.inf

    ranked = sorted((t for t in tests if t.ratio is not None), key=distance)[:limit]
    for test in ranked:
        schm = f"Sellmeijer Hc={test.hc_schm:.3g} m" + (" (computed here)" if test.schm_computed else "")
        parts = [
            f"Lab test {test.sheet}/{test.name or test.test_no} ({test.sand_type}, {test.category})",
            f"L={test.seepage_length} m, D={test.thickness} m",
            f"fines={test.fines_pct if test.fines_pct is not None else 'n/a'}%"
            + (" (added kaolinite)" if test.added_kaolinite else ""),
            f"d70={test.d70_mm if test.d70_mm is not None else 'n/a'} mm, Cu={test.cu if test.cu is not None else 'n/a'}",
            f"observed Hc={test.hc_exp:.3g} m, {schm}, strength factor={test.ratio:.2f}",
        ]
        if test.exit_type:
            parts.append(f"exit={test.exit_type}")
        if test.note:
            parts.append(f"remark: {test.note}")
        chunks.append(EvidenceChunk(SOURCE, f"{test.sheet} test {test.test_no}", "; ".join(parts) + "."))
    return tuple(chunks)
