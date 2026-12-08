from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from agentic_piping.case_data import ProfileSection
from agentic_piping.experimental_data import ExperimentalDataset, SourceRecord
from agentic_piping.knowledge import EvidenceChunk
from agentic_piping.sellmeijer import SectionCalculation


@dataclass(frozen=True)
class Feature:
    name: str
    case_field: str
    weight: float
    kind: str  # "log" compares ratios, "abs" compares differences
    scale: float  # distance at which the feature counts as fully dissimilar
    unit: str
    case_units: Mapping[str, float]  # accepted case units -> factor to `unit`


LENGTH = {"m": 1.0}
# Candidate soil-table columns for fines content (% < 63 um); confirm against the workbook.
FINES_FIELDS = ("fines", "fines_content", "fines_fraction", "finescontent", "fines_percentage")
GRAIN = {"mm": 1.0, "m": 1000.0}

# Lab database units (Terminology list_new.docx): lengths [m], grain sizes [mm].
FEATURES = (
    Feature("d70", "soil.d70", 3.0, "log", math.log(3), "mm", GRAIN),
    Feature("d50", "soil.d50", 2.0, "log", math.log(3), "mm", GRAIN),
    Feature("cu", "soil.uniformity_coefficient", 1.0, "log", math.log(2), "-", {"-": 1.0, "[-]": 1.0}),
    Feature("fines", "soil.fines_content", 1.5, "abs", 5.0, "%", {"%": 1.0}),
    Feature("seepage_length", "geometry.seepage_length", 2.0, "log", math.log(10), "m", LENGTH),
    Feature("sand_thickness", "geometry.sand_layer_thickness", 1.5, "log", math.log(10), "m", LENGTH),
    Feature("relative_density", "soil.relative_density", 1.0, "abs", 0.5, "-", {"-": 1.0, "[-]": 1.0}),
)

# At least one grain-size feature plus both geometry fields are needed for a useful match.
KEY_QUESTIONS = (
    ("soil.d70", "soil.d50", "What is the d70 (or at least d50) of the sand, in mm?"),
    ("geometry.seepage_length", None, "What is the seepage length, in m?"),
    ("geometry.sand_layer_thickness", None, "What is the thickness of the sand (aquifer) layer, in m?"),
)


@dataclass(frozen=True)
class SimilarExperiment:
    bundle: str
    measurement: str
    distance: float
    coverage: float
    compared: Mapping[str, tuple[float, float]]  # feature -> (case, lab)
    critical_head_m: float | None
    critical_gradient: float | None
    locator: str


@dataclass(frozen=True)
class ExperimentalContribution:
    section_id: str
    questions: tuple[str, ...]
    similar: tuple[SimilarExperiment, ...]
    model_critical_head_m: float | None
    model_critical_gradient: float | None


def contribute(
    dataset: ExperimentalDataset,
    section: ProfileSection,
    calculation: SectionCalculation | None = None,
    *,
    limit: int = 5,
) -> ExperimentalContribution:
    """Find lab tests similar to the section inputs and pair them with the model output."""
    case_values = _case_values(section)
    questions = tuple(
        question
        for field, alternative, question in KEY_QUESTIONS
        if field not in section.inputs and (alternative is None or alternative not in section.inputs)
    )
    similar = _rank(dataset, case_values, limit) if case_values else ()

    head = gradient = None
    if calculation is not None and calculation.result is not None:
        head = calculation.result.critical_head_m
        seepage = case_values.get("seepage_length")
        gradient = head / seepage if seepage else None
    return ExperimentalContribution(section.section_id, questions, similar, head, gradient)


def contribution_chunks(contribution: ExperimentalContribution) -> tuple[EvidenceChunk, ...]:
    """Render the contribution as evidence chunks for the roundtable prompt."""
    source = "experimental-database"
    chunks = []
    summary = [f"Section {contribution.section_id}."]
    if contribution.model_critical_head_m is not None:
        summary.append(
            f"Sellmeijer equation [3]: critical head {contribution.model_critical_head_m:.4g} m"
            + (
                f", average critical gradient {contribution.model_critical_gradient:.4g} [-]."
                if contribution.model_critical_gradient is not None
                else "."
            )
        )
    else:
        summary.append("No Sellmeijer result is available for this section.")
    if contribution.questions:
        summary.append("Open questions for the case owner: " + " ".join(contribution.questions))
    if not contribution.similar:
        summary.append("No comparable lab experiments could be matched with the supplied inputs.")
    chunks.append(EvidenceChunk(source, f"section {contribution.section_id} summary", " ".join(summary)))

    for match in contribution.similar:
        compared = "; ".join(
            f"{name}: case={case:.4g}, lab={lab:.4g}" for name, (case, lab) in match.compared.items()
        )
        outputs = []
        if match.critical_head_m is not None:
            outputs.append(f"observed critical head {match.critical_head_m:.4g} m")
        if match.critical_gradient is not None:
            outputs.append(f"critical gradient {match.critical_gradient:.4g} [-]")
        text = (
            f"Lab test {match.bundle}/{match.measurement} "
            f"(distance {match.distance:.2f}, input coverage {match.coverage:.0%}). "
            f"Compared inputs -> {compared}. "
            f"Lab results: {', '.join(outputs) or 'none recorded'}."
        )
        chunks.append(EvidenceChunk(source, match.locator, text))
    return tuple(chunks)


def _case_values(section: ProfileSection) -> dict[str, float]:
    values = {}
    for feature in FEATURES:
        for observation in section.inputs.get(feature.case_field, ()):
            factor = feature.case_units.get((observation.unit or "").casefold())
            if factor is None or isinstance(observation.value, (bool, str)):
                continue
            values[feature.name] = float(observation.value) * factor
            break
    return values


def _rank(
    dataset: ExperimentalDataset,
    case_values: Mapping[str, float],
    limit: int,
) -> tuple[SimilarExperiment, ...]:
    configs = _by_key(dataset.table("device_configurations"), "device_configuration")
    soils = _by_key(dataset.table("soils"), "soil_name")
    total_weight = sum(f.weight for f in FEATURES if f.name in case_values)
    matches = []

    for row in dataset.table("measurements"):
        config = configs.get(row.values.get("device_configuration_name"))
        soil = soils.get(row.values.get("soil_name"))
        lab = {
            "d70": _num(soil, "d70"),
            "d50": _num(soil, "d50"),
            "cu": _num(soil, "cu"),
            "fines": _num_any(soil, FINES_FIELDS),
            "seepage_length": _num(config, "seepage"),
            "sand_thickness": _num(config, "sandlayerthickness"),
            "relative_density": _num(row, "interpretation_relative_density"),
        }
        weighted = used = 0.0
        compared = {}
        for feature in FEATURES:
            case_value, lab_value = case_values.get(feature.name), lab[feature.name]
            if case_value is None or lab_value is None:
                continue
            if feature.kind == "log":
                if case_value <= 0 or lab_value <= 0:
                    continue
                gap = abs(math.log(case_value / lab_value))
            else:
                gap = abs(case_value - lab_value)
            weighted += feature.weight * min(1.0, gap / feature.scale)
            used += feature.weight
            compared[feature.name] = (case_value, lab_value)
        if len(compared) < 2:
            continue

        head = _num(row, "criticalhead")
        gradient = _num(row, "interpretation_critical_gradient")
        seepage = lab["seepage_length"]
        if gradient is None and head is not None and seepage:
            gradient = head / seepage
        coverage = used / total_weight
        # Unmatched weight counts as fully dissimilar so sparse records do not win.
        distance = (weighted + (total_weight - used)) / total_weight
        matches.append(
            SimilarExperiment(
                bundle=str(row.values.get("bundle_name")),
                measurement=str(row.values.get("measurement_name")),
                distance=distance,
                coverage=coverage,
                compared=compared,
                critical_head_m=head,
                critical_gradient=gradient,
                locator=f"{row.source_sheet} row {row.source_row}",
            )
        )
    matches.sort(key=lambda m: m.distance)
    return tuple(matches[:limit])


def _by_key(records: tuple[SourceRecord, ...], key: str) -> dict[Any, SourceRecord]:
    grouped: dict[Any, list[SourceRecord]] = {}
    for record in records:
        grouped.setdefault(record.values.get(key), []).append(record)
    return {k: v[0] for k, v in grouped.items() if k is not None and len(v) == 1}


def _num_any(record: SourceRecord | None, fields: tuple[str, ...]) -> float | None:
    for field in fields:
        value = _num(record, field)
        if value is not None:
            return value
    return None


def _num(record: SourceRecord | None, field: str) -> float | None:
    if record is None:
        return None
    value = record.values.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None
