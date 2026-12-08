from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TypeAlias


Scalar: TypeAlias = str | int | float | bool


@dataclass(frozen=True)
class CaseObservation:
    value: Scalar
    unit: str | None
    source: str | None = None
    location: str | None = None


@dataclass(frozen=True)
class ProfileSection:
    section_id: str
    inputs: Mapping[str, tuple[CaseObservation, ...]]


@dataclass(frozen=True)
class CaseAttachment:
    """A figure or file (e.g. a particle size distribution) tied to one section."""

    attachment_id: str
    section_id: str
    filename: str
    kind: str  # "image", "pdf" or "table"
    path: str
    summary: str = ""


@dataclass(frozen=True)
class SiteCase:
    case_id: str
    sections: tuple[ProfileSection, ...]
    attachments: tuple[CaseAttachment, ...] = ()


@dataclass(frozen=True)
class CaseIssue:
    code: str
    section_id: str
    field: str
    message: str


def load_case(path: str | Path) -> SiteCase:
    """Read the shared case JSON format without deriving missing values."""
    source_path = Path(path)
    raw = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Case document must be a JSON object")

    case_id = _required_text(raw, "case_id", "case")
    raw_sections = raw.get("sections")
    if not isinstance(raw_sections, list):
        raise ValueError("Case field 'sections' must be a list")

    sections = []
    for section_index, raw_section in enumerate(raw_sections):
        context = f"sections[{section_index}]"
        if not isinstance(raw_section, dict):
            raise ValueError(f"Case {context} must be an object")
        section_id = _required_text(raw_section, "section_id", context)
        raw_inputs = raw_section.get("inputs")
        if not isinstance(raw_inputs, dict):
            raise ValueError(f"Case {context}.inputs must be an object")

        inputs: dict[str, tuple[CaseObservation, ...]] = {}
        for field, raw_observations in raw_inputs.items():
            if not isinstance(field, str) or not field.strip():
                raise ValueError(f"Case {context}.inputs has an empty field name")
            if not isinstance(raw_observations, list):
                raise ValueError(f"Case {context}.inputs[{field!r}] must be a list")
            inputs[field] = tuple(
                _parse_observation(observation, f"{context}.inputs[{field!r}][{index}]")
                for index, observation in enumerate(raw_observations)
            )
        sections.append(ProfileSection(section_id=section_id, inputs=inputs))

    attachments = []
    for index, item in enumerate(raw.get("attachments") or []):
        context = f"attachments[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"Case {context} must be an object")
        file_path = Path(_required_text(item, "path", context))
        if not file_path.is_absolute():
            file_path = source_path.parent / file_path
        attachments.append(
            CaseAttachment(
                attachment_id=str(item.get("attachment_id") or f"A{index + 1}"),
                section_id=_required_text(item, "section_id", context),
                filename=str(item.get("filename") or file_path.name),
                kind=str(item.get("kind") or "image"),
                path=str(file_path),
                summary=str(item.get("summary") or ""),
            )
        )

    return SiteCase(case_id=case_id, sections=tuple(sections), attachments=tuple(attachments))


def validate_case(
    case: SiteCase,
    *,
    required_fields: tuple[str, ...] = (),
) -> tuple[CaseIssue, ...]:
    """Report missing and conflicting inputs; values and units are never inferred."""
    issues: list[CaseIssue] = []
    section_ids = [section.section_id for section in case.sections]
    duplicate_ids = {value for value in section_ids if section_ids.count(value) > 1}
    for section_id in sorted(duplicate_ids):
        issues.append(
            CaseIssue(
                code="duplicate_section_id",
                section_id=section_id,
                field="section_id",
                message="Section identifiers must be unique.",
            )
        )

    for section in case.sections:
        for field in required_fields:
            if not section.inputs.get(field):
                issues.append(
                    CaseIssue(
                        code="missing_required_input",
                        section_id=section.section_id,
                        field=field,
                        message="No source observation was provided for this required input.",
                    )
                )
        for field, observations in section.inputs.items():
            distinct_values = {(item.value, item.unit) for item in observations}
            if len(distinct_values) > 1:
                issues.append(
                    CaseIssue(
                        code="conflicting_input_values",
                        section_id=section.section_id,
                        field=field,
                        message="Sources report different values or units; no value was selected.",
                    )
                )
    return tuple(issues)


def _parse_observation(raw: Any, context: str) -> CaseObservation:
    if not isinstance(raw, dict):
        raise ValueError(f"Case {context} must be an object")
    if "value" not in raw or raw["value"] is None:
        raise ValueError(f"Case {context} must contain a non-null value")
    value = raw["value"]
    if not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"Case {context}.value must be a string, number, or boolean")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Case {context}.value must be finite")

    unit = raw.get("unit")
    location = raw.get("location")
    if unit is not None and not isinstance(unit, str):
        raise ValueError(f"Case {context}.unit must be a string or null")
    if location is not None and not isinstance(location, str):
        raise ValueError(f"Case {context}.location must be a string or null")
    source = raw.get("source")
    if source is not None and not isinstance(source, str):
        raise ValueError(f"Case {context}.source must be a string or null")
    return CaseObservation(value=value, unit=unit, source=source or None, location=location)


def _required_text(raw: Mapping[str, Any], name: str, context: str) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Case {context}.{name} must be a non-empty string")
    return value