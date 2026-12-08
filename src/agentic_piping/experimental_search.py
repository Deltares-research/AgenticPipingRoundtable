from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from agentic_piping.experimental_data import ExperimentalDataset, SourceRecord
from agentic_piping.knowledge import EvidenceIndex, EvidenceChunk, RankedEvidence


def search_experiments(
    dataset: ExperimentalDataset,
    query: str,
    *,
    limit: int = 6,
) -> tuple[RankedEvidence, ...]:
    """Find workbook tests lexically without changing values or units."""
    index = EvidenceIndex(_measurement_chunks(dataset))
    return index.search(query, limit=limit)


def _measurement_chunks(dataset: ExperimentalDataset) -> tuple[EvidenceChunk, ...]:
    bundles = _unique_records(dataset.table("bundles"), "bundle_name")
    configurations = _unique_records(
        dataset.table("device_configurations"),
        "device_configuration",
    )
    soils = _unique_records(dataset.table("soils"), "soil_name")
    chunks = []

    for measurement in dataset.table("measurements"):
        related = [
            ("bundle", bundles.get(measurement.values.get("bundle_name"))),
            (
                "device_configuration",
                configurations.get(measurement.values.get("device_configuration_name")),
            ),
            ("soil", soils.get(measurement.values.get("soil_name"))),
        ]
        text_parts = [_record_text("measurement", measurement)]
        text_parts.extend(
            _record_text(label, record)
            for label, record in related
            if record is not None
        )
        locator = (
            f"{measurement.source_sheet} row {measurement.source_row}; "
            + "; ".join(
                f"{label} {record.source_sheet} row {record.source_row}"
                for label, record in related
                if record is not None
            )
        )
        chunks.append(
            EvidenceChunk(
                source=_source_label(dataset.source_path),
                locator=locator,
                text="\n".join(text_parts),
            )
        )
    return tuple(chunks)


def _unique_records(
    records: tuple[SourceRecord, ...],
    key_field: str,
) -> Mapping[Any, SourceRecord]:
    grouped: dict[Any, list[SourceRecord]] = defaultdict(list)
    for record in records:
        key = record.values.get(key_field)
        if key is not None:
            grouped[key].append(record)
    return {key: values[0] for key, values in grouped.items() if len(values) == 1}


def _record_text(label: str, record: SourceRecord) -> str:
    fields = [
        f"{field}={value}"
        for field, value in record.values.items()
        if value is not None and field not in {"photo_file", "video_file", "schematic"}
    ]
    return f"{label}: " + "; ".join(fields)


def _source_label(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name