from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from openpyxl import load_workbook


TABLE_SHEETS = {
    "bundles": "labexp_bundles_MKS",
    "measurements": "labexp_measurements_MKS",
    "conductivity": "labexp_conductivity_MKS",
    "device_configurations": "labexp_devconfigs_MKS",
    "soils": "labexp_soils_MKS",
    "references": "labexp_Ref",
}


@dataclass(frozen=True)
class SourceRecord:
    source_sheet: str
    source_row: int
    values: Mapping[str, Any]
    formulas: Mapping[str, str]


@dataclass(frozen=True)
class DataQualityIssue:
    code: str
    message: str
    count: int
    examples: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperimentalDataset:
    source_path: Path
    tables: Mapping[str, tuple[SourceRecord, ...]]
    issues: tuple[DataQualityIssue, ...]

    def table(self, name: str) -> tuple[SourceRecord, ...]:
        try:
            return self.tables[name]
        except KeyError as exc:
            raise KeyError(f"Unknown experimental table: {name}") from exc


def load_experimental_dataset(path: str | Path) -> ExperimentalDataset:
    """Load the experimental workbook without normalizing source fields."""
    source_path = Path(path)
    formula_workbook = load_workbook(source_path, read_only=True, data_only=False)
    value_workbook = load_workbook(source_path, read_only=True, data_only=True)
    try:
        missing_sheets = set(TABLE_SHEETS.values()) - set(formula_workbook.sheetnames)
        if missing_sheets:
            missing = ", ".join(sorted(missing_sheets))
            raise ValueError(f"Workbook is missing required sheets: {missing}")

        tables = {
            table_name: _read_sheet(
                formula_workbook[sheet_name],
                value_workbook[sheet_name],
            )
            for table_name, sheet_name in TABLE_SHEETS.items()
        }
    finally:
        formula_workbook.close()
        value_workbook.close()

    return ExperimentalDataset(
        source_path=source_path,
        tables=tables,
        issues=_quality_issues(tables),
    )


def _read_sheet(worksheet: Any, cached_worksheet: Any) -> tuple[SourceRecord, ...]:
    formula_rows = worksheet.iter_rows(values_only=False)
    cached_rows = cached_worksheet.iter_rows(values_only=True)
    header_cells = next(formula_rows, None)
    next(cached_rows, None)
    if header_cells is None:
        raise ValueError(f"Worksheet {worksheet.title!r} is empty")

    last_header = next(
        (
            index
            for index in range(len(header_cells) - 1, -1, -1)
            if header_cells[index].value is not None
        ),
        -1,
    )
    headers = tuple(cell.value for cell in header_cells[: last_header + 1])
    if not headers or any(header is None for header in headers):
        raise ValueError(f"Worksheet {worksheet.title!r} has a blank column header")
    if len(set(headers)) != len(headers):
        raise ValueError(f"Worksheet {worksheet.title!r} has duplicate column headers")

    records = []
    for excel_row, (formula_cells, cached_values) in enumerate(
        zip(formula_rows, cached_rows, strict=True),
        start=2,
    ):
        if any(cell.value is not None for cell in formula_cells[len(headers) :]):
            raise ValueError(
                f"Worksheet {worksheet.title!r} has data beyond its header at row {excel_row}"
            )
        formula_cells = formula_cells[: len(headers)]
        cached_values = cached_values[: len(headers)]
        if all(value is None for value in cached_values) and all(
            cell.value is None for cell in formula_cells
        ):
            continue
        records.append(
            SourceRecord(
                source_sheet=worksheet.title,
                source_row=excel_row,
                values=dict(zip(headers, cached_values, strict=True)),
                formulas={
                    header: cell.value
                    for header, cell in zip(headers, formula_cells, strict=True)
                    if isinstance(cell.value, str) and cell.value.startswith("=")
                },
            )
        )
    return tuple(records)


def _quality_issues(
    tables: Mapping[str, tuple[SourceRecord, ...]],
) -> tuple[DataQualityIssue, ...]:
    issues: list[DataQualityIssue] = []
    measurements = tables["measurements"]

    keys = [
        (row.values.get("bundle_name"), row.values.get("measurement_name"))
        for row in measurements
    ]
    duplicate_keys = [key for key, count in Counter(keys).items() if count > 1]
    if duplicate_keys:
        issues.append(
            DataQualityIssue(
                code="duplicate_measurement_key",
                message="Measurement bundle/name keys are not unique.",
                count=len(duplicate_keys),
                examples=tuple(f"{bundle}/{measurement}" for bundle, measurement in duplicate_keys[:5]),
            )
        )

    issues.extend(
        _unmatched_reference_issue(
            measurements,
            tables["bundles"],
            source_field="bundle_name",
            target_field="bundle_name",
            code="unmatched_bundle_reference",
        )
    )
    issues.extend(
        _unmatched_reference_issue(
            measurements,
            tables["device_configurations"],
            source_field="device_configuration_name",
            target_field="device_configuration",
            code="unmatched_device_configuration",
        )
    )
    issues.extend(
        _unmatched_reference_issue(
            measurements,
            tables["soils"],
            source_field="soil_name",
            target_field="soil_name",
            code="unmatched_soil_reference",
        )
    )

    soil_names = {
        row.values.get("soil_name")
        for row in tables["soils"]
        if row.values.get("soil_name") is not None
    }
    conductivity_soils = {
        row.values.get("soil_name")
        for row in tables["conductivity"]
        if row.values.get("soil_name") is not None
    }
    uncovered_soils = soil_names - conductivity_soils
    if uncovered_soils:
        issues.append(
            DataQualityIssue(
                code="partial_conductivity_coverage",
                message=(
                    f"Conductivity records cover {len(soil_names) - len(uncovered_soils)} "
                    f"of {len(soil_names)} soil records."
                ),
                count=len(uncovered_soils),
                examples=tuple(sorted(str(name) for name in uncovered_soils)[:5]),
            )
        )

    return tuple(issues)


def _unmatched_reference_issue(
    source_rows: tuple[SourceRecord, ...],
    target_rows: tuple[SourceRecord, ...],
    *,
    source_field: str,
    target_field: str,
    code: str,
) -> list[DataQualityIssue]:
    target_values = {
        row.values.get(target_field)
        for row in target_rows
        if row.values.get(target_field) is not None
    }
    unmatched = {
        row.values.get(source_field)
        for row in source_rows
        if row.values.get(source_field) is not None
        and row.values.get(source_field) not in target_values
    }
    if not unmatched:
        return []
    return [
        DataQualityIssue(
            code=code,
            message=f"Measurement references have no matching {target_field} record.",
            count=len(unmatched),
            examples=tuple(sorted(str(value) for value in unmatched)[:5]),
        )
    ]