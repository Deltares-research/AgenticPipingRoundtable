"""D-Geo Flow critical-head calculation on a simplified template built from the 1D case inputs.

The template is a flat sand layer of the case thickness under a thin, nearly impermeable cover.
The river inlet is open sand upstream of the cover, the polder exit is open sand downstream, and
the pipe runs along the sand/cover interface over the seepage length. It is a cross-check of
Sellmeijer equation [3], not a site-specific model. D-Geo Flow takes eta, the bedding angle and
the submerged particle weight from its own defaults; only D70 comes from the case.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from geolib.geometry import Point
from geolib.models.dgeoflow import DGeoFlowModel
from geolib.models.dgeoflow.internal import (
    CalculationTypeEnum,
    ErosionDirectionEnum,
    InternalPipeTrajectory,
    PersistablePoint,
)
from geolib.soils import Soil

from agentic_piping.case_data import ProfileSection, SiteCase
from agentic_piping.sellmeijer import _CASE_FIELD_UNITS, SectionCalculation

log = logging.getLogger("agentic_piping.dgeoflow")

SECONDS_PER_DAY = 86400.0
WATER_DYNAMIC_VISCOSITY_PA_S = 1.33e-3  # 10 degrees C, the Sellmeijer reference
COVER_PERMEABILITY_M_PER_DAY = 1e-4
COVER_THICKNESS_M = 1.5
PAD_M = 20.0
PIPE_ELEMENT_SIZE_M = 0.5
SEARCH_RANGE_FACTORS = (0.1, 3.0)
SEARCH_STEPS = 40
RESULT_MEMBER = "results/criticalhead/criticalheadresult.json"
RUN_TIMEOUT_S = 600
# The D-Geo Flow 2026.01 console only reads dd-MM-yyyy dates; GEOLib writes ISO dates.
CONSOLE_DATE_FORMAT = "%d-%m-%Y"

_FIELDS = (
    "geometry.seepage_length",
    "geometry.sand_layer_thickness",
    "soil.d70",
    "soil.intrinsic_permeability",
    "hydraulic.water_unit_weight",
)


@dataclass(frozen=True)
class DGeoFlowResult:
    section_id: str
    status: Literal["computed", "not_run", "skipped", "failed", "no_critical_head"]
    critical_head_m: float | None = None
    sellmeijer_critical_head_m: float | None = None
    ratio_to_sellmeijer: float | None = None
    search_min_m: float | None = None
    search_max_m: float | None = None
    search_step_m: float | None = None
    hydraulic_conductivity_m_per_day: float | None = None
    flox_path: str | None = None
    message: str | None = None


def calculate_dgeoflow_case(
    case: SiteCase,
    calculations: tuple[SectionCalculation, ...],
    work_dir: Path,
    exe: str | None = None,
) -> tuple[DGeoFlowResult, ...]:
    exe = exe or os.environ.get("DGEOFLOW_EXE") or None
    work_dir.mkdir(parents=True, exist_ok=True)
    return tuple(
        calculate_dgeoflow_section(section, calculation, work_dir, exe)
        for section, calculation in zip(case.sections, calculations, strict=True)
    )


def calculate_dgeoflow_section(
    section: ProfileSection,
    calculation: SectionCalculation,
    work_dir: Path,
    exe: str | None,
) -> DGeoFlowResult:
    if calculation.status != "computed" or calculation.result is None:
        return DGeoFlowResult(
            section.section_id,
            "skipped",
            message=f"Sellmeijer calculation is {calculation.status}; the template needs the same inputs.",
        )
    hc_sellmeijer = calculation.result.critical_head_m
    values = _section_values(section)
    length, thickness, d70, k_m2, gamma_w = (values[name] for name in _FIELDS)
    conductivity_m_day = (
        k_m2 * gamma_w / WATER_DYNAMIC_VISCOSITY_PA_S * SECONDS_PER_DAY
    )
    search_min = round(SEARCH_RANGE_FACTORS[0] * hc_sellmeijer, 3)
    search_max = round(SEARCH_RANGE_FACTORS[1] * hc_sellmeijer, 3)
    step = max(round(hc_sellmeijer / SEARCH_STEPS, 3), 0.001)
    base = DGeoFlowResult(
        section.section_id,
        "not_run",
        sellmeijer_critical_head_m=hc_sellmeijer,
        search_min_m=search_min,
        search_max_m=search_max,
        search_step_m=step,
        hydraulic_conductivity_m_per_day=conductivity_m_day,
    )
    flox = work_dir / f"{section.section_id}.flox"
    model = _build_model(length, thickness, d70, conductivity_m_day, search_min, search_max, step)
    model.serialize(flox)
    _patch_dates(flox)
    log.info("[D-Geo Flow] wrote %s", flox)
    base = _replace(base, flox_path=str(flox))
    if not exe or not Path(exe).exists():
        return _replace(base, message="D-Geo Flow console not found (set DGEOFLOW_EXE); model file written only.")
    return _run(base, flox, exe)


def _section_values(section: ProfileSection) -> dict[str, float]:
    values = {}
    for field in _FIELDS:
        _, units = _CASE_FIELD_UNITS[field]
        observation = section.inputs[field][0]
        values[field] = float(observation.value) * units[observation.unit.casefold()]
    return values


def _build_model(
    length: float,
    thickness: float,
    d70: float,
    conductivity_m_day: float,
    search_min: float,
    search_max: float,
    step: float,
    river_head: float | None = None,
    mesh_size: float = PIPE_ELEMENT_SIZE_M,
) -> DGeoFlowModel:
    river_head = (search_min + search_max) / 2 if river_head is None else river_head
    model = DGeoFlowModel()
    model.set_calculation_type(calculation_type=CalculationTypeEnum.CRITICAL_HEAD)
    for code, permeability in (("BEP_sand", conductivity_m_day), ("BEP_cover", COVER_PERMEABILITY_M_PER_DAY)):
        soil = Soil()
        soil.name = code
        soil.code = code
        soil.storage_parameters.horizontal_permeability = permeability
        soil.storage_parameters.vertical_permeability = permeability
        model.add_soil(soil)
    sand = [
        Point(x=-PAD_M, z=-thickness),
        Point(x=length + PAD_M, z=-thickness),
        Point(x=length + PAD_M, z=0),
        Point(x=length, z=0),
        Point(x=0, z=0),
        Point(x=-PAD_M, z=0),
    ]
    cover = [
        Point(x=0, z=0),
        Point(x=length, z=0),
        Point(x=length, z=COVER_THICKNESS_M),
        Point(x=0, z=COVER_THICKNESS_M),
    ]
    model.add_layer(sand, "BEP_sand")
    model.add_layer(cover, "BEP_cover")
    river = model.add_boundary_condition([Point(x=-PAD_M, z=0), Point(x=0, z=0)], river_head, "River")
    model.add_boundary_condition([Point(x=length, z=0), Point(x=length + PAD_M, z=0)], 0.0, "Polder")
    model.set_pipe_trajectory(
        pipe_trajectory=InternalPipeTrajectory(
            Label="Pipe",
            D70=d70,
            ErosionDirection=ErosionDirectionEnum.RIGHT_TO_LEFT,
            ElementSize=PIPE_ELEMENT_SIZE_M,
            Points=[PersistablePoint(X=length, Z=0), PersistablePoint(X=0, Z=0)],
        )
    )
    model.set_critical_head_boundary_condition(boundary_condition_id=river)
    for mesh in model.datastructure.mesh_properties:
        for entry in mesh.MeshProperties:
            entry.ElementSize = mesh_size
    model.set_critical_head_search_parameters(
        minimum_head_level=search_min, maximum_head_level=search_max, step_size=step
    )
    return model


def _rewrite_zip(path: Path, replacements: dict[str, bytes]) -> None:
    temp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            zout.writestr(item, replacements.get(item.filename, zin.read(item.filename)))
    temp.replace(path)


def _patch_dates(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        info = json.loads(archive.read("projectinfo.json"))
    stamp = datetime.now().strftime(CONSOLE_DATE_FORMAT)
    for key in ("Created", "Date", "LastModified"):
        info[key] = stamp
    _rewrite_zip(path, {"projectinfo.json": json.dumps(info, indent=4).encode()})


def _run(base: DGeoFlowResult, flox: Path, exe: str) -> DGeoFlowResult:
    # Console arguments are <file> <scenario> <calculation>, both 1-based.
    try:
        process = subprocess.run(
            [exe, str(flox), "1", "1"], capture_output=True, text=True, timeout=RUN_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return _replace(base, status="failed", message=f"D-Geo Flow timed out after {RUN_TIMEOUT_S}s.")
    output = process.stdout + process.stderr
    if process.returncode != 0:
        return _replace(base, status="failed", message=f"D-Geo Flow exited with {process.returncode}: {output[:300]}")
    with zipfile.ZipFile(flox) as archive:
        if RESULT_MEMBER not in archive.namelist():
            reason = next((line for line in output.splitlines() if "undetermined" in line), "no result written")
            return _replace(
                base,
                status="no_critical_head",
                message=f"No critical head within {base.search_min_m}-{base.search_max_m} m ({reason.strip()}).",
            )
        head = float(json.loads(archive.read(RESULT_MEMBER))["CriticalHead"])
    log.info("[D-Geo Flow] critical head %.3f m (Sellmeijer %.3f m)", head, base.sellmeijer_critical_head_m)
    return _replace(
        base,
        status="computed",
        critical_head_m=head,
        ratio_to_sellmeijer=head / base.sellmeijer_critical_head_m,
    )


def _replace(result: DGeoFlowResult, **changes: object) -> DGeoFlowResult:
    return DGeoFlowResult(**{**result.__dict__, **changes})
