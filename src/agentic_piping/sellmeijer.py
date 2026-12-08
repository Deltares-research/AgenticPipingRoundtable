from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from agentic_piping.case_data import CaseObservation, ProfileSection


@dataclass(frozen=True)
class SellmeijerInputs:
    seepage_length_m: float
    sand_layer_thickness_m: float
    d70_m: float
    intrinsic_permeability_m2: float
    resistance_coefficient_eta: float
    submerged_particle_unit_weight_n_m3: float
    water_unit_weight_n_m3: float
    bedding_angle_degrees: float


@dataclass(frozen=True)
class SellmeijerResult:
    critical_head_m: float
    resistance_factor: float
    scale_factor: float
    geometry_factor: float
    critical_gradient: float  # Hc / L, the primary output


@dataclass(frozen=True)
class SectionCalculation:
    section_id: str
    status: Literal["computed", "missing_inputs", "conflicting_inputs", "invalid_inputs"]
    result: SellmeijerResult | None
    missing_fields: tuple[str, ...] = ()
    message: str | None = None


SELLMEIJER_REQUIRED_FIELDS = (
    "geometry.seepage_length",
    "geometry.sand_layer_thickness",
    "soil.d70",
    "soil.intrinsic_permeability",
    "model.resistance_coefficient_eta",
    "soil.submerged_particle_unit_weight",
    "hydraulic.water_unit_weight",
    "soil.bedding_angle",
)

_CASE_FIELD_UNITS = {
    "geometry.seepage_length": ("seepage_length_m", {"m": 1.0}),
    "geometry.sand_layer_thickness": ("sand_layer_thickness_m", {"m": 1.0}),
    "soil.d70": ("d70_m", {"m": 1.0, "mm": 0.001}),
    "soil.intrinsic_permeability": (
        "intrinsic_permeability_m2",
        {"m2": 1.0, "m^2": 1.0, "m²": 1.0},
    ),
    "model.resistance_coefficient_eta": (
        "resistance_coefficient_eta",
        {"-": 1.0, "[-]": 1.0, "1": 1.0},
    ),
    "soil.submerged_particle_unit_weight": (
        "submerged_particle_unit_weight_n_m3",
        {"n/m3": 1.0, "n/m^3": 1.0, "kn/m3": 1000.0, "kn/m^3": 1000.0},
    ),
    "hydraulic.water_unit_weight": (
        "water_unit_weight_n_m3",
        {"n/m3": 1.0, "n/m^3": 1.0, "kn/m3": 1000.0, "kn/m^3": 1000.0},
    ),
    "soil.bedding_angle": (
        "bedding_angle_degrees",
        {"deg": 1.0, "degree": 1.0, "degrees": 1.0, "°": 1.0},
    ),
}


def calculate_sellmeijer_critical_head(inputs: SellmeijerInputs) -> SellmeijerResult:
    """Calculate critical head using equation [3], the two-force rule in 05_Sellmeijer.pdf.

    Equation [3] is Hc/L = FR * FS * FG, with the resistance, scale, and
    constant-thickness geometry factors defined in the cited paper (p. 1143).
    Inputs use SI units; the geometry factor uses its continuous limit at D/L = 1.
    """
    _validate_inputs(inputs)

    length_ratio = inputs.sand_layer_thickness_m / inputs.seepage_length_m
    resistance_factor = (
        inputs.resistance_coefficient_eta
        * inputs.submerged_particle_unit_weight_n_m3
        / inputs.water_unit_weight_n_m3
        * math.tan(math.radians(inputs.bedding_angle_degrees))
    )
    scale_factor = inputs.d70_m / math.cbrt(
        inputs.intrinsic_permeability_m2 * inputs.seepage_length_m
    )
    log_ratio = math.log(length_ratio)
    denominator = math.expm1(2.8 * log_ratio)
    geometry_log_factor = (
        0.28 / 2.8
        if denominator == 0.0
        else 0.28 * log_ratio / denominator + 0.04 * log_ratio
    )
    try:
        geometry_factor = 0.91 * math.exp(geometry_log_factor)
    except OverflowError as exc:
        raise ValueError("Geometry factor is outside the numeric range for equation [3]") from exc

    critical_head_m = (
        inputs.seepage_length_m
        * resistance_factor
        * scale_factor
        * geometry_factor
    )
    factors = (resistance_factor, scale_factor, geometry_factor, critical_head_m)
    if not all(math.isfinite(value) for value in factors):
        raise ValueError("Sellmeijer equation [3] produced a non-finite result")

    return SellmeijerResult(
        critical_head_m=critical_head_m,
        resistance_factor=resistance_factor,
        scale_factor=scale_factor,
        geometry_factor=geometry_factor,
        critical_gradient=critical_head_m / inputs.seepage_length_m,
    )


WATER_DYNAMIC_VISCOSITY_PA_S = 1.33e-3  # 10 degrees C, the Sellmeijer reference
_CONDUCTIVITY_FIELD = "soil.hydraulic_conductivity_horizontal"
_PERMEABILITY_FIELD = "soil.intrinsic_permeability"
_CONDUCTIVITY_UNITS = {"m/s": 1.0, "m/day": 1.0 / 86400.0, "m/d": 1.0 / 86400.0}


def derive_intrinsic_permeability(section: ProfileSection) -> ProfileSection:
    """Add intrinsic permeability kappa = K * mu / (rho g) when only conductivity K is given."""
    if section.inputs.get(_PERMEABILITY_FIELD):
        return section
    conductivities = section.inputs.get(_CONDUCTIVITY_FIELD, ())
    if not conductivities:
        return section
    unit_weights = section.inputs.get("hydraulic.water_unit_weight", ())
    derived = []
    for observation in conductivities:
        factor = _CONDUCTIVITY_UNITS.get((observation.unit or "").casefold())
        if factor is None or isinstance(observation.value, (bool, str)):
            return section  # leave unconverted; the missing-input status then explains it
        weight = 9810.0
        if unit_weights:
            weight_factors = _CASE_FIELD_UNITS["hydraulic.water_unit_weight"][1]
            weight_factor = weight_factors.get((unit_weights[0].unit or "").casefold())
            if weight_factor is not None and isinstance(unit_weights[0].value, (int, float)):
                weight = float(unit_weights[0].value) * weight_factor
        kappa = float(observation.value) * factor * WATER_DYNAMIC_VISCOSITY_PA_S / weight
        derived.append(
            CaseObservation(
                value=kappa,
                unit="m2",
                source=f"derived from {_CONDUCTIVITY_FIELD} (mu = 1.33e-3 Pa s)",
                location=observation.location,
            )
        )
    return replace(section, inputs={**section.inputs, _PERMEABILITY_FIELD: tuple(derived)})


def calculate_sellmeijer_section(section: ProfileSection) -> SectionCalculation:
    section = derive_intrinsic_permeability(section)
    values: dict[str, float] = {}
    missing_fields = []
    conflicts = []
    invalid = []

    for case_field in SELLMEIJER_REQUIRED_FIELDS:
        argument_name, unit_factors = _CASE_FIELD_UNITS[case_field]
        observations = section.inputs.get(case_field, ())
        if not observations:
            missing_fields.append(case_field)
            continue

        normalized = []
        for observation in observations:
            if isinstance(observation.value, bool) or not isinstance(
                observation.value,
                (int, float),
            ):
                invalid.append(f"{case_field} must have a numeric value")
                continue
            if observation.unit is None:
                invalid.append(f"{case_field} requires an explicit unit")
                continue
            factor = unit_factors.get(observation.unit.casefold())
            if factor is None:
                accepted_units = ", ".join(unit_factors)
                invalid.append(
                    f"{case_field} unit {observation.unit!r} is unsupported; "
                    f"use one of: {accepted_units}"
                )
                continue
            value = float(observation.value) * factor
            if not math.isfinite(value):
                invalid.append(f"{case_field} must have a finite value")
                continue
            normalized.append(value)

        if len(normalized) != len(observations):
            continue
        first_value = normalized[0]
        if any(
            not math.isclose(value, first_value, rel_tol=1e-12, abs_tol=1e-15)
            for value in normalized[1:]
        ):
            conflicts.append(case_field)
            continue
        values[argument_name] = first_value

    if conflicts:
        return SectionCalculation(
            section_id=section.section_id,
            status="conflicting_inputs",
            result=None,
            message="Conflicting observations prevent calculation for: " + ", ".join(conflicts),
        )
    if invalid:
        return SectionCalculation(
            section_id=section.section_id,
            status="invalid_inputs",
            result=None,
            message="; ".join(invalid),
        )
    if missing_fields:
        return SectionCalculation(
            section_id=section.section_id,
            status="missing_inputs",
            result=None,
            missing_fields=tuple(missing_fields),
            message="Required equation [3] inputs are missing.",
        )

    try:
        result = calculate_sellmeijer_critical_head(SellmeijerInputs(**values))
    except ValueError as exc:
        return SectionCalculation(
            section_id=section.section_id,
            status="invalid_inputs",
            result=None,
            message=str(exc),
        )
    return SectionCalculation(
        section_id=section.section_id,
        status="computed",
        result=result,
    )


def _validate_inputs(inputs: SellmeijerInputs) -> None:
    positive_values = {
        "seepage_length_m": inputs.seepage_length_m,
        "sand_layer_thickness_m": inputs.sand_layer_thickness_m,
        "d70_m": inputs.d70_m,
        "intrinsic_permeability_m2": inputs.intrinsic_permeability_m2,
        "resistance_coefficient_eta": inputs.resistance_coefficient_eta,
        "submerged_particle_unit_weight_n_m3": inputs.submerged_particle_unit_weight_n_m3,
        "water_unit_weight_n_m3": inputs.water_unit_weight_n_m3,
    }
    for name, value in positive_values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite value greater than zero")
    if not math.isfinite(inputs.bedding_angle_degrees) or not 0 <= inputs.bedding_angle_degrees < 90:
        raise ValueError("bedding_angle_degrees must be finite and in the range [0, 90)")