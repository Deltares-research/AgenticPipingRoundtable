"""Combine the Sellmeijer baseline gradient with agent-supplied correction-factor ranges.

Each factor is a multiplier on the baseline critical gradient Hc/L, given by its agents as
P5/P50/P95. Factors are treated as independent and sampled from a lognormal fitted to
P5/P95 (median P50), using a fixed seed so results are reproducible. The factor values
themselves must come from evidence; this module only propagates them.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

SAMPLES = 20000
SEED = 20260101
Z95 = 1.6448536269514722
MIN_SPREAD = 1.1


@dataclass(frozen=True)
class CorrectionFactor:
    aspect: str
    category: str  # "erosion_resistance" or "geohydrology"
    scale_dependent: bool
    p5: float
    p50: float
    p95: float
    source_agents: tuple[str, ...]
    rationale: str


@dataclass(frozen=True)
class GradientDistribution:
    baseline_gradient: float
    seepage_length_m: float
    p5: float
    p50: float
    p95: float
    head_p5_m: float
    head_p50_m: float
    head_p95_m: float
    factors: tuple[CorrectionFactor, ...]
    # Director's joint judgment, which accounts for dependence between the factors.
    joint_p5: float | None = None
    joint_p50: float | None = None
    joint_p95: float | None = None
    joint_rationale: str = ""


@dataclass(frozen=True)
class JointMultiplier:
    p5: float
    p50: float
    p95: float
    rationale: str


def parse_joint(raw: Mapping[str, Any]) -> JointMultiplier:
    joint = JointMultiplier(
        p5=float(raw["p5"]),
        p50=float(raw["p50"]),
        p95=float(raw["p95"]),
        rationale=str(raw.get("rationale", "")),
    )
    if not 0 < joint.p5 < joint.p50 < joint.p95 or joint.p95 / joint.p5 < MIN_SPREAD:
        raise ValueError(f"Joint multiplier needs 0 < p5 < p50 < p95 and p95/p5 >= {MIN_SPREAD}")
    return joint


def with_joint(distribution: GradientDistribution, joint: JointMultiplier) -> GradientDistribution:
    base = distribution.baseline_gradient
    return replace(
        distribution,
        joint_p5=base * joint.p5,
        joint_p50=base * joint.p50,
        joint_p95=base * joint.p95,
        joint_rationale=joint.rationale,
    )


def parse_factors(raw: Sequence[Mapping[str, Any]]) -> tuple[CorrectionFactor, ...]:
    factors = []
    for item in raw:
        factor = CorrectionFactor(
            aspect=str(item["aspect"]),
            category=str(item["category"]),
            scale_dependent=bool(item["scale_dependent"]),
            p5=float(item["p5"]),
            p50=float(item["p50"]),
            p95=float(item["p95"]),
            source_agents=tuple(str(a) for a in item.get("source_agents", ())),
            rationale=str(item.get("rationale", "")),
        )
        if not 0 < factor.p5 < factor.p50 < factor.p95 or factor.p95 / factor.p5 < MIN_SPREAD:
            raise ValueError(
                f"Factor {factor.aspect!r} needs 0 < p5 < p50 < p95 and p95/p5 >= {MIN_SPREAD}"
            )
        factors.append(factor)
    return tuple(factors)


def combine(
    baseline_gradient: float,
    seepage_length_m: float,
    factors: Sequence[CorrectionFactor],
    samples: int = SAMPLES,
    seed: int = SEED,
) -> GradientDistribution:
    if not baseline_gradient > 0 or not seepage_length_m > 0:
        raise ValueError("Baseline gradient and seepage length must be positive")
    rng = random.Random(seed)
    params = [
        (math.log(f.p50), (math.log(f.p95) - math.log(f.p5)) / (2 * Z95)) for f in factors
    ]
    draws = sorted(
        baseline_gradient
        * math.exp(sum(rng.gauss(mu, sigma) for mu, sigma in params))
        for _ in range(samples)
    )

    def percentile(q: float) -> float:
        return draws[min(samples - 1, int(q * samples))]

    p5, p50, p95 = percentile(0.05), percentile(0.50), percentile(0.95)
    return GradientDistribution(
        baseline_gradient=baseline_gradient,
        seepage_length_m=seepage_length_m,
        p5=p5,
        p50=p50,
        p95=p95,
        head_p5_m=p5 * seepage_length_m,
        head_p50_m=p50 * seepage_length_m,
        head_p95_m=p95 * seepage_length_m,
        factors=tuple(factors),
    )
