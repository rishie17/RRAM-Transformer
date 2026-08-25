"""RRAM fault type definitions and the physics-informed probability model.

Fault taxonomy follows Kannan et al. (IEEE TCAD 2015) for multilevel (q=4)
memristor crossbars: cell-level faults (SA, SW, FW, Deep) caused by
length/area/doping variation and open/short defects, plus a structure-level
coupling fault caused by resistive bridges between adjacent rows/columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

import config


class FaultFamily(str, Enum):
    NONE = "none"
    SA = "SA"
    SW = "SW"
    FW = "FW"
    DEEP = "Deep"
    COUPLING = "Coupling"


@dataclass(frozen=True)
class FaultModel:
    """Static description of one fault type.

    Attributes:
        name: Token name, matches an entry in config.FAULT_TYPES.
        code: Index into config.FAULT_TYPES.
        family: Which fault family this belongs to.
        physical_cause: Human-readable description of the causing parameter.
        margin_range: (lo, hi) magnitude of the causing physical variation
            for which this fault is plausible.
        sensitize_sequence: Write sequence needed to activate the fault
            (relevant for Deep faults per Kannan et al.), or None.
    """

    name: str
    code: int
    family: FaultFamily
    physical_cause: str
    margin_range: tuple[float, float]
    sensitize_sequence: Optional[tuple[str, ...]] = None


FAULT_MODELS: dict[str, FaultModel] = {
    "none": FaultModel(
        name="none",
        code=config.FAULT_TYPE_TO_IDX["none"],
        family=FaultFamily.NONE,
        physical_cause="no defect",
        margin_range=(0.0, 0.0),
    ),
    "SA0": FaultModel(
        name="SA0",
        code=config.FAULT_TYPE_TO_IDX["SA0"],
        family=FaultFamily.SA,
        physical_cause="short to ground (Rshort dominates)",
        margin_range=(0.0, 1.0),
    ),
    "SA1": FaultModel(
        name="SA1",
        code=config.FAULT_TYPE_TO_IDX["SA1"],
        family=FaultFamily.SA,
        physical_cause="open defect in series (Ropen), stuck at level 1",
        margin_range=(0.0, 1.0),
    ),
    "SA2": FaultModel(
        name="SA2",
        code=config.FAULT_TYPE_TO_IDX["SA2"],
        family=FaultFamily.SA,
        physical_cause="open defect in series (Ropen), stuck at level 2",
        margin_range=(0.0, 1.0),
    ),
    "SA3": FaultModel(
        name="SA3",
        code=config.FAULT_TYPE_TO_IDX["SA3"],
        family=FaultFamily.SA,
        physical_cause="open defect in series (Ropen), stuck at level 3",
        margin_range=(0.0, 1.0),
    ),
    "SW_slow": FaultModel(
        name="SW_slow",
        code=config.FAULT_TYPE_TO_IDX["SW_slow"],
        family=FaultFamily.SW,
        physical_cause="increased length or doping deficiency (+length_var/+doping_var)",
        margin_range=(0.0, config.PARAM_VAR_RANGE[1]),
    ),
    "SW_fast": FaultModel(
        # NOTE: "SW_fast" here names the fast-write member of the SW/FW
        # split used by config.FAULT_TYPES; physically this is the FW0-1
        # overshoot fault (decreased length / excess doping).
        name="SW_fast",
        code=config.FAULT_TYPE_TO_IDX["SW_fast"],
        family=FaultFamily.FW,
        physical_cause="decreased length or excess doping (-length_var/-doping_var)",
        margin_range=(0.0, config.PARAM_VAR_RANGE[1]),
    ),
    "Deep0": FaultModel(
        name="Deep0",
        code=config.FAULT_TYPE_TO_IDX["Deep0"],
        family=FaultFamily.DEEP,
        physical_cause="length increase / area decrease shifts resistance above Roff",
        margin_range=(0.0, config.PARAM_VAR_RANGE[1]),
        sensitize_sequence=("w0", "w0", "w1"),
    ),
    "Deep3": FaultModel(
        name="Deep3",
        code=config.FAULT_TYPE_TO_IDX["Deep3"],
        family=FaultFamily.DEEP,
        physical_cause="length decrease / area increase shifts resistance below Ron",
        margin_range=(0.0, config.PARAM_VAR_RANGE[1]),
        sensitize_sequence=("w3", "w3", "w2"),
    ),
    "Coupling": FaultModel(
        name="Coupling",
        code=config.FAULT_TYPE_TO_IDX["Coupling"],
        family=FaultFamily.COUPLING,
        physical_cause="resistive bridge (Rsc/Rsr) between adjacent rows/columns",
        margin_range=(0.0, 1.0),
    ),
}


def sample_fault_type(
    rng: np.random.Generator,
    length_var: float,
    doping_var: float,
    family_weights: Optional[dict[str, float]] = None,
) -> str:
    """Sample a cell-level fault type name given local physical variation.

    `length_var` and `doping_var` are signed (positive = increased
    length / doping deficiency direction; negative = decreased length /
    excess doping direction) samples for this specific cell, drawn by the
    caller from a distribution whose magnitude is bounded by the
    generator's length_var/doping_var parameters.

    Direction biases which family is plausible:
      - positive length_var / positive doping_var -> SA, SW, Deep0
      - negative length_var / negative doping_var  -> FW, Deep3
    Magnitude (via family_weights, literature-informed defaults in
    config.FAULT_FAMILY_WEIGHTS) sets relative frequency within the
    plausible set.
    """

    weights = dict(family_weights or config.FAULT_FAMILY_WEIGHTS)
    positive_direction = (length_var + doping_var) >= 0

    if positive_direction:
        candidates = {
            "SA": weights["SA"],
            "SW": weights["SW"],
            "Deep": weights["Deep"] * 0.5,  # only Deep0 half of the Deep budget
        }
    else:
        candidates = {
            "FW": weights["FW"],
            "Deep": weights["Deep"] * 0.5,  # only Deep3 half of the Deep budget
        }

    families = list(candidates.keys())
    probs = np.array(list(candidates.values()), dtype=np.float64)
    probs = probs / probs.sum()
    family = rng.choice(families, p=probs)

    if family == "SA":
        levels = list(config.SA_LEVEL_WEIGHTS.keys())
        level_probs = np.array(list(config.SA_LEVEL_WEIGHTS.values()), dtype=np.float64)
        level_probs = level_probs / level_probs.sum()
        level = rng.choice(levels, p=level_probs)
        return f"SA{level}"
    if family == "SW":
        return "SW_slow"
    if family == "FW":
        return "SW_fast"
    if family == "Deep":
        return "Deep0" if positive_direction else "Deep3"

    raise ValueError(f"unreachable family: {family}")  # pragma: no cover
